from __future__ import annotations

"""
A2 batch MOEA/D optimizer.

This optimizer mirrors the A13 optimizer structure, but the decision vector is
the target A2 rigid-triangle pose:

    [dx_a2, dy_a2, dtheta_a2]

Many prefix states can be optimized in synchronized batches. Each prefix keeps
its own population, ideal point and Pareto archive.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import math
import time
import torch

from AOCTO_moead.core import archive, operators, selection, weights
from AOCTO_moead.dynamic_weights import A2_FINAL_WEIGHT_SEMANTICS, map_semantic_weights_to_objectives

from AOCTO_moead.a2.prefix import A2PrefixCollectionResult, A2PrefixContext
from AOCTO_moead.a2.objectives import A2PrefixEvalConfig, A2PrefixEvaluator


@dataclass
class A2MOEADConfig:
    """MOEA/D configuration for A2 optimization."""

    n_gen: int = 20
    weight_h: int = 6
    neighbor_size: int = 5

    de_F: float = 0.5
    de_CR: float = 0.9
    pm: float = 0.2
    eta_m: float = 20.0
    nr: Optional[int] = 2

    seed: Optional[int] = 42

    a2_dx_range: Tuple[float, float] = (-0.8, 0.8)
    a2_dy_range: Tuple[float, float] = (-0.8, 0.8)
    a2_dtheta_range_deg: Tuple[float, float] = (-3.0, 3.0)

    invalid_obj: float = -1e12

    decision_step_xy: float = 1e-4
    decision_step_theta_deg: float = 1e-3

    prefix_batch_size: int = 20
    eval_prefix_chunk_size: int = 4

    update_mode: str = "batch_compete"

    # Match A13's default behavior: collect a feasible initial population before
    # entering MOEA/D iterations. "uniform" keeps the old direct random init.
    init_mode: str = "feasible"
    init_sample_batch_size: int = 4096
    init_max_rounds: int = 100
    init_feasible_strict: bool = True
    enable_profile: bool = False


def _as_prefix_list(
    prefix_input: Union[A2PrefixContext, A2PrefixCollectionResult, Sequence[A2PrefixContext]],
) -> List[A2PrefixContext]:
    if isinstance(prefix_input, A2PrefixContext):
        return [prefix_input]
    if isinstance(prefix_input, A2PrefixCollectionResult):
        return list(prefix_input.prefix_list)
    return list(prefix_input)


class MOEADA2Optimizer:
    """Batch-synchronized independent MOEA/D optimizer for A2 candidates."""

    def __init__(
        self,
        cfg,
        moead_cfg: Optional[A2MOEADConfig] = None,
        eval_cfg: Optional[A2PrefixEvalConfig] = None,
        *,
        device=None,
        dtype=torch.float64,
        predictor_vertical=None,
        interval_cfg_a1=None,
        interval_cfg_a3=None,
        debug: bool = False,
    ):
        if moead_cfg is None:
            moead_cfg = A2MOEADConfig()
        if eval_cfg is None:
            eval_cfg = A2PrefixEvalConfig(
                invalid_obj=float(moead_cfg.invalid_obj),
            )
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cfg = cfg
        self.moead_cfg = moead_cfg
        self.eval_cfg = eval_cfg
        self.device = device
        self.dtype = dtype
        self.predictor_vertical = predictor_vertical
        run_device = torch.device(self.device)
        if run_device.type == "cuda" and run_device.index is None:
            run_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        if self.predictor_vertical is None:
            raise RuntimeError("MOEADA2Optimizer requires predictor_vertical; got None")
        if not hasattr(self.predictor_vertical, "predict_mask"):
            raise TypeError("predictor_vertical must provide predict_mask(dx, dy, dtheta)")
        predictor_device = torch.device(getattr(self.predictor_vertical, "device", "cpu"))
        if predictor_device != run_device:
            raise RuntimeError(
                f"predictor_vertical device must match optimizer device: "
                f"predictor_device={predictor_device}, optimizer_device={run_device}"
            )
        if predictor_device.type != "cuda":
            raise RuntimeError(f"predictor_vertical must be on CUDA, got {predictor_device}")
        self.interval_cfg_a1 = interval_cfg_a1
        self.interval_cfg_a3 = interval_cfg_a3
        self.debug = debug

        self.rng = torch.Generator(device="cpu")
        if self.moead_cfg.seed is None:
            self.used_seed = int(self.rng.seed())
        else:
            self.used_seed = int(self.moead_cfg.seed)
            self.rng.manual_seed(self.used_seed)

        self.weights = self._build_weights(int(self.moead_cfg.weight_h))
        self.neighbors = self._build_neighbors(self.weights, int(self.moead_cfg.neighbor_size))

        self.evaluator = A2PrefixEvaluator(
            self.cfg,
            eval_cfg=self.eval_cfg,
            predictor_vertical=self.predictor_vertical,
            interval_cfg_a1=self.interval_cfg_a1,
            interval_cfg_a3=self.interval_cfg_a3,
            device=self.device,
            dtype=self.dtype,
            debug=self.debug,
        )

    _build_weights = staticmethod(weights._build_weights)

    @staticmethod
    def _build_neighbors(weights: torch.Tensor, T: int) -> torch.Tensor:
        T = max(1, min(int(T), int(weights.shape[0])))
        dmat = torch.cdist(weights, weights, p=2)
        return torch.argsort(dmat, dim=1)[:, :T]

    def _decision_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lb = torch.tensor(
            [
                float(self.moead_cfg.a2_dx_range[0]),
                float(self.moead_cfg.a2_dy_range[0]),
                math.radians(float(self.moead_cfg.a2_dtheta_range_deg[0])),
            ],
            dtype=torch.float64,
        )
        ub = torch.tensor(
            [
                float(self.moead_cfg.a2_dx_range[1]),
                float(self.moead_cfg.a2_dy_range[1]),
                math.radians(float(self.moead_cfg.a2_dtheta_range_deg[1])),
            ],
            dtype=torch.float64,
        )
        return lb, ub

    @staticmethod
    def _repair(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        return torch.minimum(torch.maximum(x, lb), ub)

    def _quantize_decision(self, x: torch.Tensor) -> torch.Tensor:
        q = x.clone()
        xy_step = float(self.moead_cfg.decision_step_xy)
        th_step_deg = float(self.moead_cfg.decision_step_theta_deg)

        if xy_step > 0:
            q[..., 0:2] = torch.round(q[..., 0:2] / xy_step) * xy_step
        if th_step_deg > 0:
            theta_deg = torch.rad2deg(q[..., 2])
            theta_deg = torch.round(theta_deg / th_step_deg) * th_step_deg
            q[..., 2] = torch.deg2rad(theta_deg)

        lb, ub = self._decision_bounds()
        view_shape = (1,) * (q.ndim - 1) + (3,)
        return self._repair(q, lb.view(view_shape), ub.view(view_shape))

    def _sample_initial_population_batch(self, P: int, W: int) -> torch.Tensor:
        lb, ub = self._decision_bounds()
        rnd = torch.rand((P, W, 3), generator=self.rng, dtype=torch.float64)
        x = lb.view(1, 1, 3) + (ub - lb).view(1, 1, 3) * rnd
        return self._quantize_decision(x)

    def _sample_decision_batch(self, n: int) -> torch.Tensor:
        if n <= 0:
            return torch.empty((0, 3), dtype=torch.float64)
        lb, ub = self._decision_bounds()
        rnd = torch.rand((n, 3), generator=self.rng, dtype=torch.float64)
        x = lb.view(1, 3) + (ub - lb).view(1, 3) * rnd
        return self._quantize_decision(x)

    def _sample_feasible_initial_population(
        self,
        prefix_list: List[A2PrefixContext],
        W: int,
    ) -> torch.Tensor:
        P = len(prefix_list)
        x_list: List[List[torch.Tensor]] = [[] for _ in range(P)]
        done = torch.zeros((P,), dtype=torch.bool)

        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))

        for _ in range(1, max_rounds + 1):
            active = torch.nonzero(~done, as_tuple=False).flatten()
            if active.numel() == 0:
                break

            active_prefixes = [prefix_list[int(i.item())] for i in active]
            M = int(active.numel())
            total = M * batch_size
            cand = self._sample_decision_batch(total)
            cand_view = cand.view(M, batch_size, 3)

            X = cand_view.clone()
            self_mask_list = self.evaluator.evaluate_self_feasible_prefix_batch(
                active_prefixes,
                X,
                candidate_dtheta_is_deg=False,
            )

            for local_i, self_mask in enumerate(self_mask_list):
                global_i = int(active[local_i].item())
                need = W - sum(int(x.shape[0]) for x in x_list[global_i])
                if need <= 0:
                    done[global_i] = True
                    continue

                ok = torch.nonzero(self_mask.detach().cpu(), as_tuple=False).flatten()
                if ok.numel() == 0:
                    continue

                perm = torch.randperm(int(ok.numel()), generator=self.rng)
                pick = ok[perm[: min(need, int(ok.numel()))]]
                x_list[global_i].append(cand_view[local_i, pick].detach().cpu().clone())

                if sum(int(x.shape[0]) for x in x_list[global_i]) >= W:
                    done[global_i] = True

        for p, prefix_ctx in enumerate(prefix_list):
            got = sum(int(x.shape[0]) for x in x_list[p])
            if got >= W:
                continue
            pool = getattr(prefix_ctx, "traditional_pool_a2", None)
            if pool is None:
                continue
            pool = torch.as_tensor(pool, dtype=torch.float64).detach().cpu()
            if pool.ndim == 1:
                pool = pool.reshape(1, 3)
            if pool.ndim != 2 or pool.shape[1] != 3:
                continue
            finite = torch.isfinite(pool).all(dim=1)
            if not bool(finite.any().item()):
                continue
            cand = pool[finite].clone()
            cand[:, 2] = torch.deg2rad(cand[:, 2])
            lb, ub = self._decision_bounds()
            cand = self._quantize_decision(self._repair(cand, lb.view(1, 3), ub.view(1, 3)))
            out = self.evaluator.evaluate_prefix_batch([prefix_ctx], cand.view(1, int(cand.shape[0]), 3), candidate_dtheta_is_deg=False)[0]
            ok = torch.nonzero(out["feasible"].detach().cpu(), as_tuple=False).flatten()
            if ok.numel() == 0:
                continue
            need = W - got
            if ok.numel() >= need:
                pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:need]]
            else:
                pick = ok[torch.randint(0, int(ok.numel()), (need,), generator=self.rng)]
            x_list[p].append(cand[pick].detach().cpu().clone())
            done[p] = True

        self._last_init_keep = None
        if not bool(done.all().item()):
            incomplete = [
                (p, sum(int(x.shape[0]) for x in x_list[p]))
                for p in range(P)
                if sum(int(x.shape[0]) for x in x_list[p]) < W
            ]
            keep = torch.nonzero(done, as_tuple=False).flatten()
            if keep.numel() > 0:
                self._last_init_keep = keep
                pop = []
                for p in keep.detach().cpu().tolist():
                    pop.append(torch.cat(x_list[p], dim=0)[:W].contiguous())
                return torch.stack(pop, dim=0).contiguous()
            preview = ", ".join(f"p{p}:{got}/{W}" for p, got in incomplete[:8])
            raise RuntimeError(
                f"Could not collect feasible A2 initial population for all prefixes after "
                f"{max_rounds} rounds x {batch_size} samples. Incomplete: {preview}. "
                "Increase init_sample_batch_size/init_max_rounds or widen A2 ranges."
            )

        pop = []
        for p in range(P):
            pop.append(torch.cat(x_list[p], dim=0)[:W].contiguous())
        return torch.stack(pop, dim=0).contiguous()

    def _inject_prefix_seeds_into_population(
        self,
        pop: torch.Tensor,
        prefix_list: List[A2PrefixContext],
    ) -> torch.Tensor:
        """Inject each prefix's min_offset A2 decision into its initial population."""

        if pop.ndim != 3 or pop.shape[-1] != 3:
            raise ValueError(f"A2 initial population must have shape (P,W,3), got {tuple(pop.shape)}")
        P, W, _ = pop.shape
        if P != len(prefix_list):
            raise ValueError(f"population prefix count {P} does not match prefix_list length {len(prefix_list)}")
        if W <= 0:
            return pop

        lb, ub = self._decision_bounds()
        out = pop.clone()

        for p, prefix_ctx in enumerate(prefix_list):
            seed = getattr(prefix_ctx, "forced_err_a2", None)
            if seed is None:
                continue

            seed = torch.as_tensor(seed, dtype=torch.float64).detach().cpu()
            if seed.ndim == 1:
                seed = seed.reshape(1, 3)
            if seed.ndim != 2 or seed.shape[1] != 3:
                continue

            slot = 0
            for cand in seed:
                if slot >= W:
                    break
                if not bool(torch.isfinite(cand).all().item()):
                    continue
                cand = cand.clone()
                cand[2] = torch.deg2rad(cand[2])
                cand = self._repair(cand, lb, ub)
                cand = self._quantize_decision(cand)
                out[p, slot, :] = cand
                slot += 1

        return out

    def _make_initial_population(self, prefix_list: List[A2PrefixContext], W: int) -> torch.Tensor:
        self._last_init_keep = None
        mode = str(getattr(self.moead_cfg, "init_mode", "feasible"))
        if mode == "uniform":
            pop = self._sample_initial_population_batch(len(prefix_list), W)
        elif mode == "feasible":
            try:
                pop = self._sample_feasible_initial_population(prefix_list, W)
            except RuntimeError:
                if bool(getattr(self.moead_cfg, "init_feasible_strict", True)):
                    raise
                pop = self._sample_initial_population_batch(len(prefix_list), W)
        else:
            raise ValueError(f"Unsupported A2 initial population mode: {mode}")
        inject_prefix_list = prefix_list
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            inject_prefix_list = [prefix_list[int(i)] for i in init_keep.detach().cpu().tolist()]
        return self._inject_prefix_seeds_into_population(pop, inject_prefix_list)

    _polynomial_mutation_scalar = operators._polynomial_mutation_scalar

    _de_crossover_prefix_batch = operators._de_crossover_prefix_batch

    @staticmethod
    def _scalar_max_tchebycheff(obj: torch.Tensor, weight: torch.Tensor, z: torch.Tensor) -> float:
        w = weight.clone()
        w = torch.where(w < 1e-12, torch.full_like(w, 1e-12), w)
        val = torch.max(w * torch.abs(z - obj))
        return -float(val.item())

    _dominates_max = staticmethod(archive._dominates_max)

    @staticmethod
    def _archive_objective(cand: Dict[str, Any]) -> torch.Tensor:
        return cand["G"]

    @staticmethod
    def _archive_key(cand: Dict[str, Any]) -> Tuple[float, float, float]:
        x = cand["x"]
        return (
            round(float(x[0]), 4),
            round(float(x[1]), 4),
            round(float(torch.rad2deg(x[2]).item()), 3),
        )

    _update_archive_batch = archive._update_archive_batch

    _update_archive = archive._update_archive

    @staticmethod
    def _make_candidate(
        x: torch.Tensor,
        feasible: bool,
        G: torch.Tensor,
        raw: Dict[str, torch.Tensor],
        local_idx: int,
    ) -> Dict[str, Any]:
        out = {
            "feasible": bool(feasible),
            "x": x.detach().cpu().clone(),
            "dx_a2": float(x[0].item()),
            "dy_a2": float(x[1].item()),
            "dtheta_a2": float(x[2].item()),
            "dtheta_a2_deg": float(torch.rad2deg(x[2]).item()),
            "G": G.detach().cpu().clone(),
            "obj1_a1_count_score": float(G[0].item()),
            "obj2_a3_count_score": float(G[1].item()),
            "obj3_a2_offset_score": float(G[2].item()),
        }
        for key, val in raw.items():
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            one = val[local_idx].detach().cpu()
            if one.numel() == 1:
                out[key] = float(one.item()) if one.dtype.is_floating_point else int(one.item())
        return out

    def _evaluate_population(
        self,
        prefix_list: List[A2PrefixContext],
        X: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Evaluate X with shape (P,N,3), returning feasible/G/raw per prefix."""
        P, N, D = X.shape
        if D != 3:
            raise ValueError(f"X must have trailing dimension 3, got {D}")

        feasible = torch.zeros((P, N), dtype=torch.bool)
        G = torch.full((P, N, 3), float(self.moead_cfg.invalid_obj), dtype=torch.float64)
        raw_list: List[Dict[str, torch.Tensor]] = []

        prefix_chunk_size = max(1, int(getattr(self.moead_cfg, "eval_prefix_chunk_size", P)))
        for start in range(0, P, prefix_chunk_size):
            end = min(P, start + prefix_chunk_size)
            out_list = self.evaluator.evaluate_prefix_batch(
                prefix_list[start:end],
                X[start:end],
                candidate_dtheta_is_deg=False,
            )
            for local_p, out in enumerate(out_list):
                p = start + local_p
                feasible[p] = out["feasible"].detach().cpu()
                G[p] = out["G"].detach().cpu()
                raw_list.append({k: v.detach().cpu() for k, v in out["raw"].items()})

        return feasible, G, raw_list

    _pick_preference_best = selection._pick_preference_best

    @torch.no_grad()
    def optimize_prefix_batch(
        self,
        prefix_list: List[A2PrefixContext],
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_cpu: torch.Tensor,
    ) -> Dict[str, Any]:
        P = len(prefix_list)
        if P <= 0:
            raise ValueError("prefix_list is empty")
        input_indices = list(range(P))
        if final_select_weights_batch.shape != (P, 3) or final_select_weights_batch.device.type != "cpu":
            raise ValueError(f"final_select_weights_batch must have shape ({P},3) on CPU")
        final_select_weights_cpu = final_select_weights_batch
        if previous_ring_offset_factor_cpu.shape != (P,) or previous_ring_offset_factor_cpu.device.type != "cpu":
            raise ValueError(f"previous_ring_offset_factor_cpu must have shape ({P},) on CPU")

        W = int(self.weights.shape[0])
        Gens = int(self.moead_cfg.n_gen)

        enable_profile = bool(getattr(self.moead_cfg, "enable_profile", False))
        self._profile_eval = None
        if enable_profile:
            self._profile_eval = {
                "candidates": 0,
                "self_success": 0,
                "init_time": 0.0,
                "iteration_time": 0.0,
                "self_time": 0.0,
                "downstream_count_time": 0.0,
                "downstream_geometry_time": 0.0,
                "downstream_ring_geom_time": 0.0,
                "downstream_seam_geom_time": 0.0,
                "total_eval_time": 0.0,
                "init_candidates": 0,
                "init_self_success": 0,
                "init_self_time": 0.0,
                "init_downstream_count_time": 0.0,
                "init_downstream_geometry_time": 0.0,
                "init_downstream_ring_geom_time": 0.0,
                "init_downstream_seam_geom_time": 0.0,
                "init_total_eval_time": 0.0,
                "iteration_candidates": 0,
                "iteration_self_success": 0,
                "iteration_self_time": 0.0,
                "iteration_downstream_count_time": 0.0,
                "iteration_downstream_geometry_time": 0.0,
                "iteration_downstream_ring_geom_time": 0.0,
                "iteration_downstream_seam_geom_time": 0.0,
                "iteration_total_eval_time": 0.0,
                "iteration_crossover_time": 0.0,
                "iteration_evaluate_call_time": 0.0,
                "iteration_archive_update_time": 0.0,
                "iteration_neighbor_update_time": 0.0,
                "iteration_history_time": 0.0,
            }
        self.evaluator._workload_eval = {
            "eval_candidates": 0,
            "a2_self": 0,
            "a2_self_success": 0,
            "a1_ring_check_total": 0,
            "a1_ring_pass": 0,
            "a3_ring_check_total": 0,
            "a3_ring_pass": 0,
            "predictor_input": 0,
            "predictor_pass": 0,
        }
        self.evaluator._profile_eval = self._profile_eval

        t_init0 = time.perf_counter() if enable_profile else 0.0
        self.evaluator._profile_phase = "init"
        pop = self._make_initial_population(prefix_list, W)
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            input_indices = [int(i) for i in init_keep.detach().cpu().tolist()]
            prefix_list = [prefix_list[i] for i in input_indices]
            final_select_weights_cpu = final_select_weights_cpu[init_keep.detach().cpu()].contiguous()
            previous_ring_offset_factor_cpu = previous_ring_offset_factor_cpu[init_keep.detach().cpu()].contiguous()
            P = len(prefix_list)
        feasible, G_raw, raw_list = self._evaluate_population(prefix_list, pop)

        z = torch.full((P, 3), float(self.moead_cfg.invalid_obj), dtype=torch.float64)
        for p in range(P):
            if bool(feasible[p].any().item()):
                z[p] = torch.max(G_raw[p, feasible[p]], dim=0).values

        archive_batch: List[List[Dict[str, Any]]] = [[] for _ in range(P)]
        for p in range(P):
            init_candidates: List[Dict[str, Any]] = []
            for i in range(W):
                if not bool(feasible[p, i].item()):
                    continue
                cand = self._make_candidate(pop[p, i], True, G_raw[p, i], raw_list[p], i)
                init_candidates.append(cand)
            archive_batch[p] = self._update_archive_batch([], init_candidates)
        feasible_seen = [int(feasible[p].sum().item()) for p in range(P)]
        if enable_profile and isinstance(self._profile_eval, dict):
            self._profile_eval["init_time"] += float(time.perf_counter() - t_init0)

        history_batch: List[List[Dict[str, Any]]] = [[] for _ in range(P)]
        update_mode = str(getattr(self.moead_cfg, "update_mode", "batch_compete"))
        if update_mode not in {"sequential", "batch_compete"}:
            raise ValueError(f"Unsupported A2 MOEA/D update_mode: {update_mode}")

        t_iter0 = time.perf_counter() if enable_profile else 0.0
        self.evaluator._profile_phase = "iteration"
        for gen in range(Gens):
            if update_mode == "sequential":
                for i in range(W):
                    t_cross0 = time.perf_counter() if enable_profile else 0.0
                    child_x = self._de_crossover_prefix_batch(pop, i)
                    if enable_profile and isinstance(self._profile_eval, dict):
                        self._profile_eval["iteration_crossover_time"] += float(time.perf_counter() - t_cross0)
                    t_eval0 = time.perf_counter() if enable_profile else 0.0
                    child_feas, child_G, child_raw_list = self._evaluate_population(
                        prefix_list,
                        child_x.view(P, 1, 3),
                    )
                    if enable_profile and isinstance(self._profile_eval, dict):
                        self._profile_eval["iteration_evaluate_call_time"] += float(time.perf_counter() - t_eval0)
                    child_feas = child_feas[:, 0]
                    child_G = child_G[:, 0, :]

                    for p in range(P):
                        if not bool(child_feas[p].item()):
                            continue
                        feasible_seen[p] += 1
                        z[p] = torch.maximum(z[p], child_G[p])

                        t_neighbor0 = time.perf_counter() if enable_profile else 0.0
                        updated = 0
                        for j in self.neighbors[i].tolist():
                            g_old = self._scalar_max_tchebycheff(G_raw[p, j], self.weights[j], z[p])
                            g_new = self._scalar_max_tchebycheff(child_G[p], self.weights[j], z[p])
                            if g_new >= g_old:
                                pop[p, j] = child_x[p].clone()
                                G_raw[p, j] = child_G[p].clone()
                                feasible[p, j] = True
                                updated += 1
                                if self.moead_cfg.nr is not None and updated >= int(self.moead_cfg.nr):
                                    break
                        if enable_profile and isinstance(self._profile_eval, dict):
                            self._profile_eval["iteration_neighbor_update_time"] += float(
                                time.perf_counter() - t_neighbor0
                            )

                        t_archive0 = time.perf_counter() if enable_profile else 0.0
                        cand = self._make_candidate(child_x[p], True, child_G[p], child_raw_list[p], 0)
                        archive_batch[p] = self._update_archive(archive_batch[p], cand)
                        if enable_profile and isinstance(self._profile_eval, dict):
                            self._profile_eval["iteration_archive_update_time"] += float(
                                time.perf_counter() - t_archive0
                            )
            else:
                t_cross0 = time.perf_counter() if enable_profile else 0.0
                child_pop = torch.stack(
                    [self._de_crossover_prefix_batch(pop, i) for i in range(W)],
                    dim=1,
                )
                if enable_profile and isinstance(self._profile_eval, dict):
                    self._profile_eval["iteration_crossover_time"] += float(time.perf_counter() - t_cross0)
                t_eval0 = time.perf_counter() if enable_profile else 0.0
                child_feas, child_G, child_raw_list = self._evaluate_population(prefix_list, child_pop)
                if enable_profile and isinstance(self._profile_eval, dict):
                    self._profile_eval["iteration_evaluate_call_time"] += float(time.perf_counter() - t_eval0)

                for p in range(P):
                    if bool(child_feas[p].any().item()):
                        feasible_seen[p] += int(child_feas[p].sum().item())
                        z[p] = torch.maximum(z[p], torch.max(child_G[p, child_feas[p]], dim=0).values)

                next_pop = pop.clone()
                next_G = G_raw.clone()
                next_feasible = feasible.clone()
                nr_limit = None if self.moead_cfg.nr is None else max(0, int(self.moead_cfg.nr))

                for p in range(P):
                    candidate_by_slot: List[List[Tuple[float, int]]] = [[] for _ in range(W)]
                    generation_candidates: List[Dict[str, Any]] = []
                    for i in range(W):
                        if not bool(child_feas[p, i].item()):
                            continue

                        t_archive0 = time.perf_counter() if enable_profile else 0.0
                        cand = self._make_candidate(child_pop[p, i], True, child_G[p, i], child_raw_list[p], i)
                        generation_candidates.append(cand)
                        if enable_profile and isinstance(self._profile_eval, dict):
                            self._profile_eval["iteration_archive_update_time"] += float(
                                time.perf_counter() - t_archive0
                            )

                        t_neighbor0 = time.perf_counter() if enable_profile else 0.0
                        accepted_for_child = 0
                        for j in self.neighbors[i].tolist():
                            g_old = self._scalar_max_tchebycheff(G_raw[p, j], self.weights[j], z[p])
                            g_new = self._scalar_max_tchebycheff(child_G[p, i], self.weights[j], z[p])
                            if g_new >= g_old:
                                candidate_by_slot[j].append((g_new, i))
                                accepted_for_child += 1
                                if nr_limit is not None and accepted_for_child >= nr_limit:
                                    break
                        if enable_profile and isinstance(self._profile_eval, dict):
                            self._profile_eval["iteration_neighbor_update_time"] += float(
                                time.perf_counter() - t_neighbor0
                            )

                    t_archive0 = time.perf_counter() if enable_profile else 0.0
                    archive_batch[p] = self._update_archive_batch(archive_batch[p], generation_candidates)
                    if enable_profile and isinstance(self._profile_eval, dict):
                        self._profile_eval["iteration_archive_update_time"] += float(
                            time.perf_counter() - t_archive0
                        )

                    t_neighbor0 = time.perf_counter() if enable_profile else 0.0
                    for j, slot_candidates in enumerate(candidate_by_slot):
                        if len(slot_candidates) == 0:
                            continue
                        best_score, best_i = max(slot_candidates, key=lambda item: item[0])
                        g_old = self._scalar_max_tchebycheff(G_raw[p, j], self.weights[j], z[p])
                        if best_score >= g_old:
                            next_pop[p, j] = child_pop[p, best_i].clone()
                            next_G[p, j] = child_G[p, best_i].clone()
                            next_feasible[p, j] = True
                    if enable_profile and isinstance(self._profile_eval, dict):
                        self._profile_eval["iteration_neighbor_update_time"] += float(
                            time.perf_counter() - t_neighbor0
                        )

                pop = next_pop
                G_raw = next_G
                feasible = next_feasible

            t_history0 = time.perf_counter() if enable_profile else 0.0
            for p in range(P):
                pref, _, _, _ = self._pick_preference_best(archive_batch[p], final_select_weights_cpu[p])
                history_batch[p].append(
                    {
                        "gen": gen + 1,
                        "archive_size": len(archive_batch[p]),
                        "feasible_seen": int(feasible_seen[p]),
                        "preference_obj1": None if pref is None else float(pref["obj1_a1_count_score"]),
                        "preference_obj2": None if pref is None else float(pref["obj2_a3_count_score"]),
                        "preference_obj3": None if pref is None else float(pref["obj3_a2_offset_score"]),
                    }
                )

            progress_every = max(1, int(getattr(self.moead_cfg, "progress_every", 1)))
            if self.debug and ((gen + 1) % progress_every == 0 or gen + 1 == Gens):
                msg = f"[A2 BATCH MOEAD] gen={gen + 1:03d}/{Gens}"
                msg += " " + " ".join(f"p{p}:archive={len(archive_batch[p])}" for p in range(P))
                print(msg)
            if enable_profile and isinstance(self._profile_eval, dict):
                self._profile_eval["iteration_history_time"] += float(time.perf_counter() - t_history0)
        if enable_profile and isinstance(self._profile_eval, dict):
            self._profile_eval["iteration_time"] += float(time.perf_counter() - t_iter0)

        representatives_batch = []
        for p in range(P):
            pref, rank, norm, weighted_score = self._pick_preference_best(
                archive_batch[p], final_select_weights_cpu[p]
            )
            representatives_batch.append(
                {
                    "preference_best": pref,
                    "preference_best_archive_rank": rank,
                    "previous_ring_offset_factor_q": float(previous_ring_offset_factor_cpu[p].item()),
                    "final_select_weights": final_select_weights_cpu[p].clone(),
                    "preference_normalized_objectives": norm,
                    "preference_weighted_score": weighted_score,
                }
            )

        profile = self._profile_eval
        if isinstance(profile, dict):
            print(
                "[A2 PROFILE] "
                f"candidates={int(profile['candidates'])} "
                f"self_success={int(profile['self_success'])} "
                f"init={float(profile['init_time']):.3f}s "
                f"iteration={float(profile['iteration_time']):.3f}s "
                f"total={float(profile['total_eval_time']):.3f}s "
                f"self={float(profile['self_time']):.3f}s "
                f"downstream_count={float(profile['downstream_count_time']):.3f}s "
                f"downstream_geometry={float(profile['downstream_geometry_time']):.3f}s "
                f"downstream_ring_geom={float(profile['downstream_ring_geom_time']):.3f}s "
                f"downstream_seam_geom={float(profile['downstream_seam_geom_time']):.3f}s "
                f"init_self={float(profile['init_self_time']):.3f}s "
                f"init_downstream={float(profile['init_downstream_count_time']):.3f}s "
                f"init_geometry={float(profile['init_downstream_geometry_time']):.3f}s "
                f"init_ring_geom={float(profile['init_downstream_ring_geom_time']):.3f}s "
                f"init_seam_geom={float(profile['init_downstream_seam_geom_time']):.3f}s "
                f"iter_self={float(profile['iteration_self_time']):.3f}s "
                f"iter_downstream={float(profile['iteration_downstream_count_time']):.3f}s "
                f"iter_geometry={float(profile['iteration_downstream_geometry_time']):.3f}s "
                f"iter_ring_geom={float(profile['iteration_downstream_ring_geom_time']):.3f}s "
                f"iter_seam_geom={float(profile['iteration_downstream_seam_geom_time']):.3f}s "
                f"iter_crossover={float(profile['iteration_crossover_time']):.3f}s "
                f"iter_eval_call={float(profile['iteration_evaluate_call_time']):.3f}s "
                f"iter_archive={float(profile['iteration_archive_update_time']):.3f}s "
                f"iter_neighbor={float(profile['iteration_neighbor_update_time']):.3f}s "
                f"iter_history={float(profile['iteration_history_time']):.3f}s",
                flush=True,
            )
        self.evaluator._profile_eval = None
        self.evaluator._profile_phase = None
        self.evaluator._workload_eval = None

        return {
            "population": pop,
            "G": G_raw,
            "feasible": feasible,
            "archive_batch": archive_batch,
            "representatives_batch": representatives_batch,
            "history_batch": history_batch,
            "weights": self.weights,
            "neighbors": self.neighbors,
            "z": z,
            "input_indices": input_indices,
        }

    @torch.no_grad()
    def optimize(
        self,
        prefix_input: Union[A2PrefixContext, A2PrefixCollectionResult, Sequence[A2PrefixContext]],
        *,
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_batch: torch.Tensor,
    ) -> Dict[int, Dict[str, Any]]:
        prefix_all = _as_prefix_list(prefix_input)
        if len(prefix_all) == 0:
            return {}
        n_prefix = len(prefix_all)
        if final_select_weights_batch.shape != (n_prefix, 3):
            raise ValueError(f"final_select_weights_batch must have shape ({n_prefix},3)")
        if previous_ring_offset_factor_batch.shape != (n_prefix,):
            raise ValueError(f"previous_ring_offset_factor_batch must have shape ({n_prefix},)")
        if final_select_weights_batch.device != previous_ring_offset_factor_batch.device:
            raise ValueError("dynamic weight and q batches must be on the same device")
        if final_select_weights_batch.dtype != previous_ring_offset_factor_batch.dtype:
            raise ValueError("dynamic weight and q batches must have the same dtype")

        batch_size = max(1, int(self.moead_cfg.prefix_batch_size))
        out_by_idx: Dict[int, Dict[str, Any]] = {}

        def empty_failed_result(reason: str) -> Dict[str, Any]:
            return {
                "archive": [],
                "representatives": {
                    "preference_best": None,
                    "preference_best_archive_rank": None,
                    "final_select_weights": None,
                    "preference_normalized_objectives": None,
                    "preference_weighted_score": None,
                },
                "history": [{"gen": 0, "archive_size": 0, "failed_reason": reason}],
                "success": False,
            }

        def is_initial_population_failure(exc: RuntimeError) -> bool:
            msg = str(exc)
            return "Could not collect" in msg and "initial" in msg

        for s in range(0, len(prefix_all), batch_size):
            e = min(s + batch_size, len(prefix_all))
            batch = prefix_all[s:e]
            preference_cpu = torch.cat(
                (
                    previous_ring_offset_factor_batch[s:e, None],
                    final_select_weights_batch[s:e],
                ),
                dim=1,
            ).detach().to(device="cpu", dtype=torch.float64).contiguous()
            semantic_weights_cpu = preference_cpu[:, 1:4].contiguous()
            stage_weights_cpu = map_semantic_weights_to_objectives(
                semantic_weights_cpu,
                weight_semantics=A2_FINAL_WEIGHT_SEMANTICS,
                objective_semantics=A2PrefixEvaluator.FINAL_SELECT_OBJECTIVE_SEMANTICS,
            )
            try:
                batch_out = self.optimize_prefix_batch(
                    batch,
                    stage_weights_cpu,
                    preference_cpu[:, 0].contiguous(),
                )
            except RuntimeError as exc:
                if not is_initial_population_failure(exc):
                    raise
                for global_idx in range(s, e):
                    out_by_idx[global_idx] = empty_failed_result(str(exc))
                continue

            for global_idx in range(s, e):
                out_by_idx[global_idx] = empty_failed_result("initial_population_failed")
            input_indices = batch_out.get("input_indices", list(range(e - s)))
            for out_p, local_p in enumerate(input_indices):
                global_idx = s + int(local_p)
                archive = batch_out["archive_batch"][out_p]
                reps = batch_out["representatives_batch"][out_p]
                hist = batch_out["history_batch"][out_p]
                out_by_idx[global_idx] = {
                    "archive": archive,
                    "representatives": reps,
                    "history": hist,
                    "success": len(archive) > 0,
                }

            if self.debug:
                print(f"[A2 PREFIX POOL] optimized prefix={s}:{e}/{len(prefix_all)}")

        return out_by_idx


def choose_a2_representative(reps: Dict[str, Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    return reps.get("preference_best")
