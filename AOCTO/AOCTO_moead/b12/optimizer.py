from __future__ import annotations

"""
B1/B2 batch MOEA/D optimizer.

This optimizer runs many independent B1/B2 optimization problems in sync. Each
prefix state owns its own population, ideal point and archive; prefix states do
not exchange individuals or archive members. The batch dimension only lets them
advance through generations together.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import math
import time
import torch

from AOCTO_moead.core import archive, operators, selection, weights
from AOCTO_moead.dynamic_weights import (
    OTHER_FINAL_WEIGHT_SEMANTICS,
    map_semantic_weights_to_objectives,
)

from AOCTO_moead.b12.objectives import (
    B12PrefixEvalConfig,
    B12PrefixEvaluator,
    compute_b12_count_score,
    get_b12_downstream_k_grid_config,
)
from tri_insertion.k import build_k_candidate_grid, count_k_feasible_batch_from_fixed_b12_contexts
from assembly.b12 import target_b1_forced_batch_rad, target_b2_forced_batch_rad
from AOCTO_moead.b12.prefix import B12PrefixCollectionResult, B12PrefixContext
from tri_insertion.next_a1_b2 import (
    count_a1_rigid_feasible_batch_triangle_rhs,
    count_b2_rigid_feasible_batch_triangle_rhs,
    prepare_b12_next_ring_rigid_search_grid,
)


@dataclass
class B12MOEADConfig:
    """MOEA/D configuration for B1/B2 optimization."""

    n_gen: int = 20
    weight_h: int = 6                 # 28 weights for 3 objectives
    neighbor_size: int = 5

    de_F: float = 0.5
    de_CR: float = 0.9
    pm: float = 0.2
    eta_m: float = 20.0
    nr: Optional[int] = 2

    seed: Optional[int] = 42

    b1_dx_range: Tuple[float, float] = (0.0, 2.0)
    b1_dy_range: Tuple[float, float] = (-1.6, 1.6)
    b1_dtheta_range_deg: Tuple[float, float] = (-1.0, 1.0)

    b2_dx_range: Tuple[float, float] = (0.0, 2.0)
    b2_dy_range: Tuple[float, float] = (-1.6, 1.6)
    b2_dtheta_range_deg: Tuple[float, float] = (-1.0, 1.0)

    invalid_obj: float = -1e12

    decision_step_xy: float = 1e-4
    decision_step_theta_deg: float = 1e-3

    prefix_batch_size: int = 100
    # During objective evaluation, merge this many prefix states at once.
    # This is independent of prefix_batch_size and lets large prefix batches be
    # evaluated in smaller GPU-friendly chunks.
    eval_prefix_subchunk_size: int = 50
    # "batch_compete" generates one offspring per subproblem first, evaluates
    # them as a whole generation, then lets candidates compete for each
    # neighborhood slot. "sequential" keeps the classic immediate-update loop.
    update_mode: str = "batch_compete"

    # Initial population generation.
    # "separate_feasible" independently samples feasible B1 and B2 pools on the
    # same post-A1/A3 prefix state, then draws B12 6D candidates from their
    # Cartesian product. If the number of combinations is smaller than W,
    # candidates are sampled with replacement.
    # "uniform" keeps the old direct 6D uniform initialization.
    init_mode: str = "separate_feasible"
    init_sample_batch_size: int = 4096
    init_max_rounds: int = 100
    init_feasible_strict: bool = True
    enable_profile: bool = False


def _as_prefix_list(
    prefix_input: Union[B12PrefixContext, B12PrefixCollectionResult, Sequence[B12PrefixContext]],
) -> List[B12PrefixContext]:
    if isinstance(prefix_input, B12PrefixContext):
        return [prefix_input]
    if isinstance(prefix_input, B12PrefixCollectionResult):
        return list(prefix_input.prefix_list)
    return list(prefix_input)


class MOEADB12Optimizer:
    """Batch-synchronized independent MOEA/D optimizer for B1/B2 candidates."""

    def __init__(
        self,
        cfg,
        moead_cfg: Optional[B12MOEADConfig] = None,
        eval_cfg: Optional[B12PrefixEvalConfig] = None,
        *,
        device=None,
        dtype=torch.float64,
        predictor_vertical=None,
        predictor_inclined=None,
        debug: bool = False,
    ):
        if moead_cfg is None:
            moead_cfg = B12MOEADConfig()
        if eval_cfg is None:
            eval_cfg = B12PrefixEvalConfig(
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
        self.predictor_inclined = predictor_inclined
        run_device = torch.device(self.device)
        if run_device.type == "cuda" and run_device.index is None:
            run_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        for name, predictor in (
            ("predictor_vertical", self.predictor_vertical),
            ("predictor_inclined", self.predictor_inclined),
        ):
            if predictor is None:
                raise RuntimeError(f"MOEADB12Optimizer requires {name}; got None")
            if not hasattr(predictor, "predict_mask"):
                raise TypeError(f"{name} must provide predict_mask(dx, dy, dtheta)")
            predictor_device = torch.device(getattr(predictor, "device", "cpu"))
            if predictor_device != run_device:
                raise RuntimeError(
                    f"{name} device must match optimizer device: "
                    f"predictor_device={predictor_device}, optimizer_device={run_device}"
                )
            if predictor_device.type != "cuda":
                raise RuntimeError(f"{name} must be on CUDA, got {predictor_device}")
        self.debug = debug
        self._k_candidates_cache: Optional[torch.Tensor] = None
        self._k_candidates_cache_key: Optional[Tuple[Any, ...]] = None
        self.prepared_grid_next_a1 = prepare_b12_next_ring_rigid_search_grid(
            kind="next_a1",
            cfg=self.cfg,
            device=self.device,
            dtype=self.dtype,
        )
        self.prepared_grid_next_b2 = prepare_b12_next_ring_rigid_search_grid(
            kind="next_b2",
            cfg=self.cfg,
            device=self.device,
            dtype=self.dtype,
        )

        self.rng = torch.Generator(device="cpu")
        if self.moead_cfg.seed is None:
            self.used_seed = int(self.rng.seed())
        else:
            self.used_seed = int(self.moead_cfg.seed)
            self.rng.manual_seed(self.used_seed)

        self.weights = self._build_weights(int(self.moead_cfg.weight_h))
        self.neighbors = self._build_neighbors(self.weights, int(self.moead_cfg.neighbor_size))

    def _profile_now(self) -> float:
        return time.perf_counter()

    _build_weights = staticmethod(weights._build_weights)

    @staticmethod
    def _build_neighbors(weights: torch.Tensor, T: int) -> torch.Tensor:
        T = max(1, min(int(T), int(weights.shape[0])))
        dmat = torch.cdist(weights, weights, p=2)
        return torch.argsort(dmat, dim=1)[:, :T]

    def _get_k_candidates(self) -> torch.Tensor:
        k_grid_cfg = get_b12_downstream_k_grid_config(self.cfg)
        key = (
            tuple(float(v) for v in k_grid_cfg["dx_range"]),
            tuple(float(v) for v in k_grid_cfg["dy_range"]),
            tuple(float(v) for v in k_grid_cfg["dtheta_deg_range"]),
            float(k_grid_cfg["dx_step"]),
            float(k_grid_cfg["dy_step"]),
            float(k_grid_cfg["dtheta_step_deg"]),
            self.device,
            self.dtype,
        )
        if self._k_candidates_cache is None or self._k_candidates_cache_key != key:
            self._k_candidates_cache = build_k_candidate_grid(
                dx_range=k_grid_cfg["dx_range"],
                dy_range=k_grid_cfg["dy_range"],
                dtheta_deg_range=k_grid_cfg["dtheta_deg_range"],
                dx_step=float(k_grid_cfg["dx_step"]),
                dy_step=float(k_grid_cfg["dy_step"]),
                dtheta_step_deg=float(k_grid_cfg["dtheta_step_deg"]),
                device=self.device,
                dtype=self.dtype,
            )
            self._k_candidates_cache_key = key
        return self._k_candidates_cache

    def _decision_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lb = torch.tensor(
            [
                float(self.moead_cfg.b1_dx_range[0]),
                float(self.moead_cfg.b1_dy_range[0]),
                math.radians(float(self.moead_cfg.b1_dtheta_range_deg[0])),
                float(self.moead_cfg.b2_dx_range[0]),
                float(self.moead_cfg.b2_dy_range[0]),
                math.radians(float(self.moead_cfg.b2_dtheta_range_deg[0])),
            ],
            dtype=torch.float64,
        )
        ub = torch.tensor(
            [
                float(self.moead_cfg.b1_dx_range[1]),
                float(self.moead_cfg.b1_dy_range[1]),
                math.radians(float(self.moead_cfg.b1_dtheta_range_deg[1])),
                float(self.moead_cfg.b2_dx_range[1]),
                float(self.moead_cfg.b2_dy_range[1]),
                math.radians(float(self.moead_cfg.b2_dtheta_range_deg[1])),
            ],
            dtype=torch.float64,
        )
        return lb, ub

    def _sample_initial_population_batch(self, P: int, W: int) -> torch.Tensor:
        lb, ub = self._decision_bounds()
        rnd = torch.rand((P, W, 6), generator=self.rng, dtype=torch.float64)
        x = lb.view(1, 1, 6) + (ub - lb).view(1, 1, 6) * rnd
        return self._quantize_decision(x)

    def _sample_decision_part(self, part: str, n: int) -> torch.Tensor:
        if n <= 0:
            return torch.empty((0, 3), dtype=torch.float64)

        lb, ub = self._decision_bounds()
        if part == "b1":
            cols = slice(0, 3)
        elif part == "b2":
            cols = slice(3, 6)
        else:
            raise ValueError(f"Unsupported decision part: {part}")

        rnd = torch.rand((n, 3), generator=self.rng, dtype=torch.float64)
        x_part = lb[cols].view(1, 3) + (ub[cols] - lb[cols]).view(1, 3) * rnd

        x_full = lb.view(1, 6).expand(n, 6).clone()
        x_full[:, cols] = x_part
        return self._quantize_decision(x_full)[:, cols].contiguous()

    def _sample_b1_feasible_pool(
        self,
        evaluator: B12PrefixEvaluator,
        prefix_ctx: B12PrefixContext,
        W: int,
        *,
        prefix_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_list: List[torch.Tensor] = []
        block_d_list: List[torch.Tensor] = []

        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))

        for rd in range(1, max_rounds + 1):
            need = W - sum(int(x.shape[0]) for x in x_list)
            if need <= 0:
                break

            cand = self._sample_decision_part("b1", batch_size)
            pb = evaluator._prefix_batch(batch_size)
            out = target_b1_forced_batch_rad(
                pb["block_u_batch"],
                pb["block_d_after_a3_batch"],
                prefix_ctx.degrees,
                pb["r_z_org_batch"],
                pb["multi_standards_batch"],
                pb["a1_out"],
                self.cfg,
                int(self.eval_cfg.h1),
                int(self.eval_cfg.h2),
                int(self.eval_cfg.h3),
                forced_err_batch=cand,
                predictor=self.predictor_vertical,
                debug=False,
            )

            ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
            if ok.numel() == 0:
                continue

            perm = torch.randperm(int(ok.numel()), generator=self.rng)
            pick = ok[perm[: min(need, int(ok.numel()))]]
            x_list.append(cand[pick].detach().cpu().clone())
            block_d_list.append(out["block_d_batch"][pick.to(out["block_d_batch"].device)].detach().cpu().clone())

        got = sum(int(x.shape[0]) for x in x_list)
        if got < W:
            pool = getattr(prefix_ctx, "traditional_pool_b1", None)
            if pool is not None:
                pool = torch.as_tensor(pool, dtype=torch.float64).detach().cpu()
                if pool.ndim == 1:
                    pool = pool.reshape(1, 3)
                if pool.ndim == 2 and pool.shape[1] == 3:
                    finite = torch.isfinite(pool).all(dim=1)
                    if bool(finite.any().item()):
                        cand = self._sample_decision_part("b1", int(finite.sum().item()))
                        cand[:] = pool[finite].clone()
                        cand = self._quantize_decision(torch.cat([cand, torch.zeros_like(cand)], dim=1))[:, 0:3]
                        C = int(cand.shape[0])
                        pb = evaluator._prefix_batch(C)
                        out = target_b1_forced_batch_rad(
                            pb["block_u_batch"],
                            pb["block_d_after_a3_batch"],
                            prefix_ctx.degrees,
                            pb["r_z_org_batch"],
                            pb["multi_standards_batch"],
                            pb["a1_out"],
                            self.cfg,
                            int(self.eval_cfg.h1),
                            int(self.eval_cfg.h2),
                            int(self.eval_cfg.h3),
                            forced_err_batch=cand,
                            predictor=self.predictor_vertical,
                            debug=False,
                        )
                        ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
                        if ok.numel() > 0:
                            need = W - got
                            take = min(need, int(ok.numel()))
                            pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:take]]
                            x_list.append(cand[pick].detach().cpu().clone())
                            block_d_list.append(out["block_d_batch"][pick.to(out["block_d_batch"].device)].detach().cpu().clone())

        if sum(int(x.shape[0]) for x in x_list) == 0:
            raise RuntimeError(
                f"Could not collect any feasible B1 initial candidates for prefix={prefix_idx} after "
                f"{max_rounds} rounds x {batch_size} samples."
            )

        return torch.cat(x_list, dim=0)[:W].contiguous(), torch.cat(block_d_list, dim=0)[:W].contiguous()

    def _sample_b2_feasible_pool(
        self,
        evaluator: B12PrefixEvaluator,
        prefix_ctx: B12PrefixContext,
        W: int,
        *,
        prefix_idx: int,
    ) -> torch.Tensor:
        x_list: List[torch.Tensor] = []

        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))

        for _rd in range(1, max_rounds + 1):
            need = W - sum(int(x.shape[0]) for x in x_list)
            if need <= 0:
                break

            cand = self._sample_decision_part("b2", batch_size)
            pb = evaluator._prefix_batch(batch_size)
            out = target_b2_forced_batch_rad(
                pb["block_u_batch"],
                pb["block_d_after_a3_batch"],
                prefix_ctx.degrees,
                pb["r_z_org_batch"],
                pb["multi_standards_batch"],
                pb["a3_out"],
                self.cfg,
                int(self.eval_cfg.h1),
                int(self.eval_cfg.h2),
                int(self.eval_cfg.h3),
                forced_err_batch=cand,
                predictor=self.predictor_vertical,
                debug=False,
            )

            ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
            if ok.numel() == 0:
                continue

            perm = torch.randperm(int(ok.numel()), generator=self.rng)
            pick = ok[perm[: min(need, int(ok.numel()))]]
            x_list.append(cand[pick].detach().cpu().clone())

        got = sum(int(x.shape[0]) for x in x_list)
        if got < W:
            pool = getattr(prefix_ctx, "traditional_pool_b2", None)
            if pool is not None:
                pool = torch.as_tensor(pool, dtype=torch.float64).detach().cpu()
                if pool.ndim == 1:
                    pool = pool.reshape(1, 3)
                if pool.ndim == 2 and pool.shape[1] == 3:
                    finite = torch.isfinite(pool).all(dim=1)
                    if bool(finite.any().item()):
                        cand_part = pool[finite].clone()
                        full = torch.zeros((int(cand_part.shape[0]), 6), dtype=torch.float64)
                        full[:, 3:6] = cand_part
                        seed_cand = self._quantize_decision(full)[:, 3:6]
                        C = int(seed_cand.shape[0])
                        pb = evaluator._prefix_batch(C)
                        out = target_b2_forced_batch_rad(
                            pb["block_u_batch"],
                            pb["block_d_after_a3_batch"],
                            prefix_ctx.degrees,
                            pb["r_z_org_batch"],
                            pb["multi_standards_batch"],
                            pb["a3_out"],
                            self.cfg,
                            int(self.eval_cfg.h1),
                            int(self.eval_cfg.h2),
                            int(self.eval_cfg.h3),
                            forced_err_batch=seed_cand.to(device=self.device, dtype=self.dtype),
                            predictor=self.predictor_vertical,
                            debug=False,
                        )
                        ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
                        if ok.numel() > 0:
                            need = W - got
                            take = min(need, int(ok.numel()))
                            pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:take]]
                            x_list.append(seed_cand[pick].detach().cpu().clone())

        if sum(int(x.shape[0]) for x in x_list) == 0:
            raise RuntimeError(
                f"Could not collect any feasible B2 initial candidates for prefix={prefix_idx} after "
                f"{max_rounds} rounds x {batch_size} samples."
            )

        return torch.cat(x_list, dim=0)[:W].contiguous()

    def _sample_separate_feasible_initial_population(
        self,
        prefix_list: List[B12PrefixContext],
        W: int,
    ) -> torch.Tensor:
        pop_list: List[torch.Tensor] = []
        keep_indices: List[int] = []
        self._last_init_keep = None

        for p, prefix_ctx in enumerate(prefix_list):
            evaluator = B12PrefixEvaluator(
                self.cfg,
                prefix_ctx,
                eval_cfg=self.eval_cfg,
                predictor_vertical=self.predictor_vertical,
                predictor_inclined=self.predictor_inclined,
                device=self.device,
                dtype=self.dtype,
                debug=False,
            )

            try:
                b1_x, _b1_block_d = self._sample_b1_feasible_pool(evaluator, prefix_ctx, W, prefix_idx=p)
                b2_x = self._sample_b2_feasible_pool(evaluator, prefix_ctx, W, prefix_idx=p)
            except RuntimeError:
                continue

            n1 = int(b1_x.shape[0])
            n2 = int(b2_x.shape[0])
            total = n1 * n2
            if n1 == 0 or n2 == 0 or total <= 0:
                continue

            if total >= W:
                flat_idx = torch.randperm(total, generator=self.rng)[:W]
            else:
                flat_idx = torch.randint(0, total, (W,), generator=self.rng)

            b1_idx = flat_idx // n2
            b2_idx = flat_idx % n2

            x = torch.zeros((W, 6), dtype=torch.float64)
            x[:, 0:3] = b1_x[b1_idx]
            x[:, 3:6] = b2_x[b2_idx]
            pop_list.append(self._quantize_decision(x))
            keep_indices.append(p)

        if len(pop_list) == 0:
            raise RuntimeError("Could not collect feasible B12 initial population for any prefixes.")
        if len(keep_indices) != len(prefix_list):
            self._last_init_keep = torch.tensor(keep_indices, dtype=torch.long)
        return torch.stack(pop_list, dim=0).contiguous()

    def _validate_b12_seed_feasibility(
        self,
        prefix_ctx: B12PrefixContext,
        seed6_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Return B1/B2 forced-assembly feasibility for candidate seed decisions."""
        seed6_batch = torch.as_tensor(seed6_batch, dtype=torch.float64)
        if seed6_batch.ndim != 2 or int(seed6_batch.shape[1]) != 6:
            raise ValueError(f"B12 seed batch must have shape (N,6), got {tuple(seed6_batch.shape)}")

        N = int(seed6_batch.shape[0])
        if N == 0:
            return torch.empty((0,), dtype=torch.bool)

        evaluator = B12PrefixEvaluator(
            self.cfg,
            prefix_ctx,
            eval_cfg=self.eval_cfg,
            predictor_vertical=self.predictor_vertical,
            predictor_inclined=self.predictor_inclined,
            device=self.device,
            dtype=self.dtype,
            debug=False,
        )
        pb = evaluator._prefix_batch(N)
        forced = seed6_batch.to(device=self.device, dtype=self.dtype)

        b1_out = target_b1_forced_batch_rad(
            pb["block_u_batch"],
            pb["block_d_after_a3_batch"],
            prefix_ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a1_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=forced[:, 0:3],
            predictor=self.predictor_vertical,
            debug=False,
        )

        b2_out = target_b2_forced_batch_rad(
            pb["block_u_batch"],
            b1_out["block_d_batch"],
            prefix_ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a3_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=forced[:, 3:6],
            predictor=self.predictor_vertical,
            debug=False,
        )
        return (b1_out["mask_success"] & b2_out["mask_success"]).detach().cpu()

    def _inject_prefix_seeds_into_population(
        self,
        pop: torch.Tensor,
        prefix_list: List[B12PrefixContext],
    ) -> torch.Tensor:
        """Inject each prefix's min_offset B1/B2 decision into its initial population."""

        if pop.ndim != 3 or pop.shape[-1] != 6:
            raise ValueError(f"B12 initial population must have shape (P,W,6), got {tuple(pop.shape)}")
        P, W, _ = pop.shape
        if P != len(prefix_list):
            raise ValueError(f"population prefix count {P} does not match prefix_list length {len(prefix_list)}")
        if W <= 0:
            return pop

        lb, ub = self._decision_bounds()
        out = pop.clone()

        for p, prefix_ctx in enumerate(prefix_list):
            seed_b1 = getattr(prefix_ctx, "forced_err_b1", None)
            seed_b2 = getattr(prefix_ctx, "forced_err_b2", None)
            if seed_b1 is None or seed_b2 is None:
                continue

            seed_b1 = torch.as_tensor(seed_b1, dtype=torch.float64).detach().cpu()
            seed_b2 = torch.as_tensor(seed_b2, dtype=torch.float64).detach().cpu()
            if seed_b1.ndim == 1:
                seed_b1 = seed_b1.reshape(1, 3)
            if seed_b2.ndim == 1:
                seed_b2 = seed_b2.reshape(1, 3)
            if seed_b1.ndim != 2 or seed_b2.ndim != 2 or seed_b1.shape[1] != 3 or seed_b2.shape[1] != 3:
                continue

            slot = 0
            n_pair = min(int(seed_b1.shape[0]), int(seed_b2.shape[0]))
            valid_seeds: List[torch.Tensor] = []
            for j in range(n_pair):
                if len(valid_seeds) >= W:
                    break
                if not bool(torch.isfinite(seed_b1[j]).all().item()) or not bool(torch.isfinite(seed_b2[j]).all().item()):
                    continue
                seed = torch.cat([seed_b1[j], seed_b2[j]], dim=0).contiguous()
                tol = 1e-12
                if not bool(((seed >= (lb - tol)) & (seed <= (ub + tol))).all().item()):
                    continue
                seed = self._quantize_decision(seed)
                valid_seeds.append(seed)

            if len(valid_seeds) == 0:
                continue

            seed_batch = torch.stack(valid_seeds, dim=0).contiguous()
            feasible = self._validate_b12_seed_feasibility(prefix_ctx, seed_batch)
            for j in range(int(seed_batch.shape[0])):
                if slot >= W:
                    break
                if not bool(feasible[j].item()):
                    continue
                out[p, slot, :] = seed_batch[j]
                slot += 1

        return out

    def _make_initial_population(self, prefix_list: List[B12PrefixContext], W: int) -> torch.Tensor:
        self._last_init_keep = None
        mode = str(getattr(self.moead_cfg, "init_mode", "separate_feasible"))
        if mode == "uniform":
            pop = self._sample_initial_population_batch(len(prefix_list), W)
        elif mode == "separate_feasible":
            try:
                pop = self._sample_separate_feasible_initial_population(prefix_list, W)
            except RuntimeError:
                if bool(getattr(self.moead_cfg, "init_feasible_strict", True)):
                    raise
                pop = self._sample_initial_population_batch(len(prefix_list), W)
        else:
            raise ValueError(f"Unsupported B12 initial population mode: {mode}")
        inject_prefix_list = prefix_list
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            inject_prefix_list = [prefix_list[int(i)] for i in init_keep.detach().cpu().tolist()]
        return self._inject_prefix_seeds_into_population(pop, inject_prefix_list)

    @staticmethod
    def _repair(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        return torch.max(torch.min(x, ub), lb)

    def _quantize_decision(self, x: torch.Tensor) -> torch.Tensor:
        """
        Snap decision variables to engineering precision.

        Translation variables use cfg.decision_step_xy directly. Rotation
        variables are stored internally as radians, but quantized in degrees so
        the configured precision is readable and consistent with input ranges.
        """
        q = x.clone()

        xy_step = float(self.moead_cfg.decision_step_xy)
        if xy_step > 0:
            q[..., 0] = torch.round(q[..., 0] / xy_step) * xy_step
            q[..., 1] = torch.round(q[..., 1] / xy_step) * xy_step
            q[..., 3] = torch.round(q[..., 3] / xy_step) * xy_step
            q[..., 4] = torch.round(q[..., 4] / xy_step) * xy_step

        theta_step_deg = float(self.moead_cfg.decision_step_theta_deg)
        if theta_step_deg > 0:
            theta_deg = torch.rad2deg(q[..., [2, 5]])
            theta_deg = torch.round(theta_deg / theta_step_deg) * theta_step_deg
            q[..., [2, 5]] = torch.deg2rad(theta_deg)

        lb, ub = self._decision_bounds()
        view_shape = (1,) * (q.ndim - 1) + (6,)
        return self._repair(q, lb.view(view_shape), ub.view(view_shape))

    _polynomial_mutation_scalar = operators._polynomial_mutation_scalar

    _de_crossover_prefix_batch = operators._de_crossover_prefix_batch

    @staticmethod
    def _scalar_max_tchebycheff(obj: torch.Tensor, weight: torch.Tensor, z: torch.Tensor) -> float:
        """Larger is better. z is the per-prefix max ideal point."""
        w = weight.clone()
        w = torch.where(w < 1e-12, torch.full_like(w, 1e-12), w)
        val = torch.max(w * torch.abs(z - obj))
        return -float(val.item())

    _dominates_max = staticmethod(archive._dominates_max)

    @staticmethod
    def _archive_objective(cand: Dict[str, Any]) -> torch.Tensor:
        return cand["G"]

    @staticmethod
    def _archive_key(cand: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
        x = cand["x"]
        theta_b1_deg = float(torch.rad2deg(x[2]).item())
        theta_b2_deg = float(torch.rad2deg(x[5]).item())
        return (
            round(float(x[0]), 4),
            round(float(x[1]), 4),
            round(theta_b1_deg, 3),
            round(float(x[3]), 4),
            round(float(x[4]), 4),
            round(theta_b2_deg, 3),
        )

    _update_archive_batch = archive._update_archive_batch

    _update_archive = archive._update_archive

    @staticmethod
    def _make_candidate(x: torch.Tensor, feasible: bool, G: torch.Tensor, raw: Dict[str, torch.Tensor], local_idx: int) -> Dict[str, Any]:
        out = {
            "feasible": bool(feasible),
            "x": x.detach().cpu().clone(),
            "dx_b1": float(x[0].item()),
            "dy_b1": float(x[1].item()),
            "dtheta_b1": float(x[2].item()),
            "dtheta_b1_deg": float(torch.rad2deg(x[2]).item()),
            "dx_b2": float(x[3].item()),
            "dy_b2": float(x[4].item()),
            "dtheta_b2": float(x[5].item()),
            "dtheta_b2_deg": float(torch.rad2deg(x[5]).item()),
            "G": G.detach().cpu().clone(),
            "obj1_count_score": float(G[0].item()),
            "obj2_hole_offset_score": float(G[1].item()),
            "obj3_relative_error_score": float(G[2].item()),
        }

        for key, val in raw.items():
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            one = val[local_idx].detach().cpu()
            if one.numel() == 1:
                out[key] = float(one.item()) if one.dtype.is_floating_point else int(one.item())

        return out

    def _prefix_subbatch(self, prefix_list: List[B12PrefixContext], N: int) -> Dict[str, Any]:
        Q = len(prefix_list)
        if Q <= 0:
            raise ValueError("prefix_list is empty")
        if N <= 0:
            raise ValueError("N must be > 0")

        device = self.device
        dtype = self.dtype

        def stack_attr(name: str) -> torch.Tensor:
            return torch.stack(
                [getattr(ctx, name).to(device=device, dtype=dtype) for ctx in prefix_list],
                dim=0,
            ).contiguous()

        block_u = stack_attr("block_u").repeat_interleave(N, dim=0)
        block_d = stack_attr("block_d_after_a3").repeat_interleave(N, dim=0)
        r_z_org = stack_attr("r_z_org").repeat_interleave(N, dim=0)
        Rz_A1 = stack_attr("Rz_A1").repeat_interleave(N, dim=0)
        Rz_A3 = stack_attr("Rz_A3").repeat_interleave(N, dim=0)

        multi_keys = list(prefix_list[0].multi_standards.keys())
        multi = {
            k: torch.stack(
                [ctx.multi_standards[k].to(device=device, dtype=dtype) for ctx in prefix_list],
                dim=0,
            )
            .contiguous()
            .repeat_interleave(N, dim=0)
            for k in multi_keys
        }

        gl1 = torch.stack(
            [ctx.global_errors_left["l1"].to(device=device, dtype=dtype) for ctx in prefix_list],
            dim=0,
        ).repeat_interleave(N, dim=0)
        gr1 = torch.stack(
            [ctx.global_errors_right["r1"].to(device=device, dtype=dtype) for ctx in prefix_list],
            dim=0,
        ).repeat_interleave(N, dim=0)

        V_l1 = torch.einsum("nij,nj->ni", Rz_A1, multi["l1"])
        V_r1 = torch.einsum("nij,nj->ni", Rz_A3, multi["r1"])

        a1_out = {
            "global_errors_left_batch": {"l1": gl1.contiguous()},
            "V_l1_batch": V_l1.contiguous(),
            "Rz_A1_batch": Rz_A1.contiguous(),
        }
        a3_out = {
            "global_errors_right_batch": {"r1": gr1.contiguous()},
            "V_r1_batch": V_r1.contiguous(),
            "Rz_A3_batch": Rz_A3.contiguous(),
        }

        return {
            "block_u_batch": block_u.contiguous(),
            "block_d_after_a3_batch": block_d.contiguous(),
            "r_z_org_batch": r_z_org.contiguous(),
            "multi_standards_batch": multi,
            "Rz_A1_batch": Rz_A1.contiguous(),
            "Rz_A3_batch": Rz_A3.contiguous(),
            "a1_out": a1_out,
            "a3_out": a3_out,
        }

    @staticmethod
    def _block_u_next_from_b12(block_d_after_b12: torch.Tensor, cfg) -> torch.Tensor:
        block_u_next = block_d_after_b12.clone()
        block_u_next[:, :, 2] += float(getattr(cfg, "ring_width", 1500.0))
        return block_u_next

    def _evaluate_population_subbatch(
        self,
        prefix_list: List[B12PrefixContext],
        X: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Vectorized evaluation for a prefix subchunk.

        X has shape (Q,N,6). The evaluator flattens it to (Q*N,6), so the
        existing assembly/count kernels see one normal candidate batch.
        """
        profile = getattr(self, "_profile_eval", None)
        do_profile = isinstance(profile, dict)
        workload = getattr(self, "_workload_eval", None)
        collect_workload = isinstance(workload, dict)
        t_total0 = self._profile_now() if do_profile else 0.0
        Q, N, D = X.shape
        if D != 6:
            raise ValueError(f"X must have trailing dimension 6, got {D}")

        M = Q * N
        pb = self._prefix_subbatch(prefix_list, N)
        forced = X.to(device=self.device, dtype=self.dtype).reshape(M, 6).contiguous()

        t_self0 = self._profile_now() if do_profile else 0.0
        b1_out = target_b1_forced_batch_rad(
            pb["block_u_batch"],
            pb["block_d_after_a3_batch"],
            prefix_list[0].degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a1_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=forced[:, 0:3],
            predictor=self.predictor_vertical,
            debug=False,
        )

        b2_out = target_b2_forced_batch_rad(
            pb["block_u_batch"],
            b1_out["block_d_batch"],
            prefix_list[0].degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a3_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=forced[:, 3:6],
            predictor=self.predictor_vertical,
            debug=False,
        )
        t_self1 = self._profile_now() if do_profile else t_self0

        feasible_flat = b1_out["mask_success"] & b2_out["mask_success"]
        if collect_workload:
            self_predictor_input = int(M) * 2
            self_predictor_pass = int(b1_out["mask_nn"].sum().item() + b2_out["mask_nn"].sum().item())
            self_ring_pass = int(b1_out["mask_success"].sum().item() + b2_out["mask_success"].sum().item())
            workload["eval_candidates"] += int(M)
            workload["self_predictor_input"] += self_predictor_input
            workload["self_predictor_pass"] += self_predictor_pass
            workload["self_ring_check_total"] += self_predictor_pass
            workload["self_ring_pass"] += self_ring_pass
        G_flat = torch.full(
            (M, 3),
            float(self.moead_cfg.invalid_obj),
            device=self.device,
            dtype=self.dtype,
        )

        zero_counts = torch.zeros((M,), device=self.device, dtype=torch.int64)
        raw: Dict[str, torch.Tensor] = {
            "k_count": zero_counts.clone(),
            "a1_count": zero_counts.clone(),
            "b2_count": zero_counts.clone(),
            "count_score": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "b1_hole_offset_sum": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "b2_hole_offset_sum": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "hole_offset_sum": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "b1_relative_error_norm": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "b2_relative_error_norm": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
            "relative_error_sum": torch.full((M,), float("nan"), device=self.device, dtype=self.dtype),
        }

        valid_idx = torch.nonzero(feasible_flat, as_tuple=False).flatten()
        t_k_count0 = t_k_count1 = self._profile_now() if do_profile else 0.0
        t_next_count0 = t_next_count1 = t_k_count1
        if valid_idx.numel() > 0:
            idx = valid_idx
            t_k_count0 = self._profile_now() if do_profile else 0.0
            k_details = count_k_feasible_batch_from_fixed_b12_contexts(
                block_u_batch=pb["block_u_batch"][idx],
                block_d_before_k_batch=b2_out["block_d_batch"][idx],
                degrees=prefix_list[0].degrees,
                multi_standards_batch={k: v[idx] for k, v in pb["multi_standards_batch"].items()},
                r_z_org_batch=pb["r_z_org_batch"][idx],
                Rz_A1_batch=pb["Rz_A1_batch"][idx],
                Rz_B1_batch=b1_out["Rz_B1_batch"][idx],
                Rz_A3_batch=pb["Rz_A3_batch"][idx],
                Rz_B2_batch=b2_out["Rz_B2_batch"][idx],
                p_l2_u_batch=b1_out["p_l2_u_batch"][idx],
                p_l2_d_batch=b1_out["p_l2_d_batch"][idx],
                p_r2_u_batch=b2_out["p_r2_u_batch"][idx],
                p_r2_d_batch=b2_out["p_r2_d_batch"][idx],
                b1_ud_batch=b1_out["b1_ud_batch"][idx],
                b2_ud_batch=b2_out["b2_ud_batch"][idx],
                cfg=self.cfg,
                h1=int(self.eval_cfg.h1),
                h2=int(self.eval_cfg.h2),
                h3=int(self.eval_cfg.h3),
                predictor=self.predictor_inclined,
                k_candidates=self._get_k_candidates(),
                k_chunk=int(self.eval_cfg.k_chunk),
                return_details=bool(do_profile or collect_workload),
                profile_timing=bool(do_profile),
                debug=False,
            )
            if isinstance(k_details, dict):
                k_count = k_details["count"]
            else:
                k_count = k_details
            t_k_count1 = self._profile_now() if do_profile else t_k_count0
            if do_profile and isinstance(k_details, dict):
                profile["k_geom_u10_time"] += float(k_details.get("profile_geom_u10_time", 0.0))
                profile["k_post_geom_time"] += float(k_details.get("profile_post_geom_time", 0.0))
            if collect_workload and isinstance(k_details, dict):
                k_seed_input = int(k_details.get("seed_predictor_input_total", 0))
                k_post_input = int(k_details.get("post_predictor_input_total", 0))
                workload["k_predictor_input"] += k_seed_input + k_post_input
                workload["k_predictor_pass"] += int(k_details.get("seed_predictor_pass_total", 0)) + int(
                    k_details.get("post_predictor_pass_total", 0)
                )
                workload["k_seed_predictor_input"] += k_seed_input
                workload["k_post_predictor_input"] += k_post_input
                workload["k_ring_check_total"] += int(k_details.get("u10_check_total", 0))
                workload["k_ring_pass"] += int(k_details.get("u10_pass_total", 0))
                workload["k_final_pass"] += int(k_details.get("final_pass_total", 0))

            block_u_next = self._block_u_next_from_b12(b2_out["block_d_batch"][idx], self.cfg)
            t_next_count0 = self._profile_now() if do_profile else 0.0
            a1_details = count_a1_rigid_feasible_batch_triangle_rhs(
                block_u_next,
                self.cfg,
                h1=int(self.eval_cfg.h1),
                h2=int(self.eval_cfg.h2),
                h3=int(self.eval_cfg.h3),
                return_details=True,
                pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
                theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
                prepared_grid=self.prepared_grid_next_a1,
                debug=False,
            )
            b2_details = count_b2_rigid_feasible_batch_triangle_rhs(
                block_u_next,
                self.cfg,
                h1=int(self.eval_cfg.h1),
                h2=int(self.eval_cfg.h2),
                h3=int(self.eval_cfg.h3),
                return_details=True,
                pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
                theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
                prepared_grid=self.prepared_grid_next_b2,
                debug=False,
            )
            a1_count = a1_details["count"]
            b2_count = b2_details["count"]
            t_next_count1 = self._profile_now() if do_profile else t_next_count0
            if collect_workload:
                next_cases = int(valid_idx.numel()) * (
                    int(a1_details["n_total_cases"].item()) + int(b2_details["n_total_cases"].item())
                )
                workload["next_ring_check_total"] += next_cases
                workload["next_ring_pass"] += int(a1_count.sum().item() + b2_count.sum().item())

            count_score = compute_b12_count_score(
                k_count,
                a1_count,
                b2_count,
                dtype=self.dtype,
            )
            downstream_ok = (k_count > 0) & (a1_count > 0) & (b2_count > 0)
            objective_idx = idx[downstream_ok]
            feasible_flat[idx[~downstream_ok]] = False
            b1_hole_offset_sum = b1_out["score_batch"][idx]
            b2_hole_offset_sum = b2_out["score_batch"][idx]
            hole_offset_sum = b1_hole_offset_sum + b2_hole_offset_sum
            b1_relative_error_norm = torch.linalg.norm(
                b1_out["global_err_l2_batch"][idx, :2], dim=1
            )
            b2_relative_error_norm = torch.linalg.norm(
                b2_out["global_err_r2_batch"][idx, :2], dim=1
            )
            relative_error_sum = b1_relative_error_norm + b2_relative_error_norm

            G_flat[objective_idx, 0] = count_score[downstream_ok]
            hole_ref = float(self.eval_cfg.hole_offset_ref)
            rel_ref = float(self.eval_cfg.relative_error_ref)
            if hole_ref <= 0:
                raise ValueError("eval_cfg.hole_offset_ref must be > 0")
            if rel_ref <= 0:
                raise ValueError("eval_cfg.relative_error_ref must be > 0")
            G_flat[objective_idx, 1] = torch.clamp(
                1.0 - hole_offset_sum[downstream_ok] / hole_ref, min=-1.0, max=1.0
            )
            G_flat[objective_idx, 2] = torch.clamp(
                1.0 - relative_error_sum[downstream_ok] / rel_ref, min=-1.0, max=1.0
            )

            raw["k_count"][idx] = k_count
            raw["a1_count"][idx] = a1_count
            raw["b2_count"][idx] = b2_count
            raw["count_score"][idx] = count_score
            raw["b1_hole_offset_sum"][idx] = b1_hole_offset_sum
            raw["b2_hole_offset_sum"][idx] = b2_hole_offset_sum
            raw["hole_offset_sum"][idx] = hole_offset_sum
            raw["b1_relative_error_norm"][idx] = b1_relative_error_norm
            raw["b2_relative_error_norm"][idx] = b2_relative_error_norm
            raw["relative_error_sum"][idx] = relative_error_sum

        feasible = feasible_flat.view(Q, N).detach().cpu()
        G = G_flat.view(Q, N, 3).detach().cpu().to(torch.float64)
        raw_cpu = {
            k: v.view(Q, N).detach().cpu()
            for k, v in raw.items()
            if isinstance(v, torch.Tensor)
        }
        raw_list = [
            {k: v[q].contiguous() for k, v in raw_cpu.items()}
            for q in range(Q)
        ]

        if do_profile:
            t_total1 = self._profile_now()
            profile["candidates"] += int(M)
            profile["self_success"] += int(valid_idx.numel())
            profile["self_time"] += float(t_self1 - t_self0)
            profile["k_count_time"] += float(t_k_count1 - t_k_count0)
            profile["next_count_time"] += float(t_next_count1 - t_next_count0)
            profile["total_eval_time"] += float(t_total1 - t_total0)

        return feasible, G, raw_list

    def _evaluate_population(
        self,
        prefix_list: List[B12PrefixContext],
        X: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Evaluate X with shape (P,N,6), returning feasible/G/raw per prefix."""
        P, N, D = X.shape
        if D != 6:
            raise ValueError(f"X must have trailing dimension 6, got {D}")

        feasible = torch.zeros((P, N), dtype=torch.bool)
        G = torch.full((P, N, 3), float(self.moead_cfg.invalid_obj), dtype=torch.float64)
        raw_list: List[Dict[str, torch.Tensor]] = []

        subchunk_size = max(1, int(getattr(self.moead_cfg, "eval_prefix_subchunk_size", 1)))
        for s in range(0, P, subchunk_size):
            e = min(s + subchunk_size, P)
            sub_feasible, sub_G, sub_raw_list = self._evaluate_population_subbatch(
                prefix_list[s:e],
                X[s:e],
            )
            feasible[s:e] = sub_feasible
            G[s:e] = sub_G
            raw_list.extend(sub_raw_list)

        return feasible, G, raw_list

    _pick_preference_best = selection._pick_preference_best

    @torch.no_grad()
    def optimize_prefix_batch(
        self,
        prefix_list: List[B12PrefixContext],
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_cpu: torch.Tensor,
    ) -> Dict[str, Any]:
        """Run synchronized independent MOEA/D for a list of prefix states."""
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
        self._profile_eval = None
        if bool(getattr(self.moead_cfg, "enable_profile", False)):
            self._profile_eval = {
                "candidates": 0,
                "self_success": 0,
                "self_time": 0.0,
                "k_count_time": 0.0,
                "k_geom_u10_time": 0.0,
                "k_post_geom_time": 0.0,
                "next_count_time": 0.0,
                "total_eval_time": 0.0,
            }
        self._workload_eval = None
        if bool(getattr(self.moead_cfg, "enable_profile", False)):
            self._workload_eval = {
                "eval_candidates": 0,
                "self_predictor_input": 0,
                "self_predictor_pass": 0,
                "self_ring_check_total": 0,
                "self_ring_pass": 0,
                "k_predictor_input": 0,
                "k_predictor_pass": 0,
                "k_seed_predictor_input": 0,
                "k_post_predictor_input": 0,
                "k_ring_check_total": 0,
                "k_ring_pass": 0,
                "k_final_pass": 0,
                "next_predictor_input": 0,
                "next_ring_check_total": 0,
                "next_ring_pass": 0,
            }

        pop = self._make_initial_population(prefix_list, W)
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            input_indices = [int(i) for i in init_keep.detach().cpu().tolist()]
            prefix_list = [prefix_list[i] for i in input_indices]
            init_keep_cpu = init_keep.detach().cpu()
            final_select_weights_cpu = final_select_weights_cpu[init_keep_cpu].contiguous()
            previous_ring_offset_factor_cpu = previous_ring_offset_factor_cpu[init_keep_cpu].contiguous()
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

        history_batch: List[List[Dict[str, Any]]] = [[] for _ in range(P)]
        update_mode = str(getattr(self.moead_cfg, "update_mode", "batch_compete"))
        if update_mode not in {"sequential", "batch_compete"}:
            raise ValueError(f"Unsupported B12 MOEA/D update_mode: {update_mode}")

        for gen in range(Gens):
            if update_mode == "sequential":
                for i in range(W):
                    child_x = self._de_crossover_prefix_batch(pop, i)  # (P,6)
                    child_feas, child_G, child_raw_list = self._evaluate_population(
                        prefix_list,
                        child_x.view(P, 1, 6),
                    )
                    child_feas = child_feas[:, 0]
                    child_G = child_G[:, 0, :]

                    for p in range(P):
                        if not bool(child_feas[p].item()):
                            continue

                        z[p] = torch.maximum(z[p], child_G[p])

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

                        cand = self._make_candidate(child_x[p], True, child_G[p], child_raw_list[p], 0)
                        archive_batch[p] = self._update_archive(archive_batch[p], cand)
            else:
                child_pop = torch.stack(
                    [self._de_crossover_prefix_batch(pop, i) for i in range(W)],
                    dim=1,
                )  # (P,W,6)
                child_feas, child_G, child_raw_list = self._evaluate_population(prefix_list, child_pop)

                for p in range(P):
                    if bool(child_feas[p].any().item()):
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

                        cand = self._make_candidate(child_pop[p, i], True, child_G[p, i], child_raw_list[p], i)
                        generation_candidates.append(cand)

                        accepted_for_child = 0
                        for j in self.neighbors[i].tolist():
                            g_old = self._scalar_max_tchebycheff(G_raw[p, j], self.weights[j], z[p])
                            g_new = self._scalar_max_tchebycheff(child_G[p, i], self.weights[j], z[p])

                            if g_new >= g_old:
                                candidate_by_slot[j].append((g_new, i))
                                accepted_for_child += 1

                                if nr_limit is not None and accepted_for_child >= nr_limit:
                                    break

                    archive_batch[p] = self._update_archive_batch(archive_batch[p], generation_candidates)

                    for j, slot_candidates in enumerate(candidate_by_slot):
                        if len(slot_candidates) == 0:
                            continue

                        best_score, best_i = max(slot_candidates, key=lambda item: item[0])
                        g_old = self._scalar_max_tchebycheff(G_raw[p, j], self.weights[j], z[p])
                        if best_score >= g_old:
                            next_pop[p, j] = child_pop[p, best_i].clone()
                            next_G[p, j] = child_G[p, best_i].clone()
                            next_feasible[p, j] = True

                pop = next_pop
                G_raw = next_G
                feasible = next_feasible

            for p in range(P):
                pref, _, _, _ = self._pick_preference_best(archive_batch[p], final_select_weights_cpu[p])
                history_batch[p].append(
                    {
                        "gen": gen + 1,
                        "archive_size": len(archive_batch[p]),
                        "preference_obj1": None if pref is None else float(pref["obj1_count_score"]),
                        "preference_obj2": None if pref is None else float(pref["obj2_hole_offset_score"]),
                        "preference_obj3": None if pref is None else float(pref["obj3_relative_error_score"]),
                    }
                )

            progress_every = max(1, int(getattr(self.moead_cfg, "progress_every", 1)))
            if self.debug and ((gen + 1) % progress_every == 0 or gen + 1 == Gens):
                msg = f"[B12 BATCH MOEAD] gen={gen + 1:03d}/{Gens}"
                msg += " " + " ".join(f"p{p}:archive={len(archive_batch[p])}" for p in range(P))
                print(msg)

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
                "[B12 PROFILE] "
                f"candidates={profile['candidates']} "
                f"self_success={profile['self_success']} "
                f"total={profile['total_eval_time']:.3f}s "
                f"self={profile['self_time']:.3f}s "
                f"k_count={profile['k_count_time']:.3f}s "
                f"k_geom_u10={profile['k_geom_u10_time']:.3f}s "
                f"k_post_geom={profile['k_post_geom_time']:.3f}s "
                f"next_count={profile['next_count_time']:.3f}s",
                flush=True,
            )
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
        prefix_input: Union[B12PrefixContext, B12PrefixCollectionResult, Sequence[B12PrefixContext]],
        *,
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_batch: torch.Tensor,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Optimize one prefix state or many prefix states.

        Returns
        -------
        out_by_idx[index] = {
            "archive": list,
            "representatives": {"preference_best": ...},
            "history": list,
            "success": bool,
        }
        """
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
            return "Could not collect" in msg and ("initial" in msg or "B12 initial population" in msg)

        for s in range(0, len(prefix_all), batch_size):
            e = min(s + batch_size, len(prefix_all))
            batch = prefix_all[s:e]
            preference_cpu = torch.cat(
                (previous_ring_offset_factor_batch[s:e, None], final_select_weights_batch[s:e]), dim=1
            ).detach().to(device="cpu", dtype=torch.float64).contiguous()
            semantic_weights_cpu = preference_cpu[:, 1:4].contiguous()
            stage_weights_cpu = map_semantic_weights_to_objectives(
                semantic_weights_cpu,
                weight_semantics=OTHER_FINAL_WEIGHT_SEMANTICS,
                objective_semantics=B12PrefixEvaluator.FINAL_SELECT_OBJECTIVE_SEMANTICS,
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
                print(f"[B12 PREFIX POOL] optimized prefix={s}:{e}/{len(prefix_all)}")

        return out_by_idx


def choose_b12_representative(reps: Dict[str, Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    return reps.get("preference_best")
