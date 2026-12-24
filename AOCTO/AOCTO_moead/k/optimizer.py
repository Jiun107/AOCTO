"""Optimize the K segment with batched MOEA/D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import math
import time
import torch

from AOCTO_moead.core import archive, operators
from AOCTO_moead.dynamic_weights import (
    OTHER_FINAL_WEIGHT_SEMANTICS,
    map_semantic_weights_to_objectives,
)

from AOCTO_moead.k.prefix import KPrefixCollectionResult
from AOCTO_moead.k.objectives import KPrefixBatchEvaluator, KPrefixEvalConfig


@dataclass
class KMOEADPrefixBatchConfig:
    """Search bounds, population settings and variation parameters for K."""

    n_gen: int = 40

    # Divide the three-objective weight simplex into weight_h intervals per edge.
    weight_h: int = 6

    neighbor_size: int = 5

    # Differential evolution scale and crossover probability.
    de_F: float = 0.5
    de_CR: float = 0.9

    # Polynomial mutation probability and distribution index.
    pm: float = 0.2
    eta_m: float = 20.0

    seed: Optional[int] = 42

    nr: Optional[int] = 2

    # Translations are in mm. Angular bounds are in degrees.
    dx_range: Tuple[float, float] = (0.0, 2.0)
    dy_range: Tuple[float, float] = (-1.6, 1.6)
    dtheta_range_deg: Tuple[float, float] = (-1.0, 1.0)

    invalid_obj: float = -1e12

    eval_batch_size: int = 32

    # Number of assembly states evaluated together during population scoring.
    eval_prefix_chunk_size: int = 20

    prefix_batch_size: int = 20

    # "feasible" screens candidates for each state. "uniform" samples directly.
    init_mode: str = "feasible"
    init_sample_batch_size: int = 4096
    init_max_rounds: int = 100
    init_feasible_strict: bool = True
    inject_seed_require_feasible: bool = True

    # Quantize translations in mm and rotations in degrees.
    decision_step_xy: float = 1e-4
    decision_step_theta_deg: float = 1e-3

    cache_decimals_xy: int = 4
    cache_decimals_theta_deg: int = 3

    # Base hole indices for the next-ring B1 feasibility check.
    h1: int = 2
    h2: int = 3
    h3: int = 4
    enable_profile: bool = False


class MOEADKPrefixBatchOptimizer:
    """Optimize K poses and maintain a separate Pareto archive for each assembly state."""

    def __init__(
        self,
        cfg,
        moead_cfg: KMOEADPrefixBatchConfig,
        *,
        device=None,
        dtype=torch.float64,
        predictor_inclined=None,
        debug: bool = False,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cfg = cfg
        self.moead_cfg = moead_cfg
        self.device = torch.device(device)
        check_device = self.device
        if check_device.type == "cuda" and check_device.index is None:
            check_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.dtype = dtype
        if predictor_inclined is None:
            raise RuntimeError("MOEADKPrefixBatchOptimizer requires predictor_inclined; got None")
        if not hasattr(predictor_inclined, "predict_mask"):
            raise TypeError("predictor_inclined must provide predict_mask(dx, dy, dtheta)")
        predictor_device = torch.device(getattr(predictor_inclined, "device", "cpu"))
        if predictor_device != check_device:
            raise RuntimeError(
                f"predictor_inclined device must match optimizer device: "
                f"predictor_device={predictor_device}, optimizer_device={check_device}"
            )
        if predictor_device.type != "cuda":
            raise RuntimeError(f"predictor_inclined must be on CUDA, got {predictor_device}")
        self.predictor_inclined = predictor_inclined
        self.debug = debug

        self.rng = torch.Generator(device="cpu")

        if self.moead_cfg.seed is None:

            self.used_seed = int(self.rng.seed())
        else:
            self.used_seed = int(self.moead_cfg.seed)
            self.rng.manual_seed(self.used_seed)

        self.weights = self._build_weights(self.moead_cfg.weight_h)
        self.neighbors = self._build_neighbors(self.weights, self.moead_cfg.neighbor_size)

    @staticmethod
    def _build_weights(h: int) -> torch.Tensor:
        """Generate triples of nonnegative weights that sum to one on a grid of spacing 1/h."""
        if h < 1:
            raise ValueError("Weight grid parameter h must be at least 1.")

        ws = []
        for i in range(h + 1):
            for j in range(h + 1 - i):
                k = h - i - j
                ws.append([i / h, j / h, k / h])
        return torch.tensor(ws, dtype=torch.float64)

    @staticmethod
    def _build_neighbors(weights: torch.Tensor, T: int) -> torch.Tensor:
        dmat = torch.cdist(weights, weights, p=2)
        return torch.argsort(dmat, dim=1)[:, :T]

    def _decision_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lb = torch.tensor(
            [
                float(self.moead_cfg.dx_range[0]),
                float(self.moead_cfg.dy_range[0]),
                math.radians(float(self.moead_cfg.dtheta_range_deg[0])),
            ],
            dtype=torch.float64,
        )
        ub = torch.tensor(
            [
                float(self.moead_cfg.dx_range[1]),
                float(self.moead_cfg.dy_range[1]),
                math.radians(float(self.moead_cfg.dtheta_range_deg[1])),
            ],
            dtype=torch.float64,
        )
        return lb, ub

    def _sample_initial_population_batch(self, P: int, W: int) -> torch.Tensor:
        """Sample K poses within the decision bounds and quantize them to the configured steps."""
        lb, ub = self._decision_bounds()
        rnd = torch.rand((P, W, 3), generator=self.rng, dtype=torch.float64)
        x = lb.view(1, 1, 3) + (ub - lb).view(1, 1, 3) * rnd
        return self._quantize_decision(x)

    @staticmethod
    def _repair(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        lb = lb.to(device=x.device, dtype=x.dtype)
        ub = ub.to(device=x.device, dtype=x.dtype)
        return torch.max(torch.min(x, ub), lb)

    def _quantize_decision(self, x: torch.Tensor) -> torch.Tensor:
        """Snap K decision variables to the same engineering precision as B12."""
        q = x.clone()

        xy_step = float(self.moead_cfg.decision_step_xy)
        if xy_step > 0:
            q[..., 0] = torch.round(q[..., 0] / xy_step) * xy_step
            q[..., 1] = torch.round(q[..., 1] / xy_step) * xy_step

        theta_step_deg = float(self.moead_cfg.decision_step_theta_deg)
        if theta_step_deg > 0:
            theta_deg = torch.rad2deg(q[..., 2])
            theta_deg = torch.round(theta_deg / theta_step_deg) * theta_step_deg
            q[..., 2] = torch.deg2rad(theta_deg)

        lb, ub = self._decision_bounds()
        view_shape = (1,) * (q.ndim - 1) + (3,)
        return self._repair(q, lb.view(view_shape), ub.view(view_shape))

    def _inject_seed_batch_into_population(
        self,
        pop: torch.Tensor,
        seed_batch: Optional[torch.Tensor],
        *,
        evaluator: Optional[KPrefixBatchEvaluator] = None,
        require_feasible: bool = True,
    ) -> torch.Tensor:
        """Insert traditional assembly solutions into the initial K populations."""

        if seed_batch is None:
            return pop
        if pop.ndim != 3 or pop.shape[-1] != 3:
            raise ValueError(
                f"K initial population must have shape (P,W,3), got {tuple(pop.shape)}"
            )

        P, W, _ = pop.shape
        if W <= 0:
            return pop
        if require_feasible and evaluator is None:
            raise ValueError("K seed injection requires evaluator when require_feasible=True")

        seed = torch.as_tensor(seed_batch, dtype=torch.float64, device=pop.device)
        if seed.ndim == 2:
            seed = seed[:, None, :]
        if seed.ndim != 3 or seed.shape[2] != 3:
            raise ValueError(
                f"K seed_batch must have shape (P,3) or (P,S,3), got {tuple(seed.shape)}"
            )
        if int(seed.shape[0]) != P:
            raise ValueError(
                f"K seed_batch prefix count {int(seed.shape[0])} does not match population prefix count {P}"
            )

        lb, ub = self._decision_bounds()
        lb = lb.to(device=pop.device, dtype=pop.dtype)
        ub = ub.to(device=pop.device, dtype=pop.dtype)

        out = pop.clone()
        finite = torch.isfinite(seed).all(dim=2)

        for p in range(P):
            slot = 0
            row = seed[p]
            finite_row = finite[p]
            if not bool(finite_row.any().item()):
                continue

            cand = row[finite_row].to(dtype=pop.dtype)
            cand = self._quantize_decision(self._repair(cand, lb.view(1, 3), ub.view(1, 3)))

            if require_feasible:
                p_idx = torch.full((int(cand.shape[0]),), p, dtype=torch.long)
                checked = evaluator.evaluate_x_selected(p_idx, cand)
                feasible = checked["feasible"].detach().to(device="cpu", dtype=torch.bool)
                ok = torch.nonzero(feasible, as_tuple=False).flatten()
            else:
                ok = torch.arange(int(cand.shape[0]), dtype=torch.long)

            for idx_tensor in ok:
                if slot >= W:
                    break
                idx = int(idx_tensor.item())
                out[p, slot, :] = cand[idx]
                slot += 1
        return out

    def _sample_feasible_initial_population_batch(
        self,
        evaluator: KPrefixBatchEvaluator,
        P: int,
        W: int,
        seed_batch: Optional[torch.Tensor] = None,
        traditional_pool_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample K candidates in rounds and collect feasible poses for each assembly state."""

        self._last_init_keep = None
        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))
        pop = torch.zeros((P, W, 3), dtype=torch.float64)
        filled = torch.zeros((P,), dtype=torch.long)

        for _ in range(1, max_rounds + 1):
            active = torch.nonzero(filled < W, as_tuple=False).flatten()
            if active.numel() == 0:
                break

            M = int(active.numel())
            cand = self._sample_initial_population_batch(M, batch_size)
            p_idx = active.repeat_interleave(batch_size)
            x = cand.reshape(M * batch_size, 3)
            out = evaluator.evaluate_x_selected(p_idx, x)
            feasible = out["feasible"].detach().cpu().view(M, batch_size)
            cand_view = cand.view(M, batch_size, 3)

            for local_i in range(M):
                global_p = int(active[local_i].item())
                need = W - int(filled[global_p].item())
                if need <= 0:
                    continue
                ok_cols = torch.nonzero(feasible[local_i], as_tuple=False).flatten()
                if ok_cols.numel() == 0:
                    continue

                take = ok_cols[:need]
                start = int(filled[global_p].item())
                end = start + int(take.numel())
                pop[global_p, start:end, :] = cand_view[local_i, take, :]
                filled[global_p] = end

        if traditional_pool_batch is not None and not bool((filled >= W).all().item()):
            seed = torch.as_tensor(traditional_pool_batch, dtype=pop.dtype, device=pop.device)
            if seed.ndim == 2:
                seed = seed[:, None, :]
            if seed.ndim == 3 and seed.shape[0] == P and seed.shape[2] == 3:
                active = torch.nonzero(filled < W, as_tuple=False).flatten()
                for p_tensor in active:
                    p = int(p_tensor.item())
                    row = seed[p]
                    finite = torch.isfinite(row).all(dim=1)
                    if not bool(finite.any().item()):
                        continue
                    cand = row[finite].clone()
                    lb, ub = self._decision_bounds()
                    cand = self._quantize_decision(self._repair(cand, lb.view(1, 3), ub.view(1, 3)))
                    p_idx = torch.full((int(cand.shape[0]),), p, dtype=torch.long)
                    out = evaluator.evaluate_x_selected(p_idx, cand)
                    feasible = out["feasible"].detach().cpu()
                    ok = torch.nonzero(feasible, as_tuple=False).flatten()
                    if ok.numel() == 0:
                        continue
                    need = W - int(filled[p].item())
                    if ok.numel() >= need:
                        pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:need]]
                    else:
                        pick = ok[torch.randint(0, int(ok.numel()), (need,), generator=self.rng)]
                    start = int(filled[p].item())
                    end = start + int(pick.numel())
                    pop[p, start:end, :] = cand[pick]
                    filled[p] = end

        if not bool((filled >= W).all().item()):
            keep = torch.nonzero(filled >= W, as_tuple=False).flatten()
            if keep.numel() > 0:
                self._last_init_keep = keep
                return pop[keep].contiguous()
            raise RuntimeError(
                f"Could not collect feasible K candidates for all {P} prefixes; "
                f"filled {int(filled.sum().item())}/{P * W} after "
                f"{max_rounds} rounds x {batch_size} samples. "
                "Increase init_sample_batch_size/init_max_rounds or widen K ranges."
            )

        return pop.contiguous()

    def _make_initial_population(
        self,
        evaluator: KPrefixBatchEvaluator,
        P: int,
        W: int,
        seed_batch: Optional[torch.Tensor],
        traditional_pool_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._last_init_keep = None
        mode = str(getattr(self.moead_cfg, "init_mode", "feasible"))
        if mode == "uniform":
            pop = self._sample_initial_population_batch(P, W)
        elif mode == "feasible":
            try:
                pop = self._sample_feasible_initial_population_batch(
                    evaluator, P, W, seed_batch, traditional_pool_batch
                )
            except RuntimeError:
                if bool(getattr(self.moead_cfg, "init_feasible_strict", True)):
                    raise
                pop = self._sample_initial_population_batch(P, W)
        else:
            raise ValueError(f"Unknown K init_mode={mode!r}; expected 'feasible' or 'uniform'.")
        init_keep = getattr(self, "_last_init_keep", None)
        seed_evaluator = evaluator
        if init_keep is not None and seed_batch is not None:
            seed_batch = seed_batch[init_keep]
            seed_prefix_indices = [
                evaluator.prefix_indices[int(i)] for i in init_keep.detach().cpu().tolist()
            ]
            seed_evaluator = KPrefixBatchEvaluator(
                evaluator.cfg,
                evaluator.eval_cfg,
                evaluator.prefix_pool,
                prefix_indices=seed_prefix_indices,
                predictor_inclined=evaluator.predictor_inclined,
                device=evaluator.device,
                dtype=evaluator.dtype,
                debug=False,
            )
        return self._inject_seed_batch_into_population(
            pop,
            seed_batch,
            evaluator=seed_evaluator,
            require_feasible=bool(getattr(self.moead_cfg, "inject_seed_require_feasible", True)),
        )

    _polynomial_mutation_scalar = operators._polynomial_mutation_scalar

    def _de_crossover_prefix_batch(self, pop: torch.Tensor, i: int) -> torch.Tensor:
        """Generate offspring by differential evolution within each assembly state."""
        P, W, _ = pop.shape
        lb, ub = self._decision_bounds()

        nb = self.neighbors[i].tolist()
        cand = [j for j in nb if j != i]
        if len(cand) < 3:
            cand = [j for j in range(W) if j != i]

        child_batch = torch.zeros((P, 3), dtype=torch.float64)

        for p in range(P):
            perm = torch.randperm(len(cand), generator=self.rng).tolist()
            r1, r2, r3 = cand[perm[0]], cand[perm[1]], cand[perm[2]]

            x_i = pop[p, i].clone()
            x1 = pop[p, r1].clone()
            x2 = pop[p, r2].clone()
            x3 = pop[p, r3].clone()

            mutant = x1 + self.moead_cfg.de_F * (x2 - x3)

            child = x_i.clone()
            j_rand = int(torch.randint(0, 3, (1,), generator=self.rng).item())
            for j in range(3):
                if (
                    float(torch.rand(1, generator=self.rng).item()) < self.moead_cfg.de_CR
                    or j == j_rand
                ):
                    child[j] = mutant[j]

            for j in range(3):
                if float(torch.rand(1, generator=self.rng).item()) < self.moead_cfg.pm:
                    child[j] = self._polynomial_mutation_scalar(
                        child[j],
                        lb[j],
                        ub[j],
                        self.moead_cfg.eta_m,
                    )

            child_batch[p] = self._quantize_decision(self._repair(child, lb, ub))

        return child_batch

    @staticmethod
    def _tchebycheff(obj: torch.Tensor, weight: torch.Tensor, z: torch.Tensor) -> float:
        w = weight.clone()
        w = torch.where(w < 1e-12, torch.full_like(w, 1e-12), w)
        val = torch.max(w * torch.abs(z - obj))
        return -float(val.item())

    @staticmethod
    def _dominates_raw(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        """Check whether a is at least as good in all three scores and better in at least one."""
        better_or_equal = (
            float(a["obj1_raw"]) >= float(b["obj1_raw"])
            and float(a["obj2_raw"]) >= float(b["obj2_raw"])
            and float(a["obj3_raw"]) >= float(b["obj3_raw"])
        )
        strictly_better = (
            float(a["obj1_raw"]) > float(b["obj1_raw"])
            or float(a["obj2_raw"]) > float(b["obj2_raw"])
            or float(a["obj3_raw"]) > float(b["obj3_raw"])
        )
        return bool(better_or_equal and strictly_better)

    @staticmethod
    def _archive_objective(cand: Dict[str, Any]) -> Tuple[float, float, float]:
        return (
            float(cand["obj1_raw"]),
            float(cand["obj2_raw"]),
            float(cand["obj3_raw"]),
        )

    def _archive_key(self, cand: Dict[str, Any]) -> Tuple[float, float, float]:
        return (
            round(float(cand["dx_k"]), self.moead_cfg.cache_decimals_xy),
            round(float(cand["dy_k"]), self.moead_cfg.cache_decimals_xy),
            round(
                float(cand["dtheta_k_deg"]),
                self.moead_cfg.cache_decimals_theta_deg,
            ),
        )

    _update_archive_batch = archive._update_archive_batch

    def _update_archive(
        self,
        archive: List[Dict[str, Any]],
        cand: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if not cand.get("feasible", False):
            return archive

        new_archive = []
        dominated = False

        for s in archive:
            if self._dominates_raw(s, cand):
                dominated = True
                new_archive.append(s)
            elif self._dominates_raw(cand, s):
                continue
            else:
                new_archive.append(s)

        if not dominated:
            new_archive.append(cand)

        dedup = []
        seen = set()
        for s in new_archive:
            key = self._archive_key(s)
            if key not in seen:
                seen.add(key)
                dedup.append(s)

        return dedup

    def _make_candidate(
        self,
        x: torch.Tensor,
        feasible: bool,
        F_raw: torch.Tensor,
        F_score: torch.Tensor,
        next_count: int,
        side_offset_sum: float,
        ring_offset_sum: float,
    ) -> Dict[str, Any]:
        obj1_raw = float(F_raw[0].item())
        obj2_raw = float(F_raw[1].item())
        obj3_raw = float(F_raw[2].item())
        return {
            "feasible": bool(feasible),
            "dx_k": float(x[0].item()),
            "dy_k": float(x[1].item()),
            "dtheta_k": float(x[2].item()),
            "dtheta_k_deg": float(torch.rad2deg(x[2]).item()),
            "obj1_raw": obj1_raw,
            "obj2_raw": obj2_raw,
            "obj3_raw": obj3_raw,
            "next_b1_count": int(next_count),
            "count_score": obj1_raw,
            "side_offset_sum": float(side_offset_sum),
            "relative_error_score": obj2_raw,
            "ring_offset_sum": float(ring_offset_sum),
            "hole_offset_score": obj3_raw,
            "obj_score": F_score.detach().cpu().clone(),
        }

    def _pick_weighted_preference_best(
        self, archive: List[Dict[str, Any]], weights: torch.Tensor
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[torch.Tensor], Optional[float]]:
        if len(archive) == 0:
            return None, None, None, None
        if weights.shape != (3,) or weights.device.type != "cpu":
            raise ValueError("K preference weights must be a CPU tensor with shape (3,)")

        w1, w2, w3 = [float(v) for v in weights]
        wsum = w1 + w2 + w3
        if wsum <= 0:
            raise ValueError("The sum of the three weights must be positive.")
        w1, w2, w3 = w1 / wsum, w2 / wsum, w3 / wsum

        obj1_vals = [float(s["obj1_raw"]) for s in archive]
        obj2_vals = [float(s["obj2_raw"]) for s in archive]
        obj3_vals = [float(s["obj3_raw"]) for s in archive]

        obj1_min, obj1_max = min(obj1_vals), max(obj1_vals)
        obj2_min, obj2_max = min(obj2_vals), max(obj2_vals)
        obj3_min, obj3_max = min(obj3_vals), max(obj3_vals)
        eps = 1e-12

        def norm_max_better(v: float, vmin: float, vmax: float) -> float:
            if abs(vmax - vmin) < eps:
                return 1.0
            return (v - vmin) / (vmax - vmin)

        def score(s: Dict[str, Any]) -> float:
            s1 = norm_max_better(float(s["obj1_raw"]), obj1_min, obj1_max)
            s2 = norm_max_better(float(s["obj2_raw"]), obj2_min, obj2_max)
            s3 = norm_max_better(float(s["obj3_raw"]), obj3_min, obj3_max)
            return w1 * s1 + w2 * s2 + w3 * s3

        best_i = max(range(len(archive)), key=lambda i: score(archive[i]))
        best = archive[best_i]
        normalized = torch.tensor(
            [
                norm_max_better(float(best["obj1_raw"]), obj1_min, obj1_max),
                norm_max_better(float(best["obj2_raw"]), obj2_min, obj2_max),
                norm_max_better(float(best["obj3_raw"]), obj3_min, obj3_max),
            ],
            dtype=torch.float64,
        )
        return best, best_i, normalized, float(score(best))

    def _pick_representatives(
        self,
        archive: List[Dict[str, Any]],
        weights: Optional[torch.Tensor] = None,
        q: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if len(archive) == 0:
            return {
                "obj1_best": None,
                "obj2_best": None,
                "obj3_best": None,
                "balanced_best": None,
                "preference_best": None,
                "preference_best_archive_rank": None,
                "previous_ring_offset_factor_q": None,
                "final_select_weights": None,
                "preference_normalized_objectives": None,
                "preference_weighted_score": None,
            }
        if weights is None or q is None:
            raise ValueError("K dynamic preference weights and q are required")

        obj1_best = max(archive, key=lambda s: (s["obj1_raw"], s["obj2_raw"], s["obj3_raw"]))
        obj2_best = max(archive, key=lambda s: (s["obj2_raw"], s["obj1_raw"], s["obj3_raw"]))
        obj3_best = max(archive, key=lambda s: (s["obj3_raw"], s["obj1_raw"], s["obj2_raw"]))

        obj1_vals = [float(s["obj1_raw"]) for s in archive]
        obj2_vals = [float(s["obj2_raw"]) for s in archive]
        obj3_vals = [float(s["obj3_raw"]) for s in archive]

        obj1_min, obj1_max = min(obj1_vals), max(obj1_vals)
        obj2_min, obj2_max = min(obj2_vals), max(obj2_vals)
        obj3_min, obj3_max = min(obj3_vals), max(obj3_vals)
        eps = 1e-12

        def norm_max_better(v: float, vmin: float, vmax: float) -> float:
            if abs(vmax - vmin) < eps:
                return 1.0
            return (v - vmin) / (vmax - vmin)

        def balanced_score(s: Dict[str, Any]) -> float:
            s1 = norm_max_better(float(s["obj1_raw"]), obj1_min, obj1_max)
            s2 = norm_max_better(float(s["obj2_raw"]), obj2_min, obj2_max)
            s3 = norm_max_better(float(s["obj3_raw"]), obj3_min, obj3_max)
            return min(s1, s2, s3)

        def normalized_sum_score(s: Dict[str, Any]) -> float:
            s1 = norm_max_better(float(s["obj1_raw"]), obj1_min, obj1_max)
            s2 = norm_max_better(float(s["obj2_raw"]), obj2_min, obj2_max)
            s3 = norm_max_better(float(s["obj3_raw"]), obj3_min, obj3_max)
            return s1 + s2 + s3

        balanced_best = max(
            archive,
            key=lambda s: (
                balanced_score(s),
                normalized_sum_score(s),
            ),
        )
        preference_best, preference_rank, preference_norm, preference_score = (
            self._pick_weighted_preference_best(archive, weights)
        )

        return {
            "obj1_best": obj1_best,
            "obj2_best": obj2_best,
            "obj3_best": obj3_best,
            "balanced_best": balanced_best,
            "preference_best": preference_best,
            "preference_best_archive_rank": preference_rank,
            "previous_ring_offset_factor_q": float(q.item()),
            "final_select_weights": weights.clone(),
            "preference_normalized_objectives": preference_norm,
            "preference_weighted_score": preference_score,
        }

    @torch.no_grad()
    def optimize_prefix_indices(
        self,
        prefix_pool: KPrefixCollectionResult,
        prefix_indices: List[int],
        *,
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_cpu: torch.Tensor,
        seed_batch: Optional[torch.Tensor] = None,
        traditional_pool_batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Optimize the selected assembly states together, keeping their populations separate."""
        enable_profile = bool(getattr(self.moead_cfg, "enable_profile", False))
        t_total0 = time.perf_counter() if enable_profile else 0.0
        eval_cfg = KPrefixEvalConfig(
            invalid_obj=float(self.moead_cfg.invalid_obj),
            eval_batch_size=int(self.moead_cfg.eval_batch_size),
            prefix_batch_size=int(self.moead_cfg.eval_prefix_chunk_size),
            h1=int(self.moead_cfg.h1),
            h2=int(self.moead_cfg.h2),
            h3=int(self.moead_cfg.h3),
        )

        evaluator = KPrefixBatchEvaluator(
            self.cfg,
            eval_cfg,
            prefix_pool,
            prefix_indices=prefix_indices,
            predictor_inclined=self.predictor_inclined,
            device=self.device,
            dtype=self.dtype,
            debug=False,
        )
        workload = {
            "eval_candidates": 0,
            "seed_predictor_input": 0,
            "seed_predictor_pass": 0,
            "u10_check_total": 0,
            "u10_pass": 0,
            "post_predictor_input": 0,
            "post_predictor_pass": 0,
            "next_ring_check_total": 0,
            "next_ring_pass": 0,
            "final_pass": 0,
        }
        evaluator._workload_eval = workload

        P = evaluator.P
        if (
            final_select_weights_batch.shape != (P, 3)
            or final_select_weights_batch.device.type != "cpu"
        ):
            raise ValueError(f"final_select_weights_batch must have shape ({P},3) on CPU")
        final_select_weights_cpu = final_select_weights_batch
        if (
            previous_ring_offset_factor_cpu.shape != (P,)
            or previous_ring_offset_factor_cpu.device.type != "cpu"
        ):
            raise ValueError(f"previous_ring_offset_factor_cpu must have shape ({P},) on CPU")
        W = int(self.weights.shape[0])
        G = int(self.moead_cfg.n_gen)

        input_indices = list(range(len(prefix_indices)))
        t_init0 = time.perf_counter() if enable_profile else 0.0
        pop = self._make_initial_population(evaluator, P, W, seed_batch, traditional_pool_batch)
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            input_indices = [int(i) for i in init_keep.detach().cpu().tolist()]
            prefix_indices = [prefix_indices[i] for i in input_indices]
            init_keep_cpu = init_keep.detach().cpu()
            final_select_weights_cpu = final_select_weights_cpu[init_keep_cpu].contiguous()
            previous_ring_offset_factor_cpu = previous_ring_offset_factor_cpu[
                init_keep_cpu
            ].contiguous()
            evaluator = KPrefixBatchEvaluator(
                self.cfg,
                eval_cfg,
                prefix_pool,
                prefix_indices=prefix_indices,
                predictor_inclined=self.predictor_inclined,
                device=self.device,
                dtype=self.dtype,
                debug=False,
            )
            evaluator._workload_eval = workload
            P = evaluator.P

        # Use the initial population scores to initialize each ideal point.
        init_eval = evaluator.evaluate_x_population_batch(pop)

        feasible = init_eval["feasible"].view(P, W)
        F_raw = init_eval["F_raw"].view(P, W, 3)
        F_score = init_eval["F_score"].view(P, W, 3)
        next_count = init_eval["next_b1_count"].view(P, W)
        side_offset_sum = init_eval["side_offset_sum"].view(P, W)
        ring_offset_sum = init_eval["ring_offset_sum"].view(P, W)

        z_batch = torch.max(F_score, dim=1).values

        archive_batch: List[List[Dict[str, Any]]] = [[] for _ in range(P)]
        for p in range(P):
            init_candidates: List[Dict[str, Any]] = []
            for i in range(W):
                if not bool(feasible[p, i].item()):
                    continue
                cand = self._make_candidate(
                    pop[p, i],
                    True,
                    F_raw[p, i],
                    F_score[p, i],
                    int(next_count[p, i].item()),
                    float(side_offset_sum[p, i]),
                    float(ring_offset_sum[p, i]),
                )
                init_candidates.append(cand)
            archive_batch[p] = self._update_archive_batch([], init_candidates)
        t_init1 = time.perf_counter() if enable_profile else t_init0

        history_batch: List[List[Dict[str, Any]]] = [[] for _ in range(P)]

        t_iter0 = time.perf_counter() if enable_profile else 0.0
        for gen in range(G):
            child_pop = torch.stack(
                [self._de_crossover_prefix_batch(pop, i) for i in range(W)],
                dim=1,
            )  # (P,W,3)
            child_eval = evaluator.evaluate_x_population_batch(child_pop)

            child_feas = child_eval["feasible"].view(P, W)
            child_F_raw = child_eval["F_raw"].view(P, W, 3)
            child_F_score = child_eval["F_score"].view(P, W, 3)
            child_count = child_eval["next_b1_count"].view(P, W)
            child_side_offset_sum = child_eval["side_offset_sum"].view(P, W)
            child_ring_offset_sum = child_eval["ring_offset_sum"].view(P, W)

            for p in range(P):
                if bool(child_feas[p].any().item()):
                    z_batch[p] = torch.maximum(
                        z_batch[p],
                        torch.max(child_F_score[p, child_feas[p]], dim=0).values,
                    )

            next_pop = pop.clone()
            next_F_raw = F_raw.clone()
            next_F_score = F_score.clone()
            next_feasible = feasible.clone()
            next_next_count = next_count.clone()
            nr_limit = None if self.moead_cfg.nr is None else max(0, int(self.moead_cfg.nr))

            for p in range(P):
                candidate_by_slot: List[List[Tuple[float, int]]] = [[] for _ in range(W)]
                generation_candidates: List[Dict[str, Any]] = []

                for i in range(W):
                    if not bool(child_feas[p, i].item()):
                        continue

                    cand = self._make_candidate(
                        child_pop[p, i],
                        True,
                        child_F_raw[p, i],
                        child_F_score[p, i],
                        int(child_count[p, i].item()),
                        float(child_side_offset_sum[p, i]),
                        float(child_ring_offset_sum[p, i]),
                    )
                    generation_candidates.append(cand)

                    accepted_for_child = 0
                    for j in self.neighbors[i].tolist():
                        g_old = self._tchebycheff(F_score[p, j], self.weights[j], z_batch[p])
                        g_new = self._tchebycheff(child_F_score[p, i], self.weights[j], z_batch[p])

                        if g_new >= g_old:
                            candidate_by_slot[j].append((g_new, i))
                            accepted_for_child += 1

                            if nr_limit is not None and accepted_for_child >= nr_limit:
                                break

                archive_batch[p] = self._update_archive_batch(
                    archive_batch[p], generation_candidates
                )

                for j, slot_candidates in enumerate(candidate_by_slot):
                    if len(slot_candidates) == 0:
                        continue

                    best_score, best_i = max(slot_candidates, key=lambda item: item[0])
                    g_old = self._tchebycheff(F_score[p, j], self.weights[j], z_batch[p])
                    if best_score >= g_old:
                        next_pop[p, j] = child_pop[p, best_i].clone()
                        next_F_raw[p, j] = child_F_raw[p, best_i].clone()
                        next_F_score[p, j] = child_F_score[p, best_i].clone()
                        next_feasible[p, j] = True
                        next_next_count[p, j] = child_count[p, best_i]

            pop = next_pop
            F_raw = next_F_raw
            F_score = next_F_score
            feasible = next_feasible
            next_count = next_next_count

            for p in range(P):
                current_best, _, _, current_best_val = self._pick_weighted_preference_best(
                    archive_batch[p], final_select_weights_cpu[p]
                )

                history_batch[p].append(
                    {
                        "gen": gen + 1,
                        "archive_size": len(archive_batch[p]),
                        "best_scalar_score": (
                            current_best_val if current_best is not None else -float("inf")
                        ),
                    }
                )

            progress_every = max(1, int(getattr(self.moead_cfg, "progress_every", 1)))
            if self.debug and ((gen + 1) % progress_every == 0 or gen + 1 == G):
                msg = f"[K BATCH MOEAD] gen={gen + 1:03d}/{G}"
                msg += " " + " ".join(f"p{p}:archive={len(archive_batch[p])}" for p in range(P))
                print(msg)
        t_iter1 = time.perf_counter() if enable_profile else t_iter0

        representatives_batch = [
            self._pick_representatives(
                archive_batch[p], final_select_weights_cpu[p], previous_ring_offset_factor_cpu[p]
            )
            for p in range(P)
        ]
        if enable_profile:
            t_total1 = time.perf_counter()
            print(
                "[K PROFILE] "
                f"total={float(t_total1 - t_total0):.3f}s "
                f"init={float(t_init1 - t_init0):.3f}s "
                f"iteration={float(t_iter1 - t_iter0):.3f}s",
                flush=True,
            )

        return {
            "prefix_indices": prefix_indices,
            "population": pop,
            "F_raw": F_raw,
            "F_score": F_score,
            "feasible": feasible,
            "next_b1_count": next_count,
            "archive_batch": archive_batch,
            "representatives_batch": representatives_batch,
            "history_batch": history_batch,
            "weights": self.weights,
            "neighbors": self.neighbors,
            "z_batch": z_batch,
            "input_indices": input_indices,
        }

    @torch.no_grad()
    def optimize_prefix_pool(
        self,
        prefix_pool: KPrefixCollectionResult,
        *,
        final_select_weights_batch: torch.Tensor,
        previous_ring_offset_factor_batch: torch.Tensor,
        seed_batch: Optional[torch.Tensor] = None,
        traditional_pool_batch: Optional[torch.Tensor] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Process the K assembly states in batches and collect their optimization results."""
        N = int(prefix_pool.n_collected)
        if final_select_weights_batch.shape != (N, 3):
            raise ValueError(f"final_select_weights_batch must have shape ({N},3)")
        if previous_ring_offset_factor_batch.shape != (N,):
            raise ValueError(f"previous_ring_offset_factor_batch must have shape ({N},)")
        if final_select_weights_batch.device != previous_ring_offset_factor_batch.device:
            raise ValueError("dynamic weight and q batches must be on the same device")
        if final_select_weights_batch.dtype != previous_ring_offset_factor_batch.dtype:
            raise ValueError("dynamic weight and q batches must have the same dtype")
        prefix_batch_size = max(1, int(self.moead_cfg.prefix_batch_size))
        if seed_batch is not None:
            seed_batch = torch.as_tensor(seed_batch, dtype=torch.float64)
            if seed_batch.ndim == 2:
                pass
            elif seed_batch.ndim == 3 and seed_batch.shape[2] == 3:
                pass
            else:
                raise ValueError(
                    f"K seed_batch must have shape (N,3) or (N,S,3), got {tuple(seed_batch.shape)}"
                )
            if int(seed_batch.shape[0]) != N:
                raise ValueError(
                    f"K seed_batch length {int(seed_batch.shape[0])} does not match prefix count {N}"
                )
        if traditional_pool_batch is not None:
            traditional_pool_batch = torch.as_tensor(traditional_pool_batch, dtype=torch.float64)
            if traditional_pool_batch.ndim == 2:
                pass
            elif traditional_pool_batch.ndim == 3 and traditional_pool_batch.shape[2] == 3:
                pass
            else:
                raise ValueError(
                    f"K traditional_pool_batch must have shape (N,3) or (N,S,3), got {tuple(traditional_pool_batch.shape)}"
                )
            if int(traditional_pool_batch.shape[0]) != N:
                raise ValueError(
                    f"K traditional_pool_batch length {int(traditional_pool_batch.shape[0])} does not match prefix count {N}"
                )

        out_by_idx: Dict[int, Dict[str, Any]] = {}

        def empty_failed_result(exc: RuntimeError) -> Dict[str, Any]:
            return {
                "archive": [],
                "representatives": self._pick_representatives([]),
                "history": [{"gen": 0, "archive_size": 0, "failed_reason": str(exc)}],
                "success": False,
            }

        def is_initial_population_failure(exc: RuntimeError) -> bool:
            msg = str(exc)
            return "Could not collect" in msg and (
                "initial" in msg or "feasible K candidates" in msg
            )

        for s in range(0, N, prefix_batch_size):
            e = min(s + prefix_batch_size, N)
            prefix_indices = list(range(s, e))
            preference_cpu = (
                torch.cat(
                    (previous_ring_offset_factor_batch[s:e, None], final_select_weights_batch[s:e]),
                    dim=1,
                )
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .contiguous()
            )
            semantic_weights_cpu = preference_cpu[:, 1:4].contiguous()
            stage_weights_cpu = map_semantic_weights_to_objectives(
                semantic_weights_cpu,
                weight_semantics=OTHER_FINAL_WEIGHT_SEMANTICS,
                objective_semantics=KPrefixBatchEvaluator.FINAL_SELECT_OBJECTIVE_SEMANTICS,
            )

            try:
                batch_out = self.optimize_prefix_indices(
                    prefix_pool,
                    prefix_indices,
                    final_select_weights_batch=stage_weights_cpu,
                    previous_ring_offset_factor_cpu=preference_cpu[:, 0].contiguous(),
                    seed_batch=None if seed_batch is None else seed_batch[s:e],
                    traditional_pool_batch=(
                        None if traditional_pool_batch is None else traditional_pool_batch[s:e]
                    ),
                )
            except RuntimeError as exc:
                if not is_initial_population_failure(exc):
                    raise
                for global_idx in prefix_indices:
                    out_by_idx[global_idx] = empty_failed_result(exc)
                continue

            for global_idx in prefix_indices:
                out_by_idx[global_idx] = empty_failed_result(
                    RuntimeError("initial_population_failed")
                )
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
                print(f"[K PREFIX POOL] optimized prefix={s}:{e}/{N}")

        return out_by_idx


def choose_k_representative(reps: Dict[str, Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Prefer the weighted solution, then the balanced solution, then individual objective winners."""
    return (
        reps.get("preference_best")
        or reps.get("balanced_best")
        or reps.get("obj3_best")
        or reps.get("obj1_best")
        or reps.get("obj2_best")
    )
