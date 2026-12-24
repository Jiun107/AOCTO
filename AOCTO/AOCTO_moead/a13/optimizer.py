from __future__ import annotations

"""
A1/A3 batch MOEA/D optimizer.

This optimizer mirrors the B1/B2 MOEA/D workflow: many prefix states can be
optimized in synchronized batches, while each prefix keeps an independent
population, ideal point and Pareto archive.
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

from assembly.a13 import target_a1_forced_batch_rad, target_a3_forced_batch_rad
from AOCTO_moead.a13.scoring import compute_a13_count_score
from tri_insertion.b12 import (
    count_b12_rigid_feasible_batch_for_a13_contexts,
    prepare_b12_rigid_search_grid,
)
from tri_insertion.a2 import (
    count_next_ring_a2_a3_rigid_feasible_batch,
    prepare_next_ring_rigid_search_grid,
)
from AOCTO_moead.a13.objectives import A13PrefixEvalConfig, A13PrefixEvaluator
from AOCTO_moead.a13.prefix import A13PrefixCollectionResult, A13PrefixContext


@dataclass
class A13MOEADConfig:
    """MOEA/D configuration for A1/A3 optimization."""

    n_gen: int = 20
    weight_h: int = 6
    neighbor_size: int = 5

    de_F: float = 0.7
    de_CR: float = 0.9
    pm: float = 0.3
    eta_m: float = 20.0
    nr: Optional[int] = 2

    seed: Optional[int] = 42

    a1_dx_range: Tuple[float, float] = (0.0, 2.0)
    a1_dy_range: Tuple[float, float] = (-1.6, 1.6)
    a1_dtheta_range_deg: Tuple[float, float] = (-1.0, 1.0)

    a3_dx_range: Tuple[float, float] = (0.0, 2.0)
    a3_dy_range: Tuple[float, float] = (-1.6, 1.6)
    a3_dtheta_range_deg: Tuple[float, float] = (-1.0, 1.0)

    invalid_obj: float = -1e12

    decision_step_xy: float = 1e-4
    decision_step_theta_deg: float = 1e-3

    prefix_batch_size: int = 20
    # Number of prefix states evaluated together inside one optimizer prefix
    # batch. Each prefix state still evaluates all of its subproblem candidates
    # together, so the evaluator batch size is eval_prefix_chunk_size * W.
    eval_prefix_chunk_size: int = 60

    # "batch_compete" generates one offspring per subproblem first, evaluates
    # them as a whole generation, then lets candidates compete for each
    # neighborhood slot. "sequential" keeps the classic immediate-update loop.
    update_mode: str = "batch_compete"

    # "separate_feasible" samples independent feasible A1/A3 pools against the
    # same post-A2 prefix state, then draws A13 candidates from their Cartesian
    # product. "uniform" samples direct 6D candidates and lets the evaluator
    # reject infeasible individuals.
    init_mode: str = "separate_feasible"
    init_sample_batch_size: int = 4096
    init_max_rounds: int = 100
    init_feasible_strict: bool = True
    enable_profile: bool = False


def _as_prefix_list(
    prefix_input: Union[A13PrefixContext, A13PrefixCollectionResult, Sequence[A13PrefixContext]],
) -> List[A13PrefixContext]:
    if isinstance(prefix_input, A13PrefixContext):
        return [prefix_input]
    if isinstance(prefix_input, A13PrefixCollectionResult):
        return list(prefix_input.prefix_list)
    return list(prefix_input)


class MOEADA13Optimizer:
    """Batch-synchronized independent MOEA/D optimizer for A1/A3 candidates."""

    def __init__(
        self,
        cfg,
        moead_cfg: Optional[A13MOEADConfig] = None,
        eval_cfg: Optional[A13PrefixEvalConfig] = None,
        *,
        device=None,
        dtype=torch.float64,
        predictor_vertical=None,
        debug: bool = False,
    ):
        if moead_cfg is None:
            moead_cfg = A13MOEADConfig()
        if eval_cfg is None:
            eval_cfg = A13PrefixEvalConfig(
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
            raise RuntimeError("MOEADA13Optimizer requires predictor_vertical; got None")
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
        self.debug = debug
        self.prepared_grid_b1 = prepare_b12_rigid_search_grid(
            side="b1",
            cfg=self.cfg,
            device=self.device,
            dtype=self.dtype,
        )
        self.prepared_grid_b2 = prepare_b12_rigid_search_grid(
            side="b2",
            cfg=self.cfg,
            device=self.device,
            dtype=self.dtype,
        )
        self.prepared_grid_next_a2 = prepare_next_ring_rigid_search_grid(
            kind="next_a2",
            cfg=self.cfg,
            device=self.device,
            dtype=self.dtype,
        )
        self.prepared_grid_next_a3 = prepare_next_ring_rigid_search_grid(
            kind="next_a3",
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

    def _decision_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lb = torch.tensor(
            [
                float(self.moead_cfg.a1_dx_range[0]),
                float(self.moead_cfg.a1_dy_range[0]),
                math.radians(float(self.moead_cfg.a1_dtheta_range_deg[0])),
                float(self.moead_cfg.a3_dx_range[0]),
                float(self.moead_cfg.a3_dy_range[0]),
                math.radians(float(self.moead_cfg.a3_dtheta_range_deg[0])),
            ],
            dtype=torch.float64,
        )
        ub = torch.tensor(
            [
                float(self.moead_cfg.a1_dx_range[1]),
                float(self.moead_cfg.a1_dy_range[1]),
                math.radians(float(self.moead_cfg.a1_dtheta_range_deg[1])),
                float(self.moead_cfg.a3_dx_range[1]),
                float(self.moead_cfg.a3_dy_range[1]),
                math.radians(float(self.moead_cfg.a3_dtheta_range_deg[1])),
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
        if part == "a1":
            cols = slice(0, 3)
        elif part == "a3":
            cols = slice(3, 6)
        else:
            raise ValueError(f"Unsupported decision part: {part}")

        rnd = torch.rand((n, 3), generator=self.rng, dtype=torch.float64)
        x_part = lb[cols].view(1, 3) + (ub[cols] - lb[cols]).view(1, 3) * rnd

        x_full = lb.view(1, 6).expand(n, 6).clone()
        x_full[:, cols] = x_part
        return self._quantize_decision(x_full)[:, cols].contiguous()

    def _sample_a1_feasible_pool(
        self,
        prefix_ctx: A13PrefixContext,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_list: List[torch.Tensor] = []
        block_d_list: List[torch.Tensor] = []

        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))

        for _ in range(1, max_rounds + 1):
            need = W - sum(int(x.shape[0]) for x in x_list)
            if need <= 0:
                break

            cand = self._sample_decision_part("a1", batch_size)

            block_u_batch = (
                prefix_ctx.block_u.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            block_d_batch = (
                prefix_ctx.block_d_after_a2.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            r_z_batch = (
                prefix_ctx.r_z_org.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            multi_batch = {
                k: v.to(device=self.device, dtype=self.dtype).unsqueeze(0).expand(batch_size, -1).clone()
                for k, v in prefix_ctx.multi_standards.items()
            }

            out = target_a1_forced_batch_rad(
                block_u_batch,
                block_d_batch,
                int(prefix_ctx.ring_num),
                prefix_ctx.degrees,
                r_z_batch,
                multi_batch,
                self.cfg,
                int(self.eval_cfg.h1),
                int(self.eval_cfg.h2),
                int(self.eval_cfg.h3),
                forced_err_batch=cand.to(device=self.device, dtype=self.dtype),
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
            pool = getattr(prefix_ctx, "traditional_pool_a1", None)
            if pool is not None:
                pool = torch.as_tensor(pool, dtype=torch.float64).detach().cpu()
                if pool.ndim == 1:
                    pool = pool.reshape(1, 3)
                if pool.ndim == 2 and pool.shape[1] == 3:
                    finite = torch.isfinite(pool).all(dim=1)
                    if bool(finite.any().item()):
                        full = torch.zeros((int(finite.sum().item()), 6), dtype=torch.float64)
                        full[:, 0:3] = pool[finite].clone()
                        cand = self._quantize_decision(full)[:, 0:3]
                        block_u_one = prefix_ctx.block_u.to(device=self.device, dtype=self.dtype)
                        block_d_one = prefix_ctx.block_d_after_a2.to(device=self.device, dtype=self.dtype)
                        r_z_one = prefix_ctx.r_z_org.to(device=self.device, dtype=self.dtype)
                        multi_one = {k: v.to(device=self.device, dtype=self.dtype) for k, v in prefix_ctx.multi_standards.items()}
                        C = int(cand.shape[0])
                        out = target_a1_forced_batch_rad(
                            block_u_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            block_d_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            int(prefix_ctx.ring_num),
                            prefix_ctx.degrees,
                            r_z_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            {k: v.unsqueeze(0).expand(C, -1).clone() for k, v in multi_one.items()},
                            self.cfg,
                            int(self.eval_cfg.h1),
                            int(self.eval_cfg.h2),
                            int(self.eval_cfg.h3),
                            forced_err_batch=cand.to(device=self.device, dtype=self.dtype),
                            predictor=self.predictor_vertical,
                            debug=False,
                        )
                        ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
                        if ok.numel() > 0:
                            need = W - got
                            pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:need]] if ok.numel() >= need else ok[torch.randint(0, int(ok.numel()), (need,), generator=self.rng)]
                            x_list.append(cand[pick].detach().cpu().clone())
                            block_d_list.append(out["block_d_batch"][pick.to(out["block_d_batch"].device)].detach().cpu().clone())

        if sum(int(x.shape[0]) for x in x_list) < W:
            raise RuntimeError(
                f"Could not collect {W} feasible A1 initial candidates after "
                f"{max_rounds} rounds x {batch_size} samples. "
                "Increase init_sample_batch_size/init_max_rounds or widen A1 ranges."
            )

        return torch.cat(x_list, dim=0)[:W].contiguous(), torch.cat(block_d_list, dim=0)[:W].contiguous()

    def _sample_a3_feasible_pool(
        self,
        prefix_ctx: A13PrefixContext,
        W: int,
    ) -> torch.Tensor:
        x_list: List[torch.Tensor] = []

        batch_size = max(1, int(self.moead_cfg.init_sample_batch_size))
        max_rounds = max(1, int(self.moead_cfg.init_max_rounds))

        for _ in range(1, max_rounds + 1):
            need = W - sum(int(x.shape[0]) for x in x_list)
            if need <= 0:
                break

            cand = self._sample_decision_part("a3", batch_size)

            block_u_batch = (
                prefix_ctx.block_u.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            block_d_batch = (
                prefix_ctx.block_d_after_a2.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            r_z_batch = (
                prefix_ctx.r_z_org.to(device=self.device, dtype=self.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
                .clone()
            )
            multi_batch = {
                k: v.to(device=self.device, dtype=self.dtype).unsqueeze(0).expand(batch_size, -1).clone()
                for k, v in prefix_ctx.multi_standards.items()
            }

            out = target_a3_forced_batch_rad(
                block_u_batch,
                block_d_batch,
                int(prefix_ctx.ring_num),
                prefix_ctx.degrees,
                r_z_batch,
                multi_batch,
                self.cfg,
                int(self.eval_cfg.h1),
                int(self.eval_cfg.h2),
                int(self.eval_cfg.h3),
                forced_err_batch=cand.to(device=self.device, dtype=self.dtype),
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
            pool = getattr(prefix_ctx, "traditional_pool_a3", None)
            if pool is not None:
                pool = torch.as_tensor(pool, dtype=torch.float64).detach().cpu()
                if pool.ndim == 1:
                    pool = pool.reshape(1, 3)
                if pool.ndim == 2 and pool.shape[1] == 3:
                    finite = torch.isfinite(pool).all(dim=1)
                    if bool(finite.any().item()):
                        full = torch.zeros((int(finite.sum().item()), 6), dtype=torch.float64)
                        full[:, 3:6] = pool[finite].clone()
                        cand = self._quantize_decision(full)[:, 3:6]
                        C = int(cand.shape[0])
                        block_u_one = prefix_ctx.block_u.to(device=self.device, dtype=self.dtype)
                        block_d_one = prefix_ctx.block_d_after_a2.to(device=self.device, dtype=self.dtype)
                        r_z_one = prefix_ctx.r_z_org.to(device=self.device, dtype=self.dtype)
                        multi_one = {
                            k: v.to(device=self.device, dtype=self.dtype)
                            for k, v in prefix_ctx.multi_standards.items()
                        }
                        out = target_a3_forced_batch_rad(
                            block_u_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            block_d_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            int(prefix_ctx.ring_num),
                            prefix_ctx.degrees,
                            r_z_one.unsqueeze(0).expand(C, -1, -1).clone(),
                            {k: v.unsqueeze(0).expand(C, -1).clone() for k, v in multi_one.items()},
                            self.cfg,
                            int(self.eval_cfg.h1),
                            int(self.eval_cfg.h2),
                            int(self.eval_cfg.h3),
                            forced_err_batch=cand.to(device=self.device, dtype=self.dtype),
                            predictor=self.predictor_vertical,
                            debug=False,
                        )
                        ok = torch.nonzero(out["mask_success"].detach().cpu(), as_tuple=False).flatten()
                        if ok.numel() > 0:
                            need = W - got
                            if ok.numel() >= need:
                                pick = ok[torch.randperm(int(ok.numel()), generator=self.rng)[:need]]
                            else:
                                pick = ok[torch.randint(0, int(ok.numel()), (need,), generator=self.rng)]
                            x_list.append(cand[pick].detach().cpu().clone())

        if sum(int(x.shape[0]) for x in x_list) < W:
            raise RuntimeError(
                f"Could not collect {W} feasible A3 initial candidates after "
                f"{max_rounds} rounds x {batch_size} samples. "
                "Increase init_sample_batch_size/init_max_rounds or widen A3 ranges."
            )

        return torch.cat(x_list, dim=0)[:W].contiguous()

    def _sample_separate_feasible_initial_population(
        self,
        prefix_list: List[A13PrefixContext],
        W: int,
    ) -> torch.Tensor:
        pop_list: List[torch.Tensor] = []
        keep_indices: List[int] = []
        self._last_init_keep = None

        for p, prefix_ctx in enumerate(prefix_list):
            try:
                a1_x, _ = self._sample_a1_feasible_pool(prefix_ctx, W)
                a3_x = self._sample_a3_feasible_pool(prefix_ctx, W)
            except RuntimeError as exc:
                if self.debug:
                    print(f"[A13 INIT] prefix={p} failed initial population: {exc}")
                continue

            total = W * W
            flat_idx = torch.randperm(total, generator=self.rng)[:W]
            a1_idx = flat_idx // W
            a3_idx = flat_idx % W

            x = torch.zeros((W, 6), dtype=torch.float64)
            x[:, 0:3] = a1_x[a1_idx]
            x[:, 3:6] = a3_x[a3_idx]
            pop_list.append(self._quantize_decision(x))
            keep_indices.append(p)

        if len(pop_list) == 0:
            raise RuntimeError("Could not collect feasible A13 initial population for any prefixes.")
        if len(keep_indices) != len(prefix_list):
            self._last_init_keep = torch.tensor(keep_indices, dtype=torch.long)
        return torch.stack(pop_list, dim=0).contiguous()

    def _inject_prefix_seeds_into_population(
        self,
        pop: torch.Tensor,
        prefix_list: List[A13PrefixContext],
    ) -> torch.Tensor:
        """Inject each prefix's min_offset A1/A3 decision into its initial population."""

        if pop.ndim != 3 or pop.shape[-1] != 6:
            raise ValueError(f"A13 initial population must have shape (P,W,6), got {tuple(pop.shape)}")
        P, W, _ = pop.shape
        if P != len(prefix_list):
            raise ValueError(f"population prefix count {P} does not match prefix_list length {len(prefix_list)}")
        if W <= 0:
            return pop

        lb, ub = self._decision_bounds()
        out = pop.clone()

        for p, prefix_ctx in enumerate(prefix_list):
            seed_a1 = getattr(prefix_ctx, "forced_err_a1", None)
            seed_a3 = getattr(prefix_ctx, "forced_err_a3", None)
            if seed_a1 is None or seed_a3 is None:
                continue

            seed_a1 = torch.as_tensor(seed_a1, dtype=torch.float64).detach().cpu()
            seed_a3 = torch.as_tensor(seed_a3, dtype=torch.float64).detach().cpu()
            if seed_a1.ndim == 1:
                seed_a1 = seed_a1.reshape(1, 3)
            if seed_a3.ndim == 1:
                seed_a3 = seed_a3.reshape(1, 3)
            if seed_a1.ndim != 2 or seed_a3.ndim != 2 or seed_a1.shape[1] != 3 or seed_a3.shape[1] != 3:
                continue

            slot = 0
            for j in range(min(int(seed_a1.shape[0]), int(seed_a3.shape[0]))):
                if slot >= W:
                    break
                if not bool(torch.isfinite(seed_a1[j]).all().item()) or not bool(torch.isfinite(seed_a3[j]).all().item()):
                    continue
                seed = torch.cat([seed_a1[j], seed_a3[j]], dim=0).contiguous()
                seed = self._repair(seed, lb, ub)
                seed = self._quantize_decision(seed)
                out[p, slot, :] = seed
                slot += 1

        return out

    def _make_initial_population(self, prefix_list: List[A13PrefixContext], W: int) -> torch.Tensor:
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
            raise ValueError(f"Unsupported A13 initial population mode: {mode}")
        inject_prefix_list = prefix_list
        init_keep = getattr(self, "_last_init_keep", None)
        if init_keep is not None:
            inject_prefix_list = [prefix_list[int(i)] for i in init_keep.detach().cpu().tolist()]
        return self._inject_prefix_seeds_into_population(pop, inject_prefix_list)

    @staticmethod
    def _repair(x: torch.Tensor, lb: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        return torch.max(torch.min(x, ub), lb)

    def _quantize_decision(self, x: torch.Tensor) -> torch.Tensor:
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
        theta_a1_deg = float(torch.rad2deg(x[2]).item())
        theta_a3_deg = float(torch.rad2deg(x[5]).item())
        return (
            round(float(x[0]), 4),
            round(float(x[1]), 4),
            round(theta_a1_deg, 3),
            round(float(x[3]), 4),
            round(float(x[4]), 4),
            round(theta_a3_deg, 3),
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
            "dx_a1": float(x[0].item()),
            "dy_a1": float(x[1].item()),
            "dtheta_a1_rad": float(x[2].item()),
            "dtheta_a1_deg": float(torch.rad2deg(x[2]).item()),
            "dx_a3": float(x[3].item()),
            "dy_a3": float(x[4].item()),
            "dtheta_a3_rad": float(x[5].item()),
            "dtheta_a3_deg": float(torch.rad2deg(x[5]).item()),
            "G": G.detach().cpu().clone(),
            "obj1_count_score": float(G[0].item()),
            "obj2_ring_offset_score": float(G[1].item()),
            "obj3_seam_error_score": float(G[2].item()),
        }

        for key, val in raw.items():
            if not isinstance(val, torch.Tensor) or val.ndim == 0:
                continue
            one = val[local_idx].detach().cpu()
            if one.numel() == 1:
                out[key] = float(one.item()) if one.dtype.is_floating_point else int(one.item())

        return out

    @staticmethod
    def _slice_stage_out(stage_out: Dict[str, Any], idx: torch.Tensor) -> Dict[str, Any]:
        return A13PrefixEvaluator._slice_stage_out(stage_out, idx)

    @staticmethod
    def _block_u_next_from_a13(block_d_after_a3: torch.Tensor, cfg) -> torch.Tensor:
        return A13PrefixEvaluator._block_u_next_from_a13(block_d_after_a3, cfg)

    def _count_objective(
        self,
        b1_count: torch.Tensor,
        b2_count: torch.Tensor,
        next_a2_count: torch.Tensor,
        next_a3_count: torch.Tensor,
    ) -> torch.Tensor:
        return compute_a13_count_score(
            b1_count,
            b2_count,
            next_a2_count,
            next_a3_count,
            dtype=self.dtype,
        )

    @staticmethod
    def _prefix_degrees_compatible(prefix_list: List[A13PrefixContext]) -> bool:
        if len(prefix_list) <= 1:
            return True

        base = prefix_list[0].degrees
        for ctx in prefix_list[1:]:
            if set(ctx.degrees.keys()) != set(base.keys()):
                return False
            for key, base_val in base.items():
                val = ctx.degrees[key]
                if isinstance(base_val, torch.Tensor) and isinstance(val, torch.Tensor):
                    if not torch.allclose(base_val.detach().cpu(), val.detach().cpu()):
                        return False
                elif base_val != val:
                    return False
        return True

    def _prefix_batch_for_chunk(
        self,
        prefix_chunk: List[A13PrefixContext],
        N: int,
    ) -> Dict[str, Any]:
        C = len(prefix_chunk)
        if C <= 0:
            raise ValueError("prefix_chunk is empty")
        if N <= 0:
            raise ValueError("N must be positive")
        if not self._prefix_degrees_compatible(prefix_chunk):
            raise ValueError(
                "A13 batched prefix evaluation requires matching degrees within an "
                "eval prefix chunk. Set moead_cfg.eval_prefix_chunk_size=1 for "
                "mixed-degree prefix states."
            )

        block_u = torch.stack(
            [ctx.block_u.to(device=self.device, dtype=self.dtype) for ctx in prefix_chunk],
            dim=0,
        ).repeat_interleave(N, dim=0).contiguous()
        block_d = torch.stack(
            [ctx.block_d_after_a2.to(device=self.device, dtype=self.dtype) for ctx in prefix_chunk],
            dim=0,
        ).repeat_interleave(N, dim=0).contiguous()
        r_z_org = torch.stack(
            [ctx.r_z_org.to(device=self.device, dtype=self.dtype) for ctx in prefix_chunk],
            dim=0,
        ).repeat_interleave(N, dim=0).contiguous()

        first_multi = prefix_chunk[0].multi_standards
        multi = {
            key: torch.stack(
                [ctx.multi_standards[key].to(device=self.device, dtype=self.dtype) for ctx in prefix_chunk],
                dim=0,
            )
            .repeat_interleave(N, dim=0)
            .contiguous()
            for key in first_multi.keys()
        }

        return {
            "block_u_batch": block_u,
            "block_d_after_a2_batch": block_d,
            "r_z_org_batch": r_z_org,
            "multi_standards_batch": multi,
            "degrees": prefix_chunk[0].degrees,
            "ring_num": int(prefix_chunk[0].ring_num),
        }

    def _evaluate_population_prefix_chunk(
        self,
        prefix_chunk: List[A13PrefixContext],
        X_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Evaluate X_chunk with shape (C,N,6) as one flattened prefix batch."""
        profile = getattr(self, "_profile_eval", None)
        do_profile = isinstance(profile, dict)
        workload = getattr(self, "_workload_eval", None)
        do_workload = isinstance(workload, dict)
        t_total0 = self._profile_now() if do_profile else 0.0
        C, N, D = X_chunk.shape
        if D != 6:
            raise ValueError(f"X_chunk must have trailing dimension 6, got {D}")

        feasible = torch.zeros((C, N), dtype=torch.bool)
        G_cpu = torch.full((C, N, 3), float(self.moead_cfg.invalid_obj), dtype=torch.float64)
        raw_list: List[Dict[str, torch.Tensor]] = []

        if C == 0 or N == 0:
            return feasible, G_cpu, raw_list

        X_flat = X_chunk.reshape(C * N, 6).to(device=self.device, dtype=self.dtype)
        pb = self._prefix_batch_for_chunk(prefix_chunk, N)

        h1 = int(self.eval_cfg.h1)
        h2 = int(self.eval_cfg.h2)
        h3 = int(self.eval_cfg.h3)

        t_self0 = self._profile_now() if do_profile else 0.0
        a1_out = target_a1_forced_batch_rad(
            pb["block_u_batch"],
            pb["block_d_after_a2_batch"],
            pb["ring_num"],
            pb["degrees"],
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            self.cfg,
            h1,
            h2,
            h3,
            forced_err_batch=X_flat[:, 0:3],
            predictor=self.predictor_vertical,
            debug=False,
        )

        a3_out = target_a3_forced_batch_rad(
            pb["block_u_batch"],
            a1_out["block_d_batch"],
            pb["ring_num"],
            pb["degrees"],
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            self.cfg,
            h1,
            h2,
            h3,
            forced_err_batch=X_flat[:, 3:6],
            predictor=self.predictor_vertical,
            debug=False,
        )
        t_self1 = self._profile_now() if do_profile else t_self0

        total = C * N
        feasible_flat = a1_out["mask_success"] & a3_out["mask_success"]
        G = torch.full(
            (total, 3),
            float(self.eval_cfg.invalid_obj),
            device=self.device,
            dtype=self.dtype,
        )

        zero_counts = torch.zeros((total,), device=self.device, dtype=torch.int64)
        raw: Dict[str, torch.Tensor] = {
            "b1_count": zero_counts.clone(),
            "b2_count": zero_counts.clone(),
            "b12_pair_count": zero_counts.clone(),
            "next_a2_count": zero_counts.clone(),
            "next_a3_count": zero_counts.clone(),
            "next_a23_pair_count": zero_counts.clone(),
            "count_score": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "a1_ring_offset_sum": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "a3_ring_offset_sum": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "ring_offset_sum": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "a1_seam_error_norm": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "a3_seam_error_norm": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
            "seam_error_sum": torch.full((total,), float("nan"), device=self.device, dtype=self.dtype),
        }

        valid_idx = torch.nonzero(feasible_flat, as_tuple=False).flatten()
        t_b12_count0 = t_b12_count1 = self._profile_now() if do_profile else 0.0
        t_next_count0 = t_next_count1 = t_b12_count1
        self_predictor_input = int(2 * total)
        self_predictor_pass = int(a1_out["mask_nn"].sum().item() + a3_out["mask_nn"].sum().item())
        self_ring_pass = int(a1_out["mask_success"].sum().item() + a3_out["mask_success"].sum().item())
        b12_ring_check_total = 0
        b12_ring_pass = 0
        b12_predictor_input = 0
        b12_predictor_pass = 0
        next_ring_geom_total = 0
        next_ring_pass = 0
        if valid_idx.numel() > 0:
            idx = valid_idx
            t_b12_count0 = self._profile_now() if do_profile else 0.0
            b12_profile: Dict[str, float] = {}
            b12_counts = count_b12_rigid_feasible_batch_for_a13_contexts(
                block_u_batch=pb["block_u_batch"][idx],
                block_d_after_a3_batch=a3_out["block_d_batch"][idx],
                degrees=pb["degrees"],
                r_z_org_batch=pb["r_z_org_batch"][idx],
                multi_standards_batch={k: v[idx] for k, v in pb["multi_standards_batch"].items()},
                a1_out_full=self._slice_stage_out(a1_out, idx),
                a3_out_full=self._slice_stage_out(a3_out, idx),
                cfg=self.cfg,
                h1=h1,
                h2=h2,
                h3=h3,
                predictor_vertical=self.predictor_vertical,
                profile=b12_profile,
                return_details=True,
                prepared_grid_b1=self.prepared_grid_b1,
                prepared_grid_b2=self.prepared_grid_b2,
                pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
                theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
                debug=False,
            )
            t_b12_count1 = self._profile_now() if do_profile else t_b12_count0
            valid_n = int(valid_idx.numel())
            b12_ring_check_total = (
                int(b12_counts["b1_n_total_cases"].item())
                + int(b12_counts["b2_n_total_cases"].item())
            ) * valid_n
            b12_ring_pass = int(b12_counts["b1_ring_count"].sum().item() + b12_counts["b2_ring_count"].sum().item())
            b12_predictor_input = int(b12_profile.get("predictor_input_total", 0.0))
            b12_predictor_pass = int(b12_profile.get("predictor_pass_count", 0.0))

            block_u_next = self._block_u_next_from_a13(a3_out["block_d_batch"][idx], self.cfg)
            t_next_count0 = self._profile_now() if do_profile else 0.0
            next_counts = count_next_ring_a2_a3_rigid_feasible_batch(
                block_u_next,
                self.cfg,
                h1=h1,
                h2=h2,
                h3=h3,
                return_details=True,
                pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
                theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
                prepared_grid_next_a2=self.prepared_grid_next_a2,
                prepared_grid_next_a3=self.prepared_grid_next_a3,
                debug=False,
            )
            t_next_count1 = self._profile_now() if do_profile else t_next_count0
            next_ring_geom_total = (
                int(next_counts["a2_n_total_cases"].item())
                + int(next_counts["a3_n_total_cases"].item())
            ) * valid_n
            next_ring_pass = int(next_counts["a2_count"].sum().item() + next_counts["a3_count"].sum().item())

            count_score = self._count_objective(
                b12_counts["b1_count"],
                b12_counts["b2_count"],
                next_counts["a2_count"],
                next_counts["a3_count"],
            )
            downstream_ok = (
                (b12_counts["b1_count"] > 0)
                & (b12_counts["b2_count"] > 0)
                & (next_counts["a2_count"] > 0)
                & (next_counts["a3_count"] > 0)
            )
            objective_idx = idx[downstream_ok]
            feasible_flat[idx[~downstream_ok]] = False

            a1_ring_offset_sum = (
                a1_out["d4_batch"][idx]
                + a1_out["d5_batch"][idx]
                + a1_out["d6_batch"][idx]
            )
            a3_ring_offset_sum = (
                a3_out["d14_batch"][idx]
                + a3_out["d15_batch"][idx]
                + a3_out["d16_batch"][idx]
            )
            ring_offset_sum = a1_ring_offset_sum + a3_ring_offset_sum
            a1_seam_error_norm = torch.linalg.norm(
                a1_out["global_errors_left_batch"]["l1"][idx, :2], dim=1
            )
            a3_seam_error_norm = torch.linalg.norm(
                a3_out["global_errors_right_batch"]["r1"][idx, :2], dim=1
            )
            seam_error_sum = a1_seam_error_norm + a3_seam_error_norm

            ring_ref = float(self.eval_cfg.ring_offset_ref)
            seam_ref = float(self.eval_cfg.seam_error_ref)
            if ring_ref <= 0:
                raise ValueError("eval_cfg.ring_offset_ref must be > 0")
            if seam_ref <= 0:
                raise ValueError("eval_cfg.seam_error_ref must be > 0")

            G[objective_idx, 0] = count_score[downstream_ok]
            G[objective_idx, 1] = torch.clamp(
                1.0 - ring_offset_sum[downstream_ok] / ring_ref, min=-1.0, max=1.0
            )
            G[objective_idx, 2] = torch.clamp(
                1.0 - seam_error_sum[downstream_ok] / seam_ref, min=-1.0, max=1.0
            )

            raw["b1_count"][idx] = b12_counts["b1_count"]
            raw["b2_count"][idx] = b12_counts["b2_count"]
            raw["b12_pair_count"][idx] = b12_counts["pair_count"]
            raw["next_a2_count"][idx] = next_counts["a2_count"]
            raw["next_a3_count"][idx] = next_counts["a3_count"]
            raw["next_a23_pair_count"][idx] = next_counts["pair_count"]
            raw["count_score"][idx] = count_score
            raw["a1_ring_offset_sum"][idx] = a1_ring_offset_sum
            raw["a3_ring_offset_sum"][idx] = a3_ring_offset_sum
            raw["ring_offset_sum"][idx] = ring_offset_sum
            raw["a1_seam_error_norm"][idx] = a1_seam_error_norm
            raw["a3_seam_error_norm"][idx] = a3_seam_error_norm
            raw["seam_error_sum"][idx] = seam_error_sum

        feasible = feasible_flat.detach().cpu().view(C, N)
        G_cpu = G.detach().cpu().to(torch.float64).view(C, N, 3)
        raw_cpu = {k: v.detach().cpu().view(C, N) for k, v in raw.items()}

        for c in range(C):
            raw_list.append({k: v[c].clone() for k, v in raw_cpu.items()})

        if do_profile:
            t_total1 = self._profile_now()
            profile["candidates"] += int(total)
            profile["self_success"] += int(valid_idx.numel())
            profile["self_time"] += float(t_self1 - t_self0)
            profile["b12_count_time"] += float(t_b12_count1 - t_b12_count0)
            profile["next_count_time"] += float(t_next_count1 - t_next_count0)
            profile["total_eval_time"] += float(t_total1 - t_total0)
            profile["self_predictor_input"] += int(self_predictor_input)
            profile["self_predictor_pass"] += int(self_predictor_pass)
            profile["self_ring_pass"] += int(self_ring_pass)
            profile["b12_ring_check_total"] += int(b12_ring_check_total)
            profile["b12_ring_pass"] += int(b12_ring_pass)
            profile["b12_predictor_input"] += int(b12_predictor_input)
            profile["b12_predictor_pass"] += int(b12_predictor_pass)
            profile["next_ring_geom_total"] += int(next_ring_geom_total)
            profile["next_ring_pass"] += int(next_ring_pass)
        if do_workload:
            workload["candidates"] += int(total)
            workload["self_success"] += int(valid_idx.numel())
            workload["self_predictor_input"] += int(self_predictor_input)
            workload["self_predictor_pass"] += int(self_predictor_pass)
            workload["self_ring_pass"] += int(self_ring_pass)
            workload["b12_ring_check_total"] += int(b12_ring_check_total)
            workload["b12_ring_pass"] += int(b12_ring_pass)
            workload["b12_predictor_input"] += int(b12_predictor_input)
            workload["b12_predictor_pass"] += int(b12_predictor_pass)
            workload["next_ring_geom_total"] += int(next_ring_geom_total)
            workload["next_ring_pass"] += int(next_ring_pass)

        return feasible, G_cpu, raw_list

    def _evaluate_population(
        self,
        prefix_list: List[A13PrefixContext],
        X: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]]]:
        """Evaluate X with shape (P,N,6), returning feasible/G/raw per prefix."""
        P, N, D = X.shape
        if D != 6:
            raise ValueError(f"X must have trailing dimension 6, got {D}")

        feasible = torch.zeros((P, N), dtype=torch.bool)
        G = torch.full((P, N, 3), float(self.moead_cfg.invalid_obj), dtype=torch.float64)
        raw_list: List[Dict[str, torch.Tensor]] = []

        prefix_chunk_size = max(1, int(getattr(self.moead_cfg, "eval_prefix_chunk_size", P)))
        for start in range(0, P, prefix_chunk_size):
            end = min(P, start + prefix_chunk_size)
            chunk_feasible, chunk_G, chunk_raw_list = self._evaluate_population_prefix_chunk(
                prefix_list[start:end],
                X[start:end],
            )
            feasible[start:end] = chunk_feasible
            G[start:end] = chunk_G
            raw_list.extend(chunk_raw_list)

        return feasible, G, raw_list

    _pick_preference_best = selection._pick_preference_best

    @torch.no_grad()
    def optimize_prefix_batch(
        self,
        prefix_list: List[A13PrefixContext],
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
        self._workload_eval = None
        if bool(getattr(self.moead_cfg, "enable_profile", False)):
            self._workload_eval = {
                "candidates": 0,
                "self_success": 0,
                "self_predictor_input": 0,
                "self_predictor_pass": 0,
                "self_ring_pass": 0,
                "b12_ring_check_total": 0,
                "b12_ring_pass": 0,
                "b12_predictor_input": 0,
                "b12_predictor_pass": 0,
                "next_ring_geom_total": 0,
                "next_ring_pass": 0,
            }
            self._profile_eval = {
                "candidates": 0,
                "self_success": 0,
                "self_time": 0.0,
                "b12_count_time": 0.0,
                "next_count_time": 0.0,
                "total_eval_time": 0.0,
                "self_predictor_input": 0,
                "self_predictor_pass": 0,
                "self_ring_pass": 0,
                "b12_ring_check_total": 0,
                "b12_ring_pass": 0,
                "b12_predictor_input": 0,
                "b12_predictor_pass": 0,
                "next_ring_geom_total": 0,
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
            raise ValueError(f"Unsupported A13 MOEA/D update_mode: {update_mode}")

        for gen in range(Gens):
            if update_mode == "sequential":
                for i in range(W):
                    child_x = self._de_crossover_prefix_batch(pop, i)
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
                        "preference_obj2": None if pref is None else float(pref["obj2_ring_offset_score"]),
                        "preference_obj3": None if pref is None else float(pref["obj3_seam_error_score"]),
                    }
                )

            progress_every = max(1, int(getattr(self.moead_cfg, "progress_every", 1)))
            if self.debug and ((gen + 1) % progress_every == 0 or gen + 1 == Gens):
                msg = f"[A13 BATCH MOEAD] gen={gen + 1:03d}/{Gens}"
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
                "[A13 PROFILE] "
                f"candidates={profile['candidates']} "
                f"self_success={profile['self_success']} "
                f"total={profile['total_eval_time']:.3f}s "
                f"self={profile['self_time']:.3f}s "
                f"b12_count={profile['b12_count_time']:.3f}s "
                f"next_count={profile['next_count_time']:.3f}s",
                flush=True,
            )
        workload = self._workload_eval
        if isinstance(workload, dict):
            self_ring_check_total = int(workload["self_predictor_pass"])
            downstream_ring_check_total = int(workload["b12_ring_check_total"]) + int(workload["next_ring_geom_total"])
            downstream_predictor_input = int(workload["b12_predictor_input"])
            print(
                "[A13 WORKLOAD] "
                f"eval_candidates={int(workload['candidates'])} "
                f"self_predictor_input={int(workload['self_predictor_input'])} "
                f"self_predictor_pass={int(workload['self_predictor_pass'])} "
                f"self_ring_check_total={self_ring_check_total} "
                f"self_ring_pass={int(workload['self_ring_pass'])} "
                f"b12_ring_check_total={int(workload['b12_ring_check_total'])} "
                f"b12_ring_pass={int(workload['b12_ring_pass'])} "
                f"b12_predictor_input={int(workload['b12_predictor_input'])} "
                f"b12_predictor_pass={int(workload['b12_predictor_pass'])} "
                f"next_ring_check_total={int(workload['next_ring_geom_total'])} "
                f"next_ring_pass={int(workload['next_ring_pass'])} "
                f"next_predictor_input=0 "
                f"downstream_predictor_input={downstream_predictor_input} "
                f"downstream_ring_check_total={downstream_ring_check_total}",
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
        prefix_input: Union[A13PrefixContext, A13PrefixCollectionResult, Sequence[A13PrefixContext]],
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
            return "Could not collect" in msg and ("initial" in msg or "A13 initial population" in msg)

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
                objective_semantics=A13PrefixEvaluator.FINAL_SELECT_OBJECTIVE_SEMANTICS,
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
                print(f"[A13 PREFIX POOL] optimized prefix={s}:{e}/{len(prefix_all)}")

        return out_by_idx


def choose_a13_representative(reps: Dict[str, Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    return reps.get("preference_best")
