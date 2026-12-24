from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import time
import torch

from traditional.common import ErrorGridSpec, build_error_grid
from assembly.a2 import target_a2_forced_batch_rad
from traditional.selection.min_offset import (
    StandardSecondRingReference,
    build_standard_second_ring_reference,
)
from traditional.selection.max_inscribed import _grid_shape_and_sampling
from traditional.selection.combined import (
    evaluate_k_grid_min_and_max_for_fixed_b12_contexts,
    select_stage_min_and_max_from_grid,
)
from AOCTO_moead.state import StageState
from assembly.b12 import target_b1_forced_batch_rad, target_b2_forced_batch_rad
from assembly.a13_traditional import _target_a1_forced_batch, _target_a3_forced_batch


@dataclass
class TraditionalSeedContainerConfig:
    target_a2_error: ErrorGridSpec
    target_a1_error: ErrorGridSpec
    target_a3_error: ErrorGridSpec
    target_b1_error: ErrorGridSpec
    target_b2_error: ErrorGridSpec
    target_k_error: ErrorGridSpec
    a2_grid_chunk: int = 1024
    a1_grid_chunk: int = 1024
    a3_grid_chunk: int = 1024
    b1_grid_chunk: int = 1024
    b2_grid_chunk: int = 1024
    k_grid_chunk: int = 256
    h1: int = 2
    h2: int = 3
    h3: int = 4
    situation: str = "situation1"
    feasible_pool_size: int = 64
    progress: bool = False
    detailed_timing: bool = False
    debug: bool = False


class TraditionalSeedContainer:
    """Build dynamic min-offset and max-inscribed seeds for the current MOEA/D stage."""

    method_names: Tuple[str, str] = ("min_offset", "max_inscribed")

    def __init__(
        self,
        cfg,
        seed_cfg: TraditionalSeedContainerConfig,
        *,
        degrees: Dict[str, torch.Tensor],
        standards: Dict[str, torch.Tensor],
        device,
        dtype,
        predictor_vertical=None,
        predictor_inclined=None,
    ) -> None:
        self.cfg = cfg
        self.seed_cfg = seed_cfg
        self.degrees = degrees
        self.standards = standards
        self.device = device
        self.dtype = dtype
        self.predictor_vertical = predictor_vertical
        self.predictor_inclined = predictor_inclined
        self.references: Dict[int, StandardSecondRingReference] = {}
        run_device = torch.device(device)
        if run_device.type == "cuda" and run_device.index is None:
            run_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        if run_device.type != "cuda":
            raise RuntimeError(f"TraditionalSeedContainer requires CUDA predictors, got device={run_device}")
        for name, predictor in (
            ("predictor_vertical", self.predictor_vertical),
            ("predictor_inclined", self.predictor_inclined),
        ):
            if predictor is None:
                raise RuntimeError(f"TraditionalSeedContainer requires {name}; got None")
            if not hasattr(predictor, "predict_mask"):
                raise TypeError(f"{name} must provide predict_mask(dx, dy, dtheta)")
            predictor_device = torch.device(getattr(predictor, "device", "cpu"))
            if predictor_device != run_device:
                raise RuntimeError(
                    f"{name} device must match container device: "
                    f"predictor_device={predictor_device}, container_device={run_device}"
                )
            if predictor_device.type != "cuda":
                raise RuntimeError(f"{name} must be on CUDA, got {predictor_device}")

        self.a2_grid = build_error_grid(seed_cfg.target_a2_error, device=device, dtype=dtype, angle_output="rad")
        self.a1_grid = build_error_grid(seed_cfg.target_a1_error, device=device, dtype=dtype, angle_output="rad")
        self.a3_grid = build_error_grid(seed_cfg.target_a3_error, device=device, dtype=dtype, angle_output="rad")
        self.b1_grid = build_error_grid(seed_cfg.target_b1_error, device=device, dtype=dtype, angle_output="rad")
        self.b2_grid = build_error_grid(seed_cfg.target_b2_error, device=device, dtype=dtype, angle_output="rad")
        self.k_grid = build_error_grid(seed_cfg.target_k_error, device=device, dtype=dtype, angle_output="rad")

        self.a2_meta = _grid_shape_and_sampling(seed_cfg.target_a2_error, angle_output="rad")
        self.a1_meta = _grid_shape_and_sampling(seed_cfg.target_a1_error, angle_output="rad")
        self.a3_meta = _grid_shape_and_sampling(seed_cfg.target_a3_error, angle_output="rad")
        self.b1_meta = _grid_shape_and_sampling(seed_cfg.target_b1_error, angle_output="rad")
        self.b2_meta = _grid_shape_and_sampling(seed_cfg.target_b2_error, angle_output="rad")
        self.k_meta = _grid_shape_and_sampling(seed_cfg.target_k_error, angle_output="rad")
        self.last_feasible_pools: Dict[str, Any] = {}

    def _log(self, stage: str, n: int, seeds: torch.Tensor) -> None:
        if not self.seed_cfg.progress:
            return
        avail = torch.isfinite(seeds).all(dim=-1)
        counts = {
            name: int(avail[:, i].sum().item())
            for i, name in enumerate(self.method_names)
        }
        print(f"[TRADITIONAL SEED] {stage.upper()} n={n} {counts}", flush=True)

    @staticmethod
    def _timing_parts(stats: Dict[str, Any], prefix: str) -> Dict[str, float]:
        p = prefix.lower()
        return {
            "traverse": float(stats.get(f"{p}_traverse_time", 0.0)),
            "min_score": float(stats.get(f"{p}_min_offset_score_time", 0.0)),
            "min_argmin": float(stats.get(f"{p}_min_offset_argmin_time", 0.0)),
            "min_update": float(stats.get(f"{p}_min_offset_update_time", 0.0)),
        }

    @staticmethod
    def _sum_timing_parts(*parts: Dict[str, float]) -> Dict[str, float]:
        keys = ("traverse", "min_score", "min_argmin", "min_update")
        return {key: sum(float(part.get(key, 0.0)) for part in parts) for key in keys}

    @staticmethod
    def _print_timing_breakdown(label: str, parts: Dict[str, float]) -> None:
        min_total = parts["min_score"] + parts["min_argmin"] + parts["min_update"]
        print(
            f"[{label} TRADITIONAL BREAKDOWN] "
            f"traverse={parts['traverse']:.3f}s "
            f"min_score={parts['min_score']:.3f}s "
            f"min_argmin={parts['min_argmin']:.3f}s "
            f"min_update={parts['min_update']:.3f}s "
            f"min_offset={min_total:.3f}s",
            flush=True,
        )

    def _reference_block_d(self, target_ring: int) -> torch.Tensor:
        target_ring = int(target_ring)
        if target_ring not in self.references:
            self.references[target_ring] = build_standard_second_ring_reference(
                self.cfg,
                degrees=self.degrees,
                standards=self.standards,
                h1=self.seed_cfg.h1,
                h2=self.seed_cfg.h2,
                h3=self.seed_cfg.h3,
                situation=self.seed_cfg.situation,
                device=self.device,
                dtype=self.dtype,
                predictor_vertical=self.predictor_vertical,
                predictor_inclined=self.predictor_inclined,
                target_ring=target_ring,
                debug=self.seed_cfg.debug,
            )
        return self.references[target_ring].block_d_second_ring.to(device=self.device, dtype=self.dtype)

    def _base_from_state(self, state: StageState) -> Dict[str, Any]:
        return {
            "block_u_batch": state.block_u_batch,
            "block_d_batch": state.block_d_batch,
            "theta_rad_sum_new_batch": state.theta_rad_sum_new_batch,
            "r_z_org_batch": state.r_z_org_batch,
            "multi_standards_batch": state.multi_standards_batch,
            "degrees": state.degrees,
            "standards": state.standards,
            "target_ring": int(state.target_ring),
        }

    def _empty(self, state: StageState, dim: int) -> torch.Tensor:
        return torch.full((state.n_active, len(self.method_names), dim), float("nan"), device=state.device, dtype=state.dtype)

    def _empty_pool(self, n: int, dim: int) -> torch.Tensor:
        m = max(0, int(self.seed_cfg.feasible_pool_size))
        return torch.full((int(n), m, dim), float("nan"), device=self.device, dtype=self.dtype)

    @staticmethod
    def _put(out: torch.Tensor, method_idx: int, selected: Dict[str, Any], key: str, *, theta_cols_to_rad=()) -> None:
        keep = selected["keep_rows"]
        if keep.numel() == 0:
            return
        vals = selected[key].to(device=out.device, dtype=out.dtype).contiguous()
        if theta_cols_to_rad:
            vals = vals.clone()
            for col in theta_cols_to_rad:
                vals[:, col] = torch.deg2rad(vals[:, col])
        out[keep, method_idx, :] = vals

    def build_a2_seed(self, state: StageState) -> torch.Tensor:
        seeds = self._empty(state, 3)
        base = self._base_from_state(state)
        block_start = state.block_d_batch
        profile = bool(self.seed_cfg.detailed_timing)

        t_traditional0 = time.perf_counter() if profile else 0.0
        combo = select_stage_min_and_max_from_grid(
            stage_name="A2",
            stage_fn=target_a2_forced_batch_rad,
            base_state=base,
            block_d_start=block_start,
            grid=self.a2_grid,
            grid_shape=self.a2_meta[0],
            grid_sampling=self.a2_meta[1],
            grid_chunk=self.seed_cfg.a2_grid_chunk,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            h2=self.seed_cfg.h2,
            h3=self.seed_cfg.h3,
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        traditional_elapsed = time.perf_counter() - t_traditional0 if profile else 0.0
        t_seed_pool0 = time.perf_counter() if profile else 0.0
        min_out = combo["min_offset"]
        self._put(seeds, 0, min_out, "forced_err_batch")
        seeds[:, 0, 2] = torch.rad2deg(seeds[:, 0, 2])

        max_out = combo["max_inscribed"]
        self._put(seeds, 1, max_out, "forced_err_batch")
        seeds[:, 1, 2] = torch.rad2deg(seeds[:, 1, 2])
        pool = min_out.get("feasible_err_pool_batch")
        if not isinstance(pool, torch.Tensor):
            pool = self._empty_pool(state.n_active, 3)
        pool = pool.to(device=state.device, dtype=state.dtype)
        if pool.shape[1] > 0:
            pool = pool.clone()
            pool[:, :, 2] = torch.rad2deg(pool[:, :, 2])
        self.last_feasible_pools["a2"] = pool
        seed_pool_elapsed = time.perf_counter() - t_seed_pool0 if profile else 0.0
        if self.seed_cfg.progress and profile:
            print(
                "[A2 TRADITIONAL PROFILE] "
                f"time={traditional_elapsed:.3f}s "
                f"seed_pool_time={seed_pool_elapsed:.3f}s",
                flush=True,
            )
        self._log("a2", state.n_active, seeds)
        return seeds

    def build_a13_seed(self, state: StageState) -> torch.Tensor:
        seeds = self._empty(state, 6)
        base = self._base_from_state(state)
        profile = bool(self.seed_cfg.detailed_timing)
        t_traditional0 = time.perf_counter() if profile else 0.0
        a1_combo = select_stage_min_and_max_from_grid(
            stage_name="A1",
            stage_fn=_target_a1_forced_batch,
            base_state=base,
            block_d_start=state.stage_blocks["a2"],
            grid=self.a1_grid,
            grid_shape=self.a1_meta[0],
            grid_sampling=self.a1_meta[1],
            grid_chunk=self.seed_cfg.a1_grid_chunk,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            h2=self.seed_cfg.h2,
            h3=self.seed_cfg.h3,
            predictor=self.predictor_vertical,
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        a3_combo = select_stage_min_and_max_from_grid(
            stage_name="A3",
            stage_fn=_target_a3_forced_batch,
            base_state=base,
            block_d_start=state.stage_blocks["a2"],
            grid=self.a3_grid,
            grid_shape=self.a3_meta[0],
            grid_sampling=self.a3_meta[1],
            grid_chunk=self.seed_cfg.a3_grid_chunk,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            h2=self.seed_cfg.h2,
            h3=self.seed_cfg.h3,
            predictor=self.predictor_vertical,
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        for method_idx, method_name in enumerate(self.method_names):
            a1 = a1_combo[method_name]
            a3 = a3_combo[method_name]
            a1_vals = torch.full((state.n_active, 3), float("nan"), device=state.device, dtype=state.dtype)
            a3_vals = torch.full((state.n_active, 3), float("nan"), device=state.device, dtype=state.dtype)
            if a1["keep_rows"].numel() > 0:
                a1_vals[a1["keep_rows"]] = a1["forced_err_batch"].to(device=state.device, dtype=state.dtype)
            if a3["keep_rows"].numel() > 0:
                a3_vals[a3["keep_rows"]] = a3["forced_err_batch"].to(device=state.device, dtype=state.dtype)
            keep_mask = torch.isfinite(a1_vals).all(dim=1) & torch.isfinite(a3_vals).all(dim=1)
            keep = torch.nonzero(keep_mask, as_tuple=False).flatten()
            if keep.numel() == 0:
                continue
            seeds[keep, method_idx, :] = torch.cat([a1_vals[keep], a3_vals[keep]], dim=1)
        pool_a1 = a1_combo["min_offset"].get("feasible_err_pool_batch")
        if not isinstance(pool_a1, torch.Tensor):
            pool_a1 = self._empty_pool(state.n_active, 3)
        pool_a1 = pool_a1.to(device=state.device, dtype=state.dtype)
        pool_a3 = a3_combo["min_offset"].get("feasible_err_pool_batch")
        if not isinstance(pool_a3, torch.Tensor):
            pool_a3 = self._empty_pool(state.n_active, 3)
        pool_a3 = pool_a3.to(device=state.device, dtype=state.dtype)
        self.last_feasible_pools["a13"] = {"a1": pool_a1, "a3": pool_a3}
        traditional_elapsed = time.perf_counter() - t_traditional0 if profile else 0.0
        # Profiling boundary: A13 traditional feasible-domain evaluation through
        # A1/A3 representative recovery and seed/pool construction.
        if self.seed_cfg.progress and profile:
            print(
                "[A13 TRADITIONAL PROFILE] "
                f"time={traditional_elapsed:.3f}s",
                flush=True,
            )
            a1_stats = a1_combo["min_offset"].get("stats", {})
            a3_stats = a3_combo["min_offset"].get("stats", {})
            a1_timing = self._timing_parts(a1_stats, "a1")
            a3_timing = self._timing_parts(a3_stats, "a3")
            self._print_timing_breakdown("A13 A1", a1_timing)
            self._print_timing_breakdown("A13 A3", a3_timing)
            self._print_timing_breakdown("A13 TOTAL", self._sum_timing_parts(a1_timing, a3_timing))
        self._log("a13", state.n_active, seeds)
        return seeds

    def build_b12_seed(self, state: StageState) -> torch.Tensor:
        profile = bool(self.seed_cfg.detailed_timing)
        t_b12_traditional0 = time.perf_counter() if profile else 0.0
        seeds = self._empty(state, 6)
        base = self._base_from_state(state)
        b1_combo = select_stage_min_and_max_from_grid(
            stage_name="B1",
            stage_fn=target_b1_forced_batch_rad,
            base_state=base,
            block_d_start=state.stage_blocks["a3"],
            grid=self.b1_grid,
            grid_shape=self.b1_meta[0],
            grid_sampling=self.b1_meta[1],
            grid_chunk=self.seed_cfg.b1_grid_chunk,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            h2=self.seed_cfg.h2,
            h3=self.seed_cfg.h3,
            predictor=self.predictor_vertical,
            extra_out=state.stage_features["a1"],
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        b2_combo = select_stage_min_and_max_from_grid(
            stage_name="B2",
            stage_fn=target_b2_forced_batch_rad,
            base_state=base,
            block_d_start=state.stage_blocks["a3"],
            grid=self.b2_grid,
            grid_shape=self.b2_meta[0],
            grid_sampling=self.b2_meta[1],
            grid_chunk=self.seed_cfg.b2_grid_chunk,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            h2=self.seed_cfg.h2,
            h3=self.seed_cfg.h3,
            predictor=self.predictor_vertical,
            extra_out=state.stage_features["a3"],
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        for method_idx, method_name in enumerate(self.method_names):
            b1 = b1_combo[method_name]
            b2 = b2_combo[method_name]
            b1_vals = torch.full((state.n_active, 3), float("nan"), device=state.device, dtype=state.dtype)
            b2_vals = torch.full((state.n_active, 3), float("nan"), device=state.device, dtype=state.dtype)
            if b1["keep_rows"].numel() > 0:
                b1_vals[b1["keep_rows"]] = b1["forced_err_batch"].to(device=state.device, dtype=state.dtype)
            if b2["keep_rows"].numel() > 0:
                b2_vals[b2["keep_rows"]] = b2["forced_err_batch"].to(device=state.device, dtype=state.dtype)
            keep_mask = torch.isfinite(b1_vals).all(dim=1) & torch.isfinite(b2_vals).all(dim=1)
            keep = torch.nonzero(keep_mask, as_tuple=False).flatten()
            if keep.numel() == 0:
                continue
            seeds[keep, method_idx, :] = torch.cat([b1_vals[keep], b2_vals[keep]], dim=1)
        pool_b1 = b1_combo["min_offset"].get("feasible_err_pool_batch")
        if not isinstance(pool_b1, torch.Tensor):
            pool_b1 = self._empty_pool(state.n_active, 3)
        pool_b2 = b2_combo["min_offset"].get("feasible_err_pool_batch")
        if not isinstance(pool_b2, torch.Tensor):
            pool_b2 = self._empty_pool(state.n_active, 3)
        self.last_feasible_pools["b12"] = {
            "b1": pool_b1.to(device=state.device, dtype=state.dtype),
            "b2": pool_b2.to(device=state.device, dtype=state.dtype),
        }
        elapsed = time.perf_counter() - t_b12_traditional0 if profile else 0.0
        # Profiling boundary: B12 traditional feasible-domain evaluation through
        # B1/B2 representative recovery and seed/pool construction.
        if bool(self.seed_cfg.progress) and profile:
            print(
                "[B12 TRADITIONAL PROFILE] "
                f"time={elapsed:.3f}s",
                flush=True,
            )
            b1_stats = b1_combo["min_offset"].get("stats", {})
            b2_stats = b2_combo["min_offset"].get("stats", {})
            b1_timing = self._timing_parts(b1_stats, "b1")
            b2_timing = self._timing_parts(b2_stats, "b2")
            self._print_timing_breakdown("B12 B1", b1_timing)
            self._print_timing_breakdown("B12 B2", b2_timing)
            self._print_timing_breakdown("B12 TOTAL", self._sum_timing_parts(b1_timing, b2_timing))
        self._log("b12", state.n_active, seeds)
        return seeds

    def build_k_seed(self, state: StageState) -> torch.Tensor:
        profile = bool(self.seed_cfg.detailed_timing)
        t_k_traditional0 = time.perf_counter() if profile else 0.0
        seeds = self._empty(state, 3)
        args = self._k_args(state)
        combo = evaluate_k_grid_min_and_max_for_fixed_b12_contexts(
            **args,
            reference_block_d=self._reference_block_d(state.target_ring),
            cfg=self.cfg,
            h1=self.seed_cfg.h1,
            k_grid=self.k_grid,
            k_grid_shape=self.k_meta[0],
            k_grid_sampling=self.k_meta[1],
            k_chunk=self.seed_cfg.k_grid_chunk,
            predictor=self.predictor_inclined,
            debug=self.seed_cfg.debug,
            feasible_pool_size=int(self.seed_cfg.feasible_pool_size),
            profile_timing=profile,
        )
        min_out = combo["min_offset"]
        self._put(seeds, 0, min_out, "forced_err_k_batch")

        max_out = combo["max_inscribed"]
        self._put(seeds, 1, max_out, "forced_err_k_batch")
        pool = min_out.get("feasible_err_pool_batch")
        if not isinstance(pool, torch.Tensor):
            pool = self._empty_pool(state.n_active, 3)
        self.last_feasible_pools["k"] = pool.to(device=state.device, dtype=state.dtype)
        elapsed = time.perf_counter() - t_k_traditional0 if profile else 0.0
        # Profiling boundary: K traditional feasible-domain evaluation through
        # K representative recovery and seed/pool construction.
        if bool(self.seed_cfg.progress) and profile:
            print(
                "[K TRADITIONAL PROFILE] "
                f"time={elapsed:.3f}s",
                flush=True,
            )
        self._log("k", state.n_active, seeds)
        return seeds

    def _k_args(self, state: StageState) -> Dict[str, Any]:
        a1 = state.stage_features["a1"]
        a3 = state.stage_features["a3"]
        b1 = state.stage_features["b1"]
        b2 = state.stage_features["b2"]
        return {
            "block_u_batch": state.block_u_batch,
            "block_d_before_k_batch": state.stage_blocks["b2"],
            "degrees": state.degrees,
            "multi_standards_batch": state.multi_standards_batch,
            "r_z_org_batch": state.r_z_org_batch,
            "Rz_A1_batch": a1["Rz_A1_batch"],
            "Rz_B1_batch": b1["Rz_B1_batch"],
            "Rz_A3_batch": a3["Rz_A3_batch"],
            "Rz_B2_batch": b2["Rz_B2_batch"],
            "p_l2_u_batch": b1["p_l2_u_batch"],
            "p_l2_d_batch": b1["p_l2_d_batch"],
            "p_r2_u_batch": b2["p_r2_u_batch"],
            "p_r2_d_batch": b2["p_r2_d_batch"],
            "b1_ud_batch": b1["b1_ud_batch"],
            "b2_ud_batch": b2["b2_ud_batch"],
        }


__all__ = ["TraditionalSeedContainer", "TraditionalSeedContainerConfig"]
