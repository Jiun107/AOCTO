from __future__ import annotations

"""
B1/B2 prefix-state evaluator for MOEA/D.

This evaluator works on one target-ring prefix state at a time. The prefix is
already assembled through A2/A1/A3. For a batch of B1/B2 candidate longitudinal
seam errors it:

1. assembles B1 and B2;
2. rejects candidates that cannot assemble B1/B2 themselves;
3. counts feasible downstream K, next-ring A1 and next-ring B2 candidates;
4. returns three max-oriented objectives for MOEA/D.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from tri_insertion.k import count_k_feasible_batch_from_fixed_b12_contexts
from assembly.b12 import target_b1_forced_batch_rad, target_b2_forced_batch_rad
from AOCTO_moead.b12.prefix import B12PrefixContext
from tri_insertion.next_a1_b2 import (
    count_a1_rigid_feasible_batch_triangle_rhs,
    count_b2_rigid_feasible_batch_triangle_rhs,
    prepare_b12_next_ring_rigid_search_grid,
)


@dataclass
class B12PrefixEvalConfig:
    """Configuration for B1/B2 candidate evaluation."""

    invalid_obj: float = -1e12

    hole_offset_ref: float = 4.8
    relative_error_ref: float = 2.35

    # K count candidate batching. The K search grid comes from ring_config.Config.
    k_chunk: int = 8192

    # Rigid insertion count chunks.
    rigid_pos_chunk: int = 4096
    rigid_theta_chunk: int = 8

    h1: int = 2
    h2: int = 3
    h3: int = 4


def get_b12_downstream_k_grid_config(cfg) -> Dict[str, Any]:
    return {
        "dx_range": getattr(cfg, "b12_eval_downstream_k_dx_range"),
        "dy_range": getattr(cfg, "b12_eval_downstream_k_dy_range"),
        "dtheta_deg_range": getattr(cfg, "b12_eval_downstream_k_theta_range_deg"),
        "dx_step": float(getattr(cfg, "b12_eval_downstream_k_dx_step")),
        "dy_step": float(getattr(cfg, "b12_eval_downstream_k_dy_step")),
        "dtheta_step_deg": float(getattr(cfg, "b12_eval_downstream_k_theta_step_deg")),
    }


def compute_b12_count_score(
    k_count: torch.Tensor,
    a1_count: torch.Tensor,
    b2_count: torch.Tensor,
    *,
    dtype,
) -> torch.Tensor:
    """Compute the B12 max-oriented count objective from K/A1/B2 counts."""
    k_raw = k_count.to(dtype=dtype)
    a1_raw = a1_count.to(dtype=dtype)
    b2_raw = b2_count.to(dtype=dtype)

    k_score = torch.clamp(2.0 * torch.log10((k_raw + 1.0) / 5001.0), min=-1.0, max=1.0)
    a1_score = torch.clamp(2.0 * torch.log10((a1_raw + 1.0) / 10001.0), min=-1.0, max=1.0)
    b2_score = torch.clamp(2.0 * torch.log10((b2_raw + 1.0) / 10001.0), min=-1.0, max=1.0)
    weakest = torch.minimum(torch.minimum(k_score, a1_score), b2_score)
    average = (k_score + a1_score + b2_score) / 3.0
    return 0.7 * weakest + 0.3 * average


class B12PrefixEvaluator:
    """
    Evaluate B1/B2 candidates on one prefix state.

    Candidate shape is (N, 6):
        [dx_b1, dy_b1, dtheta_b1, dx_b2, dy_b2, dtheta_b2]

    By default dtheta is interpreted as radians, matching the optimizer-facing
    convention used by the existing K optimizer. Set candidate_dtheta_is_deg=True
    when passing degree-valued candidates.
    """

    FINAL_SELECT_OBJECTIVE_SEMANTICS = (
        "future_tolerance",
        "ring_hole_offset",
        "relative_error",
    )

    def __init__(
        self,
        cfg,
        prefix_ctx: B12PrefixContext,
        *,
        eval_cfg: Optional[B12PrefixEvalConfig] = None,
        predictor_vertical=None,
        predictor_inclined=None,
        device=None,
        dtype=torch.float64,
        debug: bool = False,
    ):
        if eval_cfg is None:
            eval_cfg = B12PrefixEvalConfig()
        if device is None:
            device = prefix_ctx.block_u.device

        self.cfg = cfg
        self.prefix_ctx = prefix_ctx
        self.eval_cfg = eval_cfg
        self.predictor_vertical = predictor_vertical
        self.predictor_inclined = predictor_inclined
        self.device = device
        self.dtype = dtype
        self.debug = debug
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

    def _prefix_batch(self, N: int) -> Dict[str, Any]:
        ctx = self.prefix_ctx
        device = self.device
        dtype = self.dtype

        block_u = ctx.block_u.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        block_d = ctx.block_d_after_a3.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        r_z_org = ctx.r_z_org.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()

        multi = {
            k: v.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1).clone()
            for k, v in ctx.multi_standards.items()
        }

        Rz_A1 = ctx.Rz_A1.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        Rz_A3 = ctx.Rz_A3.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()

        V_l1 = torch.einsum("nij,nj->ni", Rz_A1, multi["l1"])
        V_r1 = torch.einsum("nij,nj->ni", Rz_A3, multi["r1"])

        a1_out = {
            "global_errors_left_batch": {
                "l1": ctx.global_errors_left["l1"].to(device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(N, -1)
                .clone()
            },
            "V_l1_batch": V_l1,
            "Rz_A1_batch": Rz_A1,
        }
        a3_out = {
            "global_errors_right_batch": {
                "r1": ctx.global_errors_right["r1"].to(device=device, dtype=dtype)
                .unsqueeze(0)
                .expand(N, -1)
                .clone()
            },
            "V_r1_batch": V_r1,
            "Rz_A3_batch": Rz_A3,
        }

        return {
            "block_u_batch": block_u,
            "block_d_after_a3_batch": block_d,
            "r_z_org_batch": r_z_org,
            "multi_standards_batch": multi,
            "Rz_A1_batch": Rz_A1,
            "Rz_A3_batch": Rz_A3,
            "a1_out": a1_out,
            "a3_out": a3_out,
        }

    def _coerce_candidates(self, X: torch.Tensor, *, candidate_dtheta_is_deg: bool) -> torch.Tensor:
        X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        if X.ndim != 2 or int(X.shape[1]) != 6:
            raise ValueError(f"B1/B2 candidates must have shape (N,6), got {tuple(X.shape)}")

        forced = X.clone()
        if candidate_dtheta_is_deg:
            forced[:, 2] = torch.deg2rad(forced[:, 2])
            forced[:, 5] = torch.deg2rad(forced[:, 5])
        return forced

    @staticmethod
    def _block_u_next_from_b12(block_d_after_b12: torch.Tensor, cfg) -> torch.Tensor:
        ring_width = float(getattr(cfg, "ring_width", 1500.0))
        block_u_next = block_d_after_b12.clone()
        block_u_next[:, :, 2] += ring_width
        return block_u_next

    def _count_objective(self, k_count: torch.Tensor, a1_count: torch.Tensor, b2_count: torch.Tensor) -> torch.Tensor:
        return compute_b12_count_score(
            k_count,
            a1_count,
            b2_count,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def evaluate_x_batch(
        self,
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool = False,
        k_candidates: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a batch of B1/B2 candidates.

        Returns a dict containing:
            feasible: (N,) bool
            G: (N,3) max-oriented objectives
            raw: dict of raw counts and distance/error terms
            b1_out / b2_out: assembly outputs for optional debugging/reuse
        """
        forced = self._coerce_candidates(X, candidate_dtheta_is_deg=candidate_dtheta_is_deg)
        N = int(forced.shape[0])

        if N == 0:
            return {
                "feasible": torch.empty((0,), device=self.device, dtype=torch.bool),
                "G": torch.empty((0, 3), device=self.device, dtype=self.dtype),
                "raw": {},
                "b1_out": {},
                "b2_out": {},
            }

        pb = self._prefix_batch(N)

        b1_forced = forced[:, 0:3]
        b2_forced = forced[:, 3:6]

        b1_out = target_b1_forced_batch_rad(
            pb["block_u_batch"],
            pb["block_d_after_a3_batch"],
            self.prefix_ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a1_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=b1_forced,
            predictor=self.predictor_vertical,
            debug=self.debug,
        )

        b2_out = target_b2_forced_batch_rad(
            pb["block_u_batch"],
            b1_out["block_d_batch"],
            self.prefix_ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            pb["a3_out"],
            self.cfg,
            int(self.eval_cfg.h1),
            int(self.eval_cfg.h2),
            int(self.eval_cfg.h3),
            forced_err_batch=b2_forced,
            predictor=self.predictor_vertical,
            debug=self.debug,
        )

        feasible_b12 = b1_out["mask_success"] & b2_out["mask_success"]

        G = torch.full(
            (N, 3),
            float(self.eval_cfg.invalid_obj),
            device=self.device,
            dtype=self.dtype,
        )

        zero_counts = torch.zeros((N,), device=self.device, dtype=torch.int64)
        raw: Dict[str, torch.Tensor] = {
            "k_count": zero_counts.clone(),
            "a1_count": zero_counts.clone(),
            "b2_count": zero_counts.clone(),
            "count_score": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "b1_hole_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "b2_hole_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "hole_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "b1_relative_error_norm": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "b2_relative_error_norm": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "relative_error_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
        }

        valid_idx = torch.nonzero(feasible_b12, as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            return {
                "feasible": feasible_b12,
                "G": G,
                "raw": raw,
                "b1_out": b1_out,
                "b2_out": b2_out,
            }

        idx = valid_idx

        k_grid_cfg = get_b12_downstream_k_grid_config(self.cfg)
        k_count = count_k_feasible_batch_from_fixed_b12_contexts(
            block_u_batch=pb["block_u_batch"][idx],
            block_d_before_k_batch=b2_out["block_d_batch"][idx],
            degrees=self.prefix_ctx.degrees,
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
            k_candidates=k_candidates,
            dx_range=k_grid_cfg["dx_range"],
            dy_range=k_grid_cfg["dy_range"],
            dtheta_deg_range=k_grid_cfg["dtheta_deg_range"],
            dx_step=k_grid_cfg["dx_step"],
            dy_step=k_grid_cfg["dy_step"],
            dtheta_step_deg=k_grid_cfg["dtheta_step_deg"],
            k_chunk=int(self.eval_cfg.k_chunk),
            return_details=False,
            debug=False,
        )

        block_u_next = self._block_u_next_from_b12(b2_out["block_d_batch"][idx], self.cfg)

        a1_count = count_a1_rigid_feasible_batch_triangle_rhs(
            block_u_next,
            self.cfg,
            h1=int(self.eval_cfg.h1),
            h2=int(self.eval_cfg.h2),
            h3=int(self.eval_cfg.h3),
            return_details=False,
            pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
            theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
            prepared_grid=self.prepared_grid_next_a1,
            debug=False,
        )

        b2_count = count_b2_rigid_feasible_batch_triangle_rhs(
            block_u_next,
            self.cfg,
            h1=int(self.eval_cfg.h1),
            h2=int(self.eval_cfg.h2),
            h3=int(self.eval_cfg.h3),
            return_details=False,
            pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
            theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
            prepared_grid=self.prepared_grid_next_b2,
            debug=False,
        )

        count_score = self._count_objective(k_count, a1_count, b2_count)
        downstream_ok = (k_count > 0) & (a1_count > 0) & (b2_count > 0)
        objective_idx = idx[downstream_ok]
        feasible_b12[idx[~downstream_ok]] = False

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

        G[objective_idx, 0] = count_score[downstream_ok]
        hole_ref = float(self.eval_cfg.hole_offset_ref)
        rel_ref = float(self.eval_cfg.relative_error_ref)
        if hole_ref <= 0:
            raise ValueError("eval_cfg.hole_offset_ref must be > 0")
        if rel_ref <= 0:
            raise ValueError("eval_cfg.relative_error_ref must be > 0")

        G[objective_idx, 1] = torch.clamp(
            1.0 - hole_offset_sum[downstream_ok] / hole_ref, min=-1.0, max=1.0
        )
        G[objective_idx, 2] = torch.clamp(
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

        return {
            "feasible": feasible_b12,
            "G": G,
            "raw": raw,
            "b1_out": b1_out,
            "b2_out": b2_out,
        }
