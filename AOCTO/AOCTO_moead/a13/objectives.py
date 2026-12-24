from __future__ import annotations

"""
A1/A3 prefix-state evaluator for MOEA/D.

This evaluator works on one target-ring prefix state at a time. The prefix is
already assembled through A2. For a batch of A1/A3 candidate longitudinal seam
errors it:

1. assembles A1 and A3;
2. rejects candidates that cannot assemble A1/A3 themselves;
3. counts feasible downstream current-ring B1/B2 and next-ring A2/A3 cases;
4. returns three max-oriented objectives for MOEA/D.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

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
from AOCTO_moead.a13.prefix import A13PrefixContext


@dataclass
class A13PrefixEvalConfig:
    """Configuration for A1/A3 candidate evaluation."""

    invalid_obj: float = -1e12

    ring_offset_ref: float = 4.8
    seam_error_ref: float = 2.35

    # Downstream rigid insertion count chunks.
    rigid_pos_chunk: int = 4096
    rigid_theta_chunk: int = 8

    h1: int = 2
    h2: int = 3
    h3: int = 4


class A13PrefixEvaluator:
    """
    Evaluate A1/A3 candidates on one prefix state.

    Candidate shape is (N, 6):
        [dx_a1, dy_a1, dtheta_a1, dx_a3, dy_a3, dtheta_a3]

    By default dtheta is interpreted as radians, matching the optimizer-facing
    convention used by the existing B12 evaluator. Set
    candidate_dtheta_is_deg=True when passing degree-valued candidates.

    Objective convention
    --------------------
    Returned G is max-oriented:
        G[:,0] = 70% weakest normalized count score + 30% mean count score
        G[:,1] = normalized score for six ring-joint point offsets, larger is better
        G[:,2] = normalized score for A1-A2 plus A3-A2 seam error norms, larger is better
    """

    FINAL_SELECT_OBJECTIVE_SEMANTICS = (
        "future_tolerance",
        "ring_hole_offset",
        "relative_error",
    )

    def __init__(
        self,
        cfg,
        prefix_ctx: A13PrefixContext,
        *,
        eval_cfg: Optional[A13PrefixEvalConfig] = None,
        predictor_vertical=None,
        device=None,
        dtype=torch.float64,
        debug: bool = False,
    ):
        if eval_cfg is None:
            eval_cfg = A13PrefixEvalConfig()
        if device is None:
            device = prefix_ctx.block_u.device

        self.cfg = cfg
        self.prefix_ctx = prefix_ctx
        self.eval_cfg = eval_cfg
        self.predictor_vertical = predictor_vertical
        self.device = device
        self.dtype = dtype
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

    def _prefix_batch(self, N: int) -> Dict[str, Any]:
        ctx = self.prefix_ctx
        device = self.device
        dtype = self.dtype

        block_u = ctx.block_u.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        block_d = ctx.block_d_after_a2.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        r_z_org = ctx.r_z_org.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        multi = {
            k: v.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1).clone()
            for k, v in ctx.multi_standards.items()
        }

        return {
            "block_u_batch": block_u,
            "block_d_after_a2_batch": block_d,
            "r_z_org_batch": r_z_org,
            "multi_standards_batch": multi,
        }

    @staticmethod
    def _slice_stage_out(stage_out: Dict[str, Any], idx: torch.Tensor) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in stage_out.items():
            if isinstance(v, torch.Tensor):
                out[k] = v[idx]
            elif isinstance(v, dict):
                out[k] = {kk: vv[idx] for kk, vv in v.items()}
            else:
                out[k] = v
        return out

    def _coerce_candidates(self, X: torch.Tensor, *, candidate_dtheta_is_deg: bool) -> torch.Tensor:
        X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        if X.ndim != 2 or int(X.shape[1]) != 6:
            raise ValueError(f"A1/A3 candidates must have shape (N,6), got {tuple(X.shape)}")

        forced = X.clone()
        if candidate_dtheta_is_deg:
            forced[:, 2] = torch.deg2rad(forced[:, 2])
            forced[:, 5] = torch.deg2rad(forced[:, 5])
        return forced

    @staticmethod
    def _block_u_next_from_a13(block_d_after_a3: torch.Tensor, cfg) -> torch.Tensor:
        ring_width = float(getattr(cfg, "ring_width", 1500.0))
        block_u_next = block_d_after_a3.clone()
        block_u_next[:, :, 2] += ring_width
        return block_u_next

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

    @torch.no_grad()
    def evaluate_x_batch(
        self,
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate a batch of A1/A3 candidates.

        Returns a dict containing:
            feasible: (N,) bool
            G: (N,3) max-oriented objectives
            raw: dict of raw counts and distance/error terms
            a1_out / a3_out: assembly outputs for optional debugging/reuse
        """
        forced = self._coerce_candidates(X, candidate_dtheta_is_deg=candidate_dtheta_is_deg)
        N = int(forced.shape[0])

        if N == 0:
            return {
                "feasible": torch.empty((0,), device=self.device, dtype=torch.bool),
                "G": torch.empty((0, 3), device=self.device, dtype=self.dtype),
                "raw": {},
                "a1_out": {},
                "a3_out": {},
            }

        pb = self._prefix_batch(N)
        a1_forced = forced[:, 0:3]
        a3_forced = forced[:, 3:6]

        ctx = self.prefix_ctx
        h1 = int(self.eval_cfg.h1)
        h2 = int(self.eval_cfg.h2)
        h3 = int(self.eval_cfg.h3)

        a1_out = target_a1_forced_batch_rad(
            pb["block_u_batch"],
            pb["block_d_after_a2_batch"],
            int(ctx.ring_num),
            ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            self.cfg,
            h1,
            h2,
            h3,
            forced_err_batch=a1_forced,
            predictor=self.predictor_vertical,
            debug=self.debug,
        )

        a3_out = target_a3_forced_batch_rad(
            pb["block_u_batch"],
            a1_out["block_d_batch"],
            int(ctx.ring_num),
            ctx.degrees,
            pb["r_z_org_batch"],
            pb["multi_standards_batch"],
            self.cfg,
            h1,
            h2,
            h3,
            forced_err_batch=a3_forced,
            predictor=self.predictor_vertical,
            debug=self.debug,
        )

        feasible_a13 = a1_out["mask_success"] & a3_out["mask_success"]

        G = torch.full(
            (N, 3),
            float(self.eval_cfg.invalid_obj),
            device=self.device,
            dtype=self.dtype,
        )

        zero_counts = torch.zeros((N,), device=self.device, dtype=torch.int64)
        raw: Dict[str, torch.Tensor] = {
            "b1_count": zero_counts.clone(),
            "b2_count": zero_counts.clone(),
            "b12_pair_count": zero_counts.clone(),
            "next_a2_count": zero_counts.clone(),
            "next_a3_count": zero_counts.clone(),
            "next_a23_pair_count": zero_counts.clone(),
            "count_score": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "a1_ring_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "a3_ring_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "ring_offset_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "a1_seam_error_norm": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "a3_seam_error_norm": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
            "seam_error_sum": torch.full((N,), float("nan"), device=self.device, dtype=self.dtype),
        }

        valid_idx = torch.nonzero(feasible_a13, as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            return {
                "feasible": feasible_a13,
                "G": G,
                "raw": raw,
                "a1_out": a1_out,
                "a3_out": a3_out,
            }

        idx = valid_idx

        b12_counts = count_b12_rigid_feasible_batch_for_a13_contexts(
            block_u_batch=pb["block_u_batch"][idx],
            block_d_after_a3_batch=a3_out["block_d_batch"][idx],
            degrees=ctx.degrees,
            r_z_org_batch=pb["r_z_org_batch"][idx],
            multi_standards_batch={k: v[idx] for k, v in pb["multi_standards_batch"].items()},
            a1_out_full=self._slice_stage_out(a1_out, idx),
            a3_out_full=self._slice_stage_out(a3_out, idx),
            cfg=self.cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor_vertical=self.predictor_vertical,
            return_details=True,
            prepared_grid_b1=self.prepared_grid_b1,
            prepared_grid_b2=self.prepared_grid_b2,
            pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
            theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
            debug=False,
        )

        block_u_next = self._block_u_next_from_a13(a3_out["block_d_batch"][idx], self.cfg)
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
        feasible_a13[idx[~downstream_ok]] = False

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

        return {
            "feasible": feasible_a13,
            "G": G,
            "raw": raw,
            "a1_out": a1_out,
            "a3_out": a3_out,
            "b12_counts": b12_counts,
            "next_counts": next_counts,
        }
