from __future__ import annotations

"""
A2 prefix-state evaluator for MOEA/D.

The evaluator scores target A2 candidates on prefix states that already contain
the previous ring through B1. For each candidate A2 rigid-triangle pose it:

1. assembles A2 deterministically from [dx, dy, dtheta];
2. rejects candidates whose three A2 rods miss their receiving holes;
3. counts downstream A1 and A3 rigid+vertical-seam feasible poses;
4. returns three objectives.

Objective convention
--------------------
Returned G is max-oriented by default:
    G[:,0] = transformed downstream A1 count, larger is better
    G[:,1] = transformed downstream A3 count, larger is better
    G[:,2] = normalized current A2 insertion offset score, larger is better

The raw offset sum is also returned as `raw["a2_offset_sum"]`; smaller is better.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Union

import time
import torch

from AOCTO_moead.a2.prefix import A2PrefixCollectionResult, A2PrefixContext
from assembly.standard_a2 import update_a2_pose_after_assembly_batch
from tri_insertion.a13 import (
    count_a1_a3_rigid_feasible_batch_for_a2_contexts,
    prepare_a1_a3_rigid_search_grid,
)


@dataclass
class A2PrefixEvalConfig:
    """Configuration for A2 candidate evaluation."""

    invalid_obj: float = -1e12

    # Current A2 offset objective: 1 - offset_sum / a2_offset_ref.
    a2_offset_ref: float = 2.4

    rigid_pos_chunk: int = 64
    rigid_theta_chunk: int = 8

    h1: int = 2
    h2: int = 3
    h3: int = 4


def _as_prefix_list(
    prefix_input: Union[A2PrefixContext, A2PrefixCollectionResult, Sequence[A2PrefixContext]],
) -> list[A2PrefixContext]:
    if isinstance(prefix_input, A2PrefixContext):
        return [prefix_input]
    if isinstance(prefix_input, A2PrefixCollectionResult):
        return list(prefix_input.prefix_list)
    return list(prefix_input)


class A2PrefixEvaluator:
    """
    Evaluate A2 candidates on one or many prefix states.

    Candidate shape for one prefix is (N, 3):
        [dx_a2, dy_a2, dtheta_a2]

    By default dtheta is interpreted as radians. Set
    candidate_dtheta_is_deg=True when passing degree-valued candidates.
    """

    FINAL_SELECT_OBJECTIVE_SEMANTICS = (
        "a1_future_count",
        "a3_future_count",
        "ring_hole_offset",
    )

    def __init__(
        self,
        cfg,
        prefix_ctx: Optional[A2PrefixContext] = None,
        *,
        eval_cfg: Optional[A2PrefixEvalConfig] = None,
        predictor_vertical=None,
        interval_cfg_a1=None,
        interval_cfg_a3=None,
        device=None,
        dtype=torch.float64,
        debug: bool = False,
    ):
        if eval_cfg is None:
            eval_cfg = A2PrefixEvalConfig()
        if device is None and prefix_ctx is not None:
            device = prefix_ctx.block_u.device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cfg = cfg
        self.prefix_ctx = prefix_ctx
        self.eval_cfg = eval_cfg
        self.predictor_vertical = predictor_vertical
        self.interval_cfg_a1 = interval_cfg_a1
        self.interval_cfg_a3 = interval_cfg_a3
        self.device = device
        self.dtype = dtype
        self.debug = debug
        self._profile_eval: Optional[Dict[str, Any]] = None
        self.prepared_grid_a1 = prepare_a1_a3_rigid_search_grid(
            side="a1",
            cfg=self.cfg,
            interval_cfg=self.interval_cfg_a1,
            device=self.device,
            dtype=self.dtype,
        )
        self.prepared_grid_a3 = prepare_a1_a3_rigid_search_grid(
            side="a3",
            cfg=self.cfg,
            interval_cfg=self.interval_cfg_a3,
            device=self.device,
            dtype=self.dtype,
        )

    def _profile_now(self) -> float:
        return time.perf_counter()

    def _coerce_candidates(self, X: torch.Tensor, *, candidate_dtheta_is_deg: bool) -> torch.Tensor:
        X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        if X.ndim != 2 or int(X.shape[1]) != 3:
            raise ValueError(f"A2 candidates must have shape (N,3), got {tuple(X.shape)}")
        forced_deg = X.clone()
        if not candidate_dtheta_is_deg:
            forced_deg[:, 2] = torch.rad2deg(forced_deg[:, 2])
        return forced_deg

    def _prefix_batch(self, N: int, prefix_ctx: Optional[A2PrefixContext] = None) -> Dict[str, Any]:
        ctx = self.prefix_ctx if prefix_ctx is None else prefix_ctx
        if ctx is None:
            raise ValueError("prefix_ctx must be provided for single-prefix evaluation")

        device = self.device
        dtype = self.dtype
        block_u_next = ctx.block_u.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        block_d0 = torch.zeros_like(block_u_next)
        r_z_org = ctx.r_z_org.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1, -1).clone()
        multi = {
            k: v.to(device=device, dtype=dtype).unsqueeze(0).expand(N, -1).clone()
            for k, v in ctx.multi_standards.items()
        }

        return {
            "block_u_next_batch": block_u_next,
            "block_d_start_batch": block_d0,
            "r_z_org_batch": r_z_org,
            "multi_standards_batch": multi,
            "theta_rad_sum_before_batch": ctx.theta_rad_sum_new.to(device=device, dtype=dtype).view(1).expand(N).clone(),
            "degrees": ctx.degrees,
            "standards": ctx.standards,
            "ring_num": int(ctx.ring_num) + 1,
        }

    @staticmethod
    def _stack_prefix_batch(prefix_list: Sequence[A2PrefixContext], *, cfg, device, dtype) -> Dict[str, Any]:
        if len(prefix_list) == 0:
            raise ValueError("prefix_list is empty")

        block_u_next = torch.stack(
            [ctx.block_u.to(device=device, dtype=dtype) for ctx in prefix_list],
            dim=0,
        ).contiguous()

        first = prefix_list[0]
        multi_keys = list(first.multi_standards.keys())
        multi = {
            k: torch.stack([ctx.multi_standards[k].to(device=device, dtype=dtype) for ctx in prefix_list], dim=0)
            .contiguous()
            for k in multi_keys
        }
        r_z_org = torch.stack([ctx.r_z_org.to(device=device, dtype=dtype) for ctx in prefix_list], dim=0).contiguous()
        theta_before = torch.stack(
            [ctx.theta_rad_sum_new.to(device=device, dtype=dtype).reshape(()) for ctx in prefix_list],
            dim=0,
        ).contiguous()

        return {
            "block_u_next_batch": block_u_next,
            "block_d_start_batch": torch.zeros_like(block_u_next),
            "r_z_org_batch": r_z_org,
            "multi_standards_batch": multi,
            "theta_rad_sum_before_batch": theta_before,
            "degrees": first.degrees,
            "standards": first.standards,
            "ring_num": int(first.ring_num) + 1,
        }

    def _count_objective(self, count: torch.Tensor) -> torch.Tensor:
        x = count.to(device=self.device, dtype=self.dtype)
        score = 2.0 * torch.log10((x + 1.0) / 5001.0)
        return torch.clamp(score, min=-1.0, max=1.0)

    def _offset_objective(self, offset_sum: torch.Tensor) -> torch.Tensor:
        ref = float(self.eval_cfg.a2_offset_ref)
        if ref <= 0:
            raise ValueError("eval_cfg.a2_offset_ref must be > 0")
        return torch.clamp(1.0 - offset_sum.to(dtype=self.dtype) / ref, min=-1.0, max=1.0)

    def _coerce_candidates_by_prefix(
        self,
        prefix_list: Sequence[A2PrefixContext],
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool,
    ) -> torch.Tensor:
        X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        if X.ndim == 2:
            forced = self._coerce_candidates(X, candidate_dtheta_is_deg=candidate_dtheta_is_deg)
            return forced.unsqueeze(0).expand(len(prefix_list), -1, -1).clone()
        if X.ndim == 3 and int(X.shape[0]) == len(prefix_list) and int(X.shape[2]) == 3:
            forced = X.clone()
            if not candidate_dtheta_is_deg:
                forced[:, :, 2] = torch.rad2deg(forced[:, :, 2])
            return forced
        raise ValueError(
            f"X must have shape (N,3) or (P,N,3) with P={len(prefix_list)}, got {tuple(X.shape)}"
        )

    @torch.no_grad()
    def _assemble_a2_forced_batch_deg(self, pb: Dict[str, Any], forced_deg: torch.Tensor) -> Dict[str, torch.Tensor]:
        block_u = pb["block_u_next_batch"]
        block_d = pb["block_d_start_batch"].clone()
        device = block_u.device
        dtype = block_u.dtype
        N = int(block_u.shape[0])

        h1 = int(self.eval_cfg.h1)
        h2 = int(self.eval_cfg.h2)
        h3 = int(self.eval_cfg.h3)

        c1 = block_u[:, h1, :2]
        c2 = block_u[:, h2, :2]
        c3 = block_u[:, h3, :2]
        z_ring = block_u[:, h2, 2]

        a_s = float(getattr(self.cfg, "a2_edge_short"))
        a_l = float(getattr(self.cfg, "a2_edge_long"))
        cos_gamma = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
        cos_gamma = max(-1.0, min(1.0, cos_gamma))
        gamma_abs = torch.acos(torch.tensor(cos_gamma, device=device, dtype=dtype))

        ex = c1 - c2
        ex = ex / torch.linalg.norm(ex, dim=1, keepdim=True).clamp_min(1e-12)
        ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)
        v3 = c3 - c2
        cross_val = ex[:, 0] * v3[:, 1] - ex[:, 1] * v3[:, 0]
        gamma = torch.where(cross_val >= 0.0, gamma_abs, -gamma_abs)

        dx = forced_deg[:, 0].to(device=device, dtype=dtype)
        dy = forced_deg[:, 1].to(device=device, dtype=dtype)
        dtheta = torch.deg2rad(forced_deg[:, 2].to(device=device, dtype=dtype))

        t = dx[:, None] * ex + dy[:, None] * ey
        o2 = c2 + t
        dir_21 = torch.cos(dtheta)[:, None] * ex + torch.sin(dtheta)[:, None] * ey
        dir_23 = torch.cos(dtheta + gamma)[:, None] * ex + torch.sin(dtheta + gamma)[:, None] * ey
        o1 = o2 + a_s * dir_21
        o3 = o2 + a_s * dir_23

        allowance = float(getattr(self.cfg, "target_a2_allowance"))
        d1 = torch.linalg.norm(o1 - c1, dim=1)
        d2 = torch.linalg.norm(o2 - c2, dim=1)
        d3 = torch.linalg.norm(o3 - c3, dim=1)
        mask_success = (d1 <= allowance) & (d2 <= allowance) & (d3 <= allowance)

        block_d[:, 0, 0:2] = o1
        block_d[:, 1, 0:2] = o2
        block_d[:, 2, 0:2] = o3
        block_d[:, 0, 2] = z_ring
        block_d[:, 1, 2] = z_ring
        block_d[:, 2, 2] = z_ring

        return {
            "block_d_after_a2_batch": block_d,
            "mask_success": mask_success,
            "d1_batch": d1,
            "d2_batch": d2,
            "d3_batch": d3,
            "offset_sum_batch": d1 + d2 + d3,
        }

    @torch.no_grad()
    def evaluate_x_batch(
        self,
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a batch of A2 candidates on this evaluator's single prefix."""
        if self.prefix_ctx is None:
            raise ValueError("A2PrefixEvaluator.evaluate_x_batch requires prefix_ctx in __init__")
        forced_deg = self._coerce_candidates(X, candidate_dtheta_is_deg=candidate_dtheta_is_deg)
        return self._evaluate_for_prefix_batch([self.prefix_ctx], forced_deg.unsqueeze(0), candidate_dtheta_is_deg=True)[0]

    @torch.no_grad()
    def evaluate_prefix_batch(
        self,
        prefix_input: Union[A2PrefixContext, A2PrefixCollectionResult, Sequence[A2PrefixContext]],
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool = False,
    ) -> list[Dict[str, Any]]:
        """
        Evaluate candidates for many prefixes.

        X can have shape:
            (N,3): the same candidate batch is evaluated for every prefix;
            (P,N,3): each prefix has its own candidate batch.
        """
        prefix_list = _as_prefix_list(prefix_input)
        if len(prefix_list) == 0:
            return []

        forced = self._coerce_candidates_by_prefix(
            prefix_list,
            X,
            candidate_dtheta_is_deg=candidate_dtheta_is_deg,
        )
        return self._evaluate_for_prefix_batch(prefix_list, forced, candidate_dtheta_is_deg=True)

    @torch.no_grad()
    def evaluate_self_feasible_prefix_batch(
        self,
        prefix_input: Union[A2PrefixContext, A2PrefixCollectionResult, Sequence[A2PrefixContext]],
        X: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool = False,
    ) -> list[torch.Tensor]:
        """
        Evaluate only A2 self insertion feasibility.

        `X` accepts (N,3) shared candidates or (P,N,3) per-prefix candidates.
        Input dtheta is radians unless `candidate_dtheta_is_deg=True`.
        Returns one bool mask `(N,)` per prefix and does not evaluate A1/A3.
        """
        prefix_list = _as_prefix_list(prefix_input)
        if len(prefix_list) == 0:
            return []
        forced = self._coerce_candidates_by_prefix(
            prefix_list,
            X,
            candidate_dtheta_is_deg=candidate_dtheta_is_deg,
        )
        return self._evaluate_self_feasible_for_prefix_batch(prefix_list, forced)

    @torch.no_grad()
    def _evaluate_self_feasible_for_prefix_batch(
        self,
        prefix_list: Sequence[A2PrefixContext],
        forced_deg_by_prefix: torch.Tensor,
    ) -> list[torch.Tensor]:
        P = len(prefix_list)
        if P == 0:
            return []
        if forced_deg_by_prefix.ndim != 3 or int(forced_deg_by_prefix.shape[0]) != P or int(forced_deg_by_prefix.shape[2]) != 3:
            raise ValueError(f"forced_deg_by_prefix must have shape (P,N,3), got {tuple(forced_deg_by_prefix.shape)}")
        N = int(forced_deg_by_prefix.shape[1])
        if N == 0:
            return [torch.empty((0,), device=self.device, dtype=torch.bool) for _ in range(P)]

        flat_prefixes = []
        flat_candidates = []
        for p, ctx in enumerate(prefix_list):
            flat_prefixes.extend([ctx] * N)
            flat_candidates.append(forced_deg_by_prefix[p])
        forced_flat = torch.cat(flat_candidates, dim=0).to(device=self.device, dtype=self.dtype)
        pb = self._stack_prefix_batch(flat_prefixes, cfg=self.cfg, device=self.device, dtype=self.dtype)
        a2_out = self._assemble_a2_forced_batch_deg(pb, forced_flat)
        feasible_flat = a2_out["mask_success"].clone()
        return [feasible_flat[p * N : (p + 1) * N].clone() for p in range(P)]

    @torch.no_grad()
    def _evaluate_for_prefix_batch(
        self,
        prefix_list: Sequence[A2PrefixContext],
        forced_deg_by_prefix: torch.Tensor,
        *,
        candidate_dtheta_is_deg: bool,
    ) -> list[Dict[str, Any]]:
        del candidate_dtheta_is_deg
        P = len(prefix_list)
        if P == 0:
            return []
        if forced_deg_by_prefix.ndim != 3 or int(forced_deg_by_prefix.shape[0]) != P or int(forced_deg_by_prefix.shape[2]) != 3:
            raise ValueError(f"forced_deg_by_prefix must have shape (P,N,3), got {tuple(forced_deg_by_prefix.shape)}")

        N = int(forced_deg_by_prefix.shape[1])
        if N == 0:
            return [
                {
                    "feasible": torch.empty((0,), device=self.device, dtype=torch.bool),
                    "G": torch.empty((0, 3), device=self.device, dtype=self.dtype),
                    "raw": {},
                    "a2_out": {},
                }
                for _ in range(P)
            ]

        profile = self._profile_eval if isinstance(self._profile_eval, dict) else None
        workload = getattr(self, "_workload_eval", None)
        collect_workload = isinstance(workload, dict)
        profile_phase = str(getattr(self, "_profile_phase", "") or "")
        t_total0 = self._profile_now() if profile is not None else 0.0
        self_time = 0.0
        downstream_count_time = 0.0
        downstream_ring_geom_time = 0.0
        downstream_seam_geom_time = 0.0

        flat_prefixes = []
        flat_candidates = []
        for p, ctx in enumerate(prefix_list):
            flat_prefixes.extend([ctx] * N)
            flat_candidates.append(forced_deg_by_prefix[p])
        forced_flat = torch.cat(flat_candidates, dim=0).to(device=self.device, dtype=self.dtype)

        pb = self._stack_prefix_batch(flat_prefixes, cfg=self.cfg, device=self.device, dtype=self.dtype)
        t_self0 = self._profile_now() if profile is not None else 0.0
        a2_out = self._assemble_a2_forced_batch_deg(pb, forced_flat)
        if profile is not None:
            self_time = self._profile_now() - t_self0
        feasible_flat = a2_out["mask_success"].clone()
        if collect_workload:
            workload["eval_candidates"] += int(P * N)
            workload["a2_self"] += int(P * N)
            workload["a2_self_success"] += int(feasible_flat.sum().item())

        G_flat = torch.full((P * N, 3), float(self.eval_cfg.invalid_obj), device=self.device, dtype=self.dtype)
        zero_counts = torch.zeros((P * N,), device=self.device, dtype=torch.int64)
        raw_flat: Dict[str, torch.Tensor] = {
            "a1_count": zero_counts.clone(),
            "a3_count": zero_counts.clone(),
            "a13_pair_count": zero_counts.clone(),
            "a1_count_score": torch.full((P * N,), float("nan"), device=self.device, dtype=self.dtype),
            "a3_count_score": torch.full((P * N,), float("nan"), device=self.device, dtype=self.dtype),
            "a2_offset_sum": a2_out["offset_sum_batch"].clone(),
            "a2_d1": a2_out["d1_batch"].clone(),
            "a2_d2": a2_out["d2_batch"].clone(),
            "a2_d3": a2_out["d3_batch"].clone(),
            "theta_rad_after_a2": torch.full((P * N,), float("nan"), device=self.device, dtype=self.dtype),
            "theta_rad_sum_after_a2": torch.full((P * N,), float("nan"), device=self.device, dtype=self.dtype),
        }

        valid_idx = torch.nonzero(feasible_flat, as_tuple=False).flatten()
        counts = None
        if valid_idx.numel() > 0:
            t_count0 = self._profile_now() if profile is not None else 0.0
            downstream_profile: Optional[Dict[str, float]] = {} if profile is not None else None
            pose_after_a2 = update_a2_pose_after_assembly_batch(
                pb["block_u_next_batch"][valid_idx],
                a2_out["block_d_after_a2_batch"][valid_idx],
                pb["theta_rad_sum_before_batch"][valid_idx],
                pb["standards"],
            )
            counts = count_a1_a3_rigid_feasible_batch_for_a2_contexts(
                block_u_batch=pb["block_u_next_batch"][valid_idx],
                block_d_after_a2_batch=a2_out["block_d_after_a2_batch"][valid_idx],
                degrees=pb["degrees"],
                r_z_org_batch=pose_after_a2["r_z_org_batch"],
                multi_standards_batch=pose_after_a2["multi_standards_batch"],
                cfg=self.cfg,
                h1=int(self.eval_cfg.h1),
                h2=int(self.eval_cfg.h2),
                h3=int(self.eval_cfg.h3),
                interval_cfg_a1=self.interval_cfg_a1,
                interval_cfg_a3=self.interval_cfg_a3,
                predictor_vertical=self.predictor_vertical,
                profile=downstream_profile,
                return_details=True,
                pos_chunk=int(self.eval_cfg.rigid_pos_chunk),
                theta_chunk=int(self.eval_cfg.rigid_theta_chunk),
                prepared_grid_a1=self.prepared_grid_a1,
                prepared_grid_a3=self.prepared_grid_a3,
                debug=False,
            )

            a1_score = self._count_objective(counts["a1_count"])
            a3_score = self._count_objective(counts["a3_count"])
            offset_score = self._offset_objective(a2_out["offset_sum_batch"][valid_idx])
            downstream_ok = (counts["a1_count"] > 0) & (counts["a3_count"] > 0)
            objective_idx = valid_idx[downstream_ok]
            feasible_flat[valid_idx[~downstream_ok]] = False

            G_flat[objective_idx, 0] = a1_score[downstream_ok]
            G_flat[objective_idx, 1] = a3_score[downstream_ok]
            G_flat[objective_idx, 2] = offset_score[downstream_ok]

            raw_flat["a1_count"][valid_idx] = counts["a1_count"]
            raw_flat["a3_count"][valid_idx] = counts["a3_count"]
            raw_flat["a13_pair_count"][valid_idx] = counts["pair_count"]
            raw_flat["a1_count_score"][valid_idx] = a1_score
            raw_flat["a3_count_score"][valid_idx] = a3_score
            raw_flat["theta_rad_after_a2"][valid_idx] = pose_after_a2["theta_rad_batch"]
            raw_flat["theta_rad_sum_after_a2"][valid_idx] = pose_after_a2["theta_rad_sum_batch"]
            if profile is not None:
                downstream_count_time = self._profile_now() - t_count0
                downstream_ring_geom_time = float((downstream_profile or {}).get("ring_geom_time", 0.0))
                downstream_seam_geom_time = float((downstream_profile or {}).get("seam_geom_time", 0.0))
            if collect_workload:
                a1_ring = int(counts["a1_ring_count"].sum().item())
                a3_ring = int(counts["a3_ring_count"].sum().item())
                a1_seam = int(counts["a1_seam_count"].sum().item())
                a3_seam = int(counts["a3_seam_count"].sum().item())
                workload["a1_ring_check_total"] += int(valid_idx.numel()) * int(counts["a1_n_total_cases"].item())
                workload["a3_ring_check_total"] += int(valid_idx.numel()) * int(counts["a3_n_total_cases"].item())
                workload["a1_ring_pass"] += a1_ring
                workload["a3_ring_pass"] += a3_ring
                workload["predictor_input"] += a1_ring + a3_ring
                workload["predictor_pass"] += a1_seam + a3_seam

        if profile is not None:
            profile["candidates"] += int(P * N)
            profile["self_success"] += int(valid_idx.numel())
            profile["self_time"] += float(self_time)
            profile["downstream_count_time"] += float(downstream_count_time)
            profile["downstream_ring_geom_time"] += float(downstream_ring_geom_time)
            profile["downstream_seam_geom_time"] += float(downstream_seam_geom_time)
            profile["downstream_geometry_time"] += float(downstream_ring_geom_time + downstream_seam_geom_time)
            profile["total_eval_time"] += float(self._profile_now() - t_total0)
            if profile_phase in {"init", "iteration"}:
                prefix = f"{profile_phase}_"
                profile[f"{prefix}candidates"] += int(P * N)
                profile[f"{prefix}self_success"] += int(valid_idx.numel())
                profile[f"{prefix}self_time"] += float(self_time)
                profile[f"{prefix}downstream_count_time"] += float(downstream_count_time)
                profile[f"{prefix}downstream_ring_geom_time"] += float(downstream_ring_geom_time)
                profile[f"{prefix}downstream_seam_geom_time"] += float(downstream_seam_geom_time)
                profile[f"{prefix}downstream_geometry_time"] += float(
                    downstream_ring_geom_time + downstream_seam_geom_time
                )
                profile[f"{prefix}total_eval_time"] += float(self._profile_now() - t_total0)

        out_list: list[Dict[str, Any]] = []
        for p in range(P):
            s = p * N
            e = s + N
            raw = {k: v[s:e].clone() for k, v in raw_flat.items()}
            a2_slice = {k: v[s:e].clone() for k, v in a2_out.items()}
            item: Dict[str, Any] = {
                "feasible": feasible_flat[s:e].clone(),
                "G": G_flat[s:e].clone(),
                "raw": raw,
                "a2_out": a2_slice,
            }
            if counts is not None:
                item["counts_all_valid_flat"] = counts
            out_list.append(item)

        return out_list
