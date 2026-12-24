from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch

from traditional.grid import predictor_totals, stage_candidates
from traditional.common import (
    _build_target_base_after_a2,
    _filter_first_dim,
    _put_first_dim,
    _stage_output_skip_keys,
)
from assembly.a2 import target_a2_forced_batch_rad
from assembly.a13_traditional import _target_a1_forced_batch, _target_a3_forced_batch
from assembly.b12 import target_b1_forced_batch_rad, target_b2_forced_batch_rad
from assembly.ring_zero import init_ring0
from rotation_utils import rotation_matrix


STAGE_POINT_INDICES: Dict[str, Sequence[int]] = {
    "A2": (0, 1, 2),
    "A1": (3, 4, 5),
    "B1": (6, 7, 8),
    "K": (9,),
    "B2": (10, 11, 12),
    "A3": (13, 14, 15),
}


@dataclass
class StandardSecondRingReference:
    """Zero-error standard reference positions for a requested ring."""

    block_d_second_ring: torch.Tensor
    block_u_second_ring: torch.Tensor
    theta_rad_sum_second_ring: torch.Tensor
    stage_points: Dict[str, torch.Tensor]


def _append_feasible_err_pool_parts(
    pool_parts: List[List[torch.Tensor]],
    mask: torch.Tensor,
    err_chunk: torch.Tensor,
    *,
    pool_size: int,
) -> None:
    if pool_size <= 0 or not bool(mask.any().item()):
        return
    N = int(mask.shape[0])
    for row in range(N):
        cols = torch.nonzero(mask[row], as_tuple=False).flatten()
        if cols.numel() == 0:
            continue
        if cols.numel() > pool_size:
            cols = cols[torch.randperm(int(cols.numel()), device=cols.device)[:pool_size]]
        pool_parts[row].append(err_chunk[cols].detach().cpu())


def _finalize_feasible_err_pool(
    pool_parts: List[List[torch.Tensor]],
    *,
    pool_size: int,
    device,
    dtype,
) -> torch.Tensor:
    if pool_size <= 0:
        return torch.empty((len(pool_parts), 0, 3), device=device, dtype=dtype)
    pool = torch.full((len(pool_parts), pool_size, 3), float("nan"), device=device, dtype=dtype)
    for row, parts in enumerate(pool_parts):
        if not parts:
            continue
        vals = torch.cat(parts, dim=0).to(device=device, dtype=dtype)
        if vals.shape[0] > pool_size:
            vals = vals[torch.randperm(int(vals.shape[0]), device=device)[:pool_size]]
        pool[row, : int(vals.shape[0]), :] = vals
    return pool.contiguous()


def _stage_offset_score(
    block_d_candidates: torch.Tensor,
    reference_block_d: torch.Tensor,
    stage_name: str,
) -> torch.Tensor:
    idx = STAGE_POINT_INDICES[stage_name]
    cand = block_d_candidates[:, idx, :2]
    ref = reference_block_d[idx, :2].to(device=block_d_candidates.device, dtype=block_d_candidates.dtype)
    return torch.linalg.norm(cand - ref[None, :, :], dim=2).sum(dim=1)


@torch.no_grad()
def _select_min_offset_stage_from_grid(
    *,
    stage_name: str,
    stage_fn,
    base_state: Dict[str, Any],
    block_d_start: torch.Tensor,
    grid: torch.Tensor,
    grid_chunk: int,
    reference_block_d: torch.Tensor,
    cfg,
    h1: int,
    h2: int,
    h3: int,
    predictor=None,
    extra_out: Dict[str, Any] | None = None,
    feasible_pool_size: int = 0,
    debug: bool = False,
) -> Dict[str, Any]:
    if grid_chunk <= 0:
        raise ValueError(f"{stage_name} grid_chunk must be > 0")
    if stage_name not in STAGE_POINT_INDICES:
        raise KeyError(f"unknown stage for reference offset: {stage_name}")

    device = block_d_start.device
    dtype = block_d_start.dtype
    N = int(block_d_start.shape[0])
    grid = grid.to(device=device, dtype=dtype)
    reference_block_d = reference_block_d.to(device=device, dtype=dtype)
    K_total = int(grid.shape[0])

    best_score = torch.full((N,), float("inf"), device=device, dtype=dtype)
    chosen_block_d = block_d_start.clone()
    chosen_err = torch.full((N, 3), float("nan"), device=device, dtype=dtype)
    chosen_grid_idx = torch.full((N,), -1, device=device, dtype=torch.long)
    selected_out: Dict[str, Any] = {}
    feasible_counts = torch.zeros((N,), device=device, dtype=torch.long)
    pool_parts: List[List[torch.Tensor]] = [[] for _ in range(N)]
    totals = predictor_totals()
    candidates = stage_candidates(
        stage_name=stage_name, stage_fn=stage_fn, base_state=base_state,
        block_d_start=block_d_start, grid=grid, grid_chunk=grid_chunk, cfg=cfg,
        h1=h1, h2=h2, h3=h3, predictor=predictor, extra_out=extra_out,
        debug=debug, totals=totals,
    )
    for gs, valid_cols, err_chunk, out, mask in candidates:
        C = len(err_chunk)
        feasible_counts += mask.sum(dim=1).to(torch.long)
        _append_feasible_err_pool_parts(pool_parts, mask, err_chunk, pool_size=int(feasible_pool_size))
        if not bool(mask.any().item()):
            continue

        scores = _stage_offset_score(out["block_d_batch"], reference_block_d, stage_name).reshape(N, C)
        scores = scores.masked_fill(~mask, float("inf"))
        chunk_best_score, chunk_best_col = scores.min(dim=1)
        update_rows = torch.nonzero(chunk_best_score < best_score, as_tuple=False).flatten()
        if update_rows.numel() == 0:
            continue
        src_cols = chunk_best_col[update_rows]
        src_flat = update_rows * C + src_cols
        best_score[update_rows] = chunk_best_score[update_rows]
        chosen_block_d[update_rows] = out["block_d_batch"][src_flat]
        chosen_err[update_rows] = err_chunk[src_cols]
        chosen_grid_idx[update_rows] = gs + valid_cols[src_cols]
        for key, val in out.items():
            if key in _stage_output_skip_keys():
                continue
            _put_first_dim(selected_out, key, val, update_rows, src_flat, N)

    done = torch.isfinite(best_score)
    keep = torch.nonzero(done, as_tuple=False).flatten()
    return {
        "mask_success": done,
        "keep_rows": keep,
        "block_d_batch": chosen_block_d[keep].contiguous(),
        "forced_err_batch": chosen_err[keep].contiguous(),
        "grid_indices": chosen_grid_idx[keep].contiguous(),
        "feasible_count_all_batch": feasible_counts.contiguous(),
        "feasible_count_batch": feasible_counts[keep].contiguous(),
        "feasible_err_pool_batch": _finalize_feasible_err_pool(
            pool_parts,
            pool_size=int(feasible_pool_size),
            device=device,
            dtype=dtype,
        ),
        "offset_score_batch": best_score[keep].contiguous(),
        "out": _filter_first_dim(selected_out, keep),
        "stats": {
            f"{stage_name.lower()}_grid_total": int(K_total),
            f"{stage_name.lower()}_completed": int(keep.numel()),
            f"{stage_name.lower()}_failed": int(N - int(keep.numel())),
            f"{stage_name.lower()}_feasible_count_total": int(feasible_counts.sum().item()),
            f"{stage_name.lower()}_predictor_logical_input_total": totals["predictor_logical_input"],
            f"{stage_name.lower()}_predictor_actual_input_total": totals["predictor_actual_input"],
            f"{stage_name.lower()}_predictor_unique_pass_total": totals["predictor_unique_pass"],
            f"{stage_name.lower()}_predictor_logical_pass_total": totals["predictor_logical_pass"],
            f"{stage_name.lower()}_final_feasible_total": int(feasible_counts.sum().item()),
        },
    }


@torch.no_grad()
def _assemble_k_zero_geometry_for_reference(
    *,
    block_d_before_k_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    multi_standards_batch: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    Rz_A1_batch: torch.Tensor,
    Rz_B1_batch: torch.Tensor,
    p_l2_u_batch: torch.Tensor,
) -> torch.Tensor:
    device = block_d_before_k_batch.device
    dtype = block_d_before_k_batch.dtype
    r_z_org_batch = r_z_org_batch.to(device=device, dtype=dtype)
    Rz_A1_batch = Rz_A1_batch.to(device=device, dtype=dtype)
    Rz_B1_batch = Rz_B1_batch.to(device=device, dtype=dtype)
    p_l2_u_batch = p_l2_u_batch.to(device=device, dtype=dtype)
    multi = {k: v.to(device=device, dtype=dtype) for k, v in multi_standards_batch.items()}

    R_l3 = rotation_matrix(degrees["l3"][2]).to(device=device, dtype=dtype)
    R_chain_left = torch.bmm(Rz_B1_batch, Rz_A1_batch)
    k_lh_ref = torch.einsum("pij,pj->pi", R_chain_left, multi["klh"])

    P = int(block_d_before_k_batch.shape[0])
    zero_err = torch.zeros((P, 3), device=device, dtype=dtype)
    gerr = torch.einsum("ij,pj->pi", R_l3, zero_err)
    gerr = torch.einsum("pij,pj->pi", R_chain_left, gerr)
    mgerr = torch.einsum("pij,pj->pi", r_z_org_batch, gerr)

    klu = p_l2_u_batch + mgerr
    klh = klu + k_lh_ref
    klh[:, 2] = block_d_before_k_batch[:, 0, 2]

    block_d_with_k = block_d_before_k_batch.clone()
    block_d_with_k[:, 9, :] = klh
    return block_d_with_k.contiguous()


@torch.no_grad()
def build_standard_second_ring_reference(
    cfg,
    *,
    degrees: Dict[str, torch.Tensor] | None = None,
    standards: Dict[str, torch.Tensor] | None = None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    situation: str = "situation1",
    device=None,
    dtype=torch.float64,
    predictor_vertical=None,
    predictor_inclined=None,
    target_ring: int = 2,
    debug: bool = False,
) -> StandardSecondRingReference:
    """Build zero-error standard positions for all segments of target_ring."""
    target_ring = int(target_ring)
    if target_ring < 1:
        raise ValueError(f"target_ring must be >= 1, got {target_ring}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_u0, _, ring0_degrees, ring0_standards, theta_sum0 = init_ring0(device=device, dtype=dtype)
    if degrees is None:
        degrees = ring0_degrees
    if standards is None:
        standards = ring0_standards
    theta_sum = torch.as_tensor(theta_sum0, device=device, dtype=dtype).reshape(1)
    block_u = block_u0.unsqueeze(0).to(device=device, dtype=dtype)
    zero_grid = torch.zeros((1, 3), device=device, dtype=dtype)

    for ring_idx in range(1, target_ring + 1):
        block_d0 = torch.zeros_like(block_u)
        base0 = {
            "block_u_batch": block_u,
            "block_d_batch": block_d0,
            "theta_rad_sum_new_batch": theta_sum,
            "r_z_org_batch": torch.empty((1, 3, 3), device=device, dtype=dtype),
            "multi_standards_batch": {},
            "degrees": degrees,
            "standards": standards,
            "target_ring": ring_idx,
        }
        a2 = _select_min_offset_stage_from_grid(
            stage_name="A2",
            stage_fn=target_a2_forced_batch_rad,
            base_state=base0,
            block_d_start=block_d0,
            grid=zero_grid,
            grid_chunk=1,
            reference_block_d=block_d0[0],
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            debug=debug,
        )
        if int(a2["keep_rows"].numel()) != 1:
            raise RuntimeError(f"standard reference ring {ring_idx} A2 zero-error assembly failed")
        base = _build_target_base_after_a2(
            block_u_batch=block_u,
            block_d_batch=a2["block_d_batch"],
            theta_sum_batch=theta_sum,
            degrees=degrees,
            standards=standards,
            target_ring=ring_idx,
            situation=situation,
            debug=debug,
        )
        a1 = _select_min_offset_stage_from_grid(
            stage_name="A1",
            stage_fn=_target_a1_forced_batch,
            base_state=base,
            block_d_start=base["block_d_batch"],
            grid=zero_grid,
            grid_chunk=1,
            reference_block_d=base["block_d_batch"][0],
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=None,
            debug=debug,
        )
        if int(a1["keep_rows"].numel()) != 1:
            raise RuntimeError(f"standard reference ring {ring_idx} A1 zero-error assembly failed")
        a3 = _select_min_offset_stage_from_grid(
            stage_name="A3",
            stage_fn=_target_a3_forced_batch,
            base_state=base,
            block_d_start=a1["block_d_batch"],
            grid=zero_grid,
            grid_chunk=1,
            reference_block_d=a1["block_d_batch"][0],
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=None,
            debug=debug,
        )
        if int(a3["keep_rows"].numel()) != 1:
            raise RuntimeError(f"standard reference ring {ring_idx} A3 zero-error assembly failed")
        b1 = _select_min_offset_stage_from_grid(
            stage_name="B1",
            stage_fn=target_b1_forced_batch_rad,
            base_state=base,
            block_d_start=a3["block_d_batch"],
            grid=zero_grid,
            grid_chunk=1,
            reference_block_d=a3["block_d_batch"][0],
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=None,
            extra_out=a1["out"],
            debug=debug,
        )
        if int(b1["keep_rows"].numel()) != 1:
            raise RuntimeError(f"standard reference ring {ring_idx} B1 zero-error assembly failed")
        b2 = _select_min_offset_stage_from_grid(
            stage_name="B2",
            stage_fn=target_b2_forced_batch_rad,
            base_state=base,
            block_d_start=b1["block_d_batch"],
            grid=zero_grid,
            grid_chunk=1,
            reference_block_d=b1["block_d_batch"][0],
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=None,
            extra_out=a3["out"],
            debug=debug,
        )
        if int(b2["keep_rows"].numel()) != 1:
            raise RuntimeError(f"standard reference ring {ring_idx} B2 zero-error assembly failed")
        block_d_ring = _assemble_k_zero_geometry_for_reference(
            block_d_before_k_batch=b2["block_d_batch"],
            degrees=base["degrees"],
            multi_standards_batch=base["multi_standards_batch"],
            r_z_org_batch=base["r_z_org_batch"],
            Rz_A1_batch=a1["out"]["Rz_A1_batch"],
            Rz_B1_batch=b1["out"]["Rz_B1_batch"],
            p_l2_u_batch=b1["out"]["p_l2_u_batch"],
        )
        if ring_idx == target_ring:
            block_d_second = block_d_ring[0].contiguous()
            return StandardSecondRingReference(
                block_d_second_ring=block_d_second,
                block_u_second_ring=block_u[0].contiguous(),
                theta_rad_sum_second_ring=base["theta_rad_sum_new_batch"][0].contiguous(),
                stage_points={
                    name: block_d_second[list(idx)].contiguous()
                    for name, idx in STAGE_POINT_INDICES.items()
                },
            )
        ring_width = float(getattr(cfg, "ring_width", 1500.0))
        block_u = block_d_ring.clone()
        block_u[:, :, 2] += ring_width
        theta_sum = base["theta_rad_sum_new_batch"].contiguous()

    raise RuntimeError("unreachable standard target-ring reference build state")
