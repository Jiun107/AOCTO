from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from traditional.grid import _call_stage_fn
from traditional.common import (
    _filter_base_state,
    _filter_first_dim,
    _prepare_b12_traditional_chunk,
    _put_first_dim,
    _require_cfg_attrs,
    _stage_output_skip_keys,
)
from traditional.selection.min_offset import (
    STAGE_POINT_INDICES,
    _stage_offset_score,
)
from traditional.selection.max_inscribed import (
    _compact_out,
    _evaluate_k_chunk,
    _finalize_feasible_err_pool_from_indices,
    _pick_max_inscribed_from_flat_indices,
)


def _sync_if_cuda(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _time_start(device, enabled: bool = True) -> float:
    if not enabled:
        return 0.0
    _sync_if_cuda(device)
    return time.perf_counter()


def _time_add(profile: Dict[str, float], key: str, t0: float, device, enabled: bool = True) -> None:
    if not enabled:
        return
    _sync_if_cuda(device)
    profile[key] = float(profile.get(key, 0.0)) + float(time.perf_counter() - t0)


def _empty_stage_result(
    *,
    stage_name: str,
    block_d_start: torch.Tensor,
    feasible_counts: torch.Tensor,
    feasible_pool: torch.Tensor,
) -> Dict[str, Any]:
    device = block_d_start.device
    dtype = block_d_start.dtype
    n = int(block_d_start.shape[0])
    keep = torch.empty((0,), device=device, dtype=torch.long)
    return {
        "mask_success": torch.zeros((n,), device=device, dtype=torch.bool),
        "keep_rows": keep,
        "block_d_batch": block_d_start[:0].contiguous(),
        "forced_err_batch": torch.empty((0, 3), device=device, dtype=dtype),
        "grid_indices": keep,
        "feasible_count_all_batch": feasible_counts.contiguous(),
        "feasible_count_batch": feasible_counts[:0].contiguous(),
        "feasible_err_pool_batch": feasible_pool,
        "out": {},
        "stats": {
            f"{stage_name.lower()}_completed": 0,
            f"{stage_name.lower()}_failed": n,
            f"{stage_name.lower()}_feasible_count_total": int(feasible_counts.sum().item()),
        },
    }


@torch.no_grad()
def select_stage_min_and_max_from_grid(
    *,
    stage_name: str,
    stage_fn,
    base_state: Dict[str, Any],
    block_d_start: torch.Tensor,
    grid: torch.Tensor,
    grid_shape: Tuple[int, int, int],
    grid_sampling: Tuple[float, float, float],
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
    profile_timing: bool = True,
) -> Dict[str, Dict[str, Any]]:
    if grid_chunk <= 0:
        raise ValueError(f"{stage_name} grid_chunk must be > 0")
    if stage_name not in STAGE_POINT_INDICES:
        raise KeyError(f"unknown stage for reference offset: {stage_name}")

    device = block_d_start.device
    dtype = block_d_start.dtype
    n_rows = int(block_d_start.shape[0])
    grid = grid.to(device=device, dtype=dtype)
    reference_block_d = reference_block_d.to(device=device, dtype=dtype)
    grid_total = int(grid.shape[0])

    min_score = torch.full((n_rows,), float("inf"), device=device, dtype=dtype)
    min_block_d = block_d_start.clone()
    min_err = torch.full((n_rows, 3), float("nan"), device=device, dtype=dtype)
    min_grid_idx = torch.full((n_rows,), -1, device=device, dtype=torch.long)
    min_selected_out: Dict[str, Any] = {}

    feasible_by_row: List[List[np.ndarray]] = [[] for _ in range(n_rows)]
    feasible_counts = torch.zeros((n_rows,), device=device, dtype=torch.long)
    nn_pass_total = 0
    predictor_logical_input_total = 0
    predictor_actual_input_total = 0
    predictor_unique_pass_total = 0
    predictor_logical_pass_total = 0
    timing_profile: Dict[str, float] = {}

    for gs in range(0, grid_total, grid_chunk):
        t_traverse = _time_start(device, profile_timing)
        ge = min(gs + grid_chunk, grid_total)
        raw_chunk = grid[gs:ge]
        prepared = _prepare_b12_traditional_chunk(
            stage_name=stage_name,
            predictor=predictor,
            raw_chunk=raw_chunk,
            n_rows=n_rows,
        )
        predictor_logical_input_total += int(prepared["predictor_logical_input"])
        predictor_actual_input_total += int(prepared["predictor_actual_input"])
        predictor_unique_pass_total += int(prepared["predictor_unique_pass"])
        predictor_logical_pass_total += int(prepared["predictor_logical_pass"])
        if stage_name in {"A1", "A3", "B1", "B2"} and predictor is not None:
            nn_pass_total += int(prepared["predictor_logical_pass"])
        chunk = prepared["chunk"]
        valid_cols = prepared["valid_cols"]
        c = int(prepared["c"])
        if c == 0:
            _time_add(timing_profile, "traverse_time", t_traverse, device, profile_timing)
            continue
        err_flat = chunk.repeat(n_rows, 1)
        idx_rep = torch.arange(n_rows, device=device).repeat_interleave(c)
        base_rep = {
            **base_state,
            "block_u_batch": base_state["block_u_batch"].repeat_interleave(c, dim=0),
            "block_d_batch": block_d_start.repeat_interleave(c, dim=0),
            "r_z_org_batch": base_state["r_z_org_batch"].repeat_interleave(c, dim=0),
            "multi_standards_batch": {
                k: v.repeat_interleave(c, dim=0)
                for k, v in base_state["multi_standards_batch"].items()
            },
        }
        call_extra = _filter_first_dim(extra_out, idx_rep) if extra_out else None
        out = _call_stage_fn(
            stage_name=stage_name,
            stage_fn=stage_fn,
            base_state=base_rep,
            block_d_start=base_rep["block_d_batch"],
            err_batch=err_flat,
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=prepared["stage_predictor"],
            extra_out=call_extra,
            debug=debug,
        )
        if not (stage_name in {"A1", "A3", "B1", "B2"} and predictor is not None) and "mask_nn" in out and isinstance(out["mask_nn"], torch.Tensor):
            nn_pass_total += int(out["mask_nn"].sum().item())
        mask = out["mask_success"].reshape(n_rows, c)
        pos = torch.nonzero(mask, as_tuple=False)
        if pos.numel() > 0:
            rows = pos[:, 0]
            cols = pos[:, 1]
            for row in torch.unique(rows).tolist():
                row_mask = rows == int(row)
                idx = (gs + valid_cols[cols[row_mask]]).detach().cpu().numpy().astype(np.int64, copy=False)
                feasible_by_row[int(row)].append(idx)
                feasible_counts[int(row)] += int(idx.size)
        _time_add(timing_profile, "traverse_time", t_traverse, device, profile_timing)

        if not bool(mask.any().item()):
            continue

        t_score = _time_start(device, profile_timing)
        scores = _stage_offset_score(out["block_d_batch"], reference_block_d, stage_name).reshape(n_rows, c)
        _time_add(timing_profile, "min_offset_score_time", t_score, device, profile_timing)

        t_argmin = _time_start(device, profile_timing)
        scores = scores.masked_fill(~mask, float("inf"))
        chunk_score, chunk_col = scores.min(dim=1)
        update_rows = torch.nonzero(chunk_score < min_score, as_tuple=False).flatten()
        _time_add(timing_profile, "min_offset_argmin_time", t_argmin, device, profile_timing)

        if update_rows.numel() > 0:
            t_update = _time_start(device, profile_timing)
            src_cols = chunk_col[update_rows]
            src_flat = update_rows * c + src_cols
            min_score[update_rows] = chunk_score[update_rows]
            min_block_d[update_rows] = out["block_d_batch"][src_flat]
            min_err[update_rows] = chunk[src_cols]
            min_grid_idx[update_rows] = gs + valid_cols[src_cols]
            for key, val in out.items():
                if key in _stage_output_skip_keys():
                    continue
                _put_first_dim(min_selected_out, key, val, update_rows, src_flat, n_rows)
            _time_add(timing_profile, "min_offset_update_time", t_update, device, profile_timing)

    feasible_pool = _finalize_feasible_err_pool_from_indices(
        feasible_by_row,
        grid,
        pool_size=int(feasible_pool_size),
        device=device,
        dtype=dtype,
    )

    min_done = torch.isfinite(min_score)
    min_keep = torch.nonzero(min_done, as_tuple=False).flatten()
    min_result = {
        "mask_success": min_done,
        "keep_rows": min_keep,
        "block_d_batch": min_block_d[min_keep].contiguous(),
        "forced_err_batch": min_err[min_keep].contiguous(),
        "grid_indices": min_grid_idx[min_keep].contiguous(),
        "feasible_count_all_batch": feasible_counts.contiguous(),
        "feasible_count_batch": feasible_counts[min_keep].contiguous(),
        "feasible_err_pool_batch": feasible_pool,
        "offset_score_batch": min_score[min_keep].contiguous(),
        "out": _filter_first_dim(min_selected_out, min_keep),
        "stats": {
            f"{stage_name.lower()}_grid_total": int(grid_total),
            f"{stage_name.lower()}_completed": int(min_keep.numel()),
            f"{stage_name.lower()}_failed": int(n_rows - int(min_keep.numel())),
            f"{stage_name.lower()}_feasible_count_total": int(feasible_counts.sum().item()),
            f"{stage_name.lower()}_predictor_input_total": int(n_rows * grid_total) if predictor is not None else 0,
            f"{stage_name.lower()}_predictor_pass_total": int(nn_pass_total),
            f"{stage_name.lower()}_predictor_logical_input_total": int(predictor_logical_input_total),
            f"{stage_name.lower()}_predictor_actual_input_total": int(predictor_actual_input_total),
            f"{stage_name.lower()}_predictor_unique_pass_total": int(predictor_unique_pass_total),
            f"{stage_name.lower()}_predictor_logical_pass_total": int(predictor_logical_pass_total),
            f"{stage_name.lower()}_final_feasible_total": int(feasible_counts.sum().item()),
            f"{stage_name.lower()}_traverse_time": float(timing_profile.get("traverse_time", 0.0)),
            f"{stage_name.lower()}_min_offset_score_time": float(timing_profile.get("min_offset_score_time", 0.0)),
            f"{stage_name.lower()}_min_offset_argmin_time": float(timing_profile.get("min_offset_argmin_time", 0.0)),
            f"{stage_name.lower()}_min_offset_update_time": float(timing_profile.get("min_offset_update_time", 0.0)),
            f"{stage_name.lower()}_min_offset_time": float(
                timing_profile.get("min_offset_score_time", 0.0)
                + timing_profile.get("min_offset_argmin_time", 0.0)
                + timing_profile.get("min_offset_update_time", 0.0)
            ),
        },
    }

    max_grid_idx = torch.full((n_rows,), -1, device=device, dtype=torch.long)
    max_radius = torch.zeros((n_rows,), device=device, dtype=dtype)
    for row, parts in enumerate(feasible_by_row):
        if not parts:
            continue
        picked, radius = _pick_max_inscribed_from_flat_indices(
            np.concatenate(parts),
            grid_shape=grid_shape,
            sampling=grid_sampling,
            stage_name=stage_name,
        )
        max_grid_idx[row] = int(picked)
        max_radius[row] = float(radius)

    max_keep = torch.nonzero(max_grid_idx >= 0, as_tuple=False).flatten()
    if max_keep.numel() == 0:
        max_result = _empty_stage_result(
            stage_name=stage_name,
            block_d_start=block_d_start,
            feasible_counts=feasible_counts,
            feasible_pool=feasible_pool,
        )
        max_result["max_inscribed_radius_batch"] = max_radius[:0].contiguous()
        max_result["stats"][f"{stage_name.lower()}_grid_total"] = int(grid_total)
        max_result["stats"][f"{stage_name.lower()}_traverse_time"] = float(timing_profile.get("traverse_time", 0.0))
        max_result["stats"][f"{stage_name.lower()}_min_offset_score_time"] = float(timing_profile.get("min_offset_score_time", 0.0))
        max_result["stats"][f"{stage_name.lower()}_min_offset_argmin_time"] = float(timing_profile.get("min_offset_argmin_time", 0.0))
        max_result["stats"][f"{stage_name.lower()}_min_offset_update_time"] = float(timing_profile.get("min_offset_update_time", 0.0))
        max_result["stats"][f"{stage_name.lower()}_min_offset_time"] = float(
            timing_profile.get("min_offset_score_time", 0.0)
            + timing_profile.get("min_offset_argmin_time", 0.0)
            + timing_profile.get("min_offset_update_time", 0.0)
        )
        max_result["stats"][f"{stage_name.lower()}_predictor_input_total"] = int(n_rows * grid_total) if predictor is not None else 0
        max_result["stats"][f"{stage_name.lower()}_predictor_pass_total"] = int(nn_pass_total)
        max_result["stats"][f"{stage_name.lower()}_predictor_logical_input_total"] = int(predictor_logical_input_total)
        max_result["stats"][f"{stage_name.lower()}_predictor_actual_input_total"] = int(predictor_actual_input_total)
        max_result["stats"][f"{stage_name.lower()}_predictor_unique_pass_total"] = int(predictor_unique_pass_total)
        max_result["stats"][f"{stage_name.lower()}_predictor_logical_pass_total"] = int(predictor_logical_pass_total)
        max_result["stats"][f"{stage_name.lower()}_final_feasible_total"] = int(feasible_counts.sum().item())
    else:
        base_keep = _filter_base_state(base_state, max_keep)
        extra_keep = _filter_first_dim(extra_out, max_keep) if extra_out else None
        err_keep = grid[max_grid_idx[max_keep]].contiguous()
        out_keep = _call_stage_fn(
            stage_name=stage_name,
            stage_fn=stage_fn,
            base_state=base_keep,
            block_d_start=block_d_start[max_keep].contiguous(),
            err_batch=err_keep,
            cfg=cfg,
            h1=h1,
            h2=h2,
            h3=h3,
            predictor=predictor,
            extra_out=extra_keep,
            debug=debug,
        )
        ok = out_keep["mask_success"]
        if not bool(ok.all().item()):
            max_keep = max_keep[ok]
            err_keep = err_keep[ok]
            out_keep = _filter_first_dim(out_keep, ok)
        max_success = torch.zeros((n_rows,), device=device, dtype=torch.bool)
        max_success[max_keep] = True
        max_result = {
            "mask_success": max_success,
            "keep_rows": max_keep,
            "block_d_batch": out_keep["block_d_batch"].contiguous(),
            "forced_err_batch": err_keep.contiguous(),
            "grid_indices": max_grid_idx[max_keep].contiguous(),
            "feasible_count_all_batch": feasible_counts.contiguous(),
            "feasible_count_batch": feasible_counts[max_keep].contiguous(),
            "feasible_err_pool_batch": feasible_pool,
            "max_inscribed_radius_batch": max_radius[max_keep].contiguous(),
            "out": _compact_out(out_keep),
            "stats": {
                f"{stage_name.lower()}_grid_total": int(grid_total),
                f"{stage_name.lower()}_completed": int(max_keep.numel()),
                f"{stage_name.lower()}_failed": int(n_rows - int(max_keep.numel())),
                f"{stage_name.lower()}_feasible_count_total": int(feasible_counts.sum().item()),
                f"{stage_name.lower()}_predictor_input_total": int(n_rows * grid_total) if predictor is not None else 0,
                f"{stage_name.lower()}_predictor_pass_total": int(nn_pass_total),
                f"{stage_name.lower()}_predictor_logical_input_total": int(predictor_logical_input_total),
                f"{stage_name.lower()}_predictor_actual_input_total": int(predictor_actual_input_total),
                f"{stage_name.lower()}_predictor_unique_pass_total": int(predictor_unique_pass_total),
                f"{stage_name.lower()}_predictor_logical_pass_total": int(predictor_logical_pass_total),
                f"{stage_name.lower()}_final_feasible_total": int(feasible_counts.sum().item()),
                f"{stage_name.lower()}_max_inscribed_radius_sum": float(max_radius[max_keep].sum().item()),
                f"{stage_name.lower()}_traverse_time": float(timing_profile.get("traverse_time", 0.0)),
                f"{stage_name.lower()}_min_offset_score_time": float(timing_profile.get("min_offset_score_time", 0.0)),
                f"{stage_name.lower()}_min_offset_argmin_time": float(timing_profile.get("min_offset_argmin_time", 0.0)),
                f"{stage_name.lower()}_min_offset_update_time": float(timing_profile.get("min_offset_update_time", 0.0)),
                f"{stage_name.lower()}_min_offset_time": float(
                    timing_profile.get("min_offset_score_time", 0.0)
                    + timing_profile.get("min_offset_argmin_time", 0.0)
                    + timing_profile.get("min_offset_update_time", 0.0)
                ),
            },
        }

    return {
        "min_offset": min_result,
        "max_inscribed": max_result,
    }


@torch.no_grad()
def evaluate_k_grid_min_and_max_for_fixed_b12_contexts(
    *,
    block_u_batch: torch.Tensor,
    block_d_before_k_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    multi_standards_batch: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    Rz_A1_batch: torch.Tensor,
    Rz_B1_batch: torch.Tensor,
    Rz_A3_batch: torch.Tensor,
    Rz_B2_batch: torch.Tensor,
    p_l2_u_batch: torch.Tensor,
    p_l2_d_batch: torch.Tensor,
    p_r2_u_batch: torch.Tensor,
    p_r2_d_batch: torch.Tensor,
    b1_ud_batch: torch.Tensor,
    b2_ud_batch: torch.Tensor,
    reference_block_d: torch.Tensor,
    cfg,
    h1: int,
    k_grid: torch.Tensor,
    k_grid_shape: Tuple[int, int, int],
    k_grid_sampling: Tuple[float, float, float],
    k_chunk: int,
    predictor,
    feasible_pool_size: int = 0,
    debug: bool = False,
    profile_timing: bool = True,
) -> Dict[str, Dict[str, Any]]:
    _require_cfg_attrs(cfg, ["target_k_allowance_u10"])
    if k_chunk <= 0:
        raise ValueError(f"k_chunk must be > 0, got {k_chunk}")
    device = block_u_batch.device
    dtype = block_u_batch.dtype
    p = int(block_u_batch.shape[0])
    k_grid = k_grid.to(device=device, dtype=dtype)
    reference_block_d = reference_block_d.to(device=device, dtype=dtype)
    k_total = int(k_grid.shape[0])

    min_score = torch.full((p,), float("inf"), device=device, dtype=dtype)
    min_grid = torch.full((p,), -1, device=device, dtype=torch.long)
    min_err = torch.full((p, 3), float("nan"), device=device, dtype=dtype)
    min_klh = torch.full((p, 3), float("nan"), device=device, dtype=dtype)
    min_vk_lh = torch.full((p, 3), float("nan"), device=device, dtype=dtype)
    min_obj1 = torch.full((p,), float("nan"), device=device, dtype=dtype)
    min_obj2 = torch.full((p,), float("nan"), device=device, dtype=dtype)

    feasible_by_row: List[List[np.ndarray]] = [[] for _ in range(p)]
    feasible_counts = torch.zeros((p,), device=device, dtype=torch.long)
    seed_predictor_input_total = 0
    seed_predictor_pass_total = 0
    u10_check_total = 0
    u10_pass_total = 0
    post_predictor_input_total = 0
    post_predictor_pass_total = 0
    timing_profile: Dict[str, float] = {}
    ref_k = reference_block_d[9, :2]


    for ks in range(0, k_total, k_chunk):
        t_traverse = _time_start(device, profile_timing)
        t_chunk = _time_start(device, profile_timing)
        ke = min(ks + k_chunk, k_total)
        cand = k_grid[ks:ke]
        _time_add(timing_profile, "k_traverse_chunk_time", t_chunk, device, profile_timing)

        t_eval = _time_start(device, profile_timing)
        out = _evaluate_k_chunk(
            cand=cand,
            block_u_batch=block_u_batch,
            block_d_before_k_batch=block_d_before_k_batch,
            degrees=degrees,
            multi_standards_batch=multi_standards_batch,
            r_z_org_batch=r_z_org_batch,
            Rz_A1_batch=Rz_A1_batch,
            Rz_B1_batch=Rz_B1_batch,
            Rz_A3_batch=Rz_A3_batch,
            Rz_B2_batch=Rz_B2_batch,
            p_l2_u_batch=p_l2_u_batch,
            p_l2_d_batch=p_l2_d_batch,
            p_r2_u_batch=p_r2_u_batch,
            p_r2_d_batch=p_r2_d_batch,
            b1_ud_batch=b1_ud_batch,
            b2_ud_batch=b2_ud_batch,
            cfg=cfg,
            h1=h1,
            predictor=predictor,
        )
        _time_add(timing_profile, "k_traverse_eval_time", t_eval, device, profile_timing)

        t_mask = _time_start(device, profile_timing)
        mask = out["final_mask"]
        _time_add(timing_profile, "k_traverse_mask_time", t_mask, device, profile_timing)

        t_stats = _time_start(device, profile_timing)
        seed_predictor_input_total += int(out["seed_predictor_input_count"])
        seed_predictor_pass_total += int(out["seed_predictor_pass_count"])
        u10_check_total += int(out["u10_check_count"])
        u10_pass_total += int(out["u10_pass_count"])
        post_predictor_input_total += int(out["post_predictor_input_count"])
        post_predictor_pass_total += int(out["post_predictor_pass_count"])
        _time_add(timing_profile, "k_traverse_stats_time", t_stats, device, profile_timing)

        t_nonzero = _time_start(device, profile_timing)
        pos = torch.nonzero(mask, as_tuple=False)
        _time_add(timing_profile, "k_traverse_nonzero_time", t_nonzero, device, profile_timing)

        if pos.numel() > 0:
            t_collect = _time_start(device, profile_timing)
            rows = pos[:, 0]
            cols = pos[:, 1]
            for row in torch.unique(rows).tolist():
                row_mask = rows == int(row)
                idx = (ks + cols[row_mask]).detach().cpu().numpy().astype(np.int64, copy=False)
                feasible_by_row[int(row)].append(idx)
                feasible_counts[int(row)] += int(idx.size)
            _time_add(timing_profile, "k_traverse_collect_time", t_collect, device, profile_timing)
        _time_add(timing_profile, "traverse_time", t_traverse, device, profile_timing)

        if not bool(mask.any().item()):
            continue

        t_score = _time_start(device, profile_timing)
        score = torch.linalg.norm(out["klh"][:, :, :2] - ref_k[None, None, :], dim=2)
        _time_add(timing_profile, "min_offset_score_time", t_score, device, profile_timing)

        t_argmin = _time_start(device, profile_timing)
        score = score.masked_fill(~mask, float("inf"))
        chunk_score, chunk_col = score.min(dim=1)
        update_rows = torch.nonzero(chunk_score < min_score, as_tuple=False).flatten()
        _time_add(timing_profile, "min_offset_argmin_time", t_argmin, device, profile_timing)

        if update_rows.numel() > 0:
            t_update = _time_start(device, profile_timing)
            src_cols = chunk_col[update_rows]
            min_score[update_rows] = chunk_score[update_rows]
            min_grid[update_rows] = ks + src_cols
            min_err[update_rows] = cand[src_cols]
            min_klh[update_rows] = out["klh"][update_rows, src_cols]
            min_vk_lh[update_rows] = out["vk_lh"][update_rows, src_cols]
            min_obj1[update_rows] = out["d10"][update_rows, src_cols]
            min_obj2[update_rows] = out["side_offset_sum"][update_rows, src_cols]
            _time_add(timing_profile, "min_offset_update_time", t_update, device, profile_timing)

        if debug:
            print(f"[TARGET K COMBINED] k={ks}:{ke}/{k_total}", flush=True)

    feasible_pool = _finalize_feasible_err_pool_from_indices(
        feasible_by_row,
        k_grid,
        pool_size=int(feasible_pool_size),
        device=device,
        dtype=dtype,
    )

    min_done = torch.isfinite(min_score)
    min_keep = torch.nonzero(min_done, as_tuple=False).flatten()
    min_block = block_d_before_k_batch.clone()
    if min_keep.numel() > 0:
        min_block[min_keep, 9, :] = min_klh[min_keep]
    min_result = {
        "mask_success": min_done,
        "keep_rows": min_keep,
        "block_d_with_k_batch": min_block[min_keep].contiguous(),
        "forced_err_k_batch": min_err[min_keep].contiguous(),
        "klh_batch": min_klh[min_keep].contiguous(),
        "vk_lh_batch": min_vk_lh[min_keep].contiguous(),
        "k_grid_indices": min_grid[min_keep].contiguous(),
        "feasible_count_all_batch": feasible_counts.contiguous(),
        "feasible_count_batch": feasible_counts[min_keep].contiguous(),
        "feasible_err_pool_batch": feasible_pool,
        "target_k_obj1_batch": min_obj1[min_keep].contiguous(),
        "target_k_obj2_batch": min_obj2[min_keep].contiguous(),
        "k_offset_score_batch": min_score[min_keep].contiguous(),
        "stats": {
            "k_grid_total": int(k_total),
            "k_completed": int(min_keep.numel()),
            "k_failed": int(p - int(min_keep.numel())),
            "k_feasible_count_total": int(feasible_counts.sum().item()),
            "k_seed_predictor_input_total": int(seed_predictor_input_total),
            "k_seed_predictor_pass_total": int(seed_predictor_pass_total),
            "k_u10_check_total": int(u10_check_total),
            "k_u10_pass_total": int(u10_pass_total),
            "k_post_predictor_input_total": int(post_predictor_input_total),
            "k_post_predictor_pass_total": int(post_predictor_pass_total),
            "k_predictor_input_total": int(seed_predictor_input_total + post_predictor_input_total),
            "k_predictor_pass_total": int(seed_predictor_pass_total + post_predictor_pass_total),
            "k_traverse_time": float(timing_profile.get("traverse_time", 0.0)),
            "k_traverse_chunk_time": float(timing_profile.get("k_traverse_chunk_time", 0.0)),
            "k_traverse_eval_time": float(timing_profile.get("k_traverse_eval_time", 0.0)),
            "k_traverse_mask_time": float(timing_profile.get("k_traverse_mask_time", 0.0)),
            "k_traverse_stats_time": float(timing_profile.get("k_traverse_stats_time", 0.0)),
            "k_traverse_nonzero_time": float(timing_profile.get("k_traverse_nonzero_time", 0.0)),
            "k_traverse_collect_time": float(timing_profile.get("k_traverse_collect_time", 0.0)),
            "k_min_offset_score_time": float(timing_profile.get("min_offset_score_time", 0.0)),
            "k_min_offset_argmin_time": float(timing_profile.get("min_offset_argmin_time", 0.0)),
            "k_min_offset_update_time": float(timing_profile.get("min_offset_update_time", 0.0)),
            "k_min_offset_time": float(
                timing_profile.get("min_offset_score_time", 0.0)
                + timing_profile.get("min_offset_argmin_time", 0.0)
                + timing_profile.get("min_offset_update_time", 0.0)
            ),
        },
    }

    max_grid = torch.full((p,), -1, device=device, dtype=torch.long)
    max_radius = torch.zeros((p,), device=device, dtype=dtype)
    for row, parts in enumerate(feasible_by_row):
        if not parts:
            continue
        picked, radius = _pick_max_inscribed_from_flat_indices(
            np.concatenate(parts),
            grid_shape=k_grid_shape,
            sampling=k_grid_sampling,
            stage_name="K",
        )
        max_grid[row] = int(picked)
        max_radius[row] = float(radius)

    max_keep = torch.nonzero(max_grid >= 0, as_tuple=False).flatten()
    max_block = block_d_before_k_batch.clone()
    if max_keep.numel() == 0:
        empty3 = torch.empty((0, 3), device=device, dtype=dtype)
        empty_i = torch.empty((0,), device=device, dtype=torch.long)
        empty_f = torch.empty((0,), device=device, dtype=dtype)
        max_result = {
            "mask_success": max_grid >= 0,
            "keep_rows": max_keep,
            "block_d_with_k_batch": max_block[:0].contiguous(),
            "forced_err_k_batch": empty3,
            "k_grid_indices": empty_i,
            "feasible_count_all_batch": feasible_counts.contiguous(),
            "feasible_count_batch": torch.empty((0,), device=device, dtype=torch.long),
            "feasible_err_pool_batch": feasible_pool,
            "target_k_obj1_batch": empty_f,
            "target_k_obj2_batch": empty_f,
            "max_inscribed_radius_batch": empty_f,
            "stats": {
                "k_grid_total": int(k_total),
                "k_completed": 0,
                "k_failed": int(p),
                "k_feasible_count_total": int(feasible_counts.sum().item()),
                "k_seed_predictor_input_total": int(seed_predictor_input_total),
                "k_seed_predictor_pass_total": int(seed_predictor_pass_total),
                "k_u10_check_total": int(u10_check_total),
                "k_u10_pass_total": int(u10_pass_total),
                "k_post_predictor_input_total": int(post_predictor_input_total),
                "k_post_predictor_pass_total": int(post_predictor_pass_total),
                "k_predictor_input_total": int(seed_predictor_input_total + post_predictor_input_total),
                "k_predictor_pass_total": int(seed_predictor_pass_total + post_predictor_pass_total),
                "k_traverse_time": float(timing_profile.get("traverse_time", 0.0)),
                "k_traverse_chunk_time": float(timing_profile.get("k_traverse_chunk_time", 0.0)),
                "k_traverse_eval_time": float(timing_profile.get("k_traverse_eval_time", 0.0)),
                "k_traverse_mask_time": float(timing_profile.get("k_traverse_mask_time", 0.0)),
                "k_traverse_stats_time": float(timing_profile.get("k_traverse_stats_time", 0.0)),
                "k_traverse_nonzero_time": float(timing_profile.get("k_traverse_nonzero_time", 0.0)),
                "k_traverse_collect_time": float(timing_profile.get("k_traverse_collect_time", 0.0)),
                "k_min_offset_score_time": float(timing_profile.get("min_offset_score_time", 0.0)),
                "k_min_offset_argmin_time": float(timing_profile.get("min_offset_argmin_time", 0.0)),
                "k_min_offset_update_time": float(timing_profile.get("min_offset_update_time", 0.0)),
                "k_min_offset_time": float(
                    timing_profile.get("min_offset_score_time", 0.0)
                    + timing_profile.get("min_offset_argmin_time", 0.0)
                    + timing_profile.get("min_offset_update_time", 0.0)
                ),
            },
        }
    else:
        unique_grid, inverse = torch.unique(max_grid[max_keep], sorted=True, return_inverse=True)
        out = _evaluate_k_chunk(
            cand=k_grid[unique_grid],
            block_u_batch=block_u_batch[max_keep],
            block_d_before_k_batch=block_d_before_k_batch[max_keep],
            degrees=degrees,
            multi_standards_batch=_filter_first_dim(multi_standards_batch, max_keep),
            r_z_org_batch=r_z_org_batch[max_keep],
            Rz_A1_batch=Rz_A1_batch[max_keep],
            Rz_B1_batch=Rz_B1_batch[max_keep],
            Rz_A3_batch=Rz_A3_batch[max_keep],
            Rz_B2_batch=Rz_B2_batch[max_keep],
            p_l2_u_batch=p_l2_u_batch[max_keep],
            p_l2_d_batch=p_l2_d_batch[max_keep],
            p_r2_u_batch=p_r2_u_batch[max_keep],
            p_r2_d_batch=p_r2_d_batch[max_keep],
            b1_ud_batch=b1_ud_batch[max_keep],
            b2_ud_batch=b2_ud_batch[max_keep],
            cfg=cfg,
            h1=h1,
            predictor=predictor,
        )
        row_idx = torch.arange(int(max_keep.numel()), device=device)
        ok = out["final_mask"][row_idx, inverse]
        keep_ok = max_keep[ok]
        row_ok = row_idx[ok]
        inverse_ok = inverse[ok]
        if keep_ok.numel() > 0:
            max_block[keep_ok, 9, :] = out["klh"][row_ok, inverse_ok]
        max_success = torch.zeros((p,), device=device, dtype=torch.bool)
        max_success[keep_ok] = True
        max_result = {
            "mask_success": max_success,
            "keep_rows": keep_ok,
            "block_d_with_k_batch": max_block[keep_ok].contiguous(),
            "forced_err_k_batch": k_grid[max_grid[keep_ok]].contiguous(),
            "k_grid_indices": max_grid[keep_ok].contiguous(),
            "feasible_count_all_batch": feasible_counts.contiguous(),
            "feasible_count_batch": feasible_counts[keep_ok].contiguous(),
            "feasible_err_pool_batch": feasible_pool,
            "target_k_obj1_batch": out["d10"][row_ok, inverse_ok].contiguous(),
            "target_k_obj2_batch": out["side_offset_sum"][row_ok, inverse_ok].contiguous(),
            "max_inscribed_radius_batch": max_radius[keep_ok].contiguous(),
            "stats": {
                "k_grid_total": int(k_total),
                "k_completed": int(keep_ok.numel()),
                "k_failed": int(p - int(keep_ok.numel())),
                "k_feasible_count_total": int(feasible_counts.sum().item()),
                "k_max_inscribed_radius_sum": float(max_radius[keep_ok].sum().item()),
                "k_seed_predictor_input_total": int(seed_predictor_input_total),
                "k_seed_predictor_pass_total": int(seed_predictor_pass_total),
                "k_u10_check_total": int(u10_check_total),
                "k_u10_pass_total": int(u10_pass_total),
                "k_post_predictor_input_total": int(post_predictor_input_total),
                "k_post_predictor_pass_total": int(post_predictor_pass_total),
                "k_predictor_input_total": int(seed_predictor_input_total + post_predictor_input_total),
                "k_predictor_pass_total": int(seed_predictor_pass_total + post_predictor_pass_total),
                "k_traverse_time": float(timing_profile.get("traverse_time", 0.0)),
                "k_traverse_chunk_time": float(timing_profile.get("k_traverse_chunk_time", 0.0)),
                "k_traverse_eval_time": float(timing_profile.get("k_traverse_eval_time", 0.0)),
                "k_traverse_mask_time": float(timing_profile.get("k_traverse_mask_time", 0.0)),
                "k_traverse_stats_time": float(timing_profile.get("k_traverse_stats_time", 0.0)),
                "k_traverse_nonzero_time": float(timing_profile.get("k_traverse_nonzero_time", 0.0)),
                "k_traverse_collect_time": float(timing_profile.get("k_traverse_collect_time", 0.0)),
                "k_min_offset_score_time": float(timing_profile.get("min_offset_score_time", 0.0)),
                "k_min_offset_argmin_time": float(timing_profile.get("min_offset_argmin_time", 0.0)),
                "k_min_offset_update_time": float(timing_profile.get("min_offset_update_time", 0.0)),
                "k_min_offset_time": float(
                    timing_profile.get("min_offset_score_time", 0.0)
                    + timing_profile.get("min_offset_argmin_time", 0.0)
                    + timing_profile.get("min_offset_update_time", 0.0)
                ),
            },
        }

    return {
        "min_offset": min_result,
        "max_inscribed": max_result,
    }


__all__ = [
    "select_stage_min_and_max_from_grid",
    "evaluate_k_grid_min_and_max_for_fixed_b12_contexts",
]
