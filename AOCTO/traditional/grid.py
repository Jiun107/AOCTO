"""Evaluate the same ordered candidate chunks for both selection rules."""
from __future__ import annotations

from typing import Any, Dict

import torch

from assembly.batch import _filter_first_dim
from traditional.common import _prepare_b12_traditional_chunk, build_error_grid


def _call_stage_fn(
    *,
    stage_name: str,
    stage_fn,
    base_state: Dict[str, Any],
    block_d_start: torch.Tensor,
    err_batch: torch.Tensor,
    cfg,
    h1: int,
    h2: int,
    h3: int,
    predictor=None,
    extra_out: Dict[str, Any] | None = None,
    feasible_pool_size: int = 0,
    debug: bool = False,
) -> Dict[str, Any]:
    block_u = base_state["block_u_batch"]
    r_z_org = base_state["r_z_org_batch"]
    multi = base_state["multi_standards_batch"]
    degrees = base_state["degrees"]
    if stage_name == "A2":
        return stage_fn(block_u, block_d_start, cfg, err_batch, h1=h1, h2=h2, h3=h3, debug=debug)
    if stage_name in {"A1", "A3"}:
        return stage_fn(
            block_u,
            block_d_start,
            degrees,
            r_z_org,
            multi,
            cfg,
            h1,
            h2,
            h3,
            forced_err_batch=err_batch,
            predictor=predictor,
            debug=debug,
        )
    return stage_fn(
        block_u,
        block_d_start,
        degrees,
        r_z_org,
        multi,
        extra_out,
        cfg,
        h1,
        h2,
        h3,
        forced_err_batch=err_batch,
        predictor=predictor,
        debug=debug,
    )


def predictor_totals():
    return dict(predictor_logical_input=0, predictor_actual_input=0,
                predictor_unique_pass=0, predictor_logical_pass=0)


def stage_candidates(*, stage_name, stage_fn, base_state, block_d_start, grid,
                     grid_chunk, cfg, h1, h2, h3, predictor, extra_out, debug, totals):
    """Yield one evaluated chunk at a time. Preserve original columns after seam filtering."""
    N = len(block_d_start)
    device = block_d_start.device
    for gs in range(0, len(grid), grid_chunk):
        ge = min(gs + grid_chunk, len(grid))
        raw_chunk = grid[gs:ge]
        prepared = _prepare_b12_traditional_chunk(
            stage_name=stage_name,
            predictor=predictor,
            raw_chunk=raw_chunk,
            n_rows=N,
        )
        for key in totals:
            totals[key] += int(prepared[key])
        err_chunk = prepared["chunk"]
        valid_cols = prepared["valid_cols"]
        C = int(prepared["c"])
        if C == 0:
            continue
        err_flat = err_chunk.repeat(N, 1)
        idx_rep = torch.arange(N, device=device).repeat_interleave(C)
        base_rep = {
            **base_state,
            "block_u_batch": base_state["block_u_batch"].repeat_interleave(C, dim=0),
            "block_d_batch": block_d_start.repeat_interleave(C, dim=0),
            "r_z_org_batch": base_state["r_z_org_batch"].repeat_interleave(C, dim=0),
            "multi_standards_batch": {
                k: v.repeat_interleave(C, dim=0) for k, v in base_state["multi_standards_batch"].items()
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
        mask = out["mask_success"].reshape(N, C)
        yield gs, valid_cols, err_chunk, out, mask
