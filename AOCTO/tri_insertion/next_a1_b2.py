from __future__ import annotations

"""
Rigid triangle insertion counters for the B1/B2 optimization condition.

This file is intended to hold the downstream segment tolerance counters used
after a candidate B1/B2 placement is fixed.
"""

from dataclasses import dataclass
from typing import Dict, Union, Optional, Any

import torch


@dataclass(frozen=True)
class B12NextRingRigidSearchGrid:
    """
    Prepared next-ring A1/B2 rigid insertion grid.

    `dtheta_vals_rad` are radians. `dx_all`/`dy_all` are local middle-point
    translations inside the configured middle-point radius.
    """

    kind: str
    dx_range: tuple[float, float]
    dy_range: tuple[float, float]
    theta_range_deg: tuple[float, float]
    dx_step: float
    dy_step: float
    theta_step_deg: float
    dx_all: torch.Tensor
    dy_all: torch.Tensor
    dtheta_vals_rad: torch.Tensor
    cos_dtheta: torch.Tensor
    sin_dtheta: torch.Tensor
    cos_dtheta_plus_gamma: torch.Tensor
    sin_dtheta_plus_gamma: torch.Tensor
    gamma: torch.Tensor
    allowance: float
    allowance_sq: float
    middle_radius: float
    a2_edge_short: float
    a2_edge_long: float
    n_pos_total: int
    n_theta_total: int
    n_total_cases: int
    device: torch.device
    dtype: torch.dtype


def _b12_downstream_a1b2_config_value(cfg, side: str, suffix: str):
    side_value = getattr(cfg, f"b12_eval_downstream_{side}_{suffix}", None)
    if side_value is not None:
        return side_value
    return getattr(cfg, f"b12_eval_downstream_a1b2_{suffix}")


def _canonical_device(device) -> torch.device:
    return torch.empty((), device=device).device


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"grid step must be > 0, got {step}")
    n = int(round((float(vmax) - float(vmin)) / float(step)))
    vals = torch.linspace(float(vmin), float(vmin) + n * float(step), n + 1, device=device, dtype=dtype)
    if abs(float(vals[-1].item()) - float(vmax)) > 1e-10:
        vals = torch.cat([vals, torch.tensor([float(vmax)], device=device, dtype=dtype)])
    return vals


def _next_kind_search_config(cfg, kind: str) -> Dict[str, Any]:
    if kind == "next_a1":
        side = "a1"
        allowance = float(getattr(cfg, "a1_allowance", getattr(cfg, "a_allowance", getattr(cfg, "allowance", 0.8))))
        middle_radius = float(getattr(cfg, "a1_o5_radius", allowance))
    elif kind == "next_b2":
        side = "b2"
        allowance = float(getattr(cfg, "b2_allowance", getattr(cfg, "b_allowance", getattr(cfg, "allowance", 0.8))))
        middle_radius = float(getattr(cfg, "b2_o12_radius", getattr(cfg, "b1_o8_radius", allowance)))
    else:
        raise ValueError(f"kind must be 'next_a1' or 'next_b2', got {kind!r}")
    dx_min, dx_max = _b12_downstream_a1b2_config_value(cfg, side, "dx_range")
    dy_min, dy_max = _b12_downstream_a1b2_config_value(cfg, side, "dy_range")
    dt_min, dt_max = _b12_downstream_a1b2_config_value(cfg, side, "theta_range_deg")
    return {
        "side": side,
        "dx_range": (float(dx_min), float(dx_max)),
        "dy_range": (float(dy_min), float(dy_max)),
        "theta_range_deg": (float(dt_min), float(dt_max)),
        "dx_step": float(_b12_downstream_a1b2_config_value(cfg, side, "dx_step")),
        "dy_step": float(_b12_downstream_a1b2_config_value(cfg, side, "dy_step")),
        "theta_step_deg": float(_b12_downstream_a1b2_config_value(cfg, side, "theta_step_deg")),
        "allowance": allowance,
        "middle_radius": middle_radius,
        "a2_edge_short": float(getattr(cfg, "a2_edge_short")),
        "a2_edge_long": float(getattr(cfg, "a2_edge_long")),
    }


def _check_close_tuple(name: str, got: tuple[float, float], expected: tuple[float, float]) -> None:
    if len(got) != len(expected) or any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(got, expected)):
        raise ValueError(f"{name} mismatch: prepared={got}, expected={expected}")


def _check_close_scalar(name: str, got: float, expected: float) -> None:
    if abs(float(got) - float(expected)) > 1e-12:
        raise ValueError(f"{name} mismatch: prepared={got}, expected={expected}")


def prepare_b12_next_ring_rigid_search_grid(
    *,
    kind: str,
    cfg,
    device,
    dtype,
) -> B12NextRingRigidSearchGrid:
    """
    Build a reusable next-ring A1/B2 rigid-search grid.

    The optimizer/evaluator should hold one `next_a1` grid and one `next_b2`
    grid for its lifetime. The two grids are separate because side-specific
    config overrides may diverge.
    """
    spec = _next_kind_search_config(cfg, kind)
    device = _canonical_device(device)
    a_s = spec["a2_edge_short"]
    a_l = spec["a2_edge_long"]
    cos_gamma = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = torch.acos(torch.tensor(cos_gamma, device=device, dtype=dtype))

    dx_vals = _inclusive_arange(*spec["dx_range"], spec["dx_step"], device=device, dtype=dtype)
    dy_vals = _inclusive_arange(*spec["dy_range"], spec["dy_step"], device=device, dtype=dtype)
    dtheta_vals_deg = _inclusive_arange(*spec["theta_range_deg"], spec["theta_step_deg"], device=device, dtype=dtype)
    dtheta_vals = torch.deg2rad(dtheta_vals_deg)
    dx_grid, dy_grid = torch.meshgrid(dx_vals, dy_vals, indexing="ij")
    pos_mask = (dx_grid * dx_grid + dy_grid * dy_grid) <= (spec["middle_radius"] * spec["middle_radius"] + 1e-12)
    dx_all = dx_grid[pos_mask].reshape(-1)
    dy_all = dy_grid[pos_mask].reshape(-1)
    cos_dtheta = torch.cos(dtheta_vals)
    sin_dtheta = torch.sin(dtheta_vals)
    cos_dtheta_plus_gamma = torch.cos(dtheta_vals + gamma)
    sin_dtheta_plus_gamma = torch.sin(dtheta_vals + gamma)
    n_pos_total = int(dx_all.numel())
    n_theta_total = int(dtheta_vals.numel())
    return B12NextRingRigidSearchGrid(
        kind=kind,
        dx_range=spec["dx_range"],
        dy_range=spec["dy_range"],
        theta_range_deg=spec["theta_range_deg"],
        dx_step=spec["dx_step"],
        dy_step=spec["dy_step"],
        theta_step_deg=spec["theta_step_deg"],
        dx_all=dx_all,
        dy_all=dy_all,
        dtheta_vals_rad=dtheta_vals,
        cos_dtheta=cos_dtheta,
        sin_dtheta=sin_dtheta,
        cos_dtheta_plus_gamma=cos_dtheta_plus_gamma,
        sin_dtheta_plus_gamma=sin_dtheta_plus_gamma,
        gamma=gamma,
        allowance=spec["allowance"],
        allowance_sq=spec["allowance"] * spec["allowance"],
        middle_radius=spec["middle_radius"],
        a2_edge_short=a_s,
        a2_edge_long=a_l,
        n_pos_total=n_pos_total,
        n_theta_total=n_theta_total,
        n_total_cases=int(n_pos_total * n_theta_total),
        device=device,
        dtype=dtype,
    )


def _validate_next_ring_grid(grid: B12NextRingRigidSearchGrid, *, kind: str, cfg, device, dtype) -> None:
    spec = _next_kind_search_config(cfg, kind)
    device = _canonical_device(device)
    if grid.kind != kind:
        raise ValueError(f"B12 next-ring grid kind mismatch: prepared={grid.kind!r}, expected={kind!r}")
    if grid.device != device:
        raise ValueError(f"B12 next-ring grid device mismatch: prepared={grid.device}, expected={device}")
    if grid.dtype != dtype:
        raise ValueError(f"B12 next-ring grid dtype mismatch: prepared={grid.dtype}, expected={dtype}")
    _check_close_tuple("B12 next-ring dx_range", grid.dx_range, spec["dx_range"])
    _check_close_tuple("B12 next-ring dy_range", grid.dy_range, spec["dy_range"])
    _check_close_tuple("B12 next-ring theta_range_deg", grid.theta_range_deg, spec["theta_range_deg"])
    for name in ("dx_step", "dy_step", "theta_step_deg", "allowance", "middle_radius", "a2_edge_short", "a2_edge_long"):
        _check_close_scalar(f"B12 next-ring {name}", getattr(grid, name), spec[name])
    if grid.dx_all.device != device or grid.dy_all.device != device or grid.dtheta_vals_rad.device != device:
        raise ValueError("B12 next-ring grid tensors are not on the expected device")
    if grid.dx_all.dtype != dtype or grid.dy_all.dtype != dtype or grid.dtheta_vals_rad.dtype != dtype:
        raise ValueError("B12 next-ring grid tensors do not use the expected dtype")


def count_a1_rigid_feasible_batch_triangle_rhs(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid: Optional[B12NextRingRigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count feasible rigid-triangle insertions for A1 in batch form.

    Geometry
    --------
    A1 is treated as a rigid triangle with points O4/O5/O6. The target holes
    are taken from the previous ring:

        u4 = block_u[(h1 + 3) % 16]
        u5 = block_u[(h2 + 3) % 16]
        u6 = block_u[(h3 + 3) % 16]

    A local frame is built at u5:

        ex = normalize(u4 - u5)
        ey = the right-hand normal of ex, flipped when needed so O6 lies on
             the same side of the O5->O4 edge as target u6.

    The function enumerates O5 local translations and in-plane rotations, then
    counts cases where O4/O5/O6 all fall within the insertion allowance.

    Parameters
    ----------
    block_u_prev_ring_batch:
        Shape (16, 3) or (B, 16, 3).

    cfg:
        Expected config fields:
          - a2_edge_short
          - a2_edge_long
        Optional A1-specific fields:
          - a1_allowance or a_allowance or allowance
          - b12_eval_downstream_a1_* overrides, with b12_eval_downstream_a1b2_* fallback
          - a1_o5_radius

    return_details:
        False -> return counts with shape (B,)
        True  -> return a dict with counts and grid-size metadata.
    """
    if block_u_prev_ring_batch.ndim == 2:
        block_u_prev_ring_batch = block_u_prev_ring_batch.unsqueeze(0)

    if block_u_prev_ring_batch.ndim != 3:
        raise ValueError(
            "block_u_prev_ring_batch must have shape (16,3) or (B,16,3); "
            f"got {tuple(block_u_prev_ring_batch.shape)}"
        )

    B = int(block_u_prev_ring_batch.shape[0])
    device = block_u_prev_ring_batch.device
    dtype = block_u_prev_ring_batch.dtype

    if prepared_grid is None:
        prepared_grid = prepare_b12_next_ring_rigid_search_grid(kind="next_a1", cfg=cfg, device=device, dtype=dtype)
    else:
        _validate_next_ring_grid(prepared_grid, kind="next_a1", cfg=cfg, device=device, dtype=dtype)

    allowance_sq = float(prepared_grid.allowance_sq)
    a_s = float(prepared_grid.a2_edge_short)
    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(prepared_grid.n_total_cases)

    counts = torch.zeros((B,), device=device, dtype=torch.int64)

    if n_pos_total == 0:
        if return_details:
            return {
                "count": counts,
                "n_pos_total": torch.tensor(0, device=device),
                "n_theta_total": torch.tensor(n_theta_total, device=device),
                "n_total_cases": torch.tensor(0, device=device),
                "batch_size": torch.tensor(B, device=device),
            }
        return counts

    u4 = block_u_prev_ring_batch[:, (h1 + 3) % 16, :2]
    u5 = block_u_prev_ring_batch[:, (h2 + 3) % 16, :2]
    u6 = block_u_prev_ring_batch[:, (h3 + 3) % 16, :2]

    v54 = u4 - u5
    ex_norm = torch.linalg.norm(v54, dim=1, keepdim=True)
    if torch.any(ex_norm < 1e-12):
        raise RuntimeError("A1 triangle_rhs frame build failed: some u4 and u5 coincide.")

    ex = v54 / ex_norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v56 = u6 - u5
    cross_val = ex[:, 0] * v56[:, 1] - ex[:, 1] * v56[:, 0]
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]
    rel4 = u4 - u5
    rel6 = u6 - u5
    target4_x = torch.sum(rel4 * ex, dim=1)
    target4_y = torch.sum(rel4 * ey, dim=1)
    target6_x = torch.sum(rel6 * ex, dim=1)
    target6_y = torch.sum(rel6 * ey, dim=1)

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)

        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d5_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = prepared_grid.cos_dtheta_plus_gamma[ts:te]
            spg = prepared_grid.sin_dtheta_plus_gamma[ts:te]
            o4_x = dx_c[None, :, None] + a_s * cphi[None, None, :]
            o4_y = dy_c[None, :, None] + a_s * sphi[None, None, :]
            o6_x = dx_c[None, :, None] + a_s * cpg[None, None, :]
            o6_y = dy_c[None, :, None] + a_s * spg[None, None, :]
            d4_x = o4_x - target4_x[:, None, None]
            d4_y = o4_y - target4_y[:, None, None]
            d6_x = o6_x - target6_x[:, None, None]
            d6_y = o6_y - target6_y[:, None, None]
            d4_sq = d4_x * d4_x + d4_y * d4_y
            d6_sq = d6_x * d6_x + d6_y * d6_y

            feasible = (
                (d4_sq <= allowance_sq)
                & (d5_sq[None, :, None] <= allowance_sq)
                & (d6_sq <= allowance_sq)
            )

            counts += feasible.sum(dim=(1, 2)).to(torch.int64)

        if debug:
            print(
                f"[A1 TRIANGLE_RHS BATCH] pos={ps}:{pe}/{n_pos_total} "
                f"current_count_min={int(counts.min().item())} "
                f"current_count_max={int(counts.max().item())}"
            )

    if return_details:
        return {
            "count": counts,
            "n_pos_total": torch.tensor(n_pos_total, device=device),
            "n_theta_total": torch.tensor(n_theta_total, device=device),
            "n_total_cases": torch.tensor(n_total_cases, device=device),
            "batch_size": torch.tensor(B, device=device),
        }

    return counts


def count_b2_rigid_feasible_batch_triangle_rhs(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid: Optional[B12NextRingRigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count feasible rigid-triangle insertions for B2 in batch form.

    B2 uses the same rigid triangle dimensions as B1. The target holes are:

        u11 = block_u[(h1 + 10) % 16]
        u12 = block_u[(h2 + 10) % 16]
        u13 = block_u[(h3 + 10) % 16]

    The local frame is built at middle hole u12, with dtheta=0 aligning
    O12->O11 to u12->u11.
    """
    if block_u_prev_ring_batch.ndim == 2:
        block_u_prev_ring_batch = block_u_prev_ring_batch.unsqueeze(0)

    if block_u_prev_ring_batch.ndim != 3:
        raise ValueError(
            "block_u_prev_ring_batch must have shape (16,3) or (B,16,3); "
            f"got {tuple(block_u_prev_ring_batch.shape)}"
        )

    B = int(block_u_prev_ring_batch.shape[0])
    device = block_u_prev_ring_batch.device
    dtype = block_u_prev_ring_batch.dtype

    if prepared_grid is None:
        prepared_grid = prepare_b12_next_ring_rigid_search_grid(kind="next_b2", cfg=cfg, device=device, dtype=dtype)
    else:
        _validate_next_ring_grid(prepared_grid, kind="next_b2", cfg=cfg, device=device, dtype=dtype)

    allowance_sq = float(prepared_grid.allowance_sq)
    a_s = float(prepared_grid.a2_edge_short)
    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(prepared_grid.n_total_cases)

    counts = torch.zeros((B,), device=device, dtype=torch.int64)

    if n_pos_total == 0:
        if return_details:
            return {
                "count": counts,
                "n_pos_total": torch.tensor(0, device=device),
                "n_theta_total": torch.tensor(n_theta_total, device=device),
                "n_total_cases": torch.tensor(0, device=device),
                "batch_size": torch.tensor(B, device=device),
            }
        return counts

    u11 = block_u_prev_ring_batch[:, (h1 + 10) % 16, :2]
    u12 = block_u_prev_ring_batch[:, (h2 + 10) % 16, :2]
    u13 = block_u_prev_ring_batch[:, (h3 + 10) % 16, :2]

    v12_11 = u11 - u12
    ex_norm = torch.linalg.norm(v12_11, dim=1, keepdim=True)
    if torch.any(ex_norm < 1e-12):
        raise RuntimeError("B2 triangle_rhs frame build failed: some u11 and u12 coincide.")

    ex = v12_11 / ex_norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v12_13 = u13 - u12
    cross_val = ex[:, 0] * v12_13[:, 1] - ex[:, 1] * v12_13[:, 0]
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]
    rel11 = u11 - u12
    rel13 = u13 - u12
    target11_x = torch.sum(rel11 * ex, dim=1)
    target11_y = torch.sum(rel11 * ey, dim=1)
    target13_x = torch.sum(rel13 * ex, dim=1)
    target13_y = torch.sum(rel13 * ey, dim=1)

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)

        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d12_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = prepared_grid.cos_dtheta_plus_gamma[ts:te]
            spg = prepared_grid.sin_dtheta_plus_gamma[ts:te]
            o11_x = dx_c[None, :, None] + a_s * cphi[None, None, :]
            o11_y = dy_c[None, :, None] + a_s * sphi[None, None, :]
            o13_x = dx_c[None, :, None] + a_s * cpg[None, None, :]
            o13_y = dy_c[None, :, None] + a_s * spg[None, None, :]
            d11_x = o11_x - target11_x[:, None, None]
            d11_y = o11_y - target11_y[:, None, None]
            d13_x = o13_x - target13_x[:, None, None]
            d13_y = o13_y - target13_y[:, None, None]
            d11_sq = d11_x * d11_x + d11_y * d11_y
            d13_sq = d13_x * d13_x + d13_y * d13_y

            feasible = (
                (d11_sq <= allowance_sq)
                & (d12_sq[None, :, None] <= allowance_sq)
                & (d13_sq <= allowance_sq)
            )

            counts += feasible.sum(dim=(1, 2)).to(torch.int64)

        if debug:
            print(
                f"[B2 TRIANGLE_RHS BATCH] pos={ps}:{pe}/{n_pos_total} "
                f"current_count_min={int(counts.min().item())} "
                f"current_count_max={int(counts.max().item())}"
            )

    if return_details:
        return {
            "count": counts,
            "n_pos_total": torch.tensor(n_pos_total, device=device),
            "n_theta_total": torch.tensor(n_theta_total, device=device),
            "n_total_cases": torch.tensor(n_total_cases, device=device),
            "batch_size": torch.tensor(B, device=device),
        }

    return counts
