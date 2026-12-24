from __future__ import annotations

"""
Next-ring A2/A3 rigid insertion counters for the A1/A3 condition.

These counters are intended for the first A1/A3 objective, together with the
current-ring B1/B2 downstream tolerance count.

Only ring-joint insertion geometry is checked here. In particular, A3 is not
checked against A2 by a longitudinal seam predictor.
"""

from dataclasses import dataclass
from typing import Dict, Union, Optional

import torch


from tri_insertion.common import _first_config_value


@dataclass(frozen=True)
class NextRingRigidSearchGrid:
    """
    Prepared next-ring A2/A3 rigid-search grid.

    `dtheta_vals_rad` are radians and dx/dy are local-frame translations.
    next_a2 caches both +/- gamma branches because gamma sign is per batch row.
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
    gamma_abs: torch.Tensor
    cos_dtheta_plus_gamma_abs: torch.Tensor
    sin_dtheta_plus_gamma_abs: torch.Tensor
    cos_dtheta_minus_gamma_abs: torch.Tensor
    sin_dtheta_minus_gamma_abs: torch.Tensor
    allowance: float
    allowance_sq: float
    mid_radius: float
    a2_edge_short: float
    a2_edge_long: float
    n_pos_total: int
    n_theta_total: int
    n_total_cases: int
    device: torch.device
    dtype: torch.dtype


def _ensure_batch(x: torch.Tensor, *, name: str) -> torch.Tensor:
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (16,3) or (B,16,3), got {tuple(x.shape)}")
    return x


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"grid step must be > 0, got {step}")
    n = int(round((float(vmax) - float(vmin)) / float(step)))
    vals = torch.linspace(float(vmin), float(vmin) + n * float(step), n + 1, device=device, dtype=dtype)
    if abs(float(vals[-1].item()) - float(vmax)) > 1e-10:
        vals = torch.cat([vals, torch.tensor([float(vmax)], device=device, dtype=dtype)])
    return vals


def _a13_downstream_config_value(cfg, side: str, suffix: str, default):
    return _first_config_value(
        cfg,
        (
            f"a13_eval_downstream_{side}_{suffix}",
            f"a13_eval_downstream_{suffix}",
        ),
        default,
    )


def _canonical_device(device) -> torch.device:
    return torch.empty((), device=device).device


def _next_kind_search_config(cfg, kind: str) -> Dict[str, object]:
    if kind == "next_a2":
        allowance = float(getattr(cfg, "target_a2_allowance", getattr(cfg, "a2_allowance", getattr(cfg, "allowance", 0.8))))
        mid_radius = allowance
    elif kind == "next_a3":
        allowance = float(getattr(cfg, "a3_allowance", getattr(cfg, "a_allowance", getattr(cfg, "allowance", 0.8))))
        mid_radius = float(getattr(cfg, "a3_o15_radius", getattr(cfg, "a1_o5_radius", allowance)))
    else:
        raise ValueError(f"kind must be 'next_a2' or 'next_a3', got {kind!r}")

    dx_min, dx_max = _a13_downstream_config_value(cfg, kind, "dx_range", (-0.8, 0.8))
    dy_min, dy_max = _a13_downstream_config_value(cfg, kind, "dy_range", (-0.8, 0.8))
    dt_min_deg, dt_max_deg = _a13_downstream_config_value(cfg, kind, "theta_range_deg", (-0.1, 0.1))
    return {
        "dx_range": (float(dx_min), float(dx_max)),
        "dy_range": (float(dy_min), float(dy_max)),
        "theta_range_deg": (float(dt_min_deg), float(dt_max_deg)),
        "dx_step": float(_a13_downstream_config_value(cfg, kind, "dx_step", 0.01)),
        "dy_step": float(_a13_downstream_config_value(cfg, kind, "dy_step", 0.01)),
        "theta_step_deg": float(_a13_downstream_config_value(cfg, kind, "theta_step_deg", 0.01)),
        "allowance": allowance,
        "mid_radius": mid_radius,
        "a2_edge_short": float(getattr(cfg, "a2_edge_short")),
        "a2_edge_long": float(getattr(cfg, "a2_edge_long")),
    }


def _check_close_tuple(name: str, got: tuple[float, float], expected: tuple[float, float]) -> None:
    if len(got) != len(expected) or any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(got, expected)):
        raise ValueError(f"{name} mismatch: prepared={got}, expected={expected}")


def _check_close_scalar(name: str, got: float, expected: float) -> None:
    if abs(float(got) - float(expected)) > 1e-12:
        raise ValueError(f"{name} mismatch: prepared={got}, expected={expected}")


def _gamma_from_edges(cfg, *, device, dtype) -> torch.Tensor:
    a_s = float(getattr(cfg, "a2_edge_short"))
    a_l = float(getattr(cfg, "a2_edge_long"))
    cos_gamma = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    return torch.acos(torch.tensor(cos_gamma, device=device, dtype=dtype))


def prepare_next_ring_rigid_search_grid(
    *,
    kind: str,
    cfg,
    device,
    dtype,
) -> NextRingRigidSearchGrid:
    """
    Build a reusable next-ring A2/A3 ring-search grid.

    The returned object is intended to be owned by an A13 optimizer/evaluator
    instance. next_a2 and next_a3 grids are separate because their configs may
    diverge.
    """
    spec = _next_kind_search_config(cfg, kind)
    device = _canonical_device(device)
    gamma_abs = _gamma_from_edges(cfg, device=device, dtype=dtype)
    dx_vals = _inclusive_arange(*spec["dx_range"], spec["dx_step"], device=device, dtype=dtype)
    dy_vals = _inclusive_arange(*spec["dy_range"], spec["dy_step"], device=device, dtype=dtype)
    dtheta_vals_deg = _inclusive_arange(
        *spec["theta_range_deg"],
        spec["theta_step_deg"],
        device=device,
        dtype=dtype,
    )
    dtheta_vals = torch.deg2rad(dtheta_vals_deg)
    dx_grid, dy_grid = torch.meshgrid(dx_vals, dy_vals, indexing="ij")
    pos_mask = (dx_grid * dx_grid + dy_grid * dy_grid) <= (spec["mid_radius"] * spec["mid_radius"] + 1e-12)
    dx_all = dx_grid[pos_mask].reshape(-1)
    dy_all = dy_grid[pos_mask].reshape(-1)
    cos_dtheta = torch.cos(dtheta_vals)
    sin_dtheta = torch.sin(dtheta_vals)
    cos_plus = torch.cos(dtheta_vals + gamma_abs)
    sin_plus = torch.sin(dtheta_vals + gamma_abs)
    cos_minus = torch.cos(dtheta_vals - gamma_abs)
    sin_minus = torch.sin(dtheta_vals - gamma_abs)
    n_pos_total = int(dx_all.numel())
    n_theta_total = int(dtheta_vals.numel())
    return NextRingRigidSearchGrid(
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
        gamma_abs=gamma_abs,
        cos_dtheta_plus_gamma_abs=cos_plus,
        sin_dtheta_plus_gamma_abs=sin_plus,
        cos_dtheta_minus_gamma_abs=cos_minus,
        sin_dtheta_minus_gamma_abs=sin_minus,
        allowance=spec["allowance"],
        allowance_sq=spec["allowance"] * spec["allowance"],
        mid_radius=spec["mid_radius"],
        a2_edge_short=spec["a2_edge_short"],
        a2_edge_long=spec["a2_edge_long"],
        n_pos_total=n_pos_total,
        n_theta_total=n_theta_total,
        n_total_cases=int(n_pos_total * n_theta_total),
        device=device,
        dtype=dtype,
    )


def _validate_next_ring_grid(grid: NextRingRigidSearchGrid, *, kind: str, cfg, device, dtype) -> None:
    spec = _next_kind_search_config(cfg, kind)
    device = _canonical_device(device)
    if grid.kind != kind:
        raise ValueError(f"next-ring prepared grid kind mismatch: prepared={grid.kind!r}, expected={kind!r}")
    if grid.device != device:
        raise ValueError(f"next-ring prepared grid device mismatch: prepared={grid.device}, expected={device}")
    if grid.dtype != dtype:
        raise ValueError(f"next-ring prepared grid dtype mismatch: prepared={grid.dtype}, expected={dtype}")
    _check_close_tuple("next-ring dx_range", grid.dx_range, spec["dx_range"])
    _check_close_tuple("next-ring dy_range", grid.dy_range, spec["dy_range"])
    _check_close_tuple("next-ring theta_range_deg", grid.theta_range_deg, spec["theta_range_deg"])
    for name in ("dx_step", "dy_step", "theta_step_deg", "allowance", "mid_radius", "a2_edge_short", "a2_edge_long"):
        _check_close_scalar(f"next-ring {name}", getattr(grid, name), spec[name])
    if grid.dx_all.device != device or grid.dy_all.device != device or grid.dtheta_vals_rad.device != device:
        raise ValueError("next-ring prepared grid tensors are not on the expected device")
    if grid.dx_all.dtype != dtype or grid.dy_all.dtype != dtype or grid.dtheta_vals_rad.dtype != dtype:
        raise ValueError("next-ring prepared grid tensors do not use the expected dtype")


@torch.no_grad()
def count_a2_rigid_feasible_batch(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 4096,
    theta_chunk: int = 128,
    prepared_grid: Optional[NextRingRigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count next-ring A2 rigid insertions on a dx/dy/dtheta grid.

    O2 is translated in the local frame whose X axis is c2->c1, and the rigid
    triangle is rotated by dtheta before checking O1/O2/O3 against c1/c2/c3.
    """
    block_u_prev_ring_batch = _ensure_batch(block_u_prev_ring_batch, name="block_u_prev_ring_batch")

    B = int(block_u_prev_ring_batch.shape[0])
    device = block_u_prev_ring_batch.device
    dtype = block_u_prev_ring_batch.dtype

    if prepared_grid is None:
        prepared_grid = prepare_next_ring_rigid_search_grid(kind="next_a2", cfg=cfg, device=device, dtype=dtype)
    else:
        _validate_next_ring_grid(prepared_grid, kind="next_a2", cfg=cfg, device=device, dtype=dtype)

    allowance_sq = float(prepared_grid.allowance_sq)
    a_s = float(prepared_grid.a2_edge_short)
    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(n_pos_total * n_theta_total)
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

    c1 = block_u_prev_ring_batch[:, h1, :2]
    c2 = block_u_prev_ring_batch[:, h2, :2]
    c3 = block_u_prev_ring_batch[:, h3, :2]

    ex = c1 - c2
    ex_norm = torch.linalg.norm(ex, dim=1, keepdim=True)
    if torch.any(ex_norm < 1e-12):
        raise RuntimeError("A2 frame build failed: c1 and c2 coincide.")
    ex = ex / ex_norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v3 = c3 - c2
    cross_val = ex[:, 0] * v3[:, 1] - ex[:, 1] * v3[:, 0]
    gamma_positive = cross_val >= 0.0
    rel1 = c1 - c2
    rel3 = c3 - c2
    target1_x = torch.sum(rel1 * ex, dim=1)
    target1_y = torch.sum(rel1 * ey, dim=1)
    target3_x = torch.sum(rel3 * ex, dim=1)
    target3_y = torch.sum(rel3 * ey, dim=1)

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)
        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d2_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = torch.where(
                gamma_positive[:, None],
                prepared_grid.cos_dtheta_plus_gamma_abs[None, ts:te],
                prepared_grid.cos_dtheta_minus_gamma_abs[None, ts:te],
            )
            spg = torch.where(
                gamma_positive[:, None],
                prepared_grid.sin_dtheta_plus_gamma_abs[None, ts:te],
                prepared_grid.sin_dtheta_minus_gamma_abs[None, ts:te],
            )

            o1_x = dx_c[None, :, None] + a_s * cphi[None, None, :]
            o1_y = dy_c[None, :, None] + a_s * sphi[None, None, :]
            o3_x = dx_c[None, :, None] + a_s * cpg[:, None, :]
            o3_y = dy_c[None, :, None] + a_s * spg[:, None, :]

            d1_x = o1_x - target1_x[:, None, None]
            d1_y = o1_y - target1_y[:, None, None]
            d3_x = o3_x - target3_x[:, None, None]
            d3_y = o3_y - target3_y[:, None, None]
            d1_sq = d1_x * d1_x + d1_y * d1_y
            d3_sq = d3_x * d3_x + d3_y * d3_y

            feasible = (
                (d1_sq <= allowance_sq)
                & (d2_sq[None, :, None] <= allowance_sq)
                & (d3_sq <= allowance_sq)
            )
            counts += feasible.sum(dim=(1, 2)).to(torch.int64)

        if debug:
            print(
                f"[A13 NEXT A2 COUNT] pos={ps}:{pe}/{n_pos_total} "
                f"count_min={int(counts.min().item())} count_max={int(counts.max().item())}"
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


@torch.no_grad()
def count_a3_rigid_feasible_batch_triangle_rhs(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid: Optional[NextRingRigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count next-ring A3 rigid-triangle insertions.

    A3 uses the same rigid triangle dimensions as A1. Only ring-joint
    distances to u14/u15/u16 are checked; no A2-A3 seam check is applied.
    """
    block_u_prev_ring_batch = _ensure_batch(block_u_prev_ring_batch, name="block_u_prev_ring_batch")

    B = int(block_u_prev_ring_batch.shape[0])
    device = block_u_prev_ring_batch.device
    dtype = block_u_prev_ring_batch.dtype

    if prepared_grid is None:
        prepared_grid = prepare_next_ring_rigid_search_grid(kind="next_a3", cfg=cfg, device=device, dtype=dtype)
    else:
        _validate_next_ring_grid(prepared_grid, kind="next_a3", cfg=cfg, device=device, dtype=dtype)

    allowance_sq = float(prepared_grid.allowance_sq)
    a_s = float(prepared_grid.a2_edge_short)
    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(n_pos_total * n_theta_total)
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

    u14 = block_u_prev_ring_batch[:, (h1 + 13) % 16, :2]
    u15 = block_u_prev_ring_batch[:, (h2 + 13) % 16, :2]
    u16 = block_u_prev_ring_batch[:, (h3 + 13) % 16, :2]

    v15_14 = u14 - u15
    ex_norm = torch.linalg.norm(v15_14, dim=1, keepdim=True)
    if torch.any(ex_norm < 1e-12):
        raise RuntimeError("A3 triangle_rhs frame build failed: u14 and u15 coincide.")
    ex = v15_14 / ex_norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v15_16 = u16 - u15
    cross_val = ex[:, 0] * v15_16[:, 1] - ex[:, 1] * v15_16[:, 0]
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]
    rel14 = u14 - u15
    rel16 = u16 - u15
    target14_x = torch.sum(rel14 * ex, dim=1)
    target14_y = torch.sum(rel14 * ey, dim=1)
    target16_x = torch.sum(rel16 * ex, dim=1)
    target16_y = torch.sum(rel16 * ey, dim=1)

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)
        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d15_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = prepared_grid.cos_dtheta_plus_gamma_abs[ts:te]
            spg = prepared_grid.sin_dtheta_plus_gamma_abs[ts:te]

            o14_x = dx_c[None, :, None] + a_s * cphi[None, None, :]
            o14_y = dy_c[None, :, None] + a_s * sphi[None, None, :]
            o16_x = dx_c[None, :, None] + a_s * cpg[None, None, :]
            o16_y = dy_c[None, :, None] + a_s * spg[None, None, :]

            d14_x = o14_x - target14_x[:, None, None]
            d14_y = o14_y - target14_y[:, None, None]
            d16_x = o16_x - target16_x[:, None, None]
            d16_y = o16_y - target16_y[:, None, None]
            d14_sq = d14_x * d14_x + d14_y * d14_y
            d16_sq = d16_x * d16_x + d16_y * d16_y

            feasible = (
                (d14_sq <= allowance_sq)
                & (d15_sq[None, :, None] <= allowance_sq)
                & (d16_sq <= allowance_sq)
            )
            counts += feasible.sum(dim=(1, 2)).to(torch.int64)

        if debug:
            print(
                f"[A13 NEXT A3 COUNT] pos={ps}:{pe}/{n_pos_total} "
                f"count_min={int(counts.min().item())} count_max={int(counts.max().item())}"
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


@torch.no_grad()
def count_next_ring_a2_a3_rigid_feasible_batch(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid_next_a2: Optional[NextRingRigidSearchGrid] = None,
    prepared_grid_next_a3: Optional[NextRingRigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Count the combined next-ring A2/A3 downstream tolerance."""
    a2 = count_a2_rigid_feasible_batch(
        block_u_prev_ring_batch,
        cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        return_details=True,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        prepared_grid=prepared_grid_next_a2,
        debug=debug,
    )
    a3 = count_a3_rigid_feasible_batch_triangle_rhs(
        block_u_prev_ring_batch,
        cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        return_details=True,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        prepared_grid=prepared_grid_next_a3,
        debug=debug,
    )

    pair_count = a2["count"] * a3["count"]
    if not return_details:
        return pair_count

    return {
        "pair_count": pair_count,
        "a2_count": a2["count"],
        "a3_count": a3["count"],
        "a2_n_pos_total": a2["n_pos_total"],
        "a2_n_theta_total": a2["n_theta_total"],
        "a2_n_total_cases": a2["n_total_cases"],
        "a3_n_pos_total": a3["n_pos_total"],
        "a3_n_theta_total": a3["n_theta_total"],
        "a3_n_total_cases": a3["n_total_cases"],
    }
