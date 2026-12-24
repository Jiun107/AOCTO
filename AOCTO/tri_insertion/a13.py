from __future__ import annotations

"""
A2-condition downstream A1/A3 rigid-triangle insertion counts.

The public count function evaluates, for each already assembled A2 state, how
many downstream A1 and A3 rigid insertion poses are feasible inside prescribed
dx/dy/dtheta intervals. A pose is counted only if both checks pass:

1. ring-joint geometry: all three rigid triangle points fall into the matching
   receiving holes within the configured allowance;
2. longitudinal seam semantics: the rigid pose is converted back to the A2-A1
   or A2-A3 seam-error convention and accepted by the vertical seam predictor.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import time
import torch

from rotation_utils import rotation_matrix
from assembly.k import signed_angle_xy_pairs


from tri_insertion.common import _as_batched_multi, _ensure_batch_tensor, _first_config_value


@dataclass
class A1A3RigidSearchGrid:
    """Prepared A2-downstream A1/A3 rigid search grid on one device/dtype."""

    side: str
    dx_range: Tuple[float, float]
    dy_range: Tuple[float, float]
    theta_range_deg: Tuple[float, float]
    dx_step: float
    dy_step: float
    theta_step_deg: float
    dx_all: torch.Tensor
    dy_all: torch.Tensor
    dtheta_vals: torch.Tensor
    cos_dtheta: torch.Tensor
    sin_dtheta: torch.Tensor
    cos_dtheta_gamma: torch.Tensor
    sin_dtheta_gamma: torch.Tensor
    gamma: torch.Tensor
    allowance: float
    allowance_sq: float
    mid_radius: float
    a2_edge_short: float
    a2_edge_long: float
    n_pos_total: int
    n_theta_total: int
    n_total_cases: int


def _profile_add(profile: Optional[Dict[str, float]], key: str, value: float) -> None:
    if profile is not None:
        profile[key] = float(profile.get(key, 0.0)) + float(value)


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    n = int(torch.floor(torch.tensor((float(vmax) - float(vmin)) / float(step), dtype=dtype)).item()) + 1
    vals = float(vmin) + float(step) * torch.arange(max(0, n), device=device, dtype=dtype)
    vals = vals[vals <= float(vmax) + 1e-10]
    if vals.numel() == 0:
        return torch.empty((0,), device=device, dtype=dtype)
    if abs(float(vals[-1].item()) - float(vmax)) > 1e-10:
        vals = torch.cat([vals, torch.tensor([float(vmax)], device=device, dtype=dtype)])
    return vals


def _predict_mask_required(
    predictor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    dtheta: torch.Tensor,
) -> torch.Tensor:
    if predictor is None:
        raise ValueError("A2 downstream A1/A3 seam count requires predictor_vertical; got None.")
    mask, _ = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
    return mask.to(device=dx.device, dtype=torch.bool)


def _right_hand_basis_from_targets(
    first_xy: torch.Tensor,
    mid_xy: torch.Tensor,
    third_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ex = first_xy - mid_xy
    ex_norm = torch.linalg.norm(ex, dim=1, keepdim=True).clamp_min(1e-12)
    ex = ex / ex_norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v3 = third_xy - mid_xy
    cross_val = ex[:, 0] * v3[:, 1] - ex[:, 1] * v3[:, 0]
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]
    return ex, ey


def _interval_ranges(interval_cfg, fallback_dx, fallback_dy, fallback_dt):
    if interval_cfg is None:
        return fallback_dx, fallback_dy, fallback_dt
    return interval_cfg.dx_range, interval_cfg.dy_range, interval_cfg.dtheta_deg_range


def _a2_downstream_config_value(cfg, side: str, suffix: str, legacy_names, default):
    return _first_config_value(
        cfg,
        (
            f"a2_eval_downstream_{side}_{suffix}",
            f"a2_eval_downstream_{suffix}",
            *legacy_names,
        ),
        default,
    )


def _side_search_config(cfg, side: str, interval_cfg=None):
    if side == "a1":
        allowance = float(cfg.target_a1_allowance)
        fallback_dx = _a2_downstream_config_value(cfg, side, "dx_range", ("a1_dx_range",), (-0.8, 0.8))
        fallback_dy = _a2_downstream_config_value(cfg, side, "dy_range", ("a1_dy_range",), (-0.8, 0.8))
        fallback_dt = _a2_downstream_config_value(
            cfg,
            side,
            "theta_range_deg",
            ("a1_theta_range_deg",),
            (-0.1, 0.1),
        )
        dx_step = float(_a2_downstream_config_value(cfg, side, "dx_step", ("a1_dx_step",), 0.01))
        dy_step = float(_a2_downstream_config_value(cfg, side, "dy_step", ("a1_dy_step",), 0.01))
        dt_step_deg = float(
            _a2_downstream_config_value(cfg, side, "theta_step_deg", ("a1_theta_step_deg",), 0.01)
        )
        mid_radius = float(getattr(cfg, "a1_o5_radius", allowance))
    elif side == "a3":
        allowance = float(cfg.target_a3_allowance)
        fallback_dx = _a2_downstream_config_value(
            cfg,
            side,
            "dx_range",
            ("a3_dx_range", "a1_dx_range"),
            (-0.8, 0.8),
        )
        fallback_dy = _a2_downstream_config_value(
            cfg,
            side,
            "dy_range",
            ("a3_dy_range", "a1_dy_range"),
            (-0.8, 0.8),
        )
        fallback_dt = _a2_downstream_config_value(
            cfg,
            side,
            "theta_range_deg",
            ("a3_theta_range_deg", "a1_theta_range_deg"),
            (-0.1, 0.1),
        )
        dx_step = float(
            _a2_downstream_config_value(cfg, side, "dx_step", ("a3_dx_step", "a1_dx_step"), 0.01)
        )
        dy_step = float(
            _a2_downstream_config_value(cfg, side, "dy_step", ("a3_dy_step", "a1_dy_step"), 0.01)
        )
        dt_step_deg = float(
            _a2_downstream_config_value(
                cfg,
                side,
                "theta_step_deg",
                ("a3_theta_step_deg", "a1_theta_step_deg"),
                0.01,
            )
        )
        mid_radius = float(getattr(cfg, "a3_o15_radius", getattr(cfg, "a1_o5_radius", allowance)))
    else:
        raise ValueError(f"side must be 'a1' or 'a3', got {side!r}")

    dx_range, dy_range, theta_range_deg = _interval_ranges(interval_cfg, fallback_dx, fallback_dy, fallback_dt)
    return {
        "dx_range": (float(dx_range[0]), float(dx_range[1])),
        "dy_range": (float(dy_range[0]), float(dy_range[1])),
        "theta_range_deg": (float(theta_range_deg[0]), float(theta_range_deg[1])),
        "dx_step": float(dx_step),
        "dy_step": float(dy_step),
        "theta_step_deg": float(dt_step_deg),
        "allowance": float(allowance),
        "mid_radius": float(mid_radius),
        "a2_edge_short": float(getattr(cfg, "a2_edge_short")),
        "a2_edge_long": float(getattr(cfg, "a2_edge_long")),
    }


def prepare_a1_a3_rigid_search_grid(
    *,
    side: str,
    cfg,
    interval_cfg=None,
    device,
    dtype,
) -> A1A3RigidSearchGrid:
    """
    Build a fixed A2-downstream A1/A3 rigid search grid.

    Returned tensors live on `device`/`dtype`; theta values are radians.
    """
    device = torch.empty((), device=device).device
    sc = _side_search_config(cfg, side, interval_cfg=interval_cfg)
    a_s = sc["a2_edge_short"]
    a_l = sc["a2_edge_long"]
    cos_gamma = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = torch.acos(torch.tensor(cos_gamma, device=device, dtype=dtype))

    dx_vals = _inclusive_arange(sc["dx_range"][0], sc["dx_range"][1], sc["dx_step"], device=device, dtype=dtype)
    dy_vals = _inclusive_arange(sc["dy_range"][0], sc["dy_range"][1], sc["dy_step"], device=device, dtype=dtype)
    dtheta_vals_deg = _inclusive_arange(
        sc["theta_range_deg"][0],
        sc["theta_range_deg"][1],
        sc["theta_step_deg"],
        device=device,
        dtype=dtype,
    )
    dtheta_vals = torch.deg2rad(dtheta_vals_deg)

    dx_grid, dy_grid = torch.meshgrid(dx_vals, dy_vals, indexing="ij")
    pos_mask = (dx_grid * dx_grid + dy_grid * dy_grid) <= (sc["mid_radius"] * sc["mid_radius"] + 1e-12)
    dx_all = dx_grid[pos_mask].reshape(-1).contiguous()
    dy_all = dy_grid[pos_mask].reshape(-1).contiguous()
    n_pos_total = int(dx_all.numel())
    n_theta_total = int(dtheta_vals.numel())

    return A1A3RigidSearchGrid(
        side=side,
        dx_range=sc["dx_range"],
        dy_range=sc["dy_range"],
        theta_range_deg=sc["theta_range_deg"],
        dx_step=sc["dx_step"],
        dy_step=sc["dy_step"],
        theta_step_deg=sc["theta_step_deg"],
        dx_all=dx_all,
        dy_all=dy_all,
        dtheta_vals=dtheta_vals.contiguous(),
        cos_dtheta=torch.cos(dtheta_vals).contiguous(),
        sin_dtheta=torch.sin(dtheta_vals).contiguous(),
        cos_dtheta_gamma=torch.cos(dtheta_vals + gamma).contiguous(),
        sin_dtheta_gamma=torch.sin(dtheta_vals + gamma).contiguous(),
        gamma=gamma,
        allowance=sc["allowance"],
        allowance_sq=sc["allowance"] * sc["allowance"],
        mid_radius=sc["mid_radius"],
        a2_edge_short=a_s,
        a2_edge_long=a_l,
        n_pos_total=n_pos_total,
        n_theta_total=n_theta_total,
        n_total_cases=int(n_pos_total * n_theta_total),
    )


def _validate_prepared_grid(
    grid: A1A3RigidSearchGrid,
    *,
    side: str,
    cfg,
    interval_cfg=None,
    device,
    dtype,
) -> None:
    device = torch.empty((), device=device).device
    sc = _side_search_config(cfg, side, interval_cfg=interval_cfg)
    checks = {
        "side": grid.side == side,
        "dx_range": grid.dx_range == sc["dx_range"],
        "dy_range": grid.dy_range == sc["dy_range"],
        "theta_range_deg": grid.theta_range_deg == sc["theta_range_deg"],
        "dx_step": grid.dx_step == sc["dx_step"],
        "dy_step": grid.dy_step == sc["dy_step"],
        "theta_step_deg": grid.theta_step_deg == sc["theta_step_deg"],
        "allowance": grid.allowance == sc["allowance"],
        "mid_radius": grid.mid_radius == sc["mid_radius"],
        "a2_edge_short": grid.a2_edge_short == sc["a2_edge_short"],
        "a2_edge_long": grid.a2_edge_long == sc["a2_edge_long"],
    }
    bad = [name for name, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"prepared A2 downstream grid mismatch for {side}: {', '.join(bad)}")
    tensors = (
        grid.dx_all,
        grid.dy_all,
        grid.dtheta_vals,
        grid.cos_dtheta,
        grid.sin_dtheta,
        grid.cos_dtheta_gamma,
        grid.sin_dtheta_gamma,
        grid.gamma,
    )
    for t in tensors:
        if t.device != device or t.dtype != dtype:
            raise ValueError(
                f"prepared A2 downstream grid for {side} has device/dtype "
                f"{t.device}/{t.dtype}, expected {device}/{dtype}"
            )


@torch.no_grad()
def _count_one_side_a1_a3_rigid_with_vertical_seam(
    *,
    side: str,
    block_u_batch: torch.Tensor,
    block_d_after_a2_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    interval_cfg=None,
    predictor_vertical=None,
    profile: Optional[Dict[str, float]] = None,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid: Optional[A1A3RigidSearchGrid] = None,
    debug: bool = False,
) -> Dict[str, torch.Tensor]:
    if side not in {"a1", "a3"}:
        raise ValueError(f"side must be 'a1' or 'a3', got {side!r}")

    B = int(block_u_batch.shape[0])
    device = block_u_batch.device
    dtype = block_u_batch.dtype

    multi = _as_batched_multi(multi_standards_batch, B, device=device, dtype=dtype)
    r_z_org_batch = r_z_org_batch.to(device=device, dtype=dtype)

    if side == "a1":
        first_idx, mid_idx, third_idx = h1 + 3, h2 + 3, h3 + 3
        first_vec_nominal = multi["l1_4"]
        mid_vec_nominal = multi["l1_5"]
        base = block_d_after_a2_batch[:, 1, :] + multi["l0"]
        R_sem = rotation_matrix(degrees["l1"][2]).to(device=device, dtype=dtype)
        semantic_sign = "left"
    else:
        first_idx, mid_idx, third_idx = (h1 + 13) % 16, (h2 + 13) % 16, (h3 + 13) % 16
        first_vec_nominal = multi["r1_14"]
        mid_vec_nominal = multi["r1_15"]
        base = block_d_after_a2_batch[:, 1, :] + multi["r0"]
        R_sem = rotation_matrix(degrees["r1"][2]).to(device=device, dtype=dtype)
        semantic_sign = "right"

    if prepared_grid is None:
        prepared_grid = prepare_a1_a3_rigid_search_grid(
            side=side,
            cfg=cfg,
            interval_cfg=interval_cfg,
            device=device,
            dtype=dtype,
        )
    else:
        _validate_prepared_grid(
            prepared_grid,
            side=side,
            cfg=cfg,
            interval_cfg=interval_cfg,
            device=device,
            dtype=dtype,
        )

    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    dtheta_vals = prepared_grid.dtheta_vals
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(prepared_grid.n_total_cases)
    a_s = float(prepared_grid.a2_edge_short)
    allowance_sq = float(prepared_grid.allowance_sq)

    counts = torch.zeros((B,), device=device, dtype=torch.int64)
    ring_counts = torch.zeros((B,), device=device, dtype=torch.int64)
    seam_counts = torch.zeros((B,), device=device, dtype=torch.int64)

    if n_pos_total == 0:
        return {
            "count": counts,
            "ring_count": ring_counts,
            "seam_count": seam_counts,
            "n_pos_total": torch.tensor(0, device=device),
            "n_theta_total": torch.tensor(n_theta_total, device=device),
            "n_total_cases": torch.tensor(0, device=device),
        }

    u_first = block_u_batch[:, first_idx, :2]
    u_mid = block_u_batch[:, mid_idx, :2]
    u_third = block_u_batch[:, third_idx, :2]
    ex, ey = _right_hand_basis_from_targets(u_first, u_mid, u_third)

    rel_first = u_first - u_mid
    rel_third = u_third - u_mid
    target_first_local_x = (rel_first * ex).sum(dim=1)
    target_first_local_y = (rel_first * ey).sum(dim=1)
    target_third_local_x = (rel_third * ex).sum(dim=1)
    target_third_local_y = (rel_third * ey).sum(dim=1)

    nominal_mid_to_first_vec = first_vec_nominal - mid_vec_nominal

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)
        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d_mid_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            dt_c = dtheta_vals[ts:te]
            T = int(dt_c.numel())

            t_ring0 = time.perf_counter() if profile is not None else 0.0
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = prepared_grid.cos_dtheta_gamma[ts:te]
            spg = prepared_grid.sin_dtheta_gamma[ts:te]

            delta_first_x = (
                dx_c[None, :, None]
                + a_s * cphi[None, None, :]
                - target_first_local_x[:, None, None]
            )
            delta_first_y = (
                dy_c[None, :, None]
                + a_s * sphi[None, None, :]
                - target_first_local_y[:, None, None]
            )
            delta_third_x = (
                dx_c[None, :, None]
                + a_s * cpg[None, None, :]
                - target_third_local_x[:, None, None]
            )
            delta_third_y = (
                dy_c[None, :, None]
                + a_s * spg[None, None, :]
                - target_third_local_y[:, None, None]
            )
            d_first_sq = delta_first_x * delta_first_x + delta_first_y * delta_first_y
            d_third_sq = delta_third_x * delta_third_x + delta_third_y * delta_third_y
            ring_ok = (
                (d_first_sq <= allowance_sq)
                & (d_mid_sq[None, :, None] <= allowance_sq)
                & (d_third_sq <= allowance_sq)
            )
            ring_counts += ring_ok.sum(dim=(1, 2)).to(torch.int64)
            if profile is not None:
                ring_elapsed = time.perf_counter() - t_ring0
                _profile_add(profile, "ring_geom_time", ring_elapsed)
                _profile_add(profile, f"{side}_ring_geom_time", ring_elapsed)
            ring_idx = torch.nonzero(ring_ok, as_tuple=False)
            if ring_idx.numel() == 0:
                continue

            t_seam0 = time.perf_counter() if profile is not None else 0.0
            act_mid_first = a_s * (
                cphi[None, :, None] * ex[:, None, :]
                + sphi[None, :, None] * ey[:, None, :]
            )
            dtheta_geom = signed_angle_xy_pairs(
                nominal_mid_to_first_vec[:, None, :].expand(B, T, 3),
                torch.cat(
                    [
                        act_mid_first,
                        torch.zeros((B, T, 1), device=device, dtype=dtype),
                    ],
                    dim=2,
                ),
            )
            cgeom = torch.cos(dtheta_geom)
            sgeom = torch.sin(dtheta_geom)

            mid_vec_xy = mid_vec_nominal[:, :2]
            mid_vec_rot_xy = torch.stack(
                [
                    cgeom * mid_vec_xy[:, None, 0] - sgeom * mid_vec_xy[:, None, 1],
                    sgeom * mid_vec_xy[:, None, 0] + cgeom * mid_vec_xy[:, None, 1],
                ],
                dim=2,
            )

            b_idx = ring_idx[:, 0]
            p_idx = ring_idx[:, 1]
            t_idx = ring_idx[:, 2]

            dx_selected = dx_c[p_idx]
            dy_selected = dy_c[p_idx]
            p_mid_selected_xy = (
                u_mid[b_idx]
                + dx_selected[:, None] * ex[b_idx]
                + dy_selected[:, None] * ey[b_idx]
            )
            seam_start_xy = p_mid_selected_xy - mid_vec_rot_xy[b_idx, t_idx, :]
            delta = torch.zeros((int(ring_idx.shape[0]), 3), device=device, dtype=dtype)
            delta[:, :2] = seam_start_xy - base[b_idx, :2]

            rzorg = r_z_org_batch[b_idx]
            tmp = torch.einsum("fij,fj->fi", rzorg.transpose(1, 2), delta)
            local = torch.einsum("ij,fj->fi", R_sem.T, tmp)

            dtheta_flat = dtheta_geom[b_idx, t_idx]
            if semantic_sign == "left":
                sem_dx = -local[:, 0]
                sem_dy = -local[:, 1]
                sem_dt = dtheta_flat
            else:
                sem_dx = local[:, 0]
                sem_dy = -local[:, 1]
                sem_dt = -dtheta_flat

            if profile is not None:
                seam_elapsed = time.perf_counter() - t_seam0
                _profile_add(profile, "seam_geom_time", seam_elapsed)
                _profile_add(profile, f"{side}_seam_geom_time", seam_elapsed)

            seam_ok = _predict_mask_required(
                predictor_vertical,
                sem_dx,
                sem_dy,
                sem_dt,
            )
            per_batch = torch.zeros((B,), device=device, dtype=torch.int64)
            per_batch.index_add_(0, b_idx, seam_ok.to(torch.int64))
            seam_counts += per_batch
            counts += per_batch

        if debug:
            print(
                f"[A2 {side.upper()} RIGID+SEAM] pos={ps}:{pe}/{n_pos_total} "
                f"count_min={int(counts.min().item())} count_max={int(counts.max().item())}"
            )

    return {
        "count": counts,
        "ring_count": ring_counts,
        "seam_count": seam_counts,
        "n_pos_total": torch.tensor(n_pos_total, device=device),
        "n_theta_total": torch.tensor(n_theta_total, device=device),
        "n_total_cases": torch.tensor(n_total_cases, device=device),
    }


@torch.no_grad()
def count_a1_a3_rigid_feasible_batch_for_a2_contexts(
    *,
    block_u_batch: torch.Tensor,
    block_d_after_a2_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    interval_cfg_a1=None,
    interval_cfg_a3=None,
    predictor_vertical=None,
    profile: Optional[Dict[str, float]] = None,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    prepared_grid_a1: Optional[A1A3RigidSearchGrid] = None,
    prepared_grid_a3: Optional[A1A3RigidSearchGrid] = None,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count downstream A1/A3 feasible rigid insertions for A2 states.

    return_details=False returns `(B,)` pair counts. return_details=True returns
    individual side counts and grid metadata.
    """
    block_u_batch = _ensure_batch_tensor(block_u_batch, name="block_u_batch")
    block_d_after_a2_batch = _ensure_batch_tensor(block_d_after_a2_batch, name="block_d_after_a2_batch")

    if int(block_u_batch.shape[0]) != int(block_d_after_a2_batch.shape[0]):
        raise ValueError(
            "block_u_batch and block_d_after_a2_batch must have the same batch size, "
            f"got {block_u_batch.shape[0]} and {block_d_after_a2_batch.shape[0]}"
        )
    if r_z_org_batch.ndim != 3 or int(r_z_org_batch.shape[-2]) != 3 or int(r_z_org_batch.shape[-1]) != 3:
        raise ValueError(f"r_z_org_batch must have shape (B,3,3), got {tuple(r_z_org_batch.shape)}")

    a1 = _count_one_side_a1_a3_rigid_with_vertical_seam(
        side="a1",
        block_u_batch=block_u_batch,
        block_d_after_a2_batch=block_d_after_a2_batch,
        degrees=degrees,
        r_z_org_batch=r_z_org_batch,
        multi_standards_batch=multi_standards_batch,
        cfg=cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        interval_cfg=interval_cfg_a1,
        predictor_vertical=predictor_vertical,
        profile=profile,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        prepared_grid=prepared_grid_a1,
        debug=debug,
    )
    a3 = _count_one_side_a1_a3_rigid_with_vertical_seam(
        side="a3",
        block_u_batch=block_u_batch,
        block_d_after_a2_batch=block_d_after_a2_batch,
        degrees=degrees,
        r_z_org_batch=r_z_org_batch,
        multi_standards_batch=multi_standards_batch,
        cfg=cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        interval_cfg=interval_cfg_a3,
        predictor_vertical=predictor_vertical,
        profile=profile,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        prepared_grid=prepared_grid_a3,
        debug=debug,
    )

    pair_count = a1["count"] * a3["count"]
    if not return_details:
        return pair_count

    return {
        "pair_count": pair_count,
        "a1_count": a1["count"],
        "a3_count": a3["count"],
        "a1_ring_count": a1["ring_count"],
        "a3_ring_count": a3["ring_count"],
        "a1_seam_count": a1["seam_count"],
        "a3_seam_count": a3["seam_count"],
        "a1_n_pos_total": a1["n_pos_total"],
        "a1_n_theta_total": a1["n_theta_total"],
        "a1_n_total_cases": a1["n_total_cases"],
        "a3_n_pos_total": a3["n_pos_total"],
        "a3_n_theta_total": a3["n_theta_total"],
        "a3_n_total_cases": a3["n_total_cases"],
    }
