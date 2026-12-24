from __future__ import annotations

"""
B1/B2 downstream tolerance count for the A1/A3 optimization condition.

The counter enumerates rigid-triangle B1 and B2 insertions in configured error
intervals. A candidate is counted only when both checks pass:

1. ring-joint geometry: the three segment points are within the hole allowance;
2. longitudinal seam semantics: the recovered B1-A1 or B2-A3 seam error passes
   the vertical-seam neural-network predictor.

The final B1/B2 tolerance count is the number of feasible B1/B2 pairs, i.e.
`b1_count * b2_count` for each already assembled A1/A3 state.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import torch

from rotation_utils import rotation_matrix
from assembly.k import signed_angle_xy_pairs


from tri_insertion.common import _as_batched_multi, _ensure_batch_tensor, _first_config_value


@dataclass(frozen=True)
class B12RigidSearchGrid:
    """
    Prepared B1/B2 rigid-search grid.

    The tensors live on one device/dtype and are reused across A13 formal
    evaluations. `dtheta_vals` are radians; dx/dy are local-frame translations.
    """

    side: str
    dx_range: tuple[float, float]
    dy_range: tuple[float, float]
    theta_range_deg: tuple[float, float]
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
    device: torch.device
    dtype: torch.dtype


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"grid step must be > 0, got {step}")
    if vmax < vmin:
        raise ValueError(f"vmax must be >= vmin, got vmin={vmin}, vmax={vmax}")

    tol = 1e-10
    vmin_f = float(vmin)
    vmax_f = float(vmax)
    step_f = float(step)
    n = int(math.floor((vmax_f - vmin_f) / step_f))
    vals = vmin_f + step_f * torch.arange(n + 1, device=device, dtype=dtype)
    vals = vals[vals <= vmax_f + tol]
    if vals.numel() == 0:
        vals = torch.tensor([vmin_f], device=device, dtype=dtype)
    if abs(float(vals[-1].item()) - vmax_f) > tol:
        vals = torch.cat([vals, torch.tensor([vmax_f], device=device, dtype=dtype)])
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


def _b12_side_search_config(cfg, side: str) -> Dict[str, Any]:
    if side == "b1":
        allowance = float(cfg.target_b1_allowance)
        mid_radius = float(getattr(cfg, "b1_o8_radius", allowance))
    elif side == "b2":
        allowance = float(cfg.target_b2_allowance)
        mid_radius = float(getattr(cfg, "b2_o12_radius", getattr(cfg, "b1_o8_radius", allowance)))
    else:
        raise ValueError(f"side must be 'b1' or 'b2', got {side!r}")

    dx_min, dx_max = _a13_downstream_config_value(cfg, side, "dx_range", (-0.8, 0.8))
    dy_min, dy_max = _a13_downstream_config_value(cfg, side, "dy_range", (-0.8, 0.8))
    dt_min_deg, dt_max_deg = _a13_downstream_config_value(cfg, side, "theta_range_deg", (-0.1, 0.1))
    return {
        "dx_range": (float(dx_min), float(dx_max)),
        "dy_range": (float(dy_min), float(dy_max)),
        "theta_range_deg": (float(dt_min_deg), float(dt_max_deg)),
        "dx_step": float(_a13_downstream_config_value(cfg, side, "dx_step", 0.01)),
        "dy_step": float(_a13_downstream_config_value(cfg, side, "dy_step", 0.01)),
        "theta_step_deg": float(_a13_downstream_config_value(cfg, side, "theta_step_deg", 0.01)),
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


def prepare_b12_rigid_search_grid(
    *,
    side: str,
    cfg,
    device,
    dtype,
) -> B12RigidSearchGrid:
    """
    Build a reusable B1/B2 search grid on `device`/`dtype`.

    The grid contains local dx/dy positions inside the configured middle-rod
    radius and all dtheta values in radians. B1 and B2 must be prepared
    separately because their config keys may differ.
    """
    spec = _b12_side_search_config(cfg, side)
    device = _canonical_device(device)
    a_s = spec["a2_edge_short"]
    a_l = spec["a2_edge_long"]
    cos_gamma = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = torch.acos(torch.tensor(cos_gamma, device=device, dtype=dtype))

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
    cos_dtheta_gamma = torch.cos(dtheta_vals + gamma)
    sin_dtheta_gamma = torch.sin(dtheta_vals + gamma)
    n_pos_total = int(dx_all.numel())
    n_theta_total = int(dtheta_vals.numel())
    return B12RigidSearchGrid(
        side=side,
        dx_range=spec["dx_range"],
        dy_range=spec["dy_range"],
        theta_range_deg=spec["theta_range_deg"],
        dx_step=spec["dx_step"],
        dy_step=spec["dy_step"],
        theta_step_deg=spec["theta_step_deg"],
        dx_all=dx_all,
        dy_all=dy_all,
        dtheta_vals=dtheta_vals,
        cos_dtheta=cos_dtheta,
        sin_dtheta=sin_dtheta,
        cos_dtheta_gamma=cos_dtheta_gamma,
        sin_dtheta_gamma=sin_dtheta_gamma,
        gamma=gamma,
        allowance=spec["allowance"],
        allowance_sq=spec["allowance"] * spec["allowance"],
        mid_radius=spec["mid_radius"],
        a2_edge_short=a_s,
        a2_edge_long=a_l,
        n_pos_total=n_pos_total,
        n_theta_total=n_theta_total,
        n_total_cases=int(n_pos_total * n_theta_total),
        device=device,
        dtype=dtype,
    )


def _validate_b12_rigid_search_grid(grid: B12RigidSearchGrid, *, side: str, cfg, device, dtype) -> None:
    spec = _b12_side_search_config(cfg, side)
    device = _canonical_device(device)
    if grid.side != side:
        raise ValueError(f"B12 prepared grid side mismatch: prepared={grid.side!r}, expected={side!r}")
    if grid.device != device:
        raise ValueError(f"B12 prepared grid device mismatch: prepared={grid.device}, expected={device}")
    if grid.dtype != dtype:
        raise ValueError(f"B12 prepared grid dtype mismatch: prepared={grid.dtype}, expected={dtype}")
    _check_close_tuple("B12 dx_range", grid.dx_range, spec["dx_range"])
    _check_close_tuple("B12 dy_range", grid.dy_range, spec["dy_range"])
    _check_close_tuple("B12 theta_range_deg", grid.theta_range_deg, spec["theta_range_deg"])
    for name in ("dx_step", "dy_step", "theta_step_deg", "allowance", "mid_radius", "a2_edge_short", "a2_edge_long"):
        _check_close_scalar(f"B12 {name}", getattr(grid, name), spec[name])
    if grid.dx_all.device != device or grid.dy_all.device != device or grid.dtheta_vals.device != device:
        raise ValueError("B12 prepared grid tensors are not on the expected device")
    if grid.dx_all.dtype != dtype or grid.dy_all.dtype != dtype or grid.dtheta_vals.dtype != dtype:
        raise ValueError("B12 prepared grid tensors do not use the expected dtype")


def _predict_mask_required(
    predictor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    dtheta: torch.Tensor,
    *,
    profile: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    if predictor is None:
        raise ValueError("A13 B1/B2 seam count requires predictor_vertical; got None.")
    if profile is not None:
        profile["predictor_input_total"] = float(profile.get("predictor_input_total", 0.0)) + float(dx.numel())
    mask, _ = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
    return mask.to(device=dx.device, dtype=torch.bool)


def _get_a_stage_tensor(stage_out: Dict[str, Any], key: str, subkey: Optional[str] = None) -> torch.Tensor:
    val = stage_out[key]
    if subkey is not None:
        val = val[subkey]
    return val


def _as_stage_batch_tensor(x: torch.Tensor, B: int, *, name: str, device, dtype) -> torch.Tensor:
    x = x.to(device=device, dtype=dtype)
    if x.ndim == 1:
        return x.unsqueeze(0).expand(B, -1)
    if x.ndim == 2 and tuple(x.shape) == (3, 3):
        return x.unsqueeze(0).expand(B, -1, -1)
    if x.ndim >= 2 and int(x.shape[0]) == B:
        return x
    raise ValueError(f"{name} has incompatible batch shape {tuple(x.shape)} for B={B}")


def _as_stage_vector_batch_tensor(x: torch.Tensor, B: int, *, name: str, device, dtype) -> torch.Tensor:
    x = x.to(device=device, dtype=dtype)
    if x.ndim == 1 and int(x.shape[0]) == 3:
        return x.unsqueeze(0).expand(B, -1)
    if x.ndim == 2 and int(x.shape[0]) == B and int(x.shape[1]) == 3:
        return x
    raise ValueError(f"{name} must have shape (3,) or (B,3), got {tuple(x.shape)} for B={B}")


def _right_hand_basis_from_targets(
    first_xy: torch.Tensor,
    mid_xy: torch.Tensor,
    third_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ex = first_xy - mid_xy
    norm = torch.linalg.norm(ex, dim=1, keepdim=True)
    if torch.any(norm < 1e-12):
        raise RuntimeError("rigid triangle frame build failed: first and middle target holes coincide.")
    ex = ex / norm
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    v_third = third_xy - mid_xy
    cross_val = ex[:, 0] * v_third[:, 1] - ex[:, 1] * v_third[:, 0]
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]
    return ex, ey


@torch.no_grad()
def _count_one_side_rigid_with_vertical_seam(
    *,
    side: str,
    block_u_batch: torch.Tensor,
    block_d_after_a3_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a1_out_full: Dict[str, Any],
    a3_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    predictor_vertical=None,
    profile: Optional[Dict[str, float]] = None,
    prepared_grid: Optional[B12RigidSearchGrid] = None,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    debug: bool = False,
) -> Dict[str, torch.Tensor]:
    if side not in {"b1", "b2"}:
        raise ValueError(f"side must be 'b1' or 'b2', got {side!r}")

    B = int(block_u_batch.shape[0])
    device = block_u_batch.device
    dtype = block_u_batch.dtype

    multi = _as_batched_multi(multi_standards_batch, B, device=device, dtype=dtype)
    r_z_org_batch = r_z_org_batch.to(device=device, dtype=dtype)

    Rz_A1_batch = _as_stage_batch_tensor(
        a1_out_full["Rz_A1_batch"], B, name="a1_out_full['Rz_A1_batch']", device=device, dtype=dtype
    )
    Rz_A3_batch = _as_stage_batch_tensor(
        a3_out_full["Rz_A3_batch"], B, name="a3_out_full['Rz_A3_batch']", device=device, dtype=dtype
    )

    if prepared_grid is None:
        prepared_grid = prepare_b12_rigid_search_grid(side=side, cfg=cfg, device=device, dtype=dtype)
    else:
        _validate_b12_rigid_search_grid(prepared_grid, side=side, cfg=cfg, device=device, dtype=dtype)

    a_s = float(prepared_grid.a2_edge_short)
    allowance = float(prepared_grid.allowance)
    allowance_sq = float(prepared_grid.allowance_sq)

    if side == "b1":
        first_idx, mid_idx, third_idx = (h1 + 6) % 16, (h2 + 6) % 16, (h3 + 6) % 16
        first_rod_vec_nominal = torch.einsum("bij,bj->bi", Rz_A1_batch, multi["l2_7"])
        mid_rod_vec_nominal = torch.einsum("bij,bj->bi", Rz_A1_batch, multi["l2_8"])

        gl1 = _as_stage_vector_batch_tensor(
            _get_a_stage_tensor(a1_out_full, "global_errors_left_batch", "l1"),
            B,
            name="a1_out_full['global_errors_left_batch']['l1']",
            device=device,
            dtype=dtype,
        )
        V_l1 = torch.einsum("bij,bj->bi", Rz_A1_batch, multi["l1"])
        base = block_d_after_a3_batch[:, 1, :] + multi["l0"] + gl1 + V_l1
        R_sem = rotation_matrix(degrees["l2"][2]).to(device=device, dtype=dtype)
        semantic_sign = "left"
    else:
        first_idx, mid_idx, third_idx = (h1 + 10) % 16, (h2 + 10) % 16, (h3 + 10) % 16
        first_rod_vec_nominal = torch.einsum("bij,bj->bi", Rz_A3_batch, multi["r2_11"])
        mid_rod_vec_nominal = torch.einsum("bij,bj->bi", Rz_A3_batch, multi["r2_12"])

        gr1 = _as_stage_vector_batch_tensor(
            _get_a_stage_tensor(a3_out_full, "global_errors_right_batch", "r1"),
            B,
            name="a3_out_full['global_errors_right_batch']['r1']",
            device=device,
            dtype=dtype,
        )
        V_r1 = torch.einsum("bij,bj->bi", Rz_A3_batch, multi["r1"])
        base = block_d_after_a3_batch[:, 1, :] + multi["r0"] + gr1 + V_r1
        R_sem = rotation_matrix(degrees["r2"][2]).to(device=device, dtype=dtype)
        semantic_sign = "right"

    dx_all = prepared_grid.dx_all
    dy_all = prepared_grid.dy_all
    dtheta_vals = prepared_grid.dtheta_vals
    n_pos_total = int(prepared_grid.n_pos_total)
    n_theta_total = int(prepared_grid.n_theta_total)
    n_total_cases = int(n_pos_total * n_theta_total)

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
    nominal_mid_to_first_vec = first_rod_vec_nominal - mid_rod_vec_nominal
    rel_first = u_first - u_mid
    rel_third = u_third - u_mid
    target_first_local_x = torch.sum(rel_first * ex, dim=1)
    target_first_local_y = torch.sum(rel_first * ey, dim=1)
    target_third_local_x = torch.sum(rel_third * ex, dim=1)
    target_third_local_y = torch.sum(rel_third * ey, dim=1)

    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)
        dx_c = dx_all[ps:pe]
        dy_c = dy_all[ps:pe]
        d_mid_sq = dx_c * dx_c + dy_c * dy_c

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)
            dt_c = dtheta_vals[ts:te]
            T = int(dt_c.numel())
            cphi = prepared_grid.cos_dtheta[ts:te]
            sphi = prepared_grid.sin_dtheta[ts:te]
            cpg = prepared_grid.cos_dtheta_gamma[ts:te]
            spg = prepared_grid.sin_dtheta_gamma[ts:te]

            p_first_local_x = dx_c[None, :, None] + a_s * cphi[None, None, :]
            p_first_local_y = dy_c[None, :, None] + a_s * sphi[None, None, :]
            p_third_local_x = dx_c[None, :, None] + a_s * cpg[None, None, :]
            p_third_local_y = dy_c[None, :, None] + a_s * spg[None, None, :]

            delta_first_x = p_first_local_x - target_first_local_x[:, None, None]
            delta_first_y = p_first_local_y - target_first_local_y[:, None, None]
            delta_third_x = p_third_local_x - target_third_local_x[:, None, None]
            delta_third_y = p_third_local_y - target_third_local_y[:, None, None]
            d_first_sq = delta_first_x * delta_first_x + delta_first_y * delta_first_y
            d_third_sq = delta_third_x * delta_third_x + delta_third_y * delta_third_y
            ring_ok = (
                (d_first_sq <= allowance_sq)
                & (d_mid_sq[None, :, None] <= allowance_sq)
                & (d_third_sq <= allowance_sq)
            )
            ring_counts += ring_ok.sum(dim=(1, 2)).to(torch.int64)

            ring_idx = torch.nonzero(ring_ok, as_tuple=False)
            if ring_idx.numel() == 0:
                continue

            act_mid_first = a_s * (
                cphi[None, :, None] * ex[:, None, :]
                + sphi[None, :, None] * ey[:, None, :]
            )

            # Geometry angle: no-error B position is defined by the current
            # A-side seam base, not by the receiving hole centers. Compare the
            # no-error B mid->first vector with the actual rigid insertion
            # mid->first vector.
            dtheta_geom = signed_angle_xy_pairs(
                nominal_mid_to_first_vec[:, None, :].expand(B, T, 3),
                act_mid_first,
            )
            cgeom = torch.cos(dtheta_geom)
            sgeom = torch.sin(dtheta_geom)

            mid_rod_vec_xy = mid_rod_vec_nominal[:, :2]
            mid_rod_vec_rot_xy = torch.stack(
                [
                    cgeom * mid_rod_vec_xy[:, None, 0] - sgeom * mid_rod_vec_xy[:, None, 1],
                    sgeom * mid_rod_vec_xy[:, None, 0] + cgeom * mid_rod_vec_xy[:, None, 1],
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
            seam_start_xy = p_mid_selected_xy - mid_rod_vec_rot_xy[b_idx, t_idx, :]
            delta = torch.zeros((int(ring_idx.shape[0]), 3), device=device, dtype=dtype)
            delta[:, :2] = seam_start_xy - base[b_idx, :2]

            rzorg = r_z_org_batch[b_idx]
            if side == "b1":
                R_a = Rz_A1_batch[b_idx]
            else:
                R_a = Rz_A3_batch[b_idx]

            tmp = torch.einsum("fij,fj->fi", rzorg.transpose(1, 2), delta)
            tmp = torch.einsum("fij,fj->fi", R_a.transpose(1, 2), tmp)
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

            seam_ok = _predict_mask_required(
                predictor_vertical,
                sem_dx,
                sem_dy,
                sem_dt,
                profile=profile,
            )
            per_batch = torch.zeros((B,), device=device, dtype=torch.int64)
            per_batch.index_add_(0, b_idx, seam_ok.to(torch.int64))
            seam_counts += per_batch
            counts += per_batch

        if debug:
            print(
                f"[A13 {side.upper()} RIGID+SEAM] pos={ps}:{pe}/{n_pos_total} "
                f"count_min={int(counts.min().item())} count_max={int(counts.max().item())}"
            )

    if profile is not None:
        profile["predictor_pass_count"] = float(profile.get("predictor_pass_count", 0.0)) + float(seam_counts.sum().item())

    return {
        "count": counts,
        "ring_count": ring_counts,
        "seam_count": seam_counts,
        "n_pos_total": torch.tensor(n_pos_total, device=device),
        "n_theta_total": torch.tensor(n_theta_total, device=device),
        "n_total_cases": torch.tensor(n_total_cases, device=device),
    }


@torch.no_grad()
def count_b12_rigid_feasible_batch_for_a13_contexts(
    *,
    block_u_batch: torch.Tensor,
    block_d_after_a3_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a1_out_full: Dict[str, Any],
    a3_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    predictor_vertical=None,
    profile: Optional[Dict[str, float]] = None,
    return_details: bool = False,
    prepared_grid_b1: Optional[B12RigidSearchGrid] = None,
    prepared_grid_b2: Optional[B12RigidSearchGrid] = None,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Count downstream B1/B2 feasible rigid insertions for A1/A3 states.

    Returns
    -------
    return_details=False:
        `(B,)` int64 tensor, the number of feasible B1/B2 pairs.

    return_details=True:
        dict with `pair_count`, `b1_count`, `b2_count`, and grid metadata.
    """
    block_u_batch = _ensure_batch_tensor(block_u_batch, name="block_u_batch")
    block_d_after_a3_batch = _ensure_batch_tensor(block_d_after_a3_batch, name="block_d_after_a3_batch")

    if int(block_u_batch.shape[0]) != int(block_d_after_a3_batch.shape[0]):
        raise ValueError("block_u_batch and block_d_after_a3_batch batch sizes must match")
    if r_z_org_batch.ndim == 2:
        r_z_org_batch = r_z_org_batch.unsqueeze(0).expand(int(block_u_batch.shape[0]), -1, -1)
    if r_z_org_batch.ndim != 3 or int(r_z_org_batch.shape[0]) != int(block_u_batch.shape[0]):
        raise ValueError(f"r_z_org_batch must have shape (B,3,3), got {tuple(r_z_org_batch.shape)}")

    b1 = _count_one_side_rigid_with_vertical_seam(
        side="b1",
        block_u_batch=block_u_batch,
        block_d_after_a3_batch=block_d_after_a3_batch,
        degrees=degrees,
        r_z_org_batch=r_z_org_batch,
        multi_standards_batch=multi_standards_batch,
        a1_out_full=a1_out_full,
        a3_out_full=a3_out_full,
        cfg=cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        predictor_vertical=predictor_vertical,
        profile=profile,
        prepared_grid=prepared_grid_b1,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        debug=debug,
    )
    b2 = _count_one_side_rigid_with_vertical_seam(
        side="b2",
        block_u_batch=block_u_batch,
        block_d_after_a3_batch=block_d_after_a3_batch,
        degrees=degrees,
        r_z_org_batch=r_z_org_batch,
        multi_standards_batch=multi_standards_batch,
        a1_out_full=a1_out_full,
        a3_out_full=a3_out_full,
        cfg=cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        predictor_vertical=predictor_vertical,
        profile=profile,
        prepared_grid=prepared_grid_b2,
        pos_chunk=pos_chunk,
        theta_chunk=theta_chunk,
        debug=debug,
    )

    pair_count = b1["count"] * b2["count"]

    if not return_details:
        return pair_count

    return {
        "pair_count": pair_count,
        "b1_count": b1["count"],
        "b2_count": b2["count"],
        "b1_ring_count": b1["ring_count"],
        "b2_ring_count": b2["ring_count"],
        "b1_seam_count": b1["seam_count"],
        "b2_seam_count": b2["seam_count"],
        "b1_n_pos_total": b1["n_pos_total"],
        "b1_n_theta_total": b1["n_theta_total"],
        "b1_n_total_cases": b1["n_total_cases"],
        "b2_n_pos_total": b2["n_pos_total"],
        "b2_n_theta_total": b2["n_theta_total"],
        "b2_n_total_cases": b2["n_total_cases"],
    }
