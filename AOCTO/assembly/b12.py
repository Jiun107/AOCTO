from __future__ import annotations

"""
B1/B2 assembly helpers for B1/B2 optimization.

The optimizer converts configuration ranges to radians once. The assembly
functions read the angle column of `forced_err_batch` in radians.
"""

from typing import Any, Dict

import torch

from rotation_utils import rotation_matrix


def _nan_tensor(shape, *, device, dtype) -> torch.Tensor:
    return torch.full(tuple(int(x) for x in shape), float("nan"), device=device, dtype=dtype)


@torch.no_grad()
def _b1_forced_batch_rad_core(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a1_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    allowance_mm: float,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Target-ring B1 assembly with dtheta already in radians."""
    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    allowance = float(allowance_mm)

    arr = forced_err_batch.to(device=device, dtype=dtype)
    if arr.ndim != 2 or int(arr.shape[1]) != 3:
        raise ValueError(f"forced_err_batch must have shape (B,3), got {tuple(arr.shape)}")
    if int(arr.shape[0]) != B:
        raise ValueError(f"forced_err_batch batch mismatch: {int(arr.shape[0])} != {B}")

    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

    if predictor is not None:
        mask_nn = predictor.predict_mask(dx, dy, dtheta)
        if isinstance(mask_nn, tuple):
            mask_nn = mask_nn[0]
        mask_nn = mask_nn.to(device=device, dtype=torch.bool)
    else:
        mask_nn = torch.ones(B, device=device, dtype=torch.bool)

    mask_geom_evaluated = mask_nn.clone()
    mask_geom = torch.zeros(B, device=device, dtype=torch.bool)
    mask_success = torch.zeros(B, device=device, dtype=torch.bool)
    out_block_d = block_d_batch.clone()
    mgerr = _nan_tensor((B, 3), device=device, dtype=dtype)
    p7 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p8 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p9 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p_l2_u = _nan_tensor((B, 3), device=device, dtype=dtype)
    p_l2_d = _nan_tensor((B, 3), device=device, dtype=dtype)
    vl2 = _nan_tensor((B, 3), device=device, dtype=dtype)
    v_l2_u = _nan_tensor((B, 3), device=device, dtype=dtype)
    b1_ud = _nan_tensor((B, 3), device=device, dtype=dtype)
    Rz_B1 = _nan_tensor((B, 3, 3), device=device, dtype=dtype)
    score = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d7 = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d8 = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d9 = torch.full((B,), float("nan"), device=device, dtype=dtype)

    idx_nn = torch.nonzero(mask_nn, as_tuple=False).flatten()
    if idx_nn.numel() == 0:
        if debug:
            print(f"[B12 B1 RAD] B={B} success=0/{B}")
        return {
            "block_d_batch": out_block_d,
            "mask_success": mask_success,
            "mask_nn": mask_nn.clone(),
            "mask_geom": mask_geom.clone(),
            "mask_geom_evaluated": mask_geom_evaluated.clone(),
            "global_err_l2_batch": mgerr.clone(),
            "p7_batch": p7.clone(),
            "p8_batch": p8.clone(),
            "p9_batch": p9.clone(),
            "p_l2_u_batch": p_l2_u.clone(),
            "p_l2_d_batch": p_l2_d.clone(),
            "V_l2_batch": vl2.clone(),
            "Rz_B1_batch": Rz_B1.clone(),
            "V_l2_u_batch": v_l2_u.clone(),
            "b1_ud_batch": b1_ud.clone(),
            "score_batch": score.clone(),
            "d7_batch": d7.clone(),
            "d8_batch": d8.clone(),
            "d9_batch": d9.clone(),
        }

    block_u_v = block_u_batch[idx_nn].contiguous()
    block_d_v = block_d_batch[idx_nn].contiguous()
    r_z_org_v = r_z_org_batch[idx_nn].contiguous()
    multi_v = {
        key: value[idx_nn].contiguous()
        for key, value in multi_standards_batch.items()
    }
    a1_v = {
        "global_errors_left_batch": {
            "l1": a1_out_full["global_errors_left_batch"]["l1"][idx_nn].contiguous(),
        },
        "V_l1_batch": a1_out_full["V_l1_batch"][idx_nn].contiguous(),
        "Rz_A1_batch": a1_out_full["Rz_A1_batch"][idx_nn].contiguous(),
    }
    dx_v = dx[idx_nn]
    dy_v = dy[idx_nn]
    dz_v = dz[idx_nn]
    dtheta_v = dtheta[idx_nn]

    theta_l2 = degrees["l2"][2]
    R_l2 = rotation_matrix(theta_l2).to(device=device, dtype=dtype)

    gl1 = a1_v["global_errors_left_batch"]["l1"].to(device=device, dtype=dtype)
    V_l1 = a1_v["V_l1_batch"].to(device=device, dtype=dtype)
    Rz_A1 = a1_v["Rz_A1_batch"].to(device=device, dtype=dtype)

    base = block_d_v[:, 1, :] + multi_v["l0"] + gl1 + V_l1
    # Standard feature vectors start at the segment mid-plane.
    base[:, 2] = block_d_v[:, 0, 2] + 0.5 * float(cfg.ring_width)

    u7 = block_u_v[:, (h1 + 6) % 16, :2]
    u8 = block_u_v[:, (h2 + 6) % 16, :2]
    u9 = block_u_v[:, (h3 + 6) % 16, :2]

    def _ref(name: str) -> torch.Tensor:
        return torch.einsum("bij,bj->bi", Rz_A1, multi_v[name])

    l2_ref = _ref("l2")
    l2_7_ref = _ref("l2_7")
    l2_8_ref = _ref("l2_8")
    l2_9_ref = _ref("l2_9")
    l2_u_ref = _ref("l2_u")
    l2_d_ref = _ref("l2_d")

    err = torch.stack([-dx_v, -dy_v, dz_v], dim=1)
    gerr_v = torch.einsum("ij,bj->bi", R_l2, err)
    gerr_v = torch.einsum("bij,bj->bi", Rz_A1, gerr_v)
    mgerr_v = torch.einsum("bij,bj->bi", r_z_org_v, gerr_v)

    Rz_B1_v = rotation_matrix(dtheta_v).to(device=device, dtype=dtype)

    vl2_v = torch.einsum("bij,bj->bi", Rz_B1_v, l2_ref)
    v7 = torch.einsum("bij,bj->bi", Rz_B1_v, l2_7_ref)
    v8 = torch.einsum("bij,bj->bi", Rz_B1_v, l2_8_ref)
    v9 = torch.einsum("bij,bj->bi", Rz_B1_v, l2_9_ref)
    v_l2_u_v = torch.einsum("bij,bj->bi", Rz_B1_v, l2_u_ref)
    v_l2_d_v = torch.einsum("bij,bj->bi", Rz_B1_v, l2_d_ref)

    p7_v = base + mgerr_v + v7
    p8_v = base + mgerr_v + v8
    p9_v = base + mgerr_v + v9
    p_l2_u_v = base + mgerr_v + v_l2_u_v
    p_l2_d_v = base + mgerr_v + v_l2_d_v

    d7_v = torch.linalg.norm(p7_v[:, :2] - u7, dim=1)
    d8_v = torch.linalg.norm(p8_v[:, :2] - u8, dim=1)
    d9_v = torch.linalg.norm(p9_v[:, :2] - u9, dim=1)
    score_v = d7_v + d8_v + d9_v

    mask_geom_v = (d7_v <= allowance) & (d8_v <= allowance) & (d9_v <= allowance)
    mask_geom[idx_nn] = mask_geom_v
    mask_success = mask_nn & mask_geom

    mgerr[idx_nn] = mgerr_v
    p7[idx_nn] = p7_v
    p8[idx_nn] = p8_v
    p9[idx_nn] = p9_v
    p_l2_u[idx_nn] = p_l2_u_v
    p_l2_d[idx_nn] = p_l2_d_v
    vl2[idx_nn] = vl2_v
    Rz_B1[idx_nn] = Rz_B1_v
    v_l2_u[idx_nn] = v_l2_u_v
    b1_ud[idx_nn] = v_l2_d_v - v_l2_u_v
    score[idx_nn] = score_v
    d7[idx_nn] = d7_v
    d8[idx_nn] = d8_v
    d9[idx_nn] = d9_v

    idx_ok = torch.nonzero(mask_success, as_tuple=False).flatten()
    if idx_ok.numel() > 0:
        out_block_d[idx_ok, 6, :2] = p7[idx_ok, :2]
        out_block_d[idx_ok, 7, :2] = p8[idx_ok, :2]
        out_block_d[idx_ok, 8, :2] = p9[idx_ok, :2]
        out_block_d[idx_ok, 6:9, 2] = block_d_batch[idx_ok, 0, 2:3]

    if debug:
        print(f"[B12 B1 RAD] B={B} success={int(mask_success.sum().item())}/{B}")

    return {
        "block_d_batch": out_block_d,
        "mask_success": mask_success,
        "mask_nn": mask_nn.clone(),
        "mask_geom": mask_geom.clone(),
        "mask_geom_evaluated": mask_geom_evaluated.clone(),
        "global_err_l2_batch": mgerr.clone(),
        "p7_batch": p7.clone(),
        "p8_batch": p8.clone(),
        "p9_batch": p9.clone(),
        "p_l2_u_batch": p_l2_u.clone(),
        "p_l2_d_batch": p_l2_d.clone(),
        "V_l2_batch": vl2.clone(),
        "Rz_B1_batch": Rz_B1.clone(),
        "V_l2_u_batch": v_l2_u.clone(),
        "b1_ud_batch": b1_ud.clone(),
        "score_batch": score.clone(),
        "d7_batch": d7.clone(),
        "d8_batch": d8.clone(),
        "d9_batch": d9.clone(),
    }


def target_b1_forced_batch_rad(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a1_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    return _b1_forced_batch_rad_core(
        block_u_batch,
        block_d_batch,
        degrees,
        r_z_org_batch,
        multi_standards_batch,
        a1_out_full,
        cfg,
        h1,
        h2,
        h3,
        allowance_mm=float(cfg.target_b1_allowance),
        forced_err_batch=forced_err_batch,
        predictor=predictor,
        debug=debug,
    )


@torch.no_grad()
def _b2_forced_batch_rad_core(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a3_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    allowance_mm: float,
    forced_err_batch: torch.Tensor,
    compute_score: bool = True,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Target-ring B2 assembly with dtheta already in radians."""
    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    allowance = float(allowance_mm)

    arr = forced_err_batch.to(device=device, dtype=dtype)
    if arr.ndim != 2 or int(arr.shape[1]) != 3:
        raise ValueError(f"forced_err_batch must have shape (B,3), got {tuple(arr.shape)}")
    if int(arr.shape[0]) != B:
        raise ValueError(f"forced_err_batch batch mismatch: {int(arr.shape[0])} != {B}")

    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

    if predictor is not None:
        mask_nn = predictor.predict_mask(dx, dy, dtheta)
        if isinstance(mask_nn, tuple):
            mask_nn = mask_nn[0]
        mask_nn = mask_nn.to(device=device, dtype=torch.bool)
    else:
        mask_nn = torch.ones(B, device=device, dtype=torch.bool)

    mask_geom_evaluated = mask_nn.clone()
    mask_geom = torch.zeros(B, device=device, dtype=torch.bool)
    mask_success = torch.zeros(B, device=device, dtype=torch.bool)
    out_block_d = block_d_batch.clone()
    mgerr = _nan_tensor((B, 3), device=device, dtype=dtype)
    p11 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p12 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p13 = _nan_tensor((B, 3), device=device, dtype=dtype)
    p_r2_u = _nan_tensor((B, 3), device=device, dtype=dtype)
    p_r2_d = _nan_tensor((B, 3), device=device, dtype=dtype)
    vr2 = _nan_tensor((B, 3), device=device, dtype=dtype)
    b2_ud = _nan_tensor((B, 3), device=device, dtype=dtype)
    Rz_B2 = _nan_tensor((B, 3, 3), device=device, dtype=dtype)
    score = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d11 = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d12 = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d13 = torch.full((B,), float("nan"), device=device, dtype=dtype)

    idx_nn = torch.nonzero(mask_nn, as_tuple=False).flatten()
    if idx_nn.numel() == 0:
        if debug:
            print(f"[B12 B2 RAD] B={B} success=0/{B}")
        return {
            "block_d_batch": out_block_d,
            "mask_success": mask_success,
            "mask_nn": mask_nn.clone(),
            "mask_geom": mask_geom.clone(),
            "mask_geom_evaluated": mask_geom_evaluated.clone(),
            "global_err_r2_batch": mgerr.clone(),
            "p11_batch": p11.clone(),
            "p12_batch": p12.clone(),
            "p13_batch": p13.clone(),
            "p_r2_u_batch": p_r2_u.clone(),
            "p_r2_d_batch": p_r2_d.clone(),
            "V_r2_batch": vr2.clone(),
            "Rz_B2_batch": Rz_B2.clone(),
            "b2_ud_batch": b2_ud.clone(),
            "score_batch": score.clone(),
            "d11_batch": d11.clone(),
            "d12_batch": d12.clone(),
            "d13_batch": d13.clone(),
        }

    block_u_v = block_u_batch[idx_nn].contiguous()
    block_d_v = block_d_batch[idx_nn].contiguous()
    r_z_org_v = r_z_org_batch[idx_nn].contiguous()
    multi_v = {
        key: value[idx_nn].contiguous()
        for key, value in multi_standards_batch.items()
    }
    a3_v = {
        "global_errors_right_batch": {
            "r1": a3_out_full["global_errors_right_batch"]["r1"][idx_nn].contiguous(),
        },
        "V_r1_batch": a3_out_full["V_r1_batch"][idx_nn].contiguous(),
        "Rz_A3_batch": a3_out_full["Rz_A3_batch"][idx_nn].contiguous(),
    }
    dx_v = dx[idx_nn]
    dy_v = dy[idx_nn]
    dz_v = dz[idx_nn]
    dtheta_v = dtheta[idx_nn]

    theta_r2 = degrees["r2"][2]
    R_r2 = rotation_matrix(theta_r2).to(device=device, dtype=dtype)

    gr1 = a3_v["global_errors_right_batch"]["r1"].to(device=device, dtype=dtype)
    V_r1 = a3_v["V_r1_batch"].to(device=device, dtype=dtype)
    Rz_A3 = a3_v["Rz_A3_batch"].to(device=device, dtype=dtype)

    base = block_d_v[:, 1, :] + multi_v["r0"] + gr1 + V_r1
    # Standard feature vectors start at the segment mid-plane.
    base[:, 2] = block_d_v[:, 0, 2] + 0.5 * float(cfg.ring_width)

    u11 = block_u_v[:, (h1 + 10) % 16, :2]
    u12 = block_u_v[:, (h2 + 10) % 16, :2]
    u13 = block_u_v[:, (h3 + 10) % 16, :2]

    def _ref(name: str) -> torch.Tensor:
        return torch.einsum("bij,bj->bi", Rz_A3, multi_v[name])

    r2_ref = _ref("r2")
    r11_ref = _ref("r2_11")
    r12_ref = _ref("r2_12")
    r13_ref = _ref("r2_13")
    r2_u_ref = _ref("r2_u")
    r2_d_ref = _ref("r2_d")

    err = torch.stack([dx_v, -dy_v, dz_v], dim=1)
    gerr_v = torch.einsum("ij,bj->bi", R_r2, err)
    gerr_v = torch.einsum("bij,bj->bi", Rz_A3, gerr_v)
    mgerr_v = torch.einsum("bij,bj->bi", r_z_org_v, gerr_v)

    Rz_B2_v = rotation_matrix(-dtheta_v).to(device=device, dtype=dtype)

    vr2_v = torch.einsum("bij,bj->bi", Rz_B2_v, r2_ref)
    v11 = torch.einsum("bij,bj->bi", Rz_B2_v, r11_ref)
    v12 = torch.einsum("bij,bj->bi", Rz_B2_v, r12_ref)
    v13 = torch.einsum("bij,bj->bi", Rz_B2_v, r13_ref)
    v_r2_u = torch.einsum("bij,bj->bi", Rz_B2_v, r2_u_ref)
    v_r2_d = torch.einsum("bij,bj->bi", Rz_B2_v, r2_d_ref)

    p11_v = base + mgerr_v + v11
    p12_v = base + mgerr_v + v12
    p13_v = base + mgerr_v + v13
    p_r2_u_v = base + mgerr_v + v_r2_u
    p_r2_d_v = base + mgerr_v + v_r2_d

    d11_v = torch.linalg.norm(p11_v[:, :2] - u11, dim=1)
    d12_v = torch.linalg.norm(p12_v[:, :2] - u12, dim=1)
    d13_v = torch.linalg.norm(p13_v[:, :2] - u13, dim=1)
    score_v = d11_v + d12_v + d13_v if compute_score else None

    mask_geom_v = (d11_v <= allowance) & (d12_v <= allowance) & (d13_v <= allowance)
    mask_geom[idx_nn] = mask_geom_v
    mask_success = mask_nn & mask_geom

    mgerr[idx_nn] = mgerr_v
    p11[idx_nn] = p11_v
    p12[idx_nn] = p12_v
    p13[idx_nn] = p13_v
    p_r2_u[idx_nn] = p_r2_u_v
    p_r2_d[idx_nn] = p_r2_d_v
    vr2[idx_nn] = vr2_v
    Rz_B2[idx_nn] = Rz_B2_v
    b2_ud[idx_nn] = v_r2_d - v_r2_u
    if score_v is not None:
        score[idx_nn] = score_v
    d11[idx_nn] = d11_v
    d12[idx_nn] = d12_v
    d13[idx_nn] = d13_v

    idx_ok = torch.nonzero(mask_success, as_tuple=False).flatten()
    if idx_ok.numel() > 0:
        out_block_d[idx_ok, 10, :2] = p11[idx_ok, :2]
        out_block_d[idx_ok, 11, :2] = p12[idx_ok, :2]
        out_block_d[idx_ok, 12, :2] = p13[idx_ok, :2]
        out_block_d[idx_ok, 10:13, 2] = block_d_batch[idx_ok, 0, 2:3]

    if debug:
        print(f"[B12 B2 RAD] B={B} success={int(mask_success.sum().item())}/{B}")

    return {
        "block_d_batch": out_block_d,
        "mask_success": mask_success,
        "mask_nn": mask_nn.clone(),
        "mask_geom": mask_geom.clone(),
        "mask_geom_evaluated": mask_geom_evaluated.clone(),
        "global_err_r2_batch": mgerr.clone(),
        "p11_batch": p11.clone(),
        "p12_batch": p12.clone(),
        "p13_batch": p13.clone(),
        "p_r2_u_batch": p_r2_u.clone(),
        "p_r2_d_batch": p_r2_d.clone(),
        "V_r2_batch": vr2.clone(),
        "Rz_B2_batch": Rz_B2.clone(),
        "b2_ud_batch": b2_ud.clone(),
        "score_batch": score.clone(),
        "d11_batch": d11.clone(),
        "d12_batch": d12.clone(),
        "d13_batch": d13.clone(),
    }


def target_b2_forced_batch_rad(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    a3_out_full: Dict[str, Any],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    return _b2_forced_batch_rad_core(
        block_u_batch,
        block_d_batch,
        degrees,
        r_z_org_batch,
        multi_standards_batch,
        a3_out_full,
        cfg,
        h1,
        h2,
        h3,
        allowance_mm=float(cfg.target_b2_allowance),
        forced_err_batch=forced_err_batch,
        predictor=predictor,
        debug=debug,
    )
