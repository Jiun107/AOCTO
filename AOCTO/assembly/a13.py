from __future__ import annotations

from typing import Dict

import torch

from rotation_utils import rotation_matrix


@torch.no_grad()
def _a1_forced_batch_rad_core(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    ring_num: int,
    degrees,
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1,
    h2,
    h3,
    *,
    allowance_mm: float,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
):
    """A1 assembly with batch-shaped prefix geometry and radian dtheta."""
    if block_u_batch.ndim != 3 or block_u_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_u_batch must have shape (B,16,3), got {tuple(block_u_batch.shape)}")
    if block_d_batch.ndim != 3 or block_d_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_d_batch must have shape (B,16,3), got {tuple(block_d_batch.shape)}")
    if r_z_org_batch.ndim != 3 or r_z_org_batch.shape[-2:] != (3, 3):
        raise ValueError(f"r_z_org_batch must have shape (B,3,3), got {tuple(r_z_org_batch.shape)}")

    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    if int(block_u_batch.shape[0]) != B or int(r_z_org_batch.shape[0]) != B:
        raise ValueError("block_u_batch, block_d_batch and r_z_org_batch must have the same batch size")

    arr = forced_err_batch.to(device=device, dtype=dtype)
    if arr.ndim != 2 or int(arr.shape[1]) != 3:
        raise ValueError(f"forced_err_batch must have shape (B,3), got {tuple(arr.shape)}")
    if int(arr.shape[0]) != B:
        raise ValueError(f"forced_err_batch batch mismatch: {int(arr.shape[0])} != {B}")

    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

    allowance = float(allowance_mm)

    if predictor is not None:
        mask_nn, prob_nn = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
        mask_nn = mask_nn.to(device=device)
        prob_nn = prob_nn.to(device=device)
    else:
        mask_nn = torch.ones(B, device=device, dtype=torch.bool)
        prob_nn = None

    idx_nn = torch.nonzero(mask_nn, as_tuple=False).flatten()
    mask_geom_evaluated = mask_nn.clone()
    mask_geom = torch.zeros(B, device=device, dtype=torch.bool)

    block_d_out = block_d_batch.clone()
    mgerr_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p3_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p4_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p5_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    V_l1_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    Rz_A1_full = torch.full((B, 3, 3), float("nan"), device=device, dtype=dtype)
    d4_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d5_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d6_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    dtheta_A1_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    pl1_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)

    if idx_nn.numel() > 0:
        block_u_v = block_u_batch[idx_nn].contiguous()
        block_d_v = block_d_batch[idx_nn].contiguous().clone()
        r_z_org_v = r_z_org_batch[idx_nn].contiguous()
        multi_v = {key: value[idx_nn].contiguous().to(device=device, dtype=dtype) for key, value in multi_standards_batch.items()}
        dx_v = dx[idx_nn]
        dy_v = dy[idx_nn]
        dz_v = dz[idx_nn]
        dtheta_v = dtheta[idx_nn]

        z_ring = block_d_v[:, 0, 2]
        block_d_v[:, 3, 2] = z_ring
        block_d_v[:, 4, 2] = z_ring
        block_d_v[:, 5, 2] = z_ring

        theta_l1 = degrees["l1"][2]
        R_l1 = rotation_matrix(theta_l1).to(device=device, dtype=dtype)

        base = block_d_v[:, 1, :] + multi_v["l0"]
        # Standard feature vectors start at the segment mid-plane.
        base[:, 2] = block_d_v[:, 0, 2] + 0.5 * float(cfg.ring_width)
        u4 = block_u_v[:, h1 + 3, :2].to(device=device, dtype=dtype)
        u5 = block_u_v[:, h2 + 3, :2].to(device=device, dtype=dtype)
        u6 = block_u_v[:, h3 + 3, :2].to(device=device, dtype=dtype)

        err = torch.stack([-dx_v, -dy_v, dz_v], dim=1)
        gerr = torch.einsum("ij,bj->bi", R_l1, err)
        mgerr = torch.einsum("bij,bj->bi", r_z_org_v.to(device=device, dtype=dtype), gerr)

        Rz_A1 = rotation_matrix(dtheta_v).to(device=device, dtype=dtype)

        V_l1_batch = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1"])
        v4 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_4"])
        v5 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_5"])
        v6 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_6"])

        pl1 = base + mgerr + V_l1_batch
        p3 = base + mgerr + v4
        p4 = base + mgerr + v5
        p5 = base + mgerr + v6

        d4 = torch.linalg.norm(p3[:, :2] - u4, dim=1)
        d5 = torch.linalg.norm(p4[:, :2] - u5, dim=1)
        d6 = torch.linalg.norm(p5[:, :2] - u6, dim=1)

        mask_geom_v = (d4 <= allowance) & (d5 <= allowance) & (d6 <= allowance)
        mask_geom[idx_nn] = mask_geom_v

        block_d_v[:, 3, 0:2] = p3[:, 0:2]
        block_d_v[:, 4, 0:2] = p4[:, 0:2]
        block_d_v[:, 5, 0:2] = p5[:, 0:2]
        block_d_out[idx_nn] = block_d_v
        mgerr_full[idx_nn] = mgerr
        p3_full[idx_nn] = p3
        p4_full[idx_nn] = p4
        p5_full[idx_nn] = p5
        V_l1_full[idx_nn] = V_l1_batch
        Rz_A1_full[idx_nn] = Rz_A1
        d4_full[idx_nn] = d4
        d5_full[idx_nn] = d5
        d6_full[idx_nn] = d6
        dtheta_A1_full[idx_nn] = dtheta_v
        pl1_full[idx_nn] = pl1

    mask_success = mask_nn & mask_geom

    if debug:
        print(
            f"[A13 A1 RAD BATCH] ring={ring_num} "
            f"nn_pass={int(mask_nn.sum().item())}/{B} "
            f"geom_pass={int(mask_geom.sum().item())}/{B} "
            f"final={int(mask_success.sum().item())}/{B}"
        )

    return {
        "block_u_batch": block_u_batch.clone(),
        "block_d_batch": block_d_out,
        "mask_nn": mask_nn,
        "mask_geom": mask_geom,
        "mask_geom_evaluated": mask_geom_evaluated,
        "mask_success": mask_success,
        "global_errors_left_batch": {"l1": mgerr_full},
        "sum_points_batch": {
            "l1_4": p3_full,
            "l1_5": p4_full,
            "l1_6": p5_full,
        },
        "V_l1_batch": V_l1_full,
        "Rz_A1_batch": Rz_A1_full,
        "dx_localA1_batch": mgerr_full[:, 0].clone(),
        "dy_localA1_batch": mgerr_full[:, 1].clone(),
        "dtheta_localA1_batch": dtheta_A1_full,
        "d4_batch": d4_full,
        "d5_batch": d5_full,
        "d6_batch": d6_full,
        "pl1_batch": pl1_full,
        "prob_nn": prob_nn,
    }


def target_a1_forced_batch_rad(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    ring_num: int,
    degrees,
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1,
    h2,
    h3,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
):
    return _a1_forced_batch_rad_core(
        block_u_batch,
        block_d_batch,
        ring_num,
        degrees,
        r_z_org_batch,
        multi_standards_batch,
        cfg,
        h1,
        h2,
        h3,
        allowance_mm=float(cfg.target_a1_allowance),
        forced_err_batch=forced_err_batch,
        predictor=predictor,
        debug=debug,
    )


@torch.no_grad()
def _a3_forced_batch_rad_core(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    ring_num: int,
    degrees,
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1,
    h2,
    h3,
    *,
    allowance_mm: float,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
):
    """A3 assembly with batch-shaped prefix geometry and radian dtheta."""
    if block_u_batch.ndim != 3 or block_u_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_u_batch must have shape (B,16,3), got {tuple(block_u_batch.shape)}")
    if block_d_batch.ndim != 3 or block_d_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_d_batch must have shape (B,16,3), got {tuple(block_d_batch.shape)}")
    if r_z_org_batch.ndim != 3 or r_z_org_batch.shape[-2:] != (3, 3):
        raise ValueError(f"r_z_org_batch must have shape (B,3,3), got {tuple(r_z_org_batch.shape)}")

    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    if int(block_u_batch.shape[0]) != B or int(r_z_org_batch.shape[0]) != B:
        raise ValueError("block_u_batch, block_d_batch and r_z_org_batch must have the same batch size")

    arr = forced_err_batch.to(device=device, dtype=dtype)
    if arr.ndim != 2 or int(arr.shape[1]) != 3:
        raise ValueError(f"forced_err_batch must have shape (B,3), got {tuple(arr.shape)}")
    if int(arr.shape[0]) != B:
        raise ValueError(f"forced_err_batch batch mismatch: {int(arr.shape[0])} != {B}")

    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

    allowance = float(allowance_mm)

    if predictor is not None:
        mask_nn, prob_nn = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
        mask_nn = mask_nn.to(device=device)
        prob_nn = prob_nn.to(device=device)
    else:
        mask_nn = torch.ones(B, device=device, dtype=torch.bool)
        prob_nn = None

    idx_nn = torch.nonzero(mask_nn, as_tuple=False).flatten()
    mask_geom_evaluated = mask_nn.clone()
    mask_geom = torch.zeros(B, device=device, dtype=torch.bool)

    block_d_out = block_d_batch.clone()
    mgerr_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p14_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p15_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p16_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    V_r1_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    Rz_A3_full = torch.full((B, 3, 3), float("nan"), device=device, dtype=dtype)
    d14_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d15_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    d16_full = torch.full((B,), float("nan"), device=device, dtype=dtype)
    dtheta_A3_full = torch.full((B,), float("nan"), device=device, dtype=dtype)

    if idx_nn.numel() > 0:
        block_u_v = block_u_batch[idx_nn].contiguous()
        block_d_v = block_d_batch[idx_nn].contiguous().clone()
        r_z_org_v = r_z_org_batch[idx_nn].contiguous()
        multi_v = {key: value[idx_nn].contiguous().to(device=device, dtype=dtype) for key, value in multi_standards_batch.items()}
        dx_v = dx[idx_nn]
        dy_v = dy[idx_nn]
        dz_v = dz[idx_nn]
        dtheta_v = dtheta[idx_nn]

        z_ring = block_d_v[:, 0, 2]
        block_d_v[:, 13, 2] = z_ring
        block_d_v[:, 14, 2] = z_ring
        block_d_v[:, 15, 2] = z_ring

        theta_r1 = degrees["r1"][2]
        R_r1 = rotation_matrix(theta_r1).to(device=device, dtype=dtype)

        base = block_d_v[:, 1, :] + multi_v["r0"]
        # Standard feature vectors start at the segment mid-plane.
        base[:, 2] = block_d_v[:, 0, 2] + 0.5 * float(cfg.ring_width)
        u14 = block_u_v[:, (h1 + 13) % 16, :2].to(device=device, dtype=dtype)
        u15 = block_u_v[:, (h2 + 13) % 16, :2].to(device=device, dtype=dtype)
        u16 = block_u_v[:, (h3 + 13) % 16, :2].to(device=device, dtype=dtype)

        err = torch.stack([dx_v, -dy_v, dz_v], dim=1)
        gerr = torch.einsum("ij,bj->bi", R_r1, err)
        mgerr = torch.einsum("bij,bj->bi", r_z_org_v.to(device=device, dtype=dtype), gerr)

        Rz_A3 = rotation_matrix(-dtheta_v).to(device=device, dtype=dtype)

        V_r1_batch = torch.einsum("bij,bj->bi", Rz_A3, multi_v["r1"])
        v14 = torch.einsum("bij,bj->bi", Rz_A3, multi_v["r1_14"])
        v15 = torch.einsum("bij,bj->bi", Rz_A3, multi_v["r1_15"])
        v16 = torch.einsum("bij,bj->bi", Rz_A3, multi_v["r1_16"])

        p14 = base + mgerr + v14
        p15 = base + mgerr + v15
        p16 = base + mgerr + v16

        d14 = torch.linalg.norm(p14[:, :2] - u14, dim=1)
        d15 = torch.linalg.norm(p15[:, :2] - u15, dim=1)
        d16 = torch.linalg.norm(p16[:, :2] - u16, dim=1)

        mask_geom_v = (d14 <= allowance) & (d15 <= allowance) & (d16 <= allowance)
        mask_geom[idx_nn] = mask_geom_v

        block_d_v[:, 13, 0:2] = p14[:, 0:2]
        block_d_v[:, 14, 0:2] = p15[:, 0:2]
        block_d_v[:, 15, 0:2] = p16[:, 0:2]
        block_d_out[idx_nn] = block_d_v
        mgerr_full[idx_nn] = mgerr
        p14_full[idx_nn] = p14
        p15_full[idx_nn] = p15
        p16_full[idx_nn] = p16
        V_r1_full[idx_nn] = V_r1_batch
        Rz_A3_full[idx_nn] = Rz_A3
        d14_full[idx_nn] = d14
        d15_full[idx_nn] = d15
        d16_full[idx_nn] = d16
        dtheta_A3_full[idx_nn] = dtheta_v

    mask_success = mask_nn & mask_geom

    if debug:
        print(
            f"[A13 A3 RAD BATCH] ring={ring_num} "
            f"nn_pass={int(mask_nn.sum().item())}/{B} "
            f"geom_pass={int(mask_geom.sum().item())}/{B} "
            f"final={int(mask_success.sum().item())}/{B}"
        )

    return {
        "block_d_batch": block_d_out,
        "mask_nn": mask_nn,
        "mask_geom": mask_geom,
        "mask_geom_evaluated": mask_geom_evaluated,
        "mask_success": mask_success,
        "global_errors_right_batch": {"r1": mgerr_full},
        "sum_points_batch": {
            "r1_14": p14_full,
            "r1_15": p15_full,
            "r1_16": p16_full,
        },
        "V_r1_batch": V_r1_full,
        "Rz_A3_batch": Rz_A3_full,
        "dx_localA3_batch": mgerr_full[:, 0].clone(),
        "dy_localA3_batch": mgerr_full[:, 1].clone(),
        "dtheta_localA3_batch": dtheta_A3_full,
        "d14_batch": d14_full,
        "d15_batch": d15_full,
        "d16_batch": d16_full,
        "prob_nn": prob_nn,
    }


def target_a3_forced_batch_rad(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    ring_num: int,
    degrees,
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1,
    h2,
    h3,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
):
    return _a3_forced_batch_rad_core(
        block_u_batch,
        block_d_batch,
        ring_num,
        degrees,
        r_z_org_batch,
        multi_standards_batch,
        cfg,
        h1,
        h2,
        h3,
        allowance_mm=float(cfg.target_a3_allowance),
        forced_err_batch=forced_err_batch,
        predictor=predictor,
        debug=debug,
    )
