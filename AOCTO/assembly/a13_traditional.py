from __future__ import annotations

from typing import Any, Dict

import torch
from rotation_utils import rotation_matrix


@torch.no_grad()
def _target_a1_forced_batch(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Target-ring A1 assembly with rotation errors in radians."""
    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    allowance = float(cfg.target_a1_allowance)
    arr = forced_err_batch.to(device=device, dtype=dtype)
    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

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

    out_block_d = block_d_batch.clone()
    mgerr_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p3_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p4_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p5_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    V_l1_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    Rz_A1_full = torch.full((B, 3, 3), float("nan"), device=device, dtype=dtype)

    if idx_nn.numel() > 0:
        block_u_v = block_u_batch[idx_nn].contiguous()
        block_d_v = block_d_batch[idx_nn].contiguous().clone()
        r_z_org_v = r_z_org_batch[idx_nn].contiguous()
        multi_v = {key: value[idx_nn].contiguous() for key, value in multi_standards_batch.items()}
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
        u4 = block_u_v[:, h1 + 3, :2]
        u5 = block_u_v[:, h2 + 3, :2]
        u6 = block_u_v[:, h3 + 3, :2]

        err = torch.stack([-dx_v, -dy_v, dz_v], dim=1)
        gerr = torch.einsum("ij,bj->bi", R_l1, err)
        mgerr = torch.einsum("bij,bj->bi", r_z_org_v, gerr)

        Rz_A1 = rotation_matrix(dtheta_v).to(device=device, dtype=dtype)

        V_l1 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1"])
        v4 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_4"])
        v5 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_5"])
        v6 = torch.einsum("bij,bj->bi", Rz_A1, multi_v["l1_6"])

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
        out_block_d[idx_nn] = block_d_v
        mgerr_full[idx_nn] = mgerr
        p3_full[idx_nn] = p3
        p4_full[idx_nn] = p4
        p5_full[idx_nn] = p5
        V_l1_full[idx_nn] = V_l1
        Rz_A1_full[idx_nn] = Rz_A1

    mask_success = mask_nn & mask_geom

    if debug:
        print(
            f"[TARGET A1 FORCED] B={B} nn={int(mask_nn.sum().item())}/{B} "
            f"geom={int(mask_geom.sum().item())}/{B} final={int(mask_success.sum().item())}/{B}"
        )

    return {
        "block_d_batch": out_block_d,
        "mask_success": mask_success,
        "mask_nn": mask_nn,
        "mask_geom": mask_geom,
        "mask_geom_evaluated": mask_geom_evaluated,
        "global_errors_left_batch": {"l1": mgerr_full},
        "sum_points_batch": {
            "l1_4": p3_full,
            "l1_5": p4_full,
            "l1_6": p5_full,
        },
        "V_l1_batch": V_l1_full,
        "Rz_A1_batch": Rz_A1_full,
        "prob_nn": prob_nn,
    }


@torch.no_grad()
def _target_a3_forced_batch(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    cfg,
    h1: int,
    h2: int,
    h3: int,
    *,
    forced_err_batch: torch.Tensor,
    predictor=None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Target-ring A3 assembly with rotation errors in radians."""
    device = block_d_batch.device
    dtype = block_d_batch.dtype
    B = int(block_d_batch.shape[0])
    allowance = float(cfg.target_a3_allowance)

    arr = forced_err_batch.to(device=device, dtype=dtype)
    dx = arr[:, 0]
    dy = arr[:, 1]
    dz = torch.zeros_like(dx)
    dtheta = arr[:, 2]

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

    out_block_d = block_d_batch.clone()
    mgerr_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p14_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p15_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    p16_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    V_r1_full = torch.full((B, 3), float("nan"), device=device, dtype=dtype)
    Rz_A3_full = torch.full((B, 3, 3), float("nan"), device=device, dtype=dtype)

    if idx_nn.numel() > 0:
        block_u_v = block_u_batch[idx_nn].contiguous()
        block_d_v = block_d_batch[idx_nn].contiguous().clone()
        r_z_org_v = r_z_org_batch[idx_nn].contiguous()
        multi_v = {key: value[idx_nn].contiguous() for key, value in multi_standards_batch.items()}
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
        u14 = block_u_v[:, (h1 + 13) % 16, :2]
        u15 = block_u_v[:, (h2 + 13) % 16, :2]
        u16 = block_u_v[:, (h3 + 13) % 16, :2]

        err = torch.stack([dx_v, -dy_v, dz_v], dim=1)
        gerr = torch.einsum("ij,bj->bi", R_r1, err)
        mgerr = torch.einsum("bij,bj->bi", r_z_org_v, gerr)

        Rz_A3 = rotation_matrix(-dtheta_v).to(device=device, dtype=dtype)

        V_r1 = torch.einsum("bij,bj->bi", Rz_A3, multi_v["r1"])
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
        out_block_d[idx_nn] = block_d_v
        mgerr_full[idx_nn] = mgerr
        p14_full[idx_nn] = p14
        p15_full[idx_nn] = p15
        p16_full[idx_nn] = p16
        V_r1_full[idx_nn] = V_r1
        Rz_A3_full[idx_nn] = Rz_A3

    mask_success = mask_nn & mask_geom

    if debug:
        print(
            f"[TARGET A3 FORCED] B={B} nn={int(mask_nn.sum().item())}/{B} "
            f"geom={int(mask_geom.sum().item())}/{B} final={int(mask_success.sum().item())}/{B}"
        )

    return {
        "block_d_batch": out_block_d,
        "mask_success": mask_success,
        "mask_nn": mask_nn,
        "mask_geom": mask_geom,
        "mask_geom_evaluated": mask_geom_evaluated,
        "global_errors_right_batch": {"r1": mgerr_full},
        "sum_points_batch": {
            "r1_14": p14_full,
            "r1_15": p15_full,
            "r1_16": p16_full,
        },
        "V_r1_batch": V_r1_full,
        "Rz_A3_batch": Rz_A3_full,
        "prob_nn": prob_nn,
    }
