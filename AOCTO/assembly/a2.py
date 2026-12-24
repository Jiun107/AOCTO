from __future__ import annotations

from typing import Dict, Iterable

import torch


def _require_cfg_attrs(cfg, names: Iterable[str]) -> None:
    missing = [name for name in names if not hasattr(cfg, name)]
    if missing:
        raise AttributeError(f"Missing configuration fields: {', '.join(missing)}")


@torch.no_grad()
def target_a2_forced_batch_rad(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    cfg,
    forced_err_batch: torch.Tensor,
    *,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> Dict[str, torch.Tensor]:
    _require_cfg_attrs(cfg, ["target_a2_allowance"])
    device = block_u_batch.device
    dtype = block_u_batch.dtype
    B = int(block_u_batch.shape[0])
    if block_u_batch.shape != block_d_batch.shape or tuple(block_u_batch.shape[-2:]) != (16, 3):
        raise ValueError("block_u_batch/block_d_batch must both have shape (B,16,3)")
    err = forced_err_batch.to(device=device, dtype=dtype)
    if err.shape != (B, 3):
        raise ValueError(f"forced_err_batch must have shape {(B, 3)}, got {tuple(err.shape)}")

    a_s = float(cfg.a2_edge_short)
    a_l = float(cfg.a2_edge_long)
    allowance = float(cfg.target_a2_allowance)

    c1 = block_u_batch[:, h1, :2]
    c2 = block_u_batch[:, h2, :2]
    c3 = block_u_batch[:, h3, :2]
    z_ring = block_u_batch[:, h2, 2]

    vx = c1 - c2
    nx = torch.linalg.norm(vx, dim=1).clamp_min(1e-12)
    ex = vx / nx[:, None]
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)

    cos_g = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_g = float(max(-1.0, min(1.0, cos_g)))
    gamma_abs = torch.acos(torch.tensor(cos_g, device=device, dtype=dtype))
    v3 = c3 - c2
    cross_val = ex[:, 0] * v3[:, 1] - ex[:, 1] * v3[:, 0]
    gamma = torch.where(cross_val >= 0.0, gamma_abs, -gamma_abs)

    dx = err[:, 0]
    dy = err[:, 1]
    dtheta = err[:, 2]
    t = dx[:, None] * ex + dy[:, None] * ey
    o2 = c2 + t
    dir_21 = torch.cos(dtheta)[:, None] * ex + torch.sin(dtheta)[:, None] * ey
    dir_23 = torch.cos(dtheta + gamma)[:, None] * ex + torch.sin(dtheta + gamma)[:, None] * ey
    o1 = o2 + a_s * dir_21
    o3 = o2 + a_s * dir_23

    d1 = torch.linalg.norm(o1 - c1, dim=1)
    d2 = torch.linalg.norm(o2 - c2, dim=1)
    d3 = torch.linalg.norm(o3 - c3, dim=1)
    offset_sum = d1 + d2 + d3
    mask_success = (d1 <= allowance) & (d2 <= allowance) & (d3 <= allowance)

    out_block_d = block_d_batch.clone()
    out_block_d[:, 0, 0:2] = o1
    out_block_d[:, 1, 0:2] = o2
    out_block_d[:, 2, 0:2] = o3
    out_block_d[:, 0, 2] = z_ring
    out_block_d[:, 1, 2] = z_ring
    out_block_d[:, 2, 2] = z_ring

    if debug:
        print(f"[TARGET A2 GRID] B={B} success={int(mask_success.sum().item())}/{B}")
    return {
        "block_d_batch": out_block_d.contiguous(),
        "mask_success": mask_success.contiguous(),
        "d1_batch": d1.contiguous(),
        "d2_batch": d2.contiguous(),
        "d3_batch": d3.contiguous(),
        "offset_sum_batch": offset_sum.contiguous(),
    }
