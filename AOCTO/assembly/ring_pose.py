from __future__ import annotations

from typing import Any, Dict

import torch

from rotation_utils import rotation_matrix


@torch.no_grad()
def update_ring_situation_batch(
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    theta_rad_sum_batch: torch.Tensor,
    *,
    standards: Dict[str, torch.Tensor],
    situation: str = "situation1",
    eps: float = 1e-6,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Returns row-aligned tensors for each input state:
      - theta_rad_batch: current ring delta angle, radians, shape (B,)
      - theta_rad_sum_new_batch: updated cumulative angle, radians, shape (B,)
      - r_z_org_batch: cumulative rotation matrix, shape (B,3,3)
      - multi_standards_batch: rotated standard vectors, each shape (B,3)
      - fallback_mask: rows where the original zero-vector fallback was used
    """
    if block_u_batch.ndim != 3 or tuple(block_u_batch.shape[-2:]) != (16, 3):
        raise ValueError(f"block_u_batch must have shape (B,16,3), got {tuple(block_u_batch.shape)}")
    if block_d_batch.ndim != 3 or tuple(block_d_batch.shape[-2:]) != (16, 3):
        raise ValueError(f"block_d_batch must have shape (B,16,3), got {tuple(block_d_batch.shape)}")
    if int(block_u_batch.shape[0]) != int(block_d_batch.shape[0]):
        raise ValueError("block_u_batch and block_d_batch must have the same batch size")

    device = block_u_batch.device
    dtype = block_u_batch.dtype
    B = int(block_u_batch.shape[0])
    theta_rad_sum_batch = torch.as_tensor(theta_rad_sum_batch, device=device, dtype=dtype).reshape(B)

    if situation == "situation1":
        vec_diff = block_d_batch[:, 2, :2] - block_d_batch[:, 1, :2]
        vec_u2 = block_u_batch[:, 2, :2] - block_u_batch[:, 1, :2]
    elif situation == "situation2":
        raise NotImplementedError("update_ring_situation_batch does not support situation2.")
    elif situation == "situation3":
        raise NotImplementedError("update_ring_situation_batch does not support situation3.")
    else:
        raise ValueError(f"Unknown situation: {situation}")

    nu = torch.linalg.norm(vec_u2, dim=1)
    nd = torch.linalg.norm(vec_diff, dim=1)
    angle_u2 = torch.atan2(vec_u2[:, 1], vec_u2[:, 0])
    angle_diff = torch.atan2(vec_diff[:, 1], vec_diff[:, 0])
    theta_rad = angle_diff - angle_u2

    fallback_mask = (nu < eps) | (nd < eps)
    fallback_rad = torch.tensor(-22.5, device=device, dtype=dtype) * (torch.pi / 180.0)
    theta_rad = torch.where(fallback_mask, fallback_rad, theta_rad)

    theta_rad_sum_new = theta_rad_sum_batch + theta_rad
    r_z_org_batch = rotation_matrix(theta_rad_sum_new).to(device=device, dtype=dtype)
    multi_standards_batch = {
        k: torch.einsum("bij,j->bi", r_z_org_batch, v.to(device=device, dtype=dtype))
        for k, v in standards.items()
    }

    if debug:
        print(
            f"[POSE UPDATE BATCH] situation={situation} B={B} "
            f"fallback={int(fallback_mask.sum().item())}/{B}"
        )

    return {
        "theta_rad_batch": theta_rad.contiguous(),
        "theta_rad_sum_new_batch": theta_rad_sum_new.contiguous(),
        "r_z_org_batch": r_z_org_batch.contiguous(),
        "multi_standards_batch": {k: v.contiguous() for k, v in multi_standards_batch.items()},
        "fallback_mask": fallback_mask.contiguous(),
    }
