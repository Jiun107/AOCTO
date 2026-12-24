"""Update the ring pose after A2 assembly."""

from __future__ import annotations

from typing import Any, Dict

import torch

from rotation_utils import rotation_matrix


@torch.no_grad()
def update_a2_pose_after_assembly_batch(
    block_u_batch: torch.Tensor,
    block_d_after_a2_batch: torch.Tensor,
    theta_rad_sum_before_batch: torch.Tensor,
    standards: Dict[str, torch.Tensor],
    *,
    situation: str = "situation1",
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Update current-ring pose after A2 has been assembled.

    For `situation1`, the relative ring angle is measured by comparing:

        previous-ring reference edge: block_u[2] - block_u[1]
        current A2 reference edge:   block_d[2] - block_d[1]

    The returned `r_z_org_batch` and `multi_standards_batch` must be used for
    downstream A1/A3 evaluation after the target A2 pose is fixed.
    """
    if situation != "situation1":
        raise NotImplementedError("update_a2_pose_after_assembly_batch currently supports only situation1")
    if block_u_batch.ndim != 3 or block_u_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_u_batch must have shape (B,16,3), got {tuple(block_u_batch.shape)}")
    if block_d_after_a2_batch.ndim != 3 or block_d_after_a2_batch.shape[-2:] != (16, 3):
        raise ValueError(
            "block_d_after_a2_batch must have shape (B,16,3), "
            f"got {tuple(block_d_after_a2_batch.shape)}"
        )
    if int(block_u_batch.shape[0]) != int(block_d_after_a2_batch.shape[0]):
        raise ValueError("block_u_batch and block_d_after_a2_batch batch sizes must match")

    device = block_u_batch.device
    dtype = block_u_batch.dtype
    B = int(block_u_batch.shape[0])

    theta_before = torch.as_tensor(theta_rad_sum_before_batch, device=device, dtype=dtype)
    if theta_before.ndim == 0:
        theta_before = theta_before.view(1).expand(B).clone()
    elif theta_before.ndim == 1 and int(theta_before.shape[0]) == B:
        theta_before = theta_before.clone()
    else:
        raise ValueError(
            "theta_rad_sum_before_batch must be scalar or shape (B,), "
            f"got {tuple(theta_before.shape)}"
        )

    vec_u = block_u_batch[:, 2, :2] - block_u_batch[:, 1, :2]
    vec_d = block_d_after_a2_batch[:, 2, :2] - block_d_after_a2_batch[:, 1, :2]

    nu = torch.linalg.norm(vec_u, dim=1)
    nd = torch.linalg.norm(vec_d, dim=1)

    angle_u = torch.atan2(vec_u[:, 1], vec_u[:, 0])
    angle_d = torch.atan2(vec_d[:, 1], vec_d[:, 0])
    theta_delta = angle_d - angle_u

    fallback_rad = torch.tensor(-22.5, device=device, dtype=dtype) * (torch.pi / 180.0)
    theta_delta = torch.where((nu < eps) | (nd < eps), fallback_rad, theta_delta)

    theta_sum = theta_before + theta_delta
    r_z_org = rotation_matrix(theta_sum).to(device=device, dtype=dtype)

    multi = {
        k: torch.einsum("bij,j->bi", r_z_org, v.to(device=device, dtype=dtype))
        for k, v in standards.items()
    }

    return {
        "theta_rad_batch": theta_delta,
        "theta_rad_sum_batch": theta_sum,
        "r_z_org_batch": r_z_org,
        "multi_standards_batch": multi,
    }
