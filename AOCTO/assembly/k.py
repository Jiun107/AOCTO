import torch
import math
from rotation_utils import rotation_matrix



def recover_k_left_semantic_flat(
    delta_g: torch.Tensor,   # (M, 3)
    *,
    r_z_org: torch.Tensor,   # (3,3)
    Rz_A1: torch.Tensor,     # (3,3)
    Rz_B1: torch.Tensor,     # (M,3,3)
    R_l3: torch.Tensor,      # (3,3)
):
    """
    Left K joint
      delta_g = r_z_org @ Rz_B1 @ Rz_A1 @ R_l3 @ [-dx, -dy, dz]
    """
    A = torch.matmul(Rz_B1, Rz_A1)             # (M,3,3)
    A = torch.matmul(r_z_org.unsqueeze(0), A)  # (M,3,3)
    A = torch.matmul(A, R_l3.unsqueeze(0))     # (M,3,3)

    err_tmp = torch.einsum("mji,mj->mi", A, delta_g)  # A^T @ delta_g

    dx = -err_tmp[:, 0]
    dy = -err_tmp[:, 1]
    dz =  err_tmp[:, 2]
    return dx, dy, dz, err_tmp


def recover_k_right_semantic_flat(
    delta_g: torch.Tensor,   # (M, 3)
    *,
    r_z_org: torch.Tensor,   # (3,3)
    Rz_A3: torch.Tensor,     # (3,3)
    Rz_B2: torch.Tensor,     # (M,3,3)
    R_r3: torch.Tensor,      # (3,3)
):
    """
    Right K joint
      delta_g = r_z_org @ Rz_B2 @ Rz_A3 @ R_r3 @ [dx, -dy, dz]
    """
    A = torch.matmul(Rz_B2, Rz_A3)             # (M,3,3)
    A = torch.matmul(r_z_org.unsqueeze(0), A)  # (M,3,3)
    A = torch.matmul(A, R_r3.unsqueeze(0))     # (M,3,3)

    err_tmp = torch.einsum("mji,mj->mi", A, delta_g)  # A^T @ delta_g

    dx =  err_tmp[:, 0]
    dy = -err_tmp[:, 1]
    dz =  err_tmp[:, 2]
    return dx, dy, dz, err_tmp


def signed_angle_xy_pairs(v_ref: torch.Tensor, v_tar: torch.Tensor) -> torch.Tensor:
    """
    v_ref and v_tar have shape (..., 3) or (..., 2).
    Return the signed XY angle from v_ref to v_tar in radians.
    """
    a = v_ref[..., :2]
    b = v_tar[..., :2]
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]
    return torch.atan2(cross, dot)
