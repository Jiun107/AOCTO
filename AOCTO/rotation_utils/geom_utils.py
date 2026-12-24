import torch

# Rotation about Z
def rotation_matrix(theta_z: torch.Tensor) -> torch.Tensor:
    """
    theta_z:
      - scalar tensor -> (3,3)
      - batched angles -> (*batch, 3, 3)
    """
    if not isinstance(theta_z, torch.Tensor):
        theta_z = torch.as_tensor(theta_z)

    c = torch.cos(theta_z)
    s = torch.sin(theta_z)

    if theta_z.ndim == 0:
        z = torch.zeros_like(c)
        o = torch.ones_like(c)
        return torch.stack([
            torch.stack([c, -s, z]),
            torch.stack([s,  c, z]),
            torch.stack([z,  z, o]),
        ], dim=0)

    R = torch.zeros((*theta_z.shape, 3, 3), device=theta_z.device, dtype=theta_z.dtype)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R

# Transform longitudinal joint errors into the global frame.
def transport(local_coordinate: torch.Tensor, degree) -> torch.Tensor:
    """
    local_coordinate:
      - (3,) or (K, 3)
    degree:
      - [0, 0, theta] with a scalar or (K,) tensor in radians
    return:
      - Same shape as local_coordinate
    """
    theta_z = degree[2]
    if not isinstance(theta_z, torch.Tensor):
        theta_z = torch.tensor(theta_z, device=local_coordinate.device, dtype=local_coordinate.dtype)
    else:
        theta_z = theta_z.to(device=local_coordinate.device, dtype=local_coordinate.dtype)

    R = rotation_matrix(theta_z)  # (3, 3) or (K, 3, 3)

    # Single column vector: v' = R @ v
    if local_coordinate.ndim == 1:
        # local_coordinate: (3,)
        return R @ local_coordinate

    # Row vectors: v' = v @ R.T
    # local_coordinate: (K,3)
    if R.ndim == 2:
        # Shared rotation
        return local_coordinate @ R.T
    else:
        # One rotation per vector
        # (K,3) @ (K,3,3)^T -> (K,3)
        return torch.bmm(local_coordinate.unsqueeze(1), R.transpose(1, 2)).squeeze(1)