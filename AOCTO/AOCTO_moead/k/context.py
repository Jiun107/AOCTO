"""Geometry passed from the assembled B1/B2 pair to K optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class FrozenKContext:
    """Geometry and joint positions held fixed while testing K poses for one assembly state."""

    ring_num: int
    block_u: torch.Tensor
    block_d_fixed_before_k: torch.Tensor
    theta_rad: torch.Tensor
    theta_rad_sum_new: torch.Tensor
    r_z_org: torch.Tensor
    multi_standards: Dict[str, torch.Tensor]
    degrees: Dict[str, torch.Tensor]
    standards: Dict[str, torch.Tensor]
    Rz_A1: torch.Tensor
    Rz_B1: torch.Tensor
    Rz_A3: torch.Tensor
    Rz_B2: torch.Tensor
    p_l2_u: torch.Tensor
    p_l2_d: torch.Tensor
    p_r2_u: torch.Tensor
    p_r2_d: torch.Tensor
    b1_ud: torch.Tensor
    b2_ud: torch.Tensor
    global_errors_left: Dict[str, torch.Tensor]
    global_errors_right: Dict[str, torch.Tensor]
    sum_points: Dict[str, torch.Tensor]
    picked_indices: Dict[str, int]
    u10: torch.Tensor
