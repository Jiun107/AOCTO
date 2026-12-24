from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict

import torch


@dataclass
class PassivePrefixCollection:
    passive_segment: str

    prefix_id_batch: torch.Tensor
    mode_prefix_id_batch: torch.Tensor
    passive_segment_code_batch: torch.Tensor

    block_u_next_batch: torch.Tensor
    block_d_final_batch: torch.Tensor

    theta_rad_batch: torch.Tensor
    theta_rad_sum_batch: torch.Tensor

    previous_ring_offset_factor_batch: torch.Tensor
    a2_final_select_weights_batch: torch.Tensor
    a13_b12_k_final_select_weights_batch: torch.Tensor

    error_batches: Dict[str, torch.Tensor]

    n_target: int
    n_collected: int
    n_chunks: int

    trace: Dict[str, Any]
    stats: Dict[str, Any]


def strip_error_batches(collection: PassivePrefixCollection) -> PassivePrefixCollection:
    if not isinstance(collection, PassivePrefixCollection):
        raise TypeError("prefix file must contain PassivePrefixCollection")
    return replace(collection, error_batches={})
