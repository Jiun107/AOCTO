"""Build A2 optimizer inputs from the current assembly state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from AOCTO_moead.state import StageState, _validate_seed_batch


@dataclass
class A2PrefixContext:
    """Geometry and seed data available before positioning A2."""

    ring_num: int

    block_u: torch.Tensor
    block_d_after_a2: torch.Tensor
    block_d_after_a1: torch.Tensor
    block_d_after_a3: torch.Tensor

    theta_rad_sum_new: torch.Tensor
    r_z_org: torch.Tensor
    multi_standards: Dict[str, torch.Tensor]

    degrees: Dict[str, torch.Tensor]
    standards: Dict[str, torch.Tensor]

    forced_err_a2: torch.Tensor
    forced_err_a1: torch.Tensor
    forced_err_a3: torch.Tensor
    forced_err_b1: torch.Tensor

    block_d_after_b1: Optional[torch.Tensor] = None
    traditional_pool_a2: Optional[torch.Tensor] = None


@dataclass
class A2PrefixCollectionResult:
    """Collected prefix states for the A2 condition."""

    prefix_list: List[A2PrefixContext]

    block_u_batch: torch.Tensor
    block_d_after_a2_batch: torch.Tensor
    block_d_after_a1_batch: torch.Tensor
    block_d_after_a3_batch: torch.Tensor
    block_d_after_b1_batch: torch.Tensor
    theta_rad_sum_new_batch: torch.Tensor
    r_z_org_batch: torch.Tensor
    multi_standards_batch: Dict[str, torch.Tensor]

    forced_err_a2_batch: torch.Tensor
    forced_err_a1_batch: torch.Tensor
    forced_err_a3_batch: torch.Tensor
    forced_err_b1_batch: torch.Tensor

    n_target: int
    n_collected: int
    n_chunks: int
    stats: Dict[str, int] = field(default_factory=dict)


def build_a2_prefix_contexts_from_state(
    state: StageState,
    *,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[torch.Tensor] = None,
    h1: int = 2,
    h2: int = 3,
) -> List[Any]:
    """Adapt the common StageState to the A2 optimizer's prefix-context shape."""

    if A2PrefixContext is None:
        raise ImportError("A2PrefixContext is unavailable; check AOCTO_moead.a2.prefix.")

    n = state.n_active
    zero3 = torch.zeros((3,), device=state.device, dtype=state.dtype)
    seed = _validate_seed_batch(seed_batch, stage="A2", n_active=n, dim=3)

    contexts = []
    for i in range(n):
        forced_a2 = zero3 if seed is None else seed[i]
        contexts.append(
            A2PrefixContext(
                ring_num=int(state.target_ring) - 1,
                block_u=state.block_u_batch[i].detach().clone(),
                block_d_after_a2=state.block_d_batch[i].detach().clone(),
                block_d_after_a1=state.block_d_batch[i].detach().clone(),
                block_d_after_a3=state.block_d_batch[i].detach().clone(),
                theta_rad_sum_new=state.theta_rad_sum_new_batch[i].detach().clone(),
                r_z_org=torch.eye(3, device=state.device, dtype=state.dtype),
                multi_standards={},
                degrees=state.degrees,
                standards=state.standards,
                forced_err_a2=forced_a2.detach().clone(),
                forced_err_a1=zero3.detach().clone(),
                forced_err_a3=zero3.detach().clone(),
                forced_err_b1=zero3.detach().clone(),
                traditional_pool_a2=None if traditional_pool_batch is None else traditional_pool_batch[i].detach().clone(),
            )
        )
    return contexts
