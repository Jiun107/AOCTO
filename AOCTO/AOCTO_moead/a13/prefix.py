"""Build A13 optimizer inputs from the current assembly state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from AOCTO_moead.state import StageState, _validate_seed_batch


@dataclass
class A13PrefixContext:
    """One target-ring prefix state stopped after A2 and before A1/A3."""

    ring_num: int

    block_u: torch.Tensor
    block_d_after_a2: torch.Tensor

    theta_rad: torch.Tensor
    theta_rad_sum_new: torch.Tensor
    r_z_org: torch.Tensor
    multi_standards: Dict[str, torch.Tensor]

    degrees: Dict[str, torch.Tensor]
    standards: Dict[str, torch.Tensor]

    forced_err_a1: Optional[torch.Tensor] = None
    forced_err_a3: Optional[torch.Tensor] = None
    traditional_pool_a1: Optional[torch.Tensor] = None
    traditional_pool_a3: Optional[torch.Tensor] = None


@dataclass
class A13PrefixCollectionResult:
    """Collected prefix states for the target A1/A3 condition."""

    prefix_list: List[A13PrefixContext]

    block_u_batch: torch.Tensor
    block_d_after_a2_batch: torch.Tensor
    theta_rad_batch: torch.Tensor
    theta_rad_sum_new_batch: torch.Tensor
    r_z_org_batch: torch.Tensor
    multi_standards_batch: Dict[str, torch.Tensor]

    n_target: int
    n_collected: int
    n_chunks: int
    stats: Dict[str, int] = field(default_factory=dict)


def build_a13_prefix_contexts_from_state(
    state: StageState,
    *,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Any]:
    """Adapt the post-A2 StageState to the A13 optimizer's prefix-context shape."""

    if A13PrefixContext is None:
        raise ImportError("A13PrefixContext is unavailable; check AOCTO_moead.a13.prefix.")
    if "a2" not in state.stage_blocks:
        raise ValueError("A13 stage requires state.stage_blocks['a2']; run/apply A2 first.")
    if state.theta_rad_batch is None:
        raise ValueError("A13 stage requires theta_rad_batch from the post-A2 base state.")

    seed = _validate_seed_batch(seed_batch, stage="A13", n_active=state.n_active, dim=6)
    contexts = []
    for i in range(state.n_active):
        if seed is None:
            forced_a1 = None
            forced_a3 = None
        elif seed.ndim == 3:
            forced_a1 = seed[i, :, 0:3]
            forced_a3 = seed[i, :, 3:6]
        else:
            forced_a1 = seed[i, 0:3]
            forced_a3 = seed[i, 3:6]
        contexts.append(
            A13PrefixContext(
                ring_num=int(state.target_ring),
                block_u=state.block_u_batch[i].detach().clone(),
                block_d_after_a2=state.stage_blocks["a2"][i].detach().clone(),
                theta_rad=state.theta_rad_batch[i].detach().clone(),
                theta_rad_sum_new=state.theta_rad_sum_new_batch[i].detach().clone(),
                r_z_org=state.r_z_org_batch[i].detach().clone(),
                multi_standards={
                    key: val[i].detach().clone()
                    for key, val in state.multi_standards_batch.items()
                },
                degrees=state.degrees,
                standards=state.standards,
                forced_err_a1=None if forced_a1 is None else forced_a1.detach().clone(),
                forced_err_a3=None if forced_a3 is None else forced_a3.detach().clone(),
                traditional_pool_a1=None
                if traditional_pool_batch is None or traditional_pool_batch.get("a1") is None
                else traditional_pool_batch["a1"][i].detach().clone(),
                traditional_pool_a3=None
                if traditional_pool_batch is None or traditional_pool_batch.get("a3") is None
                else traditional_pool_batch["a3"][i].detach().clone(),
            )
        )
    return contexts
