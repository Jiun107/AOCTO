"""Build B12 optimizer inputs from the current assembly state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from AOCTO_moead.state import StageState, _validate_seed_batch


@dataclass
class B12PrefixContext:
    """One target-ring prefix state stopped after A3 and before B1/B2."""

    ring_num: int

    block_u: torch.Tensor
    block_d_after_a3: torch.Tensor

    theta_rad: torch.Tensor
    theta_rad_sum_new: torch.Tensor
    r_z_org: torch.Tensor
    multi_standards: Dict[str, torch.Tensor]

    degrees: Dict[str, torch.Tensor]
    standards: Dict[str, torch.Tensor]

    Rz_A1: torch.Tensor
    Rz_A3: torch.Tensor

    global_errors_left: Dict[str, torch.Tensor]
    global_errors_right: Dict[str, torch.Tensor]
    sum_points: Dict[str, torch.Tensor]

    forced_err_b1: Optional[torch.Tensor] = None
    forced_err_b2: Optional[torch.Tensor] = None
    traditional_pool_b1: Optional[torch.Tensor] = None
    traditional_pool_b2: Optional[torch.Tensor] = None


@dataclass
class B12PrefixCollectionResult:
    """Collected prefix states for the target B1/B2 condition."""

    prefix_list: List[B12PrefixContext]

    block_u_batch: torch.Tensor
    block_d_after_a3_batch: torch.Tensor
    theta_rad_batch: torch.Tensor
    theta_rad_sum_new_batch: torch.Tensor
    r_z_org_batch: torch.Tensor
    multi_standards_batch: Dict[str, torch.Tensor]

    Rz_A1_batch: torch.Tensor
    Rz_A3_batch: torch.Tensor

    global_errors_left_batch: Dict[str, torch.Tensor]
    global_errors_right_batch: Dict[str, torch.Tensor]
    sum_points_batch: Dict[str, torch.Tensor]

    target_forced_err_a1_batch: torch.Tensor
    target_forced_err_a3_batch: torch.Tensor

    n_target: int
    n_collected: int
    n_chunks: int
    stats: Dict[str, int] = field(default_factory=dict)


def build_b12_prefix_contexts_from_state(
    state: StageState,
    *,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[Dict[str, torch.Tensor]] = None,
) -> List[Any]:
    """Adapt the post-A13 StageState to the B12 optimizer's prefix-context shape."""

    if B12PrefixContext is None:
        raise ImportError("B12PrefixContext is unavailable; ensure B12 modules are present.")
    for key in ("a1", "a3"):
        if key not in state.stage_features:
            raise ValueError(f"B12 stage requires state.stage_features[{key!r}]; run/apply A13 first.")
    if "a3" not in state.stage_blocks:
        raise ValueError("B12 stage requires state.stage_blocks['a3']; run/apply A13 first.")
    if state.theta_rad_batch is None:
        raise ValueError("B12 stage requires theta_rad_batch from the post-A2 base state.")

    a1_features = state.stage_features["a1"]
    a3_features = state.stage_features["a3"]
    seed = _validate_seed_batch(seed_batch, stage="B12", n_active=state.n_active, dim=6)
    contexts = []
    for i in range(state.n_active):
        if seed is None:
            forced_b1 = None
            forced_b2 = None
        elif seed.ndim == 3:
            forced_b1 = seed[i, :, 0:3]
            forced_b2 = seed[i, :, 3:6]
        else:
            forced_b1 = seed[i, 0:3]
            forced_b2 = seed[i, 3:6]
        sum_points = {}
        if isinstance(a1_features.get("sum_points_batch"), dict):
            sum_points.update({k: v[i].detach().clone() for k, v in a1_features["sum_points_batch"].items()})
        if isinstance(a3_features.get("sum_points_batch"), dict):
            sum_points.update({k: v[i].detach().clone() for k, v in a3_features["sum_points_batch"].items()})
        contexts.append(
            B12PrefixContext(
                ring_num=int(state.target_ring),
                block_u=state.block_u_batch[i].detach().clone(),
                block_d_after_a3=state.stage_blocks["a3"][i].detach().clone(),
                theta_rad=state.theta_rad_batch[i].detach().clone(),
                theta_rad_sum_new=state.theta_rad_sum_new_batch[i].detach().clone(),
                r_z_org=state.r_z_org_batch[i].detach().clone(),
                multi_standards={
                    key: val[i].detach().clone()
                    for key, val in state.multi_standards_batch.items()
                },
                degrees=state.degrees,
                standards=state.standards,
                Rz_A1=a1_features["Rz_A1_batch"][i].detach().clone(),
                Rz_A3=a3_features["Rz_A3_batch"][i].detach().clone(),
                global_errors_left={
                    "l1": a1_features["global_errors_left_batch"]["l1"][i].detach().clone()
                },
                global_errors_right={
                    "r1": a3_features["global_errors_right_batch"]["r1"][i].detach().clone()
                },
                sum_points=sum_points,
                forced_err_b1=None if forced_b1 is None else forced_b1.detach().clone(),
                forced_err_b2=None if forced_b2 is None else forced_b2.detach().clone(),
                traditional_pool_b1=None
                if traditional_pool_batch is None or traditional_pool_batch.get("b1") is None
                else traditional_pool_batch["b1"][i].detach().clone(),
                traditional_pool_b2=None
                if traditional_pool_batch is None or traditional_pool_batch.get("b2") is None
                else traditional_pool_batch["b2"][i].detach().clone(),
            )
        )
    return contexts
