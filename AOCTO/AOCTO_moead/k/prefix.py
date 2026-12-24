from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
from AOCTO_moead.k.context import FrozenKContext
from AOCTO_moead.state import StageState, _nan_forced_err


@dataclass
class KPrefixCollectionResult:
    """Fixed geometry and batched inputs for the K stage after B1 and B2 are assembled."""

    frozen_list: List[FrozenKContext]

    # Rows follow the same order as frozen_list.
    block_u_batch: torch.Tensor
    block_d_fixed_before_k_batch: torch.Tensor
    theta_rad_batch: torch.Tensor
    theta_rad_sum_new_batch: torch.Tensor
    r_z_org_batch: torch.Tensor
    multi_standards_batch: Dict[str, torch.Tensor]

    Rz_A1_batch: torch.Tensor
    Rz_B1_batch: torch.Tensor
    Rz_A3_batch: torch.Tensor
    Rz_B2_batch: torch.Tensor

    p_l2_u_batch: torch.Tensor
    p_l2_d_batch: torch.Tensor
    p_r2_u_batch: torch.Tensor
    p_r2_d_batch: torch.Tensor

    b1_ud_batch: torch.Tensor
    b2_ud_batch: torch.Tensor
    u10_batch: torch.Tensor

    target_forced_err_a1_batch: torch.Tensor
    target_forced_err_a3_batch: torch.Tensor
    target_forced_err_b1_batch: torch.Tensor
    target_forced_err_b2_batch: torch.Tensor

    n_target: int
    n_collected: int
    n_chunks: int
    stats: Dict[str, int] = field(default_factory=dict)


def build_k_prefix_pool_from_state(state: StageState, *, h1: int = 2) -> Any:
    """Adapt the post-B12 StageState to KPrefixCollectionResult."""

    if KPrefixCollectionResult is None or FrozenKContext is None:
        raise ImportError("K prefix dataclasses are unavailable; ensure K modules are present.")
    for key in ("a1", "a3", "b1", "b2"):
        if key not in state.stage_features:
            raise ValueError(
                f"K stage requires state.stage_features[{key!r}]; run/apply previous stages first."
            )
    if "b2" not in state.stage_blocks:
        raise ValueError("K stage requires state.stage_blocks['b2']; run/apply B12 first.")
    if state.theta_rad_batch is None:
        raise ValueError("K stage requires theta_rad_batch from the post-A2 base state.")

    a1 = state.stage_features["a1"]
    a3 = state.stage_features["a3"]
    b1 = state.stage_features["b1"]
    b2 = state.stage_features["b2"]
    n = state.n_active
    device = state.device
    dtype = state.dtype

    u10_idx = (int(h1) + 9) % 16
    u10 = state.block_u_batch[:, u10_idx, :2].to(device=device, dtype=dtype).contiguous()
    frozen_list = []
    for i in range(n):
        global_errors_left = {
            "l1": a1["global_errors_left_batch"]["l1"][i].detach().clone(),
            "l2": b1["global_err_l2_batch"][i].detach().clone(),
        }
        global_errors_right = {
            "r1": a3["global_errors_right_batch"]["r1"][i].detach().clone(),
            "r2": b2["global_err_r2_batch"][i].detach().clone(),
        }
        sum_points = {}
        for src in (a1, a3):
            if isinstance(src.get("sum_points_batch"), dict):
                sum_points.update(
                    {k: v[i].detach().clone() for k, v in src["sum_points_batch"].items()}
                )
        sum_points.update(
            {
                "l2_7": b1["p7_batch"][i].detach().clone(),
                "l2_8": b1["p8_batch"][i].detach().clone(),
                "l2_9": b1["p9_batch"][i].detach().clone(),
                "p_l2_u": b1["p_l2_u_batch"][i].detach().clone(),
                "p_l2_d": b1["p_l2_d_batch"][i].detach().clone(),
                "r2_11": b2["p11_batch"][i].detach().clone(),
                "r2_12": b2["p12_batch"][i].detach().clone(),
                "r2_13": b2["p13_batch"][i].detach().clone(),
                "p_r2_u": b2["p_r2_u_batch"][i].detach().clone(),
                "p_r2_d": b2["p_r2_d_batch"][i].detach().clone(),
            }
        )
        frozen_list.append(
            FrozenKContext(
                ring_num=int(state.target_ring),
                block_u=state.block_u_batch[i].detach().clone(),
                block_d_fixed_before_k=state.stage_blocks["b2"][i].detach().clone(),
                theta_rad=state.theta_rad_batch[i].detach().clone(),
                theta_rad_sum_new=state.theta_rad_sum_new_batch[i].detach().clone(),
                r_z_org=state.r_z_org_batch[i].detach().clone(),
                multi_standards={
                    k: v[i].detach().clone() for k, v in state.multi_standards_batch.items()
                },
                degrees=state.degrees,
                standards=state.standards,
                Rz_A1=a1["Rz_A1_batch"][i].detach().clone(),
                Rz_B1=b1["Rz_B1_batch"][i].detach().clone(),
                Rz_A3=a3["Rz_A3_batch"][i].detach().clone(),
                Rz_B2=b2["Rz_B2_batch"][i].detach().clone(),
                p_l2_u=b1["p_l2_u_batch"][i].detach().clone(),
                p_l2_d=b1["p_l2_d_batch"][i].detach().clone(),
                p_r2_u=b2["p_r2_u_batch"][i].detach().clone(),
                p_r2_d=b2["p_r2_d_batch"][i].detach().clone(),
                b1_ud=b1["b1_ud_batch"][i].detach().clone(),
                b2_ud=b2["b2_ud_batch"][i].detach().clone(),
                global_errors_left=global_errors_left,
                global_errors_right=global_errors_right,
                sum_points=sum_points,
                picked_indices={"b1_idx": -1, "b2_idx": -1},
                u10=u10[i].detach().clone(),
            )
        )

    empty3 = _nan_forced_err(n, device=device, dtype=dtype)

    return KPrefixCollectionResult(
        frozen_list=frozen_list,
        block_u_batch=state.block_u_batch.contiguous(),
        block_d_fixed_before_k_batch=state.stage_blocks["b2"].contiguous(),
        theta_rad_batch=state.theta_rad_batch.contiguous(),
        theta_rad_sum_new_batch=state.theta_rad_sum_new_batch.contiguous(),
        r_z_org_batch=state.r_z_org_batch.contiguous(),
        multi_standards_batch=state.multi_standards_batch,
        Rz_A1_batch=a1["Rz_A1_batch"].contiguous(),
        Rz_B1_batch=b1["Rz_B1_batch"].contiguous(),
        Rz_A3_batch=a3["Rz_A3_batch"].contiguous(),
        Rz_B2_batch=b2["Rz_B2_batch"].contiguous(),
        p_l2_u_batch=b1["p_l2_u_batch"].contiguous(),
        p_l2_d_batch=b1["p_l2_d_batch"].contiguous(),
        p_r2_u_batch=b2["p_r2_u_batch"].contiguous(),
        p_r2_d_batch=b2["p_r2_d_batch"].contiguous(),
        b1_ud_batch=b1["b1_ud_batch"].contiguous(),
        b2_ud_batch=b2["b2_ud_batch"].contiguous(),
        u10_batch=u10,
        target_forced_err_a1_batch=state.stage_forced_err.get("a1", empty3.clone()).contiguous(),
        target_forced_err_a3_batch=state.stage_forced_err.get("a3", empty3.clone()).contiguous(),
        target_forced_err_b1_batch=state.stage_forced_err.get("b1", empty3.clone()).contiguous(),
        target_forced_err_b2_batch=state.stage_forced_err.get("b2", empty3.clone()).contiguous(),
        n_target=n,
        n_collected=n,
        n_chunks=1,
        stats={"built_from_stage_state": n},
    )
