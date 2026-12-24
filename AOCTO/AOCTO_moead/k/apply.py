from __future__ import annotations

import torch
from AOCTO_moead.state import KAdapterResult, StageState
from AOCTO_moead.k.scoring import evaluate_k_batch_from_frozen
from typing import Any, Dict, List, Optional, Sequence


def _representative_to_k_decision(rep: Dict[str, Any], *, device, dtype) -> torch.Tensor:
    return torch.tensor(
        [
            float(rep["dx_k"]),
            float(rep["dy_k"]),
            float(rep["dtheta_k"]),
        ],
        device=device,
        dtype=dtype,
    )


def apply_k_representatives_to_state(
    state: StageState,
    representatives: Sequence[Optional[Dict[str, Any]]],
    *,
    cfg,
    k_prefix_pool,
    predictor_inclined,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> KAdapterResult:
    """Evaluate selected K representatives, write K to block_d index 9, and finish the ring."""

    if evaluate_k_batch_from_frozen is None:
        raise ImportError("evaluate_k_batch_from_frozen is unavailable.")
    if len(representatives) != state.n_active:
        raise ValueError(f"expected {state.n_active} representatives, got {len(representatives)}")

    success = torch.tensor([rep is not None for rep in representatives], device=state.device, dtype=torch.bool)
    keep = torch.nonzero(success, as_tuple=False).flatten()
    if keep.numel() == 0:
        return KAdapterResult(
            success_mask=success,
            keep_rows=keep,
            state_after_k=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            k_prefix_pool=k_prefix_pool,
            stats={"k_completed": 0, "k_failed": state.n_active},
        )

    kept_state = state.filter(keep)
    decisions = torch.stack(
        [
            _representative_to_k_decision(
                representatives[int(i.detach().cpu().item())],
                device=state.device,
                dtype=state.dtype,
            )
            for i in keep
        ],
        dim=0,
    ).contiguous()

    block_d_after_k = kept_state.stage_blocks["b2"].clone()
    k_features: Dict[str, List[torch.Tensor]] = {
        "target_k_obj1_batch": [],
        "target_k_obj2_batch": [],
        "target_k_obj3_batch": [],
        "next_b1_count_batch": [],
        "klh_batch": [],
        "klu_batch": [],
        "kld_batch": [],
        "kru_batch": [],
        "krd_batch": [],
    }
    valid_local = []
    for local_i, global_i_tensor in enumerate(keep):
        global_i = int(global_i_tensor.detach().cpu().item())
        frozen = k_prefix_pool.frozen_list[global_i]
        x = decisions[local_i].view(1, 3)
        out = evaluate_k_batch_from_frozen(
            frozen,
            cfg,
            dx_k_batch=x[:, 0],
            dy_k_batch=x[:, 1],
            dtheta_k_batch=x[:, 2],
            predictor=predictor_inclined,
            next_h1=h1,
            next_h2=h2,
            next_h3=h3,
            debug=debug,
        )
        feasible = out["feasible"].to(device=state.device, dtype=torch.bool)
        if not bool(feasible[0].item()):
            continue
        valid_local.append(local_i)
        block_d_after_k[local_i, 9, :] = out["klh"][0].to(device=state.device, dtype=state.dtype)
        F = out["F"][0].to(device=state.device, dtype=state.dtype)
        k_features["target_k_obj1_batch"].append(F[0].view(()))
        k_features["target_k_obj2_batch"].append(F[1].view(()))
        k_features["target_k_obj3_batch"].append(F[2].view(()))
        k_features["next_b1_count_batch"].append(out["next_b1_count"][0].to(device=state.device).view(()))
        for key in ("klh", "klu", "kld", "kru", "krd"):
            k_features[f"{key}_batch"].append(out[key][0].to(device=state.device, dtype=state.dtype))

    if not valid_local:
        empty_keep = torch.empty((0,), device=state.device, dtype=torch.long)
        return KAdapterResult(
            success_mask=torch.zeros_like(success),
            keep_rows=empty_keep,
            state_after_k=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            k_prefix_pool=k_prefix_pool,
            stats={"k_completed": 0, "k_failed": state.n_active},
        )

    valid_idx = torch.tensor(valid_local, device=state.device, dtype=torch.long)
    final_keep = keep[valid_idx]
    kept_state = kept_state.filter(valid_idx)
    decisions = decisions[valid_idx].contiguous()
    block_d_after_k = block_d_after_k[valid_idx].contiguous()
    kept_reps = [representatives[int(i)] for i in final_keep.detach().cpu().tolist()]
    stacked_features: Dict[str, torch.Tensor] = {}
    for key, vals in k_features.items():
        if vals:
            stacked_features[key] = torch.stack(vals, dim=0).contiguous()

    G = []
    raw: Dict[str, List[Any]] = {}
    for rep in kept_reps:
        vals = [
            float(rep.get("obj1_raw", float("nan"))),
            float(rep.get("obj2_raw", float("nan"))),
            float(rep.get("obj3_raw", float("nan"))),
        ]
        G.append(torch.tensor(vals, device=state.device, dtype=state.dtype))
        for key, val in rep.items():
            raw.setdefault(key, []).append(val)

    next_state = StageState(
        source_prefix_indices=kept_state.source_prefix_indices,
        block_u_batch=kept_state.block_u_batch,
        block_d_batch=block_d_after_k,
        theta_rad_sum_new_batch=kept_state.theta_rad_sum_new_batch,
        degrees=kept_state.degrees,
        standards=kept_state.standards,
        target_ring=kept_state.target_ring,
        r_z_org_batch=kept_state.r_z_org_batch,
        multi_standards_batch=kept_state.multi_standards_batch,
        previous_ring_offset_factor_batch=kept_state.previous_ring_offset_factor_batch,
        a2_final_select_weights_batch=kept_state.a2_final_select_weights_batch,
        a13_b12_k_final_select_weights_batch=kept_state.a13_b12_k_final_select_weights_batch,
        theta_rad_batch=kept_state.theta_rad_batch,
        previous_block_d_final_batch=kept_state.previous_block_d_final_batch,
        stage_blocks={**kept_state.stage_blocks, "k": block_d_after_k},
        stage_forced_err={**kept_state.stage_forced_err, "k": decisions},
        stage_features={**kept_state.stage_features, "k": stacked_features},
        stage_representatives={**kept_state.stage_representatives, "k": kept_reps},
        stage_objectives={**kept_state.stage_objectives, "k": torch.stack(G, dim=0).contiguous()},
        stage_raw={**kept_state.stage_raw, "k": raw},
    )
    full_success = torch.zeros_like(success)
    full_success[final_keep] = True
    return KAdapterResult(
        success_mask=full_success,
        keep_rows=final_keep,
        state_after_k=next_state,
        representatives=list(representatives),
        optimizer_output={},
        traditional_seed_batch=None,
        k_prefix_pool=k_prefix_pool,
        stats={"k_completed": int(final_keep.numel()), "k_failed": int(state.n_active - int(final_keep.numel()))},
    )
