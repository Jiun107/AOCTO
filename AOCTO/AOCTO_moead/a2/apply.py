from __future__ import annotations

import torch
from AOCTO_moead.state import A2AdapterResult, StageState, _empty_stage_tensor
from traditional.common import _build_target_base_after_a2
from assembly.a2 import target_a2_forced_batch_rad
from typing import Any, Dict, List, Optional, Sequence


def _representative_to_a2_decision(rep: Dict[str, Any], *, device, dtype) -> torch.Tensor:
    if "x" in rep and isinstance(rep["x"], torch.Tensor):
        x = rep["x"].to(device=device, dtype=dtype)
        if x.shape == (3,):
            return x.contiguous()
    return torch.tensor(
        [
            float(rep["dx_a2"]),
            float(rep["dy_a2"]),
            float(rep["dtheta_a2"]),
        ],
        device=device,
        dtype=dtype,
    )


def apply_a2_representatives_to_state(
    state: StageState,
    representatives: Sequence[Optional[Dict[str, Any]]],
    *,
    cfg,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    situation: str = "situation1",
    debug: bool = False,
) -> A2AdapterResult:
    """Write selected A2 representatives into geometry and build the next base state."""

    if len(representatives) != state.n_active:
        raise ValueError(f"expected {state.n_active} representatives, got {len(representatives)}")

    success = torch.tensor([rep is not None for rep in representatives], device=state.device, dtype=torch.bool)
    keep = torch.nonzero(success, as_tuple=False).flatten()
    if keep.numel() == 0:
        return A2AdapterResult(
            success_mask=success,
            keep_rows=keep,
            state_after_a2=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"a2_completed": 0, "a2_failed": state.n_active},
        )

    decisions = torch.stack(
        [
            _representative_to_a2_decision(
                representatives[int(i.detach().cpu().item())],
                device=state.device,
                dtype=state.dtype,
            )
            for i in keep
        ],
        dim=0,
    ).contiguous()
    kept_state = state.filter(keep)
    a2_out = target_a2_forced_batch_rad(
        kept_state.block_u_batch,
        torch.zeros_like(kept_state.block_u_batch),
        cfg,
        decisions,
        h1=h1,
        h2=h2,
        h3=h3,
        debug=debug,
    )
    geom_success = a2_out["mask_success"]
    geom_keep = torch.nonzero(geom_success, as_tuple=False).flatten()
    final_keep = keep[geom_keep]
    if geom_keep.numel() == 0:
        return A2AdapterResult(
            success_mask=torch.zeros_like(success),
            keep_rows=final_keep,
            state_after_a2=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"a2_completed": 0, "a2_failed": state.n_active},
        )

    kept_state = kept_state.filter(geom_keep)
    decisions = decisions[geom_keep].contiguous()
    block_d_after_a2 = a2_out["block_d_batch"][geom_keep].contiguous()
    base_after_a2 = _build_target_base_after_a2(
        block_u_batch=kept_state.block_u_batch,
        block_d_batch=block_d_after_a2,
        theta_sum_batch=kept_state.theta_rad_sum_new_batch,
        degrees=kept_state.degrees,
        standards=kept_state.standards,
        target_ring=kept_state.target_ring,
        situation=situation,
        debug=debug,
    )
    G = []
    raw: Dict[str, List[Any]] = {}
    kept_reps = [representatives[int(i)] for i in final_keep.detach().cpu().tolist()]
    for rep in kept_reps:
        if isinstance(rep.get("G"), torch.Tensor):
            G.append(rep["G"].to(device=state.device, dtype=state.dtype))
        for key, val in rep.items():
            if key in {"x", "G"}:
                continue
            raw.setdefault(key, []).append(val)

    next_state = StageState(
        source_prefix_indices=kept_state.source_prefix_indices,
        block_u_batch=base_after_a2["block_u_batch"],
        block_d_batch=base_after_a2["block_d_batch"],
        theta_rad_sum_new_batch=base_after_a2["theta_rad_sum_new_batch"],
        degrees=kept_state.degrees,
        standards=kept_state.standards,
        target_ring=kept_state.target_ring,
        r_z_org_batch=base_after_a2["r_z_org_batch"],
        multi_standards_batch=base_after_a2["multi_standards_batch"],
        previous_ring_offset_factor_batch=kept_state.previous_ring_offset_factor_batch,
        a2_final_select_weights_batch=kept_state.a2_final_select_weights_batch,
        a13_b12_k_final_select_weights_batch=kept_state.a13_b12_k_final_select_weights_batch,
        theta_rad_batch=base_after_a2["theta_rad_batch"],
        previous_block_d_final_batch=kept_state.previous_block_d_final_batch,
        stage_blocks={**kept_state.stage_blocks, "a2": block_d_after_a2},
        stage_forced_err={**kept_state.stage_forced_err, "a2": decisions},
        stage_features={**kept_state.stage_features, "a2": a2_out},
        stage_representatives={**kept_state.stage_representatives, "a2": kept_reps},
        stage_objectives={
            **kept_state.stage_objectives,
            "a2": torch.stack(G, dim=0).contiguous() if G else _empty_stage_tensor(0, 3, device=state.device, dtype=state.dtype),
        },
        stage_raw={**kept_state.stage_raw, "a2": raw},
    )
    full_success = torch.zeros_like(success)
    full_success[final_keep] = True
    return A2AdapterResult(
        success_mask=full_success,
        keep_rows=final_keep,
        state_after_a2=next_state,
        representatives=list(representatives),
        optimizer_output={},
        traditional_seed_batch=None,
        stats={"a2_completed": int(final_keep.numel()), "a2_failed": int(state.n_active - int(final_keep.numel()))},
    )
