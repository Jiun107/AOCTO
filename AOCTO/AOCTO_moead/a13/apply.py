from __future__ import annotations

import torch
from AOCTO_moead.state import A13AdapterResult, StageState, _empty_stage_tensor
from assembly.a13 import target_a1_forced_batch_rad, target_a3_forced_batch_rad
from traditional.common import _filter_first_dim
from typing import Any, Dict, List, Optional, Sequence


def _representative_to_a13_decision(rep: Dict[str, Any], *, device, dtype) -> torch.Tensor:
    if "x" in rep and isinstance(rep["x"], torch.Tensor):
        x = rep["x"].to(device=device, dtype=dtype)
        if x.shape == (6,):
            return x.contiguous()
    required = (
        "dx_a1",
        "dy_a1",
        "dtheta_a1_rad",
        "dx_a3",
        "dy_a3",
        "dtheta_a3_rad",
    )
    missing = [key for key in required if key not in rep]
    if missing:
        raise KeyError(
            "A13 representative fallback requires explicit radian fields; "
            f"missing={missing}"
        )
    return torch.tensor(
        [
            float(rep["dx_a1"]),
            float(rep["dy_a1"]),
            float(rep["dtheta_a1_rad"]),
            float(rep["dx_a3"]),
            float(rep["dy_a3"]),
            float(rep["dtheta_a3_rad"]),
        ],
        device=device,
        dtype=dtype,
    )


def apply_a13_representatives_to_state(
    state: StageState,
    representatives: Sequence[Optional[Dict[str, Any]]],
    *,
    cfg,
    predictor_vertical=None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> A13AdapterResult:
    """Write selected A13 representatives into geometry and keep the shared base state."""

    if target_a1_forced_batch_rad is None or target_a3_forced_batch_rad is None:
        raise ImportError("A13 deterministic assembly functions are unavailable.")
    if len(representatives) != state.n_active:
        raise ValueError(f"expected {state.n_active} representatives, got {len(representatives)}")
    if "a2" not in state.stage_blocks:
        raise ValueError("A13 application requires state.stage_blocks['a2']; run/apply A2 first.")

    success = torch.tensor([rep is not None for rep in representatives], device=state.device, dtype=torch.bool)
    keep = torch.nonzero(success, as_tuple=False).flatten()
    if keep.numel() == 0:
        return A13AdapterResult(
            success_mask=success,
            keep_rows=keep,
            state_after_a13=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"a13_completed": 0, "a13_failed": state.n_active},
        )

    decisions = torch.stack(
        [
            _representative_to_a13_decision(
                representatives[int(i.detach().cpu().item())],
                device=state.device,
                dtype=state.dtype,
            )
            for i in keep
        ],
        dim=0,
    ).contiguous()
    kept_state = state.filter(keep)
    a1_err = decisions[:, 0:3].contiguous()
    a3_err = decisions[:, 3:6].contiguous()

    a1_out = target_a1_forced_batch_rad(
        kept_state.block_u_batch,
        kept_state.stage_blocks["a2"],
        int(kept_state.target_ring),
        kept_state.degrees,
        kept_state.r_z_org_batch,
        kept_state.multi_standards_batch,
        cfg,
        h1,
        h2,
        h3,
        forced_err_batch=a1_err,
        predictor=predictor_vertical,
        debug=debug,
    )
    a1_success = a1_out["mask_success"]
    if not bool(a1_success.any().item()):
        return A13AdapterResult(
            success_mask=torch.zeros_like(success),
            keep_rows=torch.empty((0,), device=state.device, dtype=torch.long),
            state_after_a13=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"a13_completed": 0, "a13_failed": state.n_active, "a13_a1_failed": int(keep.numel())},
        )

    keep_a1 = torch.nonzero(a1_success, as_tuple=False).flatten()
    kept_state = kept_state.filter(keep_a1)
    decisions = decisions[keep_a1].contiguous()
    a1_err = a1_err[keep_a1].contiguous()
    a3_err = a3_err[keep_a1].contiguous()
    a1_out_kept = _filter_first_dim(a1_out, keep_a1)
    block_d_after_a1 = a1_out["block_d_batch"][keep_a1].contiguous()
    original_keep_after_a1 = keep[keep_a1]

    a3_out = target_a3_forced_batch_rad(
        kept_state.block_u_batch,
        block_d_after_a1,
        int(kept_state.target_ring),
        kept_state.degrees,
        kept_state.r_z_org_batch,
        kept_state.multi_standards_batch,
        cfg,
        h1,
        h2,
        h3,
        forced_err_batch=a3_err,
        predictor=predictor_vertical,
        debug=debug,
    )
    a3_success = a3_out["mask_success"]
    keep_a3 = torch.nonzero(a3_success, as_tuple=False).flatten()
    final_keep = original_keep_after_a1[keep_a3]
    full_success = torch.zeros_like(success)
    full_success[final_keep] = True
    if keep_a3.numel() == 0:
        return A13AdapterResult(
            success_mask=full_success,
            keep_rows=final_keep,
            state_after_a13=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"a13_completed": 0, "a13_failed": state.n_active, "a13_a3_failed": int(a3_success.numel())},
        )

    kept_state = kept_state.filter(keep_a3)
    decisions = decisions[keep_a3].contiguous()
    a1_err = a1_err[keep_a3].contiguous()
    a3_err = a3_err[keep_a3].contiguous()
    a1_out_kept = _filter_first_dim(a1_out_kept, keep_a3)
    a3_out_kept = _filter_first_dim(a3_out, keep_a3)
    block_d_after_a1 = block_d_after_a1[keep_a3].contiguous()
    block_d_after_a3 = a3_out["block_d_batch"][keep_a3].contiguous()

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
        block_u_batch=kept_state.block_u_batch,
        block_d_batch=block_d_after_a3,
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
        stage_blocks={
            **kept_state.stage_blocks,
            "a1": block_d_after_a1,
            "a3": block_d_after_a3,
            "a13": block_d_after_a3,
        },
        stage_forced_err={
            **kept_state.stage_forced_err,
            "a1": a1_err,
            "a3": a3_err,
            "a13": decisions,
        },
        stage_features={
            **kept_state.stage_features,
            "a1": a1_out_kept,
            "a3": a3_out_kept,
            "a13": {"a1": a1_out_kept, "a3": a3_out_kept},
        },
        stage_representatives={**kept_state.stage_representatives, "a13": kept_reps},
        stage_objectives={
            **kept_state.stage_objectives,
            "a13": torch.stack(G, dim=0).contiguous() if G else _empty_stage_tensor(0, 3, device=state.device, dtype=state.dtype),
        },
        stage_raw={**kept_state.stage_raw, "a13": raw},
    )
    return A13AdapterResult(
        success_mask=full_success,
        keep_rows=final_keep,
        state_after_a13=next_state,
        representatives=list(representatives),
        optimizer_output={},
        traditional_seed_batch=None,
        stats={"a13_completed": int(final_keep.numel()), "a13_failed": int(state.n_active - int(final_keep.numel()))},
    )
