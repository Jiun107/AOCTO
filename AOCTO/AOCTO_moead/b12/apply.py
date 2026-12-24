from __future__ import annotations

import torch
from AOCTO_moead.state import B12AdapterResult, StageState, _empty_stage_tensor
from traditional.common import _filter_first_dim
from assembly.b12 import target_b1_forced_batch_rad, target_b2_forced_batch_rad
from typing import Any, Dict, List, Optional, Sequence


def _representative_to_b12_decision(rep: Dict[str, Any], *, device, dtype) -> torch.Tensor:
    if "x" in rep and isinstance(rep["x"], torch.Tensor):
        x = rep["x"].to(device=device, dtype=dtype)
        if x.shape == (6,):
            return x.contiguous()
    return torch.tensor(
        [
            float(rep["dx_b1"]),
            float(rep["dy_b1"]),
            float(rep["dtheta_b1"]),
            float(rep["dx_b2"]),
            float(rep["dy_b2"]),
            float(rep["dtheta_b2"]),
        ],
        device=device,
        dtype=dtype,
    )


def apply_b12_representatives_to_state(
    state: StageState,
    representatives: Sequence[Optional[Dict[str, Any]]],
    *,
    cfg,
    predictor_vertical=None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> B12AdapterResult:
    """Write selected B12 representatives into geometry and keep the shared base state."""

    if target_b1_forced_batch_rad is None or target_b2_forced_batch_rad is None:
        raise ImportError("B12 deterministic assembly functions are unavailable.")
    if len(representatives) != state.n_active:
        raise ValueError(f"expected {state.n_active} representatives, got {len(representatives)}")
    for key in ("a1", "a3"):
        if key not in state.stage_features:
            raise ValueError(f"B12 application requires state.stage_features[{key!r}]; run/apply A13 first.")
    if "a3" not in state.stage_blocks:
        raise ValueError("B12 application requires state.stage_blocks['a3']; run/apply A13 first.")

    success = torch.tensor([rep is not None for rep in representatives], device=state.device, dtype=torch.bool)
    keep = torch.nonzero(success, as_tuple=False).flatten()
    if keep.numel() == 0:
        return B12AdapterResult(
            success_mask=success,
            keep_rows=keep,
            state_after_b12=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"b12_completed": 0, "b12_failed": state.n_active},
        )

    decisions = torch.stack(
        [
            _representative_to_b12_decision(
                representatives[int(i.detach().cpu().item())],
                device=state.device,
                dtype=state.dtype,
            )
            for i in keep
        ],
        dim=0,
    ).contiguous()
    kept_state = state.filter(keep)
    b1_err = decisions[:, 0:3].contiguous()
    b2_err = decisions[:, 3:6].contiguous()

    b1_out = target_b1_forced_batch_rad(
        kept_state.block_u_batch,
        kept_state.stage_blocks["a3"],
        kept_state.degrees,
        kept_state.r_z_org_batch,
        kept_state.multi_standards_batch,
        kept_state.stage_features["a1"],
        cfg,
        h1,
        h2,
        h3,
        forced_err_batch=b1_err,
        predictor=predictor_vertical,
        debug=debug,
    )
    b1_success = b1_out["mask_success"]
    if not bool(b1_success.any().item()):
        return B12AdapterResult(
            success_mask=torch.zeros_like(success),
            keep_rows=torch.empty((0,), device=state.device, dtype=torch.long),
            state_after_b12=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"b12_completed": 0, "b12_failed": state.n_active, "b12_b1_failed": int(keep.numel())},
        )

    keep_b1 = torch.nonzero(b1_success, as_tuple=False).flatten()
    kept_state = kept_state.filter(keep_b1)
    decisions = decisions[keep_b1].contiguous()
    b1_err = b1_err[keep_b1].contiguous()
    b2_err = b2_err[keep_b1].contiguous()
    b1_out_kept = _filter_first_dim(b1_out, keep_b1)
    block_d_after_b1 = b1_out["block_d_batch"][keep_b1].contiguous()
    original_keep_after_b1 = keep[keep_b1]

    b2_out = target_b2_forced_batch_rad(
        kept_state.block_u_batch,
        block_d_after_b1,
        kept_state.degrees,
        kept_state.r_z_org_batch,
        kept_state.multi_standards_batch,
        kept_state.stage_features["a3"],
        cfg,
        h1,
        h2,
        h3,
        forced_err_batch=b2_err,
        predictor=predictor_vertical,
        debug=debug,
    )
    b2_success = b2_out["mask_success"]
    keep_b2 = torch.nonzero(b2_success, as_tuple=False).flatten()
    final_keep = original_keep_after_b1[keep_b2]
    full_success = torch.zeros_like(success)
    full_success[final_keep] = True
    if keep_b2.numel() == 0:
        return B12AdapterResult(
            success_mask=full_success,
            keep_rows=final_keep,
            state_after_b12=None,
            representatives=list(representatives),
            optimizer_output={},
            traditional_seed_batch=None,
            stats={"b12_completed": 0, "b12_failed": state.n_active, "b12_b2_failed": int(b2_success.numel())},
        )

    kept_state = kept_state.filter(keep_b2)
    decisions = decisions[keep_b2].contiguous()
    b1_err = b1_err[keep_b2].contiguous()
    b2_err = b2_err[keep_b2].contiguous()
    b1_out_kept = _filter_first_dim(b1_out_kept, keep_b2)
    b2_out_kept = _filter_first_dim(b2_out, keep_b2)
    block_d_after_b1 = block_d_after_b1[keep_b2].contiguous()
    block_d_after_b2 = b2_out["block_d_batch"][keep_b2].contiguous()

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
        block_d_batch=block_d_after_b2,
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
            "b1": block_d_after_b1,
            "b2": block_d_after_b2,
            "b12": block_d_after_b2,
        },
        stage_forced_err={
            **kept_state.stage_forced_err,
            "b1": b1_err,
            "b2": b2_err,
            "b12": decisions,
        },
        stage_features={
            **kept_state.stage_features,
            "b1": b1_out_kept,
            "b2": b2_out_kept,
            "b12": {"b1": b1_out_kept, "b2": b2_out_kept},
        },
        stage_representatives={**kept_state.stage_representatives, "b12": kept_reps},
        stage_objectives={
            **kept_state.stage_objectives,
            "b12": torch.stack(G, dim=0).contiguous() if G else _empty_stage_tensor(0, 3, device=state.device, dtype=state.dtype),
        },
        stage_raw={**kept_state.stage_raw, "b12": raw},
    )
    return B12AdapterResult(
        success_mask=full_success,
        keep_rows=final_keep,
        state_after_b12=next_state,
        representatives=list(representatives),
        optimizer_output={},
        traditional_seed_batch=None,
        stats={"b12_completed": int(final_keep.numel()), "b12_failed": int(state.n_active - int(final_keep.numel()))},
    )
