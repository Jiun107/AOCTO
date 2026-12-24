from __future__ import annotations

import torch
from AOCTO_moead.state import _filter_row_aligned, _slice_prefix_states
from AOCTO_moead.dynamic_weights import compute_ring_dynamic_final_weights
from dataclasses import fields, is_dataclass, replace


def build_next_ring_prefix_states(prefix_states, result, cfg):
    """Carry successful current-ring states forward as next-ring inputs."""
    source = result.source_prefix_indices.to(
        device=prefix_states.block_u_next_batch.device,
        dtype=torch.long,
    )
    next_prefix_states = _slice_prefix_states(prefix_states, source)
    n_success = int(source.numel())

    trace = getattr(result, "trace", {})
    theta_rad = trace.get("theta_rad_batch") if isinstance(trace, dict) else None
    theta_rad_sum = trace.get("theta_rad_sum_new_batch") if isinstance(trace, dict) else None
    if not isinstance(theta_rad, torch.Tensor) or int(theta_rad.shape[0]) != int(result.n_input):
        raise RuntimeError("current-ring result is missing row-aligned theta_rad_batch")
    if not isinstance(theta_rad_sum, torch.Tensor) or int(theta_rad_sum.shape[0]) != int(result.n_input):
        raise RuntimeError("current-ring result is missing row-aligned theta_rad_sum_new_batch")

    block_d_after_a2 = trace.get("block_d_after_a2_batch") if isinstance(trace, dict) else None
    multi_after_a2 = trace.get("multi_standards_after_a2_batch") if isinstance(trace, dict) else None
    if not isinstance(block_d_after_a2, torch.Tensor) or int(block_d_after_a2.shape[0]) != int(result.n_input):
        raise RuntimeError("current-ring result is missing row-aligned block_d_after_a2_batch")
    if not isinstance(multi_after_a2, dict):
        raise RuntimeError("current-ring result is missing row-aligned multi_standards_after_a2_batch")

    actual_block_d_current_ring = result.block_d_after_k_batch
    q_next, a2_weights_next, other_weights_next = compute_ring_dynamic_final_weights(
        block_d_after_a2[source],
        _filter_row_aligned(multi_after_a2, source, int(result.n_input)),
        actual_block_d_current_ring,
    )
    block_d_after_k = actual_block_d_current_ring.contiguous()
    block_u_next = block_d_after_k.clone()
    block_u_next[:, :, 2] += float(cfg.ring_width)
    next_trace = _filter_row_aligned(trace, source, int(result.n_input))

    updates = {
        "chunks": [],
        "block_u_next_batch": block_u_next,
        "block_d_final_batch": block_d_after_k,
        "theta_rad_batch": theta_rad[source].contiguous(),
        "theta_rad_sum_batch": theta_rad_sum[source].contiguous(),
        "forced_err_a2_batch": result.forced_err_a2_batch.contiguous(),
        "forced_err_a1_batch": result.forced_err_a1_batch.contiguous(),
        "forced_err_a3_batch": result.forced_err_a3_batch.contiguous(),
        "forced_err_b1_batch": result.forced_err_b1_batch.contiguous(),
        "forced_err_b2_batch": result.forced_err_b2_batch.contiguous(),
        "forced_err_k_batch": result.forced_err_k_batch.contiguous(),
        "previous_ring_offset_factor_batch": q_next,
        "a2_final_select_weights_batch": a2_weights_next,
        "a13_b12_k_final_select_weights_batch": other_weights_next,
        "n_target": n_success,
        "n_collected": n_success,
        "n_chunks": 1 if n_success > 0 else 0,
        "trace": next_trace,
        "stats": result.stats,
    }
    if is_dataclass(next_prefix_states):
        valid_names = {f.name for f in fields(next_prefix_states)}
        return replace(
            next_prefix_states,
            **{key: value for key, value in updates.items() if key in valid_names},
        )
    for key, value in updates.items():
        if hasattr(next_prefix_states, key):
            setattr(next_prefix_states, key, value)
    return next_prefix_states
