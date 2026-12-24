from __future__ import annotations

from typing import Dict, Tuple

import torch


# This is an independent representative-selection policy constant.  It must not
# inherit from, or track, any geometric assembly tolerance in ring_config.
DYNAMIC_WEIGHT_MAX_HOLE_OFFSET = 0.8
DYNAMIC_WEIGHT_Q_CAP_THRESHOLD = 0.7
A2_HIGH_Q_WEIGHTS: Tuple[float, float, float] = (0.4, 0.4, 0.2)
OTHER_HIGH_Q_WEIGHTS: Tuple[float, float, float] = (0.6, 0.2, 0.2)

A2_FINAL_WEIGHT_SEMANTICS: Tuple[str, str, str] = (
    "a1_future_count",
    "a3_future_count",
    "ring_hole_offset",
)

OTHER_FINAL_WEIGHT_SEMANTICS: Tuple[str, str, str] = (
    "future_tolerance",
    "relative_error",
    "ring_hole_offset",
)


def map_semantic_weights_to_objectives(
    semantic_weights_cpu: torch.Tensor,
    *,
    weight_semantics: Tuple[str, str, str],
    objective_semantics: Tuple[str, str, str],
) -> torch.Tensor:
    """Map CPU weight columns from physical semantics to evaluator objectives."""
    if not isinstance(semantic_weights_cpu, torch.Tensor):
        raise TypeError("semantic_weights_cpu must be a torch.Tensor")
    if semantic_weights_cpu.ndim != 2 or semantic_weights_cpu.shape[1] != 3:
        raise ValueError("semantic_weights_cpu must have shape (P, 3)")
    if semantic_weights_cpu.device.type != "cpu":
        raise ValueError("semantic_weights_cpu must be on CPU")
    if not semantic_weights_cpu.dtype.is_floating_point:
        raise TypeError("semantic_weights_cpu must have a floating-point dtype")
    if len(weight_semantics) != 3:
        raise ValueError("weight_semantics must contain exactly three entries")
    if len(objective_semantics) != 3:
        raise ValueError("objective_semantics must contain exactly three entries")
    if len(set(weight_semantics)) != 3:
        raise ValueError("weight_semantics must not contain duplicate entries")
    if len(set(objective_semantics)) != 3:
        raise ValueError("objective_semantics must not contain duplicate entries")
    if set(weight_semantics) != set(objective_semantics):
        raise ValueError(
            "weight_semantics and objective_semantics must contain the same entries"
        )

    source_columns = {
        weight_semantics[0]: 0,
        weight_semantics[1]: 1,
        weight_semantics[2]: 2,
    }
    objective_order = (
        source_columns[objective_semantics[0]],
        source_columns[objective_semantics[1]],
        source_columns[objective_semantics[2]],
    )
    if objective_order == (0, 1, 2):
        return semantic_weights_cpu.contiguous()

    objective_indices = torch.tensor(objective_order, dtype=torch.long)
    return semantic_weights_cpu.index_select(1, objective_indices).contiguous()


@torch.no_grad()
def compute_ring_dynamic_final_weights(
    block_d_after_a2_batch: torch.Tensor,
    multi_standards_batch: Dict[str, torch.Tensor],
    actual_block_d_batch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the zero-seam reference ring and compute row-aligned next-ring weights."""
    if not isinstance(block_d_after_a2_batch, torch.Tensor) or not isinstance(actual_block_d_batch, torch.Tensor):
        raise TypeError("block_d_after_a2_batch and actual_block_d_batch must be torch.Tensor values")
    if block_d_after_a2_batch.ndim != 3 or tuple(block_d_after_a2_batch.shape[1:]) != (16, 3):
        raise ValueError(
            "block_d_after_a2_batch must have shape (P,16,3), "
            f"got {tuple(block_d_after_a2_batch.shape)}"
        )
    if actual_block_d_batch.ndim != 3 or tuple(actual_block_d_batch.shape[1:]) != (16, 3):
        raise ValueError(
            f"actual_block_d_batch must have shape (P,16,3), got {tuple(actual_block_d_batch.shape)}"
        )
    if block_d_after_a2_batch.shape != actual_block_d_batch.shape:
        raise ValueError("block_d_after_a2_batch and actual_block_d_batch must have identical shapes")
    if block_d_after_a2_batch.device != actual_block_d_batch.device:
        raise ValueError("block_d_after_a2_batch and actual_block_d_batch must be on the same device")
    if block_d_after_a2_batch.dtype != actual_block_d_batch.dtype:
        raise ValueError("block_d_after_a2_batch and actual_block_d_batch must have the same dtype")
    if not block_d_after_a2_batch.dtype.is_floating_point:
        raise TypeError("block_d_after_a2_batch and actual_block_d_batch must use a floating-point dtype")
    if not isinstance(multi_standards_batch, dict):
        raise TypeError("multi_standards_batch must be a dictionary")

    base_xy = block_d_after_a2_batch[:, 1, :2]
    left_a1_base_xy = base_xy + multi_standards_batch["l0"][:, :2]
    left_b1_base_xy = left_a1_base_xy + multi_standards_batch["l1"][:, :2]
    right_a3_base_xy = base_xy + multi_standards_batch["r0"][:, :2]
    right_b2_base_xy = right_a3_base_xy + multi_standards_batch["r1"][:, :2]
    k_base_xy = left_b1_base_xy + multi_standards_batch["l2_u"][:, :2]
    reference_block_d_xy = torch.stack(
        (
            block_d_after_a2_batch[:, 0, :2],
            block_d_after_a2_batch[:, 1, :2],
            block_d_after_a2_batch[:, 2, :2],
            left_a1_base_xy + multi_standards_batch["l1_4"][:, :2],
            left_a1_base_xy + multi_standards_batch["l1_5"][:, :2],
            left_a1_base_xy + multi_standards_batch["l1_6"][:, :2],
            left_b1_base_xy + multi_standards_batch["l2_7"][:, :2],
            left_b1_base_xy + multi_standards_batch["l2_8"][:, :2],
            left_b1_base_xy + multi_standards_batch["l2_9"][:, :2],
            k_base_xy + multi_standards_batch["klh"][:, :2],
            right_b2_base_xy + multi_standards_batch["r2_11"][:, :2],
            right_b2_base_xy + multi_standards_batch["r2_12"][:, :2],
            right_b2_base_xy + multi_standards_batch["r2_13"][:, :2],
            right_a3_base_xy + multi_standards_batch["r1_14"][:, :2],
            right_a3_base_xy + multi_standards_batch["r1_15"][:, :2],
            right_a3_base_xy + multi_standards_batch["r1_16"][:, :2],
        ),
        dim=1,
    )
    delta_xy = actual_block_d_batch[:, :, :2] - reference_block_d_xy
    offset = torch.linalg.vector_norm(delta_xy, dim=2)
    q = offset.sum(dim=1) / (16.0 * DYNAMIC_WEIGHT_MAX_HOLE_OFFSET)
    q.clamp_(0.0, 1.0)

    s = q.square() * (3.0 - 2.0 * q)
    one_minus_s = 1.0 - s
    a2_weights = torch.stack((0.5 * s, 0.5 * s, one_minus_s), dim=1)
    other_raw = torch.stack(
        (s, 2.0 * s * one_minus_s, one_minus_s),
        dim=1,
    )
    other_weights = other_raw / other_raw.sum(dim=1, keepdim=True)
    high_q = q > DYNAMIC_WEIGHT_Q_CAP_THRESHOLD
    a2_cap = torch.tensor(A2_HIGH_Q_WEIGHTS, device=q.device, dtype=q.dtype)
    other_cap = torch.tensor(OTHER_HIGH_Q_WEIGHTS, device=q.device, dtype=q.dtype)
    a2_weights = torch.where(high_q[:, None], a2_cap[None, :], a2_weights)
    other_weights = torch.where(high_q[:, None], other_cap[None, :], other_weights)
    return q.contiguous(), a2_weights.contiguous(), other_weights.contiguous()


__all__ = [
    "A2_FINAL_WEIGHT_SEMANTICS",
    "A2_HIGH_Q_WEIGHTS",
    "DYNAMIC_WEIGHT_MAX_HOLE_OFFSET",
    "DYNAMIC_WEIGHT_Q_CAP_THRESHOLD",
    "OTHER_FINAL_WEIGHT_SEMANTICS",
    "OTHER_HIGH_Q_WEIGHTS",
    "compute_ring_dynamic_final_weights",
    "map_semantic_weights_to_objectives",
]
