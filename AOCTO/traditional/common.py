from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
from assembly.batch import _filter_first_dim

from assembly.ring_pose import update_ring_situation_batch
from assembly.a2 import _require_cfg_attrs


RangeLike = Tuple[float, float] | Sequence[Tuple[float, float]]


@dataclass
class ErrorGridSpec:
    dx: RangeLike
    dy: RangeLike
    dtheta_deg: RangeLike
    dx_step: float
    dy_step: float
    dtheta_deg_step: float


@dataclass
class AssemblyResult:
    n_input: int
    n_success: int
    closure_rate: float
    source_prefix_indices: torch.Tensor

    block_d_after_k_batch: torch.Tensor
    forced_err_a2_batch: torch.Tensor
    forced_err_a1_batch: torch.Tensor
    forced_err_a3_batch: torch.Tensor
    forced_err_b1_batch: torch.Tensor
    forced_err_b2_batch: torch.Tensor
    forced_err_k_batch: torch.Tensor

    target_a2_grid_indices: torch.Tensor
    target_a1_grid_indices: torch.Tensor
    target_a3_grid_indices: torch.Tensor
    target_b1_grid_indices: torch.Tensor
    target_b2_grid_indices: torch.Tensor
    target_k_grid_indices: torch.Tensor

    target_k_obj1_batch: torch.Tensor
    target_k_obj2_batch: torch.Tensor
    stats: Dict[str, int] = field(default_factory=dict)
    trace: Dict[str, Any] = field(default_factory=dict)


def _as_ranges(ranges: RangeLike) -> List[Tuple[float, float]]:
    if len(ranges) == 2 and not isinstance(ranges[0], (tuple, list)):
        lo, hi = ranges  # type: ignore[misc]
        return [(float(lo), float(hi))]
    out = []
    for item in ranges:  # type: ignore[union-attr]
        lo, hi = item
        out.append((float(lo), float(hi)))
    return out


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"grid step must be > 0, got {step}")
    if vmax < vmin:
        raise ValueError(f"invalid range: ({vmin}, {vmax})")
    n = int(torch.floor(torch.tensor((vmax - vmin) / step, dtype=torch.float64)).item())
    vals = vmin + step * torch.arange(n + 1, device=device, dtype=dtype)
    if vals.numel() == 0 or abs(float(vals[-1].item()) - vmax) > 1e-10:
        vals = torch.cat([vals, torch.tensor([vmax], device=device, dtype=dtype)])
    return vals


def _values_from_ranges(ranges: RangeLike, step: float, *, device, dtype) -> torch.Tensor:
    vals = [
        _inclusive_arange(lo, hi, step, device=device, dtype=dtype)
        for lo, hi in _as_ranges(ranges)
    ]
    return torch.cat(vals, dim=0).unique(sorted=True)


def build_error_grid(
    spec: ErrorGridSpec,
    *,
    device,
    dtype,
    angle_output: str,
) -> torch.Tensor:
    if angle_output not in {"deg", "rad"}:
        raise ValueError(f"angle_output must be 'deg' or 'rad', got {angle_output!r}")
    dx = _values_from_ranges(spec.dx, spec.dx_step, device=device, dtype=dtype)
    dy = _values_from_ranges(spec.dy, spec.dy_step, device=device, dtype=dtype)
    dt_deg = _values_from_ranges(spec.dtheta_deg, spec.dtheta_deg_step, device=device, dtype=dtype)
    dt = torch.deg2rad(dt_deg) if angle_output == "rad" else dt_deg
    gx, gy, gt = torch.meshgrid(dx, dy, dt, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1), gt.reshape(-1)], dim=1).contiguous()


def _cat_trace_values(values: List[Any]) -> Any:
    values = [v for v in values if v is not None]
    if not values:
        return {}
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(values, dim=0).contiguous()
    if isinstance(first, dict):
        keys = set()
        for val in values:
            keys.update(val.keys())
        return {
            key: _cat_trace_values([val.get(key) for val in values if key in val])
            for key in sorted(keys)
        }
    return values


def _expand_trace_to_all_prefixes(trace: Dict[str, Any], source: torch.Tensor, n_input: int, *, device) -> Dict[str, Any]:
    source = source.to(device=device, dtype=torch.long)
    source_set = {
        int(v)
        for v in source.detach().cpu().tolist()
    }

    def expand(obj: Any, path: Tuple[str, ...] = ()) -> Any:
        if isinstance(obj, torch.Tensor):
            if obj.ndim > 0 and int(obj.shape[0]) == int(source.shape[0]):
                if obj.dtype == torch.bool:
                    fill_value = False
                elif obj.dtype.is_floating_point:
                    fill_value = float("nan")
                else:
                    fill_value = -1
                out = torch.full((n_input, *obj.shape[1:]), fill_value, device=obj.device, dtype=obj.dtype)
                out[source] = obj
                return out.contiguous()
            return obj
        if isinstance(obj, dict):
            return {key: expand(val, (*path, str(key))) for key, val in obj.items()}
        return obj

    expanded = expand(trace)
    success_mask = torch.zeros((n_input,), device=device, dtype=torch.bool)
    success_mask[source] = True
    fail_stage = torch.full((n_input,), 6, device=device, dtype=torch.long)
    fail_stage[source] = 0
    expanded["prefix_id"] = torch.arange(n_input, device=device, dtype=torch.long)
    expanded["success_mask"] = success_mask
    expanded["fail_stage"] = fail_stage
    expanded["fail_stage_names"] = ["none", "a2", "a1", "a3", "b1", "b2", "k"]
    expanded["successful_prefix_indices"] = source.contiguous()
    expanded["compressed_success_prefix_id"] = torch.tensor(sorted(source_set), device=device, dtype=torch.long)
    return expanded


def _filter_base_state(state: Dict[str, Any], idx: torch.Tensor) -> Dict[str, Any]:
    out = dict(state)
    for key in [
        "block_u_batch",
        "block_d_batch",
        "theta_rad_batch",
        "theta_rad_sum_new_batch",
        "r_z_org_batch",
        "multi_standards_batch",
        "fallback_mask",
    ]:
        if key in out:
            out[key] = _filter_first_dim(out[key], idx)
    return out


def _put_first_dim(dst: Dict[str, Any], key: str, val: Any, rows: torch.Tensor, pick: torch.Tensor, n: int) -> None:
    if isinstance(val, torch.Tensor):
        if key not in dst:
            dst[key] = torch.zeros((n, *val.shape[1:]), device=val.device, dtype=val.dtype)
        dst[key][rows] = val[pick]
        return
    if isinstance(val, dict):
        dst.setdefault(key, {})
        for subk, subv in val.items():
            if not isinstance(subv, torch.Tensor):
                continue
            if subk not in dst[key]:
                dst[key][subk] = torch.zeros((n, *subv.shape[1:]), device=subv.device, dtype=subv.dtype)
            dst[key][subk][rows] = subv[pick]


def _stage_output_skip_keys() -> set[str]:
    return {"block_d_batch", "mask_success", "mask_nn", "mask_geom", "mask_geom_evaluated", "prob_nn"}


def _predictor_mask_only(predictor, dx: torch.Tensor, dy: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    mask = predictor.predict_mask(dx, dy, dtheta)
    if isinstance(mask, tuple):
        mask = mask[0]
    return mask.to(device=dx.device, dtype=torch.bool)


def _prepare_b12_traditional_chunk(
    *,
    stage_name: str,
    predictor,
    raw_chunk: torch.Tensor,
    n_rows: int,
) -> Dict[str, Any]:
    c_raw = int(raw_chunk.shape[0])
    device = raw_chunk.device
    if stage_name in {"A1", "A3", "B1", "B2"} and predictor is not None:
        mask_unique = _predictor_mask_only(predictor, raw_chunk[:, 0], raw_chunk[:, 1], raw_chunk[:, 2])
        valid_cols = torch.nonzero(mask_unique, as_tuple=False).flatten()
        valid_chunk = raw_chunk[valid_cols].contiguous()
        c_valid = int(valid_chunk.shape[0])
        return {
            "chunk": valid_chunk,
            "valid_cols": valid_cols,
            "c": c_valid,
            "stage_predictor": None,
            "predictor_logical_input": int(n_rows * c_raw),
            "predictor_actual_input": int(c_raw),
            "predictor_unique_pass": int(c_valid),
            "predictor_logical_pass": int(n_rows * c_valid),
        }
    valid_cols = torch.arange(c_raw, device=device, dtype=torch.long)
    return {
        "chunk": raw_chunk,
        "valid_cols": valid_cols,
        "c": c_raw,
        "stage_predictor": predictor,
        "predictor_logical_input": int(n_rows * c_raw) if predictor is not None else 0,
        "predictor_actual_input": 0,
        "predictor_unique_pass": 0,
        "predictor_logical_pass": 0,
    }


def _build_target_base_after_a2(
    *,
    block_u_batch: torch.Tensor,
    block_d_batch: torch.Tensor,
    theta_sum_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    standards: Dict[str, torch.Tensor],
    target_ring: int,
    situation: str,
    debug: bool = False,
) -> Dict[str, Any]:
    pose = update_ring_situation_batch(
        block_u_batch,
        block_d_batch,
        theta_sum_batch,
        standards=standards,
        situation=situation,
        debug=debug,
    )
    return {
        "block_u_batch": block_u_batch.contiguous(),
        "block_d_batch": block_d_batch.contiguous(),
        "theta_rad_batch": pose["theta_rad_batch"],
        "theta_rad_sum_new_batch": pose["theta_rad_sum_new_batch"],
        "r_z_org_batch": pose["r_z_org_batch"],
        "multi_standards_batch": pose["multi_standards_batch"],
        "fallback_mask": pose["fallback_mask"],
        "degrees": degrees,
        "standards": standards,
        "target_ring": int(target_ring),
    }


def _predict_mask_required(predictor, dx: torch.Tensor, dy: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    if predictor is None:
        raise ValueError("predictor is required")
    mask, _ = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
    return mask.to(device=dx.device, dtype=torch.bool)


def _empty_result(device, dtype, n_input: int, stats: Dict[str, int]) -> AssemblyResult:
    empty3 = torch.empty((0, 3), device=device, dtype=dtype)
    empty_i = torch.empty((0,), device=device, dtype=torch.long)
    empty_f = torch.empty((0,), device=device, dtype=dtype)
    success_mask = torch.zeros((int(n_input),), device=device, dtype=torch.bool)
    return AssemblyResult(
        n_input=int(n_input),
        n_success=0,
        closure_rate=0.0,
        source_prefix_indices=empty_i,
        block_d_after_k_batch=torch.empty((0, 16, 3), device=device, dtype=dtype),
        forced_err_a2_batch=empty3.clone(),
        forced_err_a1_batch=empty3.clone(),
        forced_err_a3_batch=empty3.clone(),
        forced_err_b1_batch=empty3.clone(),
        forced_err_b2_batch=empty3.clone(),
        forced_err_k_batch=empty3.clone(),
        target_a2_grid_indices=empty_i.clone(),
        target_a1_grid_indices=empty_i.clone(),
        target_a3_grid_indices=empty_i.clone(),
        target_b1_grid_indices=empty_i.clone(),
        target_b2_grid_indices=empty_i.clone(),
        target_k_grid_indices=empty_i.clone(),
        target_k_obj1_batch=empty_f.clone(),
        target_k_obj2_batch=empty_f.clone(),
        stats=stats,
        trace={
            "prefix_id": torch.arange(int(n_input), device=device, dtype=torch.long),
            "success_mask": success_mask,
            "fail_stage": torch.full((int(n_input),), 6, device=device, dtype=torch.long),
            "fail_stage_names": ["none", "a2", "a1", "a3", "b1", "b2", "k"],
            "successful_prefix_indices": empty_i,
            "block_d_after_a2_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "block_d_after_a1_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "block_d_after_a3_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "block_d_after_b1_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "block_d_after_b2_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "block_d_after_k_batch": torch.full((int(n_input), 16, 3), float("nan"), device=device, dtype=dtype),
            "forced_err_a2_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
            "forced_err_a1_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
            "forced_err_a3_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
            "forced_err_b1_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
            "forced_err_b2_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
            "forced_err_k_batch": torch.full((int(n_input), 3), float("nan"), device=device, dtype=dtype),
        },
    )
