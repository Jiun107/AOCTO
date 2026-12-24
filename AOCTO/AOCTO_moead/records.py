from __future__ import annotations

import csv
import json
import torch
from AOCTO_moead.state import FAIL_STAGE_NAMES, StageState, _filter_row_aligned
from traditional.common import (
    AssemblyResult,
    _empty_result,
    _expand_trace_to_all_prefixes,
)
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_moead_trace_shell(
    *,
    n_input: int,
    source: torch.Tensor,
    state_after_final: Optional[StageState],
    device,
    dtype,
    stats: Dict[str, int],
) -> Dict[str, Any]:
    """Build the assembly trace for the current ring."""

    if state_after_final is None or state_after_final.n_active == 0:
        return _empty_result(device, dtype, n_input, stats).trace
    trace = {
        "prefix_id": state_after_final.source_prefix_indices.contiguous(),
        "success_mask": torch.ones((state_after_final.n_active,), device=device, dtype=torch.bool),
        "block_d_after_a2_batch": state_after_final.stage_blocks["a2"].contiguous(),
        "block_d_after_a1_batch": state_after_final.stage_blocks.get("a1"),
        "block_d_after_a3_batch": state_after_final.stage_blocks.get("a3"),
        "block_d_after_b1_batch": state_after_final.stage_blocks.get("b1"),
        "block_d_after_b2_batch": state_after_final.stage_blocks.get("b2"),
        "block_d_after_k_batch": state_after_final.stage_blocks.get("k"),
        "forced_err_a2_batch": state_after_final.stage_forced_err["a2"].contiguous(),
        "forced_err_a1_batch": state_after_final.stage_forced_err.get("a1"),
        "forced_err_a3_batch": state_after_final.stage_forced_err.get("a3"),
        "forced_err_b1_batch": state_after_final.stage_forced_err.get("b1"),
        "forced_err_b2_batch": state_after_final.stage_forced_err.get("b2"),
        "forced_err_k_batch": state_after_final.stage_forced_err.get("k"),
        "theta_rad_batch": state_after_final.theta_rad_batch.contiguous() if state_after_final.theta_rad_batch is not None else None,
        "theta_deg_batch": (
            torch.rad2deg(state_after_final.theta_rad_batch).contiguous()
            if state_after_final.theta_rad_batch is not None
            else None
        ),
        "theta_rad_sum_new_batch": state_after_final.theta_rad_sum_new_batch.contiguous(),
        "theta_deg_sum_new_batch": torch.rad2deg(state_after_final.theta_rad_sum_new_batch).contiguous(),
        "r_z_org_new_batch": state_after_final.r_z_org_batch.contiguous(),
        "multi_standards_after_a2_batch": state_after_final.multi_standards_batch,
        "a2_moead_objectives": state_after_final.stage_objectives.get("a2"),
        "a13_moead_objectives": state_after_final.stage_objectives.get("a13"),
        "b12_moead_objectives": state_after_final.stage_objectives.get("b12"),
        "k_moead_objectives": state_after_final.stage_objectives.get("k"),
        "a2_representatives": state_after_final.stage_representatives.get("a2", []),
        "a13_representatives": state_after_final.stage_representatives.get("a13", []),
        "b12_representatives": state_after_final.stage_representatives.get("b12", []),
        "k_representatives": state_after_final.stage_representatives.get("k", []),
        "a1_features": state_after_final.stage_features.get("a1"),
        "a3_features": state_after_final.stage_features.get("a3"),
        "b1_features": state_after_final.stage_features.get("b1"),
        "b2_features": state_after_final.stage_features.get("b2"),
        "k_features": state_after_final.stage_features.get("k"),
    }
    trace = {k: v for k, v in trace.items() if v is not None}
    expanded = _expand_trace_to_all_prefixes(trace, source, n_input, device=device)
    expanded["fail_stage_names"] = FAIL_STAGE_NAMES
    expanded["framework_stage"] = "staged_moead_a2_a13_b12_k"
    return expanded


def _jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return _jsonable(asdict(x))
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, torch.device):
        return str(x)
    if isinstance(x, torch.dtype):
        return str(x)
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return x.detach().cpu().item()
        return {"shape": list(x.shape), "dtype": str(x.dtype), "device": str(x.device)}
    return x


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(data), f, ensure_ascii=False, indent=2)


def _csv_cell(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        one = value.detach().cpu()
        if one.numel() == 1:
            return one.item()
        return json.dumps(one.tolist(), ensure_ascii=False)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(_jsonable(value), ensure_ascii=False)
    return str(value)


def _add_vector_columns(row: Dict[str, Any], prefix: str, value: Any) -> None:
    if not isinstance(value, torch.Tensor):
        return
    flat = value.detach().cpu().flatten()
    for i, v in enumerate(flat.tolist()):
        row[f"{prefix}{i}"] = v


def _pareto_archive_row(
    stage: str,
    prefix_id: int,
    local_prefix_idx: int,
    source_prefix_idx: int,
    archive_rank: int,
    archive_size: int,
    cand: Dict[str, Any],
    *,
    is_preference_best: bool = False,
    representative_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "prefix_id": int(prefix_id),
        "stage": stage,
        "local_prefix_idx": int(local_prefix_idx),
        "source_prefix_idx": int(source_prefix_idx),
        "archive_rank": int(archive_rank),
        "archive_size": int(archive_size),
        "is_preference_best": 1 if is_preference_best else 0,
    }
    # A13 and B12 already export their six decision values with descriptive
    # dx/dy/dtheta names. Keep generic x columns for the other stages only.
    if str(stage).lower() not in {"a13", "b12"}:
        _add_vector_columns(row, "x", cand.get("x"))
    _add_vector_columns(row, "G", cand.get("G"))
    _add_vector_columns(row, "F", cand.get("F"))
    _add_vector_columns(row, "obj_score", cand.get("obj_score"))

    for key, value in cand.items():
        if key in {"x", "G", "F", "obj_score"}:
            continue
        row[key] = _csv_cell(value)
    if is_preference_best and isinstance(representative_metadata, dict):
        weights = representative_metadata.get("final_select_weights")
        normalized = representative_metadata.get("preference_normalized_objectives")
        row["previous_ring_offset_factor_q"] = _csv_cell(
            representative_metadata.get("previous_ring_offset_factor_q")
        )
        if isinstance(weights, torch.Tensor) and weights.shape == (3,):
            row["final_weight_obj1"] = _csv_cell(weights[0])
            row["final_weight_obj2"] = _csv_cell(weights[1])
            row["final_weight_obj3"] = _csv_cell(weights[2])
        if isinstance(normalized, torch.Tensor) and normalized.shape == (3,):
            row["normalized_obj1"] = _csv_cell(normalized[0])
            row["normalized_obj2"] = _csv_cell(normalized[1])
            row["normalized_obj3"] = _csv_cell(normalized[2])
        row["final_weighted_score"] = _csv_cell(
            representative_metadata.get("preference_weighted_score")
        )
    return row


def save_stage_pareto_front_csv(
    stage: str,
    optimizer_output: Dict[int, Dict[str, Any]],
    source_idx: torch.Tensor,
    display_source_idx: torch.Tensor,
    root_dir: Path,
    *,
    pareto_dir_name: str,
    target_ring: Optional[int] = None,
) -> None:
    root_dir.mkdir(parents=True, exist_ok=True)
    source_cpu = source_idx.detach().cpu().tolist()
    display_cpu = display_source_idx.detach().cpu().tolist()
    base_fields = [
        "prefix_id", "stage", "local_prefix_idx", "source_prefix_idx",
        "archive_rank", "archive_size", "is_preference_best",
    ]
    preference_fields = [
        "previous_ring_offset_factor_q",
        "final_weight_obj1", "final_weight_obj2", "final_weight_obj3",
        "normalized_obj1", "normalized_obj2", "normalized_obj3",
        "final_weighted_score",
    ]

    for local_i, (source_i, prefix_id) in enumerate(zip(source_cpu, display_cpu)):
        optimizer_item = optimizer_output.get(int(local_i), {})
        archive = optimizer_item.get("archive", [])
        archive_size = len(archive)
        representative_metadata = optimizer_item.get("representatives", {})
        preference_best = representative_metadata.get("preference_best") if isinstance(representative_metadata, dict) else None
        preference_rank = representative_metadata.get("preference_best_archive_rank") if isinstance(representative_metadata, dict) else None
        if preference_best is not None and (
            not isinstance(preference_rank, int) or preference_rank < 0 or preference_rank >= archive_size
        ):
            raise RuntimeError(
                f"{stage} prefix {prefix_id} has a representative without a valid archive rank"
            )
        rows = [
            _pareto_archive_row(
                stage, int(prefix_id), int(local_i), int(source_i), rank, archive_size, cand,
                is_preference_best=(preference_rank == rank),
                representative_metadata=representative_metadata,
            )
            for rank, cand in enumerate(archive)
        ]
        if not rows:
            rows = [
                {
                    "prefix_id": int(prefix_id),
                    "stage": stage,
                    "local_prefix_idx": int(local_i),
                    "source_prefix_idx": int(source_i),
                    "archive_rank": -1,
                    "archive_size": 0,
                    "is_preference_best": 0,
                }
            ]

        fixed_fields = set(base_fields + preference_fields)
        extra_fields = sorted({k for row in rows for k in row.keys()} - fixed_fields)
        fields_out = base_fields + preference_fields + extra_fields
        out_dir = root_dir / f"condition_{int(prefix_id)}"
        if target_ring is not None:
            out_dir = out_dir / f"ring_{int(target_ring):03d}" / pareto_dir_name
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{stage}_pareto.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields_out)
            writer.writeheader()
            writer.writerows(rows)


def save_process_records_csv(process: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "prefix_id",
        "final_success",
        "fail_stage",
        "last_completed_ring",
        "failed_ring",
        "reached_target",
        "a2_success",
        "a2_failed",
        "a13_success",
        "a13_failed",
        "b12_success",
        "b12_failed",
        "k_success",
        "k_failed",
        "a2_dx",
        "a2_dy",
        "a2_dtheta_rad",
        "a2_dtheta_deg",
    ]
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for prefix_id in sorted(process):
            row = dict(process[prefix_id])
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _prefix_ids_cpu(prefix_states) -> List[int]:
    n = int(prefix_states.block_u_next_batch.shape[0])
    prefix_ids = getattr(prefix_states, "prefix_id_batch", None)
    if not isinstance(prefix_ids, torch.Tensor) or prefix_ids.ndim != 1 or int(prefix_ids.shape[0]) != n:
        raise RuntimeError("prefix_states must contain a row-aligned prefix_id_batch")
    return [int(v) for v in prefix_ids.detach().cpu().tolist()]


def _single_condition_result(
    result: AssemblyResult,
    input_row: int,
    success_row: Optional[int],
    *,
    prefix_id: int,
    current_ring: int,
):
    if success_row is None:
        return None
    success_idx = torch.tensor(
        [int(success_row)], device=result.source_prefix_indices.device, dtype=torch.long,
    )
    input_idx = torch.tensor(
        [int(input_row)], device=result.source_prefix_indices.device, dtype=torch.long,
    )
    updates: Dict[str, Any] = {
        "n_input": 1,
        "n_success": 1,
        "closure_rate": 1.0,
        "source_prefix_indices": torch.zeros(
            (1,), device=result.source_prefix_indices.device, dtype=torch.long,
        ),
        "trace": _filter_row_aligned(result.trace, input_idx, int(result.n_input)),
        "stats": {
            "prefix_id": int(prefix_id),
            "current_ring": int(current_ring),
            "input_prefix_states": 1,
            "n_success": 1,
            "final_success": True,
        },
    }
    for f in fields(result):
        if f.name in updates:
            continue
        value = getattr(result, f.name)
        if isinstance(value, torch.Tensor) and value.ndim > 0 and int(value.shape[0]) == int(result.n_success):
            updates[f.name] = value[success_idx.to(value.device)].contiguous()
    return replace(result, **updates)


def _condition_stage_records(process_row: Dict[str, Any]) -> List[Dict[str, Any]]:
    records = []
    for stage in ("a2", "a13", "b12", "k"):
        if bool(process_row.get(f"{stage}_success", False)):
            records.append({"stage": stage, "success": True})
        elif bool(process_row.get(f"{stage}_failed", False)):
            records.append({"stage": stage, "success": False})
            break
    return records


def save_condition_ring_results(
    batch_dir: Path,
    current_ring: int,
    result: AssemblyResult,
    process: Dict[int, Dict[str, Any]],
    settings: Dict[str, Any],
    *,
    save_process_csv: bool,
) -> None:
    row_by_prefix = _prefix_id_to_row_map_from_ids(process)
    success_row_by_input = {
        int(input_row): int(success_row)
        for success_row, input_row in enumerate(
            result.source_prefix_indices.tolist()
        )
    }
    batch_stats = result.stats
    for prefix_id, process_row in process.items():
        condition_dir = batch_dir / f"condition_{int(prefix_id)}" / f"ring_{int(current_ring):03d}"
        condition_dir.mkdir(parents=True, exist_ok=True)
        input_row = row_by_prefix[int(prefix_id)]
        condition_result = _single_condition_result(
            result,
            input_row,
            success_row_by_input.get(input_row),
            prefix_id=int(prefix_id),
            current_ring=int(current_ring),
        )
        condition_stages = _condition_stage_records(process_row)
        condition_summary = {
            "prefix_id": int(prefix_id),
            "current_ring": int(current_ring),
            "final_success": bool(process_row.get("final_success", False)),
            "fail_stage": str(process_row.get("fail_stage") or "none"),
            "last_completed_ring": int(process_row.get("last_completed_ring", current_ring - 1)),
            "failed_ring": process_row.get("failed_ring"),
            "reached_target": bool(process_row.get("reached_target", False)),
            "stages_run": condition_stages,
            "process": process_row,
        }
        save_json(condition_summary, condition_dir / "summary.json")
        if save_process_csv:
            save_process_records_csv({int(prefix_id): process_row}, condition_dir / "process_record.csv")
        torch.save(
            {
                "prefix_id": int(prefix_id),
                "current_ring": int(current_ring),
                "result": condition_result,
                "batch_stats": batch_stats,
                "process_record": process_row,
                "stage_records": condition_stages,
                "settings": _jsonable(settings),
            },
            condition_dir / "result.pt",
        )


def _prefix_id_to_row_map_from_ids(process: Dict[int, Dict[str, Any]]) -> Dict[int, int]:
    return {int(prefix_id): row for row, prefix_id in enumerate(process.keys())}


def build_batch_summary(
    *,
    batch_index: int,
    batch_prefix_ids: List[int],
    target_ring_count: int,
    last_completed_ring: int,
    condition_status: Dict[int, Dict[str, Any]],
    batch_complete: bool,
    ended_all_failed: bool,
    assembly_elapsed_sec: float,
    rings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    statuses = condition_status
    reached = sorted(
        int(prefix_id) for prefix_id, status in statuses.items()
        if bool(status.get("reached_target", False))
    )
    failed = {
        str(prefix_id): {
            "failed_ring": status.get("failed_ring"),
            "fail_stage": status.get("fail_stage"),
            "last_completed_ring": status.get("last_completed_ring", 1),
        }
        for prefix_id, status in statuses.items()
        if status.get("failed_ring") is not None
    }
    return {
        "batch_index": int(batch_index),
        "initial_count": len(batch_prefix_ids),
        "prefix_ids": [int(v) for v in batch_prefix_ids],
        "target_ring_count": int(target_ring_count),
        "last_completed_ring": int(last_completed_ring),
        "reached_target_prefix_ids": reached,
        "failed_conditions": failed,
        "batch_complete": bool(batch_complete),
        "ended_all_failed": bool(ended_all_failed),
        "assembly_elapsed_sec": float(assembly_elapsed_sec),
        "rings": rings,
    }
