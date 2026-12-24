from __future__ import annotations

import time
import torch
import traditional_setup as traditional
from AOCTO_moead.a13.apply import _representative_to_a13_decision, apply_a13_representatives_to_state
from AOCTO_moead.a13.prefix import build_a13_prefix_contexts_from_state
from AOCTO_moead.a2.apply import _representative_to_a2_decision, apply_a2_representatives_to_state
from AOCTO_moead.a2.prefix import build_a2_prefix_contexts_from_state
from AOCTO_moead.b12.apply import _representative_to_b12_decision, apply_b12_representatives_to_state
from AOCTO_moead.b12.prefix import build_b12_prefix_contexts_from_state
from AOCTO_moead.k.apply import _representative_to_k_decision, apply_k_representatives_to_state
from AOCTO_moead.k.prefix import build_k_prefix_pool_from_state
from AOCTO_moead.records import build_moead_trace_shell, save_stage_pareto_front_csv
from AOCTO_moead.state import (
    A13AdapterResult,
    A2AdapterResult,
    B12AdapterResult,
    KAdapterResult,
    StageState,
    _seed_available_count,
    _slice_prefix_states,
    _validate_seed_batch,
    make_initial_stage_state,
)
from AOCTO_moead.a13.optimizer import MOEADA13Optimizer
from AOCTO_moead.a13.optimizer import choose_a13_representative
from AOCTO_moead.a2.optimizer import MOEADA2Optimizer
from AOCTO_moead.a2.objectives import A2PrefixEvalConfig
from AOCTO_moead.a2.optimizer import choose_a2_representative
from traditional.common import AssemblyResult, _empty_result
from AOCTO_moead.traditional_seeds import TraditionalSeedContainer
from AOCTO_moead.b12.optimizer import MOEADB12Optimizer
from AOCTO_moead.b12.optimizer import choose_b12_representative
from AOCTO_moead.k.optimizer import (
    KMOEADPrefixBatchConfig,
    MOEADKPrefixBatchOptimizer,
    choose_k_representative,
)
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def optimize_a2_stage(
    state: StageState,
    *,
    cfg,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[torch.Tensor] = None,
    a2_optimizer: Optional[Any] = None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    situation: str = "situation1",
    debug: bool = False,
    timing_profile: Optional[Dict[str, float]] = None,
    enable_profile_output: Optional[bool] = None,
) -> A2AdapterResult:
    """Run the A2 optimizer on the shared state and apply representative solutions."""

    contexts = build_a2_prefix_contexts_from_state(
        state,
        seed_batch=seed_batch,
        traditional_pool_batch=traditional_pool_batch,
        h1=h1,
        h2=h2,
    )
    seed = _validate_seed_batch(seed_batch, stage="A2", n_active=state.n_active, dim=3)
    if a2_optimizer is None:
        if MOEADA2Optimizer is None or A2PrefixEvalConfig is None:
            raise ImportError("MOEADA2Optimizer is unavailable; pass an a2_optimizer or check AOCTO_moead.a2.optimizer.")
        a2_optimizer = MOEADA2Optimizer(
            cfg,
            eval_cfg=A2PrefixEvalConfig(h1=h1, h2=h2, h3=h3),
            device=state.device,
            dtype=state.dtype,
            debug=debug,
        )

    out_by_idx = a2_optimizer.optimize(
        contexts,
        final_select_weights_batch=state.a2_final_select_weights_batch,
        previous_ring_offset_factor_batch=state.previous_ring_offset_factor_batch,
    )
    representatives: List[Optional[Dict[str, Any]]] = []
    for i in range(state.n_active):
        item = out_by_idx.get(i, {})
        reps = item.get("representatives", {})
        if choose_a2_representative is None:
            rep = reps.get("preference_best") if isinstance(reps, dict) else None
        else:
            rep = choose_a2_representative(reps) if isinstance(reps, dict) else None
        representatives.append(rep)

    enable_a2_profile = bool(getattr(getattr(a2_optimizer, "moead_cfg", None), "enable_profile", False))
    if enable_profile_output is not None:
        enable_a2_profile = bool(enable_profile_output)
    t_update0 = time.perf_counter() if (timing_profile is not None or enable_a2_profile) else 0.0
    result = apply_a2_representatives_to_state(
        state,
        representatives,
        cfg=cfg,
        h1=h1,
        h2=h2,
        h3=h3,
        situation=situation,
        debug=debug,
    )
    whole_ring_update_time = 0.0
    if timing_profile is not None or enable_a2_profile:
        whole_ring_update_time = float(time.perf_counter() - t_update0)
    if timing_profile is not None:
        timing_profile["whole_ring_update_time"] = whole_ring_update_time
    if enable_a2_profile:
        print(f"[A2 PROFILE] whole_ring_update={whole_ring_update_time:.3f}s", flush=True)
    result.optimizer_output = out_by_idx
    result.traditional_seed_batch = seed
    result.stats["a2_optimizer_success"] = sum(1 for rep in representatives if rep is not None)
    result.stats["a2_traditional_seed_available"] = _seed_available_count(seed)
    return result


def optimize_a13_stage(
    state: StageState,
    *,
    cfg,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[Dict[str, torch.Tensor]] = None,
    a13_optimizer: Optional[Any] = None,
    predictor_vertical=None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> A13AdapterResult:
    """Run the A13 optimizer on the post-A2 shared state and apply representatives."""

    seed = _validate_seed_batch(seed_batch, stage="A13", n_active=state.n_active, dim=6)
    contexts = build_a13_prefix_contexts_from_state(
        state,
        seed_batch=seed,
        traditional_pool_batch=traditional_pool_batch,
    )
    if a13_optimizer is None:
        if MOEADA13Optimizer is None:
            raise ImportError("MOEADA13Optimizer is unavailable; pass an a13_optimizer or check AOCTO_moead.a13.optimizer.")
        a13_optimizer = MOEADA13Optimizer(
            cfg,
            device=state.device,
            dtype=state.dtype,
            predictor_vertical=predictor_vertical,
            debug=debug,
        )

    out_by_idx = a13_optimizer.optimize(
        contexts,
        final_select_weights_batch=state.a13_b12_k_final_select_weights_batch,
        previous_ring_offset_factor_batch=state.previous_ring_offset_factor_batch,
    )
    representatives: List[Optional[Dict[str, Any]]] = []
    for i in range(state.n_active):
        item = out_by_idx.get(i, {})
        reps = item.get("representatives", {})
        if choose_a13_representative is None:
            rep = reps.get("preference_best") if isinstance(reps, dict) else None
        else:
            rep = choose_a13_representative(reps) if isinstance(reps, dict) else None
        representatives.append(rep)

    result = apply_a13_representatives_to_state(
        state,
        representatives,
        cfg=cfg,
        predictor_vertical=predictor_vertical,
        h1=h1,
        h2=h2,
        h3=h3,
        debug=debug,
    )
    result.optimizer_output = out_by_idx
    result.traditional_seed_batch = seed
    result.stats["a13_optimizer_success"] = sum(1 for rep in representatives if rep is not None)
    result.stats["a13_traditional_seed_available"] = _seed_available_count(seed)
    return result


def optimize_b12_stage(
    state: StageState,
    *,
    cfg,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[Dict[str, torch.Tensor]] = None,
    b12_optimizer: Optional[Any] = None,
    predictor_vertical=None,
    predictor_inclined=None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> B12AdapterResult:
    """Run the B12 optimizer on the post-A13 shared state and apply representatives."""

    seed = _validate_seed_batch(seed_batch, stage="B12", n_active=state.n_active, dim=6)
    contexts = build_b12_prefix_contexts_from_state(
        state,
        seed_batch=seed,
        traditional_pool_batch=traditional_pool_batch,
    )
    if b12_optimizer is None:
        if MOEADB12Optimizer is None:
            raise ImportError("MOEADB12Optimizer is unavailable; pass a b12_optimizer or check AOCTO_moead.b12.optimizer.")
        b12_optimizer = MOEADB12Optimizer(
            cfg,
            device=state.device,
            dtype=state.dtype,
            predictor_vertical=predictor_vertical,
            predictor_inclined=predictor_inclined,
            debug=debug,
        )

    out_by_idx = b12_optimizer.optimize(
        contexts,
        final_select_weights_batch=state.a13_b12_k_final_select_weights_batch,
        previous_ring_offset_factor_batch=state.previous_ring_offset_factor_batch,
    )
    representatives: List[Optional[Dict[str, Any]]] = []
    for i in range(state.n_active):
        item = out_by_idx.get(i, {})
        reps = item.get("representatives", {})
        if choose_b12_representative is None:
            rep = reps.get("preference_best") if isinstance(reps, dict) else None
        else:
            rep = choose_b12_representative(reps) if isinstance(reps, dict) else None
        representatives.append(rep)

    result = apply_b12_representatives_to_state(
        state,
        representatives,
        cfg=cfg,
        predictor_vertical=predictor_vertical,
        h1=h1,
        h2=h2,
        h3=h3,
        debug=debug,
    )
    result.optimizer_output = out_by_idx
    result.traditional_seed_batch = seed
    result.stats["b12_optimizer_success"] = sum(1 for rep in representatives if rep is not None)
    result.stats["b12_traditional_seed_available"] = _seed_available_count(seed)
    return result


def optimize_k_stage(
    state: StageState,
    *,
    cfg,
    seed_batch: Optional[torch.Tensor] = None,
    traditional_pool_batch: Optional[torch.Tensor] = None,
    k_optimizer: Optional[Any] = None,
    predictor_inclined=None,
    h1: int = 2,
    h2: int = 3,
    h3: int = 4,
    debug: bool = False,
) -> KAdapterResult:
    """Run the K optimizer on the post-B12 shared state and apply representatives."""

    k_prefix_pool = build_k_prefix_pool_from_state(state, h1=h1)
    seed = _validate_seed_batch(seed_batch, stage="K", n_active=state.n_active, dim=3)
    if k_optimizer is None:
        if MOEADKPrefixBatchOptimizer is None or KMOEADPrefixBatchConfig is None:
            raise ImportError("K optimizer is unavailable; pass a k_optimizer or add K MOEA/D modules.")
        k_cfg = KMOEADPrefixBatchConfig(h1=h1, h2=h2, h3=h3)
        k_optimizer = MOEADKPrefixBatchOptimizer(
            cfg,
            k_cfg,
            device=state.device,
            dtype=state.dtype,
            predictor_inclined=predictor_inclined,
            debug=debug,
        )

    out_by_idx = k_optimizer.optimize_prefix_pool(
        k_prefix_pool,
        final_select_weights_batch=state.a13_b12_k_final_select_weights_batch,
        previous_ring_offset_factor_batch=state.previous_ring_offset_factor_batch,
        seed_batch=seed,
        traditional_pool_batch=traditional_pool_batch,
    )
    representatives: List[Optional[Dict[str, Any]]] = []
    for i in range(state.n_active):
        item = out_by_idx.get(i, {})
        reps = item.get("representatives", {})
        if choose_k_representative is None:
            rep = reps.get("preference_best") if isinstance(reps, dict) else None
        else:
            rep = choose_k_representative(reps) if isinstance(reps, dict) else None
        representatives.append(rep)

    result = apply_k_representatives_to_state(
        state,
        representatives,
        cfg=cfg,
        k_prefix_pool=k_prefix_pool,
        predictor_inclined=predictor_inclined,
        h1=h1,
        h2=h2,
        h3=h3,
        debug=debug,
    )
    result.optimizer_output = out_by_idx
    result.traditional_seed_batch = seed
    result.stats["k_optimizer_success"] = sum(1 for rep in representatives if rep is not None)
    result.stats["k_traditional_seed_available"] = _seed_available_count(seed)
    return result


def _mark_stage(
    process: Dict[int, Dict[str, Any]],
    source_idx: torch.Tensor,
    stage: str,
    success_mask: torch.Tensor,
    *,
    display_source_idx: Optional[torch.Tensor] = None,
) -> None:
    src_tensor = source_idx if display_source_idx is None else display_source_idx
    src = src_tensor.detach().cpu().tolist()
    ok = success_mask.detach().cpu().tolist()
    for prefix_id, is_ok in zip(src, ok):
        row = process[int(prefix_id)]
        row[f"{stage}_success"] = bool(is_ok)
        row[f"{stage}_failed"] = not bool(is_ok)
        if not bool(is_ok) and row["fail_stage"] == "":
            row["fail_stage"] = stage


def _record_a2_solutions(
    process: Dict[int, Dict[str, Any]],
    state_after_a2,
    prefix_id_batch: torch.Tensor,
) -> None:
    if state_after_a2 is None or state_after_a2.n_active == 0:
        return
    a2_err = state_after_a2.stage_forced_err.get("a2")
    if not isinstance(a2_err, torch.Tensor):
        return
    source = state_after_a2.source_prefix_indices.to(device=prefix_id_batch.device, dtype=torch.long)
    prefix_ids = prefix_id_batch[source].detach().cpu().tolist()
    err_cpu = a2_err.detach().cpu()
    for row_i, prefix_id in enumerate(prefix_ids):
        row = process.get(int(prefix_id))
        if row is None:
            continue
        row["a2_dx"] = float(err_cpu[row_i, 0].item())
        row["a2_dy"] = float(err_cpu[row_i, 1].item())
        row["a2_dtheta_rad"] = float(err_cpu[row_i, 2].item())
        row["a2_dtheta_deg"] = float(torch.rad2deg(err_cpu[row_i, 2]).item())


def _stage_record(
    stage: str,
    source_idx: torch.Tensor,
    success_mask: torch.Tensor,
    *,
    chunk_label: Optional[str] = None,
    display_source_idx: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    n_in = int(source_idx.numel())
    n_ok = int(success_mask.sum().item())
    rec = {"stage": stage, "n_in": n_in, "n_success": n_ok, "n_failed": n_in - n_ok}
    if chunk_label is not None:
        rec["chunk"] = chunk_label
    if display_source_idx is not None:
        rec["prefix_ids"] = [int(x) for x in display_source_idx.detach().cpu().tolist()]
    return rec


def _archive_counts(optimizer_output: Dict[int, Dict[str, Any]], n: int) -> List[int]:
    return [len(optimizer_output.get(i, {}).get("archive", [])) for i in range(int(n))]


def _timed_traditional_seed(detailed_timing: bool, stage: str, build_fn) -> Any:
    if not detailed_timing:
        return build_fn()
    t0 = time.perf_counter()
    result = build_fn()
    elapsed = time.perf_counter() - t0
    print(f"[TRADITIONAL PROFILE] {stage} time={elapsed:.3f}s", flush=True)
    return result


def _timed_moead_stage(detailed_timing: bool, stage: str, run_fn) -> Any:
    if not detailed_timing:
        return run_fn()
    t0 = time.perf_counter()
    result = run_fn()
    elapsed = time.perf_counter() - t0
    print(f"[MOEAD OPTIMIZE PROFILE] {stage} time={elapsed:.3f}s", flush=True)
    return result


def _print_stage_chunks(
    stage: str,
    source_idx: torch.Tensor,
    success_mask: torch.Tensor,
    total_n: int,
    *,
    display_source_idx: Optional[torch.Tensor] = None,
    chunk_label: Optional[str] = None,
) -> None:
    n = int(source_idx.numel())
    src_tensor = source_idx if display_source_idx is None else display_source_idx
    src = src_tensor.detach().cpu().tolist()
    ok = int(success_mask.sum().item())
    label = chunk_label if chunk_label is not None else f"prefix 0:{n}/{total_n}"
    print(
        f"[MOEAD METHOD] {label} original={src} "
        f"{stage.upper()} ok={ok} fail={n - ok} in={n}",
        flush=True,
    )


def _print_count_chunks(
    stage: str,
    source_idx: torch.Tensor,
    counts: List[int],
    *,
    display_source_idx: Optional[torch.Tensor] = None,
    chunk_label: Optional[str] = None,
) -> None:
    src_tensor = source_idx if display_source_idx is None else display_source_idx
    src = src_tensor.detach().cpu().tolist()
    pairs = [{"prefix": int(p), "count": int(c)} for p, c in zip(src, counts)]
    label = "" if chunk_label is None else f" {chunk_label}"
    print(f"[MOEAD COUNTS]{label} {stage.upper()} {pairs}", flush=True)


def _seed_representatives(seed_batch: Optional[torch.Tensor]) -> List[Optional[Dict[str, Any]]]:
    if seed_batch is None:
        return []
    seed = seed_batch.detach()
    reps: List[Optional[Dict[str, Any]]] = []
    for i in range(int(seed.shape[0])):
        row = seed[i]
        if row.ndim == 1:
            row = row.reshape(1, -1)
        finite = torch.isfinite(row).all(dim=1)
        if bool(finite.any().item()):
            reps.append({"x": row[torch.nonzero(finite, as_tuple=False).flatten()[0]].clone()})
        else:
            reps.append(None)
    return reps


def _k_seed_representatives(seed_batch: Optional[torch.Tensor]) -> List[Optional[Dict[str, Any]]]:
    if seed_batch is None:
        return []
    seed = seed_batch.detach()
    reps: List[Optional[Dict[str, Any]]] = []
    for i in range(int(seed.shape[0])):
        row = seed[i]
        if row.ndim == 1:
            row = row.reshape(1, -1)
        finite = torch.isfinite(row).all(dim=1)
        if bool(finite.any().item()):
            cand = row[torch.nonzero(finite, as_tuple=False).flatten()[0]]
            reps.append(
                {
                    "dx_k": float(cand[0].item()),
                    "dy_k": float(cand[1].item()),
                    "dtheta_k": float(cand[2].item()),
                }
            )
        else:
            reps.append(None)
    return reps


def _selected_seed_flags(
    seed_batch: Optional[torch.Tensor],
    representatives: List[Optional[Dict[str, Any]]],
    converter,
    *,
    device,
    dtype,
) -> List[bool]:
    if seed_batch is None:
        return []
    flags: List[bool] = []
    seed = seed_batch.detach().to(device=device, dtype=dtype)
    for i in range(int(seed.shape[0])):
        rep = representatives[i] if i < len(representatives) else None
        row = seed[i]
        if row.ndim == 1:
            row = row.reshape(1, -1)
        finite = torch.isfinite(row).all(dim=1)
        if rep is None or not bool(finite.any().item()):
            flags.append(False)
            continue
        try:
            chosen = converter(rep, device=device, dtype=dtype)
        except Exception:
            flags.append(False)
            continue
        flags.append(any(bool(torch.allclose(chosen, cand, rtol=1e-6, atol=1e-6)) for cand in row[finite]))
    return flags


def _print_offset_chunks(
    stage: str,
    source_idx: torch.Tensor,
    seed_batch: Optional[torch.Tensor],
    feasible_mask: Optional[torch.Tensor],
    selected_flags: List[bool],
    *,
    display_source_idx: Optional[torch.Tensor] = None,
    chunk_label: Optional[str] = None,
) -> None:
    if seed_batch is None or feasible_mask is None:
        return
    src_tensor = source_idx if display_source_idx is None else display_source_idx
    src = src_tensor.detach().cpu().tolist()
    feasible_tensor = feasible_mask.detach()
    if feasible_tensor.ndim > 1:
        feasible_tensor = feasible_tensor.any(dim=1)
    feasible = feasible_tensor.cpu().tolist()
    rows = []
    for local_i, prefix_id in enumerate(src):
        selected = selected_flags[local_i] if local_i < len(selected_flags) else False
        rows.append(
            {
                "prefix": int(prefix_id),
                "feasible": int(bool(feasible[local_i])),
                "selected": int(bool(selected)),
            }
        )
    label = "" if chunk_label is None else f" {chunk_label}"
    print(f"[MOEAD OFFSET]{label} {stage.upper()} {rows}", flush=True)


def _merge_int_stats(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for key, val in src.items():
        if isinstance(val, bool):
            dst[key] = int(dst.get(key, 0)) + int(val)
        elif isinstance(val, int):
            dst[key] = int(dst.get(key, 0)) + int(val)
        elif isinstance(val, float) and float(val).is_integer():
            dst[key] = int(dst.get(key, 0)) + int(val)


def _cat_optional(values: List[torch.Tensor], *, shape: Tuple[int, ...], device, dtype) -> torch.Tensor:
    if not values:
        return torch.empty(shape, device=device, dtype=dtype)
    return torch.cat(values, dim=0).contiguous()


def _cat_trace_chunks(
    chunks: List[Dict[str, Any]],
    row_counts: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if not chunks:
        return {}
    if row_counts is None:
        row_counts = [
            int(chunk["prefix_id"].shape[0])
            if isinstance(chunk.get("prefix_id"), torch.Tensor)
            else 0
            for chunk in chunks
        ]
    out: Dict[str, Any] = {}
    keys = set().union(*(chunk.keys() for chunk in chunks))
    for key in keys:
        vals = [chunk.get(key) for chunk in chunks]
        tensor_sample = next((v for v in vals if isinstance(v, torch.Tensor) and v.ndim > 0), None)
        dict_sample = next((v for v in vals if isinstance(v, dict)), None)
        if tensor_sample is not None and all(v is None or isinstance(v, torch.Tensor) for v in vals):
            filled = []
            for value, count in zip(vals, row_counts):
                if isinstance(value, torch.Tensor):
                    filled.append(value)
                else:
                    if tensor_sample.dtype == torch.bool:
                        fill_value = False
                    elif tensor_sample.dtype.is_floating_point:
                        fill_value = float("nan")
                    else:
                        fill_value = -1
                    filled.append(
                        torch.full(
                            (count, *tensor_sample.shape[1:]),
                            fill_value,
                            device=tensor_sample.device,
                            dtype=tensor_sample.dtype,
                        )
                    )
            out[key] = torch.cat(filled, dim=0).contiguous()
        elif (
            key == "multi_standards_after_a2_batch"
            and dict_sample is not None
            and all(v is None or isinstance(v, dict) for v in vals)
        ):
            out[key] = _cat_trace_chunks(
                [v if isinstance(v, dict) else {} for v in vals],
                row_counts,
            )
        elif key in {"fail_stage_names", "framework_stage"}:
            out[key] = vals[0]
    return out


@torch.no_grad()
def _run_staged_moead_single_chunk(
    prefix_states,
    cfg,
    *,
    detailed_timing: bool,
    save_pareto: bool,
    pareto_dir_name: str,
    degrees: Dict[str, torch.Tensor],
    standards: Dict[str, torch.Tensor],
    traditional_seed_container: Optional[TraditionalSeedContainer],
    a2_optimizer,
    a13_optimizer,
    b12_optimizer,
    k_optimizer,
    predictor_vertical,
    predictor_inclined,
    device: torch.device,
    dtype: torch.dtype,
    target_ring: int,
    chunk_label: Optional[str] = None,
    pareto_front_root: Optional[Path] = None,
) -> Tuple[AssemblyResult, List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    state0 = make_initial_stage_state(
        prefix_states,
        degrees=degrees,
        standards=standards,
        target_ring=target_ring,
        device=device,
        dtype=dtype,
    )
    n_input = state0.n_active
    prefix_id_batch = getattr(prefix_states, "prefix_id_batch", torch.arange(n_input, device=device, dtype=torch.long))
    prefix_id_batch = prefix_id_batch.to(device=device, dtype=torch.long).contiguous()
    stats: Dict[str, int] = {
        "input_prefix_states": int(n_input),
        "framework_stage": 1,
        "target_ring": int(target_ring),
    }
    process = {
        int(prefix_id_batch[i].detach().cpu().item()): {
            "prefix_id": int(prefix_id_batch[i].detach().cpu().item()),
            "final_success": False,
            "fail_stage": "",
            "a2_success": False,
            "a2_failed": False,
            "a13_success": False,
            "a13_failed": False,
            "b12_success": False,
            "b12_failed": False,
            "k_success": False,
            "k_failed": False,
        }
        for i in range(n_input)
    }
    stage_records: List[Dict[str, Any]] = []
    label = chunk_label or f"prefix 0:{n_input}/{n_input}"

    a2_seed_batch = (
        None
        if traditional_seed_container is None
        else traditional_seed_container.build_a2_seed(state0)
    )
    a2_pool_batch = None if traditional_seed_container is None else traditional_seed_container.last_feasible_pools.get("a2")
    a2 = _timed_moead_stage(detailed_timing,
        "A2",
        lambda: optimize_a2_stage(
            state0,
            cfg=cfg,
            seed_batch=a2_seed_batch,
            traditional_pool_batch=a2_pool_batch,
            a2_optimizer=a2_optimizer,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            situation=traditional.SITUATION,
            debug=traditional.DEBUG,
            timing_profile=None,
            enable_profile_output=bool(detailed_timing),
        ),
    )
    stats.update(a2.stats)
    a2_display = prefix_id_batch[state0.source_prefix_indices]
    _mark_stage(process, state0.source_prefix_indices, "a2", a2.success_mask, display_source_idx=a2_display)
    stage_records.append(_stage_record("a2", state0.source_prefix_indices, a2.success_mask, chunk_label=label, display_source_idx=a2_display))
    _print_stage_chunks("a2", state0.source_prefix_indices, a2.success_mask, n_input, display_source_idx=a2_display, chunk_label=label)
    _print_count_chunks(
        "a2",
        state0.source_prefix_indices,
        _archive_counts(a2.optimizer_output, state0.n_active),
        display_source_idx=a2_display,
        chunk_label=label,
    )
    _record_a2_solutions(process, a2.state_after_a2, prefix_id_batch)
    if save_pareto and pareto_front_root is not None:
        save_stage_pareto_front_csv(
            "a2", a2.optimizer_output, state0.source_prefix_indices, a2_display,
            pareto_front_root, target_ring=target_ring, pareto_dir_name=pareto_dir_name,
        )
    if a2.traditional_seed_batch is not None:
        a2_seed_eval = apply_a2_representatives_to_state(
            state0,
            _seed_representatives(a2.traditional_seed_batch),
            cfg=cfg,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            situation=traditional.SITUATION,
            debug=False,
        )
        _print_offset_chunks(
            "a2",
            state0.source_prefix_indices,
            a2.traditional_seed_batch,
            a2_seed_eval.success_mask,
            _selected_seed_flags(
                a2.traditional_seed_batch,
                a2.representatives,
                _representative_to_a2_decision,
                device=device,
                dtype=dtype,
            ),
            display_source_idx=a2_display,
            chunk_label=label,
        )
    if a2.state_after_a2 is None or a2.state_after_a2.n_active == 0:
        return _empty_result(device, dtype, n_input, stats), stage_records, process

    current_state = a2.state_after_a2
    a13_seed_batch = (
        None
        if traditional_seed_container is None
        else _timed_traditional_seed(detailed_timing, "A13", lambda: traditional_seed_container.build_a13_seed(current_state))
    )
    a13_pool_batch = None if traditional_seed_container is None else traditional_seed_container.last_feasible_pools.get("a13")
    a13 = _timed_moead_stage(detailed_timing,
        "A13",
        lambda: optimize_a13_stage(
            current_state,
            cfg=cfg,
            seed_batch=a13_seed_batch,
            traditional_pool_batch=a13_pool_batch,
            a13_optimizer=a13_optimizer,
            predictor_vertical=predictor_vertical,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=traditional.DEBUG,
        ),
    )
    stats.update(a13.stats)
    a13_display = prefix_id_batch[current_state.source_prefix_indices]
    _mark_stage(process, current_state.source_prefix_indices, "a13", a13.success_mask, display_source_idx=a13_display)
    stage_records.append(_stage_record("a13", current_state.source_prefix_indices, a13.success_mask, chunk_label=label, display_source_idx=a13_display))
    _print_stage_chunks("a13", current_state.source_prefix_indices, a13.success_mask, n_input, display_source_idx=a13_display, chunk_label=label)
    _print_count_chunks(
        "a13",
        current_state.source_prefix_indices,
        _archive_counts(a13.optimizer_output, current_state.n_active),
        display_source_idx=a13_display,
        chunk_label=label,
    )
    if save_pareto and pareto_front_root is not None:
        save_stage_pareto_front_csv(
            "a13", a13.optimizer_output, current_state.source_prefix_indices, a13_display,
            pareto_front_root, target_ring=target_ring, pareto_dir_name=pareto_dir_name,
        )
    if a13.traditional_seed_batch is not None:
        a13_seed_eval = apply_a13_representatives_to_state(
            current_state,
            _seed_representatives(a13.traditional_seed_batch),
            cfg=cfg,
            predictor_vertical=predictor_vertical,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=False,
        )
        _print_offset_chunks(
            "a13",
            current_state.source_prefix_indices,
            a13.traditional_seed_batch,
            a13_seed_eval.success_mask,
            _selected_seed_flags(
                a13.traditional_seed_batch,
                a13.representatives,
                _representative_to_a13_decision,
                device=device,
                dtype=dtype,
            ),
            display_source_idx=a13_display,
            chunk_label=label,
        )
    if a13.state_after_a13 is None or a13.state_after_a13.n_active == 0:
        return _empty_result(device, dtype, n_input, stats), stage_records, process

    current_state = a13.state_after_a13
    b12_seed_batch = (
        None
        if traditional_seed_container is None
        else _timed_traditional_seed(detailed_timing, "B12", lambda: traditional_seed_container.build_b12_seed(current_state))
    )
    b12_pool_batch = None if traditional_seed_container is None else traditional_seed_container.last_feasible_pools.get("b12")
    b12 = _timed_moead_stage(detailed_timing,
        "B12",
        lambda: optimize_b12_stage(
            current_state,
            cfg=cfg,
            seed_batch=b12_seed_batch,
            traditional_pool_batch=b12_pool_batch,
            b12_optimizer=b12_optimizer,
            predictor_vertical=predictor_vertical,
            predictor_inclined=predictor_inclined,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=traditional.DEBUG,
        ),
    )
    stats.update(b12.stats)
    b12_display = prefix_id_batch[current_state.source_prefix_indices]
    _mark_stage(process, current_state.source_prefix_indices, "b12", b12.success_mask, display_source_idx=b12_display)
    stage_records.append(_stage_record("b12", current_state.source_prefix_indices, b12.success_mask, chunk_label=label, display_source_idx=b12_display))
    _print_stage_chunks("b12", current_state.source_prefix_indices, b12.success_mask, n_input, display_source_idx=b12_display, chunk_label=label)
    _print_count_chunks(
        "b12",
        current_state.source_prefix_indices,
        _archive_counts(b12.optimizer_output, current_state.n_active),
        display_source_idx=b12_display,
        chunk_label=label,
    )
    if save_pareto and pareto_front_root is not None:
        save_stage_pareto_front_csv(
            "b12", b12.optimizer_output, current_state.source_prefix_indices, b12_display,
            pareto_front_root, target_ring=target_ring, pareto_dir_name=pareto_dir_name,
        )
    if b12.traditional_seed_batch is not None:
        b12_seed_eval = apply_b12_representatives_to_state(
            current_state,
            _seed_representatives(b12.traditional_seed_batch),
            cfg=cfg,
            predictor_vertical=predictor_vertical,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=False,
        )
        _print_offset_chunks(
            "b12",
            current_state.source_prefix_indices,
            b12.traditional_seed_batch,
            b12_seed_eval.success_mask,
            _selected_seed_flags(
                b12.traditional_seed_batch,
                b12.representatives,
                _representative_to_b12_decision,
                device=device,
                dtype=dtype,
            ),
            display_source_idx=b12_display,
            chunk_label=label,
        )
    if b12.state_after_b12 is None or b12.state_after_b12.n_active == 0:
        return _empty_result(device, dtype, n_input, stats), stage_records, process

    current_state = b12.state_after_b12
    k_seed_batch = (
        None
        if traditional_seed_container is None
        else _timed_traditional_seed(detailed_timing, "K", lambda: traditional_seed_container.build_k_seed(current_state))
    )
    k_pool_batch = None if traditional_seed_container is None else traditional_seed_container.last_feasible_pools.get("k")
    k = _timed_moead_stage(detailed_timing,
        "K",
        lambda: optimize_k_stage(
            current_state,
            cfg=cfg,
            seed_batch=k_seed_batch,
            traditional_pool_batch=k_pool_batch,
            k_optimizer=k_optimizer,
            predictor_inclined=predictor_inclined,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=traditional.DEBUG,
        ),
    )
    stats.update(k.stats)
    k_display = prefix_id_batch[current_state.source_prefix_indices]
    _mark_stage(process, current_state.source_prefix_indices, "k", k.success_mask, display_source_idx=k_display)
    stage_records.append(_stage_record("k", current_state.source_prefix_indices, k.success_mask, chunk_label=label, display_source_idx=k_display))
    _print_stage_chunks("k", current_state.source_prefix_indices, k.success_mask, n_input, display_source_idx=k_display, chunk_label=label)
    _print_count_chunks(
        "k",
        current_state.source_prefix_indices,
        _archive_counts(k.optimizer_output, current_state.n_active),
        display_source_idx=k_display,
        chunk_label=label,
    )
    if save_pareto and pareto_front_root is not None:
        save_stage_pareto_front_csv(
            "k", k.optimizer_output, current_state.source_prefix_indices, k_display,
            pareto_front_root, target_ring=target_ring, pareto_dir_name=pareto_dir_name,
        )
    if k.traditional_seed_batch is not None:
        k_prefix_pool = k.k_prefix_pool or build_k_prefix_pool_from_state(
            current_state,
            h1=traditional.H1,
        )
        k_seed_eval = apply_k_representatives_to_state(
            current_state,
            _k_seed_representatives(k.traditional_seed_batch),
            cfg=cfg,
            k_prefix_pool=k_prefix_pool,
            predictor_inclined=predictor_inclined,
            h1=traditional.H1,
            h2=traditional.H2,
            h3=traditional.H3,
            debug=False,
        )
        _print_offset_chunks(
            "k",
            current_state.source_prefix_indices,
            k.traditional_seed_batch,
            k_seed_eval.success_mask,
            _selected_seed_flags(
                k.traditional_seed_batch,
                k.representatives,
                _representative_to_k_decision,
                device=device,
                dtype=dtype,
            ),
            display_source_idx=k_display,
            chunk_label=label,
        )
    if k.state_after_k is None or k.state_after_k.n_active == 0:
        return _empty_result(device, dtype, n_input, stats), stage_records, process

    current_state = k.state_after_k
    source = current_state.source_prefix_indices.contiguous()
    original_success_source = prefix_id_batch[source].contiguous()
    for prefix_id in original_success_source.detach().cpu().tolist():
        process[int(prefix_id)]["final_success"] = True
        process[int(prefix_id)]["fail_stage"] = "none"
    stats["successful_original_prefix_indices"] = original_success_source.detach().cpu().tolist()  # type: ignore[assignment]

    empty3 = torch.empty((0, 3), device=device, dtype=dtype)
    empty_i = torch.empty((0,), device=device, dtype=torch.long)
    empty_f = torch.empty((0,), device=device, dtype=dtype)
    trace = build_moead_trace_shell(
        n_input=n_input,
        source=source,
        state_after_final=current_state,
        device=device,
        dtype=dtype,
        stats=stats,
    )
    result = AssemblyResult(
        n_input=n_input,
        n_success=int(source.numel()),
        closure_rate=float(source.numel()) / float(n_input) if n_input > 0 else 0.0,
        source_prefix_indices=source.contiguous(),
        block_d_after_k_batch=current_state.stage_blocks["k"].contiguous(),
        forced_err_a2_batch=current_state.stage_forced_err["a2"].contiguous(),
        forced_err_a1_batch=current_state.stage_forced_err.get("a1", empty3.clone()).contiguous(),
        forced_err_a3_batch=current_state.stage_forced_err.get("a3", empty3.clone()).contiguous(),
        forced_err_b1_batch=current_state.stage_forced_err.get("b1", empty3.clone()).contiguous(),
        forced_err_b2_batch=current_state.stage_forced_err.get("b2", empty3.clone()).contiguous(),
        forced_err_k_batch=current_state.stage_forced_err.get("k", empty3.clone()).contiguous(),
        target_a2_grid_indices=torch.full((current_state.n_active,), -1, device=device, dtype=torch.long),
        target_a1_grid_indices=empty_i.clone(),
        target_a3_grid_indices=empty_i.clone(),
        target_b1_grid_indices=torch.full((current_state.n_active,), -1, device=device, dtype=torch.long),
        target_b2_grid_indices=torch.full((current_state.n_active,), -1, device=device, dtype=torch.long),
        target_k_grid_indices=torch.full((current_state.n_active,), -1, device=device, dtype=torch.long),
        target_k_obj1_batch=current_state.stage_features.get("k", {}).get("target_k_obj1_batch", empty_f.clone()).contiguous(),
        target_k_obj2_batch=current_state.stage_features.get("k", {}).get("target_k_obj2_batch", empty_f.clone()).contiguous(),
        stats=stats,
        trace=trace,
    )
    return result, stage_records, process


@torch.no_grad()
def run_staged_moead(
    prefix_states,
    cfg,
    *,
    detailed_timing: bool = False,
    save_pareto: bool,
    pareto_dir_name: str,
    prefix_chunk_size: int,
    degrees: Dict[str, torch.Tensor],
    standards: Dict[str, torch.Tensor],
    traditional_seed_container: Optional[TraditionalSeedContainer],
    a2_optimizer,
    a13_optimizer,
    b12_optimizer,
    k_optimizer,
    predictor_vertical,
    predictor_inclined,
    device: torch.device,
    dtype: torch.dtype,
    target_ring: int,
    save_dir: Optional[Path] = None,
) -> Tuple[AssemblyResult, List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    n_input = int(prefix_states.block_u_next_batch.shape[0])
    chunk_size = max(1, int(prefix_chunk_size))
    stats: Dict[str, Any] = {
        "input_prefix_states": n_input,
        "framework_stage": 1,
        "pipeline_prefix_chunk_size": chunk_size,
        "target_ring": int(target_ring),
    }
    pareto_front_root = None
    if save_pareto and save_dir is not None:
        pareto_front_root = save_dir

    all_process: Dict[str, Dict[str, Any]] = {}
    stage_records: List[Dict[str, Any]] = []
    trace_chunks: List[Dict[str, Any]] = []
    source_list: List[torch.Tensor] = []
    block_d_k_list: List[torch.Tensor] = []
    err_a2_list: List[torch.Tensor] = []
    err_a1_list: List[torch.Tensor] = []
    err_a3_list: List[torch.Tensor] = []
    err_b1_list: List[torch.Tensor] = []
    err_b2_list: List[torch.Tensor] = []
    err_k_list: List[torch.Tensor] = []
    obj1_list: List[torch.Tensor] = []
    obj2_list: List[torch.Tensor] = []

    for ps in range(0, n_input, chunk_size):
        pe = min(ps + chunk_size, n_input)
        chunk_label = f"prefix {ps}:{pe}/{n_input}"
        print(f"[MOEAD METHOD] {chunk_label} start", flush=True)
        idx = torch.arange(ps, pe, device=device, dtype=torch.long)
        chunk_prefix_states = _slice_prefix_states(prefix_states, idx)
        chunk_result, chunk_records, chunk_process = _run_staged_moead_single_chunk(
            chunk_prefix_states,
            cfg,
            degrees=degrees,
            standards=standards,
            traditional_seed_container=traditional_seed_container,
            a2_optimizer=a2_optimizer,
            a13_optimizer=a13_optimizer,
            b12_optimizer=b12_optimizer,
            k_optimizer=k_optimizer,
            predictor_vertical=predictor_vertical,
            predictor_inclined=predictor_inclined,
            device=device,
            dtype=dtype,
            target_ring=target_ring,
            detailed_timing=detailed_timing, save_pareto=save_pareto,
            pareto_dir_name=pareto_dir_name, chunk_label=chunk_label,
            pareto_front_root=pareto_front_root,
        )
        stage_records.extend(chunk_records)
        all_process.update(chunk_process)
        _merge_int_stats(stats, chunk_result.stats)
        stats["input_prefix_states"] = n_input
        stats["pipeline_prefix_chunk_size"] = chunk_size
        stats["target_ring"] = int(target_ring)

        if chunk_result.n_success > 0:
            source_list.append((chunk_result.source_prefix_indices + ps).contiguous())
            block_d_k_list.append(chunk_result.block_d_after_k_batch.contiguous())
            err_a2_list.append(chunk_result.forced_err_a2_batch.contiguous())
            err_a1_list.append(chunk_result.forced_err_a1_batch.contiguous())
            err_a3_list.append(chunk_result.forced_err_a3_batch.contiguous())
            err_b1_list.append(chunk_result.forced_err_b1_batch.contiguous())
            err_b2_list.append(chunk_result.forced_err_b2_batch.contiguous())
            err_k_list.append(chunk_result.forced_err_k_batch.contiguous())
            obj1_list.append(chunk_result.target_k_obj1_batch.contiguous())
            obj2_list.append(chunk_result.target_k_obj2_batch.contiguous())

        if isinstance(chunk_result.trace, dict):
            chunk_trace = dict(chunk_result.trace)
            for key in ("prefix_id", "successful_prefix_indices"):
                val = chunk_trace.get(key)
                if isinstance(val, torch.Tensor):
                    chunk_trace[key] = (val + ps).contiguous()
            trace_chunks.append(chunk_trace)

        print(
            f"[MOEAD METHOD] {chunk_label} summary K={chunk_result.n_success} "
            f"total_success={sum(int(x.shape[0]) for x in source_list)}/{n_input}",
            flush=True,
        )

    empty3 = torch.empty((0, 3), device=device, dtype=dtype)
    empty_i = torch.empty((0,), device=device, dtype=torch.long)
    empty_f = torch.empty((0,), device=device, dtype=dtype)
    source = _cat_optional(source_list, shape=(0,), device=device, dtype=torch.long)
    trace = _cat_trace_chunks(trace_chunks)
    if not trace:
        trace = _empty_result(device, dtype, n_input, stats).trace
    trace["successful_prefix_indices"] = source.contiguous()
    trace["fail_stage_names"] = ["none", "a2", "a13", "b12", "k"]
    trace["framework_stage"] = "chunked_moead"

    result = AssemblyResult(
        n_input=n_input,
        n_success=int(source.numel()),
        closure_rate=float(source.numel()) / float(n_input) if n_input > 0 else 0.0,
        source_prefix_indices=source.contiguous(),
        block_d_after_k_batch=_cat_optional(block_d_k_list, shape=(0, 16, 3), device=device, dtype=dtype),
        forced_err_a2_batch=_cat_optional(err_a2_list, shape=(0, 3), device=device, dtype=dtype),
        forced_err_a1_batch=_cat_optional(err_a1_list, shape=(0, 3), device=device, dtype=dtype),
        forced_err_a3_batch=_cat_optional(err_a3_list, shape=(0, 3), device=device, dtype=dtype),
        forced_err_b1_batch=_cat_optional(err_b1_list, shape=(0, 3), device=device, dtype=dtype),
        forced_err_b2_batch=_cat_optional(err_b2_list, shape=(0, 3), device=device, dtype=dtype),
        forced_err_k_batch=_cat_optional(err_k_list, shape=(0, 3), device=device, dtype=dtype),
        target_a2_grid_indices=torch.full((int(source.numel()),), -1, device=device, dtype=torch.long),
        target_a1_grid_indices=empty_i.clone(),
        target_a3_grid_indices=empty_i.clone(),
        target_b1_grid_indices=torch.full((int(source.numel()),), -1, device=device, dtype=torch.long),
        target_b2_grid_indices=torch.full((int(source.numel()),), -1, device=device, dtype=torch.long),
        target_k_grid_indices=torch.full((int(source.numel()),), -1, device=device, dtype=torch.long),
        target_k_obj1_batch=_cat_optional(obj1_list, shape=(0,), device=device, dtype=dtype),
        target_k_obj2_batch=_cat_optional(obj2_list, shape=(0,), device=device, dtype=dtype),
        stats=stats,
        trace=trace,
    )
    return result, stage_records, all_process
