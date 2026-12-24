"""Multi-ring assembly pose optimization using MOEA/D."""
from __future__ import annotations

import contextlib
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

import traditional_setup as traditional
from AOCTO_moead.pipeline import run_staged_moead
from AOCTO_moead.records import (
    _jsonable,
    _prefix_ids_cpu,
    build_batch_summary,
    save_condition_ring_results,
    save_json,
)
from AOCTO_moead.ring_update import build_next_ring_prefix_states
from AOCTO_moead.state import (
    _detach_to_cpu_save_object,
    _slice_prefix_states,
    ensure_prefix_id_batch,
    validate_dynamic_prefix_fields,
)
from AOCTO_moead.a13.optimizer import A13MOEADConfig, MOEADA13Optimizer
from AOCTO_moead.a13.objectives import A13PrefixEvalConfig
from AOCTO_moead.a2.optimizer import A2MOEADConfig, MOEADA2Optimizer
from AOCTO_moead.a2.objectives import A2PrefixEvalConfig
import config
from AOCTO_moead.traditional_seeds import TraditionalSeedContainer, TraditionalSeedContainerConfig
from AOCTO_moead.b12.optimizer import B12MOEADConfig, MOEADB12Optimizer
from AOCTO_moead.b12.objectives import B12PrefixEvalConfig
from AOCTO_moead.k.optimizer import KMOEADPrefixBatchConfig, MOEADKPrefixBatchOptimizer
from assembly.ring_zero import init_ring0


# =========================================================
# Manual settings
# =========================================================

# Geometry, search grids and shared runtime settings come from traditional_setup.py.

RUN_NAME = "moead_assembly"
OUTPUT_DIR = config.OUTPUT_DIR

# The collected working conditions already contain ring 1.  Each condition is
# optimized ring by ring from ring 2 through this target (inclusive).
TARGET_RING_COUNT = 100

# External initial conditions only.
LOAD_PREFIX_STATES_FROM: Optional[Path] = config.PREFIX_STATES_PATH
# Save the loaded initial conditions at
# run_dir/prefix_states.pt so it can be reused by LOAD_PREFIX_STATES_FROM.
SAVE_PREFIX_STATES = True

# Generate traditional initial solutions before each MOEA/D stage.
USE_DYNAMIC_TRADITIONAL_SEEDS = True
TRADITIONAL_SEED_PROGRESS = True
TRADITIONAL_FEASIBLE_POOL_SIZE = 64

# Save one CSV row per input prefix with stage success/fail flags.
SAVE_PROCESS_RECORD_CSV = True
SAVE_PARETO_FRONT_CSV = True
PARETO_FRONT_DIR_NAME = "pareto_fronts"
QUIET_PREFIX_COLLECTION_OUTPUT = False
MOEAD_ITERATION_PROGRESS = True
MOEAD_ITERATION_PROGRESS_EVERY = 10

# Whole-ring pipeline chunk. Each chunk runs A2 -> A13 -> B12 -> K before the
# next chunk starts. The per-stage prefix_batch_size settings below are only
# internal memory/control batches inside one stage.
MOEAD_PIPELINE_PREFIX_CHUNK_SIZE = 16

# MOEA/D runtime settings. Each segment group has its own controls because A2,
# A13(A1/A3), B12(B1/B2), and K are different optimization problems.
A2_MOEAD_N_GEN = 25
A2_MOEAD_WEIGHT_H = 6
A2_MOEAD_NEIGHBOR_SIZE = 5
A2_MOEAD_PREFIX_BATCH_SIZE = 16
A2_MOEAD_SEED = traditional.SEED

A13_MOEAD_N_GEN = 50
A13_MOEAD_WEIGHT_H = 7
A13_MOEAD_NEIGHBOR_SIZE = 6
A13_MOEAD_PREFIX_BATCH_SIZE = 16
A13_MOEAD_SEED = traditional.SEED

B12_MOEAD_N_GEN = 35
B12_MOEAD_WEIGHT_H = 6
B12_MOEAD_NEIGHBOR_SIZE = 5
B12_MOEAD_PREFIX_BATCH_SIZE = 16
B12_MOEAD_SEED = traditional.SEED

K_MOEAD_N_GEN = 35
K_MOEAD_WEIGHT_H = 6
K_MOEAD_NEIGHBOR_SIZE = 5
K_MOEAD_PREFIX_BATCH_SIZE = 16
K_MOEAD_SEED = traditional.SEED

# Smaller subchunks reduce GPU memory pressure during batched objective
# evaluation. Increase if the GPU has room.
A2_EVAL_PREFIX_CHUNK_SIZE = 16
A2_RIGID_POS_CHUNK = 512
A2_RIGID_THETA_CHUNK = 8
A13_EVAL_PREFIX_CHUNK_SIZE = 16
B12_EVAL_PREFIX_SUBCHUNK_SIZE = 16
K_EVAL_PREFIX_CHUNK_SIZE = 16

# Initial feasible population sampling. These can also differ by segment group.
A2_INIT_SAMPLE_BATCH_SIZE = 2048
A2_INIT_MAX_ROUNDS = 100
A2_INIT_FEASIBLE_STRICT = True

A13_INIT_SAMPLE_BATCH_SIZE = 4096
A13_INIT_MAX_ROUNDS = 100
A13_INIT_FEASIBLE_STRICT = True

B12_INIT_SAMPLE_BATCH_SIZE = 4096
B12_INIT_MAX_ROUNDS = 100
B12_INIT_FEASIBLE_STRICT = True

K_INIT_SAMPLE_BATCH_SIZE = 2048
K_INIT_MAX_ROUNDS = 100
K_INIT_FEASIBLE_STRICT = True


def build_moead_optimizers(
    cfg,
    *,
    device: torch.device,
    dtype: torch.dtype,
    predictor_vertical,
    predictor_inclined,
):
    a2_eval_cfg = A2PrefixEvalConfig(
        invalid_obj=-1e12,
        a2_offset_ref=2.4,
        rigid_pos_chunk=int(A2_RIGID_POS_CHUNK),
        rigid_theta_chunk=int(A2_RIGID_THETA_CHUNK),
        h1=traditional.H1,
        h2=traditional.H2,
        h3=traditional.H3,
    )
    a2_cfg = A2MOEADConfig(
        n_gen=int(A2_MOEAD_N_GEN),
        weight_h=int(A2_MOEAD_WEIGHT_H),
        neighbor_size=int(A2_MOEAD_NEIGHBOR_SIZE),
        seed=A2_MOEAD_SEED,
        prefix_batch_size=int(A2_MOEAD_PREFIX_BATCH_SIZE),
        init_sample_batch_size=int(A2_INIT_SAMPLE_BATCH_SIZE),
        init_max_rounds=int(A2_INIT_MAX_ROUNDS),
        init_feasible_strict=bool(A2_INIT_FEASIBLE_STRICT),
        a2_dx_range=traditional.TARGET_A2_ERROR.dx,
        a2_dy_range=traditional.TARGET_A2_ERROR.dy,
        a2_dtheta_range_deg=traditional.TARGET_A2_ERROR.dtheta_deg,
        eval_prefix_chunk_size=int(A2_EVAL_PREFIX_CHUNK_SIZE),
    )
    a13_cfg = A13MOEADConfig(
        n_gen=int(A13_MOEAD_N_GEN),
        weight_h=int(A13_MOEAD_WEIGHT_H),
        neighbor_size=int(A13_MOEAD_NEIGHBOR_SIZE),
        seed=A13_MOEAD_SEED,
        prefix_batch_size=int(A13_MOEAD_PREFIX_BATCH_SIZE),
        init_sample_batch_size=int(A13_INIT_SAMPLE_BATCH_SIZE),
        init_max_rounds=int(A13_INIT_MAX_ROUNDS),
        init_feasible_strict=bool(A13_INIT_FEASIBLE_STRICT),
        a1_dx_range=traditional.TARGET_A1_ERROR.dx,
        a1_dy_range=traditional.TARGET_A1_ERROR.dy,
        a1_dtheta_range_deg=traditional.TARGET_A1_ERROR.dtheta_deg,
        a3_dx_range=traditional.TARGET_A3_ERROR.dx,
        a3_dy_range=traditional.TARGET_A3_ERROR.dy,
        a3_dtheta_range_deg=traditional.TARGET_A3_ERROR.dtheta_deg,
        eval_prefix_chunk_size=int(A13_EVAL_PREFIX_CHUNK_SIZE),
    )
    a13_eval_cfg = A13PrefixEvalConfig(
        invalid_obj=-1e12,
    )
    b12_cfg = B12MOEADConfig(
        n_gen=int(B12_MOEAD_N_GEN),
        weight_h=int(B12_MOEAD_WEIGHT_H),
        neighbor_size=int(B12_MOEAD_NEIGHBOR_SIZE),
        seed=B12_MOEAD_SEED,
        prefix_batch_size=int(B12_MOEAD_PREFIX_BATCH_SIZE),
        init_sample_batch_size=int(B12_INIT_SAMPLE_BATCH_SIZE),
        init_max_rounds=int(B12_INIT_MAX_ROUNDS),
        init_feasible_strict=bool(B12_INIT_FEASIBLE_STRICT),
        b1_dx_range=traditional.TARGET_B1_ERROR.dx,
        b1_dy_range=traditional.TARGET_B1_ERROR.dy,
        b1_dtheta_range_deg=traditional.TARGET_B1_ERROR.dtheta_deg,
        b2_dx_range=traditional.TARGET_B2_ERROR.dx,
        b2_dy_range=traditional.TARGET_B2_ERROR.dy,
        b2_dtheta_range_deg=traditional.TARGET_B2_ERROR.dtheta_deg,
        eval_prefix_subchunk_size=int(B12_EVAL_PREFIX_SUBCHUNK_SIZE),
    )
    b12_eval_cfg = B12PrefixEvalConfig(
        invalid_obj=-1e12,
    )
    k_cfg = KMOEADPrefixBatchConfig(
        n_gen=int(K_MOEAD_N_GEN),
        weight_h=int(K_MOEAD_WEIGHT_H),
        neighbor_size=int(K_MOEAD_NEIGHBOR_SIZE),
        seed=K_MOEAD_SEED,
        prefix_batch_size=int(K_MOEAD_PREFIX_BATCH_SIZE),
        init_sample_batch_size=int(K_INIT_SAMPLE_BATCH_SIZE),
        init_max_rounds=int(K_INIT_MAX_ROUNDS),
        init_feasible_strict=bool(K_INIT_FEASIBLE_STRICT),
        dx_range=traditional.TARGET_K_ERROR.dx,
        dy_range=traditional.TARGET_K_ERROR.dy,
        dtheta_range_deg=traditional.TARGET_K_ERROR.dtheta_deg,
        eval_prefix_chunk_size=int(K_EVAL_PREFIX_CHUNK_SIZE),
        h1=traditional.H1,
        h2=traditional.H2,
        h3=traditional.H3,
    )
    debug_progress = bool(MOEAD_ITERATION_PROGRESS)
    progress_every = max(1, int(MOEAD_ITERATION_PROGRESS_EVERY))
    for stage_cfg in (a2_cfg, a13_cfg, b12_cfg, k_cfg):
        setattr(stage_cfg, "progress_every", progress_every)
    return (
        MOEADA2Optimizer(
            cfg,
            moead_cfg=a2_cfg,
            eval_cfg=a2_eval_cfg,
            device=device,
            dtype=dtype,
            predictor_vertical=predictor_vertical,
            debug=debug_progress,
        ),
        MOEADA13Optimizer(
            cfg,
            moead_cfg=a13_cfg,
            eval_cfg=a13_eval_cfg,
            device=device,
            dtype=dtype,
            predictor_vertical=predictor_vertical,
            debug=debug_progress,
        ),
        MOEADB12Optimizer(
            cfg,
            moead_cfg=b12_cfg,
            eval_cfg=b12_eval_cfg,
            device=device,
            dtype=dtype,
            predictor_vertical=predictor_vertical,
            predictor_inclined=predictor_inclined,
            debug=debug_progress,
        ),
        MOEADKPrefixBatchOptimizer(
            cfg,
            k_cfg,
            device=device,
            dtype=dtype,
            predictor_inclined=predictor_inclined,
            debug=debug_progress,
        ),
        {"a2": a2_cfg, "a13": a13_cfg, "b12": b12_cfg, "k": k_cfg},
    )


def build_traditional_seed_container(
    cfg,
    *,
    degrees: Dict[str, torch.Tensor],
    standards: Dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
    predictor_vertical,
    predictor_inclined,
) -> Optional[TraditionalSeedContainer]:
    if not USE_DYNAMIC_TRADITIONAL_SEEDS:
        return None
    seed_cfg = TraditionalSeedContainerConfig(
        target_a2_error=traditional.TARGET_A2_ERROR,
        target_a1_error=traditional.TARGET_A1_ERROR,
        target_a3_error=traditional.TARGET_A3_ERROR,
        target_b1_error=traditional.TARGET_B1_ERROR,
        target_b2_error=traditional.TARGET_B2_ERROR,
        target_k_error=traditional.TARGET_K_ERROR,
        a2_grid_chunk=traditional.A2_GRID_CHUNK,
        a1_grid_chunk=traditional.A1_GRID_CHUNK,
        a3_grid_chunk=traditional.A3_GRID_CHUNK,
        b1_grid_chunk=traditional.B1_GRID_CHUNK,
        b2_grid_chunk=traditional.B2_GRID_CHUNK,
        k_grid_chunk=traditional.K_GRID_CHUNK,
        h1=traditional.H1,
        h2=traditional.H2,
        h3=traditional.H3,
        situation=traditional.SITUATION,
        feasible_pool_size=int(TRADITIONAL_FEASIBLE_POOL_SIZE),
        progress=TRADITIONAL_SEED_PROGRESS,
        debug=traditional.DEBUG,
    )
    return TraditionalSeedContainer(
        cfg,
        seed_cfg,
        degrees=degrees,
        standards=standards,
        device=device,
        dtype=dtype,
        predictor_vertical=predictor_vertical,
        predictor_inclined=predictor_inclined,
    )


def run_settings_dict(
    save_dir: Path,
    device: torch.device,
    used_seed: Optional[int],
    moead_cfgs: Dict[str, Any],
    *,
    predictor_vertical=None,
    predictor_inclined=None,
) -> dict:
    settings = traditional.run_settings_dict(
        save_dir,
        device,
        used_seed,
        predictor_vertical=predictor_vertical,
        predictor_inclined=predictor_inclined,
    )
    settings["output"]["output_dir"] = OUTPUT_DIR
    settings["output"]["run_name"] = RUN_NAME
    settings["output"]["load_prefix_states_from"] = LOAD_PREFIX_STATES_FROM
    settings["output"]["save_prefix_states"] = SAVE_PREFIX_STATES
    settings["geometry"]["target_ring"] = int(TARGET_RING_COUNT)
    settings["geometry"]["target_ring_count"] = int(TARGET_RING_COUNT)
    settings["moead"] = {
        "target_ring_count": int(TARGET_RING_COUNT),
        "use_dynamic_traditional_seeds": USE_DYNAMIC_TRADITIONAL_SEEDS,
        "traditional_seed_methods": ["min_offset", "max_inscribed"],
        "traditional_seed_progress": TRADITIONAL_SEED_PROGRESS,
        "traditional_feasible_pool_size": TRADITIONAL_FEASIBLE_POOL_SIZE,
        "save_process_record_csv": SAVE_PROCESS_RECORD_CSV,
        "save_pareto_front_csv": SAVE_PARETO_FRONT_CSV,
        "pareto_front_dir_name": PARETO_FRONT_DIR_NAME,
        "quiet_prefix_collection_output": QUIET_PREFIX_COLLECTION_OUTPUT,
        "iteration_progress": MOEAD_ITERATION_PROGRESS,
        "iteration_progress_every": MOEAD_ITERATION_PROGRESS_EVERY,
        "pipeline_prefix_chunk_size": MOEAD_PIPELINE_PREFIX_CHUNK_SIZE,
        "execution_order": "batch_then_ring",
        "per_condition_output": True,
        "save_full_pareto_front_csv": SAVE_PARETO_FRONT_CSV,
        "stage_controls": {
            "a2": {
                "n_gen": A2_MOEAD_N_GEN,
                "weight_h": A2_MOEAD_WEIGHT_H,
                "neighbor_size": A2_MOEAD_NEIGHBOR_SIZE,
                "prefix_batch_size": A2_MOEAD_PREFIX_BATCH_SIZE,
                "seed": A2_MOEAD_SEED,
                "eval_prefix_chunk_size": A2_EVAL_PREFIX_CHUNK_SIZE,
                "rigid_pos_chunk": A2_RIGID_POS_CHUNK,
                "rigid_theta_chunk": A2_RIGID_THETA_CHUNK,
                "init_sample_batch_size": A2_INIT_SAMPLE_BATCH_SIZE,
                "init_max_rounds": A2_INIT_MAX_ROUNDS,
                "init_feasible_strict": A2_INIT_FEASIBLE_STRICT,
            },
            "a13": {
                "n_gen": A13_MOEAD_N_GEN,
                "weight_h": A13_MOEAD_WEIGHT_H,
                "neighbor_size": A13_MOEAD_NEIGHBOR_SIZE,
                "prefix_batch_size": A13_MOEAD_PREFIX_BATCH_SIZE,
                "seed": A13_MOEAD_SEED,
                "eval_prefix_chunk_size": A13_EVAL_PREFIX_CHUNK_SIZE,
                "init_sample_batch_size": A13_INIT_SAMPLE_BATCH_SIZE,
                "init_max_rounds": A13_INIT_MAX_ROUNDS,
                "init_feasible_strict": A13_INIT_FEASIBLE_STRICT,
            },
            "b12": {
                "n_gen": B12_MOEAD_N_GEN,
                "weight_h": B12_MOEAD_WEIGHT_H,
                "neighbor_size": B12_MOEAD_NEIGHBOR_SIZE,
                "prefix_batch_size": B12_MOEAD_PREFIX_BATCH_SIZE,
                "seed": B12_MOEAD_SEED,
                "eval_prefix_subchunk_size": B12_EVAL_PREFIX_SUBCHUNK_SIZE,
                "init_sample_batch_size": B12_INIT_SAMPLE_BATCH_SIZE,
                "init_max_rounds": B12_INIT_MAX_ROUNDS,
                "init_feasible_strict": B12_INIT_FEASIBLE_STRICT,
            },
            "k": {
                "n_gen": K_MOEAD_N_GEN,
                "weight_h": K_MOEAD_WEIGHT_H,
                "neighbor_size": K_MOEAD_NEIGHBOR_SIZE,
                "prefix_batch_size": K_MOEAD_PREFIX_BATCH_SIZE,
                "seed": K_MOEAD_SEED,
                "eval_prefix_chunk_size": K_EVAL_PREFIX_CHUNK_SIZE,
                "init_sample_batch_size": K_INIT_SAMPLE_BATCH_SIZE,
                "init_max_rounds": K_INIT_MAX_ROUNDS,
                "init_feasible_strict": K_INIT_FEASIBLE_STRICT,
            },
        },
        "configs": moead_cfgs,
    }
    return settings


def main() -> None:
    for name, path in (("VERTICAL_MODEL_PATH", config.VERTICAL_MODEL_PATH),
                       ("INCLINED_MODEL_PATH", config.INCLINED_MODEL_PATH),
                       ("PREFIX_STATES_PATH", LOAD_PREFIX_STATES_FROM)):
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Set {name} to an existing file in config.py")
    target_ring_count = int(TARGET_RING_COUNT)
    if target_ring_count < 2:
        raise ValueError(f"TARGET_RING_COUNT must be >= 2, got {target_ring_count}")
    batch_size = int(MOEAD_PIPELINE_PREFIX_CHUNK_SIZE)
    if batch_size <= 0:
        raise ValueError(
            f"MOEAD_PIPELINE_PREFIX_CHUNK_SIZE must be > 0, got {batch_size}"
        )

    total_t0 = time.perf_counter()
    device = traditional._select_device()
    generator, used_seed = traditional._make_generator(device)
    now = datetime.now()
    save_dir = OUTPUT_DIR / now.strftime("%Y%m%d") / f"{now.strftime('%H%M%S')}_{RUN_NAME}"
    save_dir.mkdir(parents=True, exist_ok=False)

    cfg = traditional.build_config()
    predictor_vertical, predictor_inclined = traditional.build_predictors(cfg, device)
    _, _, degrees, standards, _ = init_ring0(device=device, dtype=traditional.DTYPE)
    a2_optimizer, a13_optimizer, b12_optimizer, k_optimizer, moead_cfgs = build_moead_optimizers(
        cfg,
        device=device,
        dtype=traditional.DTYPE,
        predictor_vertical=predictor_vertical,
        predictor_inclined=predictor_inclined,
    )
    traditional_seed_container = build_traditional_seed_container(
        cfg,
        degrees=degrees,
        standards=standards,
        device=device,
        dtype=traditional.DTYPE,
        predictor_vertical=predictor_vertical,
        predictor_inclined=predictor_inclined,
    )
    settings = run_settings_dict(
        save_dir,
        device,
        used_seed,
        moead_cfgs,
        predictor_vertical=predictor_vertical,
        predictor_inclined=predictor_inclined,
    )
    save_json(settings, save_dir / "run_settings.json")

    print(f"[MOEAD PREFIX] mode=load path={LOAD_PREFIX_STATES_FROM}", flush=True)

    if QUIET_PREFIX_COLLECTION_OUTPUT:
        with open(save_dir / "prefix_collection_stdout.log", "w", encoding="utf-8") as log_f:
            with contextlib.redirect_stdout(log_f):
                prefix_states = traditional.load_prefix_states(LOAD_PREFIX_STATES_FROM, device=device)
    else:
        prefix_states = traditional.load_prefix_states(LOAD_PREFIX_STATES_FROM, device=device)
    prefix_states = ensure_prefix_id_batch(prefix_states)
    validate_dynamic_prefix_fields(prefix_states)

    initial_prefix_count = int(prefix_states.block_u_next_batch.shape[0])
    if initial_prefix_count <= 0:
        raise RuntimeError("no prefix states are available for MOEA/D")
    initial_prefix_ids = _prefix_ids_cpu(prefix_states)
    if len(set(initial_prefix_ids)) != len(initial_prefix_ids):
        raise RuntimeError("prefix_id_batch must contain unique original prefix IDs")
    if SAVE_PREFIX_STATES:
        prefix_states_save = _detach_to_cpu_save_object(prefix_states)
        torch.save(
            {
                "prefix_states": prefix_states_save,
                "prefix_trace": getattr(prefix_states_save, "trace", {}),
                "settings": _jsonable(settings),
            },
            save_dir / "prefix_states.pt",
        )
        print(f"[MOEAD PREFIX] saved={save_dir / 'prefix_states.pt'}", flush=True)
    total_batches = (initial_prefix_count + batch_size - 1) // batch_size
    batch_summaries: List[Dict[str, Any]] = []
    all_statuses: Dict[int, Dict[str, Any]] = {}
    total_assembly_elapsed = 0.0

    for batch_index in range(1, total_batches + 1):
        batch_start = (batch_index - 1) * batch_size
        batch_end = min(batch_start + batch_size, initial_prefix_count)
        batch_prefix_ids = initial_prefix_ids[batch_start:batch_end]
        batch_dir = save_dir / f"batch_{batch_index:06d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        idx = torch.arange(batch_start, batch_end, device=device, dtype=torch.long)
        current_prefix_states = _slice_prefix_states(prefix_states, idx)
        current_ring = 2
        condition_status = {
            int(prefix_id): {
                "last_completed_ring": 1,
                "failed_ring": None,
                "fail_stage": None,
                "reached_target": False,
            }
            for prefix_id in batch_prefix_ids
        }
        batch_assembly_elapsed = 0.0
        batch_ring_summaries: List[Dict[str, Any]] = []
        ended_all_failed = False
        last_completed_ring = 1

        while current_ring <= target_ring_count:
            n_prefix = int(current_prefix_states.block_u_next_batch.shape[0])
            print(
                f"[MOEAD BATCH] batch={batch_index}/{total_batches} "
                f"ring={current_ring}/{target_ring_count} input={n_prefix}", flush=True,
            )
            assembly_t0 = time.perf_counter()
            result, stage_records, process = run_staged_moead(
                current_prefix_states,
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
                dtype=traditional.DTYPE,
                save_pareto=SAVE_PARETO_FRONT_CSV,
                pareto_dir_name=PARETO_FRONT_DIR_NAME,
                prefix_chunk_size=MOEAD_PIPELINE_PREFIX_CHUNK_SIZE,
                target_ring=current_ring,
                save_dir=batch_dir,
            )
            assembly_elapsed = time.perf_counter() - assembly_t0
            batch_assembly_elapsed += assembly_elapsed
            total_assembly_elapsed += assembly_elapsed

            for prefix_id, process_row in process.items():
                status = condition_status[int(prefix_id)]
                if bool(process_row.get("final_success", False)):
                    status["last_completed_ring"] = int(current_ring)
                    if current_ring == target_ring_count:
                        status["reached_target"] = True
                else:
                    status["failed_ring"] = int(current_ring)
                    status["fail_stage"] = str(process_row.get("fail_stage"))
                process_row["last_completed_ring"] = int(status["last_completed_ring"])
                process_row["failed_ring"] = status["failed_ring"]
                process_row["reached_target"] = bool(status["reached_target"])

            ring_save_payload = _detach_to_cpu_save_object(
                {
                    "result": result,
                }
            )
            result_cpu = ring_save_payload["result"]

            save_condition_ring_results(
                batch_dir, current_ring, result_cpu, process, settings,
                save_process_csv=SAVE_PROCESS_RECORD_CSV,
            )
            last_completed_ring = int(current_ring)
            ended_all_failed = result.n_success == 0
            batch_ring_summaries.append(
                {
                    "current_ring": int(current_ring),
                    "n_input": int(result.n_input),
                    "n_success": int(result.n_success),
                    "closure_rate": float(result.closure_rate),
                    "assembly_elapsed_sec": float(assembly_elapsed),
                    "stage_records": stage_records,
                }
            )
            print(
                f"[MOEAD BATCH RING SUMMARY] batch={batch_index} ring={current_ring} "
                f"n_success={result.n_success}/{result.n_input} "
                f"assembly_time={assembly_elapsed:.3f}s", flush=True,
            )
            if ended_all_failed or current_ring == target_ring_count:
                break
            current_prefix_states = build_next_ring_prefix_states(
                current_prefix_states, result, cfg,
            )
            current_ring += 1

        batch_summary = build_batch_summary(
            batch_index=batch_index,
            batch_prefix_ids=batch_prefix_ids,
            target_ring_count=target_ring_count,
            last_completed_ring=last_completed_ring,
            condition_status=condition_status,
            batch_complete=True,
            ended_all_failed=ended_all_failed,
            assembly_elapsed_sec=batch_assembly_elapsed,
            rings=batch_ring_summaries,
        )
        save_json(batch_summary, batch_dir / "batch_summary.json")
        batch_summaries.append(batch_summary)
        all_statuses.update(condition_status)
        batch_initial_count = len(batch_prefix_ids)
        batch_completed_count = len(batch_summary["reached_target_prefix_ids"])
        print(
            f"[MOEAD BATCH SUMMARY] batch={batch_index}/{total_batches} "
            f"completed_to_target={batch_completed_count}/{batch_initial_count} "
            f"failed_before_target={batch_initial_count - batch_completed_count} "
            f"target_ring={target_ring_count} "
            f"assembly_time={batch_assembly_elapsed:.3f}s",
            flush=True,
        )

    reached_target = sorted(
        prefix_id for prefix_id, status in all_statuses.items()
        if bool(status.get("reached_target", False))
    )
    failed_conditions = {
        str(prefix_id): {
            "failed_ring": status.get("failed_ring"),
            "fail_stage": status.get("fail_stage"),
        }
        for prefix_id, status in all_statuses.items()
        if status.get("failed_ring") is not None
    }
    total_elapsed = time.perf_counter() - total_t0
    reached_target_count = len(reached_target)
    overall_closure_rate = reached_target_count / initial_prefix_count
    final_summary = {
        "target_ring_count": target_ring_count,
        "initial_prefix_states": initial_prefix_count,
        "n_input": initial_prefix_count,
        "n_success": reached_target_count,
        "closure_rate": overall_closure_rate,
        "total_batches": total_batches,
        "completed_batches": len(batch_summaries),
        "reached_target_prefix_ids": reached_target,
        "condition_last_completed_ring": {
            str(prefix_id): int(status.get("last_completed_ring", 1))
            for prefix_id, status in all_statuses.items()
        },
        "failed_conditions": failed_conditions,
        "total_assembly_elapsed_sec": total_assembly_elapsed,
        "total_elapsed_sec": total_elapsed,
        "save_dir": save_dir,
        "batches": batch_summaries,
    }
    save_json(final_summary, save_dir / "summary.json")
    print(
        f"[MOEAD SUMMARY] completed_to_target={reached_target_count}/{initial_prefix_count} "
        f"failed_before_target={initial_prefix_count - reached_target_count} "
        f"closure_rate={overall_closure_rate:.6f} "
        f"target_ring={target_ring_count}",
        flush=True,
    )
    print(
        f"[MOEAD SUMMARY] completed_batches={len(batch_summaries)}/{total_batches} "
        f"total_time={total_elapsed:.3f}s assembly_time={total_assembly_elapsed:.3f}s",
        flush=True,
    )
    print(f"[MOEAD SUMMARY] save_dir={save_dir}", flush=True)


if __name__ == "__main__":
    main()
