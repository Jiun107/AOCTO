from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from act_dataset_manager import FEATURE_COLUMNS, TabularPool, load_initial_csv
from model import MLPClassifier, TrainConfig
from oracle_interface import CollisionOracle, query_oracle_batch


@dataclass
class ActiveLearningConfig:
    seed: int = 42

    query_size: int = 100
    preselect_size: int = 2000
    diversity_alpha: float = 0.5

    predict_chunk_size: int = 200_000

    perturb_per_sample: int = 6
    perturb_std_ratio: float = 1.5  # sigma = perturb_std_ratio * step

    dx_step: float = 0.1
    dy_step: float = 0.1
    dt_step: float = np.deg2rad(0.1)

    decimals_xy: int = 4
    decimals_t: int = 7

    output_dir: str = "outputs_active"
    n_rounds: int = 200



def uncertainty_from_prob(p1: np.ndarray) -> np.ndarray:
    """Compute binary uncertainty as 1 - |2p - 1|."""
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1)
    return 1.0 - np.abs(2.0 * p1 - 1.0)


def _standardize_for_diversity(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (X - mean) / std


def _predict_p1_in_chunks(
    clf: MLPClassifier,
    X: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.empty((0,), dtype=np.float32)

    chunk_size = max(int(chunk_size), 1)
    p1_list: List[np.ndarray] = []
    for start in range(0, len(X), chunk_size):
        end = min(start + chunk_size, len(X))
        probs = clf.predict_proba(X[start:end])
        p1_list.append(probs[:, 1].astype(np.float32, copy=False))
    return np.concatenate(p1_list, axis=0)


def select_uncertain_diverse_from_full_pool(
    clf: MLPClassifier,
    X_candidates: np.ndarray,
    *,
    query_size: int,
    preselect_size: int,
    diversity_alpha: float,
    predict_chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Select diverse centers from the most uncertain candidates."""
    X_candidates = np.asarray(X_candidates, dtype=np.float32)
    p1_all = _predict_p1_in_chunks(clf, X_candidates, chunk_size=predict_chunk_size)
    uncertainty_all = uncertainty_from_prob(p1_all).astype(np.float32)

    order = np.argsort(-uncertainty_all)
    pre_idx = order[: min(int(preselect_size), len(order))].astype(np.int64)

    X_pre = X_candidates[pre_idx]
    u_pre = uncertainty_all[pre_idx]

    if len(X_pre) <= query_size:
        selected_idx = pre_idx.copy()
    else:
        local_indices = _select_diverse_indices(X_pre, u_pre, query_size, diversity_alpha)
        selected_idx = pre_idx[local_indices]
    selected_X = X_candidates[selected_idx]

    return selected_X, selected_idx, {
        "p1_all": p1_all,
        "uncertainty_all": uncertainty_all,
        "pre_idx": pre_idx,
        "selected_idx": selected_idx,
        "p1_selected": p1_all[selected_idx],
        "uncertainty_selected": uncertainty_all[selected_idx],
    }


def _select_diverse_indices(
    X_pre: np.ndarray, u_pre: np.ndarray, query_size: int, diversity_alpha: float
) -> np.ndarray:
    """Greedily balance uncertainty and distance to the nearest selected center."""
    X_std = _standardize_for_diversity(X_pre)

    u_min, u_max = float(u_pre.min()), float(u_pre.max())
    if (u_max - u_min) < 1e-12:
        u_norm = np.ones_like(u_pre, dtype=np.float32)
    else:
        u_norm = ((u_pre - u_min) / (u_max - u_min)).astype(np.float32)

    selected_local_list: List[int] = []
    remaining = list(range(len(X_pre)))

    first = int(np.argmax(u_pre))
    selected_local_list.append(first)
    remaining.remove(first)

    while len(selected_local_list) < query_size and len(remaining) > 0:
        sel_mat = X_std[selected_local_list]
        rem_mat = X_std[remaining]

        d2 = ((rem_mat[:, None, :] - sel_mat[None, :, :]) ** 2).sum(axis=2)
        min_dist = np.sqrt(d2.min(axis=1))

        d_min, d_max = float(min_dist.min()), float(min_dist.max())
        if (d_max - d_min) < 1e-12:
            d_norm = np.ones_like(min_dist, dtype=np.float32)
        else:
            d_norm = ((min_dist - d_min) / (d_max - d_min)).astype(np.float32)

        scores = (1.0 - diversity_alpha) * u_norm[remaining] + diversity_alpha * d_norm
        best_rem_pos = int(np.argmax(scores))
        best_local = int(remaining[best_rem_pos])

        selected_local_list.append(best_local)
        remaining.remove(best_local)

    return np.asarray(selected_local_list, dtype=np.int64)


def _infer_feature_bounds(*arrays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    valid = [np.asarray(a, dtype=np.float32) for a in arrays if a is not None and len(a) > 0]
    if not valid:
        raise ValueError("Cannot infer bounds from empty arrays")
    all_X = np.vstack(valid)
    lower = all_X.min(axis=0).astype(np.float32)
    upper = all_X.max(axis=0).astype(np.float32)
    return lower, upper


def _round_points(X: np.ndarray, decimals_xy: int, decimals_t: int) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    out = X.copy()
    out[:, 0] = np.round(out[:, 0], decimals=decimals_xy)
    out[:, 1] = np.round(out[:, 1], decimals=decimals_xy)
    out[:, 2] = np.round(out[:, 2], decimals=decimals_t)
    return out


def _rows_to_key_set(X: np.ndarray, decimals_xy: int, decimals_t: int) -> set[tuple[float, float, float]]:
    if X is None or len(X) == 0:
        return set()
    Xr = _round_points(X, decimals_xy, decimals_t)
    return set(map(tuple, Xr.tolist()))


def deduplicate_points_against_existing(
    X_new_raw: np.ndarray,
    *,
    existing_arrays: List[np.ndarray],
    decimals_xy: int,
    decimals_t: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the first occurrence of each new rounded coordinate tuple."""
    X_new_raw = np.asarray(X_new_raw, dtype=np.float32)
    if len(X_new_raw) == 0:
        return np.empty((0, 3), dtype=np.float32), np.zeros((0,), dtype=bool)

    seen = set()
    for arr in existing_arrays:
        seen |= _rows_to_key_set(arr, decimals_xy, decimals_t)

    keep_mask = np.zeros((len(X_new_raw),), dtype=bool)

    Xr = _round_points(X_new_raw, decimals_xy, decimals_t)
    for i, key in enumerate(map(tuple, Xr.tolist())):
        if key in seen:
            continue
        seen.add(key)
        keep_mask[i] = True
    return X_new_raw[keep_mask], keep_mask


def generate_gaussian_perturbations(
    X_center: np.ndarray,
    *,
    n_repeat: int,
    sigma: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perturb each center and clip the result to the search bounds."""
    X_center = np.asarray(X_center, dtype=np.float32)
    sigma = np.asarray(sigma, dtype=np.float32).reshape(1, 3)
    lower_bounds = np.asarray(lower_bounds, dtype=np.float32).reshape(1, 3)
    upper_bounds = np.asarray(upper_bounds, dtype=np.float32).reshape(1, 3)

    if len(X_center) == 0 or n_repeat <= 0:
        return np.empty((0, 3), dtype=np.float32)

    X_rep = np.repeat(X_center, repeats=n_repeat, axis=0)
    noise = rng.normal(loc=0.0, scale=sigma, size=X_rep.shape).astype(np.float32)
    X_new_raw = X_rep + noise
    X_new_raw = np.clip(X_new_raw, lower_bounds, upper_bounds).astype(np.float32)

    return X_new_raw


def train_one_round_model(
    pool: TabularPool,
    model_cfg: TrainConfig,
    verbose: bool = True,
):
    clf = MLPClassifier(model_cfg)
    history = clf.fit(
        pool.X_train,
        pool.y_train,
        X_val=None,
        y_val=None,
        verbose=verbose,
    )
    return clf, history


def run_active_learning(
    train_pool_csv_path: str,
    candidate_pool_csv_path: str,
    model_cfg: TrainConfig,
    al_cfg: ActiveLearningConfig,
    oracle: CollisionOracle,
    *,
    external_eval_csv_path: str | None = None,
) -> pd.DataFrame:
    """Fit round zero, then label new perturbations and retrain each round."""
    if model_cfg.epochs < 1:
        raise ValueError("epochs must be positive")
    if al_cfg.n_rounds < 0 or min(
        al_cfg.query_size, al_cfg.preselect_size, al_cfg.perturb_per_sample, al_cfg.predict_chunk_size
    ) < 1:
        raise ValueError("Rounds must be nonnegative and sampling sizes must be positive")

    X_train, y_train, _ = load_initial_csv(train_pool_csv_path)
    if external_eval_csv_path is not None:
        X_eval, y_eval, _ = load_initial_csv(external_eval_csv_path)
        if not len(y_eval):
            raise ValueError("External evaluation CSV must contain at least one sample")
    candidates = pd.read_csv(candidate_pool_csv_path, usecols=FEATURE_COLUMNS)
    X_candidate_pool = candidates[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    pool = TabularPool(X_train, y_train)
    rng = np.random.default_rng(al_cfg.seed)

    out_dir = Path(al_cfg.output_dir) / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out_dir.mkdir(parents=True, exist_ok=False)
    lower_bounds, upper_bounds = _infer_feature_bounds(
        X_train,
        X_candidate_pool,
    )
    sigma = np.array(
        [
            al_cfg.perturb_std_ratio * al_cfg.dx_step,
            al_cfg.perturb_std_ratio * al_cfg.dy_step,
            al_cfg.perturb_std_ratio * al_cfg.dt_step,
        ],
        dtype=np.float32,
    )

    logs = []
    for rd in range(al_cfg.n_rounds + 1):
        clf, history = train_one_round_model(pool, model_cfg)
        clf.save(str(out_dir / f"round_{rd:03d}.pt"))
        row = {
            "round": rd,
            "n_train": len(pool.X_train),
            "train_loss": history["train_loss"][-1],
        }
        if external_eval_csv_path is not None:
            row["eval_accuracy"] = clf.evaluate(X_eval, y_eval)["accuracy"]
        logs.append(row)
        if rd == al_cfg.n_rounds or len(X_candidate_pool) == 0:
            break

        # Centers remain in the fixed candidate pool.
        X_query, _, _ = select_uncertain_diverse_from_full_pool(
            clf,
            X_candidate_pool,
            query_size=al_cfg.query_size,
            preselect_size=al_cfg.preselect_size,
            diversity_alpha=al_cfg.diversity_alpha,
            predict_chunk_size=al_cfg.predict_chunk_size,
        )
        X_perturbed_raw = generate_gaussian_perturbations(
            X_query,
            n_repeat=al_cfg.perturb_per_sample,
            sigma=sigma,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            rng=rng,
        )

        X_perturbed, _ = deduplicate_points_against_existing(
            X_perturbed_raw,
            existing_arrays=[pool.X_train, X_candidate_pool],
            decimals_xy=al_cfg.decimals_xy,
            decimals_t=al_cfg.decimals_t,
        )

        if len(X_perturbed):
            y_perturbed = query_oracle_batch(oracle, X_perturbed)
            pool.add_samples(X_perturbed, y_perturbed)

    return pd.DataFrame(logs)
