"""Shared settings, initial state loading and seam predictors for AOCTO."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

import config
from traditional.common import ErrorGridSpec
from assemble_utils.passive_prefix_collection import strip_error_batches
from ring_config import Config
from utils.a_seam_nn_predictor import SeamFeasibilityTorchPredictor
from utils.k_seam_nn_predictor import InclinedSeamFeasibilityTorchPredictor


# Runtime switches
DEVICE_MODE = "auto"  # "auto" / "cuda" / "cpu"
DTYPE = torch.float64
SEED: Optional[int] = None
DEBUG = False
PROGRESS = True
PROGRESS_EVERY = 10

# Geometry parameters
H1 = 2
H2 = 3
H3 = 4
SITUATION = "situation1"

A2_GRID_CHUNK = 32768
A1_GRID_CHUNK = 32768
A3_GRID_CHUNK = 32768
B1_GRID_CHUNK = 32768
B2_GRID_CHUNK = 32768
K_GRID_CHUNK =  524288

TARGET_A2_ERROR = ErrorGridSpec(
    dx=(-0.8, 0.8),
    dy=(-0.8, 0.8),
    dtheta_deg=(-0.1, 0.1),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)
TARGET_A1_ERROR = ErrorGridSpec(
    dx=(0.0, 2.0),
    dy=(-1.6, 1.6),
    dtheta_deg=(-1.0, 1.0),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)
TARGET_A3_ERROR = ErrorGridSpec(
    dx=(0.0, 2.0),
    dy=(-1.6, 1.6),
    dtheta_deg=(-1.0, 1.0),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)
TARGET_B1_ERROR = ErrorGridSpec(
    dx=(0.0, 2.0),
    dy=(-1.6, 1.6),
    dtheta_deg=(-1.0, 1.0),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)
TARGET_B2_ERROR = ErrorGridSpec(
    dx=(0.0, 2.0),
    dy=(-1.6, 1.6),
    dtheta_deg=(-1.0, 1.0),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)
TARGET_K_ERROR = ErrorGridSpec(
    dx=(0.0, 2.0),
    dy=(-1.6, 1.6),
    dtheta_deg=(-1.0, 1.0),
    dx_step=0.01,
    dy_step=0.01,
    dtheta_deg_step=0.01,
)

# Assembly tolerances (mm).
ALLOWANCE = 0.8

TARGET_A2_ALLOWANCE = 0.8
TARGET_A1_ALLOWANCE = 0.8
TARGET_A3_ALLOWANCE = 0.8
TARGET_B1_ALLOWANCE = 0.8
TARGET_B2_ALLOWANCE = 0.8
TARGET_K_ALLOWANCE_U10 = 0.8

def _select_device() -> torch.device:
    if DEVICE_MODE == "cpu":
        return torch.device("cpu")
    if DEVICE_MODE == "cuda":
        return torch.device("cuda")
    if DEVICE_MODE != "auto":
        raise ValueError(f"Unsupported DEVICE_MODE: {DEVICE_MODE}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_generator(device: torch.device):
    if SEED is None:
        return None, None
    torch.manual_seed(int(SEED))
    generator_device = device if device.type == "cuda" else torch.device("cpu")
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(int(SEED))
    return generator, int(SEED)


def build_config() -> Config:
    cfg = Config()
    cfg.allowance = ALLOWANCE

    cfg.target_a2_allowance = TARGET_A2_ALLOWANCE
    cfg.target_a1_allowance = TARGET_A1_ALLOWANCE
    cfg.target_a3_allowance = TARGET_A3_ALLOWANCE
    cfg.target_b1_allowance = TARGET_B1_ALLOWANCE
    cfg.target_b2_allowance = TARGET_B2_ALLOWANCE
    cfg.target_k_allowance_u10 = TARGET_K_ALLOWANCE_U10

    cfg.use_seam_feasibility_filter = True
    return cfg


def _normalize_cuda_device(device: torch.device) -> torch.device:
    run_device = torch.device(device)
    if run_device.type != "cuda":
        raise RuntimeError(
            f"Neural seam feasibility predictors require CUDA, got {run_device}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Neural seam feasibility predictors require CUDA, but CUDA is not available")
    if run_device.index is None:
        run_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    device_count = torch.cuda.device_count()
    if run_device.index is None or run_device.index < 0 or run_device.index >= device_count:
        raise RuntimeError(
            f"CUDA device index {run_device.index} is invalid; available device count is {device_count}"
        )
    return run_device



def seam_predictor_metadata(predictor) -> dict:
    return {"type": type(predictor).__name__, "device": str(predictor.device),
            "decision_rule": "argmax", "feasible_class": 1}


def build_predictors(cfg: Config, device: torch.device):
    if not bool(getattr(cfg, "use_seam_feasibility_filter", False)):
        raise RuntimeError("Formal assembly requires cfg.use_seam_feasibility_filter=True")
    run_device = _normalize_cuda_device(device)
    predictor_vertical = SeamFeasibilityTorchPredictor(
        ckpt_path=config.VERTICAL_MODEL_PATH, device=str(run_device),
    )
    predictor_inclined = InclinedSeamFeasibilityTorchPredictor(
        ckpt_path=config.INCLINED_MODEL_PATH, device=str(run_device),
    )
    for predictor in (predictor_vertical, predictor_inclined):
        if predictor.device != run_device:
            raise RuntimeError("Seam predictor and run device must match")
    return predictor_vertical, predictor_inclined


def run_settings_dict(
    save_dir: Path,
    device: torch.device,
    used_seed: Optional[int],
    *,
    predictor_vertical=None,
    predictor_inclined=None,
) -> dict:
    return {
        "run": {
            "device_mode": DEVICE_MODE,
            "device": device,
            "dtype": DTYPE,
            "seed": used_seed,
            "debug": DEBUG,
            "progress": PROGRESS,
            "progress_every": PROGRESS_EVERY,
        },
        "output": {"save_dir": save_dir},
        "geometry": {
            "h1": H1,
            "h2": H2,
            "h3": H3,
            "situation": SITUATION,
        },
        "traditional_grid": {
            "a2_grid_chunk": A2_GRID_CHUNK,
            "a1_grid_chunk": A1_GRID_CHUNK,
            "a3_grid_chunk": A3_GRID_CHUNK,
            "b1_grid_chunk": B1_GRID_CHUNK,
            "b2_grid_chunk": B2_GRID_CHUNK,
            "k_grid_chunk": K_GRID_CHUNK,
            "target_a2_error": TARGET_A2_ERROR,
            "target_a1_error": TARGET_A1_ERROR,
            "target_a3_error": TARGET_A3_ERROR,
            "target_b1_error": TARGET_B1_ERROR,
            "target_b2_error": TARGET_B2_ERROR,
            "target_k_error": TARGET_K_ERROR,
        },
        "allowances": {
            "allowance": ALLOWANCE,
            "target_a2_allowance": TARGET_A2_ALLOWANCE,
            "target_a1_allowance": TARGET_A1_ALLOWANCE,
            "target_a3_allowance": TARGET_A3_ALLOWANCE,
            "target_b1_allowance": TARGET_B1_ALLOWANCE,
            "target_b2_allowance": TARGET_B2_ALLOWANCE,
            "target_k_allowance_u10": TARGET_K_ALLOWANCE_U10,
        },
        "seam_feasibility": {
            "use_seam_feasibility_filter": True,
            "vertical_model_path": str(config.VERTICAL_MODEL_PATH),
            "inclined_model_path": str(config.INCLINED_MODEL_PATH),
            "vertical": None if predictor_vertical is None else seam_predictor_metadata(predictor_vertical),
            "inclined": None if predictor_inclined is None else seam_predictor_metadata(predictor_inclined),
        },
    }


def _torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_prefix_states(path: Path, *, device: torch.device):
    """Load the initial conditions saved by the separate collector."""
    if path is None:
        raise RuntimeError(
            "LOAD_PREFIX_STATES_FROM must point to a unified passive prefix file. "
            "Set PREFIX_STATES_PATH in config.py."
        )
    loaded = _torch_load(path, device)
    prefix_states = loaded["prefix_states"] if isinstance(loaded, dict) and "prefix_states" in loaded else loaded
    return strip_error_batches(prefix_states)
