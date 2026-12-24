# AOCTO

## 1. Overview

This directory provides the core implementation of AOCTO for assembly pose optimization of shield tunnel segments with quick slide-in connectors. AOCTO is based on the Multi-objective Evolutionary Algorithm Based on Decomposition (MOEA/D) and dynamically balances current-segment error control and subsequent assembly tolerance under existing assembly errors. Pretrained surrogate models are used to assess longitudinal joint assembly feasibility during optimization.

The pretrained surrogate models for vertical and inclined longitudinal joints are provided in the `active_learning` directory.

## 2. Requirements

AOCTO requires Python, NumPy, CUDA-enabled PyTorch, SciPy, and CuPy. The supplied `requirements.txt` specifies `cupy-cuda12x` for CUDA 12.x. A CUDA-capable NVIDIA GPU and a compatible CUDA environment are required.

Install the Python dependencies from the AOCTO directory.

```bash
python -m pip install -r requirements.txt
```

## 3. Code Structure

| File / Directory | Description |
| --- | --- |
| `run_AOCTO.py` | Coordinates the four optimization stages and advances the assembly state from ring to ring. |
| `config.py` | Specifies paths for the surrogate models, initial assembly states, and results. |
| `ring_config.py` | Defines ring geometry, circumferential joint tolerances, and sampling grids for evaluating subsequent assembly tolerance. |
| `traditional_setup.py` | Configures the sampling grids for traditional methods and initializes the surrogate models. |
| `AOCTO_moead/` | Implements MOEA/D optimization, dynamically weighted assembly pose selection, and ring state updates. |
| `traditional/` | Generates initial assembly poses using the minimum offset and maximum inscribed sphere methods. |
| `assembly/` | Computes segment coordinates and evaluates assembly feasibility under circumferential and longitudinal joint constraints. |
| `tri_insertion/` | Counts feasible assembly poses for subsequent segments in the current and next rings. |
| `rotation_utils/` | Constructs rotation matrices and transforms longitudinal joint errors from local to global coordinates. |
| `utils/` | Implements surrogate model inference for vertical and inclined longitudinal joints. |
| `assemble_utils/` | Defines the collection of initial assembly states for batch optimization. |
