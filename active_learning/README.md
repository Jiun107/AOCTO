# Active Learning for Longitudinal Joint Assembly Feasibility

This directory provides the training code and pretrained surrogate models for assessing longitudinal joint assembly feasibility in shield tunnel segments with quick slide-in connectors using active learning.

## 1. Requirements

Python, NumPy, pandas, and PyTorch are required. Install the required packages from the `active_learning` directory.

```bash
python -m pip install -r requirements.txt
```

## 2. Training

The surrogate models for vertical and inclined longitudinal joints are trained separately.

```python
from model import TrainConfig
from train_loop import ActiveLearningConfig, run_active_learning

history = run_active_learning(
    train_pool_csv_path="train.csv",
    candidate_pool_csv_path="candidates.csv",
    external_eval_csv_path="eval.csv",
    model_cfg=TrainConfig(),
    al_cfg=ActiveLearningConfig(n_rounds=200),
    oracle=detector,
)
```

Round 0 uses the initial training set. In each subsequent round, the algorithm selects query centers from the candidate pool based on prediction uncertainty and spatial diversity. It then generates new samples by Gaussian perturbation, labels them according to assembly feasibility, and adds them to the training set.

Each round recomputes feature statistics and class weights and trains a new model from scratch. The parameter `n_rounds` controls the number of rounds after round 0.

## 3. Default Settings

### 3.1 Neural Network

| Parameter | Value |
| --- | --- |
| Input dimension | 3 |
| Hidden layers | 256, 256, 256, 256, 64 |
| Output dimension | 2 |
| Activation function | SiLU |
| Dropout | 0.1 |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Weight decay (vertical joint) | `TrainConfig(weight_decay=1e-5)` |
| Weight decay (inclined joint) | `TrainConfig(weight_decay=1e-4)` (default) |
| Batch size | 2,048 |
| Epochs per round | 200 |

### 3.2 Active Learning

| Parameter | Value |
| --- | --- |
| Active learning rounds | 200 |
| Preselected samples | 2,000 |
| Query centers | 100 |
| Diversity weight | 0.5 |
| Perturbed samples per center | 6 |
| Perturbation standard deviations (x, y, rotation) | 0.15 mm, 0.15 mm, 0.15° |

## 4. Outputs

Model weights and standardization parameters are saved after each training round. The training function returns a DataFrame containing the training history.

## 5. Pretrained Models

| Joint type | Checkpoint |
| --- | --- |
| Vertical longitudinal joint | `verticalm.pt` |
| Inclined longitudinal joint | `inclinedm.pt` |

Each checkpoint contains the model weights and the corresponding input standardization parameters.
