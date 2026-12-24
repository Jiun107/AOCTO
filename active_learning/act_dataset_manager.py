from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["x_local", "y_local", "theta_rad"]
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, "feasible"]


def load_initial_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load three input features and binary feasibility labels."""
    df = pd.read_csv(csv_path)

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required CSV column: {col}")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["feasible"].astype(np.int64).to_numpy()

    return X, y, df


@dataclass
class Standardizer:
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Fit the standardizer before calling transform")
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)


class TabularPool:
    """Manage the growing labeled training pool."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ):
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.int64)

    def add_samples(self, X_new: np.ndarray, y_new: np.ndarray) -> None:
        X_new = np.asarray(X_new, dtype=np.float32)
        y_new = np.asarray(y_new, dtype=np.int64)

        if X_new.ndim != 2 or X_new.shape[1] != 3:
            raise ValueError("X_new must have shape (N, 3)")
        if y_new.ndim != 1 or len(X_new) != len(y_new):
            raise ValueError("y_new must contain one label per row of X_new")

        self.X_train = np.concatenate([self.X_train, X_new], axis=0)
        self.y_train = np.concatenate([self.y_train, y_new], axis=0)

    def summary(self) -> dict:
        train_pos = int(self.y_train.sum())
        train_neg = int(len(self.y_train) - train_pos)

        return {
            "n_train": int(len(self.X_train)),
            "train_pos": train_pos,
            "train_neg": train_neg,
        }
