"""Contract for an externally supplied ground-truth labeler."""

from typing import Protocol, Tuple

import numpy as np


class CollisionOracle(Protocol):
    def query(self, dx: float, dy: float, dtheta: float) -> Tuple[int, object]:
        """Return (feasible, metadata). The angle is in radians."""
        ...


def query_oracle_batch(oracle: CollisionOracle, points: np.ndarray) -> np.ndarray:
    """Preserve input order and discard private query metadata."""
    labels = np.empty(len(points), dtype=np.int64)
    for i, point in enumerate(points):
        label, _ = oracle.query(*map(float, point))
        if label not in (0, 1):
            raise ValueError(f"Expected a binary label at row {i}")
        labels[i] = label
    return labels
