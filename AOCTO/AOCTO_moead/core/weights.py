from __future__ import annotations

import torch


def _build_weights(h: int) -> torch.Tensor:
    if h < 1:
        raise ValueError("weight_h must be >= 1")
    ws = []
    for i in range(h + 1):
        for j in range(h + 1 - i):
            k = h - i - j
            ws.append([i / h, j / h, k / h])
    return torch.tensor(ws, dtype=torch.float64)
