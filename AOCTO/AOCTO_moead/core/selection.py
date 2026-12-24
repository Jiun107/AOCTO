from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


def _pick_preference_best(
    self,
    archive: List[Dict[str, Any]],
    weights: torch.Tensor,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[torch.Tensor], Optional[float]]:
    if len(archive) == 0:
        return None, None, None, None
    if weights.shape != (3,) or weights.device.type != "cpu":
        raise ValueError("weights must be a CPU tensor with shape (3,)")
    wsum = float(weights.sum().item())
    if wsum <= 0.0:
        raise ValueError("weights must have a positive sum")
    normalized_weights = weights / wsum

    vals = torch.stack([s["G"].to(torch.float64) for s in archive], dim=0)
    vmin = torch.min(vals, dim=0).values
    vmax = torch.max(vals, dim=0).values
    denom = torch.clamp(vmax - vmin, min=1e-12)
    norm = (vals - vmin) / denom
    score = (
        normalized_weights[0] * norm[:, 0]
        + normalized_weights[1] * norm[:, 1]
        + normalized_weights[2] * norm[:, 2]
    )
    best_i = int(torch.argmax(score).item())
    return archive[best_i], best_i, norm[best_i].clone(), float(score[best_i].item())
