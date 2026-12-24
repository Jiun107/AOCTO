from __future__ import annotations

from typing import Dict

import torch


def _ensure_batch_tensor(x: torch.Tensor, *, name: str) -> torch.Tensor:
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (16,3) or (B,16,3), got {tuple(x.shape)}")
    return x


def _as_batched_multi(
    multi_standards_batch: Dict[str, torch.Tensor],
    B: int,
    *,
    device,
    dtype,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in multi_standards_batch.items():
        v = v.to(device=device, dtype=dtype)
        if v.ndim == 1:
            out[k] = v.unsqueeze(0).expand(B, -1)
        elif v.ndim == 2 and int(v.shape[0]) == B:
            out[k] = v
        else:
            raise ValueError(f"multi_standards_batch[{k!r}] must have shape (3,) or (B,3), got {tuple(v.shape)}")
    return out


def _first_config_value(cfg, names, default):
    for name in names:
        value = getattr(cfg, name, None)
        if value is not None:
            return value
    return default
