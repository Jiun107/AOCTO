from typing import Any

import torch


def _filter_first_dim(obj: Any, idx: torch.Tensor) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj[idx].contiguous()
    if isinstance(obj, dict):
        return {k: _filter_first_dim(v, idx) for k, v in obj.items()}
    return obj
