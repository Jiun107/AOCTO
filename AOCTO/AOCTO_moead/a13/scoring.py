from __future__ import annotations

import torch


def compute_a13_count_score(
    b1_count: torch.Tensor,
    b2_count: torch.Tensor,
    next_a2_count: torch.Tensor,
    next_a3_count: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute A13's max-oriented downstream count objective."""

    b1_raw = b1_count.to(dtype=dtype)
    b2_raw = b2_count.to(dtype=dtype)
    next_a2_raw = next_a2_count.to(dtype=dtype)
    next_a3_raw = next_a3_count.to(dtype=dtype)

    b1_score = torch.clamp(2.0 * torch.log10((b1_raw + 1.0) / 5001.0), -1.0, 1.0)
    b2_score = torch.clamp(2.0 * torch.log10((b2_raw + 1.0) / 5001.0), -1.0, 1.0)
    next_a2_score = torch.clamp(2.0 * torch.log10((next_a2_raw + 1.0) / 10001.0), -1.0, 1.0)
    next_a3_score = torch.clamp(2.0 * torch.log10((next_a3_raw + 1.0) / 10001.0), -1.0, 1.0)

    weakest = torch.minimum(
        torch.minimum(b1_score, b2_score),
        torch.minimum(next_a2_score, next_a3_score),
    )
    average = (b1_score + b2_score + next_a2_score + next_a3_score) / 4.0
    return 0.7 * weakest + 0.3 * average
