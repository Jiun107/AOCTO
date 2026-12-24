from __future__ import annotations

import torch
from assembly.batch import _filter_first_dim
from dataclasses import dataclass, field, fields, is_dataclass, replace
from types import SimpleNamespace
from typing import Any, Dict, List, Optional


STAGE_NAMES = ("a2", "a1", "a3", "b1", "b2", "k")
FAIL_STAGE_NAMES = ["none", "a2", "a1", "a3", "b1", "b2", "k"]


@dataclass
class StageState:
    """Active target-ring assembly state shared by MOEA/D stages."""

    source_prefix_indices: torch.Tensor
    block_u_batch: torch.Tensor
    block_d_batch: torch.Tensor
    theta_rad_sum_new_batch: torch.Tensor
    degrees: Dict[str, torch.Tensor]
    standards: Dict[str, torch.Tensor]
    target_ring: int
    r_z_org_batch: torch.Tensor
    multi_standards_batch: Dict[str, torch.Tensor]
    previous_ring_offset_factor_batch: torch.Tensor
    a2_final_select_weights_batch: torch.Tensor
    a13_b12_k_final_select_weights_batch: torch.Tensor
    theta_rad_batch: Optional[torch.Tensor] = None
    previous_block_d_final_batch: Optional[torch.Tensor] = None
    stage_blocks: Dict[str, torch.Tensor] = field(default_factory=dict)
    stage_forced_err: Dict[str, torch.Tensor] = field(default_factory=dict)
    stage_features: Dict[str, Any] = field(default_factory=dict)
    stage_representatives: Dict[str, List[Optional[Dict[str, Any]]]] = field(default_factory=dict)
    stage_objectives: Dict[str, torch.Tensor] = field(default_factory=dict)
    stage_raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return self.block_u_batch.device

    @property
    def dtype(self) -> torch.dtype:
        return self.block_u_batch.dtype

    @property
    def n_active(self) -> int:
        return int(self.source_prefix_indices.shape[0])

    def filter(self, idx: torch.Tensor) -> "StageState":
        return StageState(
            source_prefix_indices=self.source_prefix_indices[idx].contiguous(),
            block_u_batch=self.block_u_batch[idx].contiguous(),
            block_d_batch=self.block_d_batch[idx].contiguous(),
            theta_rad_sum_new_batch=self.theta_rad_sum_new_batch[idx].contiguous(),
            degrees=self.degrees,
            standards=self.standards,
            target_ring=self.target_ring,
            r_z_org_batch=self.r_z_org_batch[idx].contiguous(),
            multi_standards_batch=_filter_first_dim(self.multi_standards_batch, idx),
            previous_ring_offset_factor_batch=self.previous_ring_offset_factor_batch[idx].contiguous(),
            a2_final_select_weights_batch=self.a2_final_select_weights_batch[idx].contiguous(),
            a13_b12_k_final_select_weights_batch=self.a13_b12_k_final_select_weights_batch[idx].contiguous(),
            theta_rad_batch=None if self.theta_rad_batch is None else self.theta_rad_batch[idx].contiguous(),
            previous_block_d_final_batch=(
                None
                if self.previous_block_d_final_batch is None
                else self.previous_block_d_final_batch[idx].contiguous()
            ),
            stage_blocks=_filter_first_dim(self.stage_blocks, idx),
            stage_forced_err=_filter_first_dim(self.stage_forced_err, idx),
            stage_features=_filter_first_dim(self.stage_features, idx),
            stage_representatives={
                k: [v[int(i)] for i in idx.detach().cpu().tolist()]
                for k, v in self.stage_representatives.items()
            },
            stage_objectives=_filter_first_dim(self.stage_objectives, idx),
            stage_raw=_filter_first_dim(self.stage_raw, idx),
        )


@dataclass
class A2AdapterResult:
    """Result of optimizing and applying the A2 stage."""

    success_mask: torch.Tensor
    keep_rows: torch.Tensor
    state_after_a2: Optional[StageState]
    representatives: List[Optional[Dict[str, Any]]]
    optimizer_output: Dict[int, Dict[str, Any]]
    traditional_seed_batch: Optional[torch.Tensor]
    stats: Dict[str, int] = field(default_factory=dict)


@dataclass
class A13AdapterResult:
    """Result of optimizing and applying the A1/A3 stage."""

    success_mask: torch.Tensor
    keep_rows: torch.Tensor
    state_after_a13: Optional[StageState]
    representatives: List[Optional[Dict[str, Any]]]
    optimizer_output: Dict[int, Dict[str, Any]]
    traditional_seed_batch: Optional[torch.Tensor]
    stats: Dict[str, int] = field(default_factory=dict)


@dataclass
class B12AdapterResult:
    """Result of optimizing and applying the B1/B2 stage."""

    success_mask: torch.Tensor
    keep_rows: torch.Tensor
    state_after_b12: Optional[StageState]
    representatives: List[Optional[Dict[str, Any]]]
    optimizer_output: Dict[int, Dict[str, Any]]
    traditional_seed_batch: Optional[torch.Tensor]
    stats: Dict[str, int] = field(default_factory=dict)


@dataclass
class KAdapterResult:
    """Result of optimizing and applying the K stage."""

    success_mask: torch.Tensor
    keep_rows: torch.Tensor
    state_after_k: Optional[StageState]
    representatives: List[Optional[Dict[str, Any]]]
    optimizer_output: Dict[int, Dict[str, Any]]
    traditional_seed_batch: Optional[torch.Tensor]
    k_prefix_pool: Optional[Any]
    stats: Dict[str, int] = field(default_factory=dict)


def _empty_stage_tensor(n: int, *shape: int, device, dtype) -> torch.Tensor:
    return torch.full((int(n), *shape), float("nan"), device=device, dtype=dtype)


def make_initial_stage_state(
    prefix_states,
    *,
    degrees: Dict[str, torch.Tensor],
    standards: Dict[str, torch.Tensor],
    target_ring: int,
    device=None,
    dtype=torch.float64,
) -> StageState:
    """Create the shared current-ring starting state from the prefix collection."""

    if device is None:
        device = prefix_states.block_u_next_batch.device
    block_u = prefix_states.block_u_next_batch.to(device=device, dtype=dtype).contiguous()
    n_input = int(block_u.shape[0])
    block_d0 = torch.zeros_like(block_u)
    theta_sum = prefix_states.theta_rad_sum_batch.to(device=device, dtype=dtype).contiguous()
    previous = prefix_states.block_d_final_batch
    if isinstance(previous, torch.Tensor):
        previous = previous.to(device=device, dtype=dtype).contiguous()

    required_dynamic_fields = (
        "previous_ring_offset_factor_batch",
        "a2_final_select_weights_batch",
        "a13_b12_k_final_select_weights_batch",
    )
    missing = [name for name in required_dynamic_fields if not hasattr(prefix_states, name)]
    if missing:
        raise RuntimeError(
            "Missing first-ring dynamic weight data in prefix_states."
            f" missing={missing}"
        )
    q = prefix_states.previous_ring_offset_factor_batch
    a2_weights = prefix_states.a2_final_select_weights_batch
    other_weights = prefix_states.a13_b12_k_final_select_weights_batch
    if not isinstance(q, torch.Tensor) or q.shape != (n_input,):
        raise ValueError(f"previous_ring_offset_factor_batch must have shape ({n_input},)")
    if not isinstance(a2_weights, torch.Tensor) or a2_weights.shape != (n_input, 3):
        raise ValueError(f"a2_final_select_weights_batch must have shape ({n_input},3)")
    if not isinstance(other_weights, torch.Tensor) or other_weights.shape != (n_input, 3):
        raise ValueError(f"a13_b12_k_final_select_weights_batch must have shape ({n_input},3)")
    for name, val in (
        ("previous_ring_offset_factor_batch", q),
        ("a2_final_select_weights_batch", a2_weights),
        ("a13_b12_k_final_select_weights_batch", other_weights),
    ):
        if val.device != prefix_states.block_u_next_batch.device:
            raise ValueError(f"{name} device must match prefix geometry device")
        if val.dtype != prefix_states.block_u_next_batch.dtype:
            raise ValueError(f"{name} dtype must match prefix geometry dtype")
    q = q.to(device=device, dtype=dtype).contiguous()
    a2_weights = a2_weights.to(device=device, dtype=dtype).contiguous()
    other_weights = other_weights.to(device=device, dtype=dtype).contiguous()

    return StageState(
        source_prefix_indices=torch.arange(n_input, device=device, dtype=torch.long),
        block_u_batch=block_u,
        block_d_batch=block_d0,
        theta_rad_sum_new_batch=theta_sum,
        degrees=degrees,
        standards=standards,
        target_ring=int(target_ring),
        r_z_org_batch=torch.empty((n_input, 3, 3), device=device, dtype=dtype),
        multi_standards_batch={},
        previous_ring_offset_factor_batch=q,
        a2_final_select_weights_batch=a2_weights,
        a13_b12_k_final_select_weights_batch=other_weights,
        previous_block_d_final_batch=previous,
    )


def _seed_available_count(seed: Optional[torch.Tensor]) -> int:
    if seed is None:
        return 0
    finite = torch.isfinite(seed).all(dim=-1)
    if finite.ndim > 1:
        finite = finite.any(dim=1)
    return int(finite.sum().item())


def _validate_seed_batch(
    seed: Optional[torch.Tensor],
    *,
    stage: str,
    n_active: int,
    dim: int,
) -> Optional[torch.Tensor]:
    if seed is None:
        return None
    if not isinstance(seed, torch.Tensor):
        raise TypeError(f"{stage} seed_batch must be a torch.Tensor or None, got {type(seed).__name__}")
    if seed.ndim not in (2, 3):
        raise ValueError(f"{stage} seed_batch must have shape (N,{dim}) or (N,S,{dim}), got {tuple(seed.shape)}")
    if int(seed.shape[0]) != int(n_active):
        raise ValueError(
            f"{stage} seed_batch first dimension {int(seed.shape[0])} does not match n_active {int(n_active)}"
        )
    if int(seed.shape[-1]) != int(dim):
        raise ValueError(f"{stage} seed_batch last dimension must be {int(dim)}, got {int(seed.shape[-1])}")
    return seed.contiguous()


def _nan_forced_err(n: int, *, device, dtype) -> torch.Tensor:
    return torch.full((int(n), 3), float("nan"), device=device, dtype=dtype)


def _filter_row_aligned(obj: Any, idx: torch.Tensor, n_input: int) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.ndim > 0 and int(obj.shape[0]) == int(n_input):
            return obj[idx].contiguous()
        return obj
    if isinstance(obj, dict):
        return {k: _filter_row_aligned(v, idx, n_input) for k, v in obj.items()}
    return obj


def _slice_value_first_dim(value: Any, idx: torch.Tensor, n: int) -> Any:
    if isinstance(value, torch.Tensor) and value.ndim > 0 and int(value.shape[0]) == int(n):
        return value[idx.to(device=value.device, dtype=torch.long)].contiguous()
    if isinstance(value, dict):
        return {k: _slice_value_first_dim(v, idx, n) for k, v in value.items()}
    if isinstance(value, list) and len(value) == int(n):
        idx_list = [int(i) for i in idx.detach().cpu().tolist()]
        return [value[i] for i in idx_list]
    return value


def ensure_prefix_id_batch(prefix_states):
    """Assign IDs to assembly conditions if missing."""
    n = int(prefix_states.block_u_next_batch.shape[0])
    prefix_ids = getattr(prefix_states, "prefix_id_batch", None)
    if isinstance(prefix_ids, torch.Tensor) and prefix_ids.ndim == 1 and int(prefix_ids.shape[0]) == n:
        return prefix_states

    prefix_ids = torch.arange(
        n,
        device=prefix_states.block_u_next_batch.device,
        dtype=torch.long,
    )
    if is_dataclass(prefix_states):
        field_names = {f.name for f in fields(prefix_states)}
        if "prefix_id_batch" in field_names:
            return replace(prefix_states, prefix_id_batch=prefix_ids)
        values = {f.name: getattr(prefix_states, f.name) for f in fields(prefix_states)}
        values.update(vars(prefix_states))
        values["prefix_id_batch"] = prefix_ids
        return SimpleNamespace(**values)

    try:
        setattr(prefix_states, "prefix_id_batch", prefix_ids)
        return prefix_states
    except (AttributeError, TypeError):
        values = dict(vars(prefix_states))
        values["prefix_id_batch"] = prefix_ids
        return SimpleNamespace(**values)


def validate_dynamic_prefix_fields(prefix_states) -> None:
    """Validate dynamic weights for each assembly condition."""
    required = (
        "previous_ring_offset_factor_batch",
        "a2_final_select_weights_batch",
        "a13_b12_k_final_select_weights_batch",
    )
    missing = [name for name in required if not hasattr(prefix_states, name)]
    if missing:
        raise RuntimeError(
            "Missing first-ring dynamic weight data in prefix_states."
            f" missing={missing}"
        )
    geometry = prefix_states.block_u_next_batch
    n = int(geometry.shape[0])
    expected = {
        "previous_ring_offset_factor_batch": (n,),
        "a2_final_select_weights_batch": (n, 3),
        "a13_b12_k_final_select_weights_batch": (n, 3),
    }
    for name, shape in expected.items():
        val = getattr(prefix_states, name)
        if not isinstance(val, torch.Tensor) or val.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if val.device != geometry.device:
            raise ValueError(f"{name} device must match block_u_next_batch")
        if val.dtype != geometry.dtype:
            raise ValueError(f"{name} dtype must match block_u_next_batch")
        torch._assert_async(torch.isfinite(val).all(), f"{name} must contain only finite values")
    q = prefix_states.previous_ring_offset_factor_batch
    a2_weights = prefix_states.a2_final_select_weights_batch
    other_weights = prefix_states.a13_b12_k_final_select_weights_batch
    torch._assert_async(((q >= 0.0) & (q <= 1.0)).all(), "q must be in [0,1]")
    torch._assert_async((a2_weights >= 0.0).all(), "A2 dynamic weights must be nonnegative")
    torch._assert_async((other_weights >= 0.0).all(), "other dynamic weights must be nonnegative")
    torch._assert_async(
        torch.isclose(a2_weights.sum(dim=1), torch.ones_like(q)).all(),
        "A2 dynamic weights must sum to one",
    )
    torch._assert_async(
        torch.isclose(other_weights.sum(dim=1), torch.ones_like(q)).all(),
        "other dynamic weights must sum to one",
    )


def _slice_prefix_states(prefix_states, idx: torch.Tensor):
    n = int(prefix_states.block_u_next_batch.shape[0])
    idx = idx.to(dtype=torch.long)
    if is_dataclass(prefix_states):
        updates = {
            f.name: _slice_value_first_dim(getattr(prefix_states, f.name), idx, n)
            for f in fields(prefix_states)
        }
        return replace(prefix_states, **updates)

    sliced = SimpleNamespace()
    for key, value in vars(prefix_states).items():
        setattr(sliced, key, _slice_value_first_dim(value, idx, n))
    return sliced


def _detach_to_cpu_save_object(value: Any) -> Any:
    """Recursively detach one completed ring's save payload to CPU once."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if is_dataclass(value):
        return replace(
            value,
            **{
                f.name: _detach_to_cpu_save_object(getattr(value, f.name))
                for f in fields(value)
            },
        )
    if isinstance(value, dict):
        return {key: _detach_to_cpu_save_object(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_to_cpu_save_object(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_to_cpu_save_object(item) for item in value)
    if isinstance(value, SimpleNamespace):
        return SimpleNamespace(
            **{key: _detach_to_cpu_save_object(item) for key, item in vars(value).items()}
        )
    return value
