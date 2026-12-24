from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import torch


ArchiveItem = Dict[str, Any]
ObjectiveGetter = Callable[[ArchiveItem], Any]
KeyGetter = Callable[[ArchiveItem], Tuple[Any, ...]]


def _objective_tensor(items: Sequence[ArchiveItem], objective_getter: ObjectiveGetter) -> torch.Tensor:
    values = []
    for item in items:
        obj = objective_getter(item)
        if isinstance(obj, torch.Tensor):
            t = obj.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        else:
            t = torch.as_tensor(obj, dtype=torch.float64).reshape(-1)
        if int(t.numel()) != 3:
            raise ValueError(f"MOEA/D archive objective must have 3 values, got {int(t.numel())}")
        values.append(t)
    if not values:
        return torch.empty((0, 3), dtype=torch.float64)
    return torch.stack(values, dim=0)


def update_pareto_archive_batch_max(
    archive: List[ArchiveItem],
    candidates: Iterable[ArchiveItem],
    *,
    objective_getter: ObjectiveGetter,
    key_getter: KeyGetter,
) -> List[ArchiveItem]:
    feasible_candidates = [cand for cand in candidates if cand.get("feasible", False)]
    if not feasible_candidates:
        return archive

    merged = list(archive) + feasible_candidates
    objectives = _objective_tensor(merged, objective_getter)

    better_or_equal = (objectives[:, None, :] >= objectives[None, :, :]).all(dim=-1)
    strictly_better = (objectives[:, None, :] > objectives[None, :, :]).any(dim=-1)
    dominates = better_or_equal & strictly_better
    dominated = dominates.any(dim=0)

    nondominated = [item for item, is_dominated in zip(merged, dominated.tolist()) if not is_dominated]

    dedup: List[ArchiveItem] = []
    seen = set()
    for item in nondominated:
        key = key_getter(item)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(item)
    return dedup


def _dominates_max(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    av = a["G"]
    bv = b["G"]
    better_or_equal = bool(torch.all(av >= bv).item())
    strictly_better = bool(torch.any(av > bv).item())
    return better_or_equal and strictly_better


def _update_archive_batch(
    self,
    archive: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return update_pareto_archive_batch_max(
        archive,
        candidates,
        objective_getter=self._archive_objective,
        key_getter=self._archive_key,
    )


def _update_archive(self, archive: List[Dict[str, Any]], cand: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not cand.get("feasible", False):
        return archive

    new_archive = []
    dominated = False
    for s in archive:
        if self._dominates_max(s, cand):
            dominated = True
            new_archive.append(s)
        elif self._dominates_max(cand, s):
            continue
        else:
            new_archive.append(s)

    if not dominated:
        new_archive.append(cand)

    dedup = []
    seen = set()
    for s in new_archive:
        key = self._archive_key(s)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(s)

    return dedup
