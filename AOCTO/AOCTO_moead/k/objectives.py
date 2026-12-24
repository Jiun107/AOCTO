"""Evaluate K candidates for feasibility and three maximization objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from AOCTO_moead.k.scoring import (
    K_FINAL_SELECT_OBJECTIVE_SEMANTICS,
    evaluate_k_batch_from_frozen,
    evaluate_k_batch_from_frozen_many,
)
from AOCTO_moead.k.prefix import KPrefixCollectionResult


@dataclass
class KPrefixEvalConfig:
    """Batch sizes, hole indices and penalty settings for K evaluation."""

    # Assign this score to infeasible candidates.
    invalid_obj: float = -1e12

    eval_batch_size: int = 32

    prefix_batch_size: int = 32

    # Base hole indices for the next-ring B1 check.
    h1: int = 2
    h2: int = 3
    h3: int = 4


class KPrefixBatchEvaluator:
    """Evaluate K poses against the B1 and B2 geometry of each assembly state."""

    FINAL_SELECT_OBJECTIVE_SEMANTICS = K_FINAL_SELECT_OBJECTIVE_SEMANTICS

    def __init__(
        self,
        cfg,
        eval_cfg: KPrefixEvalConfig,
        prefix_pool: KPrefixCollectionResult,
        *,
        prefix_indices: Optional[List[int]] = None,
        predictor_inclined=None,
        device=None,
        dtype=torch.float64,
        debug: bool = False,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cfg = cfg
        self.eval_cfg = eval_cfg
        self.prefix_pool = prefix_pool
        if predictor_inclined is None:
            raise RuntimeError("KPrefixBatchEvaluator requires predictor_inclined; got None")
        if not hasattr(predictor_inclined, "predict_mask"):
            raise TypeError("predictor_inclined must provide predict_mask(dx, dy, dtheta)")
        self.predictor_inclined = predictor_inclined
        self.device = device
        self.dtype = dtype
        self.debug = debug
        run_device = torch.device(self.device)
        if run_device.type == "cuda" and run_device.index is None:
            run_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        predictor_device = torch.device(getattr(self.predictor_inclined, "device", "cpu"))
        if predictor_device != run_device:
            raise RuntimeError(
                f"predictor_inclined device must match evaluator device: "
                f"predictor_device={predictor_device}, evaluator_device={run_device}"
            )
        if predictor_device.type != "cuda":
            raise RuntimeError(f"predictor_inclined must be on CUDA, got {predictor_device}")

        if prefix_indices is None:
            prefix_indices = list(range(int(prefix_pool.n_collected)))

        self.prefix_indices = [int(i) for i in prefix_indices]
        self.P = len(self.prefix_indices)

        if self.P <= 0:
            raise ValueError("K optimization requires at least one assembly condition.")

    def raw_to_internal_score(self, F_raw: torch.Tensor) -> torch.Tensor:
        """Copy the three scores already computed in scoring.py without rescaling them."""
        return F_raw.clone()

    @staticmethod
    def _make_invalid_result(invalid_obj: float) -> Dict[str, Any]:
        obj_score = torch.tensor(
            [invalid_obj, invalid_obj, invalid_obj],
            dtype=torch.float64,
        )
        return {
            "feasible": False,
            "reason": "invalid_or_failed",
            "obj1_raw": None,
            "obj2_raw": None,
            "obj3_raw": None,
            "next_b1_count": None,
            "count_score": None,
            "side_offset_sum": None,
            "relative_error_score": None,
            "ring_offset_sum": None,
            "hole_offset_score": None,
            "obj_raw": obj_score.clone(),
            "obj_score": obj_score.clone(),
        }

    @torch.no_grad()
    def evaluate_x_batch(self, X_batch: torch.Tensor) -> List[List[Dict[str, Any]]]:
        """Return a record for each candidate, grouped by assembly state."""
        X_batch = torch.as_tensor(X_batch, dtype=self.dtype)

        if X_batch.ndim != 3 or X_batch.shape[0] != self.P or X_batch.shape[2] != 3:
            raise ValueError("X_batch must have shape (P, N, 3).")

        P, B, _ = int(X_batch.shape[0]), int(X_batch.shape[1]), int(X_batch.shape[2])
        results: List[List[Dict[str, Any]]] = [
            [self._make_invalid_result(self.eval_cfg.invalid_obj) for _ in range(B)]
            for _ in range(P)
        ]

        eval_bs = max(1, int(self.eval_cfg.eval_batch_size))

        for local_p, global_idx in enumerate(self.prefix_indices):
            frozen_ctx = self.prefix_pool.frozen_list[global_idx]

            x_p = X_batch[local_p].to(device=self.device, dtype=self.dtype)

            for s in range(0, B, eval_bs):
                e = min(s + eval_bs, B)
                x_part = x_p[s:e]

                out = evaluate_k_batch_from_frozen(
                    frozen_ctx,
                    self.cfg,
                    dx_k_batch=x_part[:, 0],
                    dy_k_batch=x_part[:, 1],
                    dtheta_k_batch=x_part[:, 2],
                    predictor=self.predictor_inclined,
                    next_h1=int(self.eval_cfg.h1),
                    next_h2=int(self.eval_cfg.h2),
                    next_h3=int(self.eval_cfg.h3),
                    profile=getattr(self, "_workload_eval", None),
                    debug=False,
                )

                packed_cpu = (
                    torch.cat(
                        (
                            out["F"],
                            out["side_offset_sum"].unsqueeze(-1),
                            out["ring_offset_sum"].unsqueeze(-1),
                        ),
                        dim=-1,
                    )
                    .detach()
                    .to(device="cpu", dtype=torch.float64)
                    .contiguous()
                )
                F_raw_cpu = packed_cpu[:, 0:3]
                side_offset_sum_cpu = packed_cpu[:, 3]
                ring_offset_sum_cpu = packed_cpu[:, 4]
                F_score = self.raw_to_internal_score(F_raw_cpu)

                feasible = out["feasible"]
                feasible = feasible.detach().to(device="cpu", dtype=torch.bool)

                next_count = out.get("next_b1_count", None)
                if next_count is not None:
                    next_count_cpu = next_count.detach().to(device="cpu", dtype=torch.long)
                else:
                    next_count_cpu = torch.zeros((e - s,), dtype=torch.long)

                for k in range(e - s):
                    b = s + k
                    ok = bool(feasible[k].item())

                    if not ok:
                        results[local_p][b] = {
                            **self._make_invalid_result(self.eval_cfg.invalid_obj),
                            "dx_k": float(x_p[b, 0].detach().cpu().item()),
                            "dy_k": float(x_p[b, 1].detach().cpu().item()),
                            "dtheta_k": float(x_p[b, 2].detach().cpu().item()),
                            "dtheta_k_deg": float(torch.rad2deg(x_p[b, 2].detach().cpu()).item()),
                        }
                        continue

                    obj1 = float(F_raw_cpu[k, 0].item())
                    obj2 = float(F_raw_cpu[k, 1].item())
                    obj3 = float(F_raw_cpu[k, 2].item())
                    cnt = int(next_count_cpu[k].item())
                    side_offset_sum = float(side_offset_sum_cpu[k])
                    ring_offset_sum = float(ring_offset_sum_cpu[k])

                    results[local_p][b] = {
                        "feasible": True,
                        "reason": "ok",
                        "dx_k": float(x_p[b, 0].detach().cpu().item()),
                        "dy_k": float(x_p[b, 1].detach().cpu().item()),
                        "dtheta_k": float(x_p[b, 2].detach().cpu().item()),
                        "dtheta_k_deg": float(torch.rad2deg(x_p[b, 2].detach().cpu()).item()),
                        "obj1_raw": obj1,
                        "obj2_raw": obj2,
                        "obj3_raw": obj3,
                        "next_b1_count": cnt,
                        "count_score": obj1,
                        "side_offset_sum": side_offset_sum,
                        "relative_error_score": obj2,
                        "ring_offset_sum": ring_offset_sum,
                        "hole_offset_score": obj3,
                        "obj_raw": F_raw_cpu[k].clone(),
                        "obj_score": F_score[k].clone(),
                    }

            if self.debug:
                n_ok = sum(1 for r in results[local_p] if bool(r.get("feasible", False)))
                print(
                    f"[K PREFIX EVAL] local_p={local_p + 1}/{P} "
                    f"global_idx={global_idx} ok={n_ok}/{B}"
                )

        return results

    @torch.no_grad()
    def evaluate_x_selected(
        self,
        p_idx: torch.Tensor,
        X_selected: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate each candidate against its corresponding local prefix index."""
        p_idx = torch.as_tensor(p_idx, dtype=torch.long)
        X_selected = torch.as_tensor(X_selected, dtype=self.dtype)

        if p_idx.ndim != 1:
            raise ValueError("p_idx must be one-dimensional.")
        if X_selected.ndim != 2 or X_selected.shape[1] != 3:
            raise ValueError("X_selected must have shape (K, 3).")
        if int(p_idx.shape[0]) != int(X_selected.shape[0]):
            raise ValueError("p_idx and X_selected must have the same number of samples.")

        K = int(X_selected.shape[0])
        if K == 0:
            return {
                "feasible": torch.empty((0,), dtype=torch.bool),
                "F_raw": torch.empty((0, 3), dtype=torch.float64),
                "F_score": torch.empty((0, 3), dtype=torch.float64),
                "next_b1_count": torch.empty((0,), dtype=torch.long),
                "side_offset_sum": torch.empty((0,), dtype=torch.float64),
                "ring_offset_sum": torch.empty((0,), dtype=torch.float64),
            }

        feasible_all = torch.zeros((K,), dtype=torch.bool)
        F_raw_all = torch.full((K, 3), float(self.eval_cfg.invalid_obj), dtype=torch.float64)
        F_score_all = torch.full((K, 3), float(self.eval_cfg.invalid_obj), dtype=torch.float64)
        next_count_all = torch.zeros((K,), dtype=torch.long)
        side_offset_sum_all = torch.full((K,), float("nan"), dtype=torch.float64)
        ring_offset_sum_all = torch.full((K,), float("nan"), dtype=torch.float64)

        # Group candidates by state before evaluating them against the fixed B1/B2 pair.
        for local_p in torch.unique(p_idx).tolist():
            local_p_int = int(local_p)
            if local_p_int < 0 or local_p_int >= self.P:
                raise IndexError("Assembly condition index out of range.")

            rows = torch.nonzero(p_idx == local_p_int, as_tuple=False).flatten()
            global_idx = self.prefix_indices[local_p_int]
            frozen_ctx = self.prefix_pool.frozen_list[global_idx]
            x = X_selected[rows].to(device=self.device, dtype=self.dtype)

            out = evaluate_k_batch_from_frozen(
                frozen_ctx,
                self.cfg,
                dx_k_batch=x[:, 0],
                dy_k_batch=x[:, 1],
                dtheta_k_batch=x[:, 2],
                predictor=self.predictor_inclined,
                next_h1=int(self.eval_cfg.h1),
                next_h2=int(self.eval_cfg.h2),
                next_h3=int(self.eval_cfg.h3),
                profile=getattr(self, "_workload_eval", None),
                debug=False,
            )

            packed_cpu = (
                torch.cat(
                    (
                        out["F"],
                        out["side_offset_sum"].unsqueeze(-1),
                        out["ring_offset_sum"].unsqueeze(-1),
                    ),
                    dim=-1,
                )
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .contiguous()
            )
            F_raw = packed_cpu[:, 0:3]
            side_offset_sum_cpu = packed_cpu[:, 3]
            ring_offset_sum_cpu = packed_cpu[:, 4]
            F_score = self.raw_to_internal_score(F_raw)

            feasible = out["feasible"]
            feasible = feasible.detach().cpu().to(torch.bool)

            next_count = out.get("next_b1_count", None)
            if next_count is None:
                next_count_cpu = torch.zeros((rows.numel(),), dtype=torch.long)
            else:
                next_count_cpu = next_count.detach().cpu().to(torch.long)

            rows_cpu = rows.cpu()
            feasible_all[rows_cpu] = feasible
            next_count_all[rows_cpu] = next_count_cpu
            side_offset_sum_all[rows_cpu] = side_offset_sum_cpu
            ring_offset_sum_all[rows_cpu] = ring_offset_sum_cpu

            ok_rows = rows_cpu[feasible]
            if ok_rows.numel() > 0:
                F_raw_all[ok_rows] = F_raw[feasible]
                F_score_all[ok_rows] = F_score[feasible]

        return {
            "feasible": feasible_all,
            "F_raw": F_raw_all,
            "F_score": F_score_all,
            "next_b1_count": next_count_all,
            "side_offset_sum": side_offset_sum_all,
            "ring_offset_sum": ring_offset_sum_all,
        }

    @torch.no_grad()
    def evaluate_x_population_batch(
        self,
        X_batch: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Score K populations in batches of assembly states."""
        X_batch = torch.as_tensor(X_batch, dtype=self.dtype)
        if X_batch.ndim != 3 or X_batch.shape[0] != self.P or X_batch.shape[2] != 3:
            raise ValueError(
                f"K population batch must have shape (P,N,3), got {tuple(X_batch.shape)} for P={self.P}"
            )

        P, N, _ = int(X_batch.shape[0]), int(X_batch.shape[1]), int(X_batch.shape[2])
        feasible_all = torch.zeros((P, N), dtype=torch.bool)
        F_raw_all = torch.full((P, N, 3), float(self.eval_cfg.invalid_obj), dtype=torch.float64)
        F_score_all = torch.full((P, N, 3), float(self.eval_cfg.invalid_obj), dtype=torch.float64)
        next_count_all = torch.zeros((P, N), dtype=torch.long)
        side_offset_sum_all = torch.full((P, N), float("nan"), dtype=torch.float64)
        ring_offset_sum_all = torch.full((P, N), float("nan"), dtype=torch.float64)

        prefix_bs = max(1, int(self.eval_cfg.prefix_batch_size))
        for s in range(0, P, prefix_bs):
            e = min(s + prefix_bs, P)
            frozen_list = [
                self.prefix_pool.frozen_list[self.prefix_indices[local_p]]
                for local_p in range(s, e)
            ]
            out = evaluate_k_batch_from_frozen_many(
                frozen_list,
                self.cfg,
                X_batch=X_batch[s:e].to(device=self.device, dtype=self.dtype),
                predictor=self.predictor_inclined,
                next_h1=int(self.eval_cfg.h1),
                next_h2=int(self.eval_cfg.h2),
                next_h3=int(self.eval_cfg.h3),
                profile=getattr(self, "_workload_eval", None),
                debug=False,
            )

            packed_cpu = (
                torch.cat(
                    (
                        out["F"],
                        out["side_offset_sum"].unsqueeze(-1),
                        out["ring_offset_sum"].unsqueeze(-1),
                    ),
                    dim=-1,
                )
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .contiguous()
            )
            F_raw_cpu = packed_cpu[..., 0:3]
            side_offset_sum_cpu = packed_cpu[..., 3]
            ring_offset_sum_cpu = packed_cpu[..., 4]
            F_score = self.raw_to_internal_score(F_raw_cpu)
            feasible = out["feasible"]
            feasible = feasible.detach().cpu().to(torch.bool)
            next_count = out.get("next_b1_count", None)
            if next_count is None:
                next_count_cpu = torch.zeros((e - s, N), dtype=torch.long)
            else:
                next_count_cpu = next_count.detach().cpu().to(torch.long)

            feasible_all[s:e] = feasible
            next_count_all[s:e] = next_count_cpu
            side_offset_sum_all[s:e] = side_offset_sum_cpu
            ring_offset_sum_all[s:e] = ring_offset_sum_cpu
            ok = feasible
            if bool(ok.any().item()):
                F_raw_view = F_raw_all[s:e]
                F_score_view = F_score_all[s:e]
                F_raw_view[ok] = F_raw_cpu[ok]
                F_score_view[ok] = F_score[ok]

        flat_n = P * N
        return {
            "feasible": feasible_all.reshape(flat_n),
            "F_raw": F_raw_all.reshape(flat_n, 3),
            "F_score": F_score_all.reshape(flat_n, 3),
            "next_b1_count": next_count_all.reshape(flat_n),
            "side_offset_sum": side_offset_sum_all.reshape(flat_n),
            "ring_offset_sum": ring_offset_sum_all.reshape(flat_n),
        }
