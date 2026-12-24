from __future__ import annotations

"""
K feasible-count evaluator for the B1/B2 optimization condition.

Given many fixed B1/B2 prefix states, this module counts how many K candidates
inside a specified interval can be assembled for each prefix state. It mirrors
the batched K assembly checks used by the first-ring history K path, but it
returns counts only and does not choose a representative K.
"""

import math
import time
from typing import Any, Dict, Optional, Tuple, Union

import torch

from rotation_utils import rotation_matrix
from assembly.k import signed_angle_xy_pairs


def _inclusive_arange(vmin: float, vmax: float, step: float, *, device, dtype) -> torch.Tensor:
    if step <= 0:
        raise ValueError(f"grid step must be > 0, got {step}")
    if vmax < vmin:
        raise ValueError(f"vmax must be >= vmin, got vmin={vmin}, vmax={vmax}")

    tol = 1e-10
    vmin_f = float(vmin)
    vmax_f = float(vmax)
    step_f = float(step)

    n = int(math.floor((vmax_f - vmin_f) / step_f))
    vals = vmin_f + step_f * torch.arange(n + 1, device=device, dtype=dtype)
    vals = vals[vals <= vmax_f + tol]
    if vals.numel() == 0:
        vals = torch.tensor([vmin_f], device=device, dtype=dtype)
    if abs(float(vals[-1].item()) - vmax_f) > tol:
        vals = torch.cat([vals, torch.tensor([vmax_f], device=device, dtype=dtype)])
    return vals


def build_k_candidate_grid(
    *,
    dx_range: Tuple[float, float],
    dy_range: Tuple[float, float],
    dtheta_deg_range: Tuple[float, float],
    dx_step: float,
    dy_step: float,
    dtheta_step_deg: float,
    device=None,
    dtype=torch.float64,
) -> torch.Tensor:
    """
    Build a shared K candidate grid.

    Returns
    -------
    Tensor with shape (K, 3), columns [dx, dy, dtheta_rad].
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dx_vals = _inclusive_arange(float(dx_range[0]), float(dx_range[1]), float(dx_step), device=device, dtype=dtype)
    dy_vals = _inclusive_arange(float(dy_range[0]), float(dy_range[1]), float(dy_step), device=device, dtype=dtype)
    dt_vals_deg = _inclusive_arange(
        float(dtheta_deg_range[0]),
        float(dtheta_deg_range[1]),
        float(dtheta_step_deg),
        device=device,
        dtype=dtype,
    )
    dt_vals = torch.deg2rad(dt_vals_deg)

    dx_grid, dy_grid, dt_grid = torch.meshgrid(dx_vals, dy_vals, dt_vals, indexing="ij")
    return torch.stack(
        [
            dx_grid.reshape(-1),
            dy_grid.reshape(-1),
            dt_grid.reshape(-1),
        ],
        dim=1,
    ).contiguous()


def _get_batched_multi(
    multi_standards_batch: Dict[str, torch.Tensor],
    name: str,
    *,
    P: int,
    device,
    dtype,
) -> torch.Tensor:
    v = multi_standards_batch[name].to(device=device, dtype=dtype)
    if v.ndim == 1:
        return v.unsqueeze(0).expand(P, -1)
    if v.ndim >= 2 and int(v.shape[0]) == P:
        return v
    raise ValueError(f"multi_standards_batch['{name}'] has incompatible shape {tuple(v.shape)} for P={P}")


def _predict_mask_required(predictor, dx: torch.Tensor, dy: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    if predictor is None:
        raise ValueError("B12 downstream K seam count requires predictor_inclined; got None.")
    mask = predictor.predict_mask(dx, dy, dtheta)
    return mask.to(device=dx.device, dtype=torch.bool)


def _profile_event_pair(device):
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        return start, end
    return time.perf_counter(), None


def _profile_event_end(pair, device, enabled: bool, bucket: Optional[list]) -> None:
    if not enabled or pair is None:
        return
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        start, end = pair
        end.record()
        if bucket is not None:
            bucket.append((start, end))
    else:
        start, _ = pair
        if bucket is not None:
            bucket.append(float(time.perf_counter() - float(start)))


def _profile_event_total_no_sync(bucket: list, device) -> float:
    if not bucket:
        return 0.0
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        return float(sum(start.elapsed_time(end) for start, end in bucket)) / 1000.0
    return float(sum(float(x) for x in bucket))


def _maybe_profile_start(device, enabled: bool):
    return _profile_event_pair(device) if enabled else None


def _maybe_profile_elapsed(start, device, enabled: bool, bucket: Optional[list] = None) -> float:
    if not enabled:
        return 0.0
    _profile_event_end(start, device, enabled, bucket)
    return 0.0


@torch.no_grad()
def count_k_feasible_batch_from_fixed_b12_contexts(
    *,
    block_u_batch: torch.Tensor,
    block_d_before_k_batch: torch.Tensor,
    degrees: Dict[str, torch.Tensor],
    multi_standards_batch: Dict[str, torch.Tensor],
    r_z_org_batch: torch.Tensor,
    Rz_A1_batch: torch.Tensor,
    Rz_B1_batch: torch.Tensor,
    Rz_A3_batch: torch.Tensor,
    Rz_B2_batch: torch.Tensor,
    p_l2_u_batch: torch.Tensor,
    p_l2_d_batch: torch.Tensor,
    p_r2_u_batch: torch.Tensor,
    p_r2_d_batch: torch.Tensor,
    b1_ud_batch: torch.Tensor,
    b2_ud_batch: torch.Tensor,
    cfg,
    h1: int,
    h2: int,
    h3: int,
    predictor=None,
    k_candidates: Optional[torch.Tensor] = None,
    candidate_dtheta_is_deg: bool = False,
    dx_range: Tuple[float, float] = (-0.8, 0.8),
    dy_range: Tuple[float, float] = (-0.8, 0.8),
    dtheta_deg_range: Tuple[float, float] = (-3.0, 3.0),
    dx_step: float = 0.01,
    dy_step: float = 0.01,
    dtheta_step_deg: float = 0.1,
    k_chunk: int = 256,
    return_details: bool = False,
    profile_timing: bool = False,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, Any]]:
    """
    Count feasible K candidates for many fixed B1/B2 prefix states.

    Parameters
    ----------
    block_u_batch:
        Previous-ring target holes for the current ring, shape (P, 16, 3).

    block_d_before_k_batch:
        Current ring block state after A1/A3/B1/B2 and before K, shape (P, 16, 3).

    k_candidates:
        Optional candidate tensor. Accepted shapes:
          - (K, 3), shared by all prefix states
          - (P, K, 3), per-prefix candidates
        Columns are [dx_k, dy_k, dtheta_k]. The angle is radians by default;
        set candidate_dtheta_is_deg=True for degrees.

    Returns
    -------
    Default: counts with shape (P,).
    return_details=True:
        {
            "count": (P,),
            "n_k_total": int,
            "seed_pass_count": (P,),
            "u10_pass_count": (P,),
        }
    """
    if block_u_batch.ndim != 3 or block_u_batch.shape[-2:] != (16, 3):
        raise ValueError(f"block_u_batch must have shape (P,16,3), got {tuple(block_u_batch.shape)}")
    if block_d_before_k_batch.ndim != 3 or block_d_before_k_batch.shape[-2:] != (16, 3):
        raise ValueError(
            "block_d_before_k_batch must have shape (P,16,3), "
            f"got {tuple(block_d_before_k_batch.shape)}"
        )
    if int(block_u_batch.shape[0]) != int(block_d_before_k_batch.shape[0]):
        raise ValueError("block_u_batch and block_d_before_k_batch must have the same P dimension")

    P = int(block_u_batch.shape[0])
    device = block_u_batch.device
    dtype = block_u_batch.dtype

    if k_chunk <= 0:
        raise ValueError(f"k_chunk must be > 0, got {k_chunk}")

    if k_candidates is None:
        k_candidates = build_k_candidate_grid(
            dx_range=dx_range,
            dy_range=dy_range,
            dtheta_deg_range=dtheta_deg_range,
            dx_step=dx_step,
            dy_step=dy_step,
            dtheta_step_deg=dtheta_step_deg,
            device=device,
            dtype=dtype,
        )
        candidate_dtheta_is_deg = False
    else:
        k_candidates = torch.as_tensor(k_candidates, device=device, dtype=dtype)
        if k_candidates.ndim not in {2, 3} or int(k_candidates.shape[-1]) != 3:
            raise ValueError(
                "k_candidates must have shape (K,3) or (P,K,3), "
                f"got {tuple(k_candidates.shape)}"
            )
        if k_candidates.ndim == 3 and int(k_candidates.shape[0]) != P:
            raise ValueError(f"k_candidates P dimension mismatch: {int(k_candidates.shape[0])} != {P}")

    shared_candidates = k_candidates.ndim == 2
    K_total = int(k_candidates.shape[0] if shared_candidates else k_candidates.shape[1])

    collect_details = bool(return_details)
    counts = torch.zeros((P,), device=device, dtype=torch.int64)
    seed_pass_count = torch.zeros((P,), device=device, dtype=torch.int64) if collect_details else None
    u10_pass_count = torch.zeros((P,), device=device, dtype=torch.int64) if collect_details else None
    seed_predictor_input_total = 0
    post_predictor_input_total = 0
    post_predictor_pass_total = 0
    post_predictor_pass_total_tensor = torch.zeros((), device=device, dtype=torch.int64) if collect_details else None
    profile_geom_u10_time = 0.0
    profile_post_geom_time = 0.0
    geom_u10_events: list = []
    post_geom_events: list = []

    block_u_batch = block_u_batch.to(device=device, dtype=dtype)
    block_d_before_k_batch = block_d_before_k_batch.to(device=device, dtype=dtype)
    r_z_org_batch = r_z_org_batch.to(device=device, dtype=dtype)

    Rz_A1_batch = Rz_A1_batch.to(device=device, dtype=dtype)
    Rz_B1_batch = Rz_B1_batch.to(device=device, dtype=dtype)
    Rz_A3_batch = Rz_A3_batch.to(device=device, dtype=dtype)
    Rz_B2_batch = Rz_B2_batch.to(device=device, dtype=dtype)

    p_l2_u_batch = p_l2_u_batch.to(device=device, dtype=dtype)
    p_l2_d_batch = p_l2_d_batch.to(device=device, dtype=dtype)
    p_r2_u_batch = p_r2_u_batch.to(device=device, dtype=dtype)
    p_r2_d_batch = p_r2_d_batch.to(device=device, dtype=dtype)
    b1_ud_batch = b1_ud_batch.to(device=device, dtype=dtype)
    b2_ud_batch = b2_ud_batch.to(device=device, dtype=dtype)

    theta_l3 = degrees["l3"][2]
    R_l3 = rotation_matrix(theta_l3).to(device=device, dtype=dtype)

    if "r3" in degrees:
        theta_r3 = degrees["r3"][2]
    else:
        theta_r3 = torch.tensor(171.25 * torch.pi / 180.0, device=device, dtype=dtype)
    R_r3 = rotation_matrix(theta_r3).to(device=device, dtype=dtype)

    allowance_u10 = float(
        getattr(
            cfg,
            "target_k_allowance_u10",
            getattr(cfg, "k_allowance_u10", getattr(cfg, "allowance", 0.8)),
        )
    )

    R_chain_left = torch.bmm(Rz_B1_batch, Rz_A1_batch)

    klh_std = _get_batched_multi(multi_standards_batch, "klh", P=P, device=device, dtype=dtype)
    kld_std = _get_batched_multi(multi_standards_batch, "k_ld", P=P, device=device, dtype=dtype)
    kru_std = _get_batched_multi(multi_standards_batch, "k_ru", P=P, device=device, dtype=dtype)
    krd_std = _get_batched_multi(multi_standards_batch, "k_rd", P=P, device=device, dtype=dtype)

    k_lh_ref = torch.einsum("pij,pj->pi", R_chain_left, klh_std)
    k_ld_ref = torch.einsum("pij,pj->pi", R_chain_left, kld_std)
    k_ru_ref = torch.einsum("pij,pj->pi", R_chain_left, kru_std)
    k_rd_ref = torch.einsum("pij,pj->pi", R_chain_left, krd_std)

    u10 = block_u_batch[:, (h1 + 9) % 16, :2].to(device=device, dtype=dtype)

    z_ring = block_d_before_k_batch[:, 0, 2].to(device=device, dtype=dtype)

    for ks in range(0, K_total, k_chunk):
        ke = min(ks + k_chunk, K_total)
        C = ke - ks

        if shared_candidates:
            cand = k_candidates[ks:ke]
            dx = cand[:, 0].view(1, C).expand(P, C)
            dy = cand[:, 1].view(1, C).expand(P, C)
            dtheta = cand[:, 2].view(1, C).expand(P, C)
        else:
            cand = k_candidates[:, ks:ke, :]
            dx = cand[:, :, 0]
            dy = cand[:, :, 1]
            dtheta = cand[:, :, 2]

        if candidate_dtheta_is_deg:
            dtheta = torch.deg2rad(dtheta)

        flat_dx = dx.reshape(-1)
        flat_dy = dy.reshape(-1)
        flat_dt = dtheta.reshape(-1)

        seed_mask = _predict_mask_required(predictor, flat_dx, flat_dy, flat_dt).reshape(P, C)
        if collect_details:
            seed_predictor_input_total += int(flat_dx.numel())
            seed_pass_count += seed_mask.sum(dim=1).to(torch.int64)

        t0 = _maybe_profile_start(device, profile_timing)
        seed_idx = torch.nonzero(seed_mask.reshape(-1), as_tuple=False).flatten()
        if seed_idx.numel() == 0:
            profile_geom_u10_time += _maybe_profile_elapsed(t0, device, profile_timing, geom_u10_events)
            if debug:
                print(
                    f"[K COUNT BATCH] k={ks}:{ke}/{K_total} "
                    f"count_min={int(counts.min().item())} "
                    f"count_max={int(counts.max().item())}"
                )
            continue

        seed_prefix_idx = torch.div(seed_idx, C, rounding_mode="floor")
        seed_cand_idx = seed_idx - seed_prefix_idx * C
        S = int(seed_idx.numel())

        dx_sel = dx[seed_prefix_idx, seed_cand_idx]
        dy_sel = dy[seed_prefix_idx, seed_cand_idx]
        dt_sel = dtheta[seed_prefix_idx, seed_cand_idx]

        err = torch.stack([-dx_sel, -dy_sel, torch.zeros((S,), device=device, dtype=dtype)], dim=1)

        gerr = torch.einsum("ij,fj->fi", R_l3, err)
        gerr = torch.einsum("fij,fj->fi", R_chain_left[seed_prefix_idx], gerr)
        mgerr = torch.einsum("fij,fj->fi", r_z_org_batch[seed_prefix_idx], gerr)

        Rz_K = rotation_matrix(dt_sel).to(device=device, dtype=dtype)

        vk_lh = torch.einsum("fij,fj->fi", Rz_K, k_lh_ref[seed_prefix_idx])
        vk_ld = torch.einsum("fij,fj->fi", Rz_K, k_ld_ref[seed_prefix_idx])
        vk_ru = torch.einsum("fij,fj->fi", Rz_K, k_ru_ref[seed_prefix_idx])
        vk_rd = torch.einsum("fij,fj->fi", Rz_K, k_rd_ref[seed_prefix_idx])

        klu = p_l2_u_batch[seed_prefix_idx] + mgerr
        klh = klu + vk_lh
        kld = klu + vk_ld
        kru = klu + vk_ru
        krd = klu + vk_rd

        # Keep joint heights from the B/K vectors. Only the ring hole lies on block_d.
        klh[:, 2] = z_ring[seed_prefix_idx]

        delta_u10 = klh[:, :2] - u10[seed_prefix_idx]
        d10_sq = (delta_u10 * delta_u10).sum(dim=1)
        ok_u10 = d10_sq <= (allowance_u10 * allowance_u10)
        ok_idx = torch.nonzero(ok_u10, as_tuple=False).flatten()
        if collect_details:
            u10_counts = torch.bincount(seed_prefix_idx[ok_idx], minlength=P).to(device=device, dtype=torch.int64)
            u10_pass_count += u10_counts
        if ok_idx.numel() == 0:
            profile_geom_u10_time += _maybe_profile_elapsed(t0, device, profile_timing, geom_u10_events)
            if debug:
                print(
                    f"[K COUNT BATCH] k={ks}:{ke}/{K_total} "
                    f"count_min={int(counts.min().item())} "
                    f"count_max={int(counts.max().item())}"
            )
            continue
        profile_geom_u10_time += _maybe_profile_elapsed(t0, device, profile_timing, geom_u10_events)

        t0 = _maybe_profile_start(device, profile_timing)
        prefix_idx = seed_prefix_idx[ok_idx]

        kld_sel = kld[ok_idx] - p_l2_d_batch[prefix_idx]
        kru_sel = kru[ok_idx] - p_r2_u_batch[prefix_idx]
        krd_sel = krd[ok_idx] - p_r2_d_batch[prefix_idx]

        r_z_org_sel = r_z_org_batch[prefix_idx]
        Rz_A1_sel = Rz_A1_batch[prefix_idx]
        Rz_B1_sel = Rz_B1_batch[prefix_idx]
        Rz_A3_sel = Rz_A3_batch[prefix_idx]
        Rz_B2_sel = Rz_B2_batch[prefix_idx]

        tmp = torch.einsum("fij,fj->fi", r_z_org_sel.transpose(1, 2), kld_sel)
        tmp = torch.einsum("fij,fj->fi", Rz_B1_sel.transpose(1, 2), tmp)
        tmp = torch.einsum("fij,fj->fi", Rz_A1_sel.transpose(1, 2), tmp)
        local_left = torch.einsum("ij,fj->fi", R_l3.T, tmp)

        dx_l = -local_left[:, 0]
        dy_l = -local_left[:, 1]

        tmp_ru = torch.einsum("fij,fj->fi", r_z_org_sel.transpose(1, 2), kru_sel)
        tmp_ru = torch.einsum("fij,fj->fi", Rz_B2_sel.transpose(1, 2), tmp_ru)
        tmp_ru = torch.einsum("fij,fj->fi", Rz_A3_sel.transpose(1, 2), tmp_ru)
        local_ru = torch.einsum("ij,fj->fi", R_r3.T, tmp_ru)

        dx_ru = local_ru[:, 0]
        dy_ru = -local_ru[:, 1]

        tmp_rd = torch.einsum("fij,fj->fi", r_z_org_sel.transpose(1, 2), krd_sel)
        tmp_rd = torch.einsum("fij,fj->fi", Rz_B2_sel.transpose(1, 2), tmp_rd)
        tmp_rd = torch.einsum("fij,fj->fi", Rz_A3_sel.transpose(1, 2), tmp_rd)
        local_rd = torch.einsum("ij,fj->fi", R_r3.T, tmp_rd)

        dx_rd = local_rd[:, 0]
        dy_rd = -local_rd[:, 1]

        b1_ud_sel = b1_ud_batch[prefix_idx]
        b2_ud_sel = b2_ud_batch[prefix_idx]
        vk_ld_sel = vk_ld[ok_idx]
        vk_rd_minus_ru_sel = vk_rd[ok_idx] - vk_ru[ok_idx]

        dtheta_left_sem = signed_angle_xy_pairs(b1_ud_sel, vk_ld_sel)

        dtheta_right_geom = signed_angle_xy_pairs(b2_ud_sel, vk_rd_minus_ru_sel)
        dtheta_right_sem = -dtheta_right_geom
        profile_post_geom_time += _maybe_profile_elapsed(t0, device, profile_timing, post_geom_events)

        mask_l = _predict_mask_required(predictor, dx_l, dy_l, dtheta_left_sem)
        mask_ru = _predict_mask_required(predictor, dx_ru, dy_ru, dtheta_right_sem)
        mask_rd = _predict_mask_required(predictor, dx_rd, dy_rd, dtheta_right_sem)
        post_ok_sel = mask_l & mask_ru & mask_rd
        if collect_details:
            post_predictor_input_total += int(dx_l.numel()) * 3
            post_predictor_pass_total_tensor += (
                mask_l.sum(dtype=torch.int64)
                + mask_ru.sum(dtype=torch.int64)
                + mask_rd.sum(dtype=torch.int64)
            )

        t0 = _maybe_profile_start(device, profile_timing)
        post_counts = torch.bincount(
            prefix_idx[post_ok_sel],
            minlength=P,
        ).to(device=device, dtype=torch.int64)
        counts += post_counts
        profile_post_geom_time += _maybe_profile_elapsed(t0, device, profile_timing, post_geom_events)

        if debug:
            print(
                f"[K COUNT BATCH] k={ks}:{ke}/{K_total} "
                f"count_min={int(counts.min().item())} "
                f"count_max={int(counts.max().item())}"
            )

    if profile_timing:
        if torch.cuda.is_available() and torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        profile_geom_u10_time += _profile_event_total_no_sync(geom_u10_events, device)
        profile_post_geom_time += _profile_event_total_no_sync(post_geom_events, device)

    if return_details:
        stats_tensor = torch.stack(
            [
                seed_pass_count.sum(),
                u10_pass_count.sum(),
                post_predictor_pass_total_tensor,
                counts.sum(),
            ]
        ).detach().cpu()
        post_predictor_pass_total = int(stats_tensor[2].item())
        return {
            "count": counts,
            "n_k_total": int(K_total),
            "seed_pass_count": seed_pass_count,
            "u10_pass_count": u10_pass_count,
            "seed_predictor_input_total": int(seed_predictor_input_total),
            "seed_predictor_pass_total": int(stats_tensor[0].item()),
            "u10_check_total": int(stats_tensor[0].item()),
            "u10_pass_total": int(stats_tensor[1].item()),
            "post_predictor_input_total": int(post_predictor_input_total),
            "post_predictor_pass_total": int(post_predictor_pass_total),
            "final_pass_total": int(stats_tensor[3].item()),
            "profile_geom_u10_time": profile_geom_u10_time,
            "profile_post_geom_time": profile_post_geom_time,
        }

    return counts
