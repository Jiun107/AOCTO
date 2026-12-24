from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from traditional.common import (
    ErrorGridSpec,
    _predict_mask_required,
    _stage_output_skip_keys,
)
from rotation_utils import rotation_matrix
from assembly.k import signed_angle_xy_pairs


RangeLike = Tuple[float, float] | Sequence[Tuple[float, float]]
MAX_INSCRIBED_BACKEND = "gpu"
MAX_INSCRIBED_VERIFY_WITH_CPU = False
MAX_INSCRIBED_RADIUS_ATOL = 1e-6


def _cupy_cache_dir() -> str:
    cache_dir = os.environ.get("CUPY_CACHE_DIR")
    if cache_dir:
        return cache_dir
    cache_dir = os.path.join(os.getcwd(), ".cupy_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = cache_dir
    return cache_dir


def _require_cupy_edt():
    _cupy_cache_dir()
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import distance_transform_edt as cupy_distance_transform_edt
    except Exception as exc:
        raise RuntimeError(
            "MAX_INSCRIBED_BACKEND='gpu' requires CuPy and cupyx.scipy.ndimage.distance_transform_edt. "
            "Install cupy-cuda12x and CUDA toolkit headers, or use MAX_INSCRIBED_BACKEND='cpu'."
        ) from exc
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            raise RuntimeError("no CUDA devices were reported by CuPy")
    except Exception as exc:
        raise RuntimeError("MAX_INSCRIBED_BACKEND='gpu' requires an available CUDA device") from exc
    return cp, cupy_distance_transform_edt


def _finalize_feasible_err_pool_from_indices(
    feasible_by_row: List[List[np.ndarray]],
    grid: torch.Tensor,
    *,
    pool_size: int,
    device,
    dtype,
) -> torch.Tensor:
    if pool_size <= 0:
        return torch.empty((len(feasible_by_row), 0, 3), device=device, dtype=dtype)
    pool = torch.full((len(feasible_by_row), pool_size, 3), float("nan"), device=device, dtype=dtype)
    for row, parts in enumerate(feasible_by_row):
        if not parts:
            continue
        idx = np.concatenate(parts)
        if idx.size > pool_size:
            idx = idx[np.random.permutation(idx.size)[:pool_size]]
        idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
        vals = grid[idx_t].to(device=device, dtype=dtype)
        pool[row, : int(vals.shape[0]), :] = vals
    return pool.contiguous()


def _as_ranges(ranges: RangeLike) -> List[Tuple[float, float]]:
    if len(ranges) == 2 and not isinstance(ranges[0], (tuple, list)):
        lo, hi = ranges  # type: ignore[misc]
        return [(float(lo), float(hi))]
    return [(float(lo), float(hi)) for lo, hi in ranges]  # type: ignore[union-attr]


def _inclusive_axis(ranges: RangeLike, step: float, *, convert=None) -> np.ndarray:
    vals: List[np.ndarray] = []
    for lo, hi in _as_ranges(ranges):
        n = int(round((hi - lo) / step))
        axis = lo + step * np.arange(n + 1, dtype=np.float64)
        axis[-1] = hi
        vals.append(axis)
    out = np.unique(np.concatenate(vals))
    if convert is not None:
        out = convert(out)
    return out


def _grid_shape_and_sampling(spec: ErrorGridSpec, *, angle_output: str) -> Tuple[Tuple[int, int, int], Tuple[float, float, float]]:
    """Return the grid shape and raw axis spacings for the Euclidean distance transform."""
    if angle_output not in {"deg", "rad"}:
        raise ValueError(f"angle_output must be 'deg' or 'rad', got {angle_output!r}")
    angle_convert = np.deg2rad if angle_output == "rad" else None
    axes = (
        _inclusive_axis(spec.dx, spec.dx_step),
        _inclusive_axis(spec.dy, spec.dy_step),
        _inclusive_axis(spec.dtheta_deg, spec.dtheta_deg_step, convert=angle_convert),
    )
    sampling: List[float] = []
    for axis, name in zip(axes, ("dx", "dy", "dtheta")):
        if axis.size <= 1:
            sampling.append(1.0)
            continue
        diffs = np.diff(axis)
        if not np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-12):
            raise ValueError(
                f"max_inscribed requires a regular {name} grid; disjoint/nonuniform ranges are not supported"
            )
        sampling.append(float(abs(diffs[0])))
    return tuple(int(axis.size) for axis in axes), tuple(sampling)  # type: ignore[return-value]


def _pick_max_inscribed_from_flat_indices_cpu(
    flat_indices: np.ndarray,
    *,
    grid_shape: Tuple[int, int, int],
    sampling: Tuple[float, float, float],
) -> Tuple[int, float]:
    """SciPy CPU implementation; keeps the original padding and sampling semantics."""
    if flat_indices.size == 0:
        return -1, 0.0
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise ImportError(
            "max_inscribed assembly requires scipy; install scipy to use distance_transform_edt"
        ) from exc

    mask = np.zeros(grid_shape, dtype=bool)
    mask.reshape(-1)[flat_indices.astype(np.int64, copy=False)] = True

    # Padding makes the outside of the finite grid an explicit zero region, so
    # the distance also respects the structure boundary, not only internal holes.
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    dist = distance_transform_edt(padded, sampling=sampling)
    dist = dist[1:-1, 1:-1, 1:-1]
    if dist.shape != tuple(grid_shape):
        raise RuntimeError(f"max_inscribed EDT shape mismatch: dist.shape={dist.shape}, grid_shape={grid_shape}")
    dist_flat = dist.reshape(-1)
    center_flat = int(np.argmax(dist_flat))
    radius = float(dist_flat[center_flat])
    return center_flat, radius


def _pick_max_inscribed_from_flat_indices_gpu(
    flat_indices: np.ndarray,
    *,
    grid_shape: Tuple[int, int, int],
    sampling: Tuple[float, float, float],
) -> Tuple[int, float]:
    """CuPy CUDA implementation using cupyx.scipy.ndimage.distance_transform_edt."""
    if flat_indices.size == 0:
        return -1, 0.0
    cp, distance_transform_edt_gpu = _require_cupy_edt()
    flat_np = flat_indices.astype(np.int64, copy=False).reshape(-1)

    flat_gpu = cp.asarray(flat_np)
    mask = cp.zeros(tuple(int(x) for x in grid_shape), dtype=cp.bool_)
    mask.reshape(-1)[flat_gpu] = True
    padded = cp.pad(mask, 1, mode="constant", constant_values=False)
    dist = distance_transform_edt_gpu(
        padded,
        sampling=tuple(float(x) for x in sampling),
        return_distances=True,
        return_indices=False,
        float64_distances=True,
    )
    dist = dist[1:-1, 1:-1, 1:-1]
    if tuple(int(x) for x in dist.shape) != tuple(int(x) for x in grid_shape):
        raise RuntimeError(f"max_inscribed GPU EDT shape mismatch: dist.shape={dist.shape}, grid_shape={grid_shape}")
    dist_flat = dist.reshape(-1)
    max_radius_gpu = cp.max(dist_flat)
    # NumPy argmax returns the first exact maximum in C-order. Use exact GPU
    # maxima here; the radius tolerance is only for CPU/GPU verification, not
    # for admitting slightly smaller centers as equivalent representatives.
    winners = cp.flatnonzero(dist_flat == max_radius_gpu)
    center_flat_gpu = winners[0]
    radius_gpu = dist_flat[center_flat_gpu]
    center_flat = int(center_flat_gpu.get())
    radius = float(radius_gpu.get())
    return center_flat, radius


def _pick_max_inscribed_from_flat_indices(
    flat_indices: np.ndarray,
    *,
    grid_shape: Tuple[int, int, int],
    sampling: Tuple[float, float, float],
    stage_name: str = "unknown",
) -> Tuple[int, float]:
    """Return the flat grid index at the center of the largest inscribed voxel ball."""
    if flat_indices.size == 0:
        return -1, 0.0

    backend = str(MAX_INSCRIBED_BACKEND).lower()
    if backend == "cpu":
        return _pick_max_inscribed_from_flat_indices_cpu(
            flat_indices,
            grid_shape=grid_shape,
            sampling=sampling,
        )
    if backend != "gpu":
        raise ValueError("MAX_INSCRIBED_BACKEND must be 'cpu' or 'gpu', got " f"{MAX_INSCRIBED_BACKEND!r}")

    gpu_center, gpu_radius = _pick_max_inscribed_from_flat_indices_gpu(
        flat_indices,
        grid_shape=grid_shape,
        sampling=sampling,
    )
    if bool(MAX_INSCRIBED_VERIFY_WITH_CPU):
        cpu_center, cpu_radius = _pick_max_inscribed_from_flat_indices_cpu(
            flat_indices,
            grid_shape=grid_shape,
            sampling=sampling,
        )
        radius_ok = abs(float(cpu_radius) - float(gpu_radius)) <= float(MAX_INSCRIBED_RADIUS_ATOL)
        if cpu_center != gpu_center or not radius_ok:
            raise RuntimeError(
                "CPU/GPU max-inscribed mismatch: "
                f"stage_name={stage_name!r}, grid_shape={grid_shape}, sampling={sampling}, "
                f"flat_size={int(flat_indices.size)}, cpu_center_flat={cpu_center}, "
                f"gpu_center_flat={gpu_center}, cpu_radius={cpu_radius}, gpu_radius={gpu_radius}, "
                f"radius_atol={MAX_INSCRIBED_RADIUS_ATOL}"
            )
    return gpu_center, gpu_radius


def _compact_out(out: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: val
        for key, val in out.items()
        if key not in _stage_output_skip_keys()
    }


def _evaluate_k_chunk(
    *,
    cand: torch.Tensor,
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
    predictor,
) -> Dict[str, Any]:
    device = block_u_batch.device
    dtype = block_u_batch.dtype
    P = int(block_u_batch.shape[0])
    C = int(cand.shape[0])
    cand = cand.to(device=device, dtype=dtype)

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

    R_l3 = rotation_matrix(degrees["l3"][2]).to(device=device, dtype=dtype)
    R_r3 = rotation_matrix(degrees["r3"][2]).to(device=device, dtype=dtype)
    allowance_u10 = float(cfg.target_k_allowance_u10)
    R_chain_left = torch.bmm(Rz_B1_batch, Rz_A1_batch)
    multi = {k: v.to(device=device, dtype=dtype) for k, v in multi_standards_batch.items()}
    k_lh_ref = torch.einsum("pij,pj->pi", R_chain_left, multi["klh"])
    k_ld_ref = torch.einsum("pij,pj->pi", R_chain_left, multi["k_ld"])
    k_ru_ref = torch.einsum("pij,pj->pi", R_chain_left, multi["k_ru"])
    k_rd_ref = torch.einsum("pij,pj->pi", R_chain_left, multi["k_rd"])
    u10 = block_u_batch[:, (h1 + 9) % 16, :2].to(device=device, dtype=dtype)
    z_ring = block_d_before_k_batch[:, 0, 2].to(device=device, dtype=dtype)

    seed_mask_c = _predict_mask_required(predictor, cand[:, 0], cand[:, 1], cand[:, 2])

    seed_mask = seed_mask_c.view(1, C).expand(P, C)
    ok_u10 = torch.zeros((P, C), device=device, dtype=torch.bool)
    mask_l = torch.zeros_like(ok_u10)
    mask_ru = torch.zeros_like(ok_u10)
    mask_rd = torch.zeros_like(ok_u10)
    final_mask = torch.zeros_like(ok_u10)
    klh = torch.full((P, C, 3), float("nan"), device=device, dtype=dtype)
    vk_lh = torch.full_like(klh, float("nan"))
    d10 = torch.full((P, C), float("inf"), device=device, dtype=dtype)
    side_offset_sum = torch.full_like(d10, float("inf"))

    seed_cols = torch.nonzero(seed_mask_c, as_tuple=False).flatten()
    seed_pass_count = int(seed_cols.numel())
    u10_pass_count = 0
    post_predictor_input_count = 0
    post_predictor_pass_count = 0

    if seed_pass_count > 0:
        cand_seed = cand[seed_cols]
        S = int(cand_seed.shape[0])
        dx_seed = cand_seed[:, 0].view(1, S).expand(P, S)
        dy_seed = cand_seed[:, 1].view(1, S).expand(P, S)
        dt_seed = cand_seed[:, 2].view(1, S).expand(P, S)
        dz_seed = torch.zeros_like(dx_seed)

        err = torch.stack([-dx_seed, -dy_seed, dz_seed], dim=2)
        gerr = torch.einsum("ij,psj->psi", R_l3, err)
        gerr = torch.einsum("pij,psj->psi", R_chain_left, gerr)
        mgerr = torch.einsum("pij,psj->psi", r_z_org_batch, gerr)

        Rz_K_seed = rotation_matrix(cand_seed[:, 2]).to(device=device, dtype=dtype)
        vk_lh_seed = torch.einsum("sij,pj->psi", Rz_K_seed, k_lh_ref)
        klu_seed = p_l2_u_batch[:, None, :] + mgerr
        klh_seed = klu_seed + vk_lh_seed
        # Keep joint heights from the B/K vectors. Only the ring hole lies on block_d.
        klh_seed[:, :, 2] = z_ring[:, None]

        d10_seed = torch.linalg.norm(klh_seed[:, :, :2] - u10[:, None, :], dim=2)
        ok_u10_seed = d10_seed <= allowance_u10
        ok_u10[:, seed_cols] = ok_u10_seed
        klh[:, seed_cols, :] = klh_seed
        vk_lh[:, seed_cols, :] = vk_lh_seed
        d10[:, seed_cols] = d10_seed

        ring_pos = torch.nonzero(ok_u10_seed, as_tuple=False)
        u10_pass_count = int(ring_pos.shape[0])
        if u10_pass_count > 0:
            rows = ring_pos[:, 0]
            seed_pos = ring_pos[:, 1]
            cols = seed_cols[seed_pos]

            Rz_K_ring = Rz_K_seed[seed_pos]
            klu_ring = klu_seed[rows, seed_pos]
            vk_ld = torch.einsum("fij,fj->fi", Rz_K_ring, k_ld_ref[rows])
            vk_ru = torch.einsum("fij,fj->fi", Rz_K_ring, k_ru_ref[rows])
            vk_rd = torch.einsum("fij,fj->fi", Rz_K_ring, k_rd_ref[rows])

            kld = klu_ring + vk_ld
            kru = klu_ring + vk_ru
            krd = klu_ring + vk_rd

            kld_offset = kld - p_l2_d_batch[rows]
            kru_offset = kru - p_r2_u_batch[rows]
            krd_offset = krd - p_r2_d_batch[rows]

            tmp = torch.einsum("fij,fj->fi", r_z_org_batch[rows].transpose(1, 2), kld_offset)
            tmp = torch.einsum("fij,fj->fi", Rz_B1_batch[rows].transpose(1, 2), tmp)
            tmp = torch.einsum("fij,fj->fi", Rz_A1_batch[rows].transpose(1, 2), tmp)
            local_left = torch.einsum("ij,fj->fi", R_l3.T, tmp)
            dx_l = -local_left[:, 0]
            dy_l = -local_left[:, 1]

            tmp_ru = torch.einsum("fij,fj->fi", r_z_org_batch[rows].transpose(1, 2), kru_offset)
            tmp_ru = torch.einsum("fij,fj->fi", Rz_B2_batch[rows].transpose(1, 2), tmp_ru)
            tmp_ru = torch.einsum("fij,fj->fi", Rz_A3_batch[rows].transpose(1, 2), tmp_ru)
            local_ru = torch.einsum("ij,fj->fi", R_r3.T, tmp_ru)
            dx_ru = local_ru[:, 0]
            dy_ru = -local_ru[:, 1]

            tmp_rd = torch.einsum("fij,fj->fi", r_z_org_batch[rows].transpose(1, 2), krd_offset)
            tmp_rd = torch.einsum("fij,fj->fi", Rz_B2_batch[rows].transpose(1, 2), tmp_rd)
            tmp_rd = torch.einsum("fij,fj->fi", Rz_A3_batch[rows].transpose(1, 2), tmp_rd)
            local_rd = torch.einsum("ij,fj->fi", R_r3.T, tmp_rd)
            dx_rd = local_rd[:, 0]
            dy_rd = -local_rd[:, 1]

            b1_ud = b1_ud_batch[rows]
            b2_ud = b2_ud_batch[rows]
            dtheta_left_sem = signed_angle_xy_pairs(b1_ud, vk_ld)
            dtheta_right_sem = -signed_angle_xy_pairs(b2_ud, vk_rd - vk_ru)

            joint_dx = torch.cat([dx_l, dx_ru, dx_rd], dim=0)
            joint_dy = torch.cat([dy_l, dy_ru, dy_rd], dim=0)
            joint_dtheta = torch.cat(
                [dtheta_left_sem, dtheta_right_sem, dtheta_right_sem],
                dim=0,
            )
            joint_mask = _predict_mask_required(predictor, joint_dx, joint_dy, joint_dtheta).reshape(3, u10_pass_count)

            mask_l_ring = joint_mask[0]
            mask_ru_ring = joint_mask[1]
            mask_rd_ring = joint_mask[2]
            joint_ok = mask_l_ring & mask_ru_ring & mask_rd_ring
            mask_l[rows, cols] = mask_l_ring
            mask_ru[rows, cols] = mask_ru_ring
            mask_rd[rows, cols] = mask_rd_ring
            final_mask[rows[joint_ok], cols[joint_ok]] = True
            side_offset_sum[rows, cols] = (
                torch.linalg.norm(klu_ring[:, :2] - p_l2_u_batch[rows, :2], dim=1)
                + torch.linalg.norm(kru[:, :2] - p_r2_u_batch[rows, :2], dim=1)
            )
            post_predictor_input_count = int(joint_dx.numel())
            post_predictor_pass_count = int(joint_mask.count_nonzero())

    return {
        "final_mask": final_mask,
        "seed_mask": seed_mask,
        "ok_u10": ok_u10,
        "mask_l": mask_l,
        "mask_ru": mask_ru,
        "mask_rd": mask_rd,
        "klh": klh,
        "vk_lh": vk_lh,
        "d10": d10,
        "side_offset_sum": side_offset_sum,
        "seed_predictor_input_count": int(C),
        "seed_predictor_pass_count": int(seed_pass_count),
        "u10_check_count": int(P * seed_pass_count),
        "u10_pass_count": int(u10_pass_count),
        "post_predictor_input_count": int(post_predictor_input_count),
        "post_predictor_pass_count": int(post_predictor_pass_count),
    }
