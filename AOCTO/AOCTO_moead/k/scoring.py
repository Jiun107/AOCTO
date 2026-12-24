from __future__ import annotations


import torch

from assembly.k import (
    recover_k_left_semantic_flat,
    recover_k_right_semantic_flat,
    signed_angle_xy_pairs,
)
from rotation_utils.geom_utils import rotation_matrix
from tri_insertion.next_b1 import (
    count_b1_rigid_feasible_batch_triangle_rhs,
)


K_FINAL_SELECT_OBJECTIVE_SEMANTICS = (
    "future_tolerance",
    "relative_error",
    "ring_hole_offset",
)


def _k_count_score(counts: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    # A count of 10,000 maps to zero before clipping to [-1, 1].
    count_raw = counts.to(dtype=dtype)
    score = 2.0 * torch.log10((count_raw + 1.0) / 10001.0)
    return torch.clamp(score, min=-1.0, max=1.0)


def _offset_score(offset_sum: torch.Tensor, ref: float) -> torch.Tensor:
    if ref <= 0:
        raise ValueError("offset reference must be > 0")
    return torch.clamp(1.0 - offset_sum / float(ref), min=-1.0, max=1.0)


def build_next_block_u_from_k_batch(
    frozen_ctx,
    klh_batch: torch.Tensor,  # (B,3)
    cfg,
) -> torch.Tensor:
    """Insert the K hole at index 9 and advance all ring joints by one ring width along Z."""
    if klh_batch.ndim != 2 or klh_batch.shape[1] != 3:
        raise ValueError("klh_batch must have shape (B, 3).")

    B = klh_batch.shape[0]
    device = klh_batch.device
    dtype = klh_batch.dtype

    block_d_base = frozen_ctx.block_d_fixed_before_k.to(device=device, dtype=dtype)
    block_d_final_batch = block_d_base.unsqueeze(0).expand(B, -1, -1).clone()

    block_d_final_batch[:, 9, :] = klh_batch

    ring_width = float(getattr(cfg, "ring_width", 1500.0))

    block_u_next_batch = block_d_final_batch.clone()
    block_u_next_batch[:, :, 2] += ring_width
    return block_u_next_batch


def evaluate_k_batch_from_frozen(
    frozen_ctx,
    cfg,
    *,
    dx_k_batch: torch.Tensor,
    dy_k_batch: torch.Tensor,
    dtheta_k_batch: torch.Tensor,
    predictor,
    next_h1: int,
    next_h2: int,
    next_h3: int,
    infeasible_penalty: float = -1e12,
    b1_pos_chunk: int = 512,
    b1_theta_chunk: int = 8,
    profile=None,
    debug: bool = False,
):
    """Check K poses against one fixed B1/B2 pair and score their effect on next-ring B1."""

    if dx_k_batch.ndim != 1 or dy_k_batch.ndim != 1 or dtheta_k_batch.ndim != 1:
        raise ValueError("dx_k_batch, dy_k_batch, and dtheta_k_batch must be one-dimensional.")

    B = dx_k_batch.shape[0]
    if not (dy_k_batch.shape[0] == B and dtheta_k_batch.shape[0] == B):
        raise ValueError("dx_k_batch, dy_k_batch, and dtheta_k_batch must have equal lengths.")

    device = frozen_ctx.block_d_fixed_before_k.device
    dtype = frozen_ctx.block_d_fixed_before_k.dtype

    dx = dx_k_batch.to(device=device, dtype=dtype)
    dy = dy_k_batch.to(device=device, dtype=dtype)
    dtheta = dtheta_k_batch.to(device=device, dtype=dtype)
    dz = torch.zeros_like(dx)

    # Keep the penalty for any pose rejected by a later check.
    F = torch.full((B, 3), infeasible_penalty, device=device, dtype=dtype)
    feasible_mask = torch.zeros((B,), device=device, dtype=torch.bool)
    next_b1_count = torch.zeros((B,), device=device, dtype=torch.int64)
    side_offset_sum_out = torch.full((B,), float("nan"), device=device, dtype=dtype)
    ring_offset_sum_out = torch.full((B,), float("nan"), device=device, dtype=dtype)
    if profile is not None:
        profile["eval_candidates"] = int(profile.get("eval_candidates", 0)) + int(B)

    klh_out = torch.empty((B, 3), device=device, dtype=dtype)
    klu_out = torch.empty((B, 3), device=device, dtype=dtype)
    kld_out = torch.empty((B, 3), device=device, dtype=dtype)
    kru_out = torch.empty((B, 3), device=device, dtype=dtype)
    krd_out = torch.empty((B, 3), device=device, dtype=dtype)

    # Test the proposed joint error with the inclined seam predictor.
    seed_mask, seed_prob = predictor.predict_mask(dx, dy, dtheta, return_prob=True)
    if profile is not None:
        profile["seed_predictor_input"] = int(profile.get("seed_predictor_input", 0)) + int(B)
    seed_mask = seed_mask.to(device=device)
    if profile is not None:
        profile["seed_predictor_pass"] = int(profile.get("seed_predictor_pass", 0)) + int(
            seed_mask.sum().item()
        )

    if debug:
        print(f"[K BATCH EVAL] seed_pass={int(seed_mask.sum().item())}/{B}")

    if not seed_mask.any():
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
            "klh": klh_out,
            "klu": klu_out,
            "kld": kld_out,
            "kru": kru_out,
            "krd": krd_out,
        }

    idx0 = torch.nonzero(seed_mask, as_tuple=False).squeeze(1)

    dx_f = dx[idx0]
    dy_f = dy[idx0]
    dtheta_f = dtheta[idx0]
    dz_f = dz[idx0]

    allowance_u10 = float(
        getattr(
            cfg,
            "target_k_allowance_u10",
            getattr(cfg, "k_allowance_u10", getattr(cfg, "allowance", 0.8)),
        )
    )

    theta_l3 = frozen_ctx.degrees["l3"][2]
    R_l3 = rotation_matrix(theta_l3).to(device=device, dtype=dtype)

    if "r3" in frozen_ctx.degrees:
        theta_r3 = frozen_ctx.degrees["r3"][2]
    else:
        theta_r3 = torch.tensor(171.25 * torch.pi / 180.0, device=device, dtype=dtype)
    R_r3 = rotation_matrix(theta_r3).to(device=device, dtype=dtype)

    r_z_org = frozen_ctx.r_z_org.to(device=device, dtype=dtype)
    Rz_A1 = frozen_ctx.Rz_A1.to(device=device, dtype=dtype)
    Rz_B1 = frozen_ctx.Rz_B1.to(device=device, dtype=dtype)
    Rz_A3 = frozen_ctx.Rz_A3.to(device=device, dtype=dtype)
    Rz_B2 = frozen_ctx.Rz_B2.to(device=device, dtype=dtype)

    p_l2_u = frozen_ctx.p_l2_u.to(device=device, dtype=dtype)
    p_l2_d = frozen_ctx.p_l2_d.to(device=device, dtype=dtype)
    p_r2_u = frozen_ctx.p_r2_u.to(device=device, dtype=dtype)
    p_r2_d = frozen_ctx.p_r2_d.to(device=device, dtype=dtype)

    b1_ud = frozen_ctx.b1_ud.to(device=device, dtype=dtype)
    b2_ud = frozen_ctx.b2_ud.to(device=device, dtype=dtype)

    u10 = frozen_ctx.u10.to(device=device, dtype=dtype)
    z_ring = frozen_ctx.block_d_fixed_before_k[0, 2]

    R_chain_left = Rz_B1 @ Rz_A1

    k_lh_ref = R_chain_left @ frozen_ctx.multi_standards["klh"].to(device=device, dtype=dtype)
    k_ld_ref = R_chain_left @ frozen_ctx.multi_standards["k_ld"].to(device=device, dtype=dtype)
    k_ru_ref = R_chain_left @ frozen_ctx.multi_standards["k_ru"].to(device=device, dtype=dtype)
    k_rd_ref = R_chain_left @ frozen_ctx.multi_standards["k_rd"].to(device=device, dtype=dtype)

    # Transform the local joint displacement into global coordinates.
    err = torch.stack([-dx_f, -dy_f, dz_f], dim=1)  # (M,3)

    gerr = torch.einsum("ij,mj->mi", R_l3, err)
    gerr = torch.einsum("ij,mj->mi", R_chain_left, gerr)
    mgerr = torch.einsum("ij,mj->mi", r_z_org, gerr)

    Rz_K = rotation_matrix(dtheta_f).to(device=device, dtype=dtype)  # (M,3,3)

    vk_lh = torch.einsum("mij,j->mi", Rz_K, k_lh_ref)
    vk_ld = torch.einsum("mij,j->mi", Rz_K, k_ld_ref)
    vk_ru = torch.einsum("mij,j->mi", Rz_K, k_ru_ref)
    vk_rd = torch.einsum("mij,j->mi", Rz_K, k_rd_ref)

    klu = p_l2_u[None, :] + mgerr
    klh = klu + vk_lh
    kld = klu + vk_ld
    kru = klu + vk_ru
    krd = klu + vk_rd

    # Keep joint heights from the B/K vectors. Only the ring hole lies on block_d.
    klh[:, 2] = z_ring

    klh_out[idx0] = klh
    klu_out[idx0] = klu
    kld_out[idx0] = kld
    kru_out[idx0] = kru
    krd_out[idx0] = krd

    # Check the XY distance between the K ring hole and U10.
    d10 = torch.linalg.norm(klh[:, :2] - u10[None, :], dim=1)
    ok_u10 = d10 <= allowance_u10
    if profile is not None:
        profile["u10_check_total"] = int(profile.get("u10_check_total", 0)) + int(idx0.numel())
        profile["u10_pass"] = int(profile.get("u10_pass", 0)) + int(ok_u10.sum().item())

    if not ok_u10.any():
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
            "klh": klh_out,
            "klu": klu_out,
            "kld": kld_out,
            "kru": kru_out,
            "krd": krd_out,
        }

    idx1_local = torch.nonzero(ok_u10, as_tuple=False).squeeze(1)
    idx1 = idx0[idx1_local]

    klu = klu[idx1_local]
    klh = klh[idx1_local]
    kld = kld[idx1_local]
    kru = kru[idx1_local]
    krd = krd[idx1_local]
    d10 = d10[idx1_local]

    # Measure the upper and lower joint displacements on both sides of K.
    klu_offset = klu - p_l2_u[None, :]
    kld_offset = kld - p_l2_d[None, :]
    kru_offset = kru - p_r2_u[None, :]
    krd_offset = krd - p_r2_d[None, :]

    # Recover the remaining joint errors in the coordinate systems used by the predictor.
    M = klu.shape[0]

    dx_l, dy_l, dz_l, _ = recover_k_left_semantic_flat(
        kld_offset,
        r_z_org=r_z_org,
        Rz_A1=Rz_A1,
        Rz_B1=Rz_B1.unsqueeze(0).expand(M, -1, -1),
        R_l3=R_l3,
    )

    dx_ru, dy_ru, dz_ru, _ = recover_k_right_semantic_flat(
        kru_offset,
        r_z_org=r_z_org,
        Rz_A3=Rz_A3,
        Rz_B2=Rz_B2.unsqueeze(0).expand(M, -1, -1),
        R_r3=R_r3,
    )

    dx_rd, dy_rd, dz_rd, _ = recover_k_right_semantic_flat(
        krd_offset,
        r_z_org=r_z_org,
        Rz_A3=Rz_A3,
        Rz_B2=Rz_B2.unsqueeze(0).expand(M, -1, -1),
        R_r3=R_r3,
    )

    dtheta_left_sem = signed_angle_xy_pairs(
        b1_ud.unsqueeze(0).expand(M, -1),
        vk_ld[idx1_local],
    )

    dtheta_right_geom = signed_angle_xy_pairs(
        b2_ud.unsqueeze(0).expand(M, -1),
        (vk_rd - vk_ru)[idx1_local],
    )
    dtheta_right_sem = -dtheta_right_geom

    # Check the three remaining inclined joints.
    mask_l, _ = predictor.predict_mask(dx_l, dy_l, dtheta_left_sem, return_prob=True)
    mask_ru, _ = predictor.predict_mask(dx_ru, dy_ru, dtheta_right_sem, return_prob=True)
    mask_rd, _ = predictor.predict_mask(dx_rd, dy_rd, dtheta_right_sem, return_prob=True)
    if profile is not None:
        profile["post_predictor_input"] = (
            int(profile.get("post_predictor_input", 0)) + int(dx_l.numel()) * 3
        )
        profile["post_predictor_pass"] = int(profile.get("post_predictor_pass", 0)) + int(
            mask_l.sum().item() + mask_ru.sum().item() + mask_rd.sum().item()
        )

    seam_ok = (mask_l & mask_ru & mask_rd).to(device=device)

    if not seam_ok.any():
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
            "klh": klh_out,
            "klu": klu_out,
            "kld": kld_out,
            "kru": kru_out,
            "krd": krd_out,
        }

    idx2_local = torch.nonzero(seam_ok, as_tuple=False).squeeze(1)
    idx2 = idx1[idx2_local]

    klu = klu[idx2_local]
    klh = klh[idx2_local]
    kld = kld[idx2_local]
    kru = kru[idx2_local]
    krd = krd[idx2_local]
    d10 = d10[idx2_local]

    klu_offset = klu_offset[idx2_local]
    kru_offset = kru_offset[idx2_local]

    # Sum the XY offsets of the two upper joints.
    left_up_xy = torch.linalg.norm(klu_offset[:, :2], dim=1)
    right_up_xy = torch.linalg.norm(kru_offset[:, :2], dim=1)
    side_offset_sum = left_up_xy + right_up_xy

    # Advance the ring and count feasible three-hole poses for next-ring B1.
    block_u_next_batch = build_next_block_u_from_k_batch(
        frozen_ctx,
        klh,
        cfg,
    )

    counts_details = count_b1_rigid_feasible_batch_triangle_rhs(
        block_u_next_batch,
        cfg,
        h1=next_h1,
        h2=next_h2,
        h3=next_h3,
        return_details=True,
        pos_chunk=b1_pos_chunk,
        theta_chunk=b1_theta_chunk,
        debug=False,
    )
    counts = counts_details["count"]
    if profile is not None:
        profile["next_ring_check_total"] = int(profile.get("next_ring_check_total", 0)) + int(
            idx2.numel()
        ) * int(counts_details["n_total_cases"].item())
        profile["next_ring_pass"] = int(profile.get("next_ring_pass", 0)) + int(counts.sum().item())
        profile["final_pass"] = int(profile.get("final_pass", 0)) + int((counts > 0).sum().item())

    count_score = _k_count_score(counts, dtype=dtype)
    side_ref = float(
        getattr(cfg, "target_k_side_offset_ref", getattr(cfg, "k_side_offset_ref", 2.35))
    )
    ring_ref = float(
        getattr(cfg, "target_k_ring_offset_ref", getattr(cfg, "k_ring_offset_ref", 0.8))
    )
    relative_error_score = _offset_score(side_offset_sum, side_ref)
    hole_offset_score = _offset_score(d10, ring_ref)

    obj1 = count_score
    obj2 = relative_error_score
    obj3 = hole_offset_score
    downstream_ok = counts > 0
    objective_idx = idx2[downstream_ok]

    F[objective_idx, 0] = obj1[downstream_ok]
    F[objective_idx, 1] = obj2[downstream_ok]
    F[objective_idx, 2] = obj3[downstream_ok]

    next_b1_count[idx2] = counts
    feasible_mask[objective_idx] = True
    side_offset_sum_out[idx2] = side_offset_sum
    ring_offset_sum_out[idx2] = d10

    return {
        "F": F,
        "feasible": feasible_mask,
        "next_b1_count": next_b1_count,
        "count_score": torch.full((B,), float("nan"), device=device, dtype=dtype).scatter(
            0, idx2, count_score
        ),
        "side_offset_sum": side_offset_sum_out,
        "relative_error_score": torch.full((B,), float("nan"), device=device, dtype=dtype).scatter(
            0, idx2, relative_error_score
        ),
        "ring_offset_sum": ring_offset_sum_out,
        "hole_offset_score": torch.full((B,), float("nan"), device=device, dtype=dtype).scatter(
            0, idx2, hole_offset_score
        ),
        "klh": klh_out,
        "klu": klu_out,
        "kld": kld_out,
        "kru": kru_out,
        "krd": krd_out,
    }


def _stack_frozen_attr(frozen_list, name: str, *, device, dtype) -> torch.Tensor:
    return torch.stack(
        [getattr(ctx, name).to(device=device, dtype=dtype) for ctx in frozen_list],
        dim=0,
    ).contiguous()


def _stack_frozen_multi(frozen_list, name: str, *, device, dtype) -> torch.Tensor:
    return torch.stack(
        [ctx.multi_standards[name].to(device=device, dtype=dtype) for ctx in frozen_list],
        dim=0,
    ).contiguous()


@torch.no_grad()
def evaluate_k_batch_from_frozen_many(
    frozen_list,
    cfg,
    *,
    X_batch: torch.Tensor,
    predictor,
    next_h1: int,
    next_h2: int,
    next_h3: int,
    infeasible_penalty: float = -1e12,
    b1_pos_chunk: int = 1024,
    b1_theta_chunk: int = 8,
    profile=None,
    debug: bool = False,
):
    """Evaluate K candidates for many prefix states as one batched objective."""

    if len(frozen_list) == 0:
        raise ValueError("frozen_list must not be empty")
    X_batch = torch.as_tensor(X_batch)
    if X_batch.ndim != 3 or int(X_batch.shape[0]) != len(frozen_list) or int(X_batch.shape[2]) != 3:
        raise ValueError(
            "X_batch must have shape (P,N,3) with P=len(frozen_list), "
            f"got {tuple(X_batch.shape)} and P={len(frozen_list)}"
        )

    P, N, _ = X_batch.shape
    device = frozen_list[0].block_d_fixed_before_k.device
    dtype = frozen_list[0].block_d_fixed_before_k.dtype

    X = X_batch.to(device=device, dtype=dtype)
    dx = X[:, :, 0]
    dy = X[:, :, 1]
    dtheta = X[:, :, 2]

    F = torch.full((P, N, 3), float(infeasible_penalty), device=device, dtype=dtype)
    feasible_mask = torch.zeros((P, N), device=device, dtype=torch.bool)
    next_b1_count = torch.zeros((P, N), device=device, dtype=torch.int64)
    side_offset_sum_out = torch.full((P, N), float("nan"), device=device, dtype=dtype)
    ring_offset_sum_out = torch.full((P, N), float("nan"), device=device, dtype=dtype)
    if profile is not None:
        profile["eval_candidates"] = int(profile.get("eval_candidates", 0)) + int(P * N)

    flat_dx = dx.reshape(-1)
    flat_dy = dy.reshape(-1)
    flat_dt = dtheta.reshape(-1)

    seed_mask, _ = predictor.predict_mask(flat_dx, flat_dy, flat_dt, return_prob=True)
    if profile is not None:
        profile["seed_predictor_input"] = int(profile.get("seed_predictor_input", 0)) + int(
            flat_dx.numel()
        )
    seed_mask = seed_mask.to(device=device, dtype=torch.bool).reshape(P, N)
    if profile is not None:
        profile["seed_predictor_pass"] = int(profile.get("seed_predictor_pass", 0)) + int(
            seed_mask.sum().item()
        )
    if not bool(seed_mask.any().item()):
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
        }

    seed_idx = torch.nonzero(seed_mask.reshape(-1), as_tuple=False).flatten()
    prefix_idx = torch.div(seed_idx, N, rounding_mode="floor")
    cand_idx = seed_idx - prefix_idx * N
    S = int(seed_idx.numel())

    dx_f = dx[prefix_idx, cand_idx]
    dy_f = dy[prefix_idx, cand_idx]
    dt_f = dtheta[prefix_idx, cand_idx]
    dz_f = torch.zeros((S,), device=device, dtype=dtype)

    allowance_u10 = float(
        getattr(
            cfg,
            "target_k_allowance_u10",
            getattr(cfg, "k_allowance_u10", getattr(cfg, "allowance", 0.8)),
        )
    )

    degrees = frozen_list[0].degrees
    theta_l3 = degrees["l3"][2]
    R_l3 = rotation_matrix(theta_l3).to(device=device, dtype=dtype)
    if "r3" in degrees:
        theta_r3 = degrees["r3"][2]
    else:
        theta_r3 = torch.tensor(171.25 * torch.pi / 180.0, device=device, dtype=dtype)
    R_r3 = rotation_matrix(theta_r3).to(device=device, dtype=dtype)

    block_d_fixed = _stack_frozen_attr(
        frozen_list, "block_d_fixed_before_k", device=device, dtype=dtype
    )
    r_z_org = _stack_frozen_attr(frozen_list, "r_z_org", device=device, dtype=dtype)
    Rz_A1 = _stack_frozen_attr(frozen_list, "Rz_A1", device=device, dtype=dtype)
    Rz_B1 = _stack_frozen_attr(frozen_list, "Rz_B1", device=device, dtype=dtype)
    Rz_A3 = _stack_frozen_attr(frozen_list, "Rz_A3", device=device, dtype=dtype)
    Rz_B2 = _stack_frozen_attr(frozen_list, "Rz_B2", device=device, dtype=dtype)

    p_l2_u = _stack_frozen_attr(frozen_list, "p_l2_u", device=device, dtype=dtype)
    p_l2_d = _stack_frozen_attr(frozen_list, "p_l2_d", device=device, dtype=dtype)
    p_r2_u = _stack_frozen_attr(frozen_list, "p_r2_u", device=device, dtype=dtype)
    p_r2_d = _stack_frozen_attr(frozen_list, "p_r2_d", device=device, dtype=dtype)

    b1_ud = _stack_frozen_attr(frozen_list, "b1_ud", device=device, dtype=dtype)
    b2_ud = _stack_frozen_attr(frozen_list, "b2_ud", device=device, dtype=dtype)
    u10 = _stack_frozen_attr(frozen_list, "u10", device=device, dtype=dtype)
    z_ring = block_d_fixed[:, 0, 2]

    R_chain_left = torch.bmm(Rz_B1, Rz_A1)
    k_lh_ref = torch.einsum(
        "pij,pj->pi",
        R_chain_left,
        _stack_frozen_multi(frozen_list, "klh", device=device, dtype=dtype),
    )
    k_ld_ref = torch.einsum(
        "pij,pj->pi",
        R_chain_left,
        _stack_frozen_multi(frozen_list, "k_ld", device=device, dtype=dtype),
    )
    k_ru_ref = torch.einsum(
        "pij,pj->pi",
        R_chain_left,
        _stack_frozen_multi(frozen_list, "k_ru", device=device, dtype=dtype),
    )
    k_rd_ref = torch.einsum(
        "pij,pj->pi",
        R_chain_left,
        _stack_frozen_multi(frozen_list, "k_rd", device=device, dtype=dtype),
    )

    err = torch.stack([-dx_f, -dy_f, dz_f], dim=1)
    gerr = torch.einsum("ij,fj->fi", R_l3, err)
    gerr = torch.einsum("fij,fj->fi", R_chain_left[prefix_idx], gerr)
    mgerr = torch.einsum("fij,fj->fi", r_z_org[prefix_idx], gerr)

    Rz_K = rotation_matrix(dt_f).to(device=device, dtype=dtype)
    vk_lh = torch.einsum("fij,fj->fi", Rz_K, k_lh_ref[prefix_idx])
    vk_ld = torch.einsum("fij,fj->fi", Rz_K, k_ld_ref[prefix_idx])
    vk_ru = torch.einsum("fij,fj->fi", Rz_K, k_ru_ref[prefix_idx])
    vk_rd = torch.einsum("fij,fj->fi", Rz_K, k_rd_ref[prefix_idx])

    klu = p_l2_u[prefix_idx] + mgerr
    klh = klu + vk_lh
    kld = klu + vk_ld
    kru = klu + vk_ru
    krd = klu + vk_rd

    # Keep joint heights from the B/K vectors. Only the ring hole lies on block_d.
    klh[:, 2] = z_ring[prefix_idx]

    d10 = torch.linalg.norm(klh[:, :2] - u10[prefix_idx], dim=1)
    ok_u10 = d10 <= allowance_u10
    if profile is not None:
        profile["u10_check_total"] = int(profile.get("u10_check_total", 0)) + int(seed_idx.numel())
        profile["u10_pass"] = int(profile.get("u10_pass", 0)) + int(ok_u10.sum().item())
    if not bool(ok_u10.any().item()):
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
        }

    prefix_idx_u10 = prefix_idx[ok_u10]
    seed_idx_u10 = seed_idx[ok_u10]
    kld_sel = kld[ok_u10] - p_l2_d[prefix_idx_u10]
    kru_sel = kru[ok_u10] - p_r2_u[prefix_idx_u10]
    krd_sel = krd[ok_u10] - p_r2_d[prefix_idx_u10]

    tmp = torch.einsum("fij,fj->fi", r_z_org[prefix_idx_u10].transpose(1, 2), kld_sel)
    tmp = torch.einsum("fij,fj->fi", Rz_B1[prefix_idx_u10].transpose(1, 2), tmp)
    tmp = torch.einsum("fij,fj->fi", Rz_A1[prefix_idx_u10].transpose(1, 2), tmp)
    local_left = torch.einsum("ij,fj->fi", R_l3.T, tmp)
    dx_l = -local_left[:, 0]
    dy_l = -local_left[:, 1]

    tmp_ru = torch.einsum("fij,fj->fi", r_z_org[prefix_idx_u10].transpose(1, 2), kru_sel)
    tmp_ru = torch.einsum("fij,fj->fi", Rz_B2[prefix_idx_u10].transpose(1, 2), tmp_ru)
    tmp_ru = torch.einsum("fij,fj->fi", Rz_A3[prefix_idx_u10].transpose(1, 2), tmp_ru)
    local_ru = torch.einsum("ij,fj->fi", R_r3.T, tmp_ru)
    dx_ru = local_ru[:, 0]
    dy_ru = -local_ru[:, 1]

    tmp_rd = torch.einsum("fij,fj->fi", r_z_org[prefix_idx_u10].transpose(1, 2), krd_sel)
    tmp_rd = torch.einsum("fij,fj->fi", Rz_B2[prefix_idx_u10].transpose(1, 2), tmp_rd)
    tmp_rd = torch.einsum("fij,fj->fi", Rz_A3[prefix_idx_u10].transpose(1, 2), tmp_rd)
    local_rd = torch.einsum("ij,fj->fi", R_r3.T, tmp_rd)
    dx_rd = local_rd[:, 0]
    dy_rd = -local_rd[:, 1]

    vk_ld_sel = vk_ld[ok_u10]
    vk_rd_minus_ru_sel = vk_rd[ok_u10] - vk_ru[ok_u10]
    dtheta_left_sem = signed_angle_xy_pairs(b1_ud[prefix_idx_u10], vk_ld_sel)
    dtheta_right_geom = signed_angle_xy_pairs(b2_ud[prefix_idx_u10], vk_rd_minus_ru_sel)
    dtheta_right_sem = -dtheta_right_geom

    mask_l = predictor.predict_mask(dx_l, dy_l, dtheta_left_sem, return_prob=True)[0]
    mask_ru = predictor.predict_mask(dx_ru, dy_ru, dtheta_right_sem, return_prob=True)[0]
    mask_rd = predictor.predict_mask(dx_rd, dy_rd, dtheta_right_sem, return_prob=True)[0]
    if profile is not None:
        profile["post_predictor_input"] = (
            int(profile.get("post_predictor_input", 0)) + int(dx_l.numel()) * 3
        )
        profile["post_predictor_pass"] = int(profile.get("post_predictor_pass", 0)) + int(
            mask_l.sum().item() + mask_ru.sum().item() + mask_rd.sum().item()
        )
    seam_ok = (mask_l & mask_ru & mask_rd).to(device=device, dtype=torch.bool)
    if not bool(seam_ok.any().item()):
        return {
            "F": F,
            "feasible": feasible_mask,
            "next_b1_count": next_b1_count,
            "side_offset_sum": side_offset_sum_out,
            "ring_offset_sum": ring_offset_sum_out,
        }

    final_prefix_idx = prefix_idx_u10[seam_ok]
    final_seed_idx = seed_idx_u10[seam_ok]
    final_klh = klh[ok_u10][seam_ok]
    final_klu = klu[ok_u10][seam_ok]
    final_kru = kru[ok_u10][seam_ok]
    final_d10 = d10[ok_u10][seam_ok]

    block_u_next_batch = block_d_fixed[final_prefix_idx].clone()
    block_u_next_batch[:, 9, :] = final_klh
    block_u_next_batch[:, :, 2] += float(getattr(cfg, "ring_width", 1500.0))

    counts_details = count_b1_rigid_feasible_batch_triangle_rhs(
        block_u_next_batch,
        cfg,
        h1=next_h1,
        h2=next_h2,
        h3=next_h3,
        return_details=True,
        pos_chunk=b1_pos_chunk,
        theta_chunk=b1_theta_chunk,
        debug=False,
    )
    counts = counts_details["count"]
    if profile is not None:
        profile["next_ring_check_total"] = int(profile.get("next_ring_check_total", 0)) + int(
            final_seed_idx.numel()
        ) * int(counts_details["n_total_cases"].item())
        profile["next_ring_pass"] = int(profile.get("next_ring_pass", 0)) + int(counts.sum().item())

    klu_offset = final_klu - p_l2_u[final_prefix_idx]
    kru_offset = final_kru - p_r2_u[final_prefix_idx]
    side_offset_sum = torch.linalg.norm(klu_offset[:, :2], dim=1) + torch.linalg.norm(
        kru_offset[:, :2], dim=1
    )

    count_score = _k_count_score(counts, dtype=dtype)
    side_ref = float(
        getattr(
            cfg,
            "target_k_side_offset_ref",
            getattr(cfg, "k_side_offset_ref", 2.35),
        )
    )
    ring_ref = float(
        getattr(cfg, "target_k_ring_offset_ref", getattr(cfg, "k_ring_offset_ref", 0.8))
    )
    relative_error_score = _offset_score(side_offset_sum, side_ref)
    hole_offset_score = _offset_score(final_d10, ring_ref)

    F_flat = F.reshape(P * N, 3)
    feasible_flat = feasible_mask.reshape(P * N)
    next_flat = next_b1_count.reshape(P * N)
    side_offset_sum_flat = side_offset_sum_out.reshape(P * N)
    ring_offset_sum_flat = ring_offset_sum_out.reshape(P * N)
    downstream_ok = counts > 0
    objective_idx = final_seed_idx[downstream_ok]
    # Higher scores favor more B1 poses, smaller seam offsets and a smaller U10 offset.
    F_flat[objective_idx, 0] = count_score[downstream_ok]
    F_flat[objective_idx, 1] = relative_error_score[downstream_ok]
    F_flat[objective_idx, 2] = hole_offset_score[downstream_ok]
    feasible_flat[objective_idx] = True
    next_flat[final_seed_idx] = counts
    side_offset_sum_flat[final_seed_idx] = side_offset_sum
    ring_offset_sum_flat[final_seed_idx] = final_d10
    if profile is not None:
        profile["final_pass"] = int(profile.get("final_pass", 0)) + int(downstream_ok.sum().item())

    if debug:
        print(
            f"[K BATCH MANY] prefixes={P} candidates={P * N} feasible={int(feasible_mask.sum().item())}"
        )

    return {
        "F": F,
        "feasible": feasible_mask,
        "next_b1_count": next_b1_count,
        "side_offset_sum": side_offset_sum_out,
        "ring_offset_sum": ring_offset_sum_out,
    }
