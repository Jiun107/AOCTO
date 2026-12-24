from __future__ import annotations

from typing import Dict, Union

import torch


def _k_downstream_b1_grid_config(cfg):
    return {
        "dx_range": getattr(cfg, "k_eval_downstream_b1_dx_range"),
        "dy_range": getattr(cfg, "k_eval_downstream_b1_dy_range"),
        "theta_range_deg": getattr(cfg, "k_eval_downstream_b1_theta_range_deg"),
        "dx_step": float(getattr(cfg, "k_eval_downstream_b1_dx_step")),
        "dy_step": float(getattr(cfg, "k_eval_downstream_b1_dy_step")),
        "theta_step_deg": float(getattr(cfg, "k_eval_downstream_b1_theta_step_deg")),
    }


def count_b1_rigid_feasible_batch_triangle_rhs(
    block_u_prev_ring_batch: torch.Tensor,
    cfg,
    *,
    h1: int,
    h2: int,
    h3: int,
    return_details: bool = False,
    pos_chunk: int = 1024,
    theta_chunk: int = 64,
    debug: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Count feasible B1 poses on the translation and rotation grid.

    Use U8 as the origin and U8 to U7 as the zero-angle direction.
    Each pose must align all three holes within tolerance.

    Input shape is (16, 3) or (B, 16, 3). Return one count per state.
    With return_details=True, also report grid and batch sizes.
    """

    # -------------------------------------------------
    # 0) Add a batch dimension for a single ring.
    # -------------------------------------------------
    if block_u_prev_ring_batch.ndim == 2:
        block_u_prev_ring_batch = block_u_prev_ring_batch.unsqueeze(0)

    if block_u_prev_ring_batch.ndim != 3:
        raise ValueError(
            f"Expected block_u_prev_ring_batch shape (B, 16, 3) or (16, 3), got {tuple(block_u_prev_ring_batch.shape)}"
        )

    B = block_u_prev_ring_batch.shape[0]
    device = block_u_prev_ring_batch.device
    dtype = block_u_prev_ring_batch.dtype

    allowance = float(getattr(cfg, "b_allowance", 0.8))

    # -------------------------------------------------
    # 1) Compute the angle at O8 from the two short sides and the long side.
    # -------------------------------------------------
    a_s = float(getattr(cfg, "a2_edge_short"))
    a_l = float(getattr(cfg, "a2_edge_long"))

    cos_g = 1.0 - (a_l * a_l) / (2.0 * a_s * a_s)
    cos_g = max(-1.0, min(1.0, cos_g))
    gamma = torch.acos(torch.tensor(cos_g, device=device, dtype=dtype))

    # -------------------------------------------------
    # 2) Build the pose grid.
    # -------------------------------------------------
    grid_cfg = _k_downstream_b1_grid_config(cfg)
    dx_min, dx_max = grid_cfg["dx_range"]
    dy_min, dy_max = grid_cfg["dy_range"]
    dt_min_deg, dt_max_deg = grid_cfg["theta_range_deg"]

    dx_step = grid_cfg["dx_step"]
    dy_step = grid_cfg["dy_step"]
    dt_step_deg = grid_cfg["theta_step_deg"]

    o8_radius = float(getattr(cfg, "b1_o8_radius", allowance))

    def _inclusive_arange(vmin: float, vmax: float, step: float) -> torch.Tensor:
        n = int(round((vmax - vmin) / step))
        vals = torch.linspace(vmin, vmin + n * step, n + 1, device=device, dtype=dtype)
        if abs(float(vals[-1].item()) - vmax) > 1e-10:
            vals = torch.cat([vals, torch.tensor([vmax], device=device, dtype=dtype)])
        return vals

    dx_vals = _inclusive_arange(float(dx_min), float(dx_max), dx_step)
    dy_vals = _inclusive_arange(float(dy_min), float(dy_max), dy_step)
    dtheta_vals_deg = _inclusive_arange(float(dt_min_deg), float(dt_max_deg), dt_step_deg)
    dtheta_vals = torch.deg2rad(dtheta_vals_deg)

    # Keep O8 translations inside the sampling disk.
    dx_grid, dy_grid = torch.meshgrid(dx_vals, dy_vals, indexing="ij")
    pos_mask = (dx_grid * dx_grid + dy_grid * dy_grid) <= (o8_radius * o8_radius + 1e-12)

    dx_all = dx_grid[pos_mask].reshape(-1)   # (P,)
    dy_all = dy_grid[pos_mask].reshape(-1)   # (P,)

    n_pos_total = int(dx_all.numel())
    n_theta_total = int(dtheta_vals.numel())
    n_total_cases = int(n_pos_total * n_theta_total)

    counts = torch.zeros((B,), device=device, dtype=torch.int64)

    if n_pos_total == 0:
        if return_details:
            return {
                "count": counts,
                "n_pos_total": torch.tensor(0, device=device),
                "n_theta_total": torch.tensor(n_theta_total, device=device),
                "n_total_cases": torch.tensor(0, device=device),
                "batch_size": torch.tensor(B, device=device),
            }
        return counts

    # -------------------------------------------------
    # 3) Read the three mating holes on the previous ring.
    # -------------------------------------------------
    u7 = block_u_prev_ring_batch[:, (h1 + 6) % 16, :2]  # (B,2)
    u8 = block_u_prev_ring_batch[:, (h2 + 6) % 16, :2]  # (B,2)
    u9 = block_u_prev_ring_batch[:, (h3 + 6) % 16, :2]  # (B,2)

    # -------------------------------------------------
    # 4) Define the local XY frame at U8 with the X axis pointing toward U7.
    # -------------------------------------------------
    v87 = u7 - u8                                    # (B,2)
    ex_norm = torch.linalg.norm(v87, dim=1, keepdim=True)

    if torch.any(ex_norm < 1e-12):
        raise RuntimeError("Cannot define the B1 frame because U7 and U8 coincide.")

    ex = v87 / ex_norm                               # (B,2)

    # Rotate the X axis by 90 degrees.
    ey = torch.stack([-ex[:, 1], ex[:, 0]], dim=1)  # (B,2)

    # Orient the Y axis toward the side containing U9.
    v89 = u9 - u8                                    # (B,2)
    cross_val = ex[:, 0] * v89[:, 1] - ex[:, 1] * v89[:, 0]   # (B,)
    flip = cross_val < 0.0
    ey[flip] = -ey[flip]

    # -------------------------------------------------
    # 5) Count feasible poses in position and angle batches.
    # -------------------------------------------------
    for ps in range(0, n_pos_total, pos_chunk):
        pe = min(ps + pos_chunk, n_pos_total)

        dx_c = dx_all[ps:pe]   # (P,)
        dy_c = dy_all[ps:pe]   # (P,)
        P = dx_c.numel()

        # O8 = u8 + dx * ex + dy * ey
        O8_xy = (
            u8[:, None, :]
            + dx_c[None, :, None] * ex[:, None, :]
            + dy_c[None, :, None] * ey[:, None, :]
        )   # (B,P,2)

        # Only translation affects the O8 offset.
        d8 = torch.sqrt(dx_c * dx_c + dy_c * dy_c)   # (P,)

        for ts in range(0, n_theta_total, theta_chunk):
            te = min(ts + theta_chunk, n_theta_total)

            dt_c = dtheta_vals[ts:te]   # (T,)
            T = dt_c.numel()

            # Rotate the O8-to-O7 direction in the local frame.
            cphi = torch.cos(dt_c)
            sphi = torch.sin(dt_c)

            # The angle between the two short sides stays fixed at gamma.
            cpg = torch.cos(dt_c + gamma)
            spg = torch.sin(dt_c + gamma)

            act87_xy = a_s * (
                cphi[None, :, None] * ex[:, None, :]
                + sphi[None, :, None] * ey[:, None, :]
            )   # (B,T,2)

            act89_xy = a_s * (
                cpg[None, :, None] * ex[:, None, :]
                + spg[None, :, None] * ey[:, None, :]
            )   # (B,T,2)

            # Combine each O8 position with each rotation.
            O7_xy = O8_xy[:, :, None, :] + act87_xy[:, None, :, :]   # (B,P,T,2)
            O9_xy = O8_xy[:, :, None, :] + act89_xy[:, None, :, :]   # (B,P,T,2)

            d7 = torch.linalg.norm(O7_xy - u7[:, None, None, :], dim=3)   # (B,P,T)
            d9 = torch.linalg.norm(O9_xy - u9[:, None, None, :], dim=3)   # (B,P,T)

            feasible = (
                (d7 <= allowance)
                & (d8[None, :, None] <= allowance)
                & (d9 <= allowance)
            )

            counts += feasible.sum(dim=(1, 2)).to(torch.int64)

        if debug:
            print(
                f"[B1 TRIANGLE_RHS BATCH] pos={ps}:{pe}/{n_pos_total} "
                f"current_count_min={int(counts.min().item())} "
                f"current_count_max={int(counts.max().item())}"
            )

    if return_details:
        return {
            "count": counts,
            "n_pos_total": torch.tensor(n_pos_total, device=device),
            "n_theta_total": torch.tensor(n_theta_total, device=device),
            "n_total_cases": torch.tensor(n_total_cases, device=device),
            "batch_size": torch.tensor(B, device=device),
        }

    return counts
