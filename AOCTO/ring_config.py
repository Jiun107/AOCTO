from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Config:

    # =====================================================
    # 1. Ring advance
    # =====================================================

    # Axial advance per ring (mm)
    ring_width: float = 1500.0

    # =====================================================
    # 2. A2 geometry and sampling grids
    # =====================================================

    # A2 triangle side lengths (mm)
    a2_edge_short: float = 1141.2784
    a2_edge_long: float = 2238.6981

    # A2 evaluates A1 and A3 on a shared grid.
    # None inherits the corresponding shared range or step for this stage.
    a2_eval_downstream_dx_range: Tuple[float, float] = (-0.8, 0.8)
    a2_eval_downstream_dy_range: Tuple[float, float] = (-0.8, 0.8)
    a2_eval_downstream_theta_range_deg: Tuple[float, float] = (-0.1, 0.1)
    a2_eval_downstream_dx_step: float = 0.01
    a2_eval_downstream_dy_step: float = 0.01
    a2_eval_downstream_theta_step_deg: float = 0.01

    a2_eval_downstream_a1_dx_range: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a1_dy_range: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a1_theta_range_deg: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a1_dx_step: Optional[float] = None
    a2_eval_downstream_a1_dy_step: Optional[float] = None
    a2_eval_downstream_a1_theta_step_deg: Optional[float] = None

    a2_eval_downstream_a3_dx_range: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a3_dy_range: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a3_theta_range_deg: Optional[Tuple[float, float]] = None
    a2_eval_downstream_a3_dx_step: Optional[float] = None
    a2_eval_downstream_a3_dy_step: Optional[float] = None
    a2_eval_downstream_a3_theta_step_deg: Optional[float] = None

    # A13 evaluates B1, B2 and next-ring A2 and A3 on a shared grid.
    # None inherits the corresponding shared range or step for this stage.
    a13_eval_downstream_dx_range: Tuple[float, float] = (-0.8, 0.8)
    a13_eval_downstream_dy_range: Tuple[float, float] = (-0.8, 0.8)
    a13_eval_downstream_theta_range_deg: Tuple[float, float] = (-0.1, 0.1)
    a13_eval_downstream_dx_step: float = 0.01
    a13_eval_downstream_dy_step: float = 0.01
    a13_eval_downstream_theta_step_deg: float = 0.01

    a13_eval_downstream_b1_dx_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b1_dy_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b1_theta_range_deg: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b1_dx_step: Optional[float] = None
    a13_eval_downstream_b1_dy_step: Optional[float] = None
    a13_eval_downstream_b1_theta_step_deg: Optional[float] = None

    a13_eval_downstream_b2_dx_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b2_dy_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b2_theta_range_deg: Optional[Tuple[float, float]] = None
    a13_eval_downstream_b2_dx_step: Optional[float] = None
    a13_eval_downstream_b2_dy_step: Optional[float] = None
    a13_eval_downstream_b2_theta_step_deg: Optional[float] = None

    a13_eval_downstream_next_a2_dx_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a2_dy_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a2_theta_range_deg: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a2_dx_step: Optional[float] = None
    a13_eval_downstream_next_a2_dy_step: Optional[float] = None
    a13_eval_downstream_next_a2_theta_step_deg: Optional[float] = None

    a13_eval_downstream_next_a3_dx_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a3_dy_range: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a3_theta_range_deg: Optional[Tuple[float, float]] = None
    a13_eval_downstream_next_a3_dx_step: Optional[float] = None
    a13_eval_downstream_next_a3_dy_step: Optional[float] = None
    a13_eval_downstream_next_a3_theta_step_deg: Optional[float] = None

    # B12 objective downstream K rigid-count search space.
    b12_eval_downstream_k_dx_range: Tuple[float, float] = (0.0, 2.0)
    b12_eval_downstream_k_dy_range: Tuple[float, float] = (-1.6, 1.6)
    b12_eval_downstream_k_theta_range_deg: Tuple[float, float] = (-1.0, 1.0)
    b12_eval_downstream_k_dx_step: float = 0.02
    b12_eval_downstream_k_dy_step: float = 0.02
    b12_eval_downstream_k_theta_step_deg: float = 0.05

    # B12 evaluates next-ring A1 and B2 on a shared grid.
    # None inherits the corresponding shared range or step for this stage.
    b12_eval_downstream_a1b2_dx_range: Tuple[float, float] = (-0.8, 0.8)
    b12_eval_downstream_a1b2_dy_range: Tuple[float, float] = (-0.8, 0.8)
    b12_eval_downstream_a1b2_theta_range_deg: Tuple[float, float] = (-0.1, 0.1)
    b12_eval_downstream_a1b2_dx_step: float = 0.01
    b12_eval_downstream_a1b2_dy_step: float = 0.01
    b12_eval_downstream_a1b2_theta_step_deg: float = 0.01

    b12_eval_downstream_a1_dx_range: Optional[Tuple[float, float]] = None
    b12_eval_downstream_a1_dy_range: Optional[Tuple[float, float]] = None
    b12_eval_downstream_a1_theta_range_deg: Optional[Tuple[float, float]] = None
    b12_eval_downstream_a1_dx_step: Optional[float] = None
    b12_eval_downstream_a1_dy_step: Optional[float] = None
    b12_eval_downstream_a1_theta_step_deg: Optional[float] = None

    b12_eval_downstream_b2_dx_range: Optional[Tuple[float, float]] = None
    b12_eval_downstream_b2_dy_range: Optional[Tuple[float, float]] = None
    b12_eval_downstream_b2_theta_range_deg: Optional[Tuple[float, float]] = None
    b12_eval_downstream_b2_dx_step: Optional[float] = None
    b12_eval_downstream_b2_dy_step: Optional[float] = None
    b12_eval_downstream_b2_theta_step_deg: Optional[float] = None

    # K objective downstream next-ring B1 rigid-count search space.
    k_eval_downstream_b1_dx_range: Tuple[float, float] = (-0.8, 0.8)
    k_eval_downstream_b1_dy_range: Tuple[float, float] = (-0.8, 0.8)
    k_eval_downstream_b1_theta_range_deg: Tuple[float, float] = (-0.1, 0.1)
    k_eval_downstream_b1_dx_step: float = 0.01
    k_eval_downstream_b1_dy_step: float = 0.01
    k_eval_downstream_b1_theta_step_deg: float = 0.01

    # =====================================================
    # 3. Circumferential joint tolerances (mm)
    # =====================================================

    # Default tolerance
    allowance: float = 0.8

    target_a2_allowance: float = 0.8
    target_a1_allowance: float = 0.8
    target_a3_allowance: float = 0.8
    target_b1_allowance: float = 0.8
    target_b2_allowance: float = 0.8

    # -----------------------------------------------------
    # K segment tolerance at U10
    # -----------------------------------------------------

    target_k_allowance_u10: float = 0.8

    # =====================================================
    # 4. Neural seam feasibility filter
    use_seam_feasibility_filter: bool = True
