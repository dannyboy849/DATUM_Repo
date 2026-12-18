"""
src/control/adaptive_cost.py
"""

import casadi as ca
import numpy as np


def get_adaptive_vtol_weights(phase_sym, n_u=5):
    """
    generates dynamic state tracking penalties (Q) and control effort penalties (R)
    inside the symbolic CasADi graph based on the integer flight phase:
    
    0 = Ground | 1 = Takeoff | 2 = Cruise | 3 = Fixed-Wing | 4 = Landing
    
    State order (11 states):
    [0: bar_alt, 1: bar_cr, 2: x_speed, 3: y_speed, 4: z_speed,
     5: att_act_pitch, 6: att_act_roll, 7: yaw_sin, 8: yaw_cos,
     9: north_pos, 10: east_pos]
    """
    # 2 = Cruise (Nominal)
    q_cruise = [
        30.0, 5.0, 3.0, 3.0, 5.0,
        1.0, 1.0, 1.0, 1.0,
        20.0, 20.0
    ]
    r_cruise = [1.0] * n_u

    # 3 = Fixed-Wing
    q_fixed_wing = [
        25.0, 4.0, 3.0, 3.0, 4.0,
        1.0, 1.0, 1.0, 1.0,
        20.0, 20.0
    ]
    r_fixed_wing = [1.0] * n_u

    # 0 = Ground
    q_ground = [
        50.0, 20.0, 10.0, 10.0, 20.0,
        10.0, 10.0, 1.0, 1.0,
        50.0, 50.0
    ]
    r_ground = [0.1] * n_u

    # 1 = Takeoff (Heavy climb and tight spatial tracking)
    q_takeoff = [
        50.0, 10.0, 5.0, 5.0, 10.0,
        2.0, 2.0, 1.0, 1.0,
        25.0, 25.0
    ]
    r_takeoff = [0.5] * n_u

    # 4 = Landing
    q_landing = [
        60.0, 12.0, 5.0, 5.0, 12.0,
        3.0, 3.0, 1.0, 1.0,
        30.0, 30.0
    ]
    r_landing = [0.8] * n_u

    # CasADi symbolic selector
    is_ground = (phase_sym == 0)
    is_takeoff = (phase_sym == 1)
    is_fixed_wing = (phase_sym == 3)
    is_landing = (phase_sym == 4)

    q_adapted = []
    for i in range(11):
        q_i = ca.if_else(
            is_ground, q_ground[i],
            ca.if_else(
                is_takeoff, q_takeoff[i],
                ca.if_else(
                    is_landing, q_landing[i],
                    ca.if_else(is_fixed_wing, q_fixed_wing[i], q_cruise[i])
                )
            )
        )
        q_adapted.append(q_i)

    r_adapted = []
    for i in range(n_u):
        r_i = ca.if_else(
            is_ground, r_ground[i],
            ca.if_else(
                is_takeoff, r_takeoff[i],
                ca.if_else(
                    is_landing, r_landing[i],
                    ca.if_else(is_fixed_wing, r_fixed_wing[i], r_cruise[i])
                )
            )
        )
        r_adapted.append(r_i)

    Q = ca.diag(ca.vertcat(*q_adapted))
    R = ca.diag(ca.vertcat(*r_adapted))

    return Q, R


def adaptive_cost_weights(residual_norm):
    r = float(residual_norm)
    if r < 0.03:
        return 0.5, 2.0
    if r < 0.10:
        return 1.0, 1.5
    return 3.0, 0.5


def select_horizon(residual):
    r = float(np.linalg.norm(residual))
    if r < 0.03:
        return 5
    elif r < 0.10:
        return 10
    return 20


def soc_risk_penalty(soc: float, soc_risk: float = 0.35) -> float:
    return max(0.0, soc_risk - soc) ** 2


def state_risk_penalty(x: np.ndarray, x_ref: np.ndarray,
                       c: np.ndarray, sigma: np.ndarray,
                       alpha: float = 2.0) -> float:
    tightened = c - alpha * sigma
    violations = np.maximum(0.0, np.abs(x - x_ref) - tightened)
    clipped_violations = np.clip(violations, -1e5, 1e5)
    return float(np.sum(clipped_violations ** 2))