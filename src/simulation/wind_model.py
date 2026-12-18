"""
src/simulation/wind_model.py

physical wind disturbance shared by the simulated plant and
by every MPC's internal model, so all controllers are treated identically

"""

import numpy as np


def drag_wind_delta(vx, vy, wx, wy, dT, cd, math=np):
    """works with numpy (math=np) or CasADi symbols (math=casadi)"""
    eps = 1e-6
    s0 = math.sqrt(vx * vx + vy * vy + eps)
    rx, ry = vx - wx, vy - wy
    s1 = math.sqrt(rx * rx + ry * ry + eps)
    return dT * cd * (s0 * vx - s1 * rx), dT * cd * (s0 * vy - s1 * ry)
 
 
def build_wind_disturbance(wind_x, wind_y, state_vars, dT, coupling=0.02):
    """legacy heuristic (kept only for plotting/back-compat; not used for dynamics)"""
    w = np.zeros(len(state_vars), dtype=float)
    if "x_speed" in state_vars:
        w[state_vars.index("x_speed")] = float(wind_x) * dT
    if "y_speed" in state_vars:
        w[state_vars.index("y_speed")] = float(wind_y) * dT
    return w
