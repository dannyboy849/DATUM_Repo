"""
src/simulation/plant.py

surrogate closed-loop plant:
    x_{k+1} = x + A x + B u + b  +  g_plant(z_k)  +  wind_drag_delta(x, w_k)

g_plant is an independently trained residual MLP (trained on a separate flight
block). Wind acts PHYSICALLY through drag relative to moving air; it is not
a feature the controllers are guaranteed to see.
"""

import casadi as ca
import numpy as np

from src.simulation.wind_model import drag_wind_delta


def make_casadi_symbolic_plant(
    casadi_mlp_fn,
    mapper,
    A, B, b,
    feat_scaler_mean,
    feat_scaler_std,
    residual_y_mean,
    residual_y_std,
    nn_wind_speed_traj    = None,   # what the residual MLP is shown (features)
    nn_wind_x_traj        = None,
    nn_wind_y_traj        = None,
    nn_wind_strength_traj = None,
    phys_wind_x_traj      = None,   # what physically acts on the airframe
    phys_wind_y_traj      = None,
    wind_drag_coeff       = 0.005,
    battery_voltage_traj  = None,
    battery_current_traj  = None,
    phase_traj            = None,
    dT                    = 0.1,
    feat_clip             = None,
    resid_clip            = None,
    ground_alt            = None,   # altitude of the ground [m]; None = no ground contact
    nominal               = None,
):
    n_x, n_u = A.shape[0], B.shape[1]
    state_vars = list(mapper.state_vars)

    x_sym = ca.SX.sym('x', n_x)
    u_sym = ca.SX.sym('u', n_u)
    linear_next = (nominal.rhs_casadi(x_sym, u_sym) if nominal is not None
                   else x_sym + ca.DM(np.asarray(A, float)) @ x_sym
                   + ca.DM(np.asarray(B, float)) @ u_sym
                   + ca.DM(np.asarray(b, float).reshape(-1, 1)))

    aux_names = ["windSpeed", "wind_x", "wind_y", "windStrength_idx",
                 "bat_volt", "bat_cur", "flight_phase", "dT"]
    aux_syms  = {k: ca.SX.sym(k, 1) for k in aux_names}
    wpx_sym, wpy_sym = ca.SX.sym('wpx', 1), ca.SX.sym('wpy', 1)

    x_next = linear_next
    if casadi_mlp_fn is not None:
        feat = mapper.build(x_sym, u_sym, aux_syms)
        fs = (feat - ca.DM(np.asarray(feat_scaler_mean, float).reshape(-1, 1))) \
             / ca.DM(np.asarray(feat_scaler_std, float).reshape(-1, 1))
        if feat_clip is not None:
            fs = ca.fmax(-float(feat_clip), ca.fmin(float(feat_clip), fs))
        r = casadi_mlp_fn(fs)
        if resid_clip is not None:
            r = ca.fmax(-float(resid_clip), ca.fmin(float(resid_clip), r))
        x_next = x_next + (r * ca.DM(np.asarray(residual_y_std, float).reshape(-1, 1))
                           + ca.DM(np.asarray(residual_y_mean, float).reshape(-1, 1)))

    # physical wind
    if "x_speed" in state_vars and "y_speed" in state_vars:
        ix, iy = state_vars.index("x_speed"), state_vars.index("y_speed")
        dvx, dvy = drag_wind_delta(x_sym[ix], x_sym[iy], wpx_sym, wpy_sym,
                                   float(dT), float(wind_drag_coeff), math=ca)
        wv = ca.SX.zeros(n_x, 1); wv[ix] = dvx; wv[iy] = dvy
        x_next = x_next + wv

    fast_plant = ca.Function(
        'fast_plant',
        [x_sym, u_sym] + [aux_syms[k] for k in aux_names] + [wpx_sym, wpy_sym],
        [x_next])

    step = [0]

    def at(arr, k, default=0.0):
        if arr is None or len(arr) == 0:
            return float(default)
        return float(arr[min(k, len(arr) - 1)])

    ia, icr, ivd = state_vars.index("bar_alt"), state_vars.index("bar_cr"), state_vars.index("z_speed")
    ivn, ive = state_vars.index("x_speed"), state_vars.index("y_speed")

    def plant_fn(x, u):
        out = peek(step[0], x, u)
        step[0] += 1
        return out

    def peek(k, x, u):
        """one plant step at sample k without advancing the plant (finite differences)"""
        x_raw = np.asarray(x, float).ravel()
        u_raw = np.asarray(u, float).ravel()
        out = fast_plant(
            x_raw, u_raw,
            at(nn_wind_speed_traj, k), at(nn_wind_x_traj, k), at(nn_wind_y_traj, k),
            at(nn_wind_strength_traj, k),
            at(battery_voltage_traj, k), at(battery_current_traj, k),
            at(phase_traj, k, 2.0), float(dT),
            at(phys_wind_x_traj, k), at(phys_wind_y_traj, k))
        out = np.nan_to_num(np.asarray(out, float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6)
        if ground_alt is not None and out[ia] < ground_alt:       # ground contact: no sinking, no sliding
            out[ia] = ground_alt
            out[icr] = max(out[icr], 0.0)
            out[ivd] = min(out[ivd], 0.0)
            out[ivn] = out[ive] = 0.0
        return out

    def reset():
        step[0] = 0

    plant_fn.reset = reset
    plant_fn.peek = peek
    return plant_fn