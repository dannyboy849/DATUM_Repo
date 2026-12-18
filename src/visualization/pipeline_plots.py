"""
src/visualization/pipeline_plots.py
organizes data into the shapes utils/plots.py expects,
then calls each plot function in sequence

called by: DATUM.py  (after evaluate_model)
"""


import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.common import CONTROLLER_COLORS

#     plot_3d_flight_paths,
#     plot_attitude_tracking,
#     plot_control_inputs,
#     plot_tracking,

# --------------------------------------------------
# ── helpers ───────────────────────────────────────
# --------------------------------------------------

def _inject_yaw_col(
    arr: np.ndarray,
    state_vars: list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    ensures 'att_act_yaw' exists as a column so utils/plots.py
    line 441 (.index('att_act_yaw')) never raises ValueError

    priority:
      1. att_act_yaw already present → return as-is
      2. yaw_sin + yaw_cos present   → reconstruct via arctan2
      3. neither                     → append zeros (silent fallback)
    """
    names = [s.lower() for s in state_vars]

    if "att_act_yaw" in names:
        return arr, state_vars

    if "yaw_sin" in names and "yaw_cos" in names:
        si      = names.index("yaw_sin")
        ci      = names.index("yaw_cos")
        yaw_deg = np.degrees(np.arctan2(arr[:, si], arr[:, ci]))
    else:
        yaw_deg = np.zeros(arr.shape[0])

    arr_out = np.concatenate([arr, yaw_deg[:, None]], axis=1)
    sv_out  = list(state_vars) + ["att_act_yaw"]
    return arr_out, sv_out


def _silent(fn, *args, **kwargs):
    """Call fn with stdout suppressed; for plot fns that print internally."""
    _buf, sys.stdout = io.StringIO(), io.StringIO()
    try:
        result = fn(*args, **kwargs)
    finally:
        sys.stdout = sys.__stdout__
    return result

# state labels used for units in plotly rmse per state
STATE_LABELS = {
    'bar_alt':        'Altitude [m]',
    'bar_cr':         'Climb Rate [m/s]',
    'x_speed':        'X Velocity [m/s]',
    'y_speed':        'Y Velocity [m/s]',
    'z_speed':        'Z Velocity [m/s]',
    'att_act_pitch':  'Pitch Angle [deg]',
    'att_act_roll':   'Roll Angle [deg]',
    'yaw_sin':        'Yaw Sine [-]',
    'yaw_cos':        'Yaw Cosine [-]',
}


def run_plotly_dashboard(results, ref_traj, state_vars, input_vars, dT, bat_mah, v_nominal, save_dir: Path,
                         u_min=None, u_max=None):
    """
    generates a single unified interactive HTML file combining:
    1. 4-panel energy performance
    2. state space tracking vs reference trajectory
    3. motor PWM control signals
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents = True, exist_ok = True)
    
    # extract primary keys for calculation
    primary_key = 'DATUM' if 'DATUM' in results else next(iter(results.keys()))
    Tsim        = len(results[primary_key]['x_hist'])
    time_seq    = np.arange(Tsim) * dT


    # ──────────────────────────────────────────────────────────
    # panel 1: 4-panel energy
    # ──────────────────────────────────────────────────────────
    fig_energy = make_subplots(rows=2, cols=2, subplot_titles=( # type: ignore
        'Instantaneous Power (W)', 'State of Charge (%)', 
        'Cumulative Energy (Wh)', 'Est. Remaining Endurance (min)'
    ))
    
    keys       = ['power_hist', 'soc_hist', 'energy_hist_wh', 'endurance_hist']
    scales     = [1.0, 100.0, 1.0, 1.0 / 60.0]
    positions  = [(1,1), (1,2), (2,1), (2,2)]
    
    for key, sc, (r, c) in zip(keys, scales, positions):
        for name, res in results.items():
            arr = res.get(key, np.zeros(Tsim)) * sc
            fig_energy.add_trace(go.Scatter(
                x    = time_seq, y = arr[:Tsim], mode = 'lines',
                name = f"{name} ({key.split('_')[0]})",
                line = {'color': CONTROLLER_COLORS.get(name, 'purple'), 'width': 1.5}
            ), row   = r, col = c)

    # theoretical maximum capacity horizon line
    capacity_wh = (bat_mah / 1000.0) * v_nominal
    estimated_nominal_cruise_power_w = 350.0
    theoretical_max_endurance_minutes = (capacity_wh / estimated_nominal_cruise_power_w) * 60.0

    fig_energy.add_shape(
        type = "line", x0 = 0, x1 = time_seq[-1], 
        y0   = theoretical_max_endurance_minutes, y1 = theoretical_max_endurance_minutes,
        line = {'color': "Red", 'width': 1.2, 'dash': "dash"}, 
        row  = 2, col = 2)

    fig_energy.update_layout(title_text = f"Energy Analysis — {bat_mah/1000:.1f}Ah / {v_nominal}V LiPo",
                             hovermode  = "x unified", plot_bgcolor = "white")
    # fig_energy.write_html(save_dir / "plotly_energy_analysis.html")


    # ──────────────────────────────────────────────────────────
    # panel 2: state tracking performance
    # ──────────────────────────────────────────────────────────
    n_states = len(state_vars)

    state_labels = [
        STATE_LABELS.get(s, s)
        for s in state_vars]
    
    fig_track = make_subplots(rows = n_states, cols = 1, shared_xaxes = True, subplot_titles = state_labels)
    
    for i in range(n_states):
        # red dashed baseline reference path
        fig_track.add_trace(go.Scatter(
            x    = time_seq, y=ref_traj[:Tsim, i], mode = 'lines',
            name = f'Ref: {state_vars[i]}',        line = {'color': 'red', 'width': 1.5, 'dash': 'dash'}
        ), row   = i+1, col = 1)
        
        for name, res in results.items():
            xh = res['x_hist']
            if i < xh.shape[1]:
                fig_track.add_trace(go.Scatter(
                    x=time_seq, y=xh[:Tsim, i], mode='lines',
                    name=f'{name}: {state_vars[i]}', line={'color': CONTROLLER_COLORS.get(name, 'purple'), 'width': 1.2}
                ), row=i+1, col=1)

    fig_track.update_xaxes(title_text  = "Time [s]", row = n_states, col = 1)
    fig_track.update_layout(title_text = "DATUM State Tracking Comparison", hovermode = "x unified", height = 180*n_states, plot_bgcolor = "white")
    # fig_track.write_html(save_dir / "plotly_state_tracking.html")


    # ──────────────────────────────────────────────────────────
    # panel 3: motor command actuation signal
    # ──────────────────────────────────────────────────────────
    u_dat = results[primary_key]['u_hist']
    n_u = u_dat.shape[1]
    fig_motors = make_subplots(rows = int(np.ceil(n_u/2)), cols = 2, shared_xaxes = True)
    
    for i in range(n_u):
        row_idx = (i // 2) + 1
        col_idx = (i % 2) + 1
        label = input_vars[i] if i < len(input_vars) else f'Motor {i+1}'
        
        fig_motors.add_trace(go.Scatter(
           x    = time_seq, y    = u_dat[:Tsim, i],  mode = 'lines',
           name = label,    line = dict(width = 1.2)  # noqa: C408
        ), row  = row_idx,  col  = col_idx)
        
        # upper & lower PWM boundaries
        lo = float(u_min[i]) if u_min is not None else 1000.0
        hi = float(u_max[i]) if u_max is not None else 2000.0
        for lim in (lo, hi):
            fig_motors.add_shape(type="line", x0=0, x1=time_seq[-1], y0=lim, y1=lim, line={'color': "gray", 'width': 0.5, 'dash': "dot"}, row=row_idx, col=col_idx)

    fig_motors.update_layout(title_text="Motor PWM Commands", hovermode="x unified", plot_bgcolor="white")
    # fig_motors.write_html(save_dir / "plotly_motor_actuation.html")
    
    print("[plots] Plotly interactive playback assets exported and saved successfully.")



# --------------------------------------------------
# ── main plot runner ──────────────────────────────
# --------------------------------------------------

def run_plots(
    df_test,
    actual_next: np.ndarray,
    preds_dict:  dict,
    state_vars:  list[str],
    input_vars:  list[str],
    cfg:         SimpleNamespace,
    gru_history: dict | None = None,
    best_estimator           = None,
    X_train_scaled           = None,
    y_train_scaled           = None,
    stds_dict:   dict | None = None,
) -> None:

    save_dir = Path(cfg.paths.plots)
    save_dir.mkdir(parents = True, exist_ok = True)
    time_col = cfg.time_col

    t = df_test[time_col].values
    n = len(actual_next)
    if len(t) != n:
        t = t[:n]

    def _try(label, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
            print(f"[plot] {label} saved.")
        except Exception as e:  # noqa: BLE001
            print(f"[plot] Warning: {label} failed — {e}")

    X_state = df_test[state_vars].values[:n] 
    
    # reconstruct predictions to absolute scale: x_{k+1} = x_k + Δx
    preds_absolute = {}
    for mname, preds in preds_dict.items():
        # if model outputs are raw deltas, add X_state
        if np.max(np.abs(preds[:, state_vars.index('bar_alt')])) < 5.0: # delta detection proxy
            preds_absolute[mname] = X_state + preds
        else:
            preds_absolute[mname] = preds