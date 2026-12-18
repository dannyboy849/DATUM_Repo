"""
src/visualization/common.py

every function takes data + a save_dir, saves PNG

used by: src/visualization/pipeline_plots.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# global colors - distinct 5-controller palette for publication
CONTROLLER_COLORS = {
    'Reference':              '#000000',  # Black (dashed)
    'PID':                    '#7f7f7f',  # Middle Gray
    'LQR':                    '#7f7f7f',  # Middle Gray (classical baseline replaces PID)
    'Linear MPC':             '#d62728',  # Crimson Red (nominal baseline)
    'Uncertainty-Aware MPC':  '#ff7f0e',  # Amber Orange (safety/bounds)
    'Linear MPC + Dense MLP': '#9467bd',  # Purple (dense neural baseline)
    'Linear MPC + MLP':       '#9467bd',  # Alias to prevent fallback
    'DATUM':                  '#1f77b4',  # Deep Blue (proposed method)
    'DATUM (exact NLP)':      '#17becf',  # Teal (same controller, network inside the NLP)
    'Offset-free MPC':        '#2ca02c',  # Green (disturbance-observer baseline)
    'GP-MPC':                 '#8c564b',  # Brown (gaussian-process residual)
    'DATUM + offset-free':    '#08306b',  # Navy (datum with disturbance estimate)
}


def _color(name):
    # Fallback to teal if an unknown name appears, avoiding blue/gray/red clashes
    return CONTROLLER_COLORS.get(name, '#17becf')


# save helper
def _save(fig, save_dir: Path, stem: str, dpi: int = 300) -> None:
    for sub, ext in [("model_png", "png")]:         # ("model_pdf", "pdf"), 
        d = save_dir / sub
        d.mkdir(parents = True, exist_ok = True)
        fig.savefig(d / f"{stem}.{ext}", dpi = dpi, bbox_inches = "tight")
    plt.close(fig)


def _idx(state_vars, name):
    try:
        return state_vars.index(name)
    except ValueError:
        return None


def _yaw_from_sincos(arr, state_vars):
    si = _idx(state_vars, "yaw_sin")
    ci = _idx(state_vars, "yaw_cos")
    if si is None or ci is None:
        return None
    return np.degrees(np.arctan2(arr[:, si], arr[:, ci]))


# GPS projection
def project_lat_long_to_meters(df: pd.DataFrame):
    lat0 = np.radians(df['lat'].iloc[0])
    lon0 = np.radians(df['long'].iloc[0])
    lat  = np.radians(df['lat'].values)
    lon  = np.radians(df['long'].values)
    R    = 6_378_137.0
    pos_north = (lat - lat0) * R
    pos_east  = (lon - lon0) * R * np.cos(lat0)
    return pos_east, pos_north



# ------------------------------------------------------------------------------
# ── tracking comparison ───────────────────────────────────────────────────────
# ------------------------------------------------------------------------------

# def plot_tracking(x_hist: np.ndarray,
#                   ref_traj: np.ndarray,
#                   state_vars: list,
#                   save_dir=None,
#                   name: str = "model",
#                   results: dict | None = None):
#     """
#     overlay model states against the true reference trajectory

#     x_hist   : (T, n_x)  — model or controller output states
#     ref_traj : (T, n_x)  — reference trajectory from mpc_bundle (or actual next)
#     state_vars: list of state names in column order
#     """
#     n    = min(len(x_hist), len(ref_traj))
#     t    = np.arange(n)
#     len(state_vars)

#     # ── choose which panels to show ──
#     priority = ['bar_alt', 'bar_cr', 'x_speed', 'y_speed', 'z_speed',
#                 'att_act_pitch', 'att_act_roll']
#     show = [s for s in priority if _idx(state_vars, s) is not None]
#     if not show:
#         show = state_vars[:6]

#     n_show = len(show)
#     fig, axes = plt.subplots(n_show, 1, figsize = (12, n_show * 2.2), sharex = True)
#     if n_show == 1:
#         axes = [axes]

#     for ax, sname in zip(axes, show):
#         i = _idx(state_vars, sname)
#         ax.plot(t, ref_traj[:n, i], 'r--', lw = 1.5,  alpha = 0.8, label = 'Reference')
#         ax.plot(t, x_hist[:n,  i], color = _color(name), lw = 1.2, alpha = 0.85, label = name)
#         ax.set_ylabel(sname, fontsize = 9)
#         ax.grid(True, alpha = 0.35)
#         ax.legend(fontsize  = 8, loc = 'upper right')

#     axes[-1].set_xlabel('Time step')
#     plt.suptitle(f'Trajectory Tracking — {name}', fontsize=12)
#     plt.tight_layout()

#     if save_dir:
#         Path(save_dir).mkdir(parents = True, exist_ok = True)
#         fig.savefig(Path(save_dir) / f'tracking_{name.replace(" ", "_")}.png',
#                     dpi = 300, bbox_inches = 'tight')
#     plt.close(fig)



# --------------------------------------------------------------
# ── transition-period comparison ──────────────────────────────
# --------------------------------------------------------------
def plot_transition_comparison(results: dict,
                                ref_traj: np.ndarray,
                                state_vars: list,
                                df_test: pd.DataFrame,
                                dT: float,
                                save_dir: Path):

    """
    zooms into the VTOL hover→cruise and cruise→hover transition windows and
    overlays all controllers. transition epochs are detected from the
    'flight_phase' column if present; otherwise uses a climb-rate threshold

    this is the plot AIAA GNC reviewers will expect to see for a VTOL paper
    shows: altitude, climb rate, pitch, roll during each transition
    """

    save_dir = Path(save_dir)
    n_pts    = min(len(ref_traj), min(len(r['x_hist']) for r in results.values()))
    time_s   = np.arange(n_pts) * dT

    # detect transition epochs
    if 'flight_phase' in df_test.columns:
        phases     = df_test['flight_phase'].values[:n_pts]
        phase_enc  = {'ground': 0, 'takeoff': 1, 'cruise': 2,
                      'fixed_wing': 3, 'landing': 4}
        phase_num  = np.array([phase_enc.get(str(p).lower(), -1) for p in phases])
        # transition = step change in phase
        trans_mask = np.diff(phase_num, prepend=phase_num[0]) != 0
        trans_idx  = np.where(trans_mask)[0]
    else:
        # fallback: large |climb rate| changes
        cr_idx = _idx(state_vars, 'bar_cr')
        if cr_idx is not None:
            cr = ref_traj[:n_pts, cr_idx]
            trans_mask = np.abs(np.diff(cr, prepend=cr[0])) > 1.0
            trans_idx  = np.where(trans_mask)[0]
        else:
            print("[plot] No flight_phase or bar_cr for transition detection — skipping.")
            return

    if len(trans_idx) == 0:
        print("[plot] No transitions detected — skipping transition plot.")
        return

    # build ±15 s windows around each transition
    window_s = 20.0
    half     = int(window_s / dT / 2)
    windows  = []
    prev_end = -1
    for ti in trans_idx:
        lo = max(0, ti - half)
        hi = min(n_pts - 1, ti + half)
        if lo > prev_end:
            windows.append((lo, hi, ti))
            prev_end = hi

    # limit to first 3 transitions
    windows = windows[:3]

    panel_states = ['bar_alt', 'bar_cr', 'att_act_pitch', 'att_act_roll']
    show_states  = [s for s in panel_states if _idx(state_vars, s) is not None]
    n_panels     = len(show_states)

    for w_idx, (lo, hi, ti) in enumerate(windows):
        fig, axes = plt.subplots(n_panels, 1,
                                 figsize=(11, n_panels * 2.5), sharex=True)
        if n_panels == 1:
            axes = [axes]

        t_win = time_s[lo:hi]

        # shade the transition instant
        t_trans = time_s[ti]

        for ax, sname in zip(axes, show_states):
            si = _idx(state_vars, sname)
            ax.axvspan(t_trans - dT, t_trans + dT,
                       color = 'gold', alpha = 0.4, label = 'Transition')
            ax.plot(t_win, ref_traj[lo:hi, si],
                    'r--', lw = 1.8, alpha = 0.8, label = 'Reference')

            for ctrl_name, res in results.items():
                xh = res['x_hist']
                ax.plot(t_win, xh[lo:hi, si],
                        color = _color(ctrl_name), lw = 1.2,
                        alpha = 0.85, label = ctrl_name)

            ax.set_ylabel(sname, fontsize = 9)
            ax.grid(True, alpha = 0.35)

        axes[0].legend(fontsize = 7, loc = 'upper right', ncol = 3)
        axes[-1].set_xlabel('Time (s)')

        # annotate flight phase if available
        if 'flight_phase' in df_test.columns:
            phase_at_trans = str(df_test['flight_phase'].iloc[ti]).capitalize()
            plt.suptitle(f'VTOL Transition Window {w_idx+1} — {phase_at_trans}',
                         fontsize = 12)
        else:
            plt.suptitle(f'VTOL Transition Window {w_idx+1}', fontsize = 12)

        plt.tight_layout()
        _save(fig, save_dir, f'15I_Transition_Phase_Comparison{w_idx+1}')

    print(f"[plot] Transition comparison saved ({len(windows)} windows).")


# ------------------------------------------------------------------------------
# ── 3D flight path ────────────────────────────────────────────────────────────
# ------------------------------------------------------------------------------

# def plot_3d_flight_paths(df_test, actual_next, preds_dict: dict,
#                           state_vars: list, cfg):
    
#     """
#     3D trajectory plot.
#     """

#     save_dir = Path(cfg.paths.plots)
#     n   = len(actual_next)
#     float(df_test['dT'].mean()) if 'dT' in df_test.columns else 0.05

#     if 'lat' not in df_test.columns or 'long' not in df_test.columns:
#         print("[plot_3d] No lat/long columns — skipping 3D flight plot.")
#         return

#     pos_east, pos_north = project_lat_long_to_meters(df_test)
#     pos_east  = pos_east[:n]
#     pos_north = pos_north[:n]

#     alt_idx   = _idx(state_vars, 'bar_alt')
#     actual_up = actual_next[:, alt_idx] if alt_idx is not None else np.zeros(n)

#     time_col    = getattr(cfg, 'time_col', 'time_ms')
#     time_points = df_test[time_col].values[:n]
#     if "ms" in time_col.lower():
#         time_points = time_points / 1000.0

#     # ── chart A: 60-second GPS + altitude clip ────────────────────────────
#     t0   = time_points[0]
#     mask = (time_points >= t0) & (time_points <= t0 + 60.0)

#     fig1 = plt.figure(figsize=(10, 7))
#     ax1  = fig1.add_subplot(111, projection='3d')
#     ax1.plot(pos_east[mask], pos_north[mask], actual_up[mask],
#              color = 'red', lw = 2.5, alpha = 0.9, label = 'True Path (GPS + baro)')

#     # overlay model altitude along the true GPS track
#     colors = ['green', 'black', 'purple', 'orange', 'cyan']
#     for ci, (mname, preds) in enumerate(preds_dict.items()):
#         pred_up = preds[:, alt_idx] if alt_idx is not None else np.zeros(n)
#         ax1.plot(pos_east[mask], pos_north[mask], pred_up[mask],
#                  color=colors[ci % len(colors)], lw=1.5, ls='--',
#                  alpha=0.75, label=f'{mname} altitude')

#     ax1.set_title('3D Flight Path — 60 s Window', fontsize=11, fontweight='bold')
#     ax1.set_xlabel('East (m)'); ax1.set_ylabel('North (m)'); ax1.set_zlabel('Alt (m)')
#     ax1.legend(fontsize=9)
#     ax1.grid(True, ls='--', alpha=0.5)
#     plt.tight_layout()
#     plt.savefig(save_dir / '15A_3d_flight_path_clip.png', dpi=300, bbox_inches='tight')
#     plt.close()

#     # ── chart B: full flight ──────────────────────────────────────────────
#     fig2 = plt.figure(figsize=(11, 8))
#     ax2  = fig2.add_subplot(111, projection='3d')
#     ax2.plot(pos_east, pos_north, actual_up,
#              color='red', lw=2.5, alpha=0.85, label='True Path (GPS + baro)')

#     for ci, (mname, preds) in enumerate(preds_dict.items()):
#         pred_up = preds[:, alt_idx] if alt_idx is not None else np.zeros(n)
#         ax2.plot(pos_east, pos_north, pred_up,
#                  color=colors[ci % len(colors)], lw=1.2, ls='--',
#                  alpha=0.7, label=f'{mname} altitude')

#     ax2.set_title('3D Flight Path — Full Trajectory', fontsize=11, fontweight='bold')
#     ax2.set_xlabel('East (m)'); ax2.set_ylabel('North (m)'); ax2.set_zlabel('Alt (m)')
#     ax2.legend(fontsize=8)
#     ax2.grid(True, ls='--', alpha=0.5)
#     plt.tight_layout()
#     plt.savefig(save_dir / '15B_3d_all_flight_paths.png', dpi=300, bbox_inches='tight')
#     plt.close()
#     print("[plot] 3D spatial trajectory figures generated and exported successfully.")


# ------------------------------------------------------------------------------
# ── control inputs ────────────────────────────────────────────────────────────
# ------------------------------------------------------------------------------

# def plot_control_inputs(df_test, input_vars: list,
#                          time_col: str, save_dir: Path):
#     n     = len(input_vars)
#     ncols = 2
#     nrows = (n + 1) // ncols
#     colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']

#     fig, axes = plt.subplots(nrows, ncols, figsize=(12, nrows * 3), sharex=True)
#     axes = axes.flatten()

#     for i, var in enumerate(input_vars):
#         if var not in df_test.columns:
#             continue
#         label = f'Motor {i+1}' if 'RCOU' in var else var
#         axes[i].plot(df_test[time_col].values, df_test[var].values,
#                      color=colors[i % len(colors)], label=label)
#         axes[i].set_title(label)
#         axes[i].set_ylabel('PWM (μs)')
#         axes[i].axhline(1500, color='gray', ls='--', lw=0.8, label='hover ~1500')
#         axes[i].grid(True)

#     for j in range(n, len(axes)):
#         axes[j].set_visible(False)
#     for j in range(max(0, len(axes) - ncols), len(axes)):
#         if axes[j].get_visible():
#             axes[j].set_xlabel('Time (s)')

#     plt.suptitle('Motor PWM Commands over Time', fontsize=12)
#     plt.tight_layout()
#     _save(fig, save_dir, '15C_motor_inputs')


# ------------------------------------------------------------------------------
# ── attitude tracking ─────────────────────────────────────────────────────────
# ------------------------------------------------------------------------------

# def plot_attitude_tracking(time_points, actual_next, best_preds,
#                             state_vars: list, save_dir: Path):
#     candidates = [
#         ('bar_alt',       'Altitude (m)'),
#         ('x_speed',       'X Speed (m/s)'),
#         ('y_speed',       'Y Speed (m/s)'),
#         ('z_speed',       'Z Speed (m/s)'),
#         ('att_act_roll',  'Roll (deg)'),
#         ('att_act_pitch', 'Pitch (deg)'),
#     ]
#     available = [(nm, lb) for nm, lb in candidates
#                  if _idx(state_vars, nm) is not None]
#     if not available:
#         available = [(state_vars[i], state_vars[i])
#                      for i in range(min(4, len(state_vars)))]

#     n_p  = len(available)
#     fig, axes = plt.subplots(n_p, 1, figsize=(12, n_p * 2.5), sharex=True)
#     if n_p == 1:
#         axes = [axes]

#     for ax, (sname, ylabel) in zip(axes, available):
#         i = _idx(state_vars, sname)
#         ax.plot(time_points, actual_next[:, i],
#                 color='red',  lw=2, alpha=0.9, label='Actual')
#         ax.plot(time_points, best_preds[:, i],
#                 color='steelblue', lw=1.5, alpha=0.7, label='Best Model')
#         ax.set_title(sname, fontsize=11)
#         ax.set_ylabel(ylabel, fontsize=10)
#         ax.legend(fontsize=9); ax.grid(True)

#     axes[-1].set_xlabel('Time (s)', fontsize=11)
#     plt.suptitle('Attitude/State Tracking — Best Model', fontsize=12)
#     plt.tight_layout()
#     _save(fig, save_dir, '15D_attitude_tracking')