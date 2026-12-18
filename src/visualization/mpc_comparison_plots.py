"""
src/visualization/mpc_comparison_plots.py

"""
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.common import CONTROLLER_COLORS, _save

STATE_LABELS = {
    'bar_alt':          'Altitude    [m]',
    'bar_cr':           'Climb Rate  [m/s]',
    'x_speed':          'X Velocity  [m/s]',
    'y_speed':          'Y Velocity  [m/s]',
    'z_speed':          'Z Velocity  [m/s]',
    'att_act_pitch':    'Pitch Angle [deg]',
    'att_act_roll':     'Roll Angle  [deg]',
    'yaw_sin':          'Yaw Sine    [-]',
    'yaw_cos':          'Yaw Cosine  [-]',
    'north_pos':        'North Position [m]',
    'east_pos':         'East Position  [m]'
}

# --------------------------------------------------
# ── MPC tracking plots ───────────────────────────
# --------------------------------------------------

def _plot_tracking(results, ref_traj, state_vars, dT, Tsim, save_dir):

    time = np.arange(Tsim) * dT

    preferred_states = [
        'north_pos',   
        'east_pos',
        'bar_alt',
        'x_speed',
        'y_speed',
        'att_act_pitch',
        'att_act_roll',
    ]

    show_states = [s for s in preferred_states if s in state_vars]
    n_show = len(show_states)

    fig, axes = plt.subplots(n_show, 1, figsize=(11, 1.9 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]

    n_ref = min(len(ref_traj), Tsim)

    for ax, state_name in zip(axes, show_states):
        idx = state_vars.index(state_name)

        ax.plot(
            time[:n_ref], ref_traj[:n_ref, idx],
            'k--', linewidth=1.5, alpha=0.85, label='Reference'
        )

        mpc_values = []
        for name, res in results.items():
            xh = np.asarray(res['x_hist'])
            n = min(len(xh), Tsim)

            ax.plot(
                time[:n], xh[:n, idx],
                color = CONTROLLER_COLORS.get(name),
                linewidth = 1.3 if name == 'DATUM' else 1.0,
                alpha = 0.9,
                label = name
            )
            # collect MPC points for smart y-limit scaling
            if name not in ('PID', 'LQR') and n > 0:   # classical baselines may diverge
                mpc_values.append(xh[:n, idx])

        # y-limit scaling
        if mpc_values:
            combined = np.concatenate([ref_traj[:n_ref, idx]] + mpc_values)
            y_min, y_max = np.nanmin(combined), np.nanmax(combined)
            margin = max(0.15 * (y_max - y_min), 1.0)
            ax.set_ylim(y_min - margin, y_max + margin)

        ax.set_ylabel(STATE_LABELS.get(state_name, state_name), fontsize = 9)
        ax.grid(True, alpha = 0.3)

    axes[0].legend(fontsize = 8, loc = 'upper right', ncol = 5)
    axes[-1].set_xlabel('Time [s]')
    fig.suptitle('Closed-Loop State Tracking Comparison', fontsize = 12)
    fig.tight_layout()
    _save(fig, save_dir, 'MPC_state_tracking')




def _plot_3d_position_tracking(results, ref_traj, state_vars, dT, Tsim, save_dir):
    time = np.arange(Tsim) * dT

    # Extended to track both outer-loop positions and inner-loop attitudes cleanly
    preferred_states = [
        'north_pos',   
        'east_pos',
        'bar_alt',
        'x_speed',
        'y_speed',
        'att_act_pitch',
        'att_act_roll',
    ]

    show_states = [s for s in preferred_states if s in state_vars]
    n_show = len(show_states)

    fig, axes = plt.subplots(n_show, 1, figsize=(10, 1.7 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]

    n_ref = min(len(ref_traj), Tsim)

    for ax, state_name in zip(axes, show_states):
        idx = state_vars.index(state_name)

        ax.plot(
            time[:n_ref], ref_traj[:n_ref, idx],
            'k--', linewidth=1.2, alpha=0.8, label='Reference'
        )

        mpc_values = []
        for name, res in results.items():
            if 'x_hist' not in res: continue
            xh = np.asarray(res['x_hist'])
            n = min(len(xh), Tsim)

            ax.plot(
                time[:n], xh[:n, idx],
                color = CONTROLLER_COLORS.get(name),
                linewidth = 1.4 if name == 'DATUM' else 1.0,
                alpha = 0.85,
                label = name
            )
            if name not in ('PID', 'LQR') and n > 0:   # classical baselines may diverge
                mpc_values.append(xh[:n, idx])

        if mpc_values:
            combined = np.concatenate([ref_traj[:n_ref, idx]] + mpc_values)
            y_min, y_max = np.nanmin(combined), np.nanmax(combined)
            margin = max(0.12 * (y_max - y_min), 0.5)
            ax.set_ylim(y_min - margin, y_max + margin)

        ax.set_ylabel(STATE_LABELS.get(state_name, state_name), fontsize = 8)
        ax.grid(True, linestyle=":", alpha = 0.5)

    axes[0].legend(fontsize = 7, loc = 'upper right', ncol = 5, frameon=True)
    axes[-1].set_xlabel('Elapsed Flight Time [s]', fontsize=9)
    fig.suptitle('Closed-Loop Multivariable Spatial Tracking Flight Profiles', fontsize = 11, fontweight='bold')
    fig.tight_layout()
    _save(fig, save_dir, 'MPC_state_tracking')




def _plot_tracking_error(
    results,
    ref_traj,
    state_vars,
    dT,
    Tsim,
    save_dir,
):

    preferred_states = [
        'bar_alt',
        'bar_cr',
        'x_speed',
        'y_speed',
        'z_speed',
        'att_act_pitch',
        'att_act_roll',
    ]

    show_states = [s for s in preferred_states if s in state_vars]
    n_show = len(show_states)
    time = np.arange(Tsim) * dT

    fig, axes = plt.subplots(n_show, 1, figsize=(11, 1.9 * n_show), sharex=True)
    axes = np.atleast_1d(axes).flatten()

    for ax, state_name in zip(axes, show_states):
        idx = state_vars.index(state_name)
        mpc_errors = []

        for name, res in results.items():
            if 'x_hist' not in res:
                continue
            xh = np.asarray(res['x_hist'], dtype=float)
            n = min(len(xh), len(ref_traj), Tsim)
            error = xh[:n, idx] - ref_traj[:n, idx]

            ax.plot(
                time[:n], error,
                color=CONTROLLER_COLORS.get(name),
                linewidth=1.3 if name == 'DATUM' else 1.0,
                label=name
            )
            if name not in ('PID', 'LQR') and n > 0:   # classical baselines may diverge
                mpc_errors.append(error)

        ax.axhline(0.0, linewidth=0.8, linestyle='--', alpha=0.6)

        # --- SMART ERROR Y-LIMIT SCALING ---
        if mpc_errors:
            comb_err = np.concatenate(mpc_errors)
            e_min, e_max = np.nanmin(comb_err), np.nanmax(comb_err)
            margin = max(0.20 * (e_max - e_min), 0.5)
            ax.set_ylim(e_min - margin, e_max + margin)

        ax.set_ylabel(f'Error\n{STATE_LABELS.get(state_name, state_name)}', fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[0].legend(fontsize=8, loc='upper right', ncol=5)
    axes[-1].set_xlabel('Time [s]')
    fig.suptitle('Closed-Loop Tracking Error', fontsize=12)
    fig.tight_layout()
    _save(fig, save_dir, 'MPC_tracking_error')




def _plot_solve_time(results, dT, save_dir):
    controller_names = []
    means = []
    p95s = []
    maxima = []

    for name, res in results.items():
        if 'solve_time_hist' not in res:
            continue
        t = np.asarray(
            res['solve_time_hist'],
            dtype = float)
        t = t[np.isfinite(t)]
        if len(t) == 0:
            continue

        controller_names.append(name)
        means.append(np.mean(t))
        p95s.append(np.percentile(t, 95))
        maxima.append(np.max(t))

    fig, ax = plt.subplots(figsize = (8, 4.2))
    x     = np.arange(len(controller_names))
    width = 0.22

    ax.bar(x - width, means, width, label = 'Mean Solve Time', alpha=0.9)
    ax.bar(x, p95s, width, label = '95th Percentile', alpha=0.9)
    ax.bar(x + width, maxima, width, label = 'Max Solve Time', alpha=0.9)

    deadline_ms = dT * 1000.0

    ax.axhline(
        deadline_ms,
        linestyle = '--',
        color='red',
        linewidth = 1.2,
        label     = f'Real-Time Control Boundary ({deadline_ms:.1f} ms)')

    ax.set_xticks(x)
    ax.set_xticklabels(controller_names, rotation=20, ha='right')
    ax.set_ylabel('Execution Processing Latency [ms]', fontsize=10)
    ax.set_title('Closed-Loop Computational Timing Profiles', fontsize=11,)
    ax.grid(axis = 'y', linestyle=':', alpha = 0.6)
    ax.legend(fontsize = 8, loc = 'upper left')

    plt.tight_layout()
    _save(fig, save_dir, 'MPC_computational_performance')