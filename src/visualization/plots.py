"""
src/visualization/plots.py

organizes data into the shapes utils/plots.py expects,
then calls each plot function in sequence

four-panel energy figure:
  1. Instantaneous power [W]
  2. State of Charge [%]
  3. Cumulative energy [Wh]
  4. Estimated remaining endurance [min]

called by: DATUM.py  (after evaluate_model)

"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.visualization.common import CONTROLLER_COLORS

# --------------------------------------------------
# ── error and motor plots ─────────────────────────
# --------------------------------------------------

def _save(fig, save_dir: Path, stem: str):

    for sub, ext in [('model_png', 'png')]:   # ('mpc_pdf', 'pdf'), 
        d = save_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f'{stem}.{ext}', dpi=600, bbox_inches='tight')
    plt.close(fig)


def _plot_rmse_table(results, ref_traj, state_vars):

    ref = np.asarray(ref_traj, dtype=float)



    # --------------------------------------------------
    # physical-unit RMSE
    # --------------------------------------------------

    print("\n" + "=" * 120)
    print("Per-state Closed-Loop Tracking RMSE")
    print("=" * 120)

    header = f"{'Controller':<26}"

    for state_name in state_vars:
        header += f"{state_name:>14}"
        
    print(header)
    print("-" * 120)

    rmse_by_controller = {}
    nrmse_by_controller = {}


    for name, res in results.items():

        if 'x_hist' not in res:
            continue

        xh = np.asarray(
            res['x_hist'],
            dtype = float)

        n = min(len(xh), len(ref))

        if n == 0:
            continue

        rmse_values = []
        nrmse_values = []

        for j, state_name in enumerate(state_vars):

            error = (
                xh[:n, j]
                - ref[:n, j])

            finite = np.isfinite(error)

            if not np.any(finite):
                rmse = np.nan
                nrmse = np.nan

            else:
                error_finite = error[finite]

                rmse = float(
                    np.sqrt(
                        np.mean(
                            error_finite ** 2
                        )
                    )
                )

                ref_state = ref[:n, j]
                xh_state  = xh[:n, j]

                print(
                    f"[RMSE DEBUG] {name} | {state_name} | "
                    f"RMSE={rmse:.3f} | "
                    f"ref_std={np.std(ref_state):.3f} | "
                    f"ref_range=[{np.min(ref_state):.3f}, {np.max(ref_state):.3f}] | "
                    f"sim_range=[{np.min(xh_state):.3f}, {np.max(xh_state):.3f}] | "
                    f"mean_error={np.mean(error_finite):.3f}")

                ref_finite = np.isfinite(ref_state)

                ref_std = float(
                    np.std(ref_state[ref_finite]))

                if ref_std > 1e-12:
                    nrmse = rmse / ref_std
                else:
                    nrmse = np.nan

            rmse_values.append(rmse)
            nrmse_values.append(nrmse)

        rmse_by_controller[name] = rmse_values
        nrmse_by_controller[name] = nrmse_values

        row = f"{name:<26}"

        for value in rmse_values:
            row += (
                f"{value:>14.4f}"
                if np.isfinite(value)
                else f"{'NaN':>14}")

        print(row)
    print("=" * 120)



    # --------------------------------------------------
    # normalized RMSE
    # --------------------------------------------------

    print("\n" + "=" * 120)
    print("PER-STATE NORMALIZED CLOSED-LOOP TRACKING RMSE")
    print("=" * 120)

    header = f"{'Controller':<26}"

    for state_name in state_vars:
        header += f"{state_name:>14}"

    print(header)
    print("-" * 120)

    for name, values in nrmse_by_controller.items():

        row = f"{name:<26}"

        for value in values:
            row += (
                f"{value:>14.4f}"
                if np.isfinite(value)
                else f"{'NaN':>14}"
            )

        print(row)

    print("=" * 120)



    # --------------------------------------------------
    # aggregate normalized RMSE
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print(f"{'Controller':<26}{'Overall NRMSE':>16}")
    print("=" * 60)

    for name, values in nrmse_by_controller.items():

        finite_values = np.asarray(
            values,
            dtype=float
        )

        finite_values = finite_values[
            np.isfinite(finite_values)
        ]

        if len(finite_values) == 0:
            overall_nrmse = np.nan
        else:
            overall_nrmse = float(
                np.sqrt(
                    np.mean(
                        finite_values ** 2
                    )
                )
            )

        print(
            f"{name:<26}"
            f"{overall_nrmse:>16.4f}"
        )

    print("=" * 60)

    return {
        'rmse': rmse_by_controller,
        'nrmse': nrmse_by_controller,
    }


def _plot_rmse_bars(results, ref_traj, state_vars, save_dir):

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

    if not show_states:
        print("[plots] No preferred states found for RMSE plot.")
        return

    x = np.arange(len(show_states))
    width = 0.8 / max(len(results), 1)

    fig, ax = plt.subplots(figsize = (12, 5))

    # store RMSE values by controller
    rmse_results = {}


    # --------------------------------------------------
    # per-state RMSE
    # --------------------------------------------------

    for i, (name, res) in enumerate(results.items()):

        if 'x_hist' not in res:
            print(
                f"[plots] WARNING: {name} has no x_hist. "
                "Skipping RMSE calculation.")
            continue

        xh = np.asarray(res['x_hist'], dtype = float)
        ref = np.asarray(ref_traj, dtype = float)
        n = min(len(xh), len(ref))

        if n == 0:
            print(f"[plots] WARNING: {name} has empty trajectory.")
            continue
        
        rmses = []

    for i, (name, res) in enumerate(results.items()):
        if 'x_hist' not in res:
            continue
        xh = np.asarray(res['x_hist'], dtype=float)
        ref = np.asarray(ref_traj, dtype=float)
        n = min(len(xh), len(ref))
        if n == 0:
            continue

        rmses = []
        for state_name in show_states:
            j = state_vars.index(state_name)
            error = xh[:n, j] - ref[:n, j]
            finite = np.isfinite(error)
            rmses.append(float(np.sqrt(np.mean(error[finite] ** 2))) if np.any(finite) else np.nan)

        rmse_results[name] = rmses
        ax.bar(
            x + i * width, rmses, width,
            label = name, color = CONTROLLER_COLORS.get(name), alpha = 0.85
        )


    # --------------------------------------------------
    # plot formatting
    # --------------------------------------------------

    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels(show_states, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Tracking RMSE [Log Scale]')
    ax.set_yscale('log')  # Log scale accommodates PID (10^3) and MPCs (10^0)
    ax.set_title('Closed-Loop Tracking RMSE by State (Logarithmic Scale)')
    ax.grid(True, axis='y', alpha=0.3, which='both')
    ax.legend(fontsize=8, loc='upper right')
    
    plt.tight_layout()
    _save(fig, save_dir, 'MPC_rmse_comparison')

    # --------------------------------------------------
    # numerical per-state RMSE
    # --------------------------------------------------

    print("\n" + "=" * 120)
    print("PER-STATE CLOSED-LOOP TRACKING RMSE")
    print("=" * 120)

    header = f"{'Controller':<26}"

    for state_name in show_states:
        header += f"{state_name:>14}"

    print(header)
    print("-" * 120)

    for name, rmses in rmse_results.items():

        row = f"{name:<26}"

        for rmse in rmses:
            if np.isfinite(rmse):
                row += f"{rmse:>14.4f}"
            else:
                row += f"{'NaN':>14}"

        print(row)

    print("=" * 120)