"""
src/visualization/energy_plots.py

contains plots related to energy
"""

import matplotlib.pyplot as plt
import numpy as np

from src.visualization.common import CONTROLLER_COLORS, _save


def _plot_energy_full(results, dT, Tsim, battery_ah, v_nominal, save_dir):
    time = np.arange(Tsim) * dT
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    titles = [
        'Instantaneous Power (W)', 
        'State of Charge (%)',
        'Cumulative Energy (Wh)', 
        'Est. Remaining Endurance (min)'
    ]
    keys = ['power_hist', 'soc_hist', 'energy_hist_wh', 'endurance_hist']
    scales = [1.0, 100.0, 1.0, 1 / 60.0]

    for ax, title, key, sc in zip(axes, titles, keys, scales):
        mpc_trajs = []
        for name, res in results.items():
            raw_arr = np.asarray(res.get(key, np.zeros(1)), dtype=float) * sc
            
            # clean non-finite elements (replaces inf with nan so matplotlib ignores them)
            arr = np.where(np.isneginf(raw_arr), np.nan, raw_arr)
            arr = np.where(np.isposinf(arr), np.nan, arr)
            
            n = min(len(arr), Tsim)
            ax.plot(
                time[:n], arr[:n],
                color=CONTROLLER_COLORS.get(name, 'purple'),
                lw=1.5, label=name)
            
            if name not in ('PID', 'LQR') and n > 0:   # classical baselines may diverge
                finite_slice = arr[:n][np.isfinite(arr[:n])]
                if len(finite_slice) > 0:
                    mpc_trajs.append(finite_slice)

        # finite-only y-axis scaling
        if mpc_trajs:
            vals = np.concatenate(mpc_trajs)
            v_min, v_max = float(np.min(vals)), float(np.max(vals))
            
            if np.isclose(v_min, v_max):
                pad = 1.0
            else:
                pad = max(0.15 * (v_max - v_min), 0.5)
                
            ax.set_ylim(v_min - pad, v_max + pad)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Time (s)', fontsize=9)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8)

    plt.suptitle(f'Energy Analysis — {battery_ah:.0f}Ah / {v_nominal}V LiPo Battery', fontsize=12)
    plt.tight_layout()
    _save(fig, save_dir, 'MPC_energy_analysis')
    print("[plots] Energy analysis plot saved.")