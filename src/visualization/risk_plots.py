"""
src/visualization/risk_plots.py

plots for risk assessments
"""
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.common import CONTROLLER_COLORS, _save

# --------------------------------------------------
# ── wind risk plots ───────────────────────────────
# --------------------------------------------------

def plot_wind_risk(
    risk_hist,
    wind_speed_hist,
    dT,
    save_dir,
):
    """
    plot wind speed and the corresponding risk metric
    on separate y-axes

    parameters
    ----------
    risk_hist :
        wind-risk history
    wind_speed_hist : 
        measured/estimated wind-speed history [m/s]
    dT :
        simulation timestep [s]
    save_dir :
        output directory
    """

    risk_hist = np.asarray(
        risk_hist,
        dtype = float)

    wind_speed_hist = np.asarray(
        wind_speed_hist,
        dtype       = float)

    n = min(
        len(risk_hist),
        len(wind_speed_hist))

    time = np.arange(n) * dT

    fig, ax1    = plt.subplots(
        figsize = (10, 4.5))


    # --------------------------------------------------
    # wind speed
    # --------------------------------------------------

    line1 = ax1.plot(
        time,
        wind_speed_hist[:n],
        linewidth = 1.5,
        label     = 'Wind speed')

    ax1.set_xlabel(
        'Time [s]')

    ax1.set_ylabel(
        'Wind speed [m/s]')

    ax1.grid(
        True,
        alpha = 0.3)


    # --------------------------------------------------
    # risk
    # --------------------------------------------------

    ax2 = ax1.twinx()

    line2 = ax2.plot(
        time,
        risk_hist[:n],
        linewidth = 1.5,
        linestyle = '--',
        label     = 'Wind risk')

    ax2.set_ylabel('Wind risk')


    # --------------------------------------------------
    # combined legend
    # --------------------------------------------------

    lines = line1 + line2
    labels = [
        line.get_label()
        for line in lines]

    ax1.legend(
        lines,
        labels,
        loc = 'upper left')

    ax1.set_title('Environmental Disturbance and Risk Response')
    fig.tight_layout()

    _save(
        fig,
        save_dir,
        'wind_risk')

    print("[plots] Wind/risk diagnostic saved.")



# --------------------------------------------------
# ── motor commands ────────────────────────────────
# --------------------------------------------------

def _plot_motors(
    results,
    input_vars,
    dT,
    Tsim,
    save_dir,
    u_min=None,
    u_max=None,
):
    """
    compare the actuator command across all controllers
    """

    if not results:
        print("[plots] No controller results — skipping motor plot.")
        return


    # --------------------------------------------------
    # determine number of control inputs
    # --------------------------------------------------
    
    valid_results = [
        res for res in results.values()
        if 'u_hist' in res]

    if not valid_results:
        print("[plots] No u_hist data — skipping motor plot.")
        return

    n_u = valid_results[0]['u_hist'].shape[1]

    ncols = 2
    nrows = int(np.ceil(n_u / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12, nrows * 2.7),
        sharex=True,)

    axes = np.atleast_1d(axes).flatten()


    # --------------------------------------------------
    # plot each motor
    # --------------------------------------------------

    for i in range(n_u):

        ax = axes[i]

        for name, res in results.items():

            if 'u_hist' not in res:
                continue

            u_hist = np.asarray(
                res['u_hist'],
                dtype = float)

            n = min(
                len(u_hist),
                Tsim)

            if i >= u_hist.shape[1]:
                continue

            time = np.arange(n) * dT

            ax.plot(
                time,
                u_hist[:n, i],
                color     = CONTROLLER_COLORS.get(name),
                linewidth = 1.1,
                alpha     = 0.9,
                label     = name,)

        # actuator limits (PWM inputs in microseconds, attitude-command inputs in degrees)
        lo = float(u_min[i]) if u_min is not None else 1000.0
        hi = float(u_max[i]) if u_max is not None else 2000.0
        for lim in (lo, hi):
            ax.axhline(lim, linewidth = 0.8, linestyle = ':', alpha = 0.7,)
        ax.axhline(0.5 * (lo + hi), linewidth = 0.7, linestyle = '--', alpha = 0.5,)

        label = (
            input_vars[i]
            if i < len(input_vars)
            else f'Motor {i + 1}')

        unit = 'deg' if 'att_des' in str(label) else 'PWM [μs]'
        ax.set_ylabel(
            f'{label}\n{unit}',
            fontsize = 9)

        pad = 0.05 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)

        ax.grid(
            True,
            alpha = 0.3)

        if i == 0:
            ax.legend(
                fontsize = 8,
                loc      = 'upper right',
                ncol     = 2)

    # --------------------------------------------------
    # hide unused axes
    # --------------------------------------------------

    for j in range(
        n_u,
        len(axes)
    ):
        axes[j].set_visible(False)

    axes[-1].set_xlabel(
        'Time [s]')

    fig.suptitle(
        'Control Input Comparison',
        fontsize = 12)

    fig.tight_layout()

    _save(
        fig,
        save_dir,
        'MPC_motor_commands')

    print("[plots] Motor command comparison saved.")