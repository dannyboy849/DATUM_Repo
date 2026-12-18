"""
src/simulation/cl_simulation.py

runs the closed-loop simulation with the MPC controller and MLP residual,
then compares the results to the actual flight log

called by: run_pipeline.py

"""

import time

import numpy as np

from src.control.adaptive_cost import (
    soc_risk_penalty,
    state_risk_penalty,
)
from src.simulation.battery import estimate_power

# --------------------------------------------------
# ── closed-loop simulation loop ───────────────────
# --------------------------------------------------


def _run_loop(mpc,
              x0_init,
              plant_fn,
              A, B,
              solve_time_hist,
              Tsim, dT,
              wind_traj,
              wind_speed_traj,
              battery,
              power_traj,
              W_diag,
              sigma_bounds,
              ref_traj,
              c_bounds,
              residual_predictor = None,
              alpha: float       = 0.0,
              mu_bat: float      = 0.0,
              soc0               = 1.0,
              mu_state: float    = 0.0,
              u_prev_init        = None,
              label: str         = "",
              meas_noise         = None,
) -> dict:
    """
    run the closed-loop simulation tracking energy, SoC, and risk profiles.
    """
    battery.reset(soc0 = soc0)
    battery._elapsed = 0.0

    # initialize the tracking gate
    # gate    = ResidualGate(low_thresh = 0.03, med_thresh = 0.10)

    # array copy initialization
    x0 = np.asarray(
        x0_init,
        dtype=float,
    ).reshape(-1, 1).copy()

    c_bounds = np.asarray(
        c_bounds,
        dtype=float,
    ).reshape(-1)

    n_states = x0.size

    if c_bounds.size != n_states:
        raise ValueError(
            f"c_bounds has {c_bounds.size} entries but "
            f"the state dimension is {n_states}.")

    if sigma_bounds is None:
        sigma_vec = np.zeros(
            n_states,
            dtype=float,)
    else:
        sigma_vec = np.asarray(
            sigma_bounds,
            dtype=float,
        ).reshape(-1)

        if sigma_vec.size != n_states:
            raise ValueError(
                f"sigma_bounds has {sigma_vec.size} entries but "
                f"the state dimension is {n_states}.")

    if u_prev_init is None:
        u_prev = np.zeros(
            B.shape[1],
            dtype=float,
        )
    else:
        u_prev = np.asarray(
            u_prev_init,
            dtype=float,
        ).reshape(-1)

    if u_prev_init is None:
        raise ValueError("u_prev_init (trim command) must be given for every controller")
    if getattr(mpc, "step_hook", None) is not None:
        mpc.step_hook.reset()
    mpc.x0 = x0
    mpc.u0 = u_prev.reshape(-1, 1)      # same initial previous-input for the rate term, all controllers
    mpc.set_initial_guess()
    success_hist = []

    x_hist = []
    u_hist = []
    power_hist = []
    soc_hist = []
    energy_hist_wh = []
    endurance_hist = []

    risk_hist = []
    mode_hist = []
    risk_state_hist = []
    risk_wind_hist = []
    risk_battery_hist = []
    risk_residual_hist = []
    wind_speed_hist = []

    solve_time_hist.clear()

    cumulative_p = 0.0

    p_template = mpc.get_p_template(1)

    tightened_bounds = np.maximum(
        c_bounds - alpha * sigma_vec,
        0.0,)

    p_template["_p", 0, "tightened_bounds"] = (
        tightened_bounds.reshape(n_states, 1))

    p_template["_p", 0, "mu_state"] = np.array(
        [[float(mu_state)]])

    def p_fun(_):
        return p_template

    mpc.set_p_fun(p_fun)

    # --------------------------------------------------
    # closed-loop simulation
    # --------------------------------------------------

    try:
        from tqdm import tqdm
        bar = tqdm(range(Tsim), desc=f"{label or 'MPC':<24}", unit="step", dynamic_ncols=True, mininterval=0.5)
    except ImportError:
        bar = range(Tsim)

    for k in bar:

        x0_numeric = x0.reshape(-1)
        # controller sees the measurement, the plant evolves the true state
        x_meas = x0_numeric if meas_noise is None else x0_numeric + meas_noise[min(k, len(meas_noise) - 1)]

        # Residual predictor is deliberately not used to
        # alter controller parameters. Keep this argument
        # only for backward API compatibility.
        residual_est = np.zeros(
            n_states,
            dtype=float,
        )

        mode_hist.append("fixed")

        # --------------------------------------------------
        # MPC solve
        # --------------------------------------------------

        hook = getattr(mpc, "step_hook", None)   # ResidualRTI / DisturbanceObserver (set_x0, refine, after_solve)

        t0 = time.perf_counter()

        if hook is not None:
            hook.set_x0(x_meas)

        u0 = mpc.make_step(
            x_meas.reshape(-1, 1)
        )

        if hook is not None:
            u_ref = hook.refine(mpc)
            if u_ref is not None:
                u0 = u_ref
            hook.after_solve(mpc)

        solve_ms = (                              # includes the hook's work (RTI rollout + linearisation)
            time.perf_counter() - t0
        ) * 1000.0

        solve_time_hist.append(
            solve_ms
        )
        try:
            success_hist.append(float(bool(mpc.solver_stats.get('success', False))))
        except Exception:  # noqa: BLE001
            success_hist.append(np.nan)

        # live status: IPOPT success rate so far and the latest solve time
        if hasattr(bar, "set_postfix"):
            if k % 3 == 0:
                bar.set_postfix(ipopt_ok=f"{100 * np.nanmean(success_hist):.0f}%", solve=f"{solve_ms:.0f}ms", refresh=False)
        elif k % 25 == 0:
            print(f"[{label or 'MPC'}] step {k}/{Tsim}  ipopt_ok={100 * np.nanmean(success_hist):.0f}%  solve={solve_ms:.0f}ms")

        u_flat = np.asarray(
            u0,
            dtype=float,
        ).reshape(-1)

        u_prev = u_flat.copy()

        # --------------------------------------------------
        # plant propagation
        # --------------------------------------------------

        x_next_raw = plant_fn(
            x0_numeric,
            u_flat,)

        x0 = np.asarray(
            x_next_raw,
            dtype=float,
        ).reshape(-1, 1)

        xk = x0.reshape(-1)

        x_hist.append(xk.copy())

        u_hist.append(u_flat.copy())

        # --------------------------------------------------
        # reference
        # --------------------------------------------------

        xr_k = np.asarray(
            ref_traj[
                min(k, len(ref_traj) - 1)
            ],
            dtype=float,
        ).reshape(-1)

        # --------------------------------------------------
        # risk diagnostics
        # --------------------------------------------------

        r_state = (
            mu_state
            * state_risk_penalty(
                xk,
                xr_k,
                c_bounds,
                sigma_vec,
                alpha,
            )
        )

        if wind_speed_traj is not None and len(wind_speed_traj):
            wind_idx = min(k, len(wind_speed_traj) - 1)
            wind_mag = float(
                np.asarray(
                    wind_speed_traj[wind_idx],
                    dtype=float,
                ).reshape(-1)[0])
        else:
            wind_mag = 0.0

        wind_speed_hist.append(wind_mag)

        wind_safe_limit = 9.0
        wind_risk = (
            max(0.0, wind_mag - wind_safe_limit)
            / wind_safe_limit ) ** 2

        # no controller-specific residual adaptation
        residual_risk = 0.0

        # --------------------------------------------------
        # energy
        # --------------------------------------------------

        p_w, i_a = estimate_power(
            u_flat,
            power_traj,
            k,
            W_diag,
            battery.v_nominal,
            use_telemetry = False,)

        bat_state = battery.step(
            p_w,
            i_a,
            dT,)

        battery._elapsed = ((k + 1) * dT)

        cumulative_p += p_w

        avg_p = (cumulative_p / (k + 1))

        r_bat = (mu_bat * soc_risk_penalty(bat_state["soc"]))

        total_risk = (
            r_state
            + 0.25 * wind_risk
            + r_bat)

        power_hist.append(p_w)
        soc_hist.append(bat_state["soc"])
        energy_hist_wh.append(bat_state["energy_j"] / 3600.0)
        rem_endurance = battery.endurance_remaining(avg_p)
        endurance_hist.append(float(np.nan_to_num(rem_endurance, nan = 0.0, posinf = 300.0, neginf=0.0)))

        risk_state_hist.append(r_state)
        risk_wind_hist.append(0.25 * wind_risk)
        risk_battery_hist.append(r_bat)
        risk_residual_hist.append(residual_risk)
        risk_hist.append(total_risk)

    if hasattr(bar, "close"):
        bar.close()

    return {
        "x_hist": np.asarray(x_hist),
        "u_hist": np.asarray(u_hist),
        "power_hist": np.asarray(power_hist),
        "soc_hist": np.asarray(soc_hist),
        "energy_hist_wh": np.asarray(energy_hist_wh),
        "endurance_hist": np.asarray(endurance_hist),
        "risk_hist": np.asarray(risk_hist),
        "wind_speed_hist": np.asarray(wind_speed_hist),
        "solve_time_hist": np.asarray(solve_time_hist),
        "mode_hist": np.asarray(mode_hist),
        "risk_state_hist": np.asarray(risk_state_hist),
        "risk_wind_hist": np.asarray(risk_wind_hist),
        "risk_battery_hist": np.asarray(risk_battery_hist),
        "risk_residual_hist": np.asarray(risk_residual_hist),
        "solver_success_hist": np.asarray(success_hist),
        "energy_model": "quadratic PWM proxy (W_diag); NOT independent of the MPC energy term",}