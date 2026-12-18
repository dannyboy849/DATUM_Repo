"""
src/baselines/classical.py

classical (non-MPC) baselines for closed-loop DATUM evaluation:
    run_scheduled_lqr  heading-scheduled LQR, same nominal model and Q/R as the MPCs (default)
    run_pid_baseline   vehicle-aware multivariable PID (below)

why LQR is the default: the identified model already contains the autopilot's attitude loops, and its
lateral response to a roll command changes sign within ~2-4 s. Static-allocation PID (single-step or a
cascaded position->velocity->attitude design) cannot stabilise it, so it would be a straw-man baseline.

vehicle-aware PID baseline

the controller:
    1. computes multivariable PID corrections in state space
    2. allocates those corrections across all actuator channels using B
    3. biases the command around the observed hover/trim command
    4. enforces the same actuator bounds as MPC
"""

from __future__ import annotations

import numpy as np

from src.simulation.battery import estimate_power

# ---------------------------------------------------------------------
# default starting gains
# ---------------------------------------------------------------------

DEFAULT_GAINS = {
    # vertical loop
    "bar_alt":        (0.30, 0.020, 0.010),
    "bar_cr":         (0.80, 0.080, 0.020),

    # translational velocity
    "x_speed":        (0.30, 0.030, 0.010),
    "y_speed":        (0.30, 0.030, 0.010),
    "z_speed":        (0.20, 0.020, 0.010),

    # attitude
    "att_act_pitch":  (0.80, 0.020, 0.030),
    "att_act_roll":   (0.80, 0.020, 0.030),

    # yaw state updates for native sin/cos states
    "yaw_sin":        (0.40, 0.010, 0.020),
    "yaw_cos":        (0.40, 0.010, 0.020),
    "att_act_yaw":    (0.40, 0.010, 0.020),
}


# ---------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------

def _safe_index(names: list[str], name: str) -> int | None:
    """return state index if present, otherwise None"""
    try:
        return names.index(name)
    except ValueError:
        return None


def _clip_vector(
    value: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    return np.minimum(
        np.maximum(value, lower),
        upper,)


def _allocate_state_command(
    B: np.ndarray,
    state_command: np.ndarray,
    u_hover: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    damping: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    allocate a desired state-space correction through the learned
    actuator matrix B.

    Let q be a normalized actuator correction obtained from a regularized least-squares

    returns
    -------
    u_sat:
        saturated actuator command

    achieved_state_command:
        state correction actually achievable after saturation
    """

    B = np.asarray(B, dtype=float)
    u_hover = np.asarray(u_hover, dtype=float).flatten()
    u_min = np.asarray(u_min, dtype=float).flatten()
    u_max = np.asarray(u_max, dtype=float).flatten()
    state_command = np.asarray(state_command, dtype=float).flatten()

    n_u = B.shape[1]

    if len(u_hover) != n_u:
        raise ValueError(
            f"u_hover has {len(u_hover)} entries, "
            f"but B has {n_u} control inputs.")

    # actuator span around the trim/hover command.
    u_span = 0.5 * (u_max - u_min)
    u_span = np.maximum(u_span, 1.0)

    # B_eff maps normalized actuator changes to state changes.
    B_eff = B @ np.diag(u_span)

    # tikhonov regularization:
    H = B_eff.T @ B_eff + damping * np.eye(n_u)
    rhs = B_eff.T @ state_command

    try:
        q = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        q = np.linalg.pinv(
            B_eff,
            rcond=1e-5,
        ) @ state_command

    # normalize extreme numerical solutions before actuator clipping
    q = np.nan_to_num(
        q,
        nan     = 0.0,
        posinf  = 1.0,
        neginf  = -1.0,)

    u_unsat = u_hover + u_span * q

    # same actuator limits as MPC.
    u_sat = _clip_vector(
        u_unsat,
        u_min,
        u_max,)

    # recover the generalized state command actually achieved
    q_achieved = (u_sat - u_hover) / u_span

    achieved_state_command = B_eff @ q_achieved

    return u_sat, achieved_state_command


# ---------------------------------------------------------------------
# pid controller
# ---------------------------------------------------------------------

def run_pid_baseline(
    df,
    state_vars,
    input_vars,
    plant_fn,
    battery,
    power_traj,
    W_diag,
    dT,
    ref_traj,
    A,
    B,
    u_min,
    u_max,
    u_hover            = None,
    vehicle_type       = "unknown",
    gains              = None,
    integral_limit     = 10.0,
    derivative_filter  = 0.80,
    allocator_damping  = 1e-4,
    soc0               = 1.0,
    Tsim               = None,
    verbose            = True,
    pos_gain           = 0.0,      # outer position loop [1/s]: v_ref += pos_gain * (p_ref - p)
    meas_noise         = None,
) -> dict:
    """
    run a vehicle-aware multivariable PID baseline
    """

    state_vars = list(state_vars)
    input_vars = list(input_vars)

    states_raw = df[state_vars].to_numpy(dtype=float)

    n_x = len(state_vars)
    n_u = len(input_vars)

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    u_min = np.asarray(u_min, dtype=float).flatten()
    u_max = np.asarray(u_max, dtype=float).flatten()

    if B.shape != (n_x, n_u):
        raise ValueError(
            f"B has shape {B.shape}, but expected "
            f"({n_x}, {n_u}).")

    if len(u_min) != n_u or len(u_max) != n_u:
        raise ValueError(
            "u_min/u_max dimensions do not match input_vars.")

    # --------------------------------------------------------------
    # trim / hover command
    # --------------------------------------------------------------

    if u_hover is None:
        if all(c in df.columns for c in input_vars):
            u_hover = np.median(
                df[input_vars].to_numpy(dtype=float),
                axis=0,)
        else:
            u_hover = 0.5 * (u_min + u_max)

    u_hover = np.asarray(
        u_hover,
        dtype=float,
    ).flatten()

    if len(u_hover) != n_u:
        raise ValueError(
            f"u_hover has {len(u_hover)} values, "
            f"expected {n_u}.")

    u_hover = _clip_vector(
        u_hover,
        u_min,
        u_max,)

    # --------------------------------------------------------------
    # PID gains
    # --------------------------------------------------------------

    active_gains = (
        DEFAULT_GAINS.copy()
        if gains is None
        else {**DEFAULT_GAINS, **gains})

    kp = np.zeros(n_x)
    ki = np.zeros(n_x)
    kd = np.zeros(n_x)

    active_state_names = []

    for j, name in enumerate(state_vars):
        if name in active_gains:
            kp[j] = float(active_gains[name][0])
            ki[j] = float(active_gains[name][1])
            kd[j] = float(active_gains[name][2])

            # only activate a state when at least one gain is nonzero
            if (
                abs(kp[j]) > 0.0
                or abs(ki[j]) > 0.0
                or abs(kd[j]) > 0.0
            ):
                active_state_names.append(name)

    if verbose:
        print(
            f"[PID] vehicle={vehicle_type} | "
            f"inputs={input_vars}")
        print(f"[PID] active state loops={active_state_names}")
        print(f"[PID] u_hover={np.round(u_hover, 2)}")

    # --------------------------------------------------------------
    # memory
    # --------------------------------------------------------------

    pos_pairs = [(state_vars.index(p_), state_vars.index(v_))
                 for p_, v_ in (("north_pos", "x_speed"), ("east_pos", "y_speed"), ("bar_alt", "bar_cr"))
                 if p_ in state_vars and v_ in state_vars]

    integral_error = np.zeros(n_x)
    previous_error = np.zeros(n_x)
    filtered_derivative = np.zeros(n_x)

    # --------------------------------------------------------------
    # sim length
    # --------------------------------------------------------------

    N_available = min(
        len(states_raw),
        len(ref_traj),)

    N = (
        N_available
        if Tsim is None
        else min(int(Tsim), N_available))

    # --------------------------------------------------------------
    # plant reset
    # --------------------------------------------------------------

    # make_casadi_symbolic_plant will expose reset() after the
    # plant.py modification 
    if hasattr(plant_fn, "reset"):
        plant_fn.reset()

    battery.reset(soc0=soc0)
    battery._elapsed = 0.0

    x = states_raw[0].copy()

    # --------------------------------------------------------------
    # history
    # --------------------------------------------------------------

    x_hist = []
    u_hist = []
    power_hist = []
    soc_hist = []
    energy_hist_wh = []
    endurance_hist = []

    pid_command_hist = []
    achieved_command_hist = []
    saturation_hist = []

    cumulative_p = 0.0

    # --------------------------------------------------------------
    # closed-loop sim
    # --------------------------------------------------------------

    for k in range(N):

        xr = np.asarray(
            ref_traj[
                min(k, len(ref_traj) - 1)
            ],
            dtype=float,
        ).flatten()

        xm = x if meas_noise is None else x + meas_noise[min(k, len(meas_noise) - 1)]

        # outer position loop: position error -> velocity setpoint (positions are not directly actuated,
        # so the inner allocation through B cannot correct them on its own)
        if pos_gain > 0.0 and pos_pairs:
            xr = xr.copy()
            for ip, iv_ in pos_pairs:
                xr[iv_] += pos_gain * (xr[ip] - xm[ip])

        # ----------------------------------------------------------
        # tracking error
        # ----------------------------------------------------------

        error = xr - xm

        # ----------------------------------------------------------
        # derivative
        # ----------------------------------------------------------

        derivative_raw = (error - previous_error) / max(float(dT), 1e-9)

        # low-pass filter the derivative to avoid noise
        alpha = float(
            np.clip(
                derivative_filter,
                0.0,
                0.9999,
            )
        )

        filtered_derivative = (
            alpha * filtered_derivative
            + (1.0 - alpha) * derivative_raw
        )

        # ----------------------------------------------------------
        # candidate integral update
        # ----------------------------------------------------------

        integral_candidate = np.clip(
            integral_error + error * dT,
            -integral_limit,
            integral_limit,)

        # ----------------------------------------------------------
        # PID state-space command
        # ----------------------------------------------------------

        pid_command = (
            kp * error
            + ki * integral_candidate
            + kd * filtered_derivative)

        pid_command = np.nan_to_num(
            pid_command,
            nan     = 0.0,
            posinf  = 0.0,
            neginf  = 0.0,)

        # ----------------------------------------------------------
        # actuator allocation
        # ----------------------------------------------------------

        u, achieved_command = _allocate_state_command(
            B               = B,
            state_command   = pid_command,
            u_hover         = u_hover,
            u_min           = u_min,
            u_max           = u_max,
            damping         = allocator_damping,)

        # ----------------------------------------------------------
        # anti-windup
        # ----------------------------------------------------------

        allocation_error = (achieved_command - pid_command)

        # back-calculation term. this prevents the integrator from
        # continuing to build when it's hits its limits
        kaw = 1.0

        integral_error = np.clip(
            integral_candidate
            + kaw * allocation_error * dT,
            -integral_limit,
            integral_limit,)

        previous_error = error.copy()

        # ----------------------------------------------------------
        # saturation diagnostic
        # ----------------------------------------------------------

        saturated = (np.abs(u - u_min) < 1e-6) | (np.abs(u - u_max) < 1e-6)

        # ----------------------------------------------------------
        # plant
        # ----------------------------------------------------------

        x = plant_fn(x, u)

        # ----------------------------------------------------------
        # energy
        # ----------------------------------------------------------

        p_w, i_a = estimate_power(
            u,
            power_traj,
            k,
            W_diag,
            battery.v_nominal,
            use_telemetry = False,)

        bat = battery.step(
            p_w,
            i_a,
            dT,)

        cumulative_p += p_w
        avg_p = cumulative_p / (k + 1)

        # ----------------------------------------------------------
        # history
        # ----------------------------------------------------------

        x_hist.append(x.copy())
        u_hist.append(u.copy())
        power_hist.append(p_w)

        soc_hist.append(bat["soc"])

        energy_hist_wh.append(bat["energy_j"] / 3600.0)

        endurance_hist.append(battery.endurance_remaining(avg_p))

        pid_command_hist.append(pid_command.copy())

        achieved_command_hist.append(achieved_command.copy())

        saturation_hist.append(saturated.astype(float))

        # diagnostics
        if verbose and (k < 5 or k % 100 == 0):
            print(
                f"[PID] k={k:4d} | "
                f"err_norm={np.linalg.norm(error):.4f} | "
                f"PWM mean={np.mean(u):.1f} | "
                f"PWM min={np.min(u):.1f} | "
                f"PWM max={np.max(u):.1f}"
            )

    return {
        "x_hist": np.asarray(x_hist),
        "u_hist": np.asarray(u_hist),
        "power_hist": np.asarray(power_hist),
        "soc_hist": np.asarray(soc_hist),
        "energy_hist_wh": np.asarray(energy_hist_wh),
        "endurance_hist": np.asarray(endurance_hist),

        "pid_command_hist": np.asarray(
            pid_command_hist),

        "achieved_command_hist": np.asarray(
            achieved_command_hist),

        "saturation_hist": np.asarray(
            saturation_hist),

        "risk_hist": np.zeros(N),

        "vehicle_type": vehicle_type,
        "input_vars": input_vars,
        "u_hover": u_hover,
        "gains": active_gains,}



# ---------------------------------------------------------------------
# gain tuning on the DESIGN model (never on the evaluation plant)
# ---------------------------------------------------------------------

def tune_pid_gains(
    df, state_vars, input_vars, design_plant, dT, ref_traj, A, B, u_min, u_max, u_hover,
    Tsim, battery_factory, kp_scales=(0.25, 0.5, 1.0, 2.0, 4.0), ki_scales=(0.0, 0.5, 1.0, 2.0),
    kd_scales=(0.0, 1.0, 3.0), pos_gains=(0.0, 0.05, 0.1, 0.2, 0.4),
):
    """
    grid search over global multipliers of DEFAULT_GAINS (kp, ki, kd scaled separately) and the outer
    position-loop gain.
    The closed loop is simulated on `design_plant` (the nominal model the MPCs are designed on), so the
    PID gets the same model knowledge as the MPCs and no access to the evaluation plant.
    score = mean over the PID-controlled states of RMSE / std(reference)   (diverged runs -> inf)
    """
    ref = np.asarray(ref_traj, float)[:Tsim]
    idx = [state_vars.index(k) for k in list(DEFAULT_GAINS) + ["north_pos", "east_pos"] if k in state_vars]
    scale = np.maximum(ref[:, idx].std(0), 1e-2)

    def score(gains, pg=0.0):
        with np.errstate(all="ignore"):
            r = run_pid_baseline(df=df, state_vars=state_vars, input_vars=input_vars, plant_fn=design_plant,
                                 battery=battery_factory(), power_traj=None, W_diag=None, dT=dT,
                                 ref_traj=ref_traj, A=A, B=B, u_min=u_min, u_max=u_max, u_hover=u_hover,
                                 gains=gains, Tsim=Tsim, verbose=False, pos_gain=pg)
        X = r["x_hist"]
        if X.shape[0] < len(ref) or not np.all(np.isfinite(X)):
            return np.inf
        e = np.sqrt(((X[:, idx] - ref[:len(X), idx]) ** 2).mean(0)) / scale
        return float(e.mean())

    best, best_s, best_m = None, np.inf, (1.0, 1.0, 1.0, 0.0)
    for kp in kp_scales:
        for ki in ki_scales:
            for kd in kd_scales:
                g = {k: (v[0] * kp, v[1] * ki, v[2] * kd) for k, v in DEFAULT_GAINS.items()}
                for pg in pos_gains:
                    sc = score(g, pg)
                    if sc < best_s:
                        best, best_s, best_m = g, sc, (kp, ki, kd, pg)
    print(f"[PID] tuned on the design model: (kp, ki, kd scale, pos gain) = {best_m} | "
          f"score {best_s:.3f} (default gains, no position loop: {score(None):.3f})")
    return best, best_m[3]



# ---------------------------------------------------------------------
# gain-scheduled LQR (classical optimal-control baseline)
# ---------------------------------------------------------------------

def run_scheduled_lqr(
    df, state_vars, input_vars, plant_fn, battery, power_traj, W_diag, dT, ref_traj, nominal,
    u_min, u_max, u_hover, Q, R, soc0=1.0, Tsim=None, verbose=True, meas_noise=None, u_ub_traj=None,
) -> dict:
    """
    u_k = clip( u_hover - K(x_k) (x_k - x_ref,k) )
    K(x_k) is the infinite-horizon discrete LQR gain of the nominal model linearised at the current
    state (heading-scheduled), with the SAME Q and R as the MPCs. Same model and weights, no constraints and
    no preview: the comparison isolates what the MPC adds.
    """
    from scipy.linalg import solve_discrete_are

    sv = list(state_vars)
    states_raw = df[sv].to_numpy(dtype=float)
    ref = np.asarray(ref_traj, float)
    u_min, u_max = np.asarray(u_min, float).ravel(), np.asarray(u_max, float).ravel()
    u_hover = _clip_vector(np.asarray(u_hover, float).ravel(), u_min, u_max)
    Qm, Rm = np.diag(np.asarray(Q, float)), np.diag(np.asarray(R, float))
    N = min(len(states_raw), len(ref)) if Tsim is None else min(int(Tsim), len(states_raw), len(ref))
    if hasattr(plant_fn, "reset"):
        plant_fn.reset()
    battery.reset(soc0=soc0)
    battery._elapsed = 0.0
    x = states_raw[0].copy()
    u = u_hover.copy()
    K = None
    x_hist, u_hist, power_hist, soc_hist, energy_hist_wh, endurance_hist, sat_hist = [], [], [], [], [], [], []
    cumulative_p, n_fail = 0.0, 0

    for k in range(N):
        xm = x if meas_noise is None else x + meas_noise[min(k, len(meas_noise) - 1)]
        A, B, _ = nominal.linearize(xm, u)
        Ad = np.eye(A.shape[0]) + A
        try:
            P = solve_discrete_are(Ad, B, Qm, Rm)
            K = np.linalg.solve(Rm + B.T @ P @ B, B.T @ P @ Ad)
        except (np.linalg.LinAlgError, ValueError):
            n_fail += 1                                       # keep the previous gain
        xr = ref[min(k, len(ref) - 1)]
        ub = u_max if u_ub_traj is None else np.minimum(u_max, u_ub_traj[min(k, len(u_ub_traj) - 1)])
        u = _clip_vector(u_hover - K @ (xm - xr), u_min, ub)
        x = np.asarray(plant_fn(x, u), float).ravel()

        p_w, i_a = estimate_power(u, power_traj, k, W_diag, battery.v_nominal, use_telemetry=False)
        bat = battery.step(p_w, i_a, dT)
        cumulative_p += p_w
        x_hist.append(x.copy()); u_hist.append(u.copy()); power_hist.append(p_w)
        soc_hist.append(bat["soc"]); energy_hist_wh.append(bat["energy_j"] / 3600.0)
        endurance_hist.append(battery.endurance_remaining(cumulative_p / (k + 1)))
        sat_hist.append(((np.abs(u - u_min) < 1e-6) | (np.abs(u - u_max) < 1e-6)).astype(float))
    if verbose:
        print(f"[LQR] heading-scheduled LQR | DARE failures {n_fail}/{N} | "
              f"saturated {100 * np.mean(sat_hist):.0f}% of input samples")
    return {
        "x_hist": np.asarray(x_hist), "u_hist": np.asarray(u_hist), "power_hist": np.asarray(power_hist),
        "soc_hist": np.asarray(soc_hist), "energy_hist_wh": np.asarray(energy_hist_wh),
        "endurance_hist": np.asarray(endurance_hist), "saturation_hist": np.asarray(sat_hist),
        "risk_hist": np.zeros(N), "input_vars": list(input_vars), "u_hover": u_hover,
    }
