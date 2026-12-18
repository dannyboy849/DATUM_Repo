"""
src/control/controller.py

build and save MPC bundle for later use in src/evaluation/comparison.py in run_mpc_comparison

"""

import casadi as ca
import do_mpc
import numpy as np

from src.control.adaptive_cost import get_adaptive_vtol_weights


def _build_mpc(
    model,
    A,
    B,
    dT,
    N_h,
    u_min,
    u_max,
    beta      = 1.0,
    gamma     = 0.0,
    mu_bat    = 0.0,
    mu_state  = 0.0,
    u_hover   = None,
    W_diag    = None,
    v_nominal = 44.4,
    Q_fixed   = None,
    R_fixed   = None,
    adaptive_weights = False,
    terminal_scale   = 5.0,
    max_iter         = 60,
    rterm            = None,
    P_terminal       = None,   # terminal weight (lqr cost-to-go); None -> terminal_scale * Q
    trust_weight     = None,   # rti trust region: per-input weight on (u - u_bar)^2; None/0 -> off
    alt_undershoot   = 0.0,    # extra weight factor on altitude below the reference (asymmetric penalty); 0 -> off
    ground_clear     = None,   # (h_min, weight): soft barrier below min(h_ref, h_min) [altitude = state 0]; None -> off
):
    
    """
    build and configure the MPC controller

    cost (stage):
      ‖x - x_ref‖²_Q                  tracking
    + β ‖u - u_hover‖²_R              control effort / hover deviation
    + γ · P_ref                       energy penalty
    + μ_bat · ρ_bat(SoC)              TVP SoC
    + μ_state · ρ_state(x)            tightened Q
d
    control-rate constraint |Δu| ≤ Δu_max prevents current spikes
    """

    n_u = B.shape[1]

    if u_hover is None:
        u_hover = np.full(
            n_u,
            1500.0,
            dtype = float)

    u_hover = np.asarray(
        u_hover,
        dtype = float
    ).reshape(-1, 1)


    # --------------------------------------------------
    # MPC object
    # --------------------------------------------------
    mpc = do_mpc.controller.MPC(model)

    mpc.set_param(
        n_horizon   = N_h, 
        t_step      = dT, 
        store_full_solution = False,
        nlpsol_opts = {
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.warm_start_bound_push': 1e-9,        # tighter boundaries for precision
            'ipopt.warm_start_mult_bound_push': 1e-9,   # helps continuous soft constraints
            'ipopt.max_iter': int(max_iter),
            'ipopt.tol': 1e-4,                          # tolerance loosening recovers tracking accuracy
            'print_time': 0,
            'ipopt.print_level': 0,      # silence IPOPT iteration tables (progress bar shows status)
            'ipopt.sb': 'yes',           # suppress the IPOPT banner
        }
    )


    # --------------------------------------------------
    # symbolic variables
    # --------------------------------------------------
    x       = model.x['x']
    u       = model.u['u']
    xr      = model.tvp['xr']
    phase   = model.tvp["flight_phase"]


    # --------------------------------------------------
    # adaptive phase-dependent Q/R
    # --------------------------------------------------
    n_x = A.shape[0]
    n_u = B.shape[1]

    if adaptive_weights:
        phase = model.tvp['flight_phase']
        Q_sym, R_sym = get_adaptive_vtol_weights(phase, n_u)

    else:
        if Q_fixed is None:
            Q_fixed = np.ones(n_x, dtype=float)
        else:
            Q_fixed = np.asarray(Q_fixed, dtype=float).flatten()
            if len(Q_fixed) != n_x:
                raise ValueError(f"Q_fixed length {len(Q_fixed)} != n_x {n_x}")

        if R_fixed is None:
            R_fixed = np.ones(n_u, dtype=float)
        else:
            R_fixed = np.asarray(R_fixed, dtype=float).flatten()

        Q_sym = ca.diag(ca.DM(Q_fixed))
        R_sym = ca.diag(ca.DM(R_fixed))


    # --------------------------------------------------
    # tracking
    # --------------------------------------------------
    x_error = x - xr

    tracking_cost = (
        x_error.T
        @ Q_sym
        @ x_error)


    # --------------------------------------------------
    # control effort
    # --------------------------------------------------
    u_error = (
        u - ca.DM(u_hover))

    control_cost = (
        beta
        * u_error.T
        @ R_sym
        @ u_error)


    # --------------------------------------------------
    # control-dependent energy cost
    # --------------------------------------------------
    u_norm = ca.fmax(
        0.0,
        ca.fmin(
            1.0,
            (u - 1000.0) / 1000.0))

    if W_diag is not None:
        W = ca.DM(
            np.asarray(
                W_diag,
                dtype=float
            ).reshape(-1, 1))

        current_est = ca.sum1(
            W * ca.power(
                u_norm,
                2))

    else:
        current_est = ca.sum1(
            ca.power(u_norm, 2))

    power_est = (
        float(v_nominal)
        * current_est)

    energy_cost = (
        gamma
        * power_est)


    # --------------------------------------------------
    # soft state-envelope risk
    # --------------------------------------------------
    x_abs_error = ca.fabs(
        x - xr)

    violation = ca.fmax(
        0.0,
        x_abs_error
        - model.p['tightened_bounds'])

    state_risk_cost = (
        mu_state
        * ca.dot(
            violation,
            violation
        )
    )


    # --------------------------------------------------
    # total stage cost
    # --------------------------------------------------
    lterm = (
        tracking_cost
        + control_cost
        + energy_cost
        + state_risk_cost)

    # takeoff mitigations: undershoot of the reference altitude costs more than overshoot, and a soft
    # ground-clearance barrier that never asks for more height than the reference (so landings still reach the ground)
    alt_cost = 0
    if alt_undershoot > 0:
        alt_cost = alt_cost + float(alt_undershoot) * Q_sym[0, 0] * ca.fmax(0.0, xr[0] - x[0]) ** 2
    if ground_clear is not None:
        h_min, w_gc = ground_clear
        alt_cost = alt_cost + float(w_gc) * ca.fmax(0.0, ca.fmin(xr[0], float(h_min)) - x[0]) ** 2
    lterm = lterm + alt_cost

    # rti trust region: keep the plan near the point where the residual was linearised
    if trust_weight is not None and np.any(np.asarray(trust_weight) > 0) and "rti_ubar" in model.tvp.keys():
        du_lin = u - model.tvp["rti_ubar"]
        lterm = lterm + du_lin.T @ ca.diag(ca.DM(np.broadcast_to(np.asarray(trust_weight, float), (n_u,)))) @ du_lin

    # terminal tracking cost (manuscript Eq. cost): Q_f = terminal_scale * Q
    if P_terminal is not None:
        mterm = x_error.T @ ca.DM(np.asarray(P_terminal, float)) @ x_error
    else:
        mterm = float(terminal_scale) * (x_error.T @ Q_sym @ x_error)
    mterm = mterm + float(terminal_scale) * alt_cost

    mpc.set_objective(
        lterm = lterm,
        mterm = mterm)

    # small input-rate penalty
    rt = 1e-4 if rterm is None else np.asarray(rterm, dtype=float).reshape(-1)
    mpc.set_rterm(u = rt)


    # --------------------------------------------------
    # hard actuator limits
    # --------------------------------------------------
    u_min = np.asarray(u_min, dtype=float).reshape(-1, 1)
    u_max = np.asarray(u_max, dtype=float).reshape(-1, 1)

    if len(u_min) != n_u or len(u_max) != n_u:
        raise ValueError(
            "u_min/u_max dimension does not match "
            "number of control inputs.")
    
    mpc.bounds['lower', '_u', 'u'] = u_min
    mpc.bounds['upper', '_u', 'u'] = u_max
    if "u_ub" in model.tvp.keys():
        mpc.set_nl_cons("u_sched", model.u["u"] - model.tvp["u_ub"], ub=0.0)

    return mpc


def _make_tvp_fun(
    mpc,
    ref_traj,
    df_test,
    dT,
    N_h,
    wind_traj=None,
    wind_speed_traj=None,
    wind_x_traj=None,
    wind_y_traj=None,
    wind_strength_traj=None,
    battery_voltage_traj=None,
    battery_current_traj=None,
    phase_traj=None,
    use_wind=False,
    residual_predictor=None,
    phys_wind_x_traj=None,
    phys_wind_y_traj=None,
    u_ub_traj=None,
    u_max=None,
    wind_hold=False,
):
    """
    Construct the do-mpc time-varying-parameter function.
    wind_hold: the residual-model wind features hold the current value over the horizon (no wind preview).

    TVP architecture
    ----------------
    Universal MPC TVPs:
        xr
        flight_phase
        wind                  (when use_wind=True)

    Residual-model TVPs:
        windSpeed
        wind_x
        wind_y
        windStrength_idx
        bat_volt
        bat_cur
        dT

    The residual-model TVPs are populated only when they are
    actually present in the MPC model.

    flight_phase is intentionally populated for every MPC model,
    even when adaptive phase-dependent MPC weighting is disabled.
    This keeps the controller interface consistent for future use.

    Future auxiliary measurements are NOT previewed. Battery
    voltage/current and other measured quantities are held at
    their current value over the prediction horizon.
    Reference and prescribed wind trajectories may use future
    values.
    """

    ref_traj = np.asarray(ref_traj, dtype=float)

    if ref_traj.ndim != 2:
        raise ValueError(
            f"ref_traj must be 2-D; got shape {ref_traj.shape}."
        )

    n_x = ref_traj.shape[1]

    if dT <= 0:
        raise ValueError(
            f"dT must be positive; got {dT}."
        )

    # ------------------------------------------------------------
    # Determine which TVPs actually exist in this MPC model.
    # ------------------------------------------------------------
    tvp_template = mpc.get_tvp_template()

    def has_tvp(name):
        """
        Check whether a named TVP exists in the do-mpc structure.
        """
        try:
            tvp_template[
                "_tvp",
                0,
                name,
            ]
            return True
        except Exception:  # noqa: BLE001
            return False

    has_xr = has_tvp("xr")
    has_uub = has_tvp("u_ub")
    has_phase = has_tvp("flight_phase")
    has_wind = has_tvp("wind")

    has_wind_speed = has_tvp("windSpeed")
    has_wind_x = has_tvp("wind_x")
    has_wind_y = has_tvp("wind_y")
    has_wind_strength = has_tvp("windStrength_idx")

    has_bat_volt = has_tvp("bat_volt")
    has_bat_cur = has_tvp("bat_cur")

    has_dt = has_tvp("dT")
    has_wpx = has_tvp("wind_phys_x")
    has_wpy = has_tvp("wind_phys_y")

    # These are retained for compatibility with older model
    # definitions, but are only populated if they actually exist.
    has_gyr_x = has_tvp("gyr_x")
    has_gyr_y = has_tvp("gyr_y")
    has_gyr_z = has_tvp("gyr_z")

    has_imu_x = has_tvp("imu_x_filt")
    has_imu_y = has_tvp("imu_y_filt")
    has_imu_z = has_tvp("imu_z_filt")

    print(
        "[controller] TVP interface:"
        f" xr={has_xr},"
        f" flight_phase={has_phase},"
        f" wind={has_wind},"
        f" residual_features={any([has_wind_speed, has_wind_x, has_wind_y, has_wind_strength, has_bat_volt, has_bat_cur, has_dt])}"
    )

    # ------------------------------------------------------------
    # Utility for extracting a scalar from an optional trajectory.
    # ------------------------------------------------------------
    def value_at(arr, index, default=0.0):

        if arr is None:
            return float(default)

        arr = np.asarray(arr)

        if arr.size == 0:
            return float(default)

        if arr.ndim == 0:
            return float(arr)

        index = min(
            max(int(index), 0),
            len(arr) - 1,
        )

        return float(
            np.asarray(arr[index]).reshape(-1)[0]
        )

    # ------------------------------------------------------------
    # Current measured auxiliary values.
    #
    # These are intentionally held constant over the prediction
    # horizon. Future battery/IMU measurements are not available
    # online and therefore must not be leaked into MPC.
    # ------------------------------------------------------------
    def current_value(column, step, default=0.0):

        if column not in df_test.columns:
            return float(default)

        arr = df_test[column].to_numpy()

        if len(arr) == 0:
            return float(default)

        idx = min(
            max(int(step), 0),
            len(arr) - 1,
        )

        value = arr[idx]

        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)

        if not np.isfinite(value):
            return float(default)

        return value

    # ------------------------------------------------------------
    # TVP function
    # ------------------------------------------------------------
    def tvp_fun(t_now):

        tvp_arr = mpc.get_tvp_template()

        t_now = float(
            np.asarray(t_now).item()
        )

        step = round(t_now / dT)

        step = max(
            0,
            min(
                step,
                len(ref_traj) - 1,
            ),
        )

        # Current measured values.
        current_bat_volt = current_value(
            "bat_volt",
            step,
            default=0.0,
        )

        current_bat_cur = current_value(
            "bat_cur",
            step,
            default=0.0,
        )

        current_phase = (
            value_at(
                phase_traj,
                step,
                default=2.0,
            )
            if phase_traj is not None
            else 2.0
        )

        current_gyr_x = current_value(
            "gyr_x",
            step,
            default=0.0,
        )

        current_gyr_y = current_value(
            "gyr_y",
            step,
            default=0.0,
        )

        current_gyr_z = current_value(
            "gyr_z",
            step,
            default=0.0,
        )

        current_imu_x = current_value(
            "imu_x_filt",
            step,
            default=0.0,
        )

        current_imu_y = current_value(
            "imu_y_filt",
            step,
            default=0.0,
        )

        current_imu_z = current_value(
            "imu_z_filt",
            step,
            default=0.0,
        )

        # --------------------------------------------------------
        # prediction horizon
        # --------------------------------------------------------
        for h in range(N_h + 1):

            idx = min(
                step + h,
                len(ref_traj) - 1,
            )
            widx = step if wind_hold else idx

            # ----------------------------------------------------
            # Reference
            # ----------------------------------------------------
            if has_xr:

                tvp_arr[
                    "_tvp",
                    h,
                    "xr",
                ] = ref_traj[idx].reshape(-1, 1)

            # stage-wise input upper bound (defaults to the static bound)
            if has_uub:
                ub = u_ub_traj[min(idx, len(u_ub_traj) - 1)] if u_ub_traj is not None else u_max
                tvp_arr["_tvp", h, "u_ub"] = np.asarray(ub, float).reshape(-1, 1)

            # ----------------------------------------------------
            # Flight phase
            #
            # Phase is universal across all MPC models.
            #
            # We currently provide the known phase trajectory but
            # the fixed-weight MPC does not use it in its cost.
            # ----------------------------------------------------
            if has_phase:

                tvp_arr[
                    "_tvp",
                    h,
                    "flight_phase",
                ] = np.array(
                    [[float(current_phase)]]
                )

            # ----------------------------------------------------
            # Explicit wind disturbance
            #
            # Wind preview is allowed because this benchmark
            # supplies a prescribed wind trajectory.
            # ----------------------------------------------------
            if has_wind:

                if use_wind and wind_traj is not None:

                    wv = np.asarray(
                        wind_traj[
                            min(
                                idx,
                                len(wind_traj) - 1,
                            )
                        ],
                        dtype=float,
                    ).reshape(-1, 1)

                else:

                    wv = np.zeros(
                        (n_x, 1),
                        dtype=float,
                    )

                tvp_arr[
                    "_tvp",
                    h,
                    "wind",
                ] = wv

            # ----------------------------------------------------
            # Residual-model wind features
            #
            # These may use the prescribed future wind trajectory.
            # ----------------------------------------------------
            if has_wind_speed:

                tvp_arr[
                    "_tvp",
                    h,
                    "windSpeed",
                ] = np.array(
                    [[
                        value_at(
                            wind_speed_traj,
                            widx,
                            default=0.0,
                        )
                    ]]
                )

            if has_wind_x:

                tvp_arr[
                    "_tvp",
                    h,
                    "wind_x",
                ] = np.array(
                    [[
                        value_at(
                            wind_x_traj,
                            widx,
                            default=0.0,
                        )
                    ]]
                )

            if has_wind_y:

                tvp_arr[
                    "_tvp",
                    h,
                    "wind_y",
                ] = np.array(
                    [[
                        value_at(
                            wind_y_traj,
                            widx,
                            default=0.0,
                        )
                    ]]
                )

            if has_wind_strength:

                tvp_arr[
                    "_tvp",
                    h,
                    "windStrength_idx",
                ] = np.array(
                    [[
                        value_at(
                            wind_strength_traj,
                            widx,
                            default=0.0,
                        )
                    ]]
                )

            # ----------------------------------------------------
            # measured battery features
            #
            # hold current value across the horizon
            # ----------------------------------------------------
            if has_bat_volt:

                tvp_arr[
                    "_tvp",
                    h,
                    "bat_volt",
                ] = np.array(
                    [[current_bat_volt]]
                )

            if has_bat_cur:

                tvp_arr[
                    "_tvp",
                    h,
                    "bat_cur",
                ] = np.array(
                    [[current_bat_cur]]
                )

            # ----------------------------------------------------
            # Flight phase / IMU compatibility TVPs
            #
            # Also held at their current measured value.
            # ----------------------------------------------------
            if has_gyr_x:

                tvp_arr[
                    "_tvp",
                    h,
                    "gyr_x",
                ] = np.array(
                    [[current_gyr_x]]
                )

            if has_gyr_y:

                tvp_arr[
                    "_tvp",
                    h,
                    "gyr_y",
                ] = np.array(
                    [[current_gyr_y]]
                )

            if has_gyr_z:

                tvp_arr[
                    "_tvp",
                    h,
                    "gyr_z",
                ] = np.array(
                    [[current_gyr_z]]
                )

            if has_imu_x:

                tvp_arr[
                    "_tvp",
                    h,
                    "imu_x_filt",
                ] = np.array(
                    [[current_imu_x]]
                )

            if has_imu_y:

                tvp_arr[
                    "_tvp",
                    h,
                    "imu_y_filt",
                ] = np.array(
                    [[current_imu_y]]
                )

            if has_imu_z:

                tvp_arr[
                    "_tvp",
                    h,
                    "imu_z_filt",
                ] = np.array(
                    [[current_imu_z]]
                )

            # ----------------------------------------------------
            # Sampling time
            # ----------------------------------------------------
            if has_dt:

                tvp_arr[
                    "_tvp",
                    h,
                    "dT",
                ] = np.array(
                    [[float(dT)]]
                )

            if has_wpx:
                tvp_arr["_tvp", h, "wind_phys_x"] = np.array([[value_at(phys_wind_x_traj, idx, 0.0)]])
            if has_wpy:
                tvp_arr["_tvp", h, "wind_phys_y"] = np.array([[value_at(phys_wind_y_traj, idx, 0.0)]])

        return tvp_arr

    return tvp_fun