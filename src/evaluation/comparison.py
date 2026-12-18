"""
src/evaluation/comparison.py

builds and runs the MPC controller for a given linear model and MLP residual,
then compares the results to the actual flight log

called by: run_pipeline.py

"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.baselines.classical import (
    run_pid_baseline,
    run_scheduled_lqr,
    tune_pid_gains,
)
from src.control.controller import _build_mpc, _make_tvp_fun
from src.control.model import _make_do_mpc_model
from src.control.export import AUX_COLUMNS
from src.control.observer import DisturbanceObserver
from src.control.rti import CompositeHook, ResidualRTI
from src.models.bundle_loader import _load_bundle, mlp_to_casadi
from src.models.feature_mapper import FeatureMapper
from src.models.nominal import NominalModel
from src.simulation.battery import BatteryModel
from src.simulation.cl_simulation import _run_loop
from src.simulation.plant import make_casadi_symbolic_plant
from src.visualization.common import _save
from src.visualization.energy_plots import _plot_energy_full
from src.visualization.mpc_comparison_plots import (
    _plot_3d_position_tracking,
    _plot_tracking,
)
from src.visualization.plots import _plot_rmse_bars
from src.visualization.risk_plots import (
    _plot_motors,
    plot_wind_risk,
)


def _get_state_error_bounds(cfg, state_vars):
    """
    load soft state tracking-error tolerances from cfg.mpc.

    these are NOT physical state limits. They define the point
    at which the soft state-risk penalty begins increasing.
    """

    bounds = getattr(
        cfg.mpc,
        "state_error_bounds",
        None)

    if bounds is None:
        return np.zeros(len(state_vars), dtype=float)

    bounds = np.asarray(
        bounds,
        dtype=float
    ).flatten()

    if len(bounds) != len(state_vars):
        raise ValueError(
            f"state_error_bounds has {len(bounds)} entries, "
            f"but state_vars has {len(state_vars)} states.")

    if np.any(bounds < 0):
        raise ValueError("state_error_bounds cannot contain negative values.")

    return bounds


def generate_3d_position_plot(
    results,
    ref_traj,
    state_vars,
    dT,
    Tsim,
    save_dir,
):
    """
    reconstruct and plot the closed-loop 3D spatial trajectory natively 
    from position states for AIAA journal publication layout.
    """
    # verify the 11-state positional expansion blocks exist
    required_states = ["north_pos", "east_pos", "bar_alt"]
    missing = [s for s in required_states if s not in state_vars]
    if missing:
        print("[plots] 3D trajectory skipped; missing states in vector:", missing)
        return

    # extract clean target state indices from 11-dimensional system map
    ix = state_vars.index("north_pos")   # Index 9
    iy = state_vars.index("east_pos")    # Index 10
    iz = state_vars.index("bar_alt")     # Index 0

    ref   = np.asarray(ref_traj, dtype=float)
    n_ref = min(len(ref), Tsim)
    ref   = ref[:n_ref]

    # pull true physical meters directly without open-loop velocity integration drift
    ref_x = ref[:, ix]
    ref_y = ref[:, iy]
    ref_z = ref[:, iz]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # generate the black dashed reference path line
    ax.plot(ref_x, ref_y, ref_z, "k--", linewidth = 1.5, alpha = 0.85, label = "Reference Path")

    # plot each comparative controller trajectory loop
    for name, result in results.items():
        if "x_hist" not in result: continue
        x_hist = np.asarray(result["x_hist"], dtype=float)
        n = min(len(x_hist), Tsim)
        if n == 0: continue

        sim_x = x_hist[:n, ix]
        sim_y = x_hist[:n, iy]
        sim_z = x_hist[:n, iz]

        from src.visualization.common import CONTROLLER_COLORS
        ax.plot(
            sim_x, sim_y, sim_z, 
            color=CONTROLLER_COLORS.get(name),
            linewidth = 1.8 if name == 'DATUM' else 1.2,
            alpha     = 0.9, 
            label     = name)

    # place operational flight trajectory markers
    ax.scatter(ref_x[0], ref_y[0], ref_z[0], color="green", s=60, marker="o", label="Home Launch Point")
    ax.scatter(ref_x[-1], ref_y[-1], ref_z[-1], color="red", s=60, marker="X", label="Mission Target Terminus")

    ax.set_xlabel("Local Tangent Plane North [meters]", fontsize=9)
    ax.set_ylabel("Local Tangent Plane East [meters]", fontsize=9)
    ax.set_zlabel("Geodetic Altitude Altitude [m]", fontsize=9)
    ax.set_title("Closed-Loop 3D Macro Trajectory Spatial Performance", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)
    
    plt.tight_layout()
    
    save_dir = Path(save_dir)
    png_path = save_dir / "model_png" / "vtol_3d_trajectory.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"[plots] Position-Augmented 3D trajectory figure saved -> {png_path}")



def generate_3d_velocity_plot(
    results,
    ref_traj,
    state_vars,
    dT,
    Tsim,
    save_dir,
):
    """
    reconstruct and plot the closed-loop 3D trajectory from velocity
    and altitude states.

    x_speed : North velocity [m/s]
    y_speed : East velocity [m/s]
    bar_alt : altitude [m]

    the horizontal trajectory is reconstructed by trapezoidal
    integration of x_speed and y_speed. Altitude is taken directly
    from bar_alt to avoid vertical integration drift.
    """

    required_states = ["x_speed", "y_speed", "bar_alt"]

    missing = [
        s for s in required_states
        if s not in state_vars
    ]

    if missing:
        print(
            "[plots] 3D trajectory skipped; missing states:",
            missing
        )
        return

    # --------------------------------------------------
    # state indices
    # --------------------------------------------------

    ix = state_vars.index("x_speed")
    iy = state_vars.index("y_speed")
    iz = state_vars.index("bar_alt")

    # --------------------------------------------------
    # helper: velocity -> horizontal position
    # --------------------------------------------------

    def reconstruct_xy(vx, vy, dt):
        vx = np.asarray(vx, dtype=float)
        vy = np.asarray(vy, dtype=float)

        n = min(len(vx), len(vy))

        vx = vx[:n]
        vy = vy[:n]

        x = np.zeros(n)
        y = np.zeros(n)

        if n > 1:
            x[1:] = np.cumsum(
                0.5 * (vx[:-1] + vx[1:]) * dt
            )

            y[1:] = np.cumsum(
                0.5 * (vy[:-1] + vy[1:]) * dt
            )

        return x, y

    # --------------------------------------------------
    # reference trajectory
    # --------------------------------------------------

    ref = np.asarray(ref_traj, dtype=float)
    n_ref = min(
        len(ref),
        Tsim)

    ref = ref[:n_ref]
    ref_x, ref_y = reconstruct_xy(
        ref[:, ix],
        ref[:, iy],
        dT)

    ref_z = ref[:, iz]

    # --------------------------------------------------
    # figure
    # --------------------------------------------------

    fig = plt.figure(figsize=(10, 7))

    ax = fig.add_subplot(111, projection="3d")

    # reference
    ax.plot(
        ref_x,
        ref_y,
        ref_z,
        linestyle="--",
        linewidth=2.0,
        label="Reference")

    # --------------------------------------------------
    # simulated controllers
    # --------------------------------------------------

    for name, result in results.items():

        if "x_hist" not in result:
            continue

        x_hist = np.asarray(
            result["x_hist"],
            dtype=float)

        n = min(
            len(x_hist),
            Tsim)

        if n == 0:
            continue

        vx = x_hist[:n, ix]
        vy = x_hist[:n, iy]
        alt = x_hist[:n, iz]

        x_pos, y_pos = reconstruct_xy(
            vx,
            vy,
            dT)

        ax.plot(
            x_pos,
            y_pos,
            alt,
            linewidth=1.8,
            alpha=0.9,
            label=name)

    # --------------------------------------------------
    # start / end markers
    # --------------------------------------------------

    ax.scatter(
        ref_x[0],
        ref_y[0],
        ref_z[0],
        s      = 50,
        marker = "o",
        label  = "Start")

    ax.scatter(
        ref_x[-1],
        ref_y[-1],
        ref_z[-1],
        s      = 50,
        marker = "X",
        label  = "Reference End")

    # --------------------------------------------------
    # formatting
    # --------------------------------------------------

    ax.set_xlabel("North Position [m]")
    ax.set_ylabel("East Position [m]")
    ax.set_zlabel("Altitude [m]")
    ax.set_title("Closed-Loop 3D Trajectory Comparison")
    ax.legend(loc = "best")
    ax.grid(True)
    plt.tight_layout()

    save_dir = Path(save_dir)
    save_dir.mkdir(
        parents  = True,
        exist_ok = True)

    png_path = (
        save_dir /
        "vtol_3d_trajectory.png")

    fig.savefig(
        png_path,
        bbox_inches="tight",
        dpi = 600)

    plt.close(fig)
    print(f"[plots] 3D trajectory saved -> {png_path}")



def _print_benchmark_summary(
    results,
    ref_traj,
    state_vars,
    dT,
):

    print(
        f"{'Controller':<20}"
        f"{'NRMSE':>12}"
        f"{'Energy Consumed [Wh]':>15}"
        f"{'Final SoC [%]':>16}"
        f"{'Endurance [min]':>18}"
        f"{'Mean Solve [ms]':>18}"
        f"{'Actuator dU':>14}"
        f"{'P95 [ms]':>12}")

    print("-" * 111)

    for name, res in results.items():

        xh = np.asarray(
            res.get('x_hist', []),
            dtype=float)

        n = min(
            len(xh),
            len(ref_traj))

        if n > 0:

            error = (
                xh[:n]
                - ref_traj[:n])

            nrmse_values = []

            for j in range(error.shape[1]):

                e = error[:, j]
                finite_error = np.isfinite(e)

                if not np.any(finite_error):
                    continue

                rmse_j = float(
                    np.sqrt(
                        np.mean(
                            e[finite_error] ** 2
                        )
                    )
                )

                reference_state = ref_traj[:n, j]
                finite_ref = np.isfinite(reference_state)

                ref_std = float(
                    np.std(
                        reference_state[finite_ref]
                    )
                )

                if ref_std > 1e-12:
                    nrmse_values.append(
                        rmse_j / ref_std)

            if nrmse_values:
                overall_nrmse = float(
                    np.sqrt(
                        np.mean(
                            np.asarray(nrmse_values) ** 2
                        )
                    )
                )
            else:
                overall_nrmse = np.nan

        else:
            overall_nrmse = np.nan

        energy = (
            float(res['energy_hist_wh'][-1])
            if 'energy_hist_wh' in res
            and len(res['energy_hist_wh']) > 0
            else np.nan)

        soc = (
            float(res['soc_hist'][-1]) * 100.0
            if 'soc_hist' in res
            and len(res['soc_hist']) > 0
            else np.nan)

        endurance = (
            float(res['endurance_hist'][-1]) / 60.0
            if 'endurance_hist' in res
            and len(res['endurance_hist']) > 0
            else np.nan)

        solve = np.asarray(
            res.get('solve_time_hist', []),
            dtype=float)

        solve = solve[np.isfinite(solve)]

        mean_solve = float(np.mean(solve)) if len(solve) else np.nan

        # actuator roughness
        uh = np.asarray(res.get('u_hist', []), dtype=float)
        if len(uh) > 1:
            # sum the absolute differences in motor PWM commands from step to step
            actuator_du = float(np.sum(np.abs(np.diff(uh, axis=0))))
        else:
            actuator_du = np.nan

        p95_solve = (
            float(np.percentile(solve, 95))
            if len(solve)
            else np.nan)

        print(
            f"{name:<20}"
            f"{overall_nrmse:>12.4f}"
            f"{energy:>15.3f}"
            f"{soc:>16.2f}"
            f"{endurance:>18.2f}"
            f"{mean_solve:>18.3f}"
            f"{actuator_du:>14.3f}"
            f"{p95_solve:>12.3f}")



def _plot_computational_performance(results, dT, save_dir):

    controller_names = []
    means = []
    p95s = []
    maxima = []

    for name, res in results.items():

        if 'solve_time_hist' not in res:
            continue

        t = np.asarray(
            res['solve_time_hist'],
            dtype=float)

        t = t[np.isfinite(t)]

        if len(t) == 0:
            continue

        controller_names.append(name)
        means.append(np.mean(t))
        p95s.append(np.percentile(t, 95))
        maxima.append(np.max(t))

    if not controller_names:
        print("[plots] No solve-time data available.")
        return

    x = np.arange(len(controller_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width,
        means,
        width,
        label='Mean')

    ax.bar(
        x,
        p95s,
        width,
        label='95th percentile')

    ax.bar(
        x + width,
        maxima,
        width,
        label='Maximum')

    deadline_ms = dT * 1000.0

    ax.axhline(
        deadline_ms,
        linestyle='--',
        linewidth=1.2,
        label=f'Control period ({deadline_ms:.0f} ms)')

    ax.set_xticks(x)
    ax.set_xticklabels(controller_names, rotation=20, ha='right')
    ax.set_ylabel('MPC solve time [ms]')
    ax.set_title('Closed-Loop Computational Performance')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()

    fig.tight_layout()

    _save(
        fig,
        save_dir,
        'MPC_computational_performance')


def run_mpc_comparison(cfg, df_test,
                       state_vars: list, input_vars: list,
                       feature_spec: dict, scaler_X, scaler_y,
                       sigma_bounds     = None,
                       residual_model   = None,
                       dense_residual_model = None,
                       residual_targets = None,
                       sigma_datum      = None,
                       sigma_dense      = None,
                       power_evaluator  = None,
                       sigma_gp         = None,
                       gp_residual_model = None,
                       ):

    save_dir = Path(cfg.paths.plots)

    bundle = _load_bundle(cfg.paths.mpc_bundle)

    print("\n========== DATUM BUNDLE CHECK ==========")

    for key in [
        "A",
        "B",
        "x0",
        "ref_traj",
        "u_min",
        "u_max",
        "W_diag",
        "phi_mean",
        "phi_std",
        "feature_scaler_mean",
        "feature_scaler_std",
        "residual_y_mean",
        "residual_y_std",
    ]:
        value = bundle[key]

        if isinstance(value, np.ndarray):
            print(
                f"{key:25s} "
                f"shape={value.shape} "
                f"dtype={value.dtype} "
                f"min={np.min(value):+.4e} "
                f"max={np.max(value):+.4e} "
                f"finite={np.all(np.isfinite(value))}"
            )
        else:
            print(f"{key:25s} type={type(value)}")

    print("========================================\n")

    print("feature scaler:")
    print(" mean:", scaler_X.mean_.shape)
    print(" std :", scaler_X.scale_.shape)

    print("residual scaler:")
    print(" mean:", scaler_y.mean_.shape)
    print(" std :", scaler_y.scale_.shape)

    print("MLP input:",
        residual_model.estimators_[0].n_features_in_
        if hasattr(residual_model, "estimators_")
        else residual_model.n_features_in_)

    A = bundle["A"]
    B = bundle["B"]

    b = bundle.get(
        "b",
        np.zeros(A.shape[0]))

    x0       = bundle["x0"]
    ref_traj = bundle["ref_traj"]
    u_min    = bundle["u_min"]
    u_max    = bundle["u_max"]
    dT       = bundle["dT"]
    W_diag   = bundle["W_diag"]
    nominal     = NominalModel.from_dict(bundle["nominal"])
    input_types = bundle.get("input_types")

    # --------------------------------------------------
    # full-state one-step nominal diagnostic
    # --------------------------------------------------

    X_id = df_test[state_vars].to_numpy(
        dtype=float,)

    U_id = df_test[input_vars].to_numpy(
        dtype=float,)

    next_cols_id = [
        f"{s}_next"
        for s in state_vars
    ]

    if all(
        c in df_test.columns
        for c in next_cols_id
    ):
        X_next_actual_id = df_test[
            next_cols_id
        ].to_numpy(dtype=float)

    else:
        X_next_actual_id = (
            df_test[state_vars]
            .shift(-1)
            .ffill()
            .to_numpy(dtype=float))

    X_next_pred_id = nominal.step_numpy(X_id, U_id)

    print("\n"+ "=" * 80)

    print(
        "FULL 11-STATE LINEAR MODEL "
        "ONE-STEP DIAGNOSTIC")

    print("=" * 80)

    for j, name in enumerate(state_vars):

        err = (
            X_next_pred_id[:, j]
            - X_next_actual_id[:, j]
        )

        finite = np.isfinite(err)

        rmse = (
            float(
                np.sqrt(
                    np.mean(
                        err[finite] ** 2
                    )
                )
            )
            if np.any(finite)
            else np.nan
        )

        print(
            f"{name:<20} "
            f"RMSE = {rmse:>12.6f}"
        )

    print(
        "=" * 80
    )

    
    spec         = feature_spec if feature_spec is not None else {}
    mapper       = FeatureMapper(spec)
    n_x          = A.shape[0]
    x0           = np.asarray(x0, dtype=float)

    # state-error tolerance used by the soft safety penalty
    state_error_bounds = _get_state_error_bounds(cfg, state_vars)
    print("[DATUM] Soft state-error bounds:", state_error_bounds)

    configured_bounds = getattr(cfg.mpc, "state_error_bounds", None)

    if configured_bounds is not None:
        if len(configured_bounds) != n_x:
            raise ValueError(
                f"state_error_bounds has length {len(configured_bounds)}, "
                f"but the model has {n_x} states."
            )

        state_error_bounds = np.asarray(
            configured_bounds,
            dtype=float
        )

    c_bounds = state_error_bounds.reshape(-1, 1)
    results = {}


    print("\n[MODEL CHECK]")
    print("A:\n", A)
    print("\nB:\n", B)
    print("\nb:\n", b)
    print("\nDiscrete eigenvalues:\n", np.linalg.eigvals(np.eye(n_x) + A))
    print("\nSpectral radius:", np.max(np.abs(np.linalg.eigvals(np.eye(n_x) + A))))
    print(f"[DATUM] x0: {x0.round(3)}")

    # set up simulation parameters
    Tsim         = min(len(ref_traj), getattr(cfg.mpc, 'n_sim_steps', 500))
    n_u          = B.shape[1]
    N_h          = getattr(cfg.mpc,       'horizon',     25)

    # pulls from mpc.yaml
    Q_diag       = list(getattr(cfg.mpc,  'Q_weights',  [1.0]  * n_x))
    # normalise the effort penalty per input span (PWM in microseconds and attitude commands in degrees
    # live on very different scales): R_i = R_weight * (1000/span_i)^2
    u_span       = np.asarray(bundle['u_max'], float) - np.asarray(bundle['u_min'], float)
    R_diag       = list(getattr(cfg.mpc, 'R_weight', 0.1) * (1000.0 / u_span) ** 2)
    rterm_vec    = float(getattr(cfg.mpc, 'rate_weight', 0.1)) * (1000.0 / u_span) ** 2
    trust_vec    = float(getattr(cfg.mpc, 'rti_trust', 0.0)) * (1000.0 / u_span) ** 2

    alpha        = float(getattr(cfg.mpc, 'sigma_alpha', 2.0))
    beta_val     = float(getattr(cfg.mpc, 'beta',        1.0))
    gamma_val    = float(getattr(cfg.mpc, 'gamma',       0.01))
    mu_state     = float(getattr(cfg.mpc, 'mu_state',    0.1))

    print(f"ACTIVE MPC HORIZON: {N_h}")

    # actual battery: 27 Ah LiPo
    battery_ah = float(getattr(cfg.mpc, 'battery_ah', 27.0))
    v_nominal    = float(getattr(cfg.mpc, 'v_nominal', 44.4))
    battery      = BatteryModel(capacity_ah = battery_ah, v_nominal = v_nominal)

    if 'bat_eng-t' in df_test.columns:

        energy_used_wh = float(df_test['bat_eng-t'].iloc[0])

        battery_energy_wh = (battery.capacity_ah * battery.v_nominal)

        soc0 = np.clip(
            1.0 - energy_used_wh / battery_energy_wh,
            0.0,
            1.0)

        print(
            f"[DATUM] Initial SoC from battery energy: "
            f"{soc0 * 100:.1f}%")

    else:
        soc0 = 1.0

    battery.reset(soc0 = soc0)

    # power from telemetry 
    # priority 1: direct power column
    if 'power_w' in df_test.columns:
        power_traj = df_test['power_w'].values

    # priority 2: compute from volt * current
    elif 'bat_volt' in df_test.columns and 'bat_cur' in df_test.columns:
        power_traj = (df_test['bat_volt'].values *
                    df_test['bat_cur'].values)
        print(f"[DATUM] Power from telemetry: {power_traj.mean():.1f}W avg")

    # # priority 3: ESC-level

    else:
        print("[DATUM] No battery telemetry found. Using PWM proxy")
        power_traj = None

        
    # --------------------------------------------------
    # auxiliary feature trajectories
    # --------------------------------------------------
    def _get_traj(df, column, default=0.0):
        if column in df.columns:
            return df[column].to_numpy(dtype=float)
        return np.full(len(df), default, dtype=float)
    
    #     else:
    #         arr = np.full(
    #             len(df),
    #             default,
    #             dtype=float
    #         )
    #     return arr if Tsim is None else arr[:Tsim]

    phase_traj = _get_traj(
        df_test,
        "flight_phase",)


    # synthetic wind (used only by wind_scenario: synthetic): steady head/crosswind + one gust
    w_head = float(getattr(cfg.mpc, "wind_steady", 9.0))
    w_cross = float(getattr(cfg.mpc, "wind_cross", 3.0))
    w_gust = float(getattr(cfg.mpc, "wind_gust", 2.5))
    traj_len = len(df_test)
    wind_x_traj = np.full(traj_len, w_head)
    wind_y_traj = np.full(traj_len, w_cross)
    wind_x_traj[int(0.3 * traj_len):int(0.5 * traj_len)] += w_gust
    wind_speed_traj = np.hypot(wind_x_traj, wind_y_traj)
    wind_strength_traj = wind_x_traj.copy()
    print(f"[wind] synthetic profile: head {w_head:.1f}, cross {w_cross:.1f}, gust +{w_gust:.1f} m/s"
          f" (active only when wind_scenario = synthetic)")

    
    # --------------------------------------------------
    # battery
    # --------------------------------------------------
    battery_voltage_traj = _get_traj(df_test, "bat_volt")
    battery_current_traj = _get_traj(df_test, "bat_cur")


    # --------------------------------------------------
    # DATUM selective residual model
    # --------------------------------------------------
    controller_residual_fn = mlp_to_casadi(
        residual_model,
        name="controller_residual")


    # --------------------------------------------------
    # dense 11-output residual model
    # --------------------------------------------------

    if dense_residual_model is None:
        raise ValueError(
            "Dense residual model was not provided to "
            "run_mpc_comparison().")

    dense_controller_residual_fn = mlp_to_casadi(
        dense_residual_model,
        name = "dense_controller_residual")

    gp_residual_fn = gp_residual_model.to_casadi() if gp_residual_model is not None else None

    print("[comparison] Residual model dimensions:")

    print(
        "  DATUM  : "
        f"{residual_model.n_outputs_ if hasattr(residual_model, 'n_outputs_') else len(residual_model.estimators_)} outputs")

    print(
        "  Dense  : "
        f"{dense_residual_model.n_outputs_ if hasattr(dense_residual_model, 'n_outputs_') else len(dense_residual_model.estimators_)} outputs")

    if hasattr(dense_residual_model, "n_outputs_"):
        dense_dim = int(dense_residual_model.n_outputs_)
    elif hasattr(dense_residual_model, "estimators_"):
        dense_dim = len(dense_residual_model.estimators_)
    else:
        raise ValueError("Unable to determine dense residual model output dimension.")

    if dense_dim != len(state_vars):
        raise ValueError(
            "Dense residual model must produce one residual "
            f"per state: got {dense_dim}, expected {len(state_vars)}.")


    # --------------------------------------------------
    # model dimensions
    # --------------------------------------------------
    def _model_output_dim(model):

        if hasattr(
            model,
            "n_outputs_",
        ):
            return int(model.n_outputs_)

        if hasattr(
            model,
            "estimators_",
        ):
            return len(model.estimators_)

        if hasattr(
            model,
            "coefs_",
        ):
            return int(model.coefs_[-1].shape[1])

        raise ValueError("Unable to determine model output dimension.")


    dense_output_dim = _model_output_dim(dense_residual_model)

    datum_output_dim = _model_output_dim(residual_model)

    selected_residual_indices = np.asarray(
        bundle.get(
            "selected_residual_indices",
            np.arange(
                len(state_vars),
                dtype=int,
            ),
        ),
        dtype=int,
    ).flatten()

    selected_residual_states = bundle.get(
        "selected_residual_states",
        [
            state_vars[i]
            for i in selected_residual_indices
        ],
    )

    if dense_output_dim != len(state_vars):
        raise ValueError(
            "Dense residual baseline must predict "
            f"all {len(state_vars)} states; "
            f"got {dense_output_dim}.")

    if datum_output_dim != len(
        selected_residual_indices
    ):
        raise ValueError(
            "DATUM residual output dimension "
            "does not match selected states: "
            f"{datum_output_dim} vs "
            f"{len(selected_residual_indices)}.")

    print("\n========== RESIDUAL MODEL CHECK ==========")

    print(
        f"Dense MLP outputs    : "
        f"{dense_output_dim}")

    print(
        f"DATUM MLP outputs    : "
        f"{datum_output_dim}")

    print(
        f"Selected DATUM states: "
        f"{selected_residual_states}")

    print(
        f"Selected indices     : "
        f"{selected_residual_indices.tolist()}")

    print(
        f"Feature dimension    : "
        f"{scaler_X.mean_.shape[0]}")

    print(
        f"Full state dimension : "
        f"{len(state_vars)}")


    # --------------------------------------------------
    # sklearn / CasADi consistency checks
    # --------------------------------------------------

    test_features = np.random.randn(
        1,
        scaler_X.mean_.shape[0],)


    print("\n========== MLP CASADI CHECK ==========")

    # DATUM selective model
    datum_sklearn = np.asarray(residual_model.predict(test_features))

    datum_casadi = np.asarray(
        controller_residual_fn(
            test_features.flatten()
        )
    ).reshape(1, -1)

    datum_diff = np.max(
        np.abs(
            datum_sklearn - datum_casadi
        )
    )

    print(
        "[DATUM] sklearn shape:",
        datum_sklearn.shape)

    print(
        "[DATUM] CasADi shape :",
        datum_casadi.shape)

    print(
        "[DATUM] max abs difference:",
        f"{datum_diff:.3e}")

    if datum_diff > 1e-10:
        raise RuntimeError(
            "DATUM sklearn/CasADi residual mismatch: "
            f"{datum_diff:.3e}")


    # dense 11-output model
    dense_sklearn = np.asarray(dense_residual_model.predict(test_features))

    dense_casadi = np.asarray(
        dense_controller_residual_fn(
            test_features.flatten()
        )
    ).reshape(1, -1)

    dense_diff = np.max(
        np.abs(
            dense_sklearn - dense_casadi
        )
    )

    print(
        "[Dense] sklearn shape:",
        dense_sklearn.shape)

    print(
        "[Dense] CasADi shape :",
        dense_casadi.shape)

    print(
        "[Dense] max abs difference:",
        f"{dense_diff:.3e}")

    if dense_diff > 1e-10:
        raise RuntimeError(
            "Dense sklearn/CasADi residual mismatch: "
            f"{dense_diff:.3e}")

    print("==================================================")


    # ------------------------------------------------------------------
    # independent surrogate plant
    # ------------------------------------------------------------------

    plant_model_path = (
        Path(cfg.paths.models)
        / "plant_residual_model.pkl")
    
    plant_scaler_X_path = (
        Path(cfg.paths.models)
        / "plant_feature_scaler.pkl")

    plant_scaler_y_path = (
        Path(cfg.paths.models)
        / "plant_target_scaler.pkl")

    required_plant_artifacts = [
        plant_model_path,
        plant_scaler_X_path,
        plant_scaler_y_path,
    ]

    missing_plant_artifacts = [
        path for path in required_plant_artifacts
        if not path.exists()
    ]

    if missing_plant_artifacts:
        raise FileNotFoundError(
            "Missing surrogate-plant artifacts:\n"
            + "\n".join(
                f"  {path}"
                for path in missing_plant_artifacts
            )
            + "\nRun Step 7B in DATUM.py first.")

    plant_residual_model = joblib.load(plant_model_path)
    plant_scaler_X = joblib.load(plant_scaler_X_path)
    plant_scaler_y = joblib.load(plant_scaler_y_path)

    plant_residual_fn = mlp_to_casadi(
        plant_residual_model,
        name="plant_residual",)

    print("\n========== SURROGATE PLANT ==========")
    print("[comparison] Loaded surrogate-plant model "
        f"with {plant_residual_model.estimators_[0].n_features_in_} "
        "features.")

    if hasattr(plant_residual_model, "estimators_"):
        plant_n_outputs = len(
            plant_residual_model.estimators_
        )
        plant_n_features = (
            plant_residual_model
            .estimators_[0]
            .n_features_in_
        )
    else:
        plant_n_outputs = (
            plant_residual_model.n_outputs_
            if hasattr(plant_residual_model, "n_outputs_")
            else plant_residual_model.n_outputs
        )
        plant_n_features = (
            plant_residual_model.n_features_in_
        )

    print(
        "Plant input dimension:",
        plant_n_features,
    )

    print(
        "Plant output dimension:",
        plant_n_outputs,
    )

    if plant_n_features != scaler_X.mean_.shape[0]:
        raise RuntimeError(
            "Surrogate plant feature dimension does not "
            "match the controller feature dimension."
        )

    if plant_n_outputs != len(state_vars):
        raise RuntimeError(
            "Surrogate plant output dimension does not "
            "match the number of state variables."
        )


    # ------------------------------------------------------------------
    # verify sklearn -> CasADi consistency for the plant
    # ------------------------------------------------------------------
    plant_test_features = np.random.randn(
        1,
        plant_scaler_X.mean_.shape[0],)

    plant_sklearn = plant_residual_model.predict(
        plant_test_features)

    plant_casadi = np.asarray(
        plant_residual_fn(
            plant_test_features.flatten()
        )
    ).reshape(1, -1)

    plant_diff = np.max(
        np.abs(
            plant_sklearn
            - plant_casadi
        )
    )

    print(
        "Plant max abs difference : "
        f"{plant_diff:.6e}")

    if plant_diff > 1e-7:
        raise RuntimeError(
            "Surrogate plant sklearn/CasADi "
            "residual mismatch.")


    # ------------------------------------------------------------------
    # shared experimental settings (identical for EVERY controller)
    # ------------------------------------------------------------------
    feature_list  = list(feature_spec["feature_list"])
    wind_cd       = float(getattr(cfg.mpc, "wind_drag_coeff", 0.005))
    wind_preview  = bool(getattr(cfg.mpc, "wind_preview", False))
    feat_clip     = getattr(cfg.mpc, "feature_clip", 5.0)
    feat_clip     = None if feat_clip is None else float(feat_clip)
    terminal_scl  = float(getattr(cfg.mpc, "terminal_scale", 5.0))
    max_iter      = int(getattr(cfg.mpc, "max_iter", 60))

    # wind scenario. the networks (controllers and plant) always see the logged wind of the maneuver, which is
    # what the plant was identified under.
    #   logged    : no extra disturbance
    #   synthetic : extra steady + gust wind acting physically through the drag model, unknown to the controllers
    #               (wind_steady = 0 leaves only the gust on top of the logged case)
    scenario = str(getattr(cfg.mpc, "wind_scenario", "logged"))
    n_test = len(df_test)
    def _col(c):
        return df_test[c].to_numpy(float) if c in df_test.columns else np.zeros(n_test)
    nn_wind_x, nn_wind_y = _col("wind_x"), _col("wind_y")
    nn_wind_speed, nn_wind_strength = _col("windSpeed"), _col("windStrength_idx")
    if scenario == "logged":
        phys_wx = np.zeros(n_test); phys_wy = np.zeros(n_test)
        wind_speed_traj = nn_wind_speed
    else:
        phys_wx, phys_wy = wind_x_traj, wind_y_traj
    print(f"[comparison] wind scenario = {scenario}")

    print(f"[comparison] wind preview in MPC models: {wind_preview} | drag coeff cd={wind_cd}")
    print(f"[comparison] residual features: {feature_list}")

    # reference the MPC should track at stage j is the logged state x[k+j];
    # ref_traj[i] stores x[i+1], so shift by one sample for the controllers.
    ref_states = np.vstack([np.asarray(x0, float)[None, :], np.asarray(ref_traj, float)[:-1]])

    u_hover = np.asarray(bundle["u_hover"], dtype=float).flatten()
    if u_hover.size != len(input_vars):
        raise ValueError("u_hover size mismatch")
    print("[comparison] training-derived u_hover:", u_hover)

    # input envelope (same for every controller): static bounds = training-data range of each command;
    # lift motors held at idle on stages whose reference ground speed is above fw_speed (forward flight,
    # as the autopilot does in fixed-wing mode). off -> full servo range.
    u_lo, u_hi = np.asarray(u_min, float), np.asarray(u_max, float)
    if bool(getattr(cfg.mpc, "input_envelope", True)) and getattr(cfg.mpc, "u_env_min", None) is not None:
        u_lo, u_hi = np.asarray(cfg.mpc.u_env_min, float), np.asarray(cfg.mpc.u_env_max, float)
    u_ub_traj = np.tile(u_hi, (len(ref_states), 1))
    v_fw = getattr(cfg.mpc, "fw_speed", 15.0)
    lift_sched = bool(getattr(cfg.mpc, "input_envelope", True)) or bool(getattr(cfg.mpc, "lift_schedule", False))
    if lift_sched and v_fw is not None and "lift_collective" in input_vars:
        gs_ref = np.hypot(ref_states[:, state_vars.index("x_speed")], ref_states[:, state_vars.index("y_speed")])
        il = input_vars.index("lift_collective")
        u_ub_traj[gs_ref > float(v_fw), il] = u_lo[il]
        print(f"[comparison] lift held at idle on {100 * np.mean(gs_ref > float(v_fw)):.0f}% of reference steps")
    u_hover = np.clip(u_hover, u_lo, u_hi)
    print(f"[comparison] input bounds: min {np.round(u_lo, 1)} max {np.round(u_hi, 1)}")

    ground_truth_plant = make_casadi_symbolic_plant(
        casadi_mlp_fn         = plant_residual_fn,
        mapper                = mapper,
        A=A, B=B, b=b,
        feat_scaler_mean      = plant_scaler_X.mean_,
        feat_scaler_std       = plant_scaler_X.scale_,
        residual_y_mean       = plant_scaler_y.mean_,
        residual_y_std        = plant_scaler_y.scale_,
        nn_wind_speed_traj    = nn_wind_speed,
        nn_wind_x_traj        = nn_wind_x,
        nn_wind_y_traj        = nn_wind_y,
        nn_wind_strength_traj = nn_wind_strength,
        phys_wind_x_traj      = phys_wx,
        phys_wind_y_traj      = phys_wy,
        wind_drag_coeff       = wind_cd,
        battery_voltage_traj  = battery_voltage_traj,
        battery_current_traj  = battery_current_traj,
        phase_traj            = phase_traj,
        dT                    = dT,
        feat_clip             = feat_clip,
        resid_clip            = getattr(cfg.mpc, "plant_resid_clip", None),
        # ground where the logged aircraft sat on it (lowest logged altitude of the maneuver; the baro drifts)
        ground_alt            = (float(df_test["bar_alt"].min()) if bool(getattr(cfg.mpc, "plant_ground", True))
                                 else None),
        nominal               = nominal,)

    # evaluation plant: the learned surrogate (default) or ardupilot sitl (physics + real autopilot code)
    plant_kind = str(getattr(cfg.mpc, "plant", "surrogate"))
    if plant_kind == "sitl":
        from src.simulation.sitl_plant import SitlPlant
        test_csv = Path(cfg.paths.data_processed) / str(getattr(cfg.dataset, "test_file", cfg.dataset.train_file))
        ground_truth_plant = SitlPlant.for_flight(state_vars, test_csv, dT=dT, workdir=Path(cfg.paths.logs) / "sitl",
                                                  x0=x0)
        print(f"[comparison] evaluation plant: ardupilot sitl, wind {ground_truth_plant.wind}")
        sitl_plant = ground_truth_plant
    elif plant_kind == "px4":
        from src.simulation.px4_plant import Px4Plant
        test_csv = Path(cfg.paths.data_processed) / str(getattr(cfg.dataset, "test_file", cfg.dataset.train_file))
        # added wind: the same steady + gust profile as the surrogate scenarios, as a drag force in gazebo
        added = ((float(getattr(cfg.mpc, "wind_steady", 0.0)), float(getattr(cfg.mpc, "wind_cross", 0.0)),
                  float(getattr(cfg.mpc, "wind_gust", 0.0)))
                 if str(getattr(cfg.mpc, "wind_scenario", "logged")) == "synthetic" else (0.0, 0.0, 0.0))
        n_test = len(df_test)
        ground_truth_plant = Px4Plant.for_flight(state_vars, test_csv, dT=dT, workdir=Path(cfg.paths.logs) / "px4",
                                                 x0=x0, added_wind=added,
                                                 gust_window=(int(0.3 * n_test), int(0.5 * n_test)))
        print(f"[comparison] evaluation plant: px4 sitl (gazebo x500), added wind (n, e, gust) {added}")
        sitl_plant = ground_truth_plant
    else:
        sitl_plant = None
        # plant sanity check: replay the logged inputs open loop and re-initialised every 1 s, against the nominal alone
        u_log = df_test[input_vars].to_numpy(float)[:Tsim]
        x_log = np.vstack([np.asarray(x0, float)[None, :], np.asarray(ref_traj, float)[:Tsim - 1]])
        ip3 = [state_vars.index(s) for s in ("north_pos", "east_pos", "bar_alt")]
        def _replay(step, reinit):
            x, out = x_log[0].copy(), []
            for k in range(len(u_log)):
                if reinit and k % reinit == 0:
                    x = x_log[k].copy()
                out.append(x)
                x = step(x, u_log[k])
            e = np.asarray(out) - x_log[:len(out)]
            return float(np.sqrt(np.mean(np.sum(e[:, ip3] ** 2, axis=1))))
        ground_truth_plant.reset()
        replay = {"plant_open_loop_pos3d": _replay(ground_truth_plant, 0)}
        ground_truth_plant.reset()
        replay["plant_1s_pos3d"] = _replay(ground_truth_plant, 10)
        replay["nominal_open_loop_pos3d"] = _replay(lambda xx, uu: nominal.step_numpy(xx, uu)[0], 0)
        replay["nominal_1s_pos3d"] = _replay(lambda xx, uu: nominal.step_numpy(xx, uu)[0], 10)
        ground_truth_plant.reset()
        print("[comparison] plant replay of logged inputs (3-d pos rmse, m): "
              + " | ".join(f"{k} {v:.2f}" for k, v in replay.items()))
        with open(Path(cfg.paths.logs) / "plant_replay.json", "w") as f:
            json.dump(replay, f, indent=2)

        # lift authority: how strongly the plant's climb responds to the lift command where the lift motors run,
        # against the identified nominal model (diagnostic of the takeoff failure)
        if "lift_collective" in input_vars:
            il, du = input_vars.index("lift_collective"), 25.0
            lift_on = np.flatnonzero(df_test[input_vars[il]].to_numpy(float)[:Tsim] > 1100.0)
            rows = [state_vars.index(v) for v in ("bar_alt", "bar_cr", "z_speed")]
            e = np.zeros(len(input_vars)); e[il] = du
            def _gain(step):
                g = [(step(k, x_log[k], u_log[k] + e) - step(k, x_log[k], u_log[k] - e))[rows] / (2 * du)
                     for k in lift_on]
                return np.mean(g, axis=0)
            g_plant = _gain(ground_truth_plant.peek)
            g_nom = _gain(lambda k, xx, uu: nominal.step_numpy(xx, uu)[0])
            lift = {"samples": int(len(lift_on)), "per_us_per_step": {"states": ["bar_alt", "bar_cr", "z_speed"],
                    "plant": g_plant.tolist(), "nominal": g_nom.tolist()}}
            print(f"[comparison] lift authority (bar_cr per 100 us per step): plant {100 * g_plant[1]:+.4f}, "
                  f"nominal {100 * g_nom[1]:+.4f} m/s ({len(lift_on)} lift-active samples)")
            with open(Path(cfg.paths.logs) / "lift_authority.json", "w") as f:
                json.dump(lift, f, indent=2)

    # plant input-authority mismatch: u_eff = u_hover + g (u - u_hover); 1.0 = matched
    g_plant = float(getattr(cfg.mpc, "plant_input_gain", 1.0))
    if g_plant != 1.0:
        _base_plant = ground_truth_plant
        def ground_truth_plant(xx, uu):
            return _base_plant(xx, u_hover + g_plant * (np.asarray(uu, float) - u_hover))
        ground_truth_plant.reset = _base_plant.reset
        print(f"[comparison] plant input gain = {g_plant:.2f} (model mismatch)")

    # measurement noise: controllers see x + n, the plant evolves the true state.
    # same noise sequence for every controller. std per state ~ gps / baro / ahrs grade.
    noise_std = {"bar_alt": 0.5, "bar_cr": 0.3, "x_speed": 0.2, "y_speed": 0.2, "z_speed": 0.2,
                 "att_act_pitch": 0.5, "att_act_roll": 0.5, "yaw_sin": 0.01, "yaw_cos": 0.01,
                 "north_pos": 1.0, "east_pos": 1.0}
    n_scale = float(getattr(cfg.mpc, "meas_noise_scale", 0.0))
    meas_noise = None
    if n_scale > 0:
        rng = np.random.default_rng(int(getattr(cfg.mpc, "noise_seed", 0)))
        meas_noise = rng.standard_normal((Tsim, len(state_vars))) * n_scale * \
            np.array([noise_std.get(v, 0.0) for v in state_vars])
        print(f"[comparison] measurement noise scale = {n_scale:.2f}")

    results = {}
    only = getattr(cfg.mpc, "only_controllers", None)     # e.g. ["DATUM"] for a single demo run; None = all
    def want(name):
        return only is None or name in only

    # --------------------------------------------------
    # 1. classical (non-MPC) baseline
    # --------------------------------------------------
    classical = str(getattr(cfg.mpc, "classical_baseline", "lqr"))
    if classical == "lqr":
        # heading-scheduled LQR on the same nominal model with the same Q and (beta * R) as the MPCs
        if want('LQR'):
            print("\n[comparison] -- LQR baseline --")
            ground_truth_plant.reset()
            results["LQR"] = run_scheduled_lqr(
                df_test, state_vars, input_vars, ground_truth_plant,
                BatteryModel(capacity_ah=battery_ah, v_nominal=v_nominal), power_traj, W_diag, dT, ref_traj,
                nominal, u_lo, u_hi, u_hover, Q=Q_diag, R=beta_val * np.asarray(R_diag, float), u_ub_traj=u_ub_traj,
                soc0=soc0, Tsim=Tsim, meas_noise=meas_noise)
    else:
        print("\n[comparison] -- PID baseline --")
        pid_gains, pid_pos_gain = None, 0.0
        if bool(getattr(cfg.mpc, "pid_tune", True)):
            # tuned on the nominal design model (what the MPCs are designed on), never on the evaluation plant
            _nom_step = lambda xx, uu: nominal.step_numpy(xx, uu)[0]
            pid_gains, pid_pos_gain = tune_pid_gains(
                df_test, state_vars, input_vars, _nom_step, dT, ref_traj, A, B, u_min, u_max, u_hover, Tsim,
                battery_factory=lambda: BatteryModel(capacity_ah=battery_ah, v_nominal=v_nominal))
        ground_truth_plant.reset()
        results["PID"] = run_pid_baseline(
            df=df_test, state_vars=state_vars, input_vars=input_vars,
            plant_fn=ground_truth_plant,
            battery=BatteryModel(capacity_ah=battery_ah, v_nominal=v_nominal),
            power_traj=power_traj, W_diag=W_diag, dT=dT, ref_traj=ref_traj,
            A=A, B=B, u_min=u_min, u_max=u_max, u_hover=u_hover,
            vehicle_type=getattr(cfg, "vehicle_type", "unknown"),
            soc0=soc0, Tsim=Tsim, gains=pid_gains, pos_gain=pid_pos_gain, meas_noise=meas_noise,)

    # --------------------------------------------------
    # 2-5. MPC variants: ONE code path, identical settings
    # --------------------------------------------------
    n_x_all = len(state_vars)
    zeros_sigma = np.zeros(n_x_all)
    sig_nom   = np.asarray(sigma_bounds, float) if sigma_bounds is not None else zeros_sigma
    sig_dense = np.asarray(sigma_dense,  float) if sigma_dense  is not None else sig_nom
    sig_datum = np.asarray(sigma_datum,  float) if sigma_datum  is not None else sig_nom

    # uncertainty weights: Q_ii (1 + min(sigma_i / s_i, 5)), s_i = spread of the reference with the nrmse floors,
    # so a near-constant reference (hover) does not inflate the weights; heading sin/cos floor 0.1
    from src.evaluation.experiment_metrics import NRMSE_FLOOR
    ref_floor = np.maximum(np.std(ref_traj, axis=0), [NRMSE_FLOOR.get(v, 0.1) for v in state_vars])
    def _uq_weights(sig):
        Qw = np.array(Q_diag, dtype=float)
        for i, tb in enumerate(sig):
            if tb > 0:
                Qw[i] *= 1.0 + np.clip(tb / ref_floor[i], 0.0, 5.0)
        return Qw
    Q_tight = _uq_weights(sig_nom)

    # terminal cost: lqr cost-to-go of the nominal at the trim point (standard mpc stability argument)
    P_term = None
    if str(getattr(cfg.mpc, "terminal_cost", "scaled")) == "lqr":
        from scipy.linalg import solve_discrete_are
        A_t, B_t, _ = nominal.linearize(x0, u_hover)
        P_term = solve_discrete_are(np.eye(len(state_vars)) + A_t, B_t, np.diag(Q_diag),
                                    np.diag(beta_val * np.asarray(R_diag, float)))
        P_term = 0.5 * (P_term + P_term.T)
        print(f"[comparison] terminal cost = lqr cost-to-go (trace {np.trace(P_term):.1f})")

    residual_solver = str(getattr(cfg.mpc, "residual_solver", "rti"))
    print(f"[comparison] learned-residual MPC solver: {residual_solver}")

    def _run_variant(label, **kw):
        # a crash of the simulator itself (gazebo physics abort) is retried on a fresh instance; a baseline that
        # crashes it every time is left out of this condition instead of ending the whole run
        for attempt in range(2):
            try:
                return _run_variant_once(label, **kw)
            except RuntimeError as e:
                if sitl_plant is None or "telemetry stopped" not in str(e):
                    raise
                print(f"[comparison] {label}: simulator crashed ({e}), attempt {attempt + 1}/2")
                sitl_plant.close()
        if label.startswith("DATUM"):
            raise RuntimeError(f"{label}: simulator crashed twice")
        return None

    def _run_variant_once(label, *, residual_fn, sel_idx, Q, alpha_z, sigma, solver="exact", offset_free=False):
        if offset_free and residual_fn is not None and solver != "rti":
            raise ValueError("learned residual + offset-free is implemented for the rti solver only")
        print("\n" + "=" * 70 + f"\n[comparison] -- {label} --\n" + "=" * 70)
        # the build arguments are kept as dicts so src/control/export.py can rebuild this exact controller
        model_kw = dict(
            casadi_residual=residual_fn,
            feat_scaler_mean=scaler_X.mean_, feat_scaler_std=scaler_X.scale_,
            residual_y_mean=scaler_y.mean_,  residual_y_std=scaler_y.scale_,
            selected_residual_indices=sel_idx,
            use_wind=wind_preview,
            feature_list=feature_list, state_vars=state_vars, input_vars=input_vars,
            wind_drag_coeff=wind_cd, dT=dT, feat_clip=feat_clip, nominal=nominal,
            resid_clip=getattr(cfg.mpc, "controller_resid_clip", None),
            residual_mode=solver if residual_fn is not None else "exact", disturbance_tvp=offset_free)
        mpc_kw = dict(
            beta=beta_val, gamma=gamma_val, mu_bat=0.0, mu_state=mu_state,
            u_hover=u_hover, W_diag=W_diag, v_nominal=v_nominal,
            Q_fixed=Q, R_fixed=R_diag, adaptive_weights=False,
            terminal_scale=terminal_scl, max_iter=max_iter, rterm=rterm_vec, P_terminal=P_term,
            trust_weight=trust_vec if solver == "rti" else None,
            alt_undershoot=float(getattr(cfg.mpc, "alt_undershoot", 0.0)),
            ground_clear=(float(df_test["bar_alt"].min()) + gc_m, float(getattr(cfg.mpc, "ground_clearance_weight", 1000.0)))
            if (gc_m := float(getattr(cfg.mpc, "ground_clearance_m", 0.0))) > 0 else None)
        tvp_kw = dict(
            wind_speed_traj=nn_wind_speed, wind_x_traj=nn_wind_x, wind_y_traj=nn_wind_y,
            wind_strength_traj=nn_wind_strength,
            battery_voltage_traj=battery_voltage_traj,
            battery_current_traj=battery_current_traj,
            phase_traj=phase_traj,
            phys_wind_x_traj=phys_wx, phys_wind_y_traj=phys_wy, u_ub_traj=u_ub_traj, u_max=u_hi,
            wind_hold=bool(getattr(cfg.mpc, "wind_hold", False)))
        hook_kw = dict(rti_iters=int(getattr(cfg.mpc, "rti_iters", 1)),
                       rti_input_jacobian=bool(getattr(cfg.mpc, "rti_input_jacobian", True)),
                       observer_gain=float(getattr(cfg.mpc, "observer_gain", 0.3)), offset_free=offset_free)
        model = _make_do_mpc_model(A, B, b, **model_kw)
        mpc = _build_mpc(model, A, B, dT, N_h, u_lo, u_hi, **mpc_kw)
        tvp_fun = _make_tvp_fun(mpc, ref_states, df_test, dT, N_h, **tvp_kw)
        if hasattr(model, "datum_rti"):
            mpc.step_hook = ResidualRTI(model.datum_rti, N_h, u_hover, n_iter=hook_kw["rti_iters"],
                                        input_jacobian=hook_kw["rti_input_jacobian"])
            if offset_free:
                mpc.step_hook = CompositeHook(mpc.step_hook, DisturbanceObserver(
                    None, state_vars, lam=hook_kw["observer_gain"]))
            tvp_fun = mpc.step_hook.wrap(tvp_fun)
        elif offset_free:
            mpc.step_hook = DisturbanceObserver(lambda xx, uu: nominal.step_numpy(xx, uu)[0], state_vars,
                                                lam=hook_kw["observer_gain"])
            tvp_fun = mpc.step_hook.wrap(tvp_fun)
        export_dir = getattr(cfg.mpc, "export_controllers", None)      # e.g. outputs/export: one spec per controller
        if export_dir:
            from src.control.export import save_spec
            save_spec(Path(export_dir) / f"{label.replace(' ', '_')}.ctrl.pkl", label=label, A=A, B=B, b=b,
                      dT=dT, N_h=N_h, u_lo=u_lo, u_hi=u_hi, model_kw=model_kw, mpc_kw=mpc_kw, tvp_kw=tvp_kw,
                      hook_kw=hook_kw, ref_traj=ref_states, x0=x0, c_bounds=c_bounds, alpha=alpha_z,
                      sigma=sigma, mu_state=mu_state, u_hover=u_hover,
                      aux=df_test[[c for c in AUX_COLUMNS if c in df_test.columns]].reset_index(drop=True))
        mpc.set_tvp_fun(tvp_fun)
        p_tmp = mpc.get_p_template(1)
        def p_fun(_):
            p_tmp['_p', 0, 'tightened_bounds'] = c_bounds
            p_tmp['_p', 0, 'mu_state'] = np.array([[mu_state]])
            return p_tmp
        mpc.set_p_fun(p_fun)
        mpc.setup()
        ground_truth_plant.reset()
        solve_times = []
        res = _run_loop(
            mpc=mpc, x0_init=x0, plant_fn=ground_truth_plant, A=A, B=B,
            solve_time_hist=solve_times, Tsim=Tsim, dT=dT,
            wind_traj=None, wind_speed_traj=wind_speed_traj,
            battery=BatteryModel(capacity_ah=battery_ah, v_nominal=v_nominal),
            power_traj=power_traj, W_diag=W_diag,
            sigma_bounds=sigma, ref_traj=ref_traj, c_bounds=c_bounds,
            alpha=alpha_z, mu_bat=0.0, mu_state=mu_state,
            u_prev_init=u_hover, soc0=soc0, label=label, meas_noise=meas_noise)
        ok = np.asarray(res["solver_success_hist"], float)
        print(f"[comparison] {label}: IPOPT success rate = {np.nanmean(ok) * 100:.1f}%")
        return res

    all_idx = np.arange(n_x_all, dtype=int)
    if want('Linear MPC'):
        results["Linear MPC"] = _run_variant(
            "Linear MPC", residual_fn=None, sel_idx=None,
            Q=Q_diag, alpha_z=0.0, sigma=None)
    if want('Uncertainty-Aware MPC'):
        results["Uncertainty-Aware MPC"] = _run_variant(
            "Uncertainty-Aware MPC", residual_fn=None, sel_idx=None,
            Q=Q_tight, alpha_z=alpha, sigma=sig_nom)
    if want('Offset-free MPC'):
        results["Offset-free MPC"] = _run_variant(
            "Offset-free MPC", residual_fn=None, sel_idx=None,
            Q=Q_diag, alpha_z=0.0, sigma=None, offset_free=True)
    if want('Linear MPC + MLP'):
        results["Linear MPC + MLP"] = _run_variant(
            "Linear MPC + dense MLP", residual_fn=dense_controller_residual_fn, sel_idx=all_idx,
            Q=Q_diag, alpha_z=alpha, sigma=sig_dense, solver=residual_solver)
    if bool(getattr(cfg.mpc, "dense_matched", False)) and want('Dense + observer + weights'):
        # the dense residual with DATUM's two extensions: separates selection from the observer and weights
        results["Dense + observer + weights"] = _run_variant(
            "Dense + observer + weights", residual_fn=dense_controller_residual_fn, sel_idx=all_idx,
            Q=_uq_weights(sig_dense), alpha_z=alpha, sigma=sig_dense, solver=residual_solver,
            offset_free=residual_solver == "rti")
    # DATUM = selected learned residual + disturbance observer for the bias it leaves + tracking weights scaled
    # by its own calibrated error. the two extensions were chosen on the validation flight (scripts/select_variant.py).
    Q_tight_datum = _uq_weights(sig_datum)
    def _datum(label, observer, weights):
        return _run_variant(label, residual_fn=controller_residual_fn, sel_idx=selected_residual_indices,
                            Q=Q_tight_datum if weights else Q_diag, alpha_z=alpha, sigma=sig_datum,
                            solver=residual_solver, offset_free=observer and residual_solver == "rti")
    obs_on = bool(getattr(cfg.mpc, "datum_observer", True))
    w_on = bool(getattr(cfg.mpc, "datum_uncertainty_weights", True))
    if want('DATUM'):
        results["DATUM"] = _datum("DATUM", obs_on, w_on)
    if bool(getattr(cfg.mpc, "datum_variants", False)):
        # component ablation: every other combination of the two extensions
        names = {(False, False): "DATUM (residual only)", (True, False): "DATUM + observer only",
                 (False, True): "DATUM + weights only", (True, True): "DATUM + observer + weights"}
        for (o, w), lab in names.items():
            if (o, w) != (obs_on, w_on):
                results[lab] = _datum(lab, o, w)
    if gp_residual_fn is not None:
        if want('GP-MPC'):
            results["GP-MPC"] = _run_variant(
                "GP-MPC", residual_fn=gp_residual_fn, sel_idx=selected_residual_indices,
                Q=Q_diag, alpha_z=alpha, sigma=sigma_gp if sigma_gp is not None else sig_datum,
                solver=residual_solver)
    if residual_solver == "rti" and bool(getattr(cfg.mpc, "exact_reference", False)):
        # same controller, network inside the NLP: shows what (if anything) the RTI approximation costs
        if want('DATUM (exact NLP)'):
            results["DATUM (exact NLP)"] = _run_variant(
                "DATUM (exact NLP)", residual_fn=controller_residual_fn, sel_idx=selected_residual_indices,
                Q=Q_diag, alpha_z=alpha, sigma=sig_datum, solver="exact")

    for k in [k for k, r in results.items() if r is None]:
        print(f"[comparison] {k}: left out (simulator crashed twice)")
        del results[k]
    for r in results.values():
        r["u_lo"], r["u_hi_traj"] = u_lo, u_ub_traj[:Tsim]
        r["ground_alt"] = float(df_test["bar_alt"].min())      # the plant's ground (lowest logged altitude)
    if sitl_plant is not None:
        sitl_plant.close()

    if power_evaluator is not None:
        from src.simulation.power_model import attach_independent_energy
        attach_independent_energy(results, power_evaluator, dT, x0, input_types=input_types)

    out_path = (
        Path(cfg.paths.models)
        / "mpc_comparison_results.pkl")
    # each scenario also keeps its own copy (the plain file is overwritten by the last scenario of a run)
    scen = getattr(cfg.mpc, "scenario_name", None)
    out_paths = [out_path] + ([out_path.with_name(f"mpc_comparison_results__{scen}.pkl")] if scen else [])

    payload = (
        {
            "results": results,
            "ref_traj": ref_traj,
            "state_vars": state_vars,
            "input_vars": input_vars,
            "dT": dT,
            "Tsim": Tsim,
            "battery_ah": battery_ah,
            "v_nominal": v_nominal,
            "controller_names": list(results.keys()),
        })
    for _p in out_paths:
        joblib.dump(payload, _p)

    print(
        f"[comparison] Results saved -> {out_path}")


    if bool(getattr(cfg.mpc, "make_plots", True)):
        # --------------------------------------------------
        # generate figures
        # --------------------------------------------------

        _plot_tracking(
            results,
            ref_traj,
            state_vars,
            dT,
            Tsim,
            save_dir)

        _plot_3d_position_tracking(
            results,
            ref_traj,
            state_vars,
            dT,
            Tsim,
            save_dir)

        _plot_rmse_bars(
            results,
            ref_traj,
            state_vars,
            save_dir)

        _plot_energy_full(
            results,
            dT,
            Tsim,
            battery_ah,
            v_nominal,
            save_dir)

        _plot_motors(
            results,
            input_vars,
            dT,
            Tsim,
            save_dir,
            u_min=u_min,
            u_max=u_max)

        _plot_computational_performance(
            results,
            dT,
            save_dir)


        generate_3d_velocity_plot(results, ref_traj, state_vars, dT, Tsim, save_dir)
        generate_3d_position_plot(results, ref_traj, state_vars, dT, Tsim, save_dir)

        datum_result = results['DATUM']
        risk_hist = datum_result.get('risk_hist')
        wind_speed_hist = datum_result.get('wind_speed_hist')

        if risk_hist is not None and wind_speed_hist is not None:

            plot_wind_risk(
                risk_hist,
                wind_speed_hist,
                dT,
                save_dir,
            )


    

    # --------------------------------------------------
    # console benchmark summary
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("DATUM CLOSED-LOOP BENCHMARK")
    print("=" * 80)

    _print_benchmark_summary(
        results,
        ref_traj,
        state_vars,
        dT)

    print("=" * 80)
    print("[pipeline] Benchmark complete.")
    print("=" * 80)

    return results