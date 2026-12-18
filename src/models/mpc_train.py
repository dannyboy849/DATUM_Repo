"""
src/models/mpc_train.py

contains training iterations for offline DATUM MPC testing
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.simulation.battery import estimate_w_diag
from src.utils.io import save_model


def estimate_linear_model(
    df: pd.DataFrame,
    sysid_state_vars: list[str],
    input_vars: list[str],
    cfg,
    Phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    estimates A, B (and the mean increment c) via LInear regression on:
        Δx ≈ A x + B u   →   Y ≈ Φ Θ

    parameters
    ----------
    phi : (N, n_x + n_u)  pre-built design matrix — caller owns alignment

    returns
    -------
    A : (n_x, n_x)  state transition matrix
    B : (n_x, n_u)  input matrix
    """

    next_cols = [f"{s}_next" for s in sysid_state_vars]

    if all(c in df.columns for c in next_cols):
        X_state = df[sysid_state_vars].values
        Y       = df[next_cols].values - X_state      # Δx = x_{k+1} - x_k
    else:
        # fallback: shift — produces N-1 rows; Phi must be trimmed to match
        X_state = df[sysid_state_vars].values[:-1]
        X_next  = df[sysid_state_vars].shift(-1).dropna().values
        Y       = X_next - X_state
        Phi     = Phi[:-1]                            # align rows

    if Y.shape[0] < 2:
        raise ValueError("Not enough samples to estimate linear model.")

    if Phi.shape[0] != Y.shape[0]:
        raise ValueError(
            f"Phi rows ({Phi.shape[0]}) != Y rows ({Y.shape[0]}). "
            "Check data alignment."
        )

    ridge_alpha = float(getattr(cfg.mpc, "ridge_alpha", 1.0))
    ridge       = Ridge(alpha=ridge_alpha, fit_intercept=True)
    ridge.fit(Phi, Y)

    Theta       = ridge.coef_.T    # shape: (len(sysid_state_vars) + len(input_vars), len(sysid_state_vars))
    n_x_sysid   = len(sysid_state_vars)

    A = Theta[:n_x_sysid, :].T     # (n_x_sysid, n_x_sysid)
    B = Theta[n_x_sysid:, :].T     # (n_x_sysid, n_u)

    return A.astype(float), B.astype(float), np.asarray(ridge.intercept_, float).reshape(-1)



def identify_nominal_dynamics(
    df_train: pd.DataFrame,
    state_vars: list[str],
    input_vars: list[str],
    cfg,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """identify the state/input-only nominal model used by the MPC"""
    sysid_vars = list(state_vars) + list(input_vars)
    phi_raw = df_train[sysid_vars].to_numpy(dtype=float)

    phi_mean = np.mean(phi_raw, axis=0)
    phi_std = np.std(phi_raw, axis=0)
    phi_std = np.where(phi_std > 1e-8, phi_std, 1.0)
    phi_scaled = (phi_raw - phi_mean) / phi_std

    A_s, B_s, c_s = estimate_linear_model(
        df=df_train,
        sysid_state_vars=state_vars,
        input_vars=input_vars,
        cfg=cfg,
        Phi=phi_scaled,
    )

    n_x = len(state_vars)
    sigma_x = phi_std[:n_x]
    sigma_u = phi_std[n_x:]
    mu_x = phi_mean[:n_x]
    mu_u = phi_mean[n_x:]

    A = A_s / sigma_x[np.newaxis, :]
    B = B_s / sigma_u[np.newaxis, :]
    # de-standardised offset PLUS the fitted intercept c_s (mean increment)
    b = (
        c_s
        - A_s @ (mu_x / sigma_x)
        - B_s @ (mu_u / sigma_u)
    ).astype(float).flatten()
    A_d = np.eye(n_x) + A

    return (
        A.astype(float),
        B.astype(float),
        b,
        A_d.astype(float),
        phi_mean.astype(float),
        phi_std.astype(float),
    )


def build_mpc_bundle(
    df_train: pd.DataFrame,
    state_vars: list[str],
    input_vars: list[str],
    cfg,
    scaler_X,
    scaler_y,
    ref_traj: np.ndarray,
    x0: np.ndarray,
    smooth_gating_weights: np.ndarray = None,
    residual_model                    = None,
    selected_residual_indices         = None,
    selected_residual_states          = None,
    nominal                           = None,
    input_types                       = None,
) -> dict:
    
    """
    builds the full MPC bundle dict
    control limits come from configs/cfg.mpc.yaml
    """

    if ref_traj is None:
        raise ValueError("ref_traj must be supplied explicitly from held-out test data.")
    if x0 is None:
        raise ValueError("x0 must be supplied explicitly from held-out test data.")


    # ---------------------------------------------------------
    # nominal dynamics
    # ---------------------------------------------------------

    if nominal is None:
        from src.models.nominal import NominalModel
        nominal = NominalModel.fit(df_train, state_vars, input_vars, cfg,
                                   frame=getattr(cfg.mpc, "nominal_frame", "heading"))
    phi_raw  = df_train[list(state_vars) + list(input_vars)].to_numpy(dtype=float)
    phi_mean = phi_raw.mean(axis=0)
    phi_std  = np.where(phi_raw.std(axis=0) > 1e-8, phi_raw.std(axis=0), 1.0)

    print("\n[SysID]")
    print(f"  Nominal frame            : {nominal.frame}")
    print(f"  Samples                  : {len(df_train):,}")
    print(f"  State / input regressors : {len(state_vars)} / {len(input_vars)}")

    # ---------------------------------------------------------
    # energy weights (PWM inputs only)
    # ---------------------------------------------------------
    W_diag = estimate_w_diag(df_train, input_vars, input_types=input_types)

    # trim = median command in true hover: low horizontal GROUND speed (h_speed; x_speed is only the north
    # component) with the lift motors actually spinning. Attitude-command inputs trim to their hover median.
    u_lo, u_hi = np.array(cfg.mpc.u_min, float), np.array(cfg.mpc.u_max, float)
    u_hover = 0.5 * (u_lo + u_hi)
    if 'h_speed' in df_train.columns:
        _mv = list(getattr(cfg, "motor_vars", input_vars))
        lift_on = df_train[_mv[1:]].max(axis=1) > 1100 if len(_mv) > 1 else True
        hover_mask = (df_train['h_speed'] < 3.0) & lift_on
        if int(hover_mask.sum()) > 50:
            u_hover = np.median(df_train.loc[hover_mask, input_vars].to_numpy(dtype=float), axis=0)
        else:
            print(f"[mpc_train] only {int(hover_mask.sum())} hover rows; falling back to mid-range trim")

    # linearisation of the nominal model at the median state / trim: used by the PID
    # allocator, eigenvalue logs and the A,B,b bundle fields
    A, B, b = nominal.linearize(np.median(df_train[list(state_vars)].to_numpy(float), axis=0), u_hover)
    A_d = np.eye(len(state_vars)) + A
    print(f"  max |eig(I+A_lin)|       : {np.max(np.abs(np.linalg.eigvals(A_d))):.4f}")

    n_x = len(state_vars)


    # ---------------------------------------------------------
    # gating metadata
    # ---------------------------------------------------------

    if smooth_gating_weights is None:
        smooth_gating_weights = np.ones(n_x, dtype=float)
    else:
        smooth_gating_weights = np.asarray(
            smooth_gating_weights,
            dtype=float,
        ).flatten()

    if len(smooth_gating_weights) != n_x:
        raise ValueError(
            "smooth_gating_weights dimension mismatch: "
            f"expected {n_x}, "
            f"got {len(smooth_gating_weights)}.")


    # ---------------------------------------------------------
    # selected residual outputs
    # ---------------------------------------------------------

    if selected_residual_indices is None:
        selected_residual_indices = np.arange(
            n_x,
            dtype=int,
        )
    else:
        selected_residual_indices = np.asarray(
            selected_residual_indices,
            dtype=int,
        ).flatten()

    if selected_residual_indices.size == 0:
        raise ValueError("selected_residual_indices cannot be empty.")

    if np.any(
        selected_residual_indices < 0
    ) or np.any(
        selected_residual_indices >= n_x
    ):
        raise ValueError(
            "selected_residual_indices contains "
            "an invalid state index.")

    if selected_residual_states is None:
        selected_residual_states = [
            state_vars[i]
            for i in selected_residual_indices
        ]
    else:
        selected_residual_states = list(selected_residual_states)

    if len(selected_residual_states) != len(
        selected_residual_indices
    ):
        raise ValueError(
            "selected_residual_states and "
            "selected_residual_indices must have "
            "the same length.")

    print("\n[DATUM] Selected residual states:")

    for idx, name in zip(
        selected_residual_indices,
        selected_residual_states,
    ):
        print(
            f"  [{idx:2d}] {name:<22} "
            f"gate={smooth_gating_weights[idx]:.4f}")


    # ---------------------------------------------------------
    # bundle
    # ---------------------------------------------------------

    bundle = {
        "nominal": nominal.to_dict(),
        "input_types": list(input_types) if input_types is not None else None,
        "A": A.astype(float),
        "B": B.astype(float),
        "b": b.astype(float),
        "A_d": A_d.astype(float),

        "smooth_gating_weights": smooth_gating_weights,
        "selected_residual_indices": selected_residual_indices,
        "selected_residual_states": selected_residual_states,

        "x0": np.asarray(x0, dtype=float).flatten(),
        "ref_traj": np.asarray(ref_traj, dtype=float),
        "u_min": np.array(cfg.mpc.u_min, dtype=float),
        "u_max": np.array(cfg.mpc.u_max, dtype=float),
        "u_hover": u_hover.astype(float),
        "dT": float(df_train["dT"].mean()),

        "state_vars": state_vars,
        "input_vars": input_vars,
        "W_diag": W_diag,

        "phi_mean": phi_mean,
        "phi_std": phi_std,

        "feature_scaler_mean": scaler_X.mean_,
        "feature_scaler_std": scaler_X.scale_,

        "residual_y_mean": scaler_y.mean_,
        "residual_y_std": scaler_y.scale_,
        "residual_model_path": str(Path(cfg.paths.models) / "residual_model.pkl"),

        "dense_residual_model_path": str(Path(cfg.paths.models)/ "dense_residual_model.pkl"),
    }

    if residual_model is not None:
        bundle["residual_model"] = residual_model

    print(
        f"[mpc_train] A: {bundle['A'].shape}  "
        f"B: {bundle['B'].shape}"    )

    print(
        f"[mpc_train] u_min: "
        f"{bundle['u_min']}  "
        f"u_max: {bundle['u_max']}")

    print(
        f"[mpc_train] W_diag: "
        f"{bundle['W_diag']}")
    return bundle


"""called by DATUM.py"""
def run_mpc_train(
    df_train,
    state_vars,
    input_vars,
    cfg,
    scaler_X,
    scaler_y,
    ref_traj,
    x0,
    smooth_gating_weights     = None,
    residual_model            = None,
    selected_residual_indices = None,
    selected_residual_states  = None,
    nominal                   = None,
    input_types               = None,
):
    bundle = build_mpc_bundle(
        df_train        = df_train,
        state_vars      = state_vars,
        input_vars      = input_vars,
        cfg             = cfg,
        scaler_X        = scaler_X,
        scaler_y        = scaler_y,
        ref_traj        = ref_traj,
        x0              = x0,
        smooth_gating_weights     = smooth_gating_weights,
        residual_model            = residual_model,
        selected_residual_indices = selected_residual_indices,
        selected_residual_states  = selected_residual_states,
        nominal                   = nominal,
        input_types               = input_types,
    )

    save_model(bundle, cfg.paths.mpc_bundle)
    return bundle