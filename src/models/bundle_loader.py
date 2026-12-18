"""
src/models/bundle_loader.py

loads the MPC bundle (A, B, scalers, constraints, initial conditions)

called by: run_mpc_comparison.py

"""


import logging
from pathlib import Path

import casadi as ca
import joblib
import numpy as np
from casadi import SX, Function, vertcat
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

logger = logging.getLogger(__name__)


# --------------------------------------------------
# ── checkpoint ────────────────────────────────────
# --------------------------------------------------

def check_bundle_exists(path):

    try:
        data = joblib.load(path)
        print(
            "Bundle found!",
            data.keys())
        return True

    except FileNotFoundError:
        print(
            "Bundle file missing.")
        return False



#--------------------------------------------------
# ── load bundle ──────────────────────────────────
#--------------------------------------------------

def _load_bundle(path: str | Path) -> dict:

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"MPC bundle not found: {path}")

    d = joblib.load(path)

    if not isinstance(d, dict):
        raise TypeError(
            f"Expected MPC bundle to be a dict, "
            f"got {type(d)}")

    required_keys = [
        "A",
        "B",
        "x0",
        "ref_traj",
        "u_min",
        "u_max",
        "dT",
        "state_vars",
        "input_vars",
        "W_diag",
        "phi_mean",
        "phi_std",
        "feature_scaler_mean",
        "feature_scaler_std",
        "residual_y_mean",
        "residual_y_std",
    ]

    missing = [
        key for key in required_keys
        if key not in d
    ]

    if missing:
        raise KeyError(f"MPC bundle is missing required keys: {missing}")

    # ---------------------------------------------------------
    # normalize primary arrays
    # ---------------------------------------------------------

    d["A"] = np.asarray(d["A"], dtype=float)
    d["B"] = np.asarray(d["B"], dtype=float)
    d["x0"] = np.asarray(d["x0"], dtype=float).flatten()
    d["ref_traj"] = np.asarray(d["ref_traj"], dtype=float)

    d["u_min"] = np.asarray(
        d["u_min"],
        dtype = float)

    d["u_max"] = np.asarray(
        d["u_max"],
        dtype = float)

    d["W_diag"] = np.asarray(
        d["W_diag"],
        dtype = float)

    d["phi_mean"] = np.asarray(
        d["phi_mean"],
        dtype = float)

    d["phi_std"] = np.asarray(
        d["phi_std"],
        dtype = float)

    d["feature_scaler_mean"] = np.asarray(
        d["feature_scaler_mean"],
        dtype = float)

    d["feature_scaler_std"] = np.asarray(
        d["feature_scaler_std"],
        dtype = float)

    d["residual_y_mean"] = np.asarray(
        d["residual_y_mean"],
        dtype = float)

    d["residual_y_std"] = np.asarray(
        d["residual_y_std"],
        dtype = float)

    # ---------------------------------------------------------
    # state metadata
    # ---------------------------------------------------------

    d["state_vars"] = list(d["state_vars"])
    d["input_vars"] = list(d["input_vars"])

    n_x = d["A"].shape[0]

    if d["A"].shape != (n_x, n_x):
        raise ValueError(
            f"A must be square; got {d['A'].shape}.")

    if d["B"].shape[0] != n_x:
        raise ValueError(
            f"B has {d['B'].shape[0]} rows but "
            f"A defines {n_x} states.")

    if len(d["state_vars"]) != n_x:
        raise ValueError(
            f"state_vars contains {len(d['state_vars'])} states "
            f"but A defines {n_x} states.")

    # ---------------------------------------------------------
    # smooth gate
    # ---------------------------------------------------------

    if "smooth_gating_weights" in d:
        d["smooth_gating_weights"] = np.asarray(
            d["smooth_gating_weights"],
            dtype=float,
        ).flatten()

        if len(d["smooth_gating_weights"]) != n_x:
            raise ValueError(
                "smooth_gating_weights dimension mismatch: "
                f"expected {n_x}, "
                f"got {len(d['smooth_gating_weights'])}.")
    else:
        d["smooth_gating_weights"] = np.ones(
            n_x,
            dtype=float,)

    # ---------------------------------------------------------
    # DATUM selected residual outputs
    # ---------------------------------------------------------

    if "selected_residual_indices" in d:
        selected_indices = np.asarray(
            d["selected_residual_indices"],
            dtype=int,
        ).flatten()
    else:
        # backward-compatible fallback:
        # an old bundle is treated as a dense residual model
        selected_indices = np.arange(
            n_x,
            dtype=int,
        )

    if selected_indices.size == 0:
        raise ValueError(
            "selected_residual_indices is empty. "
            "DATUM must model at least one state."
        )

    if np.any(selected_indices < 0) or np.any(selected_indices >= n_x):
        raise ValueError(
            "selected_residual_indices contains an invalid "
            f"state index: {selected_indices.tolist()}"
        )

    if len(np.unique(selected_indices)) != len(selected_indices):
        raise ValueError(
            "selected_residual_indices contains duplicates."
        )

    d["selected_residual_indices"] = selected_indices

    if "selected_residual_states" in d:
        d["selected_residual_states"] = list(
            d["selected_residual_states"]
        )
    else:
        d["selected_residual_states"] = [
            d["state_vars"][i]
            for i in selected_indices
        ]

    if len(d["selected_residual_states"]) != len(selected_indices):
        raise ValueError(
            "selected_residual_states and "
            "selected_residual_indices have different lengths."
        )

    # ---------------------------------------------------------
    # residual model paths
    # ---------------------------------------------------------

    if "residual_model_path" in d:
        d["residual_model_path"] = str(
            d["residual_model_path"]
        )

    if "dense_residual_model_path" in d:
        d["dense_residual_model_path"] = str(
            d["dense_residual_model_path"]
        )


    return d



# --------------------------------------------------
# ── CasADi MLP export ─────────────────────────────
# --------------------------------------------------


def mlp_to_casadi(obj, name="mlp_residual"):
    """
    convert a fitted sklearn model into a CasADi symbolic function
    used to embed g_θ inside the MPC's CasADi optimization graph

    handles:
      MLPRegressor                 → direct unified weight matrix export
      anything else                → returns None
    """

    # case 1: natively export unified weight matrices
    if isinstance(obj, MLPRegressor):
        print(f"[bundle_loader] mlp_to_casadi: Exporting native Multi-Output MLPRegressor weights ({name}).")
        return _mlp_weights_to_casadi(obj, name)

    # case 2: MultiOutputRegressor fallback if any old code remnants invoke it
    if isinstance(obj, MultiOutputRegressor):
        if not hasattr(obj, "estimators_"):
            print(f"[bundle_loader] mlp_to_casadi: {type(obj).__name__} not fitted.")
            return None

        inner = obj.estimators_[0]
        if isinstance(inner, MLPRegressor):
            # each estimator predicts one output
            print("[bundle_loader] mlp_to_casadi: MultiOutputRegressor(MLP) legacy fallback detected.")
            return _multi_mlp_to_casadi(obj, name)

        # if isinstance(inner, (LinearRegression, Ridge, BayesianRidge)):
        #     print("[bundle_loader] mlp_to_casadi: best model is linear — "
        #           "building CasADi linear residual (zero; A,B already captures it).")
        #     return None   # linear model has no residual beyond A,B

    print(f"[bundle_loader] mlp_to_casadi: unsupported type {type(obj)} — "
          "MPC will use nominal A,B only.")
    return None


def _mlp_weights_to_casadi(mlp: MLPRegressor, name: str) -> Function:
    n_in  = mlp.coefs_[0].shape[0]
    x_sym = SX.sym('x', n_in)
    out   = x_sym

    for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        out = SX(W).T @ out + SX(b).reshape((-1, 1))
        if i < len(mlp.coefs_) - 1:          # hidden layer activation
            if mlp.activation == 'relu':
                out = ca.fmax(SX(0), out)
            elif mlp.activation == 'tanh':
                out = ca.tanh(out)
            # 'identity' / 'logistic' 
    return Function(name, [x_sym], [out])


def _multi_mlp_to_casadi(mor: MultiOutputRegressor, name: str) -> Function:
    """
    stack per-output MLPs into one CasADi function
    each estimator predicts one output dimension
    """
    n_in  = mor.estimators_[0].coefs_[0].shape[0]
    x_sym = SX.sym('x', n_in)
    outs  = [_mlp_weights_to_casadi(est, f"sub{name}{i}")(x_sym)
             for i, est in enumerate(mor.estimators_)]
    
    return Function(name, [x_sym], [vertcat(*outs)])