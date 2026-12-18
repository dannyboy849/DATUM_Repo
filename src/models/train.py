"""
src/models/train.py
builds and trains the model specified in cfg.active.
includes all sklearn baselines, GRU, and Optuna tuning.

called by DATUM.py
returns: fitted model object[256, 128, 64, 32]
"""

from types import SimpleNamespace

import numpy as np
import optuna
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    GroupKFold,
    TimeSeriesSplit,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

# --------------------------------------------------
# ── sklearn baselines ─────────────────────────────
# --------------------------------------------------

def build_linear() -> MultiOutputRegressor:
    return MultiOutputRegressor(LinearRegression())



# --------------------------------------------------
# ── optuna MLP tuning ─────────────────────────────
# --------------------------------------------------

def build_mlp_optuna(X_train, y_train, scaler_y, cfg, active_mask=None, seed: int = 42, groups=None):

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        # storage        = "sqlite:///db.sqlite3", 
        # study_name     = "DATUM_MLP_Optuna",
        load_if_exists = True,
        direction      = cfg.optuna.direction,
        sampler        = optuna.samplers.TPESampler(seed = seed),
    )

    # 1. Safely slice the scaler down to match the 3 active DATUM states
    residual_scale_full = np.asarray(scaler_y.scale_, dtype=float).flatten()
    if active_mask is not None:
        active_indices = np.asarray(active_mask, dtype=int).flatten()
        residual_scale = residual_scale_full[active_indices].reshape(1, -1)
    else:
        residual_scale = residual_scale_full.reshape(1, -1)

    def objective(trial):
        n1     = trial.suggest_int("n1", 64, 128, step=32)  
        n2     = trial.suggest_int("n2", 32, 64,  step=16)
        n3     = trial.suggest_int("n3", 16, 32,  step=8)   
        hidden = (n1, n2, n3)
   
        alpha              = trial.suggest_float("alpha", 1e-4, 1e-2, log=True)
        batch              = trial.suggest_categorical("batch_size", [32, 64, 128])
        learning_rate_init = trial.suggest_float("learning_rate_init", 5e-4, 2e-3, log=True)

        clf = MLPRegressor(
            hidden_layer_sizes  = hidden,
            alpha               = alpha,
            learning_rate_init  = learning_rate_init,
            batch_size          = batch,
            activation          = "tanh",
            solver              = "adam",
            max_iter            = 300,
            early_stopping      = True,
            validation_fraction = 0.20,
            random_state        = seed,
        )

        if groups is not None:
            # block-wise CV: every fold sees all regimes (cruise AND lift-active landing).
            # TimeSeriesSplit trained on cruise only and validated on landing -> pure extrapolation.
            cv_splits = GroupKFold(n_splits=4).split(X_train, groups=groups)
        else:
            cv_splits = TimeSeriesSplit(n_splits=3).split(X_train)

        rmses = []
        for tr_idx, val_idx in cv_splits:
            clf.fit(X_train[tr_idx], y_train[tr_idx])

            p_val = clf.predict(X_train[val_idx])
            t_val = y_train[val_idx]

            if p_val.ndim == 1: p_val = p_val.reshape(-1, 1)
            if t_val.ndim == 1: t_val = t_val.reshape(-1, 1)
                
            # per-channel RMSE relative to predicting a zero residual: every channel counts equally
            # (physical-unit RMSE let position channels outweigh yaw by ~250x in the objective)
            denom = np.sqrt(np.mean(t_val ** 2, axis=0)) + 1e-12
            rmses.append(float(np.mean(np.sqrt(np.mean((t_val - p_val) ** 2, axis=0)) / denom)))
            
        return float(np.mean(rmses))

    study.optimize(objective, n_trials=cfg.optuna.n_trials, n_jobs=1, show_progress_bar=True)
    p = study.best_params
    print(f"[train] Optuna best params: {p}")

    best_model = MLPRegressor(
        hidden_layer_sizes  = (p["n1"], p["n2"], p["n3"]),
        alpha               = p["alpha"],
        batch_size          = p["batch_size"],
        activation          = "tanh",
        learning_rate_init  = p["learning_rate_init"],
        solver              = "adam",
        max_iter            = 400,
        early_stopping      = True,
        validation_fraction = 0.20,
        random_state        = seed,
    )
    
    best_model.fit(X_train, y_train)
    return best_model

    
# --------------------------------------------------
# ── training ──────────────────────────────────────
# --------------------------------------------------

def build_and_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: SimpleNamespace,
    scaler_y = None,
):
    """
    trains the correct model builder based on cfg.active
    """
    
    active = cfg.active.lower()

    print(f"[train] Training linear model: {active}")
    linear_model = build_linear()
    linear_model.fit(X_train, y_train)

    print("[train] Training MLP (residual)...")
    if scaler_y is None:
        raise ValueError("scaler_y required for MLP")

    mlp_model = build_mlp_optuna(X_train, y_train, scaler_y, cfg)

    return {
        "linear": linear_model,
        "mlp": mlp_model
    }