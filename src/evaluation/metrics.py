"""
src/evaluation/metrics.py

function metric helpers. has no side effects, no I/O

used by: src/evaluation/offline.py
"""

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

# --------------------------------------------------
# ── helpers ───────────────────────────────────────
# --------------------------------------------------

def wrap_yaw_errors(errors: np.ndarray) -> np.ndarray:
    """wrap yaw errors into (−180, +180]"""
    return (errors + 180) % 360 - 180



# --------------------------------------------------
# ── per-state regression metrics ──────────────────
# --------------------------------------------------

def per_state_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    state_name: str,
    thresholds: dict | None = None,
) -> dict:
    """
    compute rmse, R², and violation percentage for one state
    """

    errors = y_pred - y_true

    if "att_act_yaw" in state_name.lower() and "sin" not in state_name and "cos" not in state_name:
        errors = wrap_yaw_errors(errors)

    if thresholds is not None:
        threshold = thresholds.get(state_name, 2.0 * np.std(y_true))
    else:
        # safety envelope baseline
        std_val = np.std(y_true)
        threshold = 2.0 * std_val if std_val > 1e-4 else 0.1

    # if "yaw" in state_name.lower():
    #     errors = wrap_yaw_errors(errors)

    # if thresholds is not None:
    #     threshold = thresholds.get(state_name, 2.0 * np.std(y_true))
    # else:
    #     threshold = 2.0 * np.std(y_true)

    # safety evaluation
    exceeds_threshold = np.abs(errors) > threshold
    violation_pct = 100.0 * np.mean(exceeds_threshold)

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Violation_%": float(violation_pct),
    }


# --------------------------------------------------
# ── overall metrics ───────────────────────────────
# --------------------------------------------------

def overall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    multi-output overall rmse and R² (uniform average across outputs)
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def overall_r2_per_state(y_true: np.ndarray, y_pred: np.ndarray):
    """
    returns:
        mean R² across states
        list of per-state R² values
    """
    r2s = [r2_score(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])]
    return float(np.mean(r2s)), r2s


# --------------------------------------------------
# ── increment-based metrics  ──────────────────────
# --------------------------------------------------

def increment_nrmse(delta_true: np.ndarray, delta_pred: np.ndarray) -> np.ndarray:
    """per-state RMSE(delta) / std(delta_true); ~sqrt(1-R^2_delta). 1.0 == no better than predicting 'no change'"""
    delta_true = np.asarray(delta_true, float)
    err = np.sqrt(np.mean((delta_true - np.asarray(delta_pred, float)) ** 2, axis=0))
    sd = np.std(delta_true, axis=0)
    return err / np.where(sd > 1e-12, sd, 1.0)


def persistence_skill(x_true: np.ndarray, x_pred: np.ndarray, x_start: np.ndarray) -> np.ndarray:
    """per-state skill at an h-step horizon: 1 - RMSE(model) / RMSE(persistence). >0 beats 'stay put'.
    x_true/x_pred/x_start are (n_samples, n_states) at k+h, predicted k+h, and k."""
    em = np.sqrt(np.mean((np.asarray(x_true) - np.asarray(x_pred)) ** 2, axis=0))
    ep = np.sqrt(np.mean((np.asarray(x_true) - np.asarray(x_start)) ** 2, axis=0))
    return 1.0 - em / np.where(ep > 1e-12, ep, 1.0)