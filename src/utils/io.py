"""
src/utils/io.py
all of the file I/O: CSV loading, model/scaler persistence, metrics JSON
outputs: 
joblib (.pkl), ONNX (.onnx), MATLAB (.mat), TensorFlow SavedModel
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

# --------------------------------------------------
# ── csv ───────────────────────────────────────────
# --------------------------------------------------

def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    # export hygiene: padded header names, empty trailing columns, and summary rows (repeated header,
    # min / max / mean) appended after the data
    df.columns = [str(c).strip() for c in df.columns]
    df = df[[c for c in df.columns if not c.startswith("Unnamed")]]
    t = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    n0 = len(df)
    df = df[t.notna()].reset_index(drop=True)
    for c in df.columns:
        if c not in ("windDirection", "windStrength"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    print(f"[io] Loaded {len(df):,} rows from {path.name}" + (f" ({n0 - len(df)} non-data rows dropped)" if n0 > len(df) else ""))
    return df



# --------------------------------------------------
# ── saves models and scalers ──────────────────────
# --------------------------------------------------

def save_model(obj, path: str | Path, X_sample=None) -> None:
    """
    save a trained model or scaler

    saves a .pkl (joblib)
    if obj is sklearn MLPRegressor and X_sample is
    available, also saves:
      - .onnx   for Simulink / ONNX Runtime
      - .mat    for MATLAB / Simulink direct import

    parameters
    ----------
    obj      : fitted sklearn model or scaler
    path     : output path (.pkl extension)
    X_sample : float32 numpy array; one rep. input row
               for ONNX/MAT export. pass X_tr_s[:1]
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # save joblib 
    joblib.dump(obj, path)
    print(f"[io] Saved pkl  → {path}")


def _unwrap_mlp(obj):
    """
    returns the MLPRegressor whether obj is:
      - MLPRegressor directly
      - MultiOutputRegressor wrapping an MLPRegressor
      - anything else → returns None
    """
    if isinstance(obj, MLPRegressor):
        return obj
    if isinstance(obj, MultiOutputRegressor):  # noqa: SIM102
        # MultiOutputRegressor.estimators_ is a list of fitted estimators
        if hasattr(obj, 'estimators_') and obj.estimators_:
            inner = obj.estimators_[0]
            if isinstance(inner, MLPRegressor):
                return inner   # NOTE: single-output MLP — see MAT export note
    return None



# --------------------------------------------------
# ── load model ────────────────────────────────────
# --------------------------------------------------

def load_model(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    obj = joblib.load(path)
    print(f"[io] Loaded     ← {path}")
    return obj



# --------------------------------------------------
# ── saves JSON metrics ────────────────────────────
# --------------------------------------------------

def save_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _serialise(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
            return float(obj)
        raise TypeError(f"Not serialisable: {type(obj)}")

    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=_serialise)
    print(f"[io] Metrics saved → {path}")


def load_metrics(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def save_config(cfg, path: str | Path) -> None:
    def _ser(obj):
        if hasattr(obj, "__dict__"):
            return vars(obj)
        return str(obj)
    with open(path, "w") as f:
        json.dump(cfg, f, default=_ser, indent=2)
    print(f"[io] Config saved → {path}")