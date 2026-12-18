"""
tests/test_export.py

an exported controller, rebuilt by src/control/export.py, must give the commands of the evaluated one. replays the
states of a saved closed loop and compares the commands step by step, and reports the solve times (run it on
the onboard computer to check it keeps up with the control period). needs an export run
(scripts/export_controller.py --run outputs/experiments_px4/takeoff_s42); skipped otherwise.
    python3 -m pytest tests/test_export.py        (or)        python3 tests/test_export.py [export dir]
"""
import contextlib
import io
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPORT = ROOT / "outputs/export/px4_takeoff_s42"


def replay(export_dir=EXPORT, label="DATUM", steps=None):
    from src.control.export import Controller
    d = joblib.load(export_dir / "models/mpc_comparison_results.pkl")
    r = d["results"][label]
    X, U = np.asarray(r["x_hist"], float), np.asarray(r["u_hist"], float)
    n = len(U) if steps is None else min(steps, len(U))
    with contextlib.redirect_stdout(io.StringIO()):
        ctrl = Controller.load(export_dir / "ctrl" / f"{label.replace(' ', '_')}.ctrl.pkl")
        ctrl.reset()
        x = np.asarray(ctrl.spec["x0"], float)
        err, ms = [], []
        for k in range(n):
            u = ctrl.step(x)
            ms.append(ctrl.last["solve_ms"])
            err.append(np.max(np.abs(u - U[k]) / np.maximum(np.asarray(ctrl.spec["u_hi"]) - ctrl.spec["u_lo"], 1e-9)))
            x = X[k]
    return np.asarray(err), np.asarray(ms), ctrl.dT


def test_exported_controller_matches_evaluation():
    import pytest
    if not (EXPORT / "ctrl").exists():
        pytest.skip("no export run")
    err, _, _ = replay(steps=100)
    assert err.max() < 1e-4, f"max command difference {err.max():.2e} of the input range"


if __name__ == "__main__":
    e, ms, dT = replay(Path(sys.argv[1]) if len(sys.argv) > 1 else EXPORT)
    print(f"{len(e)} steps: max |du| = {e.max():.2e} of the input range (mean {e.mean():.2e})")
    print(f"solve time (ms): median {np.median(ms):.1f}, 95th pct {np.percentile(ms, 95):.1f}, max {ms.max():.1f}; "
          f"{int(np.sum(ms > 1000 * dT))} of {len(ms)} over the {1000 * dT:.0f} ms control period")
