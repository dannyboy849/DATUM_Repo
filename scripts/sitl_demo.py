"""
scripts/sitl_demo.py

one controller, one maneuver, flown against live ArduPilot SITL, for recording a demo video with a ground station.
reuses the models trained by `experiments.py --sitl` (outputs/experiments_sitl/<maneuver>_s<seed>/), so nothing
retrains. pauses after SITL boots so QGroundControl can connect to TCP 127.0.0.1:5762 before the flight starts.

usage:  python3 scripts/sitl_demo.py                       # DATUM, landing, seed 42
        python3 scripts/sitl_demo.py --maneuver takeoff --controller "Linear MPC"
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
import DATUM  # noqa: E402
from experiments import SITL_OVERRIDES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maneuver", default="landing", choices=["takeoff", "landing"])
    ap.add_argument("--controller", default="DATUM")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pause", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    run_dir = Path("outputs/experiments_sitl") / f"{a.maneuver}_s{a.seed}"
    if not (run_dir / "models").exists():
        raise SystemExit(f"no trained sitl models in {run_dir}; run `python3 experiments.py --sitl` first")
    if not a.no_pause:
        os.environ["DATUM_SITL_PAUSE"] = "1"
    over = {**SITL_OVERRIDES, "model.test_maneuver": a.maneuver, "seed": a.seed, "mpc.make_plots": False,
            "mpc.exact_reference": False, "mpc.only_controllers": [a.controller]}
    out = DATUM.main(overrides=over, run_dir=run_dir, scenarios=[("demo", {})])
    from src.evaluation.experiment_metrics import run_metrics
    o = out["demo"]
    for r in run_metrics(o["results"], o["ref_traj"], o["state_vars"], o["dT"], o["u_min"], o["u_max"]):
        print(f"[demo] {r['controller']}: 3-d error {r['rmse_pos3d']:.1f} m, solve {r['solve_ms']:.0f} ms/step")


if __name__ == "__main__":
    main()
