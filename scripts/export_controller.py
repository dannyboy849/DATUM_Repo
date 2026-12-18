"""
scripts/export_controller.py

exports the evaluated DATUM controller of one finished run for the onboard flight stack (~/VTOL/datum_ws), without
retraining and without touching the run: its models are copied to the export folder, which then runs the closed
loop once (DATUM only, learned surrogate plant) and saves ctrl/DATUM.ctrl.pkl (src/control/export.py). the replay
test checks that the exported controller gives the evaluated commands.

usage:  python3 scripts/export_controller.py --run outputs/experiments_px4/takeoff_s42 [--px4]
        python3 tests/test_export.py outputs/export/px4_takeoff_s42
output: outputs/export/<platform>_<run>/ctrl/DATUM.ctrl.pkl
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
import DATUM  # noqa: E402
from experiments import PX4_OVERRIDES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="finished run, e.g. outputs/experiments_px4/takeoff_s42")
    ap.add_argument("--px4", action="store_true", help="px4 quadrotor run (default: inferred from the path)")
    ap.add_argument("--controllers", nargs="+", default=["DATUM"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    maneuver, seed = run.name.split("_s")
    px4 = a.px4 or "px4" in str(run)
    out = Path(a.out or f"outputs/export/{'px4' if px4 else 'vtol'}_{run.name}")
    if (out / "models").exists():
        shutil.rmtree(out / "models")
    shutil.copytree(run / "models", out / "models", ignore=shutil.ignore_patterns("mpc_comparison_results*"))
    over = {"model.test_maneuver": maneuver, "seed": int(seed), **(PX4_OVERRIDES if px4 else {}),
            "mpc.plant": "surrogate", "mpc.only_controllers": a.controllers,
            "mpc.export_controllers": str(out / "ctrl")}
    DATUM.main(overrides=over, run_dir=out)
    sig_old = (run / "models/cache_signature.txt").read_text()
    if (out / "models/cache_signature.txt").read_text() != sig_old:
        print("[export] WARNING: the models were retrained; the export is not the evaluated controller")
    print(f"[export] done -> {out / 'ctrl'}; check with: python3 tests/test_export.py {out}")


if __name__ == "__main__":
    main()
