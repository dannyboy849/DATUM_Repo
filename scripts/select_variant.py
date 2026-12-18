"""
scripts/select_variant.py

model selection on the validation flight (flight 1): closed loop on flight 1's own takeoff and landing
(single_log split, surrogate plant), for DATUM and its candidate extensions. the variant chosen here is the one
evaluated once on flight 2; flight 2 is never used to choose.
uses the single-log models in outputs/validation/<condition>/ (copied from an earlier single-log run if present).

usage:  python3 scripts/select_variant.py            (~20 min with cached models)
output: outputs/validation/variants.csv and a console table
"""
import shutil
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
import DATUM  # noqa: E402
from src.evaluation.experiment_metrics import run_metrics  # noqa: E402

ROOT = Path("outputs/validation")
OLD = Path("outputs/run2_singlelog/experiments")      # single-log run with trained models, reused as the cache
SCENARIOS = [("logged_wind", {}), ("wind_10", {"mpc.wind_scenario": "synthetic", "mpc.wind_steady": 10.0,
                                              "mpc.wind_cross": 10.0 / 3.0, "mpc.wind_gust": 2.5})]


def main():
    warnings.filterwarnings("ignore")
    rows = []
    for man in ("takeoff", "landing"):
        for seed in (42, 43, 44):
            cname = f"{man}_s{seed}"
            run_dir = ROOT / cname
            if not run_dir.exists() and (OLD / cname).exists():
                shutil.copytree(OLD / cname, run_dir)
            over = {"model.split_mode": "single_log", "model.test_maneuver": man, "seed": seed,
                    "mpc.datum_variants": True, "mpc.datum_observer": False, "mpc.datum_uncertainty_weights": False,
                    "mpc.exact_reference": False, "mpc.make_plots": False}
            out = DATUM.main(overrides=over, run_dir=run_dir, scenarios=SCENARIOS)
            for sc, o in out.items():
                for r in run_metrics(o["results"], o["ref_traj"], o["state_vars"], o["dT"], o["u_min"], o["u_max"]):
                    rows.append({"maneuver": man, "seed": seed, "scenario": sc, **r})
            pd.DataFrame(rows).to_csv(ROOT / "variants.csv", index=False)
    df = pd.DataFrame(rows)
    keep = [c for c in df.controller.unique() if c.startswith("DATUM") or c in ("Offset-free MPC", "Uncertainty-Aware MPC")]
    t = df[df.controller.isin(keep)].pivot_table(index="controller", columns=["maneuver", "scenario"],
                                                  values="rmse_pos3d", aggfunc="mean").round(1)
    t["mean"] = t.mean(axis=1).round(1)
    print("\n3-d position error on the validation flight (m), mean over seeds\n")
    print(t.sort_values("mean").to_string())


if __name__ == "__main__":
    main()
