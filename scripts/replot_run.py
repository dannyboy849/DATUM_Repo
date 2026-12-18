"""
scripts/replot_run.py

rebuilds the closed-loop paper figures of one finished run from its saved results, without re-running anything:
state tracking, 3-d trajectory, motor commands, energy, and solve time. ablation variants are left out.

usage:  python3 scripts/replot_run.py                       # vtol takeoff, seed 42 (the paper figures)
        python3 scripts/replot_run.py --run outputs/experiments/landing_s42/models/mpc_comparison_results.pkl
output: outputs/paper_figures/ (png in model_png/, copied up one level)
"""
import argparse
import os
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
from src.evaluation.comparison import _plot_computational_performance, generate_3d_position_plot  # noqa: E402
from src.utils.vehicle import VEHICLE_PROFILES  # noqa: E402
from src.visualization.energy_plots import _plot_energy_full  # noqa: E402
from src.visualization.mpc_comparison_plots import _plot_tracking  # noqa: E402
from src.visualization.risk_plots import _plot_motors  # noqa: E402

MAIN = ["LQR", "Linear MPC", "Uncertainty-Aware MPC", "Offset-free MPC", "Linear MPC + MLP", "GP-MPC", "DATUM"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/experiments/takeoff_s42/models/mpc_comparison_results.pkl")
    ap.add_argument("--vehicle", default="vtol", choices=list(VEHICLE_PROFILES))
    ap.add_argument("--out", default="outputs/paper_figures")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    d = joblib.load(a.run)
    res = {k: d["results"][k] for k in MAIN if k in d["results"]}
    sv, dT, Tsim, ref = d["state_vars"], float(d["dT"]), int(d["Tsim"]), d["ref_traj"]
    prof = VEHICLE_PROFILES[a.vehicle]
    out = Path(a.out)
    _plot_tracking(res, ref, sv, dT, Tsim, out)
    generate_3d_position_plot(res, ref, sv, dT, Tsim, out)
    _plot_motors(res, d["input_vars"], dT, Tsim, out, u_min=prof["u_min"], u_max=prof["u_max"])
    if any("energy_indep_wh_hist" in r or "power_indep_w" in r for r in res.values()):
        _plot_energy_full(res, dT, Tsim, d["battery_ah"], d["v_nominal"], out)
    _plot_computational_performance(res, dT, out)
    for f in (out / "model_png").glob("*.png"):          # flat copies next to the other paper figures
        shutil.copy(f, out / f.name)
    print(f"[replot] {len(res)} controllers from {a.run} -> {out}")


if __name__ == "__main__":
    main()
