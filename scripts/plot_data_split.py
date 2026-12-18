"""
scripts/plot_data_split.py

paper figure of the data split (Section 07): altitude and lift-motor activity of both flights, with the controller
pool (flight 1), the test maneuvers and the plant blocks (flight 2) shaded. same preparation and split as DATUM.py.

usage:  python3 scripts/plot_data_split.py
output: outputs/paper_figures/transitions.png (and .pdf)
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
from src.data.prepare import prepare_mpc_data  # noqa: E402
from src.data.segments import lift_columns, make_cross_flight_split  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.io import load_csv  # noqa: E402
from src.utils.vehicle import apply_vehicle_to_cfg, select_vehicle  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config("base", "dataset", "model", "mpc")
    cfg = apply_vehicle_to_cfg(cfg, select_vehicle(cfg))
    root = Path(cfg.paths.data_processed)
    d1, _, _, _ = prepare_mpc_data(load_csv(root / cfg.dataset.train_file), cfg)
    d2, _, _, _ = prepare_mpc_data(load_csv(root / cfg.dataset.test_file), cfg)
    n1 = len(d1)
    df = pd.concat([d1, d2.reindex(columns=d1.columns)], ignore_index=True)
    splits = {m: make_cross_flight_split(df, n1, cfg, maneuver=m) for m in ("takeoff", "landing")}
    lift = df[lift_columns(cfg)].max(axis=1).to_numpy() > 1100
    dt = float(df["dT"].mean())

    c_pool, c_test, c_plant, c_lift = "#2F6FB0", "#C8501E", "#E8B48A", "#6B7484"
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharey=True)
    for ax, (lo, hi, title) in zip(axes, [(0, n1, "Flight 1: controller training data"),
                                          (n1, len(df), "Flight 2: test maneuvers and evaluation plant")]):
        t = (np.arange(lo, hi) - lo) * dt / 60.0
        alt = df["bar_alt"].to_numpy()[lo:hi]
        ax.plot(t, alt, color="#1B2433", lw=0.8, label="altitude")
        on = lift[lo:hi]
        ax.fill_between(t, 0, alt.max() * 1.05, where=on, color=c_lift, alpha=0.25, lw=0, label="lift motors active")
        if lo == 0:
            # controller pool as a bar under the trace: dark = every sample (lift phases), light = every 3rd (cruise)
            ctrl = np.sort(splits["takeoff"].ctrl)
            full = np.zeros(hi - lo, bool); part = np.zeros(hi - lo, bool)
            gaps = np.diff(ctrl)
            for a, b, g in zip(ctrl[:-1], ctrl[1:], gaps):
                (full if g == 1 else part)[a:b + 1] = True
            y0, y1 = -0.12 * alt.max(), -0.05 * alt.max()
            ax.fill_between(t, y0, y1, where=part, color=c_pool, alpha=0.35, lw=0, label="pool: every 3rd sample")
            ax.fill_between(t, y0, y1, where=full, color=c_pool, alpha=1.0, lw=0, label="pool: all samples")
        else:
            for m, sp in splits.items():
                pl = sp.plant - lo; te = sp.test - lo
                ax.axvspan(t[pl[0]], t[pl[-1]], color=c_plant, alpha=0.5, lw=0,
                           label="plant block" if m == "takeoff" else None)
                ax.axvspan(t[te[0]], t[te[-1]], color=c_test, alpha=0.6, lw=0,
                           label="test maneuver" if m == "takeoff" else None)
                ax.annotate(m, (t[te[0]] if m == "takeoff" else t[te[-1]], 1.02), xycoords=("data", "axes fraction"),
                            fontsize=9, color=c_test, ha="left" if m == "takeoff" else "right")
        ax.set_title(title, fontsize=10, loc="left", pad=14)
        ax.set_ylabel("altitude (m)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    axes[-1].set_xlabel("time (min)")
    fig.tight_layout()
    out = Path("outputs/paper_figures"); out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"transitions.{ext}", dpi=200)
    print(f"-> {out / 'transitions.png'}")


if __name__ == "__main__":
    main()
