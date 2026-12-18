"""
scripts/plot_poster.py

poster figures (large fonts, 300 dpi) from the finished runs:
    poster_selection.png   1-s skill gain per state on the three platforms, selected states hatched
    poster_vtol_bars.png   real vtol: 3-d position rmse per controller, landing and takeoff (5 seeds)
    poster_px4_wind.png    px4 quadrotor: 3-d position rmse vs added wind, takeoff and landing (3 seeds)
    poster_px4_3d.png      px4 quadrotor takeoff in 10 m/s added wind (seed 43), 3-d trajectories

usage:  python3 scripts/plot_poster.py
output: outputs/poster/
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
from scripts.plot_cross_platform import GAIN_MIN, PLATFORMS, STATES, gate_runs  # noqa: E402
from src.visualization.common import CONTROLLER_COLORS  # noqa: E402

OUT = Path("outputs/poster")
plt.rcParams.update({"font.size": 16, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False})

# display name, line style, marker: identity never rests on color alone (offset-free/uncertainty-aware fail cvd)
CTRL = {"LQR": ("LQR", ":", "s"), "Linear MPC": ("Linear MPC", "--", "v"),
        "Uncertainty-Aware MPC": ("Uncert.-aware MPC", "-.", "^"), "Offset-free MPC": ("Offset-free MPC", "-", "D"),
        "GP-MPC": ("GP-MPC", (0, (5, 1, 1, 1)), "P"), "Linear MPC + MLP": ("Dense residual", (0, (1, 1)), "x"),
        "DATUM": ("DATUM", "-", "o")}
ORDER = ["LQR", "Linear MPC", "Uncertainty-Aware MPC", "Offset-free MPC", "GP-MPC", "Linear MPC + MLP", "DATUM"]


def rmse_table(root, maneuver, scenario):
    # controller -> {seed: 3-d position rmse} from the per-run metrics
    out = defaultdict(dict)
    for f in Path(root, "metrics").glob(f"{maneuver}_s*__{scenario}.json"):
        for r in json.loads(f.read_text())["rows"]:
            if r.get("condition", "main") == "main":
                out[r["controller"]][r["seed"]] = r["rmse_pos3d"]
    return out


def ci95(v):
    v = np.asarray(v, float)
    return 0.0 if len(v) < 2 else stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"  wrote {OUT / name}")


def selection():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w, x = 0.27, np.arange(len(STATES))
    names = ["VTOL (real logs)", "Quadplane (ArduPilot SITL)", "Quadrotor (PX4 SITL)"]
    for j, ((root, _), label) in enumerate(zip(PLATFORMS, names)):
        runs = gate_runs(root)
        g = np.array([[r[s]["gain"] for s, _ in STATES] for r in runs])
        sel = np.array([[bool(r[s]["selected"]) for s, _ in STATES] for r in runs]).mean(0) > 0.5
        bars = ax.bar(x + (j - 1) * w, np.clip(g.mean(0), -0.5, None), w * 0.92, label=label, color=f"C{j}",
                      edgecolor="white", linewidth=1.0)
        for b, s, raw in zip(bars, sel, g.mean(0)):
            if s:
                b.set_hatch("//")
                b.set_edgecolor("k")
            if raw < -0.5:                                   # quadrotor attitude/heading run far below: clipped
                ax.text(b.get_x() + b.get_width() / 2, -0.47, f"{raw:.1f}", ha="center", va="bottom",
                        fontsize=11, rotation=90, color="w")
    ax.axhline(GAIN_MIN, color="k", ls="--", lw=1.2)
    ax.text(len(STATES) - 0.45, GAIN_MIN + 0.025, "selection threshold", ha="right", fontsize=13)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [t for _, t in STATES], fontsize=19)
    ax.set_ylabel("1-s skill gain from learning")
    ax.set_ylim(-0.5, 0.7)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.text(0.01, 0.97, "hatched = selected", transform=ax.transAxes, va="top", fontsize=13)
    save(fig, "poster_selection.png")


def vtol_bars():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, man in zip(axes, ["landing", "takeoff"]):
        t = rmse_table("outputs/experiments", man, "logged_wind")
        names = [c for c in ORDER if c in t]
        m = [np.mean(list(t[c].values())) for c in names]
        e = [ci95(list(t[c].values())) for c in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, m, xerr=e, height=0.7, color=[CONTROLLER_COLORS[c] for c in names],
                edgecolor=["k" if c == "DATUM" else "white" for c in names], linewidth=1.5,
                error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "0.3"})
        for yi, mi, ei in zip(y, m, e):
            ax.text(mi + ei + 0.02 * max(m), yi, f"{mi:.1f}", va="center", fontsize=14)
        ax.set_yticks(y, [CTRL[c][0] for c in names])
        for lbl in ax.get_yticklabels():
            if lbl.get_text() == "DATUM":
                lbl.set_fontweight("bold")
        ax.set_xlabel("3-D position RMSE (m)")
        ax.set_title(f"Real VTOL {man}", fontweight="bold")
        ax.set_xlim(0, max(np.add(m, e)) * 1.18)
        ax.grid(axis="x", alpha=0.25)
    axes[1].set_yticklabels([])
    fig.text(0.5, -0.03, "mean ± 95% CI over 5 training seeds, unseen flight 2", ha="center", fontsize=13)
    fig.tight_layout()
    save(fig, "poster_vtol_bars.png")


def px4_wind():
    winds = [0, 5, 10]
    show = ["LQR", "Linear MPC", "Uncertainty-Aware MPC", "GP-MPC", "Offset-free MPC", "DATUM"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, man in zip(axes, ["takeoff", "landing"]):
        tabs = [rmse_table("outputs/experiments_px4", man, f"wind_{w}") for w in winds]
        for c in show:
            m = [np.mean(list(tb[c].values())) for tb in tabs]
            e = [ci95(list(tb[c].values())) for tb in tabs]
            name, ls, mk = CTRL[c]
            ax.errorbar(winds, m, yerr=e, color=CONTROLLER_COLORS[c], ls=ls, marker=mk, ms=9,
                        lw=3.2 if c == "DATUM" else 1.8, capsize=3, label=name, zorder=5 if c == "DATUM" else 3)
        ax.set_xticks(winds, [f"{w} m/s" for w in winds])
        ax.set_xlabel("Added wind (unknown to controllers)")
        ax.set_title(f"PX4 quadrotor {man}", fontweight="bold")
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("3-D position RMSE (m)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.text(0.5, -0.03, "mean ± 95% CI over 3 seeds; dense residual off-scale; at 15 m/s every controller "
             "hits the tilt limit", ha="center", fontsize=12)
    fig.tight_layout()
    save(fig, "poster_px4_wind.png")


def px4_3d(run="outputs/experiments_px4/takeoff_s43/models/mpc_comparison_results__wind_10.pkl"):
    d = joblib.load(run)
    sv, ref, T = d["state_vars"], np.asarray(d["ref_traj"], float), int(d["Tsim"])
    ix, iy, iz = (sv.index(s) for s in ("north_pos", "east_pos", "bar_alt"))
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(ref[:T, ix], ref[:T, iy], ref[:T, iz], "k--", lw=2.2, label="Reference")
    ref_n = ref[:T, [ix, iy, iz]]
    for c in ["Linear MPC", "GP-MPC", "Linear MPC + MLP", "Offset-free MPC", "DATUM"]:
        X = np.asarray(d["results"][c]["x_hist"], float)[:T]
        e = np.sqrt(np.mean(np.sum((X[:, [ix, iy, iz]] - ref_n[:len(X)]) ** 2, 1)))
        name, ls, _ = CTRL[c]
        ax.plot(X[:, ix], X[:, iy], X[:, iz], color=CONTROLLER_COLORS[c], ls=ls,
                lw=3.2 if c == "DATUM" else 1.8, label=f"{name} ({e:.1f} m)", zorder=5 if c == "DATUM" else 3)
    ax.scatter(*ref[0, [ix, iy, iz]], s=90, c="k", marker="o")
    ax.set_xlabel("North (m)", labelpad=12)
    ax.set_ylabel("East (m)", labelpad=12)
    ax.set_zlabel("Altitude (m)", labelpad=8)
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect(None, zoom=0.88)                   # keeps the altitude label inside the canvas
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=14, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    ax.set_title("PX4 quadrotor takeoff, 10 m/s added wind", fontweight="bold", pad=0)
    save(fig, "poster_px4_3d.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    selection()
    vtol_bars()
    px4_wind()
    px4_3d()
