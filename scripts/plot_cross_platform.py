"""
scripts/plot_cross_platform.py

paper figures across the three evaluation platforms (real vtol logs, ardupilot quadplane sitl, px4 quadrotor sitl):
    selection_gain.pdf   1-s skill gain of the probe network per state, mean over runs, selected states marked
    px4_landing.pdf      px4 landing (seed 42): altitude and horizontal position error against time

usage:  python3 scripts/plot_cross_platform.py
output: outputs/paper_figures/
"""
import json
import os
from pathlib import Path

import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
sys.path.insert(0, ".")
OUT = Path("outputs/paper_figures")
PLATFORMS = [("outputs/experiments", "VTOL, real logs"), ("outputs/experiments_sitl", "Quadplane, ArduPilot SITL"),
             ("outputs/experiments_px4", "Quadrotor, PX4 SITL")]
STATES = [("bar_alt", r"$h$"), ("bar_cr", r"$\dot h$"), ("x_speed", r"$v_N$"), ("y_speed", r"$v_E$"),
          ("z_speed", r"$v_D$"), ("att_act_pitch", r"$\theta$"), ("att_act_roll", r"$\phi$"),
          ("yaw", r"$\psi$"), ("north_pos", r"$p_N$"), ("east_pos", r"$p_E$")]
GAIN_MIN = 0.10


def gate_runs(root):
    files = [f for f in Path(root).glob("*_s*/logs/gate_table_multistep.json")
             if f.parts[-3].split("_")[0] in ("takeoff", "landing")]
    return [json.loads(f.read_text()) for f in files]


def selection_gain():
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    w = 0.26
    x = np.arange(len(STATES))
    for j, (root, label) in enumerate(PLATFORMS):
        runs = gate_runs(root)
        if not runs:
            continue
        gain = lambda r, s: (r["yaw_sin"]["gain"] + r["yaw_cos"]["gain"]) / 2 if s == "yaw" else r[s]["gain"]
        g = np.array([[gain(r, s) for s, _ in STATES] for r in runs])
        sel = np.array([[bool(r["yaw_cos" if s == "yaw" else s]["selected"]) for s, _ in STATES]
                        for r in runs]).mean(0) > 0.5
        mean = np.clip(g.mean(0), -0.5, None)                 # pitch/roll on the quadrotor go far below: clipped
        bars = ax.bar(x + (j - 1) * w, mean, w, label=f"{label} ({len(runs)} runs)", color=f"C{j}",
                      edgecolor="k", linewidth=0.4)
        for b, s, raw in zip(bars, sel, g.mean(0)):
            if s:
                b.set_hatch("///")
            if raw < -0.5:
                ax.text(b.get_x() + b.get_width() / 2, -0.48, f"{raw:.1f}", ha="center", va="bottom",
                        fontsize=6, rotation=90, color="w")
    ax.axhline(GAIN_MIN, color="k", ls="--", lw=0.8)
    ax.text(len(STATES) - 0.5, GAIN_MIN + 0.02, r"$g_{\min}$", ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [t for _, t in STATES])
    ax.set_ylabel("1-s skill gain")
    ax.set_ylim(-0.5, 0.7)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"selection_gain.{ext}", dpi=200)
    print(f"  wrote {OUT / 'selection_gain.pdf'}")


def px4_landing(run="outputs/experiments_px4/landing_s42/models/mpc_comparison_results__logged_wind.pkl"):  # calm air, as in tab:sim
    if not Path(run).exists():
        return
    d = joblib.load(run)
    sv, dT, ref = d["state_vars"], float(d.get("dT", 0.1)), np.asarray(d["ref_traj"], float)
    ia, iN, iE = sv.index("bar_alt"), sv.index("north_pos"), sv.index("east_pos")
    from src.visualization.common import CONTROLLER_COLORS       # same controller colours as every other figure
    show = [("Linear MPC", "Linear MPC"), ("Offset-free MPC", "Offset-free MPC"),
            ("Linear MPC + MLP", "Dense-residual MPC"), ("DATUM", "DATUM")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for name, label in show:
        if name not in d["results"]:
            continue
        c = CONTROLLER_COLORS[name]
        X = np.asarray(d["results"][name]["x_hist"], float)
        n = min(len(X), len(ref)); t = np.arange(n) * dT
        a1.plot(t, X[:n, ia], color=c, lw=1.6 if name == "DATUM" else 0.9, label=label)
        a2.plot(t, np.hypot(X[:n, iN] - ref[:n, iN], X[:n, iE] - ref[:n, iE]), color=c,
                lw=1.6 if name == "DATUM" else 0.9)
    n = min(len(ref), len(np.asarray(d["results"]["DATUM"]["x_hist"]))); t = np.arange(n) * dT
    a1.plot(t, ref[:n, ia], "k--", lw=0.8, label="Reference")
    a1.set_xlabel("Time (s)"); a1.set_ylabel("Altitude (m)"); a1.set_ylim(bottom=-1)
    a2.set_xlabel("Time (s)"); a2.set_ylabel("Horizontal error (m)"); a2.set_ylim(0, 6)
    a1.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"px4_landing.{ext}", dpi=200)
    print(f"  wrote {OUT / 'px4_landing.pdf'}")


def horizon_skill_compact(csv="outputs/experiments/horizon_skill_summary.csv", maneuver="takeoff", h=1.0):
    """1-s open-loop skill on the flight-2 maneuver per state and model, mean +- std over seeds (fig. 4)"""
    from src.visualization.common import CONTROLLER_COLORS
    d = pd.read_csv(csv, header=[0, 1], index_col=[0, 1, 2]).loc[maneuver]
    models = [("Nominal linear", "Nominal", "Linear MPC"), ("Linear + dense MLP", "Dense residual", "Linear MPC + MLP"),
              ("GP residual", "GP residual", "GP-MPC"), ("DATUM", "DATUM", "DATUM")]
    states = [s for s in STATES if s[0] not in ("north_pos", "east_pos")]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    w = 0.2
    x = np.arange(len(states))
    for j, (key, label, ckey) in enumerate(models):
        m, sd = [], []
        for s, _ in states:
            parts = ["yaw_sin", "yaw_cos"] if s == "yaw" else [s]         # heading: mean of sin and cos
            rows = [d.loc[(p, h)] for p in parts]
            m.append(np.mean([r[(f"{key}_skill", "mean")] for r in rows]))
            sd.append(np.mean([r[(f"{key}_skill", "std")] for r in rows]))
        ax.bar(x + (j - 1.5) * w, m, w, yerr=np.nan_to_num(sd), color=CONTROLLER_COLORS[ckey], label=label,
               edgecolor="k", linewidth=0.4, error_kw={"lw": 0.6, "capsize": 1.5})
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [t for _, t in states])
    ax.set_ylabel(f"{h:g}-s skill")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"horizon_skill.{ext}", dpi=300)
    print(f"  wrote {OUT / 'horizon_skill.pdf'}")


def vtol_altitude(root="outputs/experiments", seed=42):
    """height above ground of the aircraft-derived evaluation, takeoff and landing (fig. 5 companion)"""
    from src.visualization.common import CONTROLLER_COLORS
    show = [("LQR", "LQR", "-"), ("Linear MPC", "Linear MPC", "-"), ("Offset-free MPC", "Offset-free MPC", "-"),
            ("Dense + observer + weights", "Dense + observer + weights", "--"), ("DATUM", "DATUM", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
    for ax, man in zip(axes, ("takeoff", "landing")):
        run = Path(root) / f"{man}_s{seed}/models/mpc_comparison_results__logged_wind.pkl"
        if not run.exists():
            continue
        d = joblib.load(run)
        sv, dT, ref = d["state_vars"], float(d.get("dT", 0.1)), np.asarray(d["ref_traj"], float)
        ia = sv.index("bar_alt")
        g = d["results"]["DATUM"]["ground_alt"]
        for name, label, ls in show:
            if name not in d["results"]:
                continue
            X = np.asarray(d["results"][name]["x_hist"], float)
            n = min(len(X), len(ref)); t = np.arange(n) * dT
            ax.plot(t, X[:n, ia] - g, color=CONTROLLER_COLORS.get(name, "#9467bd"), ls=ls,
                    lw=1.6 if name == "DATUM" else 1.0, label=label)
        n = min(len(ref), len(np.asarray(d["results"]["DATUM"]["x_hist"]))); t = np.arange(n) * dT
        ax.plot(t, ref[:n, ia] - g, "k--", lw=0.9, label="Reference")
        ax.axhspan(-5, 0, color="0.85", lw=0)                 # ground
        ax.axhline(0, color="k", lw=0.6)
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.05 * top, top); ax.set_xlim(0, t[-1])
        ax.set_xlabel("Time (s)"); ax.set_title(man.capitalize(), fontsize=9)
    axes[0].set_ylabel("Height above ground (m)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"vtol_altitude.{ext}", dpi=200, bbox_inches="tight")
    print(f"  wrote {OUT / 'vtol_altitude.pdf'}")


def vtol_3d(root="outputs/experiments", man="takeoff", seed=46):   # seed closest to datum's mean
    """3-d path on the aircraft takeoff (main configuration), height above ground, with the reference"""
    from src.visualization.common import CONTROLLER_COLORS
    d = joblib.load(Path(root) / f"{man}_s{seed}/models/mpc_comparison_results__logged_wind.pkl")
    sv, ref = d["state_vars"], np.asarray(d["ref_traj"], float)
    iN, iE, ia = sv.index("north_pos"), sv.index("east_pos"), sv.index("bar_alt")
    g = d["results"]["DATUM"]["ground_alt"]
    show = [("LQR", "LQR"), ("Linear MPC", "Linear MPC"), ("Offset-free MPC", "Offset-free MPC"),
            ("Dense + observer + weights", "Dense + observer + weights"), ("DATUM", "DATUM")]
    fig = plt.figure(figsize=(7.0, 4.2))
    ax = fig.add_subplot(projection="3d")
    n = min(len(ref), len(np.asarray(d["results"]["DATUM"]["x_hist"])))
    ax.plot(ref[:n, iE], ref[:n, iN], ref[:n, ia] - g, "k--", lw=1.0, label="Reference")
    for name, label in show:
        if name not in d["results"]:
            continue
        X = np.asarray(d["results"][name]["x_hist"], float)[:n]
        ax.plot(X[:, iE], X[:, iN], X[:, ia] - g, color=CONTROLLER_COLORS.get(name, "#9467bd"),
                lw=1.8 if name == "DATUM" else 1.0, ls="--" if name.startswith("Dense") else "-", label=label)
    ax.scatter(*ref[0, [iE, iN]], ref[0, ia] - g, color="k", s=12)
    ax.set_xlabel("East (m)", fontsize=8); ax.set_ylabel("North (m)", fontsize=8)
    ax.set_zlabel("Height (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=22, azim=-60)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"vtol_3d_{man}.{ext}", dpi=300, bbox_inches="tight")
    print(f"  wrote {OUT / f'vtol_3d_{man}.pdf'}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    selection_gain()
    px4_landing()
    vtol_altitude()
    horizon_skill_compact()
    vtol_3d()
