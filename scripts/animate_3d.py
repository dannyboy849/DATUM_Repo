"""
scripts/animate_3d.py

animation of the closed-loop 3-d trajectories against the logged reference, for the portfolio and a paper video.
reads the saved results of one run (outputs/experiments/<maneuver>_s<seed>/models/mpc_comparison_results__logged_wind.pkl).
mp4 needs ffmpeg (sudo apt install ffmpeg); gif needs nothing extra.

usage (repo root):
    python3 scripts/animate_3d.py                                   # takeoff, seed 42, 3 controllers, mp4
    python3 scripts/animate_3d.py --maneuver landing --speed 2 --gif
    python3 scripts/animate_3d.py --controllers DATUM "Linear MPC" LQR --seconds 30
    python3 scripts/animate_3d.py --root outputs/experiments_sitl         # ardupilot quadplane sitl
output: outputs/videos/<platform>_<maneuver>_s<seed>.mp4 (or .gif)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

from src.visualization.common import CONTROLLER_COLORS  # noqa: E402

LABEL = {"Linear MPC + MLP": "Dense neural MPC", "DATUM": "DATUM (ours)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maneuver", default="takeoff", choices=["takeoff", "landing"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--controllers", nargs="+", default=["DATUM", "Linear MPC", "Linear MPC + MLP"])
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed (2 = twice real time)")
    ap.add_argument("--seconds", type=float, default=None, help="only the first N seconds of the run")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--gif", action="store_true", help="write a gif instead of an mp4")
    ap.add_argument("--root", default="outputs/experiments", help="experiment folder (outputs/experiments_sitl, _px4)")
    ap.add_argument("--run", default=None, help="results pkl (default: the seed/maneuver run)")
    a = ap.parse_args()

    pkl = Path(a.run) if a.run else Path(f"{a.root}/{a.maneuver}_s{a.seed}/models/mpc_comparison_results__logged_wind.pkl")
    if not pkl.exists():
        raise SystemExit(f"no saved run at {pkl}; run experiments.py or DATUM.py for this maneuver first")
    data = joblib.load(pkl)
    sv, dT = data["state_vars"], float(data.get("dT", 0.1))
    T = int(data["Tsim"]) if a.seconds is None else min(int(data["Tsim"]), int(a.seconds / dT))
    ref = np.asarray(data["ref_traj"], float)[:T]
    names = [c for c in a.controllers if c in data["results"]]
    missing = set(a.controllers) - set(names)
    if missing:
        print(f"[anim] not in this run, skipped: {sorted(missing)}; available: {list(data['results'])}")
    X = {n: np.asarray(data["results"][n]["x_hist"], float)[:T] for n in names}

    ix, iy, iz = (sv.index(k) for k in ("north_pos", "east_pos", "bar_alt"))
    allpts = np.vstack([ref[:, [ix, iy, iz]]] + [x[:, [ix, iy, iz]] for x in X.values()])
    lo, hi = np.percentile(allpts, 1, axis=0), np.percentile(allpts, 99, axis=0)
    pad = 0.08 * (hi - lo).max()

    plt.rcParams.update({"font.size": 11})
    fig = plt.figure(figsize=(9, 6.5), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(ref[:, ix], ref[:, iy], ref[:, iz], "--", color="#555555", lw=1.4, label="Logged flight (reference)")
    lines, dots = {}, {}
    for n in names:
        c = CONTROLLER_COLORS.get(n, "#1f77b4")
        lines[n], = ax.plot([], [], [], color=c, lw=2.4 if n == "DATUM" else 1.6, label=LABEL.get(n, n))
        dots[n], = ax.plot([], [], [], "o", color=c, ms=7)
    ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad); ax.set_zlim(max(lo[2] - pad, -5), hi[2] + pad)
    ax.set_xlabel("North (m)"); ax.set_ylabel("East (m)"); ax.set_zlabel("Altitude (m)")
    vehicle = {"experiments_sitl": "Quadplane (ArduPilot SITL)", "experiments_px4": "Quadrotor (PX4 SITL)"}.get(Path(a.root).name, "VTOL")
    ax.set_title(f"{vehicle} {a.maneuver} on an unseen flight: closed loop", fontsize=13)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    clock = ax.text2D(0.98, 0.02, "", transform=ax.transAxes, ha="right", fontsize=10)

    step = max(1, int(round(a.speed / (dT * a.fps))))            # data samples per video frame
    frames = list(range(1, T, step)) + [T - 1]
    az0 = -60.0

    def update(k):
        for n, x in X.items():
            lines[n].set_data(x[:k, ix], x[:k, iy]); lines[n].set_3d_properties(x[:k, iz])
            dots[n].set_data([x[k, ix]], [x[k, iy]]); dots[n].set_3d_properties([x[k, iz]])
        ax.view_init(elev=22, azim=az0 + 40.0 * k / T)          # slow orbit
        clock.set_text(f"t = {k * dT:4.1f} s   ({a.speed:g}× speed)")
        return list(lines.values()) + list(dots.values()) + [clock]

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / a.fps, blit=False)
    out = Path("outputs/videos"); out.mkdir(parents=True, exist_ok=True)
    platform = {"experiments": "vtol", "experiments_sitl": "quadplane", "experiments_px4": "px4"}.get(Path(a.root).name, Path(a.root).name)
    path = out / f"{platform}_{a.maneuver}_s{a.seed}.{'gif' if a.gif else 'mp4'}"
    print(f"[anim] {len(frames)} frames ({len(frames) / a.fps:.1f} s of video) -> {path}")
    writer = PillowWriter(fps=a.fps) if a.gif else FFMpegWriter(fps=a.fps, bitrate=2400)
    ani.save(path, writer=writer)
    print(f"[anim] saved {path}")


if __name__ == "__main__":
    main()
