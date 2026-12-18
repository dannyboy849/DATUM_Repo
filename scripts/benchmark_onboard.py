"""
scripts/benchmark_onboard.py

solve-time benchmark on the target computer (e.g. jetson orin nano). reuses the trained models of one condition
(no retraining), runs the logged-wind closed loop for every controller, and records the time per control step.
the tracking numbers should match the desktop run; the timing is what this measures.

before running on a jetson:  sudo nvpmodel -m 0 && sudo jetson_clocks
usage:  python3 scripts/benchmark_onboard.py [--seed 42] [--maneuvers takeoff landing]
needs:  data/processed/VTOL_2026_v1.csv, v2.csv and outputs/experiments/<maneuver>_s<seed>/ copied from the desktop
output: outputs/onboard/timing_<host>.csv and a console table
"""
import argparse
import os
import platform
import socket
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
import DATUM


def platform_info():
    info = {"host": socket.gethostname(), "machine": platform.machine(), "cpus": os.cpu_count(),
            "python": platform.python_version()}
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                           if l.lower().startswith(("model name", "hardware")))
    except Exception:  # noqa: BLE001
        info["cpu"] = platform.processor()
    try:
        info["power_mode"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True,
                                            timeout=5).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        info["power_mode"] = "n/a"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--maneuvers", nargs="+", default=["takeoff", "landing"])
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    info = platform_info()
    print(f"[bench] {info}")
    rows = []
    for man in a.maneuvers:
        run_dir = Path("outputs/experiments") / f"{man}_s{a.seed}"
        if not (run_dir / "models").exists():
            raise SystemExit(f"missing trained models in {run_dir}; copy them from the desktop")
        over = {"model.test_maneuver": man, "seed": a.seed, "mpc.n_sim_steps": a.steps,
                "mpc.make_plots": False, "mpc.exact_reference": False}
        out = DATUM.main(overrides=over, run_dir=run_dir, scenarios=[("logged_wind", {})])
        res = out["logged_wind"]["results"]
        for name, r in res.items():
            st = np.asarray(r.get("solve_time_hist", []), float)
            if st.size == 0:
                continue
            rows.append({**info, "maneuver": man, "controller": name, "steps": st.size,
                         "mean_ms": st.mean(), "p95_ms": np.percentile(st, 95), "max_ms": st.max(),
                         "deadline_miss_pct": 100 * np.mean(st > 100.0)})
    df = pd.DataFrame(rows)
    out_dir = Path("outputs/onboard"); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"timing_{info['host']}.csv"
    df.to_csv(path, index=False)
    print("\nsolve time per control step (ms)\n")
    print(df.pivot_table(index="controller", columns="maneuver",
                         values=["mean_ms", "p95_ms", "deadline_miss_pct"]).round(1).to_string())
    print(f"\n[bench] -> {path}")


if __name__ == "__main__":
    main()
