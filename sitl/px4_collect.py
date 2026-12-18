"""
sitl/px4_collect.py

flies the px4 x500 (gazebo, headless) with the scripted quad pilot (sitl/px4_pilot.py) in offboard attitude mode
and logs each flight at 10 hz of sim time in the real-log csv format. controller inputs:
    thrust_cmd (0..1), att_des_roll / att_des_pitch [deg]; RCOU_1..4 are the logged motor outputs (1000..2000).
each flight has its own legs, speeds and seed, so flight 1 and flight 2 play the roles of the two real logs.

usage:  python3 sitl/px4_collect.py --flights 2 --speed 4
output: data/processed/PX4_QUAD_f1.csv, PX4_QUAD_f2.csv (+ .json sidecar with the wind)
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from px4_common import Link, Logger, Offboard, launch_px4, state_dict, stop_px4, wait_ready  # noqa: E402
from px4_pilot import QuadPilot  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data/processed"


def legs(rng, n_legs):
    """random waypoints within ~250 m of home, an altitude and a speed per leg, last leg back over home"""
    wps, alts, spd = [], [], []
    for _ in range(n_legs):
        r, b = rng.uniform(60, 250), rng.uniform(0, 2 * math.pi)
        wps.append((r * math.cos(b), r * math.sin(b)))
        alts.append(rng.uniform(15, 50)); spd.append(rng.uniform(3, 12))
    wps.append((0.0, 0.0)); alts.append(rng.uniform(15, 25)); spd.append(rng.uniform(4, 8))
    return wps, alts, spd


def fly(idx, a):
    rng = random.Random(a.seed + idx)
    work = Path(a.workdir) / f"flight{idx}"
    proc = launch_px4(work, speed=a.speed)
    link = None
    try:
        link = Link()
        print(f"[flight {idx}] waiting for estimator...", flush=True)
        if not wait_ready(link):
            raise RuntimeError("px4 estimator never got a position")
        ob = Offboard(link)
        wps, alts, spd = legs(rng, a.legs)
        pilot = QuadPilot(wps, alts, spd, rng, yaw_hold=ob.yaw, id_hover_s=a.id_hover)
        ob.engage()
        log, cmd, last_phase = Logger(), {"thrust": 0.1, "roll": 0.0, "pitch": 0.0}, None
        t_wall = time.time()
        while not pilot.done:
            if time.time() - t_wall > a.timeout:
                raise RuntimeError(f"timeout in phase {pilot.phase}")
            msg = link.recv(0.5)
            if msg is None:
                continue
            if msg.get_type() == "STATUSTEXT":
                print(f"[flight {idx}] {msg.text.strip()}", flush=True)
            row = log.feed(link, msg, {**cmd, "yaw": ob.yaw})
            if row is None:
                continue
            cmd = pilot.step(state_dict(link.last, log.home))
            ob.send(cmd["thrust"], cmd["roll"], cmd["pitch"])
            row.update({"thrust_cmd": cmd["thrust"], "thrust_pwm": 1000.0 + 1000.0 * cmd["thrust"],
                        "att_des_roll": cmd["roll"], "att_des_pitch": cmd["pitch"]})
            if pilot.phase != last_phase:
                print(f"[flight {idx}] t={row['time_ms']:6.1f}s  {pilot.phase:<9} alt {row['bar_alt']:5.1f} m  "
                      f"speed {row['h_speed']:4.1f} m/s", flush=True)
                last_phase = pilot.phase
        path = OUT / f"PX4_QUAD_f{idx}{a.out_suffix}.csv"
        log.to_csv(path)
        path.with_suffix(".json").write_text(json.dumps({"wind_spd": 0.0, "wind_dir": 0.0, "seed": a.seed + idx}))
        print(f"[flight {idx}] {len(log.rows)} rows ({len(log.rows) / 600:.1f} min) -> {path}", flush=True)
    finally:
        if link is not None:
            link.close()
        stop_px4(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, default=2)
    ap.add_argument("--only", type=int, default=None, help="fly just this flight index")
    ap.add_argument("--legs", type=int, default=10)
    ap.add_argument("--id-hover", type=float, default=40.0, help="length of each identification hover [s]")
    ap.add_argument("--speed", type=float, default=4.0, help="sim speed factor")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=3600.0, help="wall-clock limit per flight [s]")
    ap.add_argument("--workdir", default="sitl/px4_work")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    for i in ([a.only] if a.only else range(1, a.flights + 1)):
        fly(i, a)


if __name__ == "__main__":
    main()
