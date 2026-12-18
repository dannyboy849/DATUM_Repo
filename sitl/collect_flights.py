"""
sitl/collect_flights.py

flies the sitl quadplane with the scripted pilot (sitl/pilot.py) in QSTABILIZE + manual forward throttle and
logs each flight at 10 hz in the real-log csv format. the controller inputs are the four stick commands:
    RCOU_1 = pusher stick, RCOU_2..5 = lift collective stick (so lift_collective = the stick),
    att_des_roll / att_des_pitch = the commanded angle targets.
each flight has its own circuit, wind and seed, so flight 1 and flight 2 play the roles of the two real logs.

usage:  ~/venv-ardupilot/bin/python sitl/collect_flights.py --flights 2 --speedup 5
output: data/processed/SITL_VTOL_f1.csv, SITL_VTOL_f2.csv
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot import Pilot
from sitl_common import (
    SITL_PARAMS,
    Actuator,
    TelemetryLogger,
    arm,
    connect,
    launch_sitl,
    set_mode,
    state_dict,
    wait_ready,
)

OUT = Path(__file__).resolve().parents[1] / "data/processed"


def circuit(rng, laps):
    """waypoints (north, east) of a rotated rectangle flown `laps` times, with an altitude per waypoint"""
    side, width, h = rng.uniform(900, 1400), rng.uniform(500, 800), math.radians(rng.uniform(0, 360))
    corners = [(side, 0), (side, width), (0, width), (-200, 0)]
    wps, alts = [], []
    for _ in range(laps):
        for f, l in corners:
            wps.append((f * math.cos(h) - l * math.sin(h), f * math.sin(h) + l * math.cos(h)))
            alts.append(rng.uniform(70, 180))
    wps.append((0.0, 0.0)); alts.append(60.0)          # last leg back over home on the wing
    return wps, alts


def fly(idx, args):
    rng = random.Random(args.seed + idx)
    wind_spd, wind_dir = rng.uniform(3, 9), rng.uniform(0, 360)
    work = Path(args.workdir) / f"flight{idx}"
    proc = launch_sitl(work, speedup=args.speedup, extra_params={
        **SITL_PARAMS, "SIM_WIND_SPD": f"{wind_spd:.2f}", "SIM_WIND_DIR": f"{wind_dir:.1f}", "SIM_WIND_TURB": "0.5"})
    try:
        m = connect()
        print(f"[flight {idx}] wind {wind_spd:.1f} m/s from {wind_dir:.0f} deg; waiting for ekf...", flush=True)
        if not wait_ready(m):
            raise RuntimeError("ekf never started using gps")
        wps, alts = circuit(rng, args.laps)
        pilot = Pilot(wps, alts, rng, id_cycles=args.id_cycles)
        act = Actuator(m)
        act.send(1000, 1000, 0.0, 0.0)
        arm(m, force=True)
        log, t_start, last_phase = TelemetryLogger(wind=(wind_spd, wind_dir)), time.time(), None
        while time.time() - t_start < args.timeout and not pilot.done:
            msg = m.recv_match(blocking=True, timeout=2)
            if msg is None:
                continue
            if msg.get_type() == "STATUSTEXT":
                print(f"[flight {idx}] {msg.text}", flush=True)
            row = log.feed(msg)
            if row is None:
                continue
            cmd = pilot.step(state_dict(log.last, log.home))
            act.send(cmd["fwd"], cmd["lift"], cmd["roll"], cmd["pitch"])
            row.update({"RCOU_1": cmd["fwd"], "RCOU_2": cmd["lift"], "RCOU_3": cmd["lift"], "RCOU_4": cmd["lift"],
                        "RCOU_5": cmd["lift"], "att_des_roll": cmd["roll"], "att_des_pitch": cmd["pitch"]})
            if pilot.phase != last_phase:
                print(f"[flight {idx}] t={len(log.rows) / 10:6.1f} s  phase {pilot.phase}  mode {act.mode}  alt {row['bar_alt']:.0f} m",
                      flush=True)
                last_phase = pilot.phase
        out = OUT / f"SITL_VTOL_f{idx}{args.out_suffix}.csv"
        log.to_csv(out)
        out.with_suffix(".json").write_text(json.dumps({"wind_spd": wind_spd, "wind_dir": wind_dir, "seed": args.seed + idx}))
        print(f"[flight {idx}] {len(log.rows):,} rows ({len(log.rows) / 600:.1f} min) -> {out}", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, default=2)
    ap.add_argument("--laps", type=int, default=6)
    ap.add_argument("--speedup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=3600, help="wall-clock seconds per flight")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent / "run"))
    ap.add_argument("--only", type=int, default=None, help="fly only this flight index (e.g. re-fly flight 1 longer)")
    ap.add_argument("--id-cycles", type=int, default=0, help="identification hover segments + re-transitions (training flights)")
    ap.add_argument("--out-suffix", default="", help="suffix for the output file name")
    a = ap.parse_args()
    for i in ([a.only] if a.only else range(1, a.flights + 1)):
        fly(i, a)


if __name__ == "__main__":
    main()
