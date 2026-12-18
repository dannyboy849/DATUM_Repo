"""
src/simulation/sitl_plant.py

ardupilot sitl as the evaluation plant: a physics simulation of a quadplane with the real autopilot code in the
loop, sharing nothing with the learned models. same interface as the surrogate plant:
    x_next = plant(x, u)      u = [pusher, lift collective, roll target, pitch target]
    plant.reset()             restart sitl, arm on the ground (takeoff) and hand over
the simulator runs in real time, so a controller that solves slowly sees a stale state, as it would onboard.
the state is returned in the same convention as src/data/prepare.py.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sitl"))
from sitl_common import SITL_PARAMS, Actuator, arm, connect, launch_sitl, set_params, state_dict, \
    wait_ready  # noqa: E402

R_EARTH = 6378137.0


class SitlPlant:
    def __init__(self, state_vars, dT=0.1, workdir="outputs/sitl_run", wind=None, boot_speedup=10, instance=0,
                 x0=None):
        self.sv, self.dT, self.workdir = list(state_vars), float(dT), Path(workdir).resolve()
        self.x0 = None if x0 is None else dict(zip(self.sv, np.asarray(x0, float)))   # start state of the test
        self.wind = wind or {"wind_spd": 0.0, "wind_dir": 0.0}
        self.boot_speedup, self.instance = int(boot_speedup), int(instance)
        self.proc = self.m = self.act = None
        self.home = None
        self.t_last = None
        self.last = {}

    @classmethod
    def for_flight(cls, state_vars, csv_path, **kw):
        side = Path(csv_path).with_suffix(".json")
        wind = json.loads(side.read_text()) if side.exists() else None
        return cls(state_vars, wind=wind, **kw)

    # ------------------------------------------------------------------ lifecycle
    def reset(self):
        self.close()
        params = {**SITL_PARAMS, "SIM_WIND_SPD": self.wind["wind_spd"], "SIM_WIND_DIR": self.wind["wind_dir"],
                  "SIM_WIND_TURB": 0.5}
        self.proc = launch_sitl(self.workdir, speedup=self.boot_speedup, instance=self.instance, extra_params=params)
        self.m = connect(self.instance)
        if not wait_ready(self.m, proc=self.proc):
            raise RuntimeError("sitl: ekf never started using gps")
        if os.environ.get("DATUM_SITL_PAUSE"):                  # demo recording: time to attach a ground station
            port = 5762 + 10 * self.instance
            # keep reading our own link while waiting, or its buffer fills and sitl stalls ("comms lost" in the gcs)
            import threading
            stop = threading.Event()
            def drain():
                while not stop.is_set():
                    self.m.recv_match(blocking=True, timeout=0.2)
            th = threading.Thread(target=drain, daemon=True); th.start()
            input(f"\n[sitl] up. Connect QGroundControl to TCP 127.0.0.1:{port}; when it shows the aircraft on the map\n"
                  f"       with a GPS fix, start recording, then press Enter ")
            stop.set(); th.join()
        self.act = Actuator(self.m)
        self.act.send(1000, 1000, 0.0, 0.0)
        arm(self.m, force=True)
        self.last, self.t_last, self.home = {}, None, None
        self._pump(until=None, min_msgs=("GLOBAL_POSITION_INT", "VFR_HUD", "ATTITUDE"))
        self.state()                                             # fixes home at the arming point
        if self.x0 is not None and self.x0.get("bar_alt", 0.0) > 0.3:     # airborne start: fly there first
            self._fly_to_start()
        set_params(self.m, {"SIM_SPEEDUP": 1})                  # real time from the hand-over on
        self._pump(until=None)

    def _fly_to_start(self, timeout=900.0):
        """scripted pilot (sitl/pilot.py) brings the aircraft to the test's start state, then hands over"""
        import random
        from pilot import Pilot
        x0 = self.x0
        n0, e0, h0 = x0["north_pos"], x0["east_pos"], x0["bar_alt"]
        gs0 = math.hypot(x0["x_speed"], x0["y_speed"])
        psi = math.atan2(x0["yaw_sin"], x0["yaw_cos"])
        if gs0 > 12.0:     # wing-borne start: approach line ending at the start point on its heading
            wps = [(n0 - 1500 * math.cos(psi), e0 - 1500 * math.sin(psi)), (n0, e0)]
            pilot = Pilot(wps, [h0, h0], random.Random(0), excite=0.0, cruise_speed=(gs0, gs0))
        else:              # hover start: climb and hold over the start point
            pilot = Pilot([], [], random.Random(0), excite=0.0)
            pilot.takeoff_alt, pilot.phase = 1e9, "climb"
        t_next, t0, t_alt = None, time.time(), None
        while time.time() - t0 < timeout:
            t = self._pump()
            if t_next is not None and t < t_next:
                continue
            t_next = t + self.dT
            s = state_dict(self.last, self.home)
            if gs0 > 12.0:
                if pilot.phase == "cruise" and pilot.i_wp >= 1 and math.hypot(s["n"] - n0, s["e"] - e0) < 80:
                    return
                cmd = pilot.step(s)
            else:
                roll, pitch = pilot._hold_position(s, n0, e0)
                cmd = {"fwd": 1000, "lift": pilot._lift_for_climb(s, max(-2.0, min(2.5, 0.4 * (h0 - s["alt"])))),
                       "roll": roll, "pitch": pitch}
                at_alt = abs(s["alt"] - h0) < max(0.3, 0.05 * h0)
                dist = math.hypot(s["n"] - n0, s["e"] - e0)
                t_alt = t if (at_alt and t_alt is None) else (t_alt if at_alt else None)
                if at_alt and dist < 6 and s["gs"] < 1.5:
                    return
                if t_alt is not None and t - t_alt > 60.0:          # wind keeps it moving: hand over, best effort
                    print(f"[sitl] hand-over after 60 s at altitude: {dist:.1f} m from the start point, gs {s['gs']:.1f} m/s")
                    return
            self.act.send(cmd["fwd"], cmd["lift"], cmd["roll"], cmd["pitch"])
        raise RuntimeError("sitl: could not reach the start state")

    def close(self):
        if self.act is not None:
            print(f"[sitl] mode switches during the run: {self.act.switches}")
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = self.m = self.act = None

    # ------------------------------------------------------------------ io
    def _pump(self, until=None, min_msgs=(), timeout=5.0):
        """read messages until the sim clock passes `until` [s] (and the listed messages have arrived)"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            msg = self.m.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            self.last[msg.get_type()] = msg
            if msg.get_type() != "ATTITUDE" or not all(k in self.last for k in min_msgs):
                continue
            t = msg.time_boot_ms / 1000.0
            if until is None or t >= until:
                return t
        raise RuntimeError("sitl: telemetry stopped")

    def state(self):
        s = state_dict(self.last, self.home)
        if self.home is None:
            g = self.last["GLOBAL_POSITION_INT"]
            self.home = (g.lat / 1e7, g.lon / 1e7)
            s = state_dict(self.last, self.home)
        yaw = math.radians(s["yaw"])
        vals = {"bar_alt": s["alt"], "bar_cr": s["climb"], "x_speed": s["vn"], "y_speed": s["ve"],
                "z_speed": self.last["GLOBAL_POSITION_INT"].vz / 100.0, "att_act_pitch": s["pitch"],
                "att_act_roll": s["roll"], "yaw_sin": math.sin(yaw), "yaw_cos": math.cos(yaw),
                "north_pos": s["n"], "east_pos": s["e"]}
        return np.array([vals[k] for k in self.sv], float)

    def __call__(self, x, u):
        u = np.asarray(u, float).ravel()
        self.act.send(u[0], u[1], u[2], u[3])
        t_now = self.last["ATTITUDE"].time_boot_ms / 1000.0
        self.t_last = (self.t_last or t_now) + self.dT
        if t_now < self.t_last:
            self._pump(until=self.t_last)
        return self.state()

    def __del__(self):
        self.close()
