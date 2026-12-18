"""
src/simulation/px4_plant.py

px4 sitl (gazebo x500) as the evaluation plant for the quadrotor: rigid-body physics with the real px4 attitude
controller in the loop, sharing nothing with the learned models. same interface as the surrogate plant:
    x_next = plant(x, u)      u = [thrust pwm (1000..2000), roll target, pitch target]
    plant.reset()             restart px4, fly to the test's start state (sped up), then switch to real time
from the hand-over on gazebo runs in real time, so a controller that solves slowly sees a stale state, as it
would onboard. the state is returned in the same convention as src/data/prepare.py.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sitl"))
from px4_common import Link, Offboard, launch_px4, set_real_time_factor, state_dict, stop_px4, \
    wait_ready  # noqa: E402
from px4_pilot import QuadPilot  # noqa: E402

GZ_PY = "/usr/lib/python3/dist-packages"           # gz transport bindings live in the system python
MASS = 2.0                                          # x500 [kg]


class GzWind:
    """wind as the extra drag force it causes, applied to the airframe through gazebo (the x500 model has no wind).
    same model as the vtol scenarios (src/simulation/wind_model.py): a = cd (|v| v - |v - w| (v - w)), zero in calm
    air, so the flights the controllers were trained on are unchanged."""

    def __init__(self, cd, model="x500_0", world="default"):
        if GZ_PY not in sys.path:
            sys.path.append(GZ_PY)
        from gz.msgs10.entity_pb2 import Entity
        from gz.msgs10.entity_wrench_pb2 import EntityWrench
        from gz.transport13 import Node
        self.cd, self.Entity, self.EntityWrench = float(cd), Entity, EntityWrench
        self.node = Node()
        # persistent wrenches on a link add up and clearing by name is unreliable, so only the change from the
        # force already applied is published; the first messages of a new publisher can be lost, hence the wait
        self.pub = self.node.advertise(f"/world/{world}/wrench/persistent", EntityWrench)
        self.link = f"{model}::base_link"
        self.force, self.applied = (0.0, 0.0), (0.0, 0.0)
        time.sleep(1.0)

    def _entity(self, msg):
        msg.name, msg.type = self.link, self.Entity.LINK
        return msg

    def apply(self, vn, ve, wn, we):
        """horizontal force [N] in ned from ground velocity (vn, ve) and wind velocity (wn, we)"""
        s0 = math.hypot(vn, ve)
        rn, re = vn - wn, ve - we
        s1 = math.hypot(rn, re)
        fn = MASS * self.cd * (s0 * vn - s1 * rn)
        fe = MASS * self.cd * (s0 * ve - s1 * re)
        m = self.EntityWrench(); self._entity(m.entity)
        m.wrench.force.x, m.wrench.force.y = fe - self.applied[1], fn - self.applied[0]   # gazebo world is enu
        self.pub.publish(m)
        self.force = self.applied = (fn, fe)


class Px4Plant:
    def __init__(self, state_vars, dT=0.1, workdir="outputs/px4_run", wind=None, boot_speed=2.0, instance=0,
                 x0=None, added_wind=(0.0, 0.0, 0.0), gust_window=(180, 300), wind_cd=0.018):
        self.sv, self.dT, self.workdir = list(state_vars), float(dT), Path(workdir).resolve()
        self.x0 = None if x0 is None else dict(zip(self.sv, np.asarray(x0, float)))   # start state of the test
        self.wind = wind or {"wind_spd": 0.0, "wind_dir": 0.0}
        self.boot_speed, self.instance = float(boot_speed), int(instance)
        self.proc = self.link = self.ob = None
        self.home, self.t_last, self.n_faults_handover = None, None, None
        # added wind (scenario): steady (north, east) [m/s] plus a north gust over control steps gust_window
        self.wind_steady = (float(added_wind[0]), float(added_wind[1]))
        self.wind_gust, self.gust_window = float(added_wind[2]), gust_window
        self.gz_wind = GzWind(wind_cd) if (any(self.wind_steady) or self.wind_gust) else None
        self.k, self.handed, self.wind_on, self.t_wind = 0, False, False, 0.0

    @classmethod
    def for_flight(cls, state_vars, csv_path, **kw):
        side = Path(csv_path).with_suffix(".json")
        wind = json.loads(side.read_text()) if side.exists() else None
        return cls(state_vars, wind=wind, **kw)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, attempts=3):
        """a simulator that reports a sensor fault before the hand-over is restarted (no controller has acted yet)"""
        for k in range(attempts):
            try:
                return self._reset_once()
            except RuntimeError as e:
                print(f"[px4] reset attempt {k + 1}/{attempts} failed: {e}")
                self.close()
        raise RuntimeError(f"px4: no clean start in {attempts} attempts")

    @staticmethod
    def _sim_faults(texts):
        """simulator faults only: arming checks ("Preflight Fail") fire on the ground after any landing, and a
        single sensor timeout is transient (px4 recovers); repeated timeouts mean the sim stalled"""
        texts = [t for t in texts if not t.startswith("Preflight")]
        timeouts = [t for t in texts if "TIMEOUT" in t]
        other = [t for t in texts if "TIMEOUT" not in t]
        return other + (timeouts if len(timeouts) >= 3 else [])

    def _check(self):
        bad = self._sim_faults(self.link.faults)
        if bad:
            raise RuntimeError(f"simulator fault: {bad[0]}")

    def _reset_once(self):
        self.close()
        self.proc = launch_px4(self.workdir, speed=self.boot_speed, instance=self.instance)
        self.link = Link(self.instance)
        if not wait_ready(self.link):
            raise RuntimeError("px4: estimator never got a position")
        self._check()
        x0 = self.x0 or {}
        yaw = math.atan2(x0["yaw_sin"], x0["yaw_cos"]) if "yaw_sin" in x0 else None
        self.ob = Offboard(self.link, yaw_hold=yaw)
        self.ob.engage()
        self.k, self.handed, self.wind_on, self.t_wind = 0, False, False, 0.0
        if self.gz_wind is not None:
            self.gz_wind.applied = (0.0, 0.0)          # a fresh simulator has no wrench on the airframe
        lp = self.link.last["LOCAL_POSITION_NED"]
        self.home, self.t_last = (lp.x, lp.y, lp.z), None
        if x0.get("bar_alt", 0.0) > 0.3:                       # airborne start: fly there first
            self._fly_to_start()
        else:                                                  # ground start: props at idle, as in the logs
            self.ob.send(0.1, 0.0, 0.0)
        self._check()
        if not set_real_time_factor(1.0):
            print("[px4] warning: could not switch gazebo to real time; the run stays sped up")
        self._pump()
        self.n_faults_handover = len(self.link.faults)
        self.handed = self.wind_on = True               # added wind starts with the controller, as in the vtol runs

    def _fly_to_start(self, timeout=180.0):
        """scripted pilot brings the quad to the start position, altitude and velocity, then hands over"""
        x0 = self.x0
        n0, e0, h0 = x0["north_pos"], x0["east_pos"], x0["bar_alt"]
        vn0, ve0, gs0 = x0["x_speed"], x0["y_speed"], math.hypot(x0["x_speed"], x0["y_speed"])
        pilot = QuadPilot([], [], [], random.Random(0), yaw_hold=self.ob.yaw)
        # moving start: line up 60 m (or 8 s) behind the start point on its velocity, then fly through it
        lead = min(60.0, 8.0 * gs0) if gs0 > 1.0 else 0.0
        pre = (n0 - lead * vn0 / max(gs0, 1e-6), e0 - lead * ve0 / max(gs0, 1e-6))
        stage, t0, t_next = ("pre" if lead else "hold"), time.time(), None
        while time.time() - t0 < timeout:
            t = self._pump()
            if t_next is not None and t < t_next:
                continue
            t_next = t + self.dT
            self._check()
            s = state_dict(self.link.last, self.home)
            climb_t = pilot._climb_to(s, h0, up=3.0, down=2.0)
            if stage == "pre":
                vn, ve, d = pilot._goto(s, *pre, v_max=10.0)
                if d < 3.0 and abs(s["alt"] - h0) < 1.0 and math.hypot(s["vn"], s["ve"]) < 1.0:
                    stage = "run"
            elif stage == "run":                               # constant velocity plus cross-track correction
                dn, de = n0 - s["n"], e0 - s["e"]
                along = (dn * vn0 + de * ve0) / gs0
                vn = vn0 + 0.5 * (dn - along * vn0 / gs0)
                ve = ve0 + 0.5 * (de - along * ve0 / gs0)
                if along < 0.5:
                    return
            else:
                vn, ve, d = pilot._goto(s, n0, e0, 4.0)
                if d < 1.5 and abs(s["alt"] - h0) < max(0.3, 0.03 * h0) and s["gs"] < 0.5 and abs(s["climb"]) < 0.3:
                    return
            cmd = pilot._cmd(s, vn, ve, climb_t)
            self.ob.send(cmd["thrust"], cmd["roll"], cmd["pitch"])
        raise RuntimeError("px4: could not reach the start state")

    def close(self):
        self.wind_on = False
        if self.link is not None:
            n0 = self.n_faults_handover                         # None: no hand-over happened
            run_faults = [] if n0 is None else self._sim_faults(self.link.faults[n0:])
            if run_faults:                                     # the controller's run is suspect: keep a record
                print(f"[px4] WARNING: simulator faults after the hand-over: {run_faults}")
                with open(self.workdir / "faults_after_handover.txt", "a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {run_faults}\n")
            self.link.close()
        stop_px4(self.proc)
        self.proc = self.link = self.ob = self.n_faults_handover = None

    # ------------------------------------------------------------------ io
    def _pump(self, until=None, timeout=5.0):
        """read messages until the sim clock passes `until` [s]; returns the sim time"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            msg = self.link.recv(0.5)
            if msg is None or msg.get_type() != "ATTITUDE":
                continue
            t = msg.time_boot_ms / 1000.0
            self._update_wind(t)
            if until is None or t >= until:
                return t
        raise RuntimeError("px4: telemetry stopped")

    def wind_now(self):
        """added wind velocity (north, east) [m/s] at the current control step"""
        wn, we = self.wind_steady
        if self.handed and self.gust_window[0] <= self.k < self.gust_window[1]:
            wn += self.wind_gust
        return wn, we

    def _update_wind(self, t, period=0.05):
        if self.gz_wind is None or not self.wind_on or t < self.t_wind:
            return
        self.t_wind = t + period
        lp = self.link.last.get("LOCAL_POSITION_NED")
        if lp is not None:
            self.gz_wind.apply(lp.vx, lp.vy, *self.wind_now())

    def state(self):
        s = state_dict(self.link.last, self.home)
        yaw = math.radians(s["yaw"])
        vals = {"bar_alt": s["alt"], "bar_cr": s["climb"], "x_speed": s["vn"], "y_speed": s["ve"],
                "z_speed": s["vd"], "att_act_pitch": s["pitch"], "att_act_roll": s["roll"],
                "yaw_sin": math.sin(yaw), "yaw_cos": math.cos(yaw), "north_pos": s["n"], "east_pos": s["e"]}
        return np.array([vals[k] for k in self.sv], float)

    def __call__(self, x, u):
        u = np.asarray(u, float).ravel()
        self.ob.send((u[0] - 1000.0) / 1000.0, u[1], u[2])
        self.k += 1
        t_now = self.link.last["ATTITUDE"].time_boot_ms / 1000.0
        self.t_last = (self.t_last or t_now) + self.dT
        if t_now < self.t_last:
            self._pump(until=self.t_last)
        return self.state()

    def __del__(self):
        self.close()
