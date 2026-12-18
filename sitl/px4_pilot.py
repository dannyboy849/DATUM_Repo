"""
sitl/px4_pilot.py

scripted pilot for the px4 x500 in offboard attitude mode, through the same three inputs the controllers use:
collective thrust (0..1) and roll / pitch angle commands [deg], heading held. profile, mirroring the vtol flights:
    takeoff (climb, then accelerate onto the first leg while still climbing) -> id hover -> waypoint legs at random
    speeds and altitudes (with id hovers between them) -> return to home -> decelerate, descend, land, motors off.
the identification segments add state-independent steps on all three inputs, so the regression sees input
effects that are not just the feedback law (closed-loop identification bias otherwise).
"""
import math

G = 9.80665
TILT_MAX = 25.0           # roll / pitch command limit [deg]


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class QuadPilot:
    """call step(state) at 10 hz of sim time; state keys from px4_common.state_dict; yaw_hold in rad"""

    def __init__(self, waypoints, alts, speeds, rng, yaw_hold, id_hover_s=40.0, id_every=2, excite=1.0):
        self.wps, self.alts, self.speeds, self.rng = list(waypoints), list(alts), list(speeds), rng
        self.psi, self.id_hover_s, self.id_every, self.excite = yaw_hold, float(id_hover_s), int(id_every), excite
        self.phase, self.i_wp, self.t_phase = "spinup", 0, 0.0
        self.takeoff_alt, self.climb_rate = rng.uniform(15, 30), rng.uniform(1.5, 3.0)
        self.th_hover, self.th_i = 0.71, 0.0
        self.prbs, self.prbs_until, self.dither, self.t = (0.0, 0.0, 0.0), 0.0, [0.0, 0.0, 0.0], 0.0
        self.land_t, self.done = 0.0, False
        self.after_id = "cruise"

    # ── low level: velocity / climb targets -> thrust and attitude commands ──
    def _cmd(self, s, vn_t, ve_t, climb_t, amax=4.0):
        an = clip(1.2 * (vn_t - s["vn"]), -amax, amax)
        ae = clip(1.2 * (ve_t - s["ve"]), -amax, amax)
        c, sn = math.cos(self.psi), math.sin(self.psi)
        a_fwd, a_rt = an * c + ae * sn, -an * sn + ae * c                   # heading frame
        pitch = -math.degrees(math.atan2(a_fwd, G))
        roll = math.degrees(math.atan2(a_rt, G))
        ez = climb_t - s["climb"]
        self.th_i = clip(self.th_i + 0.004 * ez, -0.15, 0.15)            # slow hover-thrust trim
        tilt = math.cos(math.radians(s["roll"])) * math.cos(math.radians(s["pitch"]))
        thrust = (self.th_hover + self.th_i) * (1 + 0.25 * ez) / max(tilt, 0.7)
        return {"thrust": clip(thrust, 0.05, 1.0), "roll": clip(roll, -TILT_MAX, TILT_MAX),
                "pitch": clip(pitch, -TILT_MAX, TILT_MAX)}

    def _goto(self, s, n_t, e_t, v_max, a_dec=1.5):
        dn, de = n_t - s["n"], e_t - s["e"]
        d = math.hypot(dn, de)
        v = min(v_max, math.sqrt(2 * a_dec * d), 0.8 * d + 0.2)           # brake into the point
        return (v * dn / d, v * de / d, d) if d > 1e-3 else (0.0, 0.0, d)

    def _climb_to(self, s, alt_t, up=3.0, down=2.0):
        return clip(0.6 * (alt_t - s["alt"]), -down, up)

    def _excite(self, cmd, scale):
        """random steps held 1-3 s (prbs-like) on thrust / roll / pitch"""
        if self.t >= self.prbs_until:
            self.prbs = (self.rng.choice([-1, 1]) * self.rng.uniform(0.03, 0.08),
                         self.rng.choice([-1, 1]) * self.rng.uniform(2, 6),
                         self.rng.choice([-1, 1]) * self.rng.uniform(2, 6))
            self.prbs_until = self.t + self.rng.uniform(1.0, 3.0)
        cmd["thrust"] = clip(cmd["thrust"] + scale * self.prbs[0], 0.05, 1.0)
        cmd["roll"] = clip(cmd["roll"] + scale * self.prbs[1], -TILT_MAX, TILT_MAX)
        cmd["pitch"] = clip(cmd["pitch"] + scale * self.prbs[2], -TILT_MAX, TILT_MAX)
        return cmd

    def _dither(self, cmd):
        if self.rng.random() < 0.05:
            k = self.rng.randrange(3)
            self.dither[k] = self.rng.uniform(-1, 1) * (0.02 if k == 0 else 1.5) * self.excite
        cmd["thrust"] = clip(cmd["thrust"] + self.dither[0], 0.05, 1.0)
        cmd["roll"] = clip(cmd["roll"] + self.dither[1], -TILT_MAX, TILT_MAX)
        cmd["pitch"] = clip(cmd["pitch"] + self.dither[2], -TILT_MAX, TILT_MAX)
        return cmd

    def _set(self, phase):
        self.phase, self.t_phase = phase, 0.0

    def step(self, s, dt=0.1):
        self.t += dt; self.t_phase += dt
        if self.phase == "spinup":                                       # props up to idle on the ground
            if self.t_phase > 2.0:
                self._set("takeoff")
            return {"thrust": 0.1, "roll": 0.0, "pitch": 0.0}

        if self.phase == "takeoff":                                      # climb; accelerate once clear of the ground
            climb_t = self._climb_to(s, self.takeoff_alt, up=self.climb_rate)
            vn = ve = 0.0
            if s["alt"] > 5.0 and self.wps:
                vn, ve, _ = self._goto(s, *self.wps[0], v_max=self.speeds[0])
            cmd = self._cmd(s, vn, ve, climb_t)
            if abs(s["alt"] - self.takeoff_alt) < 1.0 and self.t_phase > 8.0:
                self.hold = (s["n"], s["e"], s["alt"]); self.after_id = "cruise"; self._set("id_hover")
            return self._dither(cmd)

        if self.phase == "id_hover":                                     # position hold + input steps
            n_t, e_t, a_t = self.hold
            vn, ve, _ = self._goto(s, n_t, e_t, 3.0)
            cmd = self._excite(self._cmd(s, vn, ve, self._climb_to(s, a_t)), 1.0)
            if self.t_phase > self.id_hover_s:
                self._set(self.after_id)
            return cmd

        if self.phase == "cruise":
            n_t, e_t = self.wps[self.i_wp]
            vn, ve, d = self._goto(s, n_t, e_t, self.speeds[self.i_wp], a_dec=self.rng.uniform(1.0, 2.5))
            cmd = self._cmd(s, vn, ve, self._climb_to(s, self.alts[self.i_wp]))
            if d < 3.0:
                self.i_wp += 1
                if self.i_wp >= len(self.wps):
                    self._set("descent"); self.hold = (0.0, 0.0, s["alt"])
                elif self.id_every and self.i_wp % self.id_every == 0:
                    self.hold = (s["n"], s["e"], s["alt"]); self.after_id = "cruise"; self._set("id_hover")
            return self._dither(cmd)

        if self.phase == "descent":                                      # over home: fast, then slow near the ground
            vn, ve, _ = self._goto(s, 0.0, 0.0, 2.0)
            rate = 1.5 if s["alt"] > 4.0 else 0.5
            cmd = self._cmd(s, vn, ve, -rate)
            if s["alt"] < 0.3 and abs(s["climb"]) < 0.2:
                self.land_t += dt
            else:
                self.land_t = 0.0
            if self.land_t > 1.0:
                self._set("off")
            return cmd

        if self.phase == "off":                                          # motors off, then the flight ends
            if self.t_phase > 2.0:
                self.done = True
            return {"thrust": 0.0, "roll": 0.0, "pitch": 0.0}
        raise RuntimeError(self.phase)
