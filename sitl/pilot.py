"""
sitl/pilot.py

scripted pilot for the sitl quadplane in QSTABILIZE with manual forward throttle (rc option 209). it flies the
same profile as the real flights: hover climb -> transition -> cruise circuit -> back-transition -> hover
descent and landing, through the four stick channels that are also the controller inputs:
    pusher stick (rc9), lift collective stick (rc3), roll angle target (rc1), pitch angle target (rc2).
small random steps on every stick excite the dynamics for identification.
"""
import math
import random

ANGLE_MAX = 35.0          # Q_ANGLE_MAX [deg]: full stick deflection = +-35 deg target
HOVER = 1730              # lift stick that holds hover in sitl
IDLE = 1000               # lift motors off in wing-borne flight (fbwa)


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def angle_to_stick(deg):
    return 1500 + 500 * clip(deg / ANGLE_MAX, -1, 1)


def wrap180(a):
    return (a + 180) % 360 - 180


class Pilot:
    """call step(state) at 10 hz; state keys: n, e, alt, climb, vn, ve, gs, airspeed, yaw (deg)"""

    def __init__(self, waypoints, cruise_alt, rng, excite=0.04, cruise_speed=(20, 28), id_cycles=0, id_hover_s=60.0):
        self.wps, self.cruise_alt, self.rng = list(waypoints), list(cruise_alt), rng
        self.excite, self.cruise_speed = excite, cruise_speed
        # identification: hover segments with state-independent steps on lift / roll / pitch, and id_cycles extra
        # back-transition -> hover -> re-transition cycles during the cruise, so the lift effect is identifiable
        # (with only feedback-driven commands the regression learns "more lift -> descend")
        self.id_cycles, self.id_hover_s = int(id_cycles), float(id_hover_s)
        n = len(self.wps)
        self.cycle_ends = [round(n * (k + 1) / (self.id_cycles + 1)) for k in range(self.id_cycles)] if n else []
        self.reenter, self.hold, self.prbs, self.prbs_until = False, None, (0.0, 0.0, 0.0), 0.0
        self.phase, self.i_wp, self.t, self.t_phase = "climb", 0, 0.0, 0.0
        self.takeoff_alt = rng.uniform(30, 45)
        self.v_target = rng.uniform(*cruise_speed)
        self.lift_i, self.spd_i = 0.0, 0.0
        self.noise = [0.0, 0.0, 0.0, 0.0]
        self.done = False

    def _perturb(self):
        # hold a random offset for 1-4 s on each channel (fraction of the stick range / angle range)
        if self.rng.random() < 0.05:
            k = self.rng.randrange(4)
            self.noise[k] = self.rng.uniform(-1, 1) * self.excite

    def _hold_position(self, s, n_t, e_t, vmax=4.0):
        """roll/pitch targets that fly the hover toward (n_t, e_t)"""
        vn_t = clip(0.3 * (n_t - s["n"]), -vmax, vmax)
        ve_t = clip(0.3 * (e_t - s["e"]), -vmax, vmax)
        an, ae = 2.0 * (vn_t - s["vn"]), 2.0 * (ve_t - s["ve"])          # deg per m/s of error
        y = math.radians(s["yaw"])
        fwd, lat = an * math.cos(y) + ae * math.sin(y), -an * math.sin(y) + ae * math.cos(y)
        return clip(lat, -20, 20), clip(-fwd, -15, 20)                 # roll, pitch (nose down = forward)

    def _lift_for_climb(self, s, climb_t):
        err = climb_t - s["climb"]
        self.lift_i = clip(self.lift_i + 4.0 * err * 0.1, -150, 150)
        return clip(HOVER + 60 * err + self.lift_i, 1000, 1950)

    def step(self, s):
        self.t += 0.1
        self.t_phase += 0.1
        self._perturb()
        roll = pitch = 0.0
        lift, fwd = HOVER, 1000

        if self.phase == "climb":
            roll, pitch = self._hold_position(s, 0.0, 0.0)
            lift = self._lift_for_climb(s, 2.5)
            if s["alt"] > self.takeoff_alt:
                self._next("id_hover" if self.id_cycles > 0 else "transition")

        elif self.phase == "id_hover":
            if self.hold is None:
                self.hold = (s["n"], s["e"], s["alt"])
            if self.t >= self.prbs_until:               # new independent step every 1-3 s
                sg = lambda: self.rng.choice((-1.0, 1.0))
                self.prbs = (sg() * self.rng.uniform(60, 150), sg() * self.rng.uniform(2, 6), sg() * self.rng.uniform(2, 6))
                self.prbs_until = self.t + self.rng.uniform(1.0, 3.0)
            roll, pitch = self._hold_position(s, self.hold[0], self.hold[1], vmax=2.0)
            roll, pitch = 0.5 * roll, 0.5 * pitch
            lift = HOVER + 25 * (0.15 * (self.hold[2] - s["alt"]) - s["climb"])      # weak altitude hold, no integral
            if s["alt"] > 15.0:
                lift, roll, pitch = lift + self.prbs[0], roll + self.prbs[1], pitch + self.prbs[2]
            if self.t_phase > self.id_hover_s:
                self.hold = None
                self._next("transition")

        elif self.phase == "transition":
            ramp = clip(self.t_phase / 8.0, 0, 1)
            fwd = 1000 + 850 * ramp
            share = clip(1 - (s["airspeed"] / 20.0) ** 2, 0, 1)       # lift hands over to the wing with speed
            lift = IDLE + (self._lift_for_climb(s, 1.0) - IDLE) * share
            roll, pitch = 0.0, 2.0
            if s["airspeed"] > 20.0 and ramp >= 1:
                self._next("cruise")

        elif self.phase == "cruise":
            n_t, e_t = self.wps[self.i_wp]
            brg = math.degrees(math.atan2(e_t - s["e"], n_t - s["n"]))
            roll = clip(1.0 * wrap180(brg - s["yaw"]), -30, 30)
            alt_t = self.cruise_alt[self.i_wp]
            pitch = clip(0.10 * (alt_t - s["alt"]) - 1.0 * s["climb"] + 2.0, -8, 12)
            err = self.v_target - s["airspeed"]
            self.spd_i = clip(self.spd_i + 3.0 * err * 0.1, -200, 200)
            fwd = clip(1650 + 40 * err + self.spd_i, 1100, 2000)
            lift = IDLE
            if math.hypot(n_t - s["n"], e_t - s["e"]) < 60:
                self.i_wp += 1
                self.v_target = self.rng.uniform(*self.cruise_speed)
                if self.i_wp in self.cycle_ends:
                    self.reenter = True
                    self._next("back_transition")
                elif self.i_wp >= len(self.wps):
                    self.reenter = False
                    self._next("back_transition")

        elif self.phase == "back_transition":
            fwd = 1000
            roll, pitch = 0.0, 6.0                                         # nose up to bleed speed
            share = clip(1 - (s["airspeed"] / 18.0) ** 2, 0, 1)
            lift = IDLE + (self._lift_for_climb(s, 0.0) - IDLE) * share
            if s["airspeed"] < 10.0 or s["gs"] < 4.0:
                self._next("id_hover" if self.reenter else "approach")

        elif self.phase == "approach":
            roll, pitch = self._hold_position(s, 0.0, 0.0, vmax=6.0)
            lift = self._lift_for_climb(s, -3.0 if s["alt"] > 30 else -2.0 if s["alt"] > 20 else -1.0 if s["alt"] > 4 else -0.4)
            if s["alt"] < 0.3 and math.hypot(s["n"], s["e"]) < 20:
                self._next("touchdown")

        elif self.phase == "touchdown":
            lift, roll, pitch = 1000, 0.0, 0.0
            if self.t_phase > 3:
                self.done = True

        n = self.noise
        cmd = {"fwd": clip(fwd + 1000 * n[0], 1000, 2000) if fwd > 1000 else 1000,
               "lift": clip(lift + 1000 * n[1], 1000, 2000) if lift > IDLE + 1 else 1000,
               "roll": clip(roll + 0.5 * ANGLE_MAX * n[2], -25, 25),
               "pitch": clip(pitch + 0.3 * ANGLE_MAX * n[3], -15, 20)}
        return cmd

    def _next(self, phase):
        self.phase, self.t_phase = phase, 0.0
        self.lift_i = self.spd_i = 0.0
