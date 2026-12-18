"""
sitl/sitl_common.py

ardupilot sitl helpers shared by the data collector and the closed-loop runner:
launch the quadplane sitl binary, connect over mavlink, set parameters, upload missions, and log the
telemetry at 10 hz in the same column format as the real flight logs (data/processed/VTOL_2026_v*.csv).

run with the ardupilot python env (it has pymavlink):  ~/venv-ardupilot/bin/python sitl/<script>.py
"""
import math
import os
import subprocess
import time
from pathlib import Path

from pymavlink import mavutil

ARDUPILOT = Path(os.environ.get("ARDUPILOT_DIR", Path.home() / "VTOL/Simulation/ardupilot"))
HOME = (-35.363261, 149.165230, 584.0, 120.0)      # lat, lon, alt msl, heading (ardupilot default sitl home)

# real-log channel layout: RCOU_1 pusher, RCOU_2..5 lift motors. sitl quadplane: servo3 throttle, servo5..8 motors
SERVO_MAP = {"RCOU_1": 3, "RCOU_2": 5, "RCOU_3": 6, "RCOU_4": 7, "RCOU_5": 8}

# the four controller inputs are applied as sticks, in the flight mode the real autopilot would use:
#   lift motors in use  -> QSTABILIZE: rc3 = lift collective, rc9 = pusher (manual forward throttle, option 209)
#   lift motors at idle -> FBWA:       rc3 = pusher, lift motors off (no q-assist), as in the real cruise data
# roll/pitch sticks are angle targets in both. no rc transmitter in sitl (failsafe off, no mode switch);
# limits match the real aircraft (roll 35 deg, pitch -15..25 deg).
SITL_PARAMS = {"THR_FAILSAFE": 0, "FLTMODE_CH": 0, "Q_THROTTLE_EXPO": 0, "RC9_OPTION": 209,
               "Q_FWD_MANTHR_MAX": 100, "Q_ANGLE_MAX": 3500, "ROLL_LIMIT_DEG": 35, "Q_ASSIST_SPEED": 0,
               "PTCH_LIM_MAX_DEG": 25, "PTCH_LIM_MIN_DEG": -15, "RC_OVERRIDE_TIME": 1}
ANGLE_MAX, PITCH_UP, PITCH_DN = 35.0, 25.0, 15.0
LIFT_OFF, LIFT_ON = 1100, 1200          # hysteresis on the lift command for the mode switch


class Actuator:
    """turns [pusher, lift, roll, pitch] into rc overrides and picks QSTABILIZE / FBWA from the lift command"""

    def __init__(self, m):
        self.m, self.mode, self.switches = m, None, 0

    def _ensure(self, mode):
        if mode != self.mode:
            set_mode(self.m, mode)
            self.switches += self.mode is not None
            self.mode = mode

    def send(self, fwd, lift, roll_deg, pitch_deg):
        wing = (self.mode == "FBWA" and lift < LIFT_ON) or (self.mode != "FBWA" and lift <= LIFT_OFF and fwd > 1300)
        self._ensure("FBWA" if wing else "QSTABILIZE")
        r = int(1500 + 500 * max(-1.0, min(1.0, roll_deg / ANGLE_MAX)))
        if wing:
            p = int(1500 + 500 * max(-1.0, min(1.0, pitch_deg / (PITCH_UP if pitch_deg > 0 else PITCH_DN))))
            ch3, ch9 = int(fwd), 1000
        else:
            p = int(1500 + 500 * max(-1.0, min(1.0, pitch_deg / ANGLE_MAX)))
            ch3, ch9 = int(lift), int(fwd)
        self.m.mav.rc_channels_override_send(self.m.target_system, self.m.target_component, r, p, ch3, 1500,
                                             0, 0, 0, 0, ch9, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def state_dict(last, home):
    """pilot / controller state from the latest messages: north/east [m] from home, alt, climb, velocities, yaw"""
    gpi, hud, att = last["GLOBAL_POSITION_INT"], last["VFR_HUD"], last["ATTITUDE"]
    lat, lon = gpi.lat / 1e7, gpi.lon / 1e7
    h = home or (lat, lon)
    return {"n": (lat - h[0]) * math.pi / 180 * 6378137.0,
            "e": (lon - h[1]) * math.pi / 180 * 6378137.0 * math.cos(math.radians(lat)),
            "alt": gpi.relative_alt / 1000.0, "climb": hud.climb, "vn": gpi.vx / 100.0, "ve": gpi.vy / 100.0,
            "gs": hud.groundspeed, "airspeed": hud.airspeed, "yaw": math.degrees(att.yaw),
            "roll": math.degrees(att.roll), "pitch": math.degrees(att.pitch)}


COLUMNS = ["time_ms", "lat", "long", "vps_alt", "home_dist", "x_speed", "y_speed", "z_speed", "h_speed",
           "att_des_yaw", "att_act_yaw", "att_des_pitch", "att_act_pitch", "att_des_roll", "att_act_roll",
           "bar_alt", "bar_pres", "bar_cr", "bar_temp", "gyr_z", "gyr_y", "gyr_x", "imu_z", "imu_y", "imu_x",
           "RCIN_3", "RCIN_8", "RCOU_1", "RCOU_2", "RCOU_3", "RCOU_4", "RCOU_5", "bat_volt", "bat_cur",
           "battery_charge", "vibe_x", "vibe_y", "vibe_z", "windDirection", "windSpeed", "windStrength"]


def launch_sitl(workdir, speedup=1, instance=0, extra_params=None):
    """start arduplane sitl with the quadplane model; returns the process (caller terminates it)"""
    workdir = Path(workdir).resolve(); workdir.mkdir(parents=True, exist_ok=True)     # sitl runs inside workdir
    defaults = [str(ARDUPILOT / "Tools/autotest/default_params/quadplane.parm")]
    if extra_params:
        p = workdir / "extra.parm"
        p.write_text("\n".join(f"{k} {v}" for k, v in extra_params.items()) + "\n")
        defaults.append(str(p))
    cmd = [str(ARDUPILOT / "build/sitl/bin/arduplane"), "-S", "--model", "quadplane", "--speedup", str(speedup),
           f"-I{instance}", "--home", ",".join(str(v) for v in HOME), "--defaults", ",".join(defaults), "-w"]
    log = open(workdir / "sitl_stdout.log", "w")
    proc = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
    time.sleep(3)
    if proc.poll() is not None:
        raise RuntimeError(f"sitl exited at start-up:\n{(workdir / 'sitl_stdout.log').read_text()[-800:]}")
    return proc


def connect(instance=0, timeout=60):
    m = mavutil.mavlink_connection(f"tcp:127.0.0.1:{5760 + 10 * instance}", source_system=255)
    m.wait_heartbeat(timeout=timeout)
    m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 50, 1)
    return m


def set_params(m, params, timeout=5):
    for k, v in params.items():
        m.mav.param_set_send(m.target_system, m.target_component, k.encode(), float(v),
                             mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
        t0 = time.time()
        while time.time() - t0 < timeout:
            msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            if msg is not None and msg.param_id.strip("\x00") == k:
                break


def wait_ready(m, timeout=180, proc=None):
    """wait until the ekf uses gps: the status text, or the ekf flags (absolute horizontal position) with a 3-d fix"""
    t0, fix = time.time(), False
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("sitl exited during start-up (see sitl_stdout.log in its work folder)")
        msg = m.recv_match(type=["GPS_RAW_INT", "STATUSTEXT", "EKF_STATUS_REPORT"], blocking=True, timeout=1)
        if msg is None:
            continue
        typ = msg.get_type()
        if typ == "GPS_RAW_INT":
            fix = msg.fix_type >= 3
        ready = (typ == "STATUSTEXT" and "IMU0 is using GPS" in msg.text) or \
                (typ == "EKF_STATUS_REPORT" and fix and (msg.flags & 16) and (msg.flags & 8))
        if ready:
            time.sleep(5)
            return True
    return False


def set_mode(m, name):
    m.set_mode(m.mode_mapping()[name])


def arm(m, force=False):
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                            0, 1, 21196 if force else 0, 0, 0, 0, 0, 0)
    m.motors_armed_wait()


def upload_mission(m, items):
    """items: list of (command, p1, p2, p3, p4, lat, lon, alt); item 0 is home"""
    m.waypoint_clear_all_send()
    m.mav.mission_count_send(m.target_system, m.target_component, len(items))
    for _ in range(len(items)):
        req = m.recv_match(type=["MISSION_REQUEST", "MISSION_REQUEST_INT"], blocking=True, timeout=10)
        if req is None:
            raise RuntimeError("mission upload timed out")
        c, p1, p2, p3, p4, lat, lon, alt = items[req.seq]
        m.mav.mission_item_int_send(
            m.target_system, m.target_component, req.seq, mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            c, 0, 1, p1, p2, p3, p4, int(lat * 1e7), int(lon * 1e7), alt)
    ack = m.recv_match(type="MISSION_ACK", blocking=True, timeout=10)
    if ack is None or ack.type != 0:
        raise RuntimeError(f"mission rejected: {ack}")


def offset(lat, lon, dn, de):
    """lat/lon of a point dn m north and de m east of (lat, lon)"""
    return lat + dn / 6378137.0 * 180 / math.pi, lon + de / (6378137.0 * math.cos(math.radians(lat))) * 180 / math.pi


def _compass(deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg % 360) + 22.5) // 45) % 8]


def _strength(v):
    return "Light" if v < 2 else "Moderate" if v < 5 else "Fresh" if v < 8 else "Strong" if v < 11 else "Gale"


class TelemetryLogger:
    """sample-and-hold of the latest mavlink messages, one row per 100 ms of sim time"""

    def __init__(self, dt=0.1, wind=None):
        self.dt, self.last, self.rows, self.t_next, self.t0, self.home = dt, {}, [], None, None, None
        self.wind = wind      # (speed, from-direction): the simulator's set wind, logged like a weather station

    def feed(self, msg):
        typ = msg.get_type()
        if typ == "SERVO_OUTPUT_RAW" and getattr(msg, "port", 0) != 0:
            return None
        self.last[typ] = msg
        if typ != "ATTITUDE":
            return None
        t = msg.time_boot_ms / 1000.0
        if self.t_next is None:
            if not all(k in self.last for k in ("GLOBAL_POSITION_INT", "VFR_HUD", "SERVO_OUTPUT_RAW")):
                return None
            self.t0, self.t_next = t, t
        if t + 1e-6 < self.t_next:
            return None
        self.t_next += self.dt
        row = self._row(t - self.t0)
        self.rows.append(row)
        return row

    def _get(self, typ, field, scale=1.0, default=0.0):
        msg = self.last.get(typ)
        return default if msg is None else getattr(msg, field) * scale

    def _row(self, t):
        gpi = self.last["GLOBAL_POSITION_INT"]
        lat, lon = gpi.lat / 1e7, gpi.lon / 1e7
        if self.home is None:
            self.home = (lat, lon)
        dn = (lat - self.home[0]) * math.pi / 180 * 6378137.0
        de = (lon - self.home[1]) * math.pi / 180 * 6378137.0 * math.cos(math.radians(lat))
        vx, vy, vz = gpi.vx / 100.0, gpi.vy / 100.0, gpi.vz / 100.0
        att = self.last["ATTITUDE"]
        wind_spd, wind_dir = self.wind if self.wind else (self._get("WIND", "speed"), self._get("WIND", "direction"))
        g = 9.80665 / 1000.0
        r = {
            "time_ms": round(t, 1), "lat": lat, "long": lon, "vps_alt": gpi.relative_alt / 1000.0,
            "home_dist": math.hypot(dn, de), "x_speed": vx, "y_speed": vy, "z_speed": vz, "h_speed": math.hypot(vx, vy),
            "att_des_yaw": self._get("NAV_CONTROLLER_OUTPUT", "nav_bearing") % 360,
            "att_act_yaw": math.degrees(att.yaw) % 360,
            "att_des_pitch": self._get("NAV_CONTROLLER_OUTPUT", "nav_pitch"), "att_act_pitch": math.degrees(att.pitch),
            "att_des_roll": self._get("NAV_CONTROLLER_OUTPUT", "nav_roll"), "att_act_roll": math.degrees(att.roll),
            "bar_alt": gpi.relative_alt / 1000.0, "bar_pres": self._get("SCALED_PRESSURE", "press_abs", 100.0),
            "bar_cr": self._get("VFR_HUD", "climb"), "bar_temp": self._get("SCALED_PRESSURE", "temperature", 0.01),
            "gyr_z": self._get("SCALED_IMU2", "zgyro", 1e-3), "gyr_y": self._get("SCALED_IMU2", "ygyro", 1e-3),
            "gyr_x": self._get("SCALED_IMU2", "xgyro", 1e-3), "imu_z": self._get("SCALED_IMU2", "zacc", g),
            "imu_y": self._get("SCALED_IMU2", "yacc", g), "imu_x": self._get("SCALED_IMU2", "xacc", g),
            "RCIN_3": self._get("RC_CHANNELS", "chan3_raw"), "RCIN_8": self._get("RC_CHANNELS", "chan8_raw"),
            "bat_volt": self._get("SYS_STATUS", "voltage_battery", 1e-3),
            "bat_cur": max(self._get("SYS_STATUS", "current_battery", 1e-2), 0.0),
            "battery_charge": self._get("SYS_STATUS", "battery_remaining"),
            "vibe_x": self._get("VIBRATION", "vibration_x"), "vibe_y": self._get("VIBRATION", "vibration_y"),
            "vibe_z": self._get("VIBRATION", "vibration_z"),
            "windDirection": _compass(wind_dir), "windSpeed": wind_spd, "windStrength": _strength(wind_spd),
        }
        so = self.last["SERVO_OUTPUT_RAW"]
        for col, ch in SERVO_MAP.items():
            r[col] = getattr(so, f"servo{ch}_raw")
        return r

    def to_csv(self, path):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in self.rows:
                w.writerow(r)
