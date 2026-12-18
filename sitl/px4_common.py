"""
sitl/px4_common.py

PX4 SITL (Gazebo x500 quadrotor) helpers for the quadrotor version of DATUM: launch PX4 headless, keep a GCS
heartbeat going (PX4 does not arm without one), command attitude + collective thrust in OFFBOARD mode
(SET_ATTITUDE_TARGET, the same interface a companion computer uses on the real vehicle), and log telemetry at
10 Hz of sim time in the DATUM log format.

controller inputs on the quadrotor: u = [thrust (0..1), roll command (deg), pitch command (deg)]; heading is held.
"""
import math
import os
import subprocess
import threading
import time
from pathlib import Path

from pymavlink import mavutil

PX4 = Path(os.environ.get("PX4_DIR", Path.home() / "VTOL/Simulation/PX4-Autopilot"))
BUILD = PX4 / "build" / "px4_sitl_default"
PX4_MODE_OFFBOARD = 6                       # px4 main mode (custom_mode bits 16-23)
ROLL_MAX, PITCH_MAX = 25.0, 25.0            # attitude command limits [deg]

COLUMNS = ["time_ms", "lat", "long", "home_dist", "x_speed", "y_speed", "z_speed", "h_speed",
           "att_des_yaw", "att_act_yaw", "att_des_pitch", "att_act_pitch", "att_des_roll", "att_act_roll",
           "bar_alt", "bar_cr", "gyr_x", "gyr_y", "gyr_z", "imu_x", "imu_y", "imu_z",
           "RCOU_1", "RCOU_2", "RCOU_3", "RCOU_4", "thrust_cmd", "thrust_pwm",
           "bat_volt", "bat_cur", "windDirection", "windSpeed", "windStrength"]


def launch_px4(workdir, speed=1.0, instance=0, model="gz_x500", headless=True):
    """start px4 sitl + gazebo; returns the process (terminate it to stop both)"""
    workdir = Path(workdir).resolve(); workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    out = subprocess.run(["bash", "-c", f". {BUILD / 'rootfs' / 'gz_env.sh'} && env -0"], capture_output=True,
                         env=env, check=True).stdout                     # paths that `make px4_sitl` sets
    env.update(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    env.update({"PX4_SYS_AUTOSTART": "4001", "PX4_SIM_MODEL": model, "PX4_SIM_SPEED_FACTOR": str(speed)})
    if headless:
        env["HEADLESS"] = "1"
    log = open(workdir / "px4_stdout.log", "w")
    proc = subprocess.Popen([str(BUILD / "bin" / "px4"), "-d", str(BUILD / "etc"), "-i", str(instance)],
                            cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return proc


def set_real_time_factor(rtf, world="default"):
    """change the gazebo (and so px4 lockstep) speed at runtime"""
    r = subprocess.run(["gz", "service", "-s", f"/world/{world}/set_physics", "--reqtype", "gz.msgs.Physics",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", f"real_time_factor: {rtf}"],
                       capture_output=True, text=True)
    return "true" in r.stdout


def stop_px4(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, 15)                 # px4 and the gazebo it started
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, 9)
    subprocess.run(["pkill", "-f", "gz sim.*default.sdf"], capture_output=True)


class Link:
    """mavlink link with a background gcs heartbeat and a latest-message table"""

    def __init__(self, instance=0, timeout=60):
        self.m = mavutil.mavlink_connection(f"udpin:0.0.0.0:{14540 + instance}", source_system=255)
        if self.m.wait_heartbeat(timeout=timeout) is None:
            raise RuntimeError("px4: no heartbeat")
        self.last, self.lock, self.stop = {}, threading.Lock(), threading.Event()
        self.faults = []                        # error-level status texts (e.g. sensor timeouts in the sim)
        self.t_hb = threading.Thread(target=self._heartbeat, daemon=True); self.t_hb.start()

    def _heartbeat(self):
        while not self.stop.is_set():
            self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            time.sleep(0.5)

    def recv(self, timeout=0.05):
        msg = self.m.recv_match(blocking=True, timeout=timeout)
        if msg is not None:
            self.last[msg.get_type()] = msg
            if msg.get_type() == "STATUSTEXT" and msg.severity <= mavutil.mavlink.MAV_SEVERITY_ERROR:
                self.faults.append(msg.text.strip())
        return msg

    def set_params(self, params):
        for k, v in params.items():
            t = mavutil.mavlink.MAV_PARAM_TYPE_INT32 if isinstance(v, int) else mavutil.mavlink.MAV_PARAM_TYPE_REAL32
            self.m.mav.param_set_send(self.m.target_system, self.m.target_component, k.encode(), float(v), t)
            time.sleep(0.05)

    def close(self):
        self.stop.set()


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


class Offboard:
    """attitude + thrust setpoints in px4 offboard mode; heading held at yaw_hold"""

    def __init__(self, link, yaw_hold=None, stream_hz=20.0):
        self.link = link
        self.yaw = float(link.last["ATTITUDE"].yaw if yaw_hold is None else yaw_hold)
        self.cmd, self.lock = (0.0, 0.0, 0.0), threading.Lock()
        # re-send the latest setpoint like a companion computer does, so a slow solve does not trip the
        # offboard-loss failsafe (px4 needs > 2 hz)
        self.t_stream = threading.Thread(target=self._stream, args=(1.0 / stream_hz,), daemon=True)
        self.t_stream.start()

    def _stream(self, period):
        while not self.link.stop.is_set():
            self._send(*self.cmd)
            time.sleep(period)

    def _send(self, thrust, roll_deg, pitch_deg):
        r = math.radians(max(-ROLL_MAX, min(ROLL_MAX, roll_deg)))
        p = math.radians(max(-PITCH_MAX, min(PITCH_MAX, pitch_deg)))
        m = self.link.m
        with self.lock:
            m.mav.set_attitude_target_send(0, m.target_system, m.target_component, 0b00000111,
                                           quat(r, p, self.yaw), 0, 0, 0, float(max(0.0, min(1.0, thrust))))

    def send(self, thrust, roll_deg, pitch_deg):
        self.cmd = (float(thrust), float(roll_deg), float(pitch_deg))
        self._send(*self.cmd)

    def engage(self, timeout=20):
        """stream neutral setpoints, switch to offboard, arm"""
        m = self.link.m
        for _ in range(30):
            self.send(0.0, 0.0, 0.0); self.link.recv(0.05)
        m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                                0, 1, PX4_MODE_OFFBOARD, 0, 0, 0, 0, 0)
        t0 = time.time()
        armed = False
        while time.time() - t0 < timeout and not armed:
            self.send(0.0, 0.0, 0.0)
            m.mav.command_long_send(m.target_system, m.target_component,
                                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
            t1 = time.time()
            while time.time() - t1 < 0.5:
                self.link.recv(0.05)
            hb = self.link.last.get("HEARTBEAT")
            armed = hb is not None and bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        if not armed:
            raise RuntimeError("px4: could not arm in offboard (check px4_stdout.log for preflight failures)")


def wait_ready(link, timeout=120):
    """until the estimator has a position (LOCAL_POSITION_NED and a 3-d gps fix)"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        link.recv(0.1)
        g = link.last.get("GPS_RAW_INT")
        if "LOCAL_POSITION_NED" in link.last and g is not None and g.fix_type >= 3:
            t1 = time.time()
            while time.time() - t1 < 3.0:          # keep draining: the heading aligns after the first fix
                link.recv(0.05)
            return True
    return False


def _strength(v):
    return "Light" if v < 2 else "Moderate" if v < 5 else "Fresh" if v < 8 else "Strong" if v < 11 else "Gale"


def _compass(deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg % 360) + 22.5) // 45) % 8]


def state_dict(last, home):
    """pilot / controller state: north/east [m] from home, alt, climb, ned velocity, attitude [deg]"""
    lp, att = last["LOCAL_POSITION_NED"], last["ATTITUDE"]
    h = home or (lp.x, lp.y, lp.z)
    return {"n": lp.x - h[0], "e": lp.y - h[1], "alt": -(lp.z - h[2]), "climb": -lp.vz,
            "vn": lp.vx, "ve": lp.vy, "vd": lp.vz, "gs": math.hypot(lp.vx, lp.vy), "airspeed": math.hypot(lp.vx, lp.vy),
            "yaw": math.degrees(att.yaw), "roll": math.degrees(att.roll), "pitch": math.degrees(att.pitch)}


class Logger:
    """sample-and-hold of the latest messages, one row per 100 ms of sim time, in the DATUM log format"""

    def __init__(self, dt=0.1, wind=(0.0, 0.0)):
        self.dt, self.rows, self.t_next, self.t0, self.home, self.wind = dt, [], None, None, None, wind

    def feed(self, link, msg, cmd):
        if msg is None or msg.get_type() != "ATTITUDE":
            return None
        need = ("LOCAL_POSITION_NED", "GLOBAL_POSITION_INT")
        if not all(k in link.last for k in need):
            return None
        t = msg.time_boot_ms / 1000.0
        if self.t_next is None:
            self.t0 = self.t_next = t
            lp = link.last["LOCAL_POSITION_NED"]; self.home = (lp.x, lp.y, lp.z)
        if t + 1e-6 < self.t_next:
            return None
        self.t_next += self.dt
        s = state_dict(link.last, self.home)
        gpi = link.last["GLOBAL_POSITION_INT"]
        imu = link.last.get("HIGHRES_IMU") or link.last.get("SCALED_IMU")
        so = link.last.get("SERVO_OUTPUT_RAW")
        bat = link.last.get("SYS_STATUS")
        g = 9.80665 / 1000.0
        row = {"time_ms": round(t - self.t0, 1), "lat": gpi.lat / 1e7, "long": gpi.lon / 1e7,
               "home_dist": math.hypot(s["n"], s["e"]), "x_speed": s["vn"], "y_speed": s["ve"], "z_speed": s["vd"],
               "h_speed": s["gs"], "att_des_yaw": math.degrees(cmd.get("yaw", 0.0)) % 360, "att_act_yaw": s["yaw"] % 360,
               "att_des_pitch": cmd.get("pitch", 0.0), "att_act_pitch": s["pitch"],
               "att_des_roll": cmd.get("roll", 0.0), "att_act_roll": s["roll"],
               "bar_alt": s["alt"], "bar_cr": s["climb"], "thrust_cmd": cmd.get("thrust", 0.0),
               "thrust_pwm": 1000.0 + 1000.0 * cmd.get("thrust", 0.0),
               "bat_volt": bat.voltage_battery / 1000.0 if bat else 0.0,
               "bat_cur": max(bat.current_battery / 100.0, 0.0) if bat else 0.0,
               "windDirection": _compass(self.wind[1]), "windSpeed": self.wind[0], "windStrength": _strength(self.wind[0])}
        if imu is not None and imu.get_type() == "HIGHRES_IMU":
            row.update({"gyr_x": imu.xgyro, "gyr_y": imu.ygyro, "gyr_z": imu.zgyro,
                        "imu_x": imu.xacc, "imu_y": imu.yacc, "imu_z": imu.zacc})
        elif imu is not None:
            row.update({"gyr_x": imu.xgyro * 1e-3, "gyr_y": imu.ygyro * 1e-3, "gyr_z": imu.zgyro * 1e-3,
                        "imu_x": imu.xacc * g, "imu_y": imu.yacc * g, "imu_z": imu.zacc * g})
        for i in range(4):
            row[f"RCOU_{i + 1}"] = 1000 + (getattr(so, f"servo{i + 1}_raw") if so else 1000 * cmd.get("thrust", 0.0))  # px4 sim reports 0..1000
        self.rows.append(row)
        return row

    def to_csv(self, path):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow(r)
