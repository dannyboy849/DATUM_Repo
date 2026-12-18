"""
sitl/gazebo_replay.py

3-d replay of a recorded closed-loop flight in Gazebo, for videos: the Skywalker X8 quad mesh over the runway,
following the recorded position and attitude, with the camera tracking it. Gazebo only draws: the flight itself
comes from the run (sitl demo or the main experiments), so the physics shown is the physics that was evaluated.

needs: Gazebo Harmonic (gz sim) with python bindings, and ~/ardupilot_gazebo (models: runway, skywalker_x8[_quad]).
usage (repo root, datum venv):
    python3 sitl/gazebo_replay.py                                   # last sitl demo run (landing), DATUM
    python3 sitl/gazebo_replay.py --run outputs/experiments_sitl/takeoff_s42/models/mpc_comparison_results.pkl
    python3 sitl/gazebo_replay.py --controller "Linear MPC + MLP" --speed 2
record the gazebo window with any screen recorder.
"""
import argparse
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")                    # gz python bindings live in the system python
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.msgs10.pose_pb2 import Pose  # noqa: E402
from gz.msgs10.stringmsg_pb2 import StringMsg  # noqa: E402
from gz.msgs10.vector3d_pb2 import Vector3d  # noqa: E402
from gz.transport13 import Node  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GZ_MODELS = Path(os.environ.get("ARDUPILOT_GAZEBO", Path.home() / "ardupilot_gazebo")) / "models"
OUT = REPO / "sitl" / "gazebo"
MODEL = "x8_replay"
WORLD = "runway"


def build_assets():
    """static, visual-only copy of skywalker_x8_quad, and a runway world that contains it"""
    src = ET.parse(GZ_MODELS / "skywalker_x8_quad" / "model.sdf")
    model = src.getroot().find("model")
    model.set("name", MODEL)
    for tag in ("plugin", "joint"):
        for e in model.findall(tag):
            model.remove(e)
    for link in model.findall("link"):
        for tag in ("collision", "sensor", "inertial"):
            for e in link.findall(tag):
                link.remove(e)
    if model.find("static") is None:
        ET.SubElement(model, "static").text = "true"
    mdir = OUT / "models" / MODEL
    mdir.mkdir(parents=True, exist_ok=True)
    src.write(mdir / "model.sdf")
    (mdir / "model.config").write_text(
        f"<?xml version='1.0'?><model><name>{MODEL}</name><version>1.0</version><sdf version='1.9'>model.sdf</sdf>"
        "<description>visual-only Skywalker X8 quad for flight replays</description></model>")
    w = (Path(GZ_MODELS).parent / "worlds" / "skywalker_x8_quad_runway.sdf").read_text()
    w = w.replace("<uri>model://skywalker_x8_quad</uri>", f"<uri>model://{MODEL}</uri>")
    (OUT / "x8_replay.sdf").write_text(w)


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)   # w, x, y, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/experiments_sitl/landing_s42/models/mpc_comparison_results.pkl")
    ap.add_argument("--controller", default="DATUM")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--rate", type=float, default=30.0, help="pose updates per second")
    ap.add_argument("--headless", action="store_true", help="server only, no window (for testing)")
    ap.add_argument("--delay", type=float, default=5.0, help="countdown after Enter, aircraft held at its start [s]")
    ap.add_argument("--hold-end", type=float, default=3.0, help="hold the final pose at the end [s]")
    ap.add_argument("--ground-start", action="store_true", help="takeoff runs: sit on the runway, then lift to the start")
    ap.add_argument("--rise", type=float, default=2.0, help="duration of the lift-off blend for --ground-start [s]")
    ap.add_argument("--cam", type=float, nargs=3, default=[-6.0, 0.0, 2.5], metavar=("X", "Y", "Z"),
                    help="camera offset from the aircraft [m]; larger = further out")
    a = ap.parse_args()
    os.chdir(REPO)

    data = joblib.load(a.run)
    if a.controller not in data["results"]:
        raise SystemExit(f"{a.controller!r} not in {a.run}; available: {list(data['results'])}")
    sv, dT = data["state_vars"], float(data.get("dT", 0.1))
    X = np.asarray(data["results"][a.controller]["x_hist"], float)
    n, e, h = X[:, sv.index("north_pos")], X[:, sv.index("east_pos")], X[:, sv.index("bar_alt")]
    roll, pitch = np.radians(X[:, sv.index("att_act_roll")]), np.radians(X[:, sv.index("att_act_pitch")])
    psi = np.unwrap(np.arctan2(X[:, sv.index("yaw_sin")], X[:, sv.index("yaw_cos")]))   # no jump at +-180 deg
    t_data = np.arange(len(X)) * dT

    build_assets()
    env = {**os.environ, "GZ_SIM_RESOURCE_PATH": f"{OUT / 'models'}:{GZ_MODELS}:{os.environ.get('GZ_SIM_RESOURCE_PATH', '')}"}
    gz = subprocess.Popen(["gz", "sim", "-r"] + (["-s"] if a.headless else []) + [str(OUT / "x8_replay.sdf")], env=env)
    node = Node()
    try:
        print("[replay] waiting for gazebo...")
        for _ in range(120):
            ok, _ = node.request(f"/world/{WORLD}/set_pose", Pose(name=MODEL), Pose, Boolean, 500)
            if ok:
                break
            time.sleep(0.5)
        else:
            raise SystemExit("gazebo did not come up (is `gz sim` installed and the world loading?)")
        if not a.headless:                       # the camera belongs to the gui, which starts after the server
            for _ in range(60):
                ok, rep = node.request("/gui/follow", StringMsg(data=MODEL), StringMsg, Boolean, 1000)
                if ok and rep.data:
                    break
                time.sleep(0.5)
            else:
                print("[replay] camera follow not available: right-click the aircraft in the entity tree -> Follow")
            node.request("/gui/follow/offset", Vector3d(x=a.cam[0], y=a.cam[1], z=a.cam[2]), Vector3d, Boolean, 1000)
        ts = 1.0 / a.rate

        def put(t):
            k = min(int(t / dT), len(X) - 2); f = min(max((t - k * dT) / dT, 0.0), 1.0)   # interpolate samples
            lerp = lambda v: v[k] + f * (v[k + 1] - v[k])
            # ned / forward-right-down -> gazebo enu / forward-left-up
            q = euler_to_quat(lerp(roll), -lerp(pitch), math.pi / 2 - lerp(psi))
            msg = Pose(name=MODEL)
            msg.position.x, msg.position.y, msg.position.z = lerp(e), lerp(n), max(lerp(h), 0.0) + 0.2
            msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = q
            node.request(f"/world/{WORLD}/set_pose", msg, Pose, Boolean, 200)

        h0 = max(h[0], 0.0)
        ground = a.ground_start and h0 < 5.0
        if a.ground_start and not ground:
            print(f"[replay] this run starts {h0:.0f} m up (not a takeoff); --ground-start ignored")

        def put_ground(blend):
            """start pose with the altitude blended from the runway (0) to the recorded start (1)"""
            q = euler_to_quat(0.0, 0.0, math.pi / 2 - psi[0])
            msg = Pose(name=MODEL)
            msg.position.x, msg.position.y, msg.position.z = e[0], n[0], blend * h0 + 0.2
            msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = q
            node.request(f"/world/{WORLD}/set_pose", msg, Pose, Boolean, 200)

        put_ground(0.0) if ground else put(0.0)
        input("[replay] gazebo is up and the aircraft is at its start. Start your screen recording, then press Enter ")

        for c in range(int(a.delay), 0, -1):          # time to switch to the gazebo window
            print(f"[replay] starting in {c}...", flush=True)
            put_ground(0.0) if ground else put(0.0)
            time.sleep(1.0)
        if ground:                                    # smooth lift-off to the recorded start (visual only)
            t1 = time.time()
            while (u := (time.time() - t1) / a.rise) < 1.0:
                put_ground(0.5 - 0.5 * math.cos(math.pi * u)); time.sleep(ts)
        t0 = time.time()
        while True:
            t = (time.time() - t0) * a.speed
            if t > t_data[-1]:
                break
            put(t)
            time.sleep(ts)
        put(t_data[-1]); time.sleep(a.hold_end)     # hold the final pose so the clip ends cleanly
        print(f"[replay] done ({t_data[-1] / a.speed:.0f} s). Close the gazebo window to exit.")
        gz.wait()
    finally:
        if gz.poll() is None:
            gz.terminate()


if __name__ == "__main__":
    main()
