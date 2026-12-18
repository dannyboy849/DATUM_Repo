# SITL evaluation (ArduPilot QuadPlane)

A physics simulation with the real ArduPilot code in the loop, used as an evaluation plant that shares nothing with the learned models.

## Requirements

- ArduPilot built for SITL at `~/VTOL/Simulation/ardupilot`, so that `build/sitl/bin/arduplane` exists. Set `ARDUPILOT_DIR` to use another checkout.
- pymavlink 2.4.49, in both `~/venv-ardupilot` and the DATUM venv.

## How the inputs map

DATUM's four inputs are applied as stick commands, in the flight mode the real autopilot would use:

| Phase | Mode | Pusher | Lift collective | Roll / pitch |
|---|---|---|---|---|
| Lift motors in use | QSTABILIZE | rc9 (manual forward throttle, option 209) | rc3 | angle targets, ±35° |
| Lift motors at idle | FBWA | rc3 | off (no Q-assist) | angle targets (roll ±35°, pitch −15..25°) |

The mode switches on the lift command, with hysteresis at 1100 / 1200 µs (`sitl_common.Actuator`). The same mapping is used to collect the training flights and to fly the controllers, so the identified inputs are exactly the commanded inputs.

## 1. Collect the flights (about 10 min, 5× speed)

```bash
~/venv-ardupilot/bin/python sitl/collect_flights.py --flights 2 --laps 6 --speedup 5           # test flight = flight 2
~/venv-ardupilot/bin/python sitl/collect_flights.py --only 1 --laps 6 --id-cycles 3 --out-suffix _id --speedup 5
python3 sitl/check_identification.py SITL_VTOL_f1_id.csv SITL_VTOL_f2.csv                      # check the nominal model
```

The training flight (`SITL_VTOL_f1_id.csv`) adds identification segments: 60-s hovers with lift, roll and pitch steps that are independent of the state (±60–150 µs and ±2–6°, held 1–3 s), and three extra back-transition → hover → re-transition cycles. Without them the scripted pilot's own feedback correlates the lift command with sinking, and the regression learns the lift effect with the wrong sign (`check_identification.py` shows this).

A scripted pilot (`pilot.py`) flies each flight: hover climb → transition → a 6-lap circuit with altitude and speed changes and small random stick steps → back-transition → hover descent and landing. Each flight has its own circuit and wind.

The output is `data/processed/SITL_VTOL_f{1,2}.csv`, in the real-log column format, plus a `.json` file with the flight's wind.

## 2. Closed loop against SITL (real time)

```bash
python3 experiments.py --sitl                  # 3 seeds x takeoff/landing x 6 scenarios
python3 experiments.py --summarize --sitl
python3 scripts/make_tables.py --sitl          # -> notes/manuscript/tables/sitl/
```

- **Training and test:** the controllers learn from the SITL training flight with identification segments (`model.split_mode: cross_flight`). The reference and start state come from flight 2's takeoff or landing.
- **The plant:** live SITL with flight 2's wind (`mpc.plant: sitl`, `src/simulation/sitl_plant.py`).
- **Each controller run:**
  - restarts SITL and arms it
  - for the landing, flies to the start state first with the scripted pilot
  - hands over in real time
- **Timing:** the simulator runs at real speed after the hand-over, so a controller that solves slower than the 100-ms period acts on a stale state, as it would onboard.

---

# PX4 quadrotor (Gazebo x500)

The same protocol on a quadrotor, with PX4 instead of ArduPilot, because PX4 is the stack most research
quadrotors (and the planned hardware) run. Files: `px4_common.py` (launch, MAVLink link, offboard, logger),
`px4_pilot.py` (scripted pilot), `px4_collect.py` (flights), `src/simulation/px4_plant.py` (closed-loop plant).

## Requirements

- PX4-Autopilot built for SITL (`make px4_sitl gz_x500` once) at `~/VTOL/Simulation/PX4-Autopilot`, or set `PX4_DIR`.
  Tested: PX4 v1.17.0-alpha1, Gazebo Harmonic 8.
- `pymavlink` in the DATUM venv.

## How the inputs map

The controllers command what a companion computer sends PX4 in OFFBOARD mode (`SET_ATTITUDE_TARGET`), so the
same code runs on the real vehicle:

| DATUM input | PX4 | logged as |
|---|---|---|
| collective thrust | `thrust` 0..1 | `thrust_pwm` = 1000 + 1000·thrust (PWM-like scale shared with the VTOL lift input) |
| roll target [deg] | attitude quaternion | `att_des_roll` |
| pitch target [deg] | attitude quaternion | `att_des_pitch` |

Heading is held at the start heading; PX4's attitude and rate loops run as on the vehicle. A GCS heartbeat is
sent every 0.5 s (PX4 refuses to arm without one) and the last setpoint is re-sent at 20 Hz so a slow solve
does not trigger the offboard-loss failsafe. Profile: `px4_quad` in `src/utils/vehicle.py` (picked from the
`PX4_QUAD` file name).

## 1. Collect the flights (about 10 min)

```bash
python3 sitl/px4_collect.py --only 1 --legs 10 --id-hover 40      # training flight, 5 identification hovers
python3 sitl/px4_collect.py --only 2 --legs 10 --id-hover 0       # test flight
```

Profile: spin-up → climb (accelerating onto the first leg once above 5 m) → 10 legs at random speeds (3–12 m/s)
and altitudes (15–50 m) → return over home → descent (1.5 m/s, 0.5 m/s below 4 m) → touchdown → motors off.
The training flight adds 40-s hovers every second leg with state-independent thrust (±0.03–0.08) and roll/pitch
(±2–6°) steps held 1–3 s. The two maneuvers are the first and last 60 s of the test flight (takeoff + acceleration,
deceleration + descent + touchdown), the multirotor counterparts of the VTOL transitions.

PX4's simulated battery reports no current, so the energy metric is not computed for these runs.

**Added wind.** The x500 model has no wind, so the wind scenarios (`wind_0` ... `wind_15`, same profile as the VTOL runs) apply the extra drag force the wind causes, `F = m cd (|v| v - |v - w| (v - w))` with `cd = 0.018 1/m`, through Gazebo's `/world/default/wrench/persistent`. Persistent wrenches add up and clearing by name is unreliable, so only the change in force is published (`GzWind` in `src/simulation/px4_plant.py`). The wind starts at the hand-over, so the pilot reaches the start state in calm air.

## 2. Closed loop against PX4

```bash
python3 experiments.py --px4
python3 experiments.py --summarize --px4
```

Each controller run restarts PX4, flies to the test's start state with the scripted pilot at 4× speed (for a
moving start it lines up behind the start point and flies through it at the logged velocity), then switches
Gazebo to real time and hands over.
