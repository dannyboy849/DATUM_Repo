# DATUM pipeline: what it does and how to run it

A guide for opening the repository for the first time. Commands are run from the repository root.

## 1. What the code does

From one VTOL flight log, the pipeline identifies a nominal model of the aircraft plus autopilot. A held-out test then decides which states a neural network should correct, and that network is trained for those states only. Several MPC controllers are built from these models and flown in closed-loop simulation against a separately identified plant model of a maneuver that no controller was trained on. The controllers are DATUM and its baselines: LQR, linear, uncertainty-aware, offset-free, dense-residual and GP-MPC.

## 2. Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # python 3.12; core packages only
```
Two real flights of the same aircraft (onboard sensors and estimates only), set in `configs/dataset.yaml`:
- `train_file: VTOL_2026_v1.csv` (flight 1): everything the controllers learn from
- `test_file: VTOL_2026_v2.csv` (flight 2): the held-out maneuvers and the evaluation plant

These two logs are not public. Without them, add `--public-data` to the `experiments.py` commands below: it uses the included ArduPilot SITL flights and a plant learned from the SITL test flight.

`model.split_mode: single_log` uses flight 1 for both, as in the earlier runs. Column names follow the ArduPilot log export. The loader strips padded headers, empty columns and the summary rows that the export appends at the end.

## 3. Run order

| Step | Command | Time | What it is for |
|---|---|---|---|
| 1 | `python3 tests/test_core.py` | ~1 min | Checks the solver linearization, the GP export, the observer and the splits. All five should print `ok` |
| 2 | `python3 experiments.py --quick` | ~5 min | Smoke test of the evaluation: 1 seed, takeoff, 150 steps. Check that `outputs/experiments/summary.md` has numbers for every controller |
| 3 | `python3 experiments.py` | ~3 h | **The paper results.** Both held-out maneuvers × 5 seeds × 13 scenarios, plus 3 ablations. Resumable: run it again and it skips finished parts |
| 4 | `python3 DATUM.py` | ~15 min | One full run *with figures* (experiments.py turns plots off). Produces the paper figures in `outputs/plots/` |
| 5 | `python3 scripts/animate_3d.py` | ~2 min | Optional MP4 of the 3-D trajectories from the last `DATUM.py` run |
| — | `python3 scripts/select_variant.py` | ~20 min | Model selection on the validation flight (flight 1): picks DATUM's observer/weights extensions. Already done; the defaults reflect it |
| — | `python3 experiments.py --summarize` | seconds | Rebuild the summary tables from finished runs without running anything |
| 6 | `python3 scripts/make_tables.py` | seconds | Writes the LaTeX tables for the Results section to `notes/manuscript/tables/` (works on partial runs; missing tables become red “pending” stubs). Upload that folder to Overleaf as `tables/` |

### SITL protocol (physics plant)
`sitl/README.md` has the details. In short:
- `~/venv-ardupilot/bin/python sitl/collect_flights.py` flies two SITL flights with a scripted pilot and logs them in the real-log format.
- `python3 experiments.py --sitl` learns from SITL flight 1 and flies every controller against live ArduPilot SITL on flight 2. Each controller run takes about 1 min, in real time.

## 4. What happens inside one run (`DATUM.py`)

1. **Prepare** (`src/data/prepare.py`): sorts by time, drops pre-arm rows, projects GPS to north/east meters (interpolating the 5-Hz fixes to 10 Hz), builds heading sin/cos, the collective lift command (mean of the 4 lift motors) and the wind components, and normalizes the roll offset.
2. **Split** (`src/data/segments.py`): finds the takeoff and landing lift-active phases and holds one out (`model.test_maneuver`). Each flight is prepared on its own (own GPS origin) and then stacked. The blocks are:
   - **test:** 600 samples of flight 2's takeoff or landing
   - **plant block:** the test maneuver plus up to 350 samples on each side, from flight 2; used only for the evaluation plant
   - **controller pool:** all of flight 1, both lift phases in full plus every 3rd cruise sample

   The pool is cut into 100-sample blocks; every 5th block is validation, split into a *selection* half and a *calibration* half.
3. **Nominal model** (`src/models/nominal.py`): ridge regression of the one-step state change in the heading frame (forward/lateral velocity); positions are integrated exactly. `mpc.nominal_frame: ned` gives the plain linear ablation.
4. **State selection** (`multistep_gate` in `src/evaluation/horizon_skill.py`): a probe network learns the residual of all 11 states. A state is selected only if, on the selection half, it raises 1-s open-loop skill by ≥ `gate_gain` (0.10) and cuts RMSE by ≥ `gate_margin` (5%). Result: `outputs/logs/gate_table_multistep.json`.
5. **Residual networks** (`src/models/train.py`): Optuna, 50 trials, 4-fold block CV. Three are trained:
   - **dense:** all 11 states (baseline)
   - **DATUM:** selected states only
   - **GP:** same selected states (`src/models/gp_residual.py`)
6. **Margins:** one-step error std of each predictor on the calibration half.
7. **Plant** (`DATUM.py`, step 7B): an independent network on the plant block, added to the nominal model. Its seed (`plant_seed`) is fixed, so every training seed flies the same plant, and its output is clipped to ±4σ of its training residuals (`mpc.plant_resid_clip`). Each run replays the logged inputs through the plant and the nominal model and writes `logs/plant_replay.json`.
8. **Energy evaluator** (`src/simulation/power_model.py`): a regression of logged battery power fitted on everything except the test maneuver, so energy is not scored with the controller's own power term.
9. **Input envelope** (`DATUM.py` + `comparison.py`): every controller, including LQR, is bounded to the range of each input in the training data (0.5–99.5% quantiles plus 2% of the servo span), and the lift motors are held at idle on stages where the reference ground speed is above 15 m/s, as the autopilot does in fixed-wing mode. Without this the optimizer commands lift motors at cruise speed, which never happens in the logs, and every learned model is then extrapolating. Keys: `mpc.input_envelope`, `envelope_quantile`, `envelope_margin`, `fw_speed`.
10. **DATUM's extensions** (`mpc.datum_observer`, `mpc.datum_uncertainty_weights`): a disturbance observer for the bias the residual leaves, and tracking weights scaled by DATUM's calibrated error. The residual is linearized in the state only (`mpc.rti_input_jacobian: false`).
11. **Closed loop** (`src/evaluation/comparison.py`, `src/simulation/cl_simulation.py`): every controller flies 500 steps (50 s) against the same plant. The learned-residual MPCs use the real-time iteration (`src/control/rti.py`). Offset-free MPC uses `src/control/observer.py`, and LQR is in `src/baselines/classical.py`.
12. **Output:** console tables, `outputs/models/mpc_comparison_results.pkl` and the figures.

## 5. The evaluation protocol (`experiments.py`)

| Dimension | Values | Config key |
|---|---|---|
| Held-out maneuver | takeoff, landing | `model.test_maneuver` |
| Training seed | 42–46 (controller networks only; the plant stays fixed) | `seed` (plant: `plant_seed`) |
| Wind | logged; synthetic steady 0/5/10/15 m/s + ⅓ crosswind + 2.5 m/s gust | `mpc.wind_scenario`, `mpc.wind_steady`, `mpc.wind_cross`, `mpc.wind_gust` |
| Measurement noise | off / GPS-baro-AHRS grade | `mpc.meas_noise_scale` |
| Plant input mismatch | ×0.8, ×1.2 | `mpc.plant_input_gain` |
| Horizon | 10, 25 (default), 40 | `mpc.horizon` |
| Ablations (seed 42, takeoff) | NED nominal; gate 0.05 / 0.20 | `mpc.nominal_frame`, `model.gate_gain` |

Results land in `outputs/experiments/`:
- `summary.md` / `summary.csv`: mean ± 95% CI per controller and scenario
- `paired_vs_datum.csv`: paired difference per baseline, its CI, the number of seeds DATUM wins, and a paired t-test
- `horizon_skill_summary.csv`: open-loop skill vs. horizon across seeds
- `all_runs.csv`: one row per run
- `metrics/`: per-run JSON
- `<condition>/`: that condition's own models, logs and cache

## 6. Metrics, in plain terms

- **rmse_pos3d:** RMS distance from the reference path in 3-D [m]. The headline tracking number.
- **nrmse:** mean of per-state RMSE ÷ spread of the reference, with floors (1 m, 0.5–1 m/s, 2°, 2 m) so hover segments don't divide by ~0.
- **energy_wh:** energy from the independent evaluator [Wh]. Its accuracy on the held-out maneuver is printed as `[power] independent evaluator ...`.
- **solve_ms / solve_p95_ms / deadline_miss_pct:** controller time per step; the control period is 100 ms.
- **ipopt_ok_pct:** share of steps where the solver converged.
- **sat_pct / du_pct:** time at input limits; mean input change per step as a % of the input range (chatter).
- **diverged:** count of runs whose 3-D error exceeds 100 m.

## 7. When does something retrain?

- `DATUM.py` caches models in `outputs/models/` behind a signature in `cache_signature.txt`. The signature covers the features, split, targets, trainer code, Optuna settings, data, nominal model, frame and seed. Change any of these and the next run retrains automatically, so there's never a need to delete files by hand. `model.force_retrain: true` forces a retrain.
- Changing the gate retrains only the DATUM and GP models, not the dense one.
- MPC settings (weights, horizon, solver, wind, noise, baselines) never retrain anything.
- `experiments.py` keeps a separate cache per condition under `outputs/experiments/<condition>/`.

## 8. Main settings (`configs/`)

- `mpc.yaml`:
  - horizon, weights (`Q_weights`, `R_weight`, `beta`, `rate_weight`, `gamma`, `mu_state`), envelope (`state_error_bounds`, `sigma_alpha`)
  - `residual_solver: rti | exact`, `exact_reference`, `rti_iters`
  - `observer_gain`, `classical_baseline: lqr | pid`
  - `terminal_cost: scaled | lqr`
  - wind, noise, mismatch, `make_plots`
- `model.yaml`: `test_maneuver`, split sizes, gate (`gate_h`, `gate_gain`, `gate_margin`), `gp_baseline`, `gp_points`, Optuna trials, `drop_features`.
- `dataset.yaml`: log file, the 11 states, exogenous features.
- `src/utils/vehicle.py`: the vehicle profile, i.e. the input channels `[RCOU_1, lift_collective, att_des_roll, att_des_pitch]` and their bounds.

## 9. Known limits (also stated in the paper)

- Simulation only: the plant is identified from the held-out maneuver's own log and shares the nominal model with the controllers. The ±20% input-gain scenario adds nominal-model mismatch.
- One aircraft and one log; the two held-out maneuvers are the only lift-active phases in it.
- Solve times are from a desktop i7, not a flight computer.
- Three seeds give wide confidence intervals; differences whose interval contains zero are reported as not established.

## 10. Repo map

```
DATUM.py, experiments.py   entry points
configs/                   yaml settings
src/data/                  prepare, splits, leakage checks
src/models/                nominal model, network/GP training, sklearn->casadi export
src/control/               do-mpc model, cost, real-time iteration, offset-free observer
src/simulation/            plant (surrogate, sitl), closed-loop loop, wind, battery, energy evaluator
sitl/                      ardupilot sitl: scripted pilot, flight collection, mavlink helpers
src/baselines/             lqr and pid
src/evaluation/            benchmark, open-loop skill, experiment metrics
src/visualization/         figures
scripts/                   animation
tests/                     unit checks
notes/                     this guide, manuscript revision (notes/manuscript/), run logs
debugging/                 exploratory scripts, not part of the pipeline
```
