# DATUM: state-selective residual MPC

Code for "Learning Only What Matters: State-Selective Residual Models for Predictive Control" (D. Vargas, G. Habibi, University of Oklahoma; manuscript under review).

DATUM identifies a nominal model of an aircraft and its autopilot from flight logs. A held-out, multi-step test then decides which states a neural-network correction should act on, and the network is trained for those states only. The correction is linearized once per step in the state, inside a real-time MPC. The pipeline compares DATUM with LQR, linear, uncertainty-aware, offset-free, dense-residual and GP-based MPC.

## Setup

Tested on Ubuntu 24.04 with Python 3.12.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 tests/test_core.py          # all checks should print ok
```

## Run it on the included data

The real aircraft logs used in the paper are not public (see `data/README.md`). The repository includes the simulated flights, so the full pipeline runs without them:

| Command | What it does | Needs |
|---|---|---|
| `python3 experiments.py --public-data --quick` | smoke test: one seed, takeoff, 150 steps (about 15 min, mostly network training) | nothing else |
| `python3 experiments.py --public-data` | learns from the ArduPilot SITL training flight and flies every controller against a plant learned from the SITL test flight | nothing else |
| `python3 experiments.py --sitl` | the paper's ArduPilot protocol: flies against live ArduPilot SITL in real time | ArduPilot SITL (`sitl/README.md`) |
| `python3 experiments.py --px4` | the paper's PX4 protocol: flies against live PX4 SITL in Gazebo | PX4 + Gazebo Harmonic (`sitl/README.md`) |
| `python3 experiments.py` | the paper's aircraft protocol | the private aircraft logs |

Results go to `outputs/experiments*/` (`summary.md`, `summary.csv`, `paired_vs_datum.csv`). `python3 experiments.py --summarize [--public-data|--sitl|--px4]` rebuilds the summaries from finished runs. `notes/PIPELINE.md` explains each step.

## Results from the paper

`results/` holds the per-run metrics and summaries behind the paper's tables, for the aircraft, ArduPilot and PX4 evaluations (`all_runs.csv`, `summary.csv`, `paired_vs_datum.csv`).

## Layout

```
DATUM.py          one full run with figures
experiments.py    evaluation protocol (maneuvers x seeds x scenarios, ablations, selection rules)
configs/          dataset, model and MPC settings (yaml)
src/              data preparation, models, controllers, simulation, baselines, evaluation, plots
scripts/          tables, figures, onboard benchmark, controller export
sitl/             ArduPilot and PX4 software-in-the-loop tools
tests/            core checks
data/processed/   simulated flights (see data/README.md)
results/          paper results
```

## License

MIT (see `LICENSE`).
