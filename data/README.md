# Data

## Included (simulated, free to share)

| File | What |
|---|---|
| `SITL_VTOL_f1_id.csv` | ArduPilot quadplane SITL training flight, with identification segments (input steps independent of the state) |
| `SITL_VTOL_f1.csv` | the same profile without identification segments |
| `SITL_VTOL_f2.csv` | ArduPilot SITL test flight (takeoff and landing maneuvers) |
| `PX4_QUAD_f1.csv`, `PX4_QUAD_f2.csv` | PX4 x500 quadrotor SITL training and test flights |

Each `.json` next to a flight records its simulated wind and seed. The ArduPilot flights are placed at ArduPilot's default SITL home location. Positions are only used relative to the first sample, so this changes nothing in the results.

## Not included

The real flights of the 21.5-kg lift-plus-cruise VTOL (`VTOL_2026_v1.csv`, `VTOL_2026_v2.csv` in `configs/dataset.yaml`) were recorded with partner support and are not public. Requests can be sent to the authors.

## Using your own logs

The loader expects one row per 0.1 s with ArduPilot-style column names (`src/data/prepare.py`). The state columns are listed in `configs/dataset.yaml` (`output_vars`), the input columns in the vehicle profiles (`src/utils/vehicle.py`). Put the files in `data/processed/` and set `train_file` and `test_file` in `configs/dataset.yaml`.
