"""
src/data/segments.py

Data-driven flight-regime segmentation and leakage-aware splitting for VTOL logs.

Why: in the VTOL log the four lift motors are active in only ~2.6% of rows (vertical
takeoff and landing). A contiguous "cruise-only" training block therefore contains
CONSTANT lift-motor commands -> the identified B has zero lift columns and the model
has no authority from 4 of 5 actuators. The split must put lift-active data in the
controller training block, and the held-out test must be a lift-active maneuver.
"""

from types import SimpleNamespace

import numpy as np


def lift_columns(cfg):
    prof = getattr(cfg, "vehicle_profile", None)
    types = list(getattr(prof, "motor_types", [])) if prof is not None else []
    names = getattr(cfg, "motor_vars", cfg.input_vars)          # raw motor outputs (not the MPC inputs)
    cols = [c for c, t in zip(names, types) if t == "lift"]
    if not cols:
        raise ValueError("regime-aware split needs lift motors (VTOL profile).")
    return cols


def detect_lift_runs(df, lift_cols, thresh=1100.0, min_run=20, merge_gap=20):
    """contiguous runs where any lift motor command exceeds `thresh`"""
    act = (df[lift_cols].max(axis=1).to_numpy() > thresh)
    idx = np.flatnonzero(act)
    if idx.size == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap:
            runs.append((int(start), int(prev)))
            start = i
        prev = i
    runs.append((int(start), int(prev)))
    return [r for r in runs if r[1] - r[0] + 1 >= min_run]


def takeoff_landing_runs(df, cfg):
    """first and last lift run; a multirotor has one run (motors on all flight), which is both"""
    runs = detect_lift_runs(df, lift_columns(cfg))
    prof = getattr(cfg, "vehicle_profile", None)
    if len(runs) == 1 and not getattr(prof, "has_transition", True):
        return runs[0], runs[0]
    if len(runs) < 2:
        raise ValueError(f"expected takeoff and landing lift-active runs, found {runs}")
    return runs[0], runs[-1]


def make_regime_split(df, cfg, test_len=600, test_offset=14, settle=350,
                      landing_lead=2000, cruise_stride=3, maneuver="takeoff"):
    """
    index arrays for one held-out lift-active maneuver:
      test  : the maneuver window (held out of controller training)
      plant : digital-twin block around the test window (never seen by the controllers)
      ctrl  : the other lift-active phase (all rows) + strided cruise -> controller train/val pool
    maneuver = takeoff (takeoff + forward transition) | landing (back transition + vertical landing)
    """
    n = len(df)
    take, land = takeoff_landing_runs(df, cfg)
    stride = max(int(cruise_stride), 1)

    if maneuver == "takeoff":
        test_start = take[0] + test_offset
        test_end = min(test_start + test_len, n)
        plant_lo, plant_hi = 0, min(test_end + settle, n)
        land_lo = max(plant_hi, land[0] - landing_lead)
        ctrl = np.concatenate([np.arange(plant_hi, land_lo)[::stride], np.arange(land_lo, n)])
    elif maneuver == "landing":
        test_end = min(land[1] + 1, n)
        test_start = max(test_end - test_len, 0)
        plant_lo, plant_hi = max(test_start - settle, 0), n
        take_hi = min(take[1] + landing_lead, plant_lo)
        ctrl = np.concatenate([np.arange(0, take_hi), np.arange(take_hi, plant_lo)[::stride]])
        land_lo = plant_lo
    else:
        raise ValueError(f"maneuver must be 'takeoff' or 'landing'; got {maneuver!r}")

    return SimpleNamespace(
        takeoff_run=take, landing_run=land, maneuver=maneuver,
        test=np.arange(test_start, test_end),
        plant=np.arange(plant_lo, plant_hi),
        ctrl=ctrl, test_start=test_start, test_end=test_end,
        plant_hi=plant_hi, land_lo=land_lo)


def make_cross_flight_split(df, n_train_flight, cfg, test_len=600, test_offset=14, settle=350,
                            landing_lead=2000, cruise_stride=3, maneuver="takeoff"):
    """
    rows [0, n_train_flight) are flight 1, the rest flight 2.
      ctrl  : all of flight 1 (both lift phases in full + strided cruise)
      test  : the maneuver window of flight 2
      plant : flight-2 block around the test window (same rule as make_regime_split)
    """
    n1 = int(n_train_flight)
    f1 = df.iloc[:n1].reset_index(drop=True)
    f2 = df.iloc[n1:].reset_index(drop=True)
    t1, l1 = takeoff_landing_runs(f1, cfg)
    stride = max(int(cruise_stride), 1)
    take_hi = min(t1[1] + landing_lead, n1)
    land_lo = max(take_hi, l1[0] - landing_lead)
    ctrl = np.concatenate([np.arange(0, take_hi), np.arange(take_hi, land_lo)[::stride], np.arange(land_lo, n1)])

    s2 = make_regime_split(f2, cfg, test_len, test_offset, settle, landing_lead, cruise_stride, maneuver)
    return SimpleNamespace(
        takeoff_run=s2.takeoff_run, landing_run=s2.landing_run, maneuver=maneuver,
        test=s2.test + n1, plant=s2.plant + n1, ctrl=ctrl,
        test_start=s2.test_start + n1, test_end=s2.test_end + n1,
        plant_hi=s2.plant_hi + n1, land_lo=land_lo, n_train_flight=n1)


def blocked_split(idx, block=100, val_every=5, buffer=10, strat=None):
    """
    blocked hold-out: every `val_every`-th block of `block` consecutive rows is validation;
    training rows within `buffer` rows of a validation block are removed (autocorrelation guard).
    Returns (train_idx, val_idx, val_is_selection); `strat` is a per-row array (indexed by
    absolute row) used to stratify the selection/calibration halves.
    """
    idx = np.asarray(idx)
    bid = idx // block
    is_val = (bid % val_every) == (val_every - 1)
    val_blocks = np.unique(bid[is_val])
    pos = idx % block
    near_val = (np.isin(bid + 1, val_blocks) & (pos >= block - buffer)) | \
               (np.isin(bid - 1, val_blocks) & (pos < buffer))
    train = idx[~is_val & ~near_val]
    val = idx[is_val]
    # selection/calibration assignment: rank validation blocks by `strat` (e.g. lift activity)
    # and alternate, so both halves contain every regime
    if strat is None:
        key = np.zeros(len(val_blocks))
    else:
        strat = np.asarray(strat, float)
        key = np.array([strat[idx[bid == b]].mean() for b in val_blocks])
    order = np.argsort(-key, kind="stable")
    block_is_sel = np.zeros(len(val_blocks), bool)
    block_is_sel[order[::2]] = True
    ordinal = np.searchsorted(val_blocks, bid[is_val])
    return train, val, block_is_sel[ordinal]