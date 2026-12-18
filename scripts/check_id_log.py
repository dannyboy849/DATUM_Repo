"""
scripts/check_id_log.py

is a flight log usable for identifying the vehicle's input effects? (the paper's identifiability evidence for the
takeoff transition; copied from CARA, where it checks identification flights)

per regime (hover = lift motors on, wing-borne = off):
  excitation : R^2 of each input from the state (diagnostic only: an attitude target stays well explained by the
               state even with good excitation; the sign checks decide)
  signs      : the input effects the controller's nominal model needs, fitted as train.py fits them, each with the
               share of block-bootstrap refits that give the physical sign. "usable" = every check >= 90 %

usage:  python3 scripts/check_id_log.py VTOL_2026_v1.csv [more.csv ...]      (files in data/processed/)
        python3 scripts/check_id_log.py a.csv b.csv --together                 (the flights as one training set)
        python3 scripts/check_id_log.py VTOL_2026_v1.csv VTOL_2026_v2.csv SITL_VTOL_f1_id.csv --json outputs/identifiability.json
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])
from src.data.prepare import prepare_mpc_data  # noqa: E402
from src.data.segments import lift_columns  # noqa: E402
from src.models.nominal import H_STATES, NominalModel  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.io import load_csv  # noqa: E402
from src.utils.vehicle import apply_vehicle_to_cfg  # noqa: E402

# (regime, state row in the heading-frame nominal, input, expected sign, meaning)
CHECKS = [
    ("hover", "bar_cr", "lift_collective", +1, "more lift -> climbs"),
    ("hover", "v_fwd", "att_des_pitch", -1, "nose down -> accelerates forward"),
    ("hover", "att_act_pitch", "att_des_pitch", +1, "pitch command -> pitch"),
    ("hover", "att_act_roll", "att_des_roll", +1, "roll command -> roll"),
    ("wing", "v_fwd", "RCOU_1", +1, "more pusher -> faster"),
    ("wing", "bar_cr", "att_des_pitch", +1, "nose up -> climbs"),
    ("wing", "att_act_pitch", "att_des_pitch", +1, "pitch command -> pitch"),
    ("wing", "att_act_roll", "att_des_roll", +1, "roll command -> roll"),
]


def _r2(U, X):
    """share of each input's variance explained linearly by the state"""
    A = np.column_stack([X, np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, U, rcond=None)
    res = U - A @ coef
    return 1.0 - res.var(axis=0) / np.maximum(U.var(axis=0), 1e-12)


def check(df, cfg, sv, n_boot=50, block=100, seed=0):
    iv = list(cfg.input_vars)
    lift = (df[lift_columns(cfg)].max(axis=1) > 1100).to_numpy()
    regimes = {"hover": lift, "wing": ~lift}
    rng = np.random.default_rng(seed)
    out = {"rows": {k: int(m.sum()) for k, m in regimes.items()}, "excitation_r2": {}, "signs": []}
    for name, m in regimes.items():
        d = df[m].reset_index(drop=True)
        if len(d) < 300:
            continue
        out["excitation_r2"][name] = dict(zip(iv, np.round(_r2(d[iv].to_numpy(float), d[sv].to_numpy(float)), 3)))
        blocks = np.arange(len(d)) // block
        nb = blocks.max() + 1
        fits = [NominalModel.fit(d, sv, iv, cfg)]
        for _ in range(n_boot):
            pick = rng.integers(0, nb, nb)
            fits.append(NominalModel.fit(pd.concat([d[blocks == b] for b in pick], ignore_index=True), sv, iv, cfg))
        for reg, state, inp, sign, meaning in CHECKS:
            if reg != name:
                continue
            g = np.array([f.B[H_STATES.index(state), iv.index(inp)] for f in fits])
            out["signs"].append({"regime": reg, "check": meaning, "gain": float(g[0]),
                                 "correct_sign_share": float(np.mean(np.sign(g[1:]) == sign))})
    out["usable"] = bool(out["signs"]) and all(c["correct_sign_share"] >= 0.9 for c in out["signs"])
    return out


def report(label, r):
    print(f"\n== {label}   rows: hover {r['rows']['hover']}, wing-borne {r['rows']['wing']}")
    for reg, r2 in r["excitation_r2"].items():
        print(f"   excitation R^2 ({reg:5s}): " + "  ".join(f"{k} {v:.2f}" for k, v in r2.items()))
    for c in r["signs"]:
        ok = "ok " if c["correct_sign_share"] >= 0.9 else "BAD"
        print(f"   {ok} {c['regime']:5s} {c['check']:34s} gain {c['gain']:+.5f}  right sign in "
              f"{100 * c['correct_sign_share']:3.0f}% of refits")
    print(f"   -> {'usable' if r['usable'] else 'NOT usable'} for identification")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--together", action="store_true", help="also check all flights as one training set")
    ap.add_argument("--boot", type=int, default=50)
    ap.add_argument("--json", help="write every result to this file")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = apply_vehicle_to_cfg(load_config("base", "dataset", "model", "mpc"), "vtol")
    dfs, results = [], {}
    for f in a.files:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            d, _, sv, _ = prepare_mpc_data(load_csv(Path(cfg.paths.data_processed) / f), cfg)
        dfs.append(d)
        results[f] = check(d, cfg, sv, n_boot=a.boot)
        report(f, results[f])
    if a.together and len(dfs) > 1:
        results["together"] = check(pd.concat(dfs, ignore_index=True), cfg, sv, n_boot=a.boot)
        report("all flights together", results["together"])
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
        print(f"\n-> {a.json}")


if __name__ == "__main__":
    main()
