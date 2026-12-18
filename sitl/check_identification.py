"""
sitl/check_identification.py

checks the nominal model identified from a training log before any closed loop: (1) does more lift command
make it climb from hover, (2) does it hold altitude at the trim command, (3) 1-s open-loop error on the test
takeoff. same preparation, split and fit as DATUM.py.

usage (datum venv):  python3 sitl/check_identification.py SITL_VTOL_f1.csv SITL_VTOL_f2.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.prepare import prepare_mpc_data  # noqa: E402
from src.data.segments import blocked_split, lift_columns, make_cross_flight_split  # noqa: E402
from src.models.nominal import NominalModel  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.io import load_csv  # noqa: E402
from src.utils.vehicle import apply_vehicle_to_cfg, select_vehicle  # noqa: E402


def check(train_file, test_file):
    cfg = load_config("base", "dataset", "model", "mpc")
    cfg.dataset.train_file = train_file
    cfg = apply_vehicle_to_cfg(cfg, select_vehicle(cfg))
    d1, _, sv, _ = prepare_mpc_data(load_csv(Path("data/processed") / train_file), cfg)
    d2, _, _, _ = prepare_mpc_data(load_csv(Path("data/processed") / test_file), cfg)
    n1 = len(d1)
    df = pd.concat([d1, d2.reindex(columns=d1.columns)], ignore_index=True)
    sp = make_cross_flight_split(df, n1, cfg, maneuver="takeoff")
    lift = df[lift_columns(cfg)].max(axis=1).to_numpy() > 1100
    tr, _, _ = blocked_split(sp.ctrl, strat=lift.astype(float))
    dtr = df.iloc[tr].reset_index(drop=True)
    nom = NominalModel.fit(dtr, sv, cfg.input_vars, cfg)
    iv = list(cfg.input_vars)
    hov = dtr[(dtr[lift_columns(cfg)].max(axis=1) > 1100) & (np.hypot(dtr.x_speed, dtr.y_speed) < 3)]
    u_trim = hov[iv].median().to_numpy(float)

    x = np.zeros(len(sv)); x[sv.index("bar_alt")] = 30.0; x[sv.index("yaw_cos")] = 1.0
    def climb_after(du_lift, steps=20):
        u = u_trim.copy(); u[iv.index("lift_collective")] += du_lift
        xx = x.copy()
        for _ in range(steps):
            xx = nom.step_numpy(xx, u)[0]
        return xx[sv.index("bar_alt")] - 30.0, xx[sv.index("bar_cr")]

    t = df.iloc[sp.test]
    X, U = t[sv].to_numpy(float), t[iv].to_numpy(float)
    ip = [sv.index(k) for k in ("north_pos", "east_pos", "bar_alt")]
    errs = []
    for k0 in range(0, len(X) - 10, 10):
        xx = X[k0].copy()
        for k in range(k0, k0 + 10):
            xx = nom.step_numpy(xx, U[k])[0]
        errs.append(np.linalg.norm(xx[ip] - X[k0 + 10][ip]))
    lift_share = 100 * lift[tr].mean()
    print(f"{train_file:26s} train rows {len(tr):6d}  lift-active {lift_share:4.1f}%  u_trim {np.round(u_trim, 0)}")
    for du in (0, 100, -100):
        dh, cr = climb_after(du)
        print(f"   hover, lift {du:+4d} us for 2 s -> altitude change {dh:+6.2f} m, climb rate {cr:+5.2f} m/s")
    print(f"   1-s open-loop 3-d error on the test takeoff: mean {np.mean(errs):.2f} m, p90 {np.percentile(errs, 90):.2f} m")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    test = sys.argv[-1]
    for f in sys.argv[1:-1]:
        check(f, test)
