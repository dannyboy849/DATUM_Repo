"""
tests/test_core.py

fast checks of the pieces most likely to break silently. run from the repo root:
    python3 -m pytest tests        (or)        python3 tests/test_core.py
"""
import contextlib
import importlib
import io
import pkgutil
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def test_all_modules_import():
    import src
    for m in pkgutil.walk_packages(src.__path__, "src."):
        _quiet(importlib.import_module, m.name)


def _toy_model(mode):
    from sklearn.neural_network import MLPRegressor

    from src.control.model import _make_do_mpc_model
    from src.models.bundle_loader import mlp_to_casadi
    rng = np.random.default_rng(0)
    sv, iv = ["bar_alt", "x_speed", "y_speed"], ["u1", "u2"]
    feats = sv + iv + ["windSpeed"]
    A = -0.05 * np.eye(3); B = 0.01 * rng.standard_normal((3, 2)); b = np.zeros(3)
    mlp = MLPRegressor(hidden_layer_sizes=(8,), activation="tanh", max_iter=50, random_state=0)
    _quiet(mlp.fit, rng.standard_normal((200, len(feats))), rng.standard_normal((200, 2)))
    fn = _quiet(mlp_to_casadi, mlp, "toy")
    m = _quiet(_make_do_mpc_model, A, B, b, casadi_residual=fn, feat_scaler_mean=np.zeros(len(feats)),
               feat_scaler_std=np.ones(len(feats)), residual_y_std=np.ones(3), selected_residual_indices=[1, 2],
               feature_list=feats, state_vars=sv, input_vars=iv, residual_mode=mode)
    return m, mlp, feats


def test_rti_model_matches_exact_step_at_linearisation_point():
    """the assembled do-mpc rti rhs (c, Jx, Ju packed as tvps) equals the exact full step at the point,
    and the jacobians match finite differences"""
    from src.control.rti import ResidualRTI
    m, _, _ = _toy_model("rti")
    info = m.datum_rti
    rti = ResidualRTI(info, 3, np.zeros(2))
    rng = np.random.default_rng(1)
    for _ in range(5):
        x, u, aux = rng.standard_normal(3), rng.standard_normal(2), rng.standard_normal(len(info["aux_names"]))
        R, JX, JU = (np.asarray(v) for v in rti._lin(np.tile(x[:, None], 4), np.tile(u[:, None], 4),
                                                     np.tile(aux[:, None], 4)))
        Jx, Ju = JX[:, :3], JU[:, :2]
        tv = m.tvp(0)
        tv["windSpeed"] = aux[0]
        tv["res_c"] = R[:, 0] - Jx @ x - Ju @ u
        tv["res_Jx"] = Jx.reshape(-1, order="F")
        tv["res_Ju"] = Ju.reshape(-1, order="F")
        rhs = np.asarray(m._rhs_fun(x, u, [], tv, m.p(0), [])).ravel()
        exact = np.asarray(info["step_fn"](x, u, aux)).ravel()
        assert np.allclose(rhs, exact, atol=1e-10)
        eps = 1e-6
        fd = np.column_stack([(np.asarray(info["res_fn"](x + eps * e, u, aux)).ravel()
                               - np.asarray(info["res_fn"](x - eps * e, u, aux)).ravel()) / (2 * eps)
                              for e in np.eye(3)])
        assert np.allclose(fd, Jx, atol=1e-6)


def test_gp_casadi_matches_sklearn():
    from src.models.gp_residual import GPResidual
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 4)); Y = np.column_stack([np.sin(X[:, 0]), X[:, 1] * X[:, 2]])
    gp = GPResidual(n_points=80).fit(X, Y)
    fn = gp.to_casadi()
    Z = rng.standard_normal((6, 4))
    cas = np.array([np.asarray(fn(z)).ravel() for z in Z])
    assert np.allclose(cas, gp.predict(Z), atol=1e-9)


def test_observer_tracks_constant_offset():
    from src.control.observer import DisturbanceObserver
    sv = ["bar_alt", "x_speed", "north_pos"]
    offset = np.array([0.2, -0.1, 0.0])
    obs = DisturbanceObserver(lambda x, u: x, sv, lam=0.5)
    x = np.zeros(3)
    obs.set_x0(x); obs.u_prev = np.zeros(1)
    for _ in range(40):
        x = x + offset
        obs.set_x0(x)
    assert np.allclose(obs.d[:2], offset[:2], atol=1e-6) and obs.d[2] == 0.0


def test_regime_split_disjoint():
    """takeoff and landing hold-outs never overlap the controller pool or the plant-twin block."""
    from types import SimpleNamespace

    import pandas as pd

    from src.data.segments import make_regime_split
    n = 5000
    lift = np.full(n, 1000.0); lift[30:300] = 1500.0; lift[4400:4800] = 1500.0
    df = pd.DataFrame({"m1": lift})
    cfg = SimpleNamespace(vehicle_profile=SimpleNamespace(motor_types=["lift"]), motor_vars=["m1"], input_vars=["m1"])
    for man in ("takeoff", "landing"):
        sp = make_regime_split(df, cfg, test_len=300, maneuver=man)
        test, ctrl, plant = set(sp.test), set(sp.ctrl), set(sp.plant)
        assert not (test & ctrl) and not (plant & ctrl) and test <= plant


def test_selection_rules():
    from src.evaluation.horizon_skill import apply_selection_rule
    sv = ["bar_alt", "x_speed", "y_speed", "z_speed", "att_act_pitch", "yaw_sin", "yaw_cos", "north_pos"]
    skill = [0.7, 0.0, 0.1, 0.3, 0.45, 0.05, -0.1, 0.94]
    rep = {s: {"skill_nominal": k} for s, k in zip(sv, skill)}
    gate = np.array([0, 1, 1, 0, 0, 1, 1, 0], float)              # 3 units: x, y, heading
    pick = lambda r, **kw: [s for s, v in zip(sv, apply_selection_rule(r, gate, rep, sv, **kw)) if v]  # noqa: E731
    assert pick("gate") == ["x_speed", "y_speed", "yaw_sin", "yaw_cos"]
    assert pick("largest_error") == ["x_speed", "y_speed", "yaw_sin", "yaw_cos"]
    assert pick("poor_skill") == ["x_speed", "y_speed", "z_speed", "att_act_pitch", "yaw_sin", "yaw_cos"]
    assert pick("physical") == ["x_speed", "y_speed", "z_speed"]
    r = pick("random", seed=3)
    assert len(r) - ("yaw_sin" in r) == 3 and ("yaw_sin" in r) == ("yaw_cos" in r)
    assert len(pick("all")) == len(sv)

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
