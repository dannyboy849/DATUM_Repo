"""
src/simulation/power_model.py

Independent electrical-power EVALUATOR for closed-loop energy reporting.

Why not the MPC's own proxy?  The controllers minimise  P ~= V * sum_i W_i * u_i^2  (W_diag);
reporting energy with the same expression is circular. This evaluator has a different
functional form AND extra inputs (ground speed, climb rate) that the objective never sees,
and it is fitted to the logged battery power (bat_volt*bat_cur) on all rows EXCEPT the held-out
test maneuver (plus a buffer), so it has never seen the maneuver it is used to score.

The physics model exported with the airframe (rft_engine.py / AERO_PARAMS) was evaluated first and
rejected: it reproduces mean power over the whole flight (energy ratio 1.07) but has no
sample-level skill (correlation with measured power ~0.0 over the flight, negative on lift-active rows),
so it cannot rank controllers. `validate_physics_reference` reproduces that check.
"""
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _features(U, X, state_vars, lift_idx, push_idx):
    Un = np.clip((np.asarray(U, float) - 1000.0) / 1000.0, 0.0, 1.0)
    v = np.hypot(X[:, state_vars.index("x_speed")], X[:, state_vars.index("y_speed")])
    vz = X[:, state_vars.index("bar_cr")]
    lift = Un[:, lift_idx].mean(axis=1)
    push = Un[:, push_idx[0]] if len(push_idx) else np.zeros(len(Un))
    return np.column_stack([Un, Un ** 2, lift ** 3, v, v ** 3, vz, np.maximum(vz, 0.0), push * v])


class PowerEvaluator:
    def __init__(self, model, state_vars, lift_idx, push_idx, quality):
        self.model, self.state_vars = model, list(state_vars)
        self.lift_idx, self.push_idx, self.quality = list(lift_idx), list(push_idx), quality

    def power(self, u_hist, x_hist, x0=None):
        """per-step power [W]. Power at step k uses the state BEFORE the step (x_k) and command u_k."""
        U = np.asarray(u_hist, float); X = np.asarray(x_hist, float)
        if x0 is not None:
            X = np.vstack([np.asarray(x0, float)[None, :], X[:-1]])
        P = self.model.predict(_features(U, X, self.state_vars, self.lift_idx, self.push_idx))
        return np.maximum(P, 0.0)


def fit_power_evaluator(df, input_vars, state_vars, motor_types, exclude, holdout=None, alpha=1.0,
                        power_col=("bat_volt", "bat_cur")):
    """
    exclude : (lo, hi) row range NOT used for fitting (the test maneuver plus a buffer)
    holdout : row indices on which to report out-of-sample quality (normally the test maneuver)
    """
    lift_idx = [i for i, t in enumerate(motor_types) if t == "lift"]
    push_idx = [i for i, t in enumerate(motor_types) if t == "pusher"]
    P = (df[power_col[0]] * df[power_col[1]]).to_numpy(float)
    U = df[list(input_vars)].to_numpy(float); X = df[list(state_vars)].to_numpy(float)
    F = _features(U, X, list(state_vars), lift_idx, push_idx)
    keep = np.ones(len(df), bool); keep[max(exclude[0], 0):exclude[1]] = False
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(F[keep], P[keep])
    quality = {}
    if holdout is not None:
        h = np.asarray(holdout, int); p = model.predict(F[h]); e = p - P[h]
        quality = {"corr": float(np.corrcoef(p, P[h])[0, 1]), "rmse_w": float(np.sqrt(np.mean(e ** 2))),
                       "bias_w": float(e.mean()), "energy_ratio": float(p.sum() / P[h].sum()), "n": len(h)}
        print(f"[power] independent evaluator, held-out maneuver: corr={quality['corr']:.2f}  "
              f"RMSE={quality['rmse_w']:.0f} W  bias={quality['bias_w']:+.0f} W  energy ratio={quality['energy_ratio']:.2f}")
    return PowerEvaluator(model, state_vars, lift_idx, push_idx, quality)


def expand_to_motors(u_hist, input_types, evaluator):
    """MPC inputs [pusher, collective lift, attitude commands...] -> raw 5-motor PWM matrix the evaluator was fitted on"""
    U = np.asarray(u_hist, float)
    if input_types is None or "att_cmd" not in list(input_types):
        return U
    n_m = len(evaluator.lift_idx) + len(evaluator.push_idx)
    M = np.full((len(U), n_m), 1000.0)
    types = list(input_types)
    if "pusher" in types and evaluator.push_idx:
        M[:, evaluator.push_idx[0]] = U[:, types.index("pusher")]
    if "lift" in types:
        M[:, evaluator.lift_idx] = U[:, [types.index("lift")]]
    return M


def attach_independent_energy(results, evaluator, dT, x0, input_types=None):
    """adds power_indep_w / energy_indep_wh_hist to every closed-loop result and prints a table"""
    print("\n" + "=" * 78)
    print("ENERGY (independent evaluator)  --  relative comparison; see held-out quality above")
    print("=" * 78)
    print(f"{'Controller':<26}{'Energy [Wh]':>14}{'Mean power [W]':>17}{'vs Lin MPC [%]':>14}")
    ref = None
    for name, res in results.items():
        if "u_hist" not in res or "x_hist" not in res:
            continue
        P = evaluator.power(expand_to_motors(res["u_hist"], input_types, evaluator), res["x_hist"], x0)
        res["power_indep_w"] = P
        res["energy_indep_wh_hist"] = np.cumsum(P) * dT / 3600.0
        if name == "Linear MPC":          # reference: the nominal MPC (a diverging baseline is no reference)
            ref = res["energy_indep_wh_hist"][-1]
    for name, res in results.items():
        if "energy_indep_wh_hist" not in res:
            continue
        e = float(res["energy_indep_wh_hist"][-1])
        rel = f"{100.0 * (e - ref) / ref:+.1f}" if ref else "n/a"
        print(f"{name:<26}{e:14.3f}{float(res['power_indep_w'].mean()):17.1f}{rel:>14}")
    print("=" * 78)


# ---------------------------------------------------------------- reference check of the physics model
def validate_physics_reference(df, aero_params):
    """reproduces the check that led to rejecting the airframe physics model as an evaluator.
    ASSUMES lift_proxy = mean lift-motor (PWM-1000)/1000 and airspeed = ground speed (the definition is not
    stated in rft_engine.py)."""
    P, B, FW, V = aero_params["vtol"], aero_params["battery"], aero_params["fw"], aero_params["vehicle"]
    U = np.clip((df[[f"RCOU_{i}" for i in range(1, 6)]].to_numpy(float) - 1000.0) / 1000.0, 0.0, 1.0)
    v = np.hypot(df.x_speed, df.y_speed).to_numpy(); meas = (df.bat_volt * df.bat_cur).to_numpy()
    lp, push = U[:, 1:].mean(1), U[:, 0]
    vv = np.maximum(v, 0.5); rho, S, m = B["rho_kgm3"], B["wing_area_m2"], V["mass_kg"]
    re = rho * vv * V["mean_chord_m"] / B["mu_pa_s"]
    cf = lambda r: np.where(r < 5e5, 1.328 / np.sqrt(r), 0.074 / r ** 0.2)
    cd0 = FW["cd0"] * np.clip(cf(re) / cf(FW["reynolds_ref"]), 0.25, 4.0)
    cl = m * 9.80665 / (0.5 * rho * vv ** 2 * S)
    p_fw = 0.5 * rho * vv ** 2 * S * (cd0 + FW["k"] * cl ** 2) * vv / FW["eta"] + B["avionics_power_w"]
    ln = np.clip((lp - P["lift_min"]) / P["lift_span"], 0, 1)
    p_vt = (P["p_idle_w"] + P["k_lift_w"] * ln ** P["lift_exp"] + P["k_lift_v_w_per_ms"] * ln * v
            + P["k_drag_w_per_ms3"] * v ** 3 + P["k_push_w"] * np.clip(push, 0, 1))
    pred = np.where(lp > P["lift_min"], p_vt, p_fw)
    print(f"[power] physics reference vs measured: corr={np.corrcoef(pred, meas)[0, 1]:.2f}  "
          f"energy ratio={pred.sum() / meas.sum():.2f}  (corr ~0 => cannot rank controllers)")
    return SimpleNamespace(corr=float(np.corrcoef(pred, meas)[0, 1]), energy_ratio=float(pred.sum() / meas.sum()))