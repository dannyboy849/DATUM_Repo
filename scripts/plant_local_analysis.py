"""
scripts/plant_local_analysis.py

reviewer analysis of the learned evaluation plants (paper: subsec:res_local, tab:local):
  - 1-s prediction spread of the five plants (main seed 42 + plant43-46) along the logged flight and along
    the closed-loop runs (mpc_comparison_results__logged_wind.pkl of the main plant, earlier protocol)
  - spectral radius of the closed loop linearized at hover / wing-borne samples: unconstrained mpc gain on the
    nominal model, applied to the nominal model and to each plant, for several horizons

usage:  python3 scripts/plant_local_analysis.py [run_root]     (default outputs/experiments; needs the --revision runs)
output: <run_root>/plant_analysis.json
"""
import sys, io, contextlib, warnings, pickle
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
import numpy as np
import DATUM
import src.evaluation.comparison as cmp

RUN = sys.argv[1] if len(sys.argv) > 1 else "outputs/experiments"
cap = {}
_orig_plant = cmp.make_casadi_symbolic_plant
def plant_hook(**kw):
    fn = _orig_plant(**kw)
    cap["plant"], cap["A"], cap["B"], cap["b"], cap["nominal"] = fn, kw["A"], kw["B"], kw["b"], kw["nominal"]
    return fn
cmp.make_casadi_symbolic_plant = plant_hook
_orig_run = DATUM.run_mpc_comparison
def run_hook(**kw):
    cap["df_test"], cap["input_vars"], cap["state_vars"] = kw["df_test"], list(kw["input_vars"]), list(kw["state_vars"])
    return _orig_run(**kw)
DATUM.run_mpc_comparison = run_hook

out = {}
for man in ("takeoff", "landing"):
    for p, d in [(42, f"{man}_s42")] + [(q, f"plant{q}_{man}_s42") for q in (43, 44, 45, 46)]:
        over = {"model.test_maneuver": man, "seed": 42, "mpc.make_plots": False, "mpc.exact_reference": False,
                "mpc.dense_matched": False, "mpc.only_controllers": ["__none__"], "mpc.n_sim_steps": 500}
        if p != 42:
            over["plant_seed"] = p
        cap.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            DATUM.main(overrides=over, run_dir=f"{RUN}/{d}", scenarios=[("diag", {})])
        out[(man, p)] = dict(cap)
        print(man, p, "captured", flush=True)


# ---- analysis (plant closures are not picklable, so it runs in the same process)
import json, joblib
import numpy as np
from scipy.linalg import solve_discrete_are
import yaml
from types import SimpleNamespace

P_IDS = [42, 43, 44, 45, 46]
H = 10
res = {}

def roll(pl, x0, U, k0, h=H):
    x = np.asarray(x0, float)
    for j in range(h):
        x = pl.peek(k0 + j, x, U[j])
    return x

def jac(f, x, u, ex, eu):
    fx = np.array([(f(x + ex[i] * np.eye(len(x))[i], u) - f(x - ex[i] * np.eye(len(x))[i], u)) / (2 * ex[i]) for i in range(len(x))]).T
    fu = np.array([(f(x, u + eu[i] * np.eye(len(u))[i]) - f(x, u - eu[i] * np.eye(len(u))[i])) / (2 * eu[i]) for i in range(len(u))]).T
    return fx, fu

cfg = SimpleNamespace(mpc=SimpleNamespace(**yaml.safe_load(open('configs/mpc.yaml'))))
u_min, u_max = np.array(cfg.mpc.u_min, float), np.array(cfg.mpc.u_max, float)
span = u_max - u_min
Qd = np.array(cfg.mpc.Q_weights, float)
R = float(cfg.mpc.R_weight) * (1000.0 / span) ** 2 * float(cfg.mpc.beta)
Rr = float(cfg.mpc.rate_weight) * (1000.0 / span) ** 2
N_h, qf = int(cfg.mpc.horizon), float(cfg.mpc.terminal_scale)

def mpc_gain(A, B):
    """first-step gain of the unconstrained mpc (rate penalty -> state [e; u_prev]): w = -K [e; v]"""
    n, m = B.shape
    Ab = np.block([[A, np.zeros((n, m))], [np.zeros((m, n + m))]]); Bb = np.vstack([B, np.eye(m)])
    Qs = np.diag(np.concatenate([Qd, Rr])); Rw = np.diag(R + Rr); Nc = np.vstack([np.zeros((n, m)), -np.diag(Rr)])
    P = np.diag(np.concatenate([qf * Qd, np.zeros(m)]))
    for _ in range(N_h):
        G = Rw + Bb.T @ P @ Bb
        K = np.linalg.solve(G, Bb.T @ P @ Ab + Nc.T)
        P = Qs + Ab.T @ P @ Ab - (Ab.T @ P @ Bb + Nc) @ K
    return K

MODES = []
def closed_rho(A, B, K, tag=""):
    n, m = B.shape
    Ab = np.block([[A, np.zeros((n, m))], [np.zeros((m, n + m))]]); Bb = np.vstack([B, np.eye(m)])
    w, V = np.linalg.eig(Ab - Bb @ K)
    for i in np.argsort(-np.abs(w))[:3]:
        if abs(w[i]) > 0.999:
            v = np.abs(V[:n, i]); top = np.argsort(-v)[:3]
            MODES.append((tag, round(float(abs(w[i])), 4), [(SV[j], round(float(v[j] / v.max()), 2)) for j in top]))
    return float(np.max(np.abs(w)))

for man in ("takeoff", "landing"):
    c0 = out[(man, 42)]
    sv, iv, df = c0["state_vars"], c0["input_vars"], c0["df_test"].reset_index(drop=True)
    SV = sv
    pl = [out[(man, p)]["plant"] for p in P_IDS]
    ia, iN, iE = sv.index("bar_alt"), sv.index("north_pos"), sv.index("east_pos")
    ipos = [iN, iE, ia]
    T = 500
    xl, ul = df[sv].to_numpy(float)[:T + 1], df[iv].to_numpy(float)[:T + 1]
    seqs = {"Logged flight": (xl, ul)}
    d = joblib.load(f"{RUN}/{man}_s42/models/mpc_comparison_results__logged_wind.pkl")
    for name in ("LQR", "Linear MPC", "Offset-free MPC", "Linear MPC + MLP", "DATUM"):
        if name in d["results"]:
            seqs[name] = (np.asarray(d["results"][name]["x_hist"], float), np.asarray(d["results"][name]["u_hist"], float))
    lo, hi = np.quantile(ul, 0.005, axis=0), np.quantile(ul, 0.995, axis=0)
    rows = {}
    for name, (X, U) in seqs.items():
        n = min(len(U), len(X) - 1, T) - H
        spread_pos, spread_h, err_pos = [], [], []
        for k in range(0, n, 5):
            pr = np.array([roll(p, X[k], U[k:k + H], k) for p in pl])
            m = pr[:, ipos].mean(0)
            spread_pos.append(np.sqrt(np.mean(np.sum((pr[:, ipos] - m) ** 2, 1))))
            spread_h.append(pr[:, ia].std())
            err_pos.append(np.linalg.norm(pr[0, ipos] - X[k + H, ipos]))     # plant 42 against what happened
        out_env = float(np.mean(np.any((U[:n] < lo) | (U[:n] > hi), axis=1)) * 100)
        rows[name] = dict(spread_pos=float(np.mean(spread_pos)), spread_h=float(np.mean(spread_h)),
                          err42=float(np.mean(err_pos)), outside_logged_inputs_pct=out_env)
        print(man, f"{name:18s} 1-s plant spread pos {rows[name]['spread_pos']:6.2f} m  alt {rows[name]['spread_h']:5.2f} m"
              f"  inputs outside logged range {out_env:5.1f}%", flush=True)
    # local closed-loop stability at hover and wing-borne trim points of this maneuver
    gs = np.hypot(df["x_speed"], df["y_speed"]); agl = df["bar_alt"] - df["bar_alt"].min()
    trims = {}
    hv = np.where((gs < 1.5) & (agl > 5))[0]
    cr = np.where((gs > 17) & (gs < 26) & (df["att_act_roll"].abs() < 5))[0]
    if len(hv): trims["hover"] = int(hv[len(hv) // 2])
    if len(cr): trims["wing-borne"] = int(cr[len(cr) // 2])
    nom = c0["nominal"]
    fnom = lambda x, u: np.asarray(nom.step_numpy(x, u), float).ravel()
    ex = np.maximum(1e-3, 1e-3 * np.abs(df[sv].std().to_numpy())); eu = np.maximum(1e-2, 1e-3 * span)
    stab = {}
    for tname, k in trims.items():
        x0, u0 = df[sv].to_numpy(float)[k], df[iv].to_numpy(float)[k]
        An, Bn = jac(fnom, x0, u0, ex, eu)
        K = mpc_gain(An, Bn)
        Kl = None
        try:
            Pl = solve_discrete_are(An, Bn, np.diag(Qd), np.diag(R)); Kl = np.linalg.solve(np.diag(R) + Bn.T @ Pl @ Bn, Bn.T @ Pl @ An)
        except Exception:
            pass
        rec = {"open_loop_nominal": float(np.max(np.abs(np.linalg.eigvals(An)))), "mpc_on_nominal": closed_rho(An, Bn, K, f"{man} {tname} mpc/nominal")}
        for p, plant in zip(P_IDS, pl):
            Ap, Bp = jac(lambda x, u: plant.peek(k, x, u), x0, u0, ex, eu)
            rec[f"open_loop_plant{p}"] = float(np.max(np.abs(np.linalg.eigvals(Ap))))
            rec[f"mpc_on_plant{p}"] = closed_rho(Ap, Bp, K, f"{man} {tname} mpc/plant{p}")
            if Kl is not None:
                rec[f"lqr_on_plant{p}"] = float(np.max(np.abs(np.linalg.eigvals(Ap - Bp @ Kl))))
        n0 = N_h
        for nh in (25, 40, 100, 300):
            N_h = nh
            Kh = mpc_gain(An, Bn)
            rec[f"N{nh}_nominal"] = closed_rho(An, Bn, Kh)
            for p, plant in zip(P_IDS, pl):
                Ap, Bp = jac(lambda x, u: plant.peek(k, x, u), x0, u0, ex, eu)
                rec[f"N{nh}_plant{p}"] = closed_rho(Ap, Bp, Kh)
        N_h = n0
        stab[tname] = rec
        print(man, tname, json.dumps({a: round(b, 4) for a, b in rec.items()}), flush=True)
    res[man] = {"disagreement": rows, "stability": stab, "trim_index": trims}

res["modes"] = MODES
json.dump(res, open(f"{RUN}/plant_analysis.json", "w"), indent=1)
print("wrote", f"{RUN}/plant_analysis.json")
