"""
src/evaluation/experiment_metrics.py

per-run closed-loop metrics and seed aggregation (mean +- 95 % ci, paired differences vs datum)
"""
import numpy as np
import pandas as pd
from scipy import stats

TRACK_STATES = ["bar_alt", "bar_cr", "x_speed", "y_speed", "z_speed", "att_act_pitch", "att_act_roll"]
# nrmse floors [m, m/s, deg]: a hovering reference has ~0 spread, which would blow up rmse / std(ref)
NRMSE_FLOOR = {"bar_alt": 1.0, "bar_cr": 0.5, "x_speed": 1.0, "y_speed": 1.0, "z_speed": 0.5,
               "att_act_pitch": 2.0, "att_act_roll": 2.0, "north_pos": 2.0, "east_pos": 2.0}


def run_metrics(results, ref_traj, state_vars, dT, u_min, u_max):
    """one row per controller."""
    ref = np.asarray(ref_traj, float)
    sv = list(state_vars)
    u_min, u_max = np.asarray(u_min, float), np.asarray(u_max, float)
    span = u_max - u_min
    rows = []
    for name, r in results.items():
        X = np.asarray(r["x_hist"], float)
        n = min(len(X), len(ref))
        E = X[:n] - ref[:n]
        row = {"controller": name}
        for s in TRACK_STATES:
            if s in sv:
                row[f"rmse_{s}"] = float(np.sqrt(np.mean(E[:, sv.index(s)] ** 2)))
        ip = [sv.index(s) for s in ("north_pos", "east_pos", "bar_alt")]
        d3 = np.sqrt(np.sum(E[:, ip] ** 2, axis=1))
        row["rmse_pos3d"] = float(np.sqrt(np.mean(d3 ** 2)))
        row["fte_m"] = float(d3[-1])                 # final trajectory error: 3-d distance at the last step
        row["max_pos3d"] = float(d3.max())
        idx = [sv.index(s) for s in NRMSE_FLOOR if s in sv]
        ref_sd = np.maximum(ref[:n].std(0), [NRMSE_FLOOR.get(s, 1e-2) for s in sv])
        row["nrmse"] = float(np.mean(np.sqrt(np.mean(E[:, idx] ** 2, axis=0)) / ref_sd[idx]))
        U = np.asarray(r["u_hist"], float)[:n]
        # time at an input bound; channels forced by the schedule (lower = upper bound) are not counted
        lo = np.broadcast_to(np.asarray(r.get("u_lo", u_min), float), U.shape)
        hi = np.asarray(r.get("u_hi_traj", np.broadcast_to(u_max, U.shape)), float)[:len(U)]
        free = (hi - lo) > 1e-6
        at = ((np.abs(U - lo) < 1e-3) | (np.abs(U - hi) < 1e-3)) & free
        row["sat_pct"] = float(100 * at.sum() / max(free.sum(), 1))
        row["du_pct"] = float(100 * np.mean(np.abs(np.diff(U, axis=0)) / span)) if len(U) > 1 else np.nan
        e_hist = r.get("energy_indep_wh_hist")
        row["energy_wh"] = float(np.ravel(e_hist)[n - 1]) if e_hist is not None and len(e_hist) else np.nan
        st = np.asarray(r.get("solve_time_hist", []), float)
        ok = np.asarray(r.get("solver_success_hist", []), float)
        row["solve_ms"] = float(st.mean()) if st.size else np.nan
        row["solve_p95_ms"] = float(np.percentile(st, 95)) if st.size else np.nan
        row["deadline_miss_pct"] = float(100 * np.mean(st > 1000 * dT)) if st.size else np.nan
        row["solve_max_ms"] = float(st.max()) if st.size else np.nan
        row["overrun_run_max"] = longest_run(st > 1000 * dT) if st.size else np.nan
        # ground contact the reference does not ask for (reference more than 2 m up, aircraft within 0.5 m of ground)
        if "bar_alt" in sv and r.get("ground_alt") is not None:
            ia = sv.index("bar_alt")
            agl, ref_agl = X[:n, ia] - r["ground_alt"], ref[:n, ia] - r["ground_alt"]
            contact = (agl < 0.5) & (ref_agl > 2.0)
            row["min_agl_m"] = float(agl.min())
            row["alt_over_max_m"] = float(np.max(E[:, ia]))      # largest altitude above the reference
            row["contact_s"] = float(contact.sum() * dT)
            row["contact_events"] = int(np.sum(np.diff(np.concatenate([[0], contact.astype(int)])) == 1))
        row["ipopt_ok_pct"] = float(100 * np.nanmean(ok)) if ok.size else np.nan
        row["diverged"] = bool(row["rmse_pos3d"] > 100.0 or not np.all(np.isfinite(X)))
        rows.append(row)
    return rows


def longest_run(flags):
    best = cur = 0
    for f in np.asarray(flags, bool):
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return int(best)


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else np.nan), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))


def aggregate(df, group=("condition", "scenario", "controller")):
    """mean and 95 % ci half-width of every metric across seeds."""
    metrics = [c for c in df.columns if c not in (*group, "seed", "maneuver", "diverged")]
    out = []
    for key, g in df.groupby(list(group), sort=False):
        row = dict(zip(group, key))
        row["n_seeds"] = int(g["seed"].nunique())
        row["diverged_runs"] = int(g["diverged"].sum())
        for m in metrics:
            row[m], row[f"{m}_ci"] = _ci(g[m])
        out.append(row)
    return pd.DataFrame(out)


def paired_vs(df, ref="DATUM", metric="rmse_pos3d", group=("condition", "scenario")):
    """paired (same seed + scenario) difference baseline - datum; > 0 means datum is better"""
    out = []
    for key, g in df.groupby(list(group), sort=False):
        piv = g.pivot_table(index="seed", columns="controller", values=metric)
        if ref not in piv:
            continue
        for c in piv.columns:
            if c == ref:
                continue
            d = (piv[c] - piv[ref]).dropna()
            if d.empty:
                continue
            m, ci = _ci(d)
            p = float(stats.ttest_1samp(d, 0.0).pvalue) if len(d) > 1 else np.nan
            out.append({**dict(zip(group, key)), "baseline": c, "metric": metric,
                        "mean_diff": m, "ci": ci, "datum_wins": int((d > 0).sum()), "n": len(d), "p_paired_t": p})
    return pd.DataFrame(out)