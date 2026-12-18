"""
scripts/make_tables.py

builds the latex tables for the results section from outputs/experiments/ (works on partial runs).
run from the repo root:  python3 scripts/make_tables.py
writes notes/manuscript/tables/*.tex -> upload the folder to overleaf next to the main .tex
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])          # repo-relative paths work from any folder
from src.evaluation.experiment_metrics import aggregate, paired_vs

# live-plant protocols: --sitl (ardupilot quadplane) -> tables/sitl/, --px4 (px4 quadrotor) -> tables/px4/
MODE = "sitl" if "--sitl" in sys.argv else "px4" if "--px4" in sys.argv else None
SITL = MODE is not None
EXP = Path(f"outputs/experiments_{MODE}" if MODE else "outputs/experiments")
OUT = Path(f"notes/manuscript/tables/{MODE}" if MODE else "notes/manuscript/tables")
PREFIX = {"sitl": "SITL: ", "px4": "PX4 quadrotor: "}.get(MODE, "")

ORDER = ["LQR", "Linear MPC", "Uncertainty-Aware MPC", "Offset-free MPC", "Linear MPC + MLP", "Dense + observer + weights",
         "GP-MPC", "DATUM", "DATUM (exact NLP)"]
NAME = {"Linear MPC + MLP": "Dense-residual MPC", "Uncertainty-Aware MPC": "Uncertainty-aware MPC",
        "DATUM (exact NLP)": "DATUM (exact)", "DATUM": r"\textbf{DATUM}"}
STATE_TEX = {"bar_alt": r"$h$", "bar_cr": r"$\dot h$", "x_speed": r"$v_N$", "y_speed": r"$v_E$", "z_speed": r"$v_D$",
             "att_act_pitch": r"$\theta$", "att_act_roll": r"$\phi$", "yaw_sin": r"$\sin\psi$",
             "yaw_cos": r"$\cos\psi$", "north_pos": r"$p_N$", "east_pos": r"$p_E$"}
SCEN = [("logged_wind", "Logged"), ("wind_0", "0 m/s"), ("wind_5", "5 m/s"), ("wind_10", "10 m/s"),
        ("wind_15", "15 m/s"), ("noise", "Noise"), ("mismatch_0.8", r"$g{=}0.8$"), ("mismatch_1.2", r"$g{=}1.2$"),
        ("horizon_10", r"$N_h{=}10$"), ("horizon_40", r"$N_h{=}40$")]


def load_runs():
    rows = []
    for f in sorted((EXP / "metrics").glob("*.json")):
        d = json.loads(f.read_text())
        for r in d["rows"]:
            r["run"] = f.stem.split("__")[0]
            r["selected"] = len(d.get("selected_states", []))
            rows.append(r)
    if not rows:
        raise SystemExit("no finished runs in outputs/experiments/metrics yet")
    df = pd.DataFrame(rows)
    df["condition"] = df["condition"] + "/" + df["maneuver"]
    return df


def fmt(m, ci, nd=1, bold=False):
    if not np.isfinite(m):
        return "--"
    s = f"{m:.{nd}f}" + (f" $\\pm$ {ci:.{nd}f}" if np.isfinite(ci) else "")
    return f"\\textbf{{{s}}}" if bold else s


def table(path, caption, label, header, rows, colspec, note=None):
    if SITL:                                   # own labels so all sets can sit in one document
        caption, label = PREFIX + caption, label.replace("tab:", f"tab:{MODE}_")
    lines = [r"\begin{table}[htbp]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\small",
             r"\setlength{\tabcolsep}{4pt}", f"\\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\",
             r"\midrule"] + [r + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\\[2pt]", f"\\parbox{{\\linewidth}}{{\\footnotesize {note}}}"]
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def main_table(agg, man):
    g = agg[(agg.condition == f"main/{man}") & (agg.scenario == "logged_wind")]
    if g.empty:
        return
    cols = [("rmse_pos3d", 1, True), ("rmse_bar_alt", 1, True), ("rmse_x_speed", 2, True), ("rmse_att_act_roll", 1, True),
            ("nrmse", 2, True), ("energy_wh", 1, True), ("solve_ms", 1, False), ("solve_p95_ms", 1, False),
            ("ipopt_ok_pct", 0, False), ("du_pct", 2, True)]
    best = {c: g.loc[g.controller != "DATUM (exact NLP)", c].min() for c, _, b in cols if b}
    rows = []
    for name in ORDER:
        r = g[g.controller == name]
        if r.empty:
            continue
        r = r.iloc[0]
        cells = [fmt(r[c], r[c + "_ci"], nd, b and np.isclose(r[c], best.get(c, np.nan))) for c, nd, b in cols]
        rows.append(f"{NAME.get(name, name)} & " + " & ".join(cells))
    n = int(g.n_seeds.max())
    table(OUT / f"closed_loop_{man}.tex",
          f"Closed-loop results, held-out {man}, logged wind (mean $\\pm$ 95\\% CI over {n} seeds)",
          f"tab:closed_loop_{man}",
          r"Controller & 3-D pos. (m) & $h$ (m) & $v_N$ (m/s) & $\phi$ ($^\circ$) & NRMSE & Energy (Wh) & "
          r"Solve (ms) & P95 (ms) & Conv. (\%) & $\Delta u$ (\%)",
          rows, "l" + "c" * len(cols),
          note="Best mean per column in bold (DATUM (exact) excluded, it is a solver reference). "
               r"$\Delta u$: mean input change per step, \% of input range. Conv.: steps on which IPOPT converged.")


def robustness_table(agg, man, metric="rmse_pos3d"):
    g = agg[agg.condition == f"main/{man}"]
    if g.empty:
        return
    have = [(s, t) for s, t in SCEN if s in set(g.scenario)]
    rows = []
    for name in ORDER:
        if name == "DATUM (exact NLP)":
            continue
        cells = []
        for s, _ in have:
            r = g[(g.controller == name) & (g.scenario == s)]
            if r.empty:
                cells.append("--"); continue
            col = g[(g.scenario == s) & (g.controller != "DATUM (exact NLP)")][metric]
            v = r.iloc[0][metric]
            cells.append(fmt(v, r.iloc[0][metric + "_ci"], 1, np.isclose(v, col.min())))
        rows.append(f"{NAME.get(name, name)} & " + " & ".join(cells))
    table(OUT / f"robustness_{man}.tex",
          f"3-D position error (m) across scenarios, held-out {man} (mean $\\pm$ 95\\% CI over seeds)",
          f"tab:robustness_{man}", "Controller & " + " & ".join(t for _, t in have), rows, "l" + "c" * len(have),
          note=("" if SITL else "Wind: steady wind toward the north with one-third crosswind and a 2.5 m/s gust. ")
               + r"$g$: plant input gain. $N_h$: horizon (default 25). Best per column in bold.")


def paired_table(df):
    pv = paired_vs(df[df.condition.str.startswith("main/")], metric="rmse_pos3d")
    pv = pv[pv.scenario == "logged_wind"]
    if pv.empty:
        return
    rows = []
    for _, r in pv.iterrows():
        if r.baseline == "DATUM (exact NLP)":
            continue
        rows.append(f"{r.condition.split('/')[1]} & {NAME.get(r.baseline, r.baseline)} & "
                    f"{fmt(r.mean_diff, r.ci, 1)} & {int(r.datum_wins)}/{int(r.n)} & "
                    f"{('%.3f' % r.p_paired_t) if np.isfinite(r.p_paired_t) else '--'}")
    table(OUT / "paired_vs_datum.tex", "Paired difference in 3-D position error, baseline minus DATUM (logged wind)",
          "tab:paired", r"Maneuver & Baseline & $\Delta$ (m) & DATUM better & $p$", rows, "llccc",
          note=r"Positive $\Delta$: DATUM has the lower error. Pairs share the seed (same plant and data). "
               r"$p$: paired $t$-test; with three seeds treat it as indicative only.")
# python3 scripts/make_tables.py


def selection_table():
    files = sorted(EXP.glob("*_s*/logs/gate_table_multistep.json"))
    files = [f for f in files if f.parts[-3].split("_")[0] in ("takeoff", "landing")]
    if not files:
        return
    gates = {f.parts[-3]: json.loads(f.read_text()) for f in files}
    ref = next((k for k in gates if k.startswith("takeoff")), next(iter(gates)))
    states = list(gates[ref])
    rows = []
    for s in states:
        r = gates[ref][s]
        times = sum(bool(g[s]["selected"]) for g in gates.values())
        rows.append(f"{STATE_TEX.get(s, s)} & {r['skill_nominal']:.2f} & {r['skill_probe']:.2f} & {r['gain']:+.2f} & "
                    f"{100 * (r['rmse_probe'] / r['rmse_nominal'] - 1):+.0f} & {'yes' if r['selected'] else 'no'} & "
                    f"{times}/{len(gates)}")
    table(OUT / "state_selection.tex",
          f"State-selection test on validation data (1-s open-loop skill, run {ref.replace('_', ' ')})",
          "tab:selection",
          r"State & Skill, nominal & Skill, probe & Gain & RMSE change (\%) & Selected & Selected in runs", rows,
          "lcccccc",
          note=r"Selected if gain $\ge 0.10$ and RMSE reduction $\ge 5\%$ (Eq.~\eqref{eq:gate}); "
               r"$\sin\psi$ and $\cos\psi$ are decided together. Last column: how often the state was selected "
               r"across all maneuver/seed runs.")


def skill_table():
    files = [f for f in EXP.glob("*_s*/plots/figures/horizon_skill_table.csv")
             if f.parts[-4].split("_")[0] in ("takeoff", "landing")]
    if not files:
        return
    sk = pd.concat([pd.read_csv(f).assign(maneuver=f.parts[-4].split("_")[0]) for f in files])
    models = [("Nominal linear_skill", "Nominal"), ("Linear + dense MLP_skill", "Dense"),
              ("GP residual_skill", "GP"), ("DATUM_skill", r"\textbf{DATUM}")]
    models = [(c, t) for c, t in models if c in sk.columns]
    rows = []
    for man in ("takeoff", "landing"):
        for h in (1.0, 2.5):
            g = sk[(sk.maneuver == man) & np.isclose(sk.horizon_s, h)]
            if g.empty:
                continue
            for s in ("x_speed", "y_speed", "att_act_roll", "att_act_pitch", "bar_alt"):
                gs = g[g.state == s]
                if gs.empty:
                    continue
                vals = [gs[c].mean() for c, _ in models]
                cells = [f"\\textbf{{{v:.2f}}}" if np.isclose(v, max(vals)) else f"{v:.2f}" for v in vals]
                rows.append(f"{man} & {h:.1f} & {STATE_TEX[s]} & " + " & ".join(cells))
    table(OUT / "open_loop_skill.tex", "Open-loop prediction skill on the held-out maneuvers (mean over seeds)",
          "tab:open_loop", "Maneuver & $H$ (s) & State & " + " & ".join(t for _, t in models), rows,
          "llc" + "c" * len(models), note="Skill relative to persistence, Eq.~\\eqref{eq:skill}; 1 is perfect, 0 is "
          "no better than holding the current value. Best per row in bold.")


def ablation_table(agg):
    g = agg[(agg.scenario == "logged_wind") & (agg.controller == "DATUM")]
    want = [("main/takeoff", "DATUM (heading frame, $g_{\\min}=0.10$)"), ("ned_nominal/takeoff", "NED-frame nominal"),
            ("gate_gain_0.05/takeoff", "$g_{\\min} = 0.05$"), ("gate_gain_0.20/takeoff", "$g_{\\min} = 0.20$")]
    rows = []
    for cond, label in want:
        r = g[g.condition == cond]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(f"{label} & {int(r['selected'])} & {fmt(r.rmse_pos3d, r.rmse_pos3d_ci)} & "
                    f"{fmt(r.nrmse, r.nrmse_ci, 2)} & {fmt(r.solve_ms, r.solve_ms_ci)}")
    if rows:
        table(OUT / "ablations.tex", "Ablations, held-out takeoff, logged wind", "tab:ablation",
              r"Configuration & $|\mathcal{A}|$ & 3-D pos. (m) & NRMSE & Solve (ms)", rows, "lcccc",
              note="Ablations use the first seed only, so the main row is the seed-42 value when compared directly.")


def solver_ablation_table(agg):
    # learned input sensitivity and data-envelope bounds, both maneuvers, mean over seeds
    want = [("logged_wind", "Default (frozen in $u$, servo range)"), ("input_jacobian", "With input Jacobian $J^u$")]
    if not SITL:                              # the envelope ablation is not run against live plants
        want.append(("input_envelope", "With data-envelope bounds"))
    rows = []
    for man in ("takeoff", "landing"):
        g = agg[agg.condition == f"main/{man}"]
        for sc, label in want:
            cells = []
            for ctrl in ("DATUM", "Linear MPC + MLP", "Linear MPC"):
                r = g[(g.scenario == sc) & (g.controller == ctrl)]
                cells.append("--" if r.empty else fmt(r.iloc[0].rmse_pos3d, r.iloc[0].rmse_pos3d_ci))
            r = g[(g.scenario == sc) & (g.controller == "DATUM")]
            du = "--" if r.empty else f"{r.iloc[0].du_pct:.2f}"
            rows.append(f"{man} & {label} & " + " & ".join(cells) + f" & {du}")
    if rows:
        table(OUT / "solver_ablations.tex", "Solver ablations: 3-D position error (m), logged wind", "tab:solver_ablation",
              r"Maneuver & Setting & DATUM & Dense-residual MPC & Linear MPC & DATUM $\Delta u$ (\%)", rows, "llcccc",
              note="Mean $\\pm$ 95\\% CI over seeds. Linear MPC has no learned part; "
                   + ("its differences are run-to-run variation of the live simulator." if SITL
                      else "it changes only through the envelope."))


PHASES = [("hover", "Hover"), ("transition", "Transition"), ("wing", "Wing-borne, straight"), ("turn", "Wing-borne, turning")]


def phase_labels(ref, sv, dT, v_hover=3.0, v_wing=15.0, turn_rate=5.0):
    """phase of each reference step, by a fixed rule on the reference: ground speed and heading rate"""
    gs = np.hypot(ref[:, sv.index("x_speed")], ref[:, sv.index("y_speed")])
    psi = np.unwrap(np.arctan2(ref[:, sv.index("yaw_sin")], ref[:, sv.index("yaw_cos")]))
    rate = np.degrees(np.abs(np.gradient(psi, dT)))
    rate = np.convolve(rate, np.ones(11) / 11, mode="same")          # 1-s smoothing of the heading rate
    lab = np.where(gs < v_hover, "hover", np.where(gs < v_wing, "transition", np.where(rate > turn_rate, "turn", "wing")))
    return lab


def phase_table():
    # per-phase 3-d position and horizontal-velocity rmse, logged wind, from the saved trajectories
    rows_all = []
    for f in sorted(EXP.glob("*_s*/models/mpc_comparison_results__components.pkl")):
        man = f.parts[-3].split("_s")[0]
        if man not in ("takeoff", "landing"):
            continue
        r = joblib.load(f)
        if "DATUM (residual only)" not in r["results"]:        # the components scenario is the logged-wind run
            continue
        sv, T, dT = r["state_vars"], int(r["Tsim"]), float(r["dT"])
        ref = np.asarray(r["ref_traj"], float)[:T]
        lab = phase_labels(ref, sv, dT)
        ip = [sv.index(k) for k in ("north_pos", "east_pos", "bar_alt")]
        iv = [sv.index(k) for k in ("x_speed", "y_speed")]
        for name, res in r["results"].items():
            X = np.asarray(res["x_hist"], float)[:T]
            E = X - ref[:len(X)]
            for ph, _ in PHASES:
                m = lab[:len(X)] == ph
                if m.sum() < 10:
                    continue
                rows_all.append({"maneuver": man, "controller": name, "phase": ph, "share": m.mean(),
                                 "pos": float(np.sqrt(np.mean(np.sum(E[m][:, ip] ** 2, axis=1)))),
                                 "vel": float(np.sqrt(np.mean(np.sum(E[m][:, iv] ** 2, axis=1))))})
    if not rows_all:
        return
    d = pd.DataFrame(rows_all)
    d.to_csv(EXP / "phase_breakdown.csv", index=False)
    g = d.groupby(["maneuver", "phase", "controller"])[["pos", "vel", "share"]].mean().reset_index()
    names = [c for c in ORDER if c in set(g.controller) and c != "DATUM (exact NLP)"]
    rows = []
    for man in ("takeoff", "landing"):
        for ph, ph_tex in PHASES:
            gg = g[(g.maneuver == man) & (g.phase == ph)]
            if gg.empty:
                continue
            best = gg[gg.controller.isin(names)].pos.min()
            cells = []
            for c in names:
                r = gg[gg.controller == c]
                v = float(r.pos.iloc[0]) if len(r) else np.nan
                cells.append("--" if not np.isfinite(v) else (f"\\textbf{{{v:.1f}}}" if np.isclose(v, best) else f"{v:.1f}"))
            rows.append(f"{man} & {ph_tex} ({100 * gg.share.iloc[0]:.0f}\\%) & " + " & ".join(cells))
    table(OUT / "phase_breakdown.tex", "3-D position error (m) by flight phase, logged wind (mean over seeds)",
          "tab:phase", "Maneuver & Phase (share) & " + " & ".join(NAME.get(c, c) for c in names), rows,
          "ll" + "c" * len(names),
          note=r"Phases from the reference: hover $<3$~m/s ground speed, transition 3--15~m/s, wing-borne $>15$~m/s, "
               r"turning when the 1-s mean heading rate exceeds 5$^\circ$/s. Position error carries over between phases.")


def component_table(agg):
    # observer / uncertainty-weights ablation of DATUM, logged wind (components scenario)
    want = [("DATUM (residual only)", "Learned residual only"), ("DATUM + observer only", "+ disturbance observer"),
            ("DATUM + weights only", "+ uncertainty weights"), ("DATUM", "+ both (DATUM)")]
    rows = []
    for man in ("takeoff", "landing"):
        g = agg[(agg.condition == f"main/{man}") & (agg.scenario == "components")]
        for ctrl, label in want:
            r = g[g.controller == ctrl]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(f"{man} & {label} & {fmt(r.rmse_pos3d, r.rmse_pos3d_ci)} & {fmt(r.nrmse, r.nrmse_ci, 2)} & "
                        f"{r.du_pct:.2f}")
    if rows:
        table(OUT / "components.tex", "DATUM components, logged wind (mean $\\pm$ 95\\% CI over seeds)",
              "tab:components", r"Maneuver & Configuration & 3-D pos. (m) & NRMSE & $\Delta u$ (\%)", rows, "llccc",
              note="Both extensions were chosen on the validation flight (flight 1) before evaluating on flight 2.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    agg = aggregate(df.drop(columns=["run", "selected"]))
    sel = df.groupby(["condition", "scenario", "controller"])["selected"].mean().reset_index()
    agg = agg.merge(sel, on=["condition", "scenario", "controller"], how="left")
    print(f"[tables] {df.run.nunique()} trained conditions, {len(df)} controller runs")
    for man in ("takeoff", "landing"):
        main_table(agg, man)
        robustness_table(agg, man)
    paired_table(df)
    selection_table()
    skill_table()
    if not SITL:                              # no ablation conditions in the sitl protocol
        ablation_table(agg)
    solver_ablation_table(agg)
    component_table(agg)
    if MODE != "px4":                         # the phase rule is the vtol's (hover / transition / wing-borne)
        phase_table()
    # stubs for tables without data yet, so the manuscript compiles (main protocol only)
    for stem, label in [] if SITL else [("closed_loop_takeoff", "tab:closed_loop_takeoff"), ("closed_loop_landing", "tab:closed_loop_landing"),
                        ("robustness_takeoff", "tab:robustness_takeoff"), ("robustness_landing", "tab:robustness_landing"),
                        ("paired_vs_datum", "tab:paired"), ("state_selection", "tab:selection"),
                        ("open_loop_skill", "tab:open_loop"), ("ablations", "tab:ablation"), ("solver_ablations", "tab:solver_ablation"),
                        ("components", "tab:components"), ("phase_breakdown", "tab:phase")]:
        f = OUT / f"{stem}.tex"
        if not f.exists():
            f.write_text("\\begin{table}[htbp]\n\\centering\n\\caption{" + stem.replace("_", " ")
                         + " (results pending)}\n\\label{" + label + "}\n\\textcolor{red}{[pending]}\n\\end{table}\n")
            print(f"  stub  {f}")


if __name__ == "__main__":
    main()
