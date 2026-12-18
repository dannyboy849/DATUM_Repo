"""
experiments.py

full evaluation protocol for the manuscript:
  - held-out maneuver (takeoff, landing) x training seeds   -> retrains per condition (own cache)
  - closed-loop scenarios per trained condition: logged wind, synthetic wind sweep, measurement noise,
    +-20 % plant input-authority mismatch, horizon sweep
  - ablations (first seed, takeoff): ned nominal frame, gate strictness
results: outputs/experiments/{summary.csv, summary.md, paired_vs_datum.csv, horizon_skill_summary.csv}
re-running resumes: finished (condition, scenario) pairs are skipped.

usage:  python3 experiments.py                 # full protocol (several hours)
        python3 experiments.py --quick         # 1 seed, takeoff, 150 steps, 2 scenarios (smoke test)
"""
import argparse
import contextlib
import io
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

import DATUM
from src.evaluation.experiment_metrics import aggregate, paired_vs, run_metrics

ROOT = Path("outputs/experiments")


def scenarios(quick=False):
    sc = [("logged_wind", {})]
    if quick:
        return sc + [("noise", {"mpc.meas_noise_scale": 1.0})]
    sc += wind_scenarios()
    sc += [("noise", {"mpc.meas_noise_scale": 1.0}),
           ("mismatch_0.8", {"mpc.plant_input_gain": 0.8}),
           ("mismatch_1.2", {"mpc.plant_input_gain": 1.2}),
           ("horizon_10", {"mpc.horizon": 10}),
           ("horizon_40", {"mpc.horizon": 40}),
           # solver ablations (no retraining): learned input sensitivity on, data-envelope input bounds on
           ("input_jacobian", {"mpc.rti_input_jacobian": True}),
           ("input_envelope", {"mpc.input_envelope": True}),
           ("components", {"mpc.datum_variants": True}),           # observer / weights ablation
           ("wind_preview", {"mpc.wind_hold": False}),              # oracle: the logged future wind over the horizon
           ("alt_symmetric", {"mpc.alt_undershoot": 0.0}),          # the earlier cost: altitude errors penalized symmetrically
           ("alt_k1", {"mpc.alt_undershoot": 1.0}),                  # kappa sweep (main: 4)
           ("alt_k2", {"mpc.alt_undershoot": 2.0})]
    return sc


# sitl training flight has identification segments (sitl/README.md); flight 2 is the test flight
SITL_OVERRIDES = {"dataset.train_file": "SITL_VTOL_f1_id.csv", "dataset.test_file": "SITL_VTOL_f2.csv",
                  "model.split_mode": "cross_flight", "mpc.plant": "sitl",
                  "mpc.lift_schedule": True}          # lift off in wing-borne flight, as the autopilot does


# public data: the included ardupilot sitl flights with a learned evaluation plant, so the whole
# pipeline runs offline without the private aircraft logs or a simulator
PUBLIC_OVERRIDES = {k: v for k, v in SITL_OVERRIDES.items() if k != "mpc.plant"}


# px4 quadrotor (gazebo x500): flight 1 has identification hovers, flight 2 is the test flight (sitl/README.md)
PX4_OVERRIDES = {"dataset.train_file": "PX4_QUAD_f1.csv", "dataset.test_file": "PX4_QUAD_f2.csv",
                 "model.split_mode": "cross_flight", "mpc.plant": "px4",
                 "mpc.battery_ah": 5.0, "mpc.v_nominal": 14.8}      # x500 sim battery (4s)


def sitl_scenarios():
    # sitl runs in real time (~1 min per controller), so a subset: the wind is the flight's own sitl wind
    return [("logged_wind", {}), ("noise", {"mpc.meas_noise_scale": 1.0}),
            ("mismatch_0.8", {"mpc.plant_input_gain": 0.8}), ("mismatch_1.2", {"mpc.plant_input_gain": 1.2}),
            ("horizon_40", {"mpc.horizon": 40}), ("input_jacobian", {"mpc.rti_input_jacobian": True})]


def wind_scenarios():
    return [(f"wind_{w:g}", {"mpc.wind_scenario": "synthetic", "mpc.wind_steady": w, "mpc.wind_cross": w / 3.0,
                             "mpc.wind_gust": 2.5}) for w in (0.0, 5.0, 10.0, 15.0)]


def px4_scenarios():
    # the sitl subset plus the wind sweep of the main protocol, applied as a drag force in gazebo
    return sitl_scenarios() + wind_scenarios()


RANDOM_DRAWS = 10                                # seeds 0-9 give 10 distinct 3-unit subsets
# revision experiments: the same pipeline with the corrected states chosen another way (logged wind, DATUM only)
SELECTION_RULES = [("largest_error", {}), ("poor_skill", {}), ("physical", {}), ("all", {})] + \
                  [(f"random{d}", {"model.selection_rule": "random", "model.selection_seed": d}) for d in range(RANDOM_DRAWS)]
GATE_HORIZONS = [1, 5, 25]                       # samples; 10 is the default (main conditions)
PLANT_SEEDS = [43, 44, 45, 46]                   # evaluation-plant ensemble (42 is the main plant)
PLANT_CTRL_SEED = 42                             # training seed of the controllers flown against them


def conditions(seeds, maneuvers, ablations=True, revision=False, held=False):
    # main and ablation conditions: no wind preview (current estimate held) and undershooting the reference altitude
    # costs 5x overshooting it, for every mpc; the revision conditions keep the earlier protocol unless held=True,
    # which reruns the rule and plant conditions in the main configuration under a held_ prefix
    hold = {"mpc.wind_hold": True, "mpc.alt_undershoot": 4.0}
    out = [(f"{m}_s{s}", {"model.test_maneuver": m, "seed": s, **hold}, s, m, "main") for m in maneuvers for s in seeds]
    if revision or held:
        only = {"mpc.only_controllers": ["DATUM"], "mpc.dense_matched": False}
        pre, cfg = ("held_", hold) if held else ("", {})
        for m in maneuvers:
            for s in seeds:
                for rule, over in SELECTION_RULES:
                    out.append((f"{pre}rule_{rule}_{m}_s{s}", {"model.test_maneuver": m, "seed": s,
                                "model.selection_rule": rule, **over, **only, **cfg}, s, m, f"{pre}rule_{rule}"))
                if held:
                    continue                     # the selection horizon leaves the selected set unchanged
                for h in GATE_HORIZONS:
                    out.append((f"gate_h{h}_{m}_s{s}", {"model.test_maneuver": m, "seed": s, "model.gate_h": h,
                                **only}, s, m, f"gate_h{h}"))
            if PLANT_CTRL_SEED not in seeds:
                continue
            for p in PLANT_SEEDS:                # every controller against another plant network (comment: plant validation)
                out.append((f"{pre}plant{p}_{m}_s{PLANT_CTRL_SEED}", {"model.test_maneuver": m, "seed": PLANT_CTRL_SEED,
                            "plant_seed": p, "mpc.exact_reference": False, **cfg}, PLANT_CTRL_SEED, m, f"{pre}plant{p}"))
    if ablations:
        s0 = seeds[0]
        out += [(f"ablation_ned_s{s0}", {"mpc.nominal_frame": "ned", "seed": s0, **hold}, s0, "takeoff", "ned_nominal"),
                (f"ablation_gate_loose_s{s0}", {"model.gate_gain": 0.05, "seed": s0, **hold}, s0, "takeoff", "gate_gain_0.05"),
                (f"ablation_gate_strict_s{s0}", {"model.gate_gain": 0.20, "seed": s0, **hold}, s0, "takeoff", "gate_gain_0.20")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--maneuvers", nargs="+", default=["takeoff", "landing"])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--revision", action="store_true",
                    help="also the selection-rule and selection-horizon conditions (DATUM only, logged wind)")
    ap.add_argument("--held", action="store_true",
                    help="rerun the selection-rule and plant conditions in the main configuration (held_ prefix)")
    ap.add_argument("--rules", nargs="+", help="with --revision or --held: only these selection rules")
    ap.add_argument("--verbose", action="store_true", help="show the pipeline output")
    ap.add_argument("--sitl", action="store_true",
                    help="sitl protocol: learn from SITL_VTOL_f1, fly against ardupilot sitl on SITL_VTOL_f2")
    ap.add_argument("--px4", action="store_true",
                    help="px4 quadrotor protocol: learn from PX4_QUAD_f1, fly against px4 sitl on PX4_QUAD_f2")
    ap.add_argument("--public-data", action="store_true",
                    help="offline: learn from SITL_VTOL_f1_id, fly against a plant learned from SITL_VTOL_f2")
    a = ap.parse_args()
    global ROOT
    if a.public_data:
        ROOT = Path("outputs/experiments_public")
    if a.px4:
        ROOT = Path("outputs/experiments_px4")
        a.no_ablations = True
    if a.sitl:
        ROOT = Path("outputs/experiments_sitl")
        a.no_ablations = True
    if a.quick:
        a.seeds, a.maneuvers, a.steps, a.no_ablations = a.seeds[:1], a.maneuvers[:1], 150, True
    warnings.filterwarnings("ignore")
    mdir = ROOT / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)

    conds = conditions(a.seeds, a.maneuvers, not a.no_ablations, a.revision, a.held)
    if a.rules:
        conds = [c for c in conds if c[4].removeprefix("held_") in {f"rule_{r}" for r in a.rules}]
    for i, (cname, cover, seed, man, kind) in enumerate(conds):
        live = a.sitl or a.px4
        live_sc = px4_scenarios() if a.px4 else sitl_scenarios()
        sc_all = (live_sc if live else scenarios(a.quick)) if kind == "main" else [("logged_wind", {})]
        todo = [(n, o) for n, o in sc_all if not (mdir / f"{cname}__{n}.json").exists()]
        if not todo:
            print(f"[exp] {i + 1}/{len(conds)} {cname}: done, skipping")
            continue
        # exact-nlp reference once (slow): first main condition, logged wind
        first = i == 0 and kind == "main" and not a.px4      # ~1 s/step: meaningless against a real-time plant
        todo = [(n, {**o, "mpc.exact_reference": first and n == "logged_wind"}) for n, o in todo]
        over = {**cover, "mpc.n_sim_steps": a.steps, "mpc.make_plots": False, **(SITL_OVERRIDES if a.sitl else {}),
                **(PX4_OVERRIDES if a.px4 else {}), **(PUBLIC_OVERRIDES if a.public_data else {})}
        main_models = ROOT / f"{man}_s{seed}" / "models"
        earlier = ROOT / cname.removeprefix("held_") / "models"
        src = earlier if cname.startswith("held_") and earlier.exists() else main_models
        if kind != "main" and not (ROOT / cname / "models").exists() and src.exists():
            # same split and seed: the dense, gp and plant networks are reused, only the selected residual retrains;
            # a held_ rerun reuses the earlier run's networks, so only the controller configuration changes
            shutil.copytree(src, ROOT / cname / "models", ignore=shutil.ignore_patterns("mpc_comparison_results*"))
        print(f"[exp] {i + 1}/{len(conds)} {cname}: {len(todo)} scenario(s) ...", flush=True)
        t0 = time.time()
        sink = contextlib.nullcontext() if a.verbose else contextlib.redirect_stdout(io.StringIO())
        with sink:
            out = DATUM.main(overrides=over, run_dir=ROOT / cname, scenarios=todo)
        for sname, o in out.items():
            rows = run_metrics(o["results"], o["ref_traj"], o["state_vars"], o["dT"], o["u_min"], o["u_max"])
            for r in rows:
                r.update(condition=kind, scenario=sname, seed=seed, maneuver=man)
            (mdir / f"{cname}__{sname}.json").write_text(json.dumps(
                {"rows": rows, "selected_states": o["selected_states"]}, indent=1))
        print(f"[exp]    finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    summarize()


def summarize():
    rows = []
    for f in sorted((ROOT / "metrics").glob("*.json")):
        rows += json.loads(f.read_text())["rows"]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["condition"] = df["condition"] + "/" + df["maneuver"]
    df.to_csv(ROOT / "all_runs.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(ROOT / "summary.csv", index=False)
    pv = pd.concat([paired_vs(df, metric=m) for m in ("rmse_pos3d", "nrmse", "energy_wh")], ignore_index=True)
    pv.to_csv(ROOT / "paired_vs_datum.csv", index=False)

    cols = ["rmse_pos3d", "rmse_bar_alt", "rmse_x_speed", "rmse_att_act_roll", "nrmse", "energy_wh",
            "min_agl_m", "contact_s", "solve_ms", "solve_p95_ms", "solve_max_ms", "overrun_run_max",
            "ipopt_ok_pct", "sat_pct", "du_pct"]
    cols = [c for c in cols if c in agg.columns]
    lines = ["# DATUM experiment summary", "", "mean ± 95 % ci over training seeds", ""]
    for (cond, sc), g in agg.groupby(["condition", "scenario"], sort=False):
        lines += [f"## {cond} | {sc} (seeds: {int(g['n_seeds'].max())})", "",
                  "| controller | " + " | ".join(cols) + " | diverged |", "|" + "---|" * (len(cols) + 2)]
        for _, r in g.iterrows():
            cells = [f"{r[c]:.2f} ± {r[c + '_ci']:.2f}" if pd.notna(r[c + "_ci"]) else f"{r[c]:.2f}" for c in cols]
            lines.append(f"| {r['controller']} | " + " | ".join(cells) + f" | {r['diverged_runs']} |")
        lines.append("")
    (ROOT / "summary.md").write_text("\n".join(lines))

    sk = []
    for f in ROOT.glob("*/plots/figures/horizon_skill_table.csv"):
        t = pd.read_csv(f)
        t["run"] = f.parts[-4]
        sk.append(t)
    if sk:
        sk = pd.concat(sk)
        sk = sk[sk["run"].str.match(r"(takeoff|landing)_s\d+")]
        sk["maneuver"] = sk["run"].str.split("_").str[0]
        skill_cols = [c for c in sk.columns if c.endswith("_skill")]
        sk.groupby(["maneuver", "state", "horizon_s"])[skill_cols].agg(["mean", "std"]).to_csv(
            ROOT / "horizon_skill_summary.csv")
    print(f"[exp] summary -> {ROOT / 'summary.md'}, {ROOT / 'summary.csv'}, {ROOT / 'paired_vs_datum.csv'}")


if __name__ == "__main__":
    if "--summarize" in sys.argv:
        if "--sitl" in sys.argv:
            ROOT = Path("outputs/experiments_sitl")
        if "--px4" in sys.argv:
            ROOT = Path("outputs/experiments_px4")
        if "--public-data" in sys.argv:
            ROOT = Path("outputs/experiments_public")
        summarize()
    else:
        main()
