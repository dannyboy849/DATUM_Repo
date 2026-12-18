"""
src/evaluation/horizon_skill.py

Open-loop multi-step PREDICTION accuracy of the models used inside the MPC
(nominal linear, dense residual MLP, DATUM selective residual) versus horizon.

Protocol (state it in the paper):
  * start from the MEASURED state x_k, apply the LOGGED actuator commands u_{k..k+h-1} and the
    logged auxiliary signals (wind, flight phase), and roll the one-step model forward
        x_{j+1} = x_j + A x_j + B u_j + b + E g(z_j),    z_j built from the ROLLED state.
  * compare with the measured x_{k+j}; persistence ("x stays at x_k") is the reference.
  * every start index in the held-out window is used (overlapping windows) -> confidence
    bands use a moving-block bootstrap over start indices.
This evaluates the predictor, not the closed loop: no feedback, no controller.

Outputs: <save_dir>/figures/horizon_skill.{pdf,png}  and  horizon_skill_table.csv
"""

from pathlib import Path

import numpy as np

try:                                                    # project-wide colours, identical to every other figure
    from src.visualization.common import CONTROLLER_COLORS
except Exception:                                       # standalone use  # noqa: BLE001
    CONTROLLER_COLORS = {}
_COLOR_KEY = {"Nominal linear": "Linear MPC", "Linear + dense MLP": "Linear MPC + MLP", "DATUM": "DATUM"}
_FALLBACK = {"Nominal linear": "#0072B2", "Linear + dense MLP": "#D55E00", "DATUM": "#009E73"}


def _color(label):
    return CONTROLLER_COLORS.get(_COLOR_KEY.get(label, label), _FALLBACK.get(label, "gray"))


# colours come from CONTROLLER_COLORS; line styles/markers stay distinct so it survives grayscale printing
STYLE = {
    "Persistence":        {"color": "black",                      "ls": (0, (4, 2)), "marker": None, "lw": 1.1},
    "Nominal linear":     {"color": _color("Nominal linear"),     "ls": "-",         "marker": "o",  "lw": 1.2},
    "Linear + dense MLP": {"color": _color("Linear + dense MLP"), "ls": "-.",        "marker": "s",  "lw": 1.2},
    "DATUM":              {"color": _color("DATUM"),              "ls": "-",         "marker": "^",  "lw": 1.6},
}
STATE_LABELS = {
    "bar_alt": "Altitude [m]", "bar_cr": "Climb rate [m/s]", "x_speed": "North velocity [m/s]",
    "y_speed": "East velocity [m/s]", "z_speed": "Down velocity [m/s]", "att_act_pitch": "Pitch [deg]",
    "att_act_roll": "Roll [deg]", "yaw_sin": r"$\sin\psi$ [-]", "yaw_cos": r"$\cos\psi$ [-]",
    "north_pos": "North position [m]", "east_pos": "East position [m]",
}


# ------------------------------------------------------------------ rollout
def rollout_models(df, starts, h_max, nominal, state_vars, input_vars, feature_list,
                   scaler_X, scaler_y, models):
    """
    models: {label: (sklearn_model_or_None, output_state_indices_or_None)}
    returns {label: array (n_starts, h_max, n_x)} of predicted x_{k+1..k+h_max}
    """
    starts = np.asarray(starts, int)
    n_x = len(state_vars)
    X_log = df[state_vars].to_numpy(float)
    U_log = df[input_vars].to_numpy(float)
    col = {c: df[c].to_numpy(float) for c in feature_list if c not in state_vars and c not in input_vars}
    missing = [c for c in feature_list if c not in state_vars and c not in input_vars and c not in df.columns]
    if missing:
        raise KeyError(f"feature columns missing from df: {missing}")
    y_scale = np.asarray(scaler_y.scale_, float)          # residual mean cancels (see DATUM.py targets)

    out = {}
    for label, (mdl, idx) in models.items():
        x = X_log[starts].copy()
        traj = np.empty((len(starts), h_max, n_x))
        for j in range(h_max):
            rows = starts + j
            u = U_log[rows]
            x_next = nominal.step_numpy(x, u)
            if mdl is not None:
                feats = []
                for name in feature_list:
                    if name in state_vars:
                        feats.append(x[:, state_vars.index(name)])
                    elif name in input_vars:
                        feats.append(u[:, input_vars.index(name)])
                    else:
                        feats.append(col[name][rows])
                Z = scaler_X.transform(np.column_stack(feats))
                r = np.asarray(mdl.predict(Z), float).reshape(len(starts), -1)
                idx_ = np.arange(n_x) if idx is None else np.asarray(idx, int)
                x_next[:, idx_] += r * y_scale[idx_]
            x = x_next
            traj[:, j, :] = x
        out[label] = traj
    return out


# ------------------------------------------------------------------ statistics
def _block_bootstrap_idx(n, block, n_boot, rng):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return np.clip(idx, 0, n - 1)


def horizon_statistics(df, starts, preds, state_vars, h_max, n_boot=300, block=10, seed=0):
    """squared errors -> RMSE(h), persistence RMSE(h), skill(h) with block-bootstrap bands"""
    starts = np.asarray(starts, int)
    X = df[state_vars].to_numpy(float)
    truth = np.stack([X[starts + j + 1] for j in range(h_max)], axis=1)       # (n, h, nx)
    persist = np.repeat(X[starts][:, None, :], h_max, axis=1)
    sq = {"Persistence": (truth - persist) ** 2}
    for k, v in preds.items():
        sq[k] = (truth - v) ** 2
    rng = np.random.default_rng(seed)
    bidx = _block_bootstrap_idx(len(starts), block, n_boot, rng)
    stats = {}
    rm_p = np.sqrt(sq["Persistence"].mean(0))
    for k, e in sq.items():
        rmse = np.sqrt(e.mean(0))                                             # (h, nx)
        boot = np.sqrt(np.stack([e[i].mean(0) for i in bidx]))                # (B, h, nx)
        stats[k] = {"rmse": rmse, "lo": np.percentile(boot, 2.5, 0), "hi": np.percentile(boot, 97.5, 0)}
        if k != "Persistence":
            sk = 1.0 - rmse / np.where(rm_p > 1e-12, rm_p, np.nan)
            bp = np.sqrt(np.stack([sq["Persistence"][i].mean(0) for i in bidx]))
            sk_b = 1.0 - boot / np.where(bp > 1e-12, bp, np.nan)
            stats[k].update(skill=sk, skill_lo=np.nanpercentile(sk_b, 2.5, 0), skill_hi=np.nanpercentile(sk_b, 97.5, 0))
    return stats


# ------------------------------------------------------------------ plotting
def plot_horizon_skill(stats, state_vars, dT, show_states, save_dir, h_marks=(10, 25), title=None):
    import matplotlib.pyplot as plt

    h_max = stats["Persistence"]["rmse"].shape[0]
    t = np.arange(1, h_max + 1) * dT
    n = len(show_states) + 1
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.0 * nrow), sharex=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, s in zip(axes, show_states):
            j = state_vars.index(s)
            for k, st in stats.items():
                sty = STYLE.get(k, {"color": "gray", "ls": "-", "marker": None, "lw": 1.0})
                ax.plot(t, st["rmse"][:, j], color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                        marker=sty["marker"], markevery=5, ms=3, label=k)
                if k != "Persistence":
                    ax.fill_between(t, st["lo"][:, j], st["hi"][:, j], color=sty["color"], alpha=0.12, lw=0)
            ax.set_title(STATE_LABELS.get(s, s)); ax.grid(alpha=0.3, lw=0.4)
            ax.set_ylabel("RMSE")
        ax = axes[len(show_states)]                                     # aggregate panel
        jj = [state_vars.index(s) for s in show_states]
        for k, st in stats.items():
            if k == "Persistence":
                continue
            sty = STYLE.get(k, {"color": "gray", "ls": "-", "marker": None, "lw": 1.0})
            sk = np.nanmean(st["skill"][:, jj], axis=1)
            ax.plot(t, sk, color=sty["color"], ls=sty["ls"], lw=sty["lw"], marker=sty["marker"], markevery=5, ms=3)
            ax.fill_between(t, np.nanmean(st["skill_lo"][:, jj], 1), np.nanmean(st["skill_hi"][:, jj], 1),
                            color=sty["color"], alpha=0.12, lw=0)
        ax.axhline(0, color="black", lw=0.8, ls=(0, (4, 2)))
        ax.set_title("Mean skill vs. persistence"); ax.set_ylabel(r"$1-\mathrm{RMSE}/\mathrm{RMSE}_{\mathrm{persist}}$")
        ax.grid(alpha=0.3, lw=0.4)
        for ax in axes[n:]:
            ax.axis("off")
        for ax in axes[max(n - ncol, 0):n]:
            ax.set_xlabel("Prediction horizon [s]")
        for ax in axes[:n]:
            for hm in h_marks:
                ax.axvline(hm * dT, color="gray", lw=0.5, ls=":")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, -0.01))
        if title:
            fig.suptitle(title, fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        d = Path(save_dir) / "figures"; d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(d / f"horizon_skill.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)
    return d / "horizon_skill.pdf"


def write_table(stats, state_vars, dT, save_dir, horizons=(1, 10, 25)):
    import csv
    d = Path(save_dir) / "figures"; d.mkdir(parents=True, exist_ok=True)
    rows = [["state", "horizon_s"] + [f"{k}_rmse" for k in stats] + [f"{k}_skill" for k in stats if k != "Persistence"]]
    for s in state_vars:
        j = state_vars.index(s)
        for h in horizons:
            if h > stats["Persistence"]["rmse"].shape[0]:
                continue
            rows.append([s, f"{h * dT:.1f}"]
                        + [f"{stats[k]['rmse'][h - 1, j]:.4f}" for k in stats]
                        + [f"{stats[k]['skill'][h - 1, j]:.3f}" for k in stats if k != "Persistence"])
    with open(d / "horizon_skill_table.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    return rows


# ------------------------------------------------------------------ entry point
def run_horizon_skill(df, test_idx, nominal, state_vars, input_vars, feature_list, scaler_X, scaler_y,
                      models, save_dir, dT=0.1, h_max=25, stride=2, n_boot=300,
                      show_states=None, title=None):
    """
    df        : prepared dataframe (full, same row order as the indices)
    test_idx  : contiguous held-out row indices (e.g. sp.test)
    models    : {"Nominal linear": (None, None),
                 "Linear + dense MLP": (dense_model, np.arange(n_x)),
                 "DATUM": (datum_model, selected_residual_indices)}
    """
    test_idx = np.asarray(test_idx, int)
    starts = test_idx[test_idx + h_max < min(test_idx[-1] + 1, len(df) - 1)][::stride]
    if len(starts) < 20:
        raise ValueError(f"only {len(starts)} start points; test window too short for h_max={h_max}")
    preds = rollout_models(df, starts, h_max, nominal, state_vars, input_vars, feature_list,
                           scaler_X, scaler_y, models)
    stats = horizon_statistics(df, starts, preds, state_vars, h_max, n_boot=n_boot)
    show = show_states or [s for s in ("bar_alt", "bar_cr", "x_speed", "y_speed", "z_speed",
                                       "att_act_pitch", "att_act_roll", "yaw_sin") if s in state_vars]
    path = plot_horizon_skill(stats, state_vars, dT, show, save_dir, title=title)
    rows = write_table(stats, state_vars, dT, save_dir)
    print(f"[horizon_skill] {len(starts)} start points -> {path}")
    for r in rows[:1] + [r for r in rows[1:] if r[1] == f"{h_max * dT:.1f}"]:
        print("  " + " | ".join(f"{c:>14}" for c in r))
    return stats


# ------------------------------------------------------------------ multi-step state-selection gate
def multistep_gate(df, val_rows, sel_mask, nominal, state_vars, input_vars, feature_list,
                   scaler_X, scaler_y, X_train_scaled, residual_targets_full,
                   h=10, need_thresh=None, margin=0.05, gain_thresh=0.10, block=100, stride=3, seed=0):
    """
    Select the states whose residual should be learned, using OPEN-LOOP h-step validation rollouts.

    A state i is selected iff a probe MLP trained on one-step residual targets improves the validation h-step
    skill of state i by at least `gain_thresh` AND reduces its RMSE by at least `margin` relative to the nominal
    model (learning measurably helps). `need_thresh` (optional, default None) additionally requires the nominal
    skill to be below that value.
    sin/cos of yaw are kept or dropped together. Only the SELECTION half of the validation blocks is used;
    the calibration half and the test maneuver are never touched.

    returns (mask[n_x] in {0,1}, report dict)
    """
    from sklearn.neural_network import MLPRegressor

    n_x = len(state_vars)
    val_rows = np.asarray(val_rows, int)[np.asarray(sel_mask, bool)]
    starts = np.array([k for k in val_rows if (k + h) // block == k // block and k + h < len(df) - 1])[::stride]
    if len(starts) < 30:
        raise ValueError(f"multistep_gate: only {len(starts)} usable validation starts for h={h}")
    probe = MLPRegressor(hidden_layer_sizes=(64, 32, 16), activation="tanh", alpha=1e-3, max_iter=200,
                         early_stopping=True, random_state=seed).fit(X_train_scaled, residual_targets_full)
    preds = rollout_models(df, starts, h, nominal, state_vars, input_vars, feature_list, scaler_X, scaler_y,
                           {"nom": (None, None), "probe": (probe, np.arange(n_x))})
    X = df[state_vars].to_numpy(float)
    truth, start = X[starts + h], X[starts]
    rm_p = np.sqrt(((truth - start) ** 2).mean(0))
    rm_n = np.sqrt(((truth - preds["nom"][:, h - 1]) ** 2).mean(0))
    rm_m = np.sqrt(((truth - preds["probe"][:, h - 1]) ** 2).mean(0))
    skill_n = 1.0 - rm_n / np.where(rm_p > 1e-12, rm_p, np.nan)
    skill_m = 1.0 - rm_m / np.where(rm_p > 1e-12, rm_p, np.nan)
    gain = skill_m - skill_n                                    # improvement in skill vs persistence
    need = np.ones(n_x, bool) if need_thresh is None else (skill_n < need_thresh)
    benefit = (rm_m <= (1.0 - margin) * rm_n) & (gain >= gain_thresh)
    mask = (need & benefit).astype(float)
    if "yaw_sin" in state_vars and "yaw_cos" in state_vars:     # sin/cos are one quantity: keep or drop together
        i, j = state_vars.index("yaw_sin"), state_vars.index("yaw_cos")
        pair_gain = 0.5 * (gain[i] + gain[j])
        pair_ratio = 0.5 * (rm_m[i] / rm_n[i] + rm_m[j] / rm_n[j])
        mask[i] = mask[j] = float((need[i] or need[j]) and pair_gain >= gain_thresh and pair_ratio <= 1.0 - margin)
    if mask.sum() == 0:                                         # never return an empty set
        mask[int(np.nanargmax(gain))] = 1.0
    report = {s_: {"skill_nominal": float(skill_n[k]), "skill_probe": float(skill_m[k]), "gain": float(gain[k]),
                       "rmse_nominal": float(rm_n[k]), "rmse_probe": float(rm_m[k]), "selected": bool(mask[k])}
              for k, s_ in enumerate(state_vars)}
    print(f"\n[gate:multistep] h={h} ({h * 0.1:.1f}s), {len(starts)} validation starts (selection half); "
          f"select if skill gain >= {gain_thresh:.2f} and RMSE reduction >= {margin:.0%}")
    print(f"  {'state':14s}{'skill nominal':>14s}{'skill probe':>13s}{'gain':>8s}{'RMSE chg':>10s}{'  selected'}")
    for k, s_ in enumerate(state_vars):
        r = report[s_]
        print(f"  {s_:14s}{r['skill_nominal']:14.2f}{r['skill_probe']:13.2f}{r['gain']:8.2f}"
              f"{100 * (rm_m[k] / rm_n[k] - 1):9.0f}%  {'YES' if r['selected'] else ''}")
    return mask, report

def apply_selection_rule(rule, mask, report, state_vars, seed=0, skill_max=0.5):
    """
    alternative ways of choosing the corrected states, for the selection-rule comparison (the gate mask is the default).
    sin/cos of yaw count as one unit. rules that pick a number of units pick as many as the gate selected.
      gate          : the multistep gate (unchanged)
      largest_error : the units with the lowest nominal 1-s skill (largest error relative to persistence)
      poor_skill    : every unit whose nominal 1-s skill is below skill_max, whether or not learning helps it
      physical      : the velocities (as when corrections are chosen by physics: kinematics are exact)
      random        : random units, seeded by `seed`
      all           : every state
    returns a mask[n_x] in {0, 1}
    """
    units = [[i] for i, s in enumerate(state_vars) if s not in ("yaw_sin", "yaw_cos")]
    if "yaw_sin" in state_vars and "yaw_cos" in state_vars:
        units.append([state_vars.index("yaw_sin"), state_vars.index("yaw_cos")])
    k = sum(1 for u in units if mask[u[0]] == 1.0)
    out = np.zeros(len(state_vars))
    if rule == "gate":
        return np.asarray(mask, float)
    if rule == "all":
        return np.ones(len(state_vars))
    if rule == "physical":
        pick = [[state_vars.index(v)] for v in ("x_speed", "y_speed", "z_speed") if v in state_vars]
    elif rule in ("largest_error", "poor_skill"):
        skill = lambda u: np.mean([report[state_vars[i]]["skill_nominal"] for i in u])  # noqa: E731
        pick = sorted(units, key=skill)[:k] if rule == "largest_error" else [u for u in units if skill(u) < skill_max]
    elif rule == "random":
        rng = np.random.default_rng(seed)
        pick = [units[i] for i in rng.choice(len(units), size=k, replace=False)]
    else:
        raise ValueError(f"unknown selection rule {rule!r}")
    for u in pick:
        out[u] = 1.0
    print(f"[gate] selection rule {rule!r}: {[state_vars[i] for i in np.flatnonzero(out)]}")
    return out
