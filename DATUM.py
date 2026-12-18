"""
DATUM.py - v1.0
───────────────
the whole shabang - good luck!

the sequence goes in the order:
-----------
1.  config           load & merges all YAMLs
2.  vehicle select   prompts user or read cfg.vehicle_type to set input_vars
3.  validate raw     setup and quality report
4.  prepare          feature setup, delta targets
5.  split and scale  chronological split, fit StandardScalers
6.  benchmark        Ridge, BayesianRidge, RandomForest, Linear, MLP
7.  Optuna           MLP hyperparameter search
8.  evaluate         per-state metrics on test set
9.  MPC bundle       estimate A, B; save do-mpc pkl
10. saves artifacts  models, scalers, metrics.json
11. plot             all figures (15A–15H)
12. comparison       MPC closed-loop comparison


!!!! Important: If the headers are NOT correctly named, the script 
will data prune it and the model will NOT train correctly!!!!
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.data.prepare import prepare_mpc_data
from src.data.segments import (
    blocked_split,
    lift_columns,
    make_cross_flight_split,
    make_regime_split,
)
from src.data.validation import check_no_leakage, normalized_rmse_report
from src.evaluation.comparison import run_mpc_comparison
from src.evaluation.offline import (
    compute_permutation_importance,
    evaluate_model,
    time_series_cv_score,
)
from src.models.mpc_train import run_mpc_train
from src.models.nominal import NominalModel
from src.models.train import build_linear, build_mlp_optuna
from src.utils.config import apply_overrides, load_config
from src.utils.io import load_csv, save_config, save_metrics, save_model
from src.utils.vehicle import apply_vehicle_to_cfg, select_vehicle
from src.visualization.pipeline_plots import run_plotly_dashboard, run_plots

# requirements for DATUM
sys.path.insert(0, str(Path(__file__).parent / "src"))
assert sys.version_info >= (3, 12), "This script requires Python 3.12+"



# --------------------------------------------------
# ── main script ───────────────────────────────────
# --------------------------------------------------

def main(overrides=None, run_dir=None, scenarios=None):
    """
    overrides : {"section.key": value} applied to the config (see utils/config.apply_overrides)
    run_dir   : re-roots outputs/ so the run keeps its own models and cache
    scenarios : [(name, {closed-loop overrides})] -> one closed-loop comparison each (default: one, as configured)
    returns   : {scenario name: {"results": ..., "ref_traj": ..., "state_vars": ..., "cfg": ...}}
    """
    # --------------------------------------------------
    # ── 1. config ─────────────────────────────────────
    # --------------------------------------------------
    cfg = apply_overrides(load_config("base", "dataset", "model", "mpc"), overrides, run_dir)
    seed = int(getattr(cfg, "seed", 42))
    warnings.filterwarnings(cfg.warnings_filter, category=UserWarning)
    for p in [cfg.paths.models, cfg.paths.logs, cfg.paths.plots]:
        os.makedirs(p, exist_ok=True)
    print(f"{cfg.device =}")



    # --------------------------------------------------
    # ── 2. UAS selection ──────────────────────────────
    # --------------------------------------------------
    vehicle_type = select_vehicle(cfg)
    cfg = apply_vehicle_to_cfg(cfg, vehicle_type)

    n_inputs = len(cfg.input_vars)
    u_min = cfg.mpc.u_min
    if len(u_min) != n_inputs:
        raise ValueError(
            f"mpc.yaml u_min has {len(u_min)} entries but vehicle has "
            f"{n_inputs} input channels. Update configs/mpc.yaml."
        )



    # --------------------------------------------------
    # ── 3. load & validate ────────────────────────────
    # --------------------------------------------------
    train_path = Path(cfg.paths.data_processed) / cfg.dataset.train_file
    df_raw = load_csv(train_path)


    # --------------------------------------------------
    # ── 4. prepare ────────────────────────────────────
    # --------------------------------------------------
    df, features, output_vars, target_deltas = prepare_mpc_data(df_raw, cfg)
    check_no_leakage(features)

    # cross-flight: controllers learn from flight 1 only; the test maneuver and the plant come from flight 2.
    # each flight is prepared on its own (own gps origin and offsets) and then stacked.
    split_mode = str(getattr(cfg.model, "split_mode", "single_log"))
    n_flight1 = None
    if split_mode == "cross_flight":
        df2, _, _, _ = prepare_mpc_data(load_csv(Path(cfg.paths.data_processed) / cfg.dataset.test_file), cfg)
        n_flight1 = len(df)
        df = pd.concat([df, df2.reindex(columns=df.columns)], ignore_index=True)
        print(f"[split] cross-flight: flight 1 rows 0:{n_flight1}, flight 2 rows {n_flight1}:{len(df)}")


# --------------------------------------------------
    # ── 5. chronological 3-Way split & scale ──────────
    # --------------------------------------------------
    # extract feature, target, and state matrices before slicing
    # ---- regime-aware split (data-driven; replaces hard-coded row ranges) ----
    _split_kw = dict(test_len      = int(getattr(cfg.model, "test_len", 600)),
                     cruise_stride = int(getattr(cfg.model, "cruise_stride", 3)),
                     maneuver      = str(getattr(cfg.model, "test_maneuver", "takeoff")))
    sp = (make_cross_flight_split(df, n_flight1, cfg, **_split_kw) if n_flight1 is not None
          else make_regime_split(df, cfg, **_split_kw))
    lift_act = (df[lift_columns(cfg)].max(axis=1).to_numpy() > 1100)
    tr_idx, va_idx, va_is_sel = blocked_split(sp.ctrl, strat=lift_act.astype(float))
    print(f"[split] takeoff lift run {sp.takeoff_run}, landing lift run {sp.landing_run}")
    print(f"[split] test rows {sp.test_start}:{sp.test_end} | plant twin rows {sp.plant[0]}:{sp.plant[-1] + 1} | "
          f"controller pool {len(sp.ctrl):,} rows (cruise stride, landing from {sp.land_lo})")

    # ---- NN input hygiene -------------------------------------------------
    # absolute position lets the MLP memorise *where* on the path it is, dT is
    # ~constant, and logged battery V/I are downstream of the logged actuators.
    drop_cfg = list(getattr(cfg.model, "drop_features",
                            ["north_pos", "east_pos", "dT", "bat_cur", "bat_volt"]))
    const_cols = [f for f in features
                  if float(df[f].iloc[tr_idx].std()) < 1e-8]
    drop = [f for f in features if f in drop_cfg or f in const_cols]
    if const_cols:
        print(f"[features] constant over training block (auto-dropped): {const_cols}")
    features = [f for f in features if f not in drop]
    print(f"[features] dropped {drop}; {len(features)} NN inputs remain: {features}")
    check_no_leakage(features)

    X = df[features].values.astype(float)
    y = df[target_deltas].values.astype(float)
    states_raw = df[output_vars].values.astype(float)

    # 1. held-out test maneuver: takeoff + forward transition (lift-active)
    test_start, test_end = sp.test_start, sp.test_end
    df_test = df.iloc[sp.test].reset_index(drop=True)
    X_test  = X[sp.test]
    y_test  = y[sp.test]
    states_test_raw = states_raw[sp.test]

    # 2. controller pool -> blocked train / validation (both contain lift-active rows)
    train_start, train_end = int(sp.ctrl[0]), int(sp.ctrl[-1])
    X_train = X[tr_idx];  y_train = y[tr_idx]
    X_val   = X[va_idx];  y_val   = y[va_idx]
    df_train = df.iloc[tr_idx].reset_index(drop=True)
    df_val   = df.iloc[va_idx].reset_index(drop=True)
    states_val_raw = states_raw[va_idx]
    n_train, n_val = len(tr_idx), len(va_idx)
    sel_m, cal_m = va_is_sel, ~va_is_sel     # selection / calibration halves of validation

    # input envelope: the range of each command in the controller training data (+ margin). outside it every
    # learned model extrapolates, so all controllers are bounded to it (mpc.input_envelope).
    U_tr = df_train[cfg.input_vars].to_numpy(float)
    q = float(getattr(cfg.mpc, "envelope_quantile", 0.005))
    span = np.asarray(cfg.mpc.u_max, float) - np.asarray(cfg.mpc.u_min, float)
    marg = float(getattr(cfg.mpc, "envelope_margin", 0.02)) * span
    cfg.mpc.u_env_min = np.maximum(np.quantile(U_tr, q, axis=0) - marg, cfg.mpc.u_min).tolist()
    cfg.mpc.u_env_max = np.minimum(np.quantile(U_tr, 1 - q, axis=0) + marg, cfg.mpc.u_max).tolist()
    print(f"[envelope] training input range: min {np.round(cfg.mpc.u_env_min, 1)} max {np.round(cfg.mpc.u_env_max, 1)}")

    # 3. plant = digital twin of the test maneuver (never used by the controllers)
    plant_start = int(sp.plant[0])
    X_plant = X[sp.plant]
    y_plant = y[sp.plant]
    df_plant = df.iloc[sp.plant].reset_index(drop=True)
    p_tr_rel, p_va_rel, _ = blocked_split(np.arange(len(sp.plant)), block=100, val_every=5, buffer=5)

    # 4. fit the scalers strictly on the uncontaminated training data
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)
    save_model(features, Path(cfg.paths.models) / "feature_list.pkl")

    # standardize all sets
    X_tr_s = scaler_X.transform(X_train)
    X_te_s = scaler_X.transform(X_test)
    y_tr_s = scaler_y.transform(y_train)
    y_te_s = scaler_y.transform(y_test)

    print(f"\n[split] Controller pool  : {len(sp.ctrl):,} rows")
    print(f"[split] Plant block      : {len(df_plant):,} rows")
    print(f"[split] Controller train : {len(df_train):,} rows")
    print(f"[split] Controller val   : {len(X_val):,} rows")
    print(f"[split] Controller test  : {len(df_test):,} rows (TRANSITION PHASE)")



    # --------------------------------------------------
    # ── 6. linear model ───────────────────────────────
    # --------------------------------------------------

    print("\n" + "=" * 60)
    all_preds = {}

    print("\n── Linear ──")
    linear_model = build_linear()
    linear_model.fit(X_tr_s, y_tr_s)

    res_linear, preds_linear, actual_linear = evaluate_model(
        linear_model, X_te_s, y_te_s, scaler_y, states_test_raw, output_vars)
    all_preds["Linear"] = preds_linear

    normalized_rmse_report(actual_linear - states_test_raw, preds_linear - states_test_raw, output_vars, warn_threshold=1.0)

    cv_score = time_series_cv_score(linear_model, X_tr_s, y_tr_s, scaler_y)
    print(f"[CV] Linear rmse: {cv_score:.5f}")
    print(f"output_vars: {len(output_vars)}")



    # --------------------------------------------------
    # ── 7. DATUM residual model selection/training ────
    # --------------------------------------------------

    print("\n── DATUM residual model selection ──")

    # identify the same nominal state/input predictor used by MPC

    nominal_frame = str(getattr(cfg.mpc, "nominal_frame", "heading"))
    nominal = NominalModel.fit(df_train, output_vars, cfg.input_vars, cfg, frame=nominal_frame)
    print(f"[nominal] frame = {nominal.frame}")

    def nominal_delta_physical(df_block):
        return nominal.delta_numpy(
            df_block[output_vars].to_numpy(dtype=float),
            df_block[cfg.input_vars].to_numpy(dtype=float))


    # --------------------------------------------------
    # nominal residual targets
    # --------------------------------------------------
    nominal_delta_train_phys = nominal_delta_physical(df_train)
    
    nominal_delta_val_phys = nominal_delta_physical(
        df_val)

    # convert nominal delta to the standardized coordinates of y
    nominal_delta_train_s = (
        nominal_delta_train_phys - scaler_y.mean_
    ) / scaler_y.scale_

    residual_targets_full = (
        y_tr_s - nominal_delta_train_s)


    # --------------------------------------------------
    # validation residuals
    # --------------------------------------------------
    residual_val_phys = (
        y_val - nominal_delta_val_phys)

    # first half of the validation block selects states, second half calibrates sigma_e
    res_sel = residual_val_phys[sel_m]
    res_cal = residual_val_phys[cal_m]

    # --------------------------------------------------
    # uncertainty margins
    # --------------------------------------------------
    sigma_bounds = np.std(
        res_cal,
        axis = 0,)
    sigma_bounds = np.where(
        sigma_bounds > 1e-8,
        sigma_bounds,
        1.0,)


    # --------------------------------------------------
    # state-wise validation error
    # --------------------------------------------------
    per_state_rmse_val = np.sqrt(
        np.mean(res_sel ** 2, axis = 0))


    sigma_operational = states_val_raw.std(axis=0)
    sigma_operational = np.where(
        sigma_operational > 1e-2,
        sigma_operational,
        0.2,)

    # legacy (state-level) normalisation, printed for reference only
    norm_rmse_level = per_state_rmse_val / sigma_operational

    # NRMSE on the INCREMENT: RMSE_i / std(delta x_i) on the selection half.
    # (= sqrt(1 - R^2_delta); a state-level std hides poorly modelled integrators)
    sigma_delta = y_val[sel_m].std(axis=0)
    sigma_delta = np.where(sigma_delta > 1e-8, sigma_delta, 1.0)
    norm_rmse_val = per_state_rmse_val / sigma_delta

    # --------------------------------------------------
    # binary state-selection (manuscript Eq 8)
    # --------------------------------------------------
    gamma_thresh = float(getattr(cfg.model, "residual_gate_tol_delta", 0.30))
    
    # create the hard binary mask S (s_i in {0, 1})
    s_mask = np.where(norm_rmse_val >= gamma_thresh, 1.0, 0.0)

    # sin/cos of yaw are one quantity: select both or neither
    if "yaw_sin" in output_vars and "yaw_cos" in output_vars:
        i_s, i_c = output_vars.index("yaw_sin"), output_vars.index("yaw_cos")
        if s_mask[i_s] == 1.0 or s_mask[i_c] == 1.0:
            s_mask[i_s] = s_mask[i_c] = 1.0

    print(f"\n[gate] threshold on increment-NRMSE = {gamma_thresh:.3f}")
    print("[gate] sweep (threshold -> #selected):",
          {f"{t:.2f}": int((norm_rmse_val >= t).sum()) for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)})
    import json as _json
    _gate_tbl = {v: {"increment_nrmse": float(a), "level_nrmse_legacy": float(l),
                     "linear_rmse": float(r), "selected": bool(m)}
                 for v, a, l, r, m in zip(output_vars, norm_rmse_val, norm_rmse_level,
                                          per_state_rmse_val, s_mask)}
    with open(Path(cfg.paths.logs) / "gate_table.json", "w") as _f:
        _json.dump({"threshold": gamma_thresh, "states": _gate_tbl}, _f, indent=2)

    # ---- final selection: open-loop multi-step gate (default) -------------------------------
    # one-step increments at 10 Hz are noise-dominated (increment-NRMSE ~ 1 for most states), so the
    # one-step table above is diagnostic only. A state is selected when the linear model lacks skill at
    # the horizon h AND a probe network measurably improves the validation rollout (selection half only).
    gate_mode = str(getattr(cfg.model, "gate_mode", "multistep"))
    # s_mask_onestep = s_mask.copy()
    if gate_mode == "multistep":
        from src.evaluation.horizon_skill import multistep_gate
        s_mask, _gate_ms = multistep_gate(
            df, va_idx, sel_m, nominal, output_vars, cfg.input_vars, features,
            scaler_X, scaler_y, X_tr_s, residual_targets_full,
            h=int(getattr(cfg.model, "gate_h", 10)),
            need_thresh=getattr(cfg.model, "gate_need", None),
            margin=float(getattr(cfg.model, "gate_margin", 0.05)),
            gain_thresh=float(getattr(cfg.model, "gate_gain", 0.10)),
            block=100,)
        with open(Path(cfg.paths.logs) / "gate_table_multistep.json", "w") as _f:
            _json.dump(_gate_ms, _f, indent=2)
        # selection-rule comparison: the same pipeline with the states chosen another way
        rule = str(getattr(cfg.model, "selection_rule", "gate"))
        if rule != "gate":
            from src.evaluation.horizon_skill import apply_selection_rule
            s_mask = apply_selection_rule(rule, s_mask, _gate_ms, output_vars,
                                          seed=int(getattr(cfg.model, "selection_seed", 0)),
                                          skill_max=float(getattr(cfg.model, "selection_skill_max", 0.5)))

    print("\n[gate] Per-state operational NRMSE on validation:")
    for vname, nrmse, s_val in zip(output_vars, norm_rmse_val, s_mask):
        tag = "Selected (NN)" if s_val == 1.0 else "Linear Only"
        print(f"  {vname:<22} {nrmse:.4f}  {tag}")

    # extract exactly which indices the neural network is allowed to touch
    selected_residual_indices = np.where(s_mask == 1.0)[0].astype(int)

    # guarantee at least one selected state (fallback)
    if selected_residual_indices.size == 0:
        selected_residual_indices = np.array([int(np.argmax(norm_rmse_val))], dtype=int)

    selected_residual_states = [output_vars[i] for i in selected_residual_indices]
    
    # We pass the binary mask down to the bundle to replace the old smooth_gating_weights
    smooth_gating_weights = s_mask 

    # --------------------------------------------------
    # selective residual targets
    # --------------------------------------------------
    selected_targets = residual_targets_full[
        :,
        selected_residual_indices,
    ].copy()

    print("[DATUM] Selective target shape:", selected_targets.shape)
    print(
        "[DATUM] Selective target dimensionality:",
        f"{selected_targets.shape[1]} / {len(output_vars)} states")

    # --------------------------------------------------
    # model paths
    # --------------------------------------------------

    import hashlib
    import inspect
    import json

    import joblib

    _core = {
        "features": features,
        "split": [test_start, test_end, train_start, train_end, plant_start, n_train],
        "targets": "residual-on-intercept-nominal-v2",     # bump this string if the target definition changes
        "cv": "group-block-v1",
        "trainer": hashlib.md5(inspect.getsource(build_mlp_optuna).encode()).hexdigest(),   # editing train.py invalidates the cache
        "optuna": [getattr(cfg.optuna, "n_trials", None), getattr(cfg.optuna, "direction", None)],
        "data": hashlib.md5(np.ascontiguousarray(np.round(
            df[features + target_deltas].to_numpy(float)[::37], 5)).tobytes()).hexdigest(),
        "nominal": hashlib.md5(np.round(np.concatenate(
            [nominal.A.ravel(), nominal.B.ravel(), nominal.b.ravel()]), 6).tobytes()).hexdigest(),
        "frame": nominal.frame,
        "seed": seed,
    }
    # the dense model does not depend on the selected states -> its signature excludes them,
    # so changing the gate only retrains the selective model
    _sig_dense = hashlib.md5(json.dumps(_core).encode()).hexdigest()
    _sig_sel = hashlib.md5(json.dumps({**_core, "selected": selected_residual_indices.tolist()}).encode()).hexdigest()
    _sig_path = Path(cfg.paths.models) / "cache_signature.txt"
    _old = _sig_path.read_text().split() if _sig_path.exists() else []
    _cfg_force = bool(getattr(cfg.model, "force_retrain", False))
    _force_dense = _cfg_force or len(_old) < 1 or _old[0] != _sig_dense
    _force_sel = _cfg_force or len(_old) < 2 or _old[1] != _sig_sel
    if _force_dense:
        print("[pipeline] dense-model cache signature changed -> retraining dense residual model")
    if _force_sel:
        print("[pipeline] selective-model cache signature changed -> retraining DATUM residual model")

    dense_model_path = (
        Path(cfg.paths.models)
        / "dense_residual_model.pkl")

    selective_model_path = (
        Path(cfg.paths.models)
        / "residual_model.pkl")


    # --------------------------------------------------
    # preserve an old 11-output residual model as the
    # dense baseline if it exists
    # --------------------------------------------------

    def _model_output_dim(model):

        if hasattr(model, "n_outputs_"):
            return int(model.n_outputs_)

        if hasattr(model, "estimators_"):
            return len(model.estimators_)

        if hasattr(model, "coefs_"):
            return int(model.coefs_[-1].shape[1])

        raise ValueError(
            "Unable to determine residual "
            "model output dimension.")


    # --------------------------------------------------
    # dense residual baseline
    # --------------------------------------------------

    dense_residual_model = None

    if (
        dense_model_path.exists()
        and not _force_dense
    ):

        print(
            "\n[pipeline] Loading dense "
            "11-output residual model:")

        print(f"  {dense_model_path}")

        dense_residual_model = joblib.load(dense_model_path)
        dense_dim = _model_output_dim(dense_residual_model)

        print("[DENSE] Dense model output dimension:",
            dense_dim,)

        if dense_dim != len(output_vars):

            raise ValueError(
                "Dense residual model has "
                f"{dense_dim} outputs but "
                f"{len(output_vars)} states exist.")

    else:

        print(
            "\n[DENSE] Training dense "
            "11-output residual baseline...")

        dense_residual_model = build_mlp_optuna(
            X_tr_s,
            residual_targets_full,
            scaler_y=scaler_y,
            cfg=cfg,
            seed=seed,
            groups=tr_idx // 100,)

        dense_dim = _model_output_dim(dense_residual_model)

        if dense_dim != len(output_vars):

            raise RuntimeError(
                "Dense residual model training "
                "produced the wrong number of outputs: "
                f"{dense_dim} != {len(output_vars)}")

        joblib.dump(
            dense_residual_model,
            dense_model_path,)

        print(
            "[DENSE] Saved dense residual model → "
            f"{dense_model_path}")

    # --------------------------------------------------
    # selective DATUM residual model
    # --------------------------------------------------

    selective_residual_model = None

    expected_selective_outputs = len(selected_residual_indices)

    if (
        selective_model_path.exists()
        and not _force_sel
    ):

        print(
            "\n[pipeline] Loading selective "
            "DATUM residual model:")

        print(f"  {selective_model_path}")

        selective_residual_model = joblib.load(selective_model_path)

        selective_dim = _model_output_dim(selective_residual_model)

        print(
            "[DATUM] Selective model output dimension:",
            selective_dim,
        )

        if selective_dim != expected_selective_outputs:

            print(
                "[DATUM] Cached selective model "
                "has the wrong output dimension.")
            print(f"  cached = {selective_dim}")
            print(f"  needed = {expected_selective_outputs}")
            print("[DATUM] Retraining selective model...")

            selective_residual_model = None


    if selective_residual_model is None:

        print("\n[DATUM] Training selective residual model...")

        selective_residual_model = build_mlp_optuna(
            X_tr_s,
            selected_targets,
            scaler_y    = scaler_y,
            cfg         = cfg,
            active_mask = selected_residual_indices,
            seed        = seed,
            groups      = tr_idx // 100,)

        selective_dim = _model_output_dim(selective_residual_model)

        if selective_dim != expected_selective_outputs:

            raise RuntimeError(
                "Selective DATUM model training "
                "produced the wrong number of outputs: "
                f"{selective_dim} != "
                f"{expected_selective_outputs}"
            )

        joblib.dump(
            selective_residual_model,
            selective_model_path,
        )

        print(
            "[DATUM] Saved selective residual model → "
            f"{selective_model_path}"
        )

    # --------------------------------------------------
    # DATUM model alias
    # --------------------------------------------------
    #
    # The remainder of the pipeline historically uses
    # residual_model for the DATUM controller model.
    # Keep that name as an explicit alias, but do not
    # maintain any legacy model behavior.
    # --------------------------------------------------

    residual_model = selective_residual_model
    _sig_path.write_text(_sig_dense + "\n" + _sig_sel + "\n")

    # gp-mpc baseline: same features, targets and selected states as datum
    gp_residual_model = None
    if bool(getattr(cfg.model, "gp_baseline", True)):
        from src.models.gp_residual import GPResidual
        gp_path = Path(cfg.paths.models) / "gp_residual_model.pkl"
        gp_sig_path = Path(cfg.paths.models) / "gp_signature.txt"
        n_gp = int(getattr(cfg.model, "gp_points", 600))
        gp_sig = hashlib.md5((_sig_sel + str(n_gp)).encode()).hexdigest()
        if gp_path.exists() and gp_sig_path.exists() and gp_sig_path.read_text().strip() == gp_sig:
            gp_residual_model = joblib.load(gp_path)
        else:
            print(f"\n[GP] fitting gp residual ({n_gp} points, {len(selected_residual_indices)} states)...")
            gp_residual_model = GPResidual(n_gp, seed).fit(X_tr_s, selected_targets)
            joblib.dump(gp_residual_model, gp_path)
            gp_sig_path.write_text(gp_sig)

    print(
        "\n[DATUM] Model configuration:"
    )

    print(
        "  Dense residual model : "
        f"{_model_output_dim(dense_residual_model)} outputs"
    )

    print(
        "  DATUM residual model : "
        f"{_model_output_dim(residual_model)} outputs"
    )

    print(
        "  DATUM states         : "
        f"{selected_residual_states}")


    # --------------------------------------------------
    # selective offline evaluation
    # --------------------------------------------------

    nominal_delta_test_phys = (
        nominal_delta_physical(
            df_test
        )
    )

    nominal_delta_test_s = (
        nominal_delta_test_phys
        - scaler_y.mean_
    ) / scaler_y.scale_


    # --------------------------------------------------
    # Predict only the selected residual states
    # --------------------------------------------------

    residual_pred_selected = (
        residual_model.predict(
            X_te_s
        )
    )

    if residual_pred_selected.ndim == 1:
        residual_pred_selected = (
            residual_pred_selected.reshape(
                -1,
                1,
            )
        )


    expected_outputs = len(
        selected_residual_indices
    )

    if (
        residual_pred_selected.shape[1]
        != expected_outputs
    ):

        raise RuntimeError(
            "DATUM residual model output dimension "
            "does not match the selected residual states: "
            f"model={residual_pred_selected.shape[1]}, "
            f"selected={expected_outputs}"
        )


    # --------------------------------------------------
    # reconstruct full 11-state residual vector
    # --------------------------------------------------

    residual_pred_s = np.zeros_like(
        y_te_s
    )

    residual_pred_s[
        :,
        selected_residual_indices,
    ] = residual_pred_selected


    # --------------------------------------------------
    # Combine nominal model + DATUM residual
    # --------------------------------------------------

    combined_pred = (
        nominal_delta_test_s
        + residual_pred_s
    )


    # --------------------------------------------------
    # Overall evaluation
    # --------------------------------------------------

    nominal_rmse = np.sqrt(
        np.mean(
            (
                y_te_s
                - nominal_delta_test_s
            ) ** 2
        )
    )

    residual_rmse = np.sqrt(
        np.mean(
            (
                y_te_s
                - combined_pred
            ) ** 2
        )
    )

    improvement = (
        100.0
        * (
            nominal_rmse
            - residual_rmse
        )
        / nominal_rmse
        if nominal_rmse > 1e-12
        else 0.0
    )

    print(
        "\n========== DATUM SELECTIVE RESIDUAL EVALUATION =========="
    )

    print(
        f"Nominal NRMSE   : "
        f"{nominal_rmse:.5f}"
    )

    print(
        f"DATUM NRMSE     : "
        f"{residual_rmse:.5f}"
    )

    print(
        f"Residual gain   : "
        f"{improvement:.2f}%"
    )


    # --------------------------------------------------
    # Active-state-only evaluation
    # --------------------------------------------------

    active_idx = selected_residual_indices

    nominal_active_rmse = np.sqrt(
        np.mean(
            (
                y_te_s[:, active_idx]
                - nominal_delta_test_s[
                    :, active_idx
                ]
            ) ** 2
        )
    )

    combined_active_rmse = np.sqrt(
        np.mean(
            (
                y_te_s[:, active_idx]
                - combined_pred[
                    :, active_idx
                ]
            ) ** 2
        )
    )

    active_gain = (
        100.0
        * (
            nominal_active_rmse
            - combined_active_rmse
        )
        / nominal_active_rmse
        if nominal_active_rmse > 1e-12
        else 0.0
    )

    print(
        f"[DATUM ACTIVE STATES] "
        f"nominal={nominal_active_rmse:.5f} "
        f"combined={combined_active_rmse:.5f} "
        f"gain={active_gain:.2f}%"
    )


    # --------------------------------------------------
    # Convert predictions back to physical units
    # --------------------------------------------------

    preds_mlp = (
        scaler_y.inverse_transform(
            combined_pred
        )
    )

    actual_mlp = (
        scaler_y.inverse_transform(
            y_te_s
        )
    )

    all_preds[
        "DATUM+Residual"
    ] = preds_mlp

    # one-step error std (physical units) of each predictor on the held-out
    # calibration half (never used for training or state selection)
    X_cal_s = scaler_X.transform(X_val[cal_m])

    def _sigma_cal(model, idx):
        r = np.asarray(model.predict(X_cal_s), dtype=float)
        r = r.reshape(len(X_cal_s), -1)
        full = np.zeros((len(r), len(output_vars)))
        full[:, idx] = r
        pred = nominal_delta_val_phys[cal_m] + full * scaler_y.scale_
        sd = np.std(y_val[cal_m] - pred, axis=0, ddof=1)
        return np.where(sd > 1e-8, sd, 1.0)

    sigma_datum = _sigma_cal(residual_model, selected_residual_indices)
    sigma_dense = _sigma_cal(dense_residual_model, np.arange(len(output_vars)))
    sigma_gp = (_sigma_cal(gp_residual_model, selected_residual_indices)
                if gp_residual_model is not None else None)
    print("[calib] sigma_e nominal:", np.round(sigma_bounds, 4))
    print("[calib] sigma_e dense  :", np.round(sigma_dense, 4))
    print("[calib] sigma_e DATUM  :", np.round(sigma_datum, 4))

    # ---- open-loop multi-step prediction accuracy vs horizon (paper figure) ----
    try:
        from src.evaluation.horizon_skill import run_horizon_skill
        run_horizon_skill(
            df=df, test_idx=sp.test,
            nominal=nominal,
            state_vars=output_vars, input_vars=cfg.input_vars, feature_list=features,
            scaler_X=scaler_X, scaler_y=scaler_y,
            models={
                "Nominal linear":     (None, None),
                "Linear + dense MLP": (dense_residual_model, np.arange(len(output_vars))),
                "DATUM":              (residual_model, selected_residual_indices),
                **({"GP residual": (gp_residual_model, selected_residual_indices)}
                   if gp_residual_model is not None else {}),
            },
            save_dir=Path(cfg.paths.plots), dT=float(df["dT"].mean()),
            h_max=int(getattr(cfg.mpc, "horizon", 25)),)
    except Exception as e:  # noqa: BLE001
        print(f"[horizon_skill] figure failed: {e}")


    # --------------------------------------------------
    # ── 7B. independent identified nonlinear surrogate plant
    # --------------------------------------------------
    print(
        "\n[pipeline] Training independent identified nonlinear "
        "surrogate plant from held-out telemetry block...")

    plant_state = df_plant[output_vars].to_numpy(
        dtype   = float)
    plant_input = df_plant[cfg.input_vars].to_numpy(
        dtype   = float)
    plant_delta = y_plant.astype(float)

    # use the controller-derived nominal model to construct plant residual targets
    plant_nominal_delta = nominal.delta_numpy(plant_state, plant_input)
    plant_residual_phys = (plant_delta - plant_nominal_delta)


    X_plant_train = X_plant[p_tr_rel]
    X_plant_val = X_plant[p_va_rel]

    r_plant_train = plant_residual_phys[p_tr_rel]
    r_plant_val = plant_residual_phys[p_va_rel]

    # plant-specific scalers are fit only on the plant-training split
    plant_scaler_X = StandardScaler().fit(X_plant_train)
    plant_scaler_y = StandardScaler().fit(r_plant_train)

    X_plant_train_s = plant_scaler_X.transform(X_plant_train)
    X_plant_val_s = plant_scaler_X.transform(X_plant_val)
    r_plant_train_s = plant_scaler_y.transform(r_plant_train)

    plant_base = MLPRegressor(
        hidden_layer_sizes = (128, 128, 128),
        alpha           = 1e-4,
        batch_size      = 128,
        learning_rate_init = 1e-3,
        activation      = "tanh",
        solver          = "adam",
        max_iter        = 300,
        early_stopping  = True,
        random_state    = int(getattr(cfg, "plant_seed", seed)) + 57,)

    plant_mlp = MultiOutputRegressor(
        plant_base,
        n_jobs = -1,)
    plant_mlp.fit(
        X_plant_train_s,
        r_plant_train_s,)

    r_plant_pred_val_s = plant_mlp.predict(
        X_plant_val_s)
    r_plant_pred_val = plant_scaler_y.inverse_transform(
        r_plant_pred_val_s)

    plant_val_rmse = np.sqrt(
        np.mean(
            (r_plant_val - r_plant_pred_val) ** 2
        )
    )

    print(
        f"[plant] Training rows   : "
        f"{len(X_plant_train):,}")
    print(
        f"[plant] Validation rows : "
        f"{len(X_plant_val):,}")
    print(
        f"[plant] Hold-out residual RMSE: "
        f"{plant_val_rmse:.6f}")

    save_model(
        plant_mlp,
        Path(cfg.paths.models)
        / "plant_residual_model.pkl",)
    save_model(
        plant_scaler_X,
        Path(cfg.paths.models)
        / "plant_feature_scaler.pkl",)
    save_model(
        plant_scaler_y,
        Path(cfg.paths.models)
        / "plant_target_scaler.pkl",)
    save_model(
        features,
        Path(cfg.paths.models)
        / "plant_feature_list.pkl",)

    print(
        "[pipeline] Independent surrogate-plant model and "
        "scalers saved.")



    # --------------------------------------------------
    # ── 8. MPC bundle ─────────────────────────────────
    # --------------------------------------------------
    ref_cols = [f"{s}_next" for s in output_vars]
    if all(c in df_test.columns for c in ref_cols):
        ref_traj_test = df_test[ref_cols].to_numpy(dtype=float)
    else:
        ref_traj_test = df_test[output_vars].shift(-1).ffill().to_numpy(dtype=float)

    x0_test = df_test[output_vars].iloc[0].to_numpy(dtype=float)

    mpc_bundle = run_mpc_train(
        df_train       = df_train,
        state_vars     = output_vars,
        input_vars     = cfg.input_vars,
        cfg            = cfg,
        scaler_X       = scaler_X,
        scaler_y       = scaler_y,
        ref_traj       = ref_traj_test,
        x0             = x0_test,
        smooth_gating_weights = smooth_gating_weights,
        residual_model = residual_model,
        selected_residual_indices = selected_residual_indices,
        selected_residual_states  = selected_residual_states,
        nominal        = nominal,
        input_types    = cfg.input_types,
    )



    # --------------------------------------------------
    # ── 9. save artifacts ─────────────────────────────
    # --------------------------------------------------
    if linear_model is not None:
        compute_permutation_importance(linear_model, X_te_s, y_te_s, features)

    save_config(cfg, Path(cfg.paths.logs) / "config_snapshot.json")
    save_model(scaler_X, cfg.paths.feature_scaler)
    save_model(scaler_y, cfg.paths.target_scaler)
    save_model(linear_model, Path(cfg.paths.models) / "linear_model.pkl")
    save_metrics(
        {
            "vehicle": vehicle_type,
            "models": {
                "linear": res_linear["overall"],
                "residual_gain_pct": float(improvement),
            },
        },
        cfg.paths.metrics_out,
    )


    # --------------------------------------------------
    # ── 10. offline evaluation plots ──────────────────
    # --------------------------------------------------

    actual_next = actual_mlp if actual_mlp is not None else actual_linear
    make_plots = bool(getattr(cfg.mpc, "make_plots", True))

    if make_plots:
        run_plots(
            df_test        = df_test,
            actual_next    = actual_next,
            preds_dict     = all_preds,
            state_vars     = output_vars,
            input_vars     = cfg.input_vars,
            cfg            = cfg,
            best_estimator = residual_model,
            X_train_scaled = X_tr_s,
            y_train_scaled = y_tr_s,)



    # --------------------------------------------------
    # ── 11. MPC closed-loop simulation comparison ─────
    # --------------------------------------------------

    dT_dataset = float(df['dT'].mean()) if 'dT' in df.columns else None
    dT_bundle  = float(mpc_bundle.get('dT', dT_dataset if dT_dataset is not None else 0.1))

    if dT_dataset is not None and not np.isclose(dT_dataset, dT_bundle):
        raise ValueError(
            f"Dataset dT ({dT_dataset:.6f}) does not match "
            f"MPC bundle dT ({dT_bundle:.6f}).")

    dT = dT_bundle

    feature_spec = {
        "state_vars": output_vars,
        "input_vars": cfg.input_vars,
        "feature_list": features,
        "aux_vars": [],
        "dt": float(dT),
    }

    from src.simulation.power_model import fit_power_evaluator
    power_eval = None
    if df["bat_cur"].abs().max() > 0:             # px4 sitl logs no battery current: no energy metric there
        power_eval = fit_power_evaluator(
            df, cfg.motor_vars, output_vars, cfg.vehicle_profile.motor_types,
            exclude=((n_flight1, len(df)) if n_flight1 is not None else (sp.test_start - 100, sp.test_end + 100)),
            holdout=sp.test)
    else:
        print("[power] no battery current in the logs: energy evaluator skipped")
    try:
        from src.simulation.power_model import validate_physics_reference
        from src.utils.vehicle import AERO_PARAMS
        validate_physics_reference(df, AERO_PARAMS)
    except Exception as e:  # noqa: BLE001
        print(f"[power] physics reference check skipped: {e}")

    import copy
    out = {}
    for sc_name, sc_over in (scenarios or [("default", {})]):
        sc_cfg = apply_overrides(copy.deepcopy(cfg), sc_over)
        sc_cfg.mpc.scenario_name = sc_name
        print(f"\n[pipeline] ── closed-loop scenario: {sc_name} {sc_over} ──")
        simulation_results = run_mpc_comparison(
            cfg            = sc_cfg,
            df_test        = df_test,
            state_vars     = output_vars,
            input_vars     = cfg.input_vars,
            feature_spec   = feature_spec,
            scaler_X       = scaler_X,
            scaler_y       = scaler_y,
            sigma_bounds   = sigma_bounds,
            sigma_datum    = sigma_datum,
            sigma_dense    = sigma_dense,
            sigma_gp       = sigma_gp,
            power_evaluator = power_eval,
            residual_model = residual_model,
            dense_residual_model = dense_residual_model,
            gp_residual_model = gp_residual_model,
        )
        out[sc_name] = {"results": simulation_results, "ref_traj": ref_traj_test, "state_vars": output_vars,
                        "dT": dT, "selected_states": selected_residual_states, "overrides": sc_over,
                        "u_min": list(cfg.mpc.u_min), "u_max": list(cfg.mpc.u_max)}

    if make_plots and scenarios is None:
        run_plotly_dashboard(
            results    = simulation_results,
            ref_traj   = mpc_bundle.get('ref_traj', np.zeros((len(df_test), len(output_vars)))),
            state_vars = output_vars,
            input_vars = cfg.input_vars,
            u_min      = cfg.mpc.u_min,
            u_max      = cfg.mpc.u_max,
            dT         = dT,
            bat_mah    = float(getattr(cfg.mpc, 'battery_ah', 27.0)),
            v_nominal  = float(getattr(cfg.mpc, 'v_nominal', 44.4)),
            save_dir   = Path(cfg.paths.plots),)

    print("\n[pipeline] DATUM Core System Identification Pipeline Completed Safely.\n")
    return out


# entry point
if __name__ == "__main__":
    main()