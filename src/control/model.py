"""
src/control/model.py

do-mpc discrete model:
    x_{k+1} = x_k + A x_k + B u_k + b  [+ E_A g_theta(z_k)]  [+ wind preview]

residual_mode = "rti" replaces g_theta(z_k) with its per-step linearisation (src/control/rti.py).

The residual feature vector z_k is assembled BY NAME from `feature_list`
(the same list used to train the scalers/MLP), so ordering cannot drift
from training.
"""

import casadi as ca
import do_mpc
import numpy as np

from src.simulation.wind_model import drag_wind_delta

_SUPPORTED_AUX = {
    "windSpeed", "wind_x", "wind_y", "windStrength_idx",
    "bat_volt", "bat_cur", "dT", "flight_phase",
    "gyr_x", "gyr_y", "gyr_z", "imu_x_filt", "imu_y_filt", "imu_z_filt",
}


def _make_do_mpc_model(
    A, B, b,
    casadi_residual           = None,
    feat_scaler_mean          = None,
    feat_scaler_std           = None,
    residual_y_mean           = None,   # unused: mean cancels in residual targets
    residual_y_std            = None,
    smooth_gating_weights     = None,   # unused, kept for API compatibility
    selected_residual_indices = None,
    use_wind                  = False,  # True -> controller previews the physical wind
    feature_list              = None,
    state_vars                = None,
    input_vars                = None,
    wind_drag_coeff           = 0.005,
    dT                        = 0.1,
    feat_clip                 = None,   # clip standardized features to +-feat_clip
    resid_clip                = None,   # clip the standardized network output to +-resid_clip
    nominal                   = None,   # NominalModel (heading-frame or NED); if None -> legacy linear A,B,b
    residual_mode             = "exact",  # exact: network inside every step | rti: linearised per step (src/control/rti.py)
    disturbance_tvp           = False,  # True -> additive d_hat TVP (offset-free MPC, src/control/observer.py)
):
    A = np.asarray(A, float); B = np.asarray(B, float)
    n_x, n_u = A.shape[0], B.shape[1]
    if A.shape != (n_x, n_x) or B.shape[0] != n_x:
        raise ValueError(f"bad A/B shapes {A.shape}, {B.shape}")
    b = np.asarray(b, float).reshape(-1)
    if b.size != n_x:
        raise ValueError(f"b must have {n_x} entries; got {b.size}")

    model = do_mpc.model.Model("discrete")
    x = model.set_variable("_x", "x", shape=(n_x, 1))
    u = model.set_variable("_u", "u", shape=(n_u, 1))
    model.set_variable("_tvp", "xr", shape=(n_x, 1))
    tvp = {"flight_phase": model.set_variable("_tvp", "flight_phase", shape=(1, 1))}
    model.set_variable("_tvp", "u_ub", shape=(n_u, 1))      # stage-wise input upper bound (lift off in forward flight)
    model.set_variable("_p", "tightened_bounds", shape=(n_x, 1))
    model.set_variable("_p", "mu_state", shape=(1, 1))

    rho = float(np.max(np.abs(np.linalg.eigvals(np.eye(n_x) + A))))
    print(f"[model] max |eig(I+A)| = {rho:.6f}")
    if not np.isfinite(rho):
        raise ValueError("non-finite nominal dynamics")

    def _tvp(name):
        if name not in tvp:
            tvp[name] = model.set_variable("_tvp", name, shape=(1, 1))
        return tvp[name]

    def _nominal_rhs(xs, us):
        return (nominal.rhs_casadi(xs, us) if nominal is not None
                else xs + ca.DM(A) @ xs + ca.DM(B) @ us + ca.DM(b.reshape(-1, 1)))

    # ---------------- learned residual (selected states, physical units) ----------------
    sel = None
    if casadi_residual is not None:
        if feature_list is None or state_vars is None or input_vars is None:
            raise ValueError("residual model requires feature_list/state_vars/input_vars")
        if feat_scaler_mean is None or feat_scaler_std is None or residual_y_std is None:
            raise ValueError("residual model requires scaler statistics")

        feat_mean = np.asarray(feat_scaler_mean, float).ravel()
        feat_std  = np.asarray(feat_scaler_std, float).ravel()
        y_std     = np.asarray(residual_y_std, float).ravel()
        if len(feature_list) != feat_mean.size or feat_mean.size != feat_std.size:
            raise ValueError(
                f"feature_list has {len(feature_list)} names but scaler has {feat_mean.size}")
        if y_std.size != n_x:
            raise ValueError(f"residual_y_std must have {n_x} entries")

        sel = (np.arange(n_x) if selected_residual_indices is None
               else np.asarray(selected_residual_indices, int).ravel())
        if sel.size == 0 or sel.min() < 0 or sel.max() >= n_x:
            raise ValueError(f"invalid selected_residual_indices {sel.tolist()}")
        for k in feature_list:
            if k not in state_vars and k not in input_vars and k not in _SUPPORTED_AUX:
                raise KeyError(f"feature '{k}' is neither a state, an input nor a supported TVP")

    def _residual_sel(xs, us, aux):
        """network correction on the selected states [physical units], shape (n_sel, 1)."""
        fmap = {}
        for i, k in enumerate(state_vars): fmap[k] = xs[i]
        for i, k in enumerate(input_vars): fmap[k] = us[i]
        feat = ca.vertcat(*[fmap[k] if k in fmap else aux(k) for k in feature_list])
        feat_scaled = (feat - ca.DM(feat_mean.reshape(-1, 1))) / ca.DM(feat_std.reshape(-1, 1))
        if feat_clip is not None:
            feat_scaled = ca.fmax(-float(feat_clip), ca.fmin(float(feat_clip), feat_scaled))
        r = casadi_residual(feat_scaled)
        r = ca.reshape(r, int(r.numel()), 1)
        if resid_clip is not None:
            r = ca.fmax(-float(resid_clip), ca.fmin(float(resid_clip), r))
        if int(r.numel()) != sel.size:
            raise ValueError(f"network outputs {int(r.numel())} != {sel.size} selected states")
        return r * ca.DM(y_std[sel].reshape(-1, 1))

    def _embed(r_sel):
        full = ca.SX.zeros(n_x, 1)
        for j, si in enumerate(sel):
            full[int(si)] = r_sel[j]
        return full

    def _wind_vec(xs, aux):
        if state_vars is None or "x_speed" not in state_vars or "y_speed" not in state_vars:
            raise ValueError("wind preview needs state_vars containing x_speed and y_speed")
        ix, iy = state_vars.index("x_speed"), state_vars.index("y_speed")
        dvx, dvy = drag_wind_delta(xs[ix], xs[iy], aux("wind_phys_x"), aux("wind_phys_y"),
                                   float(dT), float(wind_drag_coeff), math=ca)
        wvec = ca.SX.zeros(n_x, 1)
        wvec[ix] = dvx; wvec[iy] = dvy
        return wvec

    rhs = _nominal_rhs(x, u)
    if disturbance_tvp:
        rhs = rhs + model.set_variable("_tvp", "d_hat", shape=(n_x, 1))
    if use_wind:
        rhs = rhs + _wind_vec(x, _tvp)

    if casadi_residual is not None and residual_mode == "exact":
        rhs = rhs + _embed(_residual_sel(x, u, _tvp))

    elif casadi_residual is not None and residual_mode == "rti":
        # residual enters AFFINELY: r ~ c + Jx x + Ju u, coefficients refreshed every step by ResidualRTI.
        # the aux TVPs are still declared so the shared tvp_fun fills them (the linearizer reads them back).
        for k in feature_list:
            if k not in state_vars and k not in input_vars:
                _tvp(k)
        n_sel = int(sel.size)
        c  = model.set_variable("_tvp", "res_c",  shape=(n_sel, 1))
        Jx = model.set_variable("_tvp", "res_Jx", shape=(n_sel * n_x, 1))
        Ju = model.set_variable("_tvp", "res_Ju", shape=(n_sel * n_u, 1))
        model.set_variable("_tvp", "rti_ubar", shape=(n_u, 1))       # linearisation inputs (trust region)
        rhs = rhs + _embed(c + ca.reshape(Jx, n_sel, n_x) @ x + ca.reshape(Ju, n_sel, n_u) @ u)

        # standalone functions of (x, u, aux) for the linearizer, with aux in a fixed order
        aux_syms = {}
        def _fresh(name):
            if name not in aux_syms:
                aux_syms[name] = ca.SX.sym(name)
            return aux_syms[name]
        xs, us = ca.SX.sym("x", n_x), ca.SX.sym("u", n_u)
        r_s = _residual_sel(xs, us, _fresh)
        step_s = _nominal_rhs(xs, us) + _embed(r_s) + (_wind_vec(xs, _fresh) if use_wind else 0)
        aux_names = list(aux_syms)
        aux_v = ca.vertcat(*[aux_syms[k] for k in aux_names]) if aux_names else ca.SX.zeros(0, 1)
        model.datum_rti = {
            "res_fn":    ca.Function("datum_residual", [xs, us, aux_v], [r_s]),
            "step_fn":   ca.Function("datum_full_step", [xs, us, aux_v], [step_s]),
            "aux_names": aux_names, "n_sel": n_sel, "n_x": n_x, "n_u": n_u,
        }

    elif casadi_residual is not None:
        raise ValueError(f"residual_mode must be 'exact' or 'rti'; got {residual_mode!r}")

    model.set_rhs("x", rhs)
    model.setup()
    return model