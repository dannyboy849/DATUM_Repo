"""
src/control/export.py

saves one evaluated mpc controller (the build arguments of comparison._run_variant) and rebuilds it outside the
pipeline, with the same build functions, for the onboard flight stack. the rebuilt controller steps exactly like
simulation/cl_simulation._run_loop: hook.set_x0 -> make_step -> hook.refine -> hook.after_solve.

export:   scripts/export_controller.py --run <finished run> (sets mpc.export_controllers: one <label>.ctrl.pkl each)
use:      ctrl = Controller.load("outputs/export/DATUM.ctrl.pkl"); ctrl.reset(); u = ctrl.step(x, t)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.control.controller import _build_mpc, _make_tvp_fun
from src.control.model import _make_do_mpc_model
from src.control.observer import DisturbanceObserver
from src.control.rti import CompositeHook, ResidualRTI

AUX_COLUMNS = ("bat_volt", "bat_cur", "gyr_x", "gyr_y", "gyr_z", "imu_x_filt", "imu_y_filt", "imu_z_filt")
SPEC_VERSION = 1


def save_spec(path, **spec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": SPEC_VERSION, **spec}, path)
    print(f"[export] {spec['label']} -> {path}")


class Controller:
    """one exported controller; step(x, t) returns the command for state x at time t [s] since the hand-over"""

    def __init__(self, spec, ref_traj=None, phase_traj=None, aux=None):
        if spec.get("version") != SPEC_VERSION:
            raise ValueError(f"controller spec version {spec.get('version')} != {SPEC_VERSION}")
        self.spec, s = spec, spec
        self.label, self.dT, self.state_vars = s["label"], float(s["dT"]), list(s["model_kw"]["state_vars"])
        self.input_vars = list(s["model_kw"]["input_vars"])
        self.ref_traj = np.asarray(s["ref_traj"] if ref_traj is None else ref_traj, float)
        tvp_kw = dict(s["tvp_kw"])
        if ref_traj is not None:
            # a new mission: logged trajectories (wind, battery, phase) no longer line up with it
            tvp_kw.update({k: None for k in tvp_kw if k.endswith("_traj") and k != "u_ub_traj"})
            tvp_kw["phase_traj"] = phase_traj
        aux = s.get("aux") if aux is None else aux
        aux = aux if aux is not None and ref_traj is None else pd.DataFrame()

        model = _make_do_mpc_model(s["A"], s["B"], s["b"], **s["model_kw"])
        mpc = _build_mpc(model, s["A"], s["B"], self.dT, s["N_h"], s["u_lo"], s["u_hi"], **s["mpc_kw"])
        tvp_fun = _make_tvp_fun(mpc, self.ref_traj, aux, self.dT, s["N_h"], **tvp_kw)
        h = s["hook_kw"]
        mpc.step_hook = None
        if hasattr(model, "datum_rti"):
            mpc.step_hook = ResidualRTI(model.datum_rti, s["N_h"], s["u_hover"], n_iter=h["rti_iters"],
                                        input_jacobian=h["rti_input_jacobian"])
            if h["offset_free"]:
                mpc.step_hook = CompositeHook(mpc.step_hook, DisturbanceObserver(None, self.state_vars,
                                                                                 lam=h["observer_gain"]))
            tvp_fun = mpc.step_hook.wrap(tvp_fun)
        elif h["offset_free"]:
            nominal = s["model_kw"]["nominal"]
            mpc.step_hook = DisturbanceObserver(lambda xx, uu: nominal.step_numpy(xx, uu)[0], self.state_vars,
                                                lam=h["observer_gain"])
            tvp_fun = mpc.step_hook.wrap(tvp_fun)
        mpc.set_tvp_fun(tvp_fun)

        # parameters as in _run_loop: state bounds tightened by alpha * sigma
        sigma = np.zeros(len(self.state_vars)) if s["sigma"] is None else np.asarray(s["sigma"], float).reshape(-1)
        p_tmp = mpc.get_p_template(1)
        p_tmp["_p", 0, "tightened_bounds"] = np.maximum(np.asarray(s["c_bounds"], float).reshape(-1)
                                                        - s["alpha"] * sigma, 0.0).reshape(-1, 1)
        p_tmp["_p", 0, "mu_state"] = np.array([[float(s["mu_state"])]])
        mpc.set_p_fun(lambda _: p_tmp)
        mpc.setup()
        self.mpc, self.last = mpc, {}

    @classmethod
    def load(cls, path, **kw):
        return cls(joblib.load(path), **kw)

    def reset(self, x0=None, u_prev=None):
        x0 = np.asarray(self.spec["x0"] if x0 is None else x0, float).reshape(-1, 1)
        u_prev = np.asarray(self.spec["u_hover"] if u_prev is None else u_prev, float).reshape(-1, 1)
        if self.mpc.step_hook is not None:
            self.mpc.step_hook.reset()
        self.mpc.x0, self.mpc.u0 = x0, u_prev
        self.mpc.set_initial_guess()

    def step(self, x, t=None):
        """x: state in state_vars order; t: time since the hand-over [s] (None: one dT per call, as in sim)"""
        x = np.asarray(x, float).reshape(-1)
        if t is not None:
            self.mpc._t0 = np.array([round(float(t) / self.dT) * self.dT])   # reference index follows wall time
        hook = self.mpc.step_hook
        t0 = time.perf_counter()
        if hook is not None:
            hook.set_x0(x)
        u = self.mpc.make_step(x.reshape(-1, 1))
        if hook is not None:
            u_ref = hook.refine(self.mpc)
            if u_ref is not None:
                u = u_ref
            hook.after_solve(self.mpc)
        self.last = {"solve_ms": (time.perf_counter() - t0) * 1000.0,
                     "success": bool(self.mpc.solver_stats.get("success", False))}
        return np.asarray(u, float).reshape(-1)
