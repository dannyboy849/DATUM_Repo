"""
src/control/rti.py

Real-time iteration (RTI) for the learned-residual MPC.

The exact residual MPC puts a tanh network inside every prediction step, so IPOPT needs many
iterations with exact second derivatives (~1 s per step, frequent max-iter exits). RTI instead
linearises the residual once per control step along a reference trajectory and hands the solver

    x_{h+1} = f_nom(x_h, u_h) + E [ r_h + J^x_h (x_h - xbar_h) + J^u_h (u_h - ubar_h) ]

where (xbar, ubar) is the previous optimal input sequence shifted by one step and re-simulated
from the measured state through the FULL model (nominal + network). The residual enters the
optimisation affinely, so the problem has the same structure as the nominal MPC and solves at
nominal-MPC speed. The linearisation is exact at (xbar, ubar): rhs_rti = rhs_exact there.

    Diehl, Bock, Schloeder, "A real-time iteration scheme for nonlinear optimization in optimal
    feedback control", SIAM J. Control Optim. 43(5), 2005.
"""
import casadi as ca
import numpy as np


class ResidualRTI:
    def __init__(self, info, N_h, u_init, n_iter=1, input_jacobian=True):
        self.res_fn     = info["res_fn"]          # (x, u, aux) -> scaled residual on the selected states
        self.step_fn    = info["step_fn"]         # (x, u, aux) -> full next state (nominal + residual)
        self.aux_names  = list(info["aux_names"])
        self.n_sel      = int(info["n_sel"])
        self.n_x, self.n_u = int(info["n_x"]), int(info["n_u"])
        self.N          = int(N_h)
        self.n_iter     = max(1, int(n_iter))   # >1: re-linearise along the new solution within the same step
        self.u_init     = np.asarray(u_init, float).reshape(-1)
        self.use_ju     = bool(input_jacobian)   # False: the residual is frozen in u (input authority from the nominal only)

        xs, us = ca.SX.sym("x", self.n_x), ca.SX.sym("u", self.n_u)
        aux = ca.SX.sym("aux", max(len(self.aux_names), 1))
        aux_in = aux if self.aux_names else ca.SX.zeros(0, 1)
        r = self.res_fn(xs, us, aux_in)
        lin = ca.Function("res_lin", [xs, us, aux], [r, ca.jacobian(r, xs), ca.jacobian(r, us)])
        self._lin = lin.map(self.N + 1)
        self.reset()

    # ------------------------------------------------------------------ closed-loop hooks
    def reset(self):
        self.u_traj = np.tile(self.u_init, (self.N, 1))
        self.x0 = None
        self.aux0 = None

    def set_x0(self, x0):
        self.x0 = np.asarray(x0, float).reshape(-1)

    def _solution_inputs(self, mpc):
        return np.column_stack([np.asarray(mpc.opt_x_num["_u", k, 0], float).reshape(-1)
                                for k in range(self.N)]).T

    def refine(self, mpc):
        """extra iterations on the SAME time step (same x0 and tvp): re-linearise along the new optimal
        inputs and re-solve. Returns the refined first input, or None when n_iter == 1."""
        u0 = None
        for _ in range(self.n_iter - 1):
            self.u_traj = self._solution_inputs(mpc)
            mpc.opt_p_num["_tvp"] = self.fill(self._arr)["_tvp"]
            mpc.solve()
            u0 = np.asarray(mpc.opt_x_num["_u", 0, 0] * mpc._u_scaling, float)   # as do-mpc make_step
        return u0

    def after_solve(self, mpc):
        """shift the optimal input sequence by one step: it seeds the next linearisation."""
        U = self._solution_inputs(mpc)
        self.u_traj = np.vstack([U[1:], U[-1:]])

    # ------------------------------------------------------------------ linearisation
    def _aux_matrix(self, tvp_arr):
        if not self.aux_names:
            return np.zeros((1, self.N + 1))
        return np.array([[float(np.asarray(tvp_arr["_tvp", h, n]).reshape(-1)[0]) for h in range(self.N + 1)]
                         for n in self.aux_names])

    def _rollout(self, U, AUX):
        X = np.zeros((self.N + 1, self.n_x))
        X[0] = self.x0
        aux_in = AUX if self.aux_names else np.zeros((0, self.N + 1))
        for h in range(self.N):
            X[h + 1] = np.asarray(self.step_fn(X[h], U[h], aux_in[:, h]), float).reshape(-1)
        return X

    def fill(self, tvp_arr):
        if self.x0 is None:          # do-mpc probes tvp_fun(0) at setup: structure only, no state yet
            return tvp_arr
        AUX = self._aux_matrix(tvp_arr)
        U = np.vstack([self.u_traj, self.u_traj[-1:]])                  # N+1 stages (last only pads)
        X = self._rollout(self.u_traj, AUX)
        R, JX, JU = self._lin(X.T, U.T, AUX)
        R, JX, JU = np.asarray(R), np.asarray(JX), np.asarray(JU)       # (n_sel, N+1), (n_sel, n_x*(N+1)), ...
        for h in range(self.N + 1):
            Jx = JX[:, h * self.n_x:(h + 1) * self.n_x]
            Ju = JU[:, h * self.n_u:(h + 1) * self.n_u] if self.use_ju else np.zeros((self.n_sel, self.n_u))
            c = R[:, h] - Jx @ X[h] - Ju @ U[h]
            tvp_arr["_tvp", h, "res_c"]  = c.reshape(-1, 1)
            tvp_arr["_tvp", h, "res_Jx"] = Jx.reshape(-1, 1, order="F")
            tvp_arr["_tvp", h, "res_Ju"] = Ju.reshape(-1, 1, order="F")
            tvp_arr["_tvp", h, "rti_ubar"] = U[h].reshape(-1, 1)
        self._arr = tvp_arr
        self.aux0 = AUX[:, 0].copy()          # exogenous features of this step (used by the observer next step)
        return tvp_arr

    def wrap(self, base_tvp_fun):
        def tvp_fun(t_now):
            return self.fill(base_tvp_fun(t_now))
        return tvp_fun


class CompositeHook:
    """rti + disturbance observer on one controller. the observer's model is the full learned model
    (nominal + residual), so it only estimates the error the network leaves."""

    def __init__(self, rti, observer):
        self.rti, self.obs = rti, observer
        self.obs.f = lambda x, u: np.asarray(
            rti.step_fn(x, u, rti.aux0 if rti.aux0 is not None else np.zeros(len(rti.aux_names))), float).ravel()

    def reset(self):
        self.rti.reset(); self.obs.reset()

    def set_x0(self, x0):
        self.obs.set_x0(x0); self.rti.set_x0(x0)

    def wrap(self, base_tvp_fun):
        def tvp_fun(t_now):
            return self.obs.fill(self.rti.fill(base_tvp_fun(t_now)))
        return tvp_fun

    def refine(self, mpc):
        return self.rti.refine(mpc)

    def after_solve(self, mpc):
        self.rti.after_solve(mpc); self.obs.after_solve(mpc)

