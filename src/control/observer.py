"""
src/control/observer.py

Offset-free MPC baseline: nominal model + an additive disturbance estimate d_hat,

    x_{h+1} = f_nom(x_h, u_h) + d_hat          (d_hat held constant over the horizon)

    d_hat <- (1 - lam) d_hat + lam [ x_meas - f_nom(x_prev, u_prev) ]

i.e. a first-order disturbance observer on the one-step prediction error (Pannocchia & Rawlings,
AIChE J. 49(2), 2003; Maeder, Borrelli & Morari, Automatica 45(6), 2009). It removes steady model
error without any learning, so it is the natural non-learned competitor to a learned residual.
Positions are excluded: they integrate velocity exactly in the nominal, and a velocity disturbance
already corrects them.

Uses the same per-step hook protocol as ResidualRTI (set_x0 -> make_step -> refine -> after_solve).
"""
import numpy as np


class DisturbanceObserver:
    def __init__(self, nominal_step, state_vars, lam=0.3, exclude=("north_pos", "east_pos")):
        self.f = nominal_step                     # numpy (x, u) -> x_next of the nominal model
        self.lam = float(lam)
        self.mask = np.array([s not in exclude for s in state_vars], float)
        self.n_x = len(state_vars)
        self.reset()

    def reset(self):
        self.d = np.zeros(self.n_x)
        self.x_prev = self.u_prev = None

    def set_x0(self, x0):
        x0 = np.asarray(x0, float).reshape(-1)
        if self.x_prev is not None:
            innov = x0 - self.f(self.x_prev, self.u_prev)
            self.d = (1.0 - self.lam) * self.d + self.lam * self.mask * innov
        self.x_prev = x0

    def fill(self, tvp_arr):
        for h in range(len(tvp_arr["_tvp", :, "d_hat"])):
            tvp_arr["_tvp", h, "d_hat"] = self.d.reshape(-1, 1)
        return tvp_arr

    def wrap(self, base_tvp_fun):
        def tvp_fun(t_now):
            return self.fill(base_tvp_fun(t_now))
        return tvp_fun

    def refine(self, mpc):
        return None

    def after_solve(self, mpc):
        self.u_prev = np.asarray(mpc.opt_x_num["_u", 0, 0] * mpc._u_scaling, float).reshape(-1)
