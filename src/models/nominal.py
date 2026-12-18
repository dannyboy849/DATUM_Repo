"""
src/models/nominal.py

Nominal one-step model shared by EVERY consumer (MPC, plant, residual targets, gate rollouts, baselines),
so the physics can never differ between modules.

frame = "ned"      x' = x + A x + B u + b                                 (11 NED states, linear)
frame = "heading"  the horizontal ground velocity is expressed along / across the heading
                       v_fwd =  vN cos(psi) + vE sin(psi),   v_lat = -vN sin(psi) + vE cos(psi)
                   a linear model is identified on  s = [h, hdot, v_fwd, v_lat, v_z, pitch, roll, sin psi, cos psi],
                   velocities are rotated back to NED with the PREDICTED heading, and positions integrate the
                   NED velocity exactly (p' = p + dt * v). Why: x_speed / y_speed are NED components, so the response to
                   the pusher depends on heading -- a constant matrix cannot represent that (see notes).
"""
import casadi as ca
import numpy as np

H_STATES = ["bar_alt", "bar_cr", "v_fwd", "v_lat", "z_speed", "att_act_pitch", "att_act_roll", "yaw_sin", "yaw_cos"]


class NominalModel:
    def __init__(self, frame, state_vars, input_vars, dt, A, B, b):
        self.frame, self.state_vars, self.input_vars, self.dt = frame, list(state_vars), list(input_vars), float(dt)
        self.A, self.B, self.b = np.asarray(A, float), np.asarray(B, float), np.asarray(b, float).reshape(-1)
        ix = {s: i for i, s in enumerate(self.state_vars)}
        self.ix = ix
        if frame == "heading":
            self.passthru = [ix[s] for s in ("bar_alt", "bar_cr", "z_speed", "att_act_pitch", "att_act_roll", "yaw_sin", "yaw_cos")]
            self.iN, self.iE = ix["x_speed"], ix["y_speed"]
            self.iS, self.iC = ix["yaw_sin"], ix["yaw_cos"]
            self.ipN, self.ipE = ix["north_pos"], ix["east_pos"]

    # ------------------------------------------------------------------ identification
    @classmethod
    def fit(cls, df_train, state_vars, input_vars, cfg, frame="heading", dt=None):
        from src.models.mpc_train import identify_nominal_dynamics
        dt = float(df_train["dT"].mean()) if dt is None else dt
        if frame == "ned":
            A, B, b, _, _, _ = identify_nominal_dynamics(df_train, state_vars, input_vars, cfg)
            return cls("ned", state_vars, input_vars, dt, A, B, b)
        d = df_train.copy()
        for suf in ("", "_next"):
            c, s = d["yaw_cos" + suf], d["yaw_sin" + suf]
            n = np.sqrt(c * c + s * s) + 1e-9
            d["v_fwd" + suf] = d["x_speed" + suf] * c / n + d["y_speed" + suf] * s / n
            d["v_lat" + suf] = -d["x_speed" + suf] * s / n + d["y_speed" + suf] * c / n
        A, B, b, _, _, _ = identify_nominal_dynamics(d, H_STATES, input_vars, cfg)
        return cls("heading", state_vars, input_vars, dt, A, B, b)

    # ------------------------------------------------------------------ numpy (vectorised: X (n,11), U (n,n_u))
    def step_numpy(self, X, U):
        X = np.atleast_2d(np.asarray(X, float)); U = np.atleast_2d(np.asarray(U, float))
        if self.frame == "ned":
            return X + X @ self.A.T + U @ self.B.T + self.b
        s, c = X[:, self.iS], X[:, self.iC]
        n = np.sqrt(s * s + c * c) + 1e-9; s, c = s / n, c / n
        vN, vE = X[:, self.iN], X[:, self.iE]
        Hs = np.column_stack([X[:, self.ix["bar_alt"]], X[:, self.ix["bar_cr"]], vN * c + vE * s, -vN * s + vE * c,
                              X[:, self.ix["z_speed"]], X[:, self.ix["att_act_pitch"]], X[:, self.ix["att_act_roll"]],
                              X[:, self.iS], X[:, self.iC]])
        Hn = Hs + Hs @ self.A.T + U @ self.B.T + self.b
        s2, c2 = Hn[:, 7], Hn[:, 8]
        n2 = np.sqrt(s2 * s2 + c2 * c2) + 1e-9; s2n, c2n = s2 / n2, c2 / n2
        vN2 = Hn[:, 2] * c2n - Hn[:, 3] * s2n
        vE2 = Hn[:, 2] * s2n + Hn[:, 3] * c2n
        out = np.empty_like(X)
        for k, name in enumerate(["bar_alt", "bar_cr"]): out[:, self.ix[name]] = Hn[:, k]
        out[:, self.iN], out[:, self.iE] = vN2, vE2
        for k, name in [(4, "z_speed"), (5, "att_act_pitch"), (6, "att_act_roll"), (7, "yaw_sin"), (8, "yaw_cos")]:
            out[:, self.ix[name]] = Hn[:, k]
        out[:, self.ipN] = X[:, self.ipN] + self.dt * vN
        out[:, self.ipE] = X[:, self.ipE] + self.dt * vE
        return out

    def delta_numpy(self, X, U):
        X = np.atleast_2d(np.asarray(X, float)); return self.step_numpy(X, U) - X

    # ------------------------------------------------------------------ CasADi (single column vectors)
    def rhs_casadi(self, x, u):
        if self.frame == "ned":
            return x + ca.DM(self.A) @ x + ca.DM(self.B) @ u + ca.DM(self.b.reshape(-1, 1))
        s, c = x[self.iS], x[self.iC]
        n = ca.sqrt(s * s + c * c + 1e-12); s, c = s / n, c / n
        vN, vE = x[self.iN], x[self.iE]
        Hs = ca.vertcat(x[self.ix["bar_alt"]], x[self.ix["bar_cr"]], vN * c + vE * s, -vN * s + vE * c,
                        x[self.ix["z_speed"]], x[self.ix["att_act_pitch"]], x[self.ix["att_act_roll"]], x[self.iS], x[self.iC])
        Hn = Hs + ca.DM(self.A) @ Hs + ca.DM(self.B) @ u + ca.DM(self.b.reshape(-1, 1))
        s2, c2 = Hn[7], Hn[8]
        n2 = ca.sqrt(s2 * s2 + c2 * c2 + 1e-12); s2n, c2n = s2 / n2, c2 / n2
        vN2 = Hn[2] * c2n - Hn[3] * s2n
        vE2 = Hn[2] * s2n + Hn[3] * c2n
        out = [None] * len(self.state_vars)
        out[self.ix["bar_alt"]], out[self.ix["bar_cr"]] = Hn[0], Hn[1]
        out[self.iN], out[self.iE] = vN2, vE2
        for k, name in [(4, "z_speed"), (5, "att_act_pitch"), (6, "att_act_roll"), (7, "yaw_sin"), (8, "yaw_cos")]:
            out[self.ix[name]] = Hn[k]
        out[self.ipN] = x[self.ipN] + self.dt * vN
        out[self.ipE] = x[self.ipE] + self.dt * vE
        return ca.vertcat(*out)

    # ------------------------------------------------------------------ linearisation (PID allocation, eigenvalue logs)
    def linearize(self, x_ref, u_ref, eps=1e-4):
        x_ref, u_ref = np.asarray(x_ref, float).ravel(), np.asarray(u_ref, float).ravel()
        f0 = self.step_numpy(x_ref[None], u_ref[None])[0]
        nx, nu = len(x_ref), len(u_ref)
        A = np.zeros((nx, nx)); B = np.zeros((nx, nu))
        for i in range(nx):
            dx = np.zeros(nx); dx[i] = eps * max(1.0, abs(x_ref[i]))
            A[:, i] = (self.step_numpy((x_ref + dx)[None], u_ref[None])[0] - f0) / dx[i]
        for j in range(nu):
            du = np.zeros(nu); du[j] = eps * max(1.0, abs(u_ref[j]))
            B[:, j] = (self.step_numpy(x_ref[None], (u_ref + du)[None])[0] - f0) / du[j]
        A = A - np.eye(nx)                                  # convention used everywhere: x' = x + A x + B u + b
        b = f0 - x_ref - A @ x_ref - B @ u_ref
        return A, B, b

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        return {"frame": self.frame, "state_vars": self.state_vars, "input_vars": self.input_vars, "dt": self.dt,
                    "A": self.A, "B": self.B, "b": self.b}

    @classmethod
    def from_dict(cls, d):
        return cls(d["frame"], d["state_vars"], d["input_vars"], d["dt"], d["A"], d["B"], d["b"])