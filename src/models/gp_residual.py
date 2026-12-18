"""
src/models/gp_residual.py

gp residual baseline (gp-mpc, hewing et al. 2020 style, posterior mean only).
one ard-rbf gp per selected state on a strided subset of the training rows; same features,
targets and selected states as datum, so the comparison isolates the regressor.
"""
import casadi as ca
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel


class GPResidual:
    def __init__(self, n_points=600, seed=0):
        self.n_points, self.seed = int(n_points), int(seed)
        self.gps = []

    def fit(self, X, Y):
        Y = np.asarray(Y, float).reshape(len(X), -1)
        idx = np.linspace(0, len(X) - 1, min(self.n_points, len(X))).astype(int)   # evenly spread in time
        Xs = np.asarray(X, float)[idx]
        d = Xs.shape[1]
        self.gps = []
        for j in range(Y.shape[1]):
            k = ConstantKernel(1.0) * RBF(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3)) \
                + WhiteKernel(0.5, noise_level_bounds=(1e-4, 10.0))
            gp = GaussianProcessRegressor(kernel=k, normalize_y=True, random_state=self.seed)
            self.gps.append(gp.fit(Xs, Y[idx, j]))
        self.n_outputs_ = Y.shape[1]
        return self

    def predict(self, X):
        return np.column_stack([gp.predict(np.asarray(X, float)) for gp in self.gps])

    def to_casadi(self, name="gp_residual"):
        d = self.gps[0].X_train_.shape[1]
        z = ca.SX.sym("z", d)
        outs = []
        for gp in self.gps:
            kern = gp.kernel_.k1                                  # constant * rbf (white noise drops out of the mean)
            c, ls = float(kern.k1.constant_value), np.asarray(kern.k2.length_scale, float).ravel()
            Xt = gp.X_train_ / ls
            alpha = np.asarray(gp.alpha_, float).ravel()
            zs = z / ca.DM(ls)
            sq = ca.sum1((ca.repmat(zs, 1, Xt.shape[0]) - ca.DM(Xt.T)) ** 2)   # 1 x n
            mean = c * ca.exp(-0.5 * sq) @ ca.DM(alpha)
            outs.append(mean * float(np.ravel(gp._y_train_std)[0]) + float(np.ravel(gp._y_train_mean)[0]))
        return ca.Function(name, [z], [ca.vertcat(*outs)])
