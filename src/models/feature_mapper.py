"""
src/models/feature_mapper.py

maps (x, u, aux) -> the ordered feature vector used by the residual MLPs.
strict: a feature that cannot be resolved raises instead of silently becoming 0
"""

from casadi import vertcat

# --------------------------------------------------
# ── feature mapper ──────────────────——────────────
# --------------------------------------------------

class FeatureMapper:

    def __init__(self, feature_spec):
        self.spec         = dict(feature_spec)
        self.feature_list = list(self.spec["feature_list"])
        self.state_vars   = list(self.spec["state_vars"])
        self.input_vars   = list(self.spec["input_vars"])
        self.aux_vars     = list(self.spec.get("aux_vars", []))

    def build(self, x, u, aux):
        feat = {}
        for i, k in enumerate(self.state_vars):
            feat[k] = x[i]
        for i, k in enumerate(self.input_vars):
            feat[k] = u[i]
        for k, v in aux.items():
            feat[k] = v

        missing = [f for f in self.feature_list if f not in feat]
        if missing:
            raise KeyError(
                f"FeatureMapper cannot resolve features {missing}. "
                "Provide them in `aux` or drop them from the feature list.")

        return vertcat(*[feat[f] for f in self.feature_list])