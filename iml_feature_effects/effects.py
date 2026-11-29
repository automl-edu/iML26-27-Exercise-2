
import numpy as np


# ------------------------------------------------------------------ effects
class FeatureEffect:
    
    name = "effect"

    def compute(self, model, X, feature, grid):
        raise NotImplementedError


class PartialDependence(FeatureEffect):
    
    name = "pdp"

    def compute(self, model, X, feature, grid):
        X_tmp = X.copy()
        curve = []
        for v in grid:
            X_tmp[feature] = v
            curve.append(np.mean(model.predict(X_tmp)))
        return np.array(curve)


def make_grid(X, feature, n_grid=30):

    lo, hi = np.quantile(X[feature], [0.02, 0.98])
    return np.linspace(lo, hi, n_grid)


# ------------------------------------------------------------------ properties
class EffectProperty:
    
    name = "property"

    def compute(self, curve, y_scale):
        raise NotImplementedError


class Roughness(EffectProperty):
    
    name = "roughness"

    def compute(self, curve, y_scale):
        return float(np.mean(np.abs(np.diff(curve, n=2))) / y_scale)


class Amplitude(EffectProperty):
    
    name = "amplitude"

    def compute(self, curve, y_scale):
        return float((np.max(curve) - np.min(curve)) / y_scale)


def instability(curves, y_scale):
    
    return float(np.mean(np.std(np.asarray(curves), axis=0)) / y_scale)



