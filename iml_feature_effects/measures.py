"""Measures of how trustworthy a feature effect explanation is.

All measures are divided by the standard deviation of the target, so they are comparable across
datasets. For all of them, **higher means a less trustworthy explanation**.

* :func:`continuity` – similar inputs, similar explanations? (local Lipschitz estimate of ICE curves)
* :func:`pdp_spread` – consistency: does the PDP change if it is computed on another background sample?
* :func:`ale_bin_spread` – consistency: does the ALE change with its number of intervals K?
* :func:`refit_spread` – stability (Task 2): does the PDP change if the model is retrained on a bootstrap
  sample of the training data?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.neighbors import NearestNeighbors

from iml_feature_effects.effects import AccumulatedLocalEffects, PartialDependence, feature_grid, ice_matrix


def continuity(
    model: BaseEstimator, X: pd.DataFrame, feature: str, y_scale: float, n_neighbors: int = 5, resolution: int = 20
) -> float:
    """Mean local Lipschitz estimate of the ICE curves (Alvarez-Melis & Jaakkola, 2018).

    For every sample we look at its nearest neighbours in the *other* features (standardized; the ICE curve
    does not depend on the explained feature itself) and take the largest ratio
    ``||ICE(x) - ICE(x')|| / ||x - x'||``. ICE distances are root-mean-square over the grid. The ICE curves
    are centered first: we care about the *shape* of the feature effect, not about the overall prediction
    level (for a linear model all centered ICE curves are the same, so the measure is 0).
    """
    grid = feature_grid(X[feature], resolution)
    # Rows that only differ in the explained feature have the same ICE curve (e.g. all rows of one yacht
    # hull), so we keep one of them. Otherwise the nearest neighbours would be copies at distance 0.
    X = X.loc[~X.drop(columns=feature).duplicated()]
    ice = ice_matrix(model, X, feature, grid) / y_scale
    ice -= ice.mean(axis=1, keepdims=True)
    others = X.drop(columns=feature)
    Z = ((others - others.mean()) / others.std().replace(0, 1)).to_numpy()
    k = min(n_neighbors + 1, len(X))
    if k < 2:
        return 0.0
    dist, idx = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(Z)
    ratios = []
    for i in range(len(X)):
        ratio = [np.sqrt(np.mean((ice[i] - ice[j]) ** 2)) / d for d, j in zip(dist[i, 1:], idx[i, 1:], strict=True)]
        ratios.append(max(ratio))
    return float(np.mean(ratios))


def _spread(curves: list[pd.DataFrame], grid: np.ndarray) -> float:
    """Mean (over the grid) standard deviation between several curves, after interpolating them onto ``grid``."""
    values = np.array([np.interp(grid, c["value"], c["effect"]) for c in curves])
    return float(values.std(axis=0).mean())


def pdp_spread(
    model: BaseEstimator, X: pd.DataFrame, feature: str, y_scale: float, n_background: int = 30, runs: int = 10
) -> float:
    """Spread of PDPs computed on ``runs`` random background subsamples of ``n_background`` rows."""
    curves = [PartialDependence(n_background=n_background, seed=s).explain(model, X, feature) for s in range(runs)]
    return _spread(curves, feature_grid(X[feature])) / y_scale


def ale_bin_spread(
    model: BaseEstimator, X: pd.DataFrame, feature: str, y_scale: float, bins: tuple[int, ...] = (5, 10, 20, 40)
) -> float:
    """Spread of ALE curves computed with different numbers of intervals K."""
    curves = [AccumulatedLocalEffects(bins=b).explain(model, X, feature) for b in bins]
    return _spread(curves, feature_grid(X[feature])) / y_scale


def refit_curves(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    feature: str,
    refits: int = 8,
    seed: int = 0,
) -> list[pd.DataFrame]:
    """PDPs of ``refits`` copies of ``model``, each trained on a bootstrap sample of the training data."""
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(refits):
        idx = rng.choice(len(X_train), size=len(X_train), replace=True)
        fitted = clone(model).fit(X_train.iloc[idx], y_train.iloc[idx])
        curves.append(PartialDependence().explain(fitted, X_eval, feature))
    return curves


def refit_spread(curves: list[pd.DataFrame], X_eval: pd.DataFrame, feature: str, y_scale: float) -> float:
    """Spread between the PDPs of retrained models (see :func:`refit_curves`)."""
    return _spread(curves, feature_grid(X_eval[feature])) / y_scale
