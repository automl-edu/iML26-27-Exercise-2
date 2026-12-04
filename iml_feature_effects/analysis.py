"""Properties of feature effects that need the model, and the error decomposition against a ground truth.

Continuity, consistency and the error decomposition follow the definitions of the lecture (Week 4):

- **Continuity** ("similar inputs, similar explanations?"): :func:`local_lipschitz` estimates how fast the
  ICE curve of an instance changes when the instance moves (Alvarez-Melis and Jaakkola, 2018).
- **Consistency** ("identical inputs, identical explanations?"): the explanation method should not add its
  own noise. :func:`pdp_background_spread` measures the noise of a PDP computed from a random subset of
  background points, :func:`ale_bin_sensitivity` the dependence of ALE on the number of intervals.
- **Model variance**: :func:`refit_spread` measures how much a PDP changes when the *same* learner is
  refit on a different subsample of the training data.
- **Ground truth**: :func:`decompose_error` splits the squared error of a PDP estimate against the true
  effect into bias^2, model variance and Monte Carlo variance (Molnar et al., 2023).

All spreads are divided by the range of the mean effect curve, so they are comparable across models,
features and datasets (0.05 means the curves typically differ by 5% of the size of the effect).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from iml_feature_effects.effects import (
    AccumulatedLocalEffects,
    PartialDependence,
    feature_grid,
    ice_matrix,
    interpolate_curve,
)


def _relative_spread(curves: np.ndarray) -> float:
    """Mean over the grid of the standard deviation across rows, divided by the range of the mean curve."""
    scale = np.ptp(curves.mean(axis=0))
    if scale == 0:
        return 0.0
    return float(curves.std(axis=0).mean() / scale)


def local_lipschitz(
    model: BaseEstimator, X: pd.DataFrame, feature: str, n_neighbors: int = 10, resolution: int = 20
) -> float:
    """Median local Lipschitz estimate of the ICE curves of ``feature``.

    For each row ``x`` the explanation ``e(x)`` is its ICE curve on a grid (a vector). The estimate is
    ``max over x' near x of ||e(x) - e(x')|| / ||x - x'||``, where "near" means the ``n_neighbors`` closest
    rows in the standardized feature space (the ball of radius omega around ``x`` is approximated by those
    neighbours). ICE vectors are divided by the standard deviation of the model predictions and by
    ``sqrt(grid size)``, so the score is unitless. A smooth model has a bounded estimate, a model with jumps
    (e.g. a deep tree ensemble) has large values where an instance crosses a split.

    Because of the division by the model's own prediction spread, the score is relative to each model.
    A nearly constant (underfit) model has a tiny spread, which can inflate its score, so compare the
    score only between models with similar prediction spread (e.g. fit vs. overfit), not with underfit
    models.

    :param model: A fitted model.
    :param X: Rows to explain (e.g. the test set).
    :param feature: Feature whose ICE curves are compared.
    :param n_neighbors: Number of neighbours that approximate the ball around each row.
    :param resolution: Maximum number of grid points of the ICE curves.
    :return: Median over the rows of the local Lipschitz estimate. Higher means less continuous.
    :rtype: float
    """
    grid = feature_grid(X[feature], resolution)
    ice = ice_matrix(model, X, feature, grid)
    spread = np.std(model.predict(X))
    if spread == 0:
        return 0.0
    ice = ice / (spread * np.sqrt(len(grid)))
    z = X.to_numpy(float)
    std = z.std(axis=0)
    z = (z - z.mean(axis=0)) / np.where(std == 0, 1.0, std)
    estimates = []
    for i in range(len(X)):
        dist = np.linalg.norm(z - z[i], axis=1)
        dist[i] = np.inf
        neighbors = np.argsort(dist)[:n_neighbors]
        neighbors = neighbors[dist[neighbors] > 0]
        if len(neighbors) == 0:
            continue
        change = np.linalg.norm(ice[neighbors] - ice[i], axis=1)
        estimates.append(np.max(change / dist[neighbors]))
    return float(np.median(estimates))


def pdp_background_spread(
    model: BaseEstimator,
    X: pd.DataFrame,
    feature: str,
    n_background: int,
    n_repeats: int = 20,
    resolution: int = 20,
) -> float:
    """Consistency of the PDP: spread of the curve over random draws of ``n_background`` background rows.

    :param model: A fitted model.
    :param X: Rows to draw the background points from.
    :param feature: Feature to explain.
    :param n_background: Number of background rows per PDP.
    :param n_repeats: Number of independent draws.
    :param resolution: Maximum number of grid points.
    :return: Relative spread across draws. Higher means a less consistent explanation.
    :rtype: float
    """
    grid = feature_grid(X[feature], resolution)
    curves = np.stack(
        [
            PartialDependence(n_background=n_background, seed=r, grid=grid).explain(model, X, feature)["effect"]
            for r in range(n_repeats)
        ]
    )
    return _relative_spread(curves)


def ale_bin_sensitivity(
    model: BaseEstimator,
    X: pd.DataFrame,
    feature: str,
    bin_counts: tuple[int, ...] = (4, 8, 16, 32),
    resolution: int = 20,
) -> float:
    """Consistency of ALE: spread of the curve over different numbers of intervals ``K``.

    :param model: A fitted model.
    :param X: Rows on which ALE is computed.
    :param feature: Feature to explain.
    :param bin_counts: Numbers of intervals to compare.
    :param resolution: Maximum number of grid points on which the curves are compared.
    :return: Relative spread across ``K``. Higher means ALE depends more on its binning.
    :rtype: float
    """
    grid = feature_grid(X[feature], resolution)
    curves = np.stack(
        [interpolate_curve(AccumulatedLocalEffects(k).explain(model, X, feature), grid) for k in bin_counts]
    )
    return _relative_spread(curves)


def refit_spread(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    features: list[str],
    n_refits: int = 10,
    fraction: float = 0.8,
    seed: int = 0,
    resolution: int = 20,
) -> dict[str, float]:
    """Model variance: refit the learner on random subsamples of the training data and compare the PDPs.

    :param estimator: Unfitted learner (cloned for every refit).
    :param X_train: Training features.
    :param y_train: Training target.
    :param X_eval: Rows on which the PDPs are computed (all rows are used as background).
    :param features: Features to explain.
    :param n_refits: Number of refits.
    :param fraction: Fraction of the training rows used in each refit (drawn without replacement).
    :param seed: Seed for the subsamples.
    :param resolution: Maximum number of grid points.
    :return: Relative spread of the PDP across refits, for each feature. Higher means the explanation
        changes more with the training sample.
    :rtype: dict[str, float]
    """
    rng = np.random.default_rng(seed)
    grids = {f: feature_grid(X_eval[f], resolution) for f in features}
    curves: dict[str, list[np.ndarray]] = {f: [] for f in features}
    for _ in range(n_refits):
        rows = rng.choice(len(X_train), size=int(fraction * len(X_train)), replace=False)
        fitted = clone(estimator).fit(X_train.iloc[rows], y_train.iloc[rows])
        for f in features:
            curves[f].append(PartialDependence(grid=grids[f]).explain(fitted, X_eval, f)["effect"].to_numpy())
    return {f: _relative_spread(np.stack(c)) for f, c in curves.items()}


def decompose_error(estimates: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Decompose the squared error of effect estimates against the ground truth.

    ``estimates[r, b, g]`` is the effect at grid point ``g`` estimated from training set ``r`` with
    background sample ``b``. With ``P_hat`` the estimate and ``P_star`` the truth, the mean squared error at
    each grid point splits exactly into

    - ``bias2``: (mean of the estimates - truth)^2, the part the learner cannot represent or extrapolates wrongly,
    - ``model_var``: variance over training sets of the estimate averaged over background samples,
    - ``mc_var``: average over training sets of the variance over background samples (Monte Carlo noise).

    :param estimates: Array of shape ``(n_training_sets, n_background_samples, n_grid)``.
    :param truth: True effect on the same grid, shape ``(n_grid,)``.
    :return: Dict with arrays ``bias2``, ``model_var``, ``mc_var`` and ``mse``, each of shape ``(n_grid,)``.
    :rtype: dict[str, np.ndarray]
    """
    mean_per_draw = estimates.mean(axis=1)
    return {
        "bias2": (estimates.mean(axis=(0, 1)) - truth) ** 2,
        "model_var": mean_per_draw.var(axis=0),
        "mc_var": estimates.var(axis=1).mean(axis=0),
        "mse": ((estimates - truth) ** 2).mean(axis=(0, 1)),
    }
