"""Feature effect explanations and properties of them.

A :class:`FeatureEffect` turns a fitted model into a curve: for each value on a grid of one feature,
the (average) effect of that feature on the prediction. :class:`PartialDependence` and
:class:`AccumulatedLocalEffects` are implemented, :func:`ice_matrix` gives the underlying ICE curves.

An :class:`EffectProperty` scores such a curve. :class:`Roughness` is the property of a single curve;
properties that need the model itself (continuity, consistency) are in :mod:`iml_feature_effects.analysis`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


def feature_grid(x: pd.Series, resolution: int = 30) -> np.ndarray:
    """Grid of feature values: all unique values if few, otherwise empirical quantiles.

    :param x: Observed values of the feature.
    :param resolution: Maximum number of grid points.
    :return: Sorted grid values.
    :rtype: np.ndarray
    """
    unique = np.unique(x)
    if len(unique) <= resolution:
        return unique
    return np.unique(np.quantile(x, np.linspace(0, 1, resolution)))


def ice_matrix(model: BaseEstimator, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """ICE curves: the prediction of every row of ``X`` when ``feature`` is set to each grid value.

    :param model: A fitted model.
    :param X: Rows to explain.
    :param feature: Column to vary.
    :param grid: Values the feature is set to.
    :return: Array of shape ``(len(X), len(grid))``.
    :rtype: np.ndarray
    """
    n, g = len(X), len(grid)
    stacked = pd.concat([X] * g, ignore_index=True)
    stacked[feature] = np.repeat(grid, n)
    return np.asarray(model.predict(stacked)).reshape(g, n).T


class FeatureEffect(ABC):
    """Base class for a method that explains the effect of a single feature on a model's prediction."""

    #: Name under which the effect is reported.
    name: str

    @abstractmethod
    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        """Compute the effect curve of ``feature``.

        :param model: A fitted model.
        :param X: Data on which the effect is computed (e.g. the training or test set).
        :param feature: Name of the column in ``X`` to explain.
        :return: Columns ``value`` (grid of feature values) and ``effect``.
        :rtype: pd.DataFrame
        """


class PartialDependence(FeatureEffect):
    """Partial dependence (Friedman, 2001): the mean prediction when ``feature`` is set to each grid value.

    :param resolution: Maximum number of grid points.
    :param centered: If true, subtract the mean of the curve so curves of different models are comparable.
    :param n_background: Number of rows of ``X`` used as background points to average over. ``None`` uses
        all rows. A random subset makes the curve depend on ``seed`` (Monte Carlo noise).
    :param seed: Seed for drawing the background subset.
    :param grid: Optional fixed grid. If ``None`` it is derived from the data with :func:`feature_grid`.
    """

    name = "pdp"

    def __init__(
        self,
        resolution: int = 30,
        centered: bool = True,
        n_background: int | None = None,
        seed: int | None = None,
        grid: np.ndarray | None = None,
    ):
        self.resolution = resolution
        self.centered = centered
        self.n_background = n_background
        self.seed = seed
        self.grid = grid

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution) if self.grid is None else self.grid
        background = X
        if self.n_background is not None and self.n_background < len(X):
            rng = np.random.default_rng(self.seed)
            background = X.iloc[rng.choice(len(X), size=self.n_background, replace=False)]
        effect = ice_matrix(model, background, feature, grid).mean(axis=0)
        if self.centered:
            effect = effect - effect.mean()
        return pd.DataFrame({"value": grid, "effect": effect})


class AccumulatedLocalEffects(FeatureEffect):
    """First-order accumulated local effects (Apley and Zhu, 2020).

    The feature range is cut into ``n_bins`` intervals with (roughly) equally many observations. In each
    interval the prediction difference between the upper and the lower interval edge is averaged over the
    observations in that interval (the local effect). These differences are accumulated over the intervals
    and the curve is centered with the data distribution. Only predictions for real observations that
    move inside their own interval are used, so ALE avoids combinations of values that do not occur.

    :param n_bins: Number of intervals ``K``.
    """

    name = "ale"

    def __init__(self, n_bins: int = 20):
        self.n_bins = n_bins

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        x = X[feature].to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)))
        n_bins = len(edges) - 1
        if n_bins < 1:
            return pd.DataFrame({"value": edges, "effect": np.zeros(len(edges))})
        # Interval k holds edges[k] < x <= edges[k + 1]; the smallest value belongs to the first interval.
        bin_index = np.searchsorted(edges[1:-1], x, side="left")
        lower, upper = X.copy(), X.copy()
        lower[feature] = edges[bin_index]
        upper[feature] = edges[bin_index + 1]
        diff = np.asarray(model.predict(upper)) - np.asarray(model.predict(lower))
        counts = np.bincount(bin_index, minlength=n_bins)
        local = np.bincount(bin_index, weights=diff, minlength=n_bins) / np.maximum(counts, 1)
        ale = np.concatenate([[0.0], np.cumsum(local)])
        # Center: subtract the mean ALE over the data (ALE at the upper edge of each observation's interval,
        # linearly interpolated inside the interval).
        ale_at_x = np.interp(x, edges, ale)
        return pd.DataFrame({"value": edges, "effect": ale - ale_at_x.mean()})


def interpolate_curve(curve: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Evaluate an effect curve on another grid by linear interpolation (constant outside its range).

    :param curve: Output of :meth:`FeatureEffect.explain`.
    :param grid: Target grid.
    :return: Effect values on ``grid``.
    :rtype: np.ndarray
    """
    return np.interp(grid, curve["value"].to_numpy(float), curve["effect"].to_numpy(float))


class EffectProperty(ABC):
    """Base class for a scalar property of a feature effect curve."""

    #: Column name under which the score is reported.
    name: str

    @abstractmethod
    def score(self, curve: pd.DataFrame) -> float:
        """Score a feature effect curve.

        :param curve: Output of :meth:`FeatureEffect.explain`.
        :return: The score. Document what higher and lower values mean.
        :rtype: float
        """


class Roughness(EffectProperty):
    """Mean absolute change in slope between neighbouring grid segments.

    Slopes are measured in units of (effect range) / (feature range), so the score is scale-free. It is
    0 for a straight line; larger values mean a more jagged curve. It is a property of the *explanation
    curve* and describes how hard the curve is to read. Unlike the Lipschitz estimate in
    :mod:`iml_feature_effects.analysis` it does not look at individual predictions.
    """

    name = "roughness"

    def score(self, curve: pd.DataFrame) -> float:
        value, effect = curve["value"].to_numpy(float), curve["effect"].to_numpy(float)
        if len(effect) < 3 or np.ptp(effect) == 0:
            return 0.0
        slopes = np.diff(effect / np.ptp(effect)) / np.diff(value / np.ptp(value))
        return float(np.abs(np.diff(slopes)).mean())
