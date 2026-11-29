"""Feature effect explanations: PDP, ICE and ALE.

Every :class:`FeatureEffect` turns a fitted model into a curve: for each value on a grid of one feature,
the (average) effect of that feature on the prediction. Curves are centered (mean 0), so curves of
different models can be compared by their shape.

:class:`EffectProperty` scores a single curve. :class:`Roughness` is kept from the template; the measures
that need more than one curve (continuity, consistency, stability) are in :mod:`iml_feature_effects.measures`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


def feature_grid(x: pd.Series, resolution: int = 30) -> np.ndarray:
    """Grid of feature values: all unique values if few, otherwise empirical quantiles."""
    unique = np.unique(x)
    if len(unique) <= resolution:
        return unique
    return np.unique(np.quantile(x, np.linspace(0, 1, resolution)))


def ice_matrix(model: BaseEstimator, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """ICE curves, shape ``(n_samples, len(grid))``: predictions with ``feature`` set to each grid value."""
    X_rep = pd.concat([X] * len(grid), ignore_index=True)
    X_rep[feature] = np.repeat(grid, len(X))
    return model.predict(X_rep).reshape(len(grid), len(X)).T


class FeatureEffect(ABC):
    """Base class for a method that explains the effect of a single feature on a model's prediction."""

    #: Name under which the effect is reported.
    name: str

    @abstractmethod
    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        """Compute the centered effect curve of ``feature``.

        :return: Columns ``value`` (grid of feature values) and ``effect``.
        """


class PartialDependence(FeatureEffect):
    """Partial dependence (Friedman, 2001): the mean of all ICE curves.

    :param resolution: Maximum number of grid points.
    :param n_background: If set, average over a random subsample of this many rows only (like many PDP
        implementations do to save time). Different seeds then give different curves.
    :param seed: Seed for the background subsample.
    """

    name = "pdp"

    def __init__(self, resolution: int = 30, n_background: int | None = None, seed: int = 0):
        self.resolution = resolution
        self.n_background = n_background
        self.seed = seed

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)
        background = X
        if self.n_background is not None and self.n_background < len(X):
            background = X.sample(self.n_background, random_state=self.seed)
        effect = ice_matrix(model, background, feature, grid).mean(axis=0)
        return pd.DataFrame({"value": grid, "effect": effect - effect.mean()})


class AccumulatedLocalEffects(FeatureEffect):
    """First-order ALE (Apley & Zhu, 2020).

    The feature range is cut into ``bins`` quantile intervals. In each interval only the samples that really
    lie there are moved from the lower to the upper border, and the mean change of the prediction is
    accumulated. Unlike the PDP, the model is never asked about feature combinations that do not occur.

    :param bins: Number of intervals K.
    """

    name = "ale"

    def __init__(self, bins: int = 20):
        self.bins = bins

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        x = X[feature].to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)))
        if len(edges) < 2:
            return pd.DataFrame({"value": edges, "effect": np.zeros(len(edges))})
        # Interval k is (edges[k], edges[k + 1]]; the smallest value belongs to the first interval.
        interval = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
        steps = np.zeros(len(edges) - 1)
        for k in range(len(edges) - 1):
            inside = X[interval == k]
            if len(inside) == 0:
                continue
            low, high = inside.copy(), inside.copy()
            low[feature], high[feature] = edges[k], edges[k + 1]
            steps[k] = (model.predict(high) - model.predict(low)).mean()
        effect = np.concatenate([[0.0], np.cumsum(steps)])
        # Center so that the mean effect over the data is 0.
        effect -= np.interp(x, edges, effect).mean()
        return pd.DataFrame({"value": edges, "effect": effect})


class EffectProperty(ABC):
    """Base class for a scalar property of a feature effect curve."""

    #: Column name under which the score is reported.
    name: str

    @abstractmethod
    def score(self, curve: pd.DataFrame) -> float:
        """Score a feature effect curve (output of :meth:`FeatureEffect.explain`)."""


class Roughness(EffectProperty):
    """Mean absolute change in slope between neighbouring grid segments (scale-free, 0 for a straight line)."""

    name = "roughness"

    def score(self, curve: pd.DataFrame) -> float:
        value, effect = curve["value"].to_numpy(float), curve["effect"].to_numpy(float)
        if len(effect) < 3 or np.ptp(effect) == 0:
            return 0.0
        slopes = np.diff(effect / np.ptp(effect)) / np.diff(value / np.ptp(value))
        return float(np.abs(np.diff(slopes)).mean())
