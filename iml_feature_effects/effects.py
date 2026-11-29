"""Feature effect explanations and properties of them.

A :class:`FeatureEffect` turns a fitted model into a curve: for each value on a grid of one
feature, the (average) effect of that feature on the prediction. :class:`PartialDependence` is the
example. You may add others (ICE, ALE, SHAP dependence, ...).

An :class:`EffectProperty` scores such a curve, e.g. to compare explanations across models of
different fit. :class:`EffectRange` measures how strong a feature appears and :class:`Roughness` how
much its curve bends.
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
    """

    name = "pdp"

    def __init__(self, resolution: int = 30, centered: bool = True):
        self.resolution = resolution
        self.centered = centered

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)
        effect = np.empty(len(grid))
        X_mod = X.copy()
        for i, value in enumerate(grid):
            X_mod[feature] = value
            effect[i] = model.predict_proba(X_mod)[:, 1].mean()
        if self.centered:
            effect -= effect.mean()
        return pd.DataFrame({"value": grid, "effect": effect})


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


class EffectRange(EffectProperty):
    """Highest minus lowest value of the curve: how strong the feature appears.

    0 means a flat curve, i.e. the model says the feature has no effect on average. It ignores the shape
    of the curve, so two curves with opposite directions can have the same range.
    """

    name = "effect_range"

    def score(self, curve: pd.DataFrame) -> float:
        return float(np.ptp(curve["effect"]))


class Roughness(EffectProperty):
    """Mean absolute change in slope between neighbouring grid segments.

    Slopes are measured in units of (effect range) / (feature range), so the score is scale-free. It is
    0 for a straight or exactly flat curve; larger values mean a more bent or jagged curve. Because it is
    divided by the effect range, tiny wiggles of a nearly flat curve count as much as large ones.
    """

    name = "roughness"

    def score(self, curve: pd.DataFrame) -> float:
        value, effect = curve["value"].to_numpy(float), curve["effect"].to_numpy(float)
        if len(effect) < 3 or np.ptp(effect) == 0:
            return 0.0
        slopes = np.diff(effect / np.ptp(effect)) / np.diff(value / np.ptp(value))
        return float(np.abs(np.diff(slopes)).mean())
