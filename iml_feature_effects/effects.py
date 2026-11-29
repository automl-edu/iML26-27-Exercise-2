"""Feature effect explanations and properties of them.

A :class:`FeatureEffect` turns a fitted model into a curve: for each value on a grid of one feature, the
(average) effect of that feature on the prediction.

- :class:`PartialDependence` (PDP, Friedman, 2001): set the feature to a value for *every* row and
  average the predictions.
- :class:`IndividualConditionalExpectation` (ICE, Goldstein et al., 2015): the same, but one curve per
  row instead of the average, so it shows how much the rows disagree.
- :class:`AccumulatedLocalEffects` (ALE, Apley & Zhu, 2020): only compares predictions of rows that
  really have values near the grid point, so it does not ask the model about impossible feature
  combinations when features are correlated.

An :class:`EffectProperty` scores one curve. We use :class:`Amplitude` (how big the effect looks) and
:class:`Roughness` (how jagged it is). Two further properties need more than one curve:
:func:`instability` (how much the curve moves when the model is refit on other data) and
:func:`truth_error` (how far it is from the true effect, only on synthetic data).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


def feature_grid(x: pd.Series | np.ndarray, resolution: int = 20) -> np.ndarray:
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

    def __init__(self, resolution: int = 20):
        self.resolution = resolution

    @abstractmethod
    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        """Compute the effect curve of ``feature``.

        :param model: A fitted model.
        :param X: Data on which the effect is computed (e.g. a sample of the test set).
        :param feature: Name of the column in ``X`` to explain.
        :return: Columns ``value`` (grid of feature values) and ``effect`` (centered, mean 0).
        :rtype: pd.DataFrame
        """


def _ice_matrix(model: BaseEstimator, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """Predictions with ``feature`` set to each grid value: shape (rows, grid points)."""
    preds = np.empty((len(X), len(grid)))
    X_mod = X.copy()
    for j, value in enumerate(grid):
        X_mod[feature] = value
        preds[:, j] = model.predict(X_mod)
    return preds


class PartialDependence(FeatureEffect):
    """Partial dependence: the mean prediction when ``feature`` is set to each grid value, centered."""

    name = "pdp"

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)
        effect = _ice_matrix(model, X, feature, grid).mean(axis=0)
        return pd.DataFrame({"value": grid, "effect": effect - effect.mean()})


class IndividualConditionalExpectation(FeatureEffect):
    """Centered ICE curves: one curve per row of ``X``, each shifted to mean 0.

    Centering removes the differences in level between rows, so only the *shapes* are compared (the
    c-ICE plot of Goldstein et al., 2015, centered at the mean instead of the left end). The average of
    the centered ICE curves is the centered partial dependence.
    """

    name = "ice"

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)
        preds = _ice_matrix(model, X, feature, grid)
        preds -= preds.mean(axis=1, keepdims=True)
        rows = np.repeat(np.arange(len(X)), len(grid))
        return pd.DataFrame({"row": rows, "value": np.tile(grid, len(X)), "effect": preds.ravel()})


class AccumulatedLocalEffects(FeatureEffect):
    """First-order accumulated local effects (Apley & Zhu, 2020) for a numeric feature.

    The feature range is cut into bins at quantiles. In each bin, only the rows that fall into it are
    moved to the lower and upper bin edge, and the average change in prediction is the local effect.
    Local effects are summed up from left to right and centered so that their data-weighted mean is 0.
    """

    name = "ale"

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        x = X[feature].to_numpy(float)
        edges = feature_grid(x, self.resolution)
        if len(edges) < 2:
            return pd.DataFrame({"value": edges, "effect": np.zeros(len(edges))})
        # Bin j covers (edges[j-1], edges[j]]; rows at the minimum belong to the first bin.
        bins = np.clip(np.searchsorted(edges, x, side="left"), 1, len(edges) - 1)
        lower, upper = X.copy(), X.copy()
        lower[feature], upper[feature] = edges[bins - 1], edges[bins]
        diff = model.predict(upper) - model.predict(lower)
        n_bins = len(edges) - 1
        counts = np.bincount(bins, minlength=n_bins + 1)[1:]
        sums = np.bincount(bins, weights=diff, minlength=n_bins + 1)[1:]
        local = np.divide(sums, counts, out=np.zeros(n_bins), where=counts > 0)
        ale = np.concatenate([[0.0], np.cumsum(local)])
        mids = (ale[:-1] + ale[1:]) / 2
        ale -= (mids * counts).sum() / counts.sum()
        return pd.DataFrame({"value": edges, "effect": ale})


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


class Amplitude(EffectProperty):
    """Range of the curve (max minus min effect), in units of the target.

    This is what a reader takes away as "how much does this feature matter". 0 means the feature looks
    irrelevant. Divide by the target's standard deviation to compare datasets.
    """

    name = "amplitude"

    def score(self, curve: pd.DataFrame) -> float:
        return float(np.ptp(curve["effect"].to_numpy(float)))


class Roughness(EffectProperty):
    """Mean absolute change in slope between neighbouring grid segments (a *continuity* property).

    Slopes are measured in units of (effect range) / (feature range), so the score is scale-free. It is
    0 for a straight line; larger values mean a more jagged curve. Real effects such as temperature on
    bike rentals are expected to be smooth, so a jagged curve suggests the model learned noise.
    """

    name = "roughness"

    def score(self, curve: pd.DataFrame) -> float:
        value, effect = curve["value"].to_numpy(float), curve["effect"].to_numpy(float)
        if len(effect) < 3 or np.ptp(effect) == 0:
            return 0.0
        slopes = np.diff(effect / np.ptp(effect)) / np.diff(value / np.ptp(value))
        return float(np.abs(np.diff(slopes)).mean())


def instability(curves: list[pd.DataFrame]) -> float:
    """How much an effect curve changes when the model is refit on other samples of the data (*consistency*).

    All curves must share the same grid. Returns the pointwise standard deviation across curves,
    averaged over the grid, in units of the target. 0 means every refit tells the same story.
    """
    effects = np.vstack([c["effect"].to_numpy(float) for c in curves])
    return float(effects.std(axis=0).mean())


def truth_error(curve: pd.DataFrame, truth: Callable[[np.ndarray], np.ndarray]) -> float:
    """Root mean squared distance between a curve and the true effect, both centered on the same grid.

    Only defined when the true effect is known (synthetic data). In units of the target.
    """
    value, effect = curve["value"].to_numpy(float), curve["effect"].to_numpy(float)
    true = np.asarray(truth(value), float)
    return float(np.sqrt(np.mean(((effect - effect.mean()) - (true - true.mean())) ** 2)))
