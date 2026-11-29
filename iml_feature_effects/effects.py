"""Feature effect explanations and properties of them.

A :class:`FeatureEffect` turns a fitted model into a curve: for each value on a grid of one
feature, the (average) effect of that feature on the prediction. :class:`PartialDependence` is the
example. You may add others (ICE, ALE, SHAP dependence, ...).

An :class:`EffectProperty` scores such a curve, e.g. to compare explanations across models of
different fit. :class:`Roughness` is a minimal example related to *continuity*. Replace or extend it
with the properties you want to study (consistency, continuity, stability across refits, ...).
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
            effect[i] = model.predict(X_mod).mean()
        if self.centered:
            effect -= effect.mean()
        return pd.DataFrame({"curve_id": "pdp", "value": grid, "effect": effect})


class IndividualEffects(FeatureEffect):
    """Individual Conditional Expectation (ICE): prediction curve for each individual observation across the feature grid.

    :param resolution: Maximum number of grid points.
    :param centered: If true, subtract the mean of the curve so curves of different models are comparable.
    """

    name = "ice"

    def __init__(self, resolution: int = 30, centered: bool = True, max_samples: int | None = 50, random_state: int = 0):
        self.resolution = resolution
        self.centered = centered
        self.max_samples = max_samples
        self.random_state = random_state

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)

        if self.max_samples is not None and len(X) > self.max_samples:
            X_sub = X.sample(n=self.max_samples, random_state=self.random_state)
        else:
            X_sub = X

        n_samples = len(X_sub)
        effect = np.empty((len(grid), n_samples))
        X_mod = X_sub.copy()

        for i, value in enumerate(grid):
            X_mod[feature] = value
            effect[i] = model.predict(X_mod)
        if self.centered:
            effect -= effect.mean(axis=0)

        curve_ids = np.array([f"ice_{idx}" for idx in range(n_samples)])
        return pd.DataFrame({"curve_id": np.tile(curve_ids, len(grid)), "value": np.repeat(grid, n_samples), "effect": effect.ravel()})


class AccumulatedLocalEffects(FeatureEffect):
    """Accumulated Local Effects (Apley & Zhu, 2020):
    accumulates local prediction differences within feature intervals to avoid extrapolation.

    :param resolution: Maximum number of grid points (defines interval edges).
    :param centered: If true, subtract the mean of the curve so curves of different models are comparable.
    """

    name = "ale"

    def __init__(self, resolution: int = 30, centered: bool = True):
        self.resolution = resolution
        self.centered = centered

    def explain(self, model: BaseEstimator, X: pd.DataFrame, feature: str) -> pd.DataFrame:
        grid = feature_grid(X[feature], self.resolution)
        if len(grid) < 2:
            return pd.DataFrame({"curve_id": "ale", "value": grid, "effect": np.zeros(len(grid))})

        x = X[feature]
        deltas = np.zeros(len(grid) - 1)

        for k in range(len(grid) - 1):
            z_low, z_high = grid[k], grid[k + 1]
            mask = (x >= z_low) & (x <= z_high) if k == 0 else (x > z_low) & (x <= z_high)
            X_bin = X.loc[mask]

            if len(X_bin) == 0:
                deltas[k] = 0.0
                continue

            X_low = X_bin.copy()
            X_low[feature] = z_low
            X_high = X_bin.copy()
            X_high[feature] = z_high

            deltas[k] = (model.predict(X_high) - model.predict(X_low)).mean()

        effect = np.concatenate([[0.0], np.cumsum(deltas)])
        if self.centered:
            effect -= effect.mean()

        return pd.DataFrame({"curve_id": "ale", "value": grid, "effect": effect})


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
    0 for a straight line; larger values mean a more jagged curve. This is only an example: argue why
    your properties capture what you want to study, and what they mean for someone using the explanation.
    """

    name = "roughness"

    def score(self, curve: pd.DataFrame) -> float:
        if "curve_id" in curve.columns:
            scores = [self._score_curve(sub) for _, sub in curve.groupby("curve_id", sort=False)]
            return float(np.mean(scores))
        return self._score_curve(curve)

    @staticmethod
    def _score_curve(curve: pd.DataFrame) -> float:
        value = curve["value"].to_numpy(float)
        effect = curve["effect"].to_numpy(float)
        if len(effect) < 3 or np.ptp(effect) == 0 or np.ptp(value) == 0:
            return 0.0
        slopes = np.diff(effect / np.ptp(effect)) / np.diff(value / np.ptp(value))
        return float(np.abs(np.diff(slopes)).mean())


class NormalizedTotalVariation(EffectProperty):
    """Scale-free total variation divided by the curve's own peak-to-peak range.

    Defined as ``sum(|diff(effect)|) / ptp(effect)``. It is 0 for a completely flat curve,
    1.0 for any strictly monotonic curve, and larger than 1.0 when a curve oscillates up and down.
    """

    name = "norm_total_variation"

    def score(self, curve: pd.DataFrame) -> float:
        if "curve_id" in curve.columns:
            scores = [self._score_curve(sub) for _, sub in curve.groupby("curve_id", sort=False)]
            return float(np.mean(scores))
        return self._score_curve(curve)

    @staticmethod
    def _score_curve(curve: pd.DataFrame) -> float:
        effect = curve["effect"].to_numpy(float)
        effect_range = float(np.ptp(effect))
        if len(effect) < 2 or effect_range == 0.0:
            return 0.0
        total_var = float(np.abs(np.diff(effect)).sum())
        return total_var / effect_range


class NonMonotonicity(EffectProperty):
    """Scale-free measure of how much vertical movement opposes the net endpoint trend.

    Defined as ``1 - |effect[-1] - effect[0]| / sum(|diff(effect)|)`` in ``[0, 1]``. It is 0 for any
    strictly monotonic or flat curve, and approaches 1 when a curve reverses direction heavily (e.g.
    U-shapes or oscillatory overfitting artifacts).
    """

    name = "non_monotonicity"

    def score(self, curve: pd.DataFrame) -> float:
        if "curve_id" in curve.columns:
            scores = [self._score_curve(sub) for _, sub in curve.groupby("curve_id", sort=False)]
            return float(np.mean(scores))
        return self._score_curve(curve)

    @staticmethod
    def _score_curve(curve: pd.DataFrame) -> float:
        effect = curve["effect"].to_numpy(float)
        if len(effect) < 2:
            return 0.0
        total_var = float(np.abs(np.diff(effect)).sum())
        if total_var == 0.0:
            return 0.0
        net_change = float(np.abs(effect[-1] - effect[0]))
        return float(1.0 - net_change / total_var)


class NormalizedICESpread(EffectProperty):
    """Scale-free interaction ratio in ``[0, 1]`` based on variance decomposition of ICE curves.

    Computes ``sqrt(mean_grid(var_instances(effect)) / total_var(effect))``. It is 0 when all
    individual curves follow the exact same trajectory (no interactions, or single-curve methods
    like PDP/ALE), and approaches 1 when individual effects cancel out to a flat average curve.
    """

    name = "norm_ice_spread"

    def score(self, curve: pd.DataFrame) -> float:
        if curve.empty:
            return 0.0
        total_var = float(curve["effect"].var(ddof=0))
        if total_var == 0.0:
            return 0.0
        mean_grid_var = float(curve.groupby("value", sort=False)["effect"].var(ddof=0).mean())
        return float(np.sqrt(np.clip(mean_grid_var / total_var, 0.0, 1.0)))