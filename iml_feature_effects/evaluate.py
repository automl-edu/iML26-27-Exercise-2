"""Fit models of different complexity, quantify their fit and compute feature effects and their properties."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import EffectProperty, FeatureEffect, instability, truth_error


def split(dataset: Dataset, test_size: float = 0.25, seed: int = 0):
    """The train/test split used everywhere: ``X_train, X_test, y_train, y_test``."""
    return train_test_split(dataset.X, dataset.y, test_size=test_size, random_state=seed)


def evaluate(
    dataset: Dataset,
    features: Iterable[str],
    models: dict[str, BaseEstimator],
    effects: Iterable[FeatureEffect],
    properties: Iterable[EffectProperty],
    n_refits: int = 5,
    refit_fraction: float = 0.8,
    n_explain: int = 300,
    seed: int = 0,
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model, report its train and test R², and explain the requested features.

    Every model is fit once on the full training set (the model we explain) and ``n_refits`` more times
    on random subsets of ``refit_fraction`` of the training rows, to measure how stable its explanations
    are. Effects are computed on the same random sample of ``n_explain`` test rows for every model, so all
    curves of a feature share one grid.

    :return: ``scores`` with one row per (model, feature, effect method) and columns ``train_r2``,
        ``test_r2``, one per property, ``instability`` and, if the true effect is known, ``truth_error``;
        ``curves`` with one row per grid point and columns ``model``, ``feature``, ``method``, ``refit``
        (-1 for the full fit), ``value`` and ``effect``.
    :rtype: tuple[pd.DataFrame, pd.DataFrame]
    """
    features, effects, properties = list(features), list(effects), list(properties)
    X_train, X_test, y_train, y_test = split(dataset, test_size, seed)
    rng = np.random.default_rng(seed)
    X_explain = X_test.iloc[rng.choice(len(X_test), size=min(n_explain, len(X_test)), replace=False)]
    subsets = [
        rng.choice(len(X_train), size=int(refit_fraction * len(X_train)), replace=False) for _ in range(n_refits)
    ]

    score_rows, curve_frames = [], []
    for model_name, model in models.items():
        fitted = clone(model).fit(X_train, y_train)
        refits = [clone(model).fit(X_train.iloc[idx], y_train.iloc[idx]) for idx in subsets]
        fit = {
            "dataset": dataset.name,
            "model": model_name,
            "train_r2": r2_score(y_train, fitted.predict(X_train)),
            "test_r2": r2_score(y_test, fitted.predict(X_test)),
        }
        for feature in features:
            for effect in effects:
                curve = effect.explain(fitted, X_explain, feature)
                refit_curves = [effect.explain(m, X_explain, feature) for m in refits]
                row = {**fit, "feature": feature, "method": effect.name}
                row.update({p.name: p.score(curve) for p in properties})
                row["instability"] = instability(refit_curves)
                if feature in dataset.true_effects:
                    row["truth_error"] = truth_error(curve, dataset.true_effects[feature])
                score_rows.append(row)
                for refit, c in enumerate([curve, *refit_curves], start=-1):
                    curve_frames.append(
                        c.assign(
                            dataset=dataset.name, model=model_name, feature=feature, method=effect.name, refit=refit
                        )
                    )
    columns = ["dataset", "model", "feature", "method", "refit", "value", "effect"]
    return pd.DataFrame(score_rows), pd.concat(curve_frames, ignore_index=True)[columns]
