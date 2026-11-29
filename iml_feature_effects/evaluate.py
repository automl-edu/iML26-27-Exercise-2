"""Fit every model on every dataset, quantify its fit and compute feature effects and measures."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import AccumulatedLocalEffects, PartialDependence, Roughness
from iml_feature_effects.measures import ale_bin_spread, continuity, pdp_spread, refit_curves, refit_spread
from iml_feature_effects.models import complexity, family


def split(dataset: Dataset, seed: int = 0, test_size: float = 0.25):
    """Train/test split. If the dataset has groups (yacht hulls), whole groups go to train or test."""
    rows = np.arange(len(dataset.y))
    if dataset.groups is not None:
        train, test = next(
            GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(rows, groups=dataset.groups)
        )
    else:
        train, test = train_test_split(rows, test_size=test_size, random_state=seed)
    X, y = dataset.X, dataset.y
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


def evaluate(
    datasets: Iterable[Dataset],
    models: dict[str, BaseEstimator],
    seed: int = 0,
    test_size: float = 0.25,
    refits: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model on every dataset, then explain the dataset's ``explain`` features on the test set.

    :return: ``scores`` with one row per (dataset, model, feature): train/test R², generalisation gap and all
        measures; ``curves`` with one row per grid point and columns ``dataset``, ``model``, ``feature``,
        ``method`` (``pdp``, ``ale`` or ``refit<i>``), ``value`` and ``effect``.
    """
    rows, curves = [], []
    for dataset in datasets:
        X_train, X_test, y_train, y_test = split(dataset, seed, test_size)
        y_scale = float(y_train.std())
        for name, model in models.items():
            fitted = clone(model).fit(X_train, y_train)
            fit = {
                "dataset": dataset.name,
                "model": name,
                "family": family(name),
                "complexity": complexity(name),
                "train_r2": r2_score(y_train, fitted.predict(X_train)),
                "test_r2": r2_score(y_test, fitted.predict(X_test)),
            }
            fit["gap"] = fit["train_r2"] - fit["test_r2"]
            for feature in dataset.explain:
                pdp = PartialDependence().explain(fitted, X_test, feature)
                ale = AccumulatedLocalEffects().explain(fitted, X_test, feature)
                refit = refit_curves(model, X_train, y_train, X_test, feature, refits=refits, seed=seed)
                rows.append(
                    {
                        **fit,
                        "feature": feature,
                        "roughness": Roughness().score(pdp),
                        "continuity": continuity(fitted, X_test, feature, y_scale),
                        "pdp_spread": pdp_spread(fitted, X_test, feature, y_scale),
                        "ale_bin_spread": ale_bin_spread(fitted, X_test, feature, y_scale),
                        "refit_spread": refit_spread(refit, X_test, feature, y_scale),
                    }
                )
                tag = {"dataset": dataset.name, "model": name, "feature": feature}
                curves.append(pdp.assign(**tag, method="pdp"))
                curves.append(ale.assign(**tag, method="ale"))
                curves += [c.assign(**tag, method=f"refit{i}") for i, c in enumerate(refit)]
    columns = ["dataset", "model", "feature", "method", "value", "effect"]
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)[columns]
