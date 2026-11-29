"""Fit every model on every dataset, quantify its fit and compute feature effects."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import EffectProperty, FeatureEffect
from iml_feature_effects.models import make_tree


def evaluate_tree_depths(
    dataset: Dataset,
    depths: Iterable[int | None] = (1, 2, 4, 6, 10, 16, None),
    *,
    encode_diamonds_categories: bool = False,
    seed: int = 0,
    test_size: float = 0.25,
) -> pd.DataFrame:
    """Return training and validation R² for each depth and fold of the development set."""
    X_dev, _, y_dev, _ = train_test_split(
        dataset.X, dataset.y, test_size=test_size, random_state=seed
    )
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(X_dev))
    rows = []
    for depth in depths:
        tree = make_tree(depth, encode_diamonds_categories=encode_diamonds_categories, seed=seed)
        scores = cross_validate(
            tree, X_dev, y_dev, cv=folds, scoring="r2", return_train_score=True, error_score="raise"
        )
        for fold, (train_r2, validation_r2) in enumerate(
            zip(scores["train_score"], scores["test_score"], strict=True), start=1
        ):
            rows.append((dataset.name, depth, fold, train_r2, validation_r2))
    result = pd.DataFrame(rows, columns=["dataset", "max_depth", "fold", "train_r2", "validation_r2"])
    return result.astype({"max_depth": "Int64"})


def evaluate(
    datasets: Iterable[tuple[Dataset, list[str]]],
    models: dict[str, BaseEstimator],
    effect: FeatureEffect,
    properties: Iterable[EffectProperty],
    seed: int = 0,
    test_size: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model on every dataset, then explain the requested features.

    Train and test R² are reported so you can argue whether a model under- or overfits. Train R² is
    computed on the data the model was actually fit on (``X_fit_``/``y_fit_`` if the model has them, as
    :class:`~iml_feature_effects.models.SubsampledRegressor` does). Effects are computed on the test set.

    :param datasets: Pairs of a dataset and the names of the features to explain on it.
    :param models: Unfitted models keyed by name, e.g. from :func:`iml_feature_effects.models.get_models`.
    :param effect: Feature effect method.
    :param properties: Properties computed for each effect curve.
    :param seed: Random seed for the train/test split.
    :param test_size: Fraction of each dataset held out.
    :return: ``scores`` with one row per (dataset, model, feature) and columns ``train_r2``, ``test_r2``
        and one per property; ``curves`` with one row per grid point and columns ``dataset``, ``model``,
        ``feature``, ``value`` and ``effect``.
    :rtype: tuple[pd.DataFrame, pd.DataFrame]
    """
    properties = list(properties)
    score_rows, curves = [], []
    for dataset, features in datasets:
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X, dataset.y, test_size=test_size, random_state=seed
        )
        for model_name, model in models.items():
            # Clone so that the same unfitted model can be reused across datasets.
            fitted = clone(model).fit(X_train, y_train)
            X_fit, y_fit = getattr(fitted, "X_fit_", X_train), getattr(fitted, "y_fit_", y_train)
            fit = {
                "dataset": dataset.name,
                "model": model_name,
                "train_r2": r2_score(y_fit, fitted.predict(X_fit)),
                "test_r2": r2_score(y_test, fitted.predict(X_test)),
            }
            for feature in features:
                curve = effect.explain(fitted, X_test, feature)
                score_rows.append({**fit, "feature": feature, **{p.name: p.score(curve) for p in properties}})
                curves.append(curve.assign(dataset=dataset.name, model=model_name, feature=feature))
    curves_df = pd.concat(curves, ignore_index=True)[["dataset", "model", "feature", "value", "effect"]]
    return pd.DataFrame(score_rows), curves_df
