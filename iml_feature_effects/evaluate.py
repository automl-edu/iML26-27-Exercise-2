"""Fit every model on every real dataset, quantify its fit, compute feature effects and their properties."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from iml_feature_effects.analysis import (
    ale_bin_sensitivity,
    local_lipschitz,
    pdp_background_spread,
    refit_spread,
)
from iml_feature_effects.data import Dataset
from iml_feature_effects.effects import AccumulatedLocalEffects, PartialDependence, Roughness


def evaluate(
    datasets: Iterable[tuple[Dataset, list[str]]],
    models: dict[str, BaseEstimator],
    seed: int = 0,
    test_size: float = 0.25,
    n_refits: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model on every dataset, then explain the requested features.

    Train and test R^2 are reported so one can argue whether a model under- or overfits. Effects and their
    properties are computed on the test set. Per (dataset, model, feature) the scores are:

    - ``roughness_pdp`` / ``roughness_ale``: jaggedness of the curve,
    - ``lipschitz``: continuity, median local Lipschitz estimate of the ICE curves,
    - ``pdp_background_spread``: consistency of the PDP over random background subsets (half of the test rows),
    - ``ale_bin_sensitivity``: consistency of ALE over the number of intervals,
    - ``refit_spread``: change of the PDP when the learner is refit on 80% subsamples of the training data.

    :param datasets: Pairs of a dataset and the names of the features to explain on it.
    :param models: Unfitted models keyed by name, e.g. from :func:`iml_feature_effects.models.get_models`.
    :param seed: Random seed for the train/test split.
    :param test_size: Fraction of each dataset held out.
    :param n_refits: Number of refits for ``refit_spread``.
    :return: ``scores`` with one row per (dataset, model, feature); ``curves`` with one row per grid point and
        columns ``dataset``, ``model``, ``feature``, ``method``, ``value`` and ``effect``.
    :rtype: tuple[pd.DataFrame, pd.DataFrame]
    """
    roughness = Roughness()
    score_rows, curves = [], []
    for dataset, features in datasets:
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X, dataset.y, test_size=test_size, random_state=seed
        )
        for model_name, model in models.items():
            fitted = clone(model).fit(X_train, y_train)
            fit = {
                "dataset": dataset.name,
                "model": model_name,
                "train_r2": r2_score(y_train, fitted.predict(X_train)),
                "test_r2": r2_score(y_test, fitted.predict(X_test)),
            }
            refits = refit_spread(model, X_train, y_train, X_test, features, n_refits=n_refits, seed=seed)
            for feature in features:
                pdp = PartialDependence().explain(fitted, X_test, feature)
                ale = AccumulatedLocalEffects().explain(fitted, X_test, feature)
                score_rows.append(
                    {
                        **fit,
                        "feature": feature,
                        "roughness_pdp": roughness.score(pdp),
                        "roughness_ale": roughness.score(ale),
                        "lipschitz": local_lipschitz(fitted, X_test, feature),
                        "pdp_background_spread": pdp_background_spread(fitted, X_test, feature, len(X_test) // 2),
                        "ale_bin_sensitivity": ale_bin_sensitivity(fitted, X_test, feature),
                        "refit_spread": refits[feature],
                    }
                )
                for method, curve in (("pdp", pdp), ("ale", ale)):
                    curves.append(curve.assign(dataset=dataset.name, model=model_name, feature=feature, method=method))
    curves_df = pd.concat(curves, ignore_index=True)[["dataset", "model", "feature", "method", "value", "effect"]]
    return pd.DataFrame(score_rows), curves_df
