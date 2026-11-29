"""k-nearest-neighbour models from underfit to overfit.

We use one model class, k-NN regression, and control its fit with a single, interpretable knob: the
number of neighbours k. A prediction is the average target of the k most similar training rows.

- **Large k** averages over a big part of the data, so every prediction is pulled towards the global
  mean: the model is too simple (high bias), train and test R² are both low.
- **k = 1** copies the target of the single nearest training row, noise included: train R² is (close
  to) 1 but test R² drops (high variance).
- In between, k is chosen by 5-fold cross-validation on the training data only.

The effective number of parameters of k-NN is roughly n / k (Hastie, Tibshirani & Friedman, 2009,
Sec. 2.3.2 and 7.6), so k directly sets the capacity relative to the amount of data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#: Candidate numbers of neighbours, from most complex (k = 1) to simplest.
K_GRID = [1, 2, 3, 5, 8, 13, 20, 30, 50, 100, 200, 500]

#: The underfit model averages over this fraction of the training set.
UNDERFIT_FRACTION = 0.1


def knn(k: int) -> Pipeline:
    """k-NN regression on standardized features (otherwise the feature with the largest scale decides
    who counts as a neighbour)."""
    return Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=k, n_jobs=-1))])


def select_k(X: pd.DataFrame, y: pd.Series, k_grid: list[int] = K_GRID, cv: int = 5, seed: int = 0) -> pd.DataFrame:
    """Cross-validated R² of k-NN for every k in ``k_grid``, computed on the training data only.

    :return: Columns ``k`` and ``cv_r2``, one row per k.
    :rtype: pd.DataFrame
    """
    folds = KFold(cv, shuffle=True, random_state=seed)
    rows = [{"k": k, "cv_r2": cross_val_score(knn(k), X, y, cv=folds, scoring="r2").mean()} for k in k_grid]
    return pd.DataFrame(rows)


def fit_levels(n_train: int, cv_table: pd.DataFrame) -> dict[str, int]:
    """The three models we explain: underfit, well fit and overfit, as numbers of neighbours.

    :param n_train: Number of training rows.
    :param cv_table: Output of :func:`select_k`.
    :return: Mapping ``{"underfit": k, "fit": k, "overfit": 1}``.
    :rtype: dict[str, int]
    """
    best = int(cv_table.loc[cv_table["cv_r2"].idxmax(), "k"])
    return {"underfit": int(np.round(UNDERFIT_FRACTION * n_train)), "fit": best, "overfit": 1}


def get_models(ks: list[int]) -> dict[str, BaseEstimator]:
    """Unfitted k-NN models keyed by ``"k=<k>"``, sorted from simplest (largest k) to most complex."""
    return {f"k={k}": knn(k) for k in sorted(set(ks), reverse=True)}
