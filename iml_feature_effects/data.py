"""Dataset loading.

Every dataset is returned as a :class:`Dataset` with numeric features without missing values, so that
all models in :mod:`iml_feature_effects.models` can be fit on it directly.

Three regression datasets are used:

- **Bike Sharing** (OpenML 42712): hourly bike rentals in Washington D.C. Effects of hour, temperature
  and humidity are easy to reason about (rush hours, nice weather).
- **California Housing** (scikit-learn): median house values per district. Income and location have
  well-known effects on prices, and several features are correlated (e.g. latitude and longitude).
- **Friedman #1** (synthetic): the true function is known, so we can measure how far an explanation is
  from the truth instead of only comparing models with each other.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml, make_friedman1

# Downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")

#: Bike Sharing features used for the models. k-NN treats every (standardized) feature as equally
#: important, so the 11 one-hot and calendar columns would drown out the informative ones: with all 16
#: columns the best k-NN reaches a test R² of only about 0.63, with these 5 about 0.85.
BIKE_FEATURES = ["hour", "workingday_True", "temp", "humidity", "year"]


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular regression dataset.

    :param name: Human-readable dataset name, used in result tables and plots.
    :param X: Numeric feature matrix without missing values.
    :param y: Target vector.
    :param true_effects: Optional ground truth: for a feature, a function mapping feature values to its
        true (uncentered) effect on the target. Only known for synthetic data.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    true_effects: dict[str, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def load_bike_sharing(data_home: str | Path = DATA_HOME, columns: list[str] | None = None) -> Dataset:
    """Load the hourly Bike Sharing Demand dataset from OpenML (data id 42712).

    The target is the number of rented bikes per hour. The download is cached in ``data_home``, so
    network access is only needed on the first call.

    :param data_home: Cache directory for the download.
    :param columns: Feature columns to keep after one-hot encoding (default: all).
    :return: The preprocessed Bike Sharing dataset.
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff", data_home=data_home)
    # This OpenML version already excludes ``casual`` and ``registered``, which sum to the target.
    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float).astype(float)
    if columns is not None:
        X = X[columns]
    y = bunch.target.astype(float).rename("count")
    return Dataset(name="bike_sharing", X=X, y=y)


def load_california_housing(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load California Housing (1990 census, 20 640 districts) from scikit-learn.

    The target is the median house value in units of 100 000 USD. All 8 features are numeric.

    :param data_home: Cache directory for the download.
    :return: The California Housing dataset.
    :rtype: Dataset
    """
    bunch = fetch_california_housing(as_frame=True, data_home=data_home)
    return Dataset(name="california_housing", X=bunch.data.astype(float), y=bunch.target.rename("value"))


def friedman1_true_effects() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """True main effects of Friedman #1, ``y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + noise``.

    The function is additive apart from the x1-x2 interaction, so the partial dependence of x3, x4 and
    x5 is exactly the corresponding term, and x6 to x10 have no effect at all.
    """
    return {
        "x3": lambda v: 20 * (np.asarray(v, float) - 0.5) ** 2,
        "x4": lambda v: 10 * np.asarray(v, float),
        "x5": lambda v: 5 * np.asarray(v, float),
        **{f"x{i}": (lambda v: np.zeros(len(np.asarray(v)))) for i in range(6, 11)},
    }


def load_friedman1(n_samples: int = 3000, noise: float = 1.0, seed: int = 0) -> Dataset:
    """Simulate Friedman #1 (Friedman, 1991) with 10 uniform features, of which only x1 to x5 matter.

    :param n_samples: Number of rows.
    :param noise: Standard deviation of the Gaussian noise added to the target.
    :param seed: Random seed.
    :return: The simulated dataset, with ``true_effects`` filled in.
    :rtype: Dataset
    """
    X, y = make_friedman1(n_samples=n_samples, n_features=10, noise=noise, random_state=seed)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(1, 11)])
    return Dataset(name="friedman1", X=X, y=pd.Series(y, name="y"), true_effects=friedman1_true_effects())
