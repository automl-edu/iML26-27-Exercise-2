"""Dataset loading.

Every dataset is returned as a :class:`Dataset` with numeric, imputed features so that all
models in :mod:`iml_feature_effects.models` can be fit on it directly. Add further loaders
(e.g. other OpenML or Kaggle datasets) following the pattern of :func:`load_bike_sharing`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular regression dataset.

    :param name: Human-readable dataset name, used in result tables and plots.
    :param X: Numeric feature matrix without missing values.
    :param y: Target vector.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)

def load_supreme_court_decisions(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load supreme court decisions dataset from OpenML (data id 44055).

    The target is Log exposure 

    :param data_home: Cache directory for the download, relative paths are resolved against the
        current working directory.
    :return: The preprocessed 
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=44055, as_frame=True, parser="liac-arff", data_home=data_home)

    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float)
    X = X.dropna(axis=1)
    y = bunch.target.astype(float)

    return Dataset(name="supreme_court_decisions", X=X, y=y)

def load_us_crime(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load us crime statistics from  OpenML (data id 42730).

    The target is Violent crimes per Population of 100.000.

    :param data_home: Cache directory for the download, relative paths are resolved against the
        current working directory.
    :return: The preprocessed Bike Sharing dataset.
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=42730, as_frame=True, parser="liac-arff", data_home=data_home)

    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float)
    X = X.dropna(axis=1)
    y = bunch.target.astype(float)

    return Dataset(name="us_crime", X=X, y=y)

def load_california_housing(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load californian house values from OpenML (data id 43939).

    The target is the median house value.

    :param data_home: Cache directory for the download, relative paths are resolved against the
        current working directory.
    :return: The preprocessed Bike Sharing dataset.
    :rtype: Dataset
    """
    bunch = fetch_openml(data_id=43939, as_frame=True, parser="liac-arff", data_home=data_home)

    X = pd.get_dummies(bunch.data, drop_first=True, dtype=float)
    X = X.dropna(axis=1)
    y = bunch.target.astype(float)

    return Dataset(name="california_housing", X=X, y=y)
