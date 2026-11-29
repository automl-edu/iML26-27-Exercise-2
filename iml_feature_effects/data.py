"""Dataset loading.

Every dataset is returned as a :class:`Dataset` with numeric features without missing values, so that
all models in :mod:`iml_feature_effects.models` can be fit on it directly. Both real datasets of the
main study are bundled with the package or with scikit-learn, so no download is needed. The two datasets
whose features are used for the semi-synthetic ground-truth study (California housing, concrete) are
downloaded from OpenML on the first call and cached in ``data/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.datasets import load_diabetes as _sk_load_diabetes

_PACKAGE_DATA = Path(__file__).parent / "datasets"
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


def load_auto_mpg() -> Dataset:
    """Load the Auto MPG data (392 cars, model years 1970-1982), target: fuel economy in miles per gallon.

    The CSV in ``iml_feature_effects/datasets`` is the ``cars`` dataset of the ``vega-datasets`` package
    with the 8 rows that have a missing ``mpg`` or ``Horsepower`` removed. The categorical ``Origin`` is
    one-hot encoded (dropping the first level).

    :return: The Auto MPG dataset.
    :rtype: Dataset
    """
    frame = pd.read_csv(_PACKAGE_DATA / "auto_mpg.csv")
    y = frame.pop("mpg").astype(float)
    X = pd.get_dummies(frame, columns=["Origin"], drop_first=True, dtype=float).astype(float)
    return Dataset(name="auto_mpg", X=X, y=y.rename("mpg"))


def load_diabetes() -> Dataset:
    """Load the scikit-learn diabetes data (442 patients, 10 standardized baseline features).

    The target is a quantitative measure of disease progression one year after baseline.

    :return: The diabetes dataset.
    :rtype: Dataset
    """
    bunch = _sk_load_diabetes(as_frame=True)
    return Dataset(name="diabetes", X=bunch.data.astype(float), y=bunch.target.astype(float).rename("progression"))


def _load_openml(data_id: int, name: str, data_home: str | Path) -> Dataset:
    bunch = fetch_openml(data_id=data_id, as_frame=True, data_home=data_home)
    return Dataset(name=name, X=bunch.data.astype(float), y=bunch.target.astype(float))


def load_california_housing(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load California housing from OpenML (data id 44977): 20640 block groups, 8 numeric features.

    :param data_home: Cache directory for the download.
    :return: The California housing dataset (target: median house value).
    :rtype: Dataset
    """
    return _load_openml(44977, "california", data_home)


def load_concrete(data_home: str | Path = DATA_HOME) -> Dataset:
    """Load concrete compressive strength from OpenML (data id 44959): 1030 mixtures, 8 numeric features.

    :param data_home: Cache directory for the download.
    :return: The concrete dataset (target: compressive strength).
    :rtype: Dataset
    """
    return _load_openml(44959, "concrete", data_home)
