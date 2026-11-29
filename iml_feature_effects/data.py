"""Dataset loading.

We use three small regression datasets where we already know roughly how the main features act, so we
can check whether an explanation tells the truth:

* yacht: resistance of sailing yachts, grows very steeply with speed (Froude number), only 308 rows
* concrete: compressive strength, grows fast in the first weeks and then levels off, correlated ingredients
* insurance: medical charges, BMI matters mostly for smokers (interaction)

All three are downloaded from OpenML once and cached in ``data/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")

YACHT_ID = 42370
CONCRETE_ID = 44959
INSURANCE_ID = 46289


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular regression dataset.

    :param name: Dataset name, used in result tables and plots.
    :param X: Numeric feature matrix without missing values.
    :param y: Target vector.
    :param explain: Features whose effects we look at.
    :param groups: Optional group label per row (rows of one group must stay together in train/test splits).
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    explain: list[str] = field(default_factory=list)
    groups: pd.Series | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def _frame(data_id: int) -> pd.DataFrame:
    """Whole OpenML dataset (features and target) as one data frame."""
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff", target_column=None, data_home=DATA_HOME)
    return bunch.frame


def prepare_yacht(df: pd.DataFrame) -> Dataset:
    """6 hull/speed features in UCI order, residuary resistance as last column.

    Rows with the same 5 hull geometry values belong to the same hull (22 hulls). They are almost copies of
    each other, so we keep each hull completely in train or in test.
    """
    names = ["lcb", "prismatic_coef", "length_displacement", "beam_draught", "length_beam", "froude_number"]
    X = df.iloc[:, :6].astype(float)
    X.columns = names
    y = df.iloc[:, 6].astype(float).rename("resistance")
    hull = X[names[:5]].round(4).astype(str).agg("|".join, axis=1)
    groups = pd.Series(pd.factorize(hull)[0], index=X.index, name="hull")
    return Dataset("yacht", X, y, explain=["froude_number", "prismatic_coef"], groups=groups)


def prepare_concrete(df: pd.DataFrame) -> Dataset:
    """8 ingredient/age features in UCI order, compressive strength (MPa) as last column."""
    names = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg", "fine_agg", "age"]
    X = df.iloc[:, :8].astype(float)
    X.columns = names
    y = df.iloc[:, 8].astype(float).rename("strength")
    return Dataset("concrete", X, y, explain=["age", "cement", "water"])


def prepare_insurance(df: pd.DataFrame) -> Dataset:
    """age, sex, bmi, children, smoker, region and charges (target)."""
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    target = next(c for c in df.columns if "charge" in c)
    y = df.pop(target).astype(float).rename("charges")
    # On OpenML ``age`` is stored as a nominal column, so we convert it back to a number.
    for col in ["age", "bmi", "children"]:
        df[col] = pd.to_numeric(df[col].astype(str))
    X = pd.get_dummies(df, columns=["sex", "smoker", "region"], drop_first=True, dtype=float).astype(float)
    return Dataset("insurance", X, y, explain=["bmi", "age"])


def load_yacht() -> Dataset:
    return prepare_yacht(_frame(YACHT_ID))


def load_concrete() -> Dataset:
    return prepare_concrete(_frame(CONCRETE_ID))


def load_insurance() -> Dataset:
    return prepare_insurance(_frame(INSURANCE_ID))


def get_datasets() -> list[Dataset]:
    """All datasets used in our experiments."""
    return [load_yacht(), load_concrete(), load_insurance()]
