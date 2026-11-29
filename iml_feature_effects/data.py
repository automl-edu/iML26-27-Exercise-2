from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    """A named table of features X (DataFrame) and a numeric target y."""
    name: str
    X: pd.DataFrame
    y: np.ndarray
    description: str = ""
    # Optional (synthetic data only): the TRUE effect of each feature, {feature: function}.
    true_effects: Optional[Dict[str, Callable]] = None

    def split(self, test_size=0.3, seed=0):
        """Return X_train, X_test, y_train, y_test."""
        return train_test_split(self.X, self.y, test_size=test_size, random_state=seed)


def load_iris_data() -> Dataset:
    """Iris flowers (150 rows). Used as a REGRESSION task: predict petal_width from
    sepal_length, sepal_width and petal_length. Easy to understand, tiny, no download."""
    d = load_iris(as_frame=True)
    X = d.data.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
    y = X.pop("petal_width").to_numpy()
    return Dataset("iris", X, y, "predict petal width from the other three measurements")


def load_diabetes_data() -> Dataset:
    """442 patients, 10 features, target = disease progression after one year."""
    d = load_diabetes(as_frame=True)
    return Dataset("diabetes", d.data, d.target.to_numpy(), "disease progression (regression)")


def load_bike_sharing(n_max=3000, seed=0) -> Dataset:
    """Hourly bike rentals from OpenML (needs internet). NOT tested in my sandbox:
    check the column names on your machine and adjust if OpenML changed them."""
    from sklearn.datasets import fetch_openml
    try:
        raw = fetch_openml(data_id=42712, as_frame=True, parser="auto")
    except Exception as err:                                  # offline or id changed
        raise RuntimeError(f"Could not download bike sharing from OpenML: {err}")
    X, y = raw.data.copy(), raw.target.astype(float).to_numpy()
    X = pd.get_dummies(X, drop_first=True).astype(float)      # categories -> numbers
    idx = np.random.RandomState(seed).permutation(len(X))[:n_max]
    return Dataset("bike_sharing", X.iloc[idx].reset_index(drop=True), y[idx], "hourly bike rentals")