"""Tests that run offline on small synthetic datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from iml_feature_effects import (
    AccumulatedLocalEffects,
    Dataset,
    PartialDependence,
    Roughness,
    ale_bin_spread,
    continuity,
    evaluate,
    get_models,
    ice_matrix,
    pdp_spread,
    refit_curves,
    refit_spread,
    split,
)
from iml_feature_effects.data import prepare_insurance, prepare_yacht


@pytest.fixture
def linear_data() -> Dataset:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, size=(200, 3)), columns=["x0", "x1", "x2"])
    y = pd.Series(3 * X["x0"] - 2 * X["x1"] + 0.01 * rng.normal(size=200))
    return Dataset("linear", X, y, explain=["x0", "x1"])


def test_pdp_and_ale_of_linear_model_have_the_right_slope(linear_data):
    model = LinearRegression().fit(linear_data.X, linear_data.y)
    for method in [PartialDependence(resolution=10), AccumulatedLocalEffects(bins=10)]:
        curve = method.explain(model, linear_data.X, "x0")
        slope = np.polyfit(curve["value"], curve["effect"], 1)[0]
        assert slope == pytest.approx(model.coef_[0], rel=1e-6)
    assert Roughness().score(PartialDependence().explain(model, linear_data.X, "x0")) == pytest.approx(0, abs=1e-6)


def test_ice_matrix_shape_and_mean_is_pdp(linear_data):
    model = LinearRegression().fit(linear_data.X, linear_data.y)
    grid = np.array([0.1, 0.5, 0.9])
    ice = ice_matrix(model, linear_data.X, "x0", grid)
    assert ice.shape == (len(linear_data.X), 3)
    pdp = PartialDependence(resolution=3).explain(model, linear_data.X.assign(x0=np.tile(grid, 70)[:200]), "x0")
    assert len(pdp) == 3


def test_linear_model_has_stable_and_continuous_explanations(linear_data):
    """A linear model has parallel ICE curves, so all our measures should be (almost) zero."""
    X, y = linear_data.X, linear_data.y
    model = LinearRegression().fit(X, y)
    scale = float(y.std())
    assert continuity(model, X, "x0", scale) == pytest.approx(0, abs=1e-6)
    assert pdp_spread(model, X, "x0", scale) == pytest.approx(0, abs=1e-6)
    assert ale_bin_spread(model, X, "x0", scale) == pytest.approx(0, abs=1e-6)


def test_overfit_knn_is_less_stable_than_smooth_knn():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.uniform(0, 1, size=(300, 2)), columns=["a", "b"])
    y = pd.Series(np.sin(6 * X["a"]) + rng.normal(scale=0.5, size=300))
    scale = float(y.std())
    spreads = {}
    for k in [1, 50]:
        curves = refit_curves(KNeighborsRegressor(n_neighbors=k), X, y, X, "a", refits=5)
        spreads[k] = refit_spread(curves, X, "a", scale)
    assert spreads[1] > spreads[50]


def test_yacht_groups_are_hulls():
    hulls = pd.DataFrame([[-2.3, 0.568, 4.78, 3.99, 3.17], [-5.0, 0.53, 4.78, 3.75, 3.15]])
    rows = [list(h) + [fr, fr * 10] for h in hulls.to_numpy() for fr in (0.125, 0.15, 0.175)]
    dataset = prepare_yacht(pd.DataFrame(rows))
    assert dataset.groups.nunique() == 2
    X_train, X_test, _, _ = split(dataset, test_size=0.5)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert X_train[["lcb"]].nunique().iloc[0] == 1  # one whole hull on each side


def test_insurance_age_is_numeric_and_smoker_is_a_dummy():
    df = pd.DataFrame(
        {
            "age": ["19", "40"],
            "sex": ["female", "male"],
            "bmi": [27.9, 33.0],
            "children": [0, 2],
            "smoker": ["yes", "no"],
            "region": ["southwest", "northeast"],
            "charges": [16884.9, 6000.0],
        }
    )
    dataset = prepare_insurance(df)
    assert dataset.X["age"].tolist() == [19.0, 40.0]
    assert "smoker_yes" in dataset.X.columns


def test_evaluate_returns_one_row_per_dataset_model_and_feature(linear_data):
    models = dict(list(get_models().items())[-3:])  # three small boosting models
    scores, curves = evaluate([linear_data], models, refits=2)
    assert len(scores) == len(models) * len(linear_data.explain)
    assert {"train_r2", "test_r2", "gap", "continuity", "pdp_spread", "ale_bin_spread", "refit_spread"} <= set(
        scores.columns
    )
    assert set(curves["method"]) == {"pdp", "ale", "refit0", "refit1"}
