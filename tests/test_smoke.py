"""Tests that run offline on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

from iml_feature_effects import (
    AccumulatedLocalEffects,
    Amplitude,
    Dataset,
    IndividualConditionalExpectation,
    PartialDependence,
    Roughness,
    evaluate,
    fit_levels,
    get_models,
    instability,
    knn,
    load_friedman1,
    select_k,
    truth_error,
)


class _Friedman1Oracle(RegressorMixin, BaseEstimator):
    """The noise-free Friedman #1 function, as if it were a perfectly fit model."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        x = np.asarray(X, float)
        return 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]


@pytest.fixture
def linear() -> Dataset:
    X, y = make_regression(n_samples=300, n_features=4, noise=0.0, random_state=0)
    return Dataset(name="linear", X=pd.DataFrame(X).add_prefix("x"), y=pd.Series(y))


@pytest.fixture
def friedman() -> Dataset:
    return load_friedman1(n_samples=600, seed=0)


def test_pdp_and_ale_of_linear_model_are_the_same_straight_line(linear):
    model = LinearRegression().fit(linear.X, linear.y)
    for effect in [PartialDependence(resolution=10), AccumulatedLocalEffects(resolution=10)]:
        curve = effect.explain(model, linear.X, "x0")
        slope = np.polyfit(curve["value"], curve["effect"], 1)[0]
        assert slope == pytest.approx(model.coef_[0])
        assert Roughness().score(curve) == pytest.approx(0, abs=1e-8)


def test_pdp_is_centered_and_equals_mean_of_ice(linear):
    model = LinearRegression().fit(linear.X, linear.y)
    pdp = PartialDependence(resolution=10).explain(model, linear.X, "x1")
    ice = IndividualConditionalExpectation(resolution=10).explain(model, linear.X, "x1")
    assert pdp["effect"].mean() == pytest.approx(0, abs=1e-8)
    assert ice.groupby("value")["effect"].mean().to_numpy() == pytest.approx(pdp["effect"].to_numpy())


@pytest.mark.parametrize("effect", [PartialDependence(), AccumulatedLocalEffects()])
@pytest.mark.parametrize("feature", ["x3", "x4", "x7"])
def test_a_perfect_model_recovers_the_true_effect(friedman, effect, feature):
    curve = effect.explain(_Friedman1Oracle(), friedman.X, feature)
    assert truth_error(curve, friedman.true_effects[feature]) == pytest.approx(0, abs=0.15)


def test_amplitude_and_instability():
    flat = pd.DataFrame({"value": [0.0, 1.0, 2.0], "effect": [0.0, 0.0, 0.0]})
    sloped = pd.DataFrame({"value": [0.0, 1.0, 2.0], "effect": [-1.0, 0.0, 1.0]})
    assert Amplitude().score(flat) == 0
    assert Amplitude().score(sloped) == 2
    assert instability([sloped, sloped]) == 0
    assert instability([flat, sloped]) == pytest.approx(np.mean([0.5, 0.0, 0.5]))


def test_one_nearest_neighbour_memorizes_and_large_k_underfits(friedman):
    X, y = friedman.X, friedman.y
    assert knn(1).fit(X, y).score(X, y) == pytest.approx(1.0)
    cv = select_k(X, y, k_grid=[1, 10, 300])
    levels = fit_levels(len(X), cv)
    assert levels["overfit"] == 1
    assert levels["fit"] == 10
    assert levels["underfit"] == 60
    assert cv.set_index("k").loc[300, "cv_r2"] < cv.set_index("k").loc[10, "cv_r2"]


def test_evaluate_returns_one_row_per_model_feature_and_method(friedman):
    models = get_models([1, 50])
    effects = [PartialDependence(resolution=8), AccumulatedLocalEffects(resolution=8)]
    scores, curves = evaluate(friedman, ["x4", "x7"], models, effects, [Amplitude()], n_refits=2, n_explain=50)
    assert list(models) == ["k=50", "k=1"]
    assert len(scores) == 2 * 2 * 2
    assert {"train_r2", "test_r2", "amplitude", "instability", "truth_error"} <= set(scores.columns)
    assert set(curves["refit"]) == {-1, 0, 1}
    # k = 1 memorizes the training data; k = 50 does not.
    r2 = scores.drop_duplicates("model").set_index("model")["train_r2"]
    assert r2["k=1"] == pytest.approx(1.0)
    assert r2["k=50"] < 1.0


def test_refits_of_a_deterministic_model_on_noise_free_data_are_identical(linear):
    scores, curves = evaluate(
        linear, ["x0"], {"linear": LinearRegression()}, [PartialDependence(resolution=8)], [], n_refits=3, n_explain=40
    )
    assert scores["instability"].iloc[0] == pytest.approx(0, abs=1e-8)
    assert curves["refit"].nunique() == 4
