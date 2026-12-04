"""Tests that run offline and quickly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from iml_feature_effects import (
    AccumulatedLocalEffects,
    Dataset,
    PartialDependence,
    PoolSource,
    Roughness,
    TrueFunction,
    ale_bin_sensitivity,
    decompose_error,
    evaluate,
    get_models,
    ice_matrix,
    load_auto_mpg,
    load_diabetes,
    local_lipschitz,
    pdp_background_spread,
    semi_synthetic_pool,
    simulate,
)
from iml_feature_effects.simulation import f_true


@pytest.fixture
def linear_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(size=(300, 3)), columns=["a", "b", "c"])
    y = pd.Series(2 * X["a"] - 3 * X["b"] + rng.normal(scale=0.01, size=300))
    return X, y


def test_bundled_datasets_are_numeric_and_complete():
    for dataset in (load_auto_mpg(), load_diabetes()):
        assert dataset.X.isna().sum().sum() == 0
        assert len(dataset.X) == len(dataset.y)
        assert all(np.issubdtype(t, np.floating) for t in dataset.X.dtypes)
    assert load_auto_mpg().X.shape == (392, 8)


def test_ice_matrix_shape_and_pdp_is_its_column_mean(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    grid = np.linspace(0, 1, 7)
    ice = ice_matrix(model, X, "a", grid)
    assert ice.shape == (len(X), 7)
    pdp = PartialDependence(grid=grid, centered=False).explain(model, X, "a")["effect"].to_numpy()
    np.testing.assert_allclose(pdp, ice.mean(axis=0))


def test_pdp_and_ale_of_linear_model_recover_the_coefficient(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    for effect in (PartialDependence(resolution=10), AccumulatedLocalEffects(n_bins=10)):
        curve = effect.explain(model, X, "b")
        slope = np.polyfit(curve["value"], curve["effect"], 1)[0]
        assert slope == pytest.approx(model.coef_[1], rel=1e-6)
        assert Roughness().score(curve) == pytest.approx(0, abs=1e-6)


def test_ale_is_centered_with_the_data_distribution(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    curve = AccumulatedLocalEffects(n_bins=10).explain(model, X, "a")
    assert np.interp(X["a"], curve["value"], curve["effect"]).mean() == pytest.approx(0, abs=1e-9)


def test_pdp_with_background_subset_depends_on_seed_but_not_for_a_constant_model(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    a = PartialDependence(n_background=20, seed=1).explain(model, X, "a")["effect"]
    b = PartialDependence(n_background=20, seed=2).explain(model, X, "a")["effect"]
    assert a.equals(PartialDependence(n_background=20, seed=1).explain(model, X, "a")["effect"])
    # A linear model's centered PDP does not depend on the background rows at all.
    np.testing.assert_allclose(a, b)
    constant = DummyRegressor().fit(X, y)
    assert pdp_background_spread(constant, X, "a", n_background=20) == 0
    assert local_lipschitz(constant, X, "a") == 0


def test_consistency_measures_are_non_negative(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    assert pdp_background_spread(model, X, "a", n_background=20, n_repeats=5) >= 0
    assert ale_bin_sensitivity(model, X, "a") == pytest.approx(0, abs=1e-6)  # linear: ALE is exact for every K
    assert local_lipschitz(model, X, "a") > 0


def test_decomposition_is_exactly_additive():
    rng = np.random.default_rng(0)
    estimates = rng.normal(size=(7, 4, 12)) + np.linspace(0, 1, 12)
    truth = np.linspace(0, 1.5, 12)
    parts = decompose_error(estimates, truth)
    np.testing.assert_allclose(parts["mse"], parts["bias2"] + parts["model_var"] + parts["mc_var"])


def test_true_function_model_and_simulation():
    data = simulate(500, rho=0.9, seed=1)
    assert list(data.X.columns) == ["x1", "x2", "x3", "x4", "x5"]
    assert data.X.corr().loc["x1", "x2"] > 0.8
    assert abs(data.X.corr().loc["x1", "x3"]) < 0.2
    np.testing.assert_allclose(TrueFunction().predict(data.X), f_true(data.X))
    # x5 has no effect: its true PDP is flat.
    curve = PartialDependence(resolution=10).explain(TrueFunction(), data.X, "x5")
    assert np.ptp(curve["effect"]) == pytest.approx(0, abs=1e-9)


def test_simulation_noise_level():
    low, high = simulate(5000, seed=3, noise_sd=1.0), simulate(5000, seed=3, noise_sd=3.0)
    pd.testing.assert_frame_equal(low.X, high.X)  # same features, only the noise is scaled
    assert np.std(low.y - f_true(low.X)) == pytest.approx(1.0, rel=0.05)
    assert np.std(high.y - f_true(high.X)) == pytest.approx(3.0, rel=0.05)


def test_semi_synthetic_pool_source():
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    real = Dataset(
        name="toy",
        X=pd.DataFrame(
            {
                "a": a,
                "b": a + 0.1 * rng.normal(size=1000),
                "c": rng.exponential(size=1000),
                "d": rng.integers(0, 5, 1000).astype(float),
                "e": rng.normal(size=1000),
            }
        ),
        y=pd.Series(np.zeros(1000)),
    )
    pool = semi_synthetic_pool(real, {"x1": "a", "x2": "b", "x3": "c", "x4": "d", "x5": "e"})
    assert list(pool.columns) == ["x1", "x2", "x3", "x4", "x5"]
    assert pool.to_numpy().min() > 0 and pool.to_numpy().max() < 1
    assert pool["x1"].corr(pool["x2"], method="spearman") > 0.9  # dependence is kept
    source = PoolSource("toy", pool, n_eval=200)
    train, evaluation = source.train(300, seed=0, noise_sd=1.0), source.evaluation(noise_sd=1.0)
    assert len(train.X) == 300 and len(evaluation.X) == 200
    train_rows = {tuple(r) for r in train.X.to_numpy()}
    assert not train_rows & {tuple(r) for r in evaluation.X.to_numpy()}  # no overlap
    high = source.train(300, seed=0, noise_sd=3.0)
    pd.testing.assert_frame_equal(train.X, high.X)  # same rows at both noise levels
    np.testing.assert_allclose(high.y - f_true(high.X), 3 * (train.y - f_true(train.X)))


def test_models_cover_two_classes_and_three_levels():
    models = get_models()
    assert set(models) == {f"{c}_{level}" for c in ("gbm", "mlp") for level in ("underfit", "fit", "overfit")}


def test_evaluate_returns_one_row_per_dataset_model_and_feature():
    data = simulate(120, seed=0)
    models = {"constant": DummyRegressor(), "linear": LinearRegression()}
    scores, curves = evaluate([(data, ["x1", "x3"])], models, n_refits=2)
    assert len(scores) == len(models) * 2
    assert {"train_r2", "test_r2", "lipschitz", "refit_spread", "pdp_background_spread"} <= set(scores.columns)
    assert set(curves["method"]) == {"pdp", "ale"}
    assert set(curves.columns) == {"dataset", "model", "feature", "method", "value", "effect"}
