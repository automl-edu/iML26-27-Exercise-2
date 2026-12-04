"""Ground-truth study: how far are the estimated feature effects from the true effects?

On data with a known regression function ``f_true`` (see ``iml_feature_effects/simulation.py``) every
model is refit on many independent training sets. Its PDP and ALE are compared with the true effects,
and the squared error is split into bias^2, model variance and Monte Carlo variance. It also answers the
question: *does the model with the best predictions also give the most truthful effects?*

Feature sources (column ``data``):

- ``sim_rho0`` and ``sim_rho0.9``: fully simulated features (Gaussian copula, correlation rho between x1
  and x2, uniform marginals).
- ``california`` and ``concrete``: semi-synthetic. Five real columns of the dataset in the roles x1..x5,
  rank-transformed to uniform marginals, so only the (real) dependence between features differs from the
  simulation. The target is again ``f_true + noise``. The irrelevant role x5 is given to a column that is
  correlated with an active one (see ``ROLES``), to test whether an effect leaks onto it.

Each source is run at noise sd 1 and 3. At noise sd 1 a smooth model that interpolates the training set
barely loses test accuracy, so the overfit MLP is only mildly overfit there; at noise sd 3 both overfit
models lose clearly in test accuracy.

Usage::

    python scripts/run_ground_truth.py                         # all sources, 20 training sets, 2 workers
    python scripts/run_ground_truth.py --jobs -1               # all CPU cores
    python scripts/run_ground_truth.py --draws 4               # quick test
    python scripts/run_ground_truth.py --data sim_rho0 sim_rho0.9

The semi-synthetic sources download two datasets from OpenML on the first run (cached in ``data/``).
Writes ``results/gt_scores.csv``, ``results/gt_curves.csv``, ``results/gt_draws.csv``,
``results/gt_paired.csv`` and plots to ``results/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import r2_score

from iml_feature_effects import (
    AccumulatedLocalEffects,
    PartialDependence,
    PoolSource,
    SimulatedSource,
    TrueFunction,
    decompose_error,
    get_models,
    load_california_housing,
    load_concrete,
    semi_synthetic_pool,
)
from iml_feature_effects.effects import interpolate_curve
from iml_feature_effects.simulation import FEATURES, f_true

RESULTS = Path("results")
N_TRAIN = 300  # training rows per draw, small enough that overfitting is easy
N_BACKGROUND = 200  # background rows per PDP
N_BACKGROUND_SAMPLES = 3  # independent background samples per fitted model (to measure MC noise)
N_GRID = 20
ALE_BINS = 20
NOISE_SDS = (1.0, 3.0)
DATA = ("sim_rho0", "sim_rho0.9", "california", "concrete")
# Real columns in the roles x1..x5. x1/x2 (interacting) are a strongly or moderately correlated pair;
# the irrelevant x5 is correlated with an active feature.
ROLES = {
    "california": {
        "x1": "longitude",  # Spearman -0.88 with latitude
        "x2": "latitude",
        "x3": "housingMedianAge",
        "x4": "totalBedrooms",
        "x5": "households",  # Spearman 0.98 with totalBedrooms
    },
    "concrete": {
        "x1": "water",  # Spearman -0.69 with superplasticizer
        "x2": "superplasticizer",
        "x3": "cement",
        "x4": "age",
        "x5": "fly_ash",  # Spearman -0.42 with cement, 0.45 with superplasticizer
    },
}
N_EVAL = {"sim_rho0": 2000, "sim_rho0.9": 2000, "california": 2000, "concrete": 400}


def make_source(data: str) -> SimulatedSource | PoolSource:
    """The feature source called ``data``."""
    if data.startswith("sim_rho"):
        return SimulatedSource(rho=float(data.removeprefix("sim_rho")), n_eval=N_EVAL[data])
    loader = {"california": load_california_housing, "concrete": load_concrete}[data]
    return PoolSource(data, semi_synthetic_pool(loader(), ROLES[data]), n_eval=N_EVAL[data])


def truth_curves(source) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Common grids and the true centered PDP and ALE of every feature (on the source's truth pool)."""
    pool = source.truth_pool()
    true_model = TrueFunction()
    grids, pd_truth, ale_truth = {}, {}, {}
    for feature in FEATURES:
        grids[feature] = np.quantile(pool[feature], np.linspace(0.025, 0.975, N_GRID))
        pdp = PartialDependence(grid=grids[feature]).explain(true_model, pool, feature)
        pd_truth[feature] = pdp["effect"].to_numpy()
        ale = AccumulatedLocalEffects(n_bins=50).explain(true_model, pool, feature)
        ale_truth[feature] = interpolate_curve(ale, grids[feature])
    return grids, pd_truth, ale_truth


def run_draw(noise: float, data: str, source, draw: int, grids: dict[str, np.ndarray]) -> list[dict]:
    """Fit all models on training set ``draw`` and estimate PDP (several background samples) and ALE."""
    train = source.train(N_TRAIN, seed=draw, noise_sd=noise)
    evaluation = source.evaluation(noise_sd=noise)
    rows = []
    for model_name, model in get_models(seed=draw).items():
        fitted = clone(model).fit(train.X, train.y)
        prediction = fitted.predict(evaluation.X)
        fit = {
            "noise": noise,
            "data": data,
            "draw": draw,
            "model": model_name,
            "train_r2": r2_score(train.y, fitted.predict(train.X)),
            "test_r2": r2_score(evaluation.y, prediction),
            "function_mse": float(np.mean((prediction - f_true(evaluation.X)) ** 2)),
        }
        for feature in FEATURES:
            pdp = np.stack(
                [
                    PartialDependence(grid=grids[feature], n_background=N_BACKGROUND, seed=draw * 100 + b)
                    .explain(fitted, evaluation.X, feature)["effect"]
                    .to_numpy()
                    for b in range(N_BACKGROUND_SAMPLES)
                ]
            )
            ale = interpolate_curve(
                AccumulatedLocalEffects(n_bins=ALE_BINS).explain(fitted, evaluation.X, feature), grids[feature]
            )
            rows.append({**fit, "feature": feature, "pdp": pdp, "ale": ale})
    return rows


def summarize(rows: list[dict], truths: dict[str, tuple]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate over draws: fit scores, error decomposition per method, curves and draw-level errors."""
    frame = pd.DataFrame(rows)
    score_rows, curve_rows, draw_rows = [], [], []
    for (noise, data, model, feature), group in frame.groupby(["noise", "data", "model", "feature"], sort=False):
        grids, pd_truth, ale_truth = truths[data]  # the true effects do not depend on the noise
        pdp = np.stack(group["pdp"].to_list())  # (draws, background samples, grid)
        ale = np.stack(group["ale"].to_list())[:, None, :]  # (draws, 1, grid)
        base = {
            "noise": noise,
            "data": data,
            "model": model,
            "feature": feature,
            "train_r2": group["train_r2"].mean(),
            "test_r2": group["test_r2"].mean(),
            "function_mse": group["function_mse"].mean(),
        }
        for method, estimates, truth in (("pdp", pdp, pd_truth[feature]), ("ale", ale, ale_truth[feature])):
            draw_mse = ((estimates - truth) ** 2).mean(axis=(1, 2))
            for draw, mse, function_mse in zip(group["draw"], draw_mse, group["function_mse"], strict=True):
                draw_rows.append(
                    {
                        "noise": noise,
                        "data": data,
                        "model": model,
                        "feature": feature,
                        "method": method,
                        "draw": draw,
                        "effect_mse": mse,
                        "function_mse": function_mse,
                    }
                )
            parts = decompose_error(estimates, truth)
            means = {k: float(v.mean()) for k, v in parts.items()}
            # PDP and ALE are compared with different true curves, whose sizes differ. The relative error
            # divides by the variance of the true curve over the grid, so the two methods are comparable.
            # It is undefined for a flat true curve (x5).
            truth_var = float(np.var(truth))
            rel_mse = means["mse"] / truth_var if truth_var > 1e-12 else np.nan
            score_rows.append({**base, "method": method, **means, "rel_mse": rel_mse})
            per_draw = estimates.mean(axis=1)
            for g, value in enumerate(grids[feature]):
                curve_rows.append(
                    {
                        "noise": noise,
                        "data": data,
                        "model": model,
                        "feature": feature,
                        "method": method,
                        "value": value,
                        "truth": truth[g],
                        "mean": per_draw[:, g].mean(),
                        "sd": per_draw[:, g].std(),
                    }
                )
    return pd.DataFrame(score_rows), pd.DataFrame(curve_rows), pd.DataFrame(draw_rows)


def paired_comparison(draws: pd.DataFrame) -> pd.DataFrame:
    """Compare the well-fit with the overfit model of each class, paired over the same training sets.

    For each setting the table gives the mean difference ``fit - overfit`` of the prediction error
    (``function_mse``) and of the effect error, with its standard error over the training sets. A negative
    value means the well-fit model is better. The effect error is averaged over the features first.
    """
    per_draw = draws.groupby(["noise", "data", "method", "model", "draw"], sort=False)[
        ["effect_mse", "function_mse"]
    ].mean()
    rows = []
    for family in ("gbm", "mlp"):
        diff = per_draw.xs(f"{family}_fit", level="model") - per_draw.xs(f"{family}_overfit", level="model")
        for (noise, data, method), block in diff.groupby(level=["noise", "data", "method"], sort=False):
            n = len(block)
            rows.append(
                {
                    "noise": noise,
                    "data": data,
                    "method": method,
                    "class": family,
                    "n_draws": n,
                    "function_mse_diff": block["function_mse"].mean(),
                    "function_mse_se": block["function_mse"].std() / n**0.5,
                    "effect_mse_diff": block["effect_mse"].mean(),
                    "effect_mse_se": block["effect_mse"].std() / n**0.5,
                }
            )
    return pd.DataFrame(rows)


def plot_effects(curves: pd.DataFrame, noise: float, data: str, method: str, path: Path) -> None:
    """Rows: features, columns: models. Black: truth, colored: mean estimate with +/- 1 sd over training sets."""
    subset = curves[(curves["noise"] == noise) & (curves["data"] == data) & (curves["method"] == method)]
    models = list(subset["model"].unique())
    fig, axes = plt.subplots(
        len(FEATURES), len(models), figsize=(2.6 * len(models), 2.2 * len(FEATURES)), sharex="row", sharey="row"
    )
    for i, feature in enumerate(FEATURES):
        for j, model in enumerate(models):
            ax = axes[i][j]
            c = subset[(subset["model"] == model) & (subset["feature"] == feature)].sort_values("value")
            ax.plot(c["value"], c["truth"], color="black", lw=1.5)
            ax.plot(c["value"], c["mean"], color="C3" if "overfit" in model else "C0", lw=1.5)
            ax.fill_between(c["value"], c["mean"] - c["sd"], c["mean"] + c["sd"], alpha=0.25, color="C0")
            if i == 0:
                ax.set_title(model, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{feature}\ncentered effect", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(
        f"{method.upper()} vs. truth (black), mean and sd over training sets, {data}, noise sd={noise:g}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_decomposition(scores: pd.DataFrame, data_names: list[str], path: Path) -> None:
    """Stacked bars of the PDP error decomposition (mean over features). Rows: noise sd, columns: data."""
    frame = (
        scores[(scores["method"] == "pdp") & scores["data"].isin(data_names)]
        .groupby(["noise", "data", "model"], sort=False)[["bias2", "model_var", "mc_var"]]
        .mean()
    )
    noises = sorted(frame.index.get_level_values("noise").unique())
    fig, axes = plt.subplots(
        len(noises), len(data_names), figsize=(6 * len(data_names), 3.6 * len(noises)), sharey=True, squeeze=False
    )
    for i, noise in enumerate(noises):
        for j, data in enumerate(data_names):
            ax = axes[i][j]
            block = frame.loc[(noise, data)]
            block.plot.bar(stacked=True, ax=ax, color=["C0", "C1", "C2"], rot=30, legend=i == 0 and j == 0)
            ax.set_title(f"PDP squared error (mean over features), {data}, noise sd={noise:g}", fontsize=9)
            ax.set_xlabel("")
        axes[i][0].set_ylabel("mean squared error")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=20, help="independent training sets per setting")
    parser.add_argument("--jobs", type=int, default=2, help="parallel workers")
    parser.add_argument("--data", nargs="+", choices=DATA, default=list(DATA), help="feature sources to run")
    args = parser.parse_args()

    sources = {data: make_source(data) for data in args.data}
    truths = {data: truth_curves(source) for data, source in sources.items()}
    jobs = [(noise, data, draw) for noise in NOISE_SDS for data in args.data for draw in range(args.draws)]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_draw)(noise, data, sources[data], d, truths[data][0]) for noise, data, d in jobs
    )
    rows = [row for draw_rows in results for row in draw_rows]

    scores, curves, draws = summarize(rows, truths)
    paired = paired_comparison(draws)
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "gt_scores.csv", index=False)
    curves.to_csv(RESULTS / "gt_curves.csv", index=False)
    draws.to_csv(RESULTS / "gt_draws.csv", index=False)
    paired.to_csv(RESULTS / "gt_paired.csv", index=False)
    for noise in NOISE_SDS:
        for data in args.data:
            for method in ("pdp", "ale"):
                plot_effects(curves, noise, data, method, RESULTS / f"gt_{method}_{data}_noise{noise:g}.png")
    simulated = [d for d in args.data if d.startswith("sim_")]
    semi = [d for d in args.data if not d.startswith("sim_")]
    if simulated:
        plot_decomposition(scores, simulated, RESULTS / "gt_pdp_decomposition.png")
    if semi:
        plot_decomposition(scores, semi, RESULTS / "gt_pdp_decomposition_semi.png")

    summary = scores.groupby(["noise", "data", "method", "model"], sort=False)[
        ["train_r2", "test_r2", "function_mse", "bias2", "model_var", "mc_var", "mse", "rel_mse"]
    ].mean()  # rel_mse: mean over x1..x4 (undefined for x5)
    print(summary.round(3).to_string())
    print("\nPaired comparison, fit minus overfit (negative: the well-fit model is better):")
    print(paired.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
