"""Real-data study: underfit to overfit models and what happens to their feature effects.

For the Auto MPG and diabetes datasets, six models (gradient boosting and MLP at three capacity levels)
are fit on ``N_SPLITS`` random train/test splits. On every split, fit is quantified with train and test
R^2, and PDP and ALE curves and their properties (roughness, continuity, consistency, refit spread, see
``iml_feature_effects/analysis.py``) are computed on the test set. Properties are reported as mean and
standard error over the splits. The plots show the curves of split 0. Splits run in parallel.

Usage::

    python scripts/run_experiment.py              # 2 workers
    python scripts/run_experiment.py --jobs -1    # all CPU cores

Writes ``results/fit_scores.csv``, ``results/scores.csv`` (one row per split), ``results/scores_summary.csv``
(mean and standard error over splits), ``results/paired.csv`` (fit minus overfit, paired over splits),
``results/curves.csv`` and plots to ``results/``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from iml_feature_effects import evaluate, get_models, load_auto_mpg, load_diabetes

RESULTS = Path("results")
SEED = 0
N_SPLITS = 5  # random train/test splits; split s uses random_state=s for fit scores and effects alike
TEST_SIZE = 0.25
DATASETS = [
    (load_auto_mpg, ["Weight_in_lbs", "Horsepower", "Year"]),
    (load_diabetes, ["bmi", "s5", "bp"]),
]
PROPERTIES = [
    "roughness_pdp",
    "roughness_ale",
    "lipschitz",
    "pdp_background_spread",
    "ale_bin_sensitivity",
    "refit_spread",
]
COLORS = {"underfit": "C0", "fit": "C2", "overfit": "C3"}


def fit_scores_split(dataset, models: dict, split: int) -> list[dict]:
    """Train and test R^2 of every model on one random split."""
    X_train, X_test, y_train, y_test = train_test_split(dataset.X, dataset.y, test_size=TEST_SIZE, random_state=split)
    rows = []
    for name, model in models.items():
        fitted = clone(model).fit(X_train, y_train)
        rows.append(
            {
                "dataset": dataset.name,
                "model": name,
                "split": split,
                "train_r2": r2_score(y_train, fitted.predict(X_train)),
                "test_r2": r2_score(y_test, fitted.predict(X_test)),
            }
        )
    return rows


def effects_split(dataset, features: list[str], models: dict, split: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Effects and their properties on one dataset and random split (same split as :func:`fit_scores_split`)."""
    warnings.filterwarnings("ignore", category=UserWarning)
    scores, curves = evaluate([(dataset, features)], models, seed=split, test_size=TEST_SIZE)
    return scores.assign(split=split), curves.assign(split=split)


def mean_and_se(frame: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """Mean and standard error over splits. Columns are averaged over features within a split first."""
    per_split = frame.groupby([*keys, "split"], sort=False)[columns].mean()
    grouped = per_split.groupby(level=keys, sort=False)
    mean, se = grouped.mean(), grouped.std() / grouped.size().pow(0.5).to_numpy()[:, None]
    out = mean.join(se.add_suffix("_se"))
    return out.reset_index()


def paired_fit_overfit(scores: pd.DataFrame) -> pd.DataFrame:
    """Compare the well-fit with the overfit model of each class, paired over the same splits.

    Same logic as the paired comparison of ``scripts/run_ground_truth.py``: per split the properties are
    averaged over the features, then the difference ``fit - overfit`` is taken. A negative value means the
    overfit model has the larger (rougher, less continuous, less consistent) value. Underfit models are
    left out on purpose: all properties are divided by the size of the curve, which inflates them for the
    nearly flat curves of underfit models.
    """
    per_split = scores.groupby(["dataset", "model", "split"], sort=False)[PROPERTIES].mean()
    rows = []
    for family in ("gbm", "mlp"):
        diff = per_split.xs(f"{family}_fit", level="model") - per_split.xs(f"{family}_overfit", level="model")
        for dataset, block in diff.groupby(level="dataset", sort=False):
            n = len(block)
            for prop in PROPERTIES:
                mean, se = block[prop].mean(), block[prop].std() / n**0.5
                rows.append(
                    {
                        "dataset": dataset,
                        "class": family,
                        "property": prop,
                        "n_splits": n,
                        "diff": mean,
                        "se": se,
                        "z": mean / se if se > 0 else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def plot_curves(curves: pd.DataFrame, dataset: str, method: str, path: Path) -> None:
    """Rows: features, columns: model class. One line per capacity level (split 0)."""
    data = curves[(curves["dataset"] == dataset) & (curves["method"] == method) & (curves["split"] == 0)]
    features = list(data["feature"].unique())
    families = ["gbm", "mlp"]
    fig, axes = plt.subplots(len(features), 2, figsize=(9, 2.6 * len(features)), squeeze=False)
    for i, feature in enumerate(features):
        for j, family in enumerate(families):
            ax = axes[i][j]
            for model, curve in data[data["feature"] == feature].groupby("model", sort=False):
                if model.startswith(family):
                    level = model.split("_")[1]
                    ax.plot(curve["value"], curve["effect"], label=level, color=COLORS[level], lw=1.5)
            ax.set_xlabel(feature, fontsize=8)
            ax.set_ylabel("centered effect", fontsize=8)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(family)
                ax.legend(fontsize=7)
    fig.suptitle(f"{method.upper()} on the test set (split 0), {dataset}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=2, help="parallel workers")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    models = get_models(seed=SEED)
    datasets = [(load(), features) for load, features in DATASETS]

    fit_rows = Parallel(n_jobs=args.jobs)(
        delayed(fit_scores_split)(dataset, models, split) for dataset, _ in datasets for split in range(N_SPLITS)
    )
    fit_per_split = pd.DataFrame([row for rows in fit_rows for row in rows])
    fit = fit_per_split.groupby(["dataset", "model"], sort=False)[["train_r2", "test_r2"]].agg(["mean", "std"])
    fit.columns = [f"{a}_{b}" for a, b in fit.columns]
    fit = fit.reset_index()

    results = Parallel(n_jobs=args.jobs)(
        delayed(effects_split)(dataset, features, models, s) for dataset, features in datasets for s in range(N_SPLITS)
    )
    scores = pd.concat([s for s, _ in results], ignore_index=True)
    curves = pd.concat([c for _, c in results], ignore_index=True)
    summary = mean_and_se(scores, ["dataset", "model"], PROPERTIES)
    paired = paired_fit_overfit(scores)

    RESULTS.mkdir(parents=True, exist_ok=True)
    fit.to_csv(RESULTS / "fit_scores.csv", index=False)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    summary.to_csv(RESULTS / "scores_summary.csv", index=False)
    paired.to_csv(RESULTS / "paired.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    for dataset, _ in datasets:
        for method in ("pdp", "ale"):
            plot_curves(curves, dataset.name, method, RESULTS / f"effects_{dataset.name}_{method}.png")

    print(fit.round(3).to_string(index=False))
    print("\nProperties, mean over features, then mean and standard error over splits:")
    print(summary.round(3).to_string(index=False))
    print("\nPaired over splits, fit minus overfit (negative: the overfit model has the larger value):")
    print(paired.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
