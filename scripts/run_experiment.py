"""Fit all models, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from iml_feature_effects import (
    Dataset,
    PartialDependence,
    Roughness,
    evaluate,
    get_models,
    load_bike_sharing,
    load_diamonds,
    load_white_wine_quality,
)
from iml_feature_effects.models import make_tree

RESULTS = Path("results")
SEED = 0
TEST_SIZE = 0.25


def evaluate_selected_trees(
    dataset: Dataset,
    feature: str,
    good_fit_depth: int,
    *,
    encode_diamonds_categories: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return test scores, full-fit PDPs, and PDPs from development-set refits."""
    # Reproduce the holdout used by evaluate_tree_depths.
    X_dev, X_test, y_dev, y_test = train_test_split(
        dataset.X, dataset.y, test_size=TEST_SIZE, random_state=SEED
    )
    effect = PartialDependence()
    # Use the same five training subsets for every depth, with the tree seed fixed.
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_dev))
    score_rows, curves, refit_curves = [], [], []
    for fit, depth in [("underfit", 1), ("good_fit", good_fit_depth), ("overfit", None)]:
        tree = make_tree(depth, encode_diamonds_categories=encode_diamonds_categories, seed=SEED)
        tree.fit(X_dev, y_dev)
        predictions = tree.predict(X_test)
        depth_label = "unrestricted" if depth is None else str(depth)
        score_rows.append(
            {
                "dataset": dataset.name,
                "fit": fit,
                "max_depth": depth_label,
                "train_r2": r2_score(y_dev, tree.predict(X_dev)),
                "test_r2": r2_score(y_test, predictions),
                "test_mae": mean_absolute_error(y_test, predictions),
            }
        )

        # Explain the same fitted tree. Using the same reference rows also gives
        # every tree in this dataset the same partial dependence grid.
        curve = effect.explain(tree, X_test, feature)
        labels = {"dataset": dataset.name, "feature": feature, "model": f"{fit} ({depth_label})"}
        curves.append(curve.assign(**labels))

        # Change only the development rows used for fitting. Keep the PDP reference fixed.
        for refit, (train_rows, _) in enumerate(folds, start=1):
            tree.fit(X_dev.iloc[train_rows], y_dev.iloc[train_rows])
            refit_curve = effect.explain(tree, X_test, feature)
            refit_curves.append(refit_curve.assign(**labels, refit=refit))

    return pd.DataFrame(score_rows), pd.concat(curves, ignore_index=True), pd.concat(refit_curves, ignore_index=True)


def plot_curves(curves: pd.DataFrame, dataset: str, path: Path) -> None:
    """One panel per feature, one line per model."""
    data = curves[curves["dataset"] == dataset]
    features = data["feature"].unique()
    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 4), squeeze=False)
    for ax, feature in zip(axes[0], features, strict=True):
        for model, curve in data[data["feature"] == feature].groupby("model", sort=False):
            ax.plot(curve["value"], curve["effect"], marker=".", label=model)
        ax.set_xlabel(feature)
        ax.set_ylabel("centered partial dependence")
    axes[0][0].legend()
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_refit_curves(curves: pd.DataFrame, dataset: str, path: Path) -> None:
    """Overlay the five refits at each depth on a common vertical scale."""
    groups = list(curves.groupby("model", sort=False))
    feature = curves["feature"].iat[0]
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, (model, model_curves) in zip(axes, groups, strict=True):
        for _, curve in model_curves.groupby("refit", sort=False):
            ax.plot(curve["value"], curve["effect"], color="tab:blue", alpha=0.45, marker=".", markersize=3)
        ax.set(title=model.replace("_", " "), xlabel=feature)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Centered partial dependence")
    fig.suptitle(f"{dataset.replace('_', ' ').capitalize()} · Five refits per depth")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_bike_sharing_example() -> None:
    """Run the original template experiment with separate output files."""
    scores, curves = evaluate(
        datasets=[(load_bike_sharing(), ["hour", "temp", "humidity"])],
        models=get_models(seed=SEED),
        effect=PartialDependence(),
        properties=[Roughness()],
        seed=SEED,
    )
    output = RESULTS / "bike_sharing_example"
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "scores.csv", index=False)
    curves.to_csv(output / "curves.csv", index=False)
    plot_curves(curves, "bike_sharing", output / "effects_bike_sharing.png")
    print(scores.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bike-sharing-example", action="store_true", help="Run the original template example.")
    if parser.parse_args().bike_sharing_example:
        run_bike_sharing_example()
        return

    # The development-set depth sweep selected a different intermediate depth for each dataset.
    diamond_scores, diamond_curves, diamond_refits = evaluate_selected_trees(
        load_diamonds(), "carat", 16, encode_diamonds_categories=True
    )
    wine_scores, wine_curves, wine_refits = evaluate_selected_trees(load_white_wine_quality(), "alcohol", 4)
    scores = pd.concat([diamond_scores, wine_scores], ignore_index=True)
    curves = pd.concat([diamond_curves, wine_curves], ignore_index=True)
    refit_curves = pd.concat([diamond_refits, wine_refits], ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    refit_curves.to_csv(RESULTS / "refit_curves.csv", index=False)
    for dataset in curves["dataset"].unique():
        plot_curves(curves, dataset, RESULTS / f"effects_{dataset}.png")
        plot_refit_curves(
            refit_curves[refit_curves["dataset"] == dataset], dataset, RESULTS / f"refit_effects_{dataset}.png"
        )
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
