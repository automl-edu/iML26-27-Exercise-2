"""Save cross-validation scores and plots for the decision-tree depth sweep."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from iml_feature_effects import load_diamonds, load_white_wine_quality
from iml_feature_effects.evaluate import evaluate_tree_depths

RESULTS = Path("results")


def plot_depth_scores(scores: pd.DataFrame, title: str, path: Path) -> None:
    """Plot mean train and validation R² with one fold standard deviation."""
    metrics = ["train_r2", "validation_r2"]
    by_depth = scores.groupby("max_depth", dropna=False, sort=False)[metrics]
    means = by_depth.mean()
    deviations = by_depth.std()
    positions = range(len(means))
    labels = ["Unrestricted" if pd.isna(depth) else str(depth) for depth in means.index]

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for metric, label in zip(metrics, ["Training", "Validation"], strict=True):
        ax.errorbar(positions, means[metric], yerr=deviations[metric], marker="o", capsize=3, label=label)
    ax.set_xticks(positions, labels)
    ax.set(xlabel="Maximum tree depth", ylabel="R²", title=title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Mean ± 1 fold SD")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    diamonds = evaluate_tree_depths(load_diamonds(), encode_diamonds_categories=True)
    wine = evaluate_tree_depths(load_white_wine_quality())

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([diamonds, wine], ignore_index=True).to_csv(RESULTS / "depth_sweep_scores.csv", index=False)
    plot_depth_scores(diamonds, "Diamonds", RESULTS / "depth_sweep_diamonds.png")
    plot_depth_scores(wine, "White wine quality", RESULTS / "depth_sweep_white_wine_quality.png")


if __name__ == "__main__":
    main()
