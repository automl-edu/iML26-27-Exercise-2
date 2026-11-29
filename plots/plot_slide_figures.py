"""Figures for the presentation slides, built from the saved results.

Needs ``results/cv_scores.csv`` (from ``scripts/select_models.py``) and ``results/curves.csv``
(from ``scripts/run_experiment.py``). Nothing is refitted.

Writes:

- ``results/model_selection_fit_range.png``: train/validation log loss against alpha, as in
  ``plot_model_selection.py``, with the "fit" range of alpha shaded grey.
- ``results/slide_heart_failure_underfit_fit.png``, ``results/slide_german_credit_fit_overfit.png``
  and ``results/slide_parole_fit.png``: PD curves of selected fit groups, one row per group and
  one column per feature, with the alpha of every line in the legend.

Usage::

    uv run python plots/plot_slide_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import log_loss

from iml_feature_effects import load_german_credit, load_heart_failure, load_parole_violators
from iml_feature_effects.groups import fit_groups

RESULTS = Path("results")

# (dataset, fit groups to show, output file)
CURVE_FIGURES = [
    ("heart_failure", ["underfit", "fit"], "slide_heart_failure_underfit_fit.png"),
    ("german_credit", ["fit", "overfit"], "slide_german_credit_fit_overfit.png"),
    ("parole", ["fit"], "slide_parole_fit.png"),
]


def _alpha(models: pd.Series) -> pd.Series:
    return models.str.removeprefix("mlp_alpha_").astype(float)


def plot_model_selection_fit_range(cv: pd.DataFrame, baselines: dict[str, float], path: Path) -> None:
    """Train and validation log loss against alpha, with the constant-model baseline (dashed) and
    the "fit" range of alpha (grey band)."""
    long = cv.melt(
        id_vars=["dataset", "alpha", "fold"],
        value_vars=["train_log_loss", "val_log_loss"],
        var_name="split",
        value_name="log_loss",
    )
    long["split"] = long["split"].str.replace("_log_loss", "")
    grid = sns.relplot(
        data=long,
        x="alpha",
        y="log_loss",
        hue="split",
        col="dataset",
        kind="line",
        marker="o",
        errorbar="se",  # mean over folds ± 1 standard error
        facet_kws={"sharey": False},
    )
    grid.set(xscale="log")
    for name, ax in grid.axes_dict.items():
        ax.axhline(baselines[name], ls="--", c="grey")
        models = cv.loc[cv["dataset"] == name, "model"].drop_duplicates()
        fit = _alpha(models)[fit_groups(name, models) == "fit"]
        ax.axvspan(fit.min(), fit.max(), color="grey", alpha=0.2, zorder=0)
    grid.legend.remove()
    handles, labels = grid.axes.flat[0].get_legend_handles_labels()
    grid.figure.legend(
        [*handles, Patch(color="grey", alpha=0.2)],
        [*labels, "fit range"],
        loc="center left",
        bbox_to_anchor=(0.92, 0.5),
        frameon=False,
        title="split",
    )
    grid.figure.subplots_adjust(right=0.9)
    grid.savefig(path, dpi=200)
    plt.close(grid.figure)


def plot_curve_groups(curves: pd.DataFrame, dataset: str, groups: list[str], path: Path) -> None:
    """PD curves of the given fit groups: one row per group, one column per feature, one line per
    model. Colours match ``plot_curves.py``."""
    data = curves[curves["dataset"] == dataset].copy()
    data["group"] = fit_groups(dataset, data["model"])
    data["alpha"] = _alpha(data["model"])
    features = data["feature"].unique()
    models = data["model"].unique()
    colors = dict(zip(models, plt.cm.viridis(np.linspace(0, 1, len(models))), strict=True))
    fig, axes = plt.subplots(
        len(groups), len(features), figsize=(13, 0.6 + 2.9 * len(groups)), sharey="col", squeeze=False
    )
    lines = {}
    for row, group in zip(axes, groups, strict=True):
        for ax, feature in zip(row, features, strict=True):
            subset = data[(data["feature"] == feature) & (data["group"] == group)]
            for model, curve in subset.groupby("model", sort=False):
                (lines[curve["alpha"].iloc[0]],) = ax.plot(curve["value"], curve["effect"], color=colors[model], lw=2)
            ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel(f"{group}\ncentered PD", fontweight="bold")
    for ax, feature in zip(axes[-1], features, strict=True):
        ax.set_xlabel(feature)
    alphas = sorted(lines)
    fig.legend(
        [lines[a] for a in alphas],
        [f"α = {a:g}" if a >= 1 else f"α = {a:.3g}" for a in alphas],
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    datasets = [load_parole_violators(), load_heart_failure(), load_german_credit()]
    baselines = {ds.name: log_loss(ds.y, np.full(len(ds.y), ds.y.mean())) for ds in datasets}

    path = RESULTS / "model_selection_fit_range.png"
    plot_model_selection_fit_range(pd.read_csv(RESULTS / "cv_scores.csv"), baselines, path)
    print(f"saved {path}")

    curves = pd.read_csv(RESULTS / "curves.csv")
    for dataset, groups, name in CURVE_FIGURES:
        path = RESULTS / name
        plot_curve_groups(curves, dataset, groups, path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
