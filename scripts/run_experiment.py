"""Fit all models, compute feature effects and measures, and write tables and plots to ``results/``.

Usage::

    uv run python scripts/run_experiment.py

Outputs:

* ``scores.csv``          – one row per (dataset, model, feature): train/test R², gap and all measures
* ``models.csv``          – one row per (dataset, model): measures averaged over the explained features
* ``curves.csv``          – all PDP, ALE and refit curves
* ``task2_correlations.csv`` – Spearman correlation of each measure with the generalisation gap
* ``fit.png``             – train/test R² over model complexity (why a model is under- or overfit)
* ``effects_<dataset>.png`` – PDPs of all models, light = simple, dark = complex
* ``pdp_vs_ale.png``      – PDP vs. ALE of the best model on each dataset
* ``refits_<dataset>.png`` – PDPs of 8 retrained models for the simplest / middle / most complex model
* ``ice_insurance_bmi.png`` – ICE curves for BMI, coloured by smoker
* ``task2_gap.png``       – each measure against the generalisation gap
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iml_feature_effects import evaluate, feature_grid, get_datasets, get_models, ice_matrix, split
from iml_feature_effects.models import GB_ROUNDS, KNN_K, POLY_DEGREES

RESULTS = Path("results")
SEED = 0
MEASURES = ["roughness", "continuity", "pdp_spread", "ale_bin_spread", "refit_spread"]
FAMILIES = {
    "knn": ("kNN", [f"k={k}" for k in KNN_K]),
    "gb": ("gradient boosting", [f"{n} rounds" for n in GB_ROUNDS]),
    "poly": ("polynomial", [f"degree {d}" for d in POLY_DEGREES]),
}
MARKERS = {"knn": "o", "gb": "^", "poly": "s"}
DATASET_COLORS = {"yacht": "#378ADD", "concrete": "#D85A30", "insurance": "#1D9E75"}


def clip_axis(ax, reference: np.ndarray, factor: float = 3.0) -> None:
    """Overfit polynomials can explode by orders of magnitude. Limit the y axis to ``factor`` times the range
    of a reasonable reference curve, so the other curves stay readable (exploding curves leave the plot)."""
    lim = factor * float(np.max(np.abs(reference))) if len(reference) else 0
    low, high = ax.get_ylim()
    if lim > 0 and (low < -lim or high > lim):
        ax.set_ylim(max(low, -lim), min(high, lim))


def model_table(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, model) with the measures averaged over the explained features."""
    keys = ["dataset", "model", "family", "complexity", "train_r2", "test_r2", "gap"]
    return scores.groupby(keys, sort=False)[MEASURES].mean().reset_index()


def task2_correlations(models: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between each measure and the generalisation gap."""
    subsets = {"all": models, "without yacht": models[models["dataset"] != "yacht"]}
    subsets |= {name: group for name, group in models.groupby("dataset", sort=False)}
    rows = []
    for subset, data in subsets.items():
        row = {"subset": subset, "n_models": len(data)}
        for measure in MEASURES + ["complexity"]:
            row[measure] = data[measure].corr(data["gap"], method="spearman")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_fit(models: pd.DataFrame) -> None:
    datasets = list(models["dataset"].unique())
    fig, axes = plt.subplots(len(datasets), len(FAMILIES), figsize=(13, 2.6 * len(datasets)), squeeze=False)
    for row, dataset in enumerate(datasets):
        for col, (fam, (label, ticks)) in enumerate(FAMILIES.items()):
            ax = axes[row][col]
            data = models[(models["dataset"] == dataset) & (models["family"] == fam)].sort_values("complexity")
            ax.plot(data["complexity"], data["train_r2"], "o-", label="train R²")
            ax.plot(data["complexity"], data["test_r2"], "o-", label="test R²")
            ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
            ax.set_ylim(max(min(0, data["test_r2"].min()) - 0.05, -1.05), 1.05)
            for _, m in data[data["test_r2"] < -1].iterrows():
                ax.annotate(f"{m['test_r2']:.0f}", (m["complexity"], -1), fontsize=7, ha="center", va="bottom")
            ax.set_title(f"{dataset} – {label}", fontsize=10)
    axes[0][0].legend(fontsize=8)
    fig.supxlabel("model complexity  →  (left: underfit, right: overfit)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fit.png", dpi=150)
    plt.close(fig)


def plot_effects(curves: pd.DataFrame, models: pd.DataFrame, dataset: str) -> None:
    data = curves[(curves["dataset"] == dataset) & (curves["method"] == "pdp")]
    features = list(data["feature"].unique())
    fig, axes = plt.subplots(len(features), len(FAMILIES), figsize=(13, 2.8 * len(features)), squeeze=False)
    for row, feature in enumerate(features):
        for col, (fam, (label, ticks)) in enumerate(FAMILIES.items()):
            ax = axes[row][col]
            names = models[(models["dataset"] == dataset) & (models["family"] == fam)].sort_values("complexity")
            colors = plt.cm.viridis_r(np.linspace(0.15, 1, len(names)))
            for color, (_, m) in zip(colors, names.iterrows(), strict=True):
                curve = data[(data["model"] == m["model"]) & (data["feature"] == feature)]
                tick = ticks[int(m["complexity"])]
                ax.plot(curve["value"], curve["effect"], color=color, label=f"{tick} (test R² {m['test_r2']:.2f})")
            best = names.sort_values("test_r2").iloc[-1]["model"]
            clip_axis(ax, data[(data["model"] == best) & (data["feature"] == feature)]["effect"].to_numpy())
            ax.set_title(f"{label}", fontsize=10)
            ax.set_xlabel(feature)
            ax.set_ylabel("centered PDP")
            if row == 0:
                ax.legend(fontsize=7)
    fig.suptitle(f"{dataset}: PDP from underfit (light) to overfit (dark)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"effects_{dataset}.png", dpi=150)
    plt.close(fig)


def plot_pdp_vs_ale(curves: pd.DataFrame, models: pd.DataFrame) -> None:
    datasets = list(models["dataset"].unique())
    pairs = [(d, f) for d in datasets for f in curves.loc[curves["dataset"] == d, "feature"].unique()]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3), squeeze=False)
    for ax, (dataset, feature) in zip(axes[0], pairs, strict=True):
        best = models[models["dataset"] == dataset].sort_values("test_r2").iloc[-1]["model"]
        for method, style in [("pdp", "-"), ("ale", "--")]:
            c = curves[(curves["dataset"] == dataset) & (curves["model"] == best) & (curves["feature"] == feature)]
            c = c[c["method"] == method]
            ax.plot(c["value"], c["effect"], style, label=method.upper())
        ax.set_title(f"{dataset}: {feature}\n({best})", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "pdp_vs_ale.png", dpi=150)
    plt.close(fig)


def plot_refits(curves: pd.DataFrame, models: pd.DataFrame, dataset: str) -> None:
    feature = curves.loc[curves["dataset"] == dataset, "feature"].iloc[0]
    fig, axes = plt.subplots(len(FAMILIES), 3, figsize=(10, 2.7 * len(FAMILIES)), sharey="row")
    for row, (fam, (label, ticks)) in enumerate(FAMILIES.items()):
        data = models[(models["dataset"] == dataset) & (models["family"] == fam)].sort_values("complexity")
        middle = curves[(curves["dataset"] == dataset) & (curves["model"] == data.iloc[len(data) // 2]["model"])]
        reference = middle[(middle["feature"] == feature) & middle["method"].str.startswith("refit")]["effect"]
        picks = [data.iloc[0], data.iloc[len(data) // 2], data.iloc[-1]]
        for col, (title, m) in enumerate(zip(["simplest", "middle", "most complex"], picks, strict=True)):
            ax = axes[row][col]
            sel = curves[
                (curves["dataset"] == dataset) & (curves["model"] == m["model"]) & (curves["feature"] == feature)
            ]
            for _, c in sel[sel["method"].str.startswith("refit")].groupby("method"):
                ax.plot(c["value"], c["effect"], color="#D85A30", alpha=0.6)
            tick = ticks[int(m["complexity"])]
            ax.set_title(f"{label}, {tick} ({title})", fontsize=9)
            ax.set_xlabel(feature)
        clip_axis(axes[row][0], reference.to_numpy())
    fig.suptitle(f"{dataset}: PDP of 8 models retrained on bootstrap samples")
    fig.tight_layout()
    fig.savefig(RESULTS / f"refits_{dataset}.png", dpi=150)
    plt.close(fig)


def plot_ice_insurance(models_table: pd.DataFrame) -> None:
    """ICE curves for BMI: the average PDP hides that BMI mostly matters for smokers."""
    dataset = next(d for d in get_datasets() if d.name == "insurance")
    X_train, X_test, y_train, _ = split(dataset, SEED)
    all_models = get_models(SEED)
    rows = models_table[models_table["dataset"] == "insurance"]
    fig, axes = plt.subplots(len(FAMILIES), 3, figsize=(10, 2.7 * len(FAMILIES)), sharey="row")
    grid = feature_grid(X_test["bmi"], 20)
    smoker = X_test["smoker_yes"].to_numpy() == 1
    for row, (fam, (label, ticks)) in enumerate(FAMILIES.items()):
        data = rows[rows["family"] == fam].sort_values("complexity")
        picks = [data.iloc[0], data.iloc[len(data) // 2], data.iloc[-1]]
        for col, m in enumerate(picks):
            ax = axes[row][col]
            model = all_models[m["model"]].fit(X_train, y_train)
            ice = ice_matrix(model, X_test, "bmi", grid)
            ice -= ice.mean(axis=1, keepdims=True)
            for curves, color in [(ice[~smoker], "#378ADD"), (ice[smoker], "#D85A30")]:
                ax.plot(grid, curves[:60].T, color=color, alpha=0.15, linewidth=0.8)
            ax.plot(grid, ice.mean(axis=0), color="black", linewidth=2)
            ax.set_title(f"{label}, {ticks[int(m['complexity'])]}", fontsize=9)
            ax.set_xlabel("bmi")
            if col == 1:
                reference = ice
        clip_axis(axes[row][0], reference.ravel(), factor=1.5)
    fig.suptitle("insurance: centered ICE for BMI (red = smoker, blue = non-smoker, black = PDP)")
    fig.tight_layout()
    fig.savefig(RESULTS / "ice_insurance_bmi.png", dpi=150)
    plt.close(fig)


def plot_task2(models: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(3.2 * len(MEASURES), 3), sharex=True)
    for ax, measure in zip(axes, MEASURES, strict=True):
        for dataset, data in models.groupby("dataset", sort=False):
            for fam, sub in data.groupby("family"):
                # Exact zeros (e.g. a linear model) are shown at 1e-4, the bottom of the log axis.
                values = np.maximum(sub[measure], 1e-4)
                ax.scatter(sub["gap"], values, color=DATASET_COLORS.get(dataset), marker=MARKERS[fam], s=25)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_yscale("log")
        ax.set_title(measure, fontsize=10)
        ax.set_xlabel("train R² − test R² (symlog)")
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="") for c in DATASET_COLORS.values()]
    axes[0].legend(handles, DATASET_COLORS.keys(), fontsize=8)
    fig.suptitle(
        "Task 2: does a measure of the explanation reveal overfitting? (o = kNN, ▲ = boosting, ■ = polynomial)"
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "task2_gap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    scores, curves = evaluate(get_datasets(), get_models(seed=SEED), seed=SEED)
    models = model_table(scores)
    correlations = task2_correlations(models)

    scores.to_csv(RESULTS / "scores.csv", index=False)
    models.to_csv(RESULTS / "models.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    correlations.to_csv(RESULTS / "task2_correlations.csv", index=False)

    plot_fit(models)
    for dataset in models["dataset"].unique():
        plot_effects(curves, models, dataset)
        plot_refits(curves, models, dataset)
    plot_pdp_vs_ale(curves, models)
    plot_ice_insurance(models)
    plot_task2(models)

    print(models.round(3).to_string(index=False))
    print("\nSpearman correlation with the generalisation gap:")
    print(correlations.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
