"""Fit k-NN models from underfit to overfit, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py

Writes to ``results/``:

- ``fit.csv`` and ``fit_curves.png``: train, cross-validated and test R² for every k (why a model is
  underfit, well fit or overfit).
- ``scores.csv``: properties of every effect curve (amplitude, roughness, instability, truth error).
- ``curves.csv``: all effect curves, including the refits.
- ``effects_<dataset>.png``: PDP and ALE of the underfit, well-fit and overfit model.
- ``ice_<dataset>.png``: ICE curves of one feature for the three models.
- ``properties.png`` and ``truth_error.png``: how the properties change with k.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iml_feature_effects import (
    BIKE_FEATURES,
    K_GRID,
    AccumulatedLocalEffects,
    Amplitude,
    IndividualConditionalExpectation,
    PartialDependence,
    Roughness,
    evaluate,
    fit_levels,
    get_models,
    knn,
    load_bike_sharing,
    load_california_housing,
    load_friedman1,
    select_k,
    split,
)

RESULTS = Path("results")
SEED = 0
N_REFITS = 5
N_ICE = 60

#: (loader, features to explain, feature for the ICE plot, axis labels)
DATASETS = [
    (
        lambda: load_bike_sharing(columns=BIKE_FEATURES),
        ["hour", "temp", "humidity"],
        "hour",
        {"hour": "hour of day", "temp": "temperature (°C)", "humidity": "relative humidity (0–1)"},
    ),
    (
        load_california_housing,
        ["MedInc", "HouseAge", "Latitude"],
        "MedInc",
        {"MedInc": "median income (10k USD)", "HouseAge": "median house age (years)", "Latitude": "latitude"},
    ),
    (
        load_friedman1,
        ["x3", "x4", "x7"],
        "x3",
        {"x3": "x3 (true effect: U-shape)", "x4": "x4 (true effect: linear)", "x7": "x7 (true effect: none)"},
    ),
]

LEVEL_COLORS = {"underfit": "#3B75AF", "fit": "#222222", "overfit": "#E1812C"}
METHOD_NAMES = {"pdp": "partial dependence (PDP)", "ale": "accumulated local effects (ALE)"}


def k_of(model_name: str) -> int:
    return int(model_name.split("=")[1])


def recenter(effect: np.ndarray) -> np.ndarray:
    """Center a curve on its grid mean, so PDP, ALE and the truth are drawn on the same baseline."""
    return effect - effect.mean()


def plot_fit(fit: pd.DataFrame, path: Path) -> None:
    datasets = fit["dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.6), squeeze=False)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        d = fit[fit["dataset"] == dataset].sort_values("k")
        ax.plot(d["k"], d["train_r2"], marker="o", ms=3, color="#888888", label="train R²")
        ax.plot(d["k"], d["cv_r2"], marker="o", ms=3, color="#3B75AF", label="5-fold CV R² (train data)")
        ax.plot(d["k"], d["test_r2"], marker="o", ms=3, color="#E1812C", label="test R²")
        for _, row in d[d["level"] != ""].iterrows():
            ax.axvline(row["k"], color=LEVEL_COLORS[row["level"]], ls=":", lw=1.2)
            ax.annotate(
                f"{row['level']}\nk={row['k']}",
                (row["k"], 0.04),
                ha="center",
                fontsize=8,
                color=LEVEL_COLORS[row["level"]],
                bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 1},
            )
        ax.set_xscale("log")
        ax.set_xlim(d["k"].max() * 2.5, 0.5)  # inverted: simple models left, complex models right
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("k neighbours  (← simpler · more complex →)")
        ax.set_title(dataset)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("R²")
    axes[0][0].legend(fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_effects(curves: pd.DataFrame, levels: dict[str, int], truth: dict, labels: dict, dataset: str, path: Path):
    """Rows: PDP and ALE. Columns: features. One line per fit level, shaded band = range over refits."""
    data = curves[curves["dataset"] == dataset]
    features = list(labels)
    methods = ["pdp", "ale"]
    fig, axes = plt.subplots(
        len(methods), len(features), figsize=(4.4 * len(features), 3.3 * len(methods)), squeeze=False
    )
    for i, method in enumerate(methods):
        for j, feature in enumerate(features):
            ax = axes[i][j]
            for level, k in levels.items():
                d = data[(data["model"] == f"k={k}") & (data["feature"] == feature) & (data["method"] == method)]
                refits = np.vstack([recenter(g["effect"].to_numpy()) for r, g in d.groupby("refit") if r >= 0])
                main = d[d["refit"] == -1]
                x = main["value"].to_numpy()
                ax.fill_between(x, refits.min(axis=0), refits.max(axis=0), color=LEVEL_COLORS[level], alpha=0.15, lw=0)
                ax.plot(
                    x, recenter(main["effect"].to_numpy()), color=LEVEL_COLORS[level], lw=1.8, label=f"{level} (k={k})"
                )
            if feature in truth:
                ax.plot(x, recenter(truth[feature](x)), color="#999999", ls="--", lw=1.6, label="true effect")
            ax.set_xlabel(labels[feature])
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(f"{method.upper()} (centered)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{dataset}: feature effects of underfit, well-fit and overfit k-NN (band = 5 refits)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ice(ice: pd.DataFrame, levels: dict[str, int], label: str, dataset: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(levels), figsize=(4.4 * len(levels), 3.3), sharey=True, squeeze=False)
    for ax, (level, k) in zip(axes[0], levels.items(), strict=True):
        d = ice[ice["level"] == level]
        for _, g in d.groupby("row"):
            ax.plot(g["value"], g["effect"], color=LEVEL_COLORS[level], alpha=0.18, lw=0.8)
        pdp = d.groupby("value")["effect"].mean()
        ax.plot(pdp.index, pdp.to_numpy(), color="black", lw=2.2, label="average = PDP")
        ax.set_title(f"{level} (k={k})")
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("centered ICE")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{dataset}: one line per row ({N_ICE} test rows)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_properties(scores: pd.DataFrame, fit: pd.DataFrame, path: Path) -> None:
    """How amplitude, roughness and instability change from underfit (large k) to overfit (k = 1)."""
    metrics = [
        ("amplitude_rel", "amplitude / std(y)"),
        ("roughness", "roughness"),
        ("instability_rel", "instability / std(y)"),
    ]
    datasets = scores["dataset"].unique()
    fig, axes = plt.subplots(
        len(metrics), len(datasets), figsize=(4.4 * len(datasets), 2.8 * len(metrics)), squeeze=False
    )
    colors = ["#3B75AF", "#E1812C", "#55A868"]
    for j, dataset in enumerate(datasets):
        d = scores[scores["dataset"] == dataset]
        best_k = int(fit[(fit["dataset"] == dataset) & (fit["level"] == "fit")]["k"].iloc[0])
        for i, (metric, label) in enumerate(metrics):
            ax = axes[i][j]
            for c, feature in zip(colors, d["feature"].unique(), strict=False):
                for method, ls in [("pdp", "-"), ("ale", "--")]:
                    g = d[(d["feature"] == feature) & (d["method"] == method)].sort_values("k")
                    y = g[metric]
                    if metric == "roughness":
                        # Roughness is scale-free, so on an (almost) flat curve it only measures noise.
                        y = y.where(g["amplitude_rel"] >= 0.1)
                    ax.plot(g["k"], y, color=c, ls=ls, marker="o", ms=2.5, label=f"{feature} {method.upper()}")
            ax.axvline(best_k, color="#222222", ls=":", lw=1)
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(dataset)
                ax.legend(fontsize=7, ncol=2)
            if i == len(metrics) - 1:
                ax.set_xlabel("k neighbours  (← simpler · more complex →)")
    fig.suptitle(
        "Properties of the effect curves from underfit to overfit "
        "(dotted line: best k; roughness hidden for near-flat curves)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_truth_error(scores: pd.DataFrame, fit: pd.DataFrame, path: Path) -> None:
    d = scores[scores["truth_error"].notna()]
    dataset = d["dataset"].iloc[0]
    best_k = int(fit[(fit["dataset"] == dataset) & (fit["level"] == "fit")]["k"].iloc[0])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for c, feature in zip(["#3B75AF", "#E1812C", "#55A868"], d["feature"].unique(), strict=False):
        for method, ls in [("pdp", "-"), ("ale", "--")]:
            g = d[(d["feature"] == feature) & (d["method"] == method)].sort_values("k")
            ax.plot(
                g["k"], g["truth_error_rel"], color=c, ls=ls, marker="o", ms=2.5, label=f"{feature} {method.upper()}"
            )
    ax.axvline(best_k, color="#222222", ls=":", lw=1)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("k neighbours  (← simpler · more complex →)")
    ax.set_ylabel("distance to true effect / std(y)")
    ax.set_title(f"{dataset}: how wrong is the explanation?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_fit, all_scores, all_curves, all_ice = [], [], [], []
    for loader, features, ice_feature, labels in DATASETS:
        dataset = loader()
        X_train, X_test, y_train, y_test = split(dataset, seed=SEED)
        n_train = len(X_train)
        k_under = int(round(0.1 * n_train))
        # Candidate k must stay below the size of a CV training fold (80 % of the training set).
        ks = sorted({k for k in [*K_GRID, k_under] if k <= 0.8 * n_train})
        cv = select_k(X_train, y_train, ks, seed=SEED)
        levels = fit_levels(n_train, cv)
        print(f"{dataset.name}: n_train={n_train}, levels={levels}")

        scores, curves = evaluate(
            dataset,
            features,
            get_models(ks),
            effects=[PartialDependence(), AccumulatedLocalEffects()],
            properties=[Amplitude(), Roughness()],
            n_refits=N_REFITS,
            seed=SEED,
        )
        scores["k"] = scores["model"].map(k_of)
        std_y = float(y_train.std())
        for col in ["amplitude", "instability", "truth_error"]:
            if col in scores:
                scores[f"{col}_rel"] = scores[col] / std_y
        level_of = {k: level for level, k in levels.items()}
        scores["level"] = scores["k"].map(level_of).fillna("")

        fit = scores.drop_duplicates("model")[["dataset", "k", "train_r2", "test_r2", "level"]].merge(cv, on="k")
        all_fit.append(fit)
        all_scores.append(scores)
        all_curves.append(curves)

        # ICE: one feature, 60 test rows, the three fit levels.
        rows = X_test.sample(N_ICE, random_state=SEED)
        for level, k in levels.items():
            model = knn(k).fit(X_train, y_train)
            ice = IndividualConditionalExpectation().explain(model, rows, ice_feature)
            all_ice.append(ice.assign(dataset=dataset.name, feature=ice_feature, level=level, k=k))
        ice_df = pd.concat(all_ice[-3:], ignore_index=True)

        plot_effects(
            curves, levels, dataset.true_effects, labels, dataset.name, RESULTS / f"effects_{dataset.name}.png"
        )
        plot_ice(ice_df, levels, labels[ice_feature], dataset.name, RESULTS / f"ice_{dataset.name}.png")

    fit = pd.concat(all_fit, ignore_index=True)
    scores = pd.concat(all_scores, ignore_index=True)
    fit.to_csv(RESULTS / "fit.csv", index=False)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    pd.concat(all_curves, ignore_index=True).to_csv(RESULTS / "curves.csv", index=False)
    pd.concat(all_ice, ignore_index=True).to_csv(RESULTS / "ice.csv", index=False)
    plot_fit(fit, RESULTS / "fit_curves.png")
    plot_properties(scores, fit, RESULTS / "properties.png")
    plot_truth_error(scores, fit, RESULTS / "truth_error.png")

    summary_cols = [
        "dataset",
        "level",
        "k",
        "train_r2",
        "test_r2",
        "feature",
        "method",
        "amplitude_rel",
        "roughness",
        "instability_rel",
        "truth_error_rel",
    ]
    summary = scores[scores["level"] != ""][summary_cols].sort_values(
        ["dataset", "feature", "method", "k"], ascending=[True, True, True, False]
    )
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
