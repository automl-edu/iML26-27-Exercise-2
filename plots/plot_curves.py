"""PD curves of one dataset, split into underfit, fit and overfit models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iml_feature_effects.groups import fit_groups


def plot_curves(curves: pd.DataFrame, dataset: str, path: Path) -> None:
    """One row per feature, one column per fit group, one line per model."""
    data = curves[curves["dataset"] == dataset]
    features = data["feature"].unique()
    models = data["model"].unique()
    colors = dict(zip(models, plt.cm.viridis(np.linspace(0, 1, len(models))), strict=True))
    group_of = fit_groups(dataset, data["model"])
    fig, axes = plt.subplots(
        len(features), 3, figsize=(11, 3 * len(features)), sharex="row", sharey="row", squeeze=False
    )
    for row, feature in zip(axes, features, strict=True):
        for ax, group in zip(row, ["underfit", "fit", "overfit"], strict=True):
            subset = data[(data["feature"] == feature) & (group_of == group)]
            for model, curve in subset.groupby("model", sort=False):
                ax.plot(curve["value"], curve["effect"], color=colors[model], label=model.removeprefix("mlp_"))
            ax.set_title(group)
            ax.set_xlabel(feature)
        row[0].set_ylabel("centered partial dependence")
    handles = {label: line for ax in axes[0] for line, label in zip(*ax.get_legend_handles_labels(), strict=True)}
    labels = sorted(handles, key=lambda label: float(label.removeprefix("alpha_")))
    fig.legend([handles[s] for s in labels], labels, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
