"""Effect range and roughness of the PD curves against alpha."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from iml_feature_effects.groups import fit_groups


def plot_properties(scores: pd.DataFrame, path: Path) -> None:
    """Effect range and roughness against alpha: one column per dataset, one line per feature.

    The shaded band marks the "fit" models, left of it they overfit and right of it they underfit.
    """
    datasets = scores["dataset"].unique()
    measures = ["effect_range", "roughness"]
    fig, axes = plt.subplots(len(measures), len(datasets), figsize=(4 * len(datasets), 6), sharex=True, squeeze=False)
    for column, dataset in enumerate(datasets):
        data = scores[scores["dataset"] == dataset]
        alpha = data["model"].str.removeprefix("mlp_alpha_").astype(float)
        fit = alpha[fit_groups(dataset, data["model"]) == "fit"]
        for row, measure in enumerate(measures):
            ax = axes[row][column]
            for feature, group in data.groupby("feature", sort=False):
                ax.plot(alpha[group.index], group[measure], marker=".", label=feature)
            ax.axvspan(fit.min(), fit.max(), color="grey", alpha=0.2)
            ax.set_xscale("log")
        axes[0][column].set_title(dataset)
        axes[0][column].legend(fontsize=7)
        axes[-1][column].set_xlabel("alpha")
    for row, measure in enumerate(measures):
        axes[row][0].set_ylabel(measure.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
