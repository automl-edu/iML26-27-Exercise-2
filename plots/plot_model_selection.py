"""Plot train and validation log loss against alpha for every dataset.

Needs ``results/cv_scores.csv`` from ``scripts/select_models.py``.

Usage::

    uv run python plots/plot_model_selection.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import log_loss

from iml_feature_effects import load_german_credit, load_heart_failure, load_parole_violators

RESULTS = Path("results")


def main() -> None:
    datasets = [load_parole_violators(), load_heart_failure(), load_german_credit()]
    cv = pd.read_csv(RESULTS / "cv_scores.csv")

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

    # constant-model baseline per dataset
    baselines = {ds.name: log_loss(ds.y, np.full(len(ds.y), ds.y.mean())) for ds in datasets}
    for name, ax in grid.axes_dict.items():
        ax.axhline(baselines[name], ls="--", c="grey")

    path = RESULTS / "model_selection.png"
    grid.savefig(path, dpi=200)
    plt.close(grid.figure)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
