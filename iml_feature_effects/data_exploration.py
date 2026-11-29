"""Data exploration script.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from iml_feature_effects import Dataset
from iml_feature_effects import load_california_housing, load_supreme_court_decisions, load_us_crime

def show_name_information(data: Dataset) -> None:
    """Shows info of the dataset, like feature names etc."""
    print(f"Features: {data.X.columns.tolist()}")
    print(f"Target: {data.y.name} (dtype: {data.y.dtype})")


def heatmap(data: Dataset) -> None:
    """Heatmap of correlations between all features of a dataset."""
    corr = data.X.corr(method="pearson")

    if len(data.X.columns) > 20:
        corr_no_diag = corr.where(~np.eye(len(corr), dtype=bool), 0)
        high_corr_cols = corr_no_diag.columns[(corr_no_diag.abs() > 0.8).any()]
        plot_corr = corr.loc[high_corr_cols, high_corr_cols]

        if plot_corr.empty:
            print(f"{data.name}: Keine Feature-Korrelationen > 0.8 gefunden.")
            return
    else:
        plot_corr = corr

    n = len(plot_corr)
    plt.figure(figsize=(max(8, n * 0.5), max(6, n * 0.4)))
    sns.heatmap(
        plot_corr,
        annot=(n <= 20),
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )
    plt.title(f"Feature Correlations – {data.name}")
    plt.tight_layout()
    plt.show()


def main() -> None:
    datasets = [load_us_crime(), load_supreme_court_decisions(), load_california_housing()]

    for dataset in datasets:
        print(f"Dataset: {dataset.name}")
        show_name_information(dataset)
        heatmap(dataset)

if __name__ == "__main__":
    main()
