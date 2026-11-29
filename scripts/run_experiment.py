"""Fit all models, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from iml_feature_effects import PartialDependence, IndividualEffects, AccumulatedLocalEffects, Roughness, evaluate, get_models, load_california_housing, load_us_crime, load_supreme_court_decisions, NormalizedTotalVariation, NonMonotonicity, NormalizedICESpread

RESULTS = Path("results")
SEED = 0

def plot_curves(curves: pd.DataFrame, dataset: str, out_dir: Path) -> None:
  """One separate figure per feature, one column per model."""
  data = curves[curves["dataset"] == dataset]
  features = data["feature"].unique()
  models = data["model"].unique()

  styles = {
      "ice": {
          "color": "gray",
          "alpha": 0.25,
          "linewidth": 0.8,
          "linestyle": "-",
          "zorder": 1,
      },
      "pdp": {
          "color": "tab:blue",
          "alpha": 1.0,
          "linewidth": 2.2,
          "linestyle": "-",
          "zorder": 3,
      },
      "ale": {
          "color": "tab:orange",
          "alpha": 1.0,
          "linewidth": 2.2,
          "linestyle": "--",
          "zorder": 4,
      },
  }

  for feature in features:
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4 * len(models), 3.6),
        squeeze=False,
    )

    for col, model in enumerate(models):
      ax = axes[0][col]
      sub = data[(data["feature"] == feature) & (data["model"] == model)]

      for eff_name, eff_df in sub.groupby("method", sort=False):
        style = styles.get(eff_name, {"linewidth": 2.2, "zorder": 2})
        instance_ids = eff_df.groupby("value", sort=False).cumcount()

        for idx, (_, curve) in enumerate(
            eff_df.groupby(instance_ids, sort=False)
        ):
          ax.plot(
              curve["value"],
              curve["effect"],
              label=str(eff_name).upper() if idx == 0 else None,
              **style,
          )

      ax.set_title(model)
      if col == 0:
        ax.set_ylabel("centered effect")
      ax.set_xlabel(feature)

    axes[0][0].legend()
    fig.suptitle(f"{dataset} – {feature}")
    fig.tight_layout()
    fig.savefig(
        out_dir / f"effects_{dataset}_{feature}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    effects = [
        PartialDependence(),
        IndividualEffects(max_samples=50, random_state=SEED),
        AccumulatedLocalEffects(),
    ]
    datasets = [
        (load_california_housing(), ["housing_median_age", "median_income", "households"]),
        (load_us_crime(), ["PersPerFam", "population", "medIncome", "PctUnemployed"]),
        (load_supreme_court_decisions(), ["Unanimous_1", "Liberal_1", "Unconstitutional_1"]),
    ]

    all_scores = []
    all_curves = []

    for eff in effects:
        scores, curves = evaluate(
            datasets=datasets,
            models=get_models(seed=SEED),
            effect=eff,
            properties=[Roughness(), NormalizedTotalVariation(), NonMonotonicity(), NormalizedICESpread()],
            seed=SEED,
        )
        scores["method"] = eff.name
        curves["method"] = eff.name
        all_scores.append(scores)
        all_curves.append(curves)

    scores = pd.concat(all_scores, ignore_index=True)
    curves = pd.concat(all_curves, ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    for dataset in curves["dataset"].unique():
      plot_curves(curves, dataset, RESULTS)
    print(scores.to_string(index=False))

if __name__ == "__main__":
    main()