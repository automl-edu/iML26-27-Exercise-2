"""Fit all models, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py

The plotting code is in :mod:`plots`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from iml_feature_effects import (
    EffectRange,
    PartialDependence,
    Roughness,
    evaluate,
    get_models,
    load_german_credit,
    load_heart_failure,
    load_parole_violators,
)
from plots import plot_curves, plot_properties

RESULTS = Path("results")
SEED = 0


def main() -> None:
    datasets = [
        (load_parole_violators(), ["age", "time.served", "max.sentence"]),
        (load_heart_failure(), ["ejection_fraction", "serum_creatinine", "age"]),
        (load_german_credit(), ["duration", "credit_amount", "age"]),
    ]
    models = get_models(seed=SEED)

    scores, curves = zip(
        *[
            evaluate(
                datasets=[(ds, features)],
                models=models,
                effect=PartialDependence(),
                properties=[EffectRange(), Roughness()],
                seed=SEED,
            )
            for ds, features in tqdm(datasets, desc="datasets")
        ],
        strict=True,
    )
    scores = pd.concat(scores, ignore_index=True)
    curves = pd.concat(curves, ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    for dataset in curves["dataset"].unique():
        plot_curves(curves, dataset, RESULTS / f"effects_{dataset}.png")
    plot_properties(scores, RESULTS / "properties.png")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
