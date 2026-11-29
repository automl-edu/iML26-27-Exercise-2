"""Assignment of the models to overfit, fit and underfit."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Alpha range of the "fit" models per dataset, picked by hand from results/model_selection.png.
# Smaller alphas overfit, larger ones underfit.
FIT_RANGES = {
    "parole": (6, 25),
    "heart_failure": (6, 16),
    "german_credit": (20, 35),
}


def fit_groups(dataset: str, models: pd.Series) -> pd.Series:
    """Label every model as overfit, fit or underfit using ``FIT_RANGES``."""
    low, high = FIT_RANGES[dataset]
    alpha = models.str.removeprefix("mlp_alpha_").astype(float)
    return pd.Series(np.select([alpha < low, alpha > high], ["overfit", "underfit"], "fit"), index=models.index)
