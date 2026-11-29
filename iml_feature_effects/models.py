"""Models ranging from underfit to overfit.

Two model classes, each at three capacity levels, are fit on every dataset:

- ``gbm_*``: gradient-boosted trees. Capacity is controlled by the number of trees, tree depth and
  learning rate: few shallow trees underfit, many deep trees with a large learning rate memorize noise.
- ``mlp_*``: multilayer perceptrons. Capacity is controlled by width, L2 penalty (``alpha``) and the
  training length: a tiny, strongly penalized network underfits, a wide, unpenalized network trained
  for many epochs memorizes the training set.

The "underfit" and "overfit" levels are fixed capacity settings. The "fit" level is *tuned*: its capacity
(tree depth and number of trees by 3-fold, or the L2 penalty by 5-fold cross-validation) is chosen on
the training set, so it adapts to the amount of signal in each dataset. The MLP penalty grid reaches
strong penalties (up to 300) because on low-signal data (diabetes) weaker penalties still left a large
train/test gap. The labels are hypotheses that are
checked per dataset with train and test R^2 (see ``scripts/run_experiment.py``): underfit means low train
*and* test R^2, overfit means train R^2 at or above what the noise level allows and a lower test R^2, "fit"
means the best test R^2 with a small train/test gap.
"""

from __future__ import annotations

import warnings

from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LEVELS = ("underfit", "fit", "overfit")


class _QuietMLPRegressor(MLPRegressor):
    """:class:`MLPRegressor` that does not warn when it stops at ``max_iter`` (intended here)."""

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            return super().fit(X, y)


def _mlp(**kwargs) -> TransformedTargetRegressor:
    """An MLP with standardized inputs and target."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("mlp", _QuietMLPRegressor(**kwargs))]),
        transformer=StandardScaler(),
    )


def get_models(seed: int = 0) -> dict[str, BaseEstimator]:
    """Return unfitted models, keyed by a unique name ``<class>_<level>``.

    :param seed: Random seed passed to every model.
    :return: Mapping from model name to unfitted scikit-learn regressor.
    :rtype: dict[str, BaseEstimator]
    """
    return {
        # 3 stumps with learning rate 0.1: the prediction stays close to the mean, too little capacity.
        "gbm_underfit": GradientBoostingRegressor(n_estimators=3, max_depth=1, learning_rate=0.1, random_state=seed),
        # Depth and number of trees chosen by cross-validation (shrinkage 0.05, row subsampling 0.7).
        "gbm_fit": GridSearchCV(
            GradientBoostingRegressor(learning_rate=0.05, subsample=0.7, random_state=seed),
            {"max_depth": [1, 2, 3, 4], "n_estimators": [50, 150, 300]},
            cv=3,
        ),
        # Deep trees and a large learning rate, no subsampling: fits the training noise.
        "gbm_overfit": GradientBoostingRegressor(
            n_estimators=1000, max_depth=8, learning_rate=0.3, subsample=1.0, random_state=seed
        ),
        # One hidden unit and a very strong L2 penalty: a nearly constant function.
        "mlp_underfit": _mlp(hidden_layer_sizes=(1,), alpha=100.0, max_iter=1000, random_state=seed),
        # L2 penalty chosen by 5-fold cross-validation (two hidden layers of 32).
        "mlp_fit": GridSearchCV(
            _mlp(hidden_layer_sizes=(32, 32), max_iter=800, random_state=seed),
            {"regressor__mlp__alpha": [1e-1, 1.0, 10.0, 30.0, 100.0, 300.0]},
            cv=5,
        ),
        # Wide network, no penalty, all epochs run (tol=0 and n_iter_no_change=max_iter disable stopping).
        "mlp_overfit": _mlp(
            hidden_layer_sizes=(256, 256),
            alpha=0.0,
            max_iter=1500,
            tol=0.0,
            n_iter_no_change=1500,
            random_state=seed,
        ),
    }
