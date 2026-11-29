"""A simulated data-generating process (DGP) with a known ground truth for feature effects.

Real data has no ground truth for "the effect of x1". In a simulation we choose ``f_true`` and ``P(x)``
ourselves, so the true effect curves can be computed (here by Monte Carlo on a very large sample) and
compared with the effects estimated from a fitted model.

The DGP is Friedman's first benchmark function without its fifth term, with five features on [0, 1]:

    f_true(x) = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4,     y = f_true(x) + N(0, sigma^2)

- x1, x2 interact (the effect of x1 depends on x2),
- x3 has a quadratic effect, x4 a linear effect,
- x5 has no effect at all, so any non-zero effect curve of x5 is spurious.

Optionally x1 and x2 are correlated (Gaussian copula, correlation ``rho``) with uniform marginals.

The noise sd ``sigma`` defaults to 1, where about 96% of the target variance is signal. With so little
noise a smooth model that interpolates the training set barely loses test accuracy, so a noisier
setting (``sigma = 3``) is used as well, in which interpolating the noise clearly hurts.

Semi-synthetic variant (:class:`PoolSource`): the features are not drawn from the copula but taken from a
real dataset. Five real columns are assigned to the roles ``x1..x5`` and rank-transformed to (0, 1), so
the marginals match the simulation (uniform) while the dependence between the features is the real one.
The target is again ``f_true + noise``, so the true effects stay known. A :class:`SimulatedSource` and a
:class:`PoolSource` offer the same interface, so the ground-truth study treats both identically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin

from iml_feature_effects.data import Dataset

FEATURES = ["x1", "x2", "x3", "x4", "x5"]
NOISE_SD = 1.0


def f_true(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """The true regression function of the DGP.

    :param X: Features as a frame with columns ``x1..x5`` or an array with the same column order.
    :return: Noise-free target for each row.
    :rtype: np.ndarray
    """
    x = np.asarray(X, dtype=float)
    return 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3]


class TrueFunction(RegressorMixin, BaseEstimator):
    """Wraps :func:`f_true` as a (pre-fitted) estimator, so effect methods can explain the ground truth."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return f_true(X)


def sample_features(n: int, rho: float, rng: np.random.Generator) -> pd.DataFrame:
    """Draw ``n`` feature vectors with uniform marginals; x1 and x2 have copula correlation ``rho``.

    :param n: Number of rows.
    :param rho: Gaussian-copula correlation between ``x1`` and ``x2`` (0 means all features independent).
    :param rng: Random generator.
    :return: Frame with columns ``x1..x5``.
    :rtype: pd.DataFrame
    """
    z = rng.standard_normal((n, len(FEATURES)))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    return pd.DataFrame(norm.cdf(z), columns=FEATURES)


def simulate(n: int, rho: float = 0.0, seed: int = 0, noise_sd: float = NOISE_SD) -> Dataset:
    """Simulate ``n`` noisy observations from the DGP.

    :param n: Number of rows.
    :param rho: Correlation between ``x1`` and ``x2``.
    :param seed: Random seed.
    :param noise_sd: Standard deviation of the Gaussian noise added to ``f_true``.
    :return: The simulated dataset, named ``simulated_rho<rho>_noise<noise_sd>``.
    :rtype: Dataset
    """
    rng = np.random.default_rng(seed)
    X = sample_features(n, rho, rng)
    y = pd.Series(f_true(X) + noise_sd * rng.standard_normal(n), name="y")
    return Dataset(name=f"simulated_rho{rho:g}_noise{noise_sd:g}", X=X, y=y)


def rank_uniform(X: pd.DataFrame) -> pd.DataFrame:
    """Rank-transform every column to (0, 1): ``(rank - 0.5) / n``, ties get their average rank.

    This keeps the dependence between the columns (their copula) and makes every marginal uniform.

    :param X: Numeric frame.
    :return: Frame of the same shape with values in (0, 1).
    :rtype: pd.DataFrame
    """
    return (X.rank(method="average") - 0.5) / len(X)


def semi_synthetic_pool(dataset: Dataset, roles: dict[str, str]) -> pd.DataFrame:
    """Real features in the roles ``x1..x5``, rank-transformed to (0, 1).

    :param dataset: Real dataset whose features are used (its target is discarded).
    :param roles: Mapping from role (``x1``..``x5``) to a column of ``dataset.X``.
    :return: Frame with columns ``x1..x5``, one row per row of the dataset.
    :rtype: pd.DataFrame
    """
    pool = dataset.X[[roles[role] for role in FEATURES]].astype(float)
    pool.columns = FEATURES
    return rank_uniform(pool).reset_index(drop=True)


class SimulatedSource:
    """Features from the Gaussian copula of :func:`sample_features` (fully simulated data).

    :param rho: Correlation between ``x1`` and ``x2``.
    :param n_eval: Number of evaluation rows.
    """

    def __init__(self, rho: float, n_eval: int = 2000):
        self.rho = rho
        self.n_eval = n_eval

    def truth_pool(self) -> pd.DataFrame:
        """Large feature sample on which the true effects are computed."""
        return simulate(50_000, self.rho, seed=12345).X

    def train(self, n: int, seed: int, noise_sd: float) -> Dataset:
        """Training set number ``seed``."""
        return simulate(n, self.rho, seed=1000 + seed, noise_sd=noise_sd)

    def evaluation(self, noise_sd: float) -> Dataset:
        """Fixed evaluation set, independent of every training set."""
        return simulate(self.n_eval, self.rho, seed=999, noise_sd=noise_sd)


class PoolSource:
    """Features from a fixed pool of real rows (semi-synthetic data), target ``f_true + noise``.

    A fixed random subset of ``n_eval`` rows is the evaluation set. Training sets are drawn without
    replacement from the remaining rows, so training and evaluation rows never overlap. The true effects
    are computed on the whole pool. Row choice and noise use the same seed at every noise level, so two
    noise levels differ only in the scale of the noise.

    :param name: Name of the source, used in result tables.
    :param pool: Frame with columns ``x1..x5`` (see :func:`semi_synthetic_pool`).
    :param n_eval: Number of evaluation rows.
    """

    def __init__(self, name: str, pool: pd.DataFrame, n_eval: int):
        self.name = name
        self.pool = pool.reset_index(drop=True)
        self.n_eval = n_eval
        rng = np.random.default_rng(999)
        order = rng.permutation(len(self.pool))
        self.eval_rows, self.train_rows = order[:n_eval], order[n_eval:]

    def truth_pool(self) -> pd.DataFrame:
        """All rows of the pool."""
        return self.pool

    def _dataset(self, rows: np.ndarray, rng: np.random.Generator, noise_sd: float, name: str) -> Dataset:
        X = self.pool.iloc[rows].reset_index(drop=True)
        y = pd.Series(f_true(X) + noise_sd * rng.standard_normal(len(X)), name="y")
        return Dataset(name=f"{self.name}_{name}_noise{noise_sd:g}", X=X, y=y)

    def train(self, n: int, seed: int, noise_sd: float) -> Dataset:
        """Training set number ``seed``: ``n`` rows drawn without replacement from the training rows."""
        rng = np.random.default_rng(1000 + seed)
        rows = rng.choice(self.train_rows, size=n, replace=False)
        return self._dataset(rows, rng, noise_sd, f"train{seed}")

    def evaluation(self, noise_sd: float) -> Dataset:
        """The fixed evaluation rows with their own noise draw."""
        return self._dataset(self.eval_rows, np.random.default_rng(999), noise_sd, "eval")
