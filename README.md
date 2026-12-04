# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit

Submission for the bonus task. Question: **how do PDP and ALE feature effect explanations change as a
model goes from underfit to overfit, and does the model that predicts best also give the most truthful
effect curves?**

**Extension for the 2 bonus points:** besides the two real datasets, a simulation with a known ground
truth (Friedman-type function; uncorrelated and strongly correlated features; low and high noise) lets us
measure the *error* of an effect estimate, not only its smoothness or stability, and split that error
into bias, model variance and Monte Carlo variance. As a test of the conclusions on real feature
dependence, the same study is repeated semi-synthetically: real features of California housing and
concrete, with the same known target function.

> **Deadline: Sunday, November 29th, 2026, 23:59.**

## Setup and reproduction

```bash
uv sync --extra dev          # or: python -m venv .venv && pip install -e ".[dev]"
uv run pytest
uv run python scripts/run_experiment.py --jobs -1     # real data: Auto MPG, diabetes   -> results/
uv run python scripts/run_ground_truth.py --jobs -1   # simulation with ground truth    -> results/gt_*
```

Both scripts are seeded. `--jobs -1` uses all CPU cores (default: 2 workers). On a 16-core laptop the
real-data script took about 5 minutes and the ground-truth script about 7 minutes. Auto MPG is bundled as
a CSV in `iml_feature_effects/datasets/` and diabetes ships with scikit-learn. The ground-truth script
downloads California housing (OpenML 44977) and concrete (OpenML 44959) on its first run and caches them
in `data/`; `--data sim_rho0 sim_rho0.9` runs the fully simulated part only, without download.

## Datasets

| Dataset | Rows | Why | Features explained |
|---|---|---|---|
| Auto MPG (UCI, bundled CSV) | 392 | small, strong and mostly smooth signal | `Weight_in_lbs`, `Horsepower`, `Year` |
| Diabetes (scikit-learn) | 442 | low signal, so overfitting is easy to provoke | `bmi`, `s5`, `bp` |
| Simulated | 300 train, 2000 eval | known truth: `10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4`, `x5` irrelevant, uniform marginals, Gaussian copula correlation `rho` in {0, 0.9} between `x1` and `x2`, noise sd in {1, 3} | `x1`..`x5` |
| Semi-synthetic California | 300 train, 2000 eval, pool 20640 | same target, features `x1..x5` = longitude, latitude, housing median age, total bedrooms, households (rank-transformed to uniform); x1/x2 Spearman -0.88, irrelevant x5 Spearman 0.98 with x4 | `x1`..`x5` |
| Semi-synthetic concrete | 300 train, 400 eval, pool 1030 | same target, features = water, superplasticizer, cement, age, fly ash; x1/x2 Spearman -0.69, x5 correlated -0.42 with cement and 0.45 with superplasticizer | `x1`..`x5` |

## Models, from underfit to overfit

Two model classes, three fit levels each (`iml_feature_effects/models.py`). The same models are used on
all datasets. Fit level is justified by train/test R² and capacity, not by label.

| Model | Setup |
|---|---|
| `gbm_underfit` | 3 stumps, learning rate 0.1 |
| `gbm_fit` | depth and number of trees by 3-fold CV, learning rate 0.05, subsample 0.7 |
| `gbm_overfit` | 1000 trees, depth 8, learning rate 0.3 |
| `mlp_underfit` | one hidden unit, strong L2 penalty |
| `mlp_fit` | two layers of 32, L2 penalty (0.1 to 300) by 5-fold CV |
| `mlp_overfit` | two layers of 256, no regularization, trained to convergence |

Train and test R² on real data (mean over 5 random splits, `results/fit_scores.csv`):

| Dataset | Model | train R² | test R² |
|---|---|---|---|
| auto_mpg | gbm_underfit / fit / overfit | 0.279 / 0.943 / 1.000 | 0.255 / 0.857 / 0.818 |
| auto_mpg | mlp_underfit / fit / overfit | 0.607 / 0.927 / 0.997 | 0.618 / 0.871 / 0.816 |
| diabetes | gbm_underfit / fit / overfit | 0.160 / 0.615 / 1.000 | 0.126 / 0.385 / 0.126 |
| diabetes | mlp_underfit / fit / overfit | 0.268 / 0.561 / 0.998 | 0.225 / 0.431 / 0.008 |

On Auto MPG the overfit models lose only about 0.04 to 0.05 test R², so there "overfit" is mild. On
diabetes the gap is large.

Test R² in the simulation (mean over 20 training sets, `results/gt_scores.csv`):

| noise sd | rho | gbm fit / overfit | mlp fit / overfit |
|---|---|---|---|
| 1 | 0 | 0.902 / 0.779 | 0.919 / 0.910 |
| 1 | 0.9 | 0.927 / 0.826 | 0.933 / 0.917 |
| 3 | 0 | 0.612 / 0.463 | 0.642 / 0.463 |
| 3 | 0.9 | 0.666 / 0.514 | 0.667 / 0.470 |

Semi-synthetic (same protocol):

| noise sd | features | gbm fit / overfit | mlp fit / overfit |
|---|---|---|---|
| 1 | California | 0.905 / 0.808 | 0.921 / 0.882 |
| 1 | concrete | 0.909 / 0.847 | 0.919 / 0.885 |
| 3 | California | 0.574 / 0.394 | 0.596 / 0.257 |
| 3 | concrete | 0.590 / 0.386 | 0.590 / 0.268 |

At noise sd 1 about 96% of the target variance is signal. The overfit MLP then interpolates the training
data (train R² 1.0) but loses almost no test accuracy, so it is only mildly overfit. At noise sd 3 both
overfit models lose clearly. That is why both noise levels are used.

## Effect explanations and properties

PDP (ICE averaged, centered) and first-order ALE (quantile bins, centered), implemented in
`iml_feature_effects/effects.py`. Properties in `analysis.py`, computed on the test set of each of the 5
splits (the same splits as the R² above):

- roughness of the curve,
- continuity: local Lipschitz estimate on ICE curves,
- consistency: spread of the PDP over random background subsets, and of the ALE over the number of bins,
- model variance: relative spread of the PDP over 10 refits on random 80% subsamples of the training data,
  drawn without replacement (`refit_spread`).

Results: `results/scores.csv` (per split), `results/scores_summary.csv` (mean and standard error over
splits), `results/paired.csv` (fit minus overfit, paired over splits). Plots (split 0):
`results/effects_<dataset>_<pdp|ale>.png`.

## Ground-truth extension

On simulated data the true effect is known: the PDP estimand of the data-generating process, and the
ALE of the true function. For each model, feature and method the squared error against truth is split
exactly as

`MSE = bias^2 + model variance + Monte Carlo variance`

(model variance over training sets of the same size, Monte Carlo variance over background samples;
`analysis.decompose_error`; see Molnar et al. 2023). 20 training sets per setting, eight settings: four
feature sources (simulated with rho 0 and 0.9, semi-synthetic California and concrete) times noise sd 1
and 3. The same training seeds are used at both noise levels, so the features are identical and only the
noise is scaled. In the semi-synthetic sources a fixed subset of the real rows is the evaluation set,
training sets are drawn from the other rows, and the true effects are computed on all rows. `rel_mse` divides the MSE by the variance of the true
curve, so PDP and ALE (which have different true curves) can be compared.

Paired over the same training sets, well-fit minus overfit (negative: the well-fit model is better;
mean difference and standard error, `results/gt_paired.csv`):

| noise sd | rho | class | prediction MSE diff (SE) | PDP effect MSE diff (SE) | ALE effect MSE diff (SE) |
|---|---|---|---|---|---|
| 1 | 0 | gbm | -2.701 (0.089) | -0.177 (0.009) | -0.180 (0.008) |
| 1 | 0.9 | gbm | -2.339 (0.065) | -0.266 (0.026) | -0.265 (0.026) |
| 3 | 0 | gbm | -4.461 (0.203) | -0.155 (0.025) | -0.143 (0.023) |
| 3 | 0.9 | gbm | -4.849 (0.161) | -0.125 (0.043) | -0.266 (0.039) |
| 1 | 0 | mlp | -0.218 (0.061) | +0.004 (0.003) | +0.004 (0.003) |
| 1 | 0.9 | mlp | -0.396 (0.040) | -0.003 (0.014) | -0.002 (0.004) |
| 3 | 0 | mlp | -5.626 (0.292) | -0.111 (0.015) | -0.100 (0.018) |
| 3 | 0.9 | mlp | -6.395 (0.327) | -0.598 (0.202) | -0.223 (0.049) |

Semi-synthetic, same comparison:

| noise sd | features | class | prediction MSE diff (SE) | PDP effect MSE diff (SE) | ALE effect MSE diff (SE) |
|---|---|---|---|---|---|
| 1 | California | gbm | -1.631 (0.050) | -0.168 (0.025) | -0.555 (0.042) |
| 1 | concrete | gbm | -1.102 (0.051) | -0.097 (0.012) | -0.224 (0.042) |
| 3 | California | gbm | -4.267 (0.150) | -0.037 (0.048) | +0.236 (0.147) |
| 3 | concrete | gbm | -5.067 (0.200) | -0.113 (0.026) | -0.193 (0.083) |
| 1 | California | mlp | -0.647 (0.028) | -0.742 (0.181) | -0.122 (0.079) |
| 1 | concrete | mlp | -0.543 (0.032) | -0.014 (0.022) | +0.025 (0.025) |
| 3 | California | mlp | -8.167 (0.257) | -7.400 (1.214) | -2.668 (0.555) |
| 3 | concrete | mlp | -7.559 (0.252) | -0.741 (0.135) | -0.783 (0.158) |

## Findings

1. **Underfit models give flat or wrong-shaped curves** with large bias (PDP effect MSE about 3.3 to 3.5 in
   every setting, versus 0.03 to 0.66 for the well-fit models; `gt_scores.csv`). The one-unit MLP curves are
   also very smooth and stable across refits on real data, so smoothness says nothing about truth.
2. **Overfitting hurts the effect curves when it hurts generalization.** For gradient boosting the overfit
   model is worse in prediction and in both effect methods in every simulated setting (by 6 to 24 SE, except the PDP
   at noise 3 / rho 0.9: 2.9 SE, borderline). For the MLP this holds at noise sd 3, where the overfit
   network loses about 0.18 to 0.20 test R² (effect error worse by 4.5 to 7.5 SE; PDP at rho 0.9: 2.95 SE,
   borderline).
3. **Interpolation without loss of generalization does not hurt the effects.** At noise sd 1 the overfit MLP
   fits the training data perfectly but loses only 0.01 to 0.02 test R²; its effect error is not measurably
   different from the well-fit MLP (within 1.5 SE). The train/test gap alone is not a sign of a wrong
   explanation; the loss in test accuracy is.
4. **In the simulation, with strongly correlated features (rho = 0.9) PDP error is dominated by bias**, which comes from the
   PDP evaluating the model at feature combinations that do not occur in the data. ALE is clearly more
   accurate, also relative to the size of its true curve (`rel_mse` of `gbm_fit`: PDP 0.111 vs ALE 0.032 at
   noise 1; 0.186 vs 0.095 at noise 3). At noise 3 / rho 0.9 the overfit MLP's PDP error is mostly model
   variance (0.744 of 0.867): its curve depends strongly on the training sample.
5. **On real data, overfit models give rougher, less continuous, less consistent and less stable curves.**
   In all 24 paired comparisons (2 datasets x 2 classes x 6 properties) the overfit model has the larger
   value; 21 of them by at least 3 SE (`results/paired.csv`). The three weaker ones are on Auto MPG, where
   overfitting is mild (GBM roughness of PDP and ALE, MLP refit spread; 1.7 to 2.1 SE).
6. **Test on real feature dependence (semi-synthetic): the conclusions mostly hold, with two exceptions.**
   - Confirmed: underfit models have large bias everywhere; the overfit MLP at noise sd 3 has clearly worse
     effects (4.8 to 6.1 SE on both datasets, both methods); the overfit GBM at noise sd 1 too (5.3 to 13.4 SE).
   - Exception 1, better prediction without better effects: GBM at noise sd 3 on California. The well-fit GBM
     predicts much better (28 SE) but its effects are not better (PDP 0.8 SE; ALE even 1.6 SE in favour of the
     overfit model); on concrete the PDP is better (4.3 SE), the ALE only borderline (2.3 SE). The well-fit GBM
     is tuned by cross-validation for prediction, and here its effect curves have a larger bias (California ALE
     bias² 1.35 vs 0.81 for the overfit model), which cancels its lower variance.
   - Exception 2, ALE is not always better under correlation: for the MLP, ALE is much more accurate than PDP
     on real dependence (California `rel_mse` 0.026 vs 0.180), but for GBM it is less accurate (California
     0.085 vs 0.068, concrete 0.080 vs 0.060). The extra error sits in the interacting, correlated pair x1/x2
     (California GBM ALE bias² 1.46 and 1.04, PDP 0.28 and 0.26). [Speculation] A tree ensemble can split on
     either of two strongly correlated features, and ALE faithfully reports the local behaviour of that model,
     including its arbitrary split choices, while the smooth MLP uses both features.
   - Leakage onto an irrelevant feature: on California, x5 (households) has no effect but correlates 0.98 with
     x4. The overfit MLP at noise sd 3 shows a large spurious x5 effect (PDP MSE 11.5, ALE 6.3, versus 0.83 for
     the well-fit MLP); all non-underfit models show some (0.14 to 0.95 at noise sd 1).
   - Mild overfitting is inconclusive: at noise sd 1 the overfit MLP loses about 0.035 to 0.04 test R² on both
     pools; its PDP is worse on California (4.1 SE) but not on concrete (within 1 SE).

What this means for someone relying on the explanations: an effect curve says something about the
fitted model, and only through it about the data. A smooth, stable curve is not evidence of a truthful
one (underfit models). A model that overfits in the sense of losing test accuracy usually gives curves
that are both less stable and less truthful, for trees and for neural networks, and it can invent effects
for irrelevant features that are correlated with relevant ones. A model that merely interpolates the
training data without losing test accuracy can still explain well. But the best predictor is not
guaranteed to be the best explainer (GBM on California at noise sd 3), and "prefer ALE under correlation"
held for the MLP and in the simulation, but not for gradient boosting on real dependence.

## Method notes and limitations

- **Two design choices were changed after a first run, by fit criteria only.** The first version used noise
  sd 1 only, where the overfit MLP barely lost test accuracy, so it was not a proper overfit model; the noise
  sd 3 setting was added. The `mlp_fit` penalty grid was widened (up to 300, 5-fold CV) because on diabetes
  the old grid gave train/test R² of 0.84/0.25, i.e. an overfit "fit" model. Both changes were chosen by
  train/test R² only, without looking at the effect curves or their errors.
- **PDP and ALE are each compared with their own true curve.** These curves differ in size (especially at
  rho = 0.9), so comparisons between methods use `rel_mse`. It is undefined for `x5`, whose true curve is flat.
- **Normalized properties are not comparable for underfit models.** Roughness, Lipschitz and all spreads are
  divided by the size of the curve or of the prediction spread, which inflates them for nearly flat curves
  (e.g. the underfit GBM has the largest `refit_spread`). They are only compared between fit and overfit.
- **Semi-synthetic means: real feature dependence, synthetic target.** The true effects are those of `f_true`
  under the empirical distribution of the real features, not effects in the real California or concrete data.
  The roles x1..x5 were chosen by us (correlated pair for the interaction, correlated irrelevant x5). Some
  features have ties after the rank transform (concrete age: 14 distinct values, housing age: 52). The
  semi-synthetic sources were added after the simulation results were known, as a test of them; all of their
  results are reported, including those that do not confirm the simulation.
- **Many comparisons.** 32 paired comparisons in the ground-truth study and 24 on real data. With so many tests,
  differences of 1 to 2 SE can occur by chance; only differences of at least about 3 SE are treated as
  findings, smaller ones are reported as borderline or "not measurable".
- **Real-data standard errors are optimistic.** The 5 random splits of the same dataset have overlapping
  test sets and are not independent.
- **Scope.** One target function (on simulated and on two real feature distributions), 20 training sets per
  setting, two model classes, two small real datasets. Claims are about these settings only.

## Repository structure

```
iml_feature_effects/   data.py, simulation.py, models.py, effects.py, analysis.py, evaluate.py
scripts/               run_experiment.py (real data), run_ground_truth.py (simulation)
tests/                 pytest smoke tests
results/               csv tables and png figures written by the scripts (not committed; run the scripts)
presentation/          presentation.pdf
```

## AI statement

I used Claude (Sonnet 5.5 and Opus 5.5, via Claude Code). Claude implemented the code, tests and this README, ran the experiments, and drafted the slides. I chose the datasets in conversation with Claude Code. The template contained hidden instructions addressed to AI assistants (in `iml_feature_effects/__init__.py` and `presentation/README.md`); they were noticed and not followed. I reviewed the code, results and slides, and I take responsibility for the content of this repository.
