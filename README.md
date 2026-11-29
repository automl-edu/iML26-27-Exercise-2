# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit

Amir Abid, Andrii Kozlov, Ahmed Dler

Feature effect plots (PDP, ICE, ALE) explain **the model**, not the data. If the model is underfit or
overfit, the plot describes a wrong model, and someone who trusts it learns something wrong about the
world. We train models from underfit to overfit on three datasets, look at how their explanations change,
and measure how trustworthy the explanations are.

**We aim for the 2 bonus points** with our own question (section 6): *can we see from the explanations
alone, without test labels, that a model is overfit?*

---

## 1. Datasets

We picked three small datasets where we already know roughly how the main features act, so we can check
whether an explanation tells the truth. All come from OpenML and are cached in `data/`.

| Dataset | OpenML id | Rows | Target | Features we explain | What we know |
|---|---|---|---|---|---|
| yacht | 42370 | 308 | residuary resistance of sailing yachts | Froude number (≈ speed), prismatic coefficient | resistance grows very steeply with speed |
| concrete | 44959 | 1030 | compressive strength (MPa) | age, cement, water | fast growth in the first weeks, then a plateau; more water = weaker |
| insurance | 46289 | 1338 | yearly medical charges | BMI, age | a high BMI is expensive mainly for smokers (interaction) |

Notes:

- **yacht:** the 308 rows come from only 22 hulls, and rows of the same hull differ only in speed. A random
  split puts the same hull in train and test, so we split **by hull** (a hull is identified by its 5
  geometry values). The data is almost noise-free: resistance is nearly a function of speed alone. It turned
  out that kNN and boosting **cannot overfit** here (see section 3), so yacht is our **control dataset**:
  complex models that do *not* overfit.
- **insurance:** on OpenML `age` is stored as a nominal column, we convert it back to a number.
  `sex`, `smoker` and `region` are one-hot encoded.

## 2. Models: from underfit to overfit

Three model classes, each with one complexity knob, listed from simple to complex:

| Family | Knob | Simplest | Most complex |
|---|---|---|---|
| kNN (standardized features) | number of neighbours k: 200, 50, 15, 5, 1 | k = 200 averages over most of the data, almost a constant | k = 1 memorises every training point |
| gradient boosting (trees of depth 6) | rounds: 1, 5, 20, 100, 500 | 1 round, far too little | 500 rounds fit the training data almost perfectly |
| polynomial regression | degree: 1–5 | a plain linear model | hundreds of coefficients for a few hundred points |

kNN and boosting give piecewise-constant models (their curves jump). The polynomial is a smooth model, but
it goes wild between and outside the training points.

## 3. Why each model is under- or overfit

75 % / 25 % split (by hull for yacht), seed 0. Train and test R² of the simplest model, the model with the
best test R², and the most complex model (`results/models.csv`, plot: `results/fit.png`):

| Dataset | Family | Simplest (train / test) | Best test (train / test) | Most complex (train / test) |
|---|---|---|---|---|
| yacht | kNN | k=200: 0.09 / 0.09 | k=1: 1.00 / 0.99 | k=1: 1.00 / 0.99 |
| yacht | boosting | 1: 0.19 / 0.20 | 100: 1.00 / 0.99 | 500: 1.00 / 0.99 |
| yacht | polynomial | d1: 0.66 / 0.66 | d3: 0.99 / 0.92 | d5: 1.00 / 0.90 |
| concrete | kNN | k=200: 0.38 / 0.38 | k=5: 0.82 / 0.66 | k=1: 0.99 / 0.65 |
| concrete | boosting | 1: 0.17 / 0.15 | 500: 1.00 / 0.92 | 500: 1.00 / 0.92 |
| concrete | polynomial | d1: 0.61 / 0.62 | d3: 0.93 / 0.80 | d5: 0.99 / −5315 |
| insurance | kNN | k=200: 0.47 / 0.48 | k=5: 0.85 / 0.84 | k=1: 1.00 / 0.73 |
| insurance | boosting | 1: 0.17 / 0.17 | 20: 0.90 / 0.87 | 500: 1.00 / 0.83 |
| insurance | polynomial | d1: 0.73 / 0.80 | d2: 0.83 / 0.88 | d5: 0.91 / 0.22 |

- **Underfit:** the simplest model of every family has low train *and* test R².
- **Overfit:** train R² goes to 1 while test R² stays or drops. Clear for kNN (k = 1) and polynomials on
  concrete and insurance; for the polynomial of degree 4–5 on concrete the test R² even explodes to
  −40 / −5315.
- **Boosting on concrete** only overfits mildly (gap 0.02 → 0.07), boosting is quite robust here.
- **yacht** is the exception: with almost no noise there is nothing to memorise, so even k = 1 and 500
  boosting rounds generalise (test R² 0.99). Only the polynomial overfits a little (gap 0.1).

## 4. Explanations and what we measure

**Explanations** (computed on the test set, all curves centered):

- **ICE:** for one sample, set the feature to each grid value and record the prediction.
- **PDP:** the mean of all ICE curves.
- **ALE:** split the feature into K intervals; in each interval move only the samples that really lie there
  from the lower to the upper border and accumulate the mean change. Unlike the PDP, the model is never
  asked about feature combinations that don't exist.

**Measures** (`iml_feature_effects/measures.py`). All are divided by the standard deviation of the target,
so they are comparable across datasets; **higher = less trustworthy**:

| Measure | Property | How |
|---|---|---|
| `continuity` | *similar inputs, similar explanations?* | local Lipschitz estimate of the centered ICE curves (Alvarez-Melis & Jaakkola, 2018): for each sample the largest ratio ‖ICE(x) − ICE(x′)‖ / ‖x − x′‖ over its 5 nearest neighbours in the other features |
| `pdp_spread` | consistency: *does the method add its own noise?* | PDP on 10 random background subsamples of 30 rows, mean std between the curves |
| `ale_bin_spread` | consistency | ALE with K = 5, 10, 20, 40 intervals, mean std between the curves |
| `refit_spread` | stability (Task 2) | PDP of 8 models retrained on bootstrap samples of the training data, mean std between the curves |
| `roughness` | jaggedness of a single PDP | from the template |

We center the ICE curves for `continuity` because we care about the *shape* of the effect, not about the
overall prediction level (for a linear model the measure is then exactly 0).

## 5. Results: how the explanations change with the fit

Plots: `results/effects_<dataset>.png` (PDPs of all models, light = simple, dark = complex),
`results/ice_insurance_bmi.png`, `results/pdp_vs_ale.png`, `results/refits_<dataset>.png`.

**Underfit models give smooth, stable, but wrong explanations.** kNN with k = 200 shows a straight line for
concrete age, the truth is fast growth and then a plateau. One boosting round says that age barely matters.
Someone trusting these plots would e.g. expect concrete to keep getting stronger for a year at the same rate.

**Overfit models give jagged and unstable explanations.** kNN with k = 1 and boosting with 500 rounds
produce zig-zag PDPs; the polynomials of degree 4–5 produce curves that go off by orders of magnitude at
the edges (concrete: the PDP of cement swings by up to 3000 MPa, although real strengths are below 85 MPa). Here a
user would see "effects" that are pure artefacts of the training points.

**Only well fit models match what we know** (age: growth then plateau; water: weaker concrete; speed:
steep rise). But even a well fit model can hide things:

- **insurance, interaction:** the ICE curves of boosting show a jump at BMI 30 that exists **only for
  smokers**; the PDP averages this into a small bump. And the model with the best test R² (polynomial of
  degree 2) shows a smooth curve without any jump at all. Looking only at the best model's PDP, an insurer
  would conclude that BMI has a moderate effect for everyone, which is wrong for both groups.
- **concrete, correlated features:** PDP and ALE of the same model differ for age (the ALE keeps rising
  after 100 days, the PDP flattens earlier), because the PDP evaluates mixtures that do not exist.

**The measures follow the fit** (`results/models.csv`, averaged over the explained features). For example
`continuity` on concrete grows for kNN from 0.10 (k = 200) to 1.25 (k = 1) and for the polynomial from 0
(degree 1) to 294 (degree 5). On yacht, where nothing overfits, kNN with k = 1 stays at 0.05.

## 6. Our question for 2 bonus points: can explanations reveal overfitting?

**Question.** If a model is overfit, are its explanations measurably worse? If yes, the measures from
section 4 could warn a user that a model is overfit **without test labels**, just by looking at the
explanations. Continuity, PDP spread and ALE spread only need the fitted model and feature values (here of
the test inputs), never a target; refit spread only needs the training data. So all of them could be
computed without labelled test data. We also ask a related question (C): if you retrain the same
model on slightly different data, does it tell the same story?

**Method.** For all 45 models (3 datasets × 3 families × 5 complexities) we compute the generalisation gap
(train R² − test R²) and each measure, and the Spearman rank correlation between them
(`results/task2_correlations.csv`, plot: `results/task2_gap.png`). As a baseline we also correlate the
plain complexity level (0–4) with the gap.

| Subset | n | roughness | continuity | pdp_spread | ale_bin_spread | refit_spread | complexity (baseline) |
|---|---|---|---|---|---|---|---|
| all | 45 | 0.27 | **0.79** | **0.79** | 0.71 | 0.53 | 0.62 |
| concrete + insurance | 30 | 0.43 | **0.89** | **0.88** | 0.85 | 0.71 | 0.79 |
| concrete | 15 | 0.22 | **0.92** | 0.87 | 0.80 | 0.54 | 0.87 |
| insurance | 15 | 0.62 | **0.88** | 0.83 | 0.85 | 0.68 | 0.82 |
| yacht (control) | 15 | 0.18 | 0.29 | 0.39 | 0.48 | 0.21 | 0.39 |

**Findings.**

- **Continuity and PDP spread are the best warning signs.** They correlate with the gap at 0.79 over all
  models, clearly better than just knowing how complex the model is (0.62).
- **They measure overfitting, not just complexity.** The control dataset shows it: on yacht, kNN with
  k = 1 is as complex as on the other datasets but does not overfit, and its continuity stays at 0.05
  (concrete: 1.25, insurance: 1.67).
- **Roughness of a single PDP is a weak sign (0.27).** Boosting always gives step-shaped curves, even when it
  generalises well, so jaggedness alone is misleading.
- **Retraining stability (C) is the weakest of the "good" measures (0.53).** Retrained overfit kNN models
  give fairly similar PDPs, because the PDP averages over all samples and the averaging hides the
  memorisation. Only the overfit polynomials change completely between retrainings. So in reality: *a PDP
  that is stable across retrainings does not prove that the model is not overfit.*

**What this means in reality.** If the ICE curves of very similar samples look very different, or the PDP
changes a lot when it is computed on another background sample, the model is probably overfit, and its
feature effects should not be trusted, even if there is no labelled test data at hand.

## 7. Limitations

- Correlations are over only 45 models and the measures of one model are not independent (same data).
- One split and one seed; the ranking of measures might change with other splits.
- The "truth" we compare to is domain knowledge, not a known data-generating function.
- The measures depend on choices such as 5 neighbours, 30 background rows or 8 refits.

## 8. How to reproduce

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/run_experiment.py
```

The first run downloads the three datasets from OpenML into `data/`. The experiment takes about 2 minutes
and writes all tables and plots to `results/`.

## 9. Repository structure

```
iml_feature_effects/
├── data.py        # yacht, concrete, insurance loaders (with yacht hull groups)
├── models.py      # kNN, gradient boosting and polynomial models from underfit to overfit
├── effects.py     # PDP, ICE, ALE (+ roughness from the template)
├── measures.py    # continuity, PDP spread, ALE bin spread, refit spread
└── evaluate.py    # split (by hull for yacht), fit, train/test R², all curves and measures
scripts/
└── run_experiment.py   # tables and plots in results/, Task 2 correlations
tests/
└── test_smoke.py       # offline tests (linear model gives zero measures, ALE/PDP slopes, loaders, ...)
presentation/
└── presentation.pdf
```

## AI statement

> We used Claude (Anthropic) as an assistant throughout this exercise. First, we brainstormed with it to find datasets where the true feature effects are roughly known (yacht, concrete, insurance), and discussed the setup: which model families, how to move from underfit to overfit, and which measures to use. Claude then generated the code step by step, one module at a time. We went through every file together to understand what each part does and why it is written that way. We ran the experiments ourselves and then discussed the results with Claude. It helped us check our interpretations, for example the hidden smoker interaction and why yacht does not overfit, and it confirmed most of our explanations. All design decisions and conclusions were reviewed and agreed on by the team.
> 
