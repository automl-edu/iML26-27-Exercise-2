# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit

**Do feature effect plots still tell the truth about the data when the model is too simple or too
complex?** We fit k-nearest-neighbour (k-NN) models from strongly underfit to overfit on three datasets
and compare their partial dependence (PDP), individual conditional expectation (ICE) and accumulated local
effects (ALE) plots, against each other and, on synthetic data, against the true effect.

> **Result in one sentence:** an **underfit** model gives smooth, stable and confident explanations that
> are **wrong**: they shrink effects and erase real patterns such as the rush hours in bike rentals. An
> **overfit** model gives explanations that look **plausible on average** (PDP) but are **noisy and
> unstable** in local methods (ALE, ICE), and invent effects for features that do nothing. The model with
> the best test score does not automatically give the most faithful explanation.

---

## 1. Datasets

| Dataset                                                   |   Rows | Target                                             | Features we explain                       | Why it is interesting                                                                             |
| --------------------------------------------------------- | -----: | -------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **Bike Sharing** (OpenML 42712; Fanaee-T & Gama, 2014)    | 17 379 | bikes rented per hour                              | hour, temperature, humidity               | Effects everyone can check by intuition: morning and evening rush hours, nice weather             |
| **California Housing** (scikit-learn; Pace & Barry, 1997) | 20 640 | median house value (100 k USD)                     | median income, house age, latitude        | Strongly correlated features (latitude/longitude, rooms/bedrooms), where PDP and ALE can disagree |
| **Friedman #1** (synthetic; Friedman, 1991)               |  3 000 | `10 sin(πx1x2) + 20(x3−0.5)² + 10x4 + 5x5 + noise` | x3 (U-shape), x4 (linear), x7 (no effect) | The true effect is known, so we can measure how **wrong** an explanation is                       |

For Bike Sharing, the models use 5 features: hour, working day, temperature, humidity and year
(`BIKE_FEATURES` in [`data.py`](iml_feature_effects/data.py)). k-NN weighs every standardized feature
equally, so with all 16 one-hot and calendar columns the best k-NN only reaches a test R² of about 0.63,
with these 5 about 0.85.

## 2. Models from underfit to overfit

We use **one model class with one interpretable knob**: k-NN regression on standardized features. A
prediction is the average target of the k most similar training rows.

- **Large k** averages over a big part of the data, so predictions are pulled towards the global mean
  (high bias).
- **k = 1** copies the single nearest training row, noise included (high variance).
- k-NN has roughly n / k effective parameters (Hastie et al., 2009, Sec. 2.3.2 and 7.6), so k sets the
  capacity relative to the amount of data directly.

The three models we explain on each dataset:

| Level        | How chosen                            | Bike Sharing                      | California Housing     | Friedman #1           |
| ------------ | ------------------------------------- | --------------------------------- | ---------------------- | --------------------- |
| **underfit** | k = 10 % of the training set          | k = 1303 · train 0.40 / test 0.41 | k = 1548 · 0.47 / 0.46 | k = 225 · 0.57 / 0.57 |
| **well fit** | best 5-fold CV R² on the training set | k = 8 · 0.88 / 0.85               | k = 8 · 0.78 / 0.70    | k = 8 · 0.81 / 0.76   |
| **overfit**  | k = 1                                 | k = 1 · 0.97 / 0.77               | k = 1 · 1.00 / 0.53    | k = 1 · 1.00 / 0.56   |

(train R² / test R², 75/25 split, seed 0.) **Why each level:** the underfit models score low on train
_and_ test data, so they lack capacity, not data. The overfit models reach (almost) perfect train R² but
lose 0.08–0.20 test R² against the well-fit model: they memorise the training rows. (Bike Sharing k = 1
stays below 1.0 on train data because some rows share all 5 feature values but have different counts.)
The validation curves show the whole range:

![Train, cross-validated and test R² against k](results/fit_curves.png)

## 3. Explanations and what we measure about them

| Method  | Question it answers                                                                                                                        | Reference              |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------- |
| **PDP** | Set the feature to a value for _every_ row: how does the _average_ prediction change?                                                      | Friedman, 2001         |
| **ICE** | The same, one line per row: do all rows react the same way? (PDP = average of ICE)                                                         | Goldstein et al., 2015 |
| **ALE** | Only move rows a little within their own neighbourhood of the feature: avoids impossible feature combinations when features are correlated | Apley & Zhu, 2020      |

All effects are computed on the same 300 test rows; curves are centered (mean 0), so only the shape
matters. For every curve we measure ([`effects.py`](iml_feature_effects/effects.py)):

- **Amplitude**: range of the curve, divided by the standard deviation of the target. _How much does the
  feature seem to matter?_
- **Roughness**: mean change in slope between grid segments (scale-free, 0 = straight line). _Continuity:
  does the curve wiggle?_
- **Instability**: every model is refit 5 times on random 80 % subsets of the training data; the
  pointwise standard deviation of the 5 curves, averaged over the grid, divided by std(y). _Consistency:
  do refits tell the same story?_
- **Truth error** (Friedman #1 only): root mean squared distance to the true, centered effect, divided by
  std(y). _Is the explanation right?_

## 4. Results

### Underfit: smooth, stable, confident, and wrong

![Bike Sharing: PDP and ALE of the three models](results/effects_bike_sharing.png)

- **Bike Sharing:** the underfit model's hour effect is a gentle rise during the day. The **morning and
  evening rush-hour peaks (8 h and 17–18 h) disappear completely**, and the amplitude drops from 1.80 to
  0.72 std(y). Its band over refits is the narrowest of all: it is very stable, just stable around the
  wrong answer.
- **Friedman #1:** the underfit model shows only 11 % of the true U-shape of x3 (amplitude 0.11 vs. 1.00)
  and 44 % of the linear slope of x4. It has the **largest truth error** for both (0.28 and 0.33 std(y)).

![Friedman #1: effects against the true effect (dashed)](results/effects_friedman1.png)

### Overfit: the average looks fine, the details are noise

- **The PDP barely changes** between well fit and overfit (Bike Sharing hour amplitude 1.80 vs. 1.99),
  because averaging the predictions over 300 rows cancels much of the noise.
- **Local methods do not average it away.** ALE uses only the rows inside each small bin, so the overfit
  ALE becomes jagged and **2–5× less stable** than the well-fit ALE, and **5–10× less stable than the
  PDP of the same model** (e.g. Bike Sharing temperature: instability 0.122 for ALE vs. 0.013 for PDP).
  The overfit temperature ALE shows a spurious peak around 21 °C and a drop above 31 °C.
- **ICE curves** of the overfit model are a tangle of zig-zags, so it becomes impossible to see whether
  rows really react differently or the model is just noisy:

![Bike Sharing: ICE curves of the hour effect](results/ice_bike_sharing.png)

- **Effects that do not exist:** x7 in Friedman #1 has no effect at all. The overfit ALE gives it an
  amplitude of 0.38 std(y) (well fit: 0.10, underfit: 0.03), with bumps of ±1 unit of the target.

### Across the whole range of k

![Amplitude, roughness and instability from underfit to overfit](results/properties.png)

From left (underfit) to right (overfit), the amplitude mostly grows (effects stop being flattened);
roughness and instability grow steadily, and much faster for ALE (dashed) than for PDP (solid).

![Distance to the true effect on Friedman #1](results/truth_error.png)

**A surprise:** on Friedman #1 the PDP of the _overfit_ model is closer to the truth for x3 and x4 than
the PDP of the best-predicting model (0.15 vs. 0.20 and 0.11 vs. 0.17 std(y)). With 10 features, 5 of
them pure noise, averaging over 8 neighbours already blurs the effects (bias), while k = 1 has little
bias and the PDP averages its variance away. The price: rough curves, unstable refits and invented effects
for x7. So **"best test R²" and "most faithful explanation" are not the same thing.**

California Housing shows the same pattern; see `results/effects_california_housing.png` and
`results/ice_california_housing.png`.

## 5. What does that mean in reality?

- **Someone relying on an underfit model** would conclude that "hour of day matters a little and
  steadily" and plan bikes accordingly, missing the rush hours that drive demand. Because the curves are
  smooth and stable across refits, nothing warns them. **Stability is not correctness.**
- **Someone relying on an overfit model** would see plausible average trends, but ALE and ICE would
  suggest thresholds and interactions that are just noise (a "best temperature" of 21 °C, a reaction to
  x7). They might act on an effect that is not there.
- **What to do:** check the model's fit on held-out data before interpreting it (Molnar et al., 2022,
  pitfall "bad model generalization"); refit the model on other samples and only trust shapes that
  survive; and prefer averaged views (PDP) for the overall trend, but distrust fine-grained wiggles of
  local views (ALE, ICE) from a high-variance model.

## 6. Limitations

- One model class (k-NN). Its bias from averaging neighbours in many dimensions is specific; trees or
  neural networks may behave differently when they overfit.
- The truth is only known for the synthetic dataset; for real data we can only compare models with each
  other.
- One train/test split, 5 refits, 300 rows for the explanations: the numbers are estimates.
- Our properties are simple summaries; roughness, for example, is meaningless for an almost flat curve
  (hidden in the plot when the amplitude is below 0.1 std(y)).

## 7. Reproduce

```bash
uv sync --extra dev
uv run pytest                               # 12 tests, offline
uv run python scripts/run_experiment.py     # all results and plots, about 4 minutes
```

Bike Sharing and California Housing are downloaded on the first run and cached in `data/`. The plots,
`results/fit.csv`, `results/scores.csv` and `results/summary.csv` are committed; `curves.csv` and
`ice.csv` are regenerated by the script.

```
iml_feature_effects/
├── data.py        # Bike Sharing, California Housing, Friedman #1 (with its true effects)
├── models.py      # k-NN, choosing k by cross-validation, the underfit / fit / overfit levels
├── effects.py     # PDP, ICE, ALE; amplitude, roughness, instability, truth error
└── evaluate.py    # fits every model (plus 5 refits), computes R², effects and their properties
scripts/
└── run_experiment.py   # runs everything and writes results/
tests/                  # tests on synthetic data (e.g. PDP and ALE of a perfect model equal the truth)
presentation/           # presentation.pdf
```

## References

- Apley, D. W., & Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised
  learning models. _Journal of the Royal Statistical Society: Series B_, 82(4), 1059–1086.
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge.
  _Progress in Artificial Intelligence_, 2, 113–127.
- Friedman, J. H. (1991). Multivariate adaptive regression splines. _The Annals of Statistics_, 19(1),
  1–67.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. _The Annals of
  Statistics_, 29(5), 1189–1232.
- Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing
  statistical learning with plots of individual conditional expectation. _Journal of Computational and
  Graphical Statistics_, 24(1), 44–65.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). _The Elements of Statistical Learning_ (2nd ed.).
  Springer.
- Molnar, C., König, G., Herbinger, J., Freiesleben, T., Dandl, S., Scholbeck, C. A., Casalicchio, G.,
  Grosse-Wentrup, M., & Bischl, B. (2022). General pitfalls of model-agnostic interpretation methods for
  machine learning models. In _xxAI – Beyond Explainable AI_ (LNCS 13200, pp. 39–68). Springer.
- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. _Statistics & Probability Letters_,
  33(3), 291–297.

## AI statement

We used Claude Code (Claude Opus 5.5) for this exercise. We are new to machine learning, so we first used it to -
learn the concepts: underfitting vs. overfitting, cross-validation, k-nearest neighbours, PDP/ICE/ALE feature effects, and why a stable explanation is not always a correct one.

We then under Claude codes supervision wrote the code (datasets, experiment and code) and this README, and explained every part to us. We ran the experiments, which sets the threshold, checked the results, and made the presentation slides ourselves without AI. We take responsibility for the content of this repository.
