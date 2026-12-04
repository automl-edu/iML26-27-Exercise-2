**Team Hallucinators**

| Name | ID |
|---|---|
| Antony, Kevin | 3985 |
| Tajdeen, Arsha Fahima | 2174 |
| Panikkassery Sudheer Kumar, Diya | 3689 |

# IML WS 26/27 – Exercise 1: How does model fit affect feature-effect explanations?

**Task (1 bonus point):** pick 2–3 datasets, fit models from underfit to overfit (and argue
why each one is under- or overfit), then analyse how feature-effect explanations change with
fit, especially their *consistency* and *continuity*, and what that means in practice.

## How to run

```bash
# with uv (as in the template)
uv sync --extra dev
uv add scipy matplotlib joblib pandas scikit-learn   # only if not already in pyproject.toml
uv run python scripts/experiment.py   # ~4 min -> results/results.json, results/summary.csv
uv run python scripts/plots.py        # -> figures/*.png

# or with plain pip
pip install -e ".[dev]" scipy matplotlib joblib pandas scikit-learn
python scripts/experiment.py
python scripts/plots.py
```

The presentation is in `presentation/presentation.pdf`.

All datasets ship with scikit-learn, so nothing needs downloading. The seed is fixed (`SEED = 0`).

## Setup

| Dataset | Task | n | Why it is interesting |
|---|---|---|---|
| **Friedman #1** (synthetic) | regression | 1000, 10 features | We **know the true function**, `y = 10 sin(πx0x1) + 20(x2−0.5)² + 10x3 + 5x4 + ε`, ε ~ N(0,1). x5–x9 are pure noise. So we can measure whether an explanation is *right*, not just whether it is stable. |
| **Diabetes** | regression | 442, 10 features | Small and noisy real data (best test R² ≈ 0.4), so models overfit easily. |
| **Breast cancer** | binary classification | 569, 30 features | Easy, but has many strongly correlated features. |

There is a 70/30 train/test split (stratified for classification).

**Complexity ladders (underfit → overfit):**

| Family | Knob | Levels |
|---|---|---|
| Decision tree | `max_depth` | 1, 2, 3, 4, 6, 8, 12, None |
| Gradient boosting (depth 4, lr 0.3) | `n_estimators` | 1, 3, 10, 30, 100, 300, 1000, 2000 |
| kNN (standardised features) | `k` (small k = complex) | n/2, n/4, n/10, n/20, 10, 5, 2, 1 |

**Explanations:** partial dependence (PDP), individual conditional expectation (ICE), and
permutation feature importance (PFI). PDP and ICE are computed on the test set. PFI is computed on both train and test.
The scoring function is R² for regression and negative log-loss for classification.

## Step 1 – Arguing under- / overfit

![fit curves](figures/01_fit_curves.png)

For each level we report the train score, the 5-fold CV score (± standard error) on the training set, and the held-out
test score. We label the regimes with the **one-standard-error rule**: the *good* level is the least complex model whose
CV score is within one SE of the best CV score.

- **Underfit** = less complex than *good*. The train score is itself low and close to the CV/test score,
  so the model cannot even fit the data it has seen (high bias). Example: the depth-1 tree on Friedman has
  train R² 0.31.
- **Overfit** = more complex than *good*. The train score keeps rising while the CV/test score stagnates or drops,
  so the train–test gap grows (high variance). Example: on Diabetes the kNN with k=1 has train R² 1.00 but test R² −0.50.
- **Friedman gives us a hard argument:** with noise σ = 1 the best achievable R² is
  `1 − 1/Var(y) = 0.962` (dotted line). Any model with **train R² above 0.962 is provably fitting noise**.
  This applies to trees at depth ≥ 12, kNN with k=1, and boosting with ≥ 30 trees. Boosting crosses the ceiling even at its
  *good* level (train R² 0.985), so it fits some noise even at its best test score.
- On breast cancer, accuracy barely moves (0.85–0.95 across all models), but log-loss shows the overfitting clearly.
  Deep trees and k=1 output hard 0/1 probabilities and are confidently wrong (the test log-loss of an unlimited-depth tree is 3.2).

## Step 2 – What we measure on the explanations

All PDP-based numbers are divided by std(y), so they are comparable within a dataset.

| Property | Metric | Meaning |
|---|---|---|
| **Consistency** | *PDP instability*: refit the model on 10 bootstrap samples of the training data, then take the pointwise std of the PDP, averaged over the grid | Would we tell the same story with slightly different data? |
| **Consistency** | *PFI rank agreement*: mean pairwise Spearman correlation of the PFI vectors of the 10 refits | Is the feature ranking stable? |
| **Continuity** | *PDP roughness*: Σ\|second differences\| of the PDP | Is the global effect smooth? |
| **Continuity** | *ICE roughness*: the same, averaged over individual ICE curves | Is the effect for one person smooth? |
| **Correctness** (Friedman only) | RMSE between the model's PDP and the true PDP (x0, x2, x3, centred) | Is the explanation *right*? |
| **Spurious importance** (Friedman only) | share of PFI on the 5 noise features, on **train vs. test** | Does the explanation point at things that don't matter? |

## Step 3 – Results

### PDP shapes (Friedman, feature x2, true effect = parabola)
![pdp friedman](figures/02_pdp_friedman1.png)

### Metrics vs. fit (x = steps from the good fit)
![metrics](figures/04_metrics_vs_fit.png)

### Against the ground truth (Friedman)
![truth](figures/05_friedman_ground_truth.png)

### Local explanations (ICE)
![ice](figures/03_ice_friedman.png)

Other PDP panels: [`02_pdp_diabetes.png`](figures/02_pdp_diabetes.png) and [`02_pdp_breast_cancer.png`](figures/02_pdp_breast_cancer.png).
All numbers are in [`results/summary.csv`](results/summary.csv).

### Findings

1. **Underfit models give explanations that are smooth, look confident and are wrong.**
   On Friedman every underfit model shows a *flat* PDP for x2, although x2 has a strong
   U-shaped effect. PDP error vs. truth for the least complex models: 0.32 (tree), 0.32 (GBM), 0.33 (kNN), against
   0.07–0.20 at the good fit. Underfitting means the explanation **misses effects**: the model is
   simple, so the explanation is simple too.

2. **Underfit trees are *not* consistent. They are all-or-nothing.** On Diabetes the depth-1 tree
   trained on the full data splits on `s5`, so it says *BMI has no effect at all*. Of the 10 bootstrap refits,
   6 split on `bmi` instead and claim an effect of about 100 units, and 4 claim none. The PDP instability of the depth-1
   tree (0.18) is the *highest* of the whole tree ladder (good fit: 0.12). So consistency is not
   simply "more complex = less stable". For trees it is closer to U-shaped.

3. **"Good predictive fit" ≠ "all effects captured".** The tree chosen by the 1-SE rule on
   Friedman (depth 4, test R² 0.61) still has a completely flat PDP and zero PFI for x2.
   Only deeper (overfit) trees pick it up. Model selection optimises prediction, not explanation.

4. **Overfitting mostly destroys *continuity*, and above all *local* continuity.** ICE roughness rises
   steadily with complexity in every regression setting, e.g. Diabetes kNN 0.32 → 1.00 (good) → 3.67 (k=1)
   and Friedman kNN 0.24 → 1.97 → 3.16. Individual effects become step functions with jumps
   (see the ICE figure). The *PDP* stays much smoother, because averaging over the data cancels
   much of the noise.

5. **Global averaged explanations are surprisingly robust to overfitting.** On Friedman the PDP error
   keeps *decreasing* past the good fit (tree 0.20 → 0.14, kNN 0.18 → 0.13) and is flat for GBM (0.07),
   even though test R² goes down. Overfitting adds *variance*, and the PDP's average over many rows
   reduces it. Underfitting adds *bias*, and averaging cannot remove bias. So for global explanations, underfitting is the
   bigger danger.

6. **Explanations computed on training data reward overfitting.** With PFI computed on train data, the overfit kNN
   (k=1) gives **30 % of all importance to pure-noise features**. On test data the same model
   gives 8 %. For the unlimited-depth tree it is 7 % vs. 3 %. The overfit model has memorised noise,
   and a train-set explanation reports this as "importance".

7. **Feature rankings become less consistent as models overfit when the signal is weak or the features are correlated.**
   PFI rank agreement across refits for kNN drops from 0.92 → 0.74 → 0.56 (Diabetes) and
   0.96 → 0.61 → 0.29 (Breast cancer, 30 correlated features). On Friedman (strong signal) it stays
   around 0.87–0.91 at every level. With correlated features, the model is free to pick any one of a group,
   and each refit picks a different one.

8. **Boosting saturates.** After about 100 trees the training loss is already zero, so further trees change
   nothing. Predictions, explanations and all metrics stay flat ("overfit but frozen").

### What does this mean in reality?

- **Check the fit before you interpret.** An explanation explains *the model*, not the world.
  An underfit model gives a clean, stable-looking explanation that can be plain wrong: "BMI does not
  matter for diabetes progression" is an artefact of a depth-1 tree.
- **Compute importances on held-out data.** Explanations on training data of an overfit model
  attribute importance to noise. In practice: a credit model whose train-PFI says "postcode digit
  matters" may have memorised it.
- **Do not trust individual (local) explanations of overfit models.** An ICE curve or a local
  explanation for one patient can jump when a value changes slightly. Telling a person "if your BMI were
  0.01 higher, your risk would jump" is an artefact. It is also a fairness and recourse problem, because the
  actionable advice is unstable.
- **Report uncertainty.** Bootstrap the explanation (the thin lines in our plots). If the refits
  disagree (Diabetes depth-1 tree), the explanation is not a finding.
- **Selecting the best predictive model is not enough.** Our 1-SE tree on Friedman predicts reasonably
  and still completely misses the effect of x2.

## Limitations

- One train/test split and 10 bootstraps per level. The instability numbers are noisy, and the trends
  (not the single values) are what matters.
- PDP assumes independent features. On Breast cancer (strongly correlated features) the PDP extrapolates into
  unrealistic regions. ALE plots would be the fix.
- We only explain the main fitted model and its bootstrap refits. Other sources of variation (seed,
  hyperparameters other than the complexity knob) are not covered.
- The ground-truth comparison is only possible on synthetic data.

## Repository structure

```
scripts/experiment.py   data, model ladders, explanation metrics -> results/
scripts/plots.py        all figures -> figures/
presentation/           presentation.pdf
results/            results.json (all curves), summary.csv (one row per model)
figures/            plots used in README and slides
```

## AI usage

Claude (Anthropic) was used for this project. It wrote the initial code
and proposed the experimental design.

We modified the code, ran the experiments ourselves,
analysed the results,
and built the presentation slides ourselves using the generated figures.
We reviewed the code and results and take responsibility for everything
in this repository.
