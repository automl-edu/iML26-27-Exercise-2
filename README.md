# Feature effects from underfit to overfit

This project compares how decision trees explain diamond prices and white wine quality as their depth changes. It uses held-out prediction performance to assess fit and repeated partial dependence plots to assess how sensitive the explanations are to the training sample.

## Data

| Dataset | Rows | Target | Feature explained |
|---|---:|---|---|
| Diamonds | 53,940 | Price in US dollars | Carat weight |
| White Wine Quality | 4,898 | Sensory quality score | Alcohol content |

The repository includes the input files at `data/diamonds.csv` and `data/winequality-white.csv`. Their sources are [ggplot2 Diamonds](https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv) and [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality). The trees use all nine Diamonds predictors and all eleven wine measurements. The Diamonds model one-hot encodes cut, color, and clarity inside each fit. A validation sensitivity check found that excluding twenty rows with a zero physical dimension from training did not change the depth ranking at the top. The main experiment retains all rows.

## Reproduce the results

From the repository root, use the checked-in `uv.lock`. The reported numbers were verified with Python 3.15.0, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, and Matplotlib 3.11.2.

```sh
uv sync --locked --python 3.15.0 --extra dev
uv run pytest
uv run python scripts/run_depth_sweep.py
uv run python scripts/run_experiment.py
uv run python scripts/audit_results.py
```

The scripts write the following files to `results/`:

| Outputs | Contents |
|---|---|
| `depth_sweep_scores.csv`, `depth_sweep_*.png` | Training and validation R² across five folds |
| `scores.csv` | Training R², held-out test R², and test MAE for the selected trees |
| `curves.csv`, `effects_*.png` | Centered partial dependence for the selected trees |
| `refit_curves.csv`, `refit_effects_*.png` | Curves for five refits at each selected depth |
| `diamonds_sensitivity.csv` | Matched-fold scores with and without zero-dimension training rows, on the same positive-dimension validation rows |
| `audit_summary.json` | Data checks, paired validation-score differences, reference-row counts, curve gaps, interval changes, and refit variability |

The audit reads the sweep and curve outputs, so run it after both experiment commands. To repeat the optional source comparison, download and extract the [Kaggle Diamonds dataset](https://www.kaggle.com/datasets/shivam2503/diamonds), then run `uv run python scripts/audit_results.py --kaggle-diamonds path/to/extracted/diamonds.csv`. It compares the data columns in row order with a small numeric tolerance and reports any extra columns.

To reproduce the original Bike Sharing starter, run `uv run python scripts/run_experiment.py --bike-sharing-example`. The first run may download the OpenML data. Its outputs go into `results/bike_sharing_example/`.

## Method and results

We reserved 25% of each dataset for final testing. On the remaining rows, we compared maximum depths of 1, 2, 4, 6, 10, and 16, plus unrestricted trees, using the same five validation folds at every depth. Depth 1 had weaker training and validation R² than more flexible trees. Depth 16 for Diamonds and depth 4 for wine had the highest mean validation R². Unrestricted trees improved training R² while losing validation R² relative to those intermediate depths.

| Dataset | Fit | Max depth | Train R² | Test R² | Test MAE |
|---|---|---:|---:|---:|---:|
| Diamonds | Underfit | 1 | 0.608 | 0.610 | $1,726 |
| Diamonds | Good fit | 16 | 0.994 | 0.970 | $337 |
| Diamonds | Overfit | Unrestricted | 1.000 | 0.964 | $360 |
| White wine | Underfit | 1 | 0.168 | 0.137 | 0.701 points |
| White wine | Good fit | 4 | 0.341 | 0.229 | 0.628 points |
| White wine | Overfit | Unrestricted | 1.000 | 0.102 | 0.515 points |

The fit labels follow R². On white wine, the unrestricted tree has lower mean absolute error, while depth 4 has lower squared error, which penalizes large misses more heavily.

## Interpreting the explanations

For each partial dependence curve, we vary one feature on the same held-out input rows, keep their other features fixed, and average the model predictions. We subtract the mean of each curve to compare shapes. For the stability check, we refit each depth five times, using four development folds per refit and holding the reference rows and feature grid fixed.

- **Diamonds.** Both deeper trees rose between 0.90 and 1.00 carat in all five refits and showed similar overall curves despite different test R². The depth-1 tree consistently reduced the relationship to a single large step. Someone pricing a diamond could overinterpret that step as an exact premium. Carat is correlated with physical dimensions, and only 10 reference diamonds weigh at least three carats, so the upper end of the curve deserves particular caution.
- **White wine.** Between about 11.59% and 11.90% alcohol, the depth-4 curve rose in four refits and was flat in one. The unrestricted curve rose in all five, while its local change between 9.0% and 9.2% flipped direction. Someone relying on this explanation has more reason to trust the broad prediction pattern than a precise local threshold. The curves describe predictions and cannot establish what changing a wine’s alcohol would do to its tasting score.

## AI statement

We used OpenAI Codex to discuss dataset selection and experiment design, implement the loaders and analysis, troubleshoot execution, and draft documentation. To check the results, we ran the existing smoke tests, verified dataset dimensions and target columns, reproduced the held-out scores, and inspected the saved curve data and plots.

The original assignment and submission instructions are in [old_readme.md](old_readme.md).
