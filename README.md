# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit


Models can be too simple (underfit), appropriately complex (good fit) or too complex (overfit).
Feature effect explanations (PDP, ICE, ALE) are computed from the fitted model and therefore change with it.


**Main findings**
- Underfit models yield clean but nearly flat curves, so real effects remain hidden.
- Overfit models yield unstable curves with jumps that largely reflect noise rather than structure in the data.
- Test performance changes only slightly between good fit and overfit and therefore gives little warning.


## Method

### Datasets
| Dataset | Task | Features explained | Reason for selection |
|---|---|---|---|
| Pima Diabetes | classification (diabetes yes/no) | `plas` (glucose), `mass` (BMI) | The link between glucose and diabetes is well known, so the curves can be checked against domain knowledge. |
| German Credit | classification (bad credit yes/no) | `age`, `duration` | The dataset is small, so models overfit easily; age is a sensitive feature in credit decisions. |
| California Housing | regression (median house value) | `MedInc` (income), `AveOccup` (occupancy) | Larger regression task with a strong, nonlinear income effect. |

Preprocessing: California Housing was subsampled to 8,000 of 20,640 rows. In Pima, zeros in `plas`, `pres`,
`skin`, `insu` and `mass` are physiologically impossible and were treated as missing values (median imputation).
Categorical features of German Credit were one-hot encoded. Each dataset was split once into 70 % training and
30 % test data (`random_state=42`, stratified for the classification tasks).

### Models from underfit to overfit
A decision tree and a gradient boosting model were fitted per dataset along a ladder of increasing complexity
(trees: `max_depth` in {1, 2, 3, 5, 8, 12, None}; boosting: six combinations of `n_estimators`, `max_depth` and
`learning_rate` from (5, 1, 0.05) to (300, 8, 0.3)). Three rungs of each ladder were analysed:

| Level | Selection rule | Decision tree | Gradient boosting |
|---|---|---|---|
| Underfit | simplest model | depth 1 | 5 trees, depth 1 |
| Good fit | highest test score | depth 3 (Pima), 2 (German), 8 (California) | 100 trees, depth 2 (Pima, German); 300 trees, depth 5 (California) |
| Overfit | most complex model | no depth limit | 300 trees, depth 8 |

Training and test scores of the selected models (ROC-AUC for Pima and German Credit, R² for California Housing):

| Dataset | Model | Underfit | Good fit | Overfit |
|---|---|---|---|---|
| Pima | Decision tree | 0.72 / 0.65 | 0.85 / 0.79 | 1.00 / 0.65 |
| Pima | Gradient boosting | 0.74 / 0.67 | 0.95 / 0.83 | 1.00 / 0.80 |
| German | Decision tree | 0.67 / 0.67 | 0.73 / 0.69 | 1.00 / 0.62 |
| German | Gradient boosting | 0.67 / 0.67 | 0.91 / 0.79 | 1.00 / 0.75 |
| California | Decision tree | 0.31 / 0.29 | 0.80 / 0.62 | 1.00 / 0.51 |
| California | Gradient boosting | 0.13 / 0.12 | 0.98 / 0.81 | 1.00 / 0.77 |

Underfit models show low scores on both training and test data. Overfit models reach a training score of 1.00
with a clearly lower test score. Since the good fit is selected on the test set, it can still show a
train/test gap.

### Feature effects and evaluation measures
Each fit level was retrained on five random 80 % subsets of the training data. For every explained feature,
ICE curves, the PDP and first-order ALE curves were computed and centred, so that only their shape is compared.
ICE and PDP use 300 training rows as background and 20 grid points between the 5th and 95th percentile of the
feature; ALE uses 20 quantile bins. The resulting curves were evaluated with the following measures:

| Measure | Definition |
|---|---|
| ICE heterogeneity | Mean standard deviation across the centred ICE curves. A value of 0 means all curves have the same shape. |
| PDP–ALE gap | Mean absolute difference between the seed-averaged PDP and ALE curves. |
| Seed std | Standard deviation of the PDP across the five retrained models (consistency). |
| Roughness | Total variation of the seed-averaged PDP (continuity); the number of slope sign changes is reported as well. |

## Results
Mean over 3 datasets × 2 models × 2 features (12 values per level):

| | Underfit | Good fit | Overfit |
|---|---|---|---|
| ICE heterogeneity | 0.00 | 0.14 | 0.27 |
| PDP–ALE gap | 0.007 | 0.026 | 0.047 |

- ICE heterogeneity increases with complexity in all 6 dataset/model pairs. It is exactly 0 for underfit models,
  because they are too simple to treat different instances differently.
- The PDP–ALE gap increases from underfit to good fit in 6 of 6 pairs and from good fit to overfit in 5 of 6.
- **Pima, gradient boosting, glucose:** the test AUC falls only from 0.83 to 0.80 between good fit and overfit,
  while ICE heterogeneity rises from 0.09 to 0.25 and the PDP–ALE gap from 0.02 to 0.12. The underfit curve is
  almost flat, although glucose has a clear effect in the better model.
- **German Credit, decision tree, age:** the overfit tree produces ICE curves with jumps around ages 28 and 50–55,
  while the averaged PDP remains almost flat and conceals them.

### Interpretation
An explanation is only as trustworthy as the model it is computed from. Underfit models can lead to the
conclusion that a feature is irrelevant, and overfit models to the conclusion that sharp thresholds exist where
there are none. Before relying on a curve, the train/test gap should be checked, the ICE curves should be
inspected in addition to the PDP, and PDP and ALE should be compared. Even for a well-fitted model, the curves
describe what the model has learned, not necessarily the true relationship in the data.

### Limitations
- A single train/test split, five retrainings per fit level, two features per dataset and two model families
  were used.
- The good fit is selected on the test set.
- California Housing with gradient boosting does not follow the general trend: PDP–ALE gap and roughness do not
  increase from good fit to overfit. The larger sample size is a possible explanation but was not tested.
- Seed std and roughness show mixed behaviour (increase from good fit to overfit in only 3 and 4 of 6 pairs).
  The conclusions are therefore based mainly on ICE heterogeneity and the PDP–ALE gap.

## Reproduction
Requirements: Python 3.10 or newer and an internet connection on the first run (datasets are downloaded and
cached).

```bash
uv sync --extra dev
uv run python scripts/run_experiment.py
```

Alternatively, with pip:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/run_experiment.py
```

The script must be run from the repository root. It prints the result tables and writes the plots to `figures/`
and the CSV files to `results/`. The runtime depends on the machine and may amount to several minutes.

## Repository structure
| Path | Content |
|---|---|
| `scripts/run_experiment.py` | Complete experiment: data loading, model ladders, PDP/ICE/ALE, evaluation measures, plots |
| `figures/` | `*_complexity.png` (train vs. test score), `*_effects.png` (ICE, PDP, ALE per fit level), `summary_metrics.png` |
| `results/train_test_selected_models.csv` | Training and test scores of the three selected models per dataset and model |
| `results/summary_metrics.csv` | All evaluation measures (36 rows) |
| `presentation/presentation.pdf` | Presentation slides |
| `iml_feature_effects/`, `tests/` | Template package and tests; not used by the experiment script |

The files in `results/` are the output of the script from the run reported here and are recreated when the script
is executed again.

## AI statement
> **Fill in the brackets so that this matches what was actually done. This statement is mandatory and must be
> accurate. It is written in the first person, as the course template does.**

We used Claude (Anthropic) to compare candidate datasets and select suitable ones for the analysis. Also, to compare different model types and settings and judge which were better suited to producing underfit, well-fitted and overfit models. And it was used to draft this README. We reviewed and edited the AI-generated content, and we take full responsibility for and ownership of the content of this repository.
