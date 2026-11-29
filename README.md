# iML Exercise 2 · Feature effects across neural-network fits

*Team Name: The Interpreters*

*Team Members: AjayRaj Kannothpathikkandi, Namitha Santhosh*

We ask whether an explanation changes when its model moves from underfitting to overfitting. Fashion-MNIST and MNIST use the same 2D CNN setup, so we can compare clothing regions and handwritten strokes directly. Concrete Compressive Strength adds a tabular regression task with a feature effect that is easy to interpret: curing age.

## Experiments

| Dataset | Model and evaluation | Feature effects |
|---|---|---|
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | CNN classifier. Three seeds, each with 800 training and 200 validation images. The runs share 1,000 test images. | True-class probability change under gray and black patch masks. |
| [MNIST](https://bottou.org/papers/lecun-98h) | The same CNN architectures, sample sizes, and evaluation protocol. | The same masking method on a different recognition task. |
| [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | Fully connected regressors. Five train/validation splits share a 210-row test set. | Partial dependence, individual conditional expectation, and accumulated local effects for curing age and water content. |

The underfit CNN has one convolution block and trains for two epochs. Its test accuracy is near 10% on both image datasets. The larger CNN trains for 80 epochs. We compare the checkpoint with the lowest validation cross-entropy to the final checkpoint from that same run. For Concrete, we compare a linear network with the best-validation and final checkpoints of a larger nonlinear network.

## Findings

| Dataset | Best → final validation error | What happened to the explanation |
|---|---:|---|
| Fashion-MNIST | 0.557 → 0.710 cross-entropy | Occlusion maps still averaged 0.89 cosine similarity. Two of three runs showed lower training loss and higher validation loss. |
| MNIST | 0.192 → 0.211 cross-entropy | Occlusion maps averaged 0.98 cosine similarity. Mean test loss changed little. |
| Concrete | 4.83 → 5.15 MPa RMSE | The day 3 to day 28 gain was 18.9 MPa at the best checkpoint and 19.7 MPa at the final checkpoint. The underfit model showed only 2.7 MPa. |

The image analysis uses the same 120 class-balanced test images in each run. One shirt was classified as a pullover by both Fashion-MNIST checkpoints, with 99.4% confidence at the final checkpoint. Stable maps can therefore accompany a shared mistake. In Concrete, the underfit curve could lead a reader to underestimate early strength gains. These effects describe the fitted models under the chosen perturbations.

## Reproduce the results

Run from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python scripts/run_experiment.py
```

The repository includes the [dataset files and credits](data/README.md) and the [computed results](results/README.md). The runner downloads any missing dataset files to `data/`. A full CPU run takes several minutes. The runner writes the CNN checkpoints, metrics, and occlusion maps to `results/images/`, and the Concrete curves and metrics to `results/concrete/`. To rerun one dataset, add `--datasets FashionMNIST`, `--datasets MNIST`, or `--datasets concrete`. To regenerate image explanations from existing checkpoints, add `--reuse-checkpoints`.

The report embeds its figures. Its CSV links open the results included in this repository.

## Repository structure

```text
iml_feature_effects/
  data.py           # Public dataset cache and split logic
  models.py         # CNNs and fully connected regressors
  effects.py        # Patch occlusion, PDP, ICE, and ALE
  evaluate.py       # Concrete training and evaluation
  image_study.py    # CNN training and checkpoint evaluation
  image_analysis.py # Occlusion comparisons and figures
scripts/            # Run the three experiments
tests/              # Offline smoke tests
presentation/       # Presentation PDF and detailed report
data/               # Local dataset cache
results/            # Generated outputs
```

## AI statement

We used OpenAI Codex to help implement and simplify the experiment code, run reproducibility checks, and draft the README. The reported figures and metrics come from the executed experiments and are reproducible with the commands above.
