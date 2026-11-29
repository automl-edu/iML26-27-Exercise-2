# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit

## Approach and reproducibility

We trained GAMs on PGA Tour and Red Wine Quality using five regularization strengths. We compared training and validation errors and used centered partial dependence plots to look at feature effects.
Underfit models gave almost flat curves. The best-fitting models had more stable curves. Overfit models gave unstable curves, especially at the edges.

To reproduce the experiment, run `uv sync` and `uv run python scripts/run_experiment.py` from the repo root. Results are saved in `results/`.

## AI statement

We used Codex like in Excercise 1 to impement to code that we needed to train the five GAM configurations. We decided on model type, dataset and how we need to train the model to over and underfit. Codex implemented the code. It was again especially helpful for vizualitation tasks. 
