# iML 26/27 – Exercise 2: Feature Effects from Underfit to Overfit

## Datasets

1. Supreme Court Decisions
- binary features
- target: Media Exposure of court decisions

2. Us Crime Statistics
- many features 
- target: Violet crimes per population of 100.000

3. California Housing
- often used dataset
- target: House values

## Models

We just used the MLPs as they where given, since we think they can already depict interesting destinctions.

| Model          | Setup                                                              | Why                                         |
|----------------|--------------------------------------------------------------------|---------------------------------------------|
| `mlp_underfit` | one hidden neuron                                                  | too little capacity: low train *and* test R² |
| `mlp_fit`      | two hidden layers of 64, early stopping                            | high train and test R²                      |
| `mlp_overfit`  | two hidden layers of 256, no regularization, 10 000 epochs on only 20 training points | memorizes the 20 points: train R² ≫ test R² |

## Feature Effects

We decided to plot PDP, ALE and ICE curves for every dataset. We analysed every curve with the 4 metrics of:
- **Roughness (`roughness`):** Measures the jaggedness of an effect curve as the scale-free mean absolute change in slope between adjacent grid segments, returning `0` for straight lines and higher values for sharp bends.
- **Normalized Total Variation (`norm_total_variation`):** Quantifies vertical oscillation by dividing the total vertical path length by the curve's peak-to-peak range (`0` for flat curves, `1.0` for strictly monotonic curves, and greater than `1.0` when the curve fluctuates).
- **Non-Monotonicity (`non_monotonicity`):** Captures directional reversals in `[0, 1]` by comparing the net endpoint difference to the total vertical movement, where `0` indicates a monotonic trend and values near `1` indicate U-shapes or strong oscillations.
- **Normalized ICE Spread (`norm_ice_spread`):** Quantifies feature interaction strength in `[0, 1]` as the square root of the mean across-instance variance relative to total effect variance, ranging from `0` (parallel curves without interactions) to `1` (opposing individual effects canceling out).

## AI statement

We created this repository with help of AI-Models. The tasks where mainly repetitive code generation such as plots. All code was checked and edited by us.
We take full responsibility for and
ownership of the content of this repository.