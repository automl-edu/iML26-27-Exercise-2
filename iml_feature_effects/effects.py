"""Feature effects for tabular inputs and images."""

from dataclasses import dataclass

import numpy as np
import torch


PATCH_SIZE = 6
STARTS = (0, 5, 10, 15, 20, 22)
PATCHES = [(row, col) for row in STARTS for col in STARTS]
BASELINES = {"gray": 0.0, "black": -1.0}


@dataclass
class EffectGrid:
    """Points and rows used to explain one feature on the test set."""

    label: str
    column: int
    observed: np.ndarray
    pdp_points: np.ndarray
    ale_edges: np.ndarray
    bin_index: np.ndarray


def make_effect_grid(reference, column, label):
    observed = reference[:, column]
    low, high = np.quantile(observed, [0.05, 0.95])
    measured = np.unique(observed[(observed >= low) & (observed <= high)])
    pdp_points = measured if len(measured) <= 20 else np.linspace(low, high, 65)
    edges = np.unique(np.quantile(observed, np.linspace(0, 1, 9)))
    bins = np.searchsorted(edges, observed, side="right") - 1
    bins = np.clip(bins, 0, len(edges) - 2)
    return EffectGrid(label, column, observed, pdp_points, edges, bins)


def feature_effects(predict, reference, grid):
    # ICE changes one feature in each test row. PDP averages those curves.
    changed = np.repeat(reference[None, :, :], len(grid.pdp_points), axis=0)
    changed[:, :, grid.column] = grid.pdp_points[:, None]
    ice = predict(changed.reshape(-1, reference.shape[1])).reshape(len(grid.pdp_points), -1)
    ice = ice - ice[0]

    # ALE averages the local change in each bin, then adds the changes up.
    lower, upper = reference.copy(), reference.copy()
    lower[:, grid.column] = grid.ale_edges[grid.bin_index]
    upper[:, grid.column] = grid.ale_edges[grid.bin_index + 1]
    changes = predict(upper) - predict(lower)
    n_bins = len(grid.ale_edges) - 1
    counts = np.bincount(grid.bin_index, minlength=n_bins)
    totals = np.bincount(grid.bin_index, weights=changes, minlength=n_bins)
    averages = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    ale = np.r_[0.0, averages.cumsum()]
    return ice.mean(axis=1), ice, ale


def patch_mask():
    mask = torch.zeros((len(PATCHES), 1, 28, 28), dtype=torch.bool)
    for i, (row, col) in enumerate(PATCHES):
        mask[i, 0, row:row + PATCH_SIZE, col:col + PATCH_SIZE] = True
    return mask


@torch.inference_mode()
def occlude(model, images, labels):
    probabilities = model(images).softmax(dim=1)
    predictions = probabilities.argmax(dim=1)
    # Quantitative comparisons use the true class. Mistake figures also show the chosen class.
    targets = torch.stack((labels, predictions), dim=1)
    scores = probabilities.gather(1, targets)
    mask = patch_mask()
    effects = {}
    for name, fill in BASELINES.items():
        batches = []
        # Mask several images at a time to keep memory use low.
        for start in range(0, len(labels), 6):
            end = start + 6
            variants = torch.where(mask[None], fill, images[start:end, None])
            variants = variants.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            perturbed = model(variants).softmax(dim=1).reshape(-1, len(PATCHES), 10)
            target = targets[start:end, None].expand(-1, len(PATCHES), -1)
            masked_scores = perturbed.gather(2, target)
            batches.append(scores[start:end, None] - masked_scores)
        effects[name] = torch.cat(batches).numpy()
    return {"predictions": predictions.numpy(), "scores": scores.numpy(), **effects}


def patch_agreement(first, second):
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if min(first_norm, second_norm) <= 1e-6:
        return np.nan, np.nan
    cosine = np.dot(first, second) / (first_norm * second_norm)
    # Seven of the 36 patches make up roughly the top fifth.
    top_first = set(np.argsort(-np.abs(first), kind="stable")[:7])
    top_second = set(np.argsort(-np.abs(second), kind="stable")[:7])
    overlap = len(top_first & top_second) / len(top_first | top_second)
    return float(np.clip(cosine, -1, 1)), overlap


def occlusion_image(scores):
    # Each pixel shows the mean effect of all patches covering it.
    heat = np.zeros((28, 28))
    count = np.zeros_like(heat)
    for (row, col), score in zip(PATCHES, scores):
        rows, cols = slice(row, row + PATCH_SIZE), slice(col, col + PATCH_SIZE)
        heat[rows, cols] += score
        count[rows, cols] += 1
    return heat / count
