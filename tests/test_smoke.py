"""Small offline checks for the split, models, and explanation math."""

import numpy as np
import torch

from iml_feature_effects.data import sample_by_class, split_rows
from iml_feature_effects.effects import feature_effects, make_effect_grid, patch_agreement, patch_mask
from iml_feature_effects.models import make_cnn, make_regressor


def test_splits_keep_classes_and_duplicate_groups():
    labels = np.repeat(np.arange(10), 20)
    sample = sample_by_class(labels, 5, seed=42)
    np.testing.assert_array_equal(np.bincount(labels[sample.ravel()]), [5] * 10)
    groups = np.repeat(np.arange(20), 2)
    keep, holdout = split_rows(np.arange(len(groups)), groups, 0.2, seed=42)
    assert not set(groups[keep]).intersection(groups[holdout])


def test_network_output_shapes():
    assert make_cnn("underfit")(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    assert make_cnn("final")(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    assert make_regressor(8, "large")(torch.zeros(2, 8)).shape == (2, 1)


def test_linear_model_effects():
    rows = np.arange(1.0, 51.0).reshape(-1, 1)
    grid = make_effect_grid(rows, 0, "age")
    pdp, ice, ale = feature_effects(lambda x: 2 * x[:, 0] + 3, rows, grid)
    np.testing.assert_allclose(pdp, 2 * (grid.pdp_points - grid.pdp_points[0]))
    np.testing.assert_allclose(ice.mean(axis=1), pdp)
    np.testing.assert_allclose(ale, 2 * (grid.ale_edges - grid.ale_edges[0]))


def test_occlusion_patch_geometry_and_similarity():
    mask = patch_mask()
    assert mask.sum(dim=(1, 2, 3)).tolist() == [36] * 36
    assert mask.any(dim=0).all()
    scores = np.arange(36, dtype=float)
    assert patch_agreement(scores, scores) == (1.0, 1.0)
    assert np.isnan(patch_agreement(scores, np.zeros_like(scores))).all()
