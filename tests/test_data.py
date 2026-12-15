"""Tests for the synthetic fundus generator. Plain asserts; pytest-compatible."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (augment, box_blur, generate_fundus, make_dataset,
                      resize_bilinear, standardise)


def test_generate_shapes_and_ranges():
    rng = np.random.default_rng(0)
    img, mask = generate_fundus(rng, 64)
    assert img.shape == (64, 64, 3) and mask.shape == (64, 64)
    assert img.min() >= 0 and img.max() <= 1
    assert set(np.unique(mask)) <= {0.0, 1.0}


def test_vessel_fraction_plausible():
    _, Y = make_dataset(16, seed=5)
    frac = float(Y.mean())
    assert 0.04 < frac < 0.25, frac
    assert all(Y[i].sum() > 50 for i in range(len(Y)))  # vessels always drawn


def test_dataset_shapes():
    X, Y = make_dataset(6, seed=1)
    assert X.shape == (6, 3, 64, 64) and Y.shape == (6, 1, 64, 64)


def test_determinism_same_seed():
    X1, Y1 = make_dataset(4, seed=42)
    X2, Y2 = make_dataset(4, seed=42)
    assert np.array_equal(X1, X2) and np.array_equal(Y1, Y2)


def test_different_seeds_differ():
    X1, _ = make_dataset(4, seed=1)
    X2, _ = make_dataset(4, seed=2)
    assert not np.allclose(X1, X2)


def test_green_channel_vessels_darker():
    # Vessels should be darker than background in the green channel.
    X, Y = make_dataset(16, seed=3)
    green = X[:, 1]
    assert green[Y[:, 0] > 0.5].mean() < green[Y[:, 0] < 0.5].mean()


def test_standardise_zero_mean_unit_std():
    X, _ = make_dataset(4, seed=1)
    Xs = standardise(X)
    assert np.allclose(Xs.mean(axis=(2, 3)), 0, atol=1e-5)
    assert np.allclose(Xs.std(axis=(2, 3)), 1, atol=1e-4)


def test_augment_preserves_mask_pixel_count():
    X, Y = make_dataset(8, seed=1)
    Xa, Ya = augment(X, Y, np.random.default_rng(0))
    assert Xa.shape == X.shape and Ya.shape == Y.shape
    assert np.allclose(Ya.sum(axis=(1, 2, 3)), Y.sum(axis=(1, 2, 3)))


def test_resize_bilinear_shape_and_constant():
    out = resize_bilinear(np.ones((4, 4)) * 3.0, 16, 16)
    assert out.shape == (16, 16) and np.allclose(out, 3.0)


def test_box_blur_preserves_constant_and_shape():
    img = np.ones((10, 12, 3)) * 0.7
    out = box_blur(img, 3)
    assert out.shape == img.shape and np.allclose(out, 0.7)
