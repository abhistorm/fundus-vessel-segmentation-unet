"""Tests for the classical baseline and the metrics. Plain asserts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline import (baseline_predict, baseline_score, blackhat, dilate,
                          erode, otsu_threshold)
from src.metrics import (dice, iou, pr_auc, precision, roc_auc, roc_curve,
                         sensitivity, specificity, summarise)


def test_erode_dilate_constant_image():
    img = np.ones((12, 12)) * 0.5
    assert np.allclose(erode(img, 5), 0.5)
    assert np.allclose(dilate(img, 5), 0.5)


def test_blackhat_responds_to_dark_line():
    img = np.ones((32, 32)) * 0.8
    img[:, 15:17] = 0.2  # dark thin line = vessel-like
    resp = blackhat(img, 9)
    assert resp[:, 15:17].mean() > 0.3
    assert resp[:, :8].mean() < 0.05


def test_otsu_separates_bimodal():
    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(0.1, 0.02, 500),
                           rng.normal(0.9, 0.02, 500)])
    thr = otsu_threshold(vals)
    assert 0.3 < thr < 0.7


def test_baseline_predict_shape_binary():
    img = np.random.default_rng(0).random((64, 64, 3))
    pred = baseline_predict(img)
    score = baseline_score(img)
    assert pred.shape == (64, 64) and set(np.unique(pred)) <= {0.0, 1.0}
    assert score.shape == (64, 64) and score.min() >= 0 and score.max() <= 1


def test_dice_iou_perfect_and_disjoint():
    y = np.zeros((10, 10))
    y[:5] = 1
    assert abs(dice(y, y) - 1.0) < 1e-6 and abs(iou(y, y) - 1.0) < 1e-6
    assert dice(1 - y, y) < 1e-6 and iou(1 - y, y) < 1e-6


def test_dice_iou_known_values():
    y = np.array([[1, 1, 0, 0]])
    pred = np.array([[1, 0, 1, 0]])  # tp=1 fp=1 fn=1
    assert abs(dice(pred, y) - 0.5) < 1e-9
    assert abs(iou(pred, y) - 1 / 3) < 1e-9


def test_sensitivity_specificity_precision_known():
    y = np.array([[1, 1, 0, 0, 0]])
    pred = np.array([[1, 0, 1, 0, 0]])  # tp1 fn1 fp1 tn2
    assert abs(sensitivity(pred, y) - 0.5) < 1e-6
    assert abs(specificity(pred, y) - 2 / 3) < 1e-9
    assert abs(precision(pred, y) - 0.5) < 1e-6


def test_roc_auc_perfect_reversed_random():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) > 0.8).astype(float)
    assert roc_auc(y + rng.normal(0, 0.01, 1000), y) > 0.99
    assert roc_auc(-y + rng.normal(0, 0.01, 1000), y) < 0.01
    assert abs(roc_auc(rng.random(5000), (rng.random(5000) > 0.5)) - 0.5) < 0.05


def test_pr_auc_perfect():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) > 0.9).astype(float)
    assert pr_auc(y + rng.normal(0, 0.01, 1000), y) > 0.99


def test_roc_curve_monotonic_endpoints():
    rng = np.random.default_rng(0)
    y = (rng.random((4, 1, 16, 16)) > 0.8).astype(float)
    scores = y + rng.normal(0, 0.3, y.shape)
    fpr, tpr = roc_curve(scores, y)
    assert np.all(np.diff(fpr) >= -1e-9) and np.all(np.diff(tpr) >= -1e-9)
    assert fpr[-1] == 1.0 and tpr[-1] == 1.0


def test_summarise_keys_and_ranges():
    rng = np.random.default_rng(0)
    y = (rng.random((4, 1, 16, 16)) > 0.85).astype(float)
    scores = np.clip(y + rng.normal(0, 0.2, y.shape), 0, 1)
    m = summarise(scores, scores > 0.5, y)
    for key in ["dice", "iou", "sensitivity", "specificity", "precision",
                "roc_auc", "pr_auc", "per_image_dice_mean"]:
        assert key in m and 0.0 <= m[key] <= 1.0
