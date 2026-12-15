"""Segmentation metrics from scratch: Dice, IoU, sensitivity, specificity,
precision, ROC-AUC (Mann-Whitney with tie handling) and PR-AUC
(average-precision style step integral)."""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, y: np.ndarray):
    pred = pred.astype(bool).ravel()
    y = y.astype(bool).ravel()
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    return tp, fp, fn, tn


def dice(pred, y) -> float:
    tp, fp, fn, _ = confusion(pred, y)
    return 2 * tp / (2 * tp + fp + fn + 1e-9)


def iou(pred, y) -> float:
    tp, fp, fn, _ = confusion(pred, y)
    return tp / (tp + fp + fn + 1e-9)


def sensitivity(pred, y) -> float:
    tp, _, fn, _ = confusion(pred, y)
    return tp / (tp + fn + 1e-9)


def specificity(pred, y) -> float:
    _, fp, _, tn = confusion(pred, y)
    return tn / (tn + fp + 1e-9)


def precision(pred, y) -> float:
    tp, fp, _, _ = confusion(pred, y)
    return tp / (tp + fp + 1e-9)


def per_image_dice(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Dice per image for (n,1,H,W) arrays."""
    out = []
    for i in range(len(y)):
        out.append(dice(pred[i], y[i]))
    return np.array(out)


def roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUC via average ranks (ties handled)."""
    s = scores.ravel().astype(np.float64)
    t = y.ravel().astype(bool)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    rank_sorted = np.empty(len(s))
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        rank_sorted[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks[order] = rank_sorted
    n_pos = t.sum()
    n_neg = len(t) - n_pos
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def pr_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Area under precision-recall curve (step / average-precision form)."""
    s = scores.ravel().astype(np.float64)
    t = y.ravel().astype(bool)
    order = np.argsort(-s, kind="mergesort")
    t_sorted = t[order]
    tp = np.cumsum(t_sorted)
    fp = np.cumsum(~t_sorted)
    prec = tp / np.maximum(tp + fp, 1)
    recall = tp / t.sum()
    # AP: sum of precision at each true positive, weighted by recall step
    return float(np.sum(prec[t_sorted]) / t.sum()) if t.sum() else 0.0


def roc_curve(scores: np.ndarray, y: np.ndarray, n_points: int = 200):
    """(fpr, tpr) sampled at quantile thresholds, for plotting."""
    s = scores.ravel().astype(np.float64)
    t = y.ravel().astype(bool)
    thresholds = np.quantile(s, np.linspace(0, 1, n_points))
    thresholds = np.unique(np.concatenate([[np.inf], thresholds, [-np.inf]]))[::-1]
    order = np.argsort(-s, kind="mergesort")
    s_sorted, t_sorted = s[order], t[order]
    tp_cum = np.concatenate([[0], np.cumsum(t_sorted)])
    fp_cum = np.concatenate([[0], np.cumsum(~t_sorted)])
    idx = np.searchsorted(-s_sorted, -thresholds, side="left")
    tpr = tp_cum[idx] / t.sum()
    fpr = fp_cum[idx] / (~t).sum()
    return fpr, tpr


def pr_curve(scores: np.ndarray, y: np.ndarray, n_points: int = 200):
    """(recall, precision) sampled at quantile thresholds, for plotting."""
    s = scores.ravel().astype(np.float64)
    t = y.ravel().astype(bool)
    thresholds = np.unique(np.quantile(s, np.linspace(0, 1, n_points)))[::-1]
    order = np.argsort(-s, kind="mergesort")
    s_sorted, t_sorted = s[order], t[order]
    tp_cum = np.concatenate([[0], np.cumsum(t_sorted)])
    fp_cum = np.concatenate([[0], np.cumsum(~t_sorted)])
    idx = np.searchsorted(-s_sorted, -thresholds, side="left")
    tp, fp = tp_cum[idx], fp_cum[idx]
    prec = tp / np.maximum(tp + fp, 1)
    recall = tp / t.sum()
    return recall, prec


def summarise(scores: np.ndarray, pred: np.ndarray, y: np.ndarray) -> dict:
    """Full metric bundle for one method on a split."""
    per_img = per_image_dice(pred, y)
    return {
        "dice": round(float(dice(pred, y)), 4),
        "iou": round(float(iou(pred, y)), 4),
        "sensitivity": round(float(sensitivity(pred, y)), 4),
        "specificity": round(float(specificity(pred, y)), 4),
        "precision": round(float(precision(pred, y)), 4),
        "roc_auc": round(float(roc_auc(scores, y)), 4),
        "pr_auc": round(float(pr_auc(scores, y)), 4),
        "per_image_dice_mean": round(float(per_img.mean()), 4),
        "per_image_dice_std": round(float(per_img.std()), 4),
    }
