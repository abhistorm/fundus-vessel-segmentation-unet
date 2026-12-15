"""Classical vessel-segmentation baseline, implemented in NumPy.

Pipeline (a standard pre-deep-learning recipe):
  1. Take the green channel (vessels have their highest contrast there).
  2. Black-hat morphology: closing(green) - green, with a flat square
     structuring element. Dark structures thinner than the element
     (vessels, but also haemorrhage-like blobs and the disc rim) pop out;
     slow illumination gradients are removed.
  3. Otsu threshold per image on the black-hat response.

Erosion/dilation are implemented directly with shifted-array minima/maxima.
"""
from __future__ import annotations

import numpy as np


def _shift(img: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    out = np.full_like(img, fill)
    h, w = img.shape
    ys = slice(max(dy, 0), h + min(dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    yt = slice(max(-dy, 0), h + min(-dy, 0))
    xt = slice(max(-dx, 0), w + min(-dx, 0))
    out[ys, xs] = img[yt, xt]
    return out


def erode(img: np.ndarray, k: int = 9) -> np.ndarray:
    """Grayscale erosion with a flat k x k structuring element."""
    r = k // 2
    out = np.full_like(img, np.inf)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out = np.minimum(out, _shift(img, dy, dx, np.inf))
    return out


def dilate(img: np.ndarray, k: int = 9) -> np.ndarray:
    """Grayscale dilation with a flat k x k structuring element."""
    r = k // 2
    out = np.full_like(img, -np.inf)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out = np.maximum(out, _shift(img, dy, dx, -np.inf))
    return out


def closing(img: np.ndarray, k: int = 9) -> np.ndarray:
    return erode(dilate(img, k), k)


def blackhat(img: np.ndarray, k: int = 9) -> np.ndarray:
    """Closing minus image: response to dark thin structures."""
    return np.maximum(closing(img, k) - img, 0.0)


def otsu_threshold(values: np.ndarray, bins: int = 128) -> float:
    """Otsu's threshold from a histogram of `values`."""
    hist, edges = np.histogram(values, bins=bins)
    hist = hist.astype(np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_bg = np.cumsum(hist)
    weight_fg = np.cumsum(hist[::-1])[::-1]
    mean_bg = np.cumsum(hist * centres) / np.maximum(weight_bg, 1e-9)
    mean_fg = (np.cumsum((hist * centres)[::-1])[::-1]
               / np.maximum(weight_fg, 1e-9))
    between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    # The objective is flat across any empty gap between modes; take the
    # midpoint of the near-optimal plateau instead of its first edge.
    near_best = np.where(between >= 0.999 * between.max())[0]
    return float(centres[int(near_best[len(near_best) // 2])])


def baseline_score(image_rgb: np.ndarray, k: int = 9) -> np.ndarray:
    """Continuous vessel score for one HxWx3 image in [0, 1] (green black-hat,
    normalised to [0, 1] per image). Higher = more vessel-like."""
    green = image_rgb[:, :, 1].astype(np.float64)
    resp = blackhat(green, k)
    peak = np.percentile(resp, 99.5)
    return np.clip(resp / (peak + 1e-9), 0, 1)


def baseline_predict(image_rgb: np.ndarray, k: int = 9) -> np.ndarray:
    """Binary vessel mask via per-image Otsu on the black-hat response."""
    green = image_rgb[:, :, 1].astype(np.float64)
    resp = blackhat(green, k)
    return (resp > otsu_threshold(resp)).astype(np.float64)


def baseline_batch(X: np.ndarray, k: int = 9):
    """X: (n,3,H,W) in [0,1]. Returns (scores, preds), each (n,1,H,W)."""
    n, _, h, w = X.shape
    scores = np.empty((n, 1, h, w))
    preds = np.empty((n, 1, h, w))
    for i in range(n):
        img = X[i].transpose(1, 2, 0)
        scores[i, 0] = baseline_score(img, k)
        preds[i, 0] = baseline_predict(img, k)
    return scores, preds
