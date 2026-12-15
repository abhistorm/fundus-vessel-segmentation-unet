"""Procedural synthetic fundus-like images with exact vessel masks.

Everything here is SYNTHETIC. No real patient images are used anywhere in
this project. The generator draws recursive, tapering, tortuous vessel trees
emerging from an optic disc over an illuminated retinal background with
lesion-like confusers (bright exudates, dark haemorrhage-like blobs), then
composites them into an RGB image. Because vessels are drawn from a known
centreline/width model, the ground-truth mask is exact by construction.
"""
from __future__ import annotations

import numpy as np


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize for a 2-D array (used for low-frequency noise)."""
    h, w = img.shape
    ys = np.linspace(0, h - 1, out_h)
    xs = np.linspace(0, w - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[np.ix_(y0, x0)] * (1 - wx) + img[np.ix_(y0, x1)] * wx
    bot = img[np.ix_(y1, x0)] * (1 - wx) + img[np.ix_(y1, x1)] * wx
    return top * (1 - wy) + bot * wy


def box_blur(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Small separable box blur over the first two axes (H, W[, C])."""
    pad = k // 2
    out = img.astype(np.float64)
    for axis in (0, 1):
        pad_width = [(0, 0)] * out.ndim
        pad_width[axis] = (pad, pad)
        padded = np.pad(out, pad_width, mode="edge")
        csum = np.cumsum(padded, axis=axis)
        csum = np.concatenate(
            [np.zeros_like(np.take(csum, [0], axis=axis)), csum], axis=axis)
        hi = [slice(None)] * out.ndim
        lo = [slice(None)] * out.ndim
        hi[axis] = slice(k, k + out.shape[axis])
        lo[axis] = slice(0, out.shape[axis])
        out = (csum[tuple(hi)] - csum[tuple(lo)]) / k
    return out


def _dilate(points: np.ndarray, radius: float) -> np.ndarray:
    """Binary dilation of a point map by a disc of the given radius."""
    r = int(np.ceil(radius))
    out = np.zeros_like(points)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx > radius * radius + 0.01:
                continue
            shifted = np.roll(np.roll(points, dy, axis=0), dx, axis=1)
            # zero the wrapped borders
            if dy > 0:
                shifted[:dy] = 0
            elif dy < 0:
                shifted[dy:] = 0
            if dx > 0:
                shifted[:, :dx] = 0
            elif dx < 0:
                shifted[:, dx:] = 0
            out = np.maximum(out, shifted)
    return out


def _grow_vessels(rng: np.random.Generator, size: int,
                  disc_yx: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Recursive vessel trees. Returns (mask, alpha) float maps in [0, 1]."""
    points: list[tuple[int, int, float]] = []
    base = rng.uniform(0, 2 * np.pi)
    n_main = int(rng.integers(4, 7))
    offsets = np.linspace(-2.6, 2.6, n_main) + rng.normal(0, 0.25, n_main)
    stack = []
    for off in offsets:
        stack.append((disc_yx[0], disc_yx[1], base + off,
                      rng.uniform(1.25, 1.85), int(rng.integers(50, 85)), 0,
                      rng.uniform(0, 2 * np.pi)))
    while stack:
        y, x, angle, width, steps, depth, phase = stack.pop()
        curvature = rng.normal(0, 0.012)
        tort_amp = rng.uniform(0.01, 0.05)
        tort_freq = rng.uniform(0.08, 0.22)
        for t in range(steps):
            if width < 0.38:
                break
            angle += curvature + tort_amp * np.sin(tort_freq * t + phase) \
                + rng.normal(0, 0.035)
            y += 0.8 * np.sin(angle)
            x += 0.8 * np.cos(angle)
            if not (-3 <= y < size + 3 and -3 <= x < size + 3):
                break
            width *= rng.uniform(0.985, 0.997)
            iy, ix = int(round(y)), int(round(x))
            if 0 <= iy < size and 0 <= ix < size:
                points.append((iy, ix, width))
            if depth < 4 and width > 0.75 and rng.random() < 0.020:
                side = 1 if rng.random() < 0.5 else -1
                stack.append((y, x, angle + side * rng.uniform(0.35, 0.95),
                              width * rng.uniform(0.52, 0.70),
                              int(steps * rng.uniform(0.45, 0.8)),
                              depth + 1, rng.uniform(0, 2 * np.pi)))
    # Stamp centreline points bucketed by width, dilating each bucket.
    alpha = np.zeros((size, size))
    for lo, hi, radius in [(1.35, 99, 1.5), (1.0, 1.35, 1.1),
                           (0.0, 1.0, 0.45)]:
        pts = np.zeros((size, size))
        for iy, ix, w in points:
            if lo <= w < hi:
                pts[iy, ix] = 1.0
        if pts.any():
            alpha = np.maximum(alpha, _dilate(pts, radius))
    mask = (alpha > 0.5).astype(np.float64)
    return mask, box_blur(alpha, 3)


def generate_fundus(rng: np.random.Generator, size: int = 64):
    """One synthetic fundus image. Returns (image HxWx3 float32 in [0,1],
    mask HxW float32 in {0,1})."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cy, cx = size / 2, size / 2
    r_norm = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (size / 2)

    # --- retinal background: base colour + illumination + vignette + noise
    base = np.array([rng.uniform(0.52, 0.72), rng.uniform(0.24, 0.38),
                     rng.uniform(0.13, 0.24)])
    gx, gy = rng.normal(0, 0.10, 2)
    illum = 1.0 + gx * (xx / size - 0.5) + gy * (yy / size - 0.5) \
        - rng.uniform(0.10, 0.30) * r_norm ** 2
    coarse = resize_bilinear(rng.normal(0, 1, (8, 8)), size, size)
    illum = illum + 0.08 * coarse / (np.abs(coarse).max() + 1e-9)
    img = base[None, None, :] * illum[:, :, None]

    # --- optic disc: bright ellipse with a brighter cup
    disc_y = cy + rng.normal(0, size * 0.16)
    disc_x = cx + rng.choice([-1, 1]) * rng.uniform(size * 0.18, size * 0.34)
    disc_r = rng.uniform(size * 0.10, size * 0.15)
    d_disc = np.sqrt(((yy - disc_y) / (disc_r * 1.15)) ** 2
                     + ((xx - disc_x) / disc_r) ** 2)
    disc_alpha = np.clip(1.5 - d_disc, 0, 1) ** 1.5
    disc_col = np.array([0.92, 0.78, 0.52]) * rng.uniform(0.85, 1.0)
    img = img * (1 - disc_alpha[:, :, None]) + disc_col * disc_alpha[:, :, None]
    cup_alpha = np.clip(1.2 - d_disc / 0.45, 0, 1) ** 2
    img = img * (1 - 0.5 * cup_alpha[:, :, None]) \
        + np.array([0.97, 0.90, 0.72]) * (0.5 * cup_alpha[:, :, None])

    # --- lesion confusers (drawn under vessels so labels stay exact)
    for _ in range(int(rng.integers(0, 6))):  # bright exudate-like blobs
        ly, lx = rng.uniform(4, size - 4, 2)
        lr = rng.uniform(1.0, 3.2)
        d = np.sqrt((yy - ly) ** 2 + (xx - lx) ** 2)
        a = np.clip(1 - d / lr, 0, 1) ** 1.5 * rng.uniform(0.5, 0.9)
        img = img * (1 - a[:, :, None]) \
            + np.array([0.95, 0.85, 0.45]) * a[:, :, None]
    for _ in range(int(rng.integers(1, 7))):  # dark haemorrhage-like blobs
        ly, lx = rng.uniform(4, size - 4, 2)
        for _ in range(int(rng.integers(2, 6))):
            oy, ox = rng.normal(0, 1.6, 2)
            lr = rng.uniform(1.2, 3.4)
            d = np.sqrt((yy - ly - oy) ** 2 + (xx - lx - ox) ** 2)
            a = np.clip(1 - d / lr, 0, 1) ** 1.2 * rng.uniform(0.55, 0.9)
            img = img * (1 - a[:, :, None]) \
                + np.array([0.38, 0.08, 0.06]) * a[:, :, None]

    # --- vessels on top
    mask, alpha = _grow_vessels(rng, size, (disc_y, disc_x))
    vessel_col = np.array([rng.uniform(0.34, 0.50), rng.uniform(0.06, 0.16),
                           rng.uniform(0.05, 0.10)])
    a = np.clip(alpha, 0, 1)[:, :, None]
    img = img * (1 - a) + vessel_col * a

    img = box_blur(img, 3)
    img = img + rng.normal(0, rng.uniform(0.010, 0.035), img.shape)
    return np.clip(img, 0, 1).astype(np.float32), mask.astype(np.float32)


def make_dataset(n: int, seed: int, size: int = 64):
    """Returns X (n,3,H,W) float32 in [0,1], Y (n,1,H,W) float32 in {0,1}."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, 3, size, size), dtype=np.float32)
    Y = np.empty((n, 1, size, size), dtype=np.float32)
    for i in range(n):
        img, mask = generate_fundus(rng, size)
        X[i] = img.transpose(2, 0, 1)
        Y[i, 0] = mask
    return X, Y


def standardise(X: np.ndarray) -> np.ndarray:
    """Per-image, per-channel standardisation (model input)."""
    mean = X.mean(axis=(2, 3), keepdims=True)
    std = X.std(axis=(2, 3), keepdims=True) + 1e-6
    return ((X - mean) / std).astype(np.float32)


def augment(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator):
    """Random flips / 90-degree rotations, applied identically to X and Y."""
    X, Y = X.copy(), Y.copy()
    for i in range(len(X)):
        k = int(rng.integers(0, 4))
        if k:
            X[i] = np.rot90(X[i], k, axes=(1, 2))
            Y[i] = np.rot90(Y[i], k, axes=(1, 2))
        if rng.random() < 0.5:
            X[i] = X[i, :, :, ::-1]
            Y[i] = Y[i, :, :, ::-1]
        if rng.random() < 0.5:
            X[i] = X[i, :, ::-1, :]
            Y[i] = Y[i, :, ::-1, :]
    return np.ascontiguousarray(X), np.ascontiguousarray(Y)
