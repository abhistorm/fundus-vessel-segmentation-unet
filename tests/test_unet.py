"""Gradient checks and unit tests for the from-scratch NumPy U-Net.

All backward passes are verified against central finite differences in
float64. Biases are randomised away from zero before the full-network check
so no ReLU pre-activation sits exactly on the kink at 0.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.unet import (Adam, Conv2D, DepthwiseConv2D, GroupNorm, MaxPool2,
                      UNet, Upsample2, bce_dice_loss, sigmoid)

EPS = 1e-6


def _numeric(loss_fn, arr, idx):
    orig = arr[idx]
    arr[idx] = orig + EPS
    lp = loss_fn()
    arr[idx] = orig - EPS
    lm = loss_fn()
    arr[idx] = orig
    return (lp - lm) / (2 * EPS)


def test_conv_forward_shape():
    conv = Conv2D(3, 5, 3, np.random.default_rng(0))
    out = conv.forward(np.random.randn(2, 3, 16, 16))
    assert out.shape == (2, 5, 16, 16)


def test_conv_gradient_check():
    rng = np.random.default_rng(0)
    conv = Conv2D(3, 4, 3, rng)
    x = rng.normal(size=(2, 3, 10, 10))
    w = rng.normal(size=(2, 4, 10, 10))
    loss_fn = lambda: float(np.sum(conv.forward(x) * w))  # noqa: E731
    conv.forward(x)
    dx = conv.backward(w)
    for arr, grad, idx in [(conv.W, conv.dW, (1, 2, 0, 2)),
                           (conv.W, conv.dW, (3, 0, 2, 1)),
                           (conv.b, conv.db, (2,)),
                           (x, dx, (0, 1, 5, 5)),
                           (x, dx, (1, 2, 0, 9))]:
        assert abs(_numeric(loss_fn, arr, idx) - grad[idx]) < 1e-6


def test_pointwise_conv_gradient_check():
    rng = np.random.default_rng(1)
    conv = Conv2D(6, 4, 1, rng)
    x = rng.normal(size=(2, 6, 8, 8))
    w = rng.normal(size=(2, 4, 8, 8))
    loss_fn = lambda: float(np.sum(conv.forward(x) * w))  # noqa: E731
    conv.forward(x)
    dx = conv.backward(w)
    assert abs(_numeric(loss_fn, conv.W, (2, 5, 0, 0)) - conv.dW[2, 5, 0, 0]) < 1e-6
    assert abs(_numeric(loss_fn, x, (1, 3, 4, 4)) - dx[1, 3, 4, 4]) < 1e-6


def test_depthwise_gradient_check():
    rng = np.random.default_rng(2)
    dw = DepthwiseConv2D(5, rng)
    x = rng.normal(size=(2, 5, 9, 9))
    w = rng.normal(size=x.shape)
    loss_fn = lambda: float(np.sum(dw.forward(x) * w))  # noqa: E731
    dw.forward(x)
    dx = dw.backward(w)
    for arr, grad, idx in [(dw.W, dw.dW, (3, 0, 2)), (dw.b, dw.db, (4,)),
                           (x, dx, (0, 2, 4, 4))]:
        assert abs(_numeric(loss_fn, arr, idx) - grad[idx]) < 1e-6


def test_groupnorm_gradient_check():
    rng = np.random.default_rng(3)
    gn = GroupNorm(8)
    gn.gamma[:] = rng.normal(1, 0.3, 8)
    gn.beta[:] = rng.normal(0, 0.3, 8)
    x = rng.normal(size=(2, 8, 6, 6)) * 2 + 1
    w = rng.normal(size=x.shape)
    loss_fn = lambda: float(np.sum(gn.forward(x) * w))  # noqa: E731
    gn.forward(x)
    dx = gn.backward(w)
    assert abs(_numeric(loss_fn, gn.gamma, (3,)) - gn.dgamma[3]) < 1e-6
    assert abs(_numeric(loss_fn, gn.beta, (5,)) - gn.dbeta[5]) < 1e-6
    assert abs(_numeric(loss_fn, x, (0, 3, 2, 2)) - dx[0, 3, 2, 2]) < 1e-6


def test_groupnorm_normalises():
    gn = GroupNorm(8)
    x = np.random.default_rng(0).normal(5, 3, (2, 8, 8, 8))
    out = gn.forward(x)  # gamma=1, beta=0 at init
    grouped = out.reshape(2, 4, -1)
    assert np.allclose(grouped.mean(axis=2), 0, atol=1e-9)
    assert np.allclose(grouped.var(axis=2), 1, atol=1e-4)


def test_maxpool_forward_backward():
    pool = MaxPool2()
    x = np.array([[[[1.0, 3.0], [2.0, 0.0]]]])
    out = pool.forward(x)
    assert out.shape == (1, 1, 1, 1) and out[0, 0, 0, 0] == 3.0
    dx = pool.backward(np.ones_like(out))
    assert dx[0, 0, 0, 1] == 1.0 and dx.sum() == 1.0


def test_upsample_forward_backward():
    up = Upsample2()
    x = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    out = up.forward(x)
    assert out.shape == (1, 1, 4, 4) and out[0, 0, 0, 0] == 1.0
    assert out[0, 0, 3, 3] == 4.0
    dx = up.backward(np.ones_like(out))
    assert np.allclose(dx, 4.0)


def test_unet_output_shape_and_params():
    model = UNet(3, 8, seed=0, dtype=np.float32)
    out = model.forward(np.random.randn(2, 3, 64, 64).astype(np.float32))
    assert out.shape == (2, 1, 64, 64)
    assert model.n_params() > 1000


def test_unet_full_network_gradient_check():
    rng = np.random.default_rng(0)
    model = UNet(3, 4, seed=1)  # float64, small base for speed
    for p, _ in model.params():
        if p.ndim == 1:
            p[:] += rng.normal(0, 0.1, p.shape)  # avoid exact ReLU kinks
    x = rng.normal(size=(2, 3, 16, 16))
    y = (rng.random((2, 1, 16, 16)) > 0.85).astype(float)
    loss_fn = lambda: bce_dice_loss(model.forward(x), y)[0]  # noqa: E731
    _, d = bce_dice_loss(model.forward(x), y)
    model.backward(d)
    checked = 0
    for p, g in model.params():
        idx = np.unravel_index(rng.integers(p.size), p.shape)
        num = _numeric(loss_fn, p, idx)
        assert abs(num - g[idx]) < 1e-5 + 1e-3 * abs(num), (p.shape, idx)
        checked += 1
    assert checked == len(model.params()) >= 40


def test_sigmoid_bounds_and_midpoint():
    assert sigmoid(np.array([0.0]))[0] == 0.5
    vals = sigmoid(np.array([-30.0, 30.0]))
    assert 0 < vals[0] < 1e-6 and vals[1] > 1 - 1e-6


def test_loss_perfect_prediction_is_low():
    y = (np.random.default_rng(0).random((2, 1, 16, 16)) > 0.8).astype(float)
    logits = np.where(y > 0.5, 12.0, -12.0)
    loss, _ = bce_dice_loss(logits, y)
    assert loss < 0.01


def test_loss_gradient_sign():
    # Gradient should push logits up where y=1 and down where y=0.
    y = np.zeros((1, 1, 4, 4))
    y[0, 0, :2] = 1.0
    _, d = bce_dice_loss(np.zeros_like(y), y)
    assert d[0, 0, 0, 0] < 0 and d[0, 0, 3, 3] > 0


def test_adam_minimises_quadratic():
    p = np.array([3.0, -2.0])
    g = np.zeros_like(p)
    opt = Adam([(p, g)], lr=0.1, weight_decay=0.0)
    for _ in range(200):
        g[:] = 2 * p
        opt.step()
    assert np.allclose(p, 0, atol=0.05)
