"""A small U-Net implemented from scratch in pure NumPy.

Hand-written pieces: im2col convolution and depthwise convolution (both
forward + backward), max-pooling, nearest-neighbour upsampling, group normalisation, ReLU,
sigmoid, BCE + soft-Dice loss, and Adam. Blocks are depthwise-separable
(depthwise 3x3 + pointwise 1x1), which keeps a pure-NumPy CPU implementation
fast enough to train in minutes. No PyTorch / TensorFlow / sklearn anywhere.
Both convolution backward passes are verified against finite differences in
tests/test_unet.py.
"""
from __future__ import annotations

import numpy as np


class Conv2D:
    """2-D convolution, stride 1, zero padding = k//2 (same-size output)."""

    def __init__(self, c_in: int, c_out: int, k: int = 3,
                 rng: np.random.Generator | None = None, dtype=np.float64):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / (c_in * k * k))  # He initialisation
        self.W = (rng.normal(0, scale, (c_out, c_in, k, k))).astype(dtype)
        self.b = np.zeros(c_out, dtype=dtype)
        self.k = k
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._col = None
        self._x_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        p = self.k // 2
        xp = np.pad(x, [(0, 0), (0, 0), (p, p), (p, p)]) if p else x
        win = np.lib.stride_tricks.sliding_window_view(
            xp, (self.k, self.k), axis=(2, 3))          # N C H W k k
        col = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * self.k ** 2)
        self._col = col
        self._x_shape = x.shape
        out = col @ self.W.reshape(self.W.shape[0], -1).T + self.b
        return out.reshape(n, h, w, -1).transpose(0, 3, 1, 2)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, f, h, w = dout.shape
        _, c, _, _ = self._x_shape
        d2 = dout.transpose(0, 2, 3, 1).reshape(n * h * w, f)
        self.dW[:] = (d2.T @ self._col).reshape(self.W.shape)
        self.db[:] = d2.sum(axis=0)
        dcol = (d2 @ self.W.reshape(f, -1)).reshape(
            n, h, w, c, self.k, self.k).transpose(0, 3, 1, 2, 4, 5)
        p = self.k // 2
        dxp = np.zeros((n, c, h + 2 * p, w + 2 * p))
        for i in range(self.k):
            for j in range(self.k):
                dxp[:, :, i:i + h, j:j + w] += dcol[:, :, :, :, i, j]
        return dxp[:, :, p:p + h, p:p + w] if p else dxp

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class DepthwiseConv2D:
    """Depthwise 3x3 convolution: one spatial filter per channel."""

    def __init__(self, channels: int, rng=None, dtype=np.float64):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / 9.0)
        self.W = rng.normal(0, scale, (channels, 3, 3)).astype(dtype)
        self.b = np.zeros(channels, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._xp = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        xp = np.pad(x, [(0, 0), (0, 0), (1, 1), (1, 1)])
        self._xp = xp
        h, w = x.shape[2], x.shape[3]
        out = np.broadcast_to(self.b[None, :, None, None], x.shape).copy()
        for i in range(3):
            for j in range(3):
                out += self.W[:, i, j][None, :, None, None] * xp[:, :, i:i + h, j:j + w]
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        h, w = dout.shape[2], dout.shape[3]
        dxp = np.zeros_like(self._xp)
        for i in range(3):
            for j in range(3):
                xs = self._xp[:, :, i:i + h, j:j + w]
                self.dW[:, i, j] = np.sum(dout * xs, axis=(0, 2, 3))
                dxp[:, :, i:i + h, j:j + w] += \
                    self.W[:, i, j][None, :, None, None] * dout
        self.db[:] = dout.sum(axis=(0, 2, 3))
        return dxp[:, :, 1:1 + h, 1:1 + w]

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class GroupNorm:
    """Group normalisation over (channels-per-group, H, W), per sample."""

    def __init__(self, channels: int, groups: int = 4, dtype=np.float64):
        g = min(groups, channels)
        while channels % g:
            g -= 1
        self.channels, self.groups = channels, g
        self.gamma = np.ones(channels, dtype=dtype)
        self.beta = np.zeros(channels, dtype=dtype)
        self.dgamma = np.zeros(channels, dtype=dtype)
        self.dbeta = np.zeros(channels, dtype=dtype)
        self.eps = 1e-5

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        g = self.groups
        xr = x.reshape(n, g, -1)
        mu = xr.mean(axis=2, keepdims=True)
        var = xr.var(axis=2, keepdims=True)
        self._inv_std = 1.0 / np.sqrt(var + self.eps)      # (n, g, 1)
        xhat_r = (xr - mu) * self._inv_std
        self._xhat = xhat_r.reshape(x.shape)
        return (self.gamma[None, :, None, None] * self._xhat
                + self.beta[None, :, None, None])

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, c, h, w = dout.shape
        g = self.groups
        self.dgamma[:] = np.sum(dout * self._xhat, axis=(0, 2, 3))
        self.dbeta[:] = np.sum(dout, axis=(0, 2, 3))
        dxhat = dout * self.gamma[None, :, None, None]
        dxr = dxhat.reshape(n, g, -1)
        xhat_r = self._xhat.reshape(n, g, -1)
        m = dxr.shape[2]
        dx = (self._inv_std / m) * (
            m * dxr - dxr.sum(axis=2, keepdims=True)
            - xhat_r * np.sum(dxr * xhat_r, axis=2, keepdims=True))
        return dx.reshape(dout.shape)

    def params(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


class MaxPool2:
    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        self._shape = x.shape
        xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
        self._max = xr.max(axis=(3, 5), keepdims=True)
        self._xr = xr
        return self._max[:, :, :, 0, :, 0]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, c, h, w = self._shape
        mask = (self._xr == self._max)
        mask = mask / mask.sum(axis=(3, 5), keepdims=True)  # split ties
        dxr = mask * dout[:, :, :, None, :, None]
        return dxr.reshape(n, c, h, w)


class Upsample2:
    """Nearest-neighbour 2x upsampling."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        n, c, h, w = dout.shape
        return dout.reshape(n, c, h // 2, 2, w // 2, 2).sum(axis=(3, 5))


def relu(x):
    return np.maximum(x, 0.0)


class ConvBlock:
    """Depthwise-separable block: DW3x3 -> PW1x1 -> GroupNorm -> ReLU ->
    DW3x3 -> PW1x1 -> GroupNorm -> ReLU."""

    def __init__(self, c_in, c_out, rng, dtype=np.float64):
        self.dw1 = DepthwiseConv2D(c_in, rng, dtype)
        self.pw1 = Conv2D(c_in, c_out, 1, rng, dtype)
        self.gn1 = GroupNorm(c_out, dtype=dtype)
        self.dw2 = DepthwiseConv2D(c_out, rng, dtype)
        self.pw2 = Conv2D(c_out, c_out, 1, rng, dtype)
        self.gn2 = GroupNorm(c_out, dtype=dtype)

    def forward(self, x):
        self._m1 = self.gn1.forward(self.pw1.forward(self.dw1.forward(x)))
        self._m2 = self.gn2.forward(
            self.pw2.forward(self.dw2.forward(relu(self._m1))))
        return relu(self._m2)

    def backward(self, dout):
        d = dout * (self._m2 > 0)
        d = self.dw2.backward(self.pw2.backward(self.gn2.backward(d)))
        d = d * (self._m1 > 0)
        return self.dw1.backward(self.pw1.backward(self.gn1.backward(d)))

    def params(self):
        return (self.dw1.params() + self.pw1.params() + self.gn1.params()
                + self.dw2.params() + self.pw2.params() + self.gn2.params())


class UNet:
    """64x64 RGB -> vessel logits. Two skip levels; base=8 gives 8/16/32."""

    def __init__(self, c_in: int = 3, base: int = 8, seed: int = 0,
                 dtype=np.float64):
        rng = np.random.default_rng(seed)
        b = base
        self.enc0 = ConvBlock(c_in, b, rng, dtype)
        self.enc1 = ConvBlock(b, 2 * b, rng, dtype)
        self.mid = ConvBlock(2 * b, 4 * b, rng, dtype)
        self.dec1 = ConvBlock(4 * b + 2 * b, 2 * b, rng, dtype)
        self.dec0 = ConvBlock(2 * b + b, b, rng, dtype)
        self.head = Conv2D(b, 1, 1, rng, dtype)
        # Start near the vessel prevalence (~12% of pixels) instead of 50%.
        self.head.b[:] = -2.0
        self.pool0, self.pool1 = MaxPool2(), MaxPool2()
        self.up1, self.up0 = Upsample2(), Upsample2()
        self.blocks = [self.enc0, self.enc1, self.mid,
                       self.dec1, self.dec0]

    def forward(self, x: np.ndarray) -> np.ndarray:
        e0 = self.enc0.forward(x)                       # H
        e1 = self.enc1.forward(self.pool0.forward(e0))  # H/2
        m = self.mid.forward(self.pool1.forward(e1))    # H/4
        d1 = self.dec1.forward(
            np.concatenate([self.up1.forward(m), e1], axis=1))
        d0 = self.dec0.forward(
            np.concatenate([self.up0.forward(d1), e0], axis=1))
        self._skip_shapes = (e0.shape[1], e1.shape[1])
        return self.head.forward(d0)

    def backward(self, dlogits: np.ndarray) -> None:
        b, b2 = self._skip_shapes
        d = self.dec0.backward(self.head.backward(dlogits))
        d_up, d_e0 = d[:, :2 * b], d[:, 2 * b:]
        d = self.dec1.backward(self.up0.backward(d_up))
        d_up, d_e1 = d[:, :2 * b2], d[:, 2 * b2:]
        d = self.mid.backward(self.up1.backward(d_up))
        d = self.enc1.backward(self.pool1.backward(d) + d_e1)
        self.enc0.backward(self.pool0.backward(d) + d_e0)

    def params(self):
        out = []
        for blk in self.blocks:
            out += blk.params()
        return out + self.head.params()

    def n_params(self) -> int:
        return int(sum(p.size for p, _ in self.params()))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce_dice_loss(logits: np.ndarray, y: np.ndarray):
    """Mean BCE + (1 - soft Dice). Returns (loss, d loss / d logits)."""
    p = sigmoid(logits)
    eps = 1e-7
    pc = np.clip(p, eps, 1 - eps)
    bce = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    n = y.size
    inter = np.sum(p * y)
    denom = np.sum(p) + np.sum(y) + eps
    dice = 2.0 * inter / denom
    loss = bce + (1.0 - dice)
    d_bce = (p - y) / n
    d_dice_dp = -(2.0 * y * denom - 2.0 * inter) / denom ** 2
    dlogits = d_bce + d_dice_dp * p * (1.0 - p)
    return float(loss), dlogits


class Adam:
    def __init__(self, params, lr: float = 2e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-5):
        self.params = params  # list of (param, grad) array references
        self.lr, self.betas, self.eps = lr, betas, eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        # Refresh grad references: Conv2D.backward rebinds dW/db each call.
        self.t += 1
        b1, b2 = self.betas
        for i, (p, g) in enumerate(self.params):
            g = g + self.wd * p
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g ** 2
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
