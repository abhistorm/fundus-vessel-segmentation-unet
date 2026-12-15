"""Training / inference pipeline for the NumPy U-Net."""
from __future__ import annotations

import time

import numpy as np

from .data import augment, standardise
from .metrics import dice
from .unet import Adam, UNet, bce_dice_loss, sigmoid


def predict_scores(model: UNet, X: np.ndarray, batch: int = 16) -> np.ndarray:
    """Vessel probabilities (n,1,H,W) for raw images X in [0,1]."""
    Xs = standardise(X)
    outs = []
    for i in range(0, len(X), batch):
        outs.append(sigmoid(model.forward(Xs[i:i + batch])))
    return np.concatenate(outs, axis=0)


def train_model(X_train, Y_train, X_val, Y_val, epochs: int = 16,
                batch: int = 8, lr: float = 8e-3, seed: int = 0,
                log=print):
    """Train with Adam on BCE + soft-Dice, flip/rotation augmentation.

    Returns (model, history) where history has per-epoch train loss and
    validation Dice (threshold 0.5)."""
    rng = np.random.default_rng(seed + 12345)
    model = UNet(c_in=3, base=8, seed=seed, dtype=np.float32)
    opt = Adam(model.params(), lr=lr)
    X_tr = standardise(X_train)
    history = {"train_loss": [], "val_dice": [], "epoch_seconds": []}
    n = len(X_tr)
    for epoch in range(epochs):
        t0 = time.time()
        # mild LR decay in the second half
        opt.lr = lr if epoch < epochs * 0.6 else lr * 0.35
        Xa, Ya = augment(X_tr, Y_train, rng)
        order = rng.permutation(n)
        losses = []
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            xb = Xa[idx]
            yb = Ya[idx].astype(np.float32)
            logits = model.forward(xb)
            loss, dlogits = bce_dice_loss(logits, yb)
            model.backward(dlogits)
            opt.step()
            losses.append(loss)
        val_scores = predict_scores(model, X_val)
        val_dice = float(dice(val_scores > 0.5, Y_val))
        history["train_loss"].append(round(float(np.mean(losses)), 4))
        history["val_dice"].append(round(val_dice, 4))
        history["epoch_seconds"].append(round(time.time() - t0, 2))
        log(f"epoch {epoch + 1:2d}/{epochs}  loss {np.mean(losses):.4f}  "
            f"val Dice {val_dice:.4f}  ({time.time() - t0:.1f}s)")
    return model, history
