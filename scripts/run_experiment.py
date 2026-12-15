#!/usr/bin/env python3
"""End-to-end experiment: generate synthetic fundus data, train the NumPy
U-Net, evaluate against the classical black-hat + Otsu baseline on a held-out
test split, and write results/results.json, docs/images/*.png and README.md
(metrics in the README are generated from the same numbers, so they always
match results.json).

Usage:  python3 scripts/run_experiment.py [--epochs 16] [--train-size 256]
All data is synthetic; this is not a medical device.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline import baseline_batch          # noqa: E402
from src.data import make_dataset                # noqa: E402
from src.metrics import pr_curve, roc_curve, summarise  # noqa: E402
from src.train import predict_scores, train_model       # noqa: E402


def plot_samples(X, Y, unet_scores, base_pred, path):
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.2))
    titles = ["Synthetic fundus", "Ground-truth vessels",
              "U-Net probability", "Baseline (black-hat+Otsu)"]
    for r in range(3):
        axes[r, 0].imshow(X[r].transpose(1, 2, 0))
        axes[r, 1].imshow(Y[r, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(unet_scores[r, 0], cmap="magma", vmin=0, vmax=1)
        axes[r, 3].imshow(base_pred[r, 0], cmap="gray", vmin=0, vmax=1)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=11)
    fig.suptitle("Held-out synthetic test examples (not real patient images)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training(history, baseline_val_dice, path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.6))
    ax1.plot(epochs, history["train_loss"], marker="o", color="#b03a2e",
             label="Train loss (BCE + Dice)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#b03a2e")
    ax1.tick_params(axis="y", labelcolor="#b03a2e")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_dice"], marker="s", color="#1a5276",
             label="U-Net validation Dice")
    ax2.axhline(baseline_val_dice, linestyle="--", color="gray",
                label=f"Baseline validation Dice ({baseline_val_dice:.3f})")
    ax2.set_ylabel("Validation Dice", color="#1a5276")
    ax2.tick_params(axis="y", labelcolor="#1a5276")
    ax2.set_ylim(0, 1)
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="center right", fontsize=9)
    ax1.set_title("Training curves (synthetic data)")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_pr(unet_scores, base_scores, Y, unet_m, base_m, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for scores, m, label, colour in [
            (unet_scores, unet_m, "U-Net", "#1a5276"),
            (base_scores, base_m, "Black-hat baseline", "#b03a2e")]:
        fpr, tpr = roc_curve(scores, Y)
        ax1.plot(fpr, tpr, color=colour,
                 label=f"{label} (AUC {m['roc_auc']:.3f})")
        rec, prec = pr_curve(scores, Y)
        ax2.plot(rec, prec, color=colour,
                 label=f"{label} (PR-AUC {m['pr_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate (sensitivity)")
    ax1.set_title("ROC — held-out test pixels")
    ax2.axhline(float(Y.mean()), linestyle="--", color="gray", linewidth=1,
                label=f"Prevalence ({Y.mean():.3f})")
    ax2.set_xlabel("Recall (sensitivity)")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-recall — held-out test pixels")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower right" if ax is ax1 else "lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_readme(results: dict, path: Path):
    u, b = results["test"]["unet"], results["test"]["baseline"]
    cfg = results["config"]
    readme = f"""# Fundus Vessel Segmentation — U-Net from Scratch in NumPy

Retinal blood-vessel segmentation with a small U-Net implemented **entirely
from scratch in pure NumPy** — hand-written convolution forward/backward
(im2col standard conv + depthwise conv), group normalisation, max-pooling,
nearest-neighbour upsampling, BCE + soft-Dice loss and Adam. No PyTorch,
TensorFlow or scikit-learn. The model is trained and evaluated on
**procedurally generated synthetic fundus-like images** with exact
ground-truth vessel masks, and compared against a classical
green-channel black-hat morphology + Otsu baseline.

> **Honest scope:** every image in this project is synthetic. There are no
> real patient images, and this is **not a medical device** and makes no
> clinical claim. The point is a verified from-scratch implementation and a
> fair learned-vs-classical comparison on controlled data.

## Headline results (held-out synthetic test split, {cfg['test_size']} images, 64x64)

| Method | Dice | IoU | Sensitivity | Specificity | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **U-Net (NumPy, from scratch)** | **{u['dice']:.4f}** | **{u['iou']:.4f}** | **{u['sensitivity']:.4f}** | **{u['specificity']:.4f}** | **{u['precision']:.4f}** | **{u['roc_auc']:.4f}** | **{u['pr_auc']:.4f}** |
| Classical baseline (black-hat + Otsu) | {b['dice']:.4f} | {b['iou']:.4f} | {b['sensitivity']:.4f} | {b['specificity']:.4f} | {b['precision']:.4f} | {b['roc_auc']:.4f} | {b['pr_auc']:.4f} |

Per-image Dice (mean ± std): U-Net {u['per_image_dice_mean']:.4f} ± {u['per_image_dice_std']:.4f}
vs baseline {b['per_image_dice_mean']:.4f} ± {b['per_image_dice_std']:.4f}.
U-Net threshold 0.5; baseline threshold is per-image Otsu. Vessel pixels are
{results['vessel_fraction']['test']:.1%} of the test split. Full numbers,
training history and config are in [`results/results.json`](results/results.json)
(this README is generated from that file by the experiment script, so the
numbers always match).

![Sample predictions](docs/images/sample_predictions.png)

![Training curves](docs/images/training_curves.png)

![ROC and precision-recall curves](docs/images/roc_pr_curves.png)

## Method

**Synthetic data (`src/data.py`).** Each 64x64 image is drawn procedurally:
a retinal background with illumination gradient, vignette and low-frequency
texture; a bright optic disc with cup; recursive vessel trees growing from
the disc with tapering width, tortuosity and branching; bright exudate-like
and dark haemorrhage-like lesion confusers; blur and sensor noise. The mask
is exact by construction. Splits use disjoint seeds:
{cfg['train_size']} train / {cfg['val_size']} validation / {cfg['test_size']} test.

**Model (`src/unet.py`).** A two-skip-level U-Net (channels 8/16/32,
{results['n_params']:,} parameters). Blocks are depthwise-separable
(depthwise 3x3 + pointwise 1x1 + group norm + ReLU, twice), which keeps a
pure-NumPy CPU implementation fast enough to train in minutes. Skip
connections concatenate encoder features into the decoder; the head is a
1x1 convolution initialised near the vessel prevalence. Loss is mean BCE
plus soft-Dice; optimiser is Adam (lr {cfg['lr']}, batch {cfg['batch']},
{cfg['epochs']} epochs) with flip/90-degree-rotation augmentation.
Every backward pass — standard conv, depthwise conv, group norm, pooling,
upsampling, and the full network end-to-end — is verified against finite
differences in the test suite.

**Classical baseline (`src/baseline.py`).** Green channel -> black-hat
morphology (closing minus image, 9x9 flat structuring element, erosion/
dilation implemented directly) -> per-image Otsu threshold. This is a
standard pre-deep-learning recipe; it removes illumination gradients but
also fires on haemorrhage-like blobs and the optic-disc rim, which the
learned model learns to reject.

**Metrics (`src/metrics.py`).** Dice, IoU, sensitivity, specificity and
precision from the pixel confusion matrix; ROC-AUC via Mann-Whitney ranks
with tie handling; PR-AUC in average-precision form — all from scratch.

## How to run

```bash
pip install -r requirements.txt   # numpy + matplotlib only
python3 scripts/run_experiment.py # regenerate data, train, evaluate, plots, README
python3 tests/run_tests.py        # plain-assert test runner (pytest also works)
```

The full experiment takes a few minutes on CPU. Useful flags:
`--epochs`, `--train-size`, `--val-size`, `--test-size`, `--seed`, `--lr`.

## Repository layout

```
src/data.py        synthetic fundus generator + augmentation
src/unet.py        Conv2D / DepthwiseConv2D / GroupNorm / UNet / Adam / loss
src/baseline.py    black-hat morphology + Otsu baseline
src/metrics.py     Dice/IoU/sensitivity/specificity/ROC-AUC/PR-AUC
src/train.py       training + inference pipeline
scripts/run_experiment.py   end-to-end experiment, plots, results, README
tests/             gradient checks + unit tests (plain asserts)
results/results.json        metrics from the reported run
docs/images/       figures from the reported run
```

## Caveats

- **Synthetic only.** Real fundus images (e.g. DRIVE/STARE) have different
  texture, pathology and imaging artefacts; these numbers do not transfer
  to clinical data and no such claim is made.
- 64x64 resolution and a {results['n_params']:,}-parameter model are chosen so the
  from-scratch NumPy training finishes in minutes on CPU; this is a teaching/
  verification artefact, not a state-of-the-art segmenter.
- The baseline is one classical recipe (black-hat + Otsu), not the strongest
  classical method (e.g. Frangi vesselness or matched filters could do better).

## License

MIT — see [LICENSE](LICENSE).
"""
    path.write_text(readme)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--train-size", type=int, default=256)
    ap.add_argument("--val-size", type=int, default=64)
    ap.add_argument("--test-size", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()

    print("Generating synthetic datasets (disjoint seeds per split)...")
    X_train, Y_train = make_dataset(args.train_size, seed=1000 + args.seed)
    X_val, Y_val = make_dataset(args.val_size, seed=2000 + args.seed)
    X_test, Y_test = make_dataset(args.test_size, seed=3000 + args.seed)
    for name, Y in [("train", Y_train), ("val", Y_val), ("test", Y_test)]:
        print(f"  {name}: {len(Y)} images, vessel fraction {Y.mean():.3f}")

    print("Classical baseline on validation + test...")
    base_val_scores, base_val_pred = baseline_batch(X_val)
    base_test_scores, base_test_pred = baseline_batch(X_test)
    base_val = summarise(base_val_scores, base_val_pred, Y_val)
    base_test = summarise(base_test_scores, base_test_pred, Y_test)
    print(f"  baseline val Dice {base_val['dice']:.4f} | "
          f"test Dice {base_test['dice']:.4f}")

    print(f"Training U-Net ({args.epochs} epochs, batch {args.batch}, "
          f"lr {args.lr})...")
    model, history = train_model(X_train, Y_train, X_val, Y_val,
                                 epochs=args.epochs, batch=args.batch,
                                 lr=args.lr, seed=args.seed)

    unet_val_scores = predict_scores(model, X_val)
    unet_test_scores = predict_scores(model, X_test)
    unet_val = summarise(unet_val_scores, unet_val_scores > 0.5, Y_val)
    unet_test = summarise(unet_test_scores, unet_test_scores > 0.5, Y_test)
    print(f"U-Net val Dice {unet_val['dice']:.4f} | "
          f"test Dice {unet_test['dice']:.4f} IoU {unet_test['iou']:.4f} "
          f"(baseline test Dice {base_test['dice']:.4f})")

    results = {
        "data": "synthetic procedural fundus-like images; no real patient data",
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "seed": args.seed, "image_size": 64,
                   "train_size": args.train_size, "val_size": args.val_size,
                   "test_size": args.test_size,
                   "architecture": "depthwise-separable U-Net, channels 8/16/32",
                   "loss": "BCE + soft Dice", "optimiser": "Adam"},
        "n_params": model.n_params(),
        "vessel_fraction": {"train": round(float(Y_train.mean()), 4),
                            "val": round(float(Y_val.mean()), 4),
                            "test": round(float(Y_test.mean()), 4)},
        "history": history,
        "validation": {"unet": unet_val, "baseline": base_val},
        "test": {"unet": unet_test, "baseline": base_test},
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_samples(X_test, Y_test, unet_test_scores, base_test_pred,
                 ROOT / "docs" / "images" / "sample_predictions.png")
    plot_training(history, base_val["dice"],
                  ROOT / "docs" / "images" / "training_curves.png")
    plot_roc_pr(unet_test_scores, base_test_scores, Y_test,
                unet_test, base_test,
                ROOT / "docs" / "images" / "roc_pr_curves.png")
    write_readme(results, ROOT / "README.md")
    print(f"Done in {results['runtime_seconds']}s. Wrote results/results.json, "
          "docs/images/{sample_predictions,training_curves,roc_pr_curves}.png, "
          "README.md")


if __name__ == "__main__":
    main()
