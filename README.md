# Fundus Vessel Segmentation — U-Net from Scratch in NumPy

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

## Headline results (held-out synthetic test split, 64 images, 64x64)

| Method | Dice | IoU | Sensitivity | Specificity | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **U-Net (NumPy, from scratch)** | **0.8682** | **0.7671** | **0.8600** | **0.9839** | **0.8766** | **0.9891** | **0.9455** |
| Classical baseline (black-hat + Otsu) | 0.6548 | 0.4868 | 0.7085 | 0.9394 | 0.6088 | 0.9244 | 0.7217 |

Per-image Dice (mean ± std): U-Net 0.8700 ± 0.0408
vs baseline 0.6740 ± 0.1422.
U-Net threshold 0.5; baseline threshold is per-image Otsu. Vessel pixels are
11.7% of the test split. Full numbers,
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
256 train / 64 validation / 64 test.

**Model (`src/unet.py`).** A two-skip-level U-Net (channels 8/16/32,
5,567 parameters). Blocks are depthwise-separable
(depthwise 3x3 + pointwise 1x1 + group norm + ReLU, twice), which keeps a
pure-NumPy CPU implementation fast enough to train in minutes. Skip
connections concatenate encoder features into the decoder; the head is a
1x1 convolution initialised near the vessel prevalence. Loss is mean BCE
plus soft-Dice; optimiser is Adam (lr 0.008, batch 8,
16 epochs) with flip/90-degree-rotation augmentation.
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
- 64x64 resolution and a 5,567-parameter model are chosen so the
  from-scratch NumPy training finishes in minutes on CPU; this is a teaching/
  verification artefact, not a state-of-the-art segmenter.
- The baseline is one classical recipe (black-hat + Otsu), not the strongest
  classical method (e.g. Frangi vesselness or matched filters could do better).

## License

MIT — see [LICENSE](LICENSE).
