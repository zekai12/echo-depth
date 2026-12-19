# BV1 (Berkeley) training results, seed 0

Run: Kaggle notebook "echo-depth-bv1-train", train_bv2.py (commit 035943c), --dataset bv1, max depth 12 m, 170 min cap per model.
Data: 52,220 samples (train 39,564 / val 7,618 / test 5,038). Audio example: (4410,) float64.
Epochs reached: both 20, left 24 (time cap). About 455 s per epoch; epoch 1 took 1,800 s.

| Test set (5,038) | RMSE m | REL* | d1 | d2 | d3 |
|---|---|---|---|---|---|
| U-Net both, best val (ep 7) | 1.433 | 2.475 | 0.467 | 0.691 | 0.812 |
| U-Net left, best val (ep 24) | 1.490 | 2.401 | 0.442 | 0.666 | 0.798 |
| Dummy median map | 1.532 | 2.906 | 0.391 | 0.605 | 0.748 |

*REL uses the released code's blended resize, inflated (see probes-results.md).

Measured:
- Audio beats dummy: d1 +0.076 (both), +0.051 (left).
- Left ear alone keeps about two thirds of the two ear gain (BV2: about half, 3 seeds).
- Val d1 sits at 0.50 to 0.52 from epoch 2 onward while train loss keeps falling: the model overfits early; more epochs would not help.

Not yet done: right ear, more seeds, cross test Berkeley to Paris.
