# Odds per distance, augmentation and sonar input (Paris BV2 test), 2026-12-23

Kaggle notebook "echo-depth-odds" (GPU T4 x2, 16,831 s = 4 h 41 min). train_bv2.py, odds.py and compare_bv2.py from PR 16. Best validation d1 epoch kept. Test = 584 Paris test samples, released scoring. Order check passed: old 3 seed ensemble d1 0.505 again.

## Setups (3 seeds each, both ears)
All four use a U-Net with a ResNet34 encoder pretrained on ImageNet and predict odds for 64 distances per pixel (0.2 to 30 m, even steps in log distance). The map is the likeliest distance. Batch 64, learning rate 0.0003, 60 epochs.
- odds: the authors' spectrogram.
- aug: the same, with training augmentation. Half of the samples are mirrored (ears swapped, depth map flipped), and one random band of up to 48 of the 256 frequency rows is blanked in every sample.
- sonar: time zero per ear, pulse compression, log, every time-frequency bin standardised.
- both: sonar input with the augmentation.

Compared with old (authors' U-Net, one distance per pixel, L1 loss) and r34 (same network as odds, but one distance per pixel, L1 loss).

## Single models (mean of 3 seeds)
| setup | best val d1 | test d1 (each seed) | RMSE m | with mirror averaging, d1 / RMSE | best epochs |
|---|---|---|---|---|---|
| old | 0.482 | 0.480 (0.495 0.490 0.454) | 2.198 | 0.475 / 2.103 | |
| r34 | 0.493 | 0.488 (0.469 0.492 0.503) | 2.274 | 0.486 / 2.166 | |
| odds | 0.495 | 0.475 (0.474 0.465 0.486) | 2.245 | 0.480 / 2.263 | 18, 20, 14 |
| **aug** | **0.537** | **0.511** (0.512 0.521 0.501) | 2.294 | **0.536** / 2.208 | 34, 38, 36 |
| sonar | 0.464 | 0.459 (0.466 0.461 0.449) | 2.283 | 0.459 / 2.368 | 14, 17, 14 |
| both | 0.516 | 0.492 (0.494 0.495 0.488) | 2.264 | 0.514 / 2.183 | 28, 19, 34 |
| dummy, median map | | 0.380 | 2.480 | | |
| dummy, likeliest map | | 0.376 | 2.630 | | |

## Ensembles (for each setup the way with the best val d1)
| ensemble | val d1 | test d1 | d2 | d3 | RMSE m | hole-free d1 | edge error m |
|---|---|---|---|---|---|---|---|
| old, 3 runs | | 0.505 | 0.714 | 0.825 | 2.110 | 0.525 | 2.38 |
| r34, 3 runs | 0.510 | 0.508 | 0.721 | 0.827 | 2.163 | 0.527 | 2.49 |
| odds, 3 runs | 0.512 | 0.488 | 0.696 | 0.811 | 2.187 | 0.511 | 2.55 |
| **aug, 3 runs** | **0.561** | **0.536** | 0.716 | 0.801 | 2.207 | **0.562** | 2.54 |
| sonar, 3 runs | 0.481 | 0.472 | 0.666 | 0.783 | 2.228 | 0.495 | 2.62 |
| both, 3 runs | 0.541 | 0.516 | 0.698 | 0.796 | 2.192 | 0.542 | 2.55 |
| all 12 | 0.552 | 0.529 | 0.717 | 0.816 | 2.163 | 0.556 | 2.53 |

## Differences with 95% intervals (stretches of recordings redrawn, for single models the seeds too)
| comparison | single models d1 | ensembles d1 | ensembles RMSE m |
|---|---|---|---|
| with minus without augmentation | +0.035 [+0.018, +0.054] | +0.046 [+0.034, +0.058] | -0.008 [-0.041, +0.030] |
| sonar minus authors' spectrogram | -0.018 [-0.044, +0.007] | -0.018 [-0.032, -0.002] | +0.013 [-0.037, +0.060] |
| odds minus r34 | -0.013 [-0.039, +0.014] | -0.020 [-0.042, -0.001] | +0.024 [-0.103, +0.118] |
| all 12 minus old | | +0.024 [+0.001, +0.050] | +0.053 [-0.021, +0.135] |

## Conclusions (measured, interpretations marked)
- First clear gain. The setup with the best validation score (aug, 3 runs) reaches test d1 0.536, against 0.505 for the best earlier model (+0.031). Single models: 0.511 against 0.480. The interval for aug minus old was not printed in this run.
- The gain comes from the augmentation. Odds alone are no better than one distance per pixel. We did not test which half helps, the mirroring or the blanked band. Mirroring with the old L1 network had not helped (0.474 against 0.480, seeds-results.md).
- Interpretation: it slows down memorising. The best epoch moves from 14 to 20 without augmentation to 34 to 38 with it (authors' spectrogram).
- It is not better in every way. RMSE is higher than for old (2.207 against 2.110 m) and d3 is lower (0.801 against 0.825). More pixels are within 25%, but the wrong ones are further off. For RMSE the best model is still the 9 run ensemble of 2026-12-19 (2.025 m).
- The sonar input does not help. Our time zero is part of the reason to doubt it: the direct sound should reach both ears with a constant small delay, but the measured delay runs from -174 to +104 samples (5% to 95%), so for some recordings the start was found wrongly. This says something about our version, not about pulse compression in general.
- Averaging in the predictions for earlier echoes (up to 1.1 s before) changes d1 by -0.001 to +0.003, and by +0.001 for aug. See diagnose-results.md for the likely reason.
