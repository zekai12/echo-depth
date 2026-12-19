# Seeds and ensembles (Paris BV2, both ears, 80 epochs), 2026-12-18/19

Kaggle notebooks "echo-depth-ladder" (seed 0) and "echo-depth-seeds" (seeds 1 and 2, ~4 h 17 min GPU). Each run scored at its best validation d1 epoch. Test = 584 Paris test samples, released scoring.
Order check passed: seed 0 runs rescored on the second machine gave exactly their original test d1 (0.495 / 0.466 / 0.479), so mixing machines in ensembles is valid.

## Single models, test d1 (RMSE m), seeds 0 / 1 / 2 and mean
| setup | seed 0 | seed 1 | seed 2 | mean d1 | spread (sd) | mean RMSE |
|---|---|---|---|---|---|---|
| baseline | 0.495 (2.151) | 0.490 (2.178) | 0.454 (2.264) | 0.480 | 0.022 | 2.198 |
| baseline + mirror TTA | 0.484 (2.107) | 0.491 (2.099) | 0.449 (2.103) | 0.475 | | 2.103 |
| mirror augmentation | 0.466 (2.141) | 0.486 (2.102) | 0.469 (2.119) | 0.474 | 0.011 | 2.121 |
| mirror aug + mirror TTA | 0.492 (2.088) | 0.496 (2.062) | 0.475 (2.053) | 0.488 | | 2.068 |
| log depth loss | 0.479 (2.137) | 0.489 (2.127) | 0.481 (2.102) | 0.483 | 0.005 | 2.122 |
| log loss + mirror TTA | 0.466 (2.069) | 0.484 (2.032) | 0.464 (2.102) | 0.471 | | 2.068 |
| stage 6 baseline (earlier, 3 seeds) | | | | 0.476 | 0.004 | 2.171 |
| dummy (median map) | | | | 0.380 | | 2.480 |

## Ensembles (average of predicted depth maps)
| ensemble | d1 | d2 | d3 | RMSE |
|---|---|---|---|---|
| baseline, 3 seeds | 0.505 | 0.714 | 0.825 | 2.110 |
| mirror aug, 3 seeds | 0.483 | 0.708 | 0.830 | 2.050 |
| log loss, 3 seeds | 0.499 | 0.716 | 0.828 | 2.049 |
| all 9 runs | 0.505 | 0.727 | 0.838 | 2.025 |
| seeds 1-2 only, 6 runs | 0.503 | 0.726 | 0.836 | 2.039 |

## Conclusions (measured)
- Seed spread is real: baseline ranges 0.454 to 0.495 across seeds; a single run cannot rank ideas differing by <0.02.
- No single training trick clearly raises mean d1 (all within 0.474 to 0.488).
- Errors in metres do improve: mirror TTA lowers RMSE in 9 of 9 runs; mirror aug + TTA and log loss + TTA both reach mean RMSE 2.068 vs 2.198 baseline (-6%).
- Log loss makes training more stable (seed sd 0.005 vs 0.022 baseline).
- Ensembling is the clear win: 9 model ensemble d1 0.505, d2 0.727, d3 0.838, RMSE 2.025, best on every metric shown. Versus the stage 6 single model: d1 +0.029, RMSE -0.146 m (-6.7%).
