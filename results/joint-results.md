# Joint Berkeley + Paris training (Paris BV2 test), 2026-12-19/21

Kaggle notebook "echo-depth-joint" (GPU T4 x2, 3 h 25 min). train_bv2.py --add_bv1: every epoch adds 1,911 fresh random Berkeley (BV1) training samples to the 1,911 Paris training samples. Berkeley audio is shifted by 634 samples (14.4 ms) to match the Paris echo onset, then processed exactly like Paris audio. Berkeley depth beyond its 12 m cap is masked. Validation, test and the dummy are Paris only. 80 epochs, both ears, best validation d1 epoch kept. Test = 584 Paris test samples, released scoring.
Order check passed: baseline seed 0 rescored on this machine gave exactly 0.495 again, and the baseline 3 seed ensemble gave exactly 0.505 again.

## Single models, test d1 (RMSE m)
| setup | seed 0 | seed 1 | seed 2 | mean d1 | spread (sd) | mean RMSE |
|---|---|---|---|---|---|---|
| joint (Paris + Berkeley) | 0.470 (2.191) | 0.477 (2.181) | 0.486 (2.143) | 0.478 | 0.008 | 2.172 |
| joint + mirror TTA | 0.462 (2.089) | 0.454 (2.091) | 0.479 (2.073) | 0.465 | | 2.084 |
| baseline, Paris only (seeds-results.md) | 0.495 (2.151) | 0.490 (2.178) | 0.454 (2.264) | 0.480 | 0.022 | 2.198 |
| dummy (median map) | | | | 0.380 | | 2.480 |

Best validation d1: 0.482 (epoch 71), 0.491 (epoch 77), 0.485 (epoch 72). Epoch time ~44 s vs ~29 s Paris only.

## Ensembles (average of predicted depth maps)
| ensemble | d1 | d2 | d3 | RMSE |
|---|---|---|---|---|
| joint, 3 seeds | 0.489 | 0.702 | 0.819 | 2.107 |
| baseline, 3 seeds | 0.505 | 0.714 | 0.825 | 2.110 |
| all 9 earlier runs (seeds-results.md) | 0.505 | 0.727 | 0.838 | 2.025 |

The planned "9 earlier + 3 joint" ensemble did not run: a file pattern in the notebook also matched the joint .log files (script bug, not a model problem).

## Conclusions (measured)
- Adding Berkeley data does not improve Paris: mean single model d1 0.478 vs 0.480, ensemble 0.489 vs 0.505, RMSE about equal (2.172 vs 2.198 single, 2.107 vs 2.110 ensemble).
- It does make seeds more consistent (sd 0.008 vs 0.022), similar to the log loss.
- Unlike the Paris only runs, mirror TTA lowers d1 here (mean 0.465), although it still lowers RMSE in 3 of 3 runs.
- Fits the cross test: Berkeley models never beat the Paris dummy on Paris, so Berkeley echoes carry little Paris specific information even after onset alignment. 20x more data from another place, microphone and depth camera did not help.
- Cost: training takes ~1.5x longer per epoch for no gain. Best model stays the 9 run Paris only ensemble.
