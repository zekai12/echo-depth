# Improvement ladder, seed 0 (Paris BV2, both ears, 80 epochs), 2026-12-18

Kaggle notebook "echo-depth-ladder", train_bv2.py 5f722f0, 2 h 48 min GPU. Model chosen at best validation d1 epoch. Test = 584 Paris test samples, released scoring (REL inflated, not used).

| rung | best val d1 (epoch) | test d1 | test RMSE | test d1 with mirror TTA | test RMSE with TTA |
|---|---|---|---|---|---|
| baseline | 0.484 (77) | 0.495 | 2.151 | 0.484 | 2.107 |
| mirror augmentation | 0.488 (80) | 0.466 | 2.141 | 0.492 | 2.088 |
| log depth loss | 0.496 (77) | 0.479 | 2.137 | 0.466 | 2.069 |
| Berkeley start | 0.475 (17) | 0.477 | 2.117 | 0.476 | 2.092 |
| dummy (median map) | | 0.380 | 2.480 | | |

Measured:
- Same settings as stage 6 seed 0 (test d1 0.477) gave 0.495 here: GPU training is not bit-reproducible, so one run varies by about ±0.02 in d1. All rung differences (0.466 to 0.495) are inside that noise. Validation ranking (log loss best) does not match test ranking (baseline best).
- Mirror TTA lowers RMSE in 4 of 4 models (by 0.025 to 0.068 m); its effect on d1 is mixed (-0.013 to +0.026).
- Berkeley start learns far faster (val d1 0.448 at epoch 6 vs 0.170 for random start; best at epoch 17 vs 77) but reaches the same level.
Conclusion: no single trick is a clear win on one seed. Needs more seeds and an ensemble.
