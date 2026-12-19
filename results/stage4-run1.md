# Stage 4, first full BV2 run (measured on Kaggle, 2026-12-16)

Settings: both channels, seed 0, 80 epochs, batch 256 (fit in memory, split over 2 x T4), lr 0.002, AdamW, masked L1. About 29 s per epoch, about 40 min in total.

| model | RMSE (m) | REL | log10 | d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| U-Net, both ears, epoch 80 (ours) | 2.191 | 1.810 | 0.192 | 0.458 | 0.679 | 0.797 |
| same model, neighbour's audio (weak shuffle) | 2.312 | 1.952 | 0.216 | 0.429 | 0.636 | 0.754 |
| dummy: median map (ours) | 2.480 | 1.659 | 0.240 | 0.380 | 0.557 | 0.692 |
| paper U-Net, audio only (published) | 2.676 | 0.432 | 0.160 | 0.497 | 0.717 | 0.835 |

Findings
* Beats the dummy on RMSE (12% lower), log10, d1 (+0.078), d2, d3. Worse on REL.
* Versus the paper: RMSE 18% lower, d1 8% lower, REL about 4x higher. The REL gap points to a scoring difference (likely the depth resize step; assumption, not checked), not a model difference.
* Validation d1 peaked around epoch 44 (0.477) and fell to 0.425 by epoch 80: the model overfits the 1,911 training samples late in training.
* The shuffle test as run was too weak: test rows are in recording order, so the "wrong" audio came from a recording seconds apart in the same room. Fixed: wrong audio now comes from a random sample in a different location.

Script changes after this run
* best.pt saved at the epoch with best validation d1; test reported for both last epoch and best-val epoch.
* --shuffle_audio uses audio from another location.

## Stage 5: proper wrong-audio test (measured 2026-12-16, same epoch 80 weights)
| | RMSE | REL | log10 | d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| real audio | 2.191 | 1.810 | 0.192 | 0.458 | 0.679 | 0.797 |
| audio from another location | 2.984 | 2.509 | 0.310 | 0.315 | 0.477 | 0.598 |
| dummy: median map | 2.480 | 1.659 | 0.240 | 0.380 | 0.557 | 0.692 |

Wrong audio drops d1 by 0.143 and falls below even the dummy: the model confidently predicts the room it hears. It is using the audio.
