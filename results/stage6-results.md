# Stage 6 final: one ear vs two (measured on Kaggle, 2026-12-17)

BV2 test set (584 samples). Identical settings for every run: 80 epochs, batch 256, lr 0.002, AdamW, masked L1. Each run scored at its best validation-d1 epoch (test never used for choice). 3 seeds per setting; spread = standard deviation over seeds.

| input | d1 mean | d1 spread | RMSE mean (m) | RMSE spread | d1 with wrong audio |
|---|---|---|---|---|---|
| both ears | 0.476 | 0.004 | 2.171 | 0.012 | 0.333 |
| right only | 0.435 | 0.020 | 2.296 | 0.011 | 0.338 |
| left only | 0.423 | 0.010 | 2.287 | 0.009 | 0.341 |
| dummy: median map (no audio) | 0.380 | | 2.480 | | |

Per seed d1: both 0.477 / 0.479 / 0.472; left 0.411 / 0.429 / 0.428; right 0.443 / 0.412 / 0.449.

## Answers
* Audio helps: both ears raise d1 by +0.096 over the dummy and cut RMSE by 12%.
* One ear keeps about half of that: d1 gain +0.043 (left) and +0.055 (right), RMSE cut about 7.5%.
* The two-ear advantage (about +0.05 d1) is several times larger than the seed spread, so it is not luck.
* Left vs right differ by 0.012, inside the spread: no real difference.
* With audio from another location, every model drops to about 0.34, below the dummy: all of them use the audio.

## Interpretation (assumption, to test with probes)
A single channel still carries echo timing (how far surfaces are). The second ear adds direction (where surfaces are, left vs right). A left/right swap test at test time can check this directly.
