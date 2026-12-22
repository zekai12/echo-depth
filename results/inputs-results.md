# Input features and smoother training (Paris BV2 test), 2026-12-22

Kaggle notebook "echo-depth-inputs" (GPU T4 x2, about 7 h; log ended at 25,302 s). train_bv2.py options from PR 12:
- logmag: log of the spectrogram magnitude, standardised (mean -4.117, sd 2.036 from 64 training samples), instead of the authors' linear magnitude.
- ipd (logmag_ipd): logmag plus cos and sin of the left/right phase difference (4 input channels).
- emacos: authors' input, exponential moving average of the weights (decay 0.98 per step) plus cosine learning rate decay.
3 seeds each, 80 epochs, both ears, best validation d1 epoch kept. Test = 584 Paris test samples, released scoring.
Order check passed: baseline 3 seed ensemble 0.505 again.

## Single models, test d1 (RMSE m)
| setup | seed 0 | seed 1 | seed 2 | mean d1 | mean RMSE | best val d1 (mean) |
|---|---|---|---|---|---|---|
| ipd (log + phase) | 0.456 (2.202) | 0.459 (2.214) | 0.451 (2.175) | 0.455 | 2.197 | 0.456 |
| logmag | 0.452 (2.299) | 0.469 (2.205) | 0.479 (2.195) | 0.467 | 2.233 | 0.452 |
| emacos | 0.445 (2.191) | 0.466 (2.197) | 0.465 (2.088) | 0.459 | 2.159 | 0.458 |
| baseline (seeds-results.md) | 0.495 (2.151) | 0.490 (2.178) | 0.454 (2.264) | 0.480 | 2.198 | |

## 3 seed ensembles
| ensemble | d1 | d2 | d3 | RMSE |
|---|---|---|---|---|
| baseline | 0.505 | 0.714 | 0.825 | 2.110 |
| logmag | 0.489 | 0.705 | 0.818 | 2.127 |
| emacos | 0.467 | 0.686 | 0.809 | 2.092 |
| ipd | 0.461 | 0.683 | 0.808 | 2.111 |

## Conclusions (measured, interpretations marked)
- None of the three beats the authors' input with plain training on d1. RMSE is about the same (emacos ensemble 2.092 is the lowest of the four, by 0.02 m).
- Phase input overfits faster: training loss ends lower (about 0.013 to 0.014 vs 0.015 baseline) and validation d1 peaks early (epochs 26 to 59) and lower. Interpretation: the phase channels give the network more detail to memorise 1,911 training samples, without a matching gain on new positions.
- EMA works as designed (validation curve becomes smooth, e.g. seed 2 rises steadily to 0.468 and stays flat), but the smooth curve peaks below the noisy baseline's best epochs. Interpretation (not proven): validation and test frames come from the same rooms and walks, so picking the luckiest noisy epoch on validation may also partly pick a lucky epoch for test; the smooth model cannot benefit from that.
- Running total: Berkeley data, edge loss, log input, phase input and EMA/cosine all failed to raise d1 above the plain authors' setup. The limit looks like the amount of training data (1,911 samples, 7 rooms), not the loss or the input format.

Correction (2026-12-22, later the same day): the last point was too early. All runs up to this one reused the same batches in every epoch because of a bug in train_bv2.py. A repeat of the plain setup without the bug gives the same d1 (see recipe-results.md), so the comparisons above stand, but they do not show that the amount of data is the limit.
