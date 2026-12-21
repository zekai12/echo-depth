# Edge sharpening loss (Paris BV2 test), 2026-12-21

Kaggle notebook "echo-depth-edges" (GPU T4 x2, 4 h 33 min). train_bv2.py --grad_w W (PR 10): the authors' masked L1 depth loss plus W x a multi-scale gradient loss (masked L1 between predicted and true depth gradients, every 1, 2, 4 and 8 pixels). Weights 1 and 4, seeds 0 to 2, 80 epochs, both ears, best validation d1 epoch kept. Test = 584 Paris test samples, released scoring. Analysis = analyze_bv2.py on each 3 seed ensemble.
Order check passed: baseline seed 0 gave 0.495 again, baseline 3 seed ensemble 0.505 again.

## Single models, test d1 (RMSE m)
| setup | seed 0 | seed 1 | seed 2 | mean d1 | mean RMSE |
|---|---|---|---|---|---|
| edge loss weight 1 | 0.458 (2.176) | 0.456 (2.145) | 0.469 (2.228) | 0.461 | 2.183 |
| weight 1 + mirror TTA | 0.461 (2.110) | 0.469 (2.112) | 0.467 (2.105) | 0.466 | 2.109 |
| edge loss weight 4 | 0.464 (2.200) | 0.482 (2.207) | 0.472 (2.184) | 0.473 | 2.197 |
| weight 4 + mirror TTA | 0.469 (2.109) | 0.489 (2.075) | 0.487 (2.093) | 0.482 | 2.092 |
| baseline (seeds-results.md) | 0.495 (2.151) | 0.490 (2.178) | 0.454 (2.264) | 0.480 | 2.198 |

Weight 4 learns slowly at first: validation d1 stays near 0.26 for about 20 epochs (flat maps), then catches up.

## 3 seed ensembles
| | baseline | edge loss w 1 | edge loss w 4 |
|---|---|---|---|
| d1 / d2 / d3 | 0.505 / 0.714 / 0.825 | 0.473 / 0.698 / 0.826 | 0.491 / 0.713 / 0.829 |
| RMSE (m) | 2.110 | 2.118 | 2.134 |
| error on edge pixels (m) | 2.385 | 2.405 | 2.459 |
| error on flat surfaces (m) | 0.680 | 0.671 | 0.656 |
| d1 edge / flat | 0.285 / 0.561 | 0.284 / 0.522 | 0.275 / 0.544 |
| mean gradient (true map 0.170 m/px) | 0.051 | 0.039 | 0.038 |
| as sharp as true map blurred by sigma (px) | 7.5 | 11.9 | 12.7 |
| deepest third correct (all scenes) | 62.2% | 63.2% | 59.8% |
| room size MAE (m) / within 25% / Pearson r | 0.255 / 72.8% / 0.76 | 0.300 / 63.5% / 0.72 | 0.248 / 69.2% / 0.76 |

Dummy (no audio) for reference: edge 2.912 m, flat 0.830 m, deepest third 46.1%, room size MAE 0.368 m.

## Conclusions (measured, with one interpretation marked)
- The edge loss did the opposite of its aim: maps got blurrier (sigma 7.5 -> 11.9 / 12.7 px) and edge error rose slightly (2.385 -> 2.405 / 2.459 m). d1 did not improve (ensemble 0.505 -> 0.473 / 0.491).
- Interpretation (not proven): when the model cannot tell from the echo exactly where an outline is, a sharp jump in the wrong place costs twice under a gradient loss (missed true jump + false jump), so the safest answer is no jump. The blur therefore looks like real uncertainty in the echoes, not a side effect of the L1 loss.
- Fits an earlier observation: averaging more models blurs more (3 model baseline ensemble sigma 7.5 px, 9 model ensemble 10 px) while d1 rises, because averaging uncertain guesses smooths them.
- Small positives for weight 4: lowest flat surface error (0.656 m), room size error 0.248 m (outdoor room size 0.26 vs 0.40 m baseline), and with TTA mean RMSE 2.092.
- Best model is still the 9 run Paris ensemble (d1 0.505, RMSE 2.025).
