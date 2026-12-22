# Training recipe test (Paris BV2 test), 2026-12-22

Kaggle notebook "echo-depth-recipe" (GPU T4 x2, log ended at 16,690 s, about 4 h 40 min). train_bv2.py from PR 15. Best validation d1 epoch kept. Test = 584 Paris test samples, released scoring. Order check passed: old baseline 3 seed ensemble 0.505 again.

## Why this run: a bug in our training script
Every run before this one reused the same batches in every epoch (8 for the Paris runs), because train_bv2.py restarted its shuffle with the same seed each epoch. The authors' code reshuffles. Fixed in PR 15 (--fixed_batches repeats the old behaviour). This run checks whether the bug held the scores back.

## Setups (3 seeds each, 80 epochs, both ears)
- fix: the authors' setup (batch 256, learning rate 0.002), batches reshuffled every epoch.
- small: batch 64, learning rate 0.001, so 30 weight updates per epoch instead of 8.
- r34: U-Net with a ResNet34 encoder pretrained on ImageNet photos (24.4 M parameters), batch 64, learning rate 0.0003.
- sonar: did not train. All 3 runs crashed at the start because some recordings are 19,999 samples long instead of 20,000 and the chirp estimate assumed equal lengths. Fixed after this run, tested on uneven simulated recordings.

## Single models, test d1 (RMSE m)
| setup | seed 0 | seed 1 | seed 2 | mean d1 | mean RMSE | best val d1 (mean) |
|---|---|---|---|---|---|---|
| fix | 0.478 (2.128) | 0.490 (2.137) | 0.477 (2.141) | 0.482 | 2.135 | 0.486 |
| small | 0.477 (2.108) | 0.464 (2.165) | 0.469 (2.196) | 0.470 | 2.156 | 0.485 |
| r34 | 0.469 (2.306) | 0.492 (2.295) | 0.503 (2.221) | 0.488 | 2.274 | 0.493 |
| old baseline, with the bug | 0.495 (2.151) | 0.490 (2.178) | 0.454 (2.264) | 0.480 | 2.198 | 0.482 |

With mirror averaging at test time (d1 / RMSE): fix 0.462 / 2.086, small 0.466 / 2.083, r34 0.486 / 2.166, old baseline 0.475 / 2.103.

## 3 seed ensembles
| ensemble | d1 | d2 | d3 | RMSE |
|---|---|---|---|---|
| old baseline | 0.505 | 0.714 | 0.825 | 2.110 |
| fix | 0.489 | 0.717 | 0.829 | 2.080 |
| small | 0.480 | 0.703 | 0.823 | 2.116 |
| r34 | 0.508 | 0.721 | 0.827 | 2.163 |

## Conclusions (measured, interpretations marked)
- The bug did not cause the plateau: d1 is the same with and without it (0.482 vs 0.480). RMSE is 3% lower with the fix (2.135 vs 2.198). The earlier options (mirroring, log loss, Berkeley data, edge loss, input features) were not repeated with the fix.
- More weight updates do not help: small ends with a lower training loss (0.010 vs 0.014 to 0.015) but the same validation d1 (0.485 vs 0.486).
- The pretrained encoder has the highest validation d1 (0.493) and test d1 (0.488, ensemble 0.508), but the lead over the plain model is smaller than the spread between its own seeds (0.469 to 0.503), and its RMSE is the worst of the four. It memorises: training loss falls to 0.007 to 0.008 while validation RMSE gets worse after about epoch 20 (seed 1: 2.183 at epoch 20, 2.296 at epoch 80).
- Correction to inputs-results.md: it said the limit looks like the amount of training data. That was too early. We only know that changing the loss, the input, the batches or the encoder each ends at a validation d1 of 0.45 to 0.50.
- Interpretation: all of these setups still share one thing, the network must answer with a single distance per pixel. Next test: predict odds over 64 distances and pick the likeliest (odds.py).

## Also measured
Time between recordings in train.csv: median 0.5 s in six rooms and 1.0 s in Salle_des_Colonnes; 10% of the gaps are longer than 4 to 9 s, depending on the room. So most places were recorded several times in a row, which matters for using several echoes later.
