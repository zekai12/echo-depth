# Test-time probes (seed 0 models retrained, Kaggle "echo-depth-probes" v1, 2026-12-17). All measured.
Reproduction check: best-val test d1 both 0.479 (stage 6 s0 0.477), left 0.413 (0.411), right 0.435 (0.443).

## 1. Scoring fix (true depth shrunk by nearest pixel instead of blending)
| model | REL authors' scoring | REL fixed | d1 authors' | d1 fixed |
|---|---|---|---|---|
| dummy | 1.659 | 0.471 | 0.380 | 0.397 |
| both | 1.945 | 0.418 | 0.479 | 0.500 |
| left | 1.796 | 0.439 | 0.413 | 0.427 |
| right | 2.061 | 0.542 | 0.435 | 0.454 |
Paper (published): REL 0.432, d1 0.497. With the fix our numbers match the paper; with the released code's scoring REL is ~4.5x higher.
Cause: blending zeros (no reading) with real depths creates fake few-cm "true" depths; REL divides by them.

## 2. Swap left and right ears (both-ears model, fixed scoring)
d1 vs truth 0.500 -> 0.339 (below dummy 0.397); vs MIRRORED truth 0.438.
Correlation of swapped prediction with normal prediction 0.529, with mirrored normal prediction 0.820.
=> Swapping ears mostly mirrors the predicted room left-right: model uses the left/right difference for spatial layout.

## 3. Remove a frequency band (zero spectrogram rows), d1 fixed scoring
| model | none | -0-1 kHz | -1-4 kHz | -4-8 kHz | -8-22 kHz |
|---|---|---|---|---|---|
| both | 0.500 | 0.510 | 0.483 | 0.413 | 0.392 |
| left | 0.427 | 0.431 | 0.403 | 0.380 | 0.355 |
| right | 0.454 | 0.454 | 0.428 | 0.382 | 0.372 |
=> Information is above 4 kHz; below 1 kHz is useless (slightly harmful). Caveat: zeroed bands are unusual inputs.

## 4. Error by true distance (both ears vs dummy, d1)
0-2 m (74% of pixels) 0.586 vs 0.517; 2-4 m 0.381 vs 0.182; 4-8 m 0.219 vs 0.002; 8-15 m 0.118 vs 0.008; 15-30 m ~0.
Mean abs error 0-2 m: 0.413 vs 0.355 (dummy slightly better). Audio's value is mainly 2-15 m, where the dummy is useless.

## 5. d1 by location (test split, fixed scoring)
Both ears beat dummy in all 7 locations (smallest Salle_Chevalier 0.450 vs 0.434). One-ear models fall below dummy in some (left: Attic, Outdoor, Chevalier; right: Chevalier). One seed.
