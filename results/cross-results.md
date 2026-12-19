# Cross country test: Berkeley (BV1) models scored on Paris (BV2), 2026-12-18

Kaggle notebook "echo-depth-cross", cross_bv1_bv2.py (commit c1c98ac), 28 min GPU. Models: bv1_both_s0 (best val epoch 7), bv1_left_s0 (epoch 24), seed 0. No Paris data used for training. All 3,120 Paris samples, depth clipped at 12 m.
Calibration from audio only: Berkeley clips 4,410 samples; direct sound at sample 998 (Berkeley) vs 364 (Paris), so Paris is delayed by 634 samples (14.4 ms); loudness nearly equal (factor 0.88).

| | RMSE m | d1 |
|---|---|---|
| Berkeley U-Net both, raw | 2.083 | 0.280 |
| both, + level matched | 2.146 | 0.282 |
| both, + level + onset matched | 1.899 | 0.345 |
| both, aligned, WRONG audio | 2.144 | 0.312 |
| Berkeley U-Net left, aligned | 2.170 | 0.305 |
| left, aligned, WRONG audio | 2.461 | 0.275 |
| Berkeley dummy (no Paris data) | 1.939 | 0.278 |
| Paris dummy (Paris train depth) | 1.812 | 0.380 |

By location (d1, both aligned / Berkeley dummy / Paris dummy): 2ndFloor 0.313/0.263/0.363, 3rdFloor 0.361/0.302/0.411, Attic 0.372/0.317/0.374, Outdoor 0.371/0.272/0.371, Chevalier 0.384/0.317/0.421, Colonnes 0.339/0.274/0.367, V119 0.331/0.271/0.379.

Measured:
- Without timing alignment the Berkeley model transfers nothing (0.280 vs dummy 0.278). Lining up the direct sound lifts d1 to 0.345. Loudness matching does nothing.
- Right audio beats wrong audio by +0.033 (both) and +0.030 (left): some sample specific information transfers across countries and hardware.
- Beats the fair Berkeley dummy in all 7 Paris locations; never beats the Paris dummy (ties in Attic and Outdoor).
Interpretation (assumption): the model reads echo arrival times relative to the direct sound, so a 14 ms offset in when recording starts breaks it.
Caveats: one seed; onset found by a simple half-peak rule; Berkeley sample rate assumed 44.1 kHz; different cameras and fields of view; REL not used (released resize inflates it).
