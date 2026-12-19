# Unseen room test (leave one location out), 2026-12-17
Kaggle background run "echo-depth-holdout" v1, both ears, seed 0, 60 epochs, best val epoch (val = the 6 training rooms only).
Score on ALL rows (train+val+test) of the held-out room. Dummy = median map of the 6 training rooms. Measured.

| unseen room | n | U-Net d1 | dummy d1 | gain | U-Net RMSE | dummy RMSE |
|---|---|---|---|---|---|---|
| Attic | 64 | 0.460 | 0.373 | +0.087 | 1.100 | 1.250 |
| Salle_Chevalier | 193 | 0.476 | 0.420 | +0.056 | 1.031 | 1.066 |
| Salle_des_Colonnes | 401 | 0.411 | 0.365 | +0.046 | 2.518 | 2.815 |
| 3rd_Floor_Luxembourg | 476 | 0.457 | 0.406 | +0.051 | 1.091 | 1.146 |
| Outdoor_Cobblestone_Path | 627 | 0.379 | 0.368 | +0.011 | 5.144 | 5.302 |
| V119_Cake_Corridors | 695 | 0.459 | 0.377 | +0.082 | 1.273 | 1.394 |
| 2ndFloorLuxembourg | 664 | 0.389 | 0.356 | +0.033 | 1.460 | 1.444 |
| mean of 7 rooms | | 0.433 | 0.381 | +0.052 | | |

Seen rooms (normal split, 3 seeds): U-Net 0.476 vs dummy 0.380, gain +0.096.
Takeaways: audio beats dummy in all 7 unseen rooms (d1); about half the seen-room gain survives (0.052 / 0.096).
Smallest gain outdoors (+0.011), no walls to echo off. RMSE better in 6 of 7 (2ndFloor slightly worse).
Caveats: one seed only; small rooms (Attic n=64) are noisy; 2ndFloor last epoch d1 collapsed to 0.306, best val epoch 58 used.
