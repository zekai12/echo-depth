# What the echo maps get right and wrong (all 584 Paris test samples), 2026-12-19

Kaggle notebook "echo-depth-gallery" v3 (CPU), analyze_bv2.py (PR 6). Echo model = ensemble of 9 U-Nets (d1 0.505; order check passed). Every number is next to the no-audio dummy (median training depth map). Figure: figures/analysis.png.

| test | echo model | dummy (no audio) |
|---|---|---|
| 1. error on edge pixels (19% of pixels), mean abs (m) | 2.32 | 2.91 |
| 1. error on flat surfaces, mean abs (m) | 0.64 | 0.83 |
| 1. d1 on edges / on flat | 0.295 / 0.559 | 0.209 / 0.426 |
| 2. sharpness: as sharp as the true map blurred by Gaussian sigma | 10 px of 256 | (constant map) |
| 3. deepest third of view (left/centre/right), accuracy, all scenes | 66.8% | 46.1% (= always "most common") |
| 3. same, clear scenes only (71% of scenes) | 72.4% | 43.2% |
| 4. room size (median depth per scene), mean abs error (m) | 0.305 | 0.368 |
| 4. room size within 25% of true | 61.5% | 47.4% |
| 4. room size, Pearson r with true | 0.74 | -0.16 |

Room size error by location (m, echo / dummy): 2ndFloor 0.27/0.35, 3rdFloor 0.23/0.31, Attic 0.24/0.26, Outdoor 0.51/0.53, Chevalier 0.21/0.19, Colonnes 0.37/0.44, V119 0.18/0.29 (echo better in 6 of 7).
True deepest third: left 42%, centre 46%, right 12%.

Measured conclusions:
- Errors at object outlines are 3.6x those on flat surfaces (2.32 vs 0.64 m). Audio lowers both by about 20%.
- Echo maps keep only coarse shape: as sharp as the real depth blurred with sigma 10 px (about 4% of image width; full width at half maximum about 24 px).
- Echoes tell where the open space is: 67% correct vs 46% without audio (chance 33%).
- Echoes judge scene depth: correlation 0.74 with truth; the dummy cannot (about 0).
Caveats: one test set; neighbouring frames are similar, so samples are not independent; median scene depth is dominated by the nearby floor (camera low), typical values 1 to 1.6 m; edge threshold 0.5 m within 3 px is a choice; angles would need the camera's field of view (not used).
