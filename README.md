# Echo to depth

Can a model "see" a room by listening to its echoes?

This project trains a neural network to predict a depth map (how far away every point in view is) from two short audio recordings of a chirp and its echoes, one per ear. It uses the public BatVision V2 dataset and runs on Kaggle's free GPUs.

## Questions
1. Does the model predict depth clearly better than a baseline that ignores the audio?
2. How much accuracy is lost with one ear (one audio channel) instead of two?

## Status
| Stage | What | Status |
|---|---|---|
| 1 | Read the dataset, code and licence | done |
| 2 | Download BV2 and check the data | done |
| 3 | Baseline that ignores the audio | done |
| 4 | Reproduce the published U-Net on BV2 | next |
| 5 | Shuffle the audio: does the model really listen? | planned |
| 6 | One channel vs two | planned |
| 7 | Short report | planned |

## Data check (BV2, measured)
* 3,120 samples from 7 locations in Paris: train 1,911, val 625, test 584 (matches the paper).
* Audio: 44.1 kHz, stereo, 0.45 s per clip.
* Depth: 720 x 1280 pixels in millimetres; 16.6% of pixels have no reading and are left out of scoring.
* The test split is by recording time, so test rooms also appear in training. Results measure "same rooms, new moment", not new rooms.

## No-audio baseline (BV2 test, measured)
A "dummy" that predicts the same average room for every test sample, scored exactly like the authors' code.

| model | RMSE (m) | REL | log10 | d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| dummy: mean training map | 2.418 | 2.671 | 0.255 | 0.359 | 0.540 | 0.663 |
| dummy: median training map | 2.480 | 1.659 | 0.240 | 0.380 | 0.557 | 0.692 |
| paper U-Net, audio only (published) | 2.676 | 0.432 | 0.160 | 0.497 | 0.717 | 0.835 |

Surprise: the dummy beats the published audio model on RMSE, because RMSE rewards safe average guesses. The audio model wins clearly on every relative metric. So RMSE alone can't answer "does the audio help"; the plan is to judge it mainly on d1 and REL, with RMSE reported alongside.

## Data and credit
Data and the original baseline code come from the Audio-Visual BatVision Dataset by Amandine Brunetto, Sascha Hornauer, Stella X. Yu and Fabien Moutarde:

* Paper: https://arxiv.org/abs/2303.07257 (IROS 2023)
* Code: https://github.com/AmandineBtto/Batvision-Dataset
* Data: https://doi.org/10.57745/HYLZNL

No data is stored in this repository.

## Licence
The BatVision code and data are licensed CC BY-SA 4.0. This repository adapts that material and is shared under the same licence, CC BY-SA 4.0 (see `LICENSE`).
