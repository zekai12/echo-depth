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
| 3 | Baseline that ignores the audio | next |
| 4 | Reproduce the published U-Net on BV2 | planned |
| 5 | Shuffle the audio: does the model really listen? | planned |
| 6 | One channel vs two | planned |
| 7 | Short report | planned |

## Data check (BV2, measured)
* 3,120 samples from 7 locations in Paris: train 1,911, val 625, test 584 (matches the paper).
* Audio: 44.1 kHz, stereo, 0.45 s per clip.
* Depth: 720 x 1280 pixels in millimetres; 16.6% of pixels have no reading and are left out of scoring.
* The test split is by recording time, so test rooms also appear in training. Results measure "same rooms, new moment", not new rooms.

## Data and credit
Data and the original baseline code come from the Audio-Visual BatVision Dataset by Amandine Brunetto, Sascha Hornauer, Stella X. Yu and Fabien Moutarde:

* Paper: https://arxiv.org/abs/2303.07257 (IROS 2023)
* Code: https://github.com/AmandineBtto/Batvision-Dataset
* Data: https://doi.org/10.57745/HYLZNL

No data is stored in this repository.

## Licence
The BatVision code and data are licensed CC BY-SA 4.0. This repository adapts that material and is shared under the same licence, CC BY-SA 4.0 (see `LICENSE`).
