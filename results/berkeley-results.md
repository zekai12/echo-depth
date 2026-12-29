# First test of the sonar layer on real recordings (Berkeley), 2026-12-28

Kaggle notebook "echo-depth-berkeley" (GPU T4 x2, 3.3 hours). Code: main at d7eb77f, cell in notebooks/berkeley_cell.txt. Recordings: BatVision V1 (UC Berkeley, Brunetto et al., IROS 2023), our small copy with depth maps of 256 x 256.

## What was compared
- x: the best recipe from Paris. A U-Net with a ResNet34 encoder pretrained on photos, odds for 64 distances, mirrored rooms, one blanked frequency band. It sees the authors' spectrogram.
- new: the same network with new sound pictures. All recordings start at the direct sound, there is a close-up of the first 8 m, and a picture of the delay between the ears.
- beam: the same as new, plus the sonar layer (Beam in echo_model.py). For every tile of the picture and every candidate distance it looks at the moment when an echo from there would arrive.
- geo: the sonar layer alone, without a U-Net (0.68 M parameters instead of 24.4 M).
- small: 2,000 training recordings, about as many as Paris has, 40 rounds. big: 8,000 recordings, 12 rounds.

Training and validation recordings come from two parts of one floor, the 800 test recordings from 24 walks on another floor. So every test score here is for rooms the network has never heard. The setup is chosen by validation, the test score is only reported.

Pixels at the 12 m limit are left out here. So these scores cannot be compared with the published ones for Berkeley. The next run is scored like the papers.

## Results
d1 = share of the points within 25% of the true distance. RMSE in metres. "With mirror" = average of the answers for the recording and for its mirror image.

| model | training recordings | runs | val d1 | test d1 | each run | test RMSE | with mirror: d1 | RMSE |
|---|---|---|---|---|---|---|---|---|
| average room, no sound | 2,000 | | | 0.396 | | 1.359 | | |
| x | 2,000 | 2 | 0.551 | 0.494 | 0.484 0.505 | 1.267 | 0.512 | 1.220 |
| new | 2,000 | 2 | 0.542 | 0.499 | 0.491 0.506 | 1.238 | 0.516 | 1.208 |
| beam | 2,000 | 2 | 0.554 | 0.506 | 0.499 0.513 | 1.241 | 0.526 | 1.224 |
| **geo** | 2,000 | 2 | **0.576** | **0.531** | 0.530 0.531 | 1.214 | **0.539** | 1.200 |
| x | 8,000 | 1 | 0.550 | 0.495 | | 1.308 | 0.513 | 1.239 |
| beam | 8,000 | 1 | 0.569 | 0.531 | | 1.146 | 0.549 | 1.124 |
| geo | 8,000 | 1 | 0.578 | 0.517 | | 1.321 | 0.533 | 1.313 |

Two runs combined (2,000 recordings, odds multiplied with those of the mirrored recording, likeliest distance):

| model | val d1 | test d1 | d2 | d3 | RMSE |
|---|---|---|---|---|---|
| x | 0.584 | 0.527 | 0.733 | 0.838 | 1.172 |
| new | 0.572 | 0.531 | 0.740 | 0.841 | 1.165 |
| beam | 0.591 | 0.541 | 0.732 | 0.834 | 1.182 |
| **geo** | **0.594** | **0.549** | 0.739 | 0.839 | 1.177 |

## Differences with 95% intervals (whole stretches of recordings redrawn)
| first minus second | single models, d1 | two runs combined, d1 |
|---|---|---|
| new - x | +0.004 [-0.017, +0.028] | +0.003 [-0.006, +0.012] |
| beam - new | +0.007 [-0.016, +0.031] | +0.010 [-0.003, +0.023] |
| beam - x | +0.011 [-0.013, +0.037] | +0.013 [-0.001, +0.027] |
| **geo - x** | **+0.037 [+0.017, +0.057]** | **+0.022 [+0.007, +0.036]** |
| x, 8,000 - 2,000 recordings | +0.001 [-0.019, +0.018] | |
| **beam - x, 8,000 recordings** | **+0.035 [+0.013, +0.056]** | |
| geo - x, 8,000 recordings | +0.022 [-0.003, +0.044] | |

The intervals say how much the choice of test recordings matters. They do not contain the luck of the random start, and with one or two runs per setup that is another 0.01 or so.

## Conclusions (interpretations marked)
- The sonar layer alone beats the best recipe from Paris on a floor it has never heard, with 36 times fewer parameters. This is its first test on real recordings.
- It does not have to be alone: with 8,000 recordings, U-Net and sonar layer together are as good on the test (0.531) and have the lowest RMSE of all single runs (1.146). With 2,000 recordings the sum is not shown to be better than the U-Net alone. Interpretation: with few recordings the U-Net learns the rooms by heart, and that spoils the sum.
- The new sound pictures alone change nothing that can be measured. It is the geometry in the layer that helps, not the pictures.
- Four times as many recordings from the same rooms bring nothing for the U-Net (+0.001). Interpretation: the number of different rooms is the limit, not the number of recordings. That is also the reason to try simulated rooms.
- RMSE does not improve (geo - x: +0.004 [-0.045, +0.055] with two runs combined). The gain is in how many points are right, not in how far off the wrong ones are.
- Every model loses 0.04 to 0.06 from validation (same floor) to test (another floor).
- Next: all 39,564 recordings, scored like the papers, and the sonar layer with walls as mirrors and far echoes made louder (results/simulated-rooms-results.md).
