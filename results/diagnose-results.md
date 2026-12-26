# Where the points are lost (Paris BV2 test), 2026-12-23

Kaggle notebook "echo-depth-diagnose" (CPU only, 677 s), no training. Network = old baseline, 3 runs averaged (order check passed: d1 0.505). Script: diagnose_bv2.py. Released scoring.

## A. Copying depth maps
| method | d1 | RMSE m |
|---|---|---|
| dummy (median training map) | 0.380 | 2.480 |
| network, 3 runs averaged | 0.505 | 2.110 |
| copy the training map nearest in time (cheat) | 0.321 | 2.820 |
| copy the training map that fits best (cheat, limit of looking up) | 0.687 | 2.407 |
| copy the training map that sounds most alike | 0.345 | 3.115 |
| median of the 20 training maps that sound most alike | 0.389 | 2.459 |

- Every test recording is more than 10 s away from the nearest training recording, so the network can't score by remembering a neighbour.
- The training recording that sounds most alike is from the same room in 49% of the cases.
- Copying the true map of the previous test recording: d1 0.960 if it is up to 0.6 s earlier (349 cases), 0.910 for 0.6 to 1.1 s (36 cases), 0.682 for 1.1 to 3 s (35 cases).

## B. What the network gets wrong (coarse part corrected with the truth, detail left as it is)
| corrected part | d1 | RMSE m |
|---|---|---|
| nothing | 0.505 | 2.110 |
| overall distance (1 x 1) | 0.553 | 2.067 |
| 2 x 2 layout | 0.628 | 1.902 |
| 4 x 4 layout | 0.742 | 1.698 |
| 8 x 8 layout | 0.840 | 1.440 |
| 16 x 16 layout | 0.904 | 1.100 |
| 32 x 32 layout | 0.931 | 0.865 |

The overall distance is right within a factor of 1.25 in 86% of the recordings, too near in 4%, too far in 10%.

## C. How much detail the score needs (the true map in n x n flat tiles)
| tiles | 1 x 1 | 2 x 2 | 4 x 4 | 8 x 8 | 16 x 16 | 32 x 32 | 64 x 64 |
|---|---|---|---|---|---|---|---|
| d1 | 0.302 | 0.437 | 0.661 | 0.830 | 0.903 | 0.929 | 0.940 |

## Conclusions
- Measured: most of the lost score is in the rough layout. A correct 4 x 4 layout would lift d1 from 0.505 to 0.742, the overall distance alone only to 0.553.
- Measured: sharper outlines are not the way to a better d1. A true map of 16 x 16 flat tiles already scores 0.903.
- Measured: neighbouring recordings show nearly the same view. Interpretation: that is why earlier echoes add so little (odds-results.md), and why 1,911 training recordings hold far fewer different scenes than that.
- Interpretation: ideas that teach the network the layout (more varied training rooms, a camera teacher, a better cue for left and right) have more to gain than ideas for finer detail.

Note: the Kaggle log printed "RMSE nan" for the dummy, because a few pixels never have a reading in training. Fixed in diagnose_bv2.py; the 2.480 above is from train_bv2.py.
