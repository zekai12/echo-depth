# Eight ideas for the sonar layer on real recordings, 2026-12-29

Kaggle notebook "echo-depth-ideas" (no graphics card, 10.7 hours). Code: main after pull request 24, cell in notebooks/ideas_cell.txt. Recordings: BatVision V1 (UC Berkeley, Brunetto et al., IROS 2023), our small copy.

## In short
- None of the eight ideas makes the result better. At the end of the training every effect is below 1 point, inside the noise.
- One idea makes the training faster: a layer that treats walls as mirrors is 3.4 points better after the first 6,000 recordings and 0.4 points better at the end. In the simulated rooms it had brought 4.9 points, but those networks had only heard about 4,000 recordings. So the simulation was right about the start and says nothing about the end. This should matter for Paris, where there are only 1,911 training recordings.
- "Louder with distance" had brought 3.6 points in the simulated rooms and brings nothing here, early or late.
- All 16 networks end at the same level: d1 0.56 to 0.58 on the validation part, 0.51 to 0.54 on the test floor. Together they reach 0.590 and 0.553.
- So the network is not what holds the result back. The next step is to find out what does (why_bv2.py).

![What each idea brings in simulated rooms and on the real recordings](../figures/ideas-real.png)

## The test
- 16 small sonar layers (try_ideas.py), 145 minutes each on one processor core. Every idea is switched on in 8 of the 16 and off in the other 8, in such a way that the eight effects can be told apart.
- All 39,564 training recordings, 800 validation recordings from another part of the same floors, 1,200 test recordings from a floor that is never heard. The networks heard 33,000 to 44,000 recordings, that is about every recording once.
- d1 is the share of the points within 25% of the true distance. The average room without any sound gets 0.381 on the validation part and 0.390 on the test floor.

## What each idea brings
Points of d1 (1 point = 1% of the depth points), with the idea minus without it. +- is a 95% interval.

| idea | simulated rooms | real, after 6,000 recordings | real, at the end | real, at the end, with mirror | test floor, with mirror |
|---|---|---|---|---|---|
| walls are mirrors | +4.9 +-2.3 | **+3.4 +-1.2** | +0.4 +-0.8 | +0.4 +-0.6 | -0.5 +-0.9 |
| echoes made louder with distance | +3.6 +-2.1 | -0.3 +-1.2 | 0.0 +-0.8 | 0.0 +-0.6 | -0.4 +-0.9 |
| edges of holes in the depth maps left out | +0.4 +-1.8 | +0.2 +-1.2 | +0.2 +-0.8 | +0.2 +-0.6 | 0.0 +-0.9 |
| loudness of the pitches varies in the training | +1.0 +-1.9 | +0.3 +-1.2 | +0.1 +-0.8 | 0.0 +-0.6 | +0.3 +-0.9 |
| hears the room as a whole | +0.5 +-1.9 | +0.2 +-1.2 | -0.1 +-0.8 | -0.1 +-0.6 | +0.4 +-0.9 |
| a band of pitches is blanked in the training | +0.5 +-1.9 | +0.1 +-1.2 | -0.3 +-0.8 | -0.4 +-0.6 | +0.5 +-0.9 |
| rooms stretched to other sizes | -0.5 +-1.8 | -0.1 +-1.2 | +0.2 +-0.8 | +0.1 +-0.6 | -0.6 +-0.9 |
| starts from the average room | +1.6 +-1.5 | +0.2 +-1.2 | -0.4 +-0.8 | -0.5 +-0.6 | -0.2 +-0.9 |

The first seven simulated numbers come from one set of 16 networks, the last one from a second set. Both had 2,004 training recordings.

The lead of "walls are mirrors" gets smaller step by step: 3.4, 2.0, 1.5 and 1.0 points after 6,000, 12,000, 18,000 and 24,000 recordings. It also makes every step slower, so these networks heard 34,000 instead of 43,500 recordings in the same time.

## Several networks together
Odds of the recording and of its mirror image multiplied.

| networks | validation d1 | test d1 |
|---|---|---|
| one (average of 16) | 0.574 | 0.533 |
| the best 2 | 0.590 | 0.544 |
| the best 4 | 0.595 | 0.549 |
| the best 8 | 0.593 | 0.552 |
| all 16 | 0.590 | 0.553 |

Four networks are enough. The last twelve add nothing, so what is still wrong is wrong in most of them.

## What this does not show
- These scores are for 1,200 of the 5,038 test recordings, so they can't be compared with published scores yet.
- Ideas that need more recordings than we have, or a much bigger network, may still help.
