# Five ideas and twenty four smaller changes, tested in simulated rooms, 2026-12-28

Everything on this page is simulation, except the table with seven real rooms at the end. It says which ideas are worth GPU hours, not how well the network sees a real room.

## The test
- Simulated rooms: boxes with furniture, the two ears of the recorder and its loudspeaker somewhere in the room, looking anywhere. Every echo arrives at each ear at its own time, filtered by an ear shape, with reverberation and noise on top.
- Network: the sonar layer alone (Beam in echo_model.py), made smaller so that it trains on a CPU: 32 distances, sound pictures of 128 x 128, 5 rounds through 1,500 recordings. Validation and test recordings (250 each) are from rooms that were not in training.
- Score: d1, the share of points within 25% of the true distance. The average room without any sound scores 0.260.

## Results
| setup | tries | val d1 | test d1 |
|---|---|---|---|
| sonar layer as it was | 2 | 0.684 0.674 | 0.675 0.677 |
| 1. undo the sweep of the chirp | 1 | 0.684 | 0.678 |
| 2. walls are mirrors, 7 directions, floor and ceiling | 2 | 0.705 0.707 | 0.689 0.689 |
| 2b. the same with 13 directions | 1 | 0.703 | 0.693 |
| 3. louder with distance | 1 | 0.688 | 0.695 |
| 4. idea 2, and only the first surface along each line of sight | 1 | 0.702 | 0.692 |
| log loudness instead of loudness | 1 | 0.651 | 0.648 |

Only 16 rooms to learn from instead of about 375 (1 try each, a second try of "2 and 3 together" gave 0.716 and 0.712):
| setup | val d1 | test d1 |
|---|---|---|
| sonar layer as it was | 0.691 | 0.682 |
| 2. walls are mirrors | 0.703 | 0.694 |
| 2 and 3 together | 0.723 | 0.715 |
| 2 and 3, and labels half as wide (8% instead of 16% of the distance) | 0.727 | 0.718 |
| 2 and 3, and rooms stretched to other sizes at random in training | 0.718 | 0.707 |
| 2 and 3, and both | 0.728 | 0.711 |
| 2 and 3, and one and a half times as many numbers in the layer | 0.723 | 0.708 |
| 2 and 3, and the layer also hears how the whole recording sounds | 0.709 | 0.705 |
| 2 and 3, and the loudness of the pitches varies at random in training (3 dB, a smooth curve) | 0.711 | 0.705 |
| 2 and 3, and three sets of weights for the directions instead of one | 0.708 | 0.702 |
| 2 and 3, and a tenth of the numbers dropped at random in training | 0.721 | 0.714 |
| 2 and 3, and bigger steps (learning rate 0.003 instead of 0.001) | 0.698 | 0.695 |

Can a simulator help when there are few real rooms? Two simulators, written separately, with different ear shapes, loudspeaker positions, furniture and echoes. One plays the real world (the 16 rooms above, ideas 2 and 3 switched on), the other one is the simulator in simulate_rooms.py:
| training | tries | val d1 | test d1 |
|---|---|---|---|
| only the 16 rooms | 2 | 0.723 0.716 | 0.715 0.712 |
| 30% of every round from the other simulator | 2 | 0.680 0.672 | 0.667 0.645 |
| 50% of every round from the other simulator | 2 | 0.662 0.665 | 0.645 0.639 |
| only the other simulator (8 rounds) | 1 | 0.372 | 0.391 |
| the other simulator first (8 rounds), then the 16 rooms (5 rounds) | 2 | 0.733 0.721 | 0.717 0.715 |
| the same, with 30% mixed in | 1 | 0.710 | 0.693 |

Longer training in a more realistic world (2,000 recordings with furniture, 16 rounds, the average room scores 0.308, 1 try each):
| setup | after 1 round, test d1 | after 16 rounds, val d1 | after 16 rounds, test d1 |
|---|---|---|---|
| sonar layer as it was | 0.447 | 0.638 | 0.635 |
| 2. walls are mirrors | 0.497 | 0.636 | 0.646 |
| 3. louder with distance | 0.451 | 0.636 | 0.649 |
| 2 and 3 together (15 rounds) | 0.541 | 0.638 | 0.648 |

All ideas at once: try_ideas.py trains 16 small layers, each with another half of 8 ideas switched on, and works out what every idea does. Here with 2,004 simulated recordings and only 4 minutes of training per setup (a trial of the method, before it runs on real recordings):
| idea | val d1 | test d1 |
|---|---|---|
| walls are mirrors | +0.049 +-0.023 | +0.050 +-0.020 |
| louder with distance | +0.036 +-0.021 | +0.034 +-0.022 |
| holes: their edges left out (there are no holes in simulated maps, so this must be zero) | +0.004 +-0.018 | +0.005 +-0.020 |
| loudness of the pitches varies | +0.010 +-0.019 | +0.005 +-0.020 |
| hears the room as a whole | +0.005 +-0.019 | +0.006 +-0.019 |
| a band of pitches is blanked | +0.005 +-0.019 | +0.005 +-0.019 |
| a tenth of the numbers dropped | -0.009 +-0.018 | -0.005 +-0.019 |
| rooms stretched to other sizes | -0.005 +-0.018 | -0.000 +-0.019 |

The numbers after +- are 95% intervals. The method finds the two ideas that helped in the tables above and nothing else.

A second set of eight ideas, tried in the same way. They change the inside of the layer or its training goal. "Walls are mirrors" and "louder with distance" are on in all 16 setups, and every setup hears 6,000 recordings (3 rounds, about 10 minutes):
| idea | val d1 | test d1 |
|---|---|---|
| hears before and after: every moment also hears a fifth of the recording before and after it | +0.016 +-0.015 | +0.012 +-0.011 |
| starts from the average room, and the sound corrects it | +0.016 +-0.015 | +0.016 +-0.011 |
| 32 bands of pitches instead of 16 | +0.007 +-0.016 | +0.011 +-0.011 |
| square root of the loudness, so that weak echoes count more | +0.005 +-0.014 | +0.001 +-0.011 |
| training goal closer to d1: also the share of the odds that is more than 25% off | +0.002 +-0.015 | +0.003 +-0.010 |
| two more looks at the neighbouring tiles and distances | -0.004 +-0.015 | -0.003 +-0.010 |
| learned edges instead of smooth enlarging (as in RAFT, Teed and Deng 2020) | -0.005 +-0.015 | +0.001 +-0.010 |
| every distance also hears what the whole picture says about it | -0.005 +-0.015 | -0.011 +-0.011 |

The first two help a little, about one and a half points each. An echo can be the echo of an earlier echo, and that can only be told by listening to more than one moment. The rest is within the noise. The same ideas are tried on real recordings next, with two others in place of the average room (which is in the first set there) and the whole picture: the layer finds out by itself where the ears sit below the camera, and a stretch of time is blanked in training.

Then a check that is closer to the real recordings: 16 rooms to learn from (1,600 recordings), 125 other rooms for validation and test (248 and 252 recordings), and one rig for all of them, with the camera 25 cm above and 10 cm ahead of the ears. The layer assumes that camera and ears are in the same place. Two tries each, 5,000 recordings heard, scores averaged with those of the mirrored recording:
| setup (walls are mirrors and louder with distance in all of them) | val d1 | test d1 |
|---|---|---|
| nothing else | 0.611 0.617 | 0.592 0.611 |
| finds out by itself where the ears sit | 0.612 0.618 | 0.592 0.612 |
| is told where the ears sit | 0.615 0.616 | 0.601 0.609 |
| hears before and after, up to a fifth of the recording away | 0.627 0.636 | 0.621 0.630 |
| the same, up to three fifths of the recording away | 0.624 0.625 | 0.617 0.620 |
| hears before and after, 32 bands of pitches, starts from the average room | **0.642 0.634** | **0.643 0.634** |

Where the ears sit does not matter: even the setup that is told the truth is not better. Hearing before and after brings 2 points here, too, and a fifth of the recording is enough. All three helpful ideas together bring 2.5 points on validation and almost 4 on the test.

A third set of eight ideas, tried in the harder check above: 16 rooms to learn from, 125 other rooms for validation and test. "Walls are mirrors", "louder with distance" and "hears before and after" are on in all 16 setups, and every setup hears 5,000 recordings:
| idea | val d1 | test d1 |
|---|---|---|
| neighbour directions sound alike: what is learned per direction is learned for 5 x 5 directions only and blended in between | +0.006 +-0.015 | +0.004 +-0.014 |
| every moment can listen to all other moments (attention) | +0.003 +-0.014 | -0.000 +-0.014 |
| weights are pulled towards zero (weight decay) | -0.002 +-0.014 | +0.004 +-0.014 |
| the distances of a tile compare notes (attention along the line of sight) | -0.003 +-0.014 | -0.009 +-0.014 |
| the corners with floor and ceiling echo too (two bounces) | -0.005 +-0.015 | -0.001 +-0.015 |
| sound against the average sound: what is in every recording is taken out | -0.005 +-0.017 | +0.008 +-0.018 |
| blends of two recordings in training (mixup) | -0.008 +-0.013 | -0.008 +-0.016 |
| one ear is switched off in every fifth training recording | -0.013 +-0.015 | -0.018 +-0.014 |

None of them helps here. Switching off one ear in every fifth recording seems to make it worse, the others are within the noise.

Two more checks with these small networks:
- The average of the weights over the end of the training instead of the best moment (as in SWAD, Cha et al. 2021): about a tenth of the training: -0.002 +-0.001 on validation and -0.001 +-0.001 on the test; about a fifth of the training: -0.007 +-0.003 on validation and -0.005 +-0.002 on the test. The steps get smaller towards the end of the training anyway, and that already does the same job. It stays in the code (--average), because it is said to help in places a network has never seen, and in Berkeley the test is on another floor.
- Does the network know when it is right? Nine of them together, 252 test recordings: 63% of all points are within 25% of the truth, 81% of the half it is surer about, 88% of the surest quarter and 93% of the surest tenth. So a robot could use the sure points and leave out the rest. gallery_bv2.py --sure draws them.

## The ideas
1. The chirp rises from 20 Hz to 20 kHz in 3 ms, so the low pitches of an echo come back before the high ones and smear it over half a metre of distance. Radar and sonar machines undo that first.
2. A smooth wall is a mirror for sound. Its echo comes from the point nearest to the ears, not from the place the camera looks at, and that point is often outside the picture. The old layer only listened for echoes from the place itself. Now it also asks, for every tile and distance: if this place was part of a flat wall that faces a certain way, when would the echo of that wall come back?
3. Sound spreads out, so echoes from far away are weak. Ultrasound and sonar machines turn the volume up with time. Here every column of the spectrogram is multiplied by its distance.
4. What the camera sees is the first surface along each line of sight. The network was forced to answer in that way.
5. The network gives every pixel its own answer, so its walls are bumpy. flat_walls.py looks for the box (four walls at right angles, floor, ceiling) that agrees best with the answers of all pixels together, and draws that. Nothing is trained for it.

## Idea 5: flat walls
Before and after, the same network:
| rooms | d1 | RMSE | surfaces that face the right way within 22.5 degrees |
|---|---|---|---|
| 250 simulated test recordings | 0.629 to 0.629 | 0.917 to 0.904 m | 37% to 54% |
| 7 real ones from Paris (one per room, the numbers inside figures/gallery_3d.html) | 0.518 to 0.517 | not measured | 35% to 53% |

The real test is small and the page holds no odds, so a bell around the published answer was used in their place. The simulated rooms are boxes, so the first row is the easy case. Of the seven real recordings the one outdoors got worse (d1 0.31 to 0.25).

## What we take from it (interpretations marked)
- Ideas 2 and 3 learn faster. After one round, idea 2 is 0.05 to 0.10 ahead. Interpretation: without it, the layer has to learn from examples what the geometry already says.
- After long training the validation scores are the same (0.636 to 0.638) and the test scores 0.01 to 0.015 higher. With one try each that can be luck. So with plenty of different rooms a small gain is the most we expect.
- Ideas 1 and 4 bring nothing, so they are not in the code. Listening to the same recording three times, as it is and stretched as if the room was 8% smaller and 9% bigger, and combining the answers brings nothing either (test d1 0.628 instead of 0.629).
- With only 16 rooms, which is closest to the real data, ideas 2 and 3 together gain 0.03. None of the eight changes tried on top of them makes a clear difference for the better.
- That does not settle it for real rooms: the simulated walls all sound alike and the simulated depth maps have no holes, so changes aimed at those two things can't show here. They get a test on real recordings.
- Rooms from another simulator do not replace real ones. Mixed into the training they make the score 0.05 to 0.07 worse. The network learns how that simulator sounds, and it sounds different.
- Practising in the other simulator first and then learning from the 16 rooms gives a head start (0.03 to 0.04 after 2 of 5 rounds). At the end 0.002 to 0.003 of it are left on the test. With 5 times fewer recordings (300) practice was worth more: 0.681 instead of 0.634 (test of 26 December, older layer, one try each).
- Of the second set, two ideas bring about 0.015 each: hearing what comes before and after, and starting from the average room. Of the third set nothing helps.
- With one or two tries per setup, differences of about 0.01 can be luck.
- Idea 5 makes the rooms look like rooms and costs no accuracy on average. It does not make the distances better.
- Next: ideas 2, 3 and 5 on real recordings, 39,564 of them from Berkeley, and a small copy of the layer that tries all three sets of smaller changes on the same recordings (try_ideas.py).
