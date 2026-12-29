# A layer that first works out the walls, and other ideas, 2026-12-29

Everything on this page is simulation. It says which ideas are worth a test, not how well the network sees a real room.

**A warning from the real recordings (29 December):** the first eight ideas from the simulated rooms have now been tested on the Berkeley recordings (16 small networks, 39,564 recordings, see berkeley-ideas-results.md). At the end of the training none of them helps, every effect is below 1 point. Walls that are mirrors bring 3.4 points after the first 6,000 recordings, nearly as much as in the simulated rooms, but then the networks without them catch up. Echoes made louder with distance bring nothing. So a gain on this page only counts once it is shown on real recordings, at the end of a long training.

## In short
- More than half of the lost points are on plain walls, not on furniture. So the sonar layer got a new part that first works out which walls are there, all around the robot, and only then draws the picture. In rooms from my own simulator it brings 3 to 5 points in every training, short or long (test d1 0.710 instead of 0.676 in the long ones). In harder rooms from another program it is 1 point (0.821 instead of 0.811).
- In my own rooms the same number of recordings from 1,600 rooms instead of 16 brings 3 more points when the training is long (0.741). In the harder rooms the step from 4 to 16 rooms brings 2 to 3 points, from 8 to 16 almost nothing. So it is open if the real training lacks rooms. The next notebook asks the real recordings.
- Rooms from the simulator, mixed in although they sound like another recorder, brought about 2 points in my own rooms and nothing in the harder ones (one try each).
- In the harder rooms, what faces the robot is nearly solved: walls 94% right, furniture 87%. 61% of all lost points are walls and furniture that are turned away, they send no clear echo back. A robot that moves can hear them from another side.
- Simulated rooms sound more real now: every surface has a measured material, and a copy of the real recorder hears them, measured from its own recordings and depth maps (a digital twin). A network that only ever learned from such rooms gets 0.81 in a test world that it has never heard, 0.64 without the copy and the fitted loudness, 0.86 if it learned from real recordings of that world. Mixed into a training on the real recordings of that world, such rooms bring 0.8 points. Without the copy they had cost 1.7.
- A robot that remembers its last three echoes hears 2 to 3 points more, if it knows how it has moved and has moved about 30 cm in between. It can hear its own movement, the way to 2 cm and the turning to 4 degrees, by comparing two echoes and two maps of walls. With that the gain is only about 1 point, and that is not certain yet.
- Little or nothing: also learning what is beside and behind the robot, a sharper picture of what both ears hear, a teacher that sees photos, learning from echoes without depth maps, two recordings laid over each other, and asking the network again with stretched recordings.
- My simulated rooms are boxes with walls like mirrors, and that is exactly what the new part assumes. The harder rooms show that the gain gets smaller when this is not so. The next test is on real recordings.

![Points right in new rooms during the training, and by what the points show](../figures/walls-first.png)

## The test
- The harder check of simulated-rooms-results.md: 16 simulated rooms to learn from (1,600 recordings), 125 other rooms for validation and test (248 and 252 recordings), and one recorder for all of them.
- Network: the small sonar layer of try_ideas.py that runs on a CPU, with the ideas that helped there switched on (walls are mirrors, louder with distance, hears before and after).
- Short trainings hear 5,000 recordings, long ones 25,000. The full network hears about 300,000 on a graphics card.
- Score: d1, the share of points within 25% of the true distance, averaged with the mirrored recording. The difference is always to the same network without the idea and with the same random start. +- is a 95% interval over rooms and tries.

## Where the points get lost
The test rooms were rebuilt exactly, so for every pixel we know what it shows. Three networks together, d1 0.632:

| what the pixel shows | share of the picture | right | costs |
|---|---|---|---|
| walls of the room | 74% | 71% | 21.5 points |
| furniture | 16% | 47% | 8.3 points |
| columns | 4% | 37% | 2.2 points |
| what is behind an open door | 3% | 15% | 2.5 points |
| floor | 3% | 50% | 1.5 points |
| ceiling | 1% | 34% | 0.8 points |

- A listener that hears nothing but walls, floor and ceiling, but those perfectly, would get 0.805. So plain walls are the problem, not furniture.
- Walls that face the robot are mostly right (81% within 15 degrees of straight ahead), walls at the side are not (53% at 60 to 90 degrees). A side wall runs almost along the line of sight, so a small error of its direction moves the end of the ray by metres.
- In 13% of the recordings the answer fits the room **behind** the robot better than the room ahead. There only 32% of the points are right, elsewhere 68%. A wall 2 m behind and a wall 2 m ahead sound almost the same: same moment, same delay between the ears. Only the loudness differs, because the loudspeaker faces ahead.

## Walls first
Until now every tile of the picture asked for itself which walls could explain the sound. Nothing made sure that all tiles believe in the same wall. The new part (`Outline` in echo_model.py, option `--outline 4`) works like this:
1. A map of all walls that could be there: 24 directions all around, also behind the robot, times 48 distances, plus the floor and the ceiling.
2. A smooth wall is a mirror for sound, so for each of them we know when its echo would come back. The map is filled with what is heard at that moment.
3. Three times every possible wall compares itself with its neighbours, with the opposite wall and with the walls at right angles, because rooms have square corners. This is a small graph neural network: every possible wall is a node, and the links are next to, opposite and at right angles.
4. The picture is drawn: every ray of the camera ends at the first wall, floor or ceiling that it meets.
5. The rest of the sonar layer gets this picture as a first guess and corrects it, for example where furniture stands.

The idea that echoes give away the walls of a room is not new: Dokmanić et al. (Acoustic echoes reveal room shape, PNAS 2013) work out empty rooms from the first echoes at several microphones. Here it is one step inside a network that learns from depth maps and that also has to draw furniture.

| short trainings (5,000 recordings heard) | tries | val d1 | test d1 |
|---|---|---|---|
| sonar layer as it was | 3 | 0.627 | 0.624 |
| **walls first** | 3 | 0.665 (+0.039 +-0.018) | 0.671 (+0.047 +-0.014) |
| the same, the drawn walls alone are also trained | 2 | 0.662 (+0.031 +-0.012) | 0.662 (+0.037 +-0.025) |
| without the look at the walls at right angles | 1 | 0.656 (+0.029 +-0.013) | 0.655 (+0.033 +-0.015) |
| five rounds of comparing instead of three | 1 | 0.651 (+0.025 +-0.016) | 0.648 (+0.027 +-0.014) |
| every wall drawn exactly where it stands, not on a grid | 1 | 0.657 (+0.031 +-0.016) | 0.661 (+0.040 +-0.016) |
| every place also hears which wall already explains an echo | 1 | 0.659 (+0.032 +-0.014) | 0.666 (+0.044 +-0.015) |

What got better, one network before and after: walls 70% to 75% right, floor 48% to 68%, side walls (60 to 90 degrees) 53% to 64%. Furniture did not change (47% and 46%). Nearly empty rooms went from 0.74 to 0.83, rooms with five or more things from 0.57 to 0.61.

| long trainings (25,000 recordings heard) | tries | val d1 | test d1 |
|---|---|---|---|
| sonar layer as it was | 2 | 0.661 | 0.676 |
| **walls first** | 2 | 0.692 (+0.032 +-0.017) | 0.710 (+0.034 +-0.016) |
| walls first with the sharper picture (next section) | 1 | 0.694 (+0.036 +-0.015) | 0.706 (+0.034 +-0.017) |

## A sharper picture of what both ears hear
- The chirp lasts 3 ms. In that time sound travels half a metre there and back, so echoes from things less than half a metre apart overlap. Undoing the sweep (pulse compression, as in radar and sonar) turns every echo into a short click.
- Then one ear is shifted against the other by every possible delay and the two are compared over only 9 samples (0.2 ms). Every echo becomes one dot: the column says how long the way was, the row from which side it came (`sound.meet`, option `--meet 12`).
- Does it show the walls? For 597 walls nearer than 5.5 m in 167 recordings we know where the dot must be. We compared the loudness there with the loudness at the places of all possible walls:

| what the network hears | true walls among the loudest 5% of all possible walls |
|---|---|
| pure chance | 5% |
| chirps, as until now | 17% |
| clicks, compared over 64 or 128 samples | 29 and 32% |
| clicks, shifted first, compared over 9 samples | 50 to 53% |

- So most walls near the robot stand out clearly. Still the network does not get better from it in short trainings: 

| short trainings (5,000 recordings heard) | tries | val d1 | test d1 |
|---|---|---|---|
| walls first | 3 | 0.665 (+0.039 +-0.018) | 0.671 (+0.047 +-0.014) |
| walls first with the sharper picture | 2 | 0.661 (+0.030 +-0.016) | 0.659 (+0.034 +-0.019) |
| only the sharper picture | 1 | 0.622 (-0.005 +-0.010) | 0.616 (-0.005 +-0.008) |

- In the long training there is no difference either (table above). So the network already gets out of the simple pictures what it can use, and the sharper one stays switched off.
- Cleaning the picture up echo by echo, as radio astronomers do (CLEAN), did not show more walls (43 to 47%).

## How the camera looks into the room: worth knowing, but not needed
To draw the floor at the right place (step 4 above) the layer would have to know how far the depth camera is tilted. It believes in a level camera, and nobody wrote down how the real one was mounted. `camera` in echo_model.py works out its tilt and its height from the depth maps: a floor is level, so with the right tilt taken out, near and far points of the floor are at the same height in all pictures.
- Made up cameras in simulated rooms: right to 0.25 degrees and 1 cm in five tries. If the height changes from picture to picture, it says that no floor stands out instead of making up an answer.
- It looked important. An empty test room, with walls, floor and ceiling given exactly, and a camera that looks 8 degrees down: 34% of the drawing is right if the layer believes in a level camera, 100% if it knows the tilt.
- But in a training it brings nothing. Camera 6 degrees down, 6,000 recordings heard: 0.704 in validation and 0.703 in the test when the layer knows the tilt, 0.706 and 0.705 when it does not (-0.002 +-0.004). The rest of the network learns from the depth maps where the floor is.
- The simulator (`simulate_rooms.py`) now also puts its camera at the height and the tilt of the real one, so that the floor is where it is in the real pictures. Short trainings can not show whether that helps, so it was not tested.

## More rooms: little in short trainings, 3 points in long ones
The same number of recordings (1,600), but from more rooms:

| rooms to learn from | tries | val d1 | test d1 |
|---|---|---|---|
| **short trainings, sonar layer as it was:** 16 rooms | 3 | 0.627 | 0.624 |
| 100 rooms | 2 | 0.631 (-0.000 +-0.010) | 0.623 (-0.002 +-0.017) |
| 400 rooms | 2 | 0.632 (+0.000 +-0.008) | 0.631 (+0.006 +-0.014) |
| 1,600 rooms | 2 | 0.637 (+0.006 +-0.013) | 0.626 (-0.000 +-0.014) |
| **long trainings, sonar layer as it was:** 16 rooms | 2 | 0.661 | 0.676 |
| 1,600 rooms | 1 | 0.685 (+0.027 +-0.017) | 0.709 (+0.037 +-0.020) |
| **long trainings, walls first:** 16 rooms | 2 | 0.692 | 0.710 |
| 1,600 rooms | 1 | 0.720 (+0.027 +-0.019) | 0.741 (+0.035 +-0.020) |

- In a short training every recording is heard three times, in a long one 16 times. Then the network starts to know its 16 rooms by heart: walls first gets 81% of the points in rooms from the training and 69% in new ones (without the mirrored recording).
- What gets better with 1,600 rooms, one walls first network each: walls 80% to 83% right, floor 72% to 83%, ceiling 39% to 70%, and the answer fits the room behind the robot in 7% of the recordings instead of 11%. Furniture stays at 45%.
- So in these rooms it is not recordings that are missing but places. That fits the first run in Berkeley: four times more recordings from the same rooms brought nothing. In the harder rooms it is less clear, see "Rooms or recordings?" below.

### Two ways to more places, and other ways against learning by heart
- **Simulated rooms mixed in** (letter M in try_ideas.py, `--data` with extra places in train_bv2.py). Here the 16 rooms play the real recordings, and the other rooms come from simulate_rooms.py, so they sound like another recorder. Half of the recordings of every step came from there. One long training: 0.702 in validation and 0.729 in the test, against 0.692 and 0.710 without. For the real training the simulator copies the sound of the real recorder first (listen_bv2.py).
- **Two rooms at once** (`--two_rooms`): one recording is laid over another. Sound adds up, and the camera would see whatever is nearer. That gives a room with the walls of both, without any simulator. It makes the network worse: two long trainings with it, 0.682 and 0.679 in validation, 0.695 and 0.682 in the test.
- More ideas against learning by heart, tested together: as few walls as possible, numbers left out at random, rooms stretched, the loudness of the pitches varied, a stretch of time or a band of pitches blanked, the drawn walls alone also trained. Long trainings with three or four of them at a time got 0.686 to 0.705 in validation and 0.699 to 0.717 in the test. No clear winner.
- Asking a trained network five times, with the recording stretched a little so that the room looks 10 or 20% bigger or smaller, and putting the answers together: no gain (0.692 and 0.702 instead of 0.693 and 0.706). It makes the same mistakes every time.

## A harder test, with a room program that is not mine
Everything above was tested in rooms from the same small simulator that also made the training rooms: boxes, often with a second room behind an open door, and with furniture. Would the gains hold in other rooms, heard by another robot? So here are two more test worlds.

- **Second world.** The echoes come from pyroomacoustics (Scheibler et al., 2018), an open program that many researchers use. The rooms are L shaped, have a wall that is turned, a niche or a cut corner, and only 15% are simple boxes. Every surface has a material from the table of that program. One recorder with its own made up loudspeaker and ears hears all of them.
- **Third world.** The same rooms, but heard by measured ears: the artificial head KEMAR, which the MIT measured in 710 directions (Gardner and Martin, 1994). The loudspeaker has two drivers next to each other in a small cylinder like the one in Berkeley, worked out from physics: high pitches go straight ahead, low ones everywhere.

In both there are 1,600 recordings from 16 rooms to learn from, and 252 from 63 other rooms each for validation and test. The trainings hear 25,000 recordings, those on simulated rooms only 12,000.

### Does the new layer still help?
| second test world, 16 rooms to learn from | val d1 | test d1 | against the first line |
|---|---|---|---|
| sonar layer as it was | 0.829 | 0.811 |  |
| **walls first** | 0.836 | 0.821 | +0.8 +-0.6 points |
| walls first, plus simulated rooms with a material for every surface | 0.835 | 0.807 | +0.1 +-0.7 points |

Yes, but less than in my own rooms: 1 point on the test rooms (0.821 instead of 0.811), +0.8 +-0.6 points over validation and test together. Simulated rooms with materials, mixed into the training as every second recording, bring nothing here. In my own rooms they had brought 2 points.

Where are the points lost? The 252 test places were built again to see what every ray of the camera hits (second world, average over tiles of 4 x 4 points):

| What the camera sees | Share of the picture | Right without the new layer | Right with it | Share of all that is lost |
|---|---|---|---|---|
| walls that send a clear echo back | 65% | 92% | 94% | 21% |
| walls that no line from the robot meets at a right angle: no clear echo | 5% | 43% | 39% | 16% |
| furniture, the side that is seen faces the robot: a clear echo | 9% | 86% | 87% | 6% |
| furniture, the side that is seen is turned away: no clear echo | 11% | 24% | 23% | 45% |
| round columns and tops of furniture | 2% | 50% | 43% | 7% |
| floor and ceiling | 8% | 92% | 91% | 4% |

So what faces the robot is nearly solved, and the new layer helps exactly there. 61% of everything that is lost is on 16% of the picture: walls and furniture that are turned away. They act like a mirror that is not turned towards you, the sound goes somewhere else. From another place the same side can send a clear echo. That is the best reason for a robot that remembers what it heard a moment ago (next section).

### Which simulated rooms help most?
A study from 2022 (Srivastava et al., arXiv 2207.09133) trained networks on simulated rooms only and tested them on real recordings. With one hardness for all walls the mistakes were largest, with real materials for every wall smaller, and with a measured loudspeaker smaller still. So the simulator learned three things today:

1. **Materials** (`--materials`): every wall, the floor, the ceiling and every piece of furniture has its own, with measured absorption.
2. **Loudness** (`--fit`): the echoes get as loud as the real ones at five pitches, near and far. Before that they were 10 dB and more too loud at low pitches and far away.
3. **A copy of the recorder** (`twin_bv2.py`, `--twin`), see below.

The hardest test for them: a network that learns from simulated rooms only and then listens to the third world, from which it never heard a recording.

| third test world, only simulated rooms to learn from | val d1 | test d1 | against the first line |
|---|---|---|---|
| materials for every surface | 0.638 | 0.640 |  |
| materials and fitted loudness | 0.714 | 0.679 | +5.7 +-1.6 points |
| heard by the first copy of the recorder | 0.726 | 0.704 | +7.6 +-1.9 points |
| heard by the second copy | 0.789 | 0.768 | +14.0 +-2.0 points |
| heard by the third copy | 0.813 | 0.792 | +16.4 +-2.1 points |
| **heard by the fourth copy** | 0.816 | 0.808 | +17.3 +-2.1 points |

Every step helps, in the same order as in that study: 5.7 points for the loudness, 1.9 more for the first copy of the recorder, 6.4 more for the second, 2.4 more for the third, 0.9 more for the fourth (validation and test together). Trained on 1,600 real recordings of that world the network gets 0.864. So 77% of the gap between simulated and real recordings is closed. The real recordings were only used to measure the recorder, this network never heard one of them.

| third test world, real and simulated rooms together | val d1 | test d1 | against the first line |
|---|---|---|---|
| **walls first**, 16 rooms, 50,000 recordings heard | 0.868 | 0.863 |  |
| **walls first, 16 rooms and 1,600 simulated rooms** heard by the third copy of the recorder, 25,000 recordings from each | 0.877 | 0.871 | +0.8 +-0.6 points |

| without a copy of the recorder | val d1 | test d1 | against the first line |
|---|---|---|---|
| walls first, 16 rooms, 25,000 recordings heard | 0.864 | 0.864 |  |
| walls first, 16 rooms and 1,600 simulated rooms with a material for every surface, 12,500 recordings from each | 0.852 | 0.843 | -1.7 +-0.6 points |

And together with real recordings? Here every second recording of the training comes from a simulated room. Without a copy of the recorder that cost 1.7 points: the rooms sounded too different, and the network hears only half as many real recordings in the same time. Heard by the third copy they bring 0.8 points, although the real ones are still halved. So it all depends on how real they sound (one try each). Whether they help on the recordings from Berkeley is one of the questions of the next notebook.

### A digital twin of the recorder
What do the loudspeaker and the ears of the robot do to an echo from the left, at 8 kHz? Nobody measured it, and the robot is far away. But the recordings themselves tell it: the depth map shows where a wall is, so it is known when its echo comes back and from which direction. `twin_bv2.py` finds the flat walls in all depth maps, cuts their echoes out of the recordings and takes the middle loudness of hundreds of them for each direction, pitch and ear. The time of the echoes shows where the loudspeaker sits.

![Measured loudness of echoes by direction](../figures/twin-test-world.png)

*The third test world, measured every 5 degrees. Walls on the right sound up to 20 dB louder in the right ear: the head is in the way. High pitches come back best from straight ahead, where the loudspeaker points. The stripes between 10 and 15 kHz come from its two drivers: in some directions their sound cancels out.*

Then the simulator copies this recorder, measures its own recordings in the same way and corrects every direction until both sound the same. In the third world the truth is known, so the copy can be checked:

- The loudspeaker: found 12 cm ahead of the ears and 4 cm below them, the truth is 12 and 5. The echoes come within 0.3 cm of the way that the depth maps say.
- The loudness: 4 to 10 dB off at first, 1 to 2 dB after two rounds. The first measurement alone is not enough, because the direct sound behind the loudspeaker has hardly any high pitches to compare with.
- With depth maps as rough as those of a stereo camera (noise and holes) the table changes by less than 1 dB.

### What is still wrong with the copy?
A direct test needs no training: the network that learned from the true recorder of the third world listens to the copy, in the same rooms. A perfect copy would make no difference. Then only one part of the echoes comes from the copy and the rest from the true recorder (test d1, 63 places, one in every test room):

| heard by the copy instead of the true recorder | second copy | third copy | fourth copy |
|---|---|---|---|
| nothing | 0.848 | 0.848 | 0.848 |
| **everything** | **0.633** | **0.743** | **0.781** |
| walls and furniture ahead | 0.778 | 0.770 | 0.799 |
| what comes from behind the robot | 0.708 | 0.843 | 0.842 |
| floor, ceiling, and walls together with them | 0.842 | | |
| scattered sound | 0.835 | | |

All echoes 3 dB louder, a random change of 2 dB at every pitch or 5 mm more way make no difference at all (0.848 to 0.852). So the network does not mind small mistakes, but it needs the right balance between ahead and behind:

- **Second copy**: also measures low pitches, the exact moment of an echo in each ear, and echoes off two surfaces. But behind the robot, where the camera sees nothing, it had to guess, and these echoes were 4 to 10 dB too loud.
- **Third copy**: the camera does see walls that pass by the robot and go on behind it. Their nearest point lies up to 115 degrees to the side, so the loudness can be measured there, too, and farther behind it hardly changes.
- **Fourth copy**: a sharper table. The two drivers of the loudspeaker make high pitches change every few degrees, so with enough walls only those within 2.6 degrees count. For its training it also got a loss of its own after two, three and more bounces: with one loss for all, echoes from 3 to 4 m were 6 to 9 dB too quiet.

One more thing is only switched on for the real recorder. An echo that comes back from ahead after two bounces between facing walls left the loudspeaker to the back, where it is much weaker. The third world does not have this effect (my script for it lets every echo leave in the direction it comes back from), so this part is checked by following 7,100 echoes around the room, but not by a training.

## Rooms or recordings? The same question in the harder rooms
The third test world (rooms from another program, heard by measured ears), one training each, all equally long (every network hears 12,000 recordings), with the mirrored recording:

| what the network learns from | val d1 | test d1 |
|---|---|---|
| 100 recordings from 16 rooms | 0.769 | 0.784 |
| 400 recordings from 4 rooms | 0.791 | 0.804 |
| 400 recordings from 16 rooms | 0.825 | 0.822 |
| 800 recordings from 8 rooms | 0.838 | 0.835 |
| 800 recordings from 16 rooms | 0.839 | 0.838 |
| 1,600 recordings from 16 rooms | 0.846 | 0.842 |
| 400 recordings from 4 rooms, and half of the training from simulated rooms with a copy of the recorder | 0.834 | 0.827 |

- Both count. With only 4 rooms the network loses 2 to 3 points against 16 rooms with the same number of recordings. But 8 rooms are nearly as good as 16 (less than half a point, that can be chance).
- More places in the same 16 rooms: 400, 800 and 1,600 recordings give 0.825, 0.839 and 0.846 in validation. The steps get smaller.
- Simulated rooms help most when there are few real ones: +4 and +2 points with 4 rooms, only +0.8 and +0.3 with 16.
- The next notebook asks the real recordings the same: `try_ideas.py` can now learn from every 2nd, 4th or 8th walk of the robot only (letters 2, 4 and 8), or from every 8th recording of all walks (letter 9), and prints what twice as many walks would bring.

## A robot that remembers
A robot sends a chirp every half second and moves on a little in between, so it hears every wall from several places. A wall that is really there fits all of these echoes: when the robot moves on, a wall ahead comes nearer and a wall behind goes away.

With the sonar layer as it was, several echoes brought about one point (below). With walls first they fit in much better: every possible wall on the map is also looked up in three earlier echoes, at the distance and in the direction that it must have had back then.

| what the network hears | way between two of the echoes | tries | val d1 | test d1 |
|---|---|---|---|---|
| one echo |  | 2 | 0.745 | 0.800 |
| also three earlier echoes, and it knows how the robot moved | 0.33 m | 1 | 0.779 (+0.034 +-0.030) | 0.819 (+0.022 +-0.028) |
| also three earlier echoes, and it knows how the robot moved | 0.51 m | 1 | 0.771 (+0.027 +-0.031) | 0.811 (+0.014 +-0.031) |
| three earlier echoes, movement not known: one map for each of seven speeds, then all walls vote for one of them | 0.33 m | 1 | 0.754 (+0.010 +-0.019) | 0.799 (+0.003 +-0.018) |
| three earlier echoes, movement only heard (see below), trained with such errors | 0.33 m | 1 | 0.760 (+0.016 +-0.019) | 0.806 (+0.009 +-0.026) |

(16 rooms to learn from with 5 walks of 20 recordings each, 126 other rooms to test, 189 recordings each for validation and test. The robot moves 0.17 m from one recording to the next in the middle, 0.08 to 0.35 m in most walks.)

- **A robot that knows how it moves gains 2 to 3 points**, if it has moved about 30 cm or more between two of the echoes. With 17 cm there was no real gain (other walks: 0.785 against 0.776 in validation, 0.759 against 0.757 in the test).
- What gets better: walls ahead 90% to 94% right, walls at the side 74% to 80%, floor 86% to 90%, ceiling 48% to 58%. Mixing up ahead and behind was not the point: that happens in 4% of these recordings, with and without memory.
- What gets worse: furniture, 47% to 39% right. A network that knows its place in the room so well learns the furniture of its 16 rooms by heart: there it gets 73% of the furniture right (one echo: 70%). The first guess at the reason was wrong: when the drawing part is not told which walls were found, furniture gets even worse (35%), and the gain is gone (0.769 in validation, 0.799 in the test; with one echo 0.744 and 0.799).
- **A robot that does not know how it moves gains nothing yet.** When all walls together vote for one of seven speeds (`--remember ... --vote`), the vote does not find the true speed.
- How exact must it be? A way that is off by 10% costs 0.4 points, 20% costs 1.2, 30% costs 2.5. Turning after the third echo that is off by 5 degrees costs 0.9 points, 10 degrees cost 2.3.

### Can the robot hear how it moves?
Yes, quite well, with two old ideas from robots and sonar, tried on the test walks:
- **How far:** every piece of the present echo is searched in the earlier one. The walls ahead were farther away back then, all by the same amount, and a small network reads this amount. Half of the answers are off by less than 2 cm (always guessing the middle: 13 cm).
- **How much it turned:** the network with one echo makes a map of walls for each of the two places. One map is turned until it fits the other, as robots with laser scanners do (scan matching). Half of the answers are off by less than 5 degrees (always guessing 0: 9 degrees).

![How far the robot moved and turned between two echoes, true against heard](../figures/hears-its-movement.png)

But some answers are far off, and the errors add up over three echoes: 13 cm and 6 degrees after 1 m. The network that was trained with the exact movement gets worse with this than with one echo (0.776 against 0.797 in the test). So it was trained once more, with errors in the movement like those of the heard one, and learned how far it can trust it. Now the heard movement gives 0.760 in validation and 0.806 in the test. That is 1.1 points more than with one echo, but the interval is +-1.4, so it is not certain yet. With the exact movement the same network gets 0.769 and 0.825.

### And on the real walks?
In Berkeley nobody wrote down the movement. But two depth maps in a row tell it: `how_far.py --path` looks for the movement that lays the earlier map on the later one, step by step, and for a path that does not jump. In simulated walks the place 1 m back is then off by 2 cm with clean depth maps and by 7 cm with rough ones, and the turning by less than 1 degree. So one of the next notebooks can ask what remembering brings on the real walks if the robot had wheel sensors and a gyroscope, as most robots do (`try_ideas.py --moved`). The code of that notebook was tried in simulated walks first: 0.745 and 0.796 (validation and test) with one echo, 0.768 and 0.819 with memory.

### A map from the echoes, without any training
Robots with sonar rarely trust a single echo. They lay the answers for many echoes over each other on a map, and what several of them agree on counts. `map_bv2.py` does that with the odds that a trained network gives for every echo and with the movement from `how_far.py`. Nothing is trained. 63 simulated walks through new rooms, 756 recordings, one small network with walls first:

| what the answer is made of | d1 | RMSE |
|---|---|---|
| one echo | 0.754 | 0.741 m |
| also the answers for one or two echoes from before, 30 cm or more back | 0.767 (+0.013, 95% +0.007 to +0.021) | 0.736 m |
| also as many from after it: a map made when the walk is over | 0.784 (+0.030) | 0.710 m |
| from before, but with a wrong movement (as a check) | +0.002 | |

How many echoes are used and how much they count was chosen on the other half of the walks. The script also draws the floor plan of a whole walk, a 3D model and a short film, only from the echoes. In the simulated rooms 76 to 80% of the places where the camera sees something are marked on the plan, and 95% of the free places stay free. Scores with several echoes must not be compared with published ones, which hear one echo.

### The same with the sonar layer as it was
A map of the last answers, without any training: in 40 simulated walks (12 recordings each, 40 cm apart) the network answered for every recording alone, and the answers were then put on a map of the room. The movement of the robot was known exactly.

| what is used | d1 against one echo |
|---|---|
| the answers of the recordings before, at the same place in the picture | -0.012 +-0.008 |
| the answers of the recordings before, moved to where they belong on the map | +0.010 +-0.009 |
| the same plus the recordings after (once the walk is over) | +0.023 +-0.011 |

A network that hears several echoes at once: 80 walks in 16 rooms to learn from, 126 other rooms to test (189 recordings each).

| what the network hears | tries | val d1 | test d1 |
|---|---|---|---|
| one echo | 2 | 0.668 | 0.620 |
| also the echo just before | 2 | 0.680 (+0.012 +-0.018) | 0.635 (+0.015 +-0.023) |
| also the three echoes before | 2 | 0.665 (-0.003 +-0.019) | 0.616 (-0.004 +-0.028) |
| the echo before, and how the robot moved | 2 | 0.679 (+0.011 +-0.016) | 0.613 (-0.006 +-0.022) |
| the three before, and how the robot moved | 1 | 0.693 (+0.021 +-0.021) | 0.615 (-0.015 +-0.021) |

About one point, and none of these differences is certain. A wall that is hard to hear from one place is mostly just as hard to hear 40 cm further on, so the mistakes repeat themselves.

## A picture all around: no gain
The camera only shows what is ahead, but the echoes also come from the side and from behind. A robot on its walk has seen these places a little earlier, or sees them a little later. So the network could learn three more pictures from every recording: what is to the right, behind and to the left. The walls first layer can draw them, its map goes all around. In the third test world, with the true pictures to all sides:

| | val d1 | test d1 |
|---|---|---|
| learns what is ahead | 0.842 | 0.839 |
| also learns the other three pictures, each counts a tenth | 0.844 (+0.002, 95% -0.006 to +0.009) | 0.843 (+0.004, -0.003 to +0.011) |
| each counts three tenths | 0.846 (+0.004, -0.004 to +0.013) | 0.839 (+0.000, -0.008 to +0.009) |

Nothing, not even with perfect pictures. Again the network does not lack answers, it lacks rooms.

## Two ideas that brought little
All of them with the sonar layer as it was before the walls first layer. The difference is always to the same network without the idea.

### A teacher that sees photos
Every simulated recording also got a simulated photo: walls and furniture in different colours, tiles on the floor. A network that sees these photos gets 0.80 in the test rooms, the sonar layer 0.62. Can the second learn from the first? (V2E-CCL, Ismail et al. 2026, reports a gain from such a teacher on real recordings.)

| what the sonar layer learns from the teacher | tries | val d1 | test d1 |
|---|---|---|---|
| its description of every tile of the picture (64 numbers) | 3 | -0.001 +-0.005 | -0.004 +-0.005 |
| its odds for every distance, they are half of the training goal | 3 | -0.007 +-0.005 | -0.005 +-0.006 |
| the description of a teacher that sees the true depth map (0.99) | 2 | -0.007 +-0.006 | -0.003 +-0.012 |

No gain, not even from a teacher that knows the answer. My reading: in training the true depth map is there already, and it says more than any teacher. Real depth maps have holes and errors, and there a teacher could fill gaps, so one run with real photos is still worth it.

### Learning from echoes without depth maps
A robot in a new building can record as many echoes as it likes, but it has no depth maps for them. So the best eight networks answered for the 500 validation and test recordings (0.637 and 0.629 together), and a new network learned from the 16 rooms and from these answers at the same time.

| | tries | val d1 | test d1 |
|---|---|---|---|
| with the answers of the eight networks as labels | 3 | +0.005 +-0.006 | +0.002 +-0.009 |

No clear gain.
