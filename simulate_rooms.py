"""Simulated rooms to practise in before training on the real recordings. No sound or picture in here is real.

Why: there are only 1,911 real training recordings from 7 places. Robots, cars and radar systems have the same problem, and there
it is common to train in a simulation first and to finish on real data. The simulation does not have to be right in every detail.
What is not known (how hard the walls are, what the ear shapes do, where the speaker sits) is drawn at random for every
recording, so that the network can't rely on it and learns what is always true: how distance and direction turn into sound
("domain randomisation", Tobin et al. 2017, arXiv 1703.06907).
With --twin much of it is known: twin_bv2.py measures what the real loudspeaker and ears do to an echo from every direction, and all rooms
are heard by a copy of this recorder. With --materials every surface has a material with measured absorption.

A room is a box, half of the time with an open door to a second one, with boxes and columns in it. For a random place in it:
  depth map   from rays through every pixel, for the depth camera of the real recordings (--view, normally the RealSense D455 of Paris)
  echoes      1. mirror images: a flat wall acts like a mirror for sound, so every wall, edge and corner sends back one clear echo,
                 also after several bounces (image source method, Allen and Berkley 1979)
              2. scattering: 1,500 rays in all directions, each sends back a weak echo from where it hits
              Every echo arrives at each ear at its own time and is filtered by an ear shape made up for this recording
  recording   the real direct sound of the recordings (rig.npz from listen_bv2.py), the echoes and noise
The files have the layout of BatVision V2, so train_bv2.py reads them like the real ones: train there, then --init with the result.
"""
import argparse
import multiprocessing
import os

import numpy as np
import pandas as pd
import soundfile as sf
import torch

import sound

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--rig", default="", help="rig.npz from listen_bv2.py; without it a perfect speaker and microphone")
p.add_argument("--n", type=int, default=8000, help="recordings; a tenth of them goes to val and a tenth to test")
p.add_argument("--view", default="87,58", help="field of view of the depth camera in degrees: 87,58 = Paris, 85,54 = Berkeley")
p.add_argument("--ears", default="0.16,0.22", help="shortest and longest distance between the ears in metres, drawn for every recording (Berkeley: 0.21,0.26)")
p.add_argument("--poses", type=int, default=4, help="recordings per room")
p.add_argument("--walk", type=int, default=1, help="so many recordings in a row on the way to every place, for a network that remembers earlier echoes (--poses then counts the walks per room)")
p.add_argument("--speed", default="0.05,0.5", help="with --walk: slowest and fastest movement between two recordings, in metres")
p.add_argument("--every", type=int, default=1, help="with --walk: only every second (third ...) recording of the walk is made, so that the robot has moved so much farther in between")
p.add_argument("--any_camera", action="store_true", help="the depth camera sits anywhere from 0.4 to 1.5 m above the floor and looks straight ahead, also if --rig says how the real one does it")
p.add_argument("--materials", action="store_true", help="every wall, the floor, the ceiling and every piece of furniture has its own material, with measured absorption: plaster, glass, wood, carpet, ceiling tiles, curtains. Without it one hardness for all of them")
p.add_argument("--shapes", action="store_true", help="not only boxes: rooms with an L shape or a corridor that turns off, niches, cut corners and walls that are turned")
p.add_argument("--against_walls", action="store_true", help="three of four pieces of furniture stand against a wall, and the corners that they make with the wall and the floor send sound straight back")
p.add_argument("--fit", action="store_true", help="with --rig: the echoes get as loud as the real ones at five pitches, near and far, not only on the whole")
p.add_argument("--twin", default="", help="twin.npz from twin_bv2.py: what the real recorder does to echoes from every direction. Every simulated recorder is then a copy of the real one, with small differences, and not made up. Switches --materials and --fit on")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
if a.twin:
    a.materials = a.fit = True

SR, C, N, START, SIDE = 44100, 340.0, 9000, 330, 96
TAN = np.tan(np.radians([float(v) / 2 for v in a.view.split(",")]))
EARS = [float(v) for v in a.ears.split(",")]
g = (np.arange(SIDE) + 0.5) / SIDE * 2 - 1
CAMERA = np.stack([*(q * t for q, t in zip(np.meshgrid(g, g), TAN)), np.ones((SIDE, SIDE))], -1).reshape(-1, 3)  # x right, y down, z ahead
k = np.arange(1500) + 0.5
BALL = np.stack([np.sin(np.arccos(1 - k / 750)) * np.cos(np.pi * (1 + 5 ** 0.5) * k), np.sin(np.arccos(1 - k / 750)) * np.sin(np.pi * (1 + 5 ** 0.5) * k), 1 - k / 750], -1)
FREQ = np.fft.rfftfreq(2 * N, 1 / SR)
if a.rig:
    rig = np.load(a.rig)
    PULSE, FADE, SIZE = rig["pulse"], rig["fade"][1], float(np.median(rig["size"]))   # direct sound (2 ears, 384), loudness in dB (5 bands, time), its usual size
    HIGH, TILT = (float(rig["camera"][1]), np.radians(float(rig["camera"][0]))) if "camera" in rig and np.isfinite(rig["camera"]).all() and not a.any_camera else (0, 0)
    MIDDLE = rig["middle"]                                                            # middle distance of the real pictures, percentiles
    NOISE = np.interp(FREQ, [900, 2750, 6000, 11000, 17000], FADE[:, -12:-4].mean(1))  # background noise in dB, from the end of the recordings
else:
    t = np.arange(132) / SR
    PULSE = np.zeros((2, 384)); PULSE[:, 32:164] = np.sin(2 * np.pi * (20 * t + 19980 / 0.006 * t ** 2)) * np.hanning(132) ** 0.3
    HIGH, TILT = 0, 0
    PULSE /= np.linalg.norm(PULSE[0]); NOISE, SIZE, FADE, MIDDLE = np.full(len(FREQ), -50.0), 1.0, None, np.exp(np.linspace(np.log(0.6), np.log(6), 101))
PULSE = PULSE * np.r_[np.ones(284), np.hanning(200)[100:]]                             # no click at the end
if a.twin:
    twin = np.load(a.twin)
    LINES = np.stack([np.interp(FREQ, np.linspace(0, 22050, 12), v) for v in np.eye(12)])  # straight lines between the 12 pitches
    LATER = np.nan_to_num(twin["late"]) if "late" in twin else np.zeros((2, len(twin["at"])))  # and so many samples later than the straight way says do the ears hear them (2 ears, directions)
    DOWN, BEND, TWICE = np.array([20.0, 30.0, 40.0, 52.0]), np.zeros((4, 12)), np.zeros(12)  # what is missing in echoes off a wall and the floor, by how steep they come from below, and in echoes off two walls, dB at the 12 pitches
    PAIRS = [False] + ["bend" in twin and bool(np.isfinite(twin[k]).all()) for k in ("bend", "twice") if "bend" in twin] + [False, False]  # which of them were measured
    HEARS, AT, PLACE = twin["hears"], twin["at"], twin["v"]                            # dB (2 ears, directions, 12 pitches); degrees to the right, 999 = floor, -999 = ceiling; how much longer echoes from the right, from below and from ahead are because of the place of the speaker, and the way of its direct sound
SENT = 1                                                                               # 0 = as if every echo came back from where the sound was sent to (for tests)
MOVES = 0.02 if a.twin else 0.05                                                       # the height of the camera changes by so many metres
GAIN = 1.0                                                                             # how loud echoes are next to the direct sound, set in calibrate()
TUNE, FADES = np.zeros(5), np.zeros(3)                                                 # --fit: how much louder echoes are at the five pitches of sound.BANDS (dB), and per metre of distance at 1, 4 and 8 kHz (--twin: only the scattered ones)
PARTS = np.ones(5)                                                                     # --twin: how much is heard of echoes after one bounce, after two, after three, after more, and of the scattered ones. calibrate() listens to one of them at a time
LOSS = np.zeros((3, 3))                                                                # --twin: what two, three and more bounces cost in addition, dB at three pitches, fitted
SPLIT = np.array([0.5, 1, 1.5])                                                        # --twin: and so many dB of the clear echo are not lost but scattered by posters, shelves and people: that sound comes from everywhere, a little later
AIR = np.array([0.005, 0.03, 0.15])                                                    # what air swallows, dB per metre at 1, 4 and about 14 kHz (20 degrees, 50% humidity, ISO 9613)
CHIRP = np.fft.rfft(PULSE[:, 32:232] * np.r_[np.ones(150), np.hanning(100)[50:]], 2 * N)  # what the speaker sends, as each ear hears it


# How much of an echo each material sends back (loudness, not energy) at 1, 4 and 8 kHz and above: the root of 1 - absorption, measured values as listed in pyroomacoustics
SKINS = np.sqrt(1 - np.array([[0.03, 0.05, 0.05], [0.03, 0.02, 0.02], [0.08, 0.10, 0.10], [0.10, 0.07, 0.07], [0.03, 0.02, 0.03], [0.20, 0.40, 0.45], [0.54, 0.72, 0.72], [0.81, 0.54, 0.48],
                              [0.75, 0.95, 0.97], [0.90, 0.75, 0.75], [0.08, 0.03, 0.03], [0.63, 0.73, 0.73], [0.20, 0.20, 0.20]]))
#        0 plaster, brick, concrete  1 glass  2 wooden door  3 wooden panels  4 linoleum  5 thin carpet  6 thick carpet  7 cotton carpet
#        8 ceiling tiles  9 gypsum with holes  10 plasterboard ceiling  11 curtain  12 plastic
MADE_OF = {"wall": ((0, 1, 2, 3, 11), (0.6, 0.15, 0.05, 0.12, 0.08)), "floor": ((0, 4, 5, 6, 7), (0.25, 0.25, 0.25, 0.15, 0.1)), "ceiling": ((0, 10, 8, 9), (0.2, 0.25, 0.45, 0.1)), "thing": ((2, 3, 1, 12, 6), (0.3, 0.3, 0.1, 0.2, 0.1))}
SPREAD = np.interp(np.log2(np.maximum(FREQ, 1)), np.log2([1000, 4000, 8000]), [0, 1, 2])
SPREAD = np.maximum(0, 1 - np.abs(SPREAD[None] - np.arange(3)[:, None]))                # straight lines between the three pitches


def skin(rng, what, n=1):
    """n surfaces of this kind: how much each sends back at three pitches. Relief, posters and shelves scatter some of it, high pitches more."""
    return SKINS[rng.choice(MADE_OF[what][0], n, p=MADE_OF[what][1])] * rng.uniform(0.6, 1, (n, 1)) ** np.array([0.5, 1, 1.5])


def turn(v, yaw):
    """Turn vectors around the upright axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * v[..., 0] + s * v[..., 2], v[..., 1], -s * v[..., 0] + c * v[..., 2]], -1)


def cast(d, pos, air, solids, columns):
    """How far every ray goes (in lengths of the ray), and the cosine between ray and surface normal."""
    with np.errstate(all="ignore"):
        ways = np.stack([(b - pos) / d[:, None] for b in (air[:, 0], air[:, 1])], 0)      # (2, rays, boxes of air, 3)
        far = ways.max(0)
        leave, axis = far.min(2), far.argmin(2)
        s, ax = np.zeros(len(d)), np.zeros(len(d), int)
        for _ in range(4):                                                               # through the door and on into the next room
            at = pos + d * (s[:, None] + 1e-4)
            ok = ((at[:, None] > air[:, 0]) & (at[:, None] < air[:, 1])).all(2)
            to = np.where(ok, leave, -1)
            b = to.argmax(1); go = to.max(1) > s
            s, ax = np.where(go, to.max(1), s), np.where(go, axis[np.arange(len(d)), b], ax)
        cos = np.abs(d[np.arange(len(d)), ax])
        for lo, hi, mid, yaw in solids:
            q, e = turn(pos - mid, -yaw), turn(d, -yaw)
            w = np.stack([(lo - q) / e, (hi - q) / e])
            near, far = w.min(0), w.max(0)
            hit = (near.max(1) < far.min(1)) & (near.max(1) > 0.02) & (near.max(1) < s)
            cos = np.where(hit, np.abs(e[np.arange(len(d)), near.argmax(1)]), cos); s = np.where(hit, near.max(1), s)
        for x, z, r in columns:
            o = pos[[0, 2]] - [x, z]; e = d[:, [0, 2]]
            A, B = (e ** 2).sum(1), (e * o).sum(1)
            root = np.sqrt(B ** 2 - A * ((o ** 2).sum() - r ** 2)); w = (-B - root) / A
            hit = np.isfinite(w) & (w > 0.02) & (w < s)
            cos = np.where(hit, np.abs((e * (o + e * w[:, None])).sum(1)) / r, cos); s = np.where(hit, w, s)
    return s, cos / np.linalg.norm(d, axis=1)


class Room(tuple):
    """(boxes of air, solid boxes, columns), and with --materials what every surface sends back: walls (6, 3), things (n, 3), columns (n, 3)"""
    walls = things = posts = None


def other_shape(rng, air, solids, w, l, h):
    """Two of three rooms get another shape. Further boxes of air at a side make an L or a niche, large solid boxes make a wall that is turned or a corner that is cut off."""
    kind, solids, walls_ = rng.random(), list(solids), []
    if kind < 0.35:                                                                      # an L (or T): a second part, as high as the room and open towards it. Or a niche
        niche = rng.random() < 0.3
        side, deep = rng.integers(0, 4), rng.uniform(0.3, 1) if niche else rng.uniform(1.2, 8)
        long = l if side < 2 else w                                                       # the wall that opens
        wide = min(rng.uniform(0.6, 2.5) if niche else rng.uniform(1.2, max(1.5, long)), long)
        at, high = rng.choice([0, long - wide, rng.uniform(0, long - wide)]), min(h, rng.uniform(1.9, 3)) if niche else h
        x = {0: (-deep, 0.01), 1: (w - 0.01, w + deep)}.get(side, (at, at + wide))
        z = {2: (-deep, 0.01), 3: (l - 0.01, l + deep)}.get(side, (at, at + wide))
        part = [[x[0], -high, z[0]], [x[1], 0, z[1]]]
        air = [part, air[0]] if not niche and min(deep, wide) > 1.5 and rng.random() < 0.4 else [air[0], part] + (air[1:] if side != 3 else [])  # the robot is in the first one
    elif kind < 0.5:                                                                     # a corner that is cut off: a solid box turned by about 45 degrees
        c, by = rng.uniform(0.5, 0.6 * min(w, l)), np.pi / 4 + rng.normal(0, 0.1)
        sx, sz = rng.choice([-1, 1]), rng.choice([-1, 1])                                 # which corner
        n = np.array([-sx * np.sin(by), 0, -sz * np.cos(by)])                             # into the room
        half = 1.5 * c
        mid = np.array([w if sx > 0 else 0, 0, l if sz > 0 else 0]) + n * (c / 2 ** 0.5 - half)
        solids.append((np.array([-half, -h, -half]), np.array([half, 0, half]), mid, np.arctan2(n[0], n[2]))); walls_.append(len(solids) - 1)
    elif kind < 0.67:                                                                    # a wall that is turned: it starts in a corner and comes into the room
        by, side = np.radians(rng.uniform(4, 25)), rng.integers(0, 4)
        long = l if side < 2 else w; by = min(by, np.arctan(0.4 * (w if side < 2 else l) / long)); half = max(long, 3.0)
        n = np.array([[np.cos(by), 0, 0], [-np.cos(by), 0, 0], [0, 0, np.cos(by)], [0, 0, -np.cos(by)]][side]) + np.sin(by) * rng.choice([-1, 1]) * np.array([0, 0, 1.0] if side < 2 else [1.0, 0, 0])
        way = np.array([n[2], 0, -n[0]])                                                  # along the wall
        corners = np.array([[0 if side != 1 else w, 0, 0 if side != 3 else l], [w if side in (1, 2, 3) else 0, 0, l if side in (0, 1, 3) else 0]], float)
        pivot = corners[np.argmax(corners @ n)]                                           # turned around this end, so that the wall comes into the room
        mid = pivot - n * half + way * (np.sign(way @ (corners.mean(0) - pivot)) * half * 0.9)
        solids.append((np.array([-half, -h, -half]), np.array([half, 0, half]), mid, np.arctan2(n[0], n[2]))); walls_.append(len(solids) - 1)
    return air, solids, walls_


def a_room(rng):
    """Boxes of air, solid boxes (corners, middle, turned by) and columns (x, z, radius). y points down, the floor is at y = 0."""
    big = rng.random() < 0.3
    w, l = np.exp(rng.uniform(np.log(2.2), np.log(12 if big else 6))), np.exp(rng.uniform(np.log(3), np.log(28 if big else 9)))
    h = rng.uniform(3, 7) if big else rng.uniform(2.3, 3.6)
    air = [[[0, -h, 0], [w, 0, l]]]
    if rng.random() < 0.5:                                                               # an open door in the far wall and a room behind it
        x, wide, high, deep = rng.uniform(0, w - 0.8), rng.uniform(0.8, 2), min(h, rng.uniform(1.9, 2.6)), rng.uniform(1.5, 12)
        air += [[[x, -high, l - 0.01], [min(w, x + wide), 0, l + 0.3]], [[x - rng.uniform(0, 4), -rng.uniform(2.3, 4), l + 0.29], [x + wide + rng.uniform(0, 4), 0, l + 0.3 + deep]]]
    solids, columns = [], []
    for _ in range(rng.integers(0, 7)):
        half = np.array([rng.uniform(0.15, 1), 0, rng.uniform(0.15, 1)]); high = min(h, rng.choice([rng.uniform(0.4, 1.2), rng.uniform(1.2, 2.2), h]))
        solids.append((np.array([-half[0], -high, -half[2]]), np.array([half[0], 0, half[2]]), np.array([rng.uniform(0, w), 0, rng.uniform(0, l)]), rng.choice([0, rng.uniform(-0.8, 0.8)])))
        if a.against_walls and rng.random() < 0.75:
            side, deep = rng.integers(0, 4), rng.uniform(0.25, 0.8)                       # left, right, near or far wall
            long = l if side < 2 else w
            wide = min(np.exp(rng.uniform(np.log(0.4), np.log(2.2))), 0.95 * long); at = rng.uniform(wide / 2, long - wide / 2)
            x, z = ((deep / 2, at), (w - deep / 2, at), (at, deep / 2), (at, l - deep / 2))[side]
            half = np.array([deep, 0, wide] if side < 2 else [wide, 0, deep]) / 2
            solids[-1] = (half * [-1, 0, -1] - [0, high, 0], half, np.array([x, 0, z]), 0.0)
    for _ in range(rng.choice([0, 0, 0, 1, 2, 4])):
        columns.append((rng.uniform(0, w), rng.uniform(0, l), rng.uniform(0.1, 0.45)))
    walls_ = []                                                                          # which of the solid boxes are walls
    if a.shapes:
        air, solids, walls_ = other_shape(rng, air, solids, w, l, h)
    room = Room((np.array(air, float), solids, columns))
    if a.materials:
        same, own = skin(rng, "wall"), skin(rng, "wall", 4)                                 # most walls of a room are made of the same
        w = np.where(rng.random((4, 1)) < 0.6, same, own)
        room.walls = np.stack([w[0], w[1], skin(rng, "ceiling")[0], skin(rng, "floor")[0], w[2], w[3]])
        room.things, room.posts = skin(rng, "thing", len(solids)), np.repeat(same, len(columns), 0)
        room.things[walls_] = same[0]
    return room


def a_place(rng, air, solids, columns):
    """Somewhere in the first room, not inside or right next to a thing, looking anywhere."""
    lo, hi = air[0]
    for _ in range(100):
        pos = np.array([rng.uniform(lo[0] + 0.4, hi[0] - 0.4), -rng.uniform(*((HIGH - MOVES, HIGH + MOVES) if HIGH else (0.4, 1.5))), rng.uniform(lo[2] + 0.4, hi[2] - 0.4)])
        free = all((np.abs(turn(pos - m, -yaw))[[0, 2]] > b[[0, 2]] + 0.25).any() for _, b, m, yaw in solids)
        if free and all(np.hypot(pos[0] - x, pos[2] - z) > r + 0.3 for x, z, r in columns):
            return pos, rng.uniform(0, 2 * np.pi)
    return None


def mirror_images(pos, air, hard):
    """Where the speaker seems to be after bouncing off the walls of the first room, seen from the recorder, and how loud.
    hard: one number for all walls, or (6, 3) for left, right, ceiling, floor, near and far wall at three pitches."""
    n = np.arange(-2, 3)
    lo, hi = air[0]
    per_axis = []
    for i in range(3):
        size, x = hi[i] - lo[i], pos[i] - lo[i]
        at = np.concatenate([2 * n * size, 2 * n * size - 2 * x])                         # seen from the recorder
        per_axis.append((at, np.concatenate([np.abs(2 * n), np.abs(2 * n - 1)])))         # and the number of bounces
    P = np.stack(np.meshgrid(*[q[0] for q in per_axis], indexing="ij"), -1).reshape(-1, 3)
    bounces = sum(np.meshgrid(*[q[1] for q in per_axis], indexing="ij")).reshape(-1)
    keep = (bounces > 0) & (bounces < 7)
    P, bounces = P[keep], bounces[keep]
    if np.ndim(hard) == 0:
        return P, hard ** bounces / np.linalg.norm(P, axis=1), bounces
    low, high = np.r_[np.abs(n), np.where(n > 0, n - 1, 1 - n)], np.r_[np.abs(n), np.where(n > 0, n, -n)]  # so many bounces off the wall at the lower and at the higher end
    loud = np.ones((len(P), 3))
    for i in range(3):
        for wall, count in ((2 * i, low), (2 * i + 1, high)):
            loud = loud * hard[wall] ** np.meshgrid(*[count] * 3, indexing="ij")[i].reshape(-1)[keep][:, None]
    return P, loud / np.linalg.norm(P, axis=1)[:, None], bounces


def corners(pos, room, hard):
    """--against_walls: surfaces that meet at a right angle send sound straight back, from wherever it comes: the front of a cupboard and the floor, its side and the wall, its top and
    the wall, or side, wall and floor together (as in a cat's eye). So a cupboard is heard even if none of its sides faces the recorder. The echo comes from the corner itself.
    Returns the way there and back, how loud it is (without the bounces' share of --twin), and how many bounces it takes."""
    air, solids, columns = room
    (x0, top, z0), (x1, _, z1) = air[0]
    walls = room.walls if room.walls is not None else np.full((6, 3), hard)
    wall_of = {(0, 0): walls[0], (0, 1): walls[1], (2, 0): walls[4], (2, 1): walls[5]}
    at, loud, bounces = [], [], []

    def add(place, *skins, size=1.0):
        at.append(place); loud.append(np.prod(skins, 0) * min(1.0, size / 0.3)); bounces.append(len(skins))    # a surface of less than 30 cm sends less

    for k, (lo, hi, mid, by) in enumerate(solids):
        own, high, q = room.things[k] if room.things is not None else np.full(3, hard), -lo[1], turn(pos - mid, -by)
        full = high > -top - 0.02                                                         # as high as the room
        for i in (0, 2):                                                                  # one of its sides faces the recorder: that side and the floor (or the ceiling)
            if lo[2 - i] < q[2 - i] < hi[2 - i] and not lo[i] < q[i] < hi[i]:
                foot = q.copy(); foot[i] = hi[i] if q[i] > hi[i] else lo[i]
                for y, skin_ in ((0.0, walls[3]),) + (((top, walls[2]),) if full else ()):
                    foot[1] = y; add(turn(foot, by) + mid, own, skin_, size=high)
        if by:
            continue
        lo, hi = lo + mid, hi + mid
        for j, ends in ((0, (x0, x1)), (2, (z0, z1))):                                    # it stands against a wall
            for e, wall in enumerate(ends):
                if abs((lo, hi)[e][j] - wall) > 0.05:
                    continue
                i, deep, skin_ = 2 - j, hi[j] - lo[j], wall_of[j, e]
                place = pos.copy(); place[j] = wall
                if lo[i] < pos[i] < hi[i]:
                    if pos[1] < -high:                                                    # the recorder looks over it: top and wall
                        place[1] = -high; add(place, own, skin_, size=deep)
                    continue
                place[i] = hi[i] if pos[i] > hi[i] else lo[i]
                if pos[1] > -high:                                                        # side and wall
                    add(place.copy(), own, skin_, size=deep)
                for y, third in ((0.0, walls[3]),) + (((top, walls[2]),) if full else ()):
                    place[1] = y; add(place.copy(), own, skin_, third, size=min(deep, high))
    if not at:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    way = np.array(at) - pos
    far = np.linalg.norm(way, axis=1)
    seen = np.abs(cast(way / far[:, None], pos, air, solids, columns)[0] - far) < 0.04     # nothing before it, and no open door there
    return 2 * way[seen], np.array(loud)[seen] / (2 * far[seen, None]), np.array(bounces)[seen]


def after(bounces):
    """What is left after so many bounces (--twin), next to what mirrors would send back: three pitches"""
    n = np.minimum(bounces, 4) - 1
    return PARTS[n][:, None] * 10 ** (-np.concatenate([np.zeros((1, 3)), LOSS])[n] / 20)


def way_of(P):
    return P / np.linalg.norm(P, axis=1)[:, None]


def listen(rng, pos, yaw, room, same=None):
    """The recording at this place: (2 ears, N samples), direct sound = 1. same: a number, recordings with the same number have the same recorder and the same walls."""
    rig = rng if same is None else np.random.default_rng([a.seed, 1, same])
    air, solids, columns = room
    hard, rough = rig.uniform(0.35, 0.95), np.exp(rig.uniform(np.log(0.05), np.log(0.6)))
    skins = getattr(room, "walls", None) is not None
    near = 0.5 * np.exp(rig.normal(0, 0.15)) if a.twin else GAIN * np.exp(rig.normal(0, 0.4))  # an echo from 1 m next to the direct sound (--twin: that is in the filters of the ears)
    P, loud, bounces = mirror_images(pos, air, room.walls if skins else hard)
    r = np.linalg.norm(P, axis=1)
    way = P / r[:, None]
    wall, _ = cast(way, pos, air[:1], [], [])                                             # an image is heard if the wall in that direction
    free, _ = cast(way, pos, air, solids, columns)                                        # is in sight: no thing before it, no open door
    seen = np.where(np.abs(free - wall) < 0.02, 1, 0.1)
    loud = loud * (seen[:, None] if skins else seen)
    if a.shapes and len(air) > 1:                                                         # walls of the next part that are seen through the opening, alone and together with the floor
        four = np.array([[-1.0, 0, 0], [1, 0, 0], [0, 0, -1], [0, 0, 1]])
        ends, go, bare = np.array([pos[0] - air[0][0][0], air[0][1][0] - pos[0], pos[2] - air[0][0][2], air[0][1][2] - pos[2]]), cast(four, pos, air, solids, columns)[0], cast(four, pos, air, [], [])[0]
        for k in np.flatnonzero((go > ends + 0.05) & (np.abs(go - bare) < 0.01)):
            v = np.stack([2 * go[k] * four[k], 2 * go[k] * four[k] + [0, -2 * pos[1], 0]]); far = np.linalg.norm(v, axis=1)
            one = room.walls[[0, 1, 4, 5][k]] if skins else hard
            more = rng.uniform(0.4, 1) * np.stack([one / far[0], one * (room.walls[3] if skins else hard) / far[1]])
            P, r, bounces, loud = np.concatenate([P, v]), np.r_[r, far], np.r_[bounces, 1, 2], np.concatenate([loud, more])
    kind = np.zeros(len(P), int)                                                          # 1 = off a wall and the floor, 2 = off two walls that meet: --twin makes them as loud as measured, like the echoes of single walls
    if a.twin:
        even = P / 2 / (air[0][1] - air[0][0]); even = np.abs(even - np.round(even)) < 1e-9   # an even number of bounces between two walls that face each other: it was sent to the other side
        out = np.where(even, -P, P); out[np.flatnonzero(bounces < 2)] = P[bounces < 2]
        loud = loud * 10 ** (np.clip(other_way_out(turn(way_of(P), -yaw), turn(way_of(out), -yaw), rig.uniform(0.6, 0.9)), -25, 25) / 20)
        on = np.abs(P) > 1e-6
        kind[(bounces == 2) & (P[:, 1] > 1e-6) & (on[:, 0] ^ on[:, 2])] = PAIRS[1]
        kind[(bounces == 2) & ~on[:, 1] & on[:, 0] & on[:, 2]] = 2 * PAIRS[2]
        loud = loud * after(np.where(kind > 0, 1, bounces))
        clear, k = 10 ** (-(bounces - 1)[:, None] * SPLIT / 20), np.flatnonzero((bounces > 1) & (r < C * N / SR))
        k = np.repeat(k, 2)
        tail = BALL[rng.integers(0, len(BALL), len(k))] * (r[k] * np.exp(np.abs(rng.normal(0, 0.2, len(k)))))[:, None]
        P, loud = np.concatenate([P, tail]), np.concatenate([loud * clear, (loud * np.sqrt(1 - clear ** 2))[k] * rng.normal(0, 0.5 ** 0.5, (len(k), 1))])
    P = turn(P, -yaw)
    far, cos = cast(turn(BALL, yaw), pos, air, solids, columns)
    dust = BALL * 2 * far[:, None]                                                        # there and back
    P = np.concatenate([P, dust])
    grains = rough * np.sqrt(4 * np.pi / len(BALL)) * np.sqrt(cos) * rng.normal(0, 1, len(BALL)) / np.maximum(2 * far, 0.3)
    dust = np.arange(len(P)) >= len(loud)
    alone = np.r_[bounces < 3, np.zeros(len(P) - len(bounces), bool)]
    loud = np.concatenate([loud, np.repeat(grains[:, None], 3, 1) if skins else grains])
    for k, (lo, hi, mid, by) in enumerate(solids):                                        # flat fronts of furniture that face the recorder
        q = turn(pos - mid, -by)
        for i in (0, 2):
            j = 2 - i
            if lo[j] < q[j] < hi[j] and q[1] > lo[1] and not lo[i] < q[i] < hi[i]:
                foot = q.copy(); foot[i] = hi[i] if q[i] > hi[i] else lo[i]
                v = turn(turn(foot - q, by), -yaw); P = np.concatenate([P, 2 * v[None]]); loud = np.concatenate([loud, (room.things[k:k + 1] if skins else np.array([hard])) * PARTS[0] / np.linalg.norm(2 * v)])
    for k, (x, z, rad) in enumerate(columns):
        v = np.array([x - pos[0], 0, z - pos[2]]); d = np.linalg.norm(v); v = turn(v / d * (d - rad), -yaw)
        P = np.concatenate([P, 2 * v[None]]); loud = np.concatenate([loud, (room.posts[k:k + 1] if skins else np.array([hard])) * PARTS[0] * np.sqrt(rad / d) / np.linalg.norm(2 * v)])
    if a.against_walls:
        way, more, times = corners(pos, room, hard)
        if a.twin:
            k2 = (times == 2) * np.where(np.abs(way[:, 1]) < 1e-6, 2 * PAIRS[2], np.where(way[:, 1] > 0, 1 * PAIRS[1], 0))
            more = more * after(np.where(k2 > 0, 1, times)) * 10 ** (-(times - 1)[:, None] * SPLIT / 20)
            kind = np.r_[kind, np.zeros(len(P) - len(kind), int), k2]
        P = np.concatenate([P, turn(way, -yaw)]); loud = np.concatenate([loud, more if skins else more[:, 0]])
    return ears_hear(rng, rig, P, loud, near, np.r_[dust, np.zeros(len(P) - len(dust), bool)], room.walls.mean(0) if skins else None, np.r_[alone, np.ones(len(P) - len(dust), bool)], np.r_[kind, np.zeros(len(P) - len(kind), int)])


def like_the_real_one(rig, way, alone, kind):
    """The filter of each ear for echoes from these directions, as measured (--twin). Returns the filters (2 ears, groups, pitches) and the group of every echo.
    Echoes that are alone get a filter for exactly their direction, all others share 168 of them (24 directions around, 7 steps from straight down to straight up).
    What lies farther behind the robot than the last measured direction is guessed: like that direction, and straight behind like the middle of both sides, a little louder or quieter."""
    az, up = np.degrees(np.arctan2(way[:, 0], way[:, 2])), np.degrees(np.arcsin(np.clip(-way[:, 1], -1, 1)))
    group = (np.round(up / 30).astype(int) + 3) * 24 + np.round(az / 15).astype(int) % 24
    group[alone] = 168 + np.arange(alone.sum())
    az, up = np.r_[(np.arange(168) % 24 * 15 + 180) % 360 - 180, az[alone]], np.r_[np.arange(168) // 24 * 30 - 90, up[alone]]
    flat = np.abs(AT) < 999; last = AT[flat].max(); front = np.where(np.abs(az) > max(last, 90), np.sign(az) * (180 - np.abs(az)), az)
    dull = rig.uniform(5, 20) * np.linspace(0, 22050, 12) / (np.linspace(0, 22050, 12) + np.exp(rig.uniform(np.log(1500), np.log(8000)))) + rig.uniform(0, 6)
    behind = rig.uniform(-3, 6)
    near, out = (np.abs(AT[flat][:, None] - AT[flat]) <= 7.5).astype(float), []
    for e in (0, 1):
        table = HEARS[e][flat]; wide = 10 * np.log10(near @ 10 ** (table / 10) / near.sum(1, keepdims=True))   # the shared ones: the middle energy of 15 degrees
        level = np.concatenate([np.stack([np.interp(front[k], AT[flat], t[:, i]) for i in range(12)], 1) for k, t in ((slice(0, 168), wide), (slice(168, None), table))])
        if last > 90:
            both = [table[AT[flat] <= 10 - last].mean(0), table[AT[flat] >= last - 10].mean(0)]                       # left and right, the last three directions
            back, far = np.where(az[:, None] < 0, *both), np.clip((np.abs(az) - last) / (180 - last), 0, 1)[:, None]
            level = np.where(far > 0, back * (1 - far) + (np.mean(both, 0) + behind) * far, level)
        else:
            level = level - np.clip((np.abs(az) - 90) / 90, 0, 1)[:, None] * dull
        end = np.where(up[:, None] < 0, HEARS[e][AT == 999][0], HEARS[e][AT == -999][0])
        end = np.where(np.isfinite(end), end, HEARS[e][AT == 999][0])
        w = np.abs(up)[:, None] / 90
        out.append(level * (1 - w) + end * w)
        k = 168 + np.flatnonzero(kind[alone] == 1)
        out[e][k] += np.stack([np.interp(-up[k], DOWN, c) for c in BEND.T], 1)
        out[e][168 + np.flatnonzero(kind[alone] == 2)] += TWICE
    even, own = rig.normal(0, 1, 12), rig.normal(0, 1.5, (len(az), 12))
    return [np.exp((t + even + own) @ LINES * (np.log(10) / 20)) for t in out], group


def other_way_out(way, out, share):
    """dB at 1, 4 and about 10 kHz (--twin). What is measured in a direction is loudspeaker x ears, because the echo of one wall comes back from where the sound was sent to. After
    several bounces it can come from another direction than it was sent to (first the wall behind, then the wall ahead). Then the loudspeaker counts for the way out: share is the
    part of all differences between directions that is due to the loudspeaker, the rest is the ears."""
    flat = np.abs(AT) < 999; last, both = AT[flat].max(), HEARS.mean(0)
    both = np.where(np.isfinite(both), both, both[AT == 999][0])                            # no ceiling seen: like the floor
    both = np.stack([both[:, :2].mean(1), both[:, 2], both[:, 4:7].mean(1)], 1)

    def level(v):
        az, up = np.degrees(np.arctan2(v[:, 0], v[:, 2])), np.abs(np.degrees(np.arcsin(np.clip(-v[:, 1], -1, 1)))) / 90
        az = np.where(np.abs(az) > max(last, 90), np.sign(az) * max(last, 90), az)          # farther behind: like the last measured direction
        return np.stack([np.interp(az, AT[flat], both[flat, k]) for k in range(3)], 1) * (1 - up[:, None]) + np.where(v[:, 1:2] > 0, both[AT == 999], both[AT == -999]) * up[:, None]
    return SENT * share * (level(out) - level(way))


def later(way):
    """How many samples later than the straight way says does each ear hear echoes from these directions (--twin)? As measured, behind like ahead"""
    az, up = np.degrees(np.arctan2(way[:, 0], way[:, 2])), np.degrees(np.arcsin(np.clip(-way[:, 1], -1, 1)))
    flat, w = np.abs(AT) < 999, np.abs(up) / 90
    front = np.where(np.abs(az) > max(AT[flat].max(), 90), np.sign(az) * (180 - np.abs(az)), az)
    return [np.interp(front, AT[flat], v[flat]) * (1 - w) + np.where(up < 0, v[AT == 999][0], v[AT == -999][0]) * w for v in LATER]


def ears_hear(rng, rig, P, loud, near, dust=None, dull_dust=None, alone=None, kind=None):
    """What both ears get: the direct sound, echoes from the places P (seen from the recorder: right, down, ahead) that are so loud (n) or (n, 3 pitches), and noise.
    dust: which of them are weak scattered ones, they all lose the same at the three pitches (dull_dust). alone: which are the first echoes of walls and things (--twin)."""
    if a.twin:
        P = P * (1 + PLACE[4])                                                            # what the depth camera measures too short or too long, or a warmer room with faster sound
    r = np.linalg.norm(P, axis=1)
    way = P / r[:, None]
    back = rig.uniform(0.4, 1)                                                            # the speaker faces ahead: echoes from behind are quieter ...
    ahead = np.ones(len(P)) if a.twin else back + (1 - back) * (1 + way[:, 2]) / 2         # (--twin: that is in the filters of the ears)
    loud = 2 * near * loud * (ahead[:, None] if loud.ndim > 1 else ahead)
    if a.twin:
        loud = loud * 10 ** (-r[:, None] * AIR / 20) * np.where(dust, PARTS[4], 1)[:, None]
    elif a.fit:
        loud = (loud if loud.ndim > 1 else np.repeat(loud[:, None], 3, 1)) * 10 ** (r[:, None] / 2 * FADES / 20)
    dull = -rig.uniform(5, 25) * FREQ / (FREQ + np.exp(rig.uniform(np.log(1500), np.log(8000))))  # ... and duller, so many dB straight behind
    # ears: a place each, and a filter that depends on the direction (4 steps ahead to behind, 12 steps up/down, 3 steps left/right)
    ears = (rig.normal(np.mean(EARS), 0.002) if a.twin else rig.uniform(*EARS)) / 2        # (--twin: how far they are apart is known, and what the head changes is in later())
    high = np.degrees(np.arcsin(np.clip(-way[:, 1], -1, 1)))
    group = np.digitize(-way[:, 2], [-0.5, 0, 0.5]) * 36 + np.clip((high + 90) // 15, 0, 11).astype(int) * 3 + np.digitize(way[:, 0], [-0.33, 0.33])
    behind, mid, side = np.repeat([0.12, 0.37, 0.63, 0.88], 36), -82.5 + 15 * (np.arange(144) // 3 % 12), np.arange(144) % 3 - 1
    notch, slope, wide, depth = rig.uniform(4500, 9000), rig.uniform(0, 90), rig.uniform(500, 2000), rig.uniform(0, 0.95)
    shape = 1 - depth * np.exp(-0.5 * ((FREQ[None] - notch - slope * mid[:, None]) / wide) ** 2)
    shade, even = rig.uniform(0.2, 1.5), rig.normal(0, 3, 12)
    at, spot = np.linspace(0, 22050, 12), rig.normal(0, 2, (144, 12))                     # walls and speaker are not the same at every pitch,
    shape = shape * 10 ** ((np.stack([np.interp(FREQ, at, even + own) for own in spot]) + behind[:, None] * dull) / 20)  # and every wall is a little different
    echo = 10 ** (np.interp(FREQ, [np.mean(b) for b in sound.BANDS], TUNE) / 20) if a.fit else 1
    wave = np.zeros((2, N))
    off = rig.normal(0, 0.06, 3)                                                          # the speaker is not exactly between the ears,
    direct = rig.uniform(0.08, 0.2)                                                       # its direct sound has this many metres to go
    if a.twin:
        shapes, group = like_the_real_one(rig, way, alone, np.zeros(len(P), int) if kind is None else kind)
        off, direct, wait = PLACE[:3] + rig.normal(0, 0.01, 3), PLACE[3] + rig.normal(0, 0.005), later(way)
    for e, s in enumerate((-1, 1)):
        path = (np.linalg.norm(P + off - [s * ears, 0, 0], axis=1) - direct - rng.normal(0, 0.004)) / C * SR + START
        if a.twin:
            path = path + wait[e]
        i = np.floor(path).astype(int); part = path - i; ok = (i >= 0) & (i < N)
        shadow = 1 / (1 + shade * (FREQ[None] / 6000) ** 1.5 * np.maximum(-s * side[:, None], 0))
        if a.twin:
            shape, shadow = shapes[e], np.ones((len(shapes[e]), 1))
        if loud.ndim == 1:
            todo = [(loud, ok, 1)]
        else:                                                                             # three pitches for the clear echoes, once is enough for the dust
            todo = [(q, ok & ~dust if dust is not None else ok, only) for q, only in zip(loud.T, SPREAD)] + ([(loud[:, 1], ok & dust, (1 if dull_dust is None else dull_dust @ SPREAD))] if dust is not None else [])
            if a.twin:                                                                    # the clear echoes are as loud as measured, only the scattered ones are fitted (echo)
                late = ok & ~alone & ~dust                                                # hundreds of later echoes: those from one direction get one sound for all of them, that is fast
                size = np.stack([np.bincount(group, q ** 2 * late, len(shape)) for q in loud.T], 1)
                todo = [(q, ok & alone, only / echo) for q, only in zip(loud.T, SPREAD)] + [(loud[:, 1], late, np.sqrt(size / np.maximum(size[:, 1:2], 1e-30)) @ SPREAD / echo)] + todo[3:]
        for q, ok, only in todo:
            sides, at_ = np.unique(group[ok], return_inverse=True) if loud.ndim > 1 else (np.arange(168 if a.twin else 144), group[ok])
            ir = np.bincount(at_ * 2 * N + i[ok], (q * (1 - part))[ok], len(sides) * 2 * N) + np.bincount(at_ * 2 * N + i[ok] + 1, (q * part)[ok], len(sides) * 2 * N)
            each, only = (only[sides], 1) if np.ndim(only) == 2 else (1, only)
            wave[e] += np.fft.irfft((np.fft.rfft(ir.reshape(len(sides), 2 * N)) * shape[sides] * shadow[sides] * each).sum(0) * only * CHIRP[e] * echo)[:N]
        wave[e, START - 32:START + 352] += PULSE[e]
    noise = np.fft.irfft(np.fft.rfft(rng.normal(0, 1, (2, 2 * N))) * np.sqrt(10 ** ((NOISE + rng.normal(0, 3)) / 10) / 48))[:, :N]  # 48: power of the window in loudness()
    return (wave + noise) * np.exp(rng.normal(0, 0.15))


def see(pos, yaw, tilt, room):
    """What the camera sees: it looks slightly up or down (tilt)."""
    d = CAMERA @ np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
    return cast(turn(d, yaw), pos, *room)[0]


def view(rng, room):
    """A place and what the camera sees there. Of a few places the one that comes closest to a middle distance drawn from the real pictures."""
    want, best = np.interp(rng.uniform(0, 100), range(101), MIDDLE), None
    for _ in range(4):
        spot = a_place(rng, *room)
        if spot is None:
            continue
        tilt = rng.normal(TILT, 0.01 if HIGH else 0.03)
        z = see(*spot, tilt, room)
        miss = abs(np.log(np.median(z) / want))
        if best is None or miss < best[0]:
            best = (miss, spot, z, tilt)
    return best


def one_try(seed):
    """A recording and its depth map, for calibrate()"""
    rng = np.random.default_rng([1, seed]); v = None
    while v is None:
        room = a_room(rng); v = view(rng, room)
    return listen(rng, *v[1], room), v[2].reshape(SIDE, SIDE)


def tries(n):
    """n of them, by all workers, with the settings as they are now"""
    if a.workers < 2:
        return zip(*map(one_try, range(n)))
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        return zip(*pool.map(one_try, range(n)))


def middle_loudness(n=100):
    """of n simulated recordings, in dB (5 pitches, time)"""
    return 10 * np.log10(sound.loudness(torch.from_numpy(np.stack(next(tries(n)))).float()[..., START - sound.START:]).median(0).values.numpy() + 1e-12)


def copy_the_recorder(steps):
    """--twin: measure simulated recordings in the same way as the real ones, and add to the filters of the ears what is missing, for every direction together
    with its neighbours. So it does not matter that the measurement shows weak pitches of the direct sound too strong: both are measured with the same mistake."""
    global HEARS, LATER, BEND, TWICE
    import twin_bv2
    flat = np.abs(AT) < 999
    for step in range(steps + 1):
        waves, maps = tries(480)
        X = twin_bv2.short_clicks(torch.from_numpy(np.stack(waves)).float()[..., START - sound.START:])
        t = twin_bv2.measure(X, twin_bv2.look(maps, TAN, TILT, HIGH or np.nan), np.mean(EARS), say=lambda *_: None, place=PLACE)
        miss, few = np.nan_to_num(twin["hears"] - t["hears"]), np.where(t["count"] >= 12, t["count"], 0) * np.isfinite(twin["hears"][0, :, 5])
        mean = (miss * (few * flat)[None, :, None]).sum((0, 1)) / np.maximum((few * flat).sum() * 2, 1)
        close = np.maximum(1 - np.abs(AT[:, None] - AT) / 20, 0) * few                      # neighbours count less, and few walls count little next to the middle of all directions
        by = (np.einsum("ij,ejk->eik", close, miss) + 10 * mean) / (close.sum(1)[:, None] + 10)
        off = np.abs(miss[:, flat & (few > 0)]).mean((0, 1))
        print(f"copy of the recorder, round {step + 1}: echoes of walls are {off[2]:.1f}, {off[5]:.1f}, {off[8]:.1f} dB off at 4, 10 and 16 kHz (in the middle of all {(flat & (few > 0)).sum()} directions {mean[2]:+.1f}, {mean[5]:+.1f}, {mean[8]:+.1f} dB too quiet), "
              f"of the floor {np.round(miss[:, AT == 999].mean((0, 1))[[2, 5, 8]], 1)} dB too quiet", flush=True)
        wrong = np.nan_to_num(twin["late"] - t["late"]) if "late" in twin else np.zeros_like(LATER)
        if np.any(wrong):
            print(f"  their moments in each ear are {np.abs(wrong[:, flat & (few > 0)]).mean() / SR * C * 100:.2f} cm off, those of the floor {np.abs(wrong[:, AT == 999]).mean() / SR * C * 100:.2f} cm; 0.5 to 1 kHz {mean[0]:+.1f} dB too quiet", flush=True)
        if any(PAIRS):
            two = [np.nan_to_num(twin[k] - t[k]) * q for k, q in zip(("bend", "twice"), PAIRS[1:])]
            print(f"  echoes off a wall and the floor are {np.round(two[0].mean(0)[[2, 5, 8]], 1)} dB too quiet at 4, 10 and 16 kHz, those off two walls {np.round(two[1][[2, 5, 8]], 1)} dB", flush=True)
        if step == steps:
            all_ = lambda q: np.nanmedian(q["spread"][:, flat & (few > 0)], (0, 1))[[2, 5, 8]].round(0).astype(int).tolist()
            print(f"  half of all walls lie within {all_(twin)} dB at 4, 10 and 16 kHz in the real recordings, within {all_(t)} dB in the simulated ones", flush=True)
        if step < steps:
            if any(PAIRS):
                BEND, TWICE = BEND + two[0], TWICE + two[1]
            HEARS, LATER = HEARS + by, LATER + np.einsum("ij,ej->ei", close, wrong) / (close.sum(1) + 10)


def fit_the_rest():
    """--twin: the first echo of every wall is as loud as measured. What comes later or from everywhere, echoes after several bounces and scattered ones, is fitted to the
    loudness of the real recordings: how much two, three and more bounces cost, and how loud the scattered ones are at each pitch."""
    global PARTS, LOSS, TUNE
    LOSS, TUNE, part = np.zeros((3, 3)), np.zeros(5), []
    for k in range(6):                                                                    # the same recordings five times: with one part of the echoes at a time, and without any
        PARTS = np.eye(6)[k, :5]
        part.append(sound.loudness(torch.from_numpy(np.stack(next(tries(120)))).float()[..., START - sound.START:]).numpy().astype(np.float64))
    PARTS = np.ones(5)
    part = np.stack(part)
    quiet, part = part[5], np.maximum(part[:5] - part[5], 0)                              # (parts, recordings, 5 pitches, time), energy
    away = (np.arange(quiet.shape[2]) * 64 - sound.START) / SR * C / 2
    k = np.flatnonzero((away > 0.7) & (away < 9)); m = away[k]
    part, quiet, want = part[..., k], quiet[..., k], FADE[:, k]

    def off(b, x):  # how far the middle recording is from the real one at pitch b, and how unusual these numbers are (the simulated rooms are not the same as the real ones, that alone gives about 3 dB)
        two, three, more, dust = x
        have = part[0, :, b] + part[1, :, b] * 10 ** (-two / 10) + part[2, :, b] * 10 ** (-three / 10) + part[3, :, b] * 10 ** (-more / 10) + part[4, :, b] * 10 ** (dust / 10) + quiet[:, b]
        miss = 10 * np.log10(np.median(have, 0) + 1e-12) - want[b]
        return 4 * np.abs(miss).mean() / 3 * max(np.abs(miss).mean() / 3, 1e-9) + (two / 4) ** 2 + ((three - two) / 4) ** 2 + ((more - three) / 6) ** 2 + (dust / 8) ** 2
    five, three = np.log2([np.mean(b) for b in sound.BANDS]), np.log2([1000, 4000, 8000])
    best = np.zeros((5, 4))
    for b in range(5):                                                                    # one number after the other, until nothing gets better
        for step in (4, 2, 1):
            for _ in range(20):
                at = [best[b] + step * v for v in (np.zeros(4), *np.eye(4), *-np.eye(4), np.array([1, 1, 0, 0]), np.array([-1, -1, 0, 0]), np.array([1, 1, 1, 0]), np.array([-1, -1, -1, 0]))]
                at = [np.clip(v, [-6, -6, -6, -15], [20, 25, 30, 30]) for v in at]
                n = int(np.argmin([off(b, v) for v in at]))
                best[b] = at[n]
                if n == 0:
                    break
    LOSS = np.stack([best[:2, :3].mean(0), best[1:3, :3].mean(0), best[2:, :3].mean(0)], 1)   # after two, three and more bounces, at three pitches
    fixed = [np.interp(five, three, v) for v in LOSS]
    TUNE = np.array([min((off(b, np.r_[[v[b] for v in fixed], g]), g) for g in np.arange(-15, 30.5, 1.5))[1] for b in range(5)])
    print("dB lost in addition at 1, 4 and 8 kHz: " + "; ".join(f"after {n} bounces " + ", ".join(f"{v:.0f}" for v in q) for n, q in zip(("two", "three", "more"), LOSS)) + ". Scattered echoes louder at "
          + ", ".join(f"{lo / 1000:g} to {hi / 1000:g} kHz by {t:+.0f} dB" for (lo, hi), t in zip(sound.BANDS, TUNE)), flush=True)


def calibrate():
    """Make the echoes as loud as in the real recordings: same loudness between 1.5 and 4 m, 4 to 14 kHz, background noise taken out. With --fit then also at
    every pitch, near and far."""
    global GAIN, TUNE, FADES
    if FADE is None:
        GAIN = 0.2
        return 0.0
    column = lambda m: (sound.START + 2 * m / C * SR) / 64
    clean = lambda x: np.maximum(10 ** (x / 10) - 10 ** (x[:, -12:-4].mean(1, keepdims=True) / 10), 1e-12)
    at = slice(int(column(1.5)), int(column(4)) + 1)
    real = lambda x: 10 * np.log10(clean(x)) - 10 * np.log10(clean(FADE)[2:4, at].mean())  # 0 dB = the real echoes between 1.5 and 4 m, 4 to 14 kHz

    def ours():  # the middle loudness of 80 simulated recordings
        rng, waves = np.random.default_rng(1), []
        while len(waves) < 80:
            room = a_room(rng); v = view(rng, room)
            if v is not None:
                waves.append(listen(rng, *v[1], room))
        return 10 * np.log10(sound.loudness(torch.from_numpy(np.stack(waves)).float()[..., START - sound.START:]).median(0).values.numpy() + 1e-12)
    if a.twin:
        copy_the_recorder(2)
        fit_the_rest()
        copy_the_recorder(1)
        now, more = middle_loudness(), 0.0
    else:
        now = ours()
        more = 10 * np.log10(clean(FADE)[2:4, at].mean() / clean(now)[2:4, at].mean())
    GAIN *= 10 ** (more / 20)
    now = now + more
    if a.fit and not a.twin:
        away = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8])                                # metres
        near = lambda x: np.stack([10 * np.log10(clean(x)[:, int(column(m - 0.4)):int(column(m + 0.4)) + 1].mean(1)) for m in away], 1)
        ok = near(FADE) > 10 * np.log10((10 ** (FADE[:, -12:-4].mean(1, keepdims=True) / 10)) / 4)  # where the real echoes can be told from the noise
        for step in range(4):
            miss = np.clip(near(FADE) - near(now if step == 0 else ours()), -25, 25)
            line = np.zeros((5, 2))
            for b in range(5):  # a straight line through what is missing: at every pitch so much, and so much more per metre
                k = ok[b] | (away <= 2)
                line[b] = np.linalg.lstsq(np.stack([np.ones(k.sum()), away[k]], 1) / away[k][:, None] ** 0.5, miss[b, k] / away[k] ** 0.5, rcond=None)[0]
            if step == 3:
                break
            TUNE = np.clip(TUNE + 0.8 * line[:, 0], -20, 20)
            FADES = np.clip(FADES + 0.8 * np.array([line[:2, 1].mean(), line[1:3, 1].mean(), line[2:, 1].mean()]), -8, 2)
        now = ours()
        print("echoes louder at " + ", ".join(f"{lo / 1000:g} to {hi / 1000:g} kHz by {t:+.1f} dB" for (lo, hi), t in zip(sound.BANDS, TUNE)) + "; and per metre by " + ", ".join(f"{t:+.1f}" for t in FADES) + " dB at 1, 4 and 8 kHz")
    both, col = (real(FADE), real(now)), [int(column(m)) for m in (1, 2, 3, 4, 6, 8, 12)]
    print("loudness of the echoes in dB, real / simulated    " + "".join(f"{m:>11d} m" for m in (1, 2, 3, 4, 6, 8, 12)))
    for n, (lo, hi) in enumerate(sound.BANDS):
        print(f"  {lo / 1000:4.1f} to {hi / 1000:4.1f} kHz                               " + "".join(f"{both[0][n, k]:5.0f} / {both[1][n, k]:4.0f}".rjust(13) for k in col))
    return more


def way_here(rng, pos, yaw, air, solids, columns):
    """The last a.walk places of a robot that has just arrived here, the oldest first. It moved ahead at its own speed and turned a little."""
    lo, hi = air[0]
    speed = a.every * rng.uniform(*[float(v) for v in a.speed.split(",")])
    for k in range(80):
        speed = speed if k < 20 else speed * 0.95                                         # where there is no way: first other curves, then slower
        curve = a.every * np.radians(rng.normal(0, 4 + k % 20 / 3))
        p_, y_, out = pos, yaw, [(pos, yaw)]
        for _ in range(a.walk - 1):
            by = curve + np.radians(rng.normal(0, 1.5))
            p_ = p_ - speed * rng.uniform(0.75, 1.25) * np.array([np.sin(y_ - by / 2), 0, np.cos(y_ - by / 2)]); y_ = y_ - by
            free = all(lo[i] + 0.2 < p_[i] < hi[i] - 0.2 for i in (0, 2)) and all((np.abs(turn(p_ - m, -w))[[0, 2]] > b[[0, 2]] + 0.1).any() for _, b, m, w in solids)
            if not free or any(np.hypot(p_[0] - x, p_[2] - z) < r + 0.15 for x, z, r in columns):
                break
            out.append((p_, y_))
        if len(out) == a.walk:
            return out[::-1]
    return [(pos, yaw)] * a.walk                                                          # no room to move: it stood still


def one_part(job):
    part, first, n = job
    rng = np.random.default_rng([a.seed, first])
    where = os.path.join(a.out, f"Sim{part}")
    for s in ("audio", "depth"):
        os.makedirs(os.path.join(where, s), exist_ok=True)
    rows, i = [], 0
    while i < n:
        room = a_room(rng)
        for _ in range(a.poses):
            v = view(rng, room)
            if v is None or i >= n:
                break
            _, spot, z, tilt = v
            places, same = [spot], None
            if a.walk > 1:
                places, same = way_here(rng, *spot, *room), first + i
            for k, spot in enumerate(places):
                q = z if k == len(places) - 1 else see(*spot, tilt, room)
                np.save(os.path.join(where, "depth", f"{i}.npy"), (np.clip(q, 0.1, 60).reshape(SIDE, SIDE) * 1000).astype(np.uint16))
                sf.write(os.path.join(where, "audio", f"{i}.wav"), (listen(rng, *spot, room, same) * SIZE).T, SR, subtype="FLOAT")
                rows.append((i, 10.0 * i if a.walk == 1 else 1e6 * (i // a.walk) + a.every * k, f"Sim{part}/audio/", f"{i}.wav", f"Sim{part}/depth/", f"{i}.npy")); i += 1
    rows = pd.DataFrame(rows, columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name"])
    m = max(1, n // 10)                                                                   # whole rooms go to one split
    for name, r in (("train", rows[:n - 2 * m]), ("val", rows[n - 2 * m:n - m]), ("test", rows[n - m:])):
        r.to_csv(os.path.join(where, name + ".csv"), index=False)
    return n


if __name__ == "__main__":
    torch.set_num_threads(1)
    louder = calibrate()
    print("the depth camera " + (f"is {HIGH:.2f} m above the floor and tilted by {np.degrees(TILT):+.1f} degrees, as the real one" if HIGH else "sits anywhere from 0.4 to 1.5 m above the floor and looks straight ahead"))
    if not a.twin:
        print(f"echoes made {abs(louder):.1f} dB {'louder' if louder > 0 else 'quieter'} to match the real recordings: an echo from 1 m has {GAIN:.2f} times the size of the direct sound")
    else:
        os.makedirs(os.path.join(a.out, "Sim0"), exist_ok=True)
        np.savez(os.path.join(a.out, "Sim0", "recorder.npz"), hears=HEARS, at=AT, v=PLACE, tune=TUNE, loss=LOSS, late=LATER, bend=BEND, twice=TWICE)  # the copy as it was used
    each = a.n // a.workers // a.walk * a.walk
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        done = sum(pool.imap_unordered(one_part, [(w, w * each, each) for w in range(a.workers)]))
    print(f"{done} simulated recordings in {a.out}")
