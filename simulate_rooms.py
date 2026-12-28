"""Simulated rooms to practise in before training on the real recordings. No sound or picture in here is real.

Why: there are only 1,911 real training recordings from 7 places. Robots, cars and radar systems have the same problem, and there
it is common to train in a simulation first and to finish on real data. The simulation does not have to be right in every detail.
What is not known (how hard the walls are, what the ear shapes do, where the speaker sits) is drawn at random for every
recording, so that the network can't rely on it and learns what is always true: how distance and direction turn into sound
("domain randomisation", Tobin et al. 2017, arXiv 1703.06907).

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
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()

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
    MIDDLE = rig["middle"]                                                            # middle distance of the real pictures, percentiles
    NOISE = np.interp(FREQ, [900, 2750, 6000, 11000, 17000], FADE[:, -12:-4].mean(1))  # background noise in dB, from the end of the recordings
else:
    t = np.arange(132) / SR
    PULSE = np.zeros((2, 384)); PULSE[:, 32:164] = np.sin(2 * np.pi * (20 * t + 19980 / 0.006 * t ** 2)) * np.hanning(132) ** 0.3
    PULSE /= np.linalg.norm(PULSE[0]); NOISE, SIZE, FADE, MIDDLE = np.full(len(FREQ), -50.0), 1.0, None, np.exp(np.linspace(np.log(0.6), np.log(6), 101))
PULSE = PULSE * np.r_[np.ones(284), np.hanning(200)[100:]]                             # no click at the end
GAIN = 1.0                                                                             # how loud echoes are next to the direct sound, set in calibrate()
CHIRP = np.fft.rfft(PULSE[:, 32:232] * np.r_[np.ones(150), np.hanning(100)[50:]], 2 * N)  # what the speaker sends, as each ear hears it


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
    for _ in range(rng.choice([0, 0, 0, 1, 2, 4])):
        columns.append((rng.uniform(0, w), rng.uniform(0, l), rng.uniform(0.1, 0.45)))
    return np.array(air, float), solids, columns


def a_place(rng, air, solids, columns):
    """Somewhere in the first room, not inside or right next to a thing, looking anywhere."""
    lo, hi = air[0]
    for _ in range(100):
        pos = np.array([rng.uniform(lo[0] + 0.4, hi[0] - 0.4), -rng.uniform(0.4, 1.5), rng.uniform(lo[2] + 0.4, hi[2] - 0.4)])
        free = all((np.abs(turn(pos - m, -yaw))[[0, 2]] > b[[0, 2]] + 0.25).any() for _, b, m, yaw in solids)
        if free and all(np.hypot(pos[0] - x, pos[2] - z) > r + 0.3 for x, z, r in columns):
            return pos, rng.uniform(0, 2 * np.pi)
    return None


def mirror_images(pos, air, hard):
    """Where the speaker seems to be after bouncing off the walls of the first room, seen from the recorder, and how loud."""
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
    return P, hard ** bounces / np.linalg.norm(P, axis=1)


def listen(rng, pos, yaw, room):
    """The recording at this place: (2 ears, N samples), direct sound = 1."""
    air, solids, columns = room
    hard, rough = rng.uniform(0.35, 0.95), np.exp(rng.uniform(np.log(0.05), np.log(0.6)))
    near = GAIN * np.exp(rng.normal(0, 0.4))                                              # an echo from 1 m next to the direct sound
    P, loud = mirror_images(pos, air, hard)
    r = np.linalg.norm(P, axis=1)
    way = P / r[:, None]
    wall, _ = cast(way, pos, air[:1], [], [])                                             # an image is heard if the wall in that direction
    free, _ = cast(way, pos, air, solids, columns)                                        # is in sight: no thing before it, no open door
    loud = loud * np.where(np.abs(free - wall) < 0.02, 1, 0.1)
    P = turn(P, -yaw)
    far, cos = cast(turn(BALL, yaw), pos, air, solids, columns)
    dust = BALL * 2 * far[:, None]                                                        # there and back
    P = np.concatenate([P, dust])
    loud = np.concatenate([loud, rough * np.sqrt(4 * np.pi / len(BALL)) * np.sqrt(cos) * rng.normal(0, 1, len(BALL)) / np.maximum(2 * far, 0.3)])
    for lo, hi, mid, by in solids:                                                        # flat fronts of furniture that face the recorder
        q = turn(pos - mid, -by)
        for i in (0, 2):
            j = 2 - i
            if lo[j] < q[j] < hi[j] and q[1] > lo[1] and not lo[i] < q[i] < hi[i]:
                foot = q.copy(); foot[i] = hi[i] if q[i] > hi[i] else lo[i]
                v = turn(turn(foot - q, by), -yaw); P = np.concatenate([P, 2 * v[None]]); loud = np.r_[loud, hard / np.linalg.norm(2 * v)]
    for x, z, rad in columns:
        v = np.array([x - pos[0], 0, z - pos[2]]); d = np.linalg.norm(v); v = turn(v / d * (d - rad), -yaw)
        P = np.concatenate([P, 2 * v[None]]); loud = np.r_[loud, hard * np.sqrt(rad / d) / np.linalg.norm(2 * v)]
    r = np.linalg.norm(P, axis=1)
    way = P / r[:, None]
    back = rng.uniform(0.1, 0.6)
    loud = 2 * near * loud * (back + (1 - back) * (1 + way[:, 2]) / 2)                    # the speaker faces ahead
    # ears: a place each, and a filter that depends on the direction (12 steps up/down, 3 steps left/right)
    ears = rng.uniform(*EARS) / 2
    high = np.degrees(np.arcsin(np.clip(-way[:, 1], -1, 1)))
    group = np.clip((high + 90) // 15, 0, 11).astype(int) * 3 + np.digitize(way[:, 0], [-0.33, 0.33])
    mid, side = -82.5 + 15 * (np.arange(36) // 3), np.arange(36) % 3 - 1
    notch, slope, wide, depth = rng.uniform(4500, 9000), rng.uniform(0, 90), rng.uniform(500, 2000), rng.uniform(0, 0.95)
    shape = 1 - depth * np.exp(-0.5 * ((FREQ[None] - notch - slope * mid[:, None]) / wide) ** 2)
    shade, even = rng.uniform(0.2, 1.5), rng.normal(0, 3, 12)
    shape = shape * 10 ** (np.interp(FREQ, np.linspace(0, 22050, 12), even) / 20)         # walls and speaker are not the same at every pitch
    wave = np.zeros((2, N))
    off = rng.normal(0, 0.06, 3)                                                          # the speaker is not exactly between the ears,
    direct = rng.uniform(0.08, 0.2)                                                       # its direct sound has this many metres to go
    for e, s in enumerate((-1, 1)):
        path = (np.linalg.norm(P + off - [s * ears, 0, 0], axis=1) - direct - rng.normal(0, 0.004)) / C * SR + START
        i = np.floor(path).astype(int); part = path - i; ok = (i >= 0) & (i < N)
        ir = np.bincount(group[ok] * 2 * N + i[ok], (loud * (1 - part))[ok], 36 * 2 * N) + np.bincount(group[ok] * 2 * N + i[ok] + 1, (loud * part)[ok], 36 * 2 * N)
        shadow = 1 / (1 + shade * (FREQ[None] / 6000) ** 1.5 * np.maximum(-s * side[:, None], 0))
        wave[e] = np.fft.irfft((np.fft.rfft(ir.reshape(36, 2 * N)) * shape * shadow).sum(0) * CHIRP[e])[:N]
        wave[e, START - 32:START + 352] += PULSE[e]
    noise = np.fft.irfft(np.fft.rfft(rng.normal(0, 1, (2, 2 * N))) * np.sqrt(10 ** ((NOISE + rng.normal(0, 3)) / 10) / 48))[:, :N]  # 48: power of the window in loudness()
    return (wave + noise) * np.exp(rng.normal(0, 0.15))


def view(rng, room):
    """A place and what the camera sees there. Of a few places the one that comes closest to a middle distance drawn from the real pictures."""
    want, best = np.interp(rng.uniform(0, 100), range(101), MIDDLE), None
    for _ in range(4):
        spot = a_place(rng, *room)
        if spot is None:
            continue
        tilt = rng.normal(0, 0.03)                                                        # the camera looks slightly up or down
        d = CAMERA @ np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
        z, _ = cast(turn(d, spot[1]), spot[0], *room)
        miss = abs(np.log(np.median(z) / want))
        if best is None or miss < best[0]:
            best = (miss, spot, z)
    return best


def calibrate():
    """Make the echoes as loud as in the real recordings: same loudness between 1.5 and 4 m, 4 to 14 kHz, background noise taken out."""
    global GAIN
    if FADE is None:
        GAIN = 0.2
        return 0.0
    rng = np.random.default_rng(1)
    waves = []
    while len(waves) < 80:
        room = a_room(rng); v = view(rng, room)
        if v is not None:
            waves.append(listen(rng, *v[1], room))
    w = torch.from_numpy(np.stack(waves)).float()[..., START - sound.START:]
    ours = 10 * np.log10(sound.loudness(w).median(0).values.numpy() + 1e-12)
    clean = lambda x: np.maximum(10 ** (x / 10) - 10 ** (x[:, -12:-4].mean(1, keepdims=True) / 10), 1e-12)
    at = slice(int((sound.START + 2 * 1.5 / C * SR) / 64), int((sound.START + 2 * 4 / C * SR) / 64) + 1)
    more = 10 * np.log10(clean(FADE)[2:4, at].mean() / clean(ours)[2:4, at].mean())
    GAIN *= 10 ** (more / 20)
    real = lambda x: 10 * np.log10(clean(x)) - 10 * np.log10(clean(FADE)[2:4, at].mean())  # 0 dB = the real echoes between 1.5 and 4 m, 4 to 14 kHz
    both, col = (real(FADE), real(ours) + more), [int((sound.START + 2 * m / C * SR) / 64) for m in (1, 2, 3, 4, 6, 8, 12)]
    print("loudness of the echoes in dB, real / simulated    " + "".join(f"{m:>11d} m" for m in (1, 2, 3, 4, 6, 8, 12)))
    for n, (lo, hi) in enumerate(sound.BANDS):
        print(f"  {lo / 1000:4.1f} to {hi / 1000:4.1f} kHz                               " + "".join(f"{both[0][n, k]:5.0f} / {both[1][n, k]:4.0f}".rjust(13) for k in col))
    return more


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
            spot, z = v[1:]
            np.save(os.path.join(where, "depth", f"{i}.npy"), (np.clip(z, 0.1, 60).reshape(SIDE, SIDE) * 1000).astype(np.uint16))
            sf.write(os.path.join(where, "audio", f"{i}.wav"), (listen(rng, *spot, room) * SIZE).T, SR, subtype="FLOAT")
            rows.append((i, 10.0 * i, f"Sim{part}/audio/", f"{i}.wav", f"Sim{part}/depth/", f"{i}.npy")); i += 1
    rows = pd.DataFrame(rows, columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name"])
    m = max(1, n // 10)                                                                   # whole rooms go to one split
    for name, r in (("train", rows[:n - 2 * m]), ("val", rows[n - 2 * m:n - m]), ("test", rows[n - m:])):
        r.to_csv(os.path.join(where, name + ".csv"), index=False)
    return n


if __name__ == "__main__":
    torch.set_num_threads(1)
    louder = calibrate()
    print(f"echoes made {louder:+.1f} dB louder to match the real recordings: an echo from 1 m has {GAIN:.2f} times the size of the direct sound")
    each = a.n // a.workers
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        done = sum(pool.imap_unordered(one_part, [(w, w * each, each) for w in range(a.workers)]))
    print(f"{done} simulated recordings in {a.out}")
