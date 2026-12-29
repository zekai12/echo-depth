"""Why are real recordings so much harder than simulated ones? This script looks for the reason in the recordings from Berkeley. It trains nothing.

  python why_bv2.py --bv1 FOLDER --answers FOLDER --out FOLDER

--bv1      made by prepare_bv1.py: every recording of every walk, one after the other
--answers  what trained networks said (NAME_odds.npy from try_ideas.py) about the --n_val and --n_test recordings that berkeley_rooms.py chooses

1 The same moment?   When the robot comes closer to a wall, the echo gets earlier. If the sound was recorded a little later than the depth map, the echo is too early
                     whenever the robot moves. So the echoes of flat walls are looked up for every possible delay between sound and depth map: where are they loudest?
2 How exact is the depth camera?  Two recordings that sound exactly the same were made while the robot stood still. Do their depth maps agree?
3 Where are the points lost?      By the kind of surface, by distance, by the place in the picture, by walk. Too near or too far?
4 What kind of mistake?           The whole room too big or too small, all networks wrong in the same place, or too coarse a picture?
"""
import argparse
import glob
import math
import multiprocessing
import os
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import sound
from odds import decide_cpu
from twin_bv2 import flat_parts

p = argparse.ArgumentParser()
p.add_argument("--bv1", required=True)
p.add_argument("--answers", default="")
p.add_argument("--out", required=True)
p.add_argument("--n_val", type=int, default=800, help="as for berkeley_rooms.py")
p.add_argument("--n_test", type=int, default=1200)
p.add_argument("--n", type=int, default=9000, help="recordings for parts 1 and 2, evenly over all walks")
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--ears", type=float, default=0.235, help="metres between the ears")
p.add_argument("--far", type=float, default=12.0)
p.add_argument("--shift", type=int, default=634, help="as for berkeley_rooms.py")
p.add_argument("--jobs", type=int, default=4)
a = p.parse_args()
TAN = [math.tan(math.radians(float(v) / 2)) for v in a.view.split(",")]
MAP, C, SR = 64, sound.SPEED, sound.SR
LENGTH = sound.START + int(2 * 9 / C * SR)                                                  # the first 9 metres are enough for flat walls


# ---------------------------------------------------------------- recordings
def tables():
    """All recordings of all walks, in the order of the csv files, with their neighbours: row number of the recording 1 step later (-1 = the walk ends)."""
    t = pd.concat([pd.read_csv(os.path.join(a.bv1, q + ".csv")).assign(part=q) for q in ("train", "val", "test")], ignore_index=True)
    t["walk"] = t["part"] + "/" + t["depth path"].str.rsplit("/", n=1).str[0]
    t["date"] = t["depth path"].str.split("/").str[0]
    after = pd.Series(t.index, t.index).groupby(t["walk"]).shift(-1).fillna(-1).astype(int).values
    before = pd.Series(t.index, t.index).groupby(t["walk"]).shift(1).fillna(-1).astype(int).values
    return t, before, after


def steps(rows, k, before, after):
    """The recordings k steps later (k < 0: earlier), -1 where the walk is over."""
    rows = np.array(rows)
    for _ in range(abs(k)):
        rows = np.where(rows >= 0, (after if k > 0 else before)[rows], -1)
    return rows


def depth(f, size=MAP):
    """A small depth map in metres, 0 = no reading, the same points as in try_ideas.py"""
    d = np.nan_to_num(np.load(os.path.join(a.bv1, f)).astype(np.float32))
    r, c = (((np.arange(size) + 0.5) * s / size).astype(int) for s in d.shape)
    return np.minimum(np.where(d < 0, 0, d).round() / 1000, a.far)[r][:, c]


def wave(files):
    w = np.zeros((2, LENGTH + 1500), np.float32)
    for k, f in enumerate(files):
        x = np.load(os.path.join(a.bv1, f))[a.shift:][:w.shape[1]]
        w[k, :len(x)] = x
    return w


def noise(files):
    """How loud is it before the chirp arrives? dB"""
    x = np.stack([np.load(os.path.join(a.bv1, f))[:a.shift - 50] for f in files]).astype(np.float32)
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    x = np.fft.irfft(np.fft.rfft(x) * np.clip((f - 300) / 300, 0, 1), x.shape[1])          # without rumble, as in sound.no_rumble. No torch here: these run in copies of this program
    return 10 * np.log10((x[:, 50:-50] ** 2).mean() + 1e-14)


def first_sound(w):
    """Sample where the direct sound starts, one for both ears"""
    quiet = sound.no_rumble(w)[..., :sound.SEARCH + sound.LONG]
    return sound.starts(quiet, sound.direct_sound(quiet)).float().mean(1).round().long()


def each(f, jobs):
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        return pool.map(f, jobs, chunksize=16)


def in_walk(files):
    """Three depth maps in a row -> the flat walls ahead in the middle one: direction, distance one step before, now and one step later."""
    walls = [flat_parts(depth(f), TAN)[0] for f in files]
    out = []
    for az, now, share in walls[1]:
        if abs(az) > 45 or not 0.7 < now < 6 or share < 0.04:
            continue
        near = [min([(abs(q - now) + abs(b - az) / 60, q) for b, q, _ in w if abs(q - now) < 1 and abs(b - az) < 30], default=(0, np.nan))[1] for w in (walls[0], walls[2])]
        out.append((az, near[0], now, near[1]))
    return out


# ---------------------------------------------------------------- 1 and 2: sound against depth map
DELAYS = np.arange(-2, 2.01, 0.05)                                                          # steps that the sound was recorded later than the depth map
OFF = np.arange(-70, 71)                                                                    # samples: ears and loudspeaker do not sit exactly in the camera


def echoes(t, before, after):
    """The clicks of many recordings, and the flat walls in their depth maps."""
    rows = np.unique(np.linspace(0, len(t) - 1, a.n).round().astype(int))
    b, n = steps(rows, -1, before, after), steps(rows, 1, before, after)
    rows, b, n = (v[(b >= 0) & (n >= 0)] for v in (rows, b, n))
    f = t["depth path"].values
    walls = each(in_walk, list(zip(f[b], f[rows], f[n])))
    W = torch.from_numpy(np.stack(each(wave, list(zip(t["audio path left"].values[rows], t["audio path right"].values[rows])))))
    W = sound.line_up(W, first_sound(W))
    forms, e = sound.direct_sounds(W), []
    for w in W[..., :LENGTH].split(1000):
        x = sound.clicks(w, forms)
        x = (x / x[..., sound.START - 8:sound.START + 9].abs().amax(-1, keepdim=True)) ** 2
        e.append(F.conv1d(x.flatten(0, 1)[:, None], torch.hann_window(12, periodic=True)[1:].float()[None, None] / 6, padding=5).reshape(x.shape))
    e = torch.cat(e).numpy()
    k = np.array([(i, *w) for i, ws in enumerate(walls) for w in ws])
    return rows, 10 * np.log10(e + 1e-7), k


def due(az, way):
    """Sample of a wall's echo in the left and the right ear: the way there and back, the ear on the side of the wall hears it earlier."""
    side = a.ears / 2 * np.sin(np.radians(az))
    return np.stack([sound.START + (2 * way - s * side) / C * SR for s in (-1, 1)], -1)


def loud_at(e, rec, sample):
    """dB at these samples plus every offset: (walls, offsets), average of both ears."""
    k = np.clip(np.round(sample).astype(int)[..., None] + OFF, 0, e.shape[-1] - 1)          # (walls, ears, offsets)
    return np.mean([e[rec, s][np.arange(len(rec))[:, None], k[:, s]] for s in (0, 1)], 0)


def same_moment(t, rows, e, k):
    rec, (az, was, now, will) = k[:, 0].astype(int), k[:, 1:].T
    speed = (was - will) / 2
    ok = np.isfinite(speed) & (np.abs((was - now) - (now - will)) < 0.15)                   # the same wall in all three maps, at an even speed
    print(f"{len(rows)} recordings, {len(k)} flat walls ahead of the robot, {ok.sum()} of them also one step before and after. They come closer by "
          f"{', '.join(f'{100 * v:.0f}' for v in np.quantile(speed[ok], (0.1, 0.25, 0.5, 0.75, 0.9)))} cm per step (10, 25, 50, 75, 90% of them)")
    use = ok                                                                                # walls that stay where they are only tell how much longer the way is
    walk, names = pd.factorize(t["walk"].values[rows][rec[use]])
    S, n = np.zeros((len(names), len(DELAYS), len(OFF)), np.float32), np.bincount(walk)
    for i, q in enumerate(DELAYS):
        way = now[use] + (will - now if q > 0 else now - was)[use] * q
        np.add.at(S[:, i], walk, loud_at(e, rec[use], due(az[use], way)))

    def best(s, m):
        s = s / m
        i, j = np.unravel_index(s.argmax(), s.shape)
        return DELAYS[i], OFF[j] / SR * C / 2 * 100, s
    q, cm, s = best(S.sum(0), n.sum())
    draws = np.random.default_rng(0).integers(0, len(n), (300, len(n)))
    more = np.array([best(S[d].sum(0), n[d].sum())[:2] for d in draws])
    lo, hi = np.quantile(more[:, 0], (0.025, 0.975))
    zero = np.abs(DELAYS).argmin()
    print(f"these {use.sum()} walls are from {len(n)} walks. Their echoes are loudest if the sound was recorded {q:+.2f} steps later than the depth map (95% interval {lo:+.2f} to {hi:+.2f}),")
    print(f"  and if the way is {cm:+.1f} cm longer than the camera says. {s.max():.1f} dB there, {s[zero].max():.1f} dB for the same moment, {np.median(s):.1f} dB anywhere")
    date = t.drop_duplicates("walk").set_index("walk")["date"][names].values
    for d in sorted(set(date)):
        m = date == d
        if n[m].sum() >= 60:
            x = best(S[m].sum(0), n[m].sum())
            print(f"  {d}: {x[0]:+.2f} steps, {x[1]:+.1f} cm ({n[m].sum()} walls)")
    return q, cm, s


def left_and_right(t, rows, e, k, q, cm):
    """Were the two ears always on the same side? A wall on the right is heard by the right ear first."""
    rec, (az, was, now, will) = k[:, 0].astype(int), k[:, 1:].T
    step = np.nan_to_num(will - now if q > 0 else now - was)
    way = now + np.where(np.abs(step) < 0.8, step, 0) * q + cm / 100
    m = np.abs(az) > 12
    here = np.abs(OFF) <= 3
    right, wrong = (loud_at(e, rec[m], due(v * az[m], way[m]))[:, here].max(1) for v in (1, -1))
    date = t["date"].values[rows][rec[m]]
    walk = t["walk"].values[rows][rec[m]]
    print("walls to the left or to the right: how loud is the echo when the near ear hears it first, and with the ears swapped?")
    for d in sorted(set(date)):
        i = date == d
        w = pd.Series((right - wrong)[i]).groupby(walk[i]).agg(["mean", "size"])
        w = w[w["size"] >= 15]
        print(f"  {d}: {right[i].mean():.1f} dB, swapped {wrong[i].mean():.1f} dB ({i.sum()} walls). Louder with swapped ears in {(w['mean'] < 0).sum()} of {len(w)} walks")


def recorder(t):
    """Is it the same recorder on every date? The direct sound, straight from the loudspeaker to the ears, tells."""
    print("date          recordings   direct sound arrives at sample (left, right)   loudness of the right ear   noise before the chirp   direct sound in 5 bands of pitch, dB (left | right)")
    for d in sorted(t["date"].unique()):
        i = np.flatnonzero(t["date"] == d)
        i = i[np.unique(np.linspace(0, len(i) - 1, 600).round().astype(int))]
        files = list(zip(t["audio path left"].values[i], t["audio path right"].values[i]))
        w = torch.from_numpy(np.stack(each(wave, files)))
        quiet = sound.no_rumble(w)[..., :sound.SEARCH + sound.LONG]
        at = sound.starts(quiet, sound.direct_sound(quiet))
        x = sound.line_up(w, at.float().mean(1).round().long())[..., sound.START - 20:sound.START + 180]
        P = torch.fft.rfft(x).abs().pow(2)
        hz = torch.fft.rfftfreq(x.shape[-1], 1 / SR)
        band = torch.stack([10 * P[..., (hz >= lo) & (hz < hi)].mean(-1).log10() for lo, hi in sound.BANDS], -1).median(0)[0]
        size = 10 * x.pow(2).mean(-1).log10()
        n = np.array(each(noise, files))
        print(f"{d:12s} {(t['date'] == d).sum():8d}      {at[:, 0].float().median():6.0f} {at[:, 1].float().median():6.0f}                                 {(size[:, 1] - size[:, 0]).median():+6.1f} dB"
              f"                  {np.median(n - size.mean(1).numpy()):6.1f} dB            " + " ".join(f"{v:5.1f}" for v in band[0]) + "  | " + " ".join(f"{v:5.1f}" for v in band[1]))


def camera_against_echo(e, k, q, cm):
    """Is there an echo where the camera sees a wall, and do the distances agree?"""
    rec, (az, was, now, will) = k[:, 0].astype(int), k[:, 1:].T
    step = np.nan_to_num(will - now if q > 0 else now - was)
    way = now + np.where(np.abs(step) < 0.8, step, 0) * q + cm / 100
    line = loud_at(e, rec, due(az, way))
    mid = np.abs(OFF) <= 40                                                                 # 15 cm
    top, at = line[:, mid].max(1), OFF[mid][line[:, mid].argmax(1)] / SR * C / 2 * 100
    other = np.random.default_rng(0).permutation(len(rec))
    chance = loud_at(e, rec[other], due(az, way))[:, mid].max(1)                            # the same places in other recordings
    print("How much louder is it where the camera sees a flat wall than at the same place in other recordings? A clear echo is louder than 90% of the others")
    print("  distance    walls   louder by  clear echo   echo minus camera, cm (25, 50, 75% of the clear ones)")
    for lo, hi in ((0.7, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6)):
        m = (now >= lo) & (now < hi)
        if m.sum() < 20:
            continue
        level = np.quantile(chance[m], 0.9)
        c = m & (top > level)
        print(f"  {lo:.1f} to {hi:.1f} m {m.sum():6d}   {top[m].mean() - chance[m].mean():+5.1f} dB   {100 * c.sum() / m.sum():6.0f}%      " + (" ".join(f"{v:+6.1f}" for v in np.quantile(at[c], (0.25, 0.5, 0.75))) if c.any() else ""))


def d1_of(guess, true):
    ok = true > 0
    r = np.maximum(guess / np.maximum(true, 1e-6), true / np.maximum(guess, 1e-6))
    return ((r < 1.25) & ok).sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1)


def standing_still(t, before, after):
    rows = np.unique(np.linspace(0, len(t) - 1, a.n).round().astype(int))
    n = steps(rows, 1, before, after)
    rows, n = rows[n >= 0], n[n >= 0]
    L, R = t["audio path left"].values, t["audio path right"].values
    W = torch.from_numpy(np.stack(each(wave, list(zip(L[np.r_[rows, n]], R[np.r_[rows, n]])))))
    E = sound.line_up(sound.no_rumble(W), first_sound(W))[..., sound.START + sound.LONG:sound.START + int(2 * 6 / C * SR)].numpy()
    x, y = E[:len(rows)], E[len(rows):]
    like = ((x * y).sum((1, 2)) / np.sqrt((x ** 2).sum((1, 2)) * (y ** 2).sum((1, 2)) + 1e-20))
    print("how alike are the echoes of two recordings in a row (1 = the same)? " + " ".join(f"{v:.2f}" for v in np.quantile(like, (0.1, 0.25, 0.5, 0.75, 0.9))) + " (10, 25, 50, 75, 90% of the pairs)")
    f = t["depth path"].values
    print("  alike      pairs   their depth maps agree (d1)   points that differ by more than 5%, 10%, 25%")
    for lo, hi in ((-1, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.98), (0.98, 1.01)):
        m = np.flatnonzero((like >= lo) & (like < hi))[:1500]
        if len(m) < 8:
            continue
        A, B = (np.stack(each(depth, list(f[v[m]]))) for v in (rows, n))
        ok = (A > 0) & (B > 0)
        r = np.abs(np.log(A[ok] / B[ok]))
        print(f"  {max(lo, 0):.2f} to {min(hi, 1):.2f} {len(m):5d}   {d1_of(np.where(ok, A, 1), np.where(ok, B, 0)).mean():.3f}                         " + " ".join(f"{100 * (r > math.log(v)).mean():5.1f}%" for v in (1.05, 1.10, 1.25)))


# ---------------------------------------------------------------- 3 and 4: where are the points lost?
KINDS = ["floor", "ceiling", "wall, seen face on", "wall, seen at an angle", "wall, seen edgeways", "other flat things", "rough or small things", "edge of a thing"]


def kinds(z):
    """The kind of surface at every point of the depth maps z (maps, 64, 64), 0 = no reading: number in KINDS, -1 = no reading"""
    x = (np.arange(MAP) + 0.5) / MAP * 2 - 1
    ok = z > 0
    v = np.where(ok, z, np.nan)
    pad = np.pad(v, ((0, 0), (2, 2), (2, 2)), constant_values=np.nan)
    at = lambda i, j: pad[:, 2 + i:2 + i + MAP, 2 + j:2 + j + MAP]
    near = np.stack([at(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    with np.errstate(all="ignore"):
        edge = np.nanmax(near, 0) / np.nanmin(near, 0) > 1.2
        point = lambda i, j: np.stack([(x[None, None] + 2 * j / MAP) * TAN[0] * at(i, j), (x[None, :, None] + 2 * i / MAP) * TAN[1] * at(i, j), at(i, j)], -1)
        mid, left, right, up, down = point(0, 0), point(0, -2), point(0, 2), point(-2, 0), point(2, 0)
        n = np.cross(right - left, down - up)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        r = np.linalg.norm(mid, axis=-1)
        off = np.max([np.abs((n * (q - mid)).sum(-1)) for q in (left, right, up, down)], 0)
        flat = np.isfinite(off) & (off < 0.03 * r)
        d = (n * mid).sum(-1)
        n = n * np.sign(d)[..., None]
        slope = np.degrees(np.arccos(np.clip(np.abs(d) / r, 0, 1)))                          # 0 = seen face on
    out = np.full(z.shape, 6)
    upright = flat & (np.abs(n[..., 1]) < 0.3)
    out[flat] = 5
    out[upright & (slope < 30)], out[upright & (slope >= 30) & (slope < 60)], out[upright & (slope >= 60)] = 2, 3, 4
    out[flat & (n[..., 1] > 0.9)], out[flat & (n[..., 1] < -0.9)] = 0, 1
    out[edge] = 7
    out[~ok] = -1
    return out


def shares(name, groups, true, right, plain, guess):
    """One line for every group of points: how many there are, how many are right, which share of all lost points they are."""
    known, lost = true > 0, (true > 0) & ~right
    print(f"  {name:26s} points    right   average room   of all lost points   lost because too near / too far")
    for label, m in groups:
        m = m & known
        if m.sum() < 50:
            continue
        w = m & lost
        print(f"  {label:26s} {100 * m.sum() / known.sum():5.1f}%   {100 * right[m].mean():5.1f}%      {100 * plain[m].mean():5.1f}%         {100 * w.sum() / lost.sum():5.1f}%"
              f"               {100 * (guess < true)[w].mean() if w.any() else 0:3.0f}% / {100 * (guess > true)[w].mean() if w.any() else 0:3.0f}%")


def table_of_points(true, guess, room):
    good = lambda g: (true > 0) & (np.maximum(g / np.maximum(true, 1e-6), true / np.maximum(g, 1e-6)) < 1.25)
    right, plain = good(guess), good(np.broadcast_to(room, true.shape))
    k = kinds(true)
    shares("kind of surface", [(v, k == i) for i, v in enumerate(KINDS)], true, right, plain, guess)
    cuts = (0.01, 1, 2, 3, 4, 6, 8, a.far + 0.01)
    shares("true distance", [(f"{lo:.0f} to {min(hi, a.far):.0f} m", (true >= lo) & (true < hi)) for lo, hi in zip(cuts, cuts[1:])], true, right, plain, guess)
    print("  right in every part of the picture (%), average room in brackets")
    for r in range(4):
        s = [(slice(None), slice(16 * r, 16 * r + 16), slice(16 * c, 16 * c + 16)) for c in range(4)]
        print("    " + "   ".join(f"{100 * right[q].sum() / max((true[q] > 0).sum(), 1):3.0f} ({100 * plain[q].sum() / max((true[q] > 0).sum(), 1):3.0f})" for q in s))
    return right


def one_factor(true, guess):
    """d1 if every picture may be made bigger or smaller as a whole, by the best factor that there is"""
    f = np.exp(np.linspace(math.log(0.5), math.log(2), 41))
    q = np.stack([d1_of(guess * v, true) for v in f])
    return q.max(0), f[q.argmax(0)]


def tiles(true, size=16):
    """The true map in 16 x 16 tiles, each with one distance (the middle of what is known there): the best picture that is as coarse as the networks' answers"""
    k = MAP // size
    v = np.where(true > 0, true, np.nan).reshape(len(true), size, k, size, k).transpose(0, 1, 3, 2, 4).reshape(len(true), size, size, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nan_to_num(np.nanmedian(v, -1), nan=1.0)
    return m.repeat(k, 1).repeat(k, 2)


def decide(raw):
    return torch.cat([decide_cpu(F.interpolate(r, size=(MAP, MAP), mode="bilinear", align_corners=False).softmax(1), a.far)[:, 0] for r in raw.split(100)]).numpy()


def like_the_training(true, maps):
    """The training picture that is most similar to each of these pictures: how well does it fit? 16 x 16 tiles. An answer that knows the training by heart can't be better."""
    small = lambda v: torch.from_numpy(tiles(v)[:, 2::4, 2::4]).float().flatten(1).clamp(min=0.05).log()
    known = torch.from_numpy(F.avg_pool2d(torch.from_numpy((true > 0).astype(np.float32))[:, None], 4)[:, 0].numpy() > 0).flatten(1)
    A, B, best = small(true), small(maps), []
    for x, ok in zip(A, known):
        best.append((((B - x).abs() < math.log(1.25)) & ok).float().sum(1).max() / ok.sum().clamp(min=1))
    return torch.stack(best).numpy()


def draw(file, t, rows, true, guess, score):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(score)
    pick = [("worst", order[[len(order) // 50, len(order) // 20, len(order) // 10]]), ("middle", order[[len(order) * 9 // 20, len(order) // 2, len(order) * 11 // 20]]),
            ("best", order[[len(order) * 9 // 10, len(order) * 19 // 20, len(order) * 49 // 50]])]
    fig, ax = plt.subplots(6, 6, figsize=(15, 10), constrained_layout=True)
    for c, (label, ids) in enumerate(pick):
        for r, i in enumerate(ids):
            top = np.quantile(true[i][true[i] > 0], 0.98)
            for k, (v, name) in enumerate(((np.where(true[i] > 0, true[i], np.nan), "true"), (guess[i], "heard"))):
                x = ax[2 * r + k][2 * c]
                m = x.imshow(v, cmap="viridis_r", vmin=0, vmax=top, aspect=TAN[1] / TAN[0])
                x.set_title(f"{label}, {name}" + (f", {100 * score[i]:.0f}% right" if k else f", up to {top:.1f} m"), fontsize=9)
                y = ax[2 * r + k][2 * c + 1]
                if k:
                    ok = true[i] > 0
                    e = np.where(ok, np.log(guess[i] / np.where(ok, true[i], 1)) / math.log(1.25), np.nan)
                    y.imshow(e, cmap="RdBu", vmin=-3, vmax=3, aspect=TAN[1] / TAN[0])
                    y.set_title("red too near, blue too far", fontsize=9)
                else:
                    y.text(0, 0.5, t["walk"].values[rows[i]].replace("/", "\n"), fontsize=7, va="center")
    for x in ax.flat:
        x.set_xticks([]), x.set_yticks([])
        for s in x.spines.values():
            s.set_visible(False)
    fig.savefig(file, dpi=90)
    plt.close(fig)


def answers(t, before, after):
    """Parts 3 and 4"""
    choose = lambda q, n: np.flatnonzero(t["part"] == q)[np.unique(np.linspace(0, (t["part"] == q).sum() - 1, min(n, (t["part"] == q).sum())).round().astype(int))]
    parts = {"val": choose("val", a.n_val), "test": choose("test", a.n_test)}
    rows = np.concatenate(list(parts.values()))
    f = t["depth path"].values
    true = np.stack(each(depth, list(f[rows])))
    train = np.flatnonzero(t["part"] == "train")
    some = np.stack(each(depth, list(f[train[::max(1, len(train) // 5000)]])))
    raws = {os.path.basename(q)[:-9]: torch.from_numpy(np.load(q).astype(np.float32)) for q in sorted(glob.glob(os.path.join(a.answers, "*_odds.npy")))}
    raws = {k: v for k, v in raws.items() if len(v) == len(rows)}
    assert raws, f"no *_odds.npy with {len(rows)} recordings in {a.answers}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        room = np.nan_to_num(np.nanmedian(np.where(some > 0, some, np.nan), 0), nan=1.0)
    alone = {k: decide(v) for k, v in raws.items()}
    guess = decide(sum(raws.values()))
    at = {"val": slice(0, len(parts["val"])), "test": slice(len(parts["val"]), None)}
    score, plain = d1_of(guess, true), d1_of(np.broadcast_to(room, true.shape), true)
    print(f"{len(raws)} networks together. " + ", ".join(f"{q}: d1 {score[i].mean():.3f}, average room {plain[i].mean():.3f}, networks one by one {np.mean([d1_of(v[i], true[i]).mean() for v in alone.values()]):.3f}" for q, i in at.items()))
    print("\n3 WHERE ARE THE POINTS LOST?")
    for q, i in at.items():
        print(f"{q}: {len(true[i])} recordings, {100 * (true[i] > 0).mean():.0f}% of the points known, middle distance {np.median(true[i][true[i] > 0]):.1f} m")
        table_of_points(true[i], guess[i], room)
    print("\n4 WHAT KIND OF MISTAKE?")
    size, factor = one_factor(true, guess)
    size0, _ = one_factor(true, np.broadcast_to(room, true.shape))
    coarse, fine = d1_of(tiles(true), true), d1_of(tiles(true, 32), true)
    votes = np.mean([(np.maximum(v / np.maximum(true, 1e-6), true / np.maximum(v, 1e-6)) < 1.25)[true > 0] for v in alone.values()], 0)
    for q, i in at.items():
        print(f"{q}: as it is {score[i].mean():.3f} | with the best factor for the whole picture {size[i].mean():.3f} (average room {plain[i].mean():.3f} and {size0[i].mean():.3f}) | "
              f"truth in 16 x 16 tiles {coarse[i].mean():.3f}, in 32 x 32 tiles {fine[i].mean():.3f}")
        print(f"   the best factor: {', '.join(f'{v:.2f}' for v in np.quantile(factor[i], (0.1, 0.25, 0.5, 0.75, 0.9)))} (10, 25, 50, 75, 90% of the pictures)")
    if len(alone) > 1:
        print("so many networks are right about a point: " + ", ".join(f"{name} {100 * m.mean():.0f}%" for name, m in (("none", votes == 0), ("up to a quarter", (votes > 0) & (votes <= 0.25)),
              ("a quarter to three quarters", (votes > 0.25) & (votes < 0.75)), ("three quarters or more", (votes >= 0.75) & (votes < 1)), ("all", votes == 1))))
    print("\nthe answer and the true picture so many steps earlier or later (d1), and how much the true picture itself changes")
    for q, i in at.items():
        line, own = [], []
        for k in range(-4, 5):
            n = steps(rows[i], k, before, after)
            ok = n >= 0
            if not ok.any():
                line.append("  -  "), own.append("  -  ")
                continue
            z = np.stack(each(depth, list(f[n[ok]])))
            line.append(f"{d1_of(guess[i][ok], z).mean():.3f}")
            b = np.where((true[i][ok] > 0) & (z > 0), z, 0)
            own.append(f"{d1_of(np.where(true[i][ok] > 0, true[i][ok], 1), b).mean():.3f}")
        print(f"  {q:4s} -4 ... 0 ... +4   answer " + " ".join(line) + "\n" + " " * 24 + "truth  " + " ".join(own))
    print("\nthe answers as they are, and mirrored (are left and right the same everywhere?)")
    turned = d1_of(guess[..., ::-1], true)
    for q, i in at.items():
        date = t["date"].values[rows[i]]
        print("  " + q + ": " + ", ".join(f"{d} {score[i][date == d].mean():.3f}, mirrored {turned[i][date == d].mean():.3f}" for d in sorted(set(date))))
    near = like_the_training(true, some)
    print(f"\nis there a picture like this in the training ({len(some)} of them)? The most similar one would score " + ", ".join(f"{near[i].mean():.3f} for {q}" for q, i in at.items()))
    # which recordings are hard?
    L, R = t["audio path left"].values[rows], t["audio path right"].values[rows]
    W = torch.from_numpy(np.stack(each(wave, list(zip(L, R)))))
    w = sound.line_up(sound.no_rumble(W), first_sound(W), 400).numpy()
    power = lambda lo, hi: 10 * np.log10((w[..., lo:hi] ** 2).mean((1, 2)) + 1e-14)
    before_it = np.array(each(noise, list(zip(L, R))))
    n = steps(rows, 1, before, after)
    z = np.stack([depth(f[v]) if v >= 0 else np.zeros((MAP, MAP), np.float32) for v in n])
    facts = {"most similar training picture, d1": near, "noise before the chirp, dB": before_it - power(400, 600), "loudness of the echoes, dB": power(900, 2600) - power(400, 600),
             "nearest thing, m": np.array([np.quantile(v[v > 0], 0.02) if (v > 0).any() else np.nan for v in true]), "middle distance, m": np.array([np.median(v[v > 0]) if (v > 0).any() else np.nan for v in true]),
             "no reading, % of the points": 100 * (true == 0).mean((1, 2)), "picture changes until next step, %": np.where(n >= 0, 100 * (1 - d1_of(np.where(true > 0, true, 1), np.where(true > 0, z, 0))), np.nan)}
    print("\nwhich recordings are hard? A quarter of the recordings each, from low to high: d1 of the networks (average room)")
    for name, v in facts.items():
        ok = np.isfinite(v)
        if ok.sum() < 40:
            continue
        cuts = np.quantile(v[ok], (0, 0.25, 0.5, 0.75, 1))
        s = [ok & (v >= lo) & (v <= hi) for lo, hi in zip(cuts, cuts[1:])]
        print(f"  {name:36s} up to {' '.join(f'{c:6.1f}' for c in cuts[1:])}   " + "   ".join(f"{score[m].mean():.3f} ({plain[m].mean():.3f})" for m in s))
    print("\nby walk, hardest first: recordings, d1 (average room)")
    g = pd.DataFrame({"walk": t["walk"].values[rows], "d1": score, "plain": plain, "far": facts["middle distance, m"]}).groupby("walk").agg(n=("d1", "size"), d1=("d1", "mean"), plain=("plain", "mean"), far=("far", "mean")).sort_values("d1")
    for name, r in g.iterrows():
        print(f"  {name:60s} {r.n:4.0f}  {r.d1:.3f} ({r.plain:.3f})  middle distance {r.far:.1f} m")
    os.makedirs(a.out, exist_ok=True)
    draw(os.path.join(a.out, "why_pictures.png"), t, rows[at["test"]], true[at["test"]], guess[at["test"]], score[at["test"]])
    np.savez_compressed(os.path.join(a.out, "why_answers.npz"), rows=rows, guess=guess.astype(np.float16), true=true.astype(np.float16), score=score, plain=plain)


def draw_moment(file, s, q, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    m = ax.imshow(s, aspect="auto", origin="lower", cmap="Blues", extent=[OFF[0] / SR * C * 50, OFF[-1] / SR * C * 50, DELAYS[0], DELAYS[-1]])
    ax.plot(cm, q, "o", color="#d03b3b", ms=6)
    ax.set_xlabel("the way is so many cm longer than the camera says"), ax.set_ylabel("sound recorded so many steps\nlater than the depth map")
    ax.set_title("How loud are the echoes where walls should be?", fontsize=11)
    fig.colorbar(m, label="dB")
    fig.savefig(file, dpi=110)


if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.jobs)
    t, before, after = tables()
    print(f"{len(t)} recordings from {t['walk'].nunique()} walks")

    def part(f, *v):
        """One part that goes wrong does not stop the others."""
        try:
            return f(*v)
        except Exception:
            print("THIS PART DID NOT WORK:", traceback.format_exc().strip().split("\n")[-1], "|", traceback.format_exc().strip().split("\n")[-3].strip())
    print("\n1 WERE SOUND AND DEPTH MAP TAKEN AT THE SAME MOMENT?", flush=True)
    found = part(echoes, t, before, after)
    if found:
        rows, e, k = found
        moment = part(same_moment, t, rows, e, k)
        if moment:
            part(camera_against_echo, e, k, *moment[:2])
            part(left_and_right, t, rows, e, k, *moment[:2])
            part(draw_moment, os.path.join(a.out, "why_moment.png"), moment[2], *moment[:2])
    print("\nIS IT THE SAME RECORDER ON EVERY DATE?", flush=True)
    part(recorder, t)
    print("\n2 HOW EXACT IS THE DEPTH CAMERA? Pairs of recordings that follow each other", flush=True)
    part(standing_still, t, before, after)
    if a.answers:
        print("\nWHAT THE TRAINED NETWORKS SAID", flush=True)
        part(answers, t, before, after)
