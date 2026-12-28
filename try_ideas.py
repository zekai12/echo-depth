"""Try ideas for the sonar layer on real recordings, without a graphics card.

One training of the full network takes two hours on a graphics card, and free hours on one are few. This is a small version of the
sonar layer (Beam in echo_model.py): sound pictures of 128 x 128 instead of 256 x 256, 32 distances instead of 64, half as many numbers
everywhere. Four of them train side by side on the four cores of a free notebook. The scores are lower than those of the full
network. What counts here is the difference that an idea makes.

The ideas are not tested one by one but as a designed experiment, as it is usual in materials science: 8 ideas, each on or off, 16 of
the 256 combinations, chosen so that every idea is on in 8 of them, every pair of ideas is on together in 4, and the effect of one idea
is not mixed up with the common effect of two others (a fractional factorial design of resolution IV). So all 16 trainings tell
something about every idea.

  python try_ideas.py --data ROOMS --out DIR          ROOMS: made by berkeley_rooms.py --keep_far (or by simulate_rooms.py)
  python try_ideas.py ... --always wg --ideas tpnulvkm  the second set of 8 ideas, all setups with walls and louder with distance
"""
import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import echo_model
import sound
from odds import decide_cpu, odds_loss

ALL = {"w": "walls are mirrors", "g": "louder with distance", "h": "holes: their edges left out", "c": "loudness of the pitches varies",
       "r": "hears the room as a whole", "f": "a band of pitches is blanked", "a": "starts from the average room", "s": "rooms stretched to other sizes",
       "t": "hears before and after", "p": "32 bands of pitches, not 16", "b": "whole picture per distance", "n": "two more 3D looks",
       "u": "learned edges", "l": "training goal closer to d1", "v": "square root of the loudness", "k": "finds out where the ears sit",
       "m": "a stretch of time is blanked"}
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--work", default="/tmp/ideas", help="folder for the sound pictures")
p.add_argument("--minutes", type=float, default=145, help="training time per setup")
p.add_argument("--jobs", type=int, default=4, help="setups that train at the same time, each on one core")
p.add_argument("--setups", type=int, default=16, help="16, or 8 for a rougher first look")
p.add_argument("--far", type=float, default=12.0, help="distances end here (metres)")
p.add_argument("--views", default="13,6", help="ranges of the two spectrograms and of the delay picture, in metres")
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--check_every", type=int, default=6000, help="recordings between two looks at the validation recordings")
p.add_argument("--ideas", default="wghcrfas", help="the letters of the 8 ideas to try (ALL in this script)")
p.add_argument("--always", default="", help="letters of ideas that are on in every setup")
p.add_argument("--one", default="", help="(used by the script itself) train this one setup")
a = p.parse_args()
IDEAS = {k: ALL[k] for k in a.ideas}
assert len(IDEAS) == 8 and all(k in ALL and k not in IDEAS for k in a.always), "8 different letters in --ideas, and none of them in --always"
SIDE, MAP, BINS = 128, 64, 32
WIDE, NEAR = (float(v) for v in a.views.split(","))
KINDS = (slice(0, 2), slice(2, 4), slice(4, 5))  # two ears far, two ears near, delay between the ears
FIRST = (0 if WIDE >= a.far else sound.START, sound.START, sound.START)


# ---------------------------------------------------------------- pictures, made once for all setups
def table(part):
    out = []
    for place in sorted(os.listdir(a.data)):
        f = os.path.join(a.data, place, part + ".csv")
        if os.path.exists(f):
            out.append(pd.read_csv(f).assign(place=place))
    return pd.concat(out, ignore_index=True)


def lined_up(rows, form):
    w = sound.load(a.data, rows)
    quiet = sound.no_rumble(w)[..., :sound.SEARCH + sound.LONG]
    return sound.line_up(w, sound.starts(quiet, form).float().mean(1).round().long())


def make(job):
    """Sound pictures and small depth maps for a few recordings. Depth in metres, 0 = no reading. The second map also has 0 next to holes."""
    k, rows, form = job
    torch.set_num_threads(1)
    w = lined_up(rows, form)
    small = lambda v: F.interpolate(v, size=(SIDE, SIDE), mode="bilinear", align_corners=False, antialias=True)
    x = [small(sound.spectrogram(w, WIDE, FIRST[0])), small(sound.spectrogram(w, NEAR, FIRST[1])), small(sound.delays(w, NEAR, FIRST[2]))]
    X, D = (np.load(os.path.join(a.work, f), mmap_mode="r+") for f in ("sound.npy", "depth.npy"))
    X[k:k + len(rows)] = torch.cat(x, 1).half().numpy()
    for i, (folder, name) in enumerate(zip(rows["depth path"], rows["depth file name"])):
        d = np.load(os.path.join(a.data, folder, name)).astype(np.float32) / 1000
        near = F.max_pool2d(torch.from_numpy(d == 0).float()[None, None], 3, 1, 1)[0, 0].numpy() > 0
        r, c = (((np.arange(MAP) + 0.5) * s / MAP).astype(int) for s in d.shape)
        d = np.minimum(np.nan_to_num(d), a.far)
        D[k + i, 0], D[k + i, 1] = d[r][:, c], np.where(near, 0, d)[r][:, c]
    return len(rows)


def prepare():
    parts = {q: table(q) for q in ("train", "val", "test")}
    rows = pd.concat(parts.values(), ignore_index=True)
    os.makedirs(a.work, exist_ok=True)
    first = parts["train"].iloc[np.unique(np.linspace(0, len(parts["train"]) - 1, 2000).round().astype(int))]
    form = sound.direct_sound(sound.no_rumble(sound.load(a.data, first))[..., :sound.SEARCH + sound.LONG])
    for f, shape in (("sound.npy", (len(rows), 5, SIDE, SIDE)), ("depth.npy", (len(rows), 2, MAP, MAP))):
        np.lib.format.open_memmap(os.path.join(a.work, f), "w+", np.float16, shape).flush()
    jobs = [(k, rows.iloc[k:k + 32], form) for k in range(0, len(rows), 32)]
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        for _ in pool.imap_unordered(make, jobs):
            pass
    json.dump({q: len(t) for q, t in parts.items()}, open(os.path.join(a.work, "sizes.json"), "w"))
    return parts


# ---------------------------------------------------------------- one setup
def d1_of(guess, true):
    """Share of the known pixels within 25% of the true distance, for every recording."""
    ok = true > 0
    r = torch.maximum(guess / true.clamp(min=1e-6), true / guess)
    return ((r < 1.25) & ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)


class KnowsAverage(torch.nn.Module):
    """The sonar layer sees every distance and direction in the same way: it has no place to keep that the floor is always at the bottom of the
    picture, 1 to 2 m away. Here the odds of the average training room are its first guess, and the sound multiplies them. Both are learned further."""
    def __init__(self, beam, room):
        super().__init__()
        self.beam, self.room = beam, torch.nn.Parameter(room)

    def forward(self, x):
        q = self.beam(x)
        return q + F.interpolate(self.room[None], size=q.shape[-2:], mode="bilinear", align_corners=False)


def decide(raw):
    """Raw numbers of the layer for 16 x 16 tiles to the likeliest distance for every pixel of the small depth map."""
    return decide_cpu(F.interpolate(raw, size=(MAP, MAP), mode="bilinear", align_corners=False).softmax(1), a.far)[:, 0]


def swap(x):
    """The mirrored room: ears swapped."""
    return torch.cat([x[:, [1, 0, 3, 2]], x[:, 4:].flip(-2)], 1)


def train_one(name):
    on, seed = name[1:].split("_s")
    on += a.always
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    X, D = (np.load(os.path.join(a.work, f), mmap_mode="r") for f in ("sound.npy", "depth.npy"))
    n = json.load(open(os.path.join(a.work, "sizes.json")))
    train, val, test = np.split(np.arange(len(X)), [n["train"], n["train"] + n["val"]])
    at = [torch.linspace(0, s + 2 * m / sound.SPEED * sound.SR, SIDE) for s, m in zip(FIRST, (WIDE, NEAR, NEAR))]  # sample of every column
    loud = [((t - sound.START) / sound.SR * sound.SPEED / 2).clamp(min=0.5) if "g" in on else torch.ones(SIDE) for t in at[:2]]

    def sounds(i):
        x = torch.from_numpy(X[np.sort(i)].astype(np.float32))
        x[:, :2], x[:, 2:4] = x[:, :2] * loud[0], x[:, 2:4] * loud[1]
        if "v" in on:
            x[:, :4] = x[:, :4].clamp(min=0).sqrt()
        return x if norm is None else torch.cat([(x[:, k] - m) / sd for k, (m, sd) in zip(KINDS, norm)], 1)

    norm = None
    some = sounds(np.random.default_rng(0).choice(train, min(1024, len(train)), replace=False))
    norm = [(some[:, k].mean().item(), some[:, k].std().item()) for k in KINDS]
    per = [256 / t[-1].item() for t in at]  # columns per sample, the layer counts 256 of them
    direct = [sound.START * q - 0.5 for q in per]  # column of the direct sound
    net = echo_model.Beam([2, 2, 1], direct, [2 / sound.SPEED * sound.SR * q for q in per], BINS, a.far,
                          view=[float(v) for v in a.view.split(",")], walls=4 if "w" in on else 0, size=0.5, again=False, whole=16 if "r" in on else 0,
                          bands=32 if "p" in on else 16, before_after=(1, 3, 9) if "t" in on else (), picture="b" in on, deeper=2 if "n" in on else 0, find_ears="k" in on)
    if "u" in on:
        net = torch.nn.Sequential(net, echo_model.Edges(BINS, MAP // 16))
    if "a" in on:
        net = KnowsAverage(net, echo_model.average_room(torch.from_numpy(D[train[::7], 0].astype(np.float32)), BINS, a.far))
    answer = lambda x: F.interpolate(net(x), size=(MAP, MAP), mode="bilinear", align_corners=False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    truth = torch.from_numpy(np.concatenate([D[val, 0], D[test, 0]]).astype(np.float32))

    def look(idx, true, mirror=False, keep=None):
        net.eval()
        out = []
        with torch.no_grad():
            for i, t in zip(np.array_split(idx, math.ceil(len(idx) / 50)), true.tensor_split(math.ceil(len(idx) / 50))):
                x = sounds(i)
                q = net(x)
                if mirror:  # odds multiplied with those of the mirrored room (raw numbers added)
                    q = q + net(swap(x)).flip(-1)
                if keep is not None:
                    keep.append((q - q.mean(1, keepdim=True)).half())
                out.append(d1_of(decide(q), t))
        net.train()
        return torch.cat(out)

    rng, t0, seen, best, curve = np.random.default_rng(int(seed)), time.time(), 0, (-1, None, 0), []
    while True:
        for i in np.array_split(rng.permutation(train), math.ceil(len(train) / 32)):
            gone = (time.time() - t0) / 60 / a.minutes
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (0.01 + 0.99 * (1 + math.cos(math.pi * min(gone, 1))) / 2)
            i = np.sort(i)
            x, y = sounds(i), torch.from_numpy(D[i, 1 if "h" in on else 0].astype(np.float32))[:, None]
            m = torch.rand(len(i)) < 0.5
            x[m], y[m] = swap(x[m]), y[m].flip(-1)
            if "s" in on:  # half of the rooms become up to a quarter bigger or smaller
                size = torch.where(torch.rand(len(i)) < 0.5, 1.25 ** (2 * torch.rand(len(i)) - 1), 1.0)
                x, y = echo_model.stretch(x, y / a.far, size, [(direct[k] + 0.5) * SIDE / 256 - 0.5 for k in (0, 0, 1, 1, 2)])
                y = y * a.far
            if "c" in on:  # other walls swallow other pitches: about 3 dB, along a smooth curve, the same for both ears
                q = 10 ** (F.interpolate(3 * torch.randn(len(i), 1, 6), size=SIDE, mode="linear", align_corners=True) / (40 if "v" in on else 20))[..., None]
                for k, (mean, sd) in zip(KINDS[:2], norm):
                    x[:, k] = x[:, k] * q + mean / sd * (q - 1)
            for k in "fm":  # blank a random band of up to a fifth of the pitches, or a random stretch of up to a fifth of the time
                if k in on:
                    size = (torch.rand(len(i)) * 25).long()
                    start = (torch.rand(len(i)) * (SIDE - size)).long()
                    rows = torch.arange(SIDE)[None]
                    band = ((rows >= start[:, None]) & (rows < (start + size)[:, None]))[:, None]
                    x = x.masked_fill(band[..., None] if k == "f" else band[:, :, None], 0)
            opt.zero_grad()
            q = answer(x)
            loss = odds_loss(q, y, a.far)
            if "l" in on:
                loss = loss + 2 * echo_model.share_outside(q, y, a.far)
            loss.backward()
            opt.step()
            seen += len(i)
            if seen // a.check_every > (seen - len(i)) // a.check_every or gone >= 1:
                v = look(val, truth[:len(val)]).mean().item()
                curve.append(round(v, 4))
                if v > best[0]:
                    best = (v, {k: q.clone() for k, q in net.state_dict().items()}, seen)
            if gone >= 1:
                break
        if gone >= 1:
            break
    net.load_state_dict(best[1])
    odds = []
    ears = [p for k, p in net.state_dict().items() if k.endswith("ears")]
    if ears:
        print(f"the ears sit {4 * ears[0][0]:.2f} m below and {4 * ears[0][1]:.2f} m ahead of the camera")
    out = {"name": name, "val": look(val, truth[:len(val)]), "val_mirror": look(val, truth[:len(val)], True, odds),
           "test": look(test, truth[len(val):]), "test_mirror": look(test, truth[len(val):], True, odds)}
    odds = torch.cat(odds).float()
    np.save(os.path.join(a.out, name + "_odds.npy"), F.avg_pool2d(odds, odds.shape[-1] // 16).half().numpy())
    torch.save(best[1], os.path.join(a.out, name + ".pt"))
    np.savez(os.path.join(a.out, name + ".npz"), curve=curve, seen=seen, best_at=best[2], **{k: v.numpy() for k, v in out.items() if k != "name"})


# ---------------------------------------------------------------- all setups
def design(n):
    """The first 8 setups alone are a design of resolution III, all 16 one of resolution IV. Setup 1 has every idea off."""
    out = []
    for half in (0, 1):
        for k in range(8):
            x, y, z = k & 1, k >> 1 & 1, k >> 2 & 1
            on = [x, y, z, x ^ y, x ^ z, y ^ z, x ^ y ^ z, 0]
            out.append([1 - v for v in on] if half else on)
    return out[:n]


def main():
    t0 = time.time()
    say = lambda *v: print(f"{(time.time() - t0) / 60:.0f} min:", *v, flush=True)
    os.makedirs(a.out, exist_ok=True)
    parts = prepare()
    say("sound pictures ready:", ", ".join(f"{len(t)} {q}" for q, t in parts.items()))
    D = np.load(os.path.join(a.work, "depth.npy"), mmap_mode="r")
    n = [len(t) for t in parts.values()]
    room = np.stack([np.nanmedian(np.where(D[:n[0]:7, 0, r] > 0, D[:n[0]:7, 0, r], np.nan), 0) for r in range(MAP)])
    for q, i in (("validation", slice(n[0], n[0] + n[1])), ("test", slice(n[0] + n[1], None))):
        true = torch.from_numpy(D[i, 0].astype(np.float32))
        say(f"the average room without any sound scores d1 {d1_of(torch.from_numpy(room).float()[None], true).mean():.3f} on the {q} recordings")
    ideas = list(IDEAS)
    names = ["x" + "".join(k for k, v in zip(ideas, on) if v) + f"_s{i}" for i, on in enumerate(design(a.setups))]
    me = [sys.executable, "-W", "ignore", os.path.abspath(__file__)] + sys.argv[1:]
    waiting, running, done = list(names), {}, {}
    while waiting or running:
        while waiting and len(running) < a.jobs:
            q = waiting.pop(0)
            running[q] = subprocess.Popen(me + ["--one", q], stdout=open(os.path.join(a.out, q + ".log"), "w"), stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
        time.sleep(1)
        for q in [q for q, r in running.items() if r.poll() is not None]:
            if running.pop(q).returncode:
                say(f"FAILED {q}:", open(os.path.join(a.out, q + ".log")).read().strip().split("\n")[-1])
                continue
            z = done[q] = np.load(os.path.join(a.out, q + ".npz"))
            say(f"{q:12s} {int(z['seen']):7d} recordings heard, val d1 {z['val'].mean():.3f}, test {z['test'].mean():.3f}, with mirror {z['val_mirror'].mean():.3f} {z['test_mirror'].mean():.3f} | "
                + " ".join(f"{v:.3f}" for v in z["curve"][:: max(1, len(z["curve"]) // 6)]))
    names = [q for q in names if q in done]
    if len(names) > 1:  # several setups that listen together: their odds multiplied
        order = sorted(names, key=lambda q: -done[q]["val_mirror"].mean())
        true, total, sizes = torch.from_numpy(D[n[0]:, 0].astype(np.float32)), 0, {2, 3, 4, 8, len(names)}
        print("\nSEVERAL SETUPS TOGETHER (the best ones by validation, with mirror, odds multiplied)")
        for k, q in enumerate(order, 1):
            total = total + torch.from_numpy(np.load(os.path.join(a.out, q + "_odds.npy")).astype(np.float32))
            if k in sizes:
                d1 = torch.cat([d1_of(decide(r), t) for r, t in zip(total.split(50), true.split(50))])
                print(f"  best {k:2d}: val d1 {d1[:n[1]].mean():.3f}, test {d1[n[1]:].mean():.3f}" + (f"   ({' '.join(order[:k])})" if k < 5 else ""), flush=True)
    A = np.array([[1.0] + [0.5 if k in q.split("_")[0][1:] else -0.5 for k in ideas] for q in names])
    use = [0] + [k for k in range(1, 9) if len(set(A[:, k])) > 1] if len(names) else [0]
    A = A[:, use]
    spare = len(names) - np.linalg.matrix_rank(A)
    if spare < 1 or np.linalg.matrix_rank(A) < A.shape[1]:
        say("too few finished setups to work out what each idea does")
        return
    from scipy import stats
    fit = np.linalg.pinv(A)
    blocks = {}  # recordings that belong together: a walk of the robot (Berkeley), or 20 recordings in a row in the same room
    for q in ("val", "test"):
        t = parts[q]
        walk = pd.to_numeric(t["time"], errors="coerce").fillna(0) // 1e6 if "time" in t and q == "test" else pd.Series(0, t.index)
        if walk.nunique() <= 5:
            walk = t["place"] + (t.groupby("place").cumcount() // 20).astype(str)
        blocks[q] = pd.factorize(walk)[0]
    print(f"\nWHAT EACH IDEA DOES (d1 with it minus d1 without it, one fit through {len(names)} setups, {spare} spare; +- is a 95% interval)")
    print(f"  {'':36s}{'val':20s}{'test':20s}{'val, mirror':20s}test, mirror")
    cols = []
    for q in ("val", "test", "val_mirror", "test_mirror"):
        y = np.stack([done[s][q] for s in names])                 # (setups, recordings)
        b = blocks[q.split("_")[0]]
        e = fit @ y.mean(1)
        var = ((y.mean(1) - A @ e) ** 2).sum() / spare * (fit ** 2).sum(1)
        pick = np.random.default_rng(0).integers(0, b.max() + 1, (2000, b.max() + 1))  # redraw whole walks
        per, size = np.stack([np.bincount(b, v) for v in y]), np.bincount(b)
        var = var + np.var((per[:, pick].sum(2) / size[pick].sum(1)).T @ fit.T, axis=0)
        cols.append((e, stats.t.ppf(0.975, spare) * np.sqrt(var)))
    for j, k in enumerate(use[1:], 1):
        print(f"  {ideas[k - 1]}  {IDEAS[ideas[k - 1]]:33s}" + "".join(f"{e[j]:+.3f} +-{w[j]:.3f}       " for e, w in cols), flush=True)
    print("  average of all setups:              " + "".join(f"{e[0]:.3f}                " for e, _ in cols))
    say("ALL DONE")


if __name__ == "__main__":
    train_one(a.one) if a.one else main()
