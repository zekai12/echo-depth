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
  python try_ideas.py ... --always wgt --ideas deijoqyz  the third set
  python try_ideas.py ... --always wg --ideas OSat    every mix of 4 ideas once. O and S came after the three sets
  python try_ideas.py ... --names "x_s0 x_s1 xO_s0 xO_s1"  no design, these setups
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
       "m": "a stretch of time is blanked",
       "d": "neighbour directions sound alike", "e": "every moment hears all others", "i": "a tile's distances compare notes",
       "j": "weights pulled towards zero", "o": "sound against the average sound", "q": "corners with floor and ceiling",
       "y": "blends of two recordings", "z": "one ear switched off at times",
       "O": "first finds the walls all around", "S": "a sharper picture of both ears",
       "T": "also two rooms at once", "F": "as few walls as possible (with O)", "D": "some numbers left out at random",
       "M": "also simulated rooms", "R": "remembers three echoes (with O)",
       "2": "only every second walk", "4": "only every fourth walk", "8": "only every eighth walk", "9": "all walks, every eighth recording"}
p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="places whose name starts with Sim are only used by letter M, if there are also others")
p.add_argument("--out", required=True)
p.add_argument("--work", default="/tmp/ideas", help="folder for the sound pictures")
p.add_argument("--minutes", type=float, default=145, help="training time per setup")
p.add_argument("--jobs", type=int, default=4, help="setups that train at the same time, each on one core")
p.add_argument("--setups", type=int, default=16, help="16, or 8 for a rougher first look")
p.add_argument("--far", type=float, default=12.0, help="distances end here (metres)")
p.add_argument("--views", default="13,6", help="ranges of the two spectrograms and of the delay picture, in metres")
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--tilt", default="0", help="the depth camera looks up by so many degrees (below 0 = down). auto = work it out from the floor in the training maps")
p.add_argument("--check_every", type=int, default=6000, help="recordings between two looks at the validation recordings")
p.add_argument("--ideas", default="wghcrfas", help="the letters of the 8 ideas to try (ALL in this script)")
p.add_argument("--always", default="", help="letters of ideas that are on in every setup")
p.add_argument("--two_rooms", type=int, default=12000, help="letter T: so many new recordings, each made of two from the training that are laid over each other")
p.add_argument("--moves", default="0 0.12 0.25 0.4 0.55", help="letter R: how far the robot may have moved between two recordings, in metres. Nobody knows it, so every wall is looked up for all of them")
p.add_argument("--vote", action="store_true", help="letter R: a map of the walls for every movement, and all walls together vote for the movement that fits")
p.add_argument("--moved", default="", help="letter R: the movement of every recording is known, from this file (how_far.py --path). A robot knows it from its wheels and a gyroscope")
p.add_argument("--every", type=int, default=1, help="letter R: hear only every second (third ...) of the earlier recordings, so that the robot has moved farther in between")
p.add_argument("--keep", action="store_true", help="setups that are already finished in --out are not trained again")
p.add_argument("--names", default="", help="train these setups instead of the 16 mixes, e.g. \"x_s0 xO_s0 x_s1 xO_s1\" (letters after the x, random start after _s)")
p.add_argument("--load", default="", help="train nothing: the networks --names are already in this folder (NAME.pt). They are asked again, and also about 1500 of the recordings that they heard in the training")
p.add_argument("--one", default="", help="(used by the script itself) train this one setup")
a = p.parse_args()
IDEAS = {k: ALL[k] for k in a.ideas}
assert len(set(a.ideas)) == len(a.ideas) <= 8 and all(k in ALL and k not in IDEAS for k in a.always), "up to 8 different letters in --ideas, and none of them in --always"
assert not {"s", "S"} <= set(a.ideas + a.always), "s and S do not go together"
assert not ({"R"} <= set(a.ideas + a.always) and {"S", "o"} & set(a.ideas + a.always)), "R does not go together with S or o"
assert not (a.moved and (a.vote or "s" in a.ideas + a.always + "".join(n.split("_s")[0] for n in a.names.split()))), "--moved does not go together with s or --vote"
BEFORE = 3                                       # letter R: so many earlier echoes
works = lambda k, on: k in on and (k not in "FR" or "O" in on)  # F and R are about the walls that O finds, without O nothing happens
USED = set(a.ideas + a.always + a.names + a.one)
SIDE, MAP, BINS = 128, 64, 32
WIDE, NEAR = (float(v) for v in a.views.split(","))
AVERAGES = {"a tenth": 7, "a fifth": 2}  # step t counts t ** 7 or t ** 2 times: the average of the network over about that share of the training
KINDS = (slice(0, 2), slice(2, 4), slice(4, 5))  # two ears far, two ears near, delay between the ears
SHARP = 4                                        # letter S: a long picture in so many parts, see sound.meet and Agree in echo_model.py
FIRST = (0 if WIDE >= a.far else sound.START, sound.START, sound.START)


# ---------------------------------------------------------------- pictures, made once for all setups
def table(part, sim=False):
    out, places = [], sorted(os.listdir(a.data))
    if any(not k.startswith("Sim") for k in places):  # real recordings, and simulated ones next to them for letter M
        places = [k for k in places if k.startswith("Sim") == sim]
    for place in places:
        f = os.path.join(a.data, place, part + ".csv")
        if os.path.exists(f):
            out.append(pd.read_csv(f).assign(place=place))
    assert out, f"no {'simulated rooms (Sim0, Sim1 ...), letter M needs them' if sim else part + '.csv'} in {a.data}"
    return pd.concat(out, ignore_index=True)


def walks(t):
    """Recordings that belong together, as numbers 0, 1, 2 ...: a walk of the robot (Berkeley), or 20 recordings in a row in the same room (Paris)"""
    walk = pd.to_numeric(t["time"], errors="coerce").fillna(0) // 1e6 if "time" in t else pd.Series(0, t.index)
    if walk.nunique() <= 5:
        walk = t["place"] + (t.groupby("place").cumcount() // 20).astype(str)
    return pd.factorize(walk)[0]


def lined_up(rows, form):
    w = sound.load(a.data, rows)
    quiet = sound.no_rumble(w)[..., :sound.SEARCH + sound.LONG]
    return sound.line_up(w, sound.starts(quiet, form).float().mean(1).round().long())


def depth_maps(rows):
    """Small depth maps in metres, 0 = no reading. The second one also has 0 next to holes. Shape (recordings, 2, MAP, MAP)"""
    out = np.empty((len(rows), 2, MAP, MAP), np.float32)
    for i, (folder, name) in enumerate(zip(rows["depth path"], rows["depth file name"])):
        d = np.load(os.path.join(a.data, folder, name)).astype(np.float32) / 1000
        near = F.max_pool2d(torch.from_numpy(d == 0).float()[None, None], 3, 1, 1)[0, 0].numpy() > 0
        r, c = (((np.arange(MAP) + 0.5) * s / MAP).astype(int) for s in d.shape)
        d = np.minimum(np.nan_to_num(d), a.far)
        out[i] = d[r][:, c], np.where(near, 0, d)[r][:, c]
    return out


def make(job):
    """Sound pictures and small depth maps for a few recordings. With `other` they are made of two recordings each: sound adds up, and the camera would see
    whatever is nearer (letter T)."""
    k, rows, form, forms, other = job
    torch.set_num_threads(1)
    w, d = lined_up(rows, form), depth_maps(rows)
    if other is not None:
        w, e = sound.lay_over(w, lined_up(other, form), forms), depth_maps(other)
        d = np.where((d > 0) & (e > 0), np.minimum(d, e), 0)
    small = lambda v: F.interpolate(v, size=(SIDE, SIDE), mode="bilinear", align_corners=False, antialias=True)
    x = [small(sound.spectrogram(w, WIDE, FIRST[0])), small(sound.spectrogram(w, NEAR, FIRST[1])), small(sound.delays(w, NEAR, FIRST[2]))]
    if "S" in USED:
        x.append(100 * sound.meet(sound.clicks(w, forms), WIDE, sound.START, SIDE, SHARP * SIDE)[:, 0].unflatten(-1, (SHARP, SIDE)).transpose(1, 2))
    X, D = (np.load(os.path.join(a.work, f), mmap_mode="r+") for f in ("sound.npy", "depth.npy"))
    X[k:k + len(rows)], D[k:k + len(rows)] = torch.cat(x, 1).half().numpy(), d
    return len(rows)


def prepare():
    parts = {q: table(q) for q in ("train", "val", "test")}
    if "M" in USED:
        parts["sim"] = table("train", sim=True)
    if "R" in USED:
        t, step = table("before"), lambda t: pd.to_numeric(t["time"]).round().astype("int64")  # recordings from just before the chosen validation and test recordings (berkeley_rooms.py --before)
        heard = {(q, place, s - a.every * (k + 1)) for q in ("val", "test") for place, s in zip(parts[q]["place"], step(parts[q])) for k in range(BEFORE)}
        parts["before"] = t[[k in heard for k in zip(t["part"], t["place"], step(t))]].reset_index(drop=True)
    rows = pd.concat(parts.values(), ignore_index=True)
    os.makedirs(a.work, exist_ok=True)
    first = parts["train"].iloc[np.unique(np.linspace(0, len(parts["train"]) - 1, 2000).round().astype(int))]
    form = sound.direct_sound(sound.no_rumble(sound.load(a.data, first))[..., :sound.SEARCH + sound.LONG])
    forms = sound.direct_sounds(lined_up(first, form))
    jobs = [(k, rows.iloc[k:k + 32], form, forms, None) for k in range(0, len(rows), 32)]
    new = a.two_rooms if "T" in USED else 0  # they stand at the end
    if new:
        print(f"two rooms laid over each other: {100 * sound.left_over(lined_up(first, form), forms):.0f}% of the second direct sound stays after the average one is taken away", flush=True)
        far_apart = len(parts["train"]) // 20  # the training recordings are in the order of the walk: two that are far apart are from different places
        rng = np.random.default_rng(0)
        one = rng.integers(0, len(parts["train"]), new)
        two = (one + rng.integers(far_apart, len(parts["train"]) - far_apart, new)) % len(parts["train"])
        jobs += [(len(rows) + k, parts["train"].iloc[one[k:k + 32]], form, forms, parts["train"].iloc[two[k:k + 32]]) for k in range(0, new, 32)]
    for f, shape in (("sound.npy", (len(rows) + new, 5 + SHARP * ("S" in USED), SIDE, SIDE)), ("depth.npy", (len(rows) + new, 2, MAP, MAP))):
        np.lib.format.open_memmap(os.path.join(a.work, f), "w+", np.float16, shape).flush()
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        for _ in pool.imap_unordered(make, jobs):
            pass
    if "R" in USED:  # which recordings were made 1, 2 and 3 steps (or times --every) earlier on the same walk? The recording itself where there is none
        part = pd.concat([t["part"] if q == "before" else pd.Series(q, t.index) for q, t in parts.items()], ignore_index=True)
        step = pd.to_numeric(rows["time"]).round().astype("int64")
        number = {k: i for i, k in enumerate(zip(part, rows["place"], step))}
        past = np.tile(np.arange(len(rows) + new), (BEFORE, 1)).T
        for i, (q, place, s) in enumerate(zip(part, rows["place"], step)):
            for k in range(BEFORE):
                past[i, k] = number.get((q, place, s - a.every * (k + 1)), i)
        np.save(os.path.join(a.work, "past.npy"), past)
        at = np.split(past != np.arange(len(past))[:, None], np.cumsum([len(t) for t in parts.values()]))
        if a.moved:  # where was the robot 1, 2 and 3 steps (or times --every) earlier, seen from where it is now? Metres to the right and ahead, radians turned to the right since
            t, moved = pd.read_csv(a.moved), np.zeros((len(past), BEFORE, 3), np.float32)
            for q in part.unique():
                i = np.flatnonzero(part == q)
                moved[i], known = echo_model.movement(t[t["part"] == q], rows["place"].values[i], step.values[i], BEFORE, a.every)
                past[i] = np.where(known, past[i], i[:, None])  # not known: from there on back nothing is remembered
            np.save(os.path.join(a.work, "moved.npy"), moved)
            np.save(os.path.join(a.work, "past.npy"), past)
            at = np.split(past != np.arange(len(past))[:, None], np.cumsum([len(t) for t in parts.values()]))
        print("recordings with all three earlier echoes: " + ", ".join(f"{100 * v.all(1).mean():.0f}% {q}" for q, v in zip(parts, at) if q in ("train", "val", "test")), flush=True)
    np.save(os.path.join(a.work, "walk.npy"), walks(parts["train"]))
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
    """The mirrored room: ears swapped (letter R: in all echoes, which stand one after the other, 5 channels each)."""
    if x.shape[1] > 5 + SHARP:
        return torch.cat([swap(v) for v in x.split(5, 1)], 1)
    return torch.cat([x[:, [1, 0, 3, 2]], x[:, 4:].flip(-2)], 1)


class ByKind(torch.nn.Module):
    """The layer wants the far pictures of all echoes first, then the near ones, then the delays."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        v = x.unflatten(1, (1 + BEFORE, 5))
        return self.net(torch.cat([v[:, :, k].flatten(1, 2) for k in KINDS], 1))


def train_one(name):
    on, seed = name[1:].split("_s")
    on += a.always
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    X, D = (np.load(os.path.join(a.work, f), mmap_mode="r") for f in ("sound.npy", "depth.npy"))
    n = json.load(open(os.path.join(a.work, "sizes.json")))
    train, val, test, sim, _, two = np.split(np.arange(len(X)), np.cumsum([n["train"], n["val"], n["test"], n.get("sim", 0), n.get("before", 0)]))
    few = [int(k) for k in on if k in "2489"]
    if few:  # fewer walks (other ones for every random start), or as few recordings from all walks
        walk = np.load(os.path.join(a.work, "walk.npy"))
        train = train[(np.arange(len(train)) if few[0] == 9 else walk) % min(few[0], 8) == int(seed) % min(few[0], 8)]
        print(f"{len(train)} recordings from {len(np.unique(walk[train]))} walks")
    E = 1 + BEFORE * works("R", on)  # so many echoes are heard
    past = np.load(os.path.join(a.work, "past.npy"), mmap_mode="r") if E > 1 else None
    moved = torch.from_numpy(np.load(os.path.join(a.work, "moved.npy"))) if E > 1 and a.moved else None
    other_way = torch.tensor([-1.0, 1.0, -1.0])  # the movement in the mirrored room
    more = [v for k, v in (("T", two), ("M", sim)) if k in on]  # new recordings are drawn as often as the real ones
    at = [torch.linspace(0, s + 2 * m / sound.SPEED * sound.SR, SIDE) for s, m in zip(FIRST, (WIDE, NEAR, NEAR))]  # sample of every column
    loud = [((t - sound.START) / sound.SR * sound.SPEED / 2).clamp(min=0.5) if "g" in on else torch.ones(SIDE) for t in at[:2]]

    def sounds(i):
        x = torch.from_numpy(X[np.sort(i)][:, :5 + SHARP * ("S" in on)].astype(np.float32))
        x[:, :2], x[:, 2:4] = x[:, :2] * loud[0], x[:, 2:4] * loud[1]
        if "v" in on:
            x[:, :4] = x[:, :4].clamp(min=0).sqrt()
        return x if norm is None else torch.cat([(x[:, k] - m) / sd for k, (m, sd) in zip(KINDS, norm)] + [x[:, 5:]], 1)

    def echoes(i, alone=False):
        """The pictures of recordings i, with letter R also those of the three recordings before (alone: the same recording in their place, that means there are none)."""
        out = [sounds(i)]
        for k in range(E - 1):
            j = i if alone else past[i, k]
            order = np.argsort(j, kind="stable")
            out.append(out[0] if alone else sounds(j[order])[np.argsort(order, kind="stable")])
        return torch.cat(out, 1)

    norm = None
    some = sounds(np.random.default_rng(0).choice(train, min(1024, len(train)), replace=False))
    norm = [(some[:, k].mean().item(), some[:, k].std().item()) for k in KINDS]
    if "o" in on:  # every pitch and moment against its average over the recordings, both ears alike: what is always there (loudspeaker, robot) goes away
        both = [torch.cat([some[:, k], swap(some)[:, k]]) for k in KINDS]
        norm = [(v.mean(0), (v.var(0) + 0.01 * v.var()).sqrt()) for v in both]
    per = [256 / t[-1].item() for t in at]  # columns per sample, the layer counts 256 of them
    direct = [sound.START * q - 0.5 for q in per]  # column of the direct sound
    meet = None
    if "S" in on:
        q = 256 / (sound.START + int(2 * WIDE / sound.SPEED * sound.SR))
        meet = dict(t0=sound.START * q - 0.5, per_m=2 / sound.SPEED * sound.SR * q, scale=0.23 / some[:, 5:].std().item())
    room_heights = echo_model.heights(torch.from_numpy(D[train[::7], 0].astype(np.float32)), [float(v) for v in a.view.split(",")]) if "q" in on else ()
    net = echo_model.Beam([2, 2, 1], direct, [2 / sound.SPEED * sound.SR * q for q in per], BINS, a.far,
                          view=[float(v) for v in a.view.split(",")], walls=4 if "w" in on else 0, size=0.5, again=False, whole=16 if "r" in on else 0,
                          bands=32 if "p" in on else 16, before_after=(1, 3, 9) if "t" in on else (), picture="b" in on, deeper=2 if "n" in on else 0, find_ears="k" in on,
                          all_moments="e" in on, along_ray="i" in on, smooth=5 if "d" in on else 0, corners=room_heights, outline=4 if "O" in on else 0, meet=meet,
                          drop=0.1 if "D" in on else 0.0, before=E - 1, moves="known" if a.moved else [(float(v) * a.every, 0.0) for v in a.moves.split()], vote=a.vote, tilt=find_tilt(D[train[::max(1, len(train) // 1200)], 0]) if a.tilt == "auto" else float(a.tilt))
    if "u" in on:
        net = torch.nn.Sequential(net, echo_model.Edges(BINS, MAP // 16))
    if "a" in on:
        net = KnowsAverage(net, echo_model.average_room(torch.from_numpy(D[train[::7], 0].astype(np.float32)), BINS, a.far))
    if E > 1:
        net = ByKind(net)
    walls = next((m for m in net.modules() if isinstance(m, echo_model.Outline)), None)

    def ask(x, m=None):
        """The odds for the sound pictures x. m: the movement of these recordings, if it is known"""
        if m is not None:
            walls.moved = m
        return net(x)

    answer = lambda x, m=None: F.interpolate(ask(x, m), size=(MAP, MAP), mode="bilinear", align_corners=False)
    pull = lambda k, v: v.ndim > 1 and not k.endswith("room")  # the weights, not the offsets and not the average room
    opt = torch.optim.AdamW([dict(params=[v for k, v in net.named_parameters() if pull(k, v) == q], weight_decay=0.3 * q) for q in (True, False)]
                            if "j" in on else net.parameters(), lr=1e-3)
    truth = torch.from_numpy(np.concatenate([D[val, 0], D[test, 0]]).astype(np.float32))

    def look(idx, true, mirror=False, keep=None, alone=False):
        net.eval()
        out = []
        with torch.no_grad():
            for i, t in zip(np.array_split(idx, math.ceil(len(idx) / 50)), true.tensor_split(math.ceil(len(idx) / 50))):
                x = echoes(i, alone)
                here = None if moved is None else moved[i]
                q = ask(x, here)
                if mirror:  # odds multiplied with those of the mirrored room (raw numbers added)
                    q = q + ask(swap(x), None if here is None else here * other_way).flip(-1)
                if keep is not None:
                    keep.append((q - q.mean(1, keepdim=True)).half())
                out.append(d1_of(decide(q), t))
        net.train()
        return torch.cat(out)

    rng, t0, seen, best, curve = np.random.default_rng(int(seed)), time.time(), 0, (-1, None, 0), []
    steps, averages = 0, [[p.detach().clone() for p in net.parameters()] for _ in AVERAGES]
    if a.load:
        best, averages = (0, torch.load(os.path.join(a.load, name + ".pt"), map_location="cpu", weights_only=True), 0), []
    while not a.load:
        order = rng.permutation(np.concatenate([train] + [rng.choice(v, len(train)) for v in more]))
        for i in np.array_split(order, math.ceil(len(order) / 32)):
            gone = (time.time() - t0) / 60 / a.minutes
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (0.01 + 0.99 * (1 + math.cos(math.pi * min(gone, 1))) / 2)
            i = np.sort(i)
            x, y = echoes(i), torch.from_numpy(D[i, 1 if "h" in on else 0].astype(np.float32))[:, None]
            if E > 1:  # a quarter of the time without the earlier echoes, as at the start of a walk
                m = torch.rand(len(i)) < 0.25
                x[m] = x[m, :5].repeat(1, E, 1, 1)
            m = torch.rand(len(i)) < 0.5
            x[m], y[m] = swap(x[m]), y[m].flip(-1)
            here = None if moved is None else torch.where(m[:, None, None], moved[i] * other_way, moved[i])
            if "s" in on:  # half of the rooms become up to a quarter bigger or smaller
                size = torch.where(torch.rand(len(i)) < 0.5, 1.25 ** (2 * torch.rand(len(i)) - 1), 1.0)
                x, y = echo_model.stretch(x, y / a.far, size, [(direct[k] + 0.5) * SIDE / 256 - 0.5 for k in (0, 0, 1, 1, 2)] * E)
                y = y * a.far
            if "c" in on:  # other walls swallow other pitches: about 3 dB, along a smooth curve, the same for both ears
                q = 10 ** (F.interpolate(3 * torch.randn(len(i), 1, 6), size=SIDE, mode="linear", align_corners=True) / (40 if "v" in on else 20))[..., None]
                for part in x.split(5, 1)[:E]:
                    for k, (mean, sd) in zip(KINDS[:2], norm):
                        part[:, k] = part[:, k] * q + mean / sd * (q - 1)
            if "z" in on:  # in every fifth recording one ear hears nothing (0 = the average), and there is no delay between the ears
                off = torch.rand(len(i)) < 0.2
                left = torch.rand(len(i)) < 0.5
                for part in x.split(5, 1) if E > 1 else (x,):
                    part[:, [0, 2]] = part[:, [0, 2]].masked_fill((off & left)[:, None, None, None], 0)
                    part[:, [1, 3]] = part[:, [1, 3]].masked_fill((off & ~left)[:, None, None, None], 0)
                    part[:, 4:] = part[:, 4:].masked_fill(off[:, None, None, None], 0)
            for k in "fm":  # blank a random band of up to a fifth of the pitches, or a random stretch of up to a fifth of the time
                if k in on:
                    size = (torch.rand(len(i)) * 25).long()
                    start = (torch.rand(len(i)) * (SIDE - size)).long()
                    rows = torch.arange(SIDE)[None]
                    band = ((rows >= start[:, None]) & (rows < (start + size)[:, None]))[:, None]
                    x[:, :5 * E] = x[:, :5 * E].masked_fill(band[..., None] if k == "f" else band[:, :, None], 0)
            part, other = (rng.beta(0.2, 0.2), torch.from_numpy(rng.permutation(len(i)))) if "y" in on else (1, None)
            if "y" in on:
                x = part * x + (1 - part) * x[other]
            opt.zero_grad()
            for k in torch.arange(len(i)).chunk(4 if E > 1 else 1):  # four echoes need four times the memory, so the recordings are taken in four parts
                q = answer(x[k], None if here is None else here[k])
                loss = part * odds_loss(q, y[k], a.far)
                if "O" in on:  # the picture that the walls alone give is part of the goal, too
                    drawn = next(m for m in net.modules() if isinstance(m, echo_model.Beam)).drawn
                    loss = loss + 0.3 * part * odds_loss(F.interpolate(drawn, size=(MAP, MAP), mode="bilinear", align_corners=False), y[k], a.far)
                if works("F", on):  # every wall that the layer believes in costs a little
                    loss = loss + 0.003 * next(m for m in net.modules() if isinstance(m, echo_model.Outline)).sure.sum((1, 2)).mean()
                if "y" in on:
                    loss = loss + (1 - part) * odds_loss(q, y[other[k]], a.far)
                if "l" in on:
                    loss = loss + 2 * echo_model.share_outside(q, y[k], a.far)
                (loss * len(k) / len(i)).backward()
            opt.step()
            seen += len(i)
            steps += 1
            for power, kept in zip(AVERAGES.values(), averages):
                torch._foreach_lerp_(kept, [p.detach() for p in net.parameters()], 1 - (1 - 1 / steps) ** (power + 1))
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
    ears = [p for k, p in net.state_dict().items() if k.endswith("ears") and p.ndim]
    if ears:
        print(f"the ears sit {4 * ears[0][0]:.2f} m below and {4 * ears[0][1]:.2f} m ahead of the camera")
    if "S" in on:
        far, late = (next(p.item() for k, p in net.state_dict().items() if k.endswith("agree." + v)) for v in ("ears", "late"))
        print(f"the sharp picture fits best with ears that are {100 * far:.1f} cm apart, and with echoes that come {100 * late:.1f} cm late")
    if room_heights:
        now = next(4 * p for k, p in net.state_dict().items() if k.endswith("corners"))
        print(f"floor {room_heights[0]:.2f} m below and ceiling {room_heights[1]:.2f} m above the camera in the depth maps, {now[0]:.2f} and {now[1]:.2f} m to the ears after the training")
    out = {"name": name, "val": look(val, truth[:len(val)]), "val_mirror": look(val, truth[:len(val)], True, odds),
           "test": look(test, truth[len(val):]), "test_mirror": look(test, truth[len(val):], True, odds)}
    if a.load or any(k in q.split("_")[0] for q in a.names.split() for k in "2489"):  # does the network know the rooms of the training better?
        heard = train[np.unique(np.linspace(0, len(train) - 1, 1500).round().astype(int))]
        out["heard_mirror"] = look(heard, torch.from_numpy(D[heard, 0].astype(np.float32)), True)
        curve = [out["heard_mirror"].mean().item()] if a.load else curve
    if E > 1:  # the same network with one echo only
        out["val_alone"], out["test_alone"] = look(val, truth[:len(val)], True, alone=True), look(test, truth[len(val):], True, alone=True)
    for n_avg, kept in enumerate(averages):  # not the best moment of the training, but the average of its end: often better in places never seen before
        for p, q in zip(net.parameters(), kept):
            p.data.copy_(q)
        out[f"val_average{n_avg}"], out[f"test_average{n_avg}"] = look(val, truth[:len(val)], True), look(test, truth[len(val):], True)
    odds = torch.cat(odds).float()
    np.save(os.path.join(a.out, name + "_odds.npy"), F.avg_pool2d(odds, odds.shape[-1] // 16).half().numpy())
    torch.save(best[1], os.path.join(a.out, name + ".pt"))
    np.savez(os.path.join(a.out, name + ".npz"), curve=curve, seen=seen, best_at=best[2], **{k: v.numpy() for k, v in out.items() if k != "name"})


# ---------------------------------------------------------------- all setups
def find_tilt(maps):
    """--tilt auto: how far the camera is tilted, from the floor in the training maps"""
    found = echo_model.camera(torch.from_numpy(maps.astype(np.float32)), [float(v) for v in a.view.split(",")])
    print("the camera: " + (f"tilted by {found[0]:+.1f} degrees (+ = up), {found[1]:.2f} m above the floor" if found else "no floor stands out in the training maps, so taken as not tilted"), flush=True)
    return found[0] if found else 0.0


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
    n = [len(t) for t in parts.values()]
    D = np.load(os.path.join(a.work, "depth.npy"), mmap_mode="r")[:sum(n[:3])]
    room = np.stack([np.nanmedian(np.where(D[:n[0]:7, 0, r] > 0, D[:n[0]:7, 0, r], np.nan), 0) for r in range(MAP)])
    for q, i in (("validation", slice(n[0], n[0] + n[1])), ("test", slice(n[0] + n[1], None))):
        true = torch.from_numpy(D[i, 0].astype(np.float32))
        say(f"the average room without any sound scores d1 {d1_of(torch.from_numpy(room).float()[None], true).mean():.3f} on the {q} recordings")
    ideas = list(IDEAS)
    names = ["x" + "".join(k for k, v in zip(ideas, on) if v) + f"_s{i}" for i, on in enumerate(design(a.setups))]
    names = a.names.split() or names
    me = [sys.executable, "-W", "ignore", os.path.abspath(__file__)] + sys.argv[1:]
    if a.tilt == "auto":
        me += ["--tilt", str(find_tilt(D[:n[0]:max(1, n[0] // 1200), 0]))]
    done = {q: np.load(os.path.join(a.out, q + ".npz")) for q in names if a.keep and os.path.exists(os.path.join(a.out, q + ".npz"))}
    waiting, running = [q for q in names if q not in done], {}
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
            say((f"{q}: {len(z['heard_mirror'])} recordings from the training d1 {z['heard_mirror'].mean():.3f} (with mirror), " if a.load else f"{q:12s} {int(z['seen']):7d} recordings heard, ") + f"val d1 {z['val'].mean():.3f}, test {z['test'].mean():.3f}, with mirror {z['val_mirror'].mean():.3f} {z['test_mirror'].mean():.3f}"
                + (f" (without the earlier echoes {z['val_alone'].mean():.3f} {z['test_alone'].mean():.3f})" if "val_alone" in z else "") + " | "
                + " ".join(f"{v:.3f}" for v in z["curve"][:: max(1, len(z["curve"]) // 6)]))
    names = [q for q in names if q in done]
    if not names:
        sys.exit("no setup was finished, the reasons are above")
    if len(names) > 1:  # several setups that listen together: their odds multiplied
        order = sorted(names, key=lambda q: -done[q]["val_mirror"].mean())
        true, total, sizes = torch.from_numpy(D[n[0]:, 0].astype(np.float32)), 0, {2, 3, 4, 8, len(names)}
        print("\nSEVERAL SETUPS TOGETHER (the best ones by validation, with mirror, odds multiplied)")
        for k, q in enumerate(order, 1):
            total = total + torch.from_numpy(np.load(os.path.join(a.out, q + "_odds.npy")).astype(np.float32))
            if k in sizes:
                d1 = torch.cat([d1_of(decide(r), t) for r, t in zip(total.split(50), true.split(50))])
                print(f"  best {k:2d}: val d1 {d1[:n[1]].mean():.3f}, test {d1[n[1]:].mean():.3f}" + (f"   ({' '.join(order[:k])})" if k < 5 else ""), flush=True)
    blocks = {}  # recordings that belong together: a walk of the robot (Berkeley), or 20 recordings in a row in the same room
    for q in ("val", "test"):
        blocks[q] = walks(parts[q] if q == "test" else parts[q].drop(columns="time", errors="ignore"))

    def redraw(q, y):
        """Means of y (setups, recordings) for 2000 random draws of whole walks."""
        b = blocks[q.split("_")[0]]
        pick = np.random.default_rng(0).integers(0, b.max() + 1, (2000, b.max() + 1))
        per, size = np.stack([np.bincount(b, v) for v in y]), np.bincount(b)
        return per[:, pick].sum(2) / size[pick].sum(1)
    share = {q: next((k for k in "2489" if k in q.split("_")[0]), "1") for q in names}
    if len(set(share.values())) > 1:
        walk = walks(parts["train"])
        print("\nWHAT DO MORE WALKS BRING? (d1 with mirror)\n  walks  recordings  setups   val     test    recordings from their own training")
        for k in sorted(set(share.values()), key=lambda k: -int(k) % 9):
            these, own = [q for q in names if share[q] == k], [done[q]["heard_mirror"].mean() for q in names if share[q] == k and "heard_mirror" in done[q]]
            i = np.flatnonzero((np.arange(len(walk)) if k == "9" else walk) % min(int(k), 8) == 0)
            print(f"  {len(np.unique(walk[i])):5d}  {len(i):10d}  {len(these):6d}   " + "   ".join(f"{np.mean([done[q][v].mean() for q in these]):.3f}" for v in ("val_mirror", "test_mirror")) + (f"   {np.mean(own):.3f}" if own else ""), flush=True)
        line = [q for q in names if share[q] != "9"]
        x = np.array([-math.log2(int(share[q])) for q in line])
        for q in ("val_mirror", "test_mirror") if len(set(x)) > 1 else ():
            y = np.stack([done[v][q] for v in line])
            fit = np.linalg.pinv(np.stack([np.ones(len(x)), x], 1))
            left = y.mean(1) - np.stack([np.ones(len(x)), x], 1) @ (fit @ y.mean(1))
            wide = 1.96 * math.sqrt((left ** 2).sum() / max(1, len(x) - 2) * (fit[1] ** 2).sum() + (redraw(q, y).T @ fit[1]).var())
            print(f"  twice as many walks: {q.split('_')[0]} d1 {100 * fit[1] @ y.mean(1):+.1f} points +-{100 * wide:.1f} (95% interval)", flush=True)
    have = [q for q in names if "val_average0" in done[q]]
    if len(have) > 1:
        print("\nTHE AVERAGE OF THE NETWORK OVER THE END OF THE TRAINING instead of its best moment (all setups, with mirror; +- is a 95% interval)")
        for n_avg, share in enumerate(AVERAGES):
            line = []
            for q in ("val", "test"):
                y = np.stack([done[s][f"{q}_average{n_avg}"] - done[s][q + "_mirror"] for s in have])
                line.append(f"{q} d1 {np.mean([done[s][f'{q}_average{n_avg}'].mean() for s in have]):.3f}, difference {y.mean():+.3f} +-{1.96 * np.sqrt(y.mean(1).var(ddof=1) / len(have) + redraw(q, y).mean(0).var()):.3f}")
            print(f"  about {share} of the training: " + "   ".join(line), flush=True)
    A = np.array([[1.0] + [0.5 if works(k, q.split("_")[0][1:] + a.always) else -0.5 for k in ideas] for q in names])
    use = [0] + [k for k in range(1, A.shape[1]) if len(set(A[:, k])) > 1]
    A = A[:, use]
    spare = len(names) - np.linalg.matrix_rank(A)
    if spare < 1 or np.linalg.matrix_rank(A) < A.shape[1]:
        say("too few finished setups to work out what each idea does")
        return
    from scipy import stats
    fit = np.linalg.pinv(A)
    print(f"\nWHAT EACH IDEA DOES (d1 with it minus d1 without it, one fit through {len(names)} setups, {spare} spare; +- is a 95% interval)")
    print(f"  {'':36s}{'val':20s}{'test':20s}{'val, mirror':20s}test, mirror")
    cols = []
    for q in ("val", "test", "val_mirror", "test_mirror"):
        y = np.stack([done[s][q] for s in names])                 # (setups, recordings)
        e = fit @ y.mean(1)
        var = ((y.mean(1) - A @ e) ** 2).sum() / spare * (fit ** 2).sum(1)
        var = var + np.var(redraw(q, y).T @ fit.T, axis=0)
        cols.append((e, stats.t.ppf(0.975, spare) * np.sqrt(var)))
    for j, k in enumerate(use[1:], 1):
        print(f"  {ideas[k - 1]}  {IDEAS[ideas[k - 1]]:33s}" + "".join(f"{e[j]:+.3f} +-{w[j]:.3f}       " for e, w in cols), flush=True)
    print("  average of all setups:              " + "".join(f"{e[0]:.3f}                " for e, _ in cols))
    say("ALL DONE")


if __name__ == "__main__":
    train_one(a.one) if a.one else main()
