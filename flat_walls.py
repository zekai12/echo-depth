"""Draw a room with flat walls, floor and ceiling. Nothing is trained here.

The network gives every pixel its own odds, so its surfaces are bumpy, although most of a room is flat. This script looks for the box
that agrees best with the odds of all pixels together: four walls at right angles, turned by any angle, a floor and a ceiling. Where the
box is nearly as likely as the pixel's own best answer, the pixel takes the box. Elsewhere (furniture, an open door) it keeps its own.
How near "nearly" has to be is chosen on the validation recordings: the flattest pictures that cost at most 0.002 of d1 (--may_cost).
The camera may look a little up or down. That is measured on the true depth maps of training recordings, and is the same for all.
Boxes are an old idea for photos: Coughlan and Yuille, "Manhattan World", ICCV 1999; Hedau et al., "Recovering the spatial layout of
cluttered rooms", ICCV 2009.

Printed: d1 and RMSE before and after, and how well the surfaces face the right way (angle between the predicted and the true surface,
from maps shrunk to 32 x 32, because the true maps are noisy). Saved: test_preds.npy like a finished run, and boxes.csv.

python flat_walls.py --authors_code Batvision-Dataset/UNetSoundOnly --data rooms --runs runs/a_s0 runs/a_s1 --max_depth 12 --view 85,54 --out flat
python gallery_bv2.py ... --runs runs/a_s0 runs/a_s1 --new_runs flat --new_name "flat walls"

Data, loader: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import gzip
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="+", required=True, help="finished --bins runs, their odds are multiplied")
p.add_argument("--out", required=True)
p.add_argument("--odds", default="odds_mirror", choices=("odds_mirror", "odds"), help="with or without the average with the mirrored room")
p.add_argument("--max_depth", type=float, default=30.0, help="the --max_depth of the runs")
p.add_argument("--view", default="87,58", help="field of view of the depth camera in degrees: across, up and down")
p.add_argument("--may_cost", type=float, default=0.002, help="how much validation d1 the flat walls may cost")
p.add_argument("--batch_size", type=int, default=16 if torch.cuda.is_available() else 2)
a = p.parse_args()
torchaudio.load = lambda f: (torch.zeros(2, 7782), 44100)  # the authors' dataset also reads the sound, which is not needed here
sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from odds import centres, decide, unpack  # noqa: E402

FAR, t0 = a.max_depth, time.time()
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="waveform", preprocess="resize", depth_norm=True, images_size=256, max_depth=FAR))
TAN = [math.tan(math.radians(float(v) / 2)) for v in a.view.split(",")]
WALLS = [("wall", 0), ("wall", 90), ("wall", -90), ("wall", 180), ("floor", 0), ("ceiling", 0)]
SMALL = 32  # the box is fitted to 32 x 32 points per picture


def rays(n, tilt):
    """For n x n pixels: how far right, down and ahead a point is per metre of depth, seen from a camera that looks `tilt` radians down."""
    g = (torch.arange(n, device=dev) + 0.5) / n * 2 - 1
    x, y = (g[None] * TAN[0]).expand(n, n).flatten(), (g[:, None] * TAN[1]).expand(n, n).flatten()
    return x, y * math.cos(tilt) + math.sin(tilt), math.cos(tilt) - y * math.sin(tilt)


def plane(kind, turn, far, ray):
    """Where a flat wall is in every pixel, in bins (even steps of log distance, like the odds). turn in radians, far = log of its distance
    in metres, both of the same shape, the pixels are added at the end. Pixels that never meet the wall get a bin far behind the last one."""
    x, y, z = ray
    s = torch.cos(turn)[..., None] * z + torch.sin(turn)[..., None] * x if kind == "wall" else (y if kind == "floor" else -y).expand(*turn.shape, -1)
    return torch.where(s > 0.02, (far[..., None] - s.clamp(min=0.02).log() - C0) / STEP, torch.full((), 1e3, device=dev))


class Mass:
    """The odds that the true distance is within a factor of 1.25 of any distance, for every pixel. odds: (batch, bins, height, width)."""
    def __init__(self, odds, wide=1.25):
        bins = torch.arange(BINS, device=dev)
        near = (math.log(wide) / STEP + 0.5 - (bins[:, None] - bins).abs()).clamp(0, 1)
        m = odds.flatten(2).transpose(1, 2) @ near                                                            # (batch, pixels, bins)
        self.best, self.m = m.amax(-1), m.reshape(-1)
        self.first = torch.arange(m.shape[0] * m.shape[1], device=dev).view(len(m), -1) * BINS

    def __call__(self, u, quick=False):
        """u: (batch, ..., pixels) in bins. quick: the nearest bin instead of a value between two bins."""
        first = self.first.view(len(self.first), *[1] * (u.ndim - 2), -1)
        if quick:
            return self.m[first + u.clamp(0, BINS - 1).round().long()]
        u = u.clamp(0, BINS - 1.001)
        low = u.floor()
        i = first + low.long()
        return self.m[i] * (1 - (u - low)) + self.m[i + 1] * (u - low)


def fit(mass, ray, fine=True):
    """The box with the most odds: its turn (batch) and the log distances of the six planes (batch, 6)."""
    yaw, n = torch.deg2rad(torch.arange(-45, 45, 7.5, device=dev)), 24
    tries = {k: torch.linspace(math.log(lo), math.log(hi), n, device=dev) for k, lo, hi in (("wall", 0.3, FAR), ("floor", 0.2, 4), ("ceiling", 0.2, FAR))}
    Y, B = len(yaw), len(mass.first)
    us = [plane(k, (yaw + math.radians(e))[:, None].expand(-1, n), tries[k][None].expand(Y, -1), ray) for k, e in WALLS]   # (turns, tries, pixels)
    now = [u[:, -1][None].expand(B, -1, -1) for u in us]                                                     # start: all planes far away
    at = [torch.full((B, Y), n - 1, device=dev) for _ in us]
    for _ in range(4):  # one plane after the other moves to its best place
        for j in range(6):
            rest = torch.stack([v for i, v in enumerate(now) if i != j]).amin(0)
            at[j] = mass(torch.minimum(rest[:, :, None], us[j][None]), quick=True).mean(-1).argmax(-1)         # (batch, turns)
            now[j] = us[j][torch.arange(Y, device=dev)[None], at[j]]
    b = mass(torch.stack(now).amin(0)).mean(-1).argmax(-1)                                                    # best turn
    row = torch.arange(B, device=dev)
    turn, far = yaw[b], torch.stack([tries[k][t[row, b]] for (k, _), t in zip(WALLS, at)], 1)
    q = torch.linspace(-1, 1, 9, device=dev)
    for wide in (1.0, 1.0, 0.4, 0.4, 0.15, 0.15) if fine else ():  # finer and finer around it
        ts = turn[:, None] + math.radians(4) * wide * q                                                       # (batch, 9)
        u = torch.stack([plane(k, ts + math.radians(e), far[:, j:j + 1].expand(-1, 9), ray) for j, (k, e) in enumerate(WALLS)]).amin(0)
        turn = ts[row, mass(u).mean(-1).argmax(-1)]
        us = planes(turn, far, ray)
        for j, (k, e) in enumerate(WALLS):
            fs = far[:, j:j + 1] + 0.2 * wide * q
            new = plane(k, (turn + math.radians(e))[:, None].expand(-1, 9), fs, ray)
            rest = torch.stack([v for i, v in enumerate(us) if i != j]).amin(0)
            b = mass(torch.minimum(rest[:, None], new)).mean(-1).argmax(-1)
            far[:, j], us[j] = fs[row, b], new[row, b]
    return turn, far


def planes(turn, far, ray):
    return torch.stack([plane(k, turn + math.radians(e), far[:, j], ray) for j, (k, e) in enumerate(WALLS)])  # (6, batch, pixels)


class Depth(torch.utils.data.Dataset):
    """Only the depth maps of the authors' dataset, in metres."""
    def __init__(self, part, n=0):
        self.ds = BatvisionV2Dataset(cfg, part + ".csv")
        if n:
            self.ds.instances = self.ds.instances.iloc[np.unique(np.linspace(0, len(self.ds) - 1, min(n, len(self.ds))).round().astype(int))]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][1][0] * FAR


def truth(part, n=0):
    return torch.cat(list(torch.utils.data.DataLoader(Depth(part, n), batch_size=32, num_workers=4)))


def exact(depth):
    """A true depth map as odds: all of it on the true distance, nothing where the camera has no reading."""
    k = ((depth.clamp(min=0.2).log() - C0) / STEP).round().clamp(0, BINS - 1).long()
    return torch.zeros(len(depth), BINS, *depth.shape[1:], device=dev).scatter_(1, k[:, None], (depth > 0).float()[:, None])


def shrink(depth, n):
    """Average of the known pixels in n x n blocks, 0 where less than half is known."""
    s = depth.shape[-1] // n
    known = F.avg_pool2d((depth > 0).float()[:, None], s)[:, 0]
    return torch.where(known > 0.5, F.avg_pool2d(depth[:, None], s)[:, 0] / known.clamp(min=1e-6), torch.zeros((), device=depth.device))


def angle(pred, true):
    """Degrees between the predicted and the true surface, and where it is known (32 x 32 blocks)."""
    g = (torch.arange(SMALL, device=dev) + 0.5) / SMALL * 2 - 1

    def normal(z):
        q = torch.stack([g[None] * TAN[0] * z, g[:, None] * TAN[1] * z, z], -1)
        v = torch.linalg.cross(q[:, 1:, :-1] - q[:, :-1, :-1], q[:, :-1, 1:] - q[:, :-1, :-1])
        return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    t = shrink(true, SMALL)
    ok = (t[:, :-1, :-1] > 0) & (t[:, 1:, :-1] > 0) & (t[:, :-1, 1:] > 0)
    return torch.rad2deg(torch.arccos((normal(F.avg_pool2d(pred[:, None], pred.shape[-1] // SMALL)[:, 0]) * normal(t)).sum(-1).clamp(-1, 1))), ok


def odds_of(run, part):
    for f in (f"{part}_{a.odds}.npy", f"{part}_{a.odds}.npy.gz"):
        f = os.path.join(run, f)
        if os.path.exists(f):
            return np.load(gzip.open(f)) if f.endswith("gz") else np.load(f, mmap_mode="r")
    raise FileNotFoundError(f"{run} has no {part}_{a.odds}.npy")


def score(pred, true):
    """d1 and RMSE of every image, pixels without a reading left out."""
    ok = true > 0
    n = ok.sum((1, 2)).clamp(min=1)
    r = torch.maximum(pred / true.clamp(min=1e-6), true / pred.clamp(min=1e-6))
    return ((r < 1.25) & ok).sum((1, 2)) / n, ((((pred - true) ** 2) * ok).sum((1, 2)) / n).sqrt()


BINS = odds_of(a.runs[0], "val").shape[1]
c, STEP = centres(BINS, FAR)
C0 = c[0].item()
# how much does the camera look up or down? The tilt with which boxes fit the true training maps best
few, found = shrink(truth("train", 96).to(dev), SMALL), {}


def explained(tilt):
    """Share of the true training maps that a box explains within 10%, if the camera looks this many degrees down."""
    if tilt not in found:
        ray, s = rays(SMALL, math.radians(tilt)), []
        for d in few.split(a.batch_size):
            m = Mass(exact(d), 1.1)
            s.append(m(planes(*fit(m, ray, fine=False), ray).amin(0)).sum(1) / (d > 0).sum((1, 2)).clamp(min=1))
        found[tilt] = torch.cat(s).mean().item()
    return found[tilt]


tilt = max((-12, -8, -4, 0, 4, 8, 12), key=explained)
tilt = max((tilt, tilt - 2, tilt + 2), key=explained)
print("camera looks down by: " + ", ".join(f"{t:+d} degrees {v:.0%}" for t, v in sorted(found.items())) + " of the true training maps explained by a box within 10%")
print(f"tilt used: {tilt:+d} degrees ({time.time() - t0:.0f} s)", flush=True)
RAY, FULL = rays(SMALL, math.radians(tilt)), rays(256, math.radians(tilt))


def work(part, limits):
    """For every batch: the network's own maps, and for every limit the map with flat walls. limit 0 = the box alone."""
    odds = [odds_of(r, part) for r in a.runs]
    for i in range(0, len(odds[0]), a.batch_size):
        m = (sum(torch.log(unpack(q[i:i + a.batch_size], dev).clamp(min=1e-4)) for q in odds) / len(odds)).softmax(1)
        turn, far = fit(Mass(F.avg_pool2d(m, 256 // SMALL)), RAY)
        box = planes(turn, far, FULL).amin(0).view(-1, 256, 256)
        own, full = decide(m, FAR)[:, 0], Mass(m)
        smooth = lambda v: F.avg_pool2d(v.view(-1, 1, 256, 256), 17, 1, 8, count_include_pad=False)[:, 0]     # neighbours decide together
        share = smooth(full(box.flatten(1))) / smooth(full.best).clamp(min=1e-6)
        box = (C0 + STEP * box.clamp(0, BINS - 0.5)).exp()                                                     # metres
        yield i, own, {f: torch.where(share >= f, box, own) for f in limits}, turn, far


LIMITS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
true, before, after = truth("val"), [], {f: [] for f in LIMITS}
for i, own, flat, _, _ in work("val", LIMITS):
    t = true[i:i + len(own)].to(dev)
    before.append(score(own, t)[0])
    for f in LIMITS:
        after[f].append(score(flat[f], t)[0])
before, after = torch.cat(before).mean().item(), {f: torch.cat(v).mean().item() for f, v in after.items()}
good = [f for f in LIMITS if after[f] >= before - a.may_cost]
LIMIT = good[0] if good else 2.0
print(f"\nvalidation d1: as it is {before:.3f} | " + ", ".join(f"{'box alone' if f == 0 else f'box if at least {f:.0%} as likely'} {v:.3f}" for f, v in after.items()))
print("used: " + (f"{'the box alone' if LIMIT == 0 else f'the box where it is at least {LIMIT:.0%} as likely as the best answer of the pixel'}" if good else "no box, every version costs too much")
      + f" ({time.time() - t0:.0f} s)", flush=True)

true, own_s, flat_s, own_a, flat_a, maps, rows = truth("test"), [], [], [], [], [], []
for i, own, flat, turn, far in work("test", (LIMIT,)):
    t, flat = true[i:i + len(own)].to(dev), flat[LIMIT]
    own_s.append(torch.stack(score(own, t), 1)); flat_s.append(torch.stack(score(flat, t), 1))
    for keep, m in ((own_a, own), (flat_a, flat)):
        d, ok = angle(m, t)
        keep.append(d[ok])
    maps.append((flat / FAR).half().cpu())
    seen = (planes(turn, far, RAY).argmin(0)[None] == torch.arange(6, device=dev)[:, None, None]).float().mean(-1).T  # share of the picture per plane
    rows.append(torch.cat([torch.rad2deg(turn)[:, None], torch.where(seen > 0.02, far.exp(), torch.nan)], 1).cpu())
own_s, flat_s, own_a, flat_a = (torch.cat(v).cpu() for v in (own_s, flat_s, own_a, flat_a))
print(f"\nTEST, {len(true)} recordings              d1      RMSE     surfaces: median error   within 22.5 degrees")
for n, s, d in (("as it is", own_s, own_a), ("with flat walls", flat_s, flat_a)):
    print(f"  {n:32s} {s[:, 0].mean():.3f}   {s[:, 1].mean():.3f} m        {d.median():.0f} degrees               {(d < 22.5).float().mean():.0%}")
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, "test_preds.npy"), torch.cat(maps)[:, None].numpy())
pd.DataFrame(torch.cat(rows).numpy(), columns=["turn_degrees", "wall_ahead_m", "wall_right_m", "wall_left_m", "wall_behind_m", "floor_m", "ceiling_m"]).round(2).to_csv(os.path.join(a.out, "boxes.csv"), index=False)
print(f"saved in {a.out}, done after {time.time() - t0:.0f} s")
