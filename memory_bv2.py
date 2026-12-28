"""A second kind of model next to the networks: it only remembers. Does it make them better? CPU only, a few minutes.

A new recording is compared with all training recordings (and their mirrored versions). The more alike two recordings sound, the more
the depth map of the old one counts (kernel ridge regression). For every spot of the picture this gives odds for 64 distances, the
same kind of answer as the networks with --bins 64. Two models that are good for different reasons and make different mistakes are
often better together. All choices are made on the validation set:
  1. which form of the sound to compare, how fast the influence of a recording fades, and how much it is smoothed
  2. how much the memory counts next to the networks (0 = not at all)
The memory is saved like a finished run (test_odds.npy, val_odds.npy, ...), so compare_bv2.py can put it into any group.

python memory_bv2.py --authors_code Batvision-Dataset/UNetSoundOnly --data BatvisionV2 --runs aug_s0 aug_s1 aug_s2 --out memory

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="*", default=[], help="finished --bins runs to combine with, all trained on the same data")
p.add_argument("--out", required=True)
p.add_argument("--unlined", action="store_true", help="leave the recordings as they are instead of lining up the direct sound")
a = p.parse_args()
torchaudio.load = lambda f: (torch.from_numpy(np.ascontiguousarray(sf.read(f, dtype="float32", always_2d=True)[0].T)), 44100)
sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
import sound  # noqa: E402
from odds import NEAR, decide, decide_cpu  # noqa: E402

FAR, BINS, GRID, START = 30.0, 64, 32, sound.START
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="waveform", preprocess="resize", depth_norm=True, images_size=256, max_depth=FAR))


class Depth(torch.utils.data.Dataset):
    """Only the depth maps of the authors' dataset."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][1]


rows, depth = [], []
for part in ("train", "val", "test"):
    ds = BatvisionV2Dataset(cfg, part + ".csv")
    rows.append(ds.instances.reset_index(drop=True).assign(part=part))
    depth.append(torch.cat(list(torch.utils.data.DataLoader(Depth(ds), batch_size=32, num_workers=4)))[:, 0] * FAR)
rows, depth = pd.concat(rows, ignore_index=True), torch.cat(depth)
tr, va, te = (np.flatnonzero(rows["part"].values == q) for q in ("train", "val", "test"))
wave = sound.load(a.data, rows)
if a.unlined:
    line, first = wave, 330
else:
    quiet = sound.no_rumble(wave)
    begin = sound.starts(quiet, sound.direct_sound(quiet[tr])).float().mean(1).round().long()
    line, first = sound.line_up(wave, begin), START
    del quiet
print(f"{len(rows)} recordings loaded, {time.time() - t0:.0f} s", flush=True)


# ---- how alike two recordings are ----
def pool(x, size=(64, 64)):
    return F.adaptive_avg_pool2d(x, size)


def picture(metres, win=64, log=True):
    parts = (sound.spectrogram(b, metres, 0 if metres >= FAR else first, win) for b in line.split(128))
    return torch.cat([pool(torch.log(q + 1e-4) if log else q) for q in parts]), lambda x: x.flip(1)   # mirrored room: the ears change places


def side(metres=8.0, win=192):
    return torch.cat([pool(sound.delays(b, metres, first, win), (81, 64)) for b in line.split(128)]), lambda x: x.flip(2)  # every delay changes its sign


def distances(x, flip):
    """Squared distances to the training recordings and their mirrored versions: of val and test, and of these among themselves."""
    x = (x - x[tr].mean(0)) / (x[tr].std(0) + 1e-3 * x[tr].std())
    z = torch.cat([x[tr], flip(x)[tr]]).flatten(1)
    x = x[np.r_[va, te]].flatten(1)
    xx, zz = (x ** 2).sum(1), (z ** 2).sum(1)
    inner = zz[:, None] + zz[None] - 2 * z @ z.T
    return ((xx[:, None] + zz[None] - 2 * x @ z.T) / inner.median()).clamp(min=0), (inner / inner.median()).clamp(min=0)


views = {"loud 30 m": lambda: picture(30.0, log=False), "log 30 m": lambda: picture(30.0), "loud 8 m": lambda: picture(8.0, log=False),
         "log 8 m": lambda: picture(8.0), "pitch 8 m": lambda: picture(8.0, 192), "delay 8 m": side}
forms = [[v] for v in views] + [["loud 30 m", "loud 8 m"], ["log 30 m", "log 8 m"], ["loud 8 m", "log 8 m"], ["loud 8 m", "delay 8 m"], ["log 8 m", "delay 8 m"],
                                ["loud 30 m", "loud 8 m", "delay 8 m"], ["loud 8 m", "log 8 m", "pitch 8 m", "delay 8 m"], list(views)]

# ---- what is remembered: for every tile the share of its pixels in every distance bin ----
STEP = (math.log(FAR) - math.log(NEAR)) / BINS
SIDE = 256 // GRID


def shares(d):
    k = ((torch.log(d.clamp(min=NEAR)) - math.log(NEAR)) / STEP).long().clamp(0, BINS - 1)
    tile = (torch.arange(256) // SIDE)
    where = k * GRID * GRID + tile[:, None] * GRID + tile[None]
    n = torch.zeros(len(d), BINS * GRID * GRID).scatter_add_(1, where.flatten(1), (d > 0).float().flatten(1)).unflatten(1, (BINS, GRID, GRID))
    n = F.pad(n, (0, 0, 0, 0, 1, 1), mode="replicate")                       # a narrow bell, like the soft labels of the networks
    n = 0.25 * n[:, :-2] + 0.5 * n[:, 1:-1] + 0.25 * n[:, 2:]
    return n


def mirrored(x):
    return x.flip(-1)


Y = torch.cat([shares(d) for d in depth[tr].split(64)])
seen = Y.sum(1, keepdim=True)
usual = Y.sum(0); usual = usual + mirrored(usual); usual = usual / usual.sum(0, keepdim=True).clamp(min=1e-9)
Y = torch.where(seen > 0.2 * SIDE ** 2, Y / seen.clamp(min=1e-9) - usual, torch.zeros(()))
Y = torch.cat([Y, mirrored(Y)]).flatten(1)


fewer = lambda x: x.unflatten(1, (BINS, GRID, GRID))[:, :, 1::3, 1::3].flatten(1)  # a ninth of the tiles is enough to choose between settings
Y_few, usual_few = fewer(Y), usual[:, 1::3, 1::3]


def recall(W, Y=Y, usual=usual):
    """W: how much every training recording counts for a new one. Returns odds."""
    q = (W @ Y).unflatten(1, usual.shape) + usual
    q = q.clamp(min=1e-4)
    return q / q.sum(1, keepdim=True)


def metres(q, how="likeliest"):
    return (decide_cpu(q, FAR) if how == "likeliest" else decide(q, FAR, how))[:, 0]


def depth_maps(q, how="likeliest"):
    """Odds of the tiles to depth maps of the full size."""
    big = (F.interpolate(b, size=(256, 256), mode="bilinear", align_corners=False) for b in q.split(1))
    return torch.cat([metres(b / b.sum(1, keepdim=True), how) for b in big])


def d1(pred, idx, start=0, step=1):
    g = depth[idx][:, start::step, start::step]; ok = g > 0
    return ((torch.maximum(pred / g.clamp(min=1e-6), g / pred) < 1.25) & ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)


def rmse(pred, idx):
    g = depth[idx]; ok = g > 0
    return ((((pred - g) ** 2) * ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)).sqrt()


print(f"\n1. THE MEMORY ALONE: {len(tr)} training recordings and their mirrored versions ({time.time() - t0:.0f} s so far)")
base = depth_maps((usual / usual.sum(0, keepdim=True))[None])
print(f"  {'compared by':44s} val d1 | fades, smoothed\n  {'nothing (always the usual room)':44s} {d1(base.expand(len(va), -1, -1), va).mean():.3f}")
D = {v: distances(*make()) for v, make in views.items()}


def mean_of(form):
    return [sum(D[v][i] for v in form) / len(form) for i in (0, 1)]


def weights(new, inner, g, lam):
    """How much every training recording counts for the new ones, from the distances."""
    alike = [F.threshold(torch.exp(-g * d), 1e-9, 0.0) for d in (new, inner)]  # extremely small numbers would only make it slow
    return torch.cholesky_solve(alike[0].T, torch.linalg.cholesky(alike[1] + lam * torch.eye(len(inner)))).T


best = (0,)
for form in forms:
    (new, inner), top = mean_of(form), (0,)
    for g in (0.12, 0.25, 0.5, 1.0, 2.0):
        for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            maps = metres(recall(weights(new[:len(va)], inner, g, lam), Y_few, usual_few))
            top = max(top, (d1(maps, va, SIDE + SIDE // 2, 3 * SIDE).mean().item(), g, lam))
    name = "all six" if len(form) == len(views) else " + ".join(form)
    print(f"  {name:44s} {top[0]:.3f}  | {top[1]:g}, {top[2]:g}", flush=True)
    best = max(best, (*top, name, form))
memory = recall(weights(*mean_of(best[4]), *best[1:3]))
memory = {"val": memory[:len(va)], "test": memory[len(va):]}
alone = {q: depth_maps(memory[q]) for q in memory}
score = pd.DataFrame({"rmse": [rmse(m, te).mean().item() for m in (alone["test"], depth_maps(memory["test"], "average"))], "d1": [d1(alone["test"], te).mean().item(), np.nan]},
                     index=["memory", "  same odds, average"])
print(f"  chosen: {best[3]}. Full size: val d1 {d1(alone['val'], va).mean():.3f}, test d1 {score.d1.iloc[0]:.3f}, RMSE {score.rmse.iloc[0]:.3f}, with the average of the odds {score.rmse.iloc[1]:.3f}")
score.to_csv(os.path.join(a.out, "test_results.csv"))

for q in memory:  # saved like a finished run
    small = F.interpolate(memory[q], size=(64, 64), mode="bilinear", align_corners=False)
    packed = (small.sqrt() * 255).round().to(torch.uint8).numpy()
    for f in (f"{q}_odds.npy", f"{q}_odds_mirror.npy"):  # it knows the mirrored recordings already, so both are the same
        np.save(os.path.join(a.out, f), packed)
    np.save(os.path.join(a.out, f"{q}_preds.npy"), (alone[q][:, None] / FAR).numpy().astype(np.float32))
json.dump([dict(epoch=1, seconds=time.time() - t0, train_loss=0.0, val_d1=d1(alone["val"], va).mean().item())], open(os.path.join(a.out, "history.json"), "w"))

if a.runs:
    print("\n2. TOGETHER WITH THE NETWORKS: how much should the memory count?")

    def saved(run, f):
        """The saved odds of a run, also when they were packed with gzip."""
        f = os.path.join(run, f)
        return f if os.path.exists(f) else f + ".gz" if os.path.exists(f + ".gz") else None

    kind = "_mirror" if all(saved(r, f"{q}_odds_mirror.npy") for r in a.runs for q in memory) else ""
    nets = {q: [torch.from_numpy(np.load(gzip.open(f) if f.endswith(".gz") else f)) for f in (saved(r, f"{q}_odds{kind}.npy") for r in a.runs)] for q in memory}
    print(f"  {len(a.runs)} networks, odds {'averaged with those of the mirrored recording' if kind else 'without mirror averaging'}")

    def big(q, size):
        """Saved odds or the memory as probabilities on size x size pixels, like unpack in odds.py."""
        q = (q.float() / 255) ** 2 if q.dtype == torch.uint8 else q
        q = F.interpolate(q, size=(size, size), mode="bilinear", align_corners=False)
        return torch.log((q / q.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-4))

    def both(q, w, size=256, ways=("likeliest",)):
        """Multiply the odds of the networks, and those of the memory to the power of w. Depth maps for every way to read the odds."""
        out = {how: [] for how in ways}
        for i in range(len(memory[q])):
            m = sum(big(x[i:i + 1], size) for x in nets[q]) / len(nets[q])
            m = (m + w * big(memory[q][i:i + 1], size) if w else m).softmax(1)
            for how in ways:
                out[how].append(metres(m, how))
        return [torch.cat(x) for x in out.values()]
    table = {w: d1(both("val", w, 64)[0], va, 2, 4).mean().item() for w in (0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)}
    print("  weight of the memory  " + "".join(f"{w:7g}" for w in table) + "\n  val d1                " + "".join(f"{v:7.3f}" for v in table.values()), flush=True)
    w = max(table, key=table.get)
    (net, r0), (mix, r1) = (both("test", v, ways=("likeliest", "average")) for v in (0, w))
    net, mix, r = d1(net, te).numpy(), d1(mix, te).numpy(), [rmse(x, te).mean().item() for x in (r0, r1)]
    room, when = rows["depth path"].str.split("/").str[0].values[te], pd.to_numeric(rows["time"], errors="coerce").values[te]
    order = np.lexsort((when, room))
    new = np.r_[True, (room[order][1:] != room[order][:-1]) | ~(np.diff(when[order]) <= 2)]
    block = np.empty(len(te), int); block[order] = np.cumsum(new) - 1
    pick = np.random.default_rng(0).integers(0, block.max() + 1, (4000, block.max() + 1))
    gain = np.bincount(block, mix - net)[pick].sum(1) / np.bincount(block)[pick].sum(1)
    print(f"  chosen on val: {w:g}\n  test d1    networks {net.mean():.3f}, with memory {mix.mean():.3f}, difference {(mix - net).mean():+.3f} "
          f"[{np.percentile(gain, 2.5):+.3f}, {np.percentile(gain, 97.5):+.3f}] (95% interval, whole stretches of recordings redrawn)\n"
          f"  test RMSE  networks {r[0]:.3f}, with memory {r[1]:.3f} (average of the odds)")
    print("  per room   " + ", ".join(f"{q} {net[room == q].mean():.3f} > {mix[room == q].mean():.3f}" for q in np.unique(room)))
    better = d1(alone["test"], te).numpy() > net
    print(f"  the memory alone beats the networks in {better.mean():.0%} of the test images")
print(f"\ndone after {time.time() - t0:.0f} s")
