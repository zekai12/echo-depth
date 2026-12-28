"""Where does the error come from, and how much is there left to gain? No training, CPU only.

A  Copying: how far do you get by copying the depth map of a training recording? By clock time and by best fit are cheats,
   they show how alike test and training recordings are and the upper limit of looking up. By sound is a fair competitor.
B  What the network gets wrong: correct only the coarse part of its maps (1 x 1 = the overall distance, 2 x 2 = quarters ...)
   and score again. The step where the score jumps is where the errors are.
C  How much detail the score needs: the true map itself, reduced to n x n flat tiles.
D  Where the points are lost: by true distance and by part of the picture.

Run: python diagnose_bv2.py AUTHORS_CODE DATA RUN [RUN ...]   (runs saved with train_bv2.py --save_preds, averaged)
Berkeley (berkeley_rooms.py), thousands of recordings: add --max_depth 12 --layout --every 5, that leaves out A and takes every 5th recording.
Data, loader: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("authors_code")
p.add_argument("data")
p.add_argument("runs", nargs="+")
p.add_argument("--max_depth", type=float, default=30.0, help="the --max_depth of the runs")
p.add_argument("--layout", action="store_true", help="without part A, the sounds are not read")
p.add_argument("--every", type=int, default=1, help="only every n-th test recording")
a = p.parse_args()
AC, DATA, RUNS, FAR = a.authors_code, a.data, a.runs, a.max_depth


def _sf_load(path):
    if a.layout:
        return torch.zeros(2, 7782), 44100
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load
sys.path.insert(0, AC)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
cfg = NS(dataset=NS(dataset_dir=DATA, audio_format="spectrogram", preprocess="resize", depth_norm=True, images_size=256, max_depth=FAR))


def load(csv, every=1):
    ds = BatvisionV2Dataset(cfg, csv)
    ds.instances = ds.instances.iloc[::every]
    x, y = [], []
    for audio, depth in torch.utils.data.DataLoader(ds, batch_size=32, num_workers=min(4, os.cpu_count())):
        x.append(torch.nn.functional.adaptive_avg_pool2d(torch.log(audio + 1e-4), 64).flatten(1).numpy())
        y.append(depth[:, 0].numpy() * FAR)
    r = ds.instances.reset_index(drop=True)
    return NS(x=np.concatenate(x), y=np.concatenate(y).astype(np.float32), n=len(r),
              room=r["depth path"].str.split("/").str[0].values, time=pd.to_numeric(r["time"], errors="coerce").values)


def score(true, pred):
    """d1 per image, pixels without a true depth skipped (as in the released scoring), and the mean RMSE."""
    m = true > 0
    ok = np.abs(np.log(np.maximum(true, 1e-6)) - np.log(np.maximum(pred, 1e-6))) < np.log(1.25)
    rmse = np.sqrt((np.where(m, true - pred, 0) ** 2).sum((1, 2)) / m.sum((1, 2)))
    return (ok & m).sum((1, 2)) / m.sum((1, 2)), rmse.mean()


def fill(maps):
    """Pixels without a reading get the median of their map, so that a copied hole is not simply wrong."""
    med = np.array([np.median(d[d > 0]) for d in maps], np.float32)
    return np.where(maps > 0, maps, med[:, None, None])


def tiles(v, n):
    """Median of every one of n x n tiles (empty tiles 0), blown up to full size again. v has NaN where nothing is known."""
    s = 256 // n
    t = v.reshape(len(v), n, s, n, s).transpose(0, 1, 3, 2, 4).reshape(len(v), n, n, s * s)
    m = np.nan_to_num(np.nanmedian(t, axis=3))
    return m.repeat(s, 1).repeat(s, 2)


np.seterr(all="ignore")
import warnings; warnings.filterwarnings("ignore")
train, test = load("train.csv", 20 if a.layout else 1), load("test.csv", a.every)  # --layout: the training maps are only needed for the dummy
net = np.mean([np.load(os.path.join(r, "test_preds.npy"), mmap_mode="r")[::a.every].astype(np.float32) for r in RUNS], axis=0)[:, 0] * FAR
true, full = test.y, fill(train.y)
seen = np.where(train.y > 0, train.y, np.nan)
dummy = np.nan_to_num(np.nanmedian(seen, axis=0), nan=np.nanmedian(seen))  # pixels that never had a reading get the overall median
base = {"network": score(true, net)[0], "dummy": score(true, np.broadcast_to(dummy, true.shape))[0]}
line = lambda name, pred: print(f"  {name:66s} d1 {score(true, pred)[0].mean():.3f}   RMSE {score(true, pred)[1]:.3f}", flush=True)

print(f"\nA. COPYING ({test.n} test, {train.n} training recordings)" if not a.layout else f"\n{test.n} test recordings")
line("dummy (median training map)", np.broadcast_to(dummy, true.shape))
line(f"network, {len(RUNS)} runs averaged", net)
if not a.layout:
    gap = np.full(test.n, np.inf); near = np.zeros(test.n, int)
    for i in range(test.n):
        j = np.flatnonzero(train.room == test.room[i])
        k = np.abs(train.time[j] - test.time[i]).argmin(); near[i], gap[i] = j[k], abs(train.time[j[k]] - test.time[i])
    line("copy the training map nearest in TIME (cheat)", full[near])
    L = np.log(full[:, ::4, ::4]).reshape(train.n, -1); T = np.log(np.maximum(true[:, ::4, ::4], 1e-6)).reshape(test.n, -1)
    fit = np.stack([((np.abs(L - t) < np.log(1.25)) & (t > -9)).sum(1) for t in T])
    line("copy the training map that FITS best (cheat, limit of looking up)", full[fit.argmax(1)])
    mu, sd = train.x.mean(0), train.x.std(0) + 1e-6
    unit = lambda x: (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))((x - mu) / sd)
    order = np.argsort(-unit(test.x) @ unit(train.x).T, axis=1)
    for k in (1, 5, 20):
        pred = np.stack([np.median(full[j], axis=0) for j in order[:, :k]])
        line(f"copy the {k} training map(s) that SOUND most alike" + (", median" if k > 1 else ""), pred)
    same = train.room[order[:, 0]] == test.room
    print(f"  the recording that sounds most alike is from the same room in {same.mean():.0%} of the cases")
    copy_d1 = score(true, full[near])[0]
    print("  by time to the nearest training recording:   n    copy in time   network   dummy")
    for lo, hi in ((-1, 0.6), (0.6, 2), (2, 10), (10, np.inf)):
        m = (gap > lo) & (gap <= hi)
        if m.any():
            print(f"    {f'{max(lo, 0):g} to {hi:g} s':39s} {m.sum():5d}    {copy_d1[m].mean():.3f}          {base['network'][m].mean():.3f}     {base['dummy'][m].mean():.3f}")
    o = np.lexsort((test.time, test.room)); one, two = o[:-1], o[1:]
    for lo, hi in ((0, 0.6), (0.6, 1.1), (1.1, 3)):
        m = (test.room[one] == test.room[two]) & (test.time[two] - test.time[one] > lo) & (test.time[two] - test.time[one] <= hi)
        if m.any():
            print(f"  previous TEST recording {lo:g} to {hi:g} s earlier: {m.sum()} cases, copying its true map gives d1 {score(true[two[m]], fill(true)[one[m]])[0].mean():.3f}")

print("\nB. WHAT THE NETWORK GETS WRONG (coarse part corrected with the truth)")
line("as it is", net)
miss = np.where(true > 0, np.log(np.maximum(true, 1e-6)) - np.log(np.maximum(net, 1e-3)), np.nan)
for n in (1, 2, 4, 8, 16, 32):
    line({1: "right overall distance (1 x 1)"}.get(n, f"right {n} x {n} layout"), net * np.exp(tiles(miss, n)))
off = np.nanmedian(miss.reshape(test.n, -1), axis=1)
print(f"  overall distance: right within a factor 1.25 in {(np.abs(off) < np.log(1.25)).mean():.0%} of the recordings, "
      f"too near by more in {(off >= np.log(1.25)).mean():.0%}, too far by more in {(off <= -np.log(1.25)).mean():.0%}")

print("\nC. HOW MUCH DETAIL THE SCORE NEEDS (the true map in n x n flat tiles)")
known = np.where(true > 0, true, np.nan)
for n in (1, 2, 4, 8, 16, 32, 64):
    line(f"{n} x {n} tiles", tiles(known, n))

print("\nD. WHERE THE POINTS ARE LOST")
off = np.log(np.maximum(net, 1e-3)) - np.log(np.maximum(true, 1e-6))
guess = np.log(np.maximum(dummy, 1e-3)) - np.log(np.maximum(true, 1e-6))
wide = np.log(1.25)
print("  true distance    share of the pixels   right   too near   too far   | dummy right")
for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 11.9), (11.9, 30.1)):
    m = (true > max(lo, 1e-6)) & (true <= hi)
    if m.any():
        o = off[m]
        print(f"  {f'{lo:g} to {min(hi, FAR):g} m':20s} {m.sum() / (true > 0).sum():6.1%}            {(np.abs(o) < wide).mean():.0%}     {(o <= -wide).mean():4.0%}      {(o >= wide).mean():4.0%}     | {(np.abs(guess[m]) < wide).mean():.0%}")
print("  share of right pixels in 4 x 4 parts of the picture, top to bottom (network | dummy)")
grid = lambda ok: [[(ok[:, i:i + 64, j:j + 64] & (true[:, i:i + 64, j:j + 64] > 0)).sum() / max((true[:, i:i + 64, j:j + 64] > 0).sum(), 1) for j in range(0, 256, 64)] for i in range(0, 256, 64)]
for n, d in zip(grid(np.abs(off) < wide), grid(np.abs(guess) < wide)):
    print("    " + "  ".join(f"{v:4.0%}" for v in n) + "   |   " + "  ".join(f"{v:4.0%}" for v in d))
print("DONE")
