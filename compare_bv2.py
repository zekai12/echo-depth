"""Compare groups of runs on the Paris (BatVision V2) test set, with error bars. Uses predictions saved by train_bv2.py --save_preds.

A group is one setup trained with several seeds. Printed:
  * single models: mean over the seeds. val d1 is the score to choose a setup by, the test score is only for reporting
  * ensembles: the seeds combined. Depth maps are averaged. For runs with --bins there are four ways: average the odds and
    pick the likeliest distance, multiply the odds and pick the likeliest, average the odds and take the average distance,
    or average the finished maps. The way with the best val d1 is marked * and used from there on.
    hole-free d1 = true depth shrunk without blending empty pixels into it (see results/probes-results.md)
  * edges: an edge is a jump of more than 0.5 m between neighbouring pixels. edge error = mean error within 3 pixels of a
    true edge (as in analyze_bv2.py). found = share of true edges with a predicted edge within 8 pixels (3% of the image
    width). right = share of predicted edges with a true edge within 8 pixels. A blurred map has hardly any edges at all
  * differences (--vs) with 95% intervals. Neighbouring recordings are nearly the same place, so whole stretches of
    recordings are redrawn (block bootstrap), and for single models the seeds too. With 3 seeds this is a rough guide
  * earlier echoes: a first, free look at using several echoes. The predictions for the recordings up to --back seconds
    before (same room, test recordings only) are averaged in. An easier task than the paper's, so it is listed apart

Example:
  python compare_bv2.py --group plain runs/a_s0 runs/a_s1 --group odds runs/b_s0 runs/b_s1 --vs odds-plain
Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from scipy import ndimage

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--group", nargs="+", action="append", required=True, metavar="NAME RUN", help="a name followed by its run folders")
p.add_argument("--mix", nargs="*", default=[], help="NAME=GROUP+GROUP: one ensemble of all runs in these groups (all with odds, or all without)")
p.add_argument("--vs", nargs="*", default=[], help="A-B: difference of two groups; A,C-B,D: mean of groups A and C minus mean of B and D")
p.add_argument("--save", default="", help="folder for the depth maps of the ensembles (way *), readable by gallery_bv2.py and analyze_bv2.py")
p.add_argument("--back", type=float, default=1.1, help="seconds to look back for the test with earlier echoes")
a = p.parse_args()


def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402
from odds import decide, unpack  # noqa: E402

MAX_D = 30.0
RMSE, D1 = 1, 2  # columns of compute_errors
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))
here = lambda run, f: os.path.exists(os.path.join(run, f))
groups = {}
for name, *runs in a.group:
    done = [r for r in runs if here(r, "test_preds.npy")]
    if len(done) < len(runs):
        print(f"{name}: {len(runs) - len(done)} of {len(runs)} runs have no predictions and are left out")
    if done:
        groups[name] = done
sets = dict(groups)
for m in a.mix:
    name, parts = m.split("=")
    runs = [r for g in parts.split("+") for r in groups.get(g, [])]
    if runs and len({here(r, "test_odds.npy") for r in runs}) == 1:
        sets[name] = runs
    else:
        print(f"mix {name} left out: it needs finished runs that all have odds, or all have none")


def truth(csv):
    """Rows and true depth maps in metres, shrunk like the authors do."""
    ds = BatvisionV2Dataset(cfg, csv)
    return ds.instances.reset_index(drop=True), np.stack([ds[i][1][0].numpy() for i in range(len(ds))]) * MAX_D


def hole_free(rows):
    out = []
    for _, r in rows.iterrows():
        d = np.load(os.path.join(a.data, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
        d = torch.from_numpy(np.minimum(d, MAX_D))[None, None]
        out.append(torch.nn.functional.interpolate(d, size=(256, 256), mode="nearest")[0, 0].numpy())
    return np.stack(out)


def scores(true, pred):
    """One row per image: rel, rmse, d1, d2, d3, log10, mae."""
    return np.array([compute_errors(t, q) for t, q in zip(true, pred)])


def jumps(d):
    """Pixels on either side of a depth jump of more than 0.5 m, where the true depth is known on both sides."""
    x = (np.abs(np.diff(d, axis=2)) > 0.5) & known[:, :, 1:] & known[:, :, :-1]
    y = (np.abs(np.diff(d, axis=1)) > 0.5) & known[:, 1:] & known[:, :-1]
    j = np.zeros_like(known)
    j[:, :, 1:] |= x; j[:, :, :-1] |= x; j[:, 1:] |= y; j[:, :-1] |= y
    return j


def around(j, px=8):
    t = [torch.nn.functional.max_pool2d(torch.from_numpy(j[i:i + 64]).to(dev).float()[:, None], 2 * px + 1, 1, px)[:, 0].cpu() for i in range(0, len(j), 64)]
    return torch.cat(t).numpy() > 0


def edges(pred):
    """Edge error (m), share of true edges found, share of predicted edges that are right."""
    err = [np.abs(q[m] - t[m]).mean() for q, t, m in zip(pred, depth, near_edge) if m.any()]
    j = jumps(pred)
    return np.array([np.mean(err), (true_edge & around(j)).sum() / max(true_edge.sum(), 1), (j & near_true).sum() / max(j.sum(), 1)])


def ensemble(runs, part, look=None, ways=("odds, likeliest", "product, likeliest", "odds, average", "maps averaged")):
    """Depth maps in metres, {way: maps}. look: for every image the images whose predictions are averaged in."""
    out = {}
    if "maps averaged" in ways or not all(here(r, f"{part}_odds.npy") for r in runs):
        m = np.mean([np.load(os.path.join(r, f"{part}_preds.npy")).astype(np.float32) for r in runs], axis=0)[:, 0] * MAX_D
        out["maps averaged"] = m if look is None else np.stack([m[j].mean(0) for j in look])
    ways = [w for w in ways if w != "maps averaged"]
    if not ways or not all(here(r, f"{part}_odds.npy") for r in runs):
        return out
    q = [np.load(os.path.join(r, f"{part}_odds.npy"), mmap_mode="r") for r in runs]
    parts = {w: [] for w in ways}
    for i in range(0, len(q[0]), 16):
        each = [unpack(x[i:i + 16], dev) if look is None else torch.stack([unpack(x[j], dev).mean(0) for j in look[i:i + 16]]) for x in q]
        mean = sum(each) / len(each)
        for w in ways:
            m = mean
            if w.startswith("product"):
                m = (sum(torch.log(e.clamp(min=1e-4)) for e in each) / len(each)).softmax(1)
            parts[w].append(decide(m, MAX_D, w.split(", ")[1])[:, 0].cpu().numpy())
    out.update({w: np.concatenate(m) for w, m in parts.items()})
    return out


def stretches(room, time, gap=2.0):
    """Number the stretches of recordings: a new one starts at another room or after a pause of more than gap seconds."""
    order = np.lexsort((time, room))
    new = np.r_[True, (room[order][1:] != room[order][:-1]) | ~(np.diff(time[order]) <= gap)]
    out = np.empty(len(room), int)
    out[order] = np.cumsum(new) - 1
    return out


def interval(A, B, block, draws=4000):
    """95% interval of mean(A) - mean(B). A, B: (models, images). Redraws stretches of images, and models if there are several."""
    rng, k = np.random.default_rng(0), block.max() + 1
    pick = rng.integers(0, k, (draws, k))
    n = np.bincount(block, minlength=k)[pick].sum(1)

    def means(X):
        s = np.stack([np.bincount(block, x, k) for x in X])                       # (models, stretches)
        m = rng.integers(0, len(X), (draws, len(X)))                              # which models in each draw
        return np.stack([s[m[d]].mean(0)[pick[d]].sum() for d in range(draws)]) / n
    return np.percentile(means(A) - means(B), [2.5, 97.5])


rows, depth = truth("test.csv")
clean, known = hole_free(rows), depth > 0
true_edge = jumps(depth)
near_true = around(true_edge)
near_edge = ndimage.binary_dilation(true_edge, ndimage.generate_binary_structure(2, 1)[None], iterations=3) & known
room = rows["depth path"].str.split("/").str[0].values
time = pd.to_numeric(rows["time"], errors="coerce").values if "time" in rows else np.arange(len(rows)) * 1e6
block = stretches(room, time)
look = [np.flatnonzero((room == room[i]) & (time <= time[i]) & (time >= time[i] - a.back)) for i in range(len(rows))]
look = [j if len(j) else np.array([i]) for i, j in enumerate(look)]
n_look, size = np.array([len(j) for j in look]), np.bincount(block)
print(f"test set: {len(rows)} recordings in {len(size)} stretches (median {np.median(size):.0f}, longest {size.max()} recordings)")
print(f"recordings with 0 / 1 / 2 or more earlier echoes within {a.back} s: "
      f"{(n_look == 1).sum()} / {(n_look == 2).sum()} / {(n_look > 2).sum()}")

print("\nSINGLE MODELS, mean of the seeds (choose by val d1)")
print(f"  {'group':10s} seeds  val d1 | test d1  (each)                RMSE  | mirror TTA d1  RMSE  | average of odds RMSE | edge error, found, right")
single = {}
for name, runs in groups.items():
    maps = [np.load(os.path.join(r, "test_preds.npy")).astype(np.float32)[:, 0] * MAX_D for r in runs]
    single[name] = np.stack([scores(depth, m) for m in maps])
    ed = np.mean([edges(m) for m in maps], axis=0)
    t = [pd.read_csv(os.path.join(r, "test_results.csv"), index_col=0) for r in runs]
    tta = pd.DataFrame([x[x.index.str.contains("TTA")].iloc[0] for x in t if x.index.str.contains("TTA").any()])
    avg = [x[x.index.str.contains("odds, average")]["rmse"].iloc[0] for x in t if x.index.str.contains("odds, average").any()]
    val = [max(e["val_d1"] for e in json.load(open(os.path.join(r, "history.json")))) for r in runs]
    s = single[name].mean(1)
    print(f"  {name:10s} {len(runs):3d}    {np.mean(val):.3f}  | {s[:, D1].mean():.3f}    {'(' + ' '.join(f'{v:.3f}' for v in s[:, D1]) + ')':20s}  "
          f"{s[:, RMSE].mean():.3f} | " + (f"{tta.d1.mean():.3f}          {tta.rmse.mean():.3f}" if len(tta) else "  -              -  ")
          + " |        " + (f"{np.mean(avg):.3f}" if avg else "  -  ") + f"         | {ed[0]:.2f} m  {ed[1]:4.0%}  {ed[2]:4.0%}", flush=True)

has_val = [n for n, runs in sets.items() if all(here(r, "val_preds.npy") for r in runs)]
vdepth = truth("val.csv")[1] if has_val else None
print("\nENSEMBLES (choose by val d1, * = way used below)")
print(f"  {'ensemble':10s} runs  {'way':19s}  val d1 | test d1  d2     d3     RMSE  | hole-free d1 | edge error, found, right")
keep, way = {}, {}
for name, runs in sets.items():
    val = {w: scores(vdepth, m)[:, D1].mean() for w, m in ensemble(runs, "val").items()} if name in has_val else {}
    maps = ensemble(runs, "test")
    way[name] = max(val, key=val.get) if val else "maps averaged"
    for w, m in maps.items():
        e = scores(depth, m)
        s = e.mean(0)
        if w == way[name]:
            keep[name] = e
        ed = edges(m)
        print(f"  {name:10s} {len(runs):3d}   {w:19s}{'*' if w == way[name] and len(maps) > 1 else ' '} {f'{val[w]:.3f}' if val else '  -  '}  | "
              f"{s[2]:.3f}   {s[3]:.3f}  {s[4]:.3f}  {s[1]:.3f} |    {scores(clean, m)[:, D1].mean():.3f}     | {ed[0]:.2f} m  {ed[1]:4.0%}  {ed[2]:4.0%}", flush=True)
    if a.save:
        os.makedirs(os.path.join(a.save, name), exist_ok=True)
        np.save(os.path.join(a.save, name, "test_preds.npy"), (maps[way[name]][:, None] / MAX_D).astype(np.float16))

if a.vs:
    print("\nDIFFERENCES, first minus second, with 95% intervals (an interval that contains 0 means: not shown to differ)")
    print(f"  {'':26s} single models d1             ensembles d1                 ensembles RMSE")
for pair in a.vs:
    A, B = [[g for g in side.split(",") if g in sets] for side in pair.split("-")]
    if not A or not B:
        print(f"  {pair:26s} left out, a group is missing")
        continue
    cells = []
    if all(g in single for g in A + B):
        x, y = (np.concatenate([single[g][:, :, D1] for g in side]) for side in (A, B))
        lo, hi = interval(x, y, block)
        cells.append(f"{x.mean() - y.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    else:
        cells.append("-")
    for col in (D1, RMSE):  # each image: mean over the ensembles on either side
        x, y = (np.mean([keep[g][:, col] for g in side], axis=0)[None] for side in (A, B))
        lo, hi = interval(x, y, block)
        cells.append(f"{x.mean() - y.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  {pair:26s} " + "   ".join(f"{c:26s}" for c in cells), flush=True)

some = n_look > 1
if some.any():
    print(f"\nWITH EARLIER ECHOES (predictions of up to {a.back} s before averaged in; an easier task, not comparable with the paper)")
    print(f"  {'ensemble':10s} d1, all recordings                       RMSE            | d1, only the {some.sum()} recordings that have earlier echoes")
    for name, runs in sets.items():
        one, e = keep[name], scores(depth, ensemble(runs, "test", look, [way[name]])[way[name]])
        lo, hi = interval(e[None, :, D1], one[None, :, D1], block)
        print(f"  {name:10s} {one[:, D1].mean():.3f} -> {e[:, D1].mean():.3f}  [{lo:+.3f}, {hi:+.3f}]      {one[:, RMSE].mean():.3f} -> {e[:, RMSE].mean():.3f} | "
              f"{one[some, D1].mean():.3f} -> {e[some, D1].mean():.3f}", flush=True)
