"""Compare groups of runs on the Paris (BatVision V2) test set, with error bars. Uses predictions saved by train_bv2.py --save_preds.

A group is one setup trained with several seeds. Printed:
  * training: one line per run, with the validation d1 along the way. A score that peaks early and falls means memorising
  * single models: mean over the seeds. val d1 is the score to choose a setup by, the test score is only for reporting
  * ensembles: the seeds combined. Depth maps are averaged. For runs with --bins there are four ways: average the odds and
    pick the likeliest distance, multiply the odds and pick the likeliest, average the odds and take the average distance,
    or average the finished maps. "mirror" ways: the same with every run's odds first averaged with its odds for the mirrored
    sound (saved by --tta). The way with the best val d1 is marked * and used from there on. Groups of one run have no ensemble.
    hole-free d1 = true depth shrunk without blending empty pixels into it (see results/probes-results.md)
  * edges: an edge is a jump of more than 0.5 m between neighbouring pixels. edge error = mean error within 3 pixels of a
    true edge (as in analyze_bv2.py). found = share of true edges with a predicted edge within 8 pixels (3% of the image
    width). right = share of predicted edges with a true edge within 8 pixels. A blurred map has hardly any edges at all
  * differences (--vs) with 95% intervals. Neighbouring recordings are nearly the same place, so whole stretches of
    recordings are redrawn (block bootstrap), and for single models the seeds too. With 3 seeds this is a rough guide
  * --factors: for a designed experiment, in which every setup switches several options on at once. The groups are called x
    plus one letter per option that is on (x = none, xsm = s and m). One straight-line fit through all setups gives the effect
    of every option, so each run counts for every option. The +- is about 95%: the scatter of the setups around the fit and,
    for the test scores, also redrawing the stretches of recordings. For val d1 and the mirror score it is the scatter only
  * sync: the camera did not fire at the same moment as the speaker. If the score is lower for the recordings with the longer
    wait, part of the error is in the data. Compared within each room (the half with the shorter wait minus the other half)
  * earlier echoes: a first, free look at using several echoes. The predictions for the recordings up to --back seconds
    before (same room, test recordings only) are averaged in. An easier task than the paper's, so it is listed apart

Example:
  python compare_bv2.py --group plain runs/a_s0 runs/a_s1 --group odds runs/b_s0 runs/b_s1 --vs odds-plain
Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import functools
import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from scipy import ndimage, stats

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--group", nargs="+", action="append", required=True, metavar="NAME RUN", help="a name followed by its run folders")
p.add_argument("--mix", nargs="*", default=[], help="NAME=GROUP+GROUP: one ensemble of all runs in these groups (all with odds, or all without)")
p.add_argument("--vs", nargs="*", default=[], help="A-B: difference of two groups; A,C-B,D: mean of groups A and C minus mean of B and D")
p.add_argument("--factors", nargs="*", default=[], metavar="LETTER=NAME", help="options of a designed experiment, e.g. s=stretch m=mixup")
p.add_argument("--save", default="", help="folder for the depth maps of the ensembles (way *), readable by gallery_bv2.py and analyze_bv2.py")
p.add_argument("--ways", nargs="*", default=[], help="only these ways to average (see WAYS), for large test sets")
p.add_argument("--max_depth", type=float, default=30.0, help="the --max_depth of the runs")
p.add_argument("--back", type=float, default=1.1, help="seconds to look back for the test with earlier echoes (0 = leave it out)")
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

MAX_D = a.max_depth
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
sets = {g: runs for g, runs in groups.items() if len(runs) > 1}
for m in a.mix:
    name, parts = m.split("=")
    runs = [r for g in parts.split("+") for r in groups.get(g, [])]
    if runs and len({here(r, "test_odds.npy") for r in runs}) == 1:
        sets[name] = runs
    else:
        print(f"mix {name} left out: it needs finished runs that all have odds, or all have none")


@functools.lru_cache
def truth(csv):
    """Rows and true depth maps in metres, shrunk like the authors do."""
    ds = BatvisionV2Dataset(cfg, csv)
    return ds.instances.reset_index(drop=True), np.stack([ds[i][1][0].numpy() for i in range(len(ds))]) * MAX_D


def hole_free(rows):
    out = []
    for _, r in rows.iterrows():
        d = np.load(os.path.join(a.data, r["depth path"], r["depth file name"]))
        if d.shape == (256, 256):  # the small Berkeley maps of prepare_bv1.py: the blending is in the files already, so leave out the 2 pixels next to every hole
            hole = torch.from_numpy(depth == 0)[:, None]
            near = torch.cat([torch.nn.functional.max_pool2d(h.float(), 5, 1, 2)[:, 0] for h in hole.split(64)]).numpy() > 0
            return np.where(near, 0, depth)
        d = d.astype(np.float32) / 1000
        d = torch.from_numpy(np.minimum(d, MAX_D))[None, None]
        out.append(torch.nn.functional.interpolate(d, size=(256, 256), mode="nearest")[0, 0].numpy())
    return np.stack(out)


def scores(true, pred):
    """One row per image: rel, rmse, d1, d2, d3, log10, mae."""
    return np.array([compute_errors(t, q) for t, q in zip(true, pred)])


def history(r):
    """The epochs of a run. A model that was only scored here has none: one line with its score on the validation recordings."""
    if here(r, "history.json"):
        return json.load(open(os.path.join(r, "history.json")))
    d1 = scores(truth("val.csv")[1], np.load(os.path.join(r, "val_preds.npy")).astype(np.float32)[:, 0] * MAX_D)[:, D1].mean() if here(r, "val_preds.npy") else np.nan
    return [dict(epoch=0, val_d1=float(d1), train_loss=np.nan, seconds=np.nan)]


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


WAYS = ("odds, likeliest", "product, likeliest", "odds, average", "mirror, likeliest", "mirror, average", "maps averaged")
assert set(a.ways) <= set(WAYS), f"--ways can be {WAYS}"
WAYS = a.ways or WAYS


def ensemble(runs, part, look=None, ways=WAYS):
    """Depth maps in metres, {way: maps}. look: for every image the images whose predictions are averaged in."""
    out = {}
    all_have = lambda f: all(here(r, f) for r in runs)
    if ("maps averaged" in ways and all_have(f"{part}_preds.npy")) or not all_have(f"{part}_odds.npy"):
        m = np.mean([np.load(os.path.join(r, f"{part}_preds.npy")).astype(np.float32) for r in runs], axis=0)[:, 0] * MAX_D
        out["maps averaged"] = m if look is None else np.stack([m[j].mean(0) for j in look])
    for mirror, file in ((False, f"{part}_odds.npy"), (True, f"{part}_odds_mirror.npy")):
        now = [w for w in ways if w != "maps averaged" and w.startswith("mirror") == mirror]
        if not now or not all_have(file):
            continue
        q = [np.load(os.path.join(r, file), mmap_mode="r") for r in runs]
        parts = {w: [] for w in now}
        for i in range(0, len(q[0]), 16):
            mean = logs = 0
            for x in q:
                e = unpack(x[i:i + 16], dev) if look is None else torch.stack([unpack(x[j], dev).mean(0) for j in look[i:i + 16]])
                mean, logs = mean + e / len(q), logs + torch.log(e.clamp(min=1e-4)) / len(q)
            for w in now:  # likeliest: multiply the odds of the runs (geometric mean), except in the way "odds, likeliest"
                m = logs.softmax(1) if w in ("product, likeliest", "mirror, likeliest") else mean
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

print("\nTRAINING (val d1 every 10 epochs)")
for name, runs in groups.items():
    for r in runs:
        h = history(r)
        best = max(h, key=lambda e: e["val_d1"])
        print(f"  {os.path.basename(os.path.normpath(r)):14s} {len(h):3d} epochs of {np.median([e['seconds'] for e in h]):3.0f} s, best {best['epoch']:3d}: {best['val_d1']:.3f} | "
              + " ".join(f"{e['val_d1']:.3f}" for e in h if e["epoch"] % 10 == 0) + f" | loss {h[0]['train_loss']:.2f} to {h[-1]['train_loss']:.2f}")

print("\nSINGLE MODELS, mean of the seeds (choose by val d1)")
print(f"  {'group':10s} seeds  val d1 | test d1  (each)                RMSE  | mirror TTA d1  RMSE  | average of odds RMSE | edge error, found, right")
single, val_d1, mirror_d1 = {}, {}, {}
for name, runs in groups.items():
    maps = [np.load(os.path.join(r, "test_preds.npy")).astype(np.float32)[:, 0] * MAX_D for r in runs]
    single[name] = np.stack([scores(depth, m) for m in maps])
    ed = np.mean([edges(m) for m in maps], axis=0)
    t = [pd.read_csv(os.path.join(r, "test_results.csv"), index_col=0) for r in runs]
    tta = pd.DataFrame([x[x.index.str.contains("TTA")].iloc[0] for x in t if x.index.str.contains("TTA").any()])
    avg = [x[x.index.str.contains("odds, average")]["rmse"].iloc[0] for x in t if x.index.str.contains("odds, average").any()]
    val = [max(e["val_d1"] for e in history(r)) for r in runs]
    s = single[name].mean(1)
    val_d1[name], mirror_d1[name] = np.mean(val), tta.d1.mean() if len(tta) else np.nan
    print(f"  {name:10s} {len(runs):3d}    {np.mean(val):.3f}  | {s[:, D1].mean():.3f}    {'(' + ' '.join(f'{v:.3f}' for v in s[:, D1]) + ')':20s}  "
          f"{s[:, RMSE].mean():.3f} | " + (f"{tta.d1.mean():.3f}          {tta.rmse.mean():.3f}" if len(tta) else "  -              -  ")
          + " |        " + (f"{np.mean(avg):.3f}" if avg else "  -  ") + f"         | {ed[0]:.2f} m  {ed[1]:4.0%}  {ed[2]:4.0%}", flush=True)

if a.factors:
    option = dict(f.split("=") for f in a.factors)
    names = [g for g in groups if g[0] == "x"]
    always = set.intersection(*(set(g[1:]) for g in names)) - set(option) if names else set()  # letters that every setup has
    design = [g for g in names if set(g[1:]) - set(option) == always]
    X = np.array([[1.0] + [0.5 if k in g[1:] else -0.5 for k in option] for g in design])
    fit = np.linalg.pinv(X)  # effects = fit @ scores of the setups
    spare = len(design) - np.linalg.matrix_rank(X)
    print(f"\nWHAT EACH OPTION DOES (score with it minus score without it, one fit through {len(design)} setups, {spare} spare)")
    if np.linalg.matrix_rank(X) < X.shape[1] or spare < 1:
        print("  too few finished setups for this")
    else:
        pick = np.random.default_rng(0).integers(0, block.max() + 1, (4000, block.max() + 1))
        n_pick = np.bincount(block)[pick].sum(1)

        def effect(y, images=None):
            """Effects and their +-. y: one score per setup, images: (setups, images) if the stretches should be redrawn too."""
            sd2 = ((y - X @ fit @ y) ** 2).sum() / spare * (fit ** 2).sum(1)
            if images is not None:
                per = np.stack([np.bincount(block, x) for x in images])
                sd2 = sd2 + np.var((per[:, pick].sum(2) / n_pick).T @ fit.T, axis=0)
            return (fit @ y)[1:], stats.t.ppf(0.975, spare) * np.sqrt(sd2)[1:]  # few spare setups: the scatter itself is uncertain, so wider
        per_image = {c: np.stack([single[g][:, :, c].mean(0) for g in design]) for c in (D1, RMSE)}
        cols = [effect(np.array([val_d1[g] for g in design])), *[effect(per_image[c].mean(1), per_image[c]) for c in (D1, RMSE)],
                effect(np.array([mirror_d1[g] for g in design]))]
        print(f"  {'':34s} val d1            test d1           test RMSE         test d1, mirror TTA")
        for i, (k, what) in enumerate(option.items()):
            print(f"  {k}  {what:30s} " + "  ".join(f"{e[i]:+.3f} +-{w[i]:.3f}  " for e, w in cols), flush=True)

has_val = [n for n, runs in sets.items() if any(all(here(r, f) for r in runs) for f in ("val_preds.npy", "val_odds.npy"))]
vdepth = truth("val.csv")[1] if has_val else None
print("\nENSEMBLES (choose by val d1, * = way used below)")
print(f"  {'ensemble':10s} runs  {'way':19s}  val d1 | test d1  d2     d3     RMSE  | hole-free d1 | edge error, found, right")
keep, way, teams = {}, {}, {}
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
        print(f"  {name:10s} {len(runs):3d}   {w:19s}{'*' if w == way[name] and len(maps) > 1 else ' '} {f'{val[w]:.3f}' if w in val else '  -  '}  | "
              f"{s[2]:.3f}   {s[3]:.3f}  {s[4]:.3f}  {s[1]:.3f} |    {scores(clean, m)[:, D1].mean():.3f}     | {ed[0]:.2f} m  {ed[1]:4.0%}  {ed[2]:4.0%}", flush=True)
    if a.save:
        os.makedirs(os.path.join(a.save, name), exist_ok=True)
        np.save(os.path.join(a.save, name, "test_preds.npy"), (maps[way[name]][:, None] / MAX_D).astype(np.float16))
        teams[name] = dict(runs=runs, way=way[name], val_d1=val.get(way[name], 0), test_d1=keep[name][:, D1].mean(), test_rmse=keep[name][:, RMSE].mean())
        with open(os.path.join(a.save, "teams.json"), "w") as f:
            json.dump(teams, f, indent=1)

if a.vs:
    print("\nDIFFERENCES, first minus second, with 95% intervals (an interval that contains 0 means: not shown to differ)")
    print(f"  {'':26s} single models d1             ensembles d1                 ensembles RMSE")
for pair in a.vs:
    A, B = [[g for g in side.split(",") if g in sets or g in single] for side in pair.split("-")]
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
        if not all(g in keep for g in A + B):
            cells.append("-")
            continue
        x, y = (np.mean([keep[g][:, col] for g in side], axis=0)[None] for side in (A, B))
        lo, hi = interval(x, y, block)
        cells.append(f"{x.mean() - y.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  {pair:26s} " + "   ".join(f"{c:26s}" for c in cells), flush=True)

if "depth time" in rows:
    wait = np.abs(pd.to_numeric(rows["depth time"], errors="coerce").values - time)
    short = np.zeros(len(rows), bool)
    for r in set(room):
        short[room == r] = wait[room == r] <= np.median(wait[room == r])
    print(f"\nSYNC: seconds between the sound and its depth map: median {np.median(wait):.2f}, 90% below {np.percentile(wait, 90):.2f}, longest {wait.max():.2f}")
    print("  d1 of the half of each room with the shorter wait minus the other half (above 0 = the wait costs accuracy)")
    rng = np.random.default_rng(0)
    draws = [np.concatenate([np.flatnonzero(block == b) for b in rng.integers(0, block.max() + 1, block.max() + 1)]) for _ in range(1000)]

    def half_gap(e, i):
        g = [(e[j[short[j]]].mean() - e[j[~short[j]]].mean(), len(j)) for j in (i[room[i] == r] for r in set(room)) if 0 < short[j].sum() < len(j)]
        return np.average([x for x, _ in g], weights=[n for _, n in g]) if g else np.nan
    for name, e in keep.items():
        lo, hi = np.nanpercentile([half_gap(e[:, D1], i) for i in draws], [2.5, 97.5])
        print(f"  {name:10s} {half_gap(e[:, D1], np.arange(len(rows))):+.3f}  [{lo:+.3f}, {hi:+.3f}]", flush=True)

some = n_look > 1
if some.any():
    print(f"\nWITH EARLIER ECHOES (predictions of up to {a.back} s before averaged in; an easier task, not comparable with the paper)")
    print(f"  {'ensemble':10s} d1, all recordings                       RMSE            | d1, only the {some.sum()} recordings that have earlier echoes")
    for name, runs in sets.items():
        one, e = keep[name], scores(depth, ensemble(runs, "test", look, [way[name]])[way[name]])
        lo, hi = interval(e[None, :, D1], one[None, :, D1], block)
        print(f"  {name:10s} {one[:, D1].mean():.3f} -> {e[:, D1].mean():.3f}  [{lo:+.3f}, {hi:+.3f}]      {one[:, RMSE].mean():.3f} -> {e[:, RMSE].mean():.3f} | "
              f"{one[some, D1].mean():.3f} -> {e[some, D1].mean():.3f}", flush=True)
