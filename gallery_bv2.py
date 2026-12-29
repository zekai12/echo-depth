"""Pictures of test rooms from Paris (BatVision V2) or Berkeley (V1, --berkeley): what the camera sees against what a model hears.

One model:   photo | true depth | from echoes | error                             gallery.png, gallery_3d.png, .gif, .html
Two models:  photo | true depth | before | after | how sure | change in error     compare.png, compare_3d.png, .gif, .html
             (the second one can also be the same model with flat walls, from flat_walls.py)
Three models: --third_runs adds one more column after the second model. The change in error is the last model against the first.

--sure adds a 3D view that shows only the points the model is sure about, as radar and sonar machines drop weak echoes. In the 3D page a
menu does the same for every view.

Uses predictions saved by train_bv2.py --save_preds. Several runs are combined: depth maps are averaged, and if all runs have
saved odds (--bins), the odds are multiplied and the likeliest distance is taken, which also tells how sure the model is.
The rooms are picked at random (seed 0), 2 per location, the same ones for every model, not hand picked.
In the 3D views the colours come from the camera photo. Only the shape comes from the echoes.
Our copy of the Berkeley data has no photos, so there the colours show the distance: one random recording from each of 8 walks of the robot.
The pictures show the true depth straight from the camera file. The scores use the authors' resized version, as in all other results.

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys
from types import SimpleNamespace as NS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchaudio  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--new_runs", nargs="+", default=[], help="a second model to compare with --runs")
p.add_argument("--third_runs", nargs="+", default=[], help="a third model, drawn after the second one")
p.add_argument("--name", default="from echoes", help="title for --runs")
p.add_argument("--new_name", default="new model", help="title for --new_runs")
p.add_argument("--third_name", default="with flat walls", help="title for --third_runs")
p.add_argument("--sure", action="store_true", help="one more 3D view: only the surer half of the points of the best model with odds")
p.add_argument("--out", required=True)
p.add_argument("--per_location", type=int, default=2)
p.add_argument("--berkeley", action="store_true", help="--data was made by berkeley_rooms.py --keep_far, distances up to 12 m")
p.add_argument("--hfov", type=float, default=0, help="horizontal field of view of the depth camera in degrees, for the 3D views only (0 = 87 for Paris, 85 for Berkeley). "
               "The data pages do not state it. Paris: a clean wall corner in the test set is a right angle at 85. Berkeley: 85 is what the maker of the ZED camera says for 1280 x 720")
p.add_argument("--expect_d1", type=float, nargs="*", default=[], help="stop if the test d1 of --runs (and --new_runs) differs from this")
a = p.parse_args()


def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402
from odds import NEAR, centres, decide, decide_cpu, unpack  # noqa: E402

MAX_D = 12.0 if a.berkeley else 30.0
a.hfov = a.hfov or (85.0 if a.berkeley else 87.0)
PLACE = "BatVision V1 (Berkeley)" if a.berkeley else "BatVision V2 (Paris)"
dev = "cuda" if torch.cuda.is_available() else "cpu"
H, W = 360, 640  # size of the pictures; the depth camera has 720 x 1280, the loader squashes that to a 256 x 256 square
os.makedirs(a.out, exist_ok=True)
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))
test = BatvisionV2Dataset(cfg, "test.csv")
inst = test.instances.reset_index(drop=True)
n_all = len(inst)
gt = np.stack([test[i][1][0].numpy() for i in range(n_all)]) * MAX_D
loc = inst["depth path"].str.split("/").str[0].values
if a.berkeley:  # one building, so the walks of the robot take the place of the rooms
    loc = ("walk " + (pd.to_numeric(inst["time"]) // 1e6 + 1).astype(int).astype(str).str.zfill(2)).values


def odds_of(run):
    for f in (("test_odds_mirror.npy", "test_odds_mirror.npy.gz") if a.berkeley else ("test_odds.npy", "test_odds.npy.gz")):
        f = os.path.join(run, f)
        if os.path.exists(f):
            return np.load(gzip.open(f)) if f.endswith("gz") else np.load(f, mmap_mode="r")


def load(runs):
    """Depth maps in metres, how sure the model is (0 to 1, or None), and the scores of every image."""
    odds = [odds_of(r) for r in runs]
    if all(q is not None for q in odds):
        maps, sure = [], []
        c, step = centres(odds[0].shape[1], MAX_D)
        for i in range(0, n_all, 8):
            m = (sum(torch.log(unpack(q[i:i + 8], dev).clamp(min=1e-4)) for q in odds) / len(odds)).softmax(1)
            d = (decide_cpu if dev == "cpu" else decide)(m, MAX_D)
            k = (torch.log(d) - math.log(NEAR)) / step - 0.5                       # position of the picked distance, in bins
            near = (math.log(1.25) / step + 0.5 - (torch.arange(len(c), device=dev)[None, :, None, None] - k).abs()).clamp(0, 1)
            maps.append(d[:, 0].cpu().numpy()); sure.append((m * near).sum(1).cpu().numpy())   # probability within 25% of the pick
        q, s, way = np.concatenate(maps), np.concatenate(sure), "odds multiplied"
    else:
        q = np.mean([np.load(os.path.join(r, "test_preds.npy")).astype(np.float32) for r in runs], axis=0)[:, 0] * MAX_D
        s, way = None, "maps averaged"
    assert len(q) == n_all, "prediction count does not match the test set"
    e = np.array([compute_errors(gt[i], q[i]) for i in range(n_all)])
    print(f"{len(runs)} runs, {way}, all {n_all} test samples: d1 {e[:, 2].mean():.3f}, RMSE {e[:, 1].mean():.3f}", flush=True)
    return q, s, e


models = [(n, *load(r)) for n, r in ((a.name, a.runs), (a.new_name, a.new_runs), (a.third_name, a.third_runs)) if r]
for (name, _, _, e), want in zip(models, a.expect_d1):
    assert abs(e[:, 2].mean() - want) < 0.01, f"{name}: d1 {e[:, 2].mean():.3f} instead of {want}, stopping"
    print(f"{name}: d1 {e[:, 2].mean():.3f}, {want} expected, so the order of the samples is right")
for name, _, _, new in models[1:]:
    old = models[0][3]
    print(f"\n{'':28s}  images   d1 {a.name} -> {name}       RMSE")
    for L in ["all"] + sorted(set(loc)):
        k = np.ones(n_all, bool) if L == "all" else loc == L
        d0, d1, r0, r1 = old[k, 2].mean(), new[k, 2].mean(), old[k, 1].mean(), new[k, 1].mean()
        print(f"  {L:28s} {k.sum():4d}   {d0:.3f} -> {d1:.3f}  {100 * (d1 / d0 - 1):+5.1f}%     {r0:.3f} -> {r1:.3f} m  {100 * (r1 / r0 - 1):+5.1f}%")
    print(f"  the new model has the better d1 in {100 * (new[:, 2] > old[:, 2]).mean():.0f}% of the images, "
          f"the better RMSE in {100 * (new[:, 1] < old[:, 1]).mean():.0f}%")
name, best, sure, best_e = next((m for m in reversed(models) if m[2] is not None), models[-1])  # flat_walls.py saves maps without odds
if sure is not None:
    known = gt > 0
    right = known & (np.maximum(best / np.maximum(gt, 1e-6), gt / np.maximum(best, 1e-6)) < 1.25)
    print(f"\nHOW SURE ({name}): it gives a probability that the true distance is within 25% of its answer. Is that honest?")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        k = known & (sure >= lo) & (sure < hi)
        if k.any():
            print(f"  says {lo:4.0%} to {min(hi, 1):4.0%}: {k.sum() / known.sum():4.0%} of the pixels, right in {right[k].mean():.0%}")
    half = np.median(sure[known])
    print(f"  surer half of all pixels (above {half:.0%}): right in {right[known & (sure >= half)].mean():.0%}, the other half in {right[known & (sure < half)].mean():.0%}")
    print("  A machine can keep quiet where it is not sure. Right among the points it is surest about:")
    print(f"    {'share of the points':28s}" + "".join(f"{v:8.0%}" for v in (1, .75, .5, .25, .1)))
    t = gt[:, 2::4, 2::4]
    for n, q, p_right, _ in models:
        if p_right is not None:
            order = np.argsort(-p_right[:, 2::4, 2::4][t > 0], kind="stable")
            hit = (np.maximum(q[:, 2::4, 2::4] / np.maximum(t, 1e-6), t / np.maximum(q[:, 2::4, 2::4], 1e-6)) < 1.25)[t > 0][order]
            print(f"    {n:28s}" + "".join(f"{hit[:max(1, int(v * len(hit)))].mean():8.0%}" for v in (1, .75, .5, .25, .1)), flush=True)


def photo(i):
    """The camera picture, or grey if there is none."""
    r = inst.iloc[i]
    f = os.path.join(a.data, str(r.get("camera path", "")), str(r.get("camera file name", "")))
    if not os.path.isfile(f):  # tables without photo columns: the same name as the depth file, in the folder camera
        stem = os.path.splitext(r["depth file name"])[0].replace("depth", "camera")
        f = (glob.glob(os.path.join(a.data, loc[i], "camera", stem + ".*")) or [""])[0]
    if os.path.isfile(f):
        return np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.BOX))
    return np.full((H, W, 3), 160, np.uint8)


def camera_depth(i):
    """True depth in metres straight from the file, 0 = no reading. The loader's resize blends holes and edges, this does not."""
    r = inst.iloc[i]
    d = np.load(os.path.join(a.data, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
    v, u = ((np.arange(H) + 0.5) * d.shape[0] / H).astype(int), ((np.arange(W) + 0.5) * d.shape[1] / W).astype(int)
    return np.minimum(d[v][:, u], MAX_D)


def big(m):
    """A 256 x 256 model map at picture size, without the outer frame."""
    return F.interpolate(torch.from_numpy(np.ascontiguousarray(m, np.float32))[None, None], (H, W), mode="bilinear", align_corners=False)[0, 0].numpy() * frame


# the outer frame, where the camera has no reading in most recordings: no model was taught there, so it is left out of the pictures
seen = np.mean([camera_depth(i) > 0 for i in range(0, n_all, max(1, n_all // 100))], axis=0) > 0.5
frame = 1 - F.max_pool2d(1 - torch.from_numpy(seen).float()[None, None], 13, 1, 6)[0, 0].numpy()

rng = np.random.default_rng(0)
picks, places = [], sorted(set(loc))
if a.berkeley:
    places, a.per_location = [places[k] for k in np.unique(np.linspace(0, len(places) - 1, 8).round().astype(int))], 1
for L in places:
    idx = np.flatnonzero(loc == L)
    picks += [int(i) for i in rng.choice(idx, min(a.per_location, len(idx)), replace=False)]
true = {i: camera_depth(i) * frame for i in picks}
far = {i: max(float(np.percentile(true[i][true[i] > 0], 98)), 2.0) for i in picks}  # far end of the scales: 98% of the pixels are nearer
paint = lambda d, i: (255 * matplotlib.colormaps["viridis"](LogNorm(0.5, max(far[i], 2.5), clip=True)(np.maximum(d, 0.1)))[..., :3]).astype(np.uint8)  # colour by distance
photos = {i: photo(i) for i in picks} if not a.berkeley else None

# flat pictures
two, first = len(models) > 1, 1 if photos else 0  # first: column of the true depth, after the photo
cols = 2 + first + len(models) + (sure is not None)
fig, ax = plt.subplots(len(picks), cols, figsize=(3.6 * cols, 2.3 * len(picks)), layout="constrained", squeeze=False)


def show(row, c, z, title, bar=None, **kw):
    im = ax[row, c].imshow(z, **kw)
    ax[row, c].set_title(title, fontsize=10); ax[row, c].axis("off")
    return fig.colorbar(im, ax=ax[row, c], fraction=0.027, pad=0.02, **bar) if bar is not None else None


for row, i in enumerate(picks):
    t = np.where(true[i] > 0, true[i], np.nan)
    kw = dict(cmap="viridis", norm=LogNorm(0.5, max(far[i], 2.5)))  # equal steps in colour = equal factors in distance
    ticks = [m for m in (0.5, 1, 2, 4, 8, 16, 30) if m <= max(far[i], 2.5)]
    if photos:
        show(row, 0, photos[i], f"{loc[i]} ({i})")
    for c, (title, z) in enumerate([("true depth" if photos else f"{loc[i]} ({i}), true depth", t)] + [(f"{n}: d1 {e[i, 2]:.2f}, RMSE {e[i, 1]:.2f} m", np.where(frame > 0, big(q[i]), np.nan))
                                                          for n, q, _, e in models], start=first):
        bar = show(row, c, z, title, dict(ticks=ticks, extend="both") if c == first + len(models) else None, **kw)
    bar.ax.set_yticklabels([f"{m:g} m" for m in ticks]); bar.ax.minorticks_off()
    if sure is not None:
        show(row, cols - 2, np.where(frame > 0, big(sure[i]), np.nan), "how sure the model is" if len(models) < 3 else f"how sure: {name}", dict(format=matplotlib.ticker.PercentFormatter(1.0)), cmap="cividis", vmin=0, vmax=1)
    miss = [np.abs(big(q[i]) - t) for _, q, _, _ in models]
    if two:
        show(row, cols - 1, miss[-1] - miss[0], "change in error, blue = better now", dict(extend="both", label="m"), cmap="RdBu_r", vmin=-2, vmax=2)
    else:
        show(row, cols - 1, miss[0], "error", dict(extend="max", label="m"), cmap="magma", vmin=0, vmax=5)
who = f"{a.name}: {len(a.runs)} runs combined" + "".join(f". {n}: {len(r)} runs combined" for n, r in ((a.new_name, a.new_runs), (a.third_name, a.third_runs)) if r)
fig.suptitle(f"{PLACE}, " + ("one random test recording from each of 8 walks on a floor that no model has seen" if a.berkeley else f"{a.per_location} random test recordings per room")
             + f". {who}. Blank = no camera reading.", fontsize=12)
stem = "compare" if two else "gallery"
fig.savefig(os.path.join(a.out, stem + ".png"), dpi=80)
plt.close(fig)
print(f"\nsaved {stem}.png", flush=True)

# 3D views: every pixel becomes a point in space with the colour of the photo, then we look at the points from another place
f = W / 2 / math.tan(math.radians(a.hfov / 2))
U, V = np.meshgrid(np.arange(W) - W / 2 + 0.5, np.arange(H) - H / 2 + 0.5)


def look(d, rgb, pivot, turn, tilt, s=1):
    """The points seen after walking `turn` degrees to the side and `tilt` degrees up, around a point `pivot` metres in front of the camera."""
    d, rgb, u, v = d[::s, ::s], rgb[::s, ::s], U[::s, ::s] / f, V[::s, ::s] / f
    k = d > 0
    t, q = np.radians([turn, tilt])
    turned = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    tilted = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]])
    x, y, z = tilted @ turned @ np.stack([u[k] * d[k], v[k] * d[k], d[k] - pivot]) + [[0], [0], [1.3 * pivot]]
    o = np.flatnonzero(z > 0.15 * pivot)
    o = o[np.argsort(-z[o])]  # far points first, near ones paint over them; every point covers 3 x 3 pixels
    h, w = d.shape
    c = np.rint(x[o] / z[o] * f / s + w / 2 - 0.5).astype(int)[:, None] + np.tile([-1, 0, 1], 3)
    r = np.rint(y[o] / z[o] * f / s + h / 2 - 0.5).astype(int)[:, None] + np.repeat([-1, 0, 1], 3)
    ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
    out = np.full((h, w, 3), 250, np.uint8)
    out[r[ok], c[ok]] = np.repeat(rgb[k][o][:, None], 9, 1)[ok]
    return out


rooms = [next(j for j in picks if loc[j] == L) for L in places]
shapes = {i: [("true depth (camera)", true[i])] + [(f"{n}: d1 {e[i, 2]:.2f}", big(q[i])) for n, q, _, e in models] for i in rooms}
trust = {i: [None] * len(shapes[i]) for i in rooms}  # how sure the model is at every point of these views (flat walls: as sure as the model they come from)
if sure is not None:
    cuts = [0.0] + [float(np.quantile(sure[:, 2::4, 2::4][gt[:, 2::4, 2::4] > 0], v)) for v in (0.5, 0.75)]  # all points, the surer half, the surest quarter
    for i in rooms:
        last = None
        for c, (_, _, p_right, _) in enumerate(models, start=1):
            last = p_right if p_right is not None else last
            trust[i][c] = None if last is None else big(last[i])
        if a.sure:
            keep = (sure[i] >= cuts[1]) & (gt[i] > 0)
            shapes[i].append((f"{name}, only where it is sure" + (f": {right[i][keep].mean():.0%} right" if keep.any() else ""), np.where(big(sure[i]) >= cuts[1], big(best[i]), 0)))
            trust[i].append(None)
shapes = {i: [(n, np.where(d <= 1.2 * far[i], d, 0)) for n, d in s] for i, s in shapes.items()}
pivot = {i: float(np.median(true[i][true[i] > 0])) for i in rooms}
if not photos:  # say which walk it is where the photo would have said so
    shapes = {i: [(f"{loc[i]} ({i}), {s[0][0]}", s[0][1])] + s[1:] for i, s in shapes.items()}
k = len(shapes[rooms[0]])
colours = lambda d, i: photos[i] if photos else paint(d, i)
fig, ax = plt.subplots(len(rooms), k + first, figsize=(4.6 * (k + first), 2.85 * len(rooms)), layout="constrained", squeeze=False)
for row, i in enumerate(rooms):
    for c, (title, z) in enumerate(([(f"{loc[i]} ({i})", photos[i])] if photos else []) + [(n, look(d, colours(d, i), pivot[i], 30, 14)) for n, d in shapes[i]]):
        ax[row, c].imshow(z); ax[row, c].set_title(title, fontsize=12); ax[row, c].axis("off")
fig.suptitle("The same rooms in 3D, seen from the side. " + ("The colours come from the photo, the shape from the camera (second column) or from the echoes." if photos
             else "The colours show the distance."), fontsize=13)
fig.savefig(os.path.join(a.out, stem + "_3d.png"), dpi=80)
plt.close(fig)
print(f"saved {stem}_3d.png", flush=True)

steps, s = 24, 3
h, w = H // s, W // s
font = ImageFont.load_default(size=14)
page = Image.new("RGB", ((k + first) * (w + 4), len(rooms) * (h + 24)), "white")
for row, i in enumerate(rooms):
    for c, title in enumerate(([loc[i]] if photos else []) + [n for n, _ in shapes[i]]):
        ImageDraw.Draw(page).text((c * (w + 4) + 6, row * (h + 24) + 3), title, "black", font)
    if photos:
        page.paste(Image.fromarray(photos[i][::s, ::s]), (0, row * (h + 24) + 22))
frames = []
for n in range(steps):
    page = page.copy()
    for row, i in enumerate(rooms):
        for c, (_, d) in enumerate(shapes[i], start=first):
            page.paste(Image.fromarray(look(d, colours(d, i), pivot[i], 32 * math.sin(2 * math.pi * n / steps), 12, s)), (c * (w + 4), row * (h + 24) + 22))
    frames.append(page.quantize(96, dither=Image.Dither.NONE))
frames[0].save(os.path.join(a.out, stem + "_3d.gif"), save_all=True, append_images=frames[1:], duration=110, loop=0)
print(f"saved {stem}_3d.gif", flush=True)

# interactive page: the numbers of every room go into the file, the browser builds the surfaces and draws one room at a time
s = 4  # every 4th pixel


def limits(i):
    """Axis limits for one room, the same for all views: where the camera saw something, plus a quarter on each side."""
    k = (true[i] > 0) & (true[i] <= 1.2 * far[i])
    out = []
    for g in (U, -V):
        lo, hi = np.percentile(g[k] * true[i][k] / f, [1, 99])
        out.append([round(float(lo - 0.25 * (hi - lo)), 2), round(float(hi + 0.25 * (hi - lo)), 2)])
    return dict(side=out[0], up=out[1], top=round(1.2 * far[i], 1))


data = [dict(name=f"{loc[i]} (test recording {i})", **limits(i),
             photo=[f"#{r:02x}{g:02x}{b:02x}" for r, g, b in photos[i][::s, ::s].reshape(-1, 3)] if photos else [],
             views=[dict(title=n, d=[round(float(m), 2) for m in d[::s, ::s].ravel()], **({} if q is None else dict(s=[int(100 * v) for v in q[::s, ::s].ravel()])))
                    for (n, d), q in zip(shapes[i], trust[i])]) for i in rooms]
page = """<!doctype html><html><head><meta charset="utf-8"><title>Echo to depth in 3D</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head><body style="font-family:sans-serif;margin:24px">
<h2>PLACE: true depth against depth from echoes</h2>
<p>One random test recording per room. Drag to rotate (all views turn together), scroll to zoom. WHO. COLOURS Points far beyond the end of the room are left out. Assumes a field of view of HFOV degrees, so use it for looking, not for measuring.
Data: Brunetto et al., CC BY-SA 4.0.</p>
<p>Room: <select id="room"></select> Colours: <select id="paint">PAINT<option value="far">by distance</option></select>SURE</p>
<div id="view" style="height:600px"></div>
<script>
const rooms = DATA, H = ROWS, W = COLS, F = FOCAL;  // F: focal length in grid steps
const el = id => document.getElementById(id);
let camera = {eye: {x: 0.75, y: -1.55, z: 0.65}}, busy = false;
function surface(v) {
  const cut = el('sure') ? +el('sure').value : 0, d = v.s ? v.d.map((m, n) => v.s[n] >= cut ? m : 0) : v.d;  // points the model is less sure about are left out
  const x = [], up = [], i = [], j = [], k = [];
  d.forEach((m, n) => { const c = n % W, r = (n - c) / W; x.push((c - W / 2 + 0.5) * m / F); up.push((H / 2 - 0.5 - r) * m / F); });
  const add = (a, b, c) => {  // no surface where the distance jumps
    const lo = Math.min(d[a], d[b], d[c]), hi = Math.max(d[a], d[b], d[c]);
    if (lo > 0 && hi < 1.2 * lo) { i.push(a); j.push(b); k.push(c); }
  };
  for (let r = 0; r + 1 < H; r++) for (let c = 0; c + 1 < W; c++) { const n = r * W + c; add(n, n + W, n + 1); add(n + W + 1, n + 1, n + W); }
  return {type: 'mesh3d', x, y: d, z: up, i, j, k, hoverinfo: 'skip', showscale: false, lighting: {ambient: 1, diffuse: 0, specular: 0, fresnel: 0}};
}
function draw() {
  const room = rooms[el('room').value], n = room.views.length, layout = {margin: {l: 0, r: 0, t: 40, b: 0}, annotations: []};
  const traces = room.views.map((v, c) => {
    const scene = 'scene' + (c ? c + 1 : ''), t = surface(v);
    layout[scene] = {domain: {x: [c / n, (c + 1) / n]}, camera, aspectmode: 'data', xaxis: {title: {text: 'left / right (m)'}, range: room.side},
      yaxis: {title: {text: 'distance (m)'}, range: [0, room.top]}, zaxis: {title: {text: 'height (m)'}, range: room.up}};
    layout.annotations.push({text: v.title, font: {size: 16}, x: (c + 0.5) / n, xanchor: 'center', y: 1, yanchor: 'bottom', xref: 'paper', yref: 'paper', showarrow: false});
    if (el('paint').value === 'photo') t.vertexcolor = room.photo;
    else Object.assign(t, {intensity: v.d.map(m => Math.log2(Math.max(m, 0.1))), colorscale: 'Viridis', cmin: -1, cmax: Math.log2(room.top)});
    return Object.assign(t, {scene});
  });
  return Plotly.newPlot('view', traces, layout, {displaylogo: false, responsive: true}).then(() => el('view').on('plotly_relayout', e => {
    const key = Object.keys(e).find(name => name.endsWith('.camera'));
    if (!key || busy) return;
    busy = true; camera = e[key];
    const all = {}; room.views.forEach((v, c) => all['scene' + (c ? c + 1 : '') + '.camera'] = camera);
    Plotly.relayout('view', all).then(() => busy = false);
  }));
}
rooms.forEach((r, n) => el('room').add(new Option(r.name, n)));
el('room').onchange = el('paint').onchange = draw;
if (el('sure')) el('sure').onchange = draw;
draw();
</script></body></html>"""
h, w = U[::s, ::s].shape
for key, value in dict(PLACE=PLACE, WHO=who, COLOURS="The colours come from the camera photo, only the shape comes from the echoes." if photos else "The colours show the distance.",
                       SURE="" if sure is None else f' Echoes: <select id="sure"><option value="0">all points</option><option value="{100 * cuts[1]:.0f}">only the half it is surer about</option>'
                       f'<option value="{100 * cuts[2]:.0f}">only the surest quarter</option></select>',
                       PAINT='<option value="photo">from the photo</option>' if photos else "", HFOV=f"{a.hfov:.0f}", DATA=json.dumps(data, separators=(",", ":")), ROWS=h, COLS=w, FOCAL=round(f / s, 3)).items():
    page = page.replace(key, str(value), 1)
with open(os.path.join(a.out, stem + "_3d.html"), "w") as fh:
    fh.write(page)
print(f"saved {stem}_3d.html")
