"""A floor plan by ear. A network that was trained with --outline first decides which walls are there, all around the robot, before it draws its picture.
This script draws these walls from above.

  python plan_bv2.py --authors_code CODE --data ROOMS --run RUN --out DIR       RUN: made by train_bv2.py --outline K --save_preds

Left what the depth camera sees, then the answer from the echoes, right the same place from above:
  blue       the walls the network believes in, darker = surer
  dark dots  what the depth camera sees at the height of the robot. The network never gets this, the dots are only there to compare
  light grey the part that the camera can see. Walls elsewhere were never checked by a camera, not even in training
The recordings are picked at random (seed 0), one from each of --n walks or places.

Data and loader: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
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
import torchaudio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--run", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=6)
p.add_argument("--max_depth", type=float, default=12.0)
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--tilt", type=float, default=None, help="the depth camera looks up by so many degrees (below 0 = down). Without it: what the run found out itself")
a = p.parse_args()
if a.tilt is None:
    f = os.path.join(a.run, "settings.json")
    a.tilt = float(json.load(open(f)).get("tilt", 0)) if os.path.exists(f) else 0.0


def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from odds import decide_cpu, unpack  # noqa: E402

cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize", depth_norm=True, images_size=256, max_depth=a.max_depth))
test = BatvisionV2Dataset(cfg, "test.csv")
rows = test.instances.reset_index(drop=True)
place = rows["depth path"].str.split("/").str[0]
if place.nunique() == 1 and "time" in rows:  # one building: the walks of the robot
    place = "walk " + (pd.to_numeric(rows["time"]) // 1e6 + 1).astype(int).astype(str)
rng = np.random.default_rng(0)
names = sorted(place.unique())
names = sorted(rng.choice(names, min(a.n, len(names)), replace=False))
pick = [int(rng.choice(np.flatnonzero(place.values == k))) for k in names]

walls = np.load(os.path.join(a.run, "test_walls.npy")).astype(np.float32)                 # (recordings, 24 directions + floor + ceiling, distances)
assert len(walls) == len(rows), "test_walls.npy belongs to another test set"
f = os.path.join(a.run, "test_odds_mirror.npy")
odds = np.load(f, mmap_mode="r") if os.path.exists(f) else np.load(gzip.open(f + ".gz"))
A, S = walls.shape[1] - 2, walls.shape[2]
turn = 2 * math.pi * np.arange(A) / A                                                     # 0 = ahead, then to the right
dist = 0.25 * (1.1 * a.max_depth / 0.25) ** ((np.arange(S) + 0.5) / S)                    # the same steps as in Outline (echo_model.py)
tx, ty = (math.tan(math.radians(float(v) / 2)) for v in a.view.split(","))

INK, SOFT, BLUE = "#191919", "#666666", "#257de0"
plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT})
fig, ax = plt.subplots(len(pick), 3, figsize=(12.5, 3.35 * len(pick) + 1.1), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1.35, 1]), squeeze=False)
for r, (i, name) in enumerate(zip(pick, names)):
    true = test[i][1][0].numpy() * a.max_depth
    guess = decide_cpu(unpack(np.asarray(odds[i:i + 1]), "cpu"), a.max_depth)[0, 0].numpy()
    ok = true > 0
    clean = torch.nn.functional.max_pool2d(torch.from_numpy(~ok).float()[None, None], 5, 1, 2)[0, 0].numpy() == 0  # next to a hole the small maps mix distance and hole
    right = (np.maximum(guess / np.maximum(true, 1e-6), true / guess) < 1.25)[ok].mean()
    for c, (m, title) in enumerate(((np.where(ok, true, np.nan), f"{name}: depth camera"), (guess, f"from two ears: {right:.0%} right"))):
        im = ax[r, c].imshow(np.minimum(m, 8), cmap="Blues_r", vmin=0.3, vmax=8, aspect=ty / tx)
        ax[r, c].set_xticks([]), ax[r, c].set_yticks([]), ax[r, c].set_title(title, fontsize=11, loc="left"), ax[r, c].set_facecolor("#dedbd2")
        for q in ax[r, c].spines.values():
            q.set_visible(False)
    b = ax[r, 2]
    level = np.abs(((np.arange(256) + 0.5) / 128 - 1) * ty - math.tan(math.radians(a.tilt))) < 0.12                          # the rows of the picture at the height of the robot
    z = true[level]
    x = z * ((np.arange(256) + 0.5) / 128 - 1)[None] * tx
    seen = clean[level] & (z < 0.99 * a.max_depth)
    R = float(np.clip(np.percentile(z[seen], 95) + 1, 3.5, a.max_depth)) if seen.any() else a.max_depth
    b.fill([0, -tx * R, tx * R], [0, R, R], color="#efefec", lw=0, zorder=0)
    b.plot(x[seen][::7], z[seen][::7], ".", color=INK, ms=2, zorder=2)
    sure = walls[i, :A]
    for k in np.argsort(-sure, axis=None)[:60]:
        t, d = turn[k // S], dist[k % S]
        if sure.flat[k] < 0.05:
            break
        half = 0.3 * max(1, d)
        b.plot([d * math.sin(t) - half * math.cos(t), d * math.sin(t) + half * math.cos(t)], [d * math.cos(t) + half * math.sin(t), d * math.cos(t) - half * math.sin(t)],
               color=BLUE, lw=3, alpha=float(np.clip(sure.flat[k], 0.1, 1)), solid_capstyle="butt", zorder=3)
    b.plot(0, 0, marker="^", ms=10, color=INK, zorder=4)
    b.set_xlim(-R, R), b.set_ylim(-R, R), b.set_aspect("equal"), b.tick_params(length=0)
    b.set_title("from above", fontsize=11, loc="left")
    b.xaxis.set_major_formatter(lambda v, _: f"{v:g} m"), b.yaxis.set_major_formatter(lambda v, _: f"{v:g} m")
    for q in b.spines.values():
        q.set_color("#d5d4cf")
fig.colorbar(im, ax=ax[:, :2], location="bottom", shrink=0.45, aspect=40, label="distance in metres (8 = 8 m or more, sand = no reading)").outline.set_visible(False)
fig.suptitle("A floor plan by ear. Blue: walls the network believes in, darker = surer. Dots: what the depth camera sees at the height\nof the robot, only to compare. Recordings picked at random from places the network never heard.", fontsize=11.5, x=0.01, ha="left")
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, "plan.png"), dpi=110, facecolor="white")
print("saved plan.png,", len(pick), "recordings:", ", ".join(names))
