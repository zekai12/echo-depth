"""Turn what the gallery shows into numbers, over ALL Paris (BatVision V2) test samples.

Uses saved test predictions (train_bv2.py --save_preds); several runs are averaged (ensemble).
Every number is shown next to the no-audio dummy (median training depth map), so we can tell
what comes from the echoes and what comes from knowing typical rooms.

  1. edges vs flat: error on pixels near depth edges (object outlines) vs on flat surfaces
  2. sharpness: the echo map is as sharp as the true map blurred by a Gaussian of sigma s pixels
  3. open space direction: which third of the view (left, centre, right) is deepest
  4. room size: median depth of each scene, true vs predicted

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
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
from scipy import ndimage  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--expect_d1", type=float, default=0.0, help="stop if the ensemble test d1 differs (sample order check)")
p.add_argument("--edge_m", type=float, default=0.5, help="a depth jump above this many metres between neighbours counts as an edge")
p.add_argument("--edge_px", type=int, default=3, help="pixels within this distance of a jump count as edge pixels")
a = p.parse_args()


def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402

MAX_D = 30.0
os.makedirs(a.out, exist_ok=True)
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))
test = BatvisionV2Dataset(cfg, "test.csv")
inst = test.instances.reset_index(drop=True)
loc = inst["depth path"].str.split("/").str[0].values
pred = np.mean([np.load(os.path.join(r, "test_preds.npy")).astype(np.float32) for r in a.runs], axis=0)[:, 0] * MAX_D
assert len(pred) == len(inst), "prediction count does not match the test set"
gt = np.stack([test[i][1][0].numpy() for i in range(len(inst))]) * MAX_D
N = len(gt)

d1 = np.mean([compute_errors(gt[i], pred[i])[2] for i in range(N)])
print(f"ensemble of {len(a.runs)} runs, {N} test samples: d1 {d1:.3f}")
if a.expect_d1:
    assert abs(d1 - a.expect_d1) < 0.002, f"d1 {d1:.3f} differs from expected {a.expect_d1}: sample order mismatch, stopping"
    print("sample order check passed")

# no-audio dummy: median training depth per pixel (same as train_bv2.py)
train = BatvisionV2Dataset(cfg, "train.csv")
tm = np.stack([train[i][1][0].numpy() for i in range(len(train))]) * MAX_D
tm = np.where(tm > 0, tm, np.nan)
dummy = np.nan_to_num(np.nanmedian(tm, axis=0), nan=np.nanmedian(tm))
del tm
models = {"echo model": pred, "dummy (no audio)": np.broadcast_to(dummy, gt.shape)}
rows = []


def d1_of(g, q):
    t = np.maximum(g / np.maximum(q, 1e-6), q / g)
    return float((t < 1.25).mean())


# ---- 1. edges vs flat ----
edge_frac = []
res = {k: {"edge": [[], []], "flat": [[], []]} for k in models}
for i in range(N):
    g = gt[i]
    v = g > 0
    jump = np.zeros_like(v)
    dx = np.abs(np.diff(g, axis=1)) > a.edge_m
    dy = np.abs(np.diff(g, axis=0)) > a.edge_m
    vx = v[:, 1:] & v[:, :-1]
    vy = v[1:, :] & v[:-1, :]
    jump[:, 1:] |= dx & vx
    jump[:, :-1] |= dx & vx
    jump[1:, :] |= dy & vy
    jump[:-1, :] |= dy & vy
    near = ndimage.binary_dilation(jump, iterations=a.edge_px) & v
    flat = v & ~near
    edge_frac.append(near.sum() / max(v.sum(), 1))
    for k, P in models.items():
        q = P[i]
        for name, m in (("edge", near), ("flat", flat)):
            if m.sum() > 0:
                res[k][name][0].append(np.abs(q[m] - g[m]).mean())
                res[k][name][1].append(d1_of(g[m], q[m]))
for k in models:
    for name in ("edge", "flat"):
        rows.append(dict(test="1 edges vs flat", model=k, part=name, value="mean abs error (m)",
                         number=np.mean(res[k][name][0])))
        rows.append(dict(test="1 edges vs flat", model=k, part=name, value="d1", number=np.mean(res[k][name][1])))
rows.append(dict(test="1 edges vs flat", model="(data)", part="edge", value="share of valid pixels", number=np.mean(edge_frac)))


# ---- 2. sharpness ----
def filled(g):
    v = g > 0
    if v.all() or not v.any():
        return g
    idx = ndimage.distance_transform_edt(~v, return_distances=False, return_indices=True)
    return g[tuple(idx)]


def grad_energy(x, m):
    gy, gx = np.gradient(x)
    return float(np.sqrt(gx ** 2 + gy ** 2)[m].mean())


sigmas = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48]
ge_true = {s: [] for s in sigmas}
ge_pred = []
for i in range(N):
    v = gt[i] > 0
    if v.sum() < 100:
        continue
    f = filled(gt[i])
    for s in sigmas:
        ge_true[s].append(grad_energy(ndimage.gaussian_filter(f, s) if s else f, v))
    ge_pred.append(grad_energy(pred[i], v))
curve = np.array([np.mean(ge_true[s]) for s in sigmas])
gp = np.mean(ge_pred)
s_eq = float(np.interp(gp, curve[::-1], np.array(sigmas, float)[::-1]))  # curve falls with sigma
rows.append(dict(test="2 sharpness", model="true depth", part="all", value="mean gradient (m/pixel)", number=curve[0]))
rows.append(dict(test="2 sharpness", model="echo model", part="all", value="mean gradient (m/pixel)", number=gp))
rows.append(dict(test="2 sharpness", model="echo model", part="all", value="as sharp as true blurred by sigma (pixels of 256)", number=s_eq))


# ---- 3. open space direction ----
def thirds(d, m):
    out = []
    for c in range(3):
        sl = slice(c * 256 // 3, (c + 1) * 256 // 3)
        mm = m[:, sl]
        out.append(d[:, sl][mm].mean() if mm.sum() else np.nan)
    return np.array(out)


true_dir, clear = [], []
pred_dir = {k: [] for k in models}
for i in range(N):
    v = gt[i] > 0
    t = thirds(gt[i], v)
    if np.isnan(t).any():
        continue
    true_dir.append(int(np.argmax(t)))
    srt = np.sort(t)
    clear.append(srt[-1] > 1.25 * srt[-2])
    for k, P in models.items():
        pred_dir[k].append(int(np.argmax(thirds(P[i], v))))
true_dir, clear = np.array(true_dir), np.array(clear)
majority = np.bincount(true_dir, minlength=3).max() / len(true_dir)
for k in models:
    pd_ = np.array(pred_dir[k])
    rows.append(dict(test="3 open space direction", model=k, part="all scenes", value="accuracy (3 choices)", number=(pd_ == true_dir).mean()))
    rows.append(dict(test="3 open space direction", model=k, part="clear scenes", value="accuracy (3 choices)", number=(pd_ == true_dir)[clear].mean()))
rows.append(dict(test="3 open space direction", model="(always guess most common)", part="all scenes", value="accuracy (3 choices)", number=majority))
rows.append(dict(test="3 open space direction", model="(data)", part="clear scenes", value="share of scenes", number=clear.mean()))
share = np.bincount(true_dir, minlength=3) / len(true_dir)
print(f"true deepest third: left {share[0]:.2f}, centre {share[1]:.2f}, right {share[2]:.2f}")

# ---- 4. room size (median depth per scene) ----
tm_, pm_, dm_ = [], [], []
for i in range(N):
    v = gt[i] > 0
    if v.sum() < 100:
        continue
    tm_.append(np.median(gt[i][v]))
    pm_.append(np.median(pred[i][v]))
    dm_.append(np.median(dummy[v]))
tm_, pm_, dm_ = map(np.array, (tm_, pm_, dm_))
for k, q in (("echo model", pm_), ("dummy (no audio)", dm_)):
    rows.append(dict(test="4 room size", model=k, part="median depth", value="mean abs error (m)", number=np.abs(q - tm_).mean()))
    rows.append(dict(test="4 room size", model=k, part="median depth", value="within 25% of true", number=(np.maximum(q / tm_, tm_ / q) < 1.25).mean()))
    rows.append(dict(test="4 room size", model=k, part="median depth", value="Pearson r", number=pearsonr(q, tm_)[0] if q.std() > 0 else np.nan))
    rows.append(dict(test="4 room size", model=k, part="median depth", value="Spearman r", number=spearmanr(q, tm_)[0] if q.std() > 0 else np.nan))

table = pd.DataFrame(rows)
table["number"] = table["number"].round(3)
pd.set_option("display.width", 200)
print(table.to_string(index=False))
table.to_csv(os.path.join(a.out, "analysis.csv"), index=False)

# per location: room size error and direction accuracy for the echo model
per = pd.DataFrame(dict(loc=[loc[i] for i in range(N) if (gt[i] > 0).sum() >= 100], true=tm_, echo=pm_, dummy=dm_))
per["echo_err"] = (per.echo - per.true).abs()
per["dummy_err"] = (per.dummy - per.true).abs()
print("\nroom size mean abs error (m) by location:")
print(per.groupby("loc")[["true", "echo_err", "dummy_err"]].mean().round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(tm_, pm_, s=6, alpha=0.5, label="echo model")
ax[0].scatter(tm_, dm_, s=6, alpha=0.3, label="dummy (no audio)")
lim = [0, max(tm_.max(), pm_.max()) * 1.05]
ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("true median depth of scene (m)")
ax[0].set_ylabel("predicted median depth (m)")
ax[0].set_title("4. room size")
ax[0].legend()
ax[1].plot(sigmas, curve, "o-", label="true depth blurred by sigma")
ax[1].axhline(gp, color="C1", label=f"echo model (= sigma {s_eq:.1f} px)")
ax[1].set_xlabel("Gaussian blur sigma (pixels of 256)")
ax[1].set_ylabel("mean depth gradient (m/pixel)")
ax[1].set_title("2. sharpness")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(a.out, "analysis.png"), dpi=100)
print("saved analysis.csv and analysis.png")
