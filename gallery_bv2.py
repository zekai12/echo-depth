"""Picture gallery: camera photo | true depth | depth heard from echoes | error, for Paris (BatVision V2) test samples.

Uses saved test predictions (train_bv2.py --save_preds) of one or more runs; several runs are averaged (ensemble).
Samples are picked at random (seed 0), 2 per location, not hand picked.
Also writes an interactive 3D view (true vs echo point cloud) as an HTML page.

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import glob
import os
import sys
from types import SimpleNamespace as NS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--per_location", type=int, default=2)
p.add_argument("--hfov", type=float, default=90.0, help="assumed horizontal field of view in degrees, for the 3D view only")
p.add_argument("--expect_d1", type=float, default=0.0, help="if set, stop when the ensemble test d1 differs (sample order check)")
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
pred = np.mean([np.load(os.path.join(r, "test_preds.npy")).astype(np.float32) for r in a.runs], axis=0)[:, 0] * MAX_D
assert len(pred) == len(inst), "prediction count does not match the test set"
gt = np.stack([test[i][1][0].numpy() for i in range(len(inst))]) * MAX_D

errs = np.array([compute_errors(gt[i], pred[i]) for i in range(len(inst))])
d1_all = errs[:, 2].mean()
print(f"ensemble of {len(a.runs)} runs, all {len(inst)} test samples: d1 {d1_all:.3f}, rmse {errs[:, 1].mean():.3f}")
if a.expect_d1:
    assert abs(d1_all - a.expect_d1) < 0.002, f"d1 {d1_all:.3f} differs from expected {a.expect_d1}: sample order mismatch, stopping"
    print("sample order check passed")

cam_cols = [c for c in inst.columns if "camera" in c.lower() or "rgb" in c.lower() or "image" in c.lower()]
print("csv columns:", list(inst.columns), "| camera columns found:", cam_cols)


def photo_path(i):
    r = inst.iloc[i]
    if len(cam_cols) >= 2:
        return os.path.join(a.data, r[cam_cols[0]], r[cam_cols[1]])
    stem = os.path.splitext(r["depth file name"])[0].replace("depth", "camera")
    loc = r["depth path"].split("/")[0]
    hits = glob.glob(os.path.join(a.data, loc, "camera", stem + ".*"))
    return hits[0] if hits else None


loc = inst["depth path"].str.split("/").str[0].values
rng = np.random.default_rng(0)
picks = []
for L in sorted(set(loc)):
    idx = np.flatnonzero(loc == L)
    picks += [int(i) for i in rng.choice(idx, min(a.per_location, len(idx)), replace=False)]

n = len(picks)
fig, ax = plt.subplots(n, 4, figsize=(16, 3.6 * n))
for row, i in enumerate(picks):
    pp = photo_path(i)
    if pp and os.path.exists(pp):
        ax[row, 0].imshow(plt.imread(pp))
    else:
        ax[row, 0].text(0.5, 0.5, "photo not found", ha="center", va="center")
    ax[row, 0].set_title(f"{loc[i]}  (test sample {i})", fontsize=9)
    m = gt[i] > 0
    vmax = max(gt[i][m].max() if m.any() else 1, 1)
    ax[row, 1].imshow(np.where(m, gt[i], np.nan), cmap="viridis", vmin=0, vmax=vmax)
    ax[row, 1].set_title("true depth (camera sensor)", fontsize=9)
    im = ax[row, 2].imshow(pred[i], cmap="viridis", vmin=0, vmax=vmax)
    ax[row, 2].set_title(f"depth heard from echoes   d1 {errs[i, 2]:.2f}", fontsize=9)
    plt.colorbar(im, ax=ax[row, 1:3], fraction=0.02, label="m")
    e = np.where(m, np.abs(pred[i] - gt[i]), np.nan)
    im2 = ax[row, 3].imshow(e, cmap="magma", vmin=0, vmax=5)
    ax[row, 3].set_title(f"error (m), RMSE {errs[i, 1]:.2f}", fontsize=9)
    plt.colorbar(im2, ax=ax[row, 3], fraction=0.046, label="m")
    for c in range(4):
        ax[row, c].axis("off")
fig.suptitle(f"BatVision V2 (Paris) test samples, 2 random per room. Echo model: ensemble of {len(a.runs)} U-Nets. "
             "Grey/blank in true depth = no sensor reading.", fontsize=11)
plt.savefig(os.path.join(a.out, "gallery.png"), dpi=80, bbox_inches="tight")
print("saved gallery.png")

# ---- interactive 3D: true vs echo point clouds, one sample per room ----
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("plotly not installed, skipping 3D view")
    sys.exit(0)

H = W = 256
f = (W / 2) / np.tan(np.radians(a.hfov / 2))
step = 4
vv, uu = np.mgrid[0:H:step, 0:W:step]


def cloud(d):
    z = d[::step, ::step]
    x = (uu - W / 2) * z / f
    y = -(vv - H / 2) * z / f
    k = z > 0
    return x[k], z[k], y[k], z[k]


first = [picks[j] for j in range(0, n, a.per_location)]
figs = []
for i in first:
    fg = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                       subplot_titles=(f"{loc[i]}: true depth", f"{loc[i]}: heard from echoes (d1 {errs[i, 2]:.2f})"))
    for c, d in ((1, gt[i]), (2, pred[i])):
        x, y, z, col = cloud(d)
        fg.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="markers",
                                  marker=dict(size=1.5, color=col, colorscale="Viridis", cmin=0, cmax=12)), row=1, col=c)
    fg.update_layout(height=500, showlegend=False, margin=dict(l=0, r=0, t=40, b=0))
    figs.append(fg.to_html(full_html=False, include_plotlyjs="cdn" if not figs else False))
html = ("<html><head><meta charset='utf-8'><title>Echo to depth: 3D view</title></head><body>"
        "<h2>BatVision V2 (Paris): true depth vs depth heard from echoes</h2>"
        f"<p>One random test sample per room. Drag to rotate. 3D shape assumes a {a.hfov:.0f} degree field of view "
        "(approximate, camera settings not used), so use it for pictures, not measurements. "
        "Data: Brunetto et al., CC BY-SA 4.0.</p>" + "".join(figs) + "</body></html>")
with open(os.path.join(a.out, "gallery_3d.html"), "w") as fh:
    fh.write(html)
print("saved gallery_3d.html")
