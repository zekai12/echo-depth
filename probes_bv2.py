"""Test-time probes on trained BV2 models: no retraining, only scoring.

Model, data loader and metrics come from the authors' code (CC BY-SA 4.0):
https://github.com/AmandineBtto/Batvision-Dataset

Probes
  1. scoring fix   : true depth resized WITHOUT blending (nearest pixel), so no fake few-cm depths
  2. swap ears     : left and right audio swapped. Does the predicted room flip left to right?
  3. remove bands  : one frequency band of the spectrogram set to zero. Which frequencies matter?
  4. by distance   : error for near, mid and far pixels
  5. by location   : d1 in each of the 7 locations

Example (Kaggle cell, prefix with !):
  python echo-depth/probes_bv2.py --runs runs/stage6/both_s0 runs/stage6/left_s0 runs/stage6/right_s0 --out probes
"""
import argparse
import json
import os
import sys
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--authors_code", default="/kaggle/working/Batvision-Dataset/UNetSoundOnly")
p.add_argument("--data", default="/kaggle/working/data/BatvisionV2")
p.add_argument("--runs", nargs="+", required=True, help="run folders that contain best.pt and settings.json")
p.add_argument("--out", default="/kaggle/working/probes")
p.add_argument("--batch_size", type=int, default=32)
a = p.parse_args()
warnings.filterwarnings("ignore")


def _sf_load(path):  # same values as torchaudio.load, without the extra package
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from models.unetbaseline_model import define_G  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402

MAX_D = 30.0
SR = 44100
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)


def nearest_depth(df):
    """True depth in metres, clipped at 30 m, shrunk to 256 x 256 by nearest pixel (no blending)."""
    maps = []
    for _, r in df.iterrows():
        d = np.load(os.path.join(a.data, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
        d[d > MAX_D] = MAX_D
        t = torch.from_numpy(d)[None, None]
        maps.append(F.interpolate(t, size=(256, 256), mode="nearest")[0, 0].numpy())
    return np.stack(maps)


print("loading test set ...", flush=True)
test_set = BatvisionV2Dataset(cfg, "test.csv")
loc = test_set.instances["audio path"].str.split("/").str[0].values
specs, gt_authors = [], []
for i in range(len(test_set)):
    s, g = test_set[i]
    specs.append(s.numpy()); gt_authors.append(g[0].numpy() * MAX_D)
specs = np.stack(specs).astype(np.float32)          # (N, 2, 256, 256)
gt_authors = np.stack(gt_authors)                    # authors' scoring: blended resize, metres
gt_near = nearest_depth(test_set.instances)          # fixed scoring: nearest resize, metres
print("loading training depth for the dummy ...", flush=True)
train_near = nearest_depth(BatvisionV2Dataset(cfg, "train.csv").instances)
train_auth = []
for _, r in BatvisionV2Dataset(cfg, "train.csv").instances.iterrows():
    d = np.load(os.path.join(a.data, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
    d[d > MAX_D] = MAX_D
    t = torch.from_numpy(d)[None, None]
    train_auth.append(F.interpolate(t, size=(256, 256), mode="bilinear", antialias=True)[0, 0].numpy())
train_auth = np.stack(train_auth)


def median_map(maps):
    v = np.where(maps > 0, maps, np.nan)
    return np.nan_to_num(np.nanmedian(v, axis=0), nan=np.nanmedian(v))


dummy_auth = median_map(train_auth)
dummy_near = median_map(train_near)
del train_auth, train_near


def score(pred, gt):
    """Authors' metrics per image, then averaged. pred and gt in metres, shape (N, 256, 256)."""
    m = np.array([compute_errors(gt[i], pred[i]) for i in range(len(gt))]).mean(0)
    return dict(rmse=m[1], rel=m[0], log10=m[5], d1=m[2], d2=m[3], d3=m[4])


def predict(net, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.batch_size):
            out.append(net(torch.from_numpy(x[i:i + a.batch_size]).to(device)).cpu().numpy()[:, 0])
    return np.concatenate(out) * MAX_D


def band_rows(lo_hz, hi_hz):
    """Spectrogram rows (after resize to 256) covering lo_hz to hi_hz. Row r is about r * 22050 / 255 Hz."""
    hz = np.arange(256) * (SR / 2) / 255
    return np.flatnonzero((hz >= lo_hz) & (hz < hi_hz))


BANDS = [("0-1 kHz", 0, 1000), ("1-4 kHz", 1000, 4000), ("4-8 kHz", 4000, 8000), ("8-22 kHz", 8000, 22051)]
DIST_BINS = [(0, 2), (2, 4), (4, 8), (8, 15), (15, 30.01)]

rows, dist_rows, loc_rows = [], [], []
rows.append(dict(model="dummy", probe="normal, authors' scoring", **score(np.repeat(dummy_auth[None], len(gt_authors), 0), gt_authors)))
dummy_pred_near = np.repeat(dummy_near[None], len(gt_near), 0)
rows.append(dict(model="dummy", probe="normal, fixed scoring", **score(dummy_pred_near, gt_near)))

example = None
for run in a.runs:
    st = json.load(open(os.path.join(run, "settings.json")))
    ch = st["channels"]
    pick = {"both": [0, 1], "left": [0], "right": [1]}[ch]
    name = f"{ch} s{st['seed']}"
    net = define_G(cfg, input_nc=len(pick), output_nc=1, ngf=64, netG="unet_256", norm="batch",
                   use_dropout=False, init_type="normal", init_gain=0.02, gpu_ids=[])
    bk = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    net.load_state_dict(bk["model"]); net.to(device).eval()
    x = specs[:, pick]
    pred = predict(net, x)
    rows.append(dict(model=name, probe="normal, authors' scoring", **score(pred, gt_authors)))
    rows.append(dict(model=name, probe="normal, fixed scoring", **score(pred, gt_near)))

    if ch == "both":
        sw = predict(net, specs[:, [1, 0]])
        rows.append(dict(model=name, probe="ears swapped", **score(sw, gt_near)))
        rows.append(dict(model=name, probe="ears swapped, vs mirrored truth", **score(sw, gt_near[:, :, ::-1].copy())))
        # how much does the swapped prediction look like the normal prediction mirrored, vs unmirrored?
        def corr(u, v):
            u = u.reshape(len(u), -1) - u.reshape(len(u), -1).mean(1, keepdims=True)
            v = v.reshape(len(v), -1) - v.reshape(len(v), -1).mean(1, keepdims=True)
            return float(np.mean((u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1) + 1e-12)))
        rows.append(dict(model=name, probe="swap: similarity to normal prediction", rmse=corr(sw, pred)))
        rows.append(dict(model=name, probe="swap: similarity to MIRRORED normal prediction", rmse=corr(sw, pred[:, :, ::-1])))
        if example is None:
            example = (pred, sw)

    for label, lo, hi in BANDS:
        xb = x.copy()
        xb[:, :, band_rows(lo, hi), :] = 0
        rows.append(dict(model=name, probe=f"band removed: {label}", **score(predict(net, xb), gt_near)))

    for lo, hi in DIST_BINS:
        m = (gt_near > 0) & (gt_near >= lo) & (gt_near < hi)
        for who, pr in [(name, pred), ("dummy", dummy_pred_near)]:
            ratio = np.maximum(gt_near[m] / pr[m], pr[m] / gt_near[m])
            dist_rows.append(dict(model=who, true_depth=f"{lo}-{int(hi)} m", pixels=int(m.sum()),
                                  mean_abs_error_m=float(np.abs(pr[m] - gt_near[m]).mean()), d1=float((ratio < 1.25).mean())))

    for L in sorted(set(loc)):
        k = loc == L
        loc_rows.append(dict(model=name, location=L, n=int(k.sum()), d1=score(pred[k], gt_near[k])["d1"],
                             dummy_d1=score(dummy_pred_near[k], gt_near[k])["d1"]))
    print("done:", name, flush=True)

res = pd.DataFrame(rows).round(3)
dist = pd.DataFrame(dist_rows).drop_duplicates(subset=["model", "true_depth"]).round(3)
locs = pd.DataFrame(loc_rows).round(3)
res.to_csv(os.path.join(a.out, "probes.csv"), index=False)
dist.to_csv(os.path.join(a.out, "by_distance.csv"), index=False)
locs.to_csv(os.path.join(a.out, "by_location.csv"), index=False)
pd.set_option("display.max_rows", 500)
print("\n=== probes ===\n" + res.to_string(index=False))
print("\n=== error by true distance (fixed scoring) ===\n" + dist.to_string(index=False))
print("\n=== d1 by location (fixed scoring) ===\n" + locs.to_string(index=False))

if example is not None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred, sw = example
    idx = np.linspace(0, len(gt_near) - 1, 4).astype(int)
    fig, ax = plt.subplots(4, 3, figsize=(10, 12))
    for r, i in enumerate(idx):
        for c, (img, title) in enumerate([(np.where(gt_near[i] > 0, gt_near[i], np.nan), f"true depth ({loc[i]})"),
                                          (pred[i], "prediction"), (sw[i], "prediction, ears swapped")]):
            ax[r, c].imshow(img, vmin=0, vmax=10); ax[r, c].set_title(title, fontsize=9); ax[r, c].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "swap_examples.png"), dpi=90)
    print("saved", os.path.join(a.out, "swap_examples.png"))
