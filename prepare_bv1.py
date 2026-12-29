"""Download BatVision V1 one recording session at a time and keep a small copy that fits on Kaggle.

Why: BV1 is 223 GB, almost all of it full-size depth maps (3.5 MB each) and camera photos (0.7 MB each).
Our model shrinks every depth map to 256 x 256 anyway, so we do that shrink once, here, and throw away
the big originals and the photos. The result loads with the authors' BatvisionV1Dataset unchanged.

What is kept, for every row of train/val/test.csv:
  * depth  : same file name, 256 x 256, float16, millimetres. Cleaned exactly as the authors' loader does
             (NaN to 0, negatives to 0), clipped at 12 m (the authors' BV1 setting), then shrunk with the same bilinear resize.
             With --shrink nearest every small pixel is one pixel of the big map instead of a blend of several. Next to a hole (0 = no
             reading) a blend is a distance that is not there. Published scores were most likely measured without that (probes_bv2.py).
  * audio  : the left and right .npy files, unchanged.
  * photos : only with --photos, for a teacher that sees: the photo that belongs to a depth map, 256 x 144, as a small jpg next to it
             (name of the depth file, _photo.jpg instead of _meas.npy). The csv files don't name the photos, so the first folder prints what
             lies next to a depth map. If there is nothing, the run goes on without photos.

Data and code: Brunetto et al., BatVision dataset (CC BY-SA 4.0), https://github.com/AmandineBtto/Batvision-Dataset

Examples (Kaggle CPU notebook, no GPU needed):
  python prepare_bv1.py --check 2          # read the csv files and process only 2 folders, then stop
  python prepare_bv1.py                    # everything; safe to re-run, finished folders are skipped
  python prepare_bv1.py --shrink nearest --photos --out /kaggle/working/BatvisionV1_sharp
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import zipfile
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--share", default="https://cloud.minesparis.psl.eu/index.php/s/qurl3oySgTmT85M")
p.add_argument("--root", default="BatvisionV1", help="folder of BV1 inside the share")
p.add_argument("--out", default="/kaggle/working/BatvisionV1_small")
p.add_argument("--tmp", default="/tmp/bv1_dl")
p.add_argument("--check", type=int, default=0, help="process only this many folders, print details, stop")
p.add_argument("--size", type=int, default=256)
p.add_argument("--max_mm", type=float, default=12000.0, help="clip before shrinking; 12 m is the authors BV1 setting")
p.add_argument("--shrink", default="blend", choices=["blend", "nearest"], help="how the big maps are made smaller")
p.add_argument("--photos", action="store_true", help="also keep the camera photos, 256 x 144 pixels, jpg")
a = p.parse_args()

SPLITS = ["train.csv", "val.csv", "test.csv"]


def url(parent, name):
    """Download address of one file or folder in the share (folders arrive as a zip)."""
    path = "/" + "/".join(x for x in [a.root, parent] if x)
    return f"{a.share}/download?path={urllib.parse.quote(path, safe='')}&files={urllib.parse.quote(name, safe='')}"


def fetch(parent, name, dest, tries=4):
    for k in range(tries):
        r = subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", dest, url(parent, name)])
        if r.returncode == 0 and os.path.getsize(dest) > 0:
            return
        print(f"  download failed ({name}), try {k + 1} of {tries}", flush=True)
        time.sleep(20 * (k + 1))
    raise RuntimeError(f"could not download {parent}/{name}")


def shrink(src, dst):
    d = np.load(src).astype(np.float32)
    d = np.nan_to_num(d)  # same as the authors: NaN to 0, +inf to a huge number (clipped below), -inf to a huge negative (set to 0 below)
    d[d < 0] = 0
    d[d > a.max_mm] = a.max_mm
    t = torch.from_numpy(d)[None, None]
    if a.shrink == "nearest":
        small = F.interpolate(t, size=(a.size, a.size), mode="nearest")[0, 0]
    else:
        small = F.interpolate(t, size=(a.size, a.size), mode="bilinear", align_corners=False, antialias=True)[0, 0]
    np.save(dst, small.numpy().astype(np.float16))


def photos_of(names):
    """For every depth file of a folder the photo with the same number: for 12_meas.npy that is 12.png or 12_left.png, not 120.png. The left camera if there are two."""
    number = lambda n: (re.findall(r"\d+", n) or [""])[-1]
    pictures = {}
    for n in sorted(names):
        if n.lower().endswith((".png", ".jpg", ".jpeg")):
            k = number(os.path.splitext(n)[0])
            if k not in pictures or ("left" in n.lower() and "left" not in pictures[k].lower()):
                pictures[k] = n
    return {d: pictures[number(d[:-len("_meas.npy")])] for d in names if d.endswith("_meas.npy") and number(d[:-len("_meas.npy")]) in pictures}


def keep_photo(data, dst):
    from PIL import Image
    Image.open(io.BytesIO(data)).convert("RGB").resize((256, 144), Image.BILINEAR, reducing_gap=3).save(dst, quality=88)


# 1. the three csv files: they list every sample and where its files are
os.makedirs(a.out, exist_ok=True)
os.makedirs(a.tmp, exist_ok=True)
tables = {}
for s in SPLITS:
    dst = os.path.join(a.out, s)
    if not os.path.exists(dst):
        fetch("", s, dst)
    tables[s] = pd.read_csv(dst)
allrows = pd.concat(tables.values())
cols = ["depth path", "audio path left", "audio path right"]
print("rows:", {s: len(t) for s, t in tables.items()}, "columns:", list(allrows.columns), flush=True)
print(allrows[cols].head(2).to_string(), flush=True)

# 2. group the needed files by the folder that holds them
need = OrderedDict()
for c in cols:
    for rel in allrows[c].astype(str):
        need.setdefault(os.path.dirname(rel), set()).add(os.path.basename(rel))
folders = list(need)
print(f"folders to fetch: {len(folders)}, files needed: {sum(len(v) for v in need.values())}", flush=True)
if a.check:
    folders = folders[:a.check]

# 3. one folder at a time: download zip, keep only needed files (depth shrunk), delete the rest
t_all, missing, told, all_photos = time.time(), 0, "", 0
for i, folder in enumerate(folders, 1):
    done_flag = os.path.join(a.out, folder, ".done")
    if os.path.exists(done_flag):
        continue
    t0 = time.time()
    parent, name = os.path.split(folder)
    z = os.path.join(a.tmp, "f.zip")
    fetch(parent, name, z)
    mb = os.path.getsize(z) / 1e6
    os.makedirs(os.path.join(a.out, folder), exist_ok=True)
    wanted, found = need[folder], set()
    photos = 0
    with zipfile.ZipFile(z) as zf:
        if a.photos:
            inside = {os.path.basename(v.filename): v for v in zf.infolist() if not v.is_dir()}
            pairs = photos_of(list(inside))
            depths = [n for n in wanted if n.endswith("_meas.npy")]
            if depths and not told:
                told = sorted(depths)[0]
                print(f"next to {told} in {folder}: {[n for n in sorted(inside) if n[:3] == told[:3]][:6]} of {len(inside)} files, photo: {pairs.get(told, 'none')}", flush=True)
            for d in depths:
                if d in pairs:
                    keep_photo(zf.read(inside[pairs[d]]), os.path.join(a.out, folder, d.replace("_meas.npy", "_photo.jpg")))
                    photos += 1
        for info in zf.infolist():
            base = os.path.basename(info.filename)
            if base not in wanted or base in found:
                continue
            src = zf.extract(info, a.tmp)
            dst = os.path.join(a.out, folder, base)
            if base.endswith("_meas.npy"):
                shrink(src, dst)
            else:
                shutil.copyfile(src, dst)
            os.remove(src)
            found.add(base)
    os.remove(z)
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp, exist_ok=True)
    lost = len(wanted - found)
    missing += lost
    all_photos += photos
    open(done_flag, "w").close()
    out_mb = sum(os.path.getsize(os.path.join(a.out, folder, f)) for f in found) / 1e6
    print(f"[{i}/{len(folders)}] {folder}: zip {mb:.0f} MB -> kept {len(found)} files, {out_mb:.1f} MB, "
          f"missing {lost}, " + (f"{photos} photos, " if a.photos else "") + f"{time.time() - t0:.0f}s, total {(time.time() - t_all) / 60:.1f} min", flush=True)

total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(a.out) for f in fs) / 1e9
print(f"finished {len(folders)} folders, missing files {missing}, " + (f"{all_photos} photos, " if a.photos else "") + f"output {total:.2f} GB", flush=True)
