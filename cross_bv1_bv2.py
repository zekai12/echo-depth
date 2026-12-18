"""Cross country test: models trained on BatVision V1 (Berkeley) are scored on BatVision V2 (Paris).

No Paris data is used for training. Paris depth is clipped at 12 m (the Berkeley setting) so the
models are asked for the same range they learned. Paris audio is made to look like Berkeley audio:
  * same length: 4,410 samples (0.1 s), the length of every Berkeley clip
  * same spectrogram: the authors' BV1 settings (n_fft 512, window 64, hop 16, magnitude), resized to 256
Two calibrations use Paris AUDIO only (never Paris depth), and are reported step by step:
  * level: one global factor so the median loudness of Paris clips equals that of Berkeley clips
  * onset: one global shift so the median arrival of the direct sound lines up with Berkeley
Controls:
  * wrong audio: each Paris sample hears a clip from another Paris location (is the audio used at all?)
  * Berkeley dummy: median Berkeley training depth map (fair, uses no Paris data)
  * Paris dummy: median Paris training depth map (uses Paris depth, so a tougher reference)

Model, loader and metrics are the authors' code: Brunetto et al., IROS 2023,
https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Dataset

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--bv1_data", required=True)
p.add_argument("--bv2_data", required=True)
p.add_argument("--runs", required=True, help="folder with bv1_both_s0/best.pt and bv1_left_s0/best.pt")
p.add_argument("--out", required=True)
p.add_argument("--n_calib", type=int, default=500, help="clips per dataset used to measure level and onset")
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()

import torchaudio  # noqa: E402


def _sf_load(path):  # newer torchaudio needs an extra package for .wav; soundfile gives the same values
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV1_Dataset import BatvisionV1Dataset  # noqa: E402
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from dataloader.utils_dataset import get_transform  # noqa: E402
from models.unetbaseline_model import define_G  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402

MAX_D = 12.0
N = 4410  # replaced below by the measured Berkeley clip length
os.makedirs(a.out, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}", flush=True)
cfg1 = NS(dataset=NS(dataset_dir=a.bv1_data, audio_format="spectrogram", preprocess="resize",
                     depth_norm=True, images_size=256, max_depth=MAX_D))
cfg2 = NS(dataset=NS(dataset_dir=a.bv2_data, audio_format="spectrogram", preprocess="resize",
                     depth_norm=True, images_size=256, max_depth=MAX_D))
spec = T.Spectrogram(n_fft=512, win_length=64, hop_length=16, power=1.0)  # authors' BV1 settings
spec_tf = get_transform(cfg1, convert=False)


def bv1_wave(ds, i):
    r = ds.instances.iloc[i]
    return np.stack([np.load(os.path.join(a.bv1_data, r[c])).astype(np.float32)
                     for c in ("audio path left", "audio path right")])


def bv2_wave(ds, i):
    r = ds.instances.iloc[i]
    w, sr = sf.read(os.path.join(a.bv2_data, r["audio path"], r["audio file name"]), dtype="float32", always_2d=True)
    assert sr == 44100, sr
    return w.T


def onset(w):
    """First sample where the louder ear reaches half its peak: the direct sound."""
    env = np.abs(w).max(0)
    return int(np.argmax(env >= 0.5 * env.max()))


def rms(w):
    return float(np.sqrt((w ** 2).mean()))


class Paris(Dataset):
    """Paris depth (authors' loader, 12 m) with Paris audio cut and scaled like Berkeley audio."""
    def __init__(self, ds, shift=0, gain=1.0, perm=None):
        self.ds, self.shift, self.gain, self.perm = ds, shift, gain, perm

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        j = self.perm[i] if self.perm is not None else i
        w = bv2_wave(self.ds, j)
        if self.shift < 0:
            w = np.pad(w, ((0, 0), (-self.shift, 0)))
            w = w[:, :N]
        else:
            w = w[:, self.shift:self.shift + N]
        if w.shape[1] < N:
            w = np.pad(w, ((0, 0), (0, N - w.shape[1])))
        audio = spec_tf(spec(torch.from_numpy(np.ascontiguousarray(w * self.gain, dtype=np.float32))))
        return audio, self.ds[i][1]


# ---- Paris rows: all 3,120 (no Paris data was used in training) ----
paris_parts = [BatvisionV2Dataset(cfg2, f) for f in ("train.csv", "val.csv", "test.csv")]
paris = BatvisionV2Dataset(cfg2, "test.csv")
paris.instances = pd.concat([d.instances for d in paris_parts], ignore_index=True)
loc = paris.instances["audio path"].str.split("/").str[0].values
print(f"Paris samples: {len(paris)} in {len(set(loc))} locations", flush=True)
berk_train = BatvisionV1Dataset(cfg1, "train.csv")
berk_test = BatvisionV1Dataset(cfg1, "test.csv")

# ---- calibration from audio only ----
rng = np.random.default_rng(0)
bi = rng.choice(len(berk_test), min(a.n_calib, len(berk_test)), replace=False)
pi = rng.choice(len(paris), min(a.n_calib, len(paris)), replace=False)
bw = [bv1_wave(berk_test, i) for i in bi]
pw = [bv2_wave(paris, i) for i in pi]
N = bw[0].shape[1]
print(f"Berkeley clip shape {bw[0].shape}, Paris clip shape {pw[0].shape}; Paris clips cut to {N} samples "
      f"({N / 44.1:.1f} ms, assuming Berkeley was also recorded at 44.1 kHz)")
b_on = int(np.median([onset(w) for w in bw]))
p_on = int(np.median([onset(w) for w in pw]))
shift = p_on - b_on
b_rms = np.median([rms(w) for w in bw])
p_rms_raw = np.median([rms(w[:, :N]) for w in pw])
p_rms_shift = np.median([rms(w[:, max(shift, 0):max(shift, 0) + N]) for w in pw])
gain_raw, gain_shift = b_rms / p_rms_raw, b_rms / p_rms_shift
print(f"direct sound arrives at sample {b_on} (Berkeley) vs {p_on} (Paris): shift {shift} samples = {shift / 44.1:.2f} ms")
print(f"median loudness (RMS) Berkeley {b_rms:.4g}, Paris {p_rms_raw:.4g}: level factor {gain_raw:.3g} "
      f"(after shift {gain_shift:.3g})", flush=True)

perm = []
for i in range(len(loc)):  # wrong audio: a clip from another Paris location
    perm.append(int(rng.choice(np.flatnonzero(loc != loc[i]))))
variants = {
    "raw (first 0.1 s)": Paris(paris),
    "+ level matched": Paris(paris, gain=gain_raw),
    "+ level + onset matched": Paris(paris, shift=shift, gain=gain_shift),
    "+ level + onset, WRONG audio": Paris(paris, shift=shift, gain=gain_shift, perm=perm),
}


def metrics(errs):
    m = np.array(errs).mean(0)
    return dict(rel=m[0], rmse=m[1], d1=m[2], d2=m[3], d3=m[4], log10=m[5], mae=m[6])


def predict(net, ds, pick):
    net.eval()
    errs = []
    with torch.no_grad():
        for audio, gt in DataLoader(ds, batch_size=64, shuffle=False, num_workers=a.workers):
            pred = net(audio[:, pick].to(device)).cpu().numpy()
            gt = gt.numpy()
            for k in range(gt.shape[0]):
                errs.append(compute_errors(gt[k] * MAX_D, pred[k] * MAX_D))
    return errs


rows, per_loc = {}, {}
for ch, pick in (("both", [0, 1]), ("left", [0])):
    path = os.path.join(a.runs, f"bv1_{ch}_s0", "best.pt")
    if not os.path.exists(path):
        print(f"missing {path}, skipping {ch}")
        continue
    net = define_G(cfg1, input_nc=len(pick), output_nc=1, ngf=64, netG="unet_256", norm="batch",
                   use_dropout=False, init_type="normal", init_gain=0.02, gpu_ids=[]).to(device)
    ck = torch.load(path, map_location=device)
    net.load_state_dict(ck["model"])
    print(f"loaded {ch} (Berkeley best val epoch {ck['epoch']})", flush=True)
    for vname, ds in variants.items():
        errs = predict(net, ds, pick)
        rows[f"Berkeley U-Net ({ch}), {vname}"] = metrics(errs)
        if vname == "+ level + onset matched":
            per_loc[f"U-Net {ch}"] = pd.Series([e[2] for e in errs], index=loc).groupby(level=0).mean()
        print(f"  {vname}: d1 {rows[f'Berkeley U-Net ({ch}), {vname}']['d1']:.3f}", flush=True)


def median_map(ds, n=5000):
    idx = np.random.default_rng(0).choice(len(ds), min(n, len(ds)), replace=False)
    maps = np.stack([ds[i][1][0].numpy() for i in idx])
    valid = np.where(maps > 0, maps, np.nan)
    return np.nan_to_num(np.nanmedian(valid, axis=0), nan=np.nanmedian(valid))


gts = [paris[i][1][0].numpy() for i in range(len(paris))]
paris_train = BatvisionV2Dataset(cfg2, "train.csv")
for name, mm in (("Berkeley dummy (no Paris data)", median_map(berk_train)),
                 ("Paris dummy (uses Paris train depth)", median_map(paris_train))):
    errs = [compute_errors(g * MAX_D, mm * MAX_D) for g in gts]
    rows[name] = metrics(errs)
    per_loc[name] = pd.Series([e[2] for e in errs], index=loc).groupby(level=0).mean()

table = pd.DataFrame(rows).T[["rmse", "rel", "log10", "d1", "d2", "d3"]].round(3)
print(f"\nAll {len(paris)} Paris samples, depth clipped at 12 m. REL uses the released (blended) resize.")
print(table.to_string())
table.to_csv(os.path.join(a.out, "cross_results.csv"))
lt = pd.DataFrame(per_loc).round(3)
print("\nd1 by Paris location (level + onset matched):")
print(lt.to_string())
lt.to_csv(os.path.join(a.out, "cross_by_location.csv"))
