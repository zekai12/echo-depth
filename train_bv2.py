"""Train and test the BatVision audio-only U-Net on BatVision V2.

The model, data loader and metrics are imported unchanged from the authors' code:
Brunetto et al., "The Audio-Visual BatVision Dataset for Research on Sight and Sound" (IROS 2023),
https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).

What this script adds:
  * a checkpoint every epoch (model + optimizer), so training can resume after a Kaggle timeout
  * --channels both / left / right, for the one ear vs two ears question
  * --overfit N, a quick test that trains and scores on the same N samples
  * --shuffle_audio at test time: each test sample hears audio recorded in a different location
  * --holdout LOCATION: the unseen room test. That location is left out of training and validation,
    and the model is scored only on it (its test rows, and all its rows)
  * best.pt: weights from the epoch with the best validation d1 (test data never used to choose)
  * a no-audio dummy score on the same test set, with the same scoring
  * --mirror_aug: training augmentation, a mirrored room = swapped ears + depth map flipped left-right
  * --init: start from other weights, e.g. a model trained on BatVision V1 (Berkeley)
  * --loss log: L1 on log depth, so far surfaces count as much as near ones in relative terms
  * --add_bv1: joint training, Paris plus Berkeley converted to the Paris format (aligned audio timing,
    same audio length and spectrogram, depth in metres with the Paris scale; Berkeley pixels at its 12 m cap are ignored)
  * --grad_w W: add W x an edge loss: masked L1 between the spatial gradients of predicted and true depth,
    at 4 scales (every 1, 2, 4, 8 pixels), to fight the blur at object outlines (gradient matching as in MegaDepth)
  * --feats: audio input. mag = authors' magnitude spectrogram (default); logmag = log magnitude, standardised
    (weak late echoes from far walls are no longer tiny next to the direct sound); logmag_ipd = logmag plus
    2 channels of interaural phase difference (cos and sin), which carry the left/right time difference
    sonar = the usual sonar / ultrasound receive chain, still 2 channels: time zero (each ear shifted so the direct
    sound arrives at the same sample), pulse compression (divide out the chirp, estimated from the training recordings,
    so a 3 ms chirp becomes a sharp click), log spectrogram, then every time-frequency bin standardised over the
    training set (removes what is the same in every recording and brings weak late echoes to the same scale)
  * --cache: load and process the Paris data once and keep it in memory (same numbers, less waiting for the disk)
  * batches are reshuffled every epoch. Runs before 2026-12-22 reused the same batches in every epoch by mistake;
    --fixed_batches repeats that
  * --ema D: score and keep an exponential moving average of the weights (decay D per step), smoother than any one epoch
  * --cosine: learning rate falls along a cosine curve to 1% of --lr by the last epoch
  * --arch NAME: replace the authors' U-Net by a U-Net with an ImageNet-pretrained encoder
    (segmentation_models_pytorch, e.g. resnet34); same sigmoid output on depth / max depth
  * --freq_mask F: training augmentation, blank a random band of up to F of the 256 frequency rows (SpecAugment style)
  * --bins K: predict odds for K distances per pixel instead of one depth (odds.py). The map is then the likeliest
    distance; the average and the median of the same odds are scored too, and the no-audio dummy gets the same treatment
  * --tta: also score the average of the normal and the mirrored prediction
  * --save_preds: save best-epoch test predictions, for seed ensembles (ensemble_bv2.py)

Examples (run in a Kaggle notebook cell, prefix with !):
  python train_bv2.py --overfit 10 --epochs 100 --batch_size 10 --out runs/overfit10
  python train_bv2.py --out runs/both_seed0
  python train_bv2.py --out runs/both_seed0 --test_only --shuffle_audio
  python train_bv2.py --holdout Attic --epochs 60 --out runs/holdout/Attic
"""
import argparse
import json
import os
import random
import sys
import time
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Subset

p = argparse.ArgumentParser()
p.add_argument("--authors_code", default="/kaggle/working/Batvision-Dataset/UNetSoundOnly")
p.add_argument("--data", default="/kaggle/working/data/BatvisionV2")
p.add_argument("--out", default="/kaggle/working/runs/both_seed0")
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--lr", type=float, default=0.002)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--channels", default="both", choices=["both", "left", "right"])
p.add_argument("--overfit", type=int, default=0, help="train and score on this many train samples only")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--test_only", action="store_true", help="skip training, score the saved model on test")
p.add_argument("--dataset", default="bv2", choices=["bv2", "bv1"], help="bv1 = BatVision V1 (Berkeley), authors' BV1 settings: max depth 12 m, full audio clip")
p.add_argument("--max_minutes", type=float, default=0, help="stop training after the epoch that passes this many minutes (0 = no limit)")
p.add_argument("--holdout", default="", help="location left out of training and validation, used only for testing")
p.add_argument("--mirror_aug", action="store_true", help="training: with prob 0.5 swap left/right audio and flip the depth map left-right (both ears only)")
p.add_argument("--loss", default="l1", choices=["l1", "log"], help="l1 = authors' masked L1 on depth; log = masked L1 on log depth (relative error, matches d1)")
p.add_argument("--grad_w", type=float, default=0.0, help="weight of the multi-scale gradient (edge) loss added to the depth loss (0 = off)")
p.add_argument("--feats", default="mag", choices=["mag", "logmag", "logmag_ipd", "sonar"], help="audio input features (Paris only); mag = authors' spectrogram")
p.add_argument("--cache", action="store_true", help="keep the processed Paris data in memory (always on for --feats sonar)")
p.add_argument("--fixed_batches", action="store_true", help="reuse the same batches every epoch, as all runs before 2026-12-22 did")
p.add_argument("--ema", type=float, default=0.0, help="decay per step of an exponential moving average of the weights (0 = off), used for validation, best.pt and test")
p.add_argument("--cosine", action="store_true", help="cosine learning rate decay to 1%% of --lr at the last epoch")
p.add_argument("--arch", default="authors", help="authors = authors' unet_256; otherwise an encoder name for segmentation_models_pytorch, e.g. resnet34")
p.add_argument("--encoder_weights", default="imagenet", help="pretrained weights for --arch (imagenet, or none for random start)")
p.add_argument("--freq_mask", type=int, default=0, help="training: blank one random band of up to this many frequency rows per sample (0 = off)")
p.add_argument("--bins", type=int, default=0, help="predict odds for this many distances per pixel (even steps in log depth, 0.2 m to max depth) instead of one depth (0 = off)")
p.add_argument("--add_bv1", default="", help="also train on BatVision V1 (Berkeley) data from this folder, converted to the Paris format")
p.add_argument("--bv1_ratio", type=float, default=1.0, help="Berkeley samples per Paris training sample in each epoch (a new random draw every epoch)")
p.add_argument("--bv1_shift", type=int, default=634, help="drop this many samples from the start of Berkeley audio so the direct sound lines up with Paris (measured by cross_bv1_bv2.py)")
p.add_argument("--init", default="", help="start from these weights (e.g. a BatVision V1 best.pt) instead of random")
p.add_argument("--tta", action="store_true", help="test: also score the average of the normal and the mirrored prediction (both ears only)")
p.add_argument("--save_preds", action="store_true", help="save best-epoch test predictions (for seed ensembles)")
p.add_argument("--shuffle_audio", action="store_true", help="at test time, give each sample the audio of a sample from another location")
a = p.parse_args()
warnings.filterwarnings("ignore", message="All-NaN slice")

# Newer torchaudio versions need an extra package to read .wav files.
# soundfile gives the same float32 values in [-1, 1], so we use it instead.
def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from dataloader.BatvisionV1_Dataset import BatvisionV1Dataset  # noqa: E402
from models.unetbaseline_model import define_G  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odds import NEAR, decide, odds_loss, pack  # noqa: E402

MAX_D = 12.0 if a.dataset == "bv1" else 30.0
assert not (a.dataset == "bv1" and (a.holdout or a.shuffle_audio)), "--holdout and --shuffle_audio are for bv2 only"


class AudioFeats(torch.utils.data.Dataset):
    """Paris samples with other audio features. Same rows, same depth processing and same STFT settings
    (n_fft 512, window 64, hop 16, audio cut at 2 x 30 m / 340 m/s) as the authors' loader; then resized to 256 x 256.
    logmag: log(magnitude + 1e-4), standardised with fixed numbers from training samples.
    logmag_ipd: adds cos and sin of the left-right phase difference per time-frequency bin."""
    def __init__(self, base, kind, stats=None):
        from dataloader.utils_dataset import get_transform
        self.base, self.kind, self.stats = base, kind, stats
        self.instances, self.root = base.instances, base.root_dir
        self.n = int((2 * MAX_D / 340) * 44100)
        self.win = torch.hann_window(64)
        self.tf = get_transform(cfg, convert=False)
        self.dtf = get_transform(cfg, convert=True, depth_norm=True)

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, i):
        r = self.instances.iloc[i]
        d = np.load(os.path.join(self.root, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
        d[d > MAX_D] = MAX_D
        w, sr = torchaudio.load(os.path.join(self.root, r["audio path"], r["audio file name"]))
        w = w[:, :self.n]
        if self.kind == "sonar":
            w = torch.from_numpy(self.stats.compress(w.numpy()))
        X = torch.stft(w, n_fft=512, win_length=64, hop_length=16, window=self.win,
                       center=True, pad_mode="reflect", return_complex=True)
        mag = X.abs()
        if self.kind == "mag":
            f = mag
        else:
            f = torch.log(mag + 1e-4)
            if self.stats is not None and self.kind != "sonar":
                f = (f - self.stats[0]) / self.stats[1]
            if self.kind == "logmag_ipd":
                c = X[0] * X[1].conj()
                c = c / (X[0].abs() * X[1].abs() + 1e-8)
                f = torch.cat([f, c.real[None], c.imag[None]])
        return self.tf(f), self.dtf(d)


class Chirp:
    """Time zero and pulse compression. The emitted chirp is estimated from training recordings: the direct sound
    (speaker to ear) is lined up over many recordings and averaged, so the changing room echoes average out."""
    PRE, LEN = 32, 224      # template starts 32 samples before the direct sound and lasts about 5 ms
    SEARCH = 2000           # the direct sound is looked for in the first 2,000 samples (45 ms)

    def __init__(self, waves):
        n = self.SEARCH + self.LEN  # only the start is needed, and real recordings differ in length by a sample or so
        waves = np.concatenate([np.pad(w[:, :n], ((0, 0), (0, max(0, n - w.shape[1])))) for w in waves]).astype(np.float64)
        first = np.array([self.onset(w) for w in waves])
        cut = np.stack([self.take(w, t) for w, t in zip(waves, first)])
        self.t = cut[0] / (np.linalg.norm(cut[0]) + 1e-12)
        for _ in range(5):  # line up with the current average, average again
            pos, score = zip(*[self.find(w) for w in waves])
            cut = np.stack([self.take(w, q + self.PRE) for w, q in zip(waves, pos)])
            cut /= np.linalg.norm(cut, axis=1, keepdims=True) + 1e-12
            self.t = cut.mean(0); self.t /= np.linalg.norm(self.t)
        self.t *= np.hanning(2 * 16)[:16].tolist() + [1.0] * (self.LEN - 48) + np.hanning(2 * 32)[32:].tolist()
        self.t /= np.linalg.norm(self.t)
        pos, score = zip(*[self.find(w) for w in waves])
        self.pos, self.score = np.array(pos), np.array(score)
        self.zero = int(np.median(self.pos))

    def onset(self, w):
        e = np.abs(w[:self.SEARCH]); return int(np.argmax(e > 0.3 * e.max()))

    def take(self, w, t):
        a0 = max(t - self.PRE, 0); c = w[a0:a0 + self.LEN]
        return np.pad(c, (0, self.LEN - len(c)))

    def find(self, w):
        """Start of the best match with the template in the first part of the recording, and its correlation (0 to 1)."""
        c = np.correlate(w[:self.SEARCH + self.LEN], self.t, mode="valid")
        q = int(np.argmax(c))
        return q, c[q] / (np.linalg.norm(w[q:q + self.LEN]) + 1e-12)

    def deconvolve(self, w, reg=0.03):
        n = 2 ** int(np.ceil(np.log2(w.shape[-1] + self.LEN)))
        T = np.fft.rfft(self.t, n); P = np.abs(T) ** 2
        return np.fft.irfft(np.fft.rfft(w, n) * np.conj(T) / (P + reg * P.max()), n)[..., :w.shape[-1]]

    def compress(self, w):
        out = np.zeros_like(w)
        for k in range(len(w)):  # each ear has its own time zero, so any recording delay between the ears is removed too
            d = self.find(w[k].astype(np.float64))[0] - self.zero
            x = w[k][d:] if d >= 0 else np.concatenate([np.zeros(-d, w.dtype), w[k]])
            x = x[:w.shape[1]]
            out[k] = self.deconvolve(np.pad(x, (0, w.shape[1] - len(x))).astype(np.float64))
        return out


def make_chirp(ds, n=200):
    waves = []
    for j in np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int):
        r = ds.instances.iloc[int(j)]
        waves.append(torchaudio.load(os.path.join(ds.root_dir, r["audio path"], r["audio file name"]))[0].numpy())
    c = Chirp(waves)
    left, right = c.pos[0::2], c.pos[1::2]
    q = lambda v: "/".join(f"{x:.0f}" for x in np.percentile(v, [5, 50, 95]))
    env = lambda x: np.abs(np.fft.ifft(np.fft.fft(x) * np.r_[1, 2 * np.ones(len(x) // 2 - 1), 1, np.zeros(len(x) // 2 - 1)]))
    width = lambda x: int((env(x) > env(x).max() / 2).sum())
    pad = np.pad(c.t, (512, 1024 - c.LEN + 512))
    print(f"chirp estimate from {len(waves)} recordings: match with single recordings, median {np.median(c.score):.2f}")
    print(f"  direct sound starts at sample (5/50/95%): left {q(left)}, right {q(right)}, left minus right {q(left - right)}")
    print(f"  pulse width at half height: {width(pad)} samples before compression, {width(c.deconvolve(pad))} after")
    assert np.median(c.score) > 0.5, "the direct sound is not alike across recordings, so pulse compression would not work"
    return c


class Cached(torch.utils.data.Dataset):
    """All samples of a dataset, processed once and kept in memory. norm: (mean, sd) maps for the audio, or None."""
    def __init__(self, ds, norm=None):
        self.instances = ds.instances
        parts = list(DataLoader(ds, batch_size=64, num_workers=a.workers, generator=torch.Generator()))  # own generator: leaves the network's random start unchanged
        self.x, self.y = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if norm is not None:
            self.x = (self.x - norm[0]) / norm[1]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class CachedBatches:
    """Same batches as a DataLoader, cut straight out of a Cached dataset."""
    def __init__(self, ds, shuffle, g):
        self.ds, self.shuffle, self.g = ds, shuffle, g

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_(generator=self.g)  # a DataLoader draws one number first: same order
        order = torch.randperm(len(self.ds), generator=self.g) if self.shuffle else torch.arange(len(self.ds))
        for idx in order.split(a.batch_size):
            yield self.ds.x[idx], self.ds.y[idx]


FEAT_STATS = []


def BatvisionV2Dataset(cfg, f, location_blacklist=None, _V2=BatvisionV2Dataset):  # same call for both datasets
    if a.dataset == "bv1":
        return BatvisionV1Dataset(cfg, f)
    ds = _V2(cfg, f, location_blacklist=location_blacklist)
    if a.feats == "mag":
        return Cached(ds) if a.cache else ds
    if a.feats == "sonar":
        if not FEAT_STATS:  # chirp and per-bin mean and sd: training rows only (without the held-out room, if any)
            tr = _V2(cfg, "train.csv", location_blacklist=[a.holdout] if a.holdout else None)
            chirp = make_chirp(tr)
            x = Cached(AudioFeats(tr, "sonar", chirp)).x
            mu = x.mean(dim=(0, 1))  # over recordings and both ears, so mirroring stays exact
            sd = (x - mu).pow(2).mean(dim=(0, 1)).sqrt()
            FEAT_STATS.extend([chirp, (mu, sd.clamp(min=0.1 * float(sd.median())))])
        return Cached(AudioFeats(ds, "sonar", FEAT_STATS[0]), FEAT_STATS[1])
    if not FEAT_STATS:  # fixed standardisation numbers from 64 training samples spread over all rooms
        raw = AudioFeats(_V2(cfg, "train.csv"), "logmag")
        x = torch.stack([raw[int(j)][0] for j in np.linspace(0, len(raw) - 1, 64)])
        FEAT_STATS.extend([float(x.mean()), float(x.std())])
        print(f"log magnitude standardisation: mean {FEAT_STATS[0]:.3f}, sd {FEAT_STATS[1]:.3f}")
    ds = AudioFeats(ds, a.feats, FEAT_STATS)
    return Cached(ds) if a.cache else ds
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
n_gpu = torch.cuda.device_count()
print(f"device: {device}, GPUs: {n_gpu}, dataset: {a.dataset}, max depth {MAX_D} m, channels: {a.channels}, seed: {a.seed}")

ALL_LOCS = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d))) if a.dataset == "bv2" else []
if a.holdout:
    assert a.holdout in ALL_LOCS, f"--holdout must be one of {ALL_LOCS}"
seen = [a.holdout] if a.holdout else None                       # rooms to hide from training
unseen = [L for L in ALL_LOCS if L != a.holdout] if a.holdout else None  # rooms to hide from testing
train_set = BatvisionV2Dataset(cfg, "train.csv", location_blacklist=seen)
val_set = BatvisionV2Dataset(cfg, "val.csv", location_blacklist=seen)
test_set = BatvisionV2Dataset(cfg, "test.csv", location_blacklist=unseen)
test_sets = {"": test_set}
if a.holdout:  # the unseen room: its test rows (to compare with the normal model) and all its rows
    test_sets = {f", unseen room {a.holdout}, test rows": test_set,
                 f", unseen room {a.holdout}, all rows": torch.utils.data.ConcatDataset(
                     [BatvisionV2Dataset(cfg, f, location_blacklist=unseen) for f in ("train.csv", "val.csv", "test.csv")])}
# --overfit: N samples spread evenly over the whole training set (all rooms), not N neighbours
overfit_idx = (np.linspace(0, len(train_set) - 1, a.overfit).astype(int).tolist() if a.overfit else None)
if a.overfit:
    idx = overfit_idx
    train_set = Subset(train_set, idx)
    val_set = test_set = Subset(BatvisionV2Dataset(cfg, "train.csv"), idx)
print(f"samples: train {len(train_set)}, val {len(val_set)}, " + ", ".join(f"test{k} {len(v)}" for k, v in test_sets.items()))

pick = {"both": [0, 1], "left": [0], "right": [1]}[a.channels]
assert a.feats == "mag" or a.dataset == "bv2", "--feats is for Paris (bv2)"
if a.feats == "logmag_ipd":
    assert a.channels == "both", "phase difference needs both ears"
    pick = [0, 1, 2, 3]


def mirror(x):
    """Mirrored room: swap the ears. The phase difference (left x conj right) turns into its conjugate: sin flips sign."""
    if x.shape[1] == 4:
        return torch.cat([x[:, [1, 0, 2]], -x[:, 3:4]], dim=1)
    return x[:, [1, 0]]
in_ch, out_ch = len(pick), a.bins or 1
assert not (a.bins and (a.loss != "l1" or a.grad_w)), "--bins has its own loss, leave out --loss and --grad_w"
if a.arch == "authors":
    net = define_G(cfg, input_nc=in_ch, output_nc=out_ch, ngf=64, netG="unet_256", norm="batch",
                   use_dropout=False, init_type="normal", init_gain=0.02,
                   gpu_ids=list(range(n_gpu)))
    if a.bins:  # the odds need the raw numbers, so take off the final sigmoid
        last = (net.module if isinstance(net, nn.DataParallel) else net).model.model
        assert isinstance(last[-1], nn.Sigmoid)
        last[-1] = nn.Identity()
else:  # pretrained encoder: small data is the limit, so start from features learnt on ImageNet
    import segmentation_models_pytorch as smp
    w = None if a.encoder_weights == "none" else a.encoder_weights
    net = smp.Unet(a.arch, encoder_weights=w, in_channels=in_ch, classes=out_ch, activation=None if a.bins else "sigmoid")
    print(f"U-Net with {a.arch} encoder, weights {w}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters")
    if n_gpu > 1:
        net = nn.DataParallel(net)
net = net.to(device)
core = net.module if isinstance(net, nn.DataParallel) else net
if a.init:
    ik = torch.load(a.init, map_location=device)
    core.load_state_dict(ik["model"])
    print(f"initialised from {a.init} (its epoch {ik.get('epoch')})")
assert not ((a.mirror_aug or a.tta) and a.channels != "both"), "--mirror_aug and --tta need both ears"
opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.01) if a.cosine else None
ema_net = None
if a.ema:
    import copy
    ema_net = copy.deepcopy(net)
ema_core = (ema_net.module if isinstance(ema_net, nn.DataParallel) else ema_net) if a.ema else None


def ema_update():
    with torch.no_grad():
        for pe, p in zip(ema_core.state_dict().values(), core.state_dict().values()):
            if pe.dtype.is_floating_point:
                pe.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            else:
                pe.copy_(p)
l1 = nn.L1Loss()


def grad_loss(pred, gt, mask, scales=(1, 2, 4, 8)):
    """Edge loss: mean |change of (pred - gt) between neighbouring valid pixels|, averaged over 4 scales.
    Zero when the predicted map has the same jumps as the true map, whatever its overall level."""
    total = 0.0
    for s in scales:
        r, m = (pred - gt)[..., ::s, ::s], mask[..., ::s, ::s]
        mx, my = m[..., :, 1:] & m[..., :, :-1], m[..., 1:, :] & m[..., :-1, :]
        dx, dy = (r[..., :, 1:] - r[..., :, :-1]).abs(), (r[..., 1:, :] - r[..., :-1, :]).abs()
        total = total + (dx[mx].sum() + dy[my].sum()) / (mx.sum() + my.sum()).clamp(min=1)
    return total / len(scales)


def loader(ds, shuffle, epoch=0):
    g = torch.Generator(); g.manual_seed(a.seed if a.fixed_batches else a.seed * 100003 + epoch)
    if isinstance(ds, Cached):
        return CachedBatches(ds, shuffle, g)
    return DataLoader(ds, batch_size=a.batch_size, shuffle=shuffle, num_workers=a.workers,
                      generator=g, pin_memory=(device == "cuda"))


def predict_odds(model, x, tta, how, odds):
    """Depth map (as a fraction of the maximum depth) from a network that predicts odds. Small batches: the odds are large."""
    out = []
    for part in x.split(16):
        q = model(part).float().softmax(1)
        if tta:
            q = 0.5 * (q + torch.flip(model(mirror(part)).float().softmax(1), dims=[-1]))
        if odds is not None:
            odds.append(pack(q))
        out.append(decide(q, MAX_D, how) / MAX_D)
    return torch.cat(out)


def evaluate(ds, tta=False, keep=None, model=None, how="likeliest", odds=None):
    """Authors' metrics: per image on depth in metres, pixels with true depth 0 skipped, then averaged.
    tta: average the normal prediction with the prediction for mirrored audio, flipped back.
    how, odds: only for --bins, which distance to pick from the odds, and a list that collects the odds for saving."""
    model = model if model is not None else net
    model.eval()
    errs = []
    with torch.no_grad():
        for audio, gt in loader(ds, shuffle=False):
            x = audio[:, pick].to(device)
            if a.bins:
                pred = predict_odds(model, x, tta, how, odds)
            else:
                pred = model(x)
                if tta:
                    pred = 0.5 * (pred + torch.flip(model(mirror(x)), dims=[-1]))
            pred = pred.cpu().numpy()
            if keep is not None:
                keep.append(pred.astype(np.float16))
            gt = gt.numpy()
            for i in range(gt.shape[0]):
                errs.append(compute_errors(gt[i] * MAX_D, pred[i] * MAX_D))
    m = np.array(errs).mean(0)
    return dict(rel=m[0], rmse=m[1], d1=m[2], d2=m[3], d3=m[4], log10=m[5], mae=m[6])


def locations(ds):
    """Location name of every sample, e.g. 'Attic'."""
    if isinstance(ds, Subset):
        return locations(ds.dataset)[ds.indices]
    return ds.instances["audio path"].str.split("/").str[0].values


class SwapAudio(torch.utils.data.Dataset):
    """Sample i keeps its own depth map but gets the audio of sample perm[i]."""
    def __init__(self, ds, perm):
        self.ds, self.perm = ds, perm

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[self.perm[i]][0], self.ds[i][1]


def wrong_audio_perm(ds, seed):
    """For each sample, a random sample recorded in a DIFFERENT location (any other sample if only one)."""
    rng = np.random.default_rng(seed)
    loc = locations(ds)
    perm = []
    for i in range(len(loc)):
        choices = np.flatnonzero(loc != loc[i])
        if len(choices) == 0:
            choices = np.array([j for j in range(len(loc)) if j != i])
        perm.append(int(rng.choice(choices)))
    return perm


class BV1asParis(torch.utils.data.Dataset):
    """Berkeley samples made to look like Paris samples (assumes both were recorded at 44.1 kHz).
    Audio: drop the first bv1_shift samples (direct sound then arrives when it does in Paris), keep the Paris clip
    length (2 x 30 m / 340 m/s), pad with silence where Berkeley clips end; same spectrogram as the Paris loader.
    Depth: metres / 30 (Paris scale); pixels at Berkeley's 12 m cap are set to 0, so the masked loss ignores them."""
    def __init__(self, root, csv):
        import pandas as _pd
        from dataloader.utils_dataset import get_transform
        self.root, self.rows = root, _pd.read_csv(os.path.join(root, csv))
        self.n = int((2 * 30.0 / 340) * 44100)
        self.spec = torchaudio.transforms.Spectrogram(n_fft=512, win_length=64, hop_length=16, power=1.0)
        self.tf = get_transform(cfg, convert=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        w = np.stack([np.load(os.path.join(self.root, r[c])).astype(np.float32)
                      for c in ("audio path left", "audio path right")])[:, a.bv1_shift:a.bv1_shift + self.n]
        if w.shape[1] < self.n:
            w = np.pad(w, ((0, 0), (0, self.n - w.shape[1])))
        audio = self.tf(self.spec(torch.from_numpy(np.ascontiguousarray(w))))
        d = np.nan_to_num(np.load(os.path.join(self.root, r["depth path"])).astype(np.float32)) / 1000
        d[(d < 0) | (d >= 11.99)] = 0.0
        d = torch.from_numpy(d)[None]
        if d.shape[-1] != 256:
            d = torch.nn.functional.interpolate(d[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
        return audio, d / MAX_D


bv1_train = None
if a.add_bv1:
    assert a.dataset == "bv2" and not a.holdout, "--add_bv1 is for Paris training"
    bv1_train = BV1asParis(a.add_bv1, "train.csv")
    print(f"joint training: Berkeley train {len(bv1_train)} samples, {a.bv1_ratio:g} per Paris sample each epoch")

ckpt_path = os.path.join(a.out, "last.pt")
best_path = os.path.join(a.out, "best.pt")  # weights from the epoch with the highest validation d1
hist_path = os.path.join(a.out, "history.json")
start, history = 1, []
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    core.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    start, history = ck["epoch"] + 1, ck["history"]
    if ema_core is not None:
        ema_core.load_state_dict(ck.get("ema", ck["model"]))
    if sched is not None:
        for _ in range(ck["epoch"]):
            sched.step()
    print(f"resumed from epoch {ck['epoch']}")
best_d1 = max([h["val_d1"] for h in history], default=-1.0)

if not a.test_only:
    with open(os.path.join(a.out, "settings.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    t_start = time.time()
    for epoch in range(start, a.epochs + 1):
        net.train()
        t0, losses = time.time(), []
        epoch_set = train_set
        if bv1_train is not None:  # a fresh random Berkeley draw each epoch
            k = min(len(bv1_train), int(a.bv1_ratio * len(train_set)))
            pick_b = np.random.default_rng(a.seed * 1000 + epoch).choice(len(bv1_train), k, replace=False)
            epoch_set = torch.utils.data.ConcatDataset([train_set, Subset(bv1_train, pick_b.tolist())])
        for audio, gt in loader(epoch_set, shuffle=True, epoch=epoch):
            audio, gt = audio[:, pick].to(device), gt.to(device)
            if a.mirror_aug:  # mirrored room = swapped ears + flipped depth (confirmed by the ear swap probe)
                m = torch.rand(audio.shape[0], device=device) < 0.5
                audio[m] = mirror(audio[m])
                gt[m] = torch.flip(gt[m], dims=[-1])
            if a.freq_mask:  # SpecAugment style: hide one random frequency band per sample
                F = audio.shape[-2]
                width = torch.randint(0, a.freq_mask + 1, (audio.shape[0], 1), device=device)
                start = (torch.rand(audio.shape[0], 1, device=device) * (F - width)).long()
                rows = torch.arange(F, device=device)[None]
                band = (rows >= start) & (rows < start + width)
                audio = audio.masked_fill(band[:, None, :, None], 0.0)
            opt.zero_grad()
            pred = net(audio)
            mask = gt != 0
            if a.bins:
                loss = odds_loss(pred, gt * MAX_D, MAX_D)
            elif a.loss == "log":  # relative error: 1 m off at 2 m costs as much as 5 m off at 10 m
                loss = l1(torch.log(pred[mask].clamp(min=1e-4)), torch.log(gt[mask]))
            else:
                loss = l1(pred[mask], gt[mask])  # same masked L1 loss as the authors
            if a.grad_w:  # edge loss on the same scale as the depth loss (log depth if --loss log)
                if a.loss == "log":
                    one = torch.ones_like(gt)
                    lp, lg = torch.log(torch.where(mask, pred.clamp(min=1e-4), one)), torch.log(torch.where(mask, gt, one))
                    loss = loss + a.grad_w * grad_loss(lp, lg, mask)
                else:
                    loss = loss + a.grad_w * grad_loss(pred, gt, mask)
            loss.backward()
            opt.step()
            if ema_core is not None:
                ema_update()
            losses.append(loss.item())
        if sched is not None:
            sched.step()
        val = evaluate(val_set, model=ema_net)
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), seconds=round(time.time() - t0, 1),
                   **{f"val_{k}": float(v) for k, v in val.items()})
        history.append(row)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val rmse {val['rmse']:.3f}  "
              f"rel {val['rel']:.3f}  d1 {val['d1']:.3f}  ({row['seconds']}s)", flush=True)
        torch.save(dict(model=core.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                        history=history, **({"ema": ema_core.state_dict()} if ema_core is not None else {})), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)  # never leaves a half-written checkpoint
        if val["d1"] > best_d1:  # model choice uses validation data only, never test
            best_d1 = val["d1"]
            torch.save(dict(model=(ema_core if ema_core is not None else core).state_dict(), epoch=epoch, val={k: float(v) for k, v in val.items()}), best_path + ".tmp")
            os.replace(best_path + ".tmp", best_path)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"time limit of {a.max_minutes} min reached after epoch {epoch}, stopping training", flush=True)
            break

    if device == "cuda":
        print(f"most GPU memory used: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")

# ---- final scores on test ----
if ema_core is not None:  # "last epoch" = the averaged weights at the end
    core.load_state_dict(ema_core.state_dict())
rows = {}
name = f"U-Net ({a.channels})"
for tag, ds in test_sets.items():
    rows[f"{name}, last epoch{tag}"] = evaluate(ds)
if os.path.exists(best_path):
    bk = torch.load(best_path, map_location=device)
    core.load_state_dict(bk["model"])
    name = f"{name}, best val epoch {bk['epoch']}"
    for tag, ds in test_sets.items():
        keep = [] if a.save_preds else None
        odds = [] if a.save_preds and a.bins else None
        rows[f"{name}{tag}"] = evaluate(ds, keep=keep, odds=odds)
        if keep is not None:
            np.save(os.path.join(a.out, f"test_preds{tag.replace(' ', '_').replace(',', '')}.npy"), np.concatenate(keep))
        if odds is not None:
            np.save(os.path.join(a.out, f"test_odds{tag.replace(' ', '_').replace(',', '')}.npy"), np.concatenate(odds))
        if a.bins:
            for how in ("median", "average"):
                rows[f"  same odds, {how}{tag}"] = evaluate(ds, how=how)
        if a.tta:
            rows[f"{name}{tag}, mirror TTA"] = evaluate(ds, tta=True)
    if a.save_preds:  # validation predictions, so ensembles can be chosen without looking at the test set
        keep, odds = [], [] if a.bins else None
        evaluate(val_set, keep=keep, odds=odds)
        np.save(os.path.join(a.out, "val_preds.npy"), np.concatenate(keep))
        if odds is not None:
            np.save(os.path.join(a.out, "val_odds.npy"), np.concatenate(odds))
if a.shuffle_audio and not a.holdout:  # same weights as the row above, but every sample hears audio from another location
    rows[f"{name}, wrong audio"] = evaluate(SwapAudio(test_set, wrong_audio_perm(test_set, a.seed)))

# no-audio dummy on the same samples: median training depth per pixel (best constant for L1)
full_train = train_set if isinstance(train_set, Cached) else BatvisionV2Dataset(cfg, "train.csv", location_blacklist=seen)
train_idx = overfit_idx if a.overfit else range(len(full_train))
if len(train_idx) > 5000:  # BV1: a random 5,000 training maps give the same median and fit in memory
    train_idx = np.random.default_rng(0).choice(len(full_train), 5000, replace=False)
train_maps = np.stack([full_train[i][1][0].numpy() for i in train_idx])
valid = np.where(train_maps > 0, train_maps, np.nan)
dummies = {"median map": np.nan_to_num(np.nanmedian(valid, axis=0), nan=np.nanmedian(valid))}
if a.bins:  # the same advantage for the dummy: per pixel the likeliest distance over all training maps
    share = torch.zeros(1, a.bins, *train_maps.shape[1:])
    step = np.log(MAX_D / NEAR) / a.bins
    for t in torch.from_numpy(train_maps):
        k = (torch.log((t * MAX_D).clamp(min=NEAR) / NEAR) / step).long().clamp(0, a.bins - 1)
        share[0].scatter_add_(0, k[None], (t > 0).float()[None])
    dummies["likeliest map"] = (decide(share / share.sum(1, keepdim=True).clamp(min=1), MAX_D) / MAX_D)[0, 0].numpy()
for tag, ds in test_sets.items():
    if a.overfit:
        ds = test_set
    for kind, fixed_map in dummies.items():
        dummy = [compute_errors(ds[i][1][0].numpy() * MAX_D, fixed_map * MAX_D) for i in range(len(ds))]
        m = np.array(dummy).mean(0)
        rows[f"dummy: {kind}{tag}"] = dict(rel=m[0], rmse=m[1], d1=m[2], d2=m[3], d3=m[4], log10=m[5], mae=m[6])

table = pd.DataFrame(rows).T[["rmse", "rel", "log10", "d1", "d2", "d3"]].round(3)

print(table.to_string())
table.to_csv(os.path.join(a.out, "test_results.csv"))
