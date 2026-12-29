"""What is in the sound? Checks the recordings themselves (Paris, or Berkeley from berkeley_rooms.py). No network, no GPU.

A. START   Do all recordings start at the same moment? Two recordings taken right after each other show nearly the same view, so they should
           match sample by sample. The shift that fits best shows how much the start jitters, per ear and between the ears.
B. FINDERS Which rule finds the direct sound (from the speaker straight to the ear) reliably? Between two such recordings its
           answer has to move by exactly the shift from A. "never move" is one of the rules: it wins if there is no jitter.
C. ECHOES  How long does the recording tell something about the room? As long as two such recordings are more alike than two others.
D. RIG     What a simulator needs to know to sound like this microphone and speaker: the average direct sound, how fast the echoes fade,
           the background noise, how loud the echoes are next to the direct sound. Printed, and saved in rig.npz.
E. FORMS   Which form of the sound says most about the room? A quick model without a network (kernel ridge regression, mirrored rooms
           added) goes from each form to a 32 x 32 depth map. Choose by val d1. A form that wins here does not have to win in a network.
F. DATA    The best form with a quarter, half and all of the training recordings: would more recordings help?
G. PLACE   Does the sound say where things are, as geometry predicts? A wall at distance r and to the left sends its echo back after
           2 r / (speed of sound), and it reaches the left ear first. So for every point of the true depth map we know the moment and the delay
           at which its echo should sit in the recording. We look there, and for comparison with the sound of other recordings and with the
           ears swapped. The ear distance and time offset that fit best are found on the training recordings and scored on val and test.
Also draws the forms for a few recordings (listen.png).

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import os
import sys
import time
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

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", default=".")
p.add_argument("--rig_only", action="store_true", help="stop after D, when rig.npz is saved")
p.add_argument("--view", default="87,58", help="field of view of the depth camera in degrees: 87,58 = Paris, 85,54 = Berkeley")
a = p.parse_args()
torchaudio.load = lambda f: (torch.from_numpy(np.ascontiguousarray(sf.read(f, dtype="float32", always_2d=True)[0].T)), 44100)
sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
import echo_model  # noqa: E402
import sound  # noqa: E402

FAR, SR, SPEED, HEAD = 30.0, sound.SR, sound.SPEED, sound.SEARCH
t0 = time.time()
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="waveform", preprocess="resize", depth_norm=True, images_size=256, max_depth=FAR))


class Depth(torch.utils.data.Dataset):
    """Only the depth maps of the authors' dataset."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][1]


rows, depth = [], []
for part in ("train", "val", "test"):
    ds = BatvisionV2Dataset(cfg, part + ".csv")
    rows.append(ds.instances.reset_index(drop=True).assign(part=part))
    depth.append(torch.cat(list(torch.utils.data.DataLoader(Depth(ds), batch_size=32, num_workers=4)))[:, 0] * FAR)
rows, depth = pd.concat(rows, ignore_index=True), torch.cat(depth)
part, room = rows["part"].values, rows["depth path"].str.split("/").str[0].values
when = pd.to_numeric(rows["time"], errors="coerce").values
wave = sound.load(a.data, rows)
quiet = sound.no_rumble(wave)
tr, va, te = (np.flatnonzero(part == q) for q in ("train", "val", "test"))
print(f"{len(rows)} recordings loaded, {time.time() - t0:.0f} s", flush=True)

order = np.lexsort((when, room))
i, j = order[:-1], order[1:]
near = (room[i] == room[j]) & (when[j] - when[i] > 0) & (when[j] - when[i] <= 1.1)
i, j = i[near], j[near]


def shift(x, y, reach=600):
    """By how many samples y comes later than x (best match), and how good the match is (1 = the same)."""
    n = 2 * x.shape[-1]
    c = torch.fft.irfft(torch.fft.rfft(y, n) * torch.fft.rfft(x, n).conj(), n)
    c = torch.cat([c[..., -reach:], c[..., :reach + 1]], -1) / (x.norm(dim=-1) * y.norm(dim=-1) + 1e-9)[..., None]
    top, k = c.max(-1)
    return (k - reach).numpy(), top.numpy()


def spread(x):
    return "/".join(f"{v:.0f}" for v in np.percentile(x, [5, 25, 50, 75, 95]))


lag, fit = shift(quiet[i][:, :, :HEAD], quiet[j][:, :, :HEAD])
print(f"\nA. START: {len(i)} pairs of recordings at most 1.1 s apart (median {np.median(when[j] - when[i]):.2f} s). 100 samples = 2.3 ms = 39 cm of distance")
for e, name in enumerate(("left", "right")):
    print(f"  {name:5s} ear: shift 5/25/50/75/95% {spread(lag[:, e])} samples, median match {np.median(fit[:, e]):.2f}, "
          f"at most 3 samples in {np.mean(np.abs(lag[:, e]) <= 3):.0%}, more than 30 in {np.mean(np.abs(lag[:, e]) > 30):.0%}")
print(f"  left minus right: {spread(lag[:, 0] - lag[:, 1])} samples, at most 3 in {np.mean(np.abs(lag[:, 0] - lag[:, 1]) <= 3):.0%} (are both ears recorded together?)")
both, how = shift(quiet[:, 0, :HEAD], quiet[:, 1, :HEAD])
print(f"  right after left in the same recording: {spread(both)} samples, match {np.median(how):.2f}")
loud = quiet[..., :HEAD].abs().amax(-1).clamp(min=1e-9).log2().numpy()
print(f"  loudness: changes by {np.median(np.abs(loud[i] - loud[j])) * 6:.1f} dB within a pair, by {np.median(np.abs(loud - np.roll(loud, 997, 0))) * 6:.1f} dB between any two recordings")

first = lambda ok: ok.float().argmax(-1)
energy = F.avg_pool1d(quiet[..., :HEAD] ** 2, 17, 1, 8)
form = sound.direct_sound(quiet[tr])
rules = {"never move": torch.full((len(rows), 2), 330),
         "above 30% of the peak": first(quiet[..., :HEAD].abs() > 0.3 * quiet[..., :HEAD].abs().amax(-1, keepdim=True)),
         "energy above 1% of its peak": first(energy > 0.01 * energy.amax(-1, keepdim=True)),
         "energy above 10% of its peak": first(energy > 0.1 * energy.amax(-1, keepdim=True)),
         "best match with the average direct sound": sound.starts(quiet, form, first=False),
         "first good match with it": sound.starts(quiet, form)}
print(f"\nB. FINDERS: how often the rule moves as the pair shift says (within 3 samples)\n  {'rule':42s} left   right  one start for both |  start 5/25/50/75/95%")
good = {}
for name, s in rules.items():
    s = s.numpy()
    one = np.round(s.mean(1))
    hit = [np.mean(np.abs(s[j, e] - s[i, e] - lag[:, e]) <= 3) for e in (0, 1)]
    good[name] = np.mean(np.abs(one[j] - one[i] - lag.mean(1)) <= 3)
    print(f"  {name:42s} {hit[0]:4.0%}   {hit[1]:4.0%}   {good[name]:4.0%}               |  {spread(s)}")
best = max(good, key=lambda n: good[n] + 0.02 * (n == "never move"))  # moving anything has to be clearly better than leaving it
print(f"  used below: {best}")
line = sound.line_up(wave, rules[best].float().mean(1).round().long())  # one start for both ears keeps the delay between them


def pool(x, size=(64, 64)):
    return F.adaptive_avg_pool2d(x, size)


def picture(w, metres=30.0, start=0, win=64, log=True):
    f = lambda b: sound.spectrogram(b, metres, start, win)
    return torch.cat([pool(torch.log(f(b) + 1e-4) if log else f(b)) for b in w.split(128)])


def side(w, metres=8.0, win=192):
    return torch.cat([pool(sound.delays(b, metres, sound.START, win), (81, 64)) for b in w.split(128)])


def clicks(w, reg=0.03):
    """Pulse compression: undo the sweep of the chirp, so that every echo becomes a short click."""
    n = 2 * w.shape[-1]
    T = torch.fft.rfft(form, n); P = T.abs() ** 2
    return torch.fft.irfft(torch.fft.rfft(w, n) * T.conj() / (P + reg * P.max()), n)[..., :w.shape[-1]]


z = picture(line)
z = (z - z[tr].mean(0)) / (z[tr].std(0) + 1e-6)
alike = lambda x, y: (x * y).mean((0, 1, 2)) / ((x ** 2).mean((0, 1, 2)) * (y ** 2).mean((0, 1, 2))).sqrt()
pair, other = alike(z[i], z[j]), alike(z, torch.roll(z, 997, 0))
reach = (0.5, 1, 2, 4, 6, 8, 12, 16, 20, 25)
at = [min(63, int((sound.START + 2 * m / SPEED * SR) / (2 * FAR / SPEED * SR) * 64)) for m in reach]
print("\nC. ECHOES: agreement of the log spectrograms, average recording taken out (1 = the same, 0 = nothing in common)")
print("  distance           " + "".join(f"{m:5g} m" for m in reach))
print("  right after another" + "".join(f"{pair[k]:7.2f}" for k in at) + "\n  any two recordings " + "".join(f"{other[k]:7.2f}" for k in at), flush=True)

S = sound.START
print("\nD. RIG: numbers for a simulator")
own = sound.line_up(wave, sound.starts(quiet, form)) if "match" in best else line  # each ear by itself, so that the average is sharp
size = own[..., S:S + 200].norm(dim=-1).clamp(min=1e-9)
pulse = (own[tr][..., S - 32:S + 352] / size[tr][..., None]).median(0).values  # typical direct sound per ear, 32 samples before its start to 8 ms after
heard = ((own.abs().amax(1) > 0).float().mean(0) > 0.95).nonzero().max().item()       # shorter recordings are filled up with silence, that is no room
fade = sound.loudness(own)[..., :heard // 64 - 1]
level = lambda q: 10 * torch.log10(torch.quantile(fade, q, dim=0) + 1e-12)
at = [m for m in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25) if (S + 2 * m / SPEED * SR) / 64 < fade.shape[-1]]
col = [int((S + 2 * m / SPEED * SR) / 64) for m in at]
top = level(0.5)[:, S // 64:S // 64 + 4].amax(1)
print(f"  the recordings last {heard / SR * 1000:.0f} ms, long enough for echoes from {(heard - S) / SR * SPEED / 2:.0f} m")
print("  loudness of the echoes next to the direct sound, in dB (middle recording, and a tenth of the recordings is quieter / louder)")
print("  distance          " + "".join(f"{m:>12g} m" for m in at))
for n, (lo, hi) in enumerate(sound.BANDS):
    print(f"  {lo / 1000:4.1f} to {hi / 1000:4.1f} kHz  " + "".join(f"  {level(0.5)[n, k] - top[n]:4.0f} ({level(0.1)[n, k] - top[n]:.0f}/{level(0.9)[n, k] - top[n]:.0f})".rjust(14) for k in col))
spec = torch.fft.rfft(pulse, 1024).abs().pow(2)
print("  direct sound, dB per kHz from 0 to 22: left " + " ".join(f"{10 * np.log10(spec[0, int(k * 23.2):int((k + 1) * 23.2)].mean().item() + 1e-9):.0f}" for k in range(22))
      + " | right " + " ".join(f"{10 * np.log10(spec[1, int(k * 23.2):int((k + 1) * 23.2)].mean().item() + 1e-9):.0f}" for k in range(22)))
spot = echo_model.camera(depth[tr][::max(1, len(tr) // 2000), 2::4, 2::4], [float(v) for v in a.view.split(",")])
print("  the depth camera: " + (f"tilted by {spot[0]:+.1f} degrees (+ = up), {spot[1]:.2f} m above the floor" if spot else "no floor stands out in the depth maps, so its height and tilt are not known"))
np.savez(os.path.join(a.out, "rig.npz"), camera=np.array(spot or (np.nan, np.nan)), pulse=pulse.numpy(), fade=np.stack([level(q).numpy() for q in (0.1, 0.5, 0.9)]), size=size.numpy(),
         middle=np.percentile([d[d > 0].median() for d in depth[tr] if (d > 0).any()], range(101)))
print("  middle distance of a picture, 5/25/50/75/95%: " + "/".join(f"{v:.1f}" for v in np.load(os.path.join(a.out, "rig.npz"))["middle"][[5, 25, 50, 75, 95]]) + " m")
if a.rig_only:
    sys.exit()

ears, turn = lambda x: x.flip(1), lambda x: x.flip(2)  # mirrored room: the ears change places, every delay changes its sign
known = pool((depth > 0).float()[:, None], 32)
coarse = pool((torch.log(depth.clamp(min=0.2)) * (depth > 0))[:, None], 32) / known.clamp(min=1e-6)
has = (known > 0.2).float()
mean = (coarse[tr] * has[tr]).sum(0) / has[tr].sum(0).clamp(min=1)
mean = (mean + mean.flip(-1)) / 2
goal = torch.where(has > 0, coarse - mean, torch.zeros(()))
goal = torch.cat([goal[tr], goal[tr].flip(-1)]).reshape(2 * len(tr), -1)


def score(pred, idx, skip=1):
    """d1 and RMSE per image, then the mean over the images (as the authors)."""
    q = torch.exp(F.interpolate((pred.reshape(-1, 1, 32, 32) + mean), size=(256, 256), mode="bilinear", align_corners=False))[:, 0, ::skip, ::skip]
    g = depth[idx][:, ::skip, ::skip]; ok = g > 0
    r = torch.maximum(q / g.clamp(min=1e-6), g / q)
    n = ok.sum((1, 2)).clamp(min=1)
    return (((r < 1.25) & ok).sum((1, 2)) / n).mean().item(), (((q - g) ** 2 * ok).sum((1, 2)) / n).sqrt().mean().item()


def distances(parts):
    """Squared distances to the training recordings and their mirrored versions: of all recordings, and of these among themselves."""
    out = []
    for x, flip in parts:
        x = (x - x[tr].mean(0)) / (x[tr].std(0) + 1e-3 * x[tr].std())
        z = torch.cat([x[tr], flip(x)[tr]]).flatten(1)
        x = x.flatten(1)
        xx, zz = (x ** 2).sum(1), (z ** 2).sum(1)
        inner = zz[:, None] + zz[None] - 2 * z @ z.T
        out.append((((xx[:, None] + zz[None] - 2 * x @ z.T) / inner.median()).clamp(min=0), (inner / inner.median()).clamp(min=0)))
    return [sum(d) / len(d) for d in zip(*out)]


def ridge(D, goal=goal):
    """Kernel ridge regression, best setting by val d1. Returns val d1, test d1, test RMSE."""
    top = (0,)
    for g in (0.5, 1.0, 2.0, 4.0):
        K, k = torch.exp(-g * D[1]), torch.exp(-g * D[0])
        for lam in (0.01, 0.1, 0.5, 2.0):
            c = torch.cholesky_solve(goal, torch.linalg.cholesky(K + lam * torch.eye(len(K))))
            v = score(k[va] @ c, va, 4)[0]  # every 4th row and column is enough to choose
            if v > top[0]:
                top = (v, k[va] @ c, k[te] @ c)
    return (score(top[1], va)[0], *score(top[2], te))


forms = {
    "authors' spectrogram": lambda: [(picture(wave, log=False), ears)],
    "log": lambda: [(picture(wave), ears)],
    "log, lined up": lambda: [(picture(line), ears)],
    "log, each ear lined up by itself": lambda: [(picture(sound.line_up(wave, rules[best])), ears)],
    "log, first 8 m": lambda: [(picture(wave, 8.0, 330), ears)],
    "log, lined up, first 8 m": lambda: [(picture(line, 8.0, S), ears)],
    "  not log": lambda: [(picture(line, 8.0, S, log=False), ears)],
    "  finer in time (window 32)": lambda: [(picture(line, 8.0, S, 32), ears)],
    "  finer in pitch (window 192)": lambda: [(picture(line, 8.0, S, 192), ears)],
    "  clicks instead of chirps": lambda: [(picture(clicks(line), 8.0, S, 32), ears)],
    "log, lined up, first 4 m": lambda: [(picture(line, 4.0, S), ears)],
    "delay between the ears, first 8 m": lambda: [(side(line), turn)],
    "  clicks, finer in time (window 64)": lambda: [(side(clicks(line), win=64), turn)],
    "log, lined up, 30 m + 8 m": lambda: [(picture(line), ears), (picture(line, 8.0, S), ears)],
    "log, lined up, 30 m + 8 m + delay": lambda: [(picture(line), ears), (picture(line, 8.0, S), ears), (side(line), turn)],
}
print(f"\nE. FORMS: kernel ridge regression, {len(tr)} training recordings and their mirrored versions ({time.time() - t0:.0f} s so far)")
print(f"  {'form':36s} val d1 | test d1  RMSE")
print("  {:36s} {:.3f}  | {:.3f}    {:.3f}".format("none (average training room)", score(torch.zeros(len(va), 1024), va)[0], *score(torch.zeros(len(te), 1024), te)))
result = {}
for name, make in forms.items():
    result[name] = ridge(distances(make()))
    print("  {:36s} {:.3f}  | {:.3f}    {:.3f}".format(name, *result[name]), flush=True)
top = max(result, key=lambda n: result[n][0])

print(f"\nF. MORE DATA? The best form ({top.strip()}) with a part of the training recordings (whole stretches of 20 s)")
D = distances(forms[top]())
piece = np.unique([f"{r} {t:.0f}" for r, t in zip(room[tr], when[tr] // 20)], return_inverse=True)[1]
for share in (0.25, 0.5, 1.0):
    rng, runs = np.random.default_rng(0), []
    for _ in range(3 if share < 1 else 1):
        keep = np.flatnonzero(np.isin(piece, rng.permutation(piece.max() + 1)[:max(1, round(share * (piece.max() + 1)))]))
        keep = np.r_[keep, keep + len(tr)]
        runs.append(ridge([D[0][:, keep], D[1][keep][:, keep]], goal[keep]))
    print(f"  {share:4.0%}: val d1 {np.mean([q[0] for q in runs]):.3f}, test d1 {np.mean([q[1] for q in runs]):.3f}", flush=True)

print("\nG. PLACE: how well do the ears agree at the moment and delay where the true depth map puts the echoes? (0 = not at all)")
u, v = torch.meshgrid((torch.arange(32) + 0.5) / 16 - 1, (torch.arange(18) + 0.5) / 9 - 1, indexing="xy")
wide, high = (np.tan(np.radians(float(q) / 2)) for q in a.view.split(","))
ray = torch.stack([u * wide, v * high, torch.ones_like(u)], -1).reshape(-1, 3)
use = np.r_[tr[::3], va[::2], te[::2]]  # neighbours in time show the same view
fit_on = torch.arange(len(use)) < len(tr[::3])
z = depth[use][:, ((torch.arange(18) + 0.5) / 18 * 256).long()][:, :, ((torch.arange(32) + 0.5) / 32 * 256).long()].reshape(len(use), -1)
point, seen = z[..., None] * ray, ((z > 0.3) & (z < 7)).float()
other = torch.from_numpy(np.roll(np.arange(len(use)), 401))  # sound of a recording from another place


def agree(G, ears, late):
    """Mean value of the delay picture at the places where the echoes of the depth map should be, per recording."""
    e = torch.tensor([ears / 2, 0.0, 0.0], dtype=torch.float32)
    left, right = (point + e).norm(dim=-1), (point - e).norm(dim=-1)
    col = (S + late + (left + right) / SPEED * SR) / (S + 2 * 8.0 / SPEED * SR) * 2 - 1
    row = (left - right) / SPEED * SR / sound.REACH
    q = F.grid_sample(G, torch.stack([col, row], -1)[:, None], align_corners=True)[:, 0, 0]
    return (q * seen).sum(1) / seen.sum(1).clamp(min=1)


late = range(-120, 181, 20)
for name, w, win in (("chirps, window 192", line, 192), ("clicks, window 64", clicks(line), 64)):
    G = torch.cat([F.adaptive_avg_pool2d(sound.delays(b, 8.0, S, win), (161, 384)) for b in w[use].split(128)])
    G = G - G[fit_on].mean(0)  # what all recordings have in common says nothing about the room
    scan = {(b, d): agree(G, b, d)[fit_on].mean().item() for b in np.arange(-0.30, 0.31, 0.03).round(2) for d in late}
    b, d = max(scan, key=scan.get)
    ours, wrong, swapped = (x[~fit_on] for x in (agree(G, b, d), agree(G[other], b, d), agree(G, -b, d)))
    err = lambda x: x.std().item() / (len(x) / 4) ** 0.5  # recordings close in time are alike: count a quarter of them
    print(f"  {name:20s} best: ears {100 * abs(b):.0f} cm apart{' (first channel = right ear)' if b < 0 else ''}, {d} samples late. On val and test: right room "
          f"{ours.mean():.4f} +- {err(ours):.4f}, sound of another recording {wrong.mean():.4f} +- {err(wrong):.4f}, ears swapped {swapped.mean():.4f} +- {err(swapped):.4f}")
    print("    by ear distance (cm): " + " ".join(f"{100 * k:.0f}:{max(scan[k, m] for m in late):.4f}" for k in np.arange(-0.30, 0.31, 0.06).round(2)), flush=True)

show = [int(np.flatnonzero(room[te] == r)[0]) for r in sorted(set(room))][:4]
fig, ax = plt.subplots(len(show), 5, figsize=(21, 3.4 * len(show)), layout="constrained", squeeze=False)
for q, n in enumerate(te[show]):
    one, w = wave[n:n + 1], line[n:n + 1]
    look = lambda x: torch.log(x[0, 0] + 1e-3)
    d = np.where(depth[n] > 0, depth[n], np.nan)
    for c, (x, title, kw) in enumerate([
            (d, f"{room[n]}: true depth", dict(cmap="viridis", norm=matplotlib.colors.LogNorm(0.5, max(3.0, np.nanpercentile(d, 98))))),
            (look(sound.spectrogram(one)), "left ear as the authors cut it, 30 m", dict(cmap="magma", origin="lower", extent=(-1.27, 28.7, 0, 22))),
            (look(sound.spectrogram(w)), "lined up, 30 m", dict(cmap="magma", origin="lower", extent=(-0.39, 29.6, 0, 22))),
            (look(sound.spectrogram(w, 8.0, S)), "lined up, first 8 m", dict(cmap="magma", origin="lower", extent=(-0.39, 8, 0, 22))),
            (sound.delays(w, 8.0, S)[0, 0], "which ear hears it first, first 8 m", dict(cmap="magma", extent=(-0.39, 8, sound.REACH / 44.1, -sound.REACH / 44.1), vmin=0, vmax=0.4))]):
        ax[q, c].imshow(x, aspect="auto", **kw); ax[q, c].set_title(title)
        if c:
            ax[q, c].set_xlabel("distance (m)"); ax[q, c].set_ylabel("pitch (kHz)" if c < 4 else "delay (ms)")
fig.savefig(os.path.join(a.out, "listen.png"), dpi=70)
print(f"\nsaved listen.png, done after {time.time() - t0:.0f} s")
