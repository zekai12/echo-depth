"""The best team of finished models, chosen on the validation set only. A few minutes, on a CPU for the 584 Paris test recordings.

Many models that make different mistakes are better together, but adding a weak model can also hurt. Ensemble selection (Caruana et al.,
ICML 2004): start with nothing, add the model that helps the team most, repeat. A model may be added more than once, so good models
get more weight. To avoid choosing by luck, this is done many times, each time with a random half of the validation stretches
(recordings taken right after each other stay together), and the votes are averaged. The odds of the team members are multiplied.
The test set is only used at the end, to compare the team with the models in --base. The team is saved like a finished run.

python mix_bv2.py --authors_code Batvision-Dataset/UNetSoundOnly --data BatvisionV2 --runs odds/* memory --base odds/aug_s0 odds/aug_s1 odds/aug_s2 --out team

Data, loader and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import gzip
import json
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True)
p.add_argument("--runs", nargs="+", required=True, help="finished --bins runs that may join the team")
p.add_argument("--base", nargs="+", required=True, help="the team to beat")
p.add_argument("--out", required=True)
p.add_argument("--max_depth", type=float, default=30.0, help="the --max_depth of the runs")
p.add_argument("--rounds", type=int, default=20, help="how often the choice is repeated with another half of the validation set")
a = p.parse_args()
torchaudio.load = lambda f: (torch.zeros(2, 7782), 44100)  # the authors' dataset also reads the sound, which is not needed here
sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from odds import decide, decide_cpu  # noqa: E402

FAR = a.max_depth
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="waveform", preprocess="resize", depth_norm=True, images_size=256, max_depth=FAR))


class Depth(torch.utils.data.Dataset):
    """Only the depth maps of the authors' dataset, in metres, with room and number of the stretch of recordings."""
    def __init__(self, part):
        self.ds = BatvisionV2Dataset(cfg, part + ".csv")
        rows = self.ds.instances
        self.room, when = rows["depth path"].str.split("/").str[0].values, pd.to_numeric(rows["time"], errors="coerce").values
        order = np.lexsort((when, self.room))
        new = np.r_[True, (self.room[order][1:] != self.room[order][:-1]) | ~(np.diff(when[order]) <= 2)]
        self.stretch = np.empty(len(rows), int)
        self.stretch[order] = np.cumsum(new) - 1

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][1][0] * FAR


parts = {q: Depth(q) for q in ("val", "test")}
depth = {q: torch.cat(list(torch.utils.data.DataLoader(d, batch_size=32, num_workers=4))) for q, d in parts.items()}


def saved(run, kind):
    """The saved odds of a run for validation and test, or nothing."""
    out = {}
    for q in parts:
        for end in ("", ".gz"):
            f = os.path.join(run, f"{q}_odds{kind}.npy{end}")
            if q not in out and os.path.exists(f):
                out[q] = np.load(gzip.open(f)) if end else np.load(f, mmap_mode="r")  # mmap: read from disk when needed
    return out if len(out) == 2 else None


runs, odds = [], []
for r in dict.fromkeys(os.path.normpath(r) for r in a.runs + a.base):
    x = saved(r, "_mirror") or saved(r, "")
    if x is None:
        print(f"{r} has no odds for validation and test and is left out")
    else:
        runs.append(r); odds.append(x)
names = [os.path.basename(r) for r in runs]
base = torch.tensor([1.0 if r in {os.path.normpath(b) for b in a.base} else 0.0 for r in runs])
base = base / base.sum()
print(f"{len(runs)} models may join, {len(depth['val'])} validation and {len(depth['test'])} test recordings ({time.time() - t0:.0f} s)", flush=True)


def logs(x, size=None):
    """Saved odds as logs of probabilities, like unpack in odds.py."""
    q = (torch.from_numpy(np.array(x)).to(dev if size else "cpu").float() / 255) ** 2
    if size:
        q = F.interpolate(q, size=(size, size), mode="bilinear", align_corners=False)
    return torch.log((q / q.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-4))


def right(pred, true):
    """Share of the pixels within 25%, per image."""
    ok = true > 0
    return ((torch.maximum(pred / true.clamp(min=1e-6), true / pred) < 1.25) & ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)


# ---- choose the team: 16 x 16 points per picture are enough for that ----
L = torch.stack([torch.cat([logs(x["val"][i:i + 64, :, 2::4, 2::4]) for i in range(0, len(x["val"]), 64)]) for x in odds])
few = depth["val"][:, 10::16, 10::16]


def score(total, idx):
    return right(decide_cpu(total.softmax(1), FAR)[:, 0], few[idx]).mean().item()


everything = torch.arange(len(few))
alone = [score(x, everything) for x in L]
stretch, rng, votes = parts["val"].stretch, np.random.default_rng(0), torch.zeros(len(runs))
for _ in range(a.rounds):
    half = rng.permutation(stretch.max() + 1)[:max(1, (stretch.max() + 1) // 2)]
    idx = torch.from_numpy(np.flatnonzero(np.isin(stretch, half)))
    total, taken, top, keep = torch.zeros(()), [], 0.0, 0
    while len(taken) < 12 and len(taken) - keep < 4:  # stops when four additions in a row did not help
        s = [score((total + x[idx]) / (len(taken) + 1), idx) for x in L]
        taken.append(int(np.argmax(s)))
        total = total + L[taken[-1]][idx]
        if max(s) > top + 1e-4:
            top, keep = max(s), len(taken)
    votes += torch.bincount(torch.tensor(taken[:keep]), minlength=len(runs)) / keep
team = votes / votes.sum()
team = torch.where(team < 0.02, torch.zeros(()), team)
team = team / team.sum()
mean = lambda w: sum(v * x for v, x in zip(w, L) if v > 0)
print(f"\n  {'model':22s} val d1 alone | share of the team ({a.rounds} rounds, {stretch.max() + 1} stretches)")
for i in np.argsort(-team.numpy(), kind="stable"):
    print(f"  {names[i]:22s}    {alone[i]:.3f}     | {team[i]:.0%}{'   base' if base[i] > 0 else ''}")
equal = torch.ones(len(runs)) / len(runs)
print("  val d1: base {:.3f}, all models with the same weight {:.3f}, team {:.3f} (the team was chosen on these recordings, so this number is too good)".format(
    *(score(mean(w), everything) for w in (base, equal, team))), flush=True)


# ---- the test set, full size ----
def predict(w):
    """Depth maps of a team for the test set: the likeliest and the average distance."""
    likeliest, average = [], []
    for i in range(len(depth["test"])):
        m = sum(v.item() * logs(x["test"][i:i + 1], 256) for v, x in zip(w, odds) if v > 0).softmax(1)
        likeliest.append((decide(m, FAR) if dev == "cuda" else decide_cpu(m, FAR))[:, 0].cpu()); average.append(decide(m, FAR, "average")[:, 0].cpu())
    return torch.cat(likeliest), torch.cat(average)


def packed(w, q):
    """The odds of a team in the small format in which train_bv2.py saves them."""
    m = (sum(v * logs(x[q][i:i + 32]) for v, x in zip(w, odds) if v > 0).softmax(1) for i in range(0, len(depth[q]), 32))
    return np.concatenate([(b.sqrt() * 255).round().to(torch.uint8).numpy() for b in m])


true, ok = depth["test"], depth["test"] > 0
rmse = lambda m: ((((m - true) ** 2) * ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1)).sqrt()
old, new = predict(base), predict(team)
stretch, room = parts["test"].stretch, parts["test"].room
pick = np.random.default_rng(0).integers(0, stretch.max() + 1, (4000, stretch.max() + 1))


def difference(x, y):
    d = (y - x).numpy()
    g = np.bincount(stretch, d)[pick].sum(1) / np.bincount(stretch)[pick].sum(1)
    return f"{x.mean():.3f} > {y.mean():.3f}, difference {d.mean():+.3f} [{np.percentile(g, 2.5):+.3f}, {np.percentile(g, 97.5):+.3f}]"


d_old, d_new = right(old[0], true), right(new[0], true)
print("\nTEST, base > team (95% intervals, whole stretches of recordings redrawn)")
print(f"  d1                          {difference(d_old, d_new)}\n  RMSE                        {difference(rmse(old[0]), rmse(new[0]))}\n"
      f"  RMSE, average of the odds   {difference(rmse(old[1]), rmse(new[1]))}")
print("  d1 per room  " + ", ".join(f"{q} {d_old[room == q].mean():.3f} > {d_new[room == q].mean():.3f}" for q in np.unique(room)))

np.save(os.path.join(a.out, "test_preds.npy"), (new[0][:, None] / FAR).numpy().astype(np.float32))
for q in parts:
    x = packed(team, q)
    for f in (f"{q}_odds.npy", f"{q}_odds_mirror.npy"):
        np.save(os.path.join(a.out, f), x)
json.dump({r: round(float(w), 3) for r, w in zip(runs, team) if w > 0}, open(os.path.join(a.out, "team.json"), "w"), indent=1)
print(f"\nsaved in {a.out}, done after {time.time() - t0:.0f} s")
