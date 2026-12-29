"""What if the robot remembers? A robot never listens only once. It moves on a little, listens again, and still knows its last answers.

Takes saved odds (train_bv2.py --bins --save_preds) of recordings from Berkeley, where the recordings of one walk follow each other, and
multiplies the odds of every recording with those of the recordings just before it on the same walk. Older answers count less: weight, weight
squared, and so on. No network is trained. This is the simplest form of what mapping robots do all the time (they also know how far they have
moved, which the data set does not tell).

This is an easier task than one single echo, so these scores must not be compared with the published ones. How many earlier recordings
and which weight: chosen on every other walk, scored on the walks in between, then the other way round.

  python moving_bv2.py --authors_code DIR --data ROOMS --runs RUN RUN ... --max_depth 12

Data and metrics: Brunetto et al., IROS 2023, https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--authors_code", required=True)
p.add_argument("--data", required=True, help="made by berkeley_rooms.py with --n_test 0, so that no test recording is missing in between")
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--max_depth", type=float, default=12.0)
p.add_argument("--odds", default="test_odds_mirror.npy")
a = p.parse_args()
sys.path.insert(0, a.authors_code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_criterion import compute_errors  # noqa: E402
from odds import decide, decide_cpu, unpack  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
look = lambda q: (decide_cpu if dev == "cpu" else decide)(q, a.max_depth)
place = next(d for d in sorted(os.listdir(a.data)) if os.path.exists(os.path.join(a.data, d, "test.csv")))
rows = pd.read_csv(os.path.join(a.data, place, "test.csv"))
walk, step = (rows["time"] // 1e6).astype(int).values, (rows["time"] % 1e6).astype(int).values
true = np.stack([np.load(os.path.join(a.data, d, f)) for d, f in zip(rows["depth path"], rows["depth file name"])]).astype(np.float32) / 1000  # 256 x 256, metres
true = np.minimum(true, a.max_depth)

logs = 0
for r in a.runs:
    f = os.path.join(r, a.odds)
    q = np.load(f) if os.path.exists(f) else np.load(gzip.open(f + ".gz"))
    assert len(q) == len(rows), f"{r} has {len(q)} answers for {len(rows)} recordings"
    logs = logs + torch.cat([torch.log((torch.from_numpy(v).float() / 255) ** 2 + 1e-4).half() for v in np.array_split(q, max(1, len(q) // 64))]) / len(a.runs)
number = {ws: i for i, ws in enumerate(zip(walk, step))}
neighbour = {k: np.array([number.get((w, s + k), -1) for w, s in zip(walk, step)]) for k in range(-8, 9)}  # the recording k steps later on the same walk, -1 = there is none


def together(i, back, weight, ahead=False):
    """The odds of recordings i, multiplied with those of the `back` recordings before each (and after it, if ahead)."""
    total, size = logs[i].float(), torch.ones(len(i), 1, 1, 1)
    for k in range(1, back + 1):
        for other in ([neighbour[-k][i]] + ([neighbour[k][i]] if ahead else [])):
            w = torch.from_numpy((other >= 0) * weight ** k).float()[:, None, None, None]
            total, size = total + w * logs[np.maximum(other, 0)].float(), size + w
    return (total / size).softmax(1)


small = torch.from_numpy(true[:, 2::4, 2::4].copy())


def quick(back, weight, ahead=False):
    """d1 of every recording on every fourth row and column, to choose with."""
    out = []
    for i in np.array_split(np.arange(len(rows)), max(1, len(rows) // 64)):
        d, t = look(together(i, back, weight, ahead).to(dev))[:, 0].cpu(), small[i]
        out.append((((torch.maximum(d / t.clamp(min=1e-6), t / d) < 1.25) & (t > 0)).sum((1, 2)) / (t > 0).sum((1, 2)).clamp(min=1)).numpy())
    return np.concatenate(out)


def full(some, back, weight, ahead=False):
    """The authors' scores of these recordings: d1 and RMSE."""
    out = []
    for i in np.array_split(some, max(1, len(some) // 16)):
        q = torch.nn.functional.interpolate(together(i, back, weight, ahead).to(dev), size=true.shape[1:], mode="bilinear", align_corners=False)
        out += [compute_errors(t, d) for t, d in zip(true[i], look(q / q.sum(1, keepdim=True))[:, 0].cpu().numpy())]
    return np.array(out)[:, [2, 1]]


half = pd.factorize(walk)[0] % 2 == 0
alone = full(np.arange(len(rows)), 0, 0.0)
print(f"{len(rows)} recordings from {len(set(walk))} walks, {len(a.runs)} networks. {np.mean(neighbour[-1] >= 0):.0%} of the recordings have one just before them")


def same(i, j):
    """Share of the pixels whose true distance differs by less than 25% between recordings i and j."""
    u, v = small[i], small[j]
    k = (u > 0) & (v > 0)
    return ((torch.maximum(u / v.clamp(min=1e-6), v / u.clamp(min=1e-6)) < 1.25) & k).sum() / k.sum()


mix = np.random.default_rng(0).permutation(len(rows))
mix = mix[np.argsort(walk[mix], kind="stable")]                                             # any two recordings of the same walk
far = {k: neighbour[-k] >= 0 for k in (1, 2, 4, 8)}
print("how much of the true picture stays the same (within 25%): " + ", ".join(f"{same(np.flatnonzero(v), neighbour[-k][v]):.0%} after {k}" for k, v in far.items() if v.any())
      + f" recordings, {same(mix[1:][walk[mix[1:]] == walk[mix[:-1]]], mix[:-1][walk[mix[1:]] == walk[mix[:-1]]]):.0%} between any two of the same walk")
print("d1 on every fourth row and column, older answers count weight, weight squared ... as much")
for ahead in (False, True):
    ways = [(0, 0.0)] + [(n, w) for n in (1, 2, 4, 8) for w in (0.25, 0.5, 0.75, 1.0)]
    d1 = {s: quick(*s, ahead) for s in ways}
    print("\nremembers the recordings before" + (" and after (when the whole walk is over)" if ahead else ""))
    print("  how many   weight " + "    ".join(f"{w:.2f}" for w in (0.25, 0.5, 0.75, 1.0)))
    print(f"  none              {d1[0, 0.0].mean():.3f}")
    for n in (1, 2, 4, 8):
        print(f"  {n}                 " + "   ".join(f"{d1[n, w].mean():.3f}" for w in (0.25, 0.5, 0.75, 1.0)))
    pick = [max(ways, key=lambda s: d1[s][h].mean()) for h in (half, ~half)]
    score = np.zeros((len(rows), 2))
    for way, other in zip(pick, (~half, half)):
        score[other] = full(np.flatnonzero(other), *way, ahead)
    gain, size = np.bincount(pd.factorize(walk)[0], score[:, 0] - alone[:, 0]), np.bincount(pd.factorize(walk)[0])
    draw = np.random.default_rng(0).integers(0, len(size), (5000, len(size)))
    low, high = np.percentile(gain[draw].sum(1) / size[draw].sum(1), [2.5, 97.5])
    print(f"  chosen on one half of the walks, scored on the other: {pick[0]} and {pick[1]} (how many, weight)")
    print(f"  one echo: d1 {alone[:, 0].mean():.3f}, RMSE {alone[:, 1].mean():.3f} m. With memory: d1 {score[:, 0].mean():.3f}, RMSE {score[:, 1].mean():.3f} m. Difference in d1 {score[:, 0].mean() - alone[:, 0].mean():+.3f} [{low:+.3f}, {high:+.3f}]", flush=True)
