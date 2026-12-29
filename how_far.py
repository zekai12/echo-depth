"""How far does the robot move between two recordings? Nobody wrote it down for Berkeley, but two depth maps in a row tell it.

From every depth map one line across the middle is taken, like the scan of a robot vacuum cleaner. Then the earlier line is moved ahead and turned until it fits
best on the later one. In an even corridor the movement ahead can't be seen, so what counts is the middle over many pairs, not a single pair.

  python how_far.py --data ROOMS [--view 85,54] [--part train] [--steps 1,2,4,8]      ROOMS: made by berkeley_rooms.py (every recording has a time: walk and step)

With --path it also works out the whole path, step by step: how well does every movement fit, for every pair of recordings in a row, and which path fits best if
the robot does not jump from one speed to another (Viterbi)? This stands in for the wheel sensors and the gyroscope that a real robot has.
"""
import argparse
import math
import multiprocessing
import os

import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--part", default="train")
p.add_argument("--pairs", type=int, default=1500, help="so many pairs for every number of steps, evenly over the recordings")
p.add_argument("--steps", default="1,2,4", help="so many recordings between the two depth maps (\"\" = only --path)")
p.add_argument("--far", type=float, default=11.5, help="readings from here on are left out (metres)")
p.add_argument("--fastest", type=float, default=1.0, help="largest movement per step that is tried (metres)")
p.add_argument("--save", default="", help="csv file for the movement of every pair")
p.add_argument("--moves", default="", help="text file for five movements from standing still to the fastest usual one, for try_ideas.py --moves and train_bv2.py --remember. Not written if too few pairs fit")
p.add_argument("--every", default="", help="text file for the best gap between the echoes that are remembered: so many recordings that the robot has moved about --gap in between")
p.add_argument("--gap", type=float, default=0.4, help="see --every (metres)")
p.add_argument("--most", type=int, default=5, help="see --every: not more recordings than this")
p.add_argument("--path", default="", help="csv file for the movement of every recording since the one before, all parts (for try_ideas.py --moved)")
p.add_argument("--jobs", type=int, default=4, help="see --path: so many programs side by side")
a = p.parse_args()
TAN = [math.tan(math.radians(float(v) / 2)) for v in a.view.split(",")]
COLS = 128


def line(f):
    """Depth in 128 columns, the middle of what the rows around eye level say. 0 = no reading"""
    d = np.load(f).astype(np.float32) / 1000
    h, w = d.shape
    m = d[int(0.44 * h):int(0.56 * h) + 1]
    m = np.where((m > 0.3) & (m < a.far), m, np.nan)
    m = m[:, ((np.arange(COLS) + 0.5) * w / COLS).astype(int)]
    ok = np.isfinite(m).mean(0) > 0.6
    return np.where(ok, np.nanmedian(np.where(ok, m, 0), 0), 0)


def fit(before, now, ahead, turn):
    """Moves the earlier line into the later picture for every movement on the grid. Share of the points that land within 4% (at least 5 cm) of the later depth.
    before, now: (pairs, COLS). Returns (pairs, movements)"""
    x = (torch.arange(COLS) + 0.5) / COLS * 2 - 1
    A, T = (v.flatten() for v in torch.meshgrid(ahead, turn, indexing="ij"))
    right, front = x * TAN[0] * before, before                                       # (pairs, COLS)
    z = front[:, None] - A[None, :, None]                                            # seen from the new place, then the robot turns to the right by T
    c, s = T.cos()[None, :, None], T.sin()[None, :, None]
    r, z = right[:, None] * c - z * s, right[:, None] * s + z * c
    col = ((r / z.clamp(min=0.05) / TAN[0] + 1) / 2 * COLS).floor().long()
    seen = (before[:, None] > 0) & (z > 0.3) & (z < a.far) & (col >= 0) & (col < COLS)
    there = now[:, None].expand(-1, len(A), -1).gather(2, col.clamp(0, COLS - 1))
    seen &= there > 0
    good = seen & ((there - z).abs() < (0.04 * z).clamp(min=0.05))
    return torch.where(seen.sum(2) >= COLS // 3, good.sum(2) / seen.sum(2).clamp(min=1), torch.zeros(()))


AHEAD, TURN = torch.arange(-0.10, 0.701, 0.02), torch.deg2rad(torch.arange(-24, 24.1, 1.0))


def fine(before, now, ahead, side, turn):
    """Like fit, but finer: the closer the points lie on the later line, the better (within about 2%). The movements to try: metres ahead and to the right, then
    radians to the right, (1 or pairs, movements) each. Returns (pairs, movements), 1 = all points lie on it"""
    x = (torch.arange(COLS) + 0.5) / COLS * 2 - 1
    c, s = turn.cos()[..., None], turn.sin()[..., None]
    r, z = (x * TAN[0] * before)[:, None] - side[..., None], before[:, None] - ahead[..., None]
    r, z = r * c - z * s, r * s + z * c
    at = (r / z.clamp(min=0.05) / TAN[0] + 1) / 2 * COLS - 0.5
    low = at.floor().long()
    part = at - low
    seen = (before[:, None] > 0) & (z > 0.3) & (z < a.far) & (low >= 0) & (low < COLS - 1)
    low = low.clamp(0, COLS - 2)
    line_ = now[:, None].expand(-1, low.shape[1], -1)
    left, right = line_.gather(2, low), line_.gather(2, low + 1)
    seen &= (left > 0) & (right > 0) & ((left - right).abs() < 0.1 * left + 0.05)       # not across an edge
    good = seen / (1 + ((left * (1 - part) + right * part - z) / (0.02 * z + 0.01)) ** 2)
    n = seen.sum(2)
    return torch.where(n >= COLS // 4, good.sum(2) / n.clamp(min=1), torch.zeros(()))


def closer(before, now, ahead, side, turn, steps):
    """Tries the movements around these ones (pairs,), also to the side: small steps (metres, metres, radians). A robot hardly moves to the side, so that costs a little."""
    A, S, T = (v.flatten()[None] for v in torch.meshgrid(*[torch.arange(-n, n + 1) * w for n, w in steps], indexing="ij"))
    A, S, T = ahead[:, None] + A, side[:, None] + S, turn[:, None] + T
    u = fine(before, now, A, S, T)
    k = (40 * u - 0.5 * (S / 0.06) ** 2).argmax(1, keepdim=True)
    return [v.gather(1, k)[:, 0] for v in (A, S, T, u)]


def smooth_path(U):
    """U: (steps, ahead, turn), how well every movement fits. The path that fits best and does not jump: metres ahead and radians to the right for every step"""
    speed = -(0.5 * ((AHEAD[:, None] - AHEAD[None]) / 0.04) ** 2).clamp(max=6)            # usually less than 4 cm and 3 degrees more or less than the step before
    curve = -(0.5 * (torch.rad2deg(TURN[:, None] - TURN[None]) / 3) ** 2).clamp(max=6)
    first = -0.5 * (torch.rad2deg(TURN) / 20) ** 2
    M, came = 40 * U[0] + first, []
    for u in U[1:]:
        m, i = (M[:, None, :] + speed[..., None]).max(0)
        m, j = (m[:, :, None] + curve[None]).max(1)
        came.append((i, j))
        M = m + 40 * u + first
        M = M - M.max()
    v, w = divmod(M.argmax().item(), len(TURN))
    way = [(v, w)]
    for i, j in reversed(came):
        w2 = j[v, w].item()
        v, w = i[v, w2].item(), w2
        way.append((v, w))
    v, w = zip(*reversed(way))
    return AHEAD[list(v)], TURN[list(w)]


def one_walk(files):
    """The movements along recordings that were made one after the other, 200 at a time"""
    torch.set_num_threads(1)
    L = torch.from_numpy(np.stack([line(f) for f in files]).astype(np.float32))
    A, T = (v.flatten()[None] for v in torch.meshgrid(AHEAD, TURN, indexing="ij"))
    none = torch.zeros(1, 1)
    ahead, turn = smooth_path(torch.cat([fine(x, y, A, none, T).unflatten(1, (len(AHEAD), len(TURN))) for x, y in zip(L[:-1].split(8), L[1:].split(8))]))
    out = []
    for x, y, a_, t_ in zip(L[:-1].split(32), L[1:].split(32), ahead.split(32), turn.split(32)):
        s_ = torch.zeros(len(x))
        a_, s_, t_, _ = closer(x, y, a_, s_, t_, ((2, 0.02), (4, 0.03), (3, math.radians(1))))
        a_, s_, t_, _ = closer(x, y, a_, s_, t_, ((2, 0.01), (2, 0.015), (2, math.radians(0.5))))
        out.append(torch.stack(closer(x, y, a_, s_, t_, ((1, 0.005), (1, 0.0075), (1, math.radians(0.25)))), 1))
    return torch.cat(out).tolist()


def whole_path():
    tables = []
    for q in ("train", "val", "test", "before"):
        for d in sorted(os.listdir(a.data)):
            f = os.path.join(a.data, d, q + ".csv")
            if os.path.exists(f):
                t = pd.read_csv(f)
                tables.append(t.assign(place=d, part=t["part"] if q == "before" else q))
    t = pd.concat(tables, ignore_index=True)
    t["time"] = pd.to_numeric(t["time"]).round().astype("int64")
    t = t.sort_values(["part", "place", "time"], kind="stable").reset_index(drop=True)
    new = (t["time"].diff() != 1) | (t["place"] != t["place"].shift()) | (t["part"] != t["part"].shift())
    groups = [g for _, g in t.groupby(new.cumsum())]
    groups = [g.iloc[k:k + 201] for g in groups for k in range(0, max(1, len(g) - 1), 200)]
    groups = [g for g in groups if len(g) > 1]
    lists = [[os.path.join(a.data, x, y) for x, y in zip(g["depth path"], g["depth file name"])] for g in groups]
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        found = pool.map(one_walk, lists, chunksize=1)
    out = pd.concat([g.iloc[1:][["part", "place", "time"]].assign(ahead=[v[0] for v in w], side=[v[1] for v in w], turned=[v[2] for v in w], fits=[v[3] for v in w]) for g, w in zip(groups, found)])
    out.round(4).to_csv(a.path, index=False)
    good = out[out["fits"] > 0.4]
    print(f"the path: {len(out)} steps, {100 * len(good) / len(out):.0f}% of them fit well. From one recording to the next (10, 25, 50, 75, 90%): metres ahead "
          + " ".join(f"{v:.2f}" for v in np.percentile(good["ahead"], (10, 25, 50, 75, 90))) + ", degrees turned " + " ".join(f"{v:.1f}" for v in np.percentile(np.degrees(good["turned"].abs()), (10, 25, 50, 75, 90))), flush=True)


if a.path:
    whole_path()
if not a.steps:
    raise SystemExit
rows = pd.concat([pd.read_csv(os.path.join(a.data, d, a.part + ".csv")).assign(place=d) for d in sorted(os.listdir(a.data)) if os.path.exists(os.path.join(a.data, d, a.part + ".csv"))], ignore_index=True)
walk, step = rows["place"] + (rows["time"] // 1e6).astype(int).astype(str), (rows["time"] % 1e6).round().astype(int).values
number = {k: i for i, k in enumerate(zip(walk, step))}
files = [os.path.join(a.data, d, f) for d, f in zip(rows["depth path"], rows["depth file name"])]
out = []
for n in (int(v) for v in a.steps.split(",")):
    now = [i for i, (w, s) in enumerate(zip(walk, step)) if (w, s - n) in number]
    now = [now[k] for k in np.unique(np.linspace(0, len(now) - 1, min(len(now), a.pairs)).round().astype(int))]
    before = [number[walk[i], step[i] - n] for i in now]
    L = {i: line(files[i]) for i in {*now, *before}}
    X, Y = (torch.from_numpy(np.stack([L[i] for i in v]).astype(np.float32)) for v in (before, now))
    ahead, turn = torch.arange(-0.3, min(a.fastest * n, 4.0) + 0.01, 0.05), torch.deg2rad(torch.arange(-min(15 * n, 45), min(15 * n, 45) + 0.1, 1.0))
    best = [fit(x, y, ahead, turn).max(1) for x, y in zip(X.split(16), Y.split(16))]
    score, at = torch.cat([b.values for b in best]), torch.cat([b.indices for b in best])
    go, by = ahead[at // len(turn)].numpy(), np.degrees(turn[at % len(turn)].numpy())
    ok = score.numpy() > 0.6
    q = lambda v: " ".join(f"{x:6.2f}" for x in np.percentile(v, (10, 25, 50, 75, 90)))
    print(f"{n} step{'s' if n > 1 else ' '}: {ok.sum()} of {len(ok)} pairs fit | metres ahead (10, 25, 50, 75, 90% of the pairs) {q(go[ok])} | degrees turned {q(np.abs(by[ok]))}")
    out.append(pd.DataFrame(dict(recording=now, before=before, steps=n, ahead=go, turned=by, fits=score.numpy())))
out = pd.concat(out)
if a.save:
    out.to_csv(a.save, index=False)
if a.moves or a.every:
    ok = out[(out["fits"] > 0.6) & (out["steps"] == out["steps"].max())]        # over several steps the movement is easier to see
    if len(ok) < 100:
        print("too few pairs fit, nothing written")
    else:
        middle, fast = np.percentile(ok["ahead"] / ok["steps"], (50, 95))
        text = " ".join(f"{v:.2f}" for v in np.linspace(0, min(max(fast, 0.1), a.fastest), 5))
        every = int(np.clip(round(a.gap / max(middle, 0.01)), 1, a.most))
        if a.moves:
            open(a.moves, "w").write(text)
        if a.every:
            open(a.every, "w").write(str(every))
        print(f"the robot moves {middle:.2f} m from one recording to the next (the middle of all pairs), so {['every', 'every second', 'every third', 'every fourth', 'every fifth'][every - 1] if every < 6 else f'one of {every}'} recording is remembered, and every wall is looked up as if it had moved {text} metres per recording")
