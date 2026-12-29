"""A robot that moves hears every wall several times. This script lays what a trained network said about the last few echoes over its answer for the present one,
as robots do it with the maps from their sonars. Nothing is trained.

Every earlier answer says how likely a surface is at every point in front of the place where the robot was back then. If the robot knows how it has moved since,
every point of the present view can be looked up there. The logarithms of the odds are added up, the earlier ones with a smaller weight.

  python map_bv2.py --data ROOMS --path path.csv --odds RUN/test_odds_mirror.npy.gz [more runs, they are combined first] --out FOLDER

--data   made by berkeley_rooms.py: recordings that follow each other (their times say so)
--path   how the robot moved from one recording to the next (how_far.py --path). A real robot knows this from its wheels and a gyroscope
--odds   what a network said about the recordings of --part, one after the other: train_bv2.py --save_preds or try_ideas.py (NAME_odds.npy)

The weight and the number of earlier echoes are chosen on one half of the walks and scored on the other half, and the other way round.

It also draws floor plans (plans.png): all echoes of a walk are laid over each other as seen from above, next to the same plan made from the depth camera. Both
plans are made in the same way and from the same movement: white = free, dark = something stands there, grey = nobody has seen it.
The same in 3D: walk_3d.png and walk_3d.html (to turn around in the browser), without the ceiling, so that one can look in.
And a film of the longest walk, walk.gif: the depth camera, the answer for one echo, the answer with the last echoes laid over it.
"""
import argparse
import gzip
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import echo_model
from odds import centres, decide_cpu

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--path", required=True)
p.add_argument("--odds", required=True, nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--part", default="test")
p.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees")
p.add_argument("--far", type=float, default=12.0)
p.add_argument("--gap", type=float, default=0.33, help="metres between two echoes that are laid over each other. Closer ones say nearly the same")
p.add_argument("--most", type=int, default=5, help="earlier echoes")
p.add_argument("--back", type=int, default=20, help="not more recordings back than this")
p.add_argument("--start", type=int, default=0, help="--odds has so many other recordings first (try_ideas.py: the validation recordings)")
p.add_argument("--plans", type=int, default=6, help="draw the floor plans of so many walks, the longest ones")
p.add_argument("--solids", type=int, default=3, help="draw so many of these walks in 3D, too")
p.add_argument("--film", type=int, default=160, help="recordings in the film (0 = no film)")
p.add_argument("--block", type=float, default=0.1, help="3D: metres per block")
p.add_argument("--cell", type=float, default=0.05, help="floor plans: metres per point")
a = p.parse_args()
TAN = [math.tan(math.radians(float(v) / 2)) for v in a.view.split(",")]
S, MAP = 32, 64                                                                              # points per side: to look for the best weights, to score


def table():
    out = []
    for d in sorted(os.listdir(a.data)):
        f = os.path.join(a.data, d, a.part + ".csv")
        if os.path.exists(f):
            out.append(pd.read_csv(f).assign(place=d))
    return pd.concat(out, ignore_index=True)


def read(f):
    """Odds from a file as logarithms: (recordings, distances, S, S)"""
    x = np.load(gzip.open(f) if f.endswith(".gz") else f)
    out = []
    for v in np.array_split(x, max(1, len(x) // 200)):
        q = torch.from_numpy(v)
        q = (q.float() / 255) ** 2 if q.dtype == torch.uint8 else q.float().softmax(1)      # as odds.pack saves them, or raw numbers
        q = F.avg_pool2d(q, q.shape[-1] // S) if q.shape[-1] > S else F.interpolate(q, size=(S, S), mode="bilinear", align_corners=False)
        out.append((q / q.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-4).log())
    return torch.cat(out)


def others(t):
    """For every recording the last ones that are --gap, 2 x --gap ... of way behind, and the next ones that are as far ahead: two times (recordings, most) row numbers
    (-1 = none), and where the robot was then, seen from where it is now: metres to the right and ahead, radians that it has turned to the right since"""
    steps = pd.read_csv(a.path)
    steps = steps[steps["part"] == a.part] if "part" in steps else steps
    step = pd.to_numeric(t["time"]).round().astype("int64").values
    where, known = echo_model.movement(steps, t["place"].values, step, a.back)
    way = np.hypot(*np.diff(np.concatenate([np.zeros((len(t), 1, 3)), where], 1), axis=1)[..., :2].transpose(2, 0, 1)).cumsum(1) * known
    number = {k: i for i, k in enumerate(zip(t["place"], step))}
    out = []
    for sign in (-1, 1):
        rows, moved = np.full((len(t), a.most), -1), np.zeros((len(t), a.most, 3), np.float32)
        for i, (d, s) in enumerate(zip(t["place"], step)):
            there = [number.get((d, s + sign * n), -1) for n in range(1, a.back + 1)]
            far = way[i] if sign < 0 else np.array([way[j, n] if j >= 0 else 0 for n, j in enumerate(there)])
            for k in range(a.most):
                at = np.flatnonzero(far >= (k + 1) * a.gap)
                if len(at) and there[at[0]] >= 0:
                    j = rows[i, k] = there[at[0]]
                    x, z, by = where[i if sign < 0 else j, at[0]]
                    moved[i, k] = (x, z, by) if sign < 0 else (-x * math.cos(by) - z * math.sin(by), x * math.sin(by) - z * math.cos(by), -by)
        out.append((rows, moved))
    return out


def seen_from(vol, m, c, step):
    """vol: (N, K, S, S), logarithms of odds for the views from earlier places. m: (N, 3), metres to the right and ahead of the earlier place seen from the
    present one, and radians turned to the right since. The same numbers at the points of the present view, 0 where the earlier view does not reach."""
    K = len(c)
    v, z = (torch.arange(S) + 0.5) / S * 2 - 1, c.exp()[None, :, None, None]
    X, Y = (v[None, None, None, :] * TAN[0] * z).expand(1, K, S, S), (v[None, None, :, None] * TAN[1] * z).expand(1, K, S, S)
    right, front, turned = (q[:, None, None, None] for q in m.T)
    dx, dz, cs, sn = X - right, z - front, turned.cos(), turned.sin()
    x, z = dx * cs + dz * sn, -dx * sn + dz * cs
    ok, z = z > 0.15, z.clamp(min=0.15)
    gx, gy, gz = x / z / TAN[0], Y / z / TAN[1], (z.log() - c[0]) / step
    ok = ok & (gx.abs() < 1) & (gy.abs() < 1) & (gz > -0.5) & (gz < K - 0.5)
    at = torch.stack([gx * S / (S - 1), gy * S / (S - 1), gz / (K - 1) * 2 - 1], -1)
    return F.grid_sample(vol[:, None], at, mode="bilinear", padding_mode="border", align_corners=True)[:, 0] * ok


def score(raw, true):
    """d1 and RMSE of every recording"""
    d1, sq = [], []
    for r, t in zip(raw.split(60), true.split(60)):
        r = r if r.shape[-1] == t.shape[-1] else F.interpolate(r, size=t.shape[1:], mode="bilinear", align_corners=False)
        g = decide_cpu(r.softmax(1), a.far)[:, 0]
        ok = t > 0
        n = ok.sum((1, 2)).clamp(min=1)
        d1.append(((torch.maximum(g / t.clamp(min=1e-6), t / g) < 1.25) & ok).sum((1, 2)) / n)
        sq.append((((g - t) ** 2) * ok).sum((1, 2)) / n)
    return torch.cat(d1).numpy(), torch.cat(sq).sqrt().numpy()


t = table()
r = None
true = {S: [], MAP: []}
for d, f in zip(t["depth path"], t["depth file name"]):
    z = np.minimum(np.nan_to_num(np.load(os.path.join(a.data, d, f)).astype(np.float32)) / 1000, a.far)
    for n in true:
        i, j = (((np.arange(n) + 0.5) * s / n).astype(int) for s in z.shape)
        true[n].append(z[i][:, j])
true = {n: torch.from_numpy(np.stack(v)) for n, v in true.items()}
now = sum(read(f)[a.start:a.start + len(t)] for f in a.odds) / len(a.odds)
assert len(now) == len(t), f"{len(now)} answers for {len(t)} recordings"
now = now.log_softmax(1)
c, step = centres(now.shape[1], a.far)
c = c.float()
usual = now.exp().mean((0, 2, 3)).clamp(min=1e-6).log()[None, :, None, None]                 # how often every distance comes up at all: only what an answer says beyond that counts
before, after = others(t)
print(f"{len(t)} recordings, {', '.join(f'{100 * (before[0][:, k] >= 0).mean():.0f}%' for k in range(a.most))} of them have 1 to {a.most} earlier ones, each {a.gap} m farther back", flush=True)
most = [n for n in (1, 2, 3, 5, 8) if n <= a.most]
grid = [(n, w) for n in most for w in (0.1, 0.2, 0.3, 0.45, 0.65)]


def laid_over(s, ns, rows, moved):
    """The sum of what other echoes say beyond the usual, for the recordings s: with the nearest n for every n in ns"""
    add, out = 0, {}
    for k in range(max(ns)):
        j = torch.from_numpy(rows[s, k])                                                     # s: a slice or row numbers
        add = add + seen_from((now - usual)[j.clamp(min=0)], torch.from_numpy(moved[s, k]), c, step) * (j >= 0)[:, None, None, None]
        if k + 1 in ns:
            out[k + 1] = add
    return out


D = np.zeros((len(grid), len(t)))
parts = [slice(i, i + 60) for i in range(0, len(t), 60)]
for s in parts:
    add = laid_over(s, most, *before)
    for g, (n, w) in enumerate(grid):
        D[g, s] = score(now[s] + w * add[n], true[S][s])[0]
print(f"d1 on every second point, with the last 1 to {a.most} earlier echoes (rows) and their weight (columns). Without them {score(now, true[S])[0].mean():.3f}")
print("            " + "".join(f"{w:8.2f}" for w in dict.fromkeys(w for _, w in grid)))
for n in most:
    print(f"  {n} echo{'es' if n > 1 else '  '}  " + "".join(f"{D[g].mean():8.3f}" for g, (m, _) in enumerate(grid) if m == n), flush=True)
walk = pd.factorize(t["place"] + (pd.to_numeric(t["time"]) // 1e6).astype("int64").astype(str))[0]
half = walk % 2
best = [grid[int(D[:, half == h].mean(1).argmax())] for h in (1, 0)]                          # for the walks of half 0 chosen on half 1, and the other way round
base, base_rmse = score(now, true[MAP])
fair, fair_rmse, later, later_rmse = np.zeros((4, len(t)))
for s in parts:
    add, more = (laid_over(s, {n for n, _ in best}, *v) for v in (before, after))
    for h, (n, w) in enumerate(best):
        for D_, R_, q in ((fair, fair_rmse, add[n]), (later, later_rmse, add[n] + more[n])):
            d, r = score(now[s] + w * q, true[MAP][s])
            D_[s], R_[s] = np.where(half[s] == h, d, D_[s]), np.where(half[s] == h, r, R_[s])
per = pd.DataFrame({"w": walk, "d": fair - base}).groupby("w")["d"].agg(["sum", "size"])
pick = np.random.default_rng(0).integers(0, len(per), (2000, len(per)))
draws = per["sum"].values[pick].sum(1) / per["size"].values[pick].sum(1)
print(f"chosen on the other half of the walks (echoes, weight: {best[0]} and {best[1]}): d1 {fair.mean():.3f} instead of {base.mean():.3f}, {100 * (fair - base).mean():+.1f} points "
      f"(95% interval {100 * np.quantile(draws, 0.025):+.1f} to {100 * np.quantile(draws, 0.975):+.1f}), RMSE {fair_rmse.mean():.3f} instead of {base_rmse.mean():.3f} m")
print(f"a map made after the walk, so also with as many later echoes: d1 {later.mean():.3f}, RMSE {later_rmse.mean():.3f} m")
os.makedirs(a.out, exist_ok=True)
np.savez(os.path.join(a.out, "map_scores.npz"), base=base, fair=fair, walk=walk, D=D, grid=np.array(grid))


def ways(steps):
    """Where the robot was at every recording of every walk: a list of (row numbers, metres to the right, metres ahead, radians turned to the right, all seen from
    the start). A walk is cut where the movement is not known for more than five recordings."""
    went = {(r.place, int(round(r.time))): (r.ahead, r.side, r.turned, r.fits) for r in steps.itertuples()}
    out = []
    for w in range(walk.max() + 1):
        x = z = h = lost = 0
        rows_, at = [], []
        for i in np.flatnonzero(walk == w)[np.argsort(pd.to_numeric(t["time"]).values[walk == w])]:
            ahead, side, turned, fits = went.get((t["place"][i], int(round(float(t["time"][i])))), (0, 0, 0, 0))
            lost = 0 if fits >= 0.4 else lost + 1
            if lost > 5 or not rows_:
                if len(rows_) > 1:
                    out.append((rows_, np.array(at)))
                x = z = h = lost = 0
                rows_, at = [], []
            else:
                x, z, h = x + ahead * math.sin(h) + side * math.cos(h), z + ahead * math.cos(h) - side * math.sin(h), h + turned
            rows_.append(i)
            at.append((x, z, h))
        if len(rows_) > 1:
            out.append((rows_, np.array(at)))
    return sorted(out, key=lambda v: -np.hypot(*np.diff(v[1][:, :2], axis=0).T).sum())


def around(place, low, size, reach, cell):
    """The part of a map (its corner is at low) within `reach` metres of a place: where it is in the map, and how far to the right and ahead of the place every point is"""
    cut = [slice(int(np.clip((p - reach - l) / cell, 0, n)), int(np.clip((p + reach - l) / cell, 0, n))) for p, l, n in zip(place, low, size)]
    return tuple(cut), *torch.meshgrid(*(torch.arange(q.start, q.stop) * cell + l - p for q, l, p in zip(cut, low, place)), indexing="ij")


def plan(prob, known, at, usual):
    """prob: (recordings, distances, columns), how likely the first surface at eye level is at every distance. known: (recordings, columns). A map of the logarithms of
    the odds that something stands there: every echo says "free" for the points in front of the surface, "something" for the surface itself, nothing for what is behind it."""
    beyond = lambda q: q.flip(1).cumsum(1).flip(1)
    speaks = lambda q: (q.clamp(min=1e-4) / (beyond(q) - q).clamp(min=1e-4)).log()
    say, sure = speaks(prob) - speaks(usual), beyond(prob)
    reach = 6 * math.hypot(1, TAN[0])                                                        # to the corners of the view, 6 m ahead
    low = at[:, :2].min(0) - reach
    size = np.ceil((at[:, :2].max(0) + reach - low) / a.cell).astype(int)
    total, seen = torch.zeros(*size), torch.zeros(*size)
    K, W = prob.shape[1:]
    for i, (x, z, h) in enumerate(at):
        here, dx, dz = around((x, z), low, size, reach, a.cell)
        right, front = dx * math.cos(h) - dz * math.sin(h), dx * math.sin(h) + dz * math.cos(h)
        col, k = right / front.clamp(min=0.05) / TAN[0], (front.clamp(min=0.05).log() - c[0]) / step
        ok = (front > 0.2) & (front < 6) & (col.abs() < 1) & (k > -0.5) & (k < K - 1)
        u, v = ((col[ok] + 1) / 2 * W).long().clamp(0, W - 1), k[ok].round().long().clamp(0, K - 1)
        good = known[i][u]
        total[here][ok] += say[i, v, u] * sure[i, v, u] * good
        seen[here][ok] += sure[i, v, u] * good
    return total, seen, low


def solid(prob, known, at, usual, v):
    """Like plan, but in 3D. prob: (recordings, distances, S, S), known: (recordings, S, S), v: metres per block. The blocks where something stands and that border on free
    space, as (blocks, 3) numbers to the right, ahead and up, and the place of block 0. Only what is nearer than 5 m counts: the robot comes near everything on its way."""
    beyond = lambda q: q.flip(0).cumsum(0).flip(0)
    speaks = lambda q: (q.clamp(min=1e-4) / (beyond(q) - q).clamp(min=1e-4)).log()
    reach = 5 * math.hypot(1, TAN[0])
    low, (down, up) = at[:, :2].min(0) - reach, (-1.7, 1.2)                                       # metres from the camera: a bit below the floor, and no ceiling, so that one can look in
    nx, nz = np.ceil((at[:, :2].max(0) + reach - low) / v).astype(int)
    height = torch.arange(int((up - down) / v)) * v + down
    total, seen = torch.zeros(nx, nz, len(height)), torch.zeros(nx, nz, len(height))
    for i, (x, z, h) in enumerate(at):
        here, X, Z = around((x, z), low, (nx, nz), reach, v)
        right, front = X * math.cos(h) - Z * math.sin(h), X * math.sin(h) + Z * math.cos(h)
        col = right / front.clamp(min=0.05) / TAN[0]
        ix, iz = torch.nonzero((front > 0.3) & (front < 5) & (col.abs() < 1), as_tuple=True)
        front, col = front[ix, iz], col[ix, iz]
        row = -height[None] / front[:, None] / TAN[1]                                        # the rows of the depth map go down
        k = ((front.log() - c[0]) / step).round().long().clamp(0, prob.shape[1] - 1)[:, None].expand(row.shape)
        r, u = ((row + 1) / 2 * S).long().clamp(0, S - 1), ((col + 1) / 2 * S).long().clamp(0, S - 1)[:, None].expand(row.shape)
        sure = beyond(prob[i])
        w = sure[k, r, u] * known[i][r, u] * (row.abs() < 1)
        total[here][ix, iz] += (speaks(prob[i]) - speaks(usual))[k, r, u] * w
        seen[here][ix, iz] += w
    there, free = (total > 0) & (seen > 0.5), (total < -0.5) & (seen > 0.5)
    near = F.max_pool3d(free.float()[None, None], 3, 1, 1)[0, 0] > 0
    return torch.nonzero(there & near).numpy(), (low[0], low[1], down), (total, seen)


def blocks_picture(b, size, px, colour, way):
    """The blocks (n, 3) seen from above at an angle, as an array, and the blocks `way` in orange. Three sides of every block, the far blocks first"""
    from PIL import Image, ImageDraw
    cs, sn = px * math.cos(math.radians(30)), px * math.sin(math.radians(30))
    at = lambda x, z, y: ((x - z + size[1]) * cs + 5, (size[0] + size[1] - x - z) * sn + (size[2] - y) * px + 5)
    page = Image.new("RGB", (int((size[0] + size[1]) * cs) + 10, int((size[0] + size[1]) * sn + size[2] * px) + 10), "white")
    pen = ImageDraw.Draw(page)
    b = np.r_[np.c_[b, np.zeros(len(b), int)], np.c_[way, np.ones(len(way), int)]]
    for x, z, y, orange in b[np.lexsort((b[:, 2], -(b[:, 0] + b[:, 1])))].tolist():
        rgb = (235, 104, 52) if orange else colour(y)
        for shade, corners in ((1.0, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))), (0.8, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))), (0.62, ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)))):
            pen.polygon([at(x + i, z + j, y + k) for i, j, k in corners], fill=tuple(int(shade * v) for v in rgb))
    return np.asarray(page)


def camera_odds(z):
    """The true depth (n, S, ...) as odds, like the ones of a network: a narrow bell around the measured distance. 0 where the camera has no reading"""
    return torch.exp(-0.5 * ((c.view(1, -1, *[1] * (z.ndim - 1)) - z.clamp(min=0.1).log()[:, None]) / step) ** 2) * (z > 0)[:, None]


def draw(found):
    middle = slice(int(0.44 * S), int(np.ceil(0.56 * S)))
    plans, right = [], []
    for r, at in found:
        ears = now[r][:, :, middle].exp().mean(2)
        z = true[S][r][:, middle]
        eyes = camera_odds(z).sum(2)
        known = (z > 0).float().mean(1) > 0.5
        eyes = eyes / eyes.sum(1, keepdim=True).clamp(min=1e-6)
        flat = lambda q: q.mean((0, 2), keepdim=True).expand(1, -1, q.shape[2])
        both = [plan(q, k, at, u) for q, k, u in ((eyes, known, flat(eyes[known.any(1)])), (ears, torch.ones_like(known), flat(now[:, :, middle].exp().mean(2))))]
        sure = (both[0][0].abs() > 1) & (both[0][1] > 1) & (both[1][1] > 1)
        wall, says = both[0][0][sure] > 0, both[1][0][sure] > 0
        right.append(((says & wall).sum() / wall.sum().clamp(min=1), (~says & ~wall).sum() / (~wall).sum().clamp(min=1)))
        there = ((both[0][1] > 0.5) | (both[1][1] > 0.5)).numpy()
        cut = [slice(max(0, v[0] - 10), v[-1] + 11) for v in (np.flatnonzero(there.any(1)), np.flatnonzero(there.any(0)))]
        plans.append([(torch.where(seen > 0.5, torch.sigmoid(m / 2), torch.full_like(m, 0.3))[cut[0], cut[1]].numpy().T, [low[k] + cut[k].start * a.cell for k in (0, 1)]) for m, seen, low in both])
    high = [min(1.5, max(0.35, p[0][0].shape[0] / p[0][0].shape[1])) for p in plans]
    fig, axes = plt.subplots(len(found), 2, figsize=(12, 6 * sum(high) + 0.6 * len(high)), squeeze=False, dpi=110, gridspec_kw={"height_ratios": high})
    for line, (r, at), pair in zip(axes, found, plans):
        for ax, (m, low), name in zip(line, pair, ("depth camera", "echoes")):
            ax.imshow(m, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=(low[0], low[0] + m.shape[1] * a.cell, low[1], low[1] + m.shape[0] * a.cell), interpolation="nearest")
            ax.plot(at[:, 0], at[:, 1], color="#eb6834", lw=1.5)
            ax.plot(*at[0, :2], "o", color="#eb6834", ms=6)
            ax.set_title(f"{name}: {len(r)} recordings, {np.hypot(*np.diff(at[:, :2], axis=0).T).sum():.0f} m of way", fontsize=10)
            ax.set_xlabel("metres")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "plans.png"))
    w, f = (100 * float(np.mean([q[i] for q in right])) for i in (0, 1))
    print(f"floor plans of {len(found)} walks: of the places where the camera sees something the echoes mark {w:.0f}%, of the free places they leave {f:.0f}% free (guessing: the two add up to 100%)")



def draw_3d(found):
    data, rows_ = [], []
    colours = matplotlib.colormaps["viridis"]
    for r, at in found:
        z = true[S][r]
        eyes = camera_odds(z)
        eyes = eyes / eyes.sum(1, keepdim=True).clamp(min=1e-6)
        flat = lambda q: q.mean((0, 2, 3))[:, None, None].expand(-1, S, S)
        both = [solid(q, k, at, u, a.block) for q, k, u in ((eyes, z > 0, flat(eyes)), (now[r].exp(), torch.ones_like(z, dtype=torch.bool), flat(now.exp())))]
        name = f"{len(r)} recordings, {np.hypot(*np.diff(at[:, :2], axis=0).T).sum():.0f} m of way"
        if not all(len(b) for b, _, _ in both):
            continue
        way = np.unique(np.round((np.c_[at[:, :2], np.zeros(len(at))] - np.array(both[0][1])) / a.block).astype(int), axis=0)       # the camera of the robot, drawn as orange blocks
        first, last = np.min([way.min(0)] + [b.min(0) for b, _, _ in both], 0), np.max([way.max(0)] + [b.max(0) for b, _, _ in both], 0)
        px = max(3, min(12, int(1500 / ((last - first)[:2].sum() * 0.87))))
        tall = both[0][2][0].shape[2]
        paint = lambda y: [255 * v for v in colours((y + first[2]) / tall)[:3]]
        rows_.append((name, [blocks_picture(b - first, last - first + 1, px, paint, way - first) for b, _, _ in both]))
        data.append(dict(name=name, views=[dict(title=t, **{k: [round(float(v), 2) for v in b[:, i] * a.block + low[i]] for i, k in enumerate("xyz")}) for t, (b, low, _) in zip(("depth camera", "echoes"), both)],
                         way=[[round(float(v), 2) for v in at[:, i]] for i in (0, 1)]))
    if not data:
        return print("no 3D pictures, because nothing was found")
    high = [p[0].shape[0] / p[0].shape[1] for _, p in rows_]
    fig, axes = plt.subplots(len(rows_), 2, figsize=(16, 8 * sum(high) + 0.6 * len(high)), squeeze=False, dpi=110, gridspec_kw={"height_ratios": high})
    for line, (name, pair) in zip(axes, rows_):
        for ax, picture, what in zip(line, pair, ("depth camera", "echoes")):
            ax.imshow(picture)
            ax.set_title(f"{what}: {name}", fontsize=11)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "walk_3d.png"))
    with open(os.path.join(a.out, "walk_3d.html"), "w") as fh:
        fh.write(PAGE.replace("DATA", json.dumps(data, separators=(",", ":")), 1).replace("SIZE", str(a.block), 1))
    print(f"saved plans.png, walk_3d.png and walk_3d.html ({len(data)} walks in 3D)")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>A walk in 3D, drawn from echoes</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head><body style="font-family:sans-serif;margin:24px">
<h2>A walk through the building: depth camera against echoes</h2>
<p>All recordings of one walk laid over each other. Drag to rotate (both views turn together), scroll to zoom. The ceiling is left out, so that one can look in. The colour shows the height, the orange line is the way of the robot.
The movement of the robot was worked out from the depth maps, for both views. Data: Brunetto et al., CC BY-SA 4.0.</p>
<p>Walk: <select id="walk"></select></p><div id="view" style="height:680px"></div>
<script>
const walks = DATA, BLOCK = SIZE, el = id => document.getElementById(id);
let camera = {eye: {x: -0.9, y: -1.3, z: 1.1}}, busy = false;
function draw() {
  const walk = walks[el('walk').value], n = 2, layout = {margin: {l: 0, r: 0, t: 40, b: 0}, showlegend: false, annotations: []}, traces = [];
  walk.views.forEach((v, c) => {
    const scene = 'scene' + (c ? c + 1 : '');
    layout[scene] = {domain: {x: [c / n, (c + 1) / n]}, camera, aspectmode: 'data', xaxis: {title: {text: 'm'}}, yaxis: {title: {text: 'm'}}, zaxis: {title: {text: 'height (m)'}}};
    layout.annotations.push({text: v.title, font: {size: 16}, x: (c + 0.5) / n, xanchor: 'center', y: 1, yanchor: 'bottom', xref: 'paper', yref: 'paper', showarrow: false});
    traces.push({type: 'scatter3d', mode: 'markers', x: v.x, y: v.y, z: v.z, hoverinfo: 'skip', marker: {size: 3, symbol: 'square', color: v.z, colorscale: 'Viridis', cmin: -1.7, cmax: 1.2}, scene});
    traces.push({type: 'scatter3d', mode: 'lines', x: walk.way[0], y: walk.way[1], z: walk.way[0].map(() => 0), hoverinfo: 'skip', line: {color: '#eb6834', width: 6}, scene});
  });
  Plotly.newPlot('view', traces, layout, {displaylogo: false, responsive: true}).then(() => el('view').on('plotly_relayout', e => {
    const key = Object.keys(e).find(name => name.endsWith('.camera'));
    if (!key || busy) return;
    busy = true; camera = e[key];
    Plotly.relayout('view', {'scene.camera': camera, 'scene2.camera': camera}).then(() => busy = false);
  }));
}
walks.forEach((w, n) => el('walk').add(new Option(w.name, n)));
el('walk').onchange = draw;
draw();
</script></body></html>"""


def film(r):
    """Three pictures side by side for every recording of a walk. Near = yellow, far = blue, white = no reading"""
    from PIL import Image, ImageDraw, ImageFont
    n, w = best[0]
    colours = matplotlib.colormaps["viridis_r"]
    high = 150
    wide = int(high * TAN[0] / TAN[1])
    font = ImageFont.load_default(size=14)
    frames = []
    for i in range(0, len(r), 30):
        i = r[i:i + 30]
        q = now[i]
        see = [true[MAP][i]] + [decide_cpu(F.interpolate(v, size=(MAP, MAP), mode="bilinear", align_corners=False).softmax(1), a.far)[:, 0] for v in (q, q + w * laid_over(i, {n}, *before)[n])]
        for k in range(len(i)):
            page = Image.new("RGB", (3 * wide + 20, high + 24), "white")
            for c_, (v, name) in enumerate(zip(see, ("depth camera", "one echo", f"with {n} earlier echo{'es' if n > 1 else ''}"))):
                z = v[k].numpy()
                rgb = (255 * colours(np.log2(np.clip(z, 0.5, 8) / 0.5) / 4)[..., :3]).astype(np.uint8)
                rgb[z <= 0] = 255
                page.paste(Image.fromarray(rgb).resize((wide, high), Image.Resampling.NEAREST), (c_ * (wide + 10), 24))
                ImageDraw.Draw(page).text((c_ * (wide + 10) + 4, 3), name, "black", font)
            frames.append(page.quantize(64, dither=Image.Dither.NONE))
    frames[0].save(os.path.join(a.out, "walk.gif"), save_all=True, append_images=frames[1:], duration=250, loop=0)
    print(f"saved walk.gif, {len(frames)} recordings, twice as fast as in reality")


if a.plans:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = pd.read_csv(a.path)
    found = ways(steps[steps["part"] == a.part] if "part" in steps else steps)
    if found:
        draw(found[:a.plans])
        draw_3d(found[:a.solids])
        if a.film:
            film(np.array(found[0][0][:a.film]))
    else:
        print("no floor plans, because the movement of the robot is not known")
