"""Moves depth maps to the moment when the sound was recorded.

If the sound was always recorded a little later (or earlier) than the depth map, the robot has moved in between and the two do not show the same view. why_bv2.py
measures this delay in steps (1 step = from one recording to the next). Here every depth map is replaced by the view from the place where the robot was when it
listened: the points of the maps before and after that moment are moved along the way of the robot, and where both know a point the nearer moment counts.

  python berkeley_rooms.py --bv1 ... --out ROOMS --before 1 --after 1      (val and test need their neighbours, too)
  python how_far.py --data ROOMS --path path.csv --steps ""                (how the robot moved, from the depth maps)
  python same_moment.py --data ROOMS --path path.csv --later 0.4           (0.4 = the sound comes 0.4 steps after the depth map, below 0 = before it)

The maps of the camera stay in the folder camera_depth. Where the movement is not known the map stays as it is.
"""
import argparse
import multiprocessing
import os
import shutil

import numpy as np
import pandas as pd


def seen_after(z, ahead, side, turn, tan, size=256):
    """The depth map z (metres, 0 = no reading) as the camera would see it after the robot has moved: metres ahead and to the right, then radians to the right."""
    h, w = z.shape
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, (np.arange(h) + 0.5) / h * 2 - 1)
    r, d, f = x * tan[0] * z - side, y * tan[1] * z, z - ahead
    c, s = np.cos(turn), np.sin(turn)
    r, f = r * c - f * s, r * s + f * c
    ok = (z > 0) & (f > 0.1)
    r, d, f = r[ok], d[ok], f[ok]
    i, j = np.floor((d / f / tan[1] + 1) / 2 * size).astype(int), np.floor((r / f / tan[0] + 1) / 2 * size).astype(int)
    ok = (i >= 0) & (i < size) & (j >= 0) & (j < size)
    out = np.full((size, size), np.inf)
    np.minimum.at(out, (i[ok], j[ok]), f[ok])                                               # the nearest thing hides what is behind it
    return np.where(np.isfinite(out), out, 0)


def between(a, b, ahead, side, turn, part, tan, size=128):
    """The view between two recordings. part: 0 = the first one, 1 = the second one. ahead, side, turn: how the robot moved from the first to the second."""
    A = seen_after(a, part * ahead, part * side, part * turn, tan, size)
    c, s, rest = np.cos(turn), np.sin(turn), 1 - part                                       # the way back from the second place, seen from there
    B = seen_after(b, -rest * (side * s + ahead * c), -rest * (side * c - ahead * s), -rest * turn, tan, size)
    first, second = (A, B) if part <= 0.5 else (B, A)
    return np.where(first > 0, first, second)


def one(job):
    old, neighbour, move, part, new, tan = job
    a, b = (np.load(f).astype(np.float32) / 1000 for f in (old, neighbour))
    z = between(a, b, *move, part, tan)
    np.save(new, (z * 1000).round().astype(np.uint16))
    return float((z > 0).mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--later", type=float, required=True, help="so many steps after the depth map was the sound recorded (from -1 to 1)")
    p.add_argument("--view", default="85,54")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    assert -1 <= a.later <= 1
    tan = [np.tan(np.radians(float(v) / 2)) for v in a.view.split(",")]
    moves = {(r.part, r.place, int(r.time)): (r.ahead, r.side, r.turned) for r in pd.read_csv(a.path).itertuples() if r.fits >= 0.4}
    jobs, n = [], 0
    for d in sorted(os.listdir(a.data)):
        have = {q: pd.read_csv(f) for q in ("train", "val", "test", "before") if os.path.exists(f := os.path.join(a.data, d, q + ".csv"))}
        if not have:
            continue
        keep, now = os.path.join(a.data, d, "camera_depth"), os.path.join(a.data, d, "depth")
        if not os.path.exists(keep):
            shutil.move(now, keep)
        os.makedirs(now, exist_ok=True)
        t = pd.concat([v.assign(part=v["part"] if q == "before" else q) for q, v in have.items()], ignore_index=True)
        t["time"] = pd.to_numeric(t["time"]).round().astype("int64")
        name = {(q, s): f for q, s, f in zip(t["part"], t["time"], t["depth file name"])}
        for (q, s), f in name.items():
            n += 1
            first, second = (s, s + 1) if a.later >= 0 else (s - 1, s)
            move = moves.get((q, d, second))
            if move is None or (q, first) not in name or (q, second) not in name or a.later == 0:
                shutil.copyfile(os.path.join(keep, f), os.path.join(now, f))
            else:
                jobs.append((os.path.join(keep, name[q, first]), os.path.join(keep, name[q, second]), move, a.later if a.later >= 0 else 1 + a.later, os.path.join(now, f), tan))
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        known = pool.map(one, jobs, chunksize=16)
    print(f"{len(jobs)} of {n} depth maps moved to the moment of the sound, {abs(a.later):.2f} steps {'later' if a.later >= 0 else 'earlier'}. Distance known for {100 * np.mean(known):.0f}% of the points")
