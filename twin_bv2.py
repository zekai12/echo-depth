"""What do the loudspeaker and the ears of the robot do to an echo from every direction? Measured from the recordings themselves.

The depth maps show the walls, the floor and the ceiling. So for each of them it is known when its echo comes back and from which direction. At that
moment this script measures how loud the echo is at 12 pitches in each ear, next to the direct sound, and takes the middle value of hundreds of
recordings: loudspeaker x wall x ear for this direction. Where the loudspeaker sits comes out as well, because echoes from its side come a little earlier.
The camera never sees what is behind the robot. But it sees walls that pass by the robot, and the nearest point of such a wall can be up to 115 degrees
to the side. So only the last part is not known, straight behind.

simulate_rooms.py --twin takes the result: simulated rooms, heard by a copy of the real recorder (engineers call that a digital twin) and not by made up ears.

  python twin_bv2.py --data /tmp/rooms --rig rig.npz --view 85,54 --ears 0.235 --out DIR     (rig.npz is from listen_bv2.py)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import sound

SR, C = sound.SR, sound.SPEED
STEPS = np.arange(-105, 106, 15)                       # directions of walls in degrees, + = right: for the moments of the echoes,
AZ = np.arange(-115, 116, 5)                         # and for their loudness (two drivers side by side in the loudspeaker make high pitches change every few degrees). Beyond 90: walls that pass by the robot and go on behind it
AT = np.r_[AZ, 999, -999]                            # 999 = the floor, -999 = the ceiling
PITCH = np.linspace(0, 22050, 12)
FLOOR, CEILING = len(AZ), len(AZ) + 1
DOWN = np.array([20.0, 30.0, 40.0, 52.0])            # echoes off a wall and the floor come from so many degrees below
EARLY, LATE = 100, 40                                # an echo may come so many samples (0.77 m and 0.31 m of way) before and after the moment that the depth map says: camera, ears and loudspeaker sit in different places


def flat_parts(z, tan, tilt=0.0, far=11.5):
    """The flat walls in a depth map (metres, 0 = unknown): list of (direction in degrees, distance, share of the picture), and the distances of the floor and the ceiling
    (nan = not seen). Distances are from the camera at a right angle to the wall. tan: half the field of view (width, height)."""
    k = [((np.arange(64) + 0.5) * s / 64).astype(int) for s in z.shape]
    y, x = np.meshgrid(*[(v + 0.5) / s * 2 - 1 for v, s in zip(k, z.shape)], indexing="ij")                         # exact places of the pixels, from -1 to 1
    z = z[k[0]][:, k[1]]
    ok = (z > 0.2) & (z < far)
    near = np.stack([np.roll(np.where(ok, z, np.nan), (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)])     # the middle of 9 neighbours: real maps are rough
    z = np.where(ok, np.nanmedian(near, 0), 0)
    P = np.stack([x * tan[0] * z, y * tan[1] * z, z], -1) @ np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
    mid, r = P[2:-2, 2:-2], np.linalg.norm(P[2:-2, 2:-2], axis=-1)
    left, right, up, down = P[2:-2, :-4], P[2:-2, 4:], P[:-4, 2:-2], P[4:, 2:-2]
    n = np.cross(right - left, down - up)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    off = np.max([np.abs((n * (v - mid)).sum(-1)) for v in (left, right, up, down)], 0)                              # how far the neighbours are off the plane
    good = ok[2:-2, 2:-2] & ok[2:-2, :-4] & ok[2:-2, 4:] & ok[:-4, 2:-2] & ok[4:, 2:-2] & (off < 0.02 * r)
    d = (n * mid).sum(-1)
    n, d, total, walls = n * np.sign(d)[..., None], np.abs(d), ok.sum() + 1, []
    wall = good & (np.abs(n[..., 1]) < 0.25) & (d > 0.25)
    az, p, here, r = np.degrees(np.arctan2(n[..., 0], n[..., 2]))[wall], d[wall], mid[wall][:, [0, 2]], r[wall]
    for _ in range(5):
        if len(p) < 40:
            break
        H, a, b = np.histogram2d(az, np.log(p), (np.arange(-180, 181, 6), np.arange(np.log(0.25), np.log(14), 0.06)))
        H = H + np.roll(H, 1, 0); H = H + np.roll(H, 1, 1)
        i, j = np.unravel_index(H.argmax(), H.shape)
        q, w = np.radians(a[i]), np.exp(b[j])
        m = (np.abs(az - a[i]) < 12) & (np.abs(np.log(p / w)) < 0.12)
        for _ in range(3):                                                                                          # a straight line through the points, seen from above
            if m.sum() < 0.02 * total:
                break
            u = 1 / r[m] ** 2
            c = (u[:, None] * here[m]).sum(0) / u.sum()
            v = np.linalg.eigh(((here[m] - c) * u[:, None]).T @ (here[m] - c))[1][:, 0]
            v = v * np.sign(v @ c)
            q, w = np.arctan2(v[0], v[1]), v @ c
            m = (np.abs(here @ v - w) < 0.02 * r + 0.02) & (np.abs((az - np.degrees(q) + 180) % 360 - 180) < 20)
        if m.sum() < 0.02 * total:
            break
        walls.append((np.degrees(q), w, m.sum() / total))
        m |= (np.abs(az - np.degrees(q)) < 12) & (np.abs(np.log(p / max(w, 0.1))) < 0.12)
        az, p, here, r = az[~m], p[~m], here[~m], r[~m]
    level = [np.median(d[m]) if (m := good & (s * n[..., 1] > 0.95)).sum() > 0.01 * total else np.nan for s in (1, -1)]
    return walls, *level


def look(maps, tan, tilt=0.0, high=np.nan):
    """All flat walls in these depth maps (metres): (number of the map, direction, distance)"""
    out = []
    for i, z in enumerate(maps):
        walls, floor, ceiling = flat_parts(z, tan, tilt)
        out += [(i, a, p) for a, p, _ in walls if abs(a) < 120] + [(i, 999, high if np.isfinite(high) else floor), (i, -999, ceiling)]
    out = np.array(out)
    return out[np.isfinite(out[:, 2]) & (out[:, 2] > 0.35) & (out[:, 2] < 6)]


def short_clicks(W):
    """Recordings (n, 2 ears, samples), torch, that begin a little before the direct sound -> clicks with the direct sound at sound.START, size 1"""
    W = W[..., :sound.START + int(2 * 7 / C * SR)]
    quiet = sound.no_rumble(W)[..., :sound.SEARCH + sound.LONG]
    W = sound.line_up(W, sound.starts(quiet, sound.direct_sound(quiet)).float().mean(1).round().long())
    X = sound.clicks(W, sound.direct_sounds(W)).numpy()
    return X / np.abs(X[..., sound.START - 8:sound.START + 9]).max(-1, keepdims=True)


def measure(X, walls, ears, say=print, place=None):
    """X: clicks (recordings, 2 ears, samples), the direct sound at sound.START with size 1. walls: see look.
    place: the five numbers v below if they are known, as in simulated recordings. Returns the table."""
    rec, az, p = walls[:, 0].astype(int), walls[:, 1], walls[:, 2]
    flat = np.abs(az) < 999
    a = np.radians(np.where(flat, az, 0))
    N = np.stack([np.where(flat, np.sin(a), 0), np.where(az == 999, 1, np.where(az == -999, -1, 0)), np.where(flat, np.cos(a), 0)], 1)  # right, down, ahead
    which = np.where(flat, np.abs(az[:, None] - STEPS).argmin(1), np.where(az == 999, 98, 99))
    soft = np.hanning(9) / np.hanning(9).sum()
    S = np.apply_along_axis(lambda v: np.convolve(v, soft, "same"), 2, np.pad(np.abs(X), ((0, 0), (0, 0), (0, 300))))
    S[..., :sound.START + 50] = 0                                                                                  # that is still the direct sound
    X = np.pad(X, ((0, 0), (0, 0), (0, 300)))
    due = [sound.START + (2 * p - s * ears / 2 * N[:, 0]) / C * SR for s in (-1, 1)]                               # sample of the echo in the left and in the right ear, if the loudspeaker sat between the ears
    A, L, W = [], [], []
    for b in (*range(len(STEPS)), 98, 99):                                                                         # by how much do the echoes from each direction come earlier? Near and far walls apart: the camera may measure too long or too short
        for lo, hi in ((0.35, 1.2), (1.2, 2.2), (2.2, 6)):
            m = np.flatnonzero((which == b) & (p >= lo) & (p < hi))
            if len(m) < 15:
                continue
            line = np.mean([np.minimum(S[rec[m], e][np.arange(len(m))[:, None], np.round(due[e][m]).astype(int)[:, None] + np.arange(-EARLY, LATE + 1)] * 2 * p[m, None], 1.5).mean(0) for e in (0, 1)], 0)
            clear = line.max() / np.median(line)
            if clear > 2:
                top = np.maximum(line - (line.max() + np.median(line)) / 2, 0)                                      # the middle of the hill, it is flat if the camera moves up and down a little
                a, b_ = [np.flatnonzero(np.r_[True, top[:line.argmax() + 1] == 0]).max() - 1, line.argmax() + np.flatnonzero(np.r_[top[line.argmax():] == 0, True]).min()]
                at = np.arange(max(a, 0), min(b_ + 1, EARLY + LATE + 1))
                A.append(np.r_[N[m].mean(0), -1, 2 * p[m].mean()]); L.append(((at * top[at]).sum() / top[at].sum() - EARLY) / SR * C); W.append(np.sqrt(len(m)) * (clear - 1))
    A, L, W = (np.array(A), np.array(L), np.array(W)) if len(L) else (np.zeros((1, 5)), np.zeros(1), np.zeros(1))
    v = np.linalg.lstsq(np.r_[A * W[:, None], np.diag([1, 1, 1, 1, 100])], np.r_[L * W, 0, 0, 0, 0.12, 0], rcond=None)[0] if place is None else place
    say(f"the loudspeaker is {abs(100 * v[0]):.0f} cm to the {'left' if v[0] > 0 else 'right'}, {abs(100 * v[1]):.0f} cm {'above' if v[1] > 0 else 'below'} and {abs(100 * v[2]):.0f} cm {'behind' if v[2] > 0 else 'ahead of'} "
        f"the middle between the ears (if that is where the camera is), its direct sound has {100 * v[3]:.0f} cm to go")
    fits = np.sqrt((((A @ v - L) * W) ** 2).sum() / (W ** 2).sum())
    say(f"distances that the depth camera measures are {100 * v[4]:+.1f}% off, or sound was that much faster than {C:g} m/s. The moments of {len(L)} groups of echoes fit within {100 * fits:.1f} cm")
    T = [t + (N @ v[:3] - v[3] + 2 * p * v[4]) / C * SR for t in due]
    alone = np.array([np.sort(np.abs(T[0][rec == r] - t))[1] if (rec == r).sum() > 1 else 999 for r, t in zip(rec, T[0])]) > 35       # no other wall at the same moment
    window, F = np.hanning(45), np.fft.rfftfreq(256, 1 / SR)

    def pitches(cut):
        M = np.abs(np.fft.rfft(cut * window, 256))
        return 20 * np.log10(np.stack([np.sqrt((M[..., np.abs(F - f) < 1100] ** 2).mean(-1)) for f in PITCH], -1) + 1e-6)
    own = np.median(pitches(X[:, :, sound.START - 22:sound.START + 23]), 0)
    hears, spread, count = np.full((2, len(AT), 12), np.nan), np.full((2, len(AT), 12), np.nan), np.zeros(len(AT), int)
    for b in range(len(AT)):
        m = np.flatnonzero((np.abs(az - AT[b]) < 5.1) & alone & (p < 4.5))
        count[b] = len(m)
        close = m[np.abs(az[m] - AT[b]) < 2.6]                                                                     # with enough walls only the closest directions: high pitches change every few degrees
        m = close if len(close) >= 40 else m
        if len(m) < 12:
            continue
        for e in (0, 1):
            t = np.round(T[e][m]).astype(int)
            t = t + S[rec[m], e][np.arange(len(m))[:, None], t[:, None] + np.arange(-6, 7)].argmax(1) - 6
            dB = pitches(X[rec[m], e][np.arange(len(m))[:, None], t[:, None] + np.arange(-22, 23)] * 2 * p[m, None]) - own[e]
            dB[:, 0], dB[:, -1] = dB[:, 1], dB[:, -2] - 2                                                          # too low and too high for the chirp
            hears[e, b], spread[e, b] = np.median(dB, 0), np.percentile(dB, 75, 0) - np.percentile(dB, 25, 0)
    long, wide = np.hanning(181), np.arange(-90, 91)                                                               # below 1 kHz a sound needs a longer window, and echoes with nothing else around them
    m = np.flatnonzero((np.array([np.sort(np.abs(T[0][rec == r] - t))[1] if (rec == r).sum() > 1 else 999 for r, t in zip(rec, T[0])]) > 110) & (T[0] > sound.START + 150) & (p < 3))
    if len(m) >= 12:
        def low(cut):  # how much louder 0.5 to 1 kHz is than 1.5 to 2.5 kHz
            M, f = np.abs(np.fft.rfft(cut * long, 512)) ** 2, np.fft.rfftfreq(512, 1 / SR)
            return 10 * np.log10(M[..., (f > 500) & (f < 1000)].mean(-1) + 1e-12) - 10 * np.log10(M[..., (f > 1500) & (f < 2500)].mean(-1) + 1e-12)
        k = np.maximum(sound.START + wide, 0)
        less = np.mean([low(X[rec[m], e][np.arange(len(m))[:, None], np.round(T[e][m]).astype(int)[:, None] + wide]) - np.median(low(X[:, e][:, k])) for e in (0, 1)], 0)
        turned = np.where(flat[m], np.abs(az[m]), -99)                                                              # low pitches go around loudspeaker and head: by how much depends on the direction
        zones = [(q, np.median(less[near])) for q in (0, 20, 40, 60, 80, 100) if (near := (turned >= 0) & (np.abs(turned - q) < 15)).sum() >= 12]
        by = np.interp(np.abs(AT), *np.array(zones).T) if zones else np.full(len(AT), np.median(less))
        by[np.abs(AT) == 999] = np.median(less[turned < 0]) if (turned < 0).sum() >= 12 else np.median(less)
        hears[..., 0] = hears[..., 1] + np.clip(by, -20, 20) / 0.626                                                # the middle of 0.5 to 1 kHz on the straight line from 0 to 2 kHz
    late = np.full((2, len(AT)), np.nan)                                                                           # so many samples later than the straight way says: the head is in between, and ears are not points
    for b in range(len(AT)):
        m = np.flatnonzero((np.abs(az - AT[b]) < 5.1) & alone & (p < 4.5))
        if len(m) < 12:
            continue
        for e in (0, 1):
            line = np.minimum(S[rec[m], e][np.arange(len(m))[:, None], np.round(T[e][m]).astype(int)[:, None] + np.arange(-16, 17)] * 2 * p[m, None], 1.5).mean(0)
            top = np.maximum(line - (line.max() + np.median(line)) / 2, 0); i = line.argmax()
            a_, b_ = np.flatnonzero(np.r_[True, top[:i + 1] == 0]).max(), i + np.flatnonzero(np.r_[top[i:] == 0, True]).min()
            if line.max() > 1.5 * np.median(line) and b_ > a_:
                late[e, b] = (np.arange(a_, b_) * top[a_:b_]).sum() / top[a_:b_].sum() - 16
    for b in [b for b in range(len(AZ)) if count[b] < 12]:                                                         # a direction with too few walls: from its neighbours
        some = [k for k in range(len(AZ)) if count[k] >= 12]
        if len(some) > 1:
            hears[:, b] = [[np.interp(AZ[b], AZ[some], hears[e, some, k]) for k in range(12)] for e in (0, 1)]
    bend, twice = np.full((len(DOWN), 12), np.nan), np.full(12, np.nan)
    pairs = []                                                                                                     # (recording, a wall, the floor or another wall at a right angle to it)
    for r in np.unique(rec):
        k = np.flatnonzero(rec == r)
        w, f = k[flat[k]], k[az[k] == 999]
        pairs += [(r, i, j) for i in w for j in f] + [(r, i, j) for i in w for j in w if i < j and 84 < abs((az[i] - az[j] + 180) % 360 - 180) < 96]
    if pairs:
        r2, i2, j2 = np.array(pairs).T
        P2 = 2 * (p[i2, None] * N[i2] + p[j2, None] * N[j2])
        way = np.linalg.norm(P2, axis=1)
        u = P2 / way[:, None]
        T2 = [sound.START + (way - s * ears / 2 * u[:, 0] + u @ v[:3] - v[3] + way * v[4]) / C * SR for s in (-1, 1)]
        far = np.array([min(np.abs(T[0][rec == r] - t).min(), np.r_[np.abs(T2[0][(r2 == r) & (np.arange(len(r2)) != n)] - t), 999].min()) for n, (r, t) in enumerate(zip(r2, T2[0]))])
        good = (far > 30) & (way < 12)

        def level(m, t, e, way):  # at the strongest moment close to sample t
            t = np.round(t).astype(int)
            t = t + S[m, e][np.arange(len(m))[:, None], t[:, None] + np.arange(-6, 7)].argmax(1) - 6
            return pitches(X[m, e][np.arange(len(m))[:, None], t[:, None] + np.arange(-22, 23)] * way[:, None]) - own[e]
        floor, steep, side = az[j2] == 999, np.degrees(np.arcsin(np.clip(u[:, 1], -1, 1))), np.degrees(np.arctan2(u[:, 0], u[:, 2]))
        for b, (lo, hi) in enumerate(((14, 25), (25, 35), (35, 45), (45, 60))):                                    # next to the echo of the same wall alone: what it is made of does not matter then
            m = np.flatnonzero(good & floor & (steep >= lo) & (steep < hi) & alone[i2])
            if len(m) >= 20:
                bend[b] = np.median(np.concatenate([level(r2[m], T2[e][m], e, way[m]) - level(r2[m], T[e][i2[m]], e, 2 * p[i2[m]]) for e in (0, 1)]), 0)
        m = np.flatnonzero(good & ~floor & (np.abs(side) < 90))                                                    # next to what one wall in this direction sends back
        if len(m) >= 20:
            twice = np.nanmedian(np.concatenate([level(r2[m], T2[e][m], e, way[m]) - hears[e, np.abs(side[m, None] - AZ).argmin(1)] for e in (0, 1)]), 0)
        bend[:, 0], bend[:, -1], twice[0], twice[-1] = bend[:, 1], bend[:, -2], twice[1], twice[-2]
        some = np.flatnonzero(np.isfinite(bend[:, 5]))
        if len(some):
            bend = np.stack([np.interp(DOWN, DOWN[some], c) for c in bend[some].T], 1)
    for e in (0, 1):
        some = np.flatnonzero(np.isfinite(late[e, :len(AZ)]))
        if len(some) > 1:
            late[e, :len(AZ)] = np.interp(AZ, AZ[some], late[e, some])
    return dict(hears=hears, spread=spread, count=count, at=AT, v=v, fits=fits, late=late, bend=bend, twice=twice)


def draw(t, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grey = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), dpi=110, constrained_layout=True)
    h = t["hears"][:, :len(AZ), 1:11]
    top = np.nanpercentile(h, 99)
    for k, (v, name) in enumerate(((h[0], "Left ear"), (h[1], "Right ear"), (h[1] - h[0], "Right ear minus left ear"))):
        side = dict(cmap="RdBu_r", vmin=-20, vmax=20) if k == 2 else dict(cmap="Blues", vmin=top - 30, vmax=top)
        i = ax[k].pcolormesh(np.r_[AZ - 2.5, 92.5], np.arange(11) * 2.0045 + 1, v.T, **side)
        ax[k].set_title(name, loc="left", color=ink, fontsize=11); ax[k].set_xticks([-90, -45, 0, 45, 90], ["left", "-45", "ahead", "45", "right"])
        ax[k].set_xlabel("direction of the wall", color=grey); ax[k].tick_params(colors=grey, length=0)
        [s.set_visible(False) for s in ax[k].spines.values()]
        fig.colorbar(i, ax=ax[k], label="dB" if k == 2 else "loudness of the echo in dB", pad=0.02).outline.set_visible(False)
    ax[0].set_ylabel("pitch in kHz", color=grey)
    fig.suptitle("How loud is the echo of a wall, by its direction? Measured from the recordings and their depth maps", x=0.01, ha="left", color=ink, fontsize=12)
    fig.savefig(file)


if __name__ == "__main__":
    p_ = argparse.ArgumentParser()
    p_.add_argument("--data", required=True)
    p_.add_argument("--rig", required=True, help="rig.npz from listen_bv2.py: tilt and height of the camera")
    p_.add_argument("--view", default="85,54", help="field of view of the depth camera in degrees: 85,54 = Berkeley, 87,58 = Paris")
    p_.add_argument("--ears", type=float, default=0.235, help="distance between the ears in metres (Berkeley 0.235, Paris 0.19)")
    p_.add_argument("--n", type=int, default=3000, help="recordings, spread evenly over the training table")
    p_.add_argument("--out", required=True)
    a = p_.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = pd.concat([pd.read_csv(os.path.join(a.data, d, "train.csv")) for d in sorted(os.listdir(a.data)) if not d.startswith("Sim") and os.path.exists(os.path.join(a.data, d, "train.csv"))], ignore_index=True)
    rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, a.n).round().astype(int))].reset_index(drop=True)
    rig = np.load(a.rig)
    tilt, high = rig["camera"] if "camera" in rig and np.isfinite(rig["camera"]).all() else (0.0, np.nan)
    maps = (np.nan_to_num(np.load(os.path.join(a.data, d, f)).astype(np.float32) / 1000) for d, f in zip(rows["depth path"], rows["depth file name"]))
    walls = look(maps, np.tan(np.radians([float(v) / 2 for v in a.view.split(",")])), np.radians(tilt), high)
    print(f"{len(rows)} recordings, {(np.abs(walls[:, 1]) < 999).sum() / len(rows):.1f} flat walls in each depth map, a ceiling in {100 * (walls[:, 1] == -999).sum() / len(rows):.0f}% of them")
    t = measure(short_clicks(sound.load(a.data, rows)), walls, a.ears)
    print("loudness of the echo of a wall for 1 m of way, in dB next to the direct sound (left ear / right ear)")
    print("  direction  walls " + "".join(f"{f / 1000:8.0f} kHz" for f in PITCH[1:11:2]))
    for b, name in [(b, f"{z:+d}") for b, z in enumerate(AZ) if z % 15 == 0] + [(FLOOR, "floor"), (CEILING, "ceiling")]:
        print(f"  {name:>9s}  {t['count'][b]:5d} " + "".join(f"{t['hears'][0, b, k]:6.0f} /{t['hears'][1, b, k]:4.0f}" for k in range(1, 11, 2)))
    print("how much more way it is to the left ear than to the right one, in cm: straight line between them / measured")
    print("  direction " + "".join(f"{z:+7d}" for z in AZ[::3])); one = np.sin(np.radians(AZ)) * a.ears * 100; more = one + (t["late"][0] - t["late"][1])[:len(AZ)] / SR * C * 100
    print("  straight  " + "".join(f"{v:7.1f}" for v in one[::3])); print("  measured  " + "".join(f"{v:7.1f}" for v in more[::3]))
    for name, v in [(f"wall and floor, {d:.0f} degrees down", q) for d, q in zip(DOWN, t["bend"])] + [("two walls", t["twice"])]:
        print(f"  echo off {name:33s} " + " ".join(f"{q:5.1f}" for q in v[1:11:2]) + " dB next to one wall at 2, 6, 10, 14 and 18 kHz")
    draw(t, os.path.join(a.out, "twin.png"))
    good = (t["count"][:len(AZ)] >= 12).sum()
    if good >= 0.7 * len(AZ) and t["count"][FLOOR] >= 12 and t["fits"] < 0.03:
        np.savez(os.path.join(a.out, "twin.npz"), **t)
        print("saved twin.npz and twin.png, now simulate_rooms.py --twin can make rooms for this recorder")
    else:
        print(f"NOT GOOD ENOUGH for a copy of the recorder ({good} of {len(AZ)} directions with enough walls, moments within {100 * t['fits']:.1f} cm): only twin.png is saved")
