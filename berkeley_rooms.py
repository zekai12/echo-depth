"""Real recordings from Berkeley to practise on before training on the recordings from Paris.

There are only 1,911 training recordings from Paris (BatVision V2) and 39,564 from Berkeley (BatVision V1): another building, other
ears and another camera, but the same kind of chirp. This script writes a part of them in the layout of BatVision V2, so train_bv2.py
reads them like the Paris recordings: train there, then --init with the result.
  sound   the first --shift samples are dropped, so that the direct sound arrives at about the same moment as in Paris (measured by
          cross_bv1_bv2.py); nothing else is changed
  depth   millimetres. Pixels at 12 m, where the Berkeley maps end, become 0 = unknown, so training and scoring leave them out.
          With --keep_far they stay 12 m, as in the published scores (use it with train_bv2.py --max_depth 12)
  photos  if prepare_bv1.py --photos has kept them, in the folder camera, for a teacher that sees (train_bv2.py --input photo)
  time    seconds that only say which recordings follow each other: every walk of the robot starts a million seconds later, and every
          recording of a walk is one second after the one before it (also if some in between are left out)

Data: Brunetto et al., BatVision dataset (CC BY-SA 4.0), https://github.com/AmandineBtto/Batvision-Dataset, made smaller by prepare_bv1.py
"""
import argparse
import multiprocessing
import os
import shutil

import numpy as np
import pandas as pd
import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("--bv1", required=True, help="folder made by prepare_bv1.py")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=10000, help="training recordings, spread evenly over the Berkeley table (0 = all)")
p.add_argument("--n_val", type=int, default=-1, help="the same for validation (default: a tenth of --n)")
p.add_argument("--n_test", type=int, default=-1, help="the same for the test (default: a tenth of --n)")
p.add_argument("--in_a_row", type=int, default=1, help="choose the validation recordings in stretches of so many that follow each other, so that a network can hear earlier echoes, too (train_bv2.py --context)")
p.add_argument("--before", type=int, default=0, help="also write so many recordings before each chosen validation and test recording, for a network that remembers. They are in before.csv, only to be heard, not to be scored")
p.add_argument("--after", type=int, default=0, help="the same with the recordings after each chosen one (same_moment.py needs one)")
p.add_argument("--all_floors", action="store_true", help="to practise for another building: the test floor joins the training recordings (more rooms). Validation and test are then different walks of the validation part")
p.add_argument("--keep_far", action="store_true", help="pixels at 12 m or more count as 12 m instead of unknown")
p.add_argument("--shift", type=int, default=634)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
WHERE = os.path.join(a.out, "Berkeley")


def photo(depth):
    return os.path.join(a.bv1, depth.replace("_meas.npy", "_photo.jpg"))


def one(job):
    i, left, right, depth = job
    w = np.stack([np.load(os.path.join(a.bv1, f)).astype(np.float32) for f in (left, right)], 1)[a.shift:]
    d = np.nan_to_num(np.load(os.path.join(a.bv1, depth)).astype(np.float32))
    d[(d < 0) | ((d >= 11990) & (not a.keep_far))] = 0
    sf.write(os.path.join(WHERE, "audio", f"{i}.wav"), w, 44100, subtype="FLOAT")
    np.save(os.path.join(WHERE, "depth", f"{i}.npy"), d.round().astype(np.uint16))
    if PHOTOS:
        shutil.copyfile(photo(depth), os.path.join(WHERE, "camera", f"{i}.jpg"))
    return float((d > 0).mean()), float((d >= 11990).mean())


if __name__ == "__main__":
    jobs, parts = [], {q: pd.read_csv(os.path.join(a.bv1, q + ".csv")) for q in ("train", "val", "test")}
    PHOTOS = all(d.endswith("_meas.npy") and os.path.exists(photo(d)) for d in pd.concat(parts.values())["depth path"])
    for s in ("audio", "depth") + ("camera",) * PHOTOS:
        os.makedirs(os.path.join(WHERE, s), exist_ok=True)
    if a.all_floors:
        second = pd.factorize(parts["val"]["depth path"].str.rsplit("/", n=1).str[0])[0] % 2 == 1  # every other walk
        parts = {"train": pd.concat([parts["train"], parts["test"]], ignore_index=True), "val": parts["val"][~second], "test": parts["val"][second]}
    only_heard = []
    for name, n in (("train", a.n), ("val", a.n // 10 if a.n_val < 0 else a.n_val), ("test", a.n // 10 if a.n_test < 0 else a.n_test)):
        t = parts[name]
        walk = t["depth path"].str.rsplit("/", n=1).str[0]
        time = 1e6 * pd.factorize(walk)[0] + walk.groupby(walk).cumcount().values
        row = a.in_a_row if name == "val" else 1
        n = min(n or len(t), len(t)) // row
        pick = np.linspace(0, len(t) - row, n).round().astype(int)[:, None] + np.arange(row)                # evenly spread over the table
        pick = np.unique(pick)
        if (a.before or a.after) and name != "train":
            number = {s: i for i, s in enumerate(time)}                                                      # every walk has its own million, every recording its own second
            extra = np.setdiff1d([number[time[i] - k] for i in pick for k in [*range(1, a.before + 1), *range(-a.after, 0)] if time[i] - k in number], pick).astype(int)
            only_heard.append((name, t.iloc[extra], time[extra]))
        t, walk, time = t.iloc[pick], walk.iloc[pick], time[pick]
        ids = range(len(jobs), len(jobs) + len(t))
        jobs += list(zip(ids, t["audio path left"], t["audio path right"], t["depth path"]))
        table = pd.DataFrame([(i, s, "Berkeley/audio/", f"{i}.wav", "Berkeley/depth/", f"{i}.npy") for i, s in zip(ids, time)],
                             columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name"])
        if PHOTOS:
            table["camera path"], table["camera file name"] = "Berkeley/camera/", [f"{i}.jpg" for i in ids]
        table.to_csv(os.path.join(WHERE, name + ".csv"), index=False)
        print(f"{name}: {len(t)} recordings from {walk.nunique()} walks: {', '.join(sorted({w.split('/')[0] for w in walk}))}"[:600], flush=True)
    if only_heard:
        rows = []
        for name, t, time in only_heard:
            for left, right, depth, s in zip(t["audio path left"], t["audio path right"], t["depth path"], time):
                jobs.append((len(jobs), left, right, depth))
                rows.append((jobs[-1][0], s, "Berkeley/audio/", f"{jobs[-1][0]}.wav", "Berkeley/depth/", f"{jobs[-1][0]}.npy", name))
        pd.DataFrame(rows, columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name", "part"]).to_csv(os.path.join(WHERE, "before.csv"), index=False)
        print(f"{len(rows)} more recordings from just before {'or after ' if a.after else ''}the chosen ones, only to be heard")
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        known, far = np.mean(list(pool.imap_unordered(one, jobs, chunksize=16)), axis=0)
    print(f"{len(jobs)} Berkeley recordings in {a.out}, distance known for {100 * known:.0f}% of the pixels" + (f", {100 * far:.0f}% are 12 m or farther" if a.keep_far else "") + ", with photos" * PHOTOS)
