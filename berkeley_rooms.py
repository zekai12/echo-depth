"""Real recordings from Berkeley to practise on before training on the recordings from Paris.

There are only 1,911 training recordings from Paris (BatVision V2) and 39,564 from Berkeley (BatVision V1): another building, other
ears and another camera, but the same kind of chirp. This script writes a part of them in the layout of BatVision V2, so train_bv2.py
reads them like the Paris recordings: train there, then --init with the result.
  sound   the first --shift samples are dropped, so that the direct sound arrives at about the same moment as in Paris (measured by
          cross_bv1_bv2.py); nothing else is changed
  depth   millimetres. Pixels at 12 m, where the Berkeley maps end, become 0 = unknown, so training and scoring leave them out.
          With --keep_far they stay 12 m, as in the published scores (use it with train_bv2.py --max_depth 12)
  time    seconds that only say which recordings follow each other: every walk of the robot starts a million seconds later

Data: Brunetto et al., BatVision dataset (CC BY-SA 4.0), https://github.com/AmandineBtto/Batvision-Dataset, made smaller by prepare_bv1.py
"""
import argparse
import multiprocessing
import os

import numpy as np
import pandas as pd
import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("--bv1", required=True, help="folder made by prepare_bv1.py")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=10000, help="training recordings, spread evenly over the Berkeley table (0 = all)")
p.add_argument("--n_val", type=int, default=-1, help="the same for validation (default: a tenth of --n)")
p.add_argument("--n_test", type=int, default=-1, help="the same for the test (default: a tenth of --n)")
p.add_argument("--keep_far", action="store_true", help="pixels at 12 m or more count as 12 m instead of unknown")
p.add_argument("--shift", type=int, default=634)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
WHERE = os.path.join(a.out, "Berkeley")


def one(job):
    i, left, right, depth = job
    w = np.stack([np.load(os.path.join(a.bv1, f)).astype(np.float32) for f in (left, right)], 1)[a.shift:]
    d = np.nan_to_num(np.load(os.path.join(a.bv1, depth)).astype(np.float32))
    d[(d < 0) | ((d >= 11990) & (not a.keep_far))] = 0
    sf.write(os.path.join(WHERE, "audio", f"{i}.wav"), w, 44100, subtype="FLOAT")
    np.save(os.path.join(WHERE, "depth", f"{i}.npy"), d.round().astype(np.uint16))
    return float((d > 0).mean()), float((d >= 11990).mean())


if __name__ == "__main__":
    for s in ("audio", "depth"):
        os.makedirs(os.path.join(WHERE, s), exist_ok=True)
    jobs = []
    for name, n in (("train", a.n), ("val", a.n // 10 if a.n_val < 0 else a.n_val), ("test", a.n // 10 if a.n_test < 0 else a.n_test)):
        t = pd.read_csv(os.path.join(a.bv1, name + ".csv"))
        t = t.iloc[np.unique(np.linspace(0, len(t) - 1, min(n or len(t), len(t))).round().astype(int))]  # evenly spread over the table
        walk = t["depth path"].str.rsplit("/", n=1).str[0]
        time = 1e6 * pd.factorize(walk)[0] + walk.groupby(walk).cumcount().values
        ids = range(len(jobs), len(jobs) + len(t))
        jobs += list(zip(ids, t["audio path left"], t["audio path right"], t["depth path"]))
        pd.DataFrame([(i, s, "Berkeley/audio/", f"{i}.wav", "Berkeley/depth/", f"{i}.npy") for i, s in zip(ids, time)],
                     columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name"]).to_csv(os.path.join(WHERE, name + ".csv"), index=False)
        print(f"{name}: {len(t)} recordings from {walk.nunique()} walks: {', '.join(sorted({w.split('/')[0] for w in walk}))}"[:600], flush=True)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        known, far = np.mean(list(pool.imap_unordered(one, jobs, chunksize=16)), axis=0)
    print(f"{len(jobs)} Berkeley recordings in {a.out}, distance known for {100 * known:.0f}% of the pixels" + (f", {100 * far:.0f}% are 12 m or farther" if a.keep_far else ""))
