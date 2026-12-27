"""Real recordings from Berkeley to practise on before training on the recordings from Paris.

There are only 1,911 training recordings from Paris (BatVision V2) and 39,564 from Berkeley (BatVision V1): another building, other
ears and another camera, but the same kind of chirp. This script writes a part of them in the layout of BatVision V2, so train_bv2.py
reads them like the Paris recordings: train there, then --init with the result.
  sound   the first --shift samples are dropped, so that the direct sound arrives at about the same moment as in Paris (measured by
          cross_bv1_bv2.py); nothing else is changed
  depth   millimetres. Pixels at 12 m, where the Berkeley maps end, become 0 = unknown, so training and scoring leave them out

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
p.add_argument("--n", type=int, default=10000, help="training recordings, spread evenly over the Berkeley table; a tenth as many each for val and test")
p.add_argument("--shift", type=int, default=634)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
WHERE = os.path.join(a.out, "Berkeley")


def one(job):
    i, left, right, depth = job
    w = np.stack([np.load(os.path.join(a.bv1, f)).astype(np.float32) for f in (left, right)], 1)[a.shift:]
    d = np.nan_to_num(np.load(os.path.join(a.bv1, depth)).astype(np.float32))
    d[(d < 0) | (d >= 11990)] = 0
    sf.write(os.path.join(WHERE, "audio", f"{i}.wav"), w, 44100, subtype="FLOAT")
    np.save(os.path.join(WHERE, "depth", f"{i}.npy"), d.round().astype(np.uint16))
    return float((d > 0).mean())


if __name__ == "__main__":
    for s in ("audio", "depth"):
        os.makedirs(os.path.join(WHERE, s), exist_ok=True)
    jobs = []
    for name, n in (("train", a.n), ("val", a.n // 10), ("test", a.n // 10)):
        t = pd.read_csv(os.path.join(a.bv1, name + ".csv"))
        t = t.iloc[np.unique(np.linspace(0, len(t) - 1, min(n, len(t))).round().astype(int))]  # evenly spread over the table
        ids = range(len(jobs), len(jobs) + len(t))
        jobs += list(zip(ids, t["audio path left"], t["audio path right"], t["depth path"]))
        pd.DataFrame([(i, 10.0 * i, "Berkeley/audio/", f"{i}.wav", "Berkeley/depth/", f"{i}.npy") for i in ids],
                     columns=["index", "time", "audio path", "audio file name", "depth path", "depth file name"]).to_csv(os.path.join(WHERE, name + ".csv"), index=False)
        print(f"{name}: {len(t)} recordings", flush=True)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        known = list(pool.imap_unordered(one, jobs, chunksize=16))
    print(f"{len(jobs)} Berkeley recordings in {a.out}, distance known for {100 * np.mean(known):.0f}% of the pixels")
