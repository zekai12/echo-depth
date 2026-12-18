"""Score the average of several runs' saved BV2 test predictions (made with train_bv2.py --save_preds).

Example:
  python ensemble_bv2.py --runs runs/a_s0 runs/a_s1 runs/a_s2
Model, loader and metrics are the authors' code: Brunetto et al., IROS 2023,
https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).
"""
import argparse
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import soundfile as sf
import torch
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--authors_code", default="/kaggle/working/Batvision-Dataset/UNetSoundOnly")
p.add_argument("--data", default="/kaggle/working/data/BatvisionV2")
p.add_argument("--runs", nargs="+", required=True)
a = p.parse_args()


def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402

MAX_D = 30.0
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))
test = BatvisionV2Dataset(cfg, "test.csv")
preds = [np.load(os.path.join(r, "test_preds.npy")).astype(np.float32) for r in a.runs]
assert all(len(x) == len(test) for x in preds), "prediction count does not match the test set"
mean = np.mean(preds, axis=0)
errs = [compute_errors(test[i][1].numpy() * MAX_D, mean[i] * MAX_D) for i in range(len(test))]
m = np.array(errs).mean(0)
print(f"ensemble of {len(preds)} runs: rmse {m[1]:.3f}  rel {m[0]:.3f}  log10 {m[5]:.3f}  "
      f"d1 {m[2]:.3f}  d2 {m[3]:.3f}  d3 {m[4]:.3f}")
