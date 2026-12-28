"""Predict odds instead of one number: each pixel gets a probability for each of K distances (even steps in log depth).

Why: a network trained with L1 has to answer with one distance per pixel. Where it cannot tell a near wall from a far
corridor, the best single answer can lie in between, and the map looks blurred. With odds we decide afterwards:
  likeliest  the distance with the most probability within a factor of 1.25, which is what d1 counts
  median     what a network trained with L1 aims for
  average    the lowest squared error, which is what RMSE counts
Ideas from: depth as classification in log-spaced bins (Cao et al. 2016, arXiv 1605.02305) and choosing one peak
instead of averaging over several (Chen et al., "On the Over-Smoothing Problem of CNN Based Disparity Estimation", ICCV 2019).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

NEAR = 0.2  # metres; the few nearer true depths go into the first bin


def centres(K, far):
    """Bin centres in log metres and the bin width."""
    step = (math.log(far) - math.log(NEAR)) / K
    return math.log(NEAR) + step * (torch.arange(K) + 0.5), step


def odds_loss(logits, depth, far, sd=1.0):
    """Cross-entropy with a soft label: a narrow bell (sd in bins) around the true distance. depth in metres, 0 = no reading.
    Uses every second row and column (random start): neighbouring pixels are nearly the same and it saves GPU memory."""
    i, j = torch.randint(0, 2, (2,)).tolist()
    logits, depth = logits[..., i::2, j::2], depth[..., i::2, j::2]
    K = logits.shape[1]
    _, step = centres(K, far)
    y = ((torch.log(depth.clamp(min=NEAR)) - math.log(NEAR)) / step - 0.5).clamp(0, K - 1)
    reach = 2 if sd <= 1 else math.ceil(2.5 * sd)  # how many bins on either side of the true distance get a share
    near = torch.cat([y.floor() + m for m in range(-reach, reach + 2)], dim=1)
    w = torch.exp(-0.5 * ((near - y) / sd) ** 2) * ((near >= 0) & (near <= K - 1))
    w = w / w.sum(1, keepdim=True)
    lp = torch.log_softmax(logits, dim=1).gather(1, near.clamp(0, K - 1).long())
    return -(w * lp).sum(1, keepdim=True)[depth > 0].mean()


def decide(prob, far, how="likeliest"):
    """prob: (batch, K, height, width), sums to 1 over K. Returns depth in metres, (batch, 1, height, width)."""
    K = prob.shape[1]
    c, step = centres(K, far)
    c = c.to(prob)
    if how == "average":
        return (prob * c.exp()[None, :, None, None]).sum(1, keepdim=True)
    if how == "median":
        cum = prob.cumsum(1)
        k = (cum < 0.5).sum(1, keepdim=True).clamp(max=K - 1)
        here = prob.gather(1, k)
        part = ((0.5 - (cum.gather(1, k) - here)) / here.clamp(min=1e-9)).clamp(0, 1)
        return torch.exp(math.log(NEAR) + step * (k + part))
    assert how == "likeliest"
    r = math.log(1.25) / step  # how many bins a factor of 1.25 spans; bins that are partly inside count partly
    n = math.ceil(r - 0.5)

    def window(x):  # for every bin: sum over the bins within a factor of 1.25
        x = F.pad(x, (0, 0, 0, 0, n, n))
        return sum(min(1.0, r + 0.5 - abs(m)) * x[:, n + m:n + m + K] for m in range(-n, n + 1))
    mass = window(prob)
    k = mass.argmax(1, keepdim=True)
    mean = window(prob * c[None, :, None, None]).gather(1, k) / mass.gather(1, k).clamp(min=1e-9)
    return mean.exp()


def decide_cpu(prob, far):
    """The same as decide(prob, far, "likeliest"), written as matrix products: about 15 times faster on a CPU."""
    K = prob.shape[1]
    c, step = centres(K, far)
    c, bins = c.to(prob), torch.arange(K)
    near = (math.log(1.25) / step + 0.5 - (bins[:, None] - bins).abs()).clamp(0, 1).to(prob)  # how much of each bin lies within a factor of 1.25
    prob = prob.movedim(1, -1)
    mass = prob @ near
    k = mass.argmax(-1, keepdim=True)
    return (((prob * c) @ near).gather(-1, k) / mass.gather(-1, k).clamp(min=1e-9)).exp().movedim(-1, 1)


def pack(prob, shrink=4):
    """Smaller odds for saving: average over shrink x shrink pixels, square root, 0 to 255."""
    return (F.avg_pool2d(prob, shrink).sqrt() * 255).round().to(torch.uint8).cpu().numpy()


def unpack(x, device="cpu", size=256):
    """Saved odds back to full size probabilities."""
    q = (torch.from_numpy(np.array(x)).to(device).float() / 255) ** 2
    q = F.interpolate(q, size=(size, size), mode="bilinear", align_corners=False)
    return q / q.sum(1, keepdim=True).clamp(min=1e-9)
