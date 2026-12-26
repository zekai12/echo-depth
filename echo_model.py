"""A network in which the picture asks the sound, and ways to train it (used by train_bv2.py).

Why: in a U-Net the skip connections copy the sound's features to the same place in the picture. For photos that is right.
For sound it is not: a spectrogram has time and frequency as its axes, a depth map has left/right and up/down, so the top
left of one has nothing to do with the top left of the other. Here every tile of the picture (16 x 16 tiles) has a learned
question and looks for its answer anywhere in the sound (cross-attention). Idea: Yun et al., "Dense 2D-3D Indoor Prediction
with Sound via Aligned Cross-Modal Distillation" (ICCV 2023), who found that copying a camera network's features helps an
audio network only after such an alignment. This is our own, simpler version.

  Net       encoder (pretrained on ImageNet) -> code (16 x 16 tiles x 256 numbers) -> decoder -> odds per distance.
            bridge "ask" for sound; bridge "same place" for inputs that already are pictures (a photo or a depth map)
  match     teaching from the camera: the code of the echo network should be recognisable as the teacher's code for the
            same moment, among other recordings and among other places in the picture (contrastive loss)
  stretch   a bigger or smaller room: every echo arrives later or earlier by a factor s, and every distance is s times as long
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, WIDTH = 16, 256  # tiles per side of the code, numbers per tile


def waves(n, c):
    """Fixed sine and cosine numbers for the places of an n x n grid (as in vision transformers): (1, n * n, c)."""
    w = 1.0 / 100 ** (torch.arange(c // 4) / (c // 4))
    p = (torch.arange(n)[:, None] + 0.5) / n * 2 * math.pi * w * 4
    p = torch.cat([p.sin(), p.cos()], 1)
    return torch.cat([p[:, None].expand(n, n, -1), p[None].expand(n, n, -1)], 2).reshape(1, n * n, c)


class Ask(nn.Module):
    """Learned questions, one per picture tile. Answers come from the encoder's features at 1/8, 1/16 and 1/32 of the input size."""
    def __init__(self, sizes, layers=2, heads=8, drop=0.1):
        super().__init__()
        self.read = nn.ModuleList([nn.Sequential(nn.Conv2d(c, WIDTH, 1), nn.GroupNorm(1, WIDTH)) for c in sizes])
        self.where = nn.Parameter(torch.cat([waves(n, WIDTH) for n in (32, 16, 8)], 1))  # place in time and frequency
        self.tile = nn.Parameter(waves(GRID, WIDTH))                                      # place in the picture
        layer = nn.TransformerDecoderLayer(WIDTH, heads, 2 * WIDTH, drop, activation="gelu", batch_first=True, norm_first=True)
        self.look = nn.TransformerDecoder(layer, layers)

    def forward(self, feats):
        sound = torch.cat([r(f).flatten(2) for r, f in zip(self.read, feats)], 2).transpose(1, 2) + self.where
        q = self.look(self.tile.expand(len(sound), -1, -1), sound)
        return q.transpose(1, 2).reshape(len(sound), WIDTH, GRID, GRID)


class SamePlace(nn.Module):
    """For inputs that are pictures themselves: tile (i, j) of the code comes from place (i, j) of the input."""
    def __init__(self, sizes):
        super().__init__()
        c16, c32 = sizes[1:]
        self.mix = nn.Sequential(nn.Conv2d(c16 + c32, WIDTH, 1), nn.GELU(), nn.Conv2d(WIDTH, WIDTH, 3, padding=1))

    def forward(self, feats):
        f16, f32 = feats[1:]
        return self.mix(torch.cat([f16, F.interpolate(f32, scale_factor=2, mode="bilinear", align_corners=False)], 1))


class Up(nn.Sequential):
    """Twice the size, then two convolutions."""
    def __init__(self, a, b):
        conv = lambda i: [nn.Conv2d(i, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        super().__init__(nn.Upsample(scale_factor=2, mode="nearest"), *conv(a), *conv(b))


class Net(nn.Module):
    def __init__(self, arch, weights, channels, bins, picture=False):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.encoder = smp.encoders.get_encoder(arch, in_channels=channels, depth=5, weights=weights)
        self.bridge = (SamePlace if picture else Ask)(self.encoder.out_channels[-3:])
        self.decoder = nn.Sequential(Up(WIDTH, 256), Up(256, 128), Up(128, 64), nn.Conv2d(64, bins, 3, padding=1))

    def code(self, x):
        return F.layer_norm(self.bridge(self.encoder(x)[-3:]).movedim(1, -1), (WIDTH,)).movedim(-1, 1)  # same scale for all tiles

    def forward(self, x, with_code=False):
        c = self.code(x)
        out = F.interpolate(self.decoder(c), scale_factor=2, mode="bilinear", align_corners=False)
        return (out, c) if with_code else out


def match(student, teacher, tau=0.1, places=32):
    """Pick the teacher's code of the same recording out of the batch (same tile), and the same tile out of the picture
    (same recording). What all codes have in common is taken out first. Plus a pull towards the teacher's code itself."""
    pick = torch.randperm(GRID * GRID, device=student.device)[:places]
    s, t = (v.float().flatten(2)[..., pick] for v in (student, teacher))                      # (batch, WIDTH, places)
    unit = lambda v, over: F.normalize(v - v.mean(over, keepdim=True), dim=1)
    B, P = len(s), places
    who = torch.einsum("bcp,dcp->pbd", unit(s, 0), unit(t, 0)).reshape(-1, B) / tau
    where = torch.einsum("bcp,bcq->bpq", unit(s, 2), unit(t, 2)).reshape(-1, P) / tau
    say = lambda n, m: torch.arange(n, device=s.device).repeat(m)
    return 0.5 * (F.cross_entropy(who, say(B, P)) + F.cross_entropy(where, say(P, B))) + (1 - F.cosine_similarity(s, t, dim=1)).mean()


def stretch(x, depth, s, t0, scale=None):
    """x: (batch, channels, frequency, time), depth: fraction of the maximum depth, s: (batch,) how much bigger the room is,
    t0: column of the direct sound. scale: (mean, sd) maps if every bin of x is standardised by its own numbers, else None.
    Only the timing changes: how loud echoes and background noise would be in the other room is not modelled."""
    raw = x if scale is None else x * scale[1] + scale[0]
    W = x.shape[-1]
    col = torch.arange(W, device=x.device, dtype=x.dtype)[None]
    src = torch.where(col <= t0, col, t0 + (col - t0) / s[:, None]).clamp(0, W - 1)
    lo = src.floor().clamp(max=W - 2)
    part = (src - lo)[:, None, None]
    lo = lo.long()[:, None, None].expand(-1, x.shape[1], x.shape[2], -1)
    new = raw.gather(-1, lo) * (1 - part) + raw.gather(-1, lo + 1) * part
    s = s[:, None, None, None]
    unknown = (depth >= 1) & (s < 1)  # at the maximum depth the true distance is not known, so it can't be shrunk
    return new if scale is None else (new - scale[0]) / scale[1], torch.where(unknown, torch.zeros_like(depth), (depth * s).clamp(max=1))


def earlier(room, time, n, seconds):
    """For every recording the n recordings before it in the same room, at most `seconds` before it; itself where there is none."""
    import numpy as np
    out = np.tile(np.arange(len(room)), (n, 1))
    order = np.lexsort((time, room))
    for a, i in enumerate(order):
        for k in range(1, n + 1):
            if a - k >= 0 and room[order[a - k]] == room[i] and 0 <= time[i] - time[order[a - k]] <= seconds:
                out[k - 1, i] = order[a - k]
    return out
