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
from torch.utils.checkpoint import checkpoint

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
    t0: column of the direct sound, one number or one per channel. scale: (mean, sd) maps if every bin of x is standardised by its own numbers, else None.
    Only the timing changes: how loud echoes and background noise would be in the other room is not modelled."""
    raw = x if scale is None else x * scale[1] + scale[0]
    W = x.shape[-1]
    col = torch.arange(W, device=x.device, dtype=x.dtype)[None, None]
    t0 = torch.as_tensor(t0, device=x.device, dtype=x.dtype).reshape(1, -1, 1)
    src = torch.where(col <= t0, col, t0 + (col - t0) / s[:, None, None]).clamp(0, W - 1)  # (batch, 1 or channels, time)
    lo = src.floor().clamp(max=W - 2)
    part = (src - lo)[:, :, None]
    lo = lo.long()[:, :, None].expand(-1, x.shape[1], x.shape[2], -1)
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


class Tidy(nn.Module):
    """A small U-Net in 3D (distance, up/down, left/right): a strong echo from one spot says where the rest of that wall is."""
    def __init__(self, c, wider=(1.5, 2)):
        super().__init__()
        b, a = (int(c * w) // 4 * 4 for w in wider)
        conv = lambda i, o: nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())
        self.a, self.b, self.c = conv(c, c), nn.Sequential(conv(c, b), conv(b, b)), nn.Sequential(conv(b, a), conv(a, a))
        self.up_b, self.up_a = conv(a + b, b), conv(b + c, c)
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        x = self.a(x)
        y = self.b(F.avg_pool3d(x, 2))
        z = self.c(F.avg_pool3d(y, 2))
        up = lambda v, like: F.interpolate(v, size=like.shape[-3:], mode="trilinear", align_corners=False)
        y = self.up_b(torch.cat([up(z, y), y], 1))
        return self.out(self.up_a(torch.cat([up(y, x), x], 1)))


class Beam(nn.Module):
    """Puts every echo back to the places it can have come from. Sonar and ultrasound machines make their pictures this way (delay
    and sum); here the weights are learned.
    An echo from distance r comes back after 2 r / (speed of sound). So for every tile of the picture and every candidate
    distance we know the moment to look at. What an echo from that direction sounds like (which ear first, which ear louder,
    which pitches the ear shape takes away) is learned once per direction and holds for every distance. A small 3D network
    (Tidy) then compares tiles and distances with each other. The result is added to the odds of the U-Net.
    walls > 0: smooth walls are like mirrors. Their echo does not come from the place we look at, but from the point of the wall that
    is nearest to the ears, often outside the picture. So for every tile and distance we also ask: if this place was part of a
    flat wall, turned by -90, -60 ... 90 degrees (turn: the step), or of the floor or the ceiling, when would the echo of that wall
    come back? Each of these 9 cases gets its own numbers (this many), because an echo from the left always sounds like one from the left.
      kinds   channels of every kind of input picture, e.g. [2, 2, 1]: two ears at 30 m, two ears at 8 m, delay between the ears
      t0      column of the direct sound in every kind of picture, for pictures 256 columns wide
      per_m   columns per metre of distance in every kind of picture, also for 256 columns
      size    1.5 = one and a half times as many numbers everywhere inside the layer
      again   training: work the steps in between out again when they are needed, instead of keeping them. Less memory, more time"""
    def __init__(self, kinds, t0, per_m, bins, far, near=0.2, tiles=16, width=32, hidden=48, last=32, view=(87, 58), walls=0, turn=30.0, size=1.0, again=True):
        super().__init__()
        width, hidden, last, ear = (4 * round(size * v / 4) for v in (width, hidden, last, 32))
        self.kinds, self.bins, self.tiles, self.width, self.walls, self.again = kinds, bins, tiles, width, walls, again
        turns = torch.deg2rad(torch.linspace(-90, 90, round(180 / turn) + 1))
        self.cases = len(turns) + 2
        conv = lambda i, o, step: [nn.Conv2d(i, o, 3, stride=(step, 1), padding=1), nn.GroupNorm(4, o), nn.GELU()]
        self.listen = nn.ModuleList([nn.Sequential(*conv(k, ear // 2, 2), *conv(ear // 2, ear, 2), *conv(ear, ear, 2), nn.AdaptiveAvgPool2d((16, None)),
                                                   nn.Flatten(1, 2), nn.Conv1d(ear * 16, width + walls * self.cases, 1)) for k in kinds])
        step = math.log(far / near) / bins
        z = near * torch.exp(step * (torch.arange(bins) + 0.5))
        g = (torch.arange(tiles) + 0.5) / tiles * 2 - 1
        tan = [math.tan(math.radians(v / 2)) for v in view]
        slant = (1 + (g[None] * tan[0]) ** 2 + (g[:, None] * tan[1]) ** 2).sqrt()  # distance along the ray / depth
        r = (z[:, None, None] * slant).flatten()
        self.register_buffer("col", torch.stack([(t + m * r + 0.5) / 256 * 2 - 1 for t, m in zip(t0, per_m)]), persistent=False)
        if walls:
            x, y = (g[None] * tan[0]).expand(tiles, -1), (g[:, None] * tan[1]).expand(-1, tiles)              # right and down, for 1 m ahead
            nearest = torch.stack([t.cos() + x * t.sin() for t in turns] + [y, -y])                           # distance of the wall / depth
            d = torch.where(nearest > 0.02, nearest, torch.tensor(-1e4))[:, None] * z[None, :, None, None]    # no such wall: look outside the recording
            self.register_buffer("wall_col", torch.stack([(t + m * d.flatten(1) + 0.5) / 256 * 2 - 1 for t, m in zip(t0, per_m)]), persistent=False)
        self.register_buffer("per_m", torch.tensor(per_m, dtype=torch.float32) / 128, persistent=False)
        self.late = nn.Parameter(torch.zeros(len(kinds)))  # metres to look later than the geometry says (speaker beside the ears, length of the chirp)
        c = width * len(kinds) + walls * self.cases
        self.dir1, self.dir2 = (nn.Parameter(0.5 * torch.randn(1, k, 1, tiles, tiles)) for k in (c, hidden))  # what is learned per direction
        self.mix1, self.mix2 = nn.Conv3d(c, hidden, 1), nn.Conv3d(hidden, last, 1)
        self.clean = nn.Sequential(nn.GELU(), Tidy(last))

    def weigh(self, *look):
        v = torch.cat(look, 1).unflatten(2, (self.bins, self.tiles, self.tiles))     # (batch, features, distance, up/down, left/right)
        v = F.gelu(self.mix1(v * (1 + self.dir1)))
        return self.mix2(v * (1 + self.dir2))

    def forward(self, x):
        # training with again: keep only what goes from step to step and work the rest out again for the gradients. Same numbers, much less memory
        do = (lambda f, *v: checkpoint(f, *v, use_reentrant=False, preserve_rng_state=False)) if self.again and torch.is_grad_enabled() else (lambda f, *v: f(*v))
        look, wall, later = [], 0, self.late * self.per_m
        for n, (part, listen, col) in enumerate(zip(x.split(self.kinds, 1), self.listen, self.col + later[:, None])):
            f = do(listen, part)[:, :, None]                                         # (batch, width, 1, time)
            at = torch.stack([col, torch.zeros_like(col)], -1)[None, None].expand(len(x), -1, -1, -1)
            look.append(F.grid_sample(f[:, :self.width].float(), at, padding_mode="zeros", align_corners=False)[:, :, 0])
            if self.walls:
                w = f[:, self.width:].float().unflatten(1, (self.cases, self.walls)).flatten(0, 1)
                col = (self.wall_col[n] + later[n]).repeat(len(x), 1)[:, None]
                w = F.grid_sample(w, torch.stack([col, torch.zeros_like(col)], -1), padding_mode="zeros", align_corners=False)
                wall = wall + w[:, :, 0].unflatten(0, (len(x), self.cases)).flatten(1, 2)
        look += [wall] if self.walls else []
        return do(self.clean, do(self.weigh, *look))[:, 0]                           # odds: (batch, distance, up/down, left/right)


class WithBeam(nn.Module):
    """A U-Net and a beam layer that look at the same sound: their odds are multiplied (the raw numbers added). unet = None: the beam layer alone."""
    def __init__(self, unet, beam):
        super().__init__()
        self.unet, self.beam = unet, beam

    def forward(self, x):
        out = F.interpolate(self.beam(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out if self.unet is None else out + self.unet(x)
