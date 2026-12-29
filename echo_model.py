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

from odds import centres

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


def average_room(maps, K, far, tiles=16):
    """How often every distance occurs in every tile of many depth maps (in metres, 0 = no reading), as the logarithm of its share: (K, tiles, tiles)."""
    c, step = centres(K, far)
    k = ((torch.log(maps.clamp(min=1e-3)) - c[0]) / step).round().clamp(0, K - 1).long()
    share = torch.stack([F.avg_pool2d(((k == i) & (maps > 0)).float()[:, None], maps.shape[-1] // tiles).mean(0)[0] for i in range(K)])
    share = share + share.flip(-1)  # and the same for the mirrored rooms
    share = F.avg_pool1d(share.flatten(1).T[:, None], 3, 1, 1, count_include_pad=False)[:, 0].T.reshape(share.shape)  # neighbouring distances share
    return torch.log(share / share.sum(0).clamp(min=1e-9) + 1e-3)


def heights(maps, view):
    """How far below the camera the floor is and how far above it the ceiling, in metres. No point of a room is lower than its floor, so the lowest
    points of many pictures are all at the same height, unless something stands in front of it. The most common height wins.
    maps: (recordings, rows, columns) in metres, 0 = no reading. view: field of view in degrees, across and up and down."""
    n = maps.shape[1]
    down = ((torch.arange(n) + 0.5) / n * 2 - 1) * math.tan(math.radians(view[1] / 2))
    y = maps * down[None, :, None]
    out = []
    for part in (y[:, -(n // 3):], -y[:, :n // 3]):
        lowest = part.flatten(1).kthvalue(round(0.98 * part[0].numel()), 1).values         # not the very lowest: single readings can be wrong
        count = torch.histc(lowest[lowest > 0.3], 74, 0.3, 4.0)                            # steps of 5 cm
        out.append(0.3 + 0.05 * (F.avg_pool1d(count[None], 3, 1, 1)[0].argmax().item() + 0.5))
    return out


def share_outside(logits, depth, far):
    """The share of the odds that lies more than 25% away from the true distance, which is what the score d1 counts. depth in metres, 0 = no reading."""
    i, j = torch.randint(0, 2, (2,)).tolist()  # every second row and column, like odds_loss
    logits, depth = logits[..., i::2, j::2], depth[..., i::2, j::2]
    c, step = centres(logits.shape[1], far)
    k = (torch.log(depth.clamp(min=1e-3)) - c[0]) / step
    bins = torch.arange(logits.shape[1], device=logits.device)[None, :, None, None]
    good = (math.log(1.25) / step + 0.5 - (bins - k).abs()).clamp(0, 1)
    return (1 - (logits.softmax(1) * good).sum(1, keepdim=True))[depth > 0].mean()


class BeforeAfter(nn.Module):
    """Every moment of the recording also hears what comes before and after it, e.g. the first echo that this one is an echo of.
    gaps: columns between the moments that each step listens to. 1, 3, 9 together reach 26 columns to both sides. Changes nothing at first."""
    def __init__(self, c, gaps):
        super().__init__()
        self.steps = nn.ModuleList([nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * d, dilation=d, groups=c), nn.Conv1d(c, c, 1), nn.GroupNorm(4, c), nn.GELU()) for d in gaps])
        self.out = nothing_yet(nn.Conv1d(c, c, 1))

    def forward(self, x):
        y = x
        for step in self.steps:
            y = y + step(y)
        return x + self.out(y)


class More3D(nn.Module):
    """One more look at the neighbouring tiles and distances. Changes nothing at first."""
    def __init__(self, c):
        super().__init__()
        self.go = nn.Sequential(nn.Conv3d(c, c, 3, padding=1), nn.GroupNorm(4, c), nn.GELU(), nothing_yet(nn.Conv3d(c, c, 3, padding=1)))

    def forward(self, x):
        return x + self.go(x)


def nothing_yet(layer):
    """A layer that starts by answering zero."""
    for v in layer.parameters():
        nn.init.zeros_(v)
    return layer


class AllOthers(nn.Module):
    """Every place in a row can listen to all the others and picks the ones that matter (one layer of a transformer). Changes nothing at first."""
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.norm, self.ask, self.out = nn.LayerNorm(c), nn.Linear(c, 3 * c), nothing_yet(nn.Linear(c, c))
        self.think = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nothing_yet(nn.Linear(2 * c, c)))

    def forward(self, x):  # (batch, c, places)
        x = x.transpose(1, 2)
        n, t, c = x.shape
        w = math.pi / 2 ** torch.arange(c // 2, device=x.device).div(c // 2 / math.log2(t))                    # waves from 2 places to twice the row
        at = torch.arange(t, device=x.device)[:, None] * w
        q, k, v = self.ask(self.norm(x) + torch.cat([at.sin(), at.cos()], 1).to(x)).unflatten(2, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return (x + self.think(x)).transpose(1, 2)


class AlongRay(nn.Module):
    """The distances of one tile compare notes, e.g.: a wall that echoes hides what is behind it."""
    def __init__(self, c):
        super().__init__()
        self.go = AllOthers(c, 2)

    def forward(self, x):  # (batch, c, distances, up/down, left/right)
        n, c, k, h, w = x.shape
        return self.go(x.permute(0, 3, 4, 1, 2).reshape(-1, c, k)).reshape(n, h, w, c, k).permute(0, 3, 4, 1, 2)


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
      whole   > 0: the layer also hears how the recording sounds as a whole (reverberation, loudness: a corridor sounds unlike an
              office). So many numbers describe it. They are the same for all places, and they can shift the odds of every distance
      drop    training: this share of the numbers per place is left out at random, so the layer can't rely on any single one of them
      room    the odds of the average training room (average_room) as the first guess, which the sound corrects. Without it the
              layer has no place to keep that the floor is always at the bottom of the picture, because it treats all distances alike
      bands   how many bands of pitches are kept apart
      before_after  every moment also hears what comes before and after it (see BeforeAfter), e.g. (1, 3, 9)
      picture every distance also hears what the whole picture says about it (a corridor has its walls at the same place for many distances)
      deeper  so many more looks at the neighbouring tiles and distances
      all_moments  every moment of the recording can listen to all others
      along_ray    the distances of one tile compare notes (see AlongRay)
      smooth  > 0: directions that are next to each other sound alike. So what is learned per direction is learned for smooth x smooth
              directions only, and the ones in between are blended
      corners a wall meets the floor and the ceiling, and that corner sends the sound straight back, too: after the echo of the wall, by an amount
              that depends on how far below the floor and above the ceiling are. These two heights (metres, for a start) are learned further
      find_ears  the ears are not exactly where the camera is. The layer learns how far below and ahead of it they sit, and works out all moments from there
      again   training: work the steps in between out again when they are needed, instead of keeping them. Less memory, more time"""
    def __init__(self, kinds, t0, per_m, bins, far, near=0.2, tiles=16, width=32, hidden=48, last=32, view=(87, 58), walls=0, turn=30.0, size=1.0, again=True, whole=0, drop=0.0, room=None, bands=16, before_after=(), picture=False, deeper=0, find_ears=False, all_moments=False, along_ray=False, smooth=0, corners=()):
        super().__init__()
        width, hidden, last, ear = (4 * round(size * v / 4) for v in (width, hidden, last, 32))
        self.kinds, self.bins, self.tiles, self.width, self.walls, self.again = kinds, bins, tiles, width, walls, again
        turns = torch.deg2rad(torch.linspace(-90, 90, round(180 / turn) + 1))
        self.cases = len(turns) + 2
        conv = lambda i, o, step: [nn.Conv2d(i, o, 3, stride=(step, 1), padding=1), nn.GroupNorm(4, o), nn.GELU()]
        heard = width + walls * (self.cases + 2 * len(turns) * bool(corners))
        self.listen = nn.ModuleList([nn.Sequential(*conv(k, ear // 2, 2), *conv(ear // 2, ear, 2), *conv(ear, ear, 2 if bands <= 16 else 1), nn.AdaptiveAvgPool2d((bands, None)),
                                                   nn.Flatten(1, 2), nn.Conv1d(ear * bands, heard, 1), *([BeforeAfter(heard, before_after)] if before_after else []),
                                                   *([AllOthers(heard, 4)] if all_moments else [])) for k in kinds])
        step = math.log(far / near) / bins
        z = near * torch.exp(step * (torch.arange(bins) + 0.5))
        g = (torch.arange(tiles) + 0.5) / tiles * 2 - 1
        tan = [math.tan(math.radians(v / 2)) for v in view]
        slant = (1 + (g[None] * tan[0]) ** 2 + (g[:, None] * tan[1]) ** 2).sqrt()  # distance along the ray / depth
        r = (z[:, None, None] * slant).flatten()
        self.register_buffer("col", torch.stack([(t + m * r + 0.5) / 256 * 2 - 1 for t, m in zip(t0, per_m)]), persistent=False)
        x, y = (g[None] * tan[0]).expand(tiles, -1), (g[:, None] * tan[1]).expand(-1, tiles)                  # right and down, for 1 m ahead
        if walls:
            nearest = torch.stack([t.cos() + x * t.sin() for t in turns] + [y, -y])                           # distance of the wall / depth
            d = torch.where(nearest > 0.02, nearest, torch.tensor(-1e4))[:, None] * z[None, :, None, None]    # no such wall: look outside the recording
            self.corners = nn.Parameter(torch.tensor(corners) / 4) if corners else None                      # 1 = 4 m, so that they move fast enough
            if corners:
                assert not find_ears, "corners and find_ears do not go together yet"
                self.register_buffer("wall_d", d[:len(turns)].flatten(1), persistent=False)
                self.t0, self.columns = t0, per_m
            self.register_buffer("wall_col", torch.stack([(t + m * d.flatten(1) + 0.5) / 256 * 2 - 1 for t, m in zip(t0, per_m)]), persistent=False)
        self.register_buffer("per_m", torch.tensor(per_m, dtype=torch.float32) / 128, persistent=False)
        self.ears = nn.Parameter(torch.zeros(2)) if find_ears else None                                       # down and ahead, 1 = 4 m, so that it moves fast enough
        if find_ears:
            self.t0, self.columns = t0, per_m
            self.register_buffer("place", (z[:, None, None, None] * torch.stack([x, y, torch.ones_like(x)])).transpose(0, 1).flatten(1), persistent=False)
            faces = [[t.sin().item(), 0, t.cos().item()] for t in turns] + [[0, 1, 0], [0, -1, 0]]            # the wall turned by t, floor, ceiling
            self.register_buffer("faces", torch.tensor(faces, dtype=torch.float32), persistent=False)
        self.late = nn.Parameter(torch.zeros(len(kinds)))  # metres to look later than the geometry says (speaker beside the ears, length of the chirp)
        c = width * len(kinds) + walls * self.cases
        self.dir1, self.dir2 = (nn.Parameter(0.5 * torch.randn(1, k, 1, smooth or tiles, smooth or tiles)) for k in (c, hidden))  # what is learned per direction
        self.mix1, self.mix2 = nn.Conv3d(c, hidden, 1), nn.Conv3d(hidden, last, 1)
        self.clean, self.drop = nn.Sequential(nn.GELU(), *(More3D(last) for _ in range(deeper)), Tidy(last)), nn.Dropout3d(drop)
        self.picture = nothing_yet(nn.Conv1d(2 * hidden, hidden, 3, padding=1)) if picture else None
        self.ray = AlongRay(last) if along_ray else nn.Identity()
        self.whole = nn.Sequential(nn.Linear(2 * len(kinds) * heard, whole), nn.GELU(), nn.Dropout(0.1)) if whole else None
        self.room = None if room is None else nn.Parameter(room.clone())
        if whole:
            self.tell, self.shift = nn.Linear(whole, hidden), nn.Linear(whole, bins)
            nothing_yet(self.tell), nothing_yet(self.shift)

    def moments(self):
        """Column of the echo in every kind of picture: from every place, and from the wall that this place would be a part of."""
        if self.ears is None:
            return self.col, self.wall_col if self.walls else None
        with torch.autocast(self.place.device.type, enabled=False):  # needs all digits
            ears = 4 * F.pad(self.ears, (1, 0))                                       # right, down, ahead of the camera, in metres
            to_column = lambda d: torch.stack([(t + m * d + 0.5) / 256 * 2 - 1 for t, m in zip(self.t0, self.columns)])
            wall = None
            if self.walls:
                d = self.faces @ self.place                                           # distance of the wall from the camera, then from the ears
                there = d > 0.02 * self.place[2]
                d = d - (self.faces @ ears)[:, None]
                wall = to_column(torch.where(there & (d > 0), d, torch.full_like(d, -1e4)))
            return to_column((self.place - ears[:, None]).norm(dim=0)), wall

    def hear(self, f, col):
        """Every case (a wall that faces one way) has its own numbers and its own moments, col: (cases, places). Returns (batch, cases, numbers, places)."""
        n = len(f)
        col = col.repeat(n, 1)[:, None]
        w = F.grid_sample(f.unflatten(1, (len(col) // n, self.walls)).flatten(0, 1), torch.stack([col, torch.zeros_like(col)], -1), padding_mode="zeros", align_corners=False)
        return w[:, :, 0].unflatten(0, (n, len(col) // n))

    def direction(self, w):
        """What is learned per direction, for all tiles."""
        return w if w.shape[-1] == self.tiles else F.interpolate(w[:, :, 0], size=(self.tiles, self.tiles), mode="bilinear", align_corners=True)[:, :, None]

    def weigh(self, whole, *look):
        v = torch.cat(look, 1).unflatten(2, (self.bins, self.tiles, self.tiles))     # (batch, features, distance, up/down, left/right)
        v = self.drop(F.gelu(self.mix1(v * (1 + self.direction(self.dir1))) + whole))
        if self.picture is not None:
            v = v + self.picture(torch.cat([v.mean((3, 4)), v.amax((3, 4))], 1))[..., None, None]
        return self.ray(self.mix2(v * (1 + self.direction(self.dir2))))

    def forward(self, x):
        # training with again: keep only what goes from step to step and work the rest out again for the gradients. Same numbers, much less memory
        do = (lambda f, *v: checkpoint(f, *v, use_reentrant=False, preserve_rng_state=self.drop.p > 0)) if self.again and torch.is_grad_enabled() else (lambda f, *v: f(*v))
        look, wall, later, sound = [], 0, self.late * self.per_m, []
        cols, wall_cols = self.moments()
        for n, (part, listen, col) in enumerate(zip(x.split(self.kinds, 1), self.listen, cols + later[:, None])):
            f = do(listen, part)[:, :, None]                                         # (batch, width, 1, time)
            sound += [f.mean((2, 3)), f.amax((2, 3))] if self.whole else []
            at = torch.stack([col, torch.zeros_like(col)], -1)[None, None].expand(len(x), -1, -1, -1)
            look.append(F.grid_sample(f[:, :self.width].float(), at, padding_mode="zeros", align_corners=False)[:, :, 0])
            if self.walls:
                near, corner = f[:, self.width:].float().split([self.walls * self.cases, f.shape[1] - self.width - self.walls * self.cases], 1)
                wall = wall + self.hear(near, wall_cols[n] + later[n]).flatten(1, 2)
                if self.corners is not None:
                    d = (self.wall_d[None] ** 2 + (4 * self.corners[:, None, None]) ** 2).sqrt().flatten(0, 1)
                    v = self.hear(corner, (self.t0[n] + self.columns[n] * d + 0.5) / 256 * 2 - 1 + later[n]).unflatten(1, (2, -1)).sum(1)
                    wall = wall + F.pad(v, (0, 0, 0, 0, 0, 2)).flatten(1, 2)                  # to the numbers of the wall itself, floor and ceiling get none
        look += [wall] if self.walls else []
        first = 0 if self.room is None else self.room
        if self.whole is None:
            return do(self.clean, do(self.weigh, 0, *look))[:, 0] + first               # odds: (batch, distance, up/down, left/right)
        sound = self.whole(torch.cat(sound, 1))
        return do(self.clean, do(self.weigh, self.tell(sound)[:, :, None, None, None], *look))[:, 0] + self.shift(sound)[:, :, None, None] + first


class Edges(nn.Module):
    """From 16 x 16 tiles to 64 x 64: every new pixel mixes the odds of the 9 tiles around it, with learned shares, so that edges can be sharp
    (as in RAFT, Teed and Deng 2020). At first it does the same as smooth (bilinear) enlarging."""
    def __init__(self, bins, times=4):
        super().__init__()
        self.times, self.share = times, nn.Sequential(nn.Conv2d(bins, 64, 3, padding=1), nn.GELU(), nothing_yet(nn.Conv2d(64, 9 * times ** 2, 1)))
        at = (torch.arange(times) + 0.5) / times - 0.5
        w = (1 - (at[:, None] - torch.arange(-1, 2)).abs()).clamp(min=0)                      # share of the tile before, here and after
        self.share[-1].bias.data = torch.log(torch.einsum("ir,jc->rcij", w, w) + math.exp(-8)).flatten()

    def forward(self, q):
        B, K, H, W = q.shape
        m = self.share(q / 5).view(B, 1, 9, self.times ** 2, H, W).softmax(2)
        near = F.unfold(F.pad(q, (1, 1, 1, 1), mode="replicate"), 3).view(B, K, 9, 1, H, W)
        return F.pixel_shuffle((m * near).sum(2).flatten(1, 2), self.times)


class WithBeam(nn.Module):
    """A U-Net and a beam layer that look at the same sound: their odds are multiplied (the raw numbers added). unet = None: the beam layer alone."""
    def __init__(self, unet, beam, edges=None):
        super().__init__()
        self.unet, self.beam, self.edges = unet, beam, edges

    def forward(self, x):
        out = self.beam(x) if self.edges is None else self.edges(self.beam(x))
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out if self.unet is None else out + self.unet(x)
