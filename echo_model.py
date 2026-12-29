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
  Pupil     the same for the sonar layer (Beam), which has no code of its own
  Beam      the sonar layer. Outline: a part of it that first finds the walls all around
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


class Pupil(nn.Module):
    """What the sonar layer knows about every tile, in the words of a teacher that sees. The layer has its numbers for every distance of a tile, so they
    are averaged first, with the odds that it gives to these distances. Only needed in training."""
    def __init__(self, c):
        super().__init__()
        self.say = nn.Sequential(nn.Conv2d(c, WIDTH, 1), nn.GELU(), nn.Conv2d(WIDTH, WIDTH, 1))

    def forward(self, known, raw):  # (batch, c, distance, up/down, left/right) and (batch, distance, up/down, left/right)
        v = (known.float() * raw.float().softmax(1)[:, None]).sum(2)
        return F.layer_norm(self.say(v).movedim(1, -1), (WIDTH,)).movedim(-1, 1)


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


def earlier(room, time, n, seconds, every=1, steps=False):
    """For every recording the n recordings before it in the same room, at most `seconds` before it; itself where there is none. every: only every second (third ...) one.
    steps: the time counts the steps of a walk (berkeley_rooms.py, simulate_rooms.py), so take the recordings from exactly 1, 2 ... x every steps before."""
    import numpy as np
    out = np.tile(np.arange(len(room)), (n, 1))
    if steps:
        number = {k: i for i, k in enumerate(zip(room, np.round(time).astype(np.int64)))}
        for i, (r, t) in enumerate(zip(room, np.round(time).astype(np.int64))):
            for k in range(1, n + 1):
                out[k - 1, i] = number.get((r, t - k * every), i) if k * every <= seconds else i
        return out
    order = np.lexsort((time, room))
    for a, i in enumerate(order):
        for k in range(1, n + 1):
            b = a - k * every
            if b >= 0 and room[order[b]] == room[i] and 0 <= time[i] - time[order[b]] <= seconds:
                out[k - 1, i] = order[b]
    return out


def with_movement(x, moved):
    """The movement (recordings, echoes, 3) travels with the pictures: the first numbers of one more channel at their end."""
    last = x.new_zeros(len(x), 1, *x.shape[2:])
    last[:, 0, 0, :moved[0].numel()] = moved.flatten(1).to(x)
    return torch.cat([x, last], 1)


def without_movement(x, echoes):
    return x[:, :-1], x[:, -1, 0, :3 * echoes].float().unflatten(1, (echoes, 3))


def movement(steps, room, time, n, every=1):
    """Where was the robot 1, 2 ... n times `every` recordings earlier, seen from where it is now? steps: the part of a table from how_far.py --path, one row
    for every recording: how it moved since the one before it. Returns (recordings, n, 3): metres to the right and ahead, radians that it has turned to the
    right since, and (recordings, n): is that known? One step that is not known (or fits badly) hides everything before it."""
    import numpy as np
    went = {k: v for k, v in zip(zip(steps["place"], np.round(steps["time"]).astype(np.int64)), zip(steps["ahead"], steps["side"], steps["turned"], steps["fits"]))}
    out, known = np.zeros((len(room), n, 3), np.float32), np.zeros((len(room), n), bool)
    for i, (r, t) in enumerate(zip(room, np.round(time).astype(np.int64))):
        x = z = by = 0.0
        for k in range(1, every * n + 1):
            ahead, side, turned, fits = went.get((r, t - k + 1), (0, 0, 0, 0))
            if not fits >= 0.4:
                break
            right, front = ahead * math.sin(turned) - side * math.cos(turned), -ahead * math.cos(turned) - side * math.sin(turned)
            x, z, by = x + right * math.cos(by) - front * math.sin(by), z + right * math.sin(by) + front * math.cos(by), by + turned
            if k % every == 0:
                out[i, k // every - 1], known[i, k // every - 1] = (x, z, by), True
    return out, known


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


def camera(maps, view):
    """How the depth camera looks into the room: (its tilt in degrees, above 0 = it looks up; its height above the floor in metres), or None if that is not clear.
    A floor is level. So with the right tilt taken out, the near and the far floor in all pictures are at the same height, and this height stands out most.
    It is measured four times, in a quarter of the pictures each, and all four have to agree. maps and view: as in heights."""
    n = maps.shape[1]
    down = ((torch.arange(n // 2, n) + 0.5) / n * 2 - 1) * math.tan(math.radians(view[1] / 2))
    found = []
    for z in (maps[k::4, n // 2:] for k in range(4)):
        seen, best = (z > 0) & (z < 8), (-1,)                                              # what is farther away is too rough, and distances may be cut off at 12 m
        for tilt in [0.25 * k for k in range(-60, 61)]:                                   # -15 to 15 degrees
            y = z * (down * math.cos(math.radians(tilt)) - math.sin(math.radians(tilt)))[None, :, None]
            count = F.avg_pool1d(torch.histc(y[seen & (y > 0.1)], 150, 0.1, 3.1)[None], 3, 1, 1)[0]  # steps of 2 cm
            more = count[5:-5] - torch.maximum(count[:-10], count[10:])                   # than 10 cm higher up and 10 cm farther down: walls are everywhere, the floor is not
            best = max(best, (more.max().item(), tilt, 0.21 + 0.02 * more.argmax().item()))
        found.append(best[1:])
    tilt, high = (sorted(v) for v in zip(*found))
    clear = tilt[-1] - tilt[0] <= 1 and high[-1] - high[0] <= 0.08 and high[0] > 0.3
    return ((tilt[1] + tilt[2]) / 2, (high[1] + high[2]) / 2) if clear else None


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


class Compare(nn.Module):
    """All walls that could be there look at each other: at their neighbours (a little further away, a little more to the left), at the opposite wall and
    at the ones at right angles, because rooms have square corners. The last two rows are the floor and the ceiling."""
    def __init__(self, c, around):
        super().__init__()
        self.around = around
        self.near, self.flat = nn.Conv2d(c, c, 3), nn.Conv1d(2 * c, 2 * c, 3, padding=1, groups=2)
        self.others, self.norm = nn.Conv2d(10 * c, c, 1), nn.GroupNorm(4, c)

    def forward(self, x):                                                            # (batch, c, directions + 2, distances)
        ring, flat = x.split([self.around, 2], 2)
        near = self.near(F.pad(F.pad(ring, (0, 0, 1, 1), mode="circular"), (1, 1, 0, 0), mode="replicate"))
        flat = self.flat(flat.transpose(1, 2).flatten(1, 2)).unflatten(1, (2, -1)).transpose(1, 2)
        turned = lambda v, k: torch.cat([v[:, :, :self.around].roll(k * self.around // 4, 2), v[:, :, self.around:]], 2)
        best = x.amax(3, keepdim=True)                                               # of all distances
        rest = [best, best[:, :, self.around:].mean(2, keepdim=True)] + [turned(x, k) for k in (1, 2, 3)] + [turned(best, k) for k in (1, 2, 3)]
        rest += [best[:, :, :self.around].amax(2, keepdim=True), ring.amax(2, keepdim=True)]
        return x + F.gelu(self.norm(torch.cat([near, flat], 2) + self.others(torch.cat([v.expand_as(x) for v in rest], 1))))


class Agree(nn.Module):
    """Where do both ears hear the same click? (the picture sound.meet, one dot for every echo). A wall, or a place that we look at, has a known distance and a
    known delay between the ears, so its evidence can be looked up directly. Nothing has to be learned about directions. The dots are small and the
    cells of the map of walls and the tiles of the picture are not, so the best dot inside a cell or tile counts.
    Ahead or behind can't be told by the delay, both get the same evidence. That is left to the loudness, which the other parts of the layer hear."""
    def __init__(self, t0, per_m, scale, z, x, y, far, around, steps, ears=0.235, cells=96, inside=24, rows=128, most=31.5, rate=44100, speed=340.0):
        super().__init__()
        self.scale, self.inside, self.steps, self.numbers = scale, inside, steps, 5
        self.ears, self.late = nn.Parameter(torch.tensor(float(ears))), nn.Parameter(torch.zeros(()))    # metres between the ears, metres to look later
        self.t0, self.per_m, self.per_row = t0, per_m, rate / speed / most           # metres of difference between the ears to the height of the picture (-1 to 1)
        lo, hi = 0.25, 1.1 * far
        at = lambda r: torch.log(r / lo) / math.log(hi / lo) * 2 - 1
        self.register_buffer("r", lo * (hi / lo) ** ((torch.arange(cells * inside) + 0.5) / (cells * inside)), persistent=False)
        self.register_buffer("rows", (torch.arange(rows) + 0.5) / rows * 2 - 1, persistent=False)
        self.learn = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, self.numbers - 1, 3, padding=1))
        # walls: five directions and two distances inside every cell, the last two rows are the floor and the ceiling
        turn = 2 * math.pi * (torch.arange(around)[:, None] + (torch.arange(5) - 2) / 5) / around
        p = lo * (hi / lo) ** ((torch.arange(steps)[:, None] + torch.tensor([0.25, 0.75])) / steps)
        self.register_buffer("wall_row", torch.cat([turn.sin(), torch.zeros(2, 5)])[:, None, :, None].expand(-1, steps, -1, 2).flatten(1), persistent=False)
        self.register_buffer("wall_col", at(p)[None, :, None].expand(around + 2, -1, 5, -1).flatten(1), persistent=False)
        # places: three across every tile and three along the line of sight
        third = torch.tensor([-1 / 3, 0, 1 / 3])
        x = x[:, None] + (x[1] - x[0]) * third
        slant = (1 + x[None] ** 2 + y[:, None, None] ** 2).sqrt()                    # (up/down, left/right, 3)
        r = z[:, None, None, None, None] * slant[..., None] * torch.exp(math.log(z[1] / z[0]) * third)
        self.register_buffer("place_row", (x[None] / slant)[None, ..., None].expand_as(r).flatten(1), persistent=False)
        self.register_buffer("place_col", at(r).flatten(1), persistent=False)

    def forward(self, picture):
        """picture: (batch, parts, delays, moments), a long picture comes in several parts. Returns the evidence for all places (batch, numbers, places) and all walls
        (batch, numbers, directions + 2, distances)."""
        n, picture = len(picture), self.scale * picture.transpose(1, 2).flatten(2)[:, None]
        col = (self.t0 + self.per_m * (self.r + self.late) + 0.5) / 256 * 2 - 1
        look = lambda v, row, c: F.grid_sample(v, torch.stack([c, row], -1)[None].expand(n, -1, -1, -1), padding_mode="zeros", align_corners=False)
        v = look(picture, *torch.meshgrid(self.rows, col, indexing="ij")).unflatten(-1, (-1, self.inside)).amax(-1)  # evenly spaced in the logarithm of the distance
        v = torch.cat([v, self.learn(v)], 1)
        height = self.ears * self.per_row
        places = look(v, self.place_row * height, self.place_col).unflatten(-1, (-1, 9)).amax(-1).flatten(2)
        return places, look(v, self.wall_row * height, self.wall_col).unflatten(-1, (self.steps, 10)).amax(-1)


def moved(step, turn, back):
    """Where the robot was `back` recordings ago, seen from where it is now, if it always moves `step` metres and turns by `turn` radians to the right:
    how far right, how far ahead (a negative number: it was behind), and by how much it has turned since then."""
    x = z = 0.0
    for k in range(back):
        a = -(k + 0.5) * turn
        x, z = x - step * math.sin(a), z - step * math.cos(a)
    return [x, z, back * turn]


class Outline(nn.Module):
    """First the walls, then the picture. A wall has a direction (all around, also behind the robot) and a distance. So all walls that could be there make
    a map: directions x distances, plus one row each for the floor and the ceiling. The echo of each of them would come back at a known moment.
    The map first holds what is heard at that moment, with its own numbers for every direction. A few looks (Compare) then decide which of these
    walls are there. Then the picture is drawn: every ray of the camera ends at the first wall, floor or ceiling that it meets.
    before > 0: the robot remembers so many earlier echoes. A wall behind it sounds almost like one ahead. But when the robot moves on, the wall ahead comes
    nearer and the one behind goes away. So every wall is also looked up in the earlier echoes, where it must have been back then. How far the robot has moved
    is not known, so this is done for several movements per recording (moves: metres ahead, radians to the right), and the network learns what to make of them.
    vote: every movement gets a map of its own, and all walls together vote for one of them: if the robot really moved like that, the echoes agree with each other."""
    def __init__(self, kinds, t0, per_m, z, x, y, far, k=4, c=24, around=24, steps=48, looks=3, tell=8, more=0, drop=0.0, before=0, moves=(), vote=False, tilt=0.0):
        super().__init__()
        self.around, self.k, self.tell, self.drop = around, k, tell, nn.Dropout(drop)
        lo, hi = 0.25, 1.1 * far
        p = lo * torch.exp(math.log(hi / lo) * (torch.arange(steps) + 0.5) / steps)
        self.register_buffer("col", torch.stack([(t + m * p + 0.5) / 256 * 2 - 1 for t, m in zip(t0, per_m)]), persistent=False)
        self.first = nn.Conv2d(k * kinds + more, c, 1)
        self.compare = nn.ModuleList([Compare(c, around) for _ in range(looks)])
        self.wall = nn.Conv2d(c, 1 + tell, 1)                                        # is there a wall, and what else to say about it
        self.start, self.trust = nn.Parameter(torch.tensor(-6.0)), nn.Parameter(torch.tensor(1.0))
        turn = 2 * math.pi * torch.arange(around) / around                           # 0 = ahead, 90 degrees = right
        up = math.radians(tilt)
        ahead = turn.cos()[:, None] * math.cos(up) + x[None] * turn.sin()[:, None]   # how far the wall is that faces us from there and runs through a place 1 m ahead
        y = y * math.cos(up) - math.sin(up)
        level = torch.stack([y, -y])                                                 # the same for the floor and the ceiling
        d, e = ahead[:, None] * z[None, :, None], level[:, None] * z[None, :, None]  # (directions, depths, left/right) and (2, depths, up/down)
        at = lambda v: torch.log(v.clamp(min=1e-3) / lo) / math.log(hi / lo) * 2 - 1
        ok = lambda v, s: (s[:, None] > 0.05) & (v > lo) & (v < hi)
        self.register_buffer("at", torch.cat([at(d), at(e)]).flatten(1), persistent=False)
        self.register_buffer("ok", torch.cat([ok(d, ahead), ok(e, level)]).flatten(1), persistent=False)
        self.shape, self.before, self.vote = (len(z), len(x)), before, vote
        if before:
            self.known, self.moved = moves == "known", None                          # known: the movement of every recording, see forward of Beam
            all_ = 1 + before * (1 if vote or self.known else len(moves))
            self.t0, self.columns = t0, per_m
            self.register_buffer("p", p, persistent=False)
            self.register_buffer("face", torch.stack([turn.sin(), turn.cos()]), persistent=False)
            if vote:
                self.judge = nn.Sequential(nn.Conv2d(c, 16, 1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
                self.voice = nn.Linear(32, 1)
            self.join = nn.Conv2d(c * all_, c, 1)
            with torch.no_grad():                                                    # starts as the average over the echoes
                self.join.weight.mul_(0.1)
                self.join.bias.zero_()
                for e in range(all_):
                    self.join.weight[torch.arange(c), e * c + torch.arange(c), 0, 0] += (1 if e == 0 else before / (all_ - 1)) / (1 + before)
            if not self.known:
                was = torch.tensor([[moved(*m, e) for m in moves] for e in range(1, before + 1)], dtype=torch.float32)   # (echoes, movements, 3)
                for name, v in zip(("then_row", "then_col", "then_ok"), self.back_then(was)):
                    self.register_buffer(name, v.clone(), persistent=False)

    def back_then(self, was):
        """Where every wall was back then. was: (echoes, movements, 3): metres to the right and ahead from here to the place where the robot was, and by how much it
        has turned to the right since. Returns the row and the column to look at and if there can be such a wall: (echoes, movements, directions + 2, distances),
        the column for every kind of picture."""
        n, k, around = len(was), was.shape[1], self.around
        d = self.p[None, None, None] - (was[..., :2] @ self.face)[..., None]                                             # how far away every wall was back then
        d = torch.cat([d, self.p.expand(n, k, 2, -1)], 2)                                                                # the floor and the ceiling stay
        row = (torch.arange(around, device=was.device) + was[..., 2:] / (2 * math.pi / around)) % around                 # and in which direction it was
        row = torch.cat([row, torch.tensor([around + 1.0, around + 2.0], device=was.device).expand(n, k, 2)], 2)         # row `around` = row 0 again, see earlier
        return ((row + 0.5) / (around + 3) * 2 - 1)[..., None].expand_as(d), torch.stack([(t + m * d.clamp(min=0) + 0.5) / 256 * 2 - 1 for t, m in zip(self.t0, self.columns)]), d > 0

    def earlier(self, sound, later):
        """What the earlier echoes say about every wall. sound: for every kind of picture (batch, echoes, k * (directions + 2), time)"""
        n, rows, out = len(sound[0]), self.around + 2, []
        for e in range(self.before):
            heard = []
            if self.known:                                                           # the places to look at are different for every recording
                row, cols, ok = self.back_then(self.moved[:, e:e + 1].float())
                for f, col, late in zip(sound, cols, later):
                    f = f[:, e].unflatten(1, (rows, self.k)).transpose(1, 2)
                    f = torch.cat([f[:, :, :self.around], f[:, :, :1], f[:, :, self.around:]], 2)
                    heard.append(F.grid_sample(f, torch.stack([col + late, row], -1)[:, 0], padding_mode="zeros", align_corners=False) * ok)
                out.append(self.first(torch.cat(heard, 1)))
                continue
            for f, col, late in zip(sound, self.then_col, later):
                f = f[:, e].unflatten(1, (rows, self.k)).transpose(1, 2)             # (batch, k, directions + 2, time)
                f = torch.cat([f[:, :, :self.around], f[:, :, :1], f[:, :, self.around:]], 2)
                at = torch.stack([col[e] + late, self.then_row[e]], -1).flatten(0, 1)[None].expand(n, -1, -1, -1)
                v = F.grid_sample(f, at, padding_mode="zeros", align_corners=False).unflatten(2, (-1, rows))
                heard.append((v * self.then_ok[e]).transpose(1, 2).flatten(0, 1))     # (batch x movements, k, directions + 2, distances)
            out.append(self.first(torch.cat(heard, 1)).unflatten(0, (n, -1)).flatten(1, 2))
        return torch.cat(out, 1)

    def look_up(self, f, at, outside):
        """Values of f (batch, numbers, columns) at the places `at` (batch, places), -1 = left end, 1 = right end. outside: "zeros" or "border" = the last value."""
        return F.grid_sample(f[:, :, None], torch.stack([at, torch.zeros_like(at)], -1)[:, None], padding_mode=outside, align_corners=False)[:, :, 0]

    def forward(self, sound, later, agree=None, before=None, there=None):
        """sound: for every kind of picture (batch, k * (directions + 2), time). agree: evidence that needs no learning, see Agree. before: the same as sound for the
        earlier echoes, there: (batch, echoes), 0 where there is no earlier echo. Returns the odds of the drawn picture (batch, depths, up/down, left/right)
        and what the walls have to say to every place: (batch, tell, depths, up/down, left/right)."""
        n, rows = len(sound[0]), self.around + 2
        heard = [self.look_up(f, (col + late).expand(n, -1), "zeros").unflatten(1, (rows, self.k)).transpose(1, 2) for f, col, late in zip(sound, self.col, later)]
        m = self.first(torch.cat(heard + ([] if agree is None else [agree]), 1))
        if self.before:
            old = self.earlier(before, later).unflatten(1, (self.before, -1)) * there[:, :, None, None, None]
            if self.vote:
                old = old.unflatten(2, (-1, m.shape[1])).transpose(1, 2).flatten(2, 3)  # (batch, movements, echoes x numbers, directions + 2, distances)
                maps = self.join(torch.cat([m[:, None].expand(-1, old.shape[1], -1, -1, -1), old], 2).flatten(0, 1))
                q = self.judge(maps)
                self.votes = self.voice(torch.cat([q.mean((2, 3)), q.amax((2, 3))], 1)).view(n, -1).softmax(1)
                m = (maps.unflatten(0, (n, -1)) * self.votes[:, :, None, None, None]).sum(1)
            else:
                m = self.join(torch.cat([m, old.flatten(1, 2)], 1))
        for look in self.compare:
            m = look(self.drop(m))
        m = self.wall(m).float()                                                     # (batch, 1 + tell, directions + 2, distances)
        self.sure = torch.sigmoid(m[:, 0] + self.start)                              # how sure it is about every wall: for a floor plan, and to keep them few
        v = self.look_up(m.transpose(1, 2).flatten(0, 1), self.at.repeat(n, 1), "border").unflatten(0, (n, rows))
        walls, flat = v[:, :, 0].masked_fill(~self.ok, -30).split([self.around, 2], 1)
        some = torch.logsumexp(walls, 1).unflatten(1, self.shape)[:, :, None]        # does any wall run through this place?
        level = torch.logsumexp(flat, 1).unflatten(1, self.shape)[..., None]         # or the floor or the ceiling?
        u = torch.logaddexp(some, level) + self.start
        free = F.logsigmoid(-u)
        odds = F.logsigmoid(u) + free.cumsum(1) - free                               # something is here, and nothing is before it
        told = (walls.softmax(1)[:, :, None] * v[:, :self.around, 1:]).sum(1).unflatten(2, self.shape)[:, :, :, None]
        return odds, told.expand(-1, -1, -1, self.shape[1], -1)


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
      outline > 0: first find the walls all around, then draw the picture (see Outline). So many numbers per direction, e.g. 4
      meet    the input has one more picture at its end, sound.meet, see Agree. A dictionary with t0, per_m and scale for it
      before  so many earlier echoes are remembered, see Outline (needs outline). Every kind of picture then has first the channels of the present
              echo, then those of the one before, and so on. Where there is no earlier echo, the present one stands in its place
      moves   how the robot may have moved from one recording to the next: (metres ahead, radians to the right), ... Or "known": then forward gets
              the movement of every recording: (batch, echoes, 3), metres to the right and ahead from here to where it was, radians it has turned to the right since
      tilt    degrees, above 0 = the depth camera looks up. Then the floor and the ceiling are elsewhere in the picture, see camera
      again   training: work the steps in between out again when they are needed, instead of keeping them. Less memory, more time.
              "before" = only those of the earlier echoes"""
    def __init__(self, kinds, t0, per_m, bins, far, near=0.2, tiles=16, width=32, hidden=48, last=32, view=(87, 58), walls=0, turn=30.0, size=1.0, again=True, whole=0, drop=0.0, room=None, bands=16, before_after=(), picture=False, deeper=0, find_ears=False, all_moments=False, along_ray=False, smooth=0, corners=(), outline=0, meet=None, before=0, moves=(), vote=False, tilt=0.0):
        super().__init__()
        width, hidden, last, ear = (4 * round(size * v / 4) for v in (width, hidden, last, 32))
        self.kinds, self.bins, self.tiles, self.width, self.walls, self.again, self.before = kinds, bins, tiles, width, walls, again, before
        assert not before or (outline and moves and not meet), "earlier echoes are for the walls: before needs outline and moves, and does not go with meet"
        turns = torch.deg2rad(torch.linspace(-90, 90, round(180 / turn) + 1))
        self.cases = len(turns) + 2
        conv = lambda i, o, step: [nn.Conv2d(i, o, 3, stride=(step, 1), padding=1), nn.GroupNorm(4, o), nn.GELU()]
        heard = width + walls * (self.cases + 2 * len(turns) * bool(corners))
        self.around = 24 if outline else 0
        self.more = outline * (self.around + 2)
        heard += self.more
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
        assert not (tilt and meet), "tilt does not go together with meet"
        up = math.radians(tilt)
        x, y = (g[None] * tan[0]).expand(tiles, -1), (g[:, None] * tan[1]).expand(-1, tiles)                  # right and down in the picture, for 1 m along the line of sight
        ahead, y = math.cos(up) + y * math.sin(up), y * math.cos(up) - math.sin(up)                           # the same in the room, where down is straight down
        if walls:
            nearest = torch.stack([t.cos() * ahead + x * t.sin() for t in turns] + [y, -y])                           # distance of the wall / depth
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
            self.register_buffer("place", (z[:, None, None, None] * torch.stack([x, y, ahead])).transpose(0, 1).flatten(1), persistent=False)
            faces = [[t.sin().item(), 0, t.cos().item()] for t in turns] + [[0, 1, 0], [0, -1, 0]]            # the wall turned by t, floor, ceiling
            self.register_buffer("faces", torch.tensor(faces, dtype=torch.float32), persistent=False)
        self.late = nn.Parameter(torch.zeros(len(kinds)))  # metres to look later than the geometry says (speaker beside the ears, length of the chirp)
        steps = 48                                                                    # distances of the walls that Outline looks for
        self.agree = Agree(z=z, x=g * tan[0], y=g * tan[1], far=far, around=24, steps=steps, **meet) if meet else None
        self.outline = Outline(len(kinds), t0, per_m, z, g * tan[0], g * tan[1], far, k=outline, c=4 * round(size * 12), around=self.around, steps=steps, tell=4 * round(size * 4),
                               more=self.agree.numbers if meet else 0, drop=2 * drop, before=before, moves=moves, vote=vote, tilt=tilt) if outline else None
        self.drawn = None                                                             # the picture that Outline draws, for the training
        c = width * len(kinds) + walls * self.cases
        c += (1 + self.outline.tell if outline else 0) + (self.agree.numbers if meet else 0)
        self.dir1, self.dir2 = (nn.Parameter(0.5 * torch.randn(1, k, 1, smooth or tiles, smooth or tiles)) for k in (c, hidden))  # what is learned per direction
        self.mix1, self.mix2 = nn.Conv3d(c, hidden, 1), nn.Conv3d(hidden, last, 1)
        self.clean, self.drop = nn.Sequential(nn.GELU(), *(More3D(last) for _ in range(deeper)), Tidy(last)), nn.Dropout3d(drop)
        self.picture = nothing_yet(nn.Conv1d(2 * hidden, hidden, 3, padding=1)) if picture else None
        self.ray = AlongRay(last) if along_ray else nn.Identity()
        self.whole = nn.Sequential(nn.Linear(2 * len(kinds) * heard, whole), nn.GELU(), nn.Dropout(0.1)) if whole else None
        self.room = None if room is None else nn.Parameter(room.clone())
        self.remember, self.known = False, None  # for a teacher: keep what the layer knows about every tile and distance, and its odds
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

    def forward(self, x, moved=None):
        if moved is not None:                                                        # stays until the next time: other parts of a larger network do not know it
            self.outline.moved = moved
        elif self.before and self.outline.known and x.shape[1] > sum(self.kinds) * (1 + self.before):  # it came with the pictures, see with_movement
            x, self.outline.moved = without_movement(x, self.before)
        # training with again: keep only what goes from step to step and work the rest out again for the gradients. Same numbers, much less memory
        once, twice = lambda f, *v: f(*v), lambda f, *v: checkpoint(f, *v, use_reentrant=False, preserve_rng_state=self.drop.p > 0)
        do = twice if self.again is True and torch.is_grad_enabled() else once
        old, there = None, None
        if self.before:                                                              # (batch, echoes, channels, pitches, time) for every kind of picture
            all_ = [v.unflatten(1, (1 + self.before, k)) for v, k in zip(x.split([k * (1 + self.before) for k in self.kinds], 1), self.kinds)]
            there = 1 - torch.stack([(v[:, 1:] == v[:, :1]).flatten(2).all(2) for v in all_]).all(0).float()
            old = [(twice if self.again and torch.is_grad_enabled() else once)(listen, v[:, 1:].flatten(0, 1))[:, -self.more:].float().unflatten(0, (len(x), -1)) for v, listen in zip(all_, self.listen)]
            x = torch.cat([v[:, 0] for v in all_], 1)
        x, picture = x[:, :sum(self.kinds)], x[:, sum(self.kinds):]
        look, wall, later, sound, more = [], 0, self.late * self.per_m, [], []
        cols, wall_cols = self.moments()
        for n, (part, listen, col) in enumerate(zip(x.split(self.kinds, 1), self.listen, cols + later[:, None])):
            f = do(listen, part)[:, :, None]                                         # (batch, width, 1, time)
            if self.more:
                f, extra = f.split([f.shape[1] - self.more, self.more], 1)
                more.append(extra[:, :, 0].float())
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
        places, walls = self.agree(picture.float()) if self.agree is not None else (None, None)
        look += [] if places is None else [places]
        first = 0 if self.room is None else self.room
        if self.more:
            self.drawn, told = self.outline(more, later, walls, old, there)
            look += [self.drawn[:, None].flatten(2) / 5, told.flatten(2)]
            first = first + self.outline.trust * self.drawn
        if self.whole is None:
            v = do(self.weigh, 0, *look)
            raw = do(self.clean, v)[:, 0] + first                                        # odds: (batch, distance, up/down, left/right)
        else:
            sound = self.whole(torch.cat(sound, 1))
            v = do(self.weigh, self.tell(sound)[:, :, None, None, None], *look)
            raw = do(self.clean, v)[:, 0] + self.shift(sound)[:, :, None, None] + first
        self.known = (v, raw) if self.remember and self.training else None
        return raw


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
        return out if self.unet is None else out + self.unet(x[:, :sum(self.beam.kinds) * (1 + self.beam.before)])  # all echoes, but not the picture of --meet
