"""The recordings as pictures for the network. The authors' input is a spectrogram of the first 30 m, where the first 8 m, with nearly
all of the pixels, get a quarter of the columns. Here the same recordings can be
  * lined up: every recording is shifted so that the direct sound (speaker straight to the ears) starts at the same moment
  * looked at from closer: a second spectrogram of the first metres only, with finer time steps
  * compared between the ears: for every moment, which delay between left and right fits best (GCC-PHAT). The delay says left or right
  * turned into clicks: a chirp lasts 3 ms, so the echoes of two walls overlap. Undoing the sweep makes every echo a short click
  * evened out: sound spreads, so echoes from far away are weak. As in sonar and ultrasound machines, the volume goes up with time (gain)"""
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SR, SPEED = 44100, 340.0
KEEP = 9000    # samples kept of every recording
BEFORE = 32    # the average direct sound starts this many samples before the direct sound itself ...
LONG = 224     # ... and lasts 5 ms
SEARCH = 1500  # the direct sound is looked for in the first 34 ms
START = 100    # lined up recordings: the direct sound starts at this sample
REACH = 40     # largest delay between the ears that is looked at, in samples (0.9 ms; 23 cm between the ears are 0.7 ms)


def load(root, rows, keep=KEEP):
    """All recordings of a table: (recordings, 2 ears, samples), short ones filled up with silence."""
    wave = torch.zeros(len(rows), 2, keep)
    for i, (folder, name) in enumerate(zip(rows["audio path"], rows["audio file name"])):
        w = sf.read(os.path.join(root, folder, name), dtype="float32", always_2d=True)[0].T[:, :keep]
        wave[i, :, :w.shape[1]] = torch.from_numpy(np.ascontiguousarray(w))
    return wave


def no_rumble(wave, low=300):
    """Take out what is below 300 Hz (only for finding the direct sound)."""
    f = torch.fft.rfftfreq(wave.shape[-1], 1 / SR)
    return torch.fft.irfft(torch.fft.rfft(wave) * ((f - low) / low).clamp(0, 1), wave.shape[-1])


def match(wave, form):
    """How well the average direct sound fits, for every start in the first part of the recordings."""
    x = wave[..., :SEARCH + LONG]
    return F.conv1d(x.reshape(-1, 1, SEARCH + LONG), form[None, None]).reshape(*x.shape[:-1], -1).abs()


def direct_sound(wave, rounds=4):
    """The average direct sound: line the recordings up by their loudest part, average, line up with the average, and again."""
    e = F.avg_pool1d(wave[..., :SEARCH] ** 2, 17, 1, 8)
    start = (e > 0.1 * e.amax(-1, keepdim=True)).float().argmax(-1)
    for n in range(rounds):
        k = (start[..., None] + torch.arange(-BEFORE, LONG - BEFORE)).clamp(0, wave.shape[-1] - 1)
        cut = wave.gather(-1, k)
        form = (cut / (cut.norm(dim=-1, keepdim=True) + 1e-9)).reshape(-1, LONG).mean(0)
        form = form / form.norm()
        start = match(wave, form).argmax(-1) + BEFORE
    return form


def starts(wave, form, first=True):
    """Sample where the direct sound starts, per recording and ear: the first good match (or the best one) with the average direct sound."""
    m = match(wave, form)
    if not first:
        return m.argmax(-1) + BEFORE
    top = (m == F.max_pool1d(m, 41, 1, 20)) & (m > 0.5 * m.amax(-1, keepdim=True))
    return top.float().argmax(-1) + BEFORE


def line_up(wave, start, to=START):
    """Shift the recordings so that sample `start` moves to sample `to`. start: one per recording (keeps the delay between the ears) or per ear."""
    start = start[:, None].expand(-1, 2) if start.ndim == 1 else start
    k = torch.arange(wave.shape[-1]) + (start - to)[..., None]
    return torch.where((k >= 0) & (k < wave.shape[-1]), wave.gather(-1, k.clamp(0, wave.shape[-1] - 1)), torch.zeros(()))


BANDS = [(300, 1500), (1500, 4000), (4000, 8000), (8000, 14000), (14000, 20000)]


def loudness(wave, start=START):
    """How echoes fade: power in 5 bands of pitch over time (steps of 64 samples) for recordings whose direct sound starts at sample `start`,
    after the direct sound of every ear was brought to the same size. Shape (recordings, bands, time)."""
    size = wave[..., start:start + 200].norm(dim=-1, keepdim=True).clamp(min=1e-9)
    x = (wave / size).reshape(-1, wave.shape[-1])
    x = torch.stft(x, 256, 64, 128, torch.hann_window(128), return_complex=True).abs().pow(2).reshape(len(wave), 2, 129, -1)
    f = torch.fft.rfftfreq(256, 1 / SR)
    return torch.stack([x[:, :, (f >= lo) & (f < hi)].mean((1, 2)) for lo, hi in BANDS], 1)


def direct_sounds(wave, start=START):
    """The average direct sound of each ear, shape (2, LONG), from lined up recordings. The two microphones never sound quite the same."""
    cut = wave[..., start - BEFORE:start - BEFORE + LONG]
    form = (cut / (cut.norm(dim=-1, keepdim=True) + 1e-9)).mean(0)
    return form / form.norm(dim=-1, keepdim=True)


def left_over(wave, forms, start=START):
    """How much of the direct sound is still there after the average direct sound is taken away (0 = nothing, 1 = everything). For lay_over it should be small."""
    cut = wave[..., start - BEFORE:start - BEFORE + LONG]
    forms = forms.to(wave)
    rest = cut - (cut * forms).sum(-1, keepdim=True) * forms
    return float((rest.norm(dim=-1) / (cut.norm(dim=-1) + 1e-9)).median())


def lay_over(wave, other, forms, start=START):
    """A new room out of two. Sound adds up: one recording laid over another sounds like a room with the walls and the furniture of both.
    The direct sound (from the loudspeaker straight to the ears) must stay single, so it is taken out of the second recording first, and both
    are brought to the same loudness. wave, other: (..., 2, samples), lined up. forms: direct_sounds. The camera would see whatever is nearer."""
    a, b = start - BEFORE, start - BEFORE + LONG
    forms = forms.to(wave)
    one, two = ((w[..., a:b] * forms).sum(-1, keepdim=True) for w in (wave, other))
    rest = other.clone()
    rest[..., a:b] -= two * forms
    return wave + rest * (one / two.clamp(min=1e-6)).clamp(0, 4).mean(-2, keepdim=True)


def clicks(wave, form, reg=0.03, low=300):
    """Undo the sweep of the chirp (pulse compression, as in radar and sonar): every echo becomes a short click. In the 3 ms of a chirp sound goes
    there and back over half a metre, so the echoes of things that are less than half a metre apart overlap. Clicks don't.
    form: the average direct sound, one for both ears (direct_sound) or one for each (direct_sounds). What is always there (loudspeaker, microphones, echoes from
    the robot itself) goes away with it. The click of the direct sound is where the direct sound started. Rumble below 300 Hz is taken out."""
    n = 2 * wave.shape[-1]
    T = torch.fft.rfft(form.to(wave), n)
    P = T.abs() ** 2
    f = torch.fft.rfftfreq(n, 1 / SR, device=wave.device)
    undo = T.conj() / (P + reg * P.amax(-1, keepdim=True)) * ((f - low) / low).clamp(0, 1)
    return torch.roll(torch.fft.irfft(torch.fft.rfft(wave, n) * undo, n), BEFORE, -1)[..., :wave.shape[-1]]


def cut(wave, metres, start=0):
    return wave[..., :start + int((2 * metres / SPEED) * SR)]


def spectrogram(wave, metres=30.0, start=0, win=64, size=None):
    """Loudness for every pitch and moment, as the authors do it (30 m: window 64, a step of 16 samples). Nearer views take smaller steps."""
    w = cut(wave, metres, start)
    x = torch.stft(w.reshape(-1, w.shape[-1]), 512, max(1, round(16 * metres / 30)), win, torch.hann_window(win, device=w.device),
                   center=True, pad_mode="reflect", return_complex=True).abs()
    x = x.reshape(*wave.shape[:-1], *x.shape[1:])
    return x if size is None else F.adaptive_avg_pool2d(x, size)


def gain(x, metres, start, zero, power=1.0):
    """The columns of a spectrogram of the first `metres` (see cut), each multiplied by its distance to this power. The echo of a wall gets
    weaker with the distance, that of a small thing with its square. zero: sample where the direct sound starts."""
    r = (torch.linspace(0, start + 2 * metres / SPEED * SR, x.shape[-1], device=x.device) - zero) / SR * SPEED / 2
    return x * r.clamp(min=0.5) ** power


def delays(wave, metres=8.0, start=0, win=192, fine=4, flat=1.0):
    """For every moment (columns) and every delay between the ears (rows, left first at the top): how well the two ears fit together."""
    w = cut(wave, metres, start)
    x = torch.stft(w.reshape(-1, w.shape[-1]), 512, max(1, w.shape[-1] // 512), win, torch.hann_window(win, device=w.device),
                   center=True, pad_mode="reflect", return_complex=True)
    x = x.reshape(len(wave), 2, *x.shape[1:])
    c = x[:, 0] * x[:, 1].conj()
    c = torch.fft.irfft(c / (c.abs() ** flat + 1e-9), 512 * fine, dim=1) * fine
    return torch.cat([c[:, -REACH * fine:], c[:, :REACH * fine + 1]], 1)[:, None]


def meet(wave, metres, start=0, rows=256, columns=512, smooth=9, most=31):
    """Where do both ears hear the same click? wave: see clicks(). For every delay between the ears (rows, left first at the top) one ear is shifted by this
    delay first, and then both are compared over a few samples only (smooth). So two echoes that arrive half a millisecond apart are kept apart.
    delays() can't do that: it cuts both ears into windows first, and a window has to be longer than the longest delay.
    High = loud, and the same in both ears. Every column holds the best moment inside it. Echoes get weaker with distance, half of that is made up for."""
    end = start + int(2 * metres / SPEED * SR)
    left, right = F.pad(wave[..., :end], (most, most + max(0, end - wave.shape[-1]))).unbind(1)
    mean = lambda v: F.avg_pool1d(v[:, None], smooth, 1, smooth // 2)[:, 0]
    t = torch.arange(end, device=wave.device)
    r = (t - start) / SR * SPEED / 2
    louder, t, out = r.clamp(min=0) ** 0.5 * (r > 0.15), t + most, []                    # without the direct sound
    for k in range(-most, most + 1):
        l, q = left[:, t + k // 2], right[:, t + k // 2 - k]
        v = mean(l * q).clamp(min=0) / (mean(l * l) + mean(q * q) + 1e-12).sqrt() * louder
        out.append(F.adaptive_max_pool1d(v[:, None], columns)[:, 0])
    return F.interpolate(torch.stack(out, 1)[:, None], size=(rows, columns), mode="bilinear", align_corners=False)
