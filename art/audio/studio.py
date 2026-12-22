"""The studio: filters, saturation, rooms, springs, speakers and mixing tools shared by the music and the one-shot sounds.

Everything is float64 at 48 kHz, mono [n] or stereo [n, 2].  Seeds are fixed, so a script always gives the same recording."""
from __future__ import annotations
import os
import sys
import zlib
import numpy as np
from numba import njit
from scipy import signal
from scipy.fft import rfft, irfft, next_fast_len

SR = 48000
TAU = 2 * np.pi


def rng(*key):
    """A generator that belongs to a name: rng("snare", 12)."""
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


db = lambda d: 10 ** (d / 20)
mtof = lambda m: 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)
_N = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note(name):
    """'F#4' -> 66."""
    if not isinstance(name, str):
        return name
    k = 1
    p = _N[name[0]]
    while name[k] in "#b":
        p += 1 if name[k] == "#" else -1; k += 1
    return p + 12 * (int(name[k:]) + 1)


# ---------------------------------------------------------------- filters
def biquad(kind, f, q=0.707, g=0.0, sr=SR):
    w = TAU * min(f, sr * 0.49) / sr; c, s = np.cos(w), np.sin(w); al = s / (2 * q); a = 10 ** (g / 40)
    if kind == "lp":   b, d = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "hp": b, d = [(1 + c) / 2, -1 - c, (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "bp": b, d = [al, 0, -al], [1 + al, -2 * c, 1 - al]
    elif kind == "pk": b, d = [1 + al * a, -2 * c, 1 - al * a], [1 + al / a, -2 * c, 1 - al / a]
    elif kind == "ap": b, d = [1 - al, -2 * c, 1 + al], [1 + al, -2 * c, 1 - al]
    else:
        r = 2 * np.sqrt(a) * al
        k = 1 if kind == "ls" else -1
        b = [a * ((a + 1) - k * (a - 1) * c + r), k * 2 * a * ((a - 1) - k * (a + 1) * c), a * ((a + 1) - k * (a - 1) * c - r)]
        d = [(a + 1) + k * (a - 1) * c + r, -k * 2 * ((a - 1) + k * (a + 1) * c), (a + 1) + k * (a - 1) * c - r]
    b, d = np.array(b, float), np.array(d, float)
    return np.concatenate([b / d[0], d / d[0]])


def eq(x, *bands, sr=SR):
    """eq(x, ("hp", 80), ("pk", 400, 1.0, -4), ("hs", 6000, .7, 3))"""
    return signal.sosfilt(np.array([biquad(*b, sr=sr) for b in bands]), x, axis=0) if bands else x


def shape(points, n=4096, ripple=0.0, seed="shape", sr=SR):
    """Minimum-phase impulse response that follows a drawn frequency response [(Hz, dB), ...]."""
    nf = 8 * n
    f = np.arange(nf // 2 + 1) * sr / nf
    px, py = np.log2([p[0] for p in points]), [p[1] for p in points]
    mag = np.interp(np.log2(np.maximum(f, 1)), px, py)
    if ripple:
        r = rng(seed)
        oct_ = np.linspace(np.log2(20), np.log2(20000), 10 * 9)
        mag = mag + np.interp(np.log2(np.maximum(f, 1)), oct_, r.normal(0, ripple, len(oct_)))
    lm = np.maximum(mag, -110) * np.log(10) / 20
    c = irfft(lm, nf)
    w = np.zeros(nf); w[0] = 1; w[1:nf // 2] = 2; w[nf // 2] = 1
    h = irfft(np.exp(rfft(c * w)), nf)[:n]
    h[-n // 4:] *= np.cos(np.linspace(0, np.pi / 2, n // 4)) ** 2
    return h


def conv(x, h, full=False):
    """Convolution along time; mono with stereo gives stereo."""
    if x.ndim == 1 and h.ndim == 2:
        return np.stack([conv(x, h[:, k], full) for k in range(h.shape[1])], 1)
    if x.ndim == 2:
        return np.stack([conv(x[:, k], h[:, k] if h.ndim == 2 else h, full) for k in range(x.shape[1])], 1)
    n = len(x) + len(h) - 1
    m = next_fast_len(n, real=True)
    y = irfft(rfft(x, m) * rfft(h, m), m)
    return y[:n] if full else y[: len(x)]


def loop_conv(x, h):
    """Convolution on a circle: the tail of the end rings into the beginning."""
    y = conv(x, h, True)
    return wrap(y, len(x))


def wrap(y, n):
    out = y[:n].copy()
    k = n
    while k < len(y):
        s = y[k:k + n]; out[: len(s)] += s; k += n
    return out


def around(render, notes, seconds, tail=5.0, pre=0.5):
    """A part that plays in a circle: render(notes, seconds) hears everything half a second later, then the overhang goes home."""
    y = render([{**e, "t": e["t"] + pre} for e in notes], seconds + tail + pre)
    return np.roll(wrap(y, int(round(seconds * SR))), -int(round(pre * SR)))


def take(name, fn):
    """Keeps finished recordings in $DK_TAKES (when set), so that mixing does not play everything again.
    Names given on the command line as +name are recorded afresh."""
    box = os.environ.get("DK_TAKES")
    path = box and os.path.join(box, name + ".npy")
    if path and os.path.exists(path) and "+" + name.split("-")[-1] not in sys.argv and "+all" not in sys.argv:
        return np.load(path).astype(float)
    x = fn()
    if path:
        os.makedirs(box, exist_ok=True); np.save(path, x.astype(np.float32))
    return x


def over(x, fn, k=4):
    """Runs a nonlinearity at k times the sample rate so that its overtones do not fold back."""
    y = signal.resample_poly(x, k, 1, axis=0)
    return signal.resample_poly(fn(y), 1, k, axis=0)[: len(x)]


def tube(x, drive=1.0, bias=0.12):
    """Soft, slightly lopsided saturation of a triode stage, unity gain for small signals."""
    t = np.tanh(bias)
    return over(x * drive, lambda v: (np.tanh(v + bias) - t) / (1 - t * t)) / drive


@njit(cache=True, fastmath=True)
def _one(x, a_up, a_dn, y0):
    y = np.empty_like(x); s = y0
    for i in range(len(x)):
        s += (x[i] - s) * (a_up if x[i] > s else a_dn); y[i] = s
    return y


def follow(x, up=0.005, down=0.1):
    """Envelope follower on |x| (stereo is linked)."""
    m = np.abs(x) if x.ndim == 1 else np.abs(x).max(1)
    return _one(m, 1 - np.exp(-1 / (up * SR)), 1 - np.exp(-1 / (down * SR)), 0.0)


def squash(x, thresh=-18, ratio=3, up=0.01, down=0.12, knee=6, makeup=0.0, loop=False):
    """Compressor.  With loop=True the end of the piece leads into its beginning."""
    pre = min(SR, len(x)) if loop else 0
    y = np.concatenate([x[-pre:], x]) if pre else x
    e = 20 * np.log10(follow(y, up, down) + 1e-9) - thresh
    over_ = np.where(e < -knee / 2, 0, np.where(e > knee / 2, e, (e + knee / 2) ** 2 / (2 * knee)))
    g = db(-over_ * (1 - 1 / ratio) + makeup)
    y = y * (g if y.ndim == 1 else g[:, None])
    return y[pre:]


@njit(cache=True)
def _limit(p, look, rel):
    n = len(p); g = np.ones(n); cur = 1.0
    need = np.ones(n)
    for i in range(n):
        need[i] = p[i]
    # hold the smallest gain over the look-ahead window
    for i in range(n - 2, -1, -1):
        r = need[i + 1] + (1 - need[i + 1]) / look
        if r < need[i]:
            need[i] = r
    for i in range(n):
        cur = min(need[i], cur + (1 - cur) * rel); g[i] = cur
    return g


def limit(x, ceiling=-1.5, release=0.1, loop=False):
    """Look-ahead peak limiter that also catches peaks between samples."""
    pre = min(SR, len(x)) if loop else 0
    y = np.concatenate([x[-pre:], x, x[:4800]]) if pre else x
    u = np.abs(signal.resample_poly(y, 4, 1, axis=0))
    u = (u if u.ndim == 1 else u.max(1))[: len(y) * 4].reshape(-1, 4).max(1)
    g = _limit(np.minimum(1.0, db(ceiling) / np.maximum(u, 1e-9)), 240.0, 1 - np.exp(-1 / (release * SR)))
    y = y * (g if y.ndim == 1 else g[:, None])
    return y[pre: pre + len(x)]


def tape(x, drive=1.0, loop=False):
    """Bus glue: gentle symmetric saturation, softer above 14 kHz and a small head bump."""
    y = over(x * drive, lambda v: np.tanh(v * 0.9) / 0.9, 2) / drive
    return eq(y, ("pk", 75, 0.8, 0.8), ("hs", 13000, 0.6, -2.0))


# ---------------------------------------------------------------- space
def pan(x, p):
    """Equal power, p = -1 left .. 1 right.  p may be an array over time."""
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.0


def width(x, w):
    m, s = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    return np.stack([m + s * w, m - s * w], 1)


def room(t60=0.45, bright=5000, pre=0.004, early=1.0, late=1.0, size=(6.2, 4.9, 2.9), src=(2.2, 1.6, 1.0), mic=(3.6, 3.3, 1.5), seed="room", gap=0.35):
    """Stereo impulse response of a small wooden room: image sources up to third order, then a dense tail that dulls as it decays."""
    r = rng(seed)
    n = int((t60 * 1.25 + 0.05) * SR)
    out = np.zeros((n, 2))
    L = np.array(size)
    for ch, dx in enumerate((-gap / 2, gap / 2)):
        m = np.array(mic) + [dx, 0, 0]
        for i in range(-2, 3):
            for j in range(-2, 3):
                for k in range(-2, 3):
                    order = abs(i) + abs(j) + abs(k)
                    if order == 0 or order > 3:
                        continue
                    img = np.array([(s + 2 * (q // 2) * l) if q % 2 == 0 else (2 * ((q + 1) // 2) * l - s) for q, s, l in zip((i, j, k), src, L)])
                    d = np.linalg.norm(img - m)
                    d0 = np.linalg.norm(np.array(src) - m)
                    t = (d - d0) / 343 * SR + pre * SR * 0.25
                    if 0 <= t < n - 2:
                        a = 0.72 ** order * d0 / d * r.uniform(0.7, 1.1) * (-1 if r.random() < 0.3 else 1)
                        q = int(t); f = t - q
                        out[q, ch] += a * (1 - f); out[q + 1, ch] += a * f
    out = eq(out, ("lp", bright * 1.6, 0.6)) * early
    t = np.arange(n) / SR
    noise = r.normal(0, 1, (n, 2))
    tail = np.zeros((n, 2))
    for lo, hi, k in ((60, 300, 1.15), (300, 1200, 1.0), (1200, 4000, 0.8), (4000, 12000, 0.5)):
        tail += eq(noise, ("hp", lo), ("lp", hi)) * np.exp(-6.91 * t / (t60 * k))[:, None] * (1 if lo < 4000 else (bright / 12000))
    onset = np.clip((t - pre) / 0.012, 0, 1)[:, None]
    tail *= onset / np.sqrt((tail ** 2).sum() / 2 + 1e-9)
    return out * 0.5 + tail * late * 0.75


def plate(t60=1.6, bright=6500, pre=0.012, seed="plate"):
    """Dense, bright, slightly dispersive: the studio plate."""
    r = rng(seed); n = int((t60 * 1.1 + pre) * SR); t = np.arange(n) / SR
    x = r.normal(0, 1, (n, 2)); y = np.zeros((n, 2))
    for lo, hi, k in ((90, 250, .9), (250, 900, 1.05), (900, 2800, 1.0), (2800, 6000, .75), (6000, 14000, .45)):
        y += eq(x, ("hp", lo), ("lp", hi)) * np.exp(-6.91 * t / (t60 * k))[:, None]
    y = eq(y, ("hs", bright, 0.7, -6), ("hp", 140))
    y *= (1 - np.exp(-t / 0.004))[:, None]
    y = np.concatenate([np.zeros((int(pre * SR), 2)), y])[:n]
    return y / np.sqrt((y ** 2).sum() / 2)


def spring(springs=((0.0372, 4350, 1.0), (0.0431, 3980, 0.9), (0.0526, 4120, 0.7)), t60=2.4, seed="tank", seconds=3.4):
    """Impulse response of a spring tank.  Waves in a coil travel slower the nearer they come to its cut-off frequency, so every
    echo is a rising chirp and each one is more smeared than the last: that is the drip of surf guitar."""
    n = next_fast_len(int(seconds * 1.5 * SR), real=True)
    f = np.arange(n // 2 + 1) * SR / n
    H = np.zeros(len(f), complex)
    r = rng(seed)
    knots = np.linspace(0, 6000, 90)
    for T, fc, amp in springs:
        u = np.minimum(f / fc, 0.985)
        theta = TAU * T * fc * np.arcsin(u)                         # round trip phase: group delay T / sqrt(1 - (f / fc)^2)
        loss = 10 ** (-3 * T / (t60 * (1 - 0.45 * u ** 2)))
        edge = 1 / (1 + (f / (fc * 0.93)) ** 28) * (f / (f + 90)) ** 2
        rough = np.zeros(len(f))
        for k in range(70):
            rough = rough + np.interp(f, knots, r.normal(0, 0.16, len(knots)))      # small irregularities add up with every pass
            H += amp * edge * (-loss) ** k * np.exp(-1j * ((k + 0.5) * theta + rough))
    h = irfft(H, n)[: int(seconds * SR)]
    h[-4800:] *= np.linspace(1, 0, 4800)
    return h / np.sqrt((h ** 2).sum())


# ---------------------------------------------------------------- measuring and mixing
def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


def level(x, target):
    """Scales to a loudness in LUFS (gated, so rests do not count)."""
    from look import lufs
    return x * db(target - lufs(x, SR))


def put(bus, x, at, gain=1.0):
    """Adds a sound to a bus at a time in seconds (parts before zero are cut)."""
    i = int(round(at * SR)); j = 0
    if i < 0:
        j, i = -i, 0
    n = min(len(x) - j, len(bus) - i)
    if n > 0:
        bus[i:i + n] += (x[j:j + n] if x.ndim == bus.ndim else x[j:j + n, None]) * gain


def fade(x, a=0.002, b=0.01):
    x = x.copy(); i, j = int(a * SR), int(b * SR)
    s = (slice(None),) + (None,) * (x.ndim - 1)
    if i: x[:i] *= (np.sin(np.linspace(0, np.pi / 2, i)) ** 2)[s]
    if j: x[-j:] *= (np.cos(np.linspace(0, np.pi / 2, j)) ** 2)[s]
    return x


# ---------------------------------------------------------------- people
class Feel:
    """Timing and touch of one player: a slow drift against the grid, a small jitter per note, a habit of leaning early or late."""

    def __init__(self, name, drift=0.006, jitter=0.003, lean=0.0, touch=0.07):
        self.r = rng("feel", name); self.jitter, self.lean, self.touch = jitter, lean, touch
        n = 400
        w = self.r.normal(0, 1, n); y = np.zeros(n)
        for i in range(1, n):
            y[i] = y[i - 1] * 0.9 + w[i]
        self.drift = y / (y.std() + 1e-9) * drift

    def time(self, t):
        i = t / 0.6
        return t + np.interp(i % 398, np.arange(400), self.drift) + self.r.normal(0, self.jitter) + self.lean

    def vel(self, v):
        return float(np.clip(v * (1 + self.r.normal(0, self.touch)), 0.03, 1.3))
