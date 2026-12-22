"""Drums and percussion from modes and noise.  Every hit is computed afresh, so no two are the same."""
from __future__ import annotations
import functools
import numpy as np
from numba import njit
from studio import SR, TAU, rng, db, eq, conv, room, pan, tube, fade, follow, squash, wrap


@njit(cache=True, fastmath=True)
def _bank(f, a, t60, ph, n, rise):
    """Sum of damped partials (constant pitch)."""
    out = np.zeros(n)
    for k in range(len(f)):
        r = np.exp(-6.9078 / (t60[k] * SR)); w = TAU * f[k] / SR
        c = r * np.cos(w); s = r * np.sin(w)
        x = a[k] * np.sin(ph[k]); y = a[k] * np.cos(ph[k])
        up = 1.0 if rise[k] <= 0 else 0.0
        du = 0.0 if rise[k] <= 0 else 1 - np.exp(-1 / (rise[k] * SR))
        m = min(n, int(t60[k] * SR * 1.2) + 1)
        for i in range(m):
            up += (1 - up) * du
            out[i] += x * up
            x, y = x * c + y * s, y * c - x * s
    return out


def drumhead(f, a, t60, n, glide=0.08, tau=0.02, seed=()):
    """Partials of a skin whose tension, and so its pitch, is highest right after the blow."""
    r = rng("head", *seed); t = np.arange(n) / SR
    ph = TAU * np.cumsum(1 + glide * np.exp(-t / tau)) / SR
    out = np.zeros(n)
    for fk, ak, tk in zip(f, a, t60):
        fk = fk * (1 + r.normal(0, 0.004)); ak = ak * r.uniform(0.82, 1.18)
        out += ak * np.sin(ph * fk + r.uniform(-0.25, 0.25)) * np.exp(-6.91 * t / (tk * r.uniform(0.9, 1.1)))
    return out * np.minimum(1, t / 0.0007)


def burst(n, tau, seed=(), rise=0.0004):
    t = np.arange(n) / SR
    return rng("burst", *seed).normal(0, 1, n) * np.exp(-t / tau) * np.minimum(1, t / rise)


# ---------------------------------------------------------------- skins
def kick(v, i=0, boom=1.0, felt=0.6):
    n = int(0.55 * SR); s = ("kick", i); t = np.arange(n) / SR; r = rng(*s)
    x = drumhead([53.5, 88, 131, 176, 233], [0.95 * boom, .66, .42, .26, .18], [.38 * boom, .17, .11, .075, .055], n, 0.85 * (0.6 + 0.5 * v), 0.017, s)
    slap = eq(burst(n, 0.0028, s), ("bp", 2300 * r.uniform(.92, 1.08), 0.7), ("lp", 5200)) * (0.9 + 1.2 * (1 - felt)) * v
    knock = eq(burst(n, 0.009, s + (1,)), ("bp", 430, 0.8)) * 0.95
    puff = eq(burst(n, 0.03, s + (2,), 0.004), ("lp", 150)) * 0.8
    return fade(np.tanh((x + slap + knock + puff) * 1.25 * v) * 0.9, 0, 0.03)


SNARE = [184, 322, 411, 505, 571, 698, 842, 1010]


def snare(v, i=0, tune=1.0, wires=1.0, rim=0.0, ring=1.0):
    n = int(0.42 * SR); s = ("snare", i); r = rng(*s)
    off = r.uniform(0, 1)                                                        # where the stick lands
    a = np.array([1, .42 + .35 * off, .3 + .3 * off, .26, .2 + .1 * off, .16, .11, .07]) * (0.55 + 0.45 * v)
    body = drumhead([f * tune for f in SNARE], a, np.array([.20, .145, .115, .10, .085, .07, .055, .045]) * ring, n, 0.055 * v, 0.014, s)
    crack = eq(burst(n, 0.0016, s), ("hp", 700), ("pk", 2700, .8, 5), ("lp", 9000)) * 1.0 * v ** 1.3
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.0022) * (0.78 * np.exp(-t / (0.036 + 0.014 * v)) + 0.22 * np.exp(-t / 0.115))
    env *= 1 + 0.35 * np.sin(TAU * SNARE[0] * tune * t + 1.0) * np.exp(-t / 0.05)       # the wires rattle with the lower skin
    nz = r.normal(0, 1, n)
    buzz = (eq(nz, ("bp", 2000, .55)) * 0.74 + eq(nz, ("bp", 5000, .5), ("lp", 9500, .6)) * 0.52 * (0.6 + 0.5 * v)) * env * wires
    x = body * 0.74 + crack + buzz * 0.9 * v ** 0.85
    if rim:
        x += rim * drumhead([762, 1180, 1735, 2410], [1, .7, .5, .3], [.055, .04, .03, .02], n, 0, 0.01, s) * 0.7
    return fade(np.tanh(x * v * 1.05), 0, 0.02)


def tom(v, i=0, f=110.0, long=1.0):
    n = int(0.9 * SR); s = ("tom", f, i)
    x = drumhead([f, f * 1.59, f * 2.14, f * 2.30, f * 2.65, f * 3.6], [1, .42, .24, .16, .13, .07], np.array([.62, .30, .20, .17, .13, .08]) * long, n, 0.16 * v, 0.045, s)
    x += eq(burst(n, 0.0024, s), ("bp", 2100, .7)) * 0.7 * v + eq(burst(n, 0.012, s + (1,)), ("bp", f * 4.2, .8)) * 0.35
    return fade(np.tanh(x * v * 1.1), 0, 0.05)


# ---------------------------------------------------------------- metal
@functools.lru_cache(None)
def _plate(name, count, lo, hi):
    r = rng("plate", name)
    f = np.sort(lo + (hi - lo) * r.random(count) ** 1.12)
    return f, r.normal(0, 1, count)


def _metal(name, count, lo, hi, prof, ring, n, v, seed, rise=0.0, spread=0.38, tilt=0.0):
    """prof, ring = drawn curves over frequency: level in dB and ring time in s."""
    r = rng(name, *seed)
    f, own = _plate(name, count, lo, hi)
    lf = np.log2(f)
    a = db(np.interp(lf, np.log2([p[0] for p in prof]), [p[1] for p in prof]) + own * 3.5 + r.normal(0, spread * 8.7, count) + tilt * (lf - 12) * (v - 0.7) * 6)
    t = np.exp(np.interp(lf, np.log2([p[0] for p in ring]), np.log([p[1] for p in ring])) + own * 0.12)
    up = np.zeros(count) if not rise else rise * (f / 3000) ** 0.5
    return _bank(f, a, t, r.uniform(0, TAU, count), n, up)


def hat(v, i=0, open_=0.0):
    """14 inch hi-hat, 0 = shut tight .. 1 = loose and washing."""
    long = 0.045 + 0.05 * v + open_ ** 1.4 * 0.75
    n = int(min(1.4, long * 1.6 + 0.06) * SR); s = ("hat", i, round(open_, 2))
    x = _metal("hat", 620, 330, 17500, [(300, -26), (800, -20), (2200, -13), (4500, -5), (7500, 0), (11000, -2), (15000, -9), (18000, -18)],
               [(300, long * .6), (1500, long * .8), (6000, long), (17500, long * .6)], n, v, s, tilt=1.0) * 0.030
    chick = eq(burst(n, 0.0035 + 0.012 * open_, s), ("hp", 2600), ("pk", 5200, .7, 4)) * 0.16
    x = x + chick
    if open_ > 0.15:                                                             # the two plates chatter against each other
        t = np.arange(n) / SR
        x += eq(rng(*s).normal(0, 1, n), ("bp", 7800, .6)) * 0.10 * np.exp(-t / (long * 0.33)) * np.minimum(1, t / 0.006)
    return fade(x * v ** 1.25, 0, 0.01)


def hat_foot(v, i=0):
    n = int(0.12 * SR); s = ("foot", i)
    return fade(eq(burst(n, 0.016, s, 0.004), ("bp", 4300, .7), ("hp", 1500)) * 0.42 * v + hat(0.45 * v, 1000 + i)[:n] * 0.6, 0, 0.02)


def ride(v, i=0, bell=0.0, brush=0.0):
    n = int(2.6 * SR); s = ("ride", i)
    x = _metal("ride", 980, 240, 16500, [(240, -10), (450, -4), (900, -9), (2300, -7), (3600, 0), (5200, -2), (8000, -7), (12000, -14), (16500, -24)],
               [(240, 3.2), (900, 2.6), (3000, 1.7), (7000, 1.0), (16500, .4)], n, v, s, rise=0.012 * (1 - brush), spread=0.45, tilt=0.8) * 0.0095
    stick = eq(burst(n, 0.0045 if not brush else 0.014, s), ("bp", 4600 if not brush else 6200, .8)) * (0.20 if not brush else 0.10)
    if bell:
        x += bell * _bank(np.array([712., 1106, 1630, 2355, 3190, 4420]), np.array([.05, .06, .05, .04, .03, .02]), np.array([2.2, 1.9, 1.5, 1.1, .8, .5]), rng(*s).uniform(0, TAU, 6), n, np.zeros(6))
    return fade((x * (1 - 0.45 * brush) + stick) * v ** 1.15, 0, 0.4)


def crash(v, i=0, long=1.0, soft=0.0):
    n = int(3.4 * long * SR); s = ("crash", i); t = np.arange(n) / SR
    x = _metal("crash", 1150, 260, 17500, [(260, -14), (500, -8), (1200, -5), (3000, -1), (6000, 0), (10000, -5), (17500, -16)],
               [(260, 2.8 * long), (1200, 2.4 * long), (5000, 1.6 * long), (17500, .6 * long)], n, v, s, rise=0.016 + 0.35 * soft, spread=0.4, tilt=1.0) * 0.0125
    nz = eq(rng(*s).normal(0, 1, n), ("bp", 5200, .5)) * 0.085 * np.exp(-t / (0.32 * long)) * (1 - np.exp(-t / (0.01 + 0.3 * soft)))
    return fade((x + nz) * v ** 1.1, 0, 0.6)


def tambourine(v, i=0, shake=False):
    n = int(0.28 * SR); s = ("tamb", i, shake); r = rng(*s)
    x = np.zeros(n)
    for _ in range(int(16 + 14 * v)):                                            # single jingles meeting
        at = r.exponential(0.020 if not shake else 0.035) + (0 if not shake else r.uniform(0, 0.02))
        k = int(at * SR)
        if k > n - 400: continue
        f = r.choice([5350, 6120, 6900, 7730, 8650, 9900, 11200], 3) * r.uniform(0.985, 1.015, 3)
        m = min(n - k, int(0.12 * SR))
        x[k:k + m] += _bank(f, r.uniform(0.3, 1, 3) * np.exp(-at / 0.05), r.uniform(.05, .13, 3), r.uniform(0, TAU, 3), m, np.zeros(3))
    if not shake:
        x += drumhead([310, 560], [1.2, .5], [.05, .03], n, 0, 0.01, s) * v
    return fade(x * 0.10 * v, 0, 0.02)


def shaker(v, i=0, back=False):
    n = int(0.13 * SR); s = ("shaker", i); t = np.arange(n) / SR; r = rng(*s)
    c = 0.034 if not back else 0.024
    env = np.exp(-0.5 * ((t - c) / (0.013 if not back else 0.009)) ** 2) + 0.7 * np.exp(-0.5 * ((t - c - 0.018) / 0.006) ** 2)
    g = r.normal(0, 1, n) * (0.4 + 1.2 * (r.random(n) < 0.12))
    return eq(g * env, ("bp", 6100 if not back else 5300, .9), ("hp", 2500)) * 0.42 * v


# ---------------------------------------------------------------- brushes
def brush_tap(v, i=0, deep=1.0):
    """A fan of wires landing on a coated snare: many small contacts over a few milliseconds."""
    n = int(0.36 * SR); s = ("btap", i); r = rng(*s); t = np.arange(n) / SR
    hits = np.zeros(n)
    k = (np.clip(r.normal(0.0045, 0.0022, 48), 0, 0.02) * SR).astype(int)
    np.add.at(hits, k, r.normal(0, 1, 48))
    wires = eq(conv(hits, r.normal(0, 1, 90) * np.exp(-np.arange(90) / 22)), ("bp", 3000, .5), ("lp", 8500))
    body = drumhead([176, 306, 392, 480], [1, .5, .34, .2], [.17, .11, .08, .06], n, 0.03, 0.02, s) * 0.20 * deep
    buzz = eq(r.normal(0, 1, n), ("bp", 2500, .5), ("hs", 7000, .7, -5)) * np.minimum(1, t / 0.004) * (0.8 * np.exp(-t / 0.032) + 0.2 * np.exp(-t / 0.11)) * 0.42
    return fade((wires * 0.13 + body + buzz) * v ** 1.1, 0, 0.03)


def brush_swirl(n, pulses, seed="swirl"):
    """One hand stirring all the time.  pulses = [(time, strength, length)] where the stroke presses in."""
    r = rng(seed); t = np.arange(n) / SR
    env = np.full(n, 0.26)
    for at, v, d in pulses:
        a, b = int((at - d * 0.62) * SR), int((at + d * 0.55) * SR)
        k = np.arange(a, b); u = (k / SR - at) / d
        w = np.where(u < 0, np.cos(np.clip(u / 0.62, -1, 0) * np.pi / 2) ** 2, np.exp(-u / 0.16)) * v
        ok = k < 2 * n
        np.add.at(env, k[ok] % n, w[ok])
    env *= 1 + 0.10 * np.interp(t, np.linspace(0, t[-1], int(t[-1] * 14) + 2), r.normal(0, 1, int(t[-1] * 14) + 2))
    x = r.normal(0, 1, n) * (0.55 + 0.9 * (r.random(n) < 0.08))                   # wires hop over the coating
    dark, light = eq(x, ("bp", 1700, .55), ("lp", 5200)), eq(x, ("bp", 4100, .6), ("lp", 9500))
    e = np.clip(env, 0, 1.4)
    return (dark * 0.5 + light * (0.25 + 0.6 * e)) * e * 0.30


# ---------------------------------------------------------------- the kit in its room
SPOTS = {"kick": (0.0, .10), "snare": (-0.08, .20), "hat": (-0.42, .14), "ride": (0.45, .17), "crash": (-0.35, .24), "crash2": (0.5, .24),
         "tom1": (-0.22, .28), "tom2": (0.12, .28), "floor": (0.42, .28), "tamb": (0.30, .20), "shaker": (-0.55, .12), "brush": (0.04, .16)}


class Kit:
    """Collects hits per drum on a loop of n samples, then mixes them with their place in the room."""

    def __init__(self, n, t60=0.42, bright=5200, seed="kit"):
        self.n, self.tracks, self.count = n, {}, 0
        self.t60, self.bright, self.seed = t60, bright, seed

    def hit(self, name, t, x, gain=1.0):
        bus = self.tracks.setdefault(name, np.zeros(self.n + SR * 5))
        i = int(round(t * SR))
        if i < 0:
            i += self.n
        m = min(len(x), len(bus) - i)
        if m > 0:
            bus[i:i + m] += x[:m] * gain

    def tone(self, name, *bands):
        self.tracks[name] = eq(self.tracks[name], *bands)

    def mix(self, levels=None, wet=1.0):
        levels = levels or {}
        dry, send = np.zeros((self.n, 2)), {}
        out = np.zeros((self.n, 2))
        for name, x in self.tracks.items():
            p, w = SPOTS[name]; x = wrap(x, self.n) * db(levels.get(name, 0.0))
            dry += pan(x, p)
            k = round(p * 2) / 2                                                 # drums standing together share reflections
            send[k] = send.get(k, 0) + x * w
        for k, x in send.items():
            h = room(self.t60, self.bright, src=(3.1 + 1.6 * k, 1.5, 0.8), mic=(3.1, 3.4, 1.6), seed=(self.seed, k), gap=0.5)
            y = conv(x, h, True); out += wrap(y, self.n) * wet
        return dry + out
