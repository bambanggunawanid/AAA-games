"""One-shot sounds.  Each is built from what makes the noise: struck wood and steel, rubbed cloth, moved air, throats."""
from __future__ import annotations
import sys
import numpy as np
from numba import njit
from studio import *
from kit import _bank, _metal


# ---------------------------------------------------------------- tools
def strike(f, a, t60, touch=0.4, seed=(), spread=0.012, n=None):
    """A solid body hit once.  touch = contact time in ms, short is hard and bright."""
    r = rng("strike", *seed); f = np.array(f, float); m = len(f); t60 = np.array(t60, float)
    n = n or int((t60.max() * 1.15 + 0.01) * SR)
    x = _bank(f * (1 + r.normal(0, spread, m)), np.array(a, float) * r.uniform(.8, 1.2, m), t60 * r.uniform(.85, 1.15, m), r.uniform(0, .15, m), n, np.zeros(m))
    k = max(3, int(touch / 1000 * SR)); h = np.sin(np.linspace(0, np.pi, k + 2)[1:-1])
    return conv(x, h / h.sum(), True)[:n]


def puff(n, up, down, seed=(), power=1.0):
    """Noise that swells for `up` and dies with `down` seconds."""
    t = np.arange(n) / SR
    return rng("puff", *seed).normal(0, 1, n) * np.clip(t / up, 0, 1) ** power * np.where(t < up, 1, np.exp(-(t - up) / down))


@njit(cache=True, fastmath=True)
def _svf(x, g, k):
    low = band = 0.0; bp = np.empty(len(x))
    for i in range(len(x)):
        a = 1 / (1 + g[i] * (g[i] + k[i])); v = x[i] - low
        b = a * (band + g[i] * v); l = low + g[i] * b
        band = 2 * b - band; low = 2 * l - low; bp[i] = b * k[i]
    return bp


def sweep(x, f, q=1.2):
    """Band-pass whose centre moves: f = array of Hz."""
    return _svf(x, np.tan(np.pi * np.clip(f, 20, SR * .45) / SR), np.full(len(x), 1 / q))


def curve(n, *points):
    """Smooth line through (second, value)."""
    t = np.arange(n) / SR; x, y = zip(*points)
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(x, y, extrapolate=False)(np.clip(t, x[0], x[-1]))


def grit(n, rate, low, high, seed=(), sharp=2.0):
    """Single grains: `rate` per second (number or array), each a tiny resonance somewhere between low and high Hz."""
    r = rng("grit", *seed); out = np.zeros(n + 2000); p = np.broadcast_to(rate, n) / SR
    for i in np.flatnonzero(r.random(n) < p):
        f = low * (high / low) ** r.random(); m = int(min(1900, 3 * SR / f + 60)); t = np.arange(m) / SR
        out[i:i + m] += np.sin(TAU * f * t) * np.exp(-t * f * .9) * abs(r.normal()) ** sharp
    return out[:n]


def air(x, seconds, amount, seed=(), low=500, high=3500):
    """Echoes from leaves, rock and road around an open place."""
    n = int(seconds * SR); h = grit(n, 260, low, high, ("air",) + tuple(seed), 1) * np.exp(-6.9 * np.arange(n) / n)
    y = conv(x, h / np.sqrt(np.sum(h ** 2)), True)
    out = np.zeros(max(len(x), min(len(y), len(x) + n // 2))); out[:len(x)] = x; out += y[:len(out)] * amount
    return out


def mix(seconds, *layers):
    """mix(1.2, (at, sound, gain), ...)"""
    out = np.zeros(int(seconds * SR))
    for at, x, g in layers: put(out, x, at, g)
    return out


# ---------------------------------------------------------------- the board
DECK = ([112, 171, 238, 322, 418, 560, 760, 1080, 1520, 2150], [1, .9, .8, .75, .7, .5, .42, .3, .2, .13], [.17, .15, .13, .11, .095, .075, .06, .045, .035, .025])
TRUCK = ([1340, 2110, 3190, 4430, 5900, 7600], [.8, 1, .8, .6, .4, .25], [.075, .06, .05, .04, .03, .02])


def clack(v, i, touch=0.7, metal=0.35, low=1.0):
    """One truck landing: wheels, axle, deck."""
    s = ("clack", i); r = rng(*s); n = int(.26 * SR)
    x = strike(DECK[0], np.array(DECK[1]) * np.linspace(low, 1, 10), DECK[2], touch, s, n=n) * .55
    x += eq(puff(n, .0015, .016, s), ("lp", 210)) * 1.3 * low + eq(puff(n, .0006, .0045, s + (1,)), ("bp", 1150, .7)) * .55       # tyre-like slap of the urethane
    for j in range(3):
        put(x, strike(*TRUCK, .12, s + (j,), .02), (0, .009, .022)[j] * r.uniform(.8, 1.2), metal * (.5, .28, .16)[j])
    return x * v


def bump(i):
    r = rng("bump", i); gap = r.uniform(.050, .066)
    return mix(.6, (.004, clack(1.0, (i, 0), .8, .34, 1.4), 1), (.004 + gap, clack(.82, (i, 1), .8, .4, 1.3), 1))


def crack(i):
    r = rng("crack", i); gap = r.uniform(.034, .044)
    return mix(.4, (.003, clack(.62, (i, 5), .35, .22, .55), 1), (.003 + gap, clack(.5, (i, 6), .35, .22, .55), 1))


def rail(i):
    """A corrugated steel beam on posts: bends slowly, rings long, its bolts chatter; a shoulder rubs along it."""
    n = int(1.5 * SR); r = rng("rail", i)
    f = np.sort(66 * (1 + np.arange(70)) ** 1.02 * r.uniform(.9, 1.1, 70)); a = r.uniform(.3, 1, 70) / (1 + (f / 900) ** 1.3); t60 = .85 * (220 / f) ** .42
    x = strike(f, a, t60, 1.6, ("rail", i), 0, n) * .34
    x += eq(puff(n, .003, .035, ("rail", i)), ("lp", 160)) * 2.2                      # the body against it
    rub = eq(puff(n, .05, .16, ("rub", i)), ("bp", 900, .4)) * (1 + .7 * eq(rng("rr", i).normal(0, 1, n), ("lp", 60)) * 12)
    x += rub * .16 + conv(rub, strike(f[8:40], a[8:40], t60[8:40], .3, ("rail", i), 0, int(.6 * SR))) * .012
    t = .05
    for j in range(12):
        put(x, strike([2350, 3420, 4870, 6900], [1, .8, .6, .4], [.05, .04, .03, .02], .1, ("bolt", i, j), .06), t, .22 * .82 ** j * r.uniform(.5, 1.2)); t += r.uniform(.016, .06)
    return x


def crash(i):
    """The board shoots away, the body lands, cloth and pads slide until they stop, the board clatters to rest."""
    T = 2.6; n = int(T * SR); r = rng("crash", i)
    x = mix(T, (.004, clack(1.1, (i, 20), .5, .6), 1))
    for at, v in ((.075, 1.0), (.20 + .05 * r.random(), .62), (.40 + .08 * r.random(), .42), (.72 + .1 * r.random(), .2)):   # hip, shoulder, arm
        m = int(.2 * SR); s = ("body", i, at)
        th = eq(puff(m, .006, .034, s), ("lp", 130), ("lp", 240)) * 3.4 + eq(puff(m, .003, .018, s + (1,)), ("bp", 620, .5)) * .8
        put(x, th, at, v)
    v = curve(n, (0, 0), (.07, 0), (.11, 1), (.35, .85), (.8, .45), (1.25, .12), (1.45, 0), (T, 0))                          # speed of the slide
    nz = r.normal(0, 1, n); wob = 1 + .5 * np.interp(np.arange(n) / SR, np.linspace(0, T, 46), r.normal(0, 1, 46))
    cloth = sweep(nz, 500 + 1500 * v, .5) * .55 + sweep(r.normal(0, 1, n), 1500 + 2900 * v, .7) * .22
    x += cloth * v ** 1.4 * np.clip(wob, .2, 2) * .42 + grit(n, 900 * v ** 1.2, 900, 5200, ("skin", i)) * v * .10
    t, h = .17, 1.0
    for j in range(11):                                                                # bouncing board: every hop is shorter
        kind = r.random()
        put(x, clack(1, (i, 30 + j), .35 + .5 * r.random(), .3 + .6 * kind, .5 + .6 * r.random()), t, .62 * h * r.uniform(.6, 1.1)); t += .30 * h ** .9 * r.uniform(.6, 1.15) + .02; h *= .80
    whirr = sweep(r.normal(0, 1, n), 2400 + 0 * v, 3) * curve(n, (0, 0), (.3, 0), (.5, 1), (1.6, .35), (T, 0)) * .022 * (1 + .6 * np.sin(TAU * np.cumsum(curve(n, (0, 34), (T, 14))) / SR))
    x += whirr
    for j in range(16): put(x, strike([2600, 4100], [1, .6], [.012, .008], .06, ("peb", i, j), .2), .5 + 1.4 * r.random() ** 1.3, .07 * r.random())
    return x


def push(i):
    """Sole on asphalt: heel comes down, the foot pulls back, grains roll under the rubber."""
    n = int(.42 * SR); r = rng("push", i); s = ("push", i); a = .02 + .01 * r.random(); L = r.uniform(.15, .20)
    v = curve(n, (0, 0), (a, .25), (a + .05, 1), (a + L * .7, .8), (a + L, 0), (.42, 0))
    x = sweep(r.normal(0, 1, n), 700 + 1500 * v, .55) * v ** 1.3 * .55 + grit(n, 1500 * v, 1200, 6500, s) * v * .20
    x += eq(puff(n, .006, .022, s), ("lp", 190)) * 1.3 + eq(puff(n, .001, .006, s + (1,)), ("bp", 900, .8)) * .25
    return x


def glove(i):
    """The puck on the palm meets the road: hard plastic, then a first scrape."""
    n = int(.34 * SR); r = rng("glove", i); s = ("glove", i)
    x = mix(.34, (.003, strike([880, 1710, 2960, 4400, 6100], [1, .8, .6, .4, .2], [.022, .018, .014, .010, .008], .22, s, .05), .8), (.031, strike([940, 1820, 3100], [1, .8, .5], [.018, .014, .01], .22, s + (1,), .05), .4))
    v = curve(n, (0, 0), (.012, 0), (.05, 1), (.16, .6), (.34, 0))
    x += (sweep(r.normal(0, 1, n), 1500 + 900 * v, .8) * .30 + grit(n, 2600 * v, 1500, 7000, s) * .16) * v
    return x + eq(puff(n, .003, .02, s), ("lp", 200)) * .5


# ---------------------------------------------------------------- air
def whip(i, f0=420, top=2100, up=.085, down=.13, low=1.0):
    """Something big goes by close to the ear."""
    n = int(.62 * SR); r = rng("whip", i); u = up * r.uniform(.9, 1.1)
    e = curve(n, (0, 0), (.03, .03), (.05 + u, 1), (.05 + u + down * .5, .42), (.05 + u + down * 1.6, .07), (.62, 0)); f = f0 + (top - f0) * e ** .7
    x = sweep(r.normal(0, 1, n), f, 1.1) * e + sweep(r.normal(0, 1, n), f * 2.6, .9) * e ** 1.7 * .33
    t = np.arange(n) / SR - (.05 + u)
    return x * .9 + low * -t / .016 * np.exp(-.5 * (t / .016) ** 2) * .55 + eq(r.normal(0, 1, n), ("lp", 210)) * e * low * 1.1


def thump(i):
    """Pressure wave of a car: push, pull, then the gust behind it."""
    n = int(1.0 * SR); r = rng("thump", i); t = np.arange(n) / SR; c = .11; w = .030
    x = -(t - c) / w * np.exp(-.5 * ((t - c) / w) ** 2) * 1.25
    e = curve(n, (0, 0), (.06, .05), (.12, 1), (.26, .55), (.5, .2), (1.0, 0)) * (1 + .5 * eq(r.normal(0, 1, n), ("lp", 9)) * 25).clip(.3, 1.8)
    return x + eq(r.normal(0, 1, n), ("lp", 170), ("hp", 28)) * e * 2.4 + sweep(r.normal(0, 1, n), 380 + 700 * e, .6) * e * .34


# ---------------------------------------------------------------- wood for the hands
def block(f, v=1.0, i=0, ring=1.0, touch=.28):
    """A slit wooden block: one strong tone of the hollow, two of the walls, a dry knock."""
    s = ("block", f, i); n = int(.30 * ring * SR)
    x = strike([f, f * 1.47, f * 2.09, f * 2.83, f * 4.1], [1, .55, .46, .26, .14], np.array([.075, .05, .036, .026, .016]) * ring, touch, s, .004, n)
    return (x + eq(puff(n, .0004, .0022, s), ("bp", f * 2.4, .7)) * .55 + eq(puff(n, .001, .006, s + (1,)), ("bp", f * .33, .9)) * .35) * v


def knock(f, v=1.0, i=0, touch=.9):
    """A knuckle on a thin board."""
    s = ("knock", f, i); n = int(.16 * SR)
    return (strike([f, f * 1.72, f * 2.6, f * 3.9], [1, .5, .28, .12], [.045, .030, .020, .012], touch, s, .01, n) + eq(puff(n, .0012, .006, s), ("lp", 420)) * .55 + eq(puff(n, .0005, .0016, s), ("bp", 2600, .7)) * .12) * v


def bar(m, v=1.0, i=0):
    """One rosewood bar over its tube."""
    f = float(mtof(note(m))); n = int(.9 * SR)
    return (strike([f, f * 3.93, f * 9.4], [1, .22, .07], [.55 * (440 / f) ** .5, .09, .03], .9, ("bar", m, i), .001, n) + eq(puff(n, .001, .004, ("bar", m, i)), ("bp", 900, .8)) * .22) * v


# ---------------------------------------------------------------- throats
def call(points, seconds, harm, hoarse=0.0, seed=(), jitter=.006, breath=.02, form=None):
    """A voice: pitch and strength over time.  points = [(second, Hz, level)], harm = strength of each overtone."""
    n = int(seconds * SR); r = rng("call", *seed)
    f = curve(n, *[(p[0], p[1]) for p in points]); a = np.clip(curve(n, *[(p[0], p[2]) for p in points]), 0, None)
    f = f * (1 + jitter * eq(r.normal(0, 1, n), ("lp", 35)) * 18)
    ph = TAU * np.cumsum(f) / SR; x = np.zeros(n)
    for k, h in enumerate(harm, 1):
        x += h * np.sin(k * ph + r.uniform(0, 1)) * (f * k < 17000)
    if hoarse:                                                                         # the folds flutter at half pitch and air breaks through
        x = x * (1 - hoarse * (.5 + .5 * np.sin(ph / 2 + 1.5 * eq(r.normal(0, 1, n), ("lp", 60)) * 10))) + hoarse * .8 * sweep(r.normal(0, 1, n), f * 2.4, 1.0)
    x = (x + breath * r.normal(0, 1, n)) * a
    if form: x = eq(x, *form)
    return fade(x, .004, .02)


def gull(i):
    r = rng("gull", i); T = 3.4; harm = [.45, 1, .8, .5, .34, .2, .12, .07]
    out = np.zeros(int(T * SR)); base = r.uniform(.92, 1.08)
    if i % 2 == 0: beats = [(0.02, .62, 1.0, 1.0)] + [(.80 + .335 * k + r.uniform(-.02, .02), .25, 1.0 - .035 * k, .9 - .08 * k) for k in range(5)]
    else: beats = [(0.02 + .70 * k + r.uniform(0, .08), .48 + .06 * r.random(), 1.02 - .04 * k, 1 - .2 * k) for k in range(3)]
    for j, (at, d, p, v) in enumerate(beats):
        p *= base
        pts = [(0, 760 * p, 0), (d * .12, 1010 * p, .7), (d * .32, 1290 * p, 1), (d * .6, 1120 * p, .85), (d * .85, 900 * p, .5), (d, 780 * p, 0)]
        put(out, call(pts, d, harm, .42, ("gull", i, j), .010, .03, [("pk", 2700, .9, 6), ("hp", 700)]), at, v)
    return air(eq(out, ("lp", 7000), ("hp", 500)), .5, .14, ("cliff", i), 700, 4000)


def dove(i):
    """Mourning dove far off in the oaks."""
    out = np.zeros(int(4.2 * SR)); h = [1, .10, .05, .015]
    put(out, call([(0, 430, 0), (.10, 455, .45), (.34, 470, .55), (.46, 640, 1), (.60, 590, .8), (.80, 470, .35), (.95, 440, 0)], .95, h, 0, ("dove", i, 0), .002, .02), .02)
    for k in range(3): put(out, call([(0, 445, 0), (.08, 470, .8), (.35, 468, .75), (.55, 440, 0)], .55, h, 0, ("dove", i, 1 + k), .002, .02), 1.35 + k * .92, .85 - .1 * k)
    return eq(out, ("lp", 2400))


def quail(i):
    """California quail: three syllables, the middle one highest."""
    r = rng("quail", i); out = np.zeros(int(2.9 * SR)); h = [.35, 1, .75, .45, .25, .12]; t = .02
    for k in range(3 if i % 2 == 0 else 2):
        p = r.uniform(.96, 1.04)
        for at, d, f1, f2, f3, v in ((0, .11, 760, 900, 840, .6), (.17, .24, 880, 1260, 980, 1), (.47, .20, 900, 860, 640, .75)):
            put(out, call([(0, f1 * p, 0), (d * .2, (f1 + f2) / 2 * p, .8), (d * .5, f2 * p, 1), (d, f3 * p, 0)], d, h, .12, ("quail", i, k, at), .004, .03), t + at, v)
        t += .92 + r.uniform(0, .06)
    return eq(out, ("hp", 600), ("lp", 6500))


def finch(i):
    """House finch: a hurried warble that ends on a buzzy upward note."""
    r = rng("finch", i); out = np.zeros(int(2.4 * SR)); t = .02
    for k in range(15):
        d = r.uniform(.045, .11); a, b, c = r.uniform(2300, 4900, 3)
        put(out, call([(0, a, 0), (d * .25, a, .9), (d * .6, b, 1), (d, c, 0)], d, [1, .12, .04], .1, ("finch", i, k), .004, .01), t, r.uniform(.5, 1)); t += d + r.uniform(.015, .05)
    put(out, call([(0, 2500, 0), (.06, 2700, .8), (.22, 4300, .7), (.28, 4500, 0)], .28, [1, .3, .1], .5, ("finch", i, "z"), .01, .05), t, .8)
    return out


def hawk(i):
    """Red-tailed hawk, high up."""
    x = call([(0, 2300, 0), (.09, 3050, .8), (.3, 3000, 1), (.9, 2650, .75), (1.5, 2150, .35), (1.8, 1950, 0)], 1.8, [1, .5, .28, .12], .55, ("hawk", i), .008, .05)
    return eq(mix(2.0, (.02, x, 1)), ("lp", 7500), ("hp", 1200))


def cheer(i):
    """A handful of friends at the roadside: whoops, claps and one two-finger whistle."""
    T = 3.0; out = np.zeros(int(T * SR)); r = rng("cheer", i)
    for k in range(17):
        f0 = r.choice([r.uniform(125, 205), r.uniform(220, 350)]); d = r.uniform(.45, 1.4); at = .02 + abs(r.normal(0, .42)); up = r.uniform(1.25, 2.2); q = r.uniform(.94, 1.1)
        m = np.arange(1, 26); har = 1 / m ** 1.15
        yeah = r.random() < .45
        form = [("pk", (330 if not yeah else 680) * q, 2.2, 12), ("pk", (850 if not yeah else 1650) * q, 2.4, 11 if not yeah else 9), ("pk", 2600 * q, 2, 6), ("lp", 5200)]
        pts = [(0, f0, 0), (d * .12, f0 * up * .85, .8), (d * .4, f0 * up, 1), (d * .75, f0 * up * .86, .7), (d, f0 * .9, 0)]
        put(out, call(pts, d, har, .10, ("ch", i, k), .010, .05, form), at, r.uniform(.25, .6) * .42)
    for k in range(9):
        t, gap, f = r.uniform(.1, .5), r.uniform(.20, .29), r.uniform(950, 1900)
        while t < 2.55:
            m = int(.03 * SR); c = eq(puff(m, .0008, .0045, ("cl", i, k, t)), ("bp", f, .9)) + eq(puff(m, .0008, .003, ("cl2", i, k, t)), ("bp", 3300, .8)) * .5
            put(out, c, t, r.uniform(.7, 1.5) * (1 if t < 1.7 else (2.6 - t) / .9)); t += gap * r.uniform(.93, 1.08)
    put(out, call([(0, 1900, 0), (.05, 2250, .9), (.22, 2350, 1), (.30, 2050, .7), (.42, 3150, 1), (.66, 2900, .7), (.75, 2300, 0)], .75, [1, .05, .02], 0, ("wh", i), .004, .05), .55 + .2 * i, .24)
    e = curve(len(out), (0, 1), (1.9, 1), (T - .05, 0), (T, 0))
    dry = out * e
    return air(dry, .5, .22, ("crowd", i))


def horn(i=0):
    """Two steel diaphragms a third apart, as they sound from the roadside."""
    n = int(.95 * SR); t = np.arange(n) / SR; x = np.zeros(n); r = rng("horn", i)
    env = np.clip(t / .018, 0, 1) * np.where(t < .55, 1, np.exp(-(t - .55) / .022))
    for f in (411.0, 503.0):
        ph = TAU * np.cumsum(f * (1 - .03 * np.exp(-t / .02)) * (1 + .0015 * eq(r.normal(0, 1, n), ("lp", 30)) * 20)) / SR
        for k in range(1, 22): x += np.sin(k * ph + k * k * .31) * (1 / (1 + (k / 6.5) ** 2.4)) * (.5 if k == 1 else 1)
    x = eq(np.tanh(x * .35) * env, ("pk", 2300, 1.1, 6), ("hp", 330), ("lp", 6500))
    return air(x, .7, .16, ("hill", i))


# ---------------------------------------------------------------- the sheet
# name: (number of takes, maker, loudness in LUFS over the loudest 100 ms)
def table():
    two = lambda a, b, gap, va=1.0, vb=1.0: mix(gap + .35, (.003, a, va), (.003 + gap, b, vb))
    return {
        "count": (1, lambda i: mix(.42, (.003, block(784, 1, i, 1.2), 1)), -17), "go": (1, lambda i: mix(.7, (.003, block(1175, 1, i, 2.0, .2), 1), (.003, block(1568, .5, i, 1.6, .18), 1)), -14.5),
        "push": (3, push, -19), "glove": (3, glove, -19), "crash": (2, crash, -11), "bump": (3, bump, -14), "crack": (3, crack, -17), "rail": (2, rail, -12),
        "close_pass": (2, whip, -15), "overtake": (1, lambda i: whip(7, 520, 2600, .10, .10, .35) * .55 + mix(.62, (.15, knock(640, .8, 1, .6), 1), (.245, knock(860, 1, 2, .5), 1)), -18),
        "overtaken": (1, lambda i: whip(8, 380, 1500, .06, .17, .6) * .6 + mix(.62, (.10, knock(640, .8, 3, .8), 1), (.20, knock(430, .9, 4, 1.1), 1)), -19),
        "ui_move": (3, lambda i: mix(.2, (.002, knock(740 * (1, 1.03, .97)[i], 1, i, .9), 1)), -27), "ui_ok": (1, lambda i: two(knock(560, 1, 5, .9), knock(840, 1, 6, .6), .058, .8, 1), -23),
        "ui_back": (1, lambda i: two(knock(620, 1, 7, 1.0), knock(410, 1, 8, 1.4), .062, .7, 1), -24), "join": (1, lambda i: two(bar("E5"), bar("B5"), .13, .8, 1), -21), "leave": (1, lambda i: two(bar("B4"), bar("E4"), .15, 1, .8), -22),
        "horn": (1, horn, -15), "cheer": (2, cheer, -18), "gull": (4, gull, -20), "pass": (2, thump, -14),
        "dove": (1, dove, -24), "quail": (2, quail, -23), "finch": (2, finch, -24), "hawk": (1, hawk, -23),
    }


def loudest(x, ms=100):
    """Loudness (K-weighted) of the loudest 100 ms: a fair measure for sounds much shorter than a loudness gate."""
    from look import k_weight
    y = k_weight(np.pad(x, (0, SR // 4)), SR); k = int(ms / 1000 * SR)
    p = np.convolve(y ** 2, np.ones(k) / k)
    return -0.691 + 10 * np.log10(p.max() + 1e-12)


def levelled(table, deep):
    """Every take of a table, cleaned and levelled: {name: [mono arrays]}.  `deep` = names that keep their lowest octave."""
    out = {}
    for name, (count, make, loud) in table.items():
        takes = []
        for i in range(count):
            x = eq(make(i), ("hp", 24 if name in deep else 55, .7)); x = x * db(loud - loudest(x))
            x = limit(x, -1.5, .05)
            end = np.flatnonzero(np.abs(x) > db(-66)); x = x[: min(len(x), end[-1] + 960)]
            takes.append(fade(x, 0.0005, min(.03, len(x) / SR / 4)))
        out[name] = takes
    return out


def build():
    return levelled(table(), ("pass", "crash", "rail"))


if __name__ == "__main__":
    from look import write_wav, report
    out = sys.argv[1]; total = 0
    for name, takes in build().items():
        x = np.concatenate([np.pad(t, (0, SR // 5)) for t in takes]); total += sum(map(len, takes)) / SR
        write_wav(f"{out}/cue_{name}.wav", x); print(report(x, SR, name), "takes", len(takes))
    print("total %.1f s" % total)
