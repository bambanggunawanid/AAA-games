"""Things with keys: tonewheel organ and its rotating speaker, a small transistor organ, a string machine, a vibraphone."""
from __future__ import annotations
import numpy as np
from numba import njit
from studio import SR, TAU, rng, db, mtof, note, eq, tube, fade, biquad, wrap
from strings import ring_eq
from kit import _bank

DRAW = np.array([0.5, 1.5, 1, 2, 3, 4, 5, 6, 8])                               # 16' 5 1/3' 8' 4' 2 2/3' 2' 1 3/5' 1 1/3' 1'


@njit(cache=True, fastmath=True)
def _tone(out, i0, i1, w, ph, a, up, down, start):
    """Adds a sine that keeps the phase of a free-running wheel; `start` = samples until this contact closes."""
    g = 0.0
    for i in range(i0 + start, i1):
        g += (1 - g) * up
        out[i % len(out)] += a * g * np.sin(w * i + ph)
    k = i1
    while g > 1e-4:
        g -= g * down
        out[k % len(out)] += a * g * np.sin(w * k + ph); k += 1


def organ(notes, seconds, bars=(6, 0, 8, 3, 0, 0, 0, 0, 0), click=1.0, seed="organ", soft=0.0):
    """notes = dicts with t, d, m, v.  Contacts close one after the other, which is the key click.  Loops around `seconds`."""
    n = int(round(seconds * SR)); out = np.zeros(n); r = rng(seed)
    wheel = {}
    for e in notes:
        i0, i1 = int(round(e["t"] * SR)), int(round((e["t"] + e["d"]) * SR))
        if i0 < 0: i0, i1 = i0 + n, i1 + n
        for k, b in enumerate(bars):
            if not b: continue
            f = float(mtof(e["m"])) * DRAW[k]
            while f > 5900: f /= 2
            f = round(f * seconds) / seconds                                    # a whole number of turns in the loop
            ph = wheel.setdefault(round(f, 2), r.uniform(0, TAU))
            up = 1 - np.exp(-1 / ((0.0006 + 0.02 * soft) * SR)); dn = 1 - np.exp(-1 / ((0.004 + 0.05 * soft) * SR))
            _tone(out, i0, i1, TAU * f / SR, ph, e["v"] * db(-3.0 * (8 - b)) * 0.16, up, dn, int(r.uniform(0, 0.007 * click) * SR))
    return out


def leslie(x, rate=0.8, depth=1.0, drive=1.3, seed="leslie"):
    """Rotating horn and drum in front of two microphones.  `rate` in turns per second (0.8 slow, 6.7 fast); it is fitted to the loop."""
    n = len(x); T = n / SR; t = np.arange(n) / SR
    x = tube(x, drive, 0.1)
    low, high = ring_eq(x, ("lp", 800, 0.6)), ring_eq(x, ("hp", 800, 0.6), ("lp", 5600, 0.7))
    out = np.zeros((n, 2))
    for part, ratio, dop, am in ((high, 1.0, 0.00042, 0.42), (low, 0.88, 0.00010, 0.20)):
        w = TAU * max(1, round(rate * ratio * T)) / T
        for ch, a in enumerate((0.0, 1.9)):
            s = np.sin(w * t + a + 0.1 * np.sin(w * t))
            pos = (np.arange(n) - (dop * depth * (1 + s)) * SR) % n
            y = np.interp(pos, np.arange(n + 1), np.append(part, part[0]))
            c = 0.5 + 0.5 * np.cos(w * t + a)
            out[:, ch] += y * (1 - am * depth * (1 - c))
    return out


@njit(cache=True, fastmath=True)
def _voice(out, i0, n, w, amps, detune, atk, rel, hold, g):
    m = len(amps); N = len(out)
    env = 0.0; ph = 0.0
    for j in range(n):
        env += ((1.0 if j < hold else 0.0) - env) * (atk if j < hold else rel)
        ph += w * detune
        s = 0.0
        for k in range(m):
            s += amps[k] * np.sin(ph * (k + 1))
        out[(i0 + j) % N] += s * env * g


def combo(notes, seconds, seed="combo", vib=(6.1, 9.0), bright=0.8):
    """Transistor organ: flute and reed tabs together with a nervous vibrato."""
    n = int(round(seconds * SR)); out = np.zeros(n); r = rng(seed)
    k = np.arange(1, 25)
    for e in notes:
        f = float(mtof(e["m"])) * 2 ** (r.normal(0, 1.5) / 1200)
        a = np.where(k % 2 == 1, 1.0, 0.72) / k ** (1.55 - 0.5 * bright) * (k * f < 7000)
        i0, h = int(e["t"] * SR), int(e["d"] * SR)
        _voice(out, i0, h + int(0.05 * SR), TAU * f / SR, a, 1.0, 1 - np.exp(-1 / (0.002 * SR)), 1 - np.exp(-1 / (0.008 * SR)), h, 0.1 * e["v"])
    t = np.arange(n) / SR
    w = TAU * round(vib[0] * seconds) / seconds
    pos = (np.arange(n) - (1 + np.sin(w * t)) * vib[1] / 1200 * np.log(2) / w * SR) % n
    return np.interp(pos, np.arange(n + 1), np.append(out, out[0]))


def ensemble(notes, seconds, cut=2600, seed="strings"):
    """String machine: divided saw waves, slow swell, three choruses running against each other.  Stereo."""
    n = int(round(seconds * SR)); out = np.zeros(n); r = rng(seed)
    k = np.arange(1, 33)
    for e in notes:
        f = float(mtof(e["m"]))
        a = 1 / k / (1 + (k * f / cut) ** 3) * (k * f < 9000)
        i0, h = int(e["t"] * SR) % n, int(e["d"] * SR)
        for det in (0.9994, 1.0007):
            _voice(out, i0, h + int(1.2 * SR), TAU * f / SR, a * r.uniform(0.9, 1.1, len(k)), det, 1 - np.exp(-1 / (0.16 * SR)), 1 - np.exp(-1 / (0.28 * SR)), h, 0.05 * e["v"])
    t = np.arange(n) / SR; wet = np.zeros((n, 2)); base = np.append(out, out[0])
    fit = lambda hz: TAU * max(1, round(hz * seconds)) / seconds
    for i, p in enumerate((0, TAU / 3, 2 * TAU / 3)):
        d = 0.0062 + 0.0016 * np.sin(fit(0.63) * t + p) + 0.00022 * np.sin(fit(5.9) * t + p)
        y = np.interp((np.arange(n) - d * SR) % n, np.arange(n + 1), base)
        wet[:, 0] += y * (1.0, .55, .25)[i]; wet[:, 1] += y * (.25, .55, 1.0)[i]
    return ring_eq(wet, ("hp", 180, .7), ("lp", 7000, .7))


def vibes(notes, seconds, seed="vibes", motor=4.6, mallet=0.5):
    """Vibraphone: a tuned bar has partials at 1, 4 and about 10 times its pitch; slowly turning fans open and close the tubes."""
    n = int(round(seconds * SR)); out = np.zeros(n + 6 * SR); r = rng(seed)
    for e in notes:
        f = float(mtof(e["m"])); v = e["v"]; m = int(min(5.5, e["d"] + 0.6) * SR)
        x = _bank(np.array([f, f * 3.98, f * 9.7, f * 2.71]), np.array([1, .16 + .22 * v * mallet, .05 * v, .02]) * v * r.uniform(.9, 1.1, 4), np.array([4.8 * (260 / f) ** .5, 1.1, .16, .3]), r.uniform(0, .3, 4), m, np.zeros(4))
        x += eq(r.normal(0, 1, m) * np.exp(-np.arange(m) / 90), ("bp", 1500, .8)) * 0.10 * v
        h = int(e["d"] * SR); x[h:] *= np.exp(-np.arange(max(0, m - h)) / (0.09 * SR))
        i = int(e["t"] * SR) % n
        out[i:i + m] += x * 0.2
    y = wrap(out, n)
    w = TAU * round(motor * seconds) / seconds
    lfo = np.sin(w * np.arange(n) / SR)
    return np.stack([y * (1 - 0.22 * (1 + lfo) / 2), y * (1 - 0.22 * (1 - lfo) / 2)], 1)
