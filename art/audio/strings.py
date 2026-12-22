"""Plucked strings: an extended Karplus-Strong string (fractional delay, loss, stiffness, two directions of vibration, pick and pickup
position), hands that play it, and the amplifier that makes a guitar a guitar."""
from __future__ import annotations
import functools
import numpy as np
from numba import njit
from scipy import signal
from studio import SR, TAU, rng, db, mtof, note, eq, biquad, shape, conv, loop_conv, wrap, tube, over, spring, fade, rms

S2 = SR * 2                                     # strings run at 96 kHz: less loss between samples


@njit(cache=True, fastmath=True)
def _run(exc, per, gain, pole, qd, a, nap, stop, hard):
    """One string.  `per` = loop delay, `qd` = pickup comb delay, `a`, `nap` = stiffness all-passes, `stop` = fingerboard height."""
    M = 1 << 14; K = M - 1
    buf = np.zeros(M); st = np.zeros(nap + 1); n = len(exc)
    out = np.empty(n); pick = np.empty(n)
    lp = 0.0
    for i in range(n):
        d = per[i]; k = int(d); f = d - k
        v = (-f * (f - 1) * (f - 2) / 6) * buf[(i - k + 1) & K] + ((f + 1) * (f - 1) * (f - 2) / 2) * buf[(i - k) & K] \
            + (-(f + 1) * f * (f - 2) / 2) * buf[(i - k - 1) & K] + ((f + 1) * f * (f - 1) / 6) * buf[(i - k - 2) & K]
        for j in range(nap):
            y = a * v + st[j]; st[j] = v - a * y; v = y
        p = pole[i]
        lp = v * (1 - p) + lp * p
        y = lp * gain[i] + exc[i]
        if y > stop:                                             # the string slaps the board: energy moves into the overtones
            y = stop + (y - stop) * hard
        buf[i & K] = y
        q = qd[i]; kq = int(q); fq = q - kq
        out[i] = y; pick[i] = y - (buf[(i - kq) & K] * (1 - fq) + buf[(i - kq - 1) & K] * fq)
    return out, pick


def _pole(f0, t0, th, fh=4000.0):
    """Loss filter for ring times t0 at the fundamental and th at fh: (gain, pole)."""
    w0, wh = TAU * f0 / S2, TAU * fh / S2
    g0, gh = 10 ** (-3 / (f0 * t0)), 10 ** (-3 / (f0 * th))
    H = lambda p, w: (1 - p) / np.sqrt(1 - 2 * p * np.cos(w) + p * p)
    lo, hi = 0.0, 0.98
    for _ in range(40):
        p = (lo + hi) / 2
        if H(p, wh) / H(p, w0) > gh / g0: lo = p
        else: hi = p
    p = (lo + hi) / 2
    return min(g0 / H(p, w0), 0.99999), p


def _lp_delay(p, w):
    return np.arctan2(p * np.sin(w), 1 - p * np.cos(w)) / w


def _ap_delay(a, w):
    return (w - 2 * np.arctan2(a * np.sin(w), 1 + a * np.cos(w))) / w


@functools.lru_cache(4096)
def _stiff(f0, B, nap):
    """All-pass coefficient that stretches the overtones like a string of inharmonicity B."""
    if not nap or not B:
        return 0.0
    k = np.arange(1, max(3, min(18, int(5000 / f0))) + 1)
    goal = k * f0 * np.sqrt(1 + B * k * k)
    best = (1e9, 0.0)
    for a in -np.linspace(0, 0.93, 63):
        line = S2 / goal[0] - nap * _ap_delay(a, TAU * goal[0] / S2)
        if line < 8:
            continue
        # a partial sits where frequency * total delay is a whole number
        turns = goal / S2 * (line + nap * _ap_delay(a, TAU * goal / S2))
        best = min(best, (float(np.sum((turns - k) ** 2)), float(a)))
    return best[1]


class Neck:
    """What a string instrument is made of."""

    def __init__(self, name, tuning, scale=0.648, B=4e-5, nap=4, ring=(7.0, 0.8), pick_at=0.11, pickup=0.12, tone=5200, noise=0.10,
                 snap=0.004, stop=9.0, hard=0.3, release=0.10):
        self.name, self.tuning = name, [note(t) for t in tuning]
        self.scale, self.B, self.nap, self.ring, self.pick_at, self.pickup = scale, B, nap, ring, pick_at, pickup
        self.tone, self.noise, self.snap, self.stop, self.hard, self.release = tone, noise, snap, stop, hard, release


def play(neck, notes, seconds, seed="take", bridge=False):
    """Plays a list of notes and returns a mono recording at 48 kHz.

    note = dict(t=seconds, m=midi, v=0..1, d=seconds held, s=string index or None, plus optional:
      soft   0..1 flesh instead of pick          mute  0..1 palm of the hand on the bridge
      slide  seconds to glide from the previous note on that string (no new pick if v is 0)
      vib    (depth cents, rate Hz, delay s)     bend  [(seconds after t, cents), ...]      at  pick position in metres from the bridge"""
    n = int(seconds * S2)
    strings = [[] for _ in neck.tuning]
    free = [-1.0] * len(neck.tuning)
    for e in sorted(notes, key=lambda e: e["t"]):
        s = e.get("s")
        if s is None:                                                          # the lowest free string that has the note in easy reach
            fit = [i for i, m in enumerate(neck.tuning) if 0 <= e["m"] - m <= 17]
            fit = fit or [int(np.argmin([abs(e["m"] - m) for m in neck.tuning]))]
            s = min(fit, key=lambda i: (free[i] > e["t"], abs(e["m"] - neck.tuning[i] - 5)))
        free[s] = e["t"] + e["d"]
        strings[s].append(e)
    mix = np.zeros(n)
    for s, evs in enumerate(strings):
        if not evs:
            continue
        r = rng(seed, neck.name, s)
        for pol in range(2):                                                    # across and towards the frets: near-equal pitch, different ring
            f = np.full(n, float(mtof(neck.tuning[s]))); gain = np.full(n, 0.9); pole = np.full(n, 0.3); qd = np.full(n, 20.0); ap = 0.0
            exc = np.zeros(n)
            f_prev = None
            for i, e in enumerate(evs):
                r2 = rng(seed, neck.name, s, i, round(e["t"], 3))
                a0 = int(e["t"] * S2)
                a1 = int(evs[i + 1]["t"] * S2) if i + 1 < len(evs) else n
                if a0 >= n: break
                a1 = min(a1, n)
                if a1 <= a0: continue
                m = e["m"]; fret = max(0.0, m - neck.tuning[s]); v = e["v"]
                f0 = float(mtof(m)) * 2 ** (r2.normal(0, 1.2) / 1200) * (1 + (0.00022 if pol else -0.00012) * r2.uniform(0.5, 1.5))
                t = np.arange(a1 - a0) / S2
                fc = np.full(len(t), f0)
                if e.get("slide") and f_prev:
                    k = np.clip(t / e["slide"], 0, 1); k = k * k * (3 - 2 * k)
                    fc = f_prev * (f0 / f_prev) ** k
                cents = 9.0 * v * v * np.exp(-t / 0.10) * (110 / max(f0, 40)) ** 0.5            # hard plucks start a touch sharp
                if e.get("vib"):
                    dep, rate, wait = e["vib"]
                    on = np.clip((t - wait) / 0.35, 0, 1)
                    cents = cents + dep * on * np.sin(TAU * rate * np.maximum(t - wait, 0) + 0.25 * np.sin(2.1 * t))
                if e.get("bend"):
                    bt, bc = zip(*([(0, 0)] + list(e["bend"]))) if e["bend"][0][0] > 0 else zip(*e["bend"])
                    cents = cents + np.interp(t, bt, bc)
                fc = fc * 2 ** (cents / 1200)
                f_prev = float(fc[-1])
                f[a0:a1] = fc
                mute = e.get("mute", 0.0)
                t0 = neck.ring[0] * (110 / f0) ** 0.35 * r2.uniform(0.85, 1.15) * (0.55 if pol else 1.0) * (1 - 0.35 * min(fret, 12) / 12)
                th = neck.ring[1] * r2.uniform(0.85, 1.15)
                if mute:
                    t0 = t0 * (1 - mute) ** 2 + 0.16 * mute; th = th * (1 - mute) ** 2 + 0.05 * mute
                g, p = _pole(f0, t0, min(th, t0 * 0.9))
                gain[a0:a1] = g; pole[a0:a1] = p
                off = a0 + int(e["d"] * S2)
                if off < a1:                                                    # the finger lifts: the note dies quickly, not at once
                    g2, p2 = _pole(f0, neck.release * r2.uniform(.8, 1.3), neck.release * 0.4)
                    gain[off:a1] = g2; pole[off:a1] = p2
                if i + 1 < len(evs) and evs[i + 1]["v"] > 0:
                    pre = int(neck.snap * S2 * r2.uniform(0.7, 1.3)); g3, p3 = _pole(f0, 0.03, 0.01)
                    gain[max(a0, a1 - pre):a1] = g3; pole[max(a0, a1 - pre):a1] = p3
                length = 2 ** (-fret / 12)                                      # of the sounding part of the string
                qd[a0:a1] = np.clip(S2 / fc * neck.pickup / neck.scale / length, 2, 6000)
                if i == 0 or ap == 0.0:
                    ap = _stiff(round(f0, 1), neck.B, neck.nap)
                if v > 0:
                    P = int(S2 / f0); soft = e.get("soft", 0.0)
                    pos = np.clip(e.get("at", neck.pick_at) / neck.scale / length * r2.uniform(0.88, 1.12), 0.04, 0.5)
                    w = np.where(np.arange(P) < pos * P, 1 - pos, -pos) / np.sqrt(pos * (1 - pos))
                    w = np.concatenate([w, np.zeros(P // 2 + 400)])
                    cut = neck.tone * (0.45 + 0.75 * v) * (1 - 0.72 * soft) * r2.uniform(0.85, 1.15)
                    w = signal.sosfilt(np.array([biquad("lp", cut, 0.6, sr=S2)]), w)
                    nz = r2.normal(0, 1, len(w)) * np.exp(-np.arange(len(w)) / (0.0022 * S2))
                    w = w + signal.sosfilt(np.array([biquad("bp", 3100 * r2.uniform(.8, 1.2), 0.8, sr=S2)]), nz) * neck.noise * (1 - 0.6 * soft) * (0.5 + v)
                    w = w * v * (0.55 if pol else 1.0) * (1 if pol == 0 else r2.uniform(0.6, 1.2))
                    z = min(len(w), n - a0)
                    exc[a0:a0 + z] += w[:z]
            w0 = TAU * f / S2
            per = S2 / f - _lp_delay(pole, w0) - neck.nap * _ap_delay(ap, w0)
            out, pu = _run(exc, np.maximum(per, 3.0), gain, pole, qd, ap, neck.nap, neck.stop, neck.hard)
            mix += out if bridge else pu
    return signal.resample_poly(mix, 1, 2)[: int(seconds * SR)]


def strum(t, shape_, v=0.7, d=1.0, down=True, spread=0.028, seed=0, **k):
    """A chord as one movement of the hand.  shape_ = notes from the lowest string up, None = not played."""
    r = rng("strum", seed, round(t, 3))
    idx = [i for i, m in enumerate(shape_) if m is not None]
    order = idx if down else idx[::-1]
    out = []
    for j, i in enumerate(order):
        x = j / max(1, len(order) - 1)
        out.append(dict(t=t + spread * x ** 0.85 + r.normal(0, 0.0012), m=note(shape_[i]), v=v * r.uniform(0.86, 1.08) * (1 - 0.18 * x), d=d * r.uniform(0.93, 1.05), s=i, **k))
    return out


def ring_eq(x, *bands):
    """eq on a loop: the end of the recording leads into its beginning."""
    pre = min(len(x), SR)
    return eq(np.concatenate([x[-pre:], x]), *bands)[pre:]


# ---------------------------------------------------------------- amplifiers
CAB_OPEN = shape([(20, -50), (50, -22), (75, -8), (95, 1), (120, 2.5), (170, 1), (260, 0), (400, -2.5), (620, -2), (900, -1), (1300, 0), (1900, 2), (2500, 4),
                  (3100, 4.5), (3800, 1.5), (4400, -3), (5200, -11), (6200, -20), (8000, -34), (12000, -52), (22000, -80)], ripple=1.3, seed="2x12")
CAB_BASS = shape([(20, -30), (35, -9), (50, -1), (70, 2.5), (95, 2), (150, 0), (260, -2), (420, -3), (700, 0), (1000, 1.5), (1600, 0), (2400, -2), (3300, -7), (4500, -16),
                  (7000, -32), (12000, -52), (22000, -80)], ripple=1.0, seed="1x15")
TANK = spring()


def tremolo(n, rate, depth=0.6, phase=0.0, skew=0.25):
    """The lamp and photocell kind: falls faster than it rises.  `rate` should fit the loop a whole number of times."""
    p = TAU * rate * np.arange(n) / SR + phase
    s = 0.5 + 0.5 * np.sin(p + skew * np.sin(p))
    return 1 - depth * (1 - s ** 1.4)


def amp(x, drive=1.0, bass=1.0, mid=-4.0, treble=3.0, verb=0.3, dwell=2.0, trem=None, power=1.0, cab=CAB_OPEN, loud=0.22, tank=TANK):
    """Guitar into a small American valve combo: preamp, tone controls, spring tank, tremolo, power stage, speaker."""
    a = x * (loud / (np.percentile(np.abs(x), 99) + 1e-9)) * 2
    a = tube(a, drive)
    a = ring_eq(a, ("hp", 70, 0.7), ("ls", 160, 0.7, bass), ("pk", 480, 0.6, mid), ("hs", 1900, 0.6, treble))
    if verb:
        send = tube(ring_eq(a, ("hp", 220, 0.7), ("hp", 160, 0.7)), dwell, 0.2)
        a = a + loop_conv(send, tank) * verb
    if trem is not None:
        a = a * trem[: len(a)]
    return loop_conv(tube(a, power, 0.05), cab)


# ---------------------------------------------------------------- instruments
GUITAR = Neck("guitar", ("E2", "A2", "D3", "G3", "B3", "E4"), B=3.5e-5, nap=3, ring=(6.5, 0.75), pick_at=0.10, pickup=0.105, tone=5400)
NECK = Neck("neck", ("E2", "A2", "D3", "G3", "B3", "E4"), B=3.5e-5, nap=3, ring=(7.0, 0.7), pick_at=0.135, pickup=0.158, tone=4300, noise=0.07)
BARITONE = Neck("baritone", ("B1", "E2", "A2", "D3", "F#3", "B3"), scale=0.70, B=7e-5, nap=4, ring=(7.5, 0.8), pick_at=0.075, pickup=0.085, tone=5600, noise=0.12)
BASS = Neck("bass", ("E1", "A1", "D2", "G2"), scale=0.864, B=1.1e-4, nap=6, ring=(5.0, 0.34), pick_at=0.13, pickup=0.125, tone=3000, noise=0.10, release=0.07, stop=2.3, hard=0.5)
UPRIGHT = Neck("upright", ("E1", "A1", "D2", "G2"), scale=1.06, B=1.6e-4, nap=6, ring=(2.6, 0.30), pick_at=0.25, tone=2100, noise=0.07, release=0.10, stop=1.15, hard=0.35, snap=0.012)

UPRIGHT_BODY = shape([(20, -34), (38, -12), (52, -3), (62, 3), (72, 0), (90, 2), (102, 5.5), (118, 1), (135, 2), (165, 4), (190, 0), (230, 2), (300, -1), (380, 1), (480, -3), (620, -4), (760, 0),
                      (950, -2), (1300, -4), (1900, -6), (2600, -10), (4000, -21), (7000, -38), (12000, -55), (22000, -80)], ripple=1.6, seed="plywood")


def upright(notes, seconds, seed="take"):
    """Double bass, fingers, a microphone near the bridge."""
    x = play(UPRIGHT, notes, seconds, seed, bridge=True)
    r = rng(seed, "thump")
    for e in notes:                                                             # the hand and the board under the attack
        k = int(0.09 * SR); t = np.arange(k) / SR
        th = np.sin(TAU * (74 * t + 0.6 * np.exp(-t / 0.012))) * np.exp(-t / 0.022) + eq(r.normal(0, 1, k), ("bp", 700, 0.7)) * np.exp(-t / 0.006) * 0.9
        i = int(e["t"] * SR)
        if 0 <= i < len(x) - k:
            x[i:i + k] += th * 0.16 * e["v"]
    return conv(x, UPRIGHT_BODY)


def bass_amp(x, drive=1.4, mix=0.62):
    """Electric bass: a clean line in the middle, a warm valve amp around it."""
    x = x / (np.percentile(np.abs(x), 99) + 1e-9) * 0.5
    di = ring_eq(x, ("hp", 32, 0.7), ("lp", 4200, 0.6), ("pk", 900, 0.9, 1.5))
    a = tube(ring_eq(x, ("hp", 36, 0.7), ("ls", 100, 0.7, 2), ("pk", 420, 0.8, -3), ("pk", 1300, 0.8, 3)), drive * 2.2, 0.15)
    return di * (1 - mix) + loop_conv(a, CAB_BASS) * mix
