"""Loops of chapter two: cheering people, hoverboards, jets, drones, a propeller plane, balloon burners, the mothership, the night.
Every loop is made on a circle: noise comes from a spectrum of exactly one round, tones fit in a whole number of times, and what rings past
the end is added to the beginning.  So there is no seam to hide.  Pitch, level and dullness of distance are the player's job (src/audio/things.ts).

    /opt/blenv/bin/python art/audio/hums.py <folder>       writes one wav per loop (played twice) and prints levels"""
from __future__ import annotations
import sys
import numpy as np
from studio import *
from cues import strike, puff, call, curve
from fight import secs


class Ring:
    """A loop of T seconds."""

    def __init__(self, T, name):
        self.n = secs(T); self.T = self.n / SR; self.t = np.arange(self.n) / SR; self.name = name

    def noise(self, lo, hi, tag="", soft=.5):
        """Noise between two edges (Hz), level 1, edges `soft` octaves wide."""
        f = np.arange(self.n // 2 + 1) * SR / self.n + 1e-6; r = rng("ring", self.name, tag, lo, hi); o = np.log2(f)
        up = lambda e: 1 / (1 + np.exp(np.clip(e * 4 / soft, -60, 60)))
        w = up(np.log2(lo) - o) * up(o - np.log2(hi)) / np.sqrt(1 + (f / lo) ** 1.0)
        x = irfft(w * (r.normal(0, 1, len(f)) + 1j * r.normal(0, 1, len(f))), self.n); return x / x.std()

    def wander(self, hz, depth, tag=""):
        """Slow random movement around 1 that ends where it began."""
        f = np.arange(self.n // 2 + 1) / self.T; r = rng("wander", self.name, tag, hz); w = (f > 0) * np.exp(-(f / hz) ** 2)
        x = irfft(w * (r.normal(0, 1, len(f)) + 1j * r.normal(0, 1, len(f))), self.n); return np.clip(1 + depth * x / x.std(), .05, 3)

    def phase(self, hz, wobble=None):
        """Angle of a tone that fits: hz is moved to the nearest whole number of rounds; `wobble` = relative pitch around 1."""
        w = np.ones(self.n) if wobble is None else wobble / wobble.mean(); return TAU * round(hz * self.T) / self.T * np.cumsum(w) / SR

    def saw(self, hz, top, tilt=1.0, wobble=None):
        ph = self.phase(hz, wobble); k = np.arange(1, int(top / hz) + 1); g = np.clip((top - hz * k) / (top * .4), 0, 1)
        return sum(g[i] * np.sin(q * ph + q * q * .7) / q ** tilt for i, q in enumerate(k))

    def put(self, bus, x, at, gain=1.0):
        i = int(at * SR) % self.n; bus += np.roll(wrap(np.pad(x, (0, max(0, self.n - len(x)))), self.n), i) * gain

    def eq(self, x, *bands):
        return eq(np.tile(x, 2), *bands)[self.n:]


def crowd():
    """Forty people on a bank who mean it: whoops, long yeahs, ohs, two whistles, the murmur of all the others behind."""
    R = Ring(9, "crowd"); r = rng("crowd"); out = np.zeros(R.n); har = 1 / np.arange(1, 24) ** 1.15
    for k in range(64):
        f0 = r.choice([r.uniform(120, 200), r.uniform(215, 340)]); d = r.uniform(.5, 1.7); up = r.uniform(1.25, 2.1); q = r.uniform(.92, 1.1); kind = r.random()
        a, b = ((330, 850) if kind < .4 else (680, 1500) if kind < .75 else (520, 980))
        pts = [(0, f0, 0), (d * .12, f0 * up * .85, .8), (d * .4, f0 * up, 1), (d * .75, f0 * up * .88, .75), (d, f0 * .92, 0)]
        R.put(out, call(pts, d, har, .10, ("cr", k), .010, .05, [("pk", a * q, 2.2, 12), ("pk", b * q, 2.4, 9), ("pk", 2600 * q, 2, 5), ("lp", 4600)]), R.T * (k + r.uniform(-.5, .5)) / 64, r.uniform(.3, .8))
    for k in range(3):
        R.put(out, call([(0, 1900, 0), (.05, 2250, .9), (.22, 2350, 1), (.30, 2050, .7), (.42, 3050, 1), (.66, 2850, .7), (.75, 2300, 0)], .75, [1, .05], 0, ("crw", k), .004, .05), .9 + 3.1 * k + r.random(), .22)
    out /= out.std(); bed = R.noise(420, 1300, "bed", .8) * R.wander(3, .25) + .5 * R.noise(1300, 2900, "bed2", .8) * R.wander(5, .3)
    return R.eq(out + bed * .55, ("hp", 180), ("lp", 7000))


def claps():
    """Hands and cow bells, each in its own time."""
    R = Ring(7, "claps"); r = rng("claps"); out = np.zeros(R.n)
    for k in range(16):
        beats = int(r.integers(24, 34)); f = r.uniform(850, 1900); g = r.uniform(.5, 1.1)
        for j in range(beats):
            m = secs(.035); c = eq(puff(m, .0008, .005, ("hc", k, j)), ("bp", f, .9)) + eq(puff(m, .0008, .003, ("hc2", k, j)), ("bp", 3100, .8)) * .45
            R.put(out, c, (j + r.normal(0, .05)) * R.T / beats + .11 * k, g * r.uniform(.6, 1.2))
    out /= out.std()
    for k, (f, beats) in enumerate(((587, 31), (742, 37), (498, 26))):                                    # sheet-iron bells: dull, a little out of tune with themselves
        bell = np.zeros(R.n)
        for j in range(beats):
            on = .5 + .5 * np.sin(TAU * (j / beats * 2 + k / 3)); R.put(bell, strike([f, f * 1.51, f * 2.27, f * 3.4, f * 4.6], [1, .8, .5, .25, .1], [.20, .14, .09, .05, .03], .45, ("cow", k, j), .003), (j + r.normal(0, .06)) * R.T / beats, .25 + on * r.uniform(.5, 1))
        out += bell / bell.std() * .42
    return R.eq(out, ("hp", 260), ("lp", 6500))


def hover():
    """A board that rests on nothing: two low tones a fifth apart that breathe, a soft whirl of air, a glassy ring far up."""
    R = Ring(4, "hover"); w = 1 + .004 * np.sin(TAU * 1.0 * R.t) + .003 * np.sin(TAU * 2.5 * R.t); lfo = .5 + .5 * np.sin(TAU * 1.5 * R.t)
    x = R.saw(110, 1500, 1.25, w) * .6 + R.saw(110.75, 1500, 1.25, w) * .6 + R.saw(165, 1300, 1.3, w) * .45 + np.sin(R.phase(55)) * .3
    x = R.eq(x, ("lp", 900)) * (.8 + .2 * lfo) + R.eq(x, ("bp", 520, .8)) * (.5 + lfo) * 1.7
    glass = (np.sin(R.phase(880, w) + .8 * np.sin(R.phase(330))) * .5 + np.sin(R.phase(1320, w)) * .3) * (.35 + .65 * np.sin(TAU * .5 * R.t) ** 2)
    return x + glass * .13 + R.noise(500, 1700, "air", .8) * R.wander(9, .3) * .17


def jet():
    """Two garage-built jets: a dull roar that flutters, a hiss, a thin turbine note."""
    R = Ring(4, "jet"); f = R.wander(26, .22) * R.wander(5, .10)
    return (R.noise(85, 300, "low") * .8 + R.noise(300, 1300, "mid", .8) * .75 + R.noise(1300, 4200, "top", .8) * .26) * f + np.sin(R.phase(1870, R.wander(3, .004))) * .10 + np.sin(R.phase(2480, R.wander(3, .004, "b"))) * .05


def drone():
    """Four little propellers that never quite agree."""
    R = Ring(3, "drone"); x = np.zeros(R.n)
    for k, hz in enumerate((187, 193.4, 201, 206.3)): x += R.saw(hz, 3600, .85, R.wander(2.5, .006, k)) * R.wander(6, .12, ("a", k))
    return R.eq(x, ("hp", 150), ("pk", 1150, 1.0, 5), ("lp", 3600)) + R.noise(900, 3000, "air") * .22


def plane():
    """A small four-cylinder engine at 2300 turns, and the slap of two blades."""
    R = Ring(4, "plane"); w = R.wander(1.2, .006); ph = R.phase(76.7 / 4, w); n = 36; r = rng("cyl")
    x = sum(np.cos(k * ph + r.uniform(0, TAU)) * (1 if k % 4 == 0 else .26) * r.uniform(.6, 1.2) / (1 + (k / 13) ** 1.6) for k in range(1, 4 * n))
    blade = np.clip(np.sin(R.phase(76.7, w)), 0, 1) ** 6
    return R.eq(x, ("pk", 160, 1, 4), ("pk", 420, 1.2, 4), ("lp", 2400)) * .5 + R.noise(250, 1500, "slap", .8) * (blade + .12) * .8


def burner():
    """Propane under a balloon: a big soft torch."""
    R = Ring(3.5, "burner"); return (R.noise(70, 240, "a") * .7 + R.noise(240, 1000, "b", .8) + R.noise(1000, 3200, "c", .8) * .30) * R.wander(18, .20) * R.wander(3, .10)


def ufo():
    """The mothership overhead: a chord that does not quite belong here, slow beats, a deep heart, wind around something very large."""
    R = Ring(8, "ufo"); x = np.zeros(R.n)
    for hz, g, turn in ((55, 1, 2), (55.5, 1, 3), (82.5, .7, 2), (116.5, .5, 5), (164.75, .32, 4), (233, .2, 3)): x += R.saw(hz, 1600, 1.0, 1 + .003 * np.sin(TAU * turn / R.T * R.t)) * g * (.75 + .25 * np.sin(TAU * turn / R.T * R.t + hz))
    heart = .72 + .28 * np.sin(TAU * 12 / R.T * R.t)
    voice = sum(np.sin(R.phase(f) + 1.5 * np.sin(R.phase(f / 7))) * np.clip(np.sin(TAU * (R.t / R.T * 2 + k / 4)), 0, 1) ** 2 for k, f in enumerate((622, 740, 932, 1108))) * .10
    return R.eq(x, ("lp", 1000)) * heart * .5 + voice * 1.8 + R.noise(60, 180, "deep") * .35 * heart + R.noise(300, 900, "air") * .22


def night():
    """A warm night all around: hundreds of crickets too far to count, frogs in some ditch."""
    R = Ring(8, "night"); r = rng("night"); x = np.zeros(R.n)
    for k in range(26):
        hz = r.uniform(3700, 4900); chirps = int(r.integers(14, 22)); pulse = r.uniform(30, 40); g = r.uniform(.25, 1) ** 1.5; u = (R.t / R.T * chirps + r.random()) % 1 * R.T / chirps
        x += np.sin(R.phase(hz) + r.uniform(0, 6)) * np.clip(np.sin(TAU * pulse * u), 0, 1) ** 1.5 * (u < 4 / pulse) * g
    x = x / x.std() + .8 * R.noise(3700, 4900, "all", .15) * R.wander(8, .3)
    frogs = np.zeros(R.n)
    for k in range(34):
        m = secs(.16); q = np.arange(m) / SR; f = r.uniform(900, 1500) * np.linspace(1, 1.35, m)
        R.put(frogs, fade(np.sin(TAU * np.cumsum(f) / SR) * np.clip(np.sin(TAU * 95 * q), 0, 1) ** 2, .02, .04), R.T * r.random(), r.uniform(.2, 1) ** 2)
    return x * .55 + frogs / frogs.std() * .42


#        name    maker, LUFS
LOOPS = {"crowd": (crowd, -20), "claps": (claps, -22), "hover": (hover, -20), "jet": (jet, -20), "drone": (drone, -20), "plane": (plane, -20), "burner": (burner, -20), "ufo": (ufo, -20), "night": (night, -26)}


def build():
    from look import lufs
    out = {}
    for name, (make, loud) in LOOPS.items():
        x = make(); two = np.tile(x - x.mean(), 2); x = two[: len(x)] * db(loud - lufs(two, SR)); out[name] = [limit(x, -2, .05, loop=True)]
    return out


if __name__ == "__main__":
    from look import write_wav, report
    for name, (x,) in build().items(): write_wav(f"{sys.argv[1]}/{name}.wav", np.tile(x, 2)); print(report(np.tile(x, 2), SR, name))
