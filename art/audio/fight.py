"""One-shot sounds of chapter two: garage rockets, soft alien plasma, skills, the mothership, and the party beside the road.
Same tools and same way of levelling as cues.py.  Playful: explosions are warm air and flying bits, never a slap in the ear.

    /opt/blenv/bin/python art/audio/fight.py <folder>       writes one wav per cue and prints levels"""
from __future__ import annotations
import sys
import numpy as np
from studio import *
from cues import strike, puff, sweep, curve, grit, air, mix, clack, knock, bar, block, call, levelled


# ---------------------------------------------------------------- tools
secs = lambda s: int(s * SR)
noise = lambda n, *seed: rng("fight", *seed).normal(0, 1, n)


def phase(f):
    """Angle of an oscillator whose pitch is the array f (Hz)."""
    return TAU * np.cumsum(f) / SR


def saw(f, top=5000, tilt=1.0, parts=40):
    """Overtones 1/k^tilt, none above `top`: buzzes without folding back.  f = array of Hz."""
    ph = phase(f); x = np.zeros(len(f))
    for k in range(1, parts):
        g = np.clip((top - f * k) / (top * .3), 0, 1)
        if not g.any(): break
        x += g * np.sin(k * ph + k * k * .7) / k ** tilt
    return x


def flutter(n, hz, depth, *seed):
    """Slow random movement around 1."""
    k = max(4, int(n / SR * hz) + 3); return np.clip(1 + depth * np.interp(np.arange(n) / SR * hz, np.arange(k), rng("flutter", *seed).normal(0, 1, k)), .05, 3)


def boom(n, f0, f1, fall, ring):
    """The push of air: a sine that drops from f0 to f1 (`fall` s) and dies away with `ring` s."""
    t = np.arange(n) / SR
    return np.sin(phase(f1 + (f0 - f1) * np.exp(-t / fall))) * np.exp(-t / ring) * np.clip(t / .002, 0, 1)


def echo(x, *taps):
    """Single answers from the hills: (second, gain, Hz where it goes dull)."""
    out = x.copy()
    for at, g, hz in taps: put(out, eq(x, ("lp", hz)), at, g)
    return out


# ---------------------------------------------------------------- rockets
def rocket(i):
    """A pipe on the shoulder: the charge pops, the tube rings, the motor catches and hisses away."""
    n = secs(1.25); r = rng("rocket", i); s = ("rocket", i); up = .05 + .02 * r.random()
    x = boom(n, 210, 74, .02, .07) * 1.1 + eq(puff(n, .001, .02, s), ("lp", 900)) * .9 + strike([182, 370, 561, 905, 1490], [1, .7, .5, .3, .14], [.16, .12, .09, .06, .04], .5, s, n=n) * .5
    e = curve(n, (0, 0), (.02, 0), (.02 + up, 1), (.25, .75), (.6, .28), (1.0, .07), (1.25, 0)); f = curve(n, (0, 1500), (.10, 2500), (.4, 1500), (1.25, 520))
    burn = (sweep(noise(n, "burn", i), f, .7) + sweep(noise(n, "burn2", i), f * .33, .8) * .8) * flutter(n, 55, .35, s)
    return x + burn * e * .75 + eq(burn * e, ("lp", 260)) * .9


def explosion(i):
    """A push you feel, a short bright front, a rolling cloud, then grit and tin coming down and the hills answering."""
    n = secs(2.2); r = rng("explosion", i); s = ("explosion", i); k = (1.0, .9, 1.12)[i % 3]; t = np.arange(n) / SR
    x = boom(n, 135 * k, 43 * k, .055, .20) * .85 + boom(n, 270 * k, 92 * k, .04, .12) * 1.0
    x += eq(puff(n, .0008, .010, s), ("bp", 1300, .4)) * 1.1
    cloud = eq(noise(n, "cloud", i), ("lp", 3600, .6)) * flutter(n, 24, .4, s, 1)
    x += sweep(cloud, 160 + 1900 * np.exp(-t / .07) + 420 * np.exp(-t / .45), .45) * np.clip(t / .004, 0, 1) * (np.exp(-t / .15) * 2.6 + np.exp(-t / .55) * .95)
    x += eq(noise(n, "roll", i), ("lp", 120), ("lp", 200)) * curve(n, (0, 0), (.05, 1), (.5, .5), (1.5, .08), (2.2, 0)) * 1.5 * flutter(n, 9, .4, s, 2)
    x = tube(x * .6, 1.5)
    fall = np.clip((t - .22) / .25, 0, 1) * np.exp(-np.clip(t - .4, 0, None) / .38)
    x += grit(n, 420 * fall, 900, 4200, s) * .10 * fall
    for j in range(6): put(x, strike([980, 1730, 2480, 3900], [1, .7, .5, .25], [.07, .05, .035, .02], .3, ("bit", i, j), .2), .35 + .9 * r.random() ** 1.2, .10 * r.uniform(.3, 1))
    return echo(x, (.19 + .05 * r.random(), .16, 900), (.47, .09, 600))


def board_blast(i):
    """A board thrown off the road: a rounder, smaller bang, splintering wood, then the deck spins away and knocks."""
    n = secs(1.5); r = rng("board_blast", i); s = ("board_blast", i); t = np.arange(n) / SR
    x = boom(n, 170, 60, .04, .13) * 1.3 + sweep(noise(n, "bb", i), 220 + 1700 * np.exp(-t / .06), .5) * np.exp(-t / .12) * np.clip(t / .003, 0, 1) * .9
    for j in range(9): put(x, strike([420, 910, 1580, 2600, 3900], [1, .8, .6, .4, .2], [.035, .028, .02, .014, .01], .16, s + (j,), .18), .01 + .13 * r.random(), .32 * r.uniform(.4, 1))
    at, h = .32, .8
    for j in range(6): put(x, clack(1, ("bb", i, j), .4 + .3 * r.random(), .25, .8), at, .5 * h); at += .23 * h * r.uniform(.8, 1.15); h *= .78
    spin = sweep(noise(n, "spin", i), curve(n, (0, 700), (.2, 1500), (1.5, 600)), 1.4) * (.5 + .5 * np.sin(phase(curve(n, (0, 15), (1.5, 8))))) * curve(n, (0, 0), (.06, 1), (.8, .3), (1.5, 0))
    return x + spin * .22


# ---------------------------------------------------------------- alien things
def plasma(i):
    """A ball of light leaves its board: a wet, falling "pyuu"."""
    n = secs(.55); t = np.arange(n) / SR; k = (1, 1.09, .93)[i % 3]
    f = (230 + 900 * np.exp(-t / .085)) * k; e = np.clip(t / .006, 0, 1) * np.exp(-t / .13)
    x = np.sin(phase(f) + 1.9 * np.exp(-t / .07) * np.sin(phase(f * 1.5))) * e + .35 * np.sin(phase(f * .5)) * e ** .7
    x += sweep(noise(n, "pl", i), f * 2.6, 2.2) * e * .35 + boom(n, 170, 90, .03, .06) * .5
    return eq(echo(x, (.06, .22, 2200), (.12, .10, 1500)), ("lp", 5200))


def plasma_hit(i):
    """It bursts like a hot drop in a pan."""
    n = secs(.8); t = np.arange(n) / SR; r = rng("plasma_hit", i)
    x = boom(n, 320, 95, .03, .08) + np.sin(phase(1400 * np.exp(-t / .10) + 260) + 2.4 * np.sin(TAU * 61 * t)) * np.exp(-t / .07) * .55
    fizz = np.exp(-t / .22) * np.clip(t / .01, 0, 1)
    x += grit(n, 2600 * fizz, 1300, 5200, ("ph", i)) * fizz * .20 + sweep(noise(n, "ph", i), 2600 - 1500 * np.clip(t / .5, 0, 1), .8) * fizz * .32
    for j in range(4): put(x, call([(0, 380, 0), (.02, 520, 1), (.07, 1150 * r.uniform(.8, 1.2), .6), (.09, 1300, 0)], .09, [1, .15], 0, ("drip", i, j), .002, 0), .10 + .09 * j + .03 * r.random(), .24 * .8 ** j)
    return x


def zap(i):
    """The little cannon under a drone: a crackling spark with a hum inside."""
    n = secs(.42); t = np.arange(n) / SR; e = np.clip(t / .002, 0, 1) * np.exp(-t / .085)
    gate = eq(np.repeat(rng("zap", i).random(n // 200 + 1) > .35, 200)[:n].astype(float), ("lp", 900))
    x = saw((150 + 620 * np.exp(-t / .05)) * (1, 1.12)[i % 2], 4200, .8) * e * (.35 + .65 * gate) * .5 + sweep(noise(n, "z", i), 3000 - 1500 * np.clip(t / .2, 0, 1), .9) * e * gate * .8
    return eq(x + boom(n, 260, 120, .02, .035) * .7, ("lp", 6500))


VOWELS = [(730, 1090), (270, 2290), (300, 870), (530, 1840), (570, 840), (440, 1020)]      # ah, ee, oo, eh, aw, er


def alien(i):
    """Somebody very far from home talks fast: a real throat, tongue twice as quick as ours, two voices a fifth apart."""
    r = rng("alien", i); base = (250, 205, 290, 225)[i % 4]; out = np.zeros(secs(1.25)); at = .02; count = (5, 4, 6, 3)[i % 4]
    for j in range(count):
        d = r.uniform(.09, .17) * (1.5 if j == count - 1 else 1); n = secs(d); a, b = VOWELS[r.integers(6)], VOWELS[r.integers(6)]; g = np.linspace(0, 1, n) ** .7
        f = base * 2 ** (np.interp(np.arange(n) / n, [0, .4, 1], r.uniform(-.35, .55, 3) + (.35 if j == count - 1 and i % 2 == 0 else 0))) * (1 + .03 * np.sin(TAU * 27 * np.arange(n) / SR))
        src = saw(f, 5200, .9) + .5 * saw(f * 1.498, 5200, 1.1)
        x = sweep(src, a[0] + (b[0] - a[0]) * g, 6) + sweep(src, a[1] + (b[1] - a[1]) * g, 8) * .7 + sweep(src, np.full(n, 3100.), 7) * .3
        put(out, fade(x, .008, .02), at, r.uniform(.7, 1)); at += d * r.uniform(.95, 1.15)
        if r.random() < .5: put(out, strike([1500, 2600], [1, .5], [.012, .008], .2, ("tongue", i, j)), at - .01, .35)                      # clicks of the tongue
    t = np.arange(len(out)) / SR
    return eq(out * (1 + .25 * np.sin(TAU * 47 * t)) + .28 * np.roll(out, secs(.031)), ("hp", 170), ("lp", 5600))


def ufo_arrive(i=0):
    """Something the size of a house comes to a stop above the road: low brass-like tones slide into a chord, the air shakes."""
    n = secs(4.2); t = np.arange(n) / SR; e = curve(n, (0, 0), (.9, .75), (1.7, 1), (2.8, .6), (4.2, 0)); x = np.zeros(n)
    for f, g, late in ((55, 1, 0), (82.4, .8, .15), (110, .7, .25), (164.8, .5, .45), (233.1, .34, .7)):                                     # root, fifth, octave, and a tritone on top that does not belong
        bend = f * 2 ** (-7 / 12 * np.exp(-np.clip(t - late, 0, None) / .45)); y = saw(bend * (1 + .003 * np.sin(TAU * 4.3 * t + f)), 1700, 1.15) + saw(bend * 1.006, 1700, 1.15)
        x += sweep(y, 240 + 900 * e, .7) * g * np.clip((t - late) / .5, 0, 1)
    wob = 1 + .3 * np.sin(phase(curve(n, (0, 9), (2, 5), (4.2, 3))))
    shine = sum(np.sin(TAU * f * t + 3 * np.sin(TAU * f * 1.41 * t / 8)) * np.exp(-((t - a) / .35) ** 2) for f, a in ((1320, .8), (1760, 1.2), (2489, 1.6), (1865, 2.0))) * .05
    return x * e * wob * .4 + eq(noise(n, "ufo"), ("lp", 90)) * e * 2.2 + shine


def beam_warn(i=0):
    """Look up: three rising glassy notes with a low pulse below each."""
    out = np.zeros(secs(1.25))
    for j, f in enumerate((523.3, 622.3, 740.0)):
        n = secs(.34); t = np.arange(n) / SR; e = np.clip(t / .008, 0, 1) * np.exp(-t / .13)
        put(out, (np.sin(TAU * f * t + 1.2 * e * np.sin(TAU * f * 2 * t)) + .4 * np.sin(TAU * f * 1.5 * t)) * e + boom(n, 150, 78, .03, .09) * .9, .01 + .27 * j, .8 + .1 * j)
    return echo(out, (.10, .25, 2500), (.21, .12, 1800))


def beam_fire(i=0):
    """The ray stands on the road for a moment: a deep singing buzz, frying asphalt below."""
    n = secs(2.4); t = np.arange(n) / SR; e = curve(n, (0, 0), (.05, 1), (.35, .8), (1.3, .75), (1.7, .3), (2.4, 0)); f = curve(n, (0, 190), (.12, 98), (1.4, 92), (2.4, 55))
    x = sweep(saw(f, 3200, .85) + saw(f * 1.503, 3200, .95) * .6, 420 + 900 * e, .6) * e * (1 + .35 * np.sin(TAU * 23 * t)) * .55
    x += boom(n, 180, 46, .06, .3) * 1.3 + eq(noise(n, "bf"), ("lp", 130)) * e * 1.4 + sweep(noise(n, "bf2"), 1500 + 900 * e, .6) * e * .22 + grit(n, 900 * e, 1100, 4800, ("bf",)) * e * .12
    return tube(x, 1.1)


# ---------------------------------------------------------------- hands, elbows, crates
def shove(i):
    """Elbow into a jacket: cloth, a soft body, a breath."""
    n = secs(.36); r = rng("shove", i); s = ("shove", i); e = curve(n, (0, 0), (.03, 1), (.10, .25), (.36, 0))
    x = eq(puff(n, .004, .028, s), ("lp", 150), ("lp", 260)) * 3.2 + eq(puff(n, .002, .014, s + (1,)), ("bp", 700, .6)) * .8 + sweep(noise(n, "cl", i), 700 + 900 * e, .6) * e * .22
    m = secs(.16); q = np.arange(m) / SR; huh = sweep(noise(m, "huh", i), np.full(m, 1150. * r.uniform(.9, 1.1)), 1.4) * np.exp(-((q - .05) / .03) ** 2)
    put(x, huh, .035, .30); return x


def hurt(i):
    """Oof, ow, whoa: more surprise than pain."""
    f0, a, b, d = ((165, (570, 900), (320, 800), .30), (240, (760, 1250), (380, 860), .34), (140, (420, 800), (680, 1100), .38))[i % 3]; n = secs(d); g = np.linspace(0, 1, n); s = ("hurt", i)
    f = f0 * np.interp(g, [0, .18, .5, 1], ([1.05, 1.35, 1.1, .8], [1.2, 1.5, 1.15, .8], [1.0, 1.05, 1.5, 1.2])[i % 3]) * (1 + .01 * eq(noise(n, "hj", i), ("lp", 30)) * 16)
    src = saw(f, 4800, 1.0) + .25 * noise(n, "hb", i); x = sweep(src, a[0] + (b[0] - a[0]) * g, 5) + sweep(src, a[1] + (b[1] - a[1]) * g, 7) * .6 + sweep(src, np.full(n, 2600.), 6) * .22
    x *= np.interp(g, [0, .08, .45, 1], [0, 1, .8, 0])
    return mix(d + .1, (.03, x, .7), (.0, eq(puff(secs(.12), .003, .022, s), ("lp", 210)), 2.4))


def blocked(i):
    """The drone catches it: a tin lid struck, a round bubble of air swallows the rest."""
    n = secs(.75); t = np.arange(n) / SR; k = (1, 1.12)[i % 2]
    x = strike(np.array([520, 870, 1390, 2130, 2980, 3870]) * k, [.8, 1, .7, .5, .3, .15], [.24, .20, .15, .10, .07, .05], .5, ("blocked", i), n=n) * .7 + boom(n, 260, 120, .03, .06)
    return x + np.sin(phase(420 + 700 * np.clip(t / .16, 0, 1) ** 2)) * np.exp(-((t - .09) / .05) ** 2) * .35


def pickup(i):
    """The crate springs open: latch, lid, and three bars of wood going up."""
    a, b, c = (("G4", "C5", "E5"), ("G4", "C5", "G5"))[i % 2]
    return mix(.95, (.002, knock(520, .7, 20 + i, .5), 1), (.030, strike([1900, 3100, 4600], [1, .6, .3], [.03, .02, .015], .2, ("latch", i)), .25), (.05, bar(a, .7, i), 1), (.125, bar(b, .8, i), 1), (.20, bar(c, 1, i), 1))


def unlock(i=0):
    """Something new is yours: a run up the bars, a warm chord, a little glitter."""
    out = np.zeros(secs(2.7)); r = rng("unlock")
    for j, m in enumerate(("C4", "E4", "G4", "C5", "E5", "G5")): put(out, bar(m, .55 + .08 * j, 30 + j), .01 + .085 * j)
    for j, m in enumerate(("C4", "G4", "C5", "E5", "D5", "G5", "C6")): put(out, bar(m, .6, 40 + j), .62 + .012 * j)
    n = secs(2.0); t = np.arange(n) / SR; pad = sum(np.sin(TAU * float(mtof(note(m))) * (1 + d) * t) for m in ("C3", "G3", "E4", "D5") for d in (-.0012, .0013)) * np.clip(t / .05, 0, 1) * np.exp(-t / .6)
    put(out, eq(pad, ("lp", 1800)), .60, .085)
    for j in range(14): put(out, strike([2093 * 2 ** (r.choice([0, 2, 4, 7, 9, 12]) / 12)], [1], [.25], .2, ("gl", j)), .7 + .9 * r.random(), .07 * r.random())
    return out


def defeat(i=0):
    """They were faster.  The same bars go down, stumble, and a tuba-like tone sits down on the last one."""
    out = np.zeros(secs(2.9)); at = .01
    for j, (m, d) in enumerate((("G4", .22), ("Eb4", .22), ("D4", .22), ("Bb3", .30), ("B3", .13), ("C4", 0))): put(out, bar(m, 1 - .05 * j, 50 + j), at); at += d
    n = secs(1.5); t = np.arange(n) / SR; f = 65.4 * 2 ** (-(np.clip(t - .55, 0, None) * 2.2) / 12) * (1 + .006 * np.sin(TAU * 5 * t))
    put(out, sweep(saw(f, 1500, 1.1) + .6 * saw(f * 2, 1500, 1.2), 260 + 380 * np.exp(-t / .3), .7) * np.clip(t / .05, 0, 1) * np.clip((1.5 - t) / .6, 0, 1), at, .5)
    return out


# ---------------------------------------------------------------- skills
def skill_wind(i=0):
    n = secs(1.5); e = curve(n, (0, 0), (.12, .35), (.38, 1), (.8, .45), (1.5, 0)); f = 280 + 1500 * e ** 1.2                                   # lungs fill, then the road opens
    x = sweep(noise(n, "w"), f, 1.6) * e + sweep(noise(n, "w2"), f * 2.3, 1.2) * e ** 1.5 * .4 + eq(noise(n, "w3"), ("lp", 170)) * e * 1.3
    return x + mix(1.5, (.24, bar("G4", .8, 60), .5), (.31, bar("D5", 1, 61), .5))


def skill_glue(i=0):
    n = secs(1.1); x = np.zeros(n)                                                                                                              # rubber lips on the road: four smacks that settle, and a tight low hum
    for j in range(4):
        m = secs(.12); t = np.arange(m) / SR; f = 180 + 520 * np.clip(t / .045, 0, 1) ** 1.6
        put(x, np.sin(phase(f * (1 - .09 * j))) * np.clip(t / .004, 0, 1) * np.exp(-((t - .02) / .035) ** 2) + eq(puff(m, .002, .009, ("gl", j)), ("bp", 1100, .7)) * .5, .01 + (0, .085, .155, .30)[j], (.7, .8, .9, 1)[j])
    t = np.arange(n) / SR; f = 98 * (1 + .02 * np.sin(TAU * 6 * t))
    return x + eq(saw(f, 1200, 1.0) + saw(f * 1.5, 1200, 1.1) * .6, ("lp", 700)) * curve(n, (0, 0), (.28, 0), (.36, 1), (1.1, 0)) * .28


def skill_quake(i=0):
    n = secs(2.0); t = np.arange(n) / SR; x = boom(n, 150, 44, .07, .26) * 1.1 + boom(n, 290, 96, .04, .12) * .9 + clack_pad(n, .9) + sweep(noise(n, "q"), 140 + 900 * np.exp(-t / .07), .5) * np.exp(-t / .16) * 2.0
    e = np.clip(t / .04, 0, 1) * np.exp(-t / .5); x += eq(noise(n, "q2"), ("lp", 75), ("lp", 120)) * e * 2.2 * (1 + .5 * np.sin(TAU * 13 * t)) + sweep(noise(n, "q3"), np.full(n, 230.), .7) * e * (1 + .5 * np.sin(TAU * 13 * t)) * .6
    x += grit(n, 700 * e, 500, 2600, ("q",)) * e * .34
    return tube(x, 1.3)


def clack_pad(n, g):
    x = np.zeros(n); put(x, clack(1.0, ("q", 0), 1.0, .3, 1.4), .002, g); return x


def skill_dash(i=0):
    n = secs(.75); e = curve(n, (0, 0), (.07, 1), (.2, .5), (.75, 0)); f = curve(n, (0, 500), (.09, 2300), (.3, 1300), (.75, 500))
    m = secs(.5); t = np.arange(m) / SR; twang = sum(np.sin(phase(196 * k * (1 + .12 * np.exp(-t / .03)))) / k * np.exp(-t * (6 + 5 * k)) for k in range(1, 9))
    return mix(.75, (0, sweep(noise(n, "d"), f, 1.3) * e, .9), (0, eq(noise(n, "d2"), ("lp", 240)) * e, .9), (.012, eq(twang, ("lp", 2600)), .45))


def skill_bullet(i=0):
    n = secs(1.4); t = np.arange(n) / SR; e = curve(n, (0, 0), (.5, .7), (.62, 1), (.8, .5), (1.4, 0)); f = 180 * 2 ** (np.clip(t / .6, 0, 1) ** 1.5 * 2.6)       # a turbine-like rise, then the clap of air closing behind
    x = (np.sin(phase(f)) + .4 * np.sin(phase(f * 2.01)) + .15 * np.sin(phase(f * 3.02))) * e * np.clip((.95 - t) / .3, 0, 1) * .4 + sweep(noise(n, "b"), 300 + 1900 * e, 1.0) * e * .7
    put(x, boom(secs(.5), 190, 62, .04, .12) * 1.3 + eq(puff(secs(.5), .002, .04, ("bu",)), ("lp", 1200)) * .7, .58); return x


def skill_leap(i=0):
    n = secs(1.15); t = np.arange(n) / SR; e = curve(n, (0, 0), (.03, 1), (.35, .55), (.7, .12), (1.15, 0)); r = curve(n, (0, 1), (.03, 1), (.4, 2.3), (1.15, 2.6))
    spring_ = np.sin(phase(150 * r) + 2.2 * np.exp(-t / .2) * np.sin(phase(31 + 20 * np.exp(-t / .1)))) * np.exp(-t / .16) * .8                               # a big spring under the deck
    return spring_ + (sweep(noise(n, "l"), 700 * r, .7) + sweep(noise(n, "l2"), 240 * r, .8)) * e * .8 * flutter(n, 50, .3, "leap") + boom(n, 170, 70, .03, .08)


def skill_blink(i=0):
    n = secs(.95); t = np.arange(n) / SR; a = np.exp(-np.clip(.30 - t, 0, None) / .09) * (t < .30); b = np.exp(-(t - .52) / .12) * (t >= .52)                    # drawn in, a gap of nothing, back with a drop of light
    x = sum(np.sin(TAU * f * t + 2 * np.sin(TAU * f * .37 * t)) for f in (620, 930, 1395, 2090)) * (a + .7 * b) * .22 + sweep(noise(n, "bl"), 400 + 2600 * np.clip(t / .3, 0, 1) ** 2, 2) * a * .7
    x = eq(x, ("lp", 6000)); put(x, call([(0, 300, 0), (.015, 480, 1), (.07, 1250, .7), (.10, 1400, 0)], .10, [1, .2], 0, ("pop",), .002, 0), .30, .8); put(x, boom(secs(.4), 420, 130, .03, .07), .52, .9); return x


def skill_well(i=0):
    n = secs(2.1); t = np.arange(n) / SR; e = curve(n, (0, 0), (.25, 1), (1.2, .7), (2.1, 0)); f = 62 + 150 * np.exp(-t / .35)                                   # space goes soft: everything bends down and wobbles
    x = sweep(saw(f, 1600, 1.0) + saw(f * 1.01, 1600, 1.0), 200 + 700 * (.5 + .5 * np.sin(phase(curve(n, (0, 3), (2.1, 7.5))))), 1.6) * e * .6 + np.sin(phase(f * .75)) * e * .9
    return x + sweep(noise(n, "we")[::-1], 1500 * np.exp(-t / .6) + 180, 1.8) * e * .5


# ---------------------------------------------------------------- the party, the night and the roadside
def firework(i):
    """A shell over the beach: thud, a wide soft crack, then the stars crackle and hiss down."""
    n = secs(2.8); r = rng("firework", i); t = np.arange(n) / SR; at = (.0, .62, .0)[i % 3]; x = np.zeros(n)
    if at:                                                                                                                                                       # one of them climbs with a whistle first
        m = secs(at); u = np.arange(m) / SR; put(x, (np.sin(phase(1500 + 900 * (u / at) - 500 * (u / at) ** 3)) + .5 * noise(m, "fw") * .3) * np.clip(u / .15, 0, 1) * np.clip((at - u) / .1, 0, 1), 0, .10)
    m = n - secs(at); u = t[:m]; k = r.uniform(.9, 1.1)
    b = boom(m, 150 * k, 58 * k, .05, .17) * .9 + sweep(eq(noise(m, "fb", i), ("lp", 4500, .6)), 200 + 1500 * np.exp(-u / .06), .45) * np.exp(-u / .17) * 2.2 + eq(noise(m, "fr", i), ("lp", 260)) * np.exp(-u / .5) * 1.0
    stars = np.clip((u - .28) / .2, 0, 1) * np.exp(-np.clip(u - .6, 0, None) / (.42, .3, .6)[i % 3])
    b += grit(m, (330, 160, 620)[i % 3] * stars, 1300, 5200, ("fs", i), 1.4) * stars * (.42, .3, .36)[i % 3] + sweep(noise(m, "fh", i), np.full(m, 3300.), .7) * stars * .05
    put(x, b, at); return echo(x, (.27, .13, 800), (.55, .08, 500))


def lamp(i):
    """A small switch: two clicks of a spring, a filament that sings for a moment."""
    n = secs(.24); t = np.arange(n) / SR
    return mix(.24, (.002, strike([2100, 3350, 5100], [1, .6, .3], [.010, .008, .006], .15, ("lamp", i)), .7), (.016 + .004 * i, strike([1500, 2500, 4300], [1, .6, .3], [.016, .012, .008], .2, ("lamp", i, 1)), 1), (.02, np.sin(TAU * 1240 * t) * np.exp(-t / .05), .025))


def cone(i):
    """Soft plastic, hollow: tonk, then it hops along the road."""
    r = rng("cone", i); out = np.zeros(secs(.95)); at, h, k = .003, 1.0, (1, .92, 1.08)[i % 3]
    for j in range(5):
        x = strike(np.array([196, 330, 540, 870, 1500]) * k * r.uniform(.94, 1.08), [.8, 1, .8, .45, .2], [.075, .055, .035, .022, .014], .9 if j else .5, ("cone", i, j), .03)
        put(out, x, at, h); put(out, eq(puff(secs(.08), .0015, .009, ("cn", i, j)), ("bp", 1100, .6)), at, .55 * h); at += (.17, .15, .12, .09, .1)[j] * r.uniform(.85, 1.2); h *= .55
    return out


def bush(i):
    """Twigs and dry leaves whip past the legs."""
    n = secs(.85); r = rng("bush", i); e = curve(n, (0, 0), (.04, 1), (.22, .6), (.5, .14), (.85, 0)) * flutter(n, 26, .4, "bush", i)
    x = sweep(noise(n, "bu", i), 1500 + 1700 * e.clip(0, 1.4), .5) * e * .5 + grit(n, 1700 * e.clip(0, 2), 900, 5200, ("bush", i)) * e * .22 + eq(noise(n, "bt", i), ("lp", 240)) * e ** 2 * .7
    for j in range(5): put(x, strike([760, 1480, 2700], [1, .8, .5], [.014, .010, .007], .12, ("twig", i, j), .2), .02 + .28 * r.random(), .5 * r.uniform(.3, 1))
    return x


def stride(i):
    """One push on wheel shoes: the frame clicks down, four small wheels bite and roll off sideways."""
    n = secs(.34); r = rng("stride", i); L = r.uniform(.17, .22); v = curve(n, (0, 0), (.015, .3), (.06, 1), (L * .7, .75), (L, .1), (.34, 0))
    x = strike([1180, 1890, 2940, 4300], [1, .8, .55, .25], [.028, .022, .016, .010], .22, ("st", i), .03, n) * .5
    put(x, strike([1320, 2150, 3200], [1, .7, .4], [.018, .014, .010], .2, ("st", i, 1), .03), .011 + .006 * r.random(), .28)
    x += (sweep(noise(n, "st", i), 1100 + 1700 * v, .7) * .5 + grit(n, 1500 * v, 1500, 6000, ("st", i)) * .12) * v
    return x + eq(puff(n, .003, .014, ("st", i)), ("lp", 260)) * .6


def frog(i):
    """Pacific tree frog in the ditch: "krek-ek", the second half rising."""
    r = rng("frog", i); out = np.zeros(secs(1.5)); k = r.uniform(.92, 1.1); at = .02
    for j in range((2, 1, 2, 1)[i % 4]):
        for d, f1, f2, v in ((.14, 1150, 1500, .9), (.11, 1500, 2150, 1)):
            n = secs(d); t = np.arange(n) / SR; pulses = np.clip(np.sin(phase(np.linspace(88, 118, n))), 0, 1) ** 2; f = np.linspace(f1, f2, n) * k
            put(out, fade((np.sin(phase(f)) + .5 * np.sin(phase(f * 1.92)) + .22 * np.sin(phase(f * .5))) * pulses, .006, .02), at, v); at += d + .035
        at += .36
    return air(out, .4, .12, ("pond", i), 700, 3000)


def owl(i):
    """Great horned owl on a dead branch: hoo, hu-HOO ... hoo, hoo."""
    out = np.zeros(secs(3.6)); k = (1, 1.09)[i % 2]; h = [1, .16, .05, .02]
    for at, d, f, v in (((0, .34, 300, .7), (.52, .13, 305, .6), (.70, .52, 322, 1), (1.62, .40, 305, .85), (2.36, .44, 298, .8)) if i % 2 == 0 else ((0, .16, 310, .6), (.22, .50, 325, 1), (1.15, .42, 306, .8), (1.85, .44, 300, .75))):
        put(out, call([(0, f * k * .94, 0), (d * .2, f * k, .8), (d * .55, f * k * 1.02, 1), (d, f * k * .93, 0)], d, h, 0, ("owl", i, at), .002, .02), .02 + at, v)
    return air(eq(out, ("lp", 1500)), .7, .2, ("wood", i), 250, 1300)


# ---------------------------------------------------------------- the sheet
def table():
    """name: (number of takes, maker, loudness in LUFS over the loudest 100 ms).  In line with cues.py, where a crash is at -11 and a menu click at -27."""
    low = lambda a, b, gap: mix(gap + .3, (.003, a, .8), (.003 + gap, b, 1))
    return {
        "rocket": (2, rocket, -13), "explosion": (3, explosion, -10.5), "board_blast": (2, board_blast, -12), "plasma": (3, plasma, -18), "plasma_hit": (2, plasma_hit, -16), "zap": (2, zap, -18),
        "lock": (1, lambda i: low(block(988, .8, 3, .8), block(1319, 1, 4, 1.0), .09), -20), "pickup": (2, pickup, -17), "shove": (3, shove, -14), "hurt": (3, hurt, -16), "blocked": (2, blocked, -16),
        "denied": (1, lambda i: low(knock(330, 1, 11, 1.2), knock(262, 1, 12, 1.5), .10), -22), "ready": (1, lambda i: mix(1.1, (.002, bar("C5", .7, 70), 1), (.08, bar("G5", 1, 71), 1), (.16, bar("C6", .6, 72), .8)), -20),
        "unlock": (1, unlock, -16), "defeat": (1, defeat, -17),
        "skill_wind": (1, skill_wind, -15), "skill_glue": (1, skill_glue, -16), "skill_quake": (1, skill_quake, -12.5), "skill_dash": (1, skill_dash, -15), "skill_bullet": (1, skill_bullet, -14),
        "skill_leap": (1, skill_leap, -14), "skill_blink": (1, skill_blink, -16), "skill_well": (1, skill_well, -14),
        "ufo_arrive": (1, ufo_arrive, -13), "beam_warn": (1, beam_warn, -16), "beam_fire": (1, beam_fire, -12), "alien": (4, alien, -18),
        "firework": (3, firework, -13), "lamp": (2, lamp, -25), "cone": (3, cone, -14), "bush": (3, bush, -16), "stride": (3, stride, -19), "frog": (4, frog, -24), "owl": (2, owl, -23),
    }


def build():
    return levelled(table(), ("rocket", "explosion", "board_blast", "skill_quake", "skill_well", "beam_fire", "ufo_arrive", "firework"))


if __name__ == "__main__":
    from look import write_wav, report
    out = sys.argv[1]; total = 0
    for name, takes in build().items():
        x = np.concatenate([np.pad(t, (0, SR // 5)) for t in takes]); total += sum(map(len, takes)) / SR
        write_wav(f"{out}/{name}.wav", x); print(report(x, SR, name), "takes", len(takes))
    print("total %.1f s" % total)
