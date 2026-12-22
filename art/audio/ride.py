"""Ride music, "Long Shadow": E dorian, 128 bpm, 48 bars, a seamless loop in three stems that work in any combination.

  beat     drums, percussion and electric bass
  guitars  baritone surf riff and a chopping rhythm guitar
  lead     the title tune in minor on a wet guitar, transistor organ, string machine"""
from __future__ import annotations
import sys
import numpy as np
from studio import *
from strings import *
from kit import *
from keys import combo, ensemble
from score import parse, perform

BPM, BARS = 128, 48
U = 60 / BPM / 4                                # one sixteenth
BAR = 16 * U
LEN = BARS * BAR
N = int(round(LEN * SR))

#        A 1-8, 9-16                                B 17-24                          A" 25-32                   B" 33-40                              C 41-48
CHORDS = ("Em Em A A Em Em A B7+ " * 2 + "C D Em G C D A5 A5 " + "Em Em G A5 " * 2 + "C D Em G C D A5 Bs/B7 " + "Em A Em A C D Bs B7").split()

RIFF = """ G3:3 F#3:3 E3:2 D3:2 E3~:4 B2:2 | G3:3 F#3:3 E3:2 G3:2 A3:2 B3:2 E3:2 | C#4:3 B3:3 A3:2 G3:2 A3~:4 E3:2 | C#4:3 B3:3 A3:2 G3:2 F#3:2 E3:2 D3:2 |
 G3:3 F#3:3 E3:2 D3:2 E3~:4 B2:2 | G3:3 F#3:3 E3:2 G3:2 A3:2 B3:2 E3:2 | C#4:3 B3:3 A3:2 G3:2 A3~:4 F#3:2 | D4!:4 B3:2 A3:2 F#3:3 D#3:3 B2:2 |"""
COUNTER = """ C3~:8 G3:4 E3:4 | D3~:8 A3:4 F#3:4 | E3~:8 B3:4 G3:4 | G2~:6 B2:2 D3:4 G3:4 | C3~:8 G3:4 E3:4 | D3~:8 A3:4 F#3:4 | A2~:6 C#3:2 E3:4 A3:4 | """
BARITONE_PART = RIFF + RIFF + COUNTER + """ A3~:8 G3:3 F#3:3 B2:2 |
 G3~:12 F#3:2 E3:2 | B2~:14 B2,:2 | D3~:10 B2:2 D3:2 E3:2 | E3~:8 D3:4 C#3:2 B2:2 | G3!:3 F#3:3 E3:2 D3:2 E3~:4 B2:2 | G3:3 F#3:3 E3:2 G3:2 F#3:2 E3:2 D3:2 |
 B3:3 A3:3 G3:2 F#3:2 G3~:4 D3:2 | C#4:3 B3:3 A3:2 B3:2 B3:2 C#4:2 D#4:2 |""" + COUNTER + """ E3~:8 D#3:4 B2:2 B2:2 |
 G3!:3 F#3:3 E3:2 D3:2 E3~:4 E3:2 | C#4:3 B3:3 A3:2 G3:2 A3~:4 B2:2 | G3:3 F#3:3 E3:2 G3:2 A3:2 B3:2 E3:2 | C#4:3 B3:3 A3:2 G3:2 F#3:2 E3:2 D3:2 |
 C3:3 E3:3 G3:2 E3:2 G3:2 C4:4 | D3:3 F#3:3 A3:2 F#3:2 A3:2 D4:4 | E3!:3 F#3:3 A3:2 B3~:8 | D#3!:4 r:10 B2:2 |"""

E1_, E2_ = "E1!:3 E1:3 E2:2 D2:2 B1:4 D2,:2 |", "E1!:3 E1:3 G1:2 A1:2 B1:2 D2:2 E2:2 |"
A1_, A2_ = "A1!:3 A1:3 A2:2 G2:2 E2:4 G1,:1 G#1,:1 |", "A1!:3 A1:3 C#2:2 E2:2 F#2:2 E2:2 D2:2 |"
EIGHTS = lambda *n: " ".join(("%s!:2" if i % 4 == 0 else "%s':2" if i % 2 else "%s:2") % m for i, m in enumerate(n)) + " |"
CHORUS = (EIGHTS(*"C2 C2 C2 C2 C2 C2 E2 C#2".split()) + EIGHTS(*"D2 D2 D2 D2 D2 D2 F#2 D#2".split()) + EIGHTS(*"E2 E2 E2 E2 E2 E2 D2 B1".split())
          + EIGHTS(*"G1 G1 G1 G1 G1 G1 B1 B1".split()) + EIGHTS(*"C2 C2 C2 C2 C2 C2 E2 C#2".split()) + EIGHTS(*"D2 D2 D2 D2 D2 D2 C#2 B1".split()) + EIGHTS(*"A1 A1 A1 A1 A1 A1 C#2 E2".split()))
VERSE = E1_ + E2_ + A1_ + A2_ + E1_ + E2_ + A1_
BASS_PART = (VERSE + "B1!:3 B1:3 D#2:2 F#2:2 A2:2 F#2:2 D#2:2 |") * 2 + CHORUS + EIGHTS(*"A1 A1 A1 A1 A2 G2 F#2 D#2".split()) + """
 E1!~:12 D2,:2 D#2,:2 | E1~:10 E2:2 D2:2 B1:2 | G1~:12 B1:2 D2:2 | A1~:10 G1:2 F#1:4 |""" + EIGHTS(*["E1"] * 8) + EIGHTS(*"E1 E1 E1 E1 E1 E1 G1 F#1".split()) \
    + EIGHTS(*"G1 G1 G1 G1 G1 G1 B1 G#1".split()) + EIGHTS(*"A1 A1 A1 A1 A1 A1 B1 B1".split()) + CHORUS + EIGHTS(*"B1 B1 B1 B1 B1 B1 A1 F#1".split()) + E1_ + A1_ + E2_ + A2_ + """
 C2!:3 C2:3 C2:2 E2:2 G2:2 E2:2 C#2:2 | D2!:3 D2:3 D2:2 F#2:2 A2:2 F#2:2 C2:2 | B1!:3 B1:3 B1:2 E2:2 F#2:4 A1:2 | B1!:3 r:9 F#1:2 D#2,:2 |"""

TUNE = """ G5:6 F#5:2 E5:4 F#5:2 E5:2 | D5~:10 A4:2 B4:2 D5:2 | E5:6 D5:2 B4:4 D5:2 B4:2 | B4~:10 r:4 B4:2 | G5:6 F#5:2 E5:4 F#5:2 G5:2 | A5~!:8 F#5:4 D5:4 | """
LEAD_PART = "r:16 | " * 7 + "r:16 | " + """ r:16 | r:8 E5:2 D5:2 B4~:4 | r:16 | r:8 E5,:2 G5:2 E5~:4 | r:16 | r:6 B4:2 D5:2 E5~:6 | r:16 | r:12 r:2 B4:2 |""" \
    + TUNE + "E5~:8 F#5:2 E5:2 C#5:4 | E5~:8 C#5,:2 B4,:2 A4,:2 G4,:2 |" + "r:16 | " * 2 + "r:8 B4,:2 D5,:2 G5~:4 | E5~:12 r:4 |" + "r:16 | " * 3 + "r:14 B4:2 |" \
    + TUNE + "E5~:8 F#5:2 E5:2 C#5:4 | E5:6 F#5:2 D#5~:6 B4:2 |" \
    + """ G4!:3 F#4:3 E4:2 D4:2 E4~:4 E4:2 | C#5:3 B4:3 A4:2 G4:2 A4~:4 B3:2 | G4:3 F#4:3 E4:2 G4:2 A4:2 B4:2 E4:2 | C#5:3 B4:3 A4:2 G4:2 A4:2 B4:2 D5:2 |
 E5!:6 D5:2 E5:4 G5:4 | F#5!:6 E5:2 F#5:4 A5:4 | F#5~!:8 E5~:8 | D#5!:4 r:12 |"""
SECOND = {"G5": "B4", "F#5": "A4", "E5": "G4", "D5": "F#4", "A5": "D5", "B4": "G4", "A4": "F#4", "C#5": "A4", "D#5": "A4"}          # the voice under the tune

X = None
SHAPES = {"Em": "B3 D4 G4 B4", "A": "A3 C#4 G4 B4", "B7+": "A3 D#4 F#4 D5", "C": "G3 C4 E4 B4", "D": "A3 D4 F#4 A4", "G": "G3 D4 G4 B4", "A5": "A3 E4 A4 C#5", "Bs": "A3 E4 F#4 B4", "B7": "A3 D#4 F#4 B4"}
KEYS = {"Em": "G4 B4 D5", "A": "G4 A4 C#5", "B7+": "F#4 A4 D5", "C": "G4 B4 E5", "D": "F#4 A4 D5", "G": "G4 B4 D5", "A5": "E4 A4 C#5", "Bs": "F#4 A4 E5", "B7": "F#4 A4 D#5"}
PADS = {"Em": "E3 B3 G4", "A": "E3 A3 G4", "B7+": "D#3 B3 F#4", "C": "E3 G3 C4 G4", "D": "F#3 A3 D4 A4", "G": "D3 G3 B3 G4", "A5": "E3 A3 C#4 A4", "Bs": "E3 A3 B3 F#4", "B7": "D#3 A3 B3 F#4"}


def chords():
    """(unit, length, name) of every chord."""
    for b, c in enumerate(CHORDS):
        h = c.split("/")
        for i, name in enumerate(h):
            yield b * 16 + i * 16 // len(h), 16 // len(h), name


section = lambda b: "A" if b < 8 else "A2" if b < 16 else "B" if b < 24 else "D" if b < 32 else "B2" if b < 40 else "C"


def double(part, bars, every=1.0, least=2):
    """Picks long notes again and again: every 1 = sixteenths, 2/3 = sextuplets."""
    out = []
    for e in part:
        if int(e["u"] // 16) not in bars or e["n"] < least:
            out.append(e); continue
        k = int(round(e["n"] / every))
        for i in range(k):
            out.append({**e, "u": e["u"] + i * every, "n": every, "marks": "!" if i == 0 else "" if i % 2 == 0 else ","})
    return out


# ---------------------------------------------------------------- beat
def drums():
    k = Kit(N, 0.38, 6000, "ride"); f = Feel("ride drums", drift=0.0035, jitter=0.0022, lean=0.0, touch=0.07); r = rng("ride drums")
    c = [0]

    def hit(name, u, make, v, gain=1.0, **kw):
        c[0] += 1
        k.hit(name, f.time(u * U), make(f.vel(v), c[0], **kw), gain)

    for b in range(BARS):
        o, s = b * 16, section(b); fill = b % 8 == 7
        beats = 8 if fill else 16
        if s in ("A", "A2", "C"):
            for u, v in ((0, .95), (6, .72), (8, .86), (10, .55)):
                if u < beats and not (u == 10 and r.random() < .35): hit("kick", o + u, kick, v, felt=.4)
            for u, v in ((4, .92), (12, .95)):
                if u < beats: hit("snare", o + u, snare, v, rim=.25 if r.random() < .3 else 0)
            for u, v, p in ((7, .22, .8), (9, .26, .75), (15, .24, .7), (2, .15, .25)):
                if u < beats and r.random() < p: hit("snare", o + u, snare, v)
            for u in range(0, beats, 2):
                loose = 0.55 if (u == 14 and b % 2 == 1) else 0.10 if s != "C" else 0.35
                hit("hat", o + u, hat, (.62 if u % 4 == 2 else .46) * (1.12 if s == "C" else 1), open_=loose)
                if s != "A" and u % 4 != 2 and r.random() < .5: hit("hat", o + u + 1, hat, .22)
            for u in range(beats):
                if s != "A" or b >= 4: hit("shaker", o + u, shaker, (.55, .24, .40, .27)[u % 4], back=u % 2 == 1)
        elif s in ("B", "B2"):
            for u, v in ((0, .97), (8, .84), (10, .78)):
                if u < beats: hit("kick", o + u, kick, v, felt=.4)
            for u, v in ((4, .92), (6, .74), (12, .97)):
                if u < beats: hit("snare", o + u, snare, v)
            for u, v in ((3, .16), (15, .28)):
                if u < beats and r.random() < .6: hit("snare", o + u, snare, v)
            for u in range(0, beats, 2):
                hit("ride", o + u, ride, .74 if u % 4 == 0 else .50, bell=.9 if u % 4 == 0 and s == "B2" else .25 if u % 8 == 0 else 0)
            for u, v in ((4, .8), (12, .85)):
                if u < beats: hit("tamb", o + u, tambourine, v)
            for u in range(0, beats, 2):
                if u % 8 != 4: hit("tamb", o + u, tambourine, .30, shake=True)
        else:                                                                     # breakdown: skins and hands, then the snare wakes up
            grow = (b - 24) / 7
            for u, v in ((0, .85), (3, .5), (6, .62), (8, .72), (11, .5), (14, .6)):
                if u < beats: hit("floor", o + u, tom, v * (.8 + .25 * grow), f=78)
            for u, v in ((4, .5), (12, .55), (15, .3)):
                if u < beats and b % 2: hit("tom2", o + u, tom, v * (.8 + .3 * grow), f=122)
            hit("kick", o, kick, .8, felt=.8)
            if b >= 28:
                for u in (4, 8, 12):
                    if u < beats: hit("kick", o + u, kick, .7, felt=.6)
            for u in (4, 12):
                if u < beats: hit("hat", o + u, hat_foot, .7)
                if u < beats: hit("snare", o + u, snare, .30 + .35 * grow, wires=.3, rim=1.0, ring=.5)
            for u in range(beats): hit("shaker", o + u, shaker, (.5, .22, .38, .25)[u % 4], back=u % 2 == 1)
        if fill:
            which = b // 8
            if which in (0, 2):
                seq = [("snare", 8, .7), ("snare", 9, .35), ("snare", 10, .8), ("tom1", 11, .7), ("tom1", 12, .8), ("tom2", 13, .75), ("floor", 14, .9), ("floor", 15, .8)]
            elif which == 1:
                seq = [("snare", 8, .8), ("snare", 10, .8), ("snare", 11, .5), ("snare", 12, .9), ("tom1", 13, .8), ("tom2", 14, .85), ("floor", 15, .9)]
            elif which == 3:
                seq = [("snare", u, .28 + .62 * (u - 8) / 7.5) for u in range(8, 16)] + [("floor", u, .5 + .4 * (u - 8) / 8) for u in range(8, 16, 2)]
            elif which == 4:
                seq = [("snare", 8, .85), ("tom1", 9, .7), ("tom1", 10, .75), ("snare", 11, .8), ("tom2", 12, .8), ("tom2", 13, .7), ("floor", 14, .9), ("floor", 15, .9)]
            else:                                                                 # the last bar: the band stops, the drums talk
                seq = [("snare", 0, .95), ("snare", 3, .4), ("snare", 4, .85), ("snare", 5, .4), ("snare", 6, .6), ("snare", 7, .85), ("tom1", 8, .85), ("tom1", 9, .7), ("snare", 10, .85),
                       ("tom2", 11, .8), ("tom2", 12, .8), ("floor", 13, .85), ("floor", 14, .95), ("floor", 15, .85)]
            for name, u, v in seq:
                if name == "snare": hit("snare", o + u, snare, v)
                else: hit(name, o + u, tom, v, f={"tom1": 158, "tom2": 122, "floor": 80}[name])
            hit("kick", o + 8, kick, .8, felt=.4); hit("kick", o + 14, kick, .75, felt=.4)
        if b in (8, 16, 32, 40, 44) or b == 0: hit("crash", o, crash, .85 if b else .7)
        if b in (20, 36): hit("crash2", o, crash, .7, long=.8)
        if b == 24: hit("crash2", o, crash, .55, long=1.3)
        if b == 31: hit("crash", o + 1, crash, .42, long=1.1, soft=1.6)
    k.tone("kick", ("hp", 40, .7), ("pk", 60, 1.0, 1.5), ("pk", 320, .8, -4), ("pk", 3000, .8, 4)); k.tone("snare", ("hp", 110, .7), ("pk", 200, 1.0, 2))
    k.tone("ride", ("hp", 600, .7)); k.tone("hat", ("hp", 700, .7)); k.tone("shaker", ("hp", 2500, .7))
    dry = k.mix({"kick": 0, "snare": -2.5, "hat": -11, "ride": -5, "crash": -9, "crash2": -9, "floor": -4, "tom1": -5, "tom2": -5, "tamb": -8, "shaker": -15}, wet=0.85)
    crush = squash(dry * 2.0, -22, 5, 0.004, 0.09, loop=True)                      # parallel compression brings the room up
    return tape(dry + crush * 0.42, 1.0)


def bass():
    f = Feel("ride bass", drift=0.003, jitter=0.0022, lean=-0.001, touch=0.06)
    quiet = lambda u: (.72 + .28 * np.clip((u - 24 * 16) / (8 * 16), 0, 1)) if 24 * 16 <= u < 32 * 16 else 1.0
    notes = perform(parse(BASS_PART, 16), U, f, 0.80, 0.90, phrase=quiet, soft=0.25, slide=0.03)
    x = around(lambda e, s: play(BASS, e, s, "ride"), notes, LEN, 3)
    y = bass_amp(x, 1.5, 0.62)
    return squash(y / np.abs(y).max(), -15, 4, 0.008, 0.10, loop=True)


# ---------------------------------------------------------------- guitars
def baritone():
    f = Feel("baritone", drift=0.0035, jitter=0.0028, lean=0.002, touch=0.07)
    part = double(parse(BARITONE_PART, 16), set(range(8, 15)) | set(range(40, 44)) | {28, 29, 30, 31})
    part.append(dict(u=-2, n=2, m=[note("B2")], marks=""))
    notes = perform(part, U, f, 0.78, 0.94, vib=(16, 5.2, 0.12), slide=0.05)
    for e in notes: e["at"] = 0.062
    x = around(lambda e, s: play(BARITONE, e, s, "riff"), notes, LEN, 4)
    return amp(x, drive=1.7, bass=1, mid=-3, treble=4, verb=0.36, dwell=3.2, power=1.25, loud=0.26)


def chops():
    f = Feel("chops", drift=0.0035, jitter=0.003, lean=0.003, touch=0.10); r = rng("chops"); notes = []; i = 0
    names = {}
    for u, n, name in chords():
        for k in range(u, u + n): names[k] = name
    for b in range(BARS):
        o, s = b * 16, section(b)
        if s in ("A", "A2", "C"):
            if b == 47: pat = [(0, "ring", .8)]
            else: pat = [(4, "stab", .72), (12, "stab", .76), (2, "mute", .30), (6, "mute", .36), (7, "mute", .24), (10, "mute", .32), (14, "mute", .36), (15, "mute", .22)]
        elif s in ("B", "B2"):
            pat = [(0, "ring", .66), (4, "stab", .72), (6, "ring", .50), (8, "stab", .52), (10, "ring", .56), (12, "stab", .78), (14, "ring", .50), (3, "mute", .24), (11, "mute", .22)]
        else:
            pat = [(0, "long", .60)] if b < 28 else [(0, "long", .56), (8, "mute", .30), (10, "mute", .32), (12, "stab", .5), (14, "mute", .36)]
        for u, how, v in sorted(pat):
            i += 1
            shape_ = [X, X] + SHAPES[names[o + u]].split()
            down = u % 4 == 0
            d = {"stab": 1.3, "mute": 0.5, "ring": 1.9, "long": 15}[how] * U
            notes += strum(f.time((o + u) * U), shape_, f.vel(v), d, down, 0.055 if how == "long" else 0.013, seed=i, **({"mute": .93} if how == "mute" else {}))
    x = around(lambda e, s: play(GUITAR, e, s, "chops"), notes, LEN, 4)
    return amp(ring_eq(x, ("hp", 180, .7)), drive=1.1, bass=-3, mid=-3, treble=5, verb=0.22, dwell=2.0, loud=0.20)


# ---------------------------------------------------------------- lead and pads
def lead():
    f = Feel("ride lead", drift=0.005, jitter=0.0032, lean=0.004, touch=0.07)
    names = "C C# D D# E F F# G G# A A# B".split()
    part = parse(LEAD_PART, 16)
    second = {note(k): note(v) for k, v in SECOND.items()}
    fast = double(part, set(range(32, 40)) | {44, 45, 46}, 2 / 3, 4)               # second chorus and coda: tremolo picking on the long notes
    notes = perform(fast, U, f, 0.74, 0.97, vib=(22, 5.6, 0.10), slide=0.06, soft=0.1)
    under = [{**e, "m": [second[e["m"][0]]]} for e in fast if 32 <= e["u"] // 16 < 40 and e["m"][0] in second]
    notes += perform(under, U, f, 0.50, 0.97, vib=(18, 5.4, 0.12), slide=0.06, soft=0.2)
    x = around(lambda e, s: play(NECK, e, s, "lead"), notes, LEN)
    return amp(x, drive=1.6, bass=1, mid=-1, treble=3, verb=0.42, dwell=2.6, power=1.2, loud=0.26)


def stabs():
    f = Feel("stabs", drift=0.004, jitter=0.003, lean=0.004, touch=0.08); ev = []
    names = {}
    for u, n, name in chords():
        for k in range(u, u + n): names[k] = name
    for b in range(BARS):
        o, s = b * 16, section(b)
        if s == "A": pat = [(6, 1.2, .55), (14, 1.4, .6)] if b % 2 else [(14, 1.4, .5)]
        elif s == "A2": pat = [(3, 1.0, .45), (6, 1.3, .6), (14, 1.5, .62)]
        elif s in ("B", "B2"): pat = [(u, 1.5, .5 if u % 4 else .38) for u in range(0, 16, 2)]
        elif s == "D": pat = [(6, 1.2, .4), (14, 1.2, .4)] if b >= 28 else []
        else: pat = [(3, 1.0, .5), (6, 1.3, .62), (11, 1.0, .5), (14, 1.5, .62)] if b < 47 else [(0, 3.5, .7)]
        for u, d, v in pat:
            t, w = f.time((o + u) * U), f.vel(v)
            for m in KEYS[names[(o + u + (1 if u == 14 else 0)) % 768]].split():
                ev.append(dict(t=t + f.r.normal(0, .002), d=d * U, m=note(m), v=w))
    x = combo(ev, LEN, bright=0.75)
    return loop_conv(tube(ring_eq(x, ("hp", 300, .7)) * 3, 1.4) / 3, CAB_OPEN)


def pads():
    ev = []
    for u, n, name in chords():
        s = section(u // 16)
        v = {"A": .30, "A2": .42, "B": .95, "D": .60, "B2": 1.0, "C": .72}[s]
        if u // 16 == 47: n = 5
        for m in PADS[name].split(): ev.append(dict(t=u * U, d=n * U, m=note(m), v=v))
    return ensemble(ev, LEN, 2300)


STEMS = {"beat": {"drums": (drums, -17.5, None, .02), "bass": (bass, -19.5, 0.0, 0.0)},
         "guitars": {"baritone": (baritone, -20.0, -0.22, .06), "chops": (chops, -27.5, 0.52, .06)},
         "lead": {"lead": (lead, -19.0, 0.12, .10), "stabs": (stabs, -29.0, -0.5, .10), "pads": (pads, -29.5, None, .08)}}


# What the engineer turns on the desk: the bass gets its growl, so that it is still there on a small speaker.
TONE = {"bass": (("pk", 95, .8, -1.5), ("pk", 760, .6, 6), ("pk", 1900, .6, 8), ("lp", 5000, .7)), "drums": (("pk", 190, .8, -1.5), ("hs", 3000, .6, 1.5)), "baritone": (("pk", 260, .8, -1.5),),
        "lead": (("pk", 1600, .7, 1.5), ("hs", 3000, .7, 2)), "chops": (("hs", 2500, .7, 2),)}


def build():
    hall = plate(1.15, 5600, 0.02, "ride hall"); out = {}
    for stem, parts in STEMS.items():
        out[stem] = np.zeros((N, 2))
        for name, (fn, loud, where, send) in parts.items():
            x = level(ring_eq(take("ride-" + name, fn), *TONE.get(name, ())), loud)
            x = pan(x, where) if where is not None else x
            out[stem] += x + (loop_conv(x, hall) * send if send else 0)
    out["beat"] = squash(out["beat"], -16, 2, 0.012, 0.12, loop=True)
    total = sum(out.values())
    lift = db(-15.5 - lufs_(total)); ear = lambda x: ring_eq(x * lift, ("hp", 30, .7), ("ls", 120, .7, -0.5), ("pk", 2800, .5, 1.0), ("hs", 8000, .6, 1.0))
    out = {k: ear(x) for k, x in out.items()}
    total = sum(out.values())
    held = limit(total, -1.5, 0.08, loop=True)                                   # one gain curve for all stems: together they are the finished mix
    peak = np.abs(total).max(1) > 1e-5
    g = np.ones(N); g[peak] = (np.abs(held).max(1)[peak] / np.abs(total).max(1)[peak])
    return {k: x * g[:, None] for k, x in out.items()}


def lufs_(x):
    from look import lufs
    return lufs(x, SR)


if __name__ == "__main__":
    from look import write_wav, report
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ride.wav"
    if "only" in sys.argv:
        name = sys.argv[sys.argv.index("only") + 1]
        fn = next(p[name][0] for p in STEMS.values() if name in p)
        x = take("ride-" + name, fn); print(report(x, SR, name)); sys.exit()
    stems = build()
    for k, x in stems.items():
        write_wav(out.replace(".wav", f"_{k}.wav"), x); print(report(x, SR, k))
    write_wav(out, sum(stems.values())); print(report(sum(stems.values()), SR, "ride"))
