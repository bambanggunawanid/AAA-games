"""Title music, "Forty Minutes of Sun": E major, 75 bpm in twelve, 24 bars, a seamless loop.
Tremolo guitar tells the tune; upright bass, brushes, a soft organ and a few vibraphone notes keep it company."""
from __future__ import annotations
import sys
import numpy as np
from studio import *
from strings import *
from kit import *
from keys import organ, leslie, vibes
from score import parse, perform

BPM, BARS = 75, 24
U = 60 / BPM / 3                                # one triplet eighth
BAR = 12 * U
LEN = BARS * BAR
N = int(round(LEN * SR))

TUNE = """
 G#4~:4 F#4:2 E4:3 F#4,:1 E4:2        | C#4~:7 B3,:2 G#3,:2 A3:1          | F#4~:4 E4:2 C#4:3 E4,:1 C#4:2    | C4~:6 B3:2 A3~:3 B3:1 |
 G#4:3 A4:3 B4~!:5 C#5:1              | B4:3 G#4:3 E4~:4 F#4,:1 G#4,:1    | C#5~!:3 B4:1 A4:2 C5~:3 B4:1 A4:2 | F#4~:5 E4^:1 D#4~:4 r:1 B3,:1 |
 r:3 C#4,:1 E4:2 G#4~:5 F#4^:1        | F#4~:6 E4:2 D#4:3 C#4^:1          | B3~:7 r:1 D#4,:1 F#4:3            | E4~:8 r:1 D#4,:1 C#4,:2 |
 r:3 C#4,:1 E4:2 A4~!:5 G#4^:1        | F#4~:5 E4^:1 C4~:5 D4^:1          | B3~:6 C#4:3 E4:3                  | F#4~:7 E4^:1 D#4:3 B3,:1 |
 (G#4+B3)~:4 (F#4+A3):2 (E4+G#3):3 (F#4+A3),:1 (E4+G#3):2 | (C#4+E3)~:7 B3,:2 G#3,:2 A3:1 | (F#4+A3)~:4 (E4+G#3):2 (C#4+E3):3 (E4+G#3),:1 (C#4+E3):2 | (C4+E3)~:6 B3:2 A3~:3 B3:1 |
 G#4:2 B4:1 E5~!:6 D#5^:2 C#5:1       | D#5~:3 B4:3 G#4~:5 A4,:1          | A4~:3 G#4^:1 F#4:2 E4~:3 F#4,:3   | E4~:8 r:3 B3,:1 |"""

BASS = """
 E1:5 E1,:1 B1:4 r:1 B1,:1     | C#2:5 C#2,:1 G#1:5 G1,:1        | F#1:5 F#1,:1 C#2:4 r:1 G#1,:1  | A1:5 A1,:1 E1:5 G1,:1 |
 G#1:5 G#1,:1 B1:4 r:1 C2,:1   | C#2:5 C#2,:1 G#1:3 B1,:2 A#1,:1 | A1:5 E1,:1 A1:4 r:1 A#1,:1     | B1:5 F#1,:1 B1:4 B1,:1 G#1,:1 |
 A1:5 A1,:1 E2:4 r:1 C#2,:1    | A1:5 A1,:1 F#2:4 A1,:2          | G#1:5 G#1,:1 D#2:4 B1,:1 C2,:1 | C#2:5 C#2,:1 G#1:4 G#1,:1 G1,:1 |
 F#1:5 F#1,:1 C#2:4 r:1 D#2,:1 | D2:5 D2,:1 A1:4 D2,:1 D#2,:1    | E2:5 B1,:1 E1:5 A#1,:1         | B1:5 B1,:1 F#1:3 A1,:2 D#2,:1 |
 E2:5 E2,:1 B1:4 r:1 B1,:1     | C#2:5 C#2,:1 G#1:5 G1,:1        | F#1:5 F#1,:1 C#2:4 r:1 G#1,:1  | A1:5 A1,:1 E1:5 G1,:1 |
 G#1:5 G#1,:1 B1:4 r:1 C2,:1   | C#2:5 C#2,:1 G#1:5 G1,:1        | F#1:5 F#1,:1 B1:5 B1,:1        | E1:7 B1:3 r:1 B1,:1 |"""

# organ voicing (half bars where the harmony moves), guitar shape from the low string up
X = None
SHAPES = {
    "E9": ("G#3 B3 F#4", ["E2", "B2", "E3", "G#3", "B3", "F#4"]), "C#m7": ("G#3 B3 E4", [X, "C#3", "G#3", "B3", "E4", "G#4"]),
    "F#m9": ("A3 C#4 E4", ["F#2", X, "E3", "A3", "C#4", "G#4"]), "F#m7": ("A3 C#4 E4", ["F#2", X, "E3", "A3", "C#4", "E4"]),
    "Am6": ("A3 C4 E4 F#4", [X, "A2", "E3", "A3", "C4", "F#4"]), "A6": ("A3 C#4 E4 F#4", [X, "A2", "E3", "A3", "C#4", "F#4"]),
    "E/G#": ("G#3 B3 E4", ["G#2", X, "E3", "B3", X, "E4"]), "C#m9": ("G#3 B3 D#4", [X, "C#3", "E3", "B3", "D#4", X]),
    "Amaj7": ("G#3 C#4 E4", [X, "A2", "E3", "G#3", "C#4", "E4"]), "B9s": ("F#3 A3 C#4 E4", [X, "B2", "E3", "A3", "C#4", "F#4"]),
    "B7": ("F#3 A3 D#4", [X, "B2", "D#3", "A3", "B3", "F#4"]), "B/A": ("F#3 B3 D#4", [X, "A2", "F#3", "B3", "D#4", X]),
    "G#m7": ("F#3 B3 D#4", ["G#2", X, "F#3", "B3", "D#4", X]), "D9": ("F#3 A3 C4 E4", [X, "D3", "F#3", "C4", "E4", "A4"]),
    "E69": ("E3 G#3 C#4 F#4", ["E2", X, "E3", "G#3", "C#4", "F#4"]),
}
CHORDS = """E9 C#m7 F#m9 Am6 E/G# C#m7 A6+Am6 B9s+B7
            Amaj7 B/A G#m7 C#m7 F#m7 D9 E69 B9s+B7
            E9 C#m7 F#m9 Am6 E/G# C#m9 F#m7+B9s E69+B9s""".split()

VIBES = """
 r:12 | r:8 E5,:1 G#5,:3 | r:12 | r:8 E5,:1 F#5,:3 | r:12 | r:12 | r:12 | r:6 A4,:1 B4,:1 D#5,:4 |
 G#5:3 r:9 | r:12 | r:7 B4,:1 D#5,:1 F#5,:3 | r:8 G#5,:1 B5,:3 | A5:3 r:9 | r:12 | r:12 | r:8 A4,:1 C#5,:1 F#5,:2 |
 r:12 | r:8 E5,:1 G#5,:3 | r:12 | r:8 E5,:1 F#5,:3 | r:12 | r:12 | r:12 | r:4 C#5,:1 F#5,:1 G#5,:1 B5,:5 |"""


def chords():
    """(unit, length, name) of every chord."""
    for b, c in enumerate(CHORDS):
        h = c.split("+")
        for i, name in enumerate(h):
            yield b * 12 + i * 12 / len(h), 12 / len(h), name


def lead():
    f = Feel("lead", drift=0.010, jitter=0.005, lean=0.012, touch=0.06)
    arch = lambda u: 0.86 + 0.2 * np.sin(np.pi * ((u % 48) / 48)) + (0.05 if u >= 192 else 0)
    notes = perform(parse(TUNE, 12), U, f, 0.62, 1.0, phrase=arch, soft=0.32)
    x = around(lambda e, s: play(NECK, e, s, "tune"), notes, LEN)
    # The tremolo runs at sixteenths of the pulse and is a little deeper in the middle part.
    trem = tremolo(N, round(5.0 * LEN) / LEN, 0.62, skew=0.3)
    return amp(x, drive=1.25, bass=2, mid=-3, treble=2.5, verb=0.34, dwell=1.8, trem=trem, loud=0.24)


def rhythm():
    f = Feel("rhythm", drift=0.007, jitter=0.006, lean=0.006, touch=0.10)
    notes = []
    r = rng("rhythm")
    for u, n, name in chords():
        s = SHAPES[name][1]; have = [i for i, m in enumerate(s) if m]
        part = int(u // 96)
        if part == 1:                                                            # middle: slow strums and a brushed answer
            notes += strum(f.time(u * U), s, f.vel(0.40), n * U * 0.95, True, 0.075, seed=int(u))
            if n == 12: notes += strum(f.time((u + 9) * U), s, f.vel(0.30), 3 * U * 0.9, False, 0.05, seed=int(u) + 1)
        else:                                                                    # outside: broken chords, never twice in the same order
            top = have[1:]
            seq = [0, 2, 4, 5, 6, 8, 10] if n == 12 else [0, 2, 4]
            walk = [top[0], top[1 % len(top)], top[2 % len(top)], top[-1], top[2 % len(top)], top[1 % len(top)], top[0]]
            if r.random() < 0.4: walk[3], walk[4] = walk[4], walk[3]
            notes.append(dict(t=f.time(u * U), m=note(s[have[0]]), v=f.vel(0.34), d=n * U, s=have[0], soft=0.6))
            for q, i in zip(seq[1:], walk):
                if r.random() < 0.10: continue
                notes.append(dict(t=f.time((u + q) * U), m=note(s[i]), v=f.vel(0.33 if q % 3 else 0.40), d=(n - q) * U * 0.98, s=i, soft=0.55))
    x = around(lambda e, s: play(GUITAR, e, s, "rhythm"), notes, LEN)
    return amp(x, drive=0.8, bass=0, mid=-4, treble=4, verb=0.20, dwell=1.2, loud=0.15)


def low():
    f = Feel("bass", drift=0.006, jitter=0.004, lean=-0.002, touch=0.07)
    notes = perform(parse(BASS, 12), U, f, 0.72, 0.93, accent=lambda u: 1.0 if u % 12 == 0 else 0.9, soft=0.5, slide=0.05)
    x = around(lambda e, s: upright(e, s, "title"), notes, LEN, 4)
    x = ring_eq(x, ("hp", 34, .7), ("pk", 62, 1.0, -2), ("pk", 850, .8, 3))
    return squash(x / np.abs(x).max(), -16, 3, 0.02, 0.18, loop=True)


def keys():
    f = Feel("keys", drift=0.012, jitter=0.008, lean=0.015)
    ev = []
    held = {}
    for u, n, name in list(chords()) + [(288, 0, "end")]:                         # common notes are held over, as an organist does
        want = set() if name == "end" else {note(m) for m in SHAPES[name][0].split()}
        for m in list(held):
            if m not in want: ev.append(dict(t=held[m], d=max(0.1, u * U + f.r.normal(0.02, 0.01) - held[m]), m=m, v=1.0)); del held[m]
        for m in want:
            if m not in held: held[m] = u * U + f.r.normal(0.01, 0.008)
    x = organ(ev, LEN, bars=(5, 0, 8, 5, 1, 3, 0, 0, 1), click=0.6, soft=0.6)
    t = np.arange(N) / LEN * 24
    swell = np.interp(t, [0, 3, 4, 7, 8, 9.5, 12, 14.5, 16, 17, 20, 21.5, 23, 24], [.42, .45, .6, .7, .55, .85, .8, 1.0, .7, .5, .6, .85, .55, .42])
    return leslie(x * swell, 0.75, 1.0, 1.2)


def bells():
    f = Feel("bells", drift=0.01, jitter=0.006, lean=0.01)
    return vibes(perform(parse(VIBES, 12), U, f, 0.62, 2.2), LEN)


def drums():
    k = Kit(N, 0.5, 4600, "title"); f = Feel("drums", drift=0.006, jitter=0.004, lean=0.008, touch=0.10); r = rng("title drums")
    swirl = []
    i = 0
    for b in range(BARS):
        t0 = b * BAR; mid = 8 <= b < 16; last = b >= 16
        for q in range(4):
            back = q % 2 == 1
            swirl.append((f.time(t0 + q * 3 * U), (0.52 if back else 0.20) * r.uniform(.85, 1.12), 0.70 if back else 0.55))
            if back:
                k.hit("snare", f.time(t0 + q * 3 * U), brush_tap(f.vel(0.60 if q == 1 else 0.68), i), 0.9); i += 1
                k.hit("hat", f.time(t0 + q * 3 * U) - 0.004, hat_foot(f.vel(0.42), i), 0.55)
        for u, v, p in ((8, .24, .45), (11, .20, .5), (5, .16, .25), (2, .15, .2)):
            if r.random() < p: k.hit("snare", f.time(t0 + u * U), brush_tap(f.vel(v), i), 0.9); i += 1
        k.hit("kick", f.time(t0), kick(f.vel(0.50), i, 1.1, 1.0), 0.8); i += 1
        k.hit("kick", f.time(t0 + 6 * U), kick(f.vel(0.36), i, 1.1, 1.0), 0.8); i += 1
        if r.random() < 0.4: k.hit("kick", f.time(t0 + 5 * U), kick(f.vel(0.22), i, 1.0, 1.0), 0.8); i += 1
        if mid or last:
            for u, v in ((0, .44), (3, .52), (5, .26), (6, .42), (9, .52), (11, .28)):
                k.hit("ride", f.time(t0 + u * U), ride(f.vel(v), i, brush=0.75), 0.8 if mid else 0.65); i += 1
        if b in (7, 15, 23):                                                      # little stirrings into the next part
            for j, u in enumerate((8, 9, 10, 11) if b != 15 else (6, 7, 8, 9, 10, 11)):
                k.hit("snare", f.time(t0 + u * U), brush_tap(f.vel(0.26 + 0.07 * j), i), 0.9); i += 1
        if b in (7, 15): k.hit("crash", t0 + 9 * U, crash(0.34, i, 1.2, soft=1.0), 0.8)
        if b == 15:
            k.hit("floor", f.time(t0 + 10 * U), tom(0.35, i, 84), 0.7); k.hit("floor", f.time(t0 + 11 * U), tom(0.42, i + 1, 84), 0.7)
    k.hit("brush", 0.0, brush_swirl(N, swirl, "title"), 1.0)
    k.tone("kick", ("hp", 38, .7), ("lp", 3500, .7)); k.tone("ride", ("hp", 500, .7)); k.tone("snare", ("hp", 120, .7))
    return k.mix({"kick": -3, "snare": -2, "hat": -8, "ride": -7, "crash": -12, "brush": -6, "floor": -6})


def build(solo=None):
    parts = {"lead": (lead, -19.0, -0.12), "rhythm": (rhythm, -28.0, 0.42), "bass": (low, -22.5, 0.0), "keys": (keys, -28.0, None), "bells": (bells, -31.5, None), "drums": (drums, -25.0, None)}
    hall = plate(1.5, 5200, 0.018, "title hall"); out = np.zeros((N, 2)); stems = {}
    arc = db(np.interp(np.arange(N) / N * 24, [0, 7, 8.5, 15, 16.5, 20, 22, 23.2, 24], [0, .2, .4, .6, .8, 1.4, 1.2, 0, 0]))      # the whole band breathes
    sends = {"lead": 0.10, "rhythm": 0.13, "bass": 0.015, "keys": 0.08, "bells": 0.30, "drums": 0.05}
    for name, (fn, loud, where) in parts.items():
        if solo and name not in solo: continue
        x = level(take("title-" + name, fn), loud)
        s = pan(x, where) if where is not None else x
        stems[name] = (s + loop_conv(s, hall) * sends[name]) * arc[:, None]
        out += stems[name]
    out = squash(out, -20, 1.6, 0.03, 0.25, loop=True)
    out = ring_eq(tape(out * 1.6, 1.0) / 1.6, ("hp", 30, .7), ("ls", 180, .7, -0.5), ("pk", 2600, .5, 2.0), ("hs", 7000, .6, 1.5))
    return limit(level(out, -17.5), -1.8, 0.15, loop=True), stems


if __name__ == "__main__":
    from look import write_wav, report, sheet
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/title.wav"
    mix, stems = build()
    write_wav(out, mix)
    for k, x in stems.items():
        write_wav(out.replace(".wav", f"_{k}.wav"), x * db(6)); print(report(x, SR, k))
    print(report(mix, SR, "title"))
