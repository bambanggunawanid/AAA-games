"""Short music: the resolution under the results, the flourish at the line and the motif for a win.  All in E."""
from __future__ import annotations
import sys
import numpy as np
from studio import *
from strings import *
from kit import *
from keys import organ, leslie, vibes
from score import parse, perform

U = 0.25                                        # triplet eighth at 80 bpm
X = None


def flat(render, notes, seconds, pre=0.3):
    """A part that starts and ends: a little time before zero for early hands."""
    y = render([{**e, "t": e["t"] + pre} for e in notes], seconds + pre)
    return y[int(pre * SR):]


def combo_amp(x, trem=None, **k):
    """The amplifier of strings.py for a take that is not a loop: its spring tail must not come round to the front."""
    pad = np.zeros(4 * SR)
    return amp(np.concatenate([x, pad]), trem=None if trem is None else np.concatenate([trem, pad + 1]), **k)[: len(x)]


def results(seconds=17.0):
    """bVI, bVII, I: the ride's E minor opens into the title's E major."""
    n = int(seconds * SR)
    tune = """ G4~:4 F#4:2 E4:3 F#4,:1 E4:2 | F#4~:4 E4:2 D4:3 B3,:1 D4:2 | (G#4+B3)~:6 (F#4+A3):3 (E4+G#3):3 | (E4+G#3):2 B3,:1 E4,:1 G#4,:1 B4~,:7 |"""
    f = Feel("res lead", 0.008, 0.004, 0.010, 0.06)
    notes = perform(parse(tune, 12), U, f, 0.60, 1.05, soft=0.3) + [dict(t=-U, m=note("B3"), v=0.42, d=U, soft=0.3)]
    lead = flat(lambda e, s: play(NECK, e, s, "res"), [{**e, "t": e["t"] + U} for e in notes], seconds)
    lead = combo_amp(lead, drive=1.25, bass=2, mid=-3, treble=2.5, verb=0.36, dwell=1.9, trem=tremolo(n, 5.0, 0.55, skew=0.3), loud=0.24)
    f = Feel("res rhythm", 0.006, 0.005, 0.006, 0.08); rh = []
    for i, s in enumerate(([X, "C3", "G3", "B3", "E4", X], [X, X, "D3", "F#3", "B3", "E4"], ["E2", "B2", "E3", "G#3", "C#4", "F#4"], ["E2", "B2", "E3", "G#3", "B3", "E4"])):
        rh += strum(f.time((1 + i * 12) * U), s, .46, 11.5 * U if i < 3 else 7.0, True, .085 if i < 3 else .16, seed=i)
        if i < 2: rh += strum(f.time((1 + i * 12 + 9) * U), s, .30, 3 * U, False, .05, seed=9 + i)
    rhythm = combo_amp(flat(lambda e, s: play(GUITAR, e, s, "res2"), rh, seconds), drive=.8, bass=0, mid=-4, treble=4, verb=.2, dwell=1.2, loud=.15)
    bs = "r:1 C2:5 C2,:1 G1:5 A1,:1 D2:5 D2,:1 A1:4 D2,:1 D#2,:1 E2:5 B1,:1 E1:5 B1,:1 E1:16"
    bass = flat(lambda e, s: upright(e, s, "res"), perform(parse(bs), U, Feel("res bass", .005, .004, 0, .06), .72, .95, soft=.5), seconds)
    bass = squash(ring_eq(bass / np.abs(bass).max(), ("hp", 34, .7), ("pk", 850, .8, 3)), -16, 3, .02, .18)
    ev = [dict(t=(1 + i * 12) * U + .02, d=12 * U - .05 if i < 3 else 6.2, m=note(m), v=1.0) for i, c in enumerate(("G3 B3 E4", "F#3 B3 E4", "G#3 C#4 F#4", "G#3 B3 E4")) for m in c.split()]
    keys = organ(ev, seconds, bars=(5, 0, 8, 5, 1, 3, 0, 0, 1), click=.6, soft=.6)
    t = np.arange(n) / SR
    keys = leslie(keys * np.interp(t, [0, 3, 7, 10, 12, 14, 15.2], [.5, .7, 1, .75, .4, .13, 0]), .75, 1.0, 1.2)
    bells = vibes([dict(t=t_, m=note(m), v=.55, d=4) for t_, m in ((9.9, "E5"), (10.2, "G#5"), (12.45, "B5"), (12.72, "E6"))], seconds)
    k = Kit(n, .5, 4600, "res"); f = Feel("res drums", .005, .004, .006, .08); sw = []
    for b in range(4):
        for q in range(4):
            t0 = (1 + b * 12 + q * 3) * U
            if b == 3 and q: break
            sw.append((f.time(t0), .52 if q % 2 else .2, .7 if q % 2 else .55))
            if q % 2 and b < 3: k.hit("snare", f.time(t0), brush_tap(f.vel(.6), b * 4 + q), .9)
        if b < 3: k.hit("kick", f.time((1 + b * 12) * U), kick(.5, b, 1.1, 1.0), .8); k.hit("kick", f.time((7 + b * 12) * U), kick(.36, 9 + b, 1.1, 1.0), .8)
    k.hit("kick", 37 * U, kick(.5, 30, 1.2, 1.0), .9); k.hit("ride", 25 * U, ride(.45, 1, brush=.7), .7)
    k.hit("crash", 33 * U, crash(.42, 3, 1.3, soft=1.2), .8); k.hit("ride", 37 * U, ride(.5, 2, bell=.4, brush=.6), .8)
    b = brush_swirl(n, sw, "res"); b *= np.interp(t, [0, .2, 9.0, 10.5], [0, 1, 1, 0]); k.hit("brush", 0, b)
    drums = k.mix({"kick": -3, "snare": -2, "ride": -7, "crash": -11, "brush": -6})
    hall = plate(1.7, 5200, .018, "title hall"); out = np.zeros((n, 2))
    for x, loud, where, send in ((lead, -19, -.12, .12), (rhythm, -27, .42, .13), (bass, -22.5, 0, .015), (keys, -28, None, .08), (bells, -31, None, .3), (drums, -25.5, None, .05)):
        x = level(x, loud); x = pan(x, where) if where is not None else x
        out += x + conv(x, hall) * send
    out = squash(out, -20, 1.6, .03, .25)
    out = eq(tape(out * 1.6) / 1.6, ("hp", 30, .7), ("ls", 180, .7, -.5), ("pk", 2600, .5, 2.0), ("hs", 7000, .6, 1.5))
    return fade(limit(level(out, -17), -1.8, .15), 0.01, 3.0)


def finish(seconds=3.2):
    """A rake across open strings with the tank splashing, low tom and cymbal: it has no third, so it fits every bar of the ride."""
    n = int(seconds * SR); r = rng("finish")
    notes = strum(.02, ["B1", "E2", "B2", "E3", "F#3", "B3"], .92, 3.2, True, .15, seed=3)
    x = combo_amp(play(BARITONE, notes, seconds, "finish"), drive=1.9, bass=1, mid=-3, treble=4, verb=.62, dwell=4.2, power=1.25, trem=tremolo(n, 6.4, .35), loud=.30)
    top = combo_amp(play(NECK, [dict(t=.19, m=note("E4"), v=.8, d=3, vib=(14, 5, .3)), dict(t=.20, m=note("B4"), v=.7, d=3, vib=(14, 5, .3))], seconds, "finish2"), drive=1.4, verb=.5, dwell=3, loud=.2)
    k = Kit(n, .4, 6000, "finish")
    k.hit("floor", .165, tom(.95, 1, 80)); k.hit("kick", .165, kick(.9, 1, felt=.4)); k.hit("crash", .17, crash(.8, 5, .9)); k.hit("snare", .165, snare(.6, 2))
    out = pan(level(x, -17), -.15) + pan(level(top, -24), .25) + level(k.mix({"crash": -7, "floor": -2, "snare": -6}), -20)
    out += conv(out, plate(1.2, 5600, .02, "finish")) * .10
    return fade(limit(level(out, -15), -2, .1), .001, 1.5)


def win(seconds=3.7):
    """The motif in major, up to the high E.  It starts after the rake of finish() and is over when the results begin."""
    f = Feel("win", .003, .002, .0, .05); u = 60 / 128 / 2
    ev = perform(parse("B4:1 G#5!:2 F#5:1 E5:1 F#5:1 E5:1 B4:1 (E5+G#4)~:9"), u, f, .8, 1.0, vib=(18, 5.4, .15), at=.42)
    x = combo_amp(play(NECK, ev, seconds, "win"), drive=1.6, bass=1, mid=-1, treble=3, verb=.46, dwell=2.8, power=1.2, loud=.26)
    n = int(seconds * SR); k = Kit(n, .4, 6000, "win")
    for t, v in ((1, .8), (3, .5), (5, .6), (7, .7)): k.hit("tamb", .42 + t * u, tambourine(v, t))
    k.hit("crash", .42 + 8 * u, crash(.6, 9, .8)); k.hit("kick", .42 + 8 * u, kick(.8, 4)); k.hit("kick", .42 + u, kick(.7, 5)); k.hit("snare", .42 + 5 * u, snare(.6, 7))
    low = bass_amp(play(BASS, perform(parse("r:1 E2:2 r:2 B1:1 D#2:2 E1:7"), u, f, .8, .9, at=.42), seconds, "win"), 1.5)
    out = pan(level(x, -17), .1) + pan(level(low, -21), 0) + level(k.mix({"crash": -8, "tamb": -4}), -23)
    out += conv(out, plate(1.2, 5600, .02, "win")) * .12
    return fade(limit(level(out, -15), -2, .1), .001, 1.0)


if __name__ == "__main__":
    from look import write_wav, report
    out = sys.argv[1]
    for fn in (results, finish, win):
        x = fn(); write_wav(f"{out}/{fn.__name__}.wav", x); print(report(x, SR, fn.__name__))
