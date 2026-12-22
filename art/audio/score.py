"""A small notation for parts and the way people play them.

    "B3:1 | G#4~:4 F#4:2 (E4+G#3):3 r:2 | ..."      pitch:length in units, r = rest, | = bar line (checked)
marks after the pitch: ~ vibrato   / slide in from the note before   ! accent   ' short   , soft   ^ hammered (no new pick)   x muted"""
from __future__ import annotations
import re
from studio import note, Feel, rng


def parse(text, bar=None, start=0.0):
    """List of dicts u (unit), n (length), m (midi list), marks."""
    out, u, since = [], start, start
    for tok in text.replace("|", " | ").split():
        if tok == "|":
            if bar and abs((u - since) % bar) > 1e-6:
                raise ValueError(f"bar before unit {u} has {u - since} units: {text[:60]}")
            since = u
            continue
        head, n = tok.rsplit(":", 1); n = float(n)
        if head != "r":
            marks = "".join(c for c in head if c in "~/!',^x")
            names = re.sub(r"[~/!',^x()]", "", head).split("+")
            out.append(dict(u=u, n=n, m=[note(a) for a in names], marks=marks))
        u += n
    return out


def perform(part, unit, feel: Feel, base=0.7, legato=0.96, at=0.0, vib=(13, 4.7, 0.28), accent=None, phrase=None, slide=0.07, swing=0.0, **extra):
    """Turns a part into played notes: seconds, dynamics, vibrato.  accent(u) and phrase(u) scale the touch by position."""
    out = []
    for e in part:
        u = e["u"]
        sw = swing * unit if swing and (u % 2) >= 1 else 0.0
        t = feel.time(at + u * unit) + sw
        v = base * (accent(u) if accent else 1) * (phrase(u) if phrase else 1)
        k = e["marks"]
        v *= (1.22 if "!" in k else 1) * (0.68 if "," in k else 1)
        d = e["n"] * unit * (0.5 if "'" in k else legato)
        for j, m in enumerate(e["m"]):
            q = dict(t=t + j * 0.006, m=m, v=0.0 if "^" in k else feel.vel(v) * (1 if j == 0 else 0.8), d=d, **extra)
            if "~" in k:
                q["vib"] = (vib[0] * feel.r.uniform(0.8, 1.2), vib[1] * feel.r.uniform(0.95, 1.05), vib[2] * feel.r.uniform(0.8, 1.3))
            if "/" in k or "^" in k:
                q["slide"] = slide if "/" in k else 0.012
            if "x" in k:
                q["mute"] = 0.85
            out.append(q)
    return out


def clashes(tracks, unit_from=0.5):
    """Semitones and minor ninths between notes that sound together: tracks = {name: [(start, end, midi), ...]}, in units."""
    flat = [(a, b, m, k) for k, v in tracks.items() for a, b, m in v]
    out = []
    for i, (a, b, m, k) in enumerate(flat):
        for c, d, q, l in flat[i + 1:]:
            lap = min(b, d) - max(a, c)
            if lap >= unit_from and abs(m - q) in (1, 13) and (k != l or abs(m - q) == 1):
                out.append((max(a, c), round(lap, 2), k, m, l, q))
    return sorted(out)
