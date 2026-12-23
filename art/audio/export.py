"""Renders everything and writes the compressed files: public/assets/audio/*.ogg (Opus), *.mp3 (for browsers that read no Opus) and audio.json.

    DK_TAKES=<cache folder> /opt/blenv/bin/python art/audio/export.py <folder for the wav masters> [ride title short cues fight hums encode]

Without names everything is made; with names only these are made, and with "encode" their files are written too.  DK_TAKES keeps the single recordings, so that a new mix takes seconds and not minutes.

Every file starts with a click that tells the player how late its decoder is, so three stems stay together in every browser.
After it a loop file holds a little of its end before the start and a little of its start after the end: the loop points lie inside the sound."""
from __future__ import annotations
import json, os, subprocess, sys
import numpy as np
from look import read_wav, write_wav
from studio import SR

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "../../public/assets/audio")
CLICK, LEAD, ROLL, GAP = 0.05, 0.2, 0.3, 0.12
START = LEAD + ROLL
#         name           Opus kbit/s, MP3 kbit/s, MP3 rate
RATES = {"ride-beat": (62, 44, 24000), "ride-guitars": (36, 29, 16000), "ride-lead": (38, 27, 16000), "title": (56, 41, 24000), "short": (56, 41, 24000), "cues": (46, 32, 32000), "fight": (46, 34, 32000), "hums": (44, 34, 24000)}


def click(seconds):
    """Silence with one round pulse in it: narrow enough to find, dull enough to survive 24 kHz."""
    x = np.zeros(int(seconds * SR)); at = int(CLICK * SR); x[at - 7:at + 8] = 0.7 * np.hanning(17)[1:-1]
    return x


def loop(x):
    k = int(ROLL * SR); c = click(LEAD)
    return np.concatenate([np.stack([c, c], 1), x[-k:], x, x[:k]])


def sheet(takes, channels):
    """All takes in a row with silence between; returns the sound and where everything is."""
    parts, where = [click(0.35)], {}; at = len(parts[0])
    for name, list_ in takes.items():
        for x in list_:
            where.setdefault(name, []).append([round(at / SR, 5), round(len(x) / SR, 5)])
            parts += [x, np.zeros((int(GAP * SR),) + x.shape[1:])]; at += len(x) + int(GAP * SR)
    if channels == 2: parts = [p if p.ndim == 2 else np.stack([p, p], 1) for p in parts]
    return np.concatenate(parts), where


def encode(wav, name):
    opus, mp3, rate = RATES[name]; narrow = rate == 16000                  # the tone of a guitar amplifier ends at 6 kHz
    run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", *a], check=True)
    run("-c:a", "libopus", "-b:a", f"{opus}k", "-vbr", "on", "-compression_level", "10", "-frame_duration", "60" if name.startswith(("ride", "title")) else "20", "-application", "audio", *(("-cutoff", "12000") if narrow else ()), f"{OUT}/{name}.ogg")
    run("-ar", str(rate), "-c:a", "libmp3lame", "-abr", "1", "-b:a", f"{mp3}k", "-compression_level", "0", "-id3v2_version", "0", f"{OUT}/{name}.mp3")


STAGES = {}


def stage(fn):
    STAGES[fn.__name__] = fn
    return fn


@stage
def ride(folder):
    import ride as m
    for k, x in m.build().items(): write_wav(f"{folder}/ride-{k}.wav", loop(x))
    return {"files": ["ride-beat", "ride-guitars", "ride-lead"], "rates": [48000, 24000, 24000], "start": START, "length": m.LEN, "bpm": m.BPM}


@stage
def title(folder):
    import title as m
    write_wav(f"{folder}/title.wav", loop(m.build()[0]))
    return {"files": ["title"], "rates": [32000], "start": START, "length": m.LEN, "bpm": m.BPM}


@stage
def short(folder):
    import short as m
    x, takes = sheet({"results": [m.results()], "finish": [m.finish()], "win": [m.win()]}, 2)
    write_wav(f"{folder}/short.wav", x)
    return {"file": "short", "takes": takes, "downbeat": m.U}


@stage
def cues(folder):
    import cues as m
    x, takes = sheet(m.build(), 1)
    write_wav(f"{folder}/cues.wav", x)
    return {"file": "cues", "takes": takes}


@stage
def fight(folder):
    import fight as m
    x, takes = sheet(m.build(), 1)
    write_wav(f"{folder}/fight.wav", x)
    return {"file": "fight", "takes": takes, "rate": 32000}


@stage
def hums(folder):
    """Every loop with a little of its end in front and of its start behind; the noted place is the loop itself."""
    import hums as m
    k = int(ROLL * SR); x, takes = sheet({n: [np.concatenate([y[-k:], y, y[:k]])] for n, (y,) in m.build().items()}, 1)
    write_wav(f"{folder}/hums.wav", x)
    return {"file": "hums", "takes": {n: [[round(at + ROLL, 5), round(len_ - 2 * ROLL, 5)]] for n, ((at, len_),) in takes.items()}, "rate": 24000}


def main(folder, wanted):
    os.makedirs(OUT, exist_ok=True); os.makedirs(folder, exist_ok=True)
    note = lambda k: os.path.join(folder, k + ".json")
    for k in wanted or STAGES:
        if k in STAGES:
            with open(note(k), "w") as f: json.dump(STAGES[k](folder), f)
    if wanted and "encode" not in wanted: return
    fresh = [k for k in wanted if k in STAGES] or list(STAGES)                 # what is not made anew keeps its files and its entry
    for name in RATES:
        if name.split("-")[0] in fresh: encode(f"{folder}/{name}.wav", name)
    index = f"{OUT}/audio.json"; old = json.load(open(index)) if len(fresh) < len(STAGES) else {}
    with open(index, "w") as f: json.dump({**old, "click": CLICK, **{k: json.load(open(note(k))) for k in fresh}}, f, separators=(",", ":"))
    files = sorted(os.listdir(OUT)); total = sum(os.path.getsize(f"{OUT}/{f}") for f in files)
    for f in files: print(f"{f:22s} {os.path.getsize(f'{OUT}/{f}') / 1000:8.1f} kB")
    print(f"together {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
