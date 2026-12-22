"""Renders everything and writes the compressed files: public/assets/audio/*.ogg (Opus), *.m4a (AAC for browsers without Opus) and audio.json.

    DK_TAKES=<cache folder> /opt/blenv/bin/python art/audio/export.py <folder for the wav masters> [only-encode]

A loop file holds a little of the end before the start and a little of the start after the end, so the loop points lie inside the sound
and no encoder delay can open a seam.  A sheet of one-shots starts with a click that tells the player how late its decoder is."""
from __future__ import annotations
import json, os, subprocess, sys
import numpy as np
from look import read_wav, write_wav
from studio import SR, db, fade

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "../../public/assets/audio")
ROLL, CLICK, GAP = 0.3, 0.05, 0.12
#         name           Opus kbit/s, AAC kbit/s, AAC rate
RATES = {"ride-beat": (72, 56, 44100), "ride-guitars": (44, 30, 24000), "ride-lead": (48, 32, 24000), "title": (64, 44, 32000), "short": (64, 44, 32000), "cues": (52, 40, 44100)}


def loop(x):
    k = int(ROLL * SR)
    return np.concatenate([x[-k:], x, x[:k]])


def sheet(takes, channels):
    """All takes in a row with silence between; returns the sound and where everything is."""
    click = np.zeros(int(0.35 * SR)); click[int(CLICK * SR)] = 0.7; click[int(CLICK * SR) + 1] = -0.35
    parts, at, where = [click], len(click), {}
    for name, list_ in takes.items():
        for x in list_:
            where.setdefault(name, []).append([round(at / SR, 5), round(len(x) / SR, 5)])
            parts += [x, np.zeros((int(GAP * SR),) + x.shape[1:])]; at += len(x) + int(GAP * SR)
    if channels == 2: parts = [p if p.ndim == 2 else np.stack([p, p], 1) for p in parts]
    return np.concatenate(parts), where


def encode(wav, name):
    opus, aac, rate = RATES[name]
    run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", *a], check=True)
    run("-c:a", "libopus", "-b:a", f"{opus}k", "-vbr", "on", "-compression_level", "10", "-frame_duration", "60" if name.startswith(("ride", "title")) else "20", "-application", "audio", f"{OUT}/{name}.ogg")
    run("-ar", str(rate), "-c:a", "aac", "-b:a", f"{aac}k", "-aac_coder", "twoloop", "-movflags", "+faststart", f"{OUT}/{name}.m4a")


def main(folder, fresh=True):
    os.makedirs(OUT, exist_ok=True); os.makedirs(folder, exist_ok=True)
    meta = os.path.join(folder, "audio.json")
    if fresh:
        import cues, ride, short, title
        for k, x in ride.build().items(): write_wav(f"{folder}/ride-{k}.wav", loop(x))
        write_wav(f"{folder}/title.wav", loop(title.build()[0]))
        a, short_at = sheet({"results": [short.results()], "finish": [short.finish()], "win": [short.win()]}, 2); write_wav(f"{folder}/short.wav", a)
        b, cue_at = sheet(cues.build(), 1); write_wav(f"{folder}/cues.wav", b)
        json.dump({"click": CLICK, "cues": {"file": "cues", "takes": cue_at}, "short": {"file": "short", "takes": short_at, "downbeat": short.U},
                   "title": {"files": ["title"], "start": ROLL, "length": title.LEN, "bpm": title.BPM},
                   "ride": {"files": ["ride-beat", "ride-guitars", "ride-lead"], "rates": [48000, 24000, 24000], "start": ROLL, "length": ride.LEN, "bpm": ride.BPM}}, open(meta, "w"))
    for name in RATES: encode(f"{folder}/{name}.wav", name)
    json.dump(json.load(open(meta)), open(f"{OUT}/audio.json", "w"), separators=(",", ":"))
    total = sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT))
    for f in sorted(os.listdir(OUT)): print(f"{f:22s} {os.path.getsize(f'{OUT}/{f}') / 1000:8.1f} kB")
    print(f"together {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], "only-encode" not in sys.argv)
