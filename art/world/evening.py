"""The baked light of the land for the height of the sun that src/engine/evening.ts names.

    python art/world/evening.py [folder]        writes sunvis.png and light.png, by default straight to public/assets/world

sunvis.png: which ground the sun reaches past hills and houses; the height of the sun stands in it as text ("sunHeight"), tests/engine/evening.test.ts compares it with
the engine.  light.png: the shade that crowns throw where the engine draws no shadows of its own (red, blue
and alpha do not depend on the sun and come out as before).  Needs the caches of build.py in $DK_WORK.  Takes about half a minute."""
import sys
import numpy as np
from PIL.PngImagePlugin import PngInfo
from common import *
import bake
import bake_more


@nb.njit
def sun_at(h, fh, p, half, fhalf, sx, sz, rise):
    """Share of the sun's disc that points in the air see, reckoned as sun_march() does for the ground."""
    out = np.empty(len(p))
    for k in range(len(p)):
        v = 1.0; t = 1.8
        for _ in range(400):
            y = p[k, 1] + rise * t; x = p[k, 0] + sx * t; z = p[k, 2] + sz * t; m = max(abs(x), abs(z))
            if m > fhalf - 40 or y > 1200: break
            g = bake._at(h, x, z, half) if m < half - 1 else bake._at(fh, x, z, fhalf); c = (y - g) / (0.0046 * t + 0.55)
            if c < 1:
                if c <= -1: v = 0.0; break
                q = 0.5 + 0.5 * c; v = min(v, q * q * (3 - 2 * q))
            t += max(1.4, (y - g) * 0.7)
        out[k] = v
    return out


def deck(v, h, fh):
    """The bridge stands high above its gorge.  The light way of drawing asks the map straight below a point, so the texels under the deck get the sun that the deck sees."""
    with open(os.path.join(OUT, "track.json")) as f: T = json.load(f)
    c, b = T["cols"], T["bridge"]; s = np.arange(b["s0"], b["s1"], 0.5); at = lambda k: np.interp(s, np.arange(T["count"]) * T["step"], np.array(c[k], float)); x, y, z = at("x"), at("y"), at("z")
    tx, tz = np.gradient(x), np.gradient(z); n = np.hypot(tx, tz); p = np.concatenate([np.stack([x - tz / n * e, y + 0.25, z + tx / n * e], -1) for e in np.arange(-9, 9.1, 1)]); w = sun_at(h, fh, p, HALF, FHALF, SUN_H[0], SUN_H[1], SUN_TAN)
    i, j = ((p[:, 0] + HALF) / 2).astype(int), ((p[:, 2] + HALF) / 2).astype(int); was = v[j, i].mean(); out = v.copy(); np.maximum.at(out, (j, i), w); log(f"bridge: {was * 100:.0f} % lit down in the gorge, {w.mean() * 100:.0f} % up on the deck"); return out


def main():
    to = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else OUT; os.makedirs(to, exist_ok=True); J, own, new, houses, box = bake_more.joined()
    r = load_road(); _, _, h = bake.finished(r); fh = bake.far_height(); v = deck(bake.sun_march(bake_more.blocks(h, houses, box), fh, HALF, FHALF, SUN_H[0], SUN_H[1], SUN_TAN), h, fh)
    # light() reads and writes in its folder: it gets one of its own with the joined list
    tmp = os.path.join(WORK, "evening"); os.makedirs(tmp, exist_ok=True); was = np.asarray(Image.open(os.path.join(OUT, "light.png")), int); keep = bake.OUT, bake.models
    with open(os.path.join(tmp, "instances.json"), "w") as f: json.dump(J, f)
    bake.OUT, bake.models = tmp, lambda: own
    try: bake.light()
    finally: bake.OUT, bake.models = keep
    now = np.asarray(Image.open(os.path.join(tmp, "light.png")), int); d = np.abs(now - was); log("light.png, change by channel:", [f"{(d[..., k] > 0).mean() * 100:.1f} % by up to {d[..., k].max()}" for k in range(4)])
    os.replace(os.path.join(tmp, "light.png"), os.path.join(to, "light.png")); up = math.degrees(math.atan(SUN_TAN)); note = PngInfo(); note.add_text("sunHeight", f"{up:.3g}")
    Image.fromarray(quant(v, 64)).save(os.path.join(to, "sunvis.png"), optimize=True, pnginfo=note); log(f"sun at {up:.1f} degrees: {v.mean() * 100:.1f} % of the land lit")


if __name__ == "__main__":
    main()
