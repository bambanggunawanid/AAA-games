"""The baked light once more, with what dress.py added: shade of its trees, shadows of its houses, gloom below its bushes.

    python art/world/bake_more.py [folder]        writes light.png and sunvis.png as a proposal, by default to $DK_DRESS (else $DK_WORK/dress)

Runs the functions of bake.py themselves: light() on a joined list in which the new things appear under names that it knows (an oak is a tree whose crown it
casts, a shrub something that covers the ground), sun_march() on the ground with the houses standing on it as blocks.  The maps in public/ are only read;
copy the proposal over them to use it.  A third proposal, control.png, is the public one with the tall grass and scrub taken away
where houses stand, cars are parked and gravel drives lead (otherwise the grass of the engine hides them).  At the end it tells how much changed away from the new things and their shadows; that should be nothing.
"""
from __future__ import annotations
import sys
import numpy as np
from common import *
import bake
from dress import BUILD, CACHE, HOUSES, SIZE

CASTS = ("pine", "euca", "palm", "oak", "cypress"); COVERS = ("pampas", "ceanothus", "manzanita", "rock_mossy", "reeds", "shrub")


def joined():
    """Both lists as one, the new things renamed; sizes of the names; centres and reach of all that is new."""
    with open(os.path.join(OUT, "instances.json")) as f: A = json.load(f)
    with open(os.path.join(OUT, "dress.json")) as f: B = json.load(f)
    box = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in SIZE.items()}; box.update(bake.models()); own = dict(box); n = B["count"]; P = np.array(B["pos"], float).reshape(n, 3) / 100; q = np.array(B["quat"], float).reshape(n, 4) / 32767; sc = np.array(B["scale"], float) / 1000; T = np.array(B["type"])
    x_ = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2); z_ = 2 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1]); yaw = np.arctan2(-z_, x_); c, s = np.cos(yaw), np.sin(yaw)
    J = dict(types=list(A["types"]), pos=list(A["pos"]), scale=list(A["scale"]), type=list(A["type"]), count=A["count"]); new = []; houses = []
    for t, name in enumerate(B["types"]):
        m = np.flatnonzero(T == t); lo, hi = box[name]; k = sc[m]; mx, mz = (lo[0] + hi[0]) / 2 * k, (lo[2] + hi[2]) / 2 * k; x, y, z = P[m, 0] + mx * c[m] + mz * s[m], P[m, 1].copy(), P[m, 2] - mx * s[m] + mz * c[m]; h = hi[1] * k; rad = np.maximum(hi[0] - lo[0], hi[2] - lo[2]) / 2 * k
        if name in HOUSES: houses += [(name, *P[i], yaw[i]) for i in m]; label = "shrub__" + name
        elif name.startswith(CASTS): label = "oak__" + name
        elif name.startswith(COVERS): label = "shrub__" + name
        else: continue
        a, b = lo.copy(), hi.copy()
        if name.startswith("palm"): y = y + (hi[1] - 4.6) * k; b[1] = 4.0; own[label] = (a, b)               # only a tuft at the top: light() puts a crown at 0.62 of the height, 0.36 of it thick
        else: own[label] = (a, b)
        J["types"].append(label); J["type"] += [len(J["types"]) - 1] * len(m); J["count"] += len(m); J["scale"] += np.round(k * 1000).astype(int).tolist(); J["pos"] += np.round(np.stack([x, y, z], -1) * 100).astype(int).ravel().tolist(); new.append(np.stack([x, z, rad, 0 * h + (158.0 if name.startswith(CASTS) else 600.0 if name in HOUSES else 0.0)], -1))      # crowns() reaches 150 m, the shadow of a house on a cliff farther
    return J, own, np.concatenate(new), houses, box


def blocks(h, houses, box):
    """The ground with the houses on it.  Raised texels are lit as roofs, so the houses themselves stay in the sun."""
    h = h.copy(); top = h.copy()
    for name, x, y, z, a in houses:
        lo, hi = box[name]; c, s = math.cos(a), math.sin(a); r = math.hypot(max(-lo[0], hi[0]), max(-lo[2], hi[2])) + 2; i0, i1 = (int((x + d + HALF) / 2) for d in (-r, r)); j0, j1 = (int((z + d + HALF) / 2) for d in (-r, r)); X, Z = np.meshgrid((np.arange(i0, i1 + 1) + 0.5) * 2 - HALF - x, (np.arange(j0, j1 + 1) + 0.5) * 2 - HALF - z)
        u, v = X * c - Z * s, X * s + Z * c; inside = (u > lo[0] - 0.3) & (u < hi[0] + 0.3) & (v > lo[2] - 0.3) & (v < hi[2] + 0.3); part = {"gas_station": 0.8, "lighthouse": 0.95, "water_tower": 1.0}.get(name, 0.78); w = h[j0:j1 + 1, i0:i1 + 1]; w[inside] = np.maximum(w[inside], y + hi[1] * part)
    return h


def reachable(new):
    """Texels (2 m) that a new thing or its shadow can touch."""
    m = np.zeros((N, N), bool); X, Z = grid(N, HALF)
    for x, z, rad, L in new:
        w = rad + 9; x1, z1 = x - SUN_H[0] * L, z - SUN_H[1] * L; i0, i1 = (int(np.clip((v + HALF) / 2, 0, N - 1)) for v in (min(x, x1) - w, max(x, x1) + w)); j0, j1 = (int(np.clip((v + HALF) / 2, 0, N - 1)) for v in (min(z, z1) - w, max(z, z1) + w))
        a, b = X[j0:j1 + 1, i0:i1 + 1] - x, Z[j0:j1 + 1, i0:i1 + 1] - z; t = -(a * SUN_H[0] + b * SUN_H[1]); o = np.abs(a * SUN_H[1] - b * SUN_H[0]); m[j0:j1 + 1, i0:i1 + 1] |= (t > -w) & (t < L + w) & (o < w)
    return m


def trodden(houses, box):
    """0..1 on the 4 m grid of control.png: yards, drives, parking places, fires."""
    with open(os.path.join(OUT, "dress.json")) as f: B = json.load(f)
    P = np.array(B["pos"], float).reshape(-1, 3) / 100; T = np.array(B["type"]); m = np.zeros((N, N)); rad = dict(pebbles_a=1.7, wagon=2.6, van=2.6, pickup=2.6, campfire=2.6, picnic_table=1.8, bus_stop=2.2, fruit_stand=2.6, mail_row=1.2)
    def fill(x, z, hx, hz, c=1.0, s=0.0, disc=False):
        r = math.hypot(hx, hz) + 2; i0, i1 = (int((x + d + HALF) / 2) for d in (-r, r)); j0, j1 = (int((z + d + HALF) / 2) for d in (-r, r)); X, Z = np.meshgrid((np.arange(i0, i1 + 1) + 0.5) * 2 - HALF - x, (np.arange(j0, j1 + 1) + 0.5) * 2 - HALF - z)
        d = np.hypot(X, Z) - hx if disc else np.maximum(np.abs(X * c - Z * s) - hx, np.abs(X * s + Z * c) - hz); m[j0:j1 + 1, i0:i1 + 1] = np.maximum(m[j0:j1 + 1, i0:i1 + 1], np.clip(0.75 - d / 2, 0, 1))
    for t, name in enumerate(B["types"]):
        if name in rad: [fill(x, z, rad[name], rad[name], disc=True) for x, z in P[T == t][:, [0, 2]]]
    for name, x, y, z, a in houses:
        lo, hi = box[name]; c, s = math.cos(a), math.sin(a); u, v = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2 + 1.0; fill(x + u * c + v * s, z - u * s + v * c, (hi[0] - lo[0]) / 2 + 0.6, (hi[2] - lo[2]) / 2 + 1.4, c, s)
    return bake.half_size(m)


def main():
    to = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else CACHE); os.makedirs(to, exist_ok=True); J, own, new, houses, box = joined(); log(f"{len(new)} new things that cast or cover, {len(houses)} houses")
    with open(os.path.join(to, "instances.json"), "w") as f: json.dump(J, f)
    keep = bake.OUT, bake.WORK, bake.models; bake.OUT, bake.WORK, bake.models = to, to, lambda: own              # light() now reads the joined list and writes beside it
    try:
        bake.light(); done = Image.open(os.path.join(to, "light.png")).copy()
        with open(os.path.join(OUT, "instances.json")) as f, open(os.path.join(to, "instances.json"), "w") as g: g.write(f.read())
        log("the same without the new things, to compare"); bake.light(); before = np.asarray(Image.open(os.path.join(to, "light.png")), int); done.save(os.path.join(to, "light.png"), optimize=True)
    finally: bake.OUT, bake.WORK, bake.models = keep
    os.remove(os.path.join(to, "instances.json")); r = load_road(); _, _, h = bake.finished(r); fh = bake.far_height()
    v = bake.sun_march(blocks(h, houses, box), fh, HALF, FHALF, SUN_H[0], SUN_H[1], SUN_TAN); Image.fromarray(quant(v, 64)).save(os.path.join(to, "sunvis.png"), optimize=True); log(f"sun: {v.mean() * 100:.1f} % lit")
    k = trodden(houses, box); C = np.asarray(Image.open(os.path.join(OUT, "control.png")), float) / 255; D = C.copy(); D[..., 0] *= 1 - 0.95 * k; D[..., 1] *= 1 - 0.95 * k; D[..., 2] = np.maximum(C[..., 2], 0.85 * k * (1 - C[..., 3])); q = np.stack([quant(D[..., i], 24) for i in range(4)], -1); q[k <= 0.02] = np.asarray(Image.open(os.path.join(OUT, "control.png")))[k <= 0.02]
    Image.fromarray(q).save(os.path.join(to, "control.png"), optimize=True); log(f"control.png: grass thinned on {(k > 0.02).mean() * 100:.2f} % of the map, nothing else touched, {os.path.getsize(os.path.join(to, 'control.png')) / 1e6:.2f} MB")
    near = reachable(new); half = near.reshape(N // 2, 2, N // 2, 2).any((1, 3)); rd = lambda d, f: np.asarray(Image.open(os.path.join(d, f)), int)
    old = np.abs(before - rd(OUT, "light.png")).max(-1); log(f"light.png in public/ against the same bake made today without the new things: {int((old > 0).sum())} texels differ, at most by {old.max()}")
    for f, m, a in (("light.png against the bake without the new things", half, before), ("light.png against public/", half, rd(OUT, "light.png")), ("sunvis.png against public/", near, rd(OUT, "sunvis.png"))):
        b = rd(to, f.split()[0]); d = np.abs(a - b); d = d.max(-1) if d.ndim == 3 else d
        log(f"{f}: {(d > 0).mean() * 100:.2f} % of the texels changed, by {d[d > 0].mean() if (d > 0).any() else 0:.0f} of 255 on average, {os.path.getsize(os.path.join(to, f.split()[0])) / 1e6:.2f} MB; away from new things ({(~m).mean() * 100:.0f} % of the map) {int((d[~m] > 0).sum())} texels changed, at most by {d[~m].max()}")


if __name__ == "__main__":
    main()
