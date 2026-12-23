"""Cuts the road into the land and shapes the coast.  Writes height.png, far_height.png and the raster part of world.json.

    python art/world/corridor.py detail     2 m grid: rills, slides, cliffs, sea floor   -> detail.npz
    python art/world/corridor.py cut        road corridor, bridge, lot, border           -> ground.npz and the PNGs
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt
from common import *
from erode import droplets, thermal
import land as L, road as roadmod

# flat ground beside the road that is more than the blend zone: (s0, s1, side, width)
TURNOUTS = [(742, 792, -1, 8), (1352, 1392, -1, 8), (1530, 1566, 1, 5), (1668, 1702, -1, 5), (1776, 1812, 1, 5),
            (2276, 2322, 1, 7), (2706, 2744, -1, 6), (3076, 3118, 1, 7), (3452, 3486, 1, 6), (3930, 3978, 1, 9), (4286, 4326, 1, 5)]
LOT = dict(s=4408.0, half_len=54.0, left=27.0, right=21.0)            # parking lot around the end of the road


def turnout(s, side):
    w = np.zeros_like(s, dtype=float)
    for a, b, sd, width in TURNOUTS:
        k = width * sstep(a - 9, a + 9, s) * (1 - sstep(b - 9, b + 9, s)); w = np.maximum(w, np.where(side == sd, k, 0))
    return w


def edge_height(r, s, side):
    """Height of the outer shoulder edge: the banked plane of the road runs on, the shoulder falls away from it."""
    hw = np.where(side > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl))
    return np.interp(s, r.s, r.y) - side * (hw + SHOULDER) * np.tan(np.interp(s, r.s, r.bank)) - FALL * SHOULDER, hw


def coast_profile(h, d, cl, X, Z):
    """Sea cliffs, beaches and the sea floor from the signed distance to the coast."""
    beach = 1 - sstep(7, 20, gaussian_filter(cl, 6)); beach = lerp(beach, gaussian_filter(beach, 60), sstep(30, 260, -d))
    dj = d + (fbm(X, Z, 34, 3, seed=70) * 5.5 + fbm(X, Z, 11, 3, seed=71) * 1.8) * (1 - beach) * sstep(-4, 6, d)
    dj = np.maximum(dj, 0); ang = np.tan(np.radians(66 + 9 * fbm(X, Z, 90, 2, seed=72)))

    def rock(q):                                                                    # scree toe, then the face with its beds
        f = 1.0 + np.minimum(q, 7) * 0.75 + np.maximum(q - 5, 0) * ang
        return f + np.sin(f / 3.1 + 2.2 * fbm(X, Z, 60, 2, seed=73)) * 1.5 * sstep(6, 16, f)

    wide = 1 - sstep(2.9, 4.6, gaussian_filter(cl, 10)); wide = np.where((Z > 430) & (Z < 960), wide, 0)     # the long beach of the finish
    w = lerp(20, 66, wide) + 9 * fbm(X, Z, 55, 3, seed=75)
    berm = 0.1 + np.minimum(d, 32) * 0.085 + np.clip(d - 32, 0, None) * 0.018
    back = np.maximum(d - w + 6 * fbm(X, Z, 21, 3, seed=76), 0)
    sandy = berm + lerp(np.maximum(rock(back) - 1.0, 0), back * 0.26 + np.maximum(back - 30, 0) * 0.5, wide)          # bluff behind a cove, dunes behind the beach
    top = lerp(rock(dj), sandy, beach)
    land = smin(h, top, 3.0)
    o = np.maximum(-d, 0)
    rocky = -(0.5 + 1.6 * sstep(0, 16, o) + 4.6 * sstep(10, 130, o) + 11 * sstep(90, 600, o) + 20 * sstep(500, 2200, o))
    rocky = rocky + np.maximum(fbm(X, Z, 30, 4, seed=74) - 0.12, 0) * 9 * np.exp(-o / 48)                                # reefs close to the cliffs
    sand = -(0.02 + 0.032 * np.minimum(o, 110) + 0.9 * np.exp(-((o - 46) / 14) ** 2) - 0.55 * np.exp(-((o - 78) / 16) ** 2) + 12 * sstep(110, 600, o) + 20 * sstep(500, 2200, o))
    return np.where(d > 0, np.maximum(land, 0.12), np.minimum(lerp(rocky, sand, beach), 1.2)), beach


def slumps(h, d, X, Z, near_road):
    """Old rotational slides on steep ground near the cliffs: a curved scarp above, a hummocky tongue below."""
    gx, gz, m = slope(gaussian_filter(h, 8), 2.0); rng = np.random.default_rng(5)
    ok = np.argwhere((d > 45) & (d < 330) & (m > 0.38) & (h > 30) & (near_road > 95)); rng.shuffle(ok); put = []; out = h.copy()
    for j, i in ok:
        x, z = X[j, i], Z[j, i]
        if any((x - a) ** 2 + (z - b) ** 2 < 150 ** 2 for a, b in put): continue
        put.append((x, z)); w = rng.uniform(22, 44); l = w * rng.uniform(1.3, 1.9); dep = w * rng.uniform(0.11, 0.17)
        dn = -np.array([gx[j, i], gz[j, i]]) / m[j, i]; k = int(l * 1.4 / 2); a, b = slice(max(j - k, 0), j + k), slice(max(i - k, 0), i + k)
        u = ((X[a, b] - x) * dn[0] + (Z[a, b] - z) * dn[1]) / l; v = (-(X[a, b] - x) * dn[1] + (Z[a, b] - z) * dn[0]) / w
        n = fbm(X[a, b], Z[a, b], 14, 3, seed=90 + len(put))
        big = fbm(X[a, b], Z[a, b], w * 0.9, 3, seed=190 + len(put)); q = np.hypot(u, v * (1 - 0.35 * u)) + 0.10 * n + 0.42 * big; bowl = np.clip(1 - q ** 2, 0, 1)
        out[a, b] += -dep * bowl * (0.5 - u) * 1.3 + dep * 0.55 * bowl * sstep(0.0, 0.6, u) * (1 + 0.8 * n) - dep * 0.22 * sstep(1.05, 0.8, q) * sstep(0.1, -0.5, u)
        if len(put) >= 11: break
    return out


def detail():
    la = load("land"); X, Z = grid(N, HALF); h = resample(la["h"].astype(float), N, HALF, L.EDGE); r = load_road()
    d, cl = L.coast_raster(N, HALF); S, D = nearest(r, X, Z, 130); dist = np.minimum(np.abs(D[..., 0]), 1e3)
    rough = sstep(6, 50, dist); inland = sstep(0, 60, d)
    h = h + (fbm(X, Z, 34, 4, seed=80) * 1.1 + fbm(X, Z, 9, 3, seed=81) * 0.22) * inland * (0.35 + 0.65 * rough)
    h = slumps(h, d, X, Z, dist)
    h = np.where(d > -6, h, 0); m = slope(h, 2.0)[2]
    hard = np.clip(0.62 + 0.75 * fbm(X, Z, 210, 3, seed=82), 0.15, 0.97); hard = np.maximum(hard, 1 - sstep(10, 60, dist) * 0.9)
    hard = np.maximum(hard, sstep(0.55, 0.8, m) * 0.9)
    log("rain"); q = h.copy(); h = droplets(h + fbm(X, Z, 17, 3, seed=86) * 0.5, hard, 380000, 3, limit=1.6) - fbm(X, Z, 17, 3, seed=86) * 0.5
    h = q + (h - q) * lerp(0.25, 0.9, sstep(-0.1, 0.5, fbm(X, Z, 150, 3, seed=87))); log("rain done")
    h = thermal(h, np.tan(np.radians(46 + 4 * fbm(X, Z, 260, 2, seed=83))), d < 2, 2.0, 14)
    gx, gz, m = slope(gaussian_filter(h, 2.0), 2.0)                                       # cattle terraces: thin steps along the contours
    ph = h / 2.6 + 0.55 * fbm(X, Z, 45, 3, seed=84); f = ph - np.floor(ph); step = (sstep(0.0, 0.75, f) - f)
    on = sstep(0.40, 0.52, m) * (1 - sstep(0.74, 0.86, m)) * sstep(-0.05, 0.35, fbm(X, Z, 170, 3, seed=85)) * inland * sstep(14, 40, dist)
    h = h + step * 0.85 * on
    h, beach = coast_profile(h, d, cl, X, Z)
    save("detail", h=h.astype(np.float32), d=d.astype(np.float32), beach=beach.astype(np.float32), terraces=on.astype(np.float32))
    L.save_view(h, 2.0, "dev_detail.png", r); log("detail done")


def settle(h, r, X, Z, D):
    """Moves the land gently (wide, smooth field) so that on average it meets the road; what is left over becomes cuts and fills."""
    gap = r.y - h_at(h, r); b = (r.s > roadmod.DECK0 - 12) & (r.s < roadmod.DECK1 + 12); w = np.where(b, 0.0, 1.0)
    low = np.min([sample(h, r.x + sd * r.rx * (hw + BLEND), r.z + sd * r.rz * (hw + BLEND)) for sd, hw in ((-1, r.hwl), (1, r.hwr))], 0)
    want = 0.5 * gap + 0.3 * np.maximum(h_at(h, r) - low, 0)                              # on a side slope the road is dug into the hill rather than banked up on the low side
    g = gaussian_filter1d(want * w, 24, mode="nearest") / np.maximum(gaussian_filter1d(w, 24, mode="nearest"), 1e-3)
    c = 8.0; n = int(2 * HALF / c); i, j = ((r.x + HALF) / c).astype(int), ((r.z + HALF) / c).astype(int)
    num = np.zeros((n, n)); den = np.zeros((n, n)); np.add.at(num, (j, i), g); np.add.at(den, (j, i), 1.0)
    A = np.zeros((n, n)); B = np.zeros((n, n))
    for sig, wt in ((18, 1.0), (45, 0.05), (110, 0.002)):                                  # near passes win, far ones carry the field on
        A += wt * gaussian_filter(num, sig / c, truncate=6); B += wt * gaussian_filter(den, sig / c, truncate=6)
    f = resample(A / np.maximum(B, 1e-12), N) * (1 - sstep(20, 130, np.minimum(np.abs(D[..., 0]), 1e3)))
    a, b_ = np.abs(gap[~b]), np.abs((gap - g)[~b])
    log(f"settle: gap before {a.mean():.1f} m mean, {a.max():.1f} max, after {b_.mean():.1f} / {b_.max():.1f}, low side raised {g[~b].mean():.1f}")
    return h + f


def h_at(h, r):
    return sample(h, r.x, r.z)


def corridor(h, r, X, Z, S, D, d):
    """Cut banks, fills, the flat strip beside the road, then the bed under the road mesh itself."""
    h0 = h.copy(); lo = np.full(h.shape, -1e9); up = np.full(h.shape, 1e9)
    steep = np.degrees(np.arctan(slope(gaussian_filter(h, 5), 2.0)[2]))
    n40 = fbm(X, Z, 40, 3, seed=100); n14 = fbm(X, Z, 13, 3, seed=101); n6 = fbm(X, Z, 5.5, 2, seed=102)
    c = {k: gaussian_filter1d(r.has(k).astype(float), 5) for k in ("cut_l", "cut_r")}
    prep = []
    for m in (0, 1):
        ok = S[..., m] >= 0; s = np.where(ok, S[..., m], 0).astype(float); dd = np.where(ok, D[..., m], 1e6).astype(float); side = np.where(dd >= 0, 1, -1); a = np.abs(dd)
        E, hw = edge_height(r, s, side); wide = turnout(s, side); deck = (s > roadmod.DECK0 + 0.5) & (s < roadmod.DECK1 - 0.5)
        gone = np.maximum(np.minimum(s - roadmod.DECK0, roadmod.DECK1 - s), 0) * 1.5                 # the embankment ends in a short cone at the bridge
        flat = hw + BLEND + 0.4 + wide + 0.5 * n14 * (wide < 1); out = np.maximum(a - flat, 0)
        rock = np.where(side > 0, np.interp(s, r.s, c["cut_r"]), np.interp(s, r.s, c["cut_l"]))
        ca = np.tan(np.radians(np.clip(np.maximum(lerp(43 + 8 * n40, 61 + 4 * n40, rock), steep + 13), 34, 64)))
        fa = np.tan(np.radians(np.clip(np.maximum(33 + 4 * n40, steep + 8), 26, 35)))
        apron = E - 0.10 - 0.028 * np.maximum(a - hw - BLEND, 0) * (wide > 0.5)
        u = apron + out * ca + (n14 * 0.9 + n6 * 0.35) * sstep(1.5, 7, out) * (0.6 + 0.8 * rock)
        l = apron - out * fa - 0.03 * np.maximum(out - 22, 0) ** 2 + n14 * 0.5 * sstep(1, 8, out)
        u = np.where(ok, u + gone * 0.8, 1e9); l = np.where(ok, l - gone, -1e9); prep.append((ok, s, dd, a, side, E, hw, wide, deck, flat))
        up = np.minimum(up, u); lo = np.maximum(lo, l)
    k = 1.6
    h = np.where(lo > -1e8, smax(h, lo, k), h); h = np.where(up < 1e8, smin(h, up, k), h)
    for m in (1, 0):
        ok, s, dd, a, side, E, hw, wide, deck, flat = prep[m]
        # strip between shoulder and slope: nearly flat, a shallow ditch, small bumps
        t = (a - hw - SHOULDER) / (BLEND - SHOULDER); far_ = np.maximum(a - hw - BLEND, 0)
        strip = E - 0.10 - 0.05 * np.sin(np.pi * np.clip(t, 0, 1)) - 0.028 * far_ + 0.045 * n6 + 0.03 * n14
        w = (1 - sstep(flat - 0.6, flat + 1.6, a)) * ok * ~deck
        end = (s <= 0.01) | (s >= r.n - 1.01)                                              # past the ends of the road the strip fades out
        w = np.where(end, 0, w); h = lerp(h, strip, w)
        bed = np.interp(s, r.s, r.y) - dd * np.tan(np.interp(s, r.s, r.bank)) - FALL * np.clip(a - hw, 0, SHOULDER) - 0.35
        inside = ok & ~deck & (a <= hw + SHOULDER) & ~end; h = np.where(inside, bed, h)
    return h


def spurs(h, r, X, Z):
    """Where the flags promise a rock wall the land gets a spur that runs out from the hill, so that the road has to cut through it."""
    fr = roadmod.flag_ranges(); k = 0
    for name, side in (("cut_l", -1), ("cut_r", 1)):
        for a, b in fr[name]:
            k += 1; i = int((a + b) / 2); L = (b - a) / 2; upper = a < 1400; reach = 125 if upper else 62; top = 10.5 if upper else 7.5
            ox, oz = side * r.rx[i], side * r.rz[i]; m = np.hypot(X - r.x[i], Z - r.z[i]) < reach + L + 60; px, pz = X[m] - r.x[i], Z[m] - r.z[i]
            v = px * ox + pz * oz; u = px * r.tx[i] + pz * r.tz[i]
            q = np.arange(-L * 0.7, L * 0.7, 4); nat = np.mean([sample(h, r.x[i] + ox * o + r.tx[i] * q, r.z[i] + oz * o + r.tz[i] * q).mean() for o in (17, 22, 27)]) - r.y[i]
            A = np.clip(top - nat, 0, 24)
            if A < 1: continue
            n = fbm(X[m], Z[m], 70, 3, seed=130 + k); n2 = fbm(X[m], Z[m], 24, 3, seed=150 + k); u = u + 11 * n * sstep(5, 40, v) + 3 * n2
            w = 1 - sstep(L * 0.45, L + 26 + 0.16 * np.maximum(v, 0), np.abs(u)); f = sstep(-12, 6, v) * (1 - sstep(24, reach, v + 14 * n)); h[m] += A * w * f * (1 + 0.16 * n2)
    return h


def terrace(h, r, X, Z):
    """Along the run-out the land between the road and the sea is a low terrace, so that the water shows over it."""
    q = np.arange(3780, 4381, 4); at = lambda v: int((v + HALF) * N / (2 * HALF)); b = slice(at(60), at(660)), slice(at(-1040), at(-560))
    dx, dz = X[b][..., None] - r.x[q], Z[b][..., None] - r.z[q]; far_ = np.hypot(dx, dz); near_ = far_.min(-1); w = np.exp((near_[..., None] - far_) / 14)
    w /= w.sum(-1, keepdims=True)
    s, y, right = (w * q).sum(-1), (w * r.y[q]).sum(-1), (w * (dz * r.tx[q] - dx * r.tz[q])).sum(-1)
    top = y - 0.8 - 0.024 * near_ + 0.8 * fbm(X[b], Z[b], 46, 3, seed=135) - 3.2 * sstep(0.50, 0.92, fbm(X[b], Z[b], 150, 2, seed=136, mode=1)) * sstep(20, 70, near_)
    h = h.copy(); h[b] = lerp(h[b], smin(h[b], top, 3.0), sstep(4, 24, right) * sstep(3800, 3890, s) * (1 - sstep(4335, 4375, s))); return h


def pad(h, q, plane, X, Z, seed):
    """A level place: `q` metres outside of it.  Banks and fills around it keep natural angles."""
    n = fbm(X, Z, 15, 3, seed=seed); o = np.maximum(q - 1, 0); near_ = q < 110
    up = plane + o * np.tan(np.radians(40 + 5 * n)) + 0.6 * n * sstep(1, 7, o); lo = plane - o * np.tan(np.radians(31 + 4 * n)) - 0.02 * np.maximum(o - 9, 0) ** 2
    h = np.where(near_, smin(smax(h, lo, 1.4), up, 1.4), h)
    return lerp(h, plane, 1 - sstep(-0.5, 2.5, q))


def lot_frame(r):
    """Centre, direction, right vector, height and grade of the parking lot around the last metres of the road."""
    i = int(LOT["s"]); t = np.array([r.tx[-60:].mean(), r.tz[-60:].mean()]); t /= np.hypot(*t)
    return np.array([r.x[i], r.z[i]]), t, np.array([-t[1], t[0]]), r.y[i], r.grade[i]


def rounded(u, v, u0, u1, v0, v1, rad):
    """Distance outside of a rectangle with round corners (negative inside)."""
    a = np.maximum(np.abs(u - (u0 + u1) / 2) - (u1 - u0) / 2 + rad, 0); b = np.maximum(np.abs(v - (v0 + v1) / 2) - (v1 - v0) / 2 + rad, 0)
    return np.hypot(a, b) - rad


def on_road(r, S, D):
    return (S[..., 0] > 0.5) & (S[..., 0] < r.n - 1.5) & (np.abs(D[..., 0]) < r.hwl.max() + SHOULDER)


def lot(h, r, X, Z, S, D):
    p, t, n, y, g = lot_frame(r); u = (X - p[0]) * t[0] + (Z - p[1]) * t[1]; v = (X - p[0]) * n[0] + (Z - p[1]) * n[1]
    q = rounded(u, v, 4 - LOT["half_len"], 4 + LOT["half_len"], -LOT["left"], LOT["right"], 17) + 2.4 * fbm(X, Z, 21, 3, seed=110)
    road_y = np.interp(np.clip(LOT["s"] + u, 0, r.n - 1), r.s, r.y) + np.maximum(LOT["s"] + u - (r.n - 1), 0) * g * 0.7
    plane = road_y - 0.10 - 0.012 * np.abs(v) + 0.05 * fbm(X, Z, 7, 2, seed=111)
    return np.where(on_road(r, S, D), h, pad(h, q, plane, X, Z, 114))


def ends(h, r, X, Z, S, D):
    """The overlook: a gravel lay-by around the first metres, level with the road, on the lip of the ridge."""
    t = np.array([r.tx[0], r.tz[0]]); u = (X - r.x[0]) * t[0] + (Z - r.z[0]) * t[1]; v = -(X - r.x[0]) * t[1] + (Z - r.z[0]) * t[0]
    q = rounded(u, v, -16, 50, -24, 11, 10) + 1.8 * fbm(X, Z, 17, 3, seed=112)
    plane = np.interp(u, r.s, r.y) + np.minimum(u, 0) * 0.012 - 0.06 - 0.011 * np.abs(v) + 0.04 * fbm(X, Z, 7, 2, seed=113)
    return np.where(on_road(r, S, D), h, pad(h, q, plane, X, Z, 115))


def bridge(h, r, X, Z):
    """Under the deck the canyon takes its designed section, fading into the evolved land on both sides."""
    b = r.bridge; t = np.array([np.sin(b["yaw"]), np.cos(b["yaw"])]); u = (X - b["x"]) * t[0] + (Z - b["z"]) * t[1]; v = -(X - b["x"]) * t[1] + (Z - b["z"]) * t[0]
    s = b["s0"] + u; dep = L.canyon_depth(s); sec = b["y"] + u * np.tan(b["pitch"]) - dep - v * 0.17 * sstep(6, 40, dep)
    q = np.clip(np.minimum(u, roadmod.DECK1 - roadmod.DECK0 - u), 0, 45) / 45
    w = (1 - sstep(5 + 13 * q, 13 + 50 * q, np.abs(v))) * sstep(0.5, 4, np.minimum(u, roadmod.DECK1 - roadmod.DECK0 - u))
    h = lerp(h, sec, w); m = slope(gaussian_filter(h, 3), 2.0)[2]
    zone = sstep(0.48, 0.78, m) * sstep(3, 12, dep) * (1 - sstep(70, 240, np.abs(v))) * (u > 0) * (u < roadmod.DECK1 - roadmod.DECK0)
    # beds of hard rock: a step, then a ledge with scrub
    f = (h + 2.2 * fbm(X, Z, 60, 3, seed=120)) / 8.4; f = f - np.floor(f); bands = (sstep(0.18, 0.62, f) - f) * 8.4
    return h + zone * (bands * np.clip(0.30 + 1.1 * fbm(X, Z, 52, 3, seed=121), 0, 0.75) + (fbm(X, Z, 30, 3, seed=122, mode=1) - 0.45) * 1.5)


def join_border(h, fh, X, Z):
    """The last metres carry the far map's own bilinear surface, so both maps agree on the line."""
    m = np.maximum(np.abs(X), np.abs(Z)); cx, cz = np.where(np.abs(X) > HALF - 2, np.sign(X) * HALF, X), np.where(np.abs(Z) > HALF - 2, np.sign(Z) * HALF, Z)
    return lerp(h, sample(fh, cx, cz, FHALF), sstep(HALF - 130, HALF - 6, m))


def far_with_near(fh):
    """Around the near world the far map takes the finer land that was evolved past the border."""
    la = load("land"); M = la["h"].shape[0]; k = int(FN * L.EDGE / FHALF); a = (FN - k) // 2; q = M // k; e = L.EDGE
    near_ = np.where(la["d"] > 0, la["h"], np.nan).astype(float).reshape(k, q, k, q); wet = np.isnan(near_).mean((1, 3)) > 0.5
    sm = np.where(np.isnan(near_), 0, near_).sum((1, 3)) / np.maximum((~np.isnan(near_)).sum((1, 3)), 1)
    X, Z = grid(k, e); m = np.maximum(np.abs(X), np.abs(Z)); w = 1 - sstep(2160, 2500, m); fm = fh[a:a + k, a:a + k]
    out = fh.copy(); out[a:a + k, a:a + k] = np.where(wet | (fm <= 0), fm, lerp(fm, sm, w)); return out


def encode(h, lo, hi):
    return np.clip(np.round((h - lo) / (hi - lo) * 65535), 0, 65535).astype(np.uint16)


def cut():
    r = load_road(); de = load("detail"); h = de["h"].astype(float); d = de["d"].astype(float); X, Z = grid(N, HALF)
    S, D = nearest(r, X, Z, 170); S = S.astype(float); D = D.astype(float); log("nearest")
    h = settle(h, r, X, Z, D); h = spurs(h, r, X, Z); h = bridge(h, r, X, Z); h = terrace(h, r, X, Z); base = h.copy(); h = corridor(h, r, X, Z, S, D, d)
    h = lot(h, r, X, Z, S, D); h = ends(h, r, X, Z, S, D)
    h = np.where(d > 0, np.maximum(h, 0.12), h)
    fa = load("far"); fh = fa["h"].astype(float); fh = far_with_near(fh); h = join_border(h, fh, X, Z)
    # the far map repeats the near land in its middle, and agrees with it along the border
    k = int(FN * HALF / FHALF); a = (FN - k) // 2; q = N // k; small = h.reshape(k, q, k, q).mean((1, 3)); inner = np.zeros((k, k), bool); inner[4:-4, 4:-4] = True
    fm = fh[a:a + k, a:a + k]; fh[a:a + k, a:a + k] = np.where(inner, small, fm)
    lo, hi = np.floor(h.min()) - 1, np.ceil(h.max()) + 1; flo, fhi = np.floor(fh.min()) - 1, np.ceil(fh.max()) + 1
    save_png(os.path.join(OUT, "height.png"), encode(h, lo, hi)); save_png(os.path.join(OUT, "far_height.png"), encode(fh, flo, fhi))
    c = L.coastline(12); c = c[(np.abs(c[:, 1]) < HALF)]
    w = world_json(); w.update(near=dict(min=lo, max=hi), far=dict(min=flo, max=fhi), seaLevel=0, coast=[[round(float(x), 1), round(float(z), 1)] for x, z, _ in c])
    w.setdefault("landmarks", []); write_world(w)
    save("ground", h=h.astype(np.float32), natural=base.astype(np.float32), d=d.astype(np.float32), beach=de["beach"], s=S[..., 0].astype(np.float32),
            off=D[..., 0].astype(np.float32), s2=S[..., 1].astype(np.float32), off2=D[..., 1].astype(np.float32), terraces=de["terraces"])
    L.save_view(h, 2.0, "dev_ground.png")


def world_json():
    p = os.path.join(OUT, "world.json")
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return {}


def write_world(w):
    keys = ["near", "far", "seaLevel", "coast", "landmarks", "poles", "gulls", "shots", "parking"]
    with open(os.path.join(OUT, "world.json"), "w") as f: json.dump({k: w[k] for k in keys if k in w}, f, separators=(",", ":"))


if __name__ == "__main__":
    for a in sys.argv[1:] or ["detail", "cut"]: dict(detail=detail, cut=cut)[a]()
