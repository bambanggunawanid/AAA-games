"""The land before the road is cut into it.

    python art/world/land.py far      32 km coast, 32 m cells        -> far.npz
    python art/world/land.py near     4 km around the road, 4 m cells -> land.npz

The large shape is drawn with guide lines (ridges, creeks, cliff tops, the road's own height and cross slope), joined by the
smoothest surface through them.  Landscape evolution then turns that sketch into ridges and gullies.
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates, zoom
from scipy.sparse import coo_matrix, diags, identity, kron
from scipy.sparse.linalg import splu
from common import *
from erode import evolve
import road as roadmod

EDGE = 2560.0                                # the near land is evolved a little beyond the near world, so ridges run on into the far map
# ------------------------------------------------------------------------------------------------ the sketch
# coast, north to south: x, z, height of the cliff top there
COAST = np.array([
    (-1400, -3400, 60), (-1290, -2900, 25), (-1330, -2500, 55), (-1230, -2200, 35), (-1200, -2048, 45), (-1235, -1900, 58), (-1160, -1790, 45), (-1040, -1700, 28), (-985, -1580, 5),
    (-1045, -1500, 35), (-1130, -1420, 60), (-1070, -1330, 48), (-990, -1265, 25), (-935, -1200, 4), (-965, -1130, 34),
    (-1050, -1070, 58), (-1010, -1010, 52), (-900, -995, 34), (-835, -985, 14), (-797, -960, 5), (-770, -895, 22), (-745, -805, 46),
    (-722, -715, 58), (-720, -640, 62), (-748, -572, 62), (-797, -515, 60), (-850, -460, 58), (-888, -402, 55), (-908, -354, 50),          # cove below the bridge
    (-962, -340, 42), (-1016, -324, 35), (-1036, -301, 32), (-1008, -283, 35), (-950, -277, 44), (-899, -262, 50),                       # Cypress Point
    (-868, -214, 52), (-850, -150, 50), (-834, -78, 46), (-812, 10, 40), (-796, 105, 33), (-814, 200, 24), (-862, 292, 13), (-925, 386, 6),
    (-985, 482, 3), (-1032, 585, 3), (-1062, 690, 3), (-1080, 790, 3), (-1088, 885, 3), (-1108, 980, 8), (-1190, 1050, 32), (-1320, 1125, 54),
    (-1392, 1215, 60), (-1350, 1335, 50), (-1245, 1440, 26), (-1195, 1560, 4), (-1250, 1680, 32), (-1370, 1820, 62), (-1410, 1950, 56),
    (-1385, 2100, 50), (-1450, 2400, 62), (-1380, 2800, 20), (-1600, 3400, 60)], float)
RIDGES = [
    [(2300, -2300, 540), (1900, -1700, 545), (1780, -1000, 560), (1720, -500, 500), (1760, 0, 520), (1700, 500, 545), (1800, 1000, 520), (1880, 1500, 560), (1950, 2300, 545)],
    [(1780, -1000, 560), (1420, -900, 500), (1120, -930, 456), (860, -1010, 425), (690, -1120, 385), (520, -1230, 338), (400, -1330, 300), (240, -1420, 245)],      # the hill above the upper road
    [(1420, -900, 500), (1280, -680, 420), (1190, -540, 370)],                                                                                                   # spur of the overlook
    [(1120, -930, 456), (960, -790, 405), (820, -690, 370), (690, -640, 335)],
    [(130, -1330, 215), (10, -1170, 200), (-90, -1085, 188), (-200, -1000, 174), (-330, -950, 163), (-520, -970, 139), (-720, -1035, 106), (-900, -1060, 76)],     # Golden Mile
    [(1700, 500, 545), (1400, 420, 462), (1100, 310, 405), (800, 215, 356), (520, 100, 312), (260, -30, 272), (20, -180, 242), (-200, -300, 216), (-400, -375, 190), (-560, -385, 168), (-690, -335, 144)],
    [(260, -30, 272), (110, 100, 220), (-60, 200, 176), (-240, 275, 133), (-390, 330, 88)],                                                                      # above the esses
    [(1800, 1000, 520), (1420, 1230, 445), (950, 1190, 352), (450, 1140, 270), (20, 1110, 208), (-400, 1120, 158), (-800, 1140, 110), (-1110, 1165, 76)],
    [(1900, -1700, 545), (1300, -1680, 440), (750, -1760, 335), (220, -1740, 246), (-280, -1660, 172), (-760, -1560, 112), (-1020, -1450, 74)],
    [(1880, 1500, 560), (1350, 1900, 420), (700, 1980, 300), (0, 1930, 205), (-700, 1880, 130), (-1250, 1850, 74)],
]
CREEKS = [
    [(1430, -200, 394), (1250, -130, 357), (1050, -110, 324), (820, -110, 293), (600, -155, 258), (350, -262, 211), (110, -400, 165), (-150, -545, 124), (-300, -625, 102), (-425, -685, 87.5), (-577, -808, 62), (-705, -905, 36), (-797, -962, 6)],
    [(1250, -1300, 412), (900, -1420, 347), (560, -1520, 276), (250, -1560, 211), (-50, -1500, 151), (-350, -1390, 92), (-620, -1290, 46), (-830, -1225, 15), (-935, -1200, 3)],
    [(1400, 850, 426), (1050, 800, 336), (650, 730, 236), (250, 690, 146), (-100, 690, 82), (-420, 710, 38), (-680, 745, 13), (-900, 790, 4.5), (-1080, 850, 1.5)],
    [(1400, 1600, 430), (900, 1680, 312), (400, 1640, 200), (-150, 1610, 105), (-650, 1590, 42), (-1000, 1570, 11), (-1195, 1560, 3)],
    [(530, -480, 290), (430, -420, 252), (300, -345, 212)],                                      # side gully under the sweepers
    [(285, -880, 238), (180, -800, 204), (20, -690, 165), (-110, -600, 133)],                     # side gully below The Cut
]
SPOTS = [(-930, 600, 8, 3), (-985, 560, 6.5, 2), (-960, 680, 6.5, 2), (-870, 640, 9, 2), (-1010, 760, 5, 1.5), (-1000, 470, 6, 1.5), (-800, 640, 11, 1)]


def polyline(pts, step=12.0):
    p = np.asarray(pts, float); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])
    t = np.arange(0, s[-1] + step * 0.5, step); t[-1] = min(t[-1], s[-1])
    from scipy.interpolate import PchipInterpolator
    return np.stack([PchipInterpolator(s, p[:, k])(t) for k in range(p.shape[1])], 1)


def coastline(step=4.0, rough=True):
    """The drawn coast with bays and buttresses at every scale, as x, z, cliff height."""
    c = polyline(COAST, step)
    if not rough: return c
    t = np.gradient(c[:, :2], axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1)
    s = np.arange(len(c)) * step; cliff = sstep(8, 30, c[:, 2])
    o = (fbm(s, s * 0, 150, 2, seed=31) * 26 + fbm(s, s * 0 + 7, 46, 3, seed=32) * 13) * (0.12 + 0.88 * cliff)
    c[:, :2] += n * o[:, None]
    return c


def coast_raster(n, half, line=None):
    """Signed distance to the coast (positive on land) and the cliff-top height of the nearest coast point."""
    from PIL import Image, ImageDraw
    line = coastline() if line is None else line
    k = n / (2 * half); P = [((x + half) * k * 4, (z + half) * k * 4) for x, z, _ in line]
    poly = P + [(4 * n + 99, 4 * n + 99999), (4 * n + 99999, 4 * n + 99999), (4 * n + 99999, -99999), (P[0][0], -99999)]
    im = Image.new("L", (n * 4, n * 4), 0); ImageDraw.Draw(im).polygon(poly, fill=1)
    a = np.asarray(im, np.float32).reshape(n, 4, n, 4).mean((1, 3)); land = a > 0.5
    d = (distance_transform_edt(land) - distance_transform_edt(~land)) * 2 * half / n
    d = np.where(land, d - half / n, d + half / n)
    from scipy.spatial import cKDTree
    X, Z = grid(n, half); q, i = cKDTree(line[:, :2]).query(np.stack([X.ravel(), Z.ravel()], 1), workers=THREADS)
    q = q.reshape(n, n); near = q < 3 * 2 * half / n
    d = np.where(near, np.where(land, q, -q), d)
    return d, line[i, 2].reshape(n, n)


# land beside the road relative to it: s, metres up or down at 62 and 26 m to the left, at 26 and 62 m to the right, hill side
SIDES = [(0, -18, -5, 0.5, 3, 1), (60, -12, -3, 1, 4, 1), (400, -14, -3, 1.5, 7, 1), (480, -18, -6, 5, 14, 1), (900, -19, -7, 8, 20, 1), (1350, -15, -6, 10, 25, 1), (1420, 0, 0, 10, 25, 1),
         (1900, 9, 4, -5, -13, 1), (1990, -7, -2, 2, 5, 1), (2300, -8, -2.5, 1.5, 4, 1), (2440, -6, -2, 0, 0, 1), (2700, 12, 5, -8, -20, -1), (2800, 24, 10, -12, -30, -1),
         (3280, 26, 11, -13, -34, -1), (3380, 20, 9, -7, -17, -1), (3800, 16, 7, -4, -10, -1), (3980, 9, 4, -1.5, -4, -1), (4120, 4, 2, -0.5, -1, -1), (4459, 0, 0, 0, 0, -1)]


def road_guides(r):
    out = []
    S = np.array(SIDES, float); fl = roadmod.flag_ranges()
    side = lambda s, k: np.interp(s, S[:, 0], S[:, k])
    kn = gaussian_filter1d_(np.clip(r.kappa * 60, -1, 1), 8)
    for s in range(0, r.n, 7):
        if roadmod.DECK0 - 4 < s < roadmod.DECK1 + 4: continue
        hill = 1 if side(s, 5) > 0 else -1; sw = 1385 < s < 1905
        lift = 0 if sw else 4.5 * hill * kn[s] * sstep(430, 520, s) * (1 - sstep(3900, 4050, s))      # noses are cut, hollows are filled
        out.append((r.x[s], r.z[s], r.y[s] + lift, 5.0))
        for q, d in enumerate((-62, -26, 26, 62)):
            if sw and not ((s < 1500 and d > 0) or (s > 1830 and d > 0)): continue
            m = side(s, q + 1)
            x, _, z = r.point(s, d)
            if np.hypot(r.x - x, r.z - z).min() < abs(d) * 0.9: continue
            out.append((x, z, r.y[s] + lift + m, 1.6 if abs(d) < 40 else 0.8))
        for name, sg, tall in (("cut_r", 1, 9.0), ("cut_l", -1, 6.5)):
            for a, b in fl[name]:
                if a < s < b:
                    t = tall * sstep(0, 14, min(s - a, b - s))
                    for d in (13, 20):
                        x, _, z = r.point(s, sg * d); out.append((x, z, r.y[s] + t, 4.0))
    for s in range(roadmod.DECK0 + 4, roadmod.DECK1 - 3, 6):                                          # the canyon under the deck
        for d in (-45, -22, 0, 22, 45):
            x, _, z = r.point(s, d); out.append((x, z, r.y[s] - canyon_depth(s) - d * 0.17 * sstep(6, 40, canyon_depth(s)), 3.0))
    return np.array(out)


def canyon_depth(s):
    """Metres from the deck down to the ground, along the bridge: rims 130 m apart, 55 m deep, steeper near the top."""
    u = np.clip(np.abs(np.asarray(s, float) - (roadmod.DECK0 + roadmod.DECK1) / 2), 0, 80)
    return np.interp(u, [0, 7, 14, 24, 36, 48, 58, 65, 72, 80], [55, 54.3, 51.5, 44.5, 33.5, 20.5, 10.0, 5.0, 2.4, 0.8])


def gaussian_filter1d_(a, s):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(a, s, mode="nearest")


def thin_plate(P, n, half, start, wstart, bend=1.0, tension=0.004):
    """Smoothest surface (n x n cells) through weighted points P = x, z, y, w that also leans on `start` with weight map wstart."""
    c = 2 * half / n; u = (P[:, 0] + half) / c - 0.5; v = (P[:, 1] + half) / c - 0.5
    ok = (u > 0) & (v > 0) & (u < n - 1.001) & (v < n - 1.001); u, v, y, w = u[ok], v[ok], P[ok, 2], P[ok, 3]
    i, j = u.astype(int), v.astype(int); fx, fy = u - i, v - j; k = np.arange(len(u))
    B = coo_matrix((np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]),
                    (np.tile(k, 4), np.concatenate([j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1]))), shape=(len(u), n * n)).tocsr()
    e = np.ones(n); L1 = diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1]).tolil(); L1[0, 0] = L1[-1, -1] = -1; L1 = L1.tocsr(); I = identity(n)
    L = kron(I, L1) + kron(L1, I)
    A = B.T @ diags(w) @ B + bend * (L.T @ L) - tension * L + diags(wstart.ravel())
    b = B.T @ (w * y) + wstart.ravel() * start.ravel()
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0).solve(b).reshape(n, n)


def near_sketch(r, back, n=256, half=2560.0):
    """Target heights on 20 m cells over the near world and a margin.  `back` is the far land there."""
    P = []
    for line, w in [(RIDGES, 0.8), (CREEKS, 1.4)]:
        for pts in line: q = polyline(pts, 14); P.append(np.column_stack([q, np.full(len(q), w)]))
    c = coastline(14, False); P.append(np.column_stack([c, np.full(len(c), 1.6)]))
    P.append(np.array(SPOTS, float)); P.append(road_guides(r)); P = np.concatenate(P)
    X, Z = grid(n, half); m = np.maximum(np.abs(X), np.abs(Z)); w = 0.0004 + 0.6 * sstep(1950, 2300, m)
    return thin_plate(P, n, half, back, w)


# ------------------------------------------------------------------------------------------------ far world
def far_coast_x(z):
    """The coast swings west to the north and south, so headland after headland shows from the cliff road."""
    a = np.abs(z); out = np.clip(a - 2200, 0, None)
    x = -1330 - out * 0.20 - 380 * np.sin(z / 2300 + 0.6) * sstep(2400, 5200, a) - 620 * np.sin(z / 4700 + 1.1) * sstep(3000, 8000, a)
    return x + fbm(z, z * 0 + 3, 1500, 4, seed=7) * 420 * sstep(2300, 4200, a)


def far_sketch():
    X, Z = grid(FN, FHALF)
    line = np.array([(far_coast_x(np.array([z]))[0], z, 60) for z in np.arange(-19000, 19001, 60)])
    cz = COAST[(np.abs(COAST[:, 1]) < 2600)]
    keep = line[(line[:, 1] < cz[0, 1] - 250) | (line[:, 1] > cz[-1, 1] + 250)]
    c = np.concatenate([keep[keep[:, 1] < 0], coastline(24, False)[2:-2] if False else polyline(cz, 24), keep[keep[:, 1] > 0]])
    d, _ = coast_raster(FN, FHALF, c)
    in_ = np.maximum(d, 0)
    wx = X + fbm(X, Z, 5200, 3, seed=11) * 900; wz = Z + fbm(X, Z, 5200, 3, seed=12) * 900
    base = 70 + 300 * sstep(0, 1700, in_) + 180 * sstep(1200, 3600, in_) - 90 * np.exp(-((in_ - 5000) / 1100) ** 2) + 430 * sstep(5200, 9500, in_) - 160 * sstep(11000, 17000, in_)
    rng_ = fbm(wx, wz * 1.0, 3600, 5, seed=13, mode=1)
    base = base * (0.72 + 0.62 * rng_) + 120 * fbm(wx, wz, 2600, 4, seed=14) * sstep(300, 2500, in_)
    base = np.minimum(base, 60 + in_ * 0.42 + 40 * fbm(X, Z, 900, 3, seed=15))
    # two low islands near the horizon, clear of the glitter path under the sun
    isl = np.zeros_like(X)
    for ix, iz, rx, rz, hh, sd in ((-13600, -2600, 1500, 620, 150, 1), (-12100, -900, 420, 300, 60, 2), (-13900, 9300, 1900, 800, 210, 3)):
        q = np.hypot((X - ix) / rx, (Z - iz) / rz) + 0.35 * fbm(X, Z, 900, 4, seed=40 + sd)
        isl = np.maximum(isl, hh * (1 - q ** 2) * (0.75 + 0.5 * fbm(X, Z, 500, 3, seed=50 + sd)))
    return X, Z, d, base, isl


def sea_floor(d, x, z):
    """Depth (negative) from distance to the coast: rocky apron, shelf, then deeper."""
    o = np.maximum(-d, 0)
    return -(1.2 * sstep(0, 14, o) + 5.0 * sstep(8, 130, o) + 11 * sstep(90, 600, o) + 20 * sstep(500, 2200, o) + 34 * sstep(2000, 7000, o))


def far():
    r = load_road(); X, Z, d, base, isl = far_sketch(); cell = 2 * FHALF / FN
    # put the near sketch into the middle first
    n = 256; half = 2560.0
    t = near_sketch(r, resample(base, n, half, FHALF), n, half)
    m = np.maximum(np.abs(X), np.abs(Z)); w = 1 - sstep(1900, 2500, m)
    k = m < 2560
    b = base.copy(); b[k] = lerp(base[k], sample(t, X[k], Z[k], half), w[k])
    land = d > 0; h = np.where(land, np.maximum(b, 2), 0); sea = ~land
    edge = np.zeros_like(sea); edge[[0, -1]] = True; edge[:, [0, -1]] = True
    h0 = h + fbm(X, Z, 700, 5, seed=20) * 30 * sstep(0, 900, d)
    # coarse grids first, they set the big valleys
    q = FN // 4; dn = lambda a: a.reshape(q, 4, q, 4).mean((1, 3))
    hc, _ = evolve(dn(h0), dn(h), dn(sea * 1.0) > 0.5, cell * 4, 150, 0.30, 2000.0, 0.75, sigma=1700, hold=0.5, seed=1)
    log("far 256"); d2 = dn(h0)
    h1 = h0 + zoom(hc - d2, 4, order=1, mode="nearest", grid_mode=True); q2 = FN // 2; dn2 = lambda a: a.reshape(q2, 2, q2, 2).mean((1, 3))
    hc2, _ = evolve(dn2(h1), dn2(h), dn2(sea * 1.0) > 0.5, cell * 2, 60, 0.28, 1300.0, 0.78, sigma=1500, hold=0.45, seed=2)
    log("far 512"); h2 = h1 + zoom(hc2 - dn2(h1), 2, order=1, mode="nearest", grid_mode=True)
    h3, A = evolve(h2, h, sea, cell, 18, 0.26, 900.0, 0.8, sigma=1400, hold=0.35, seed=3)
    log("far 1024")
    f = np.where(land, np.maximum(h3, 1.0), np.maximum(sea_floor(d, X, Z), isl - 40))
    f = np.where(isl > 2, np.maximum(f, isl), f)
    save("far", h=f.astype(np.float32), d=d.astype(np.float32), sketch=b.astype(np.float32), area=A.astype(np.float32))
    save_view(f, cell, "dev_far.png")


# ------------------------------------------------------------------------------------------------ near world
def near():
    r = load_road(); fa = load("far"); fh = fa["h"].astype(float); n = 256; half = EDGE
    back = resample(np.maximum(fh, 0), n, half, FHALF)
    t = near_sketch(r, back, n, half); log("near sketch", t.shape, f"{t.min():.0f}..{t.max():.0f}")
    M = int(EDGE / 2); X, Z = grid(M, EDGE)                                               # 4 m cells, half a kilometre beyond the near world
    T = resample(t, M, EDGE, half); d, cl = coast_raster(M, EDGE); land = d > 0
    m = np.maximum(np.abs(X), np.abs(Z)); B = sample(fh, X, Z, FHALF); wb = sstep(2200, 2540, m)
    T = np.where(land, lerp(T, np.maximum(B, 2), wb), T)
    base = ~land; base[[0, -1]] = True; base[:, [0, -1]] = True
    S, D = nearest(r, X, Z, 260); dist = np.minimum(np.abs(D[..., 0]), 1e3).astype(float); strip = np.exp(-(dist / 26) ** 2)
    calm = 1 - 0.92 * np.exp(-(dist / 80) ** 2)
    lump = (fbm(X, Z, 620, 3, seed=59) * 34 + fbm(X, Z, 270, 3, seed=60) * 17) * sstep(20, 220, d) * calm * (1 - wb)
    T = np.where(land, np.maximum(T + lump, 1.5), np.maximum(cl, 1.0) * np.exp(np.minimum(d, 0) / 60))
    h = T + fbm(X, Z, 90, 4, seed=61) * 5 * sstep(0, 90, d) * calm * (1 - wb)
    dn = lambda a: a.reshape(M // 2, 2, M // 2, 2).mean((1, 3))
    b8 = dn(base * 1.0) > 0.5; b8[[0, -1]] = True; b8[:, [0, -1]] = True
    K = 0.17 * np.exp(0.75 * fbm(X, Z, 380, 4, seed=62)); K *= lerp(0.4, 1, sstep(0, 160, d)); K *= 1 - 0.6 * np.exp(-(dist / 40) ** 2)   # hard and soft beds
    DD = np.exp(0.5 * fbm(X, Z, 450, 3, seed=63))
    h8, _ = evolve(dn(h), dn(T), b8, 8.0, 130, dn(K), dn(DD) * 42.0, 0.85, sigma=165, hold=0.5, seed=5, pin=dn(strip) * 0.35); log("near 8 m")
    h = h + zoom(h8 - dn(h), 2, order=1, mode="nearest", grid_mode=True)
    h, A = evolve(h, T, base, 4.0, 20, K, DD * 28.0, 0.88, sigma=150, hold=0.35, seed=6, pin=strip * 0.35); log("near 4 m")
    h = np.where(land, gaussian_filter(h, 0.7), h)                                         # nothing real is smaller than two cells
    save("land", h=h.astype(np.float32), target=T.astype(np.float32), d=d.astype(np.float32), cliff=cl.astype(np.float32), area=A.astype(np.float32))
    save_view(np.where(land, h, -2), 4.0, "dev_near.png", r, EDGE)


def save_view(h, cell, name, r=None, half=HALF):
    from PIL import Image, ImageDraw
    s = shade(h, cell); lum = 0.25 + 0.85 * s
    t = np.clip((h - 0) / max(h.max(), 1), 0, 1)[..., None]
    c = lerp(np.array([150, 150, 96.0]), np.array([226, 200, 150.0]), t); c = np.where((h <= 0)[..., None], np.array([70, 104, 128.0]), c)
    im = Image.fromarray(np.clip(c * lum[..., None], 0, 255).astype(np.uint8))
    if r is not None:
        k = h.shape[0] / (2 * half); dr = ImageDraw.Draw(im); dr.line([((x + half) * k, (z + half) * k) for x, z in zip(r.x, r.z)], fill=(220, 40, 30), width=2)
    im.save(os.path.join(WORK, name))


if __name__ == "__main__":
    for a in sys.argv[1:] or ["far", "near"]: dict(far=far, near=near)[a]()
