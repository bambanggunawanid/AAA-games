"""Atlas pieces of nature.glb: twigs, plumes, blades, mats and flowers modelled leaf by leaf and baked flat, bark and wood as maps.

    python art/blender/nature_cells.py [names]      -> $DK_WORK/cells_nature.pkl (named cells are redone, the others kept) and tw_nature.png

Card space: x right, y along the twig (base at y = 0), z toward the viewer, metres.  Mats and litter are seen from above.
"""
import shrubs as SH
from shrubs import (np, math, TAU, norm, lerp, smoothstep, catmull, tube, fbm, worley, Soup, attrs, LEAF, STEM, CORD, FRUIT, lin, enc, blade, basis, shoot, bake_cell, fit, bough,
                    rod, bead, along, sidestep, leaf, fork, pickle, time, WORK, ATLAS)
import sys, os

U = 64                                   # sizes below are in units of 64 texels, the atlas is 32 x 32 of them
SIZES = dict(cea_1=(8, 8), cea_2=(8, 8), cea_c=(4, 4), man_1=(8, 8), man_2=(4, 8), man_c=(4, 4), plume_1=(4, 8), plume_2=(4, 8), pam_a=(2, 16), pam_b=(2, 16), reed=(2, 16), cattail=(1, 8),
             fern_1=(4, 8), fern_2=(4, 8), ice_m=(6, 6), ice_1=(4, 4), ice_2=(4, 4), ice_f=(1, 4), flower_1=(2, 2), flower_2=(2, 2), dock_1=(2, 4), dock_2=(2, 4), spike_1=(2, 8), spike_2=(2, 8),
             sow=(4, 8), sow_l=(2, 4), grass=(4, 4), litter=(6, 6), lone_1=(2, 2), lone_2=(1, 4), lone_3=(2, 2), bark=(6, 8), rings=(4, 4), drift=(4, 8), rock=(6, 6), man_bark=(2, 8), stem=(1, 8),
             v_pampas=(4, 4), v_reeds=(2, 4), v_ice_a=(4, 4), v_ice_b=(4, 4), v_ceanothus=(4, 4), v_manzanita=(4, 4))

CEA = dict(dark=lin(48, 66, 36), light=lin(82, 100, 50), tip=lin(110, 122, 60), stem=lin(104, 96, 62), dead=lin(128, 92, 56), under=lin(112, 122, 88))
MAN = dict(dark=lin(88, 104, 72), light=lin(124, 138, 94), tip=lin(150, 156, 104), stem=lin(122, 54, 36), dead=lin(150, 104, 60), under=lin(128, 138, 104))
FERN = dict(dark=lin(62, 82, 38), light=lin(98, 116, 52), tip=lin(122, 134, 62), stem=lin(110, 92, 56), dead=lin(136, 98, 56), under=lin(110, 122, 74))
DOCK = dict(dark=lin(78, 92, 46), light=lin(112, 122, 62), tip=lin(134, 104, 58), stem=lin(128, 92, 60), dead=lin(150, 96, 56), under=lin(116, 124, 80))
SOW = dict(dark=lin(80, 96, 54), light=lin(116, 130, 72), tip=lin(140, 148, 88), stem=lin(126, 126, 78), dead=lin(150, 118, 70), under=lin(130, 140, 100))
OAKD = dict(dark=lin(112, 82, 54), light=lin(162, 128, 86), tip=lin(178, 150, 106), stem=lin(110, 86, 62), dead=lin(104, 74, 52), under=lin(158, 134, 100))


def strap(S, P, W, c0, c1, rng, n=(0, 0, 1), cup=0.25, rough=0.55, trans=0.5, prof=None, rib=0.18):
    """A long parallel-veined blade along the polyline P: five columns, a pale midrib, colour from c0 (base) to c1 (tip)."""
    P = np.asarray(P, float); s = np.linspace(0, 1, len(P)); w = W / 2 * (np.clip(1.02 - s ** 2.6, 0.02, 1) * (0.72 + 0.28 * smoothstep(0, 0.12, s)) if prof is None else prof(s)); t = norm(np.gradient(P, axis=0))
    b = norm(np.cross(t, np.asarray(n, float))); up = np.cross(b, t); T = np.array([-1, -0.5, 0, 0.5, 1.0]); V = P[:, None] + b[:, None] * (T[None] * w[:, None])[..., None] + up[:, None] * (cup * w[:, None] * T[None] ** 2)[..., None]
    i = np.arange(len(P) - 1)[:, None] * 5 + np.arange(4)[None]; q = np.stack([i, i + 1, i + 6, i + 5], -1).reshape(-1, 4); tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    c = lerp(np.asarray(c0), np.asarray(c1), s[:, None])[:, None] * (1 + rib * np.array([0.4, -0.5, 1.4, -0.5, 0.4]))[None, :, None] * rng.uniform(0.86, 1.14); S.add(V.reshape(-1, 3), tri, attrs(len(P) * 5, c.reshape(-1, 3), rough, trans, np.repeat(s, 5), np.tile(T, len(P)), CORD, rng.random()))


def finger(S, p, d, L, r, c0, c1, rng, bend=(0, 0, 0.5), sides=3, trans=0.16, rough=0.40):
    """A succulent leaf: three-sided, fat in the middle, turning up to a reddish tip."""
    P = shoot(p, d, L, rng, bend=0.9, wob=0.08, n=6, up=norm(np.asarray(bend, float) + 1e-6)); V, T, st = tube(P, r * np.array([0.72, 0.98, 1.0, 0.92, 0.66, 0.10]), sides); s = st[:, :1]; c = lerp(np.asarray(c0), np.asarray(c1), smoothstep(0.45, 1.0, s)) * rng.uniform(0.84, 1.16)
    S.add(V, T, attrs(len(V), c * (0.72 + 0.28 * smoothstep(0, 0.4, s)), rough, trans, st[:, 0], st[:, 1], CORD, rng.random()))


# ================================================================================================ bushes
def cea_sprig(seed, s=0.40, sides=9, flowers=0.9):
    """Ceanothus: small glossy leaves on green shoots, every shoot ending in a cone of tiny blue flowers."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.12, 0.12), 1, 0.02), s * 0.76, rng, bend=0.25, wob=0.11, n=11); runs = [(main, 0.0032)]; sg = 1
    for k in range(sides):
        f = 0.10 + 0.82 * (k + rng.uniform(-0.3, 0.3)) / sides; p, t = along(main, f); sg = -sg; L = s * (0.46 - 0.24 * f) * rng.uniform(0.75, 1.2); q = shoot(p, sidestep(t, math.radians(rng.uniform(30, 58)), rng, sg, 0.6), L, rng, bend=0.7, wob=0.11, n=7); runs.append((q, 0.0018)); s2 = 1
        for g in np.arange(0.35, 0.9, 0.045 / max(L, 0.03)):
            s2 = -s2; p2, t2 = along(q, g); runs.append((shoot(p2, sidestep(t2, math.radians(rng.uniform(30, 55)), rng, s2, 0.8), L * 0.42 * (1.15 - 0.6 * g) * rng.uniform(0.7, 1.2), rng, bend=0.7, wob=0.1, n=5), 0.0011))
    for P, r in runs:
        rod(S, P, r, r * 0.5, CEA["stem"], rng, 5, c1=lerp(CEA["stem"], CEA["light"], 0.5)); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(4, int(L / 0.0075)); fl = rng.random() < flowers; top = 0.80 if fl else 1.0
        for k in range(n):
            f = 0.08 + 0.92 * (k + rng.random()) / n
            if f > top:
                continue
            p, t = along(P, f); L_ = rng.uniform(0.020, 0.033); d = sidestep(t, math.radians(rng.uniform(32, 74)), rng, None, 0.9); leaf(S, p, d, norm(np.array([0, 0, 0.9]) + t * 0.3 + rng.normal(size=3) * 0.42), L_, L_ * rng.uniform(0.50, 0.64), rng, CEA, rows=7, teeth=0.08, widest=0.5, blunt=0.6, rough=0.34, trans=0.40, age=0.1 + 0.6 * rng.random() + 0.3 * smoothstep(0.7, 1, f))
        if fl:                                          # the panicle: tight buds at the tip, open flowers below
            p0, t = along(P, 0.78); H = rng.uniform(0.045, 0.078) * (1.15 if r > 0.0015 else 0.80); W = H * rng.uniform(0.24, 0.32); m = int(230 * H / 0.06); ax = norm(t + (0, 0.5, 0.15)); u = norm(np.cross(ax, (0.3, 0.1, 1))); v = np.cross(ax, u); hue = rng.random()
            for i in range(m):
                h = rng.random() ** 0.85; a = rng.uniform(0, TAU); q = p0 + ax * h * H + (u * math.cos(a) + v * math.sin(a)) * W * (1 - h ** 1.6 * 0.88) * math.sqrt(rng.uniform(0.35, 1.0)) * (0.8 + 0.2 * math.sin(a * 3 + h * 9))
                c = lerp(lin(74, 88, 168), lin(128, 142, 218), np.clip(rng.random() * 0.75 + 0.25 * hue, 0, 1)); c = lerp(c, lin(170, 178, 226), 0.8) if rng.random() < 0.12 else c; bead(S, q, rng.uniform(0.0013, 0.0024) * (1 - 0.35 * h), c, rng, 0.75, 0.45, CORD, (5, 3))
    return S


def man_sprig(seed, s=0.42, sides=7, berries=2):
    """Manzanita: stiff oval grey-green leaves held upright on smooth red twigs."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.15, 0.15), 1, 0.02), s * 0.78, rng, bend=0.2, wob=0.20, n=10); runs = [(main, 0.0042)]; sg = 1
    for k in range(sides):
        f = 0.14 + 0.78 * (k + rng.uniform(-0.3, 0.3)) / sides; p, t = along(main, f); sg = -sg; L = s * (0.44 - 0.22 * f) * rng.uniform(0.75, 1.2); q = shoot(p, sidestep(t, math.radians(rng.uniform(34, 66)), rng, sg, 0.55), L, rng, bend=0.8, wob=0.18, n=7); runs.append((q, 0.0024)); s2 = 1
        for g in (0.4, 0.68):
            s2 = -s2; p2, t2 = along(q, g); runs.append((shoot(p2, sidestep(t2, math.radians(rng.uniform(35, 60)), rng, s2, 0.8), L * 0.5 * rng.uniform(0.7, 1.2), rng, bend=0.8, wob=0.14, n=5), 0.0016))
    for i, (P, r) in enumerate(runs):
        rod(S, P, r, r * 0.6, lin(98, 42, 30), rng, 6, 0.45, c1=lin(126, 68, 46)); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(4, int(L / 0.0105)); sg = 1
        for k in range(n):
            f = 0.22 + 0.78 * (k + rng.random()) / n; p, t = along(P, f); sg = -sg; L_ = rng.uniform(0.030, 0.044); d = sidestep(t, math.radians(rng.uniform(25, 62)), rng, sg, 0.8); leaf(S, p, norm(d + (0, 0.35, 0)), norm(np.array([rng.normal(0, 0.7), rng.normal(0, 0.25), 0.8])), L_, L_ * rng.uniform(0.56, 0.70), rng, MAN, rows=9, widest=0.48, blunt=0.55, cup=(0.05, 0.3), arch=(0.0, 0.2), rough=0.42, trans=0.40, petiole=0.16)
        if i and i <= berries:
            for _ in range(9):
                q = P[-1] + rng.normal(size=3) * (0.013, 0.010, 0.008) + (0, 0.008, 0.008); rod(S, np.array([P[-1], q]), 0.0006, 0.0005, lin(130, 70, 46), rng, 3); bead(S, q, rng.uniform(0.0034, 0.0046), lerp(lin(142, 78, 44), lin(176, 112, 64), rng.random()), rng, 0.4, 0.05, FRUIT, (8, 6))
    return S


# ================================================================================================ pampas, reeds, fern
def plume(seed, h=0.72):
    """Pampas plume: a soft one-sided torch of silky side branches."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (0.0, 1, 0), h * 0.90, rng, bend=0.0, wob=0.02, n=14); x = np.linspace(0, 1, 14); main[:, 0] += 0.05 * x ** 2.4 * rng.choice([-1, 1]); lean = np.sign(main[-1, 0]); rod(S, main, 0.0030, 0.0012, lin(196, 176, 128), rng, 5, trans=0.2)
    for k in range(190):
        f = 0.07 + 0.92 * ((k + rng.random()) / 190) ** 0.92; p, t = along(main, f); L = h * (0.06 + 0.185 * np.sin(math.pi * min(f * 0.80 + 0.16, 1.0)) ** 0.9) * rng.uniform(0.7, 1.2); d = sidestep(t, math.radians(rng.uniform(14, 48)), rng, rng.choice([-1, 1]), 0.9)
        q = shoot(p, norm(d + (lean * 0.12, 0, 0)), L, rng, bend=0.25, wob=0.06, n=6, up=(lean * 0.6, 0.5, 0)); q[:, 1] -= 0.18 * L * np.linspace(0, 1, 6) ** 2.5; u = rng.random(); c0 = lerp(lin(204, 184, 146), lin(226, 210, 178), u); rod(S, q, 0.0012, 0.0008, c0, rng, 3, 0.9, CORD, 0.7)
        for i in range(int(L / 0.0042)):
            g = rng.uniform(0.06, 1); b, tt = along(q, g); e = sidestep(tt, math.radians(rng.uniform(10, 46)), rng, None, 1.0); c = lerp(c0, lin(240, 230, 208), rng.random() * 0.8); rod(S, np.array([b, b + e * (l := rng.uniform(0.008, 0.024)) * 0.55, b + (e + tt * 0.5) * l * 0.9]), 0.00135, 0.0008, c, rng, 3, 0.9, CORD, 0.92)
    return S


def pam_blades(seed, dry=False, h=1.6, w=0.10, n=9):
    """A lock of the long arching pampas leaves, combed parallel."""
    rng = np.random.default_rng(seed); S = Soup()
    for k in range(n):
        x = (k + 0.5) / n - 0.5; L = h * rng.uniform(0.62, 0.99) * (1 - 0.25 * abs(x) * 2); y = np.linspace(0, 1, 16); P = np.stack([x * w * (0.45 + 0.42 * np.sin(y * 2.2 + rng.uniform(-0.4, 0.4))) + rng.normal(0, 0.003) * np.sin(y * 7), y * L, rng.uniform(-0.006, 0.006) + 0 * y], 1); u = rng.random()
        a, b = (lerp(lin(150, 124, 78), lin(184, 158, 108), u), lerp(lin(178, 150, 100), lin(206, 184, 138), u)) if dry or rng.random() < 0.18 else (lerp(lin(98, 110, 66), lin(124, 132, 82), u), lerp(lin(128, 134, 82), lin(168, 158, 102), u)); strap(S, P, rng.uniform(0.0095, 0.0150), a, b, rng, (rng.normal(0, 0.5), 0, 1), 0.5, 0.55, 0.62)
    return S


def reed_blades(seed, h=1.5, w=0.09, n=4):
    rng = np.random.default_rng(seed); S = Soup()
    for k in range(n):
        x = (k + 0.5) / n - 0.5; L = h * rng.uniform(0.72, 0.99); y = np.linspace(0, 1, 16); P = np.stack([x * w * (0.40 + 0.40 * y) + 0.004 * np.sin(y * 4 + rng.uniform(0, 6)), y * L, 0 * y + rng.uniform(-0.004, 0.004)], 1); u = rng.random(); dry = k == 2
        strap(S, P, rng.uniform(0.016, 0.021), lerp(lin(98, 116, 58), lin(120, 130, 70), u) if not dry else lin(158, 128, 80), lin(192, 164, 110) if dry else lerp(lin(120, 136, 66), lin(166, 156, 88), u), rng, (rng.normal(0, 0.3), 0, 1), 0.35, 0.48, 0.55, lambda s: np.clip(1.0 - smoothstep(0.72, 1.02, s), 0.02, 1), 0.10)
    return S


def frond(seed, h=0.72, pairs=36):
    """Sword fern: one long blade with toothed side leaflets, folded a little along its rib."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (0, 1, 0), h * 0.96, rng, bend=0.0, wob=0.03, n=20); rod(S, main, 0.0026, 0.0008, lin(118, 92, 54), rng, 5, c1=lin(112, 120, 58))
    for k in range(pairs):
        f = 0.10 + 0.88 * k / (pairs - 1); p, t = along(main, f); L = h * 0.225 * (np.sin(math.pi * (0.14 + 0.84 * f)) ** 0.75) + 0.004
        for sg in (-1, 1):
            if rng.random() < 0.03:
                continue
            o = np.array([-t[1], t[0], 0.0]) * sg; d = norm(o + t * rng.uniform(0.10, 0.34) + (0, 0, rng.uniform(-0.15, 0.25))); l = L * rng.uniform(0.86, 1.06); leaf(S, p, d, norm(np.array([-o[0] * 0.25, 0.1, 1.0]) + rng.normal(size=3) * 0.16), l, max(l * 0.16, h * 0.021), rng, FERN, rows=11, teeth=0.22, widest=0.30, blunt=0.5, cup=(0.1, 0.4), arch=(0.05, 0.25), rough=0.44, trans=0.62, age=0.2 + 0.6 * rng.random(), petiole=0.02, yellow=0.02, dead=0.05)
    return S


# ================================================================================================ ice plant
ICE = [(lin(84, 108, 58), lin(140, 116, 68)), (lin(104, 126, 70), lin(170, 92, 66)), (lin(116, 134, 82), lin(148, 150, 86)), (lin(126, 92, 58), lin(176, 74, 58))]


def ice_mat(seed, size=1.0, n=1000):
    """The mat from above: pairs of fingers on runners, the oldest red, straw and dead leaves showing between them, a ragged edge."""
    rng = np.random.default_rng(seed); S = Soup(); half = size / 2; ph = rng.uniform(0, TAU, 4); edge = lambda a: half * (0.80 + 0.09 * np.sin(3 * a + ph[0]) + 0.06 * np.sin(5 * a + ph[1]) + 0.04 * np.sin(9 * a + ph[2]))
    a = np.linspace(0, TAU, 73)[:-1]; R = edge(a) * 0.90; V = np.concatenate([[[0, half, -0.05]], np.stack([np.cos(a) * R, half + np.sin(a) * R, 0 * a - 0.05], 1)]); S.add(V, np.array([[0, 1 + i, 1 + (i + 1) % 72] for i in range(72)]), attrs(73, lin(92, 78, 50), 0.95, 0, 0.5, 0.5, STEM, 0.1))
    for k in range(260):                                # litter under the leaves
        r = edge(b := rng.uniform(0, TAU)) * math.sqrt(rng.random()); p = np.array([math.cos(b) * r, half + math.sin(b) * r, rng.uniform(-0.045, -0.03)]); d = norm(rng.normal(size=3) * (1, 1, 0.1)); strap(S, shoot(p, d, rng.uniform(0.03, 0.09), rng, 0.2, 0.1, 4), rng.uniform(0.004, 0.009), lin(150, 122, 80), lin(178, 150, 104), rng)
    for k in range(n):
        b = rng.uniform(0, TAU); r = edge(b) * math.sqrt(rng.random()) * 0.98; p = np.array([math.cos(b) * r, half + math.sin(b) * r, rng.uniform(-0.03, 0.03)]); az = rng.uniform(0, TAU); pal = ICE[int(rng.choice(4, p=(0.38, 0.30, 0.24, 0.08)))]
        for sg in (0, math.pi):
            e = rng.uniform(0.3, 1.2); d = np.array([math.cos(az + sg) * math.cos(e), math.sin(az + sg) * math.cos(e), math.sin(e)]); finger(S, p, d, rng.uniform(0.060, 0.098), rng.uniform(0.0082, 0.0112), pal[0] * 1.15, pal[1] * 1.15, rng, (0, 0, 1))
    return S


def ice_sprig(seed, s=0.20, flower=False, n=34):
    """The same from the side: what the edge and the back light show."""
    rng = np.random.default_rng(seed); S = Soup()
    for k in range(n):
        x = (k + 0.5) / n - 0.5 + rng.normal(0, 0.03); a = x * 1.7 + rng.normal(0, 0.28); p = np.array([x * s * 0.66, rng.uniform(0.0, 0.028), rng.uniform(-0.02, 0.02)]); pal = ICE[int(rng.choice(4, p=(0.34, 0.32, 0.24, 0.10)))]; d = np.array([math.sin(a), math.cos(a), rng.uniform(-0.3, 0.5)])
        finger(S, p, d, rng.uniform(0.070, 0.115) * (1 - 0.35 * abs(x) * 2), rng.uniform(0.0070, 0.0096), pal[0] * 1.1, pal[1] * 1.1, rng, (0, 1, 0))
    if flower:
        c = np.array([0.01, s * 0.70, 0.02]); rod(S, np.array([(0, 0.02, 0), (0.004, s * 0.36, 0.01), c]), 0.004, 0.006, lin(116, 128, 78), rng, 6); petals(S, c, norm((0.15, 0.8, 0.62)), 0.040, rng, 1.0)
    return S


def petals(S, c, up, R, rng, tone=1.0):
    u = norm(np.cross(up, (0.3, 0.2, 1))); v = np.cross(up, u)
    for lay, (m, e, l) in enumerate(((34, 0.10, 1.0), (30, 0.38, 0.90), (22, 0.72, 0.66))):
        for k in range(m):
            a = TAU * (k + rng.uniform(-0.3, 0.3)) / m; o = u * math.cos(a) + v * math.sin(a); d = norm(o * math.cos(e) + up * math.sin(e)); L = R * l * rng.uniform(0.86, 1.05); p = c + o * R * 0.18; P = np.array([p, p + d * L * 0.5 + up * 0.03 * R, p + d * L * 0.88 - up * 0.02 * R])
            strap(S, P, R * 0.105, lin(232, 176, 206), lerp(lin(200, 40, 138), lin(226, 86, 170), rng.random()) * tone, rng, up, 0.2, 0.6, 0.72, lambda s: np.interp(s, [0, 0.4, 1], [0.6, 1.0, 0.55]), 0.06)
    for k in range(70):
        a = rng.uniform(0, TAU); r = R * 0.22 * math.sqrt(rng.random()); bead(S, c + (u * math.cos(a) + v * math.sin(a)) * r + up * R * rng.uniform(0.02, 0.14), R * 0.035, lerp(lin(226, 190, 80), lin(238, 222, 140), rng.random()), rng, 0.8, 0.3, CORD, (5, 3))


def flower_top(seed, size=0.09, tone=1.0):
    rng = np.random.default_rng(seed); S = Soup(); petals(S, np.array([0, size / 2, 0]), np.array([0, 0, 1.0]), size * 0.40, rng, tone); return S


# ================================================================================================ weeds
def dock_leaf(seed, h=0.30, old=False):
    rng = np.random.default_rng(seed); S = Soup(); pal = dict(DOCK, dark=lin(120, 84, 50), light=lin(166, 118, 66)) if old else DOCK; V, T, s, t = blade(h * 0.84, h * 0.30, rows=41, cup=0.25, arch=0.04, widest=0.42, blunt=0.75)
    V[:, 2] += 0.012 * np.sin(s * 46 + 1.5 * np.sign(t)) * np.abs(t) ** 2; V[:, 0] *= 1 + 0.10 * np.sin(s * 46 + 0.8 + np.sign(t)) * np.abs(t); V[:, 1] += h * 0.13; c = lerp(pal["dark"], pal["light"], 0.5 + 0.3 * rng.random()); c = lerp(c, lin(150, 74, 44), (0.55 * smoothstep(0.55, 1.0, np.abs(t)) * smoothstep(0.2, 0.9, s))[:, None])
    S.add(V, T, attrs(len(V), c, 0.42, 0.55, s, t, LEAF, 0.3)); rod(S, np.array([(0, 0, 0), (0.002, h * 0.07, 0.002), (0, h * 0.16, 0)]), 0.0042, 0.003, lin(150, 84, 58), rng, 6); return S


def dock_spike(seed, h=0.50):
    """Curly dock gone to seed: whorls of papery rust-red fruit up the stalk and its side branches."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (0, 1, 0), h * 0.97, rng, bend=0.0, wob=0.04, n=14); runs = [(main, 0.0028)]
    for k in range(7):
        p, t = along(main, 0.05 + 0.085 * k); runs.append((shoot(p, sidestep(t, math.radians(rng.uniform(12, 24)), rng, 1 if k % 2 else -1, 0.5), h * rng.uniform(0.16, 0.34), rng, bend=0.5, wob=0.05, n=7), 0.0015))
    for P, r in runs:
        rod(S, P, r, r * 0.5, lin(136, 82, 52), rng, 5); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        for f in np.arange(0.10, 1.0, 0.0095 / L):
            p, t = along(P, f)
            for _ in range(rng.integers(8, 14)):
                d = sidestep(t, math.radians(rng.uniform(40, 100)), rng, None, 1.0); q = p + d * rng.uniform(0.002, 0.0105) * (1.1 - 0.5 * f); c = lerp(lin(126, 62, 38), lin(182, 108, 66), rng.random()); L_ = rng.uniform(0.0055, 0.0088); leaf(S, q, norm(d - t * 0.4 + rng.normal(size=3) * 0.4), rng.normal(size=3) + (0, 0, 0.8), L_, L_ * 0.95, rng, dict(dark=c, light=c * 1.25, tip=c * 1.3, dead=c * 0.7), rows=4, rough=0.75, trans=0.55, yellow=0, dead=0.1)
    return S


def sow_sprig(seed, h=0.50):
    """Sow thistle: hollow stem, jagged clasping leaves, small yellow heads and a few white seed clocks."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (0.03, 1, 0), h * 0.74, rng, bend=0.0, wob=0.06, n=12); rod(S, main, 0.0042, 0.0022, lin(140, 118, 82), rng, 6, c1=SOW["stem"])
    for k in range(13):
        f = 0.03 + 0.80 * k / 13; p, t = along(main, f); L = h * (0.29 - 0.17 * f) * rng.uniform(0.85, 1.15); jag(S, p, sidestep(t, math.radians(rng.uniform(42, 78)), rng, 1 if k % 2 else -1, 0.8), norm(np.array([0, 0.35, 1.0]) + rng.normal(size=3) * 0.4), L, rng)
    for k in range(9):
        p, t = along(main, 0.68 + 0.036 * k); e = shoot(p, sidestep(t, math.radians(rng.uniform(16, 46)), rng, 1 if k % 2 else -1, 0.7), h * rng.uniform(0.10, 0.21), rng, bend=0.6, wob=0.06, n=5); rod(S, e, 0.0015, 0.0012, SOW["stem"], rng, 4); c = e[-1]; up = norm(e[-1] - e[-2] + (0, 0.2, 0.7))
        u = norm(np.cross(up, (0.3, 0.2, 1))); v = np.cross(up, u); rod(S, np.array([c - up * 0.006, c, c + up * 0.004]), 0.0028, 0.0050, SOW["dark"], rng, 7)
        if k < 6:
            for i in range(52):
                a = rng.uniform(0, TAU); l = rng.uniform(0.005, 0.0125); o = u * math.cos(a) + v * math.sin(a); q = c + up * 0.004; strap(S, np.array([q, q + (o * 0.9 + up * 0.55) * l, q + (o * 1.35 + up * 0.5) * l]), 0.0022, lin(214, 160, 40), lerp(lin(228, 180, 44), lin(240, 208, 84), rng.random()), rng, up, 0.1, 0.6, 0.7, lambda s: 0 * s + 1)
        else:
            for i in range(170):
                d = norm(rng.normal(size=3) + up * 0.5); rod(S, np.array([c + d * 0.003, c + d * 0.0125]), 0.00055, 0.00075, lin(228, 222, 208), rng, 3, 0.9, CORD, 0.9)
    return S


def jag(S, p, d, n, L, rng, pal=SOW):
    """A lobed dandelion kind of leaf: big back-pointing teeth cut into a narrow blade."""
    V, T, s, t = blade(L, L * 0.40, rows=27, cup=0.4, arch=0.35, widest=0.62, blunt=0.62); k = (s * 6.0) % 1.0; cut = 0.36 + 0.64 * np.where(k < 0.75, k / 0.75, 1 - (k - 0.75) / 0.25) ** 0.9; cut = np.where(s > 0.86, np.maximum(cut, 0.8), cut); edge = np.abs(t) > 0.9; mid = (np.abs(t) > 0.3) & ~edge
    V[:, 0] *= np.where(edge, cut, np.where(mid, 0.75 + 0.35 * (cut - 0.6), 1)); V[:, 1] -= np.where(edge, L * 0.03, 0); M = basis(norm(d), n); c = lerp(pal["dark"], pal["light"], rng.random()) * rng.uniform(0.9, 1.1); c = lerp(c, pal["dead"], 0.8) if rng.random() < 0.10 else c
    S.add(V @ M.T + p, T, attrs(len(V), c, 0.5, 0.58, s, t, LEAF, rng.random()))


def sow_leaf(seed, h=0.24):
    rng = np.random.default_rng(seed); S = Soup(); jag(S, np.zeros(3), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), h * 0.95, np.random.default_rng(seed + 40)); return S


def grass_card(seed, h=0.36, n=120):
    """Dry annual grass that comes with every weed: thin stems, a few seed heads."""
    rng = np.random.default_rng(seed); S = Soup()
    for k in range(n):
        x = rng.normal(0, 0.15); L = h * rng.uniform(0.35, 0.98) * (1 - 0.5 * min(abs(x) * 2, 1)); a = x * 1.1 + rng.normal(0, 0.22); P = shoot((x * h * 0.55, 0, rng.normal(0, 0.02)), (math.sin(a), math.cos(a), rng.normal(0, 0.15)), L, rng, bend=-0.5 * abs(a), wob=0.05, n=9); u = rng.random(); g = rng.random() < 0.20
        strap(S, P, rng.uniform(0.0026, 0.0048), lin(112, 116, 62) if g else lerp(lin(150, 120, 74), lin(182, 152, 98), u), lin(150, 142, 82) if g else lerp(lin(190, 160, 104), lin(218, 194, 142), u), rng, (rng.normal(0, 0.5), 0, 1), 0.5, 0.7, 0.55)
        if u < 0.35:
            for i in range(9):
                p, t = along(P, 0.99 - 0.022 * i); d = sidestep(t, 0.45, rng, 1 if i % 2 else -1, 0.4); strap(S, np.array([p, p + d * 0.006, p + d * 0.013]), 0.0026, lin(196, 164, 108), lin(222, 198, 146), rng, (0, 0, 1), 0.3, 0.7, 0.6)
    return S


# ================================================================================================ litter
def fallen(S, p, az, rng, z, kind=None, k=1.0):
    """One dead leaf lying on the ground: live oak (small, curled), eucalyptus (long sickle), or a crumb."""
    d = np.array([math.cos(az), math.sin(az), rng.normal(0, 0.08)]); n = norm(np.array([rng.normal(0, 0.22), rng.normal(0, 0.22), rng.choice([1.0, -1.0], p=(0.7, 0.3))])); kind = rng.choice(3, p=(0.62, 0.20, 0.18)) if kind is None else kind; p = np.array([p[0], p[1], z])
    if kind == 0:
        L = rng.uniform(0.045, 0.070) * k; leaf(S, p, d, n, L, L * rng.uniform(0.42, 0.56), rng, OAKD, rows=11, teeth=0.14, cup=(-0.5, 0.9), arch=(-0.3, 0.6), rough=0.72, trans=0.20, yellow=0.12, dead=0.2)
    elif kind == 1:
        L = rng.uniform(0.10, 0.15) * k; c = lerp(lin(146, 116, 82), lin(178, 146, 104), rng.random()); c = lerp(c, lin(158, 92, 62), 0.5 * (rng.random() < 0.35)); a = np.linspace(0, 1, 10); sd = np.cross((0, 0, 1.0), d); P = p + d * (a * L)[:, None] + sd * (0.16 * L * a ** 2 * rng.choice([-1, 1]))[:, None] + np.array([0, 0, 1.0]) * (0.006 * np.sin(a * 3))[:, None]; strap(S, P, L * 0.145, c, c * 1.12, rng, n, 0.35, 0.6, 0.2, lambda s: np.sin(math.pi * np.clip(s * 0.94 + 0.04, 0, 1)) ** 0.75, 0.25)
    else:
        L = rng.uniform(0.018, 0.034) * k; leaf(S, p, d, n, L, L * 0.6, rng, dict(OAKD, dark=lin(94, 72, 50)), rows=5, cup=(0, 1.0), rough=0.8, trans=0.1, dead=0.4)


def litter_mat(seed, size=1.30, n=560):
    rng = np.random.default_rng(seed); S = Soup(); half = size / 2; C = [(rng.uniform(-0.28, 0.28) * size, rng.uniform(-0.24, 0.24) * size, rng.uniform(0.10, 0.24) * size) for _ in range(6)]
    def spot():
        while True:
            c = C[rng.integers(6)]; q = rng.normal(size=2) * c[2] * 0.75 + c[:2]
            if math.hypot(*q) < half * 0.93:
                return q
    for k in range(int(n * 0.7)):                       # crumbs and grit
        q = spot(); bead(S, np.array([q[0], q[1] + half, 0.001]), rng.uniform(0.002, 0.0045), lerp(lin(104, 80, 56), lin(160, 128, 88), rng.random()), rng, 0.9, 0, CORD, (5, 3))
    for k in range(26):
        q = spot(); a = rng.uniform(0, TAU); fork(S, np.array([q[0], q[1] + half, 0.004]), np.array([math.cos(a), math.sin(a), 0]), rng.uniform(0.05, 0.13), rng.uniform(0.0016, 0.0030), 1, rng, lin(102, 80, 60), lin(150, 128, 102), rmin=0.0015, flat=0.1)
    for k in range(n):
        q = spot(); fallen(S, (q[0], q[1] + half), rng.uniform(0, TAU), rng, 0.003 + 0.022 * k / n)
    return S


def lone(seed, kind, size):
    rng = np.random.default_rng(seed); S = Soup(); fallen(S, (0, 0.003), math.pi / 2 - (0.0 if kind else 0.0), rng, 0.0, kind, 1.0); return S


# ================================================================================================ wood and bark
def relief(H, sx, sy):
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (2 * sx); gy = -(np.roll(H, -1, 0) - np.roll(H, 1, 0)) / (2 * sy); return norm(np.stack([-gx, -gy, np.ones_like(gx)], -1))


def flat(rgb, n, ao, rough, trans=0.0):
    h, w = ao.shape; return dict(rgb=enc(np.clip(rgb, 0, 1)), a=np.ones((h, w), np.float32), n=n, ao=np.clip(ao, 0, 1), rough=np.clip(np.broadcast_to(rough, (h, w)), 0.25, 0.97), trans=np.full((h, w), trans))


def bark_map(w, h, seed=3):
    """Thick furrowed bark of a fallen oak, 1.3 m around and 1.4 m long, moss and lichen in patches. Mirrored end to end."""
    wx = fbm(w, h, 3, 3, 4, 0.55, seed) * 0.9; F1 = worley(w, h, 21, 5, seed + 1, (wx, wx * 0.5)); d = F1[1] - F1[0]; plate = smoothstep(0.0, 0.30, d); fib = fbm(w, h, 34, 7, 4, 0.6, seed + 2); big = fbm(w, h, 2, 2, 4, 0.55, seed + 5); fine = fbm(w, h, 60, 60, 3, 0.6, seed + 7)
    H = 0.016 * plate + 0.004 * fib * plate + 0.0012 * fine; c = lerp(lin(60, 51, 43), lerp(lin(92, 80, 66), lin(124, 112, 94), np.clip(0.5 + fib * 0.8 + big * 0.4, 0, 1)[..., None]), plate[..., None]); c = c * (1 + 0.22 * fine)[..., None]
    lich = smoothstep(0.16, 0.30, fbm(w, h, 7, 7, 4, 0.6, seed + 9)) * plate; c = lerp(c, lin(158, 160, 132) * (1 + 0.3 * fine)[..., None], (0.62 * lich)[..., None]); moss = smoothstep(0.02, 0.26, fbm(w, h, 3, 3, 5, 0.6, seed + 11) + 0.25 * (0.5 - plate)); c = lerp(c, lerp(lin(66, 74, 34), lin(112, 114, 50), np.clip(0.5 + fine + 0.5 * fib, 0, 1)[..., None]), (0.80 * moss)[..., None])
    return flat(c, relief(H + 0.004 * moss * (0.6 + fine), 1.3 / w, 1.4 / h), 0.42 + 0.58 * smoothstep(0, 0.35, d), 0.86 + 0.08 * moss)


def rings_map(n, seed=5):
    """Sawn face of a trunk: rings, heart cracks, a rim of bark, weathered grey."""
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1; a = np.arctan2(y, x); wob = fbm(n, n, 4, 4, 4, 0.5, seed); r = np.hypot(x * 1.02, y) * (1 + 0.05 * np.sin(2 * a + 1) + 0.03 * np.sin(5 * a)) + 0.03 * wob; fine = fbm(n, n, 40, 40, 3, 0.6, seed + 1); big = fbm(n, n, 3, 3, 4, 0.55, seed + 2)
    ring = 0.5 + 0.5 * np.sin(r ** 0.85 * 88 + 1.5 * wob); c = lerp(lin(128, 104, 78), lin(172, 148, 114), np.clip(0.25 + 0.55 * ring + 0.4 * big, 0, 1)[..., None]); c = lerp(c, lin(112, 78, 52), (0.55 * smoothstep(0.42, 0.10, r))[..., None]); c = c * (1 + 0.18 * fine)[..., None]
    k = np.abs(((a * 7 / TAU + 0.05 * np.sin(r * 9) + 0.04 * wob) % 1.0) - 0.5); crack = smoothstep(0.020, 0.004, k * r / (1.25 - r)) * smoothstep(0.80, 0.55, r) * (np.floor(a * 7 / TAU + 0.05 * np.sin(r * 9) + 0.04 * wob) % 3 != 1); c = lerp(c, lin(42, 32, 25), (0.85 * crack)[..., None]); bark = smoothstep(0.88, 0.92, r); c = lerp(c, lin(74, 62, 50) * (1 + 0.5 * fine)[..., None], bark[..., None])
    return flat(c, relief(0.0012 * ring - 0.006 * crack + 0.001 * fine + 0.002 * bark, 0.6 / n, 0.6 / n), (1 - 0.6 * crack), 0.84)


def drift_map(w, h, seed=8):
    """Sea-bleached wood: silver grain that flows round knots, long checks."""
    X = fbm(w, h, 2, 3, 3, 0.5, seed) * 0.8; gr = fbm(w, h, 22, 4, 4, 0.62, seed + 1, (X, 0 * X)); big = fbm(w, h, 2, 4, 4, 0.55, seed + 2); fine = fbm(w, h, 60, 40, 3, 0.6, seed + 3); check = smoothstep(0.055, 0.0, np.abs(fbm(w, h, 10, 2, 3, 0.55, seed + 4, (X, 0 * X)))) * smoothstep(-0.10, 0.25, big + 0.1)
    c = lerp(lin(126, 112, 94), lin(190, 178, 156), np.clip(0.55 + 0.75 * gr + 0.4 * big, 0, 1)[..., None]); c = lerp(c, lin(152, 124, 92), (0.45 * smoothstep(0.1, 0.5, -big))[..., None]); c = lerp(c, lin(66, 54, 44), (0.75 * check)[..., None]) * (1 + 0.14 * fine)[..., None]
    return flat(c, relief(0.0020 * gr - 0.0045 * check + 0.0005 * fine, 0.5 / w, 1.0 / h), 1 - 0.5 * check, 0.84)


def man_bark(w, h, seed=11):
    """Polished mahogany skin of manzanita, peeling in thin curls that leave pale green streaks."""
    st = fbm(w, h, 3, 3, 4, 0.55, seed); fine = fbm(w, h, 12, 30, 3, 0.6, seed + 1); peel = smoothstep(0.20, 0.30, fbm(w, h, 5, 5, 4, 0.6, seed + 2)); rim = np.clip(peel * (1 - peel) * 4, 0, 1); c = lerp(lin(66, 30, 23), lin(122, 60, 42), np.clip(0.5 + 0.9 * st + 0.2 * fine, 0, 1)[..., None])
    c = lerp(c, lin(146, 116, 80), (0.60 * peel)[..., None]); c = lerp(c, lin(74, 34, 26), (0.6 * rim)[..., None]); return flat(c, relief(0.0012 * st + 0.0010 * peel + 0.0002 * fine, 0.16 / w, 0.7 / h), 1 - 0.35 * rim, 0.42 + 0.3 * peel)


def cattail_map(w, h, seed=13):
    """Stalk, brown velvet head, thin dry spike: v runs up the stalk (head from 0.42 to 0.80)."""
    v = (1 - (np.arange(h) + 0.5) / h)[:, None] * np.ones((1, w)); fine = fbm(w, h, 16, 64, 3, 0.7, seed); big = fbm(w, h, 2, 6, 4, 0.55, seed + 1); head = smoothstep(0.415, 0.425, v) * smoothstep(0.805, 0.795, v); c = lerp(lin(122, 128, 72), lin(178, 152, 98), smoothstep(0.0, 0.40, v + 0.1 * big)[..., None])
    c = lerp(c, lerp(lin(74, 46, 28), lin(122, 78, 46), np.clip(0.5 + 0.9 * fine + 0.5 * big, 0, 1)[..., None]), head[..., None]); c = lerp(c, lin(206, 186, 146), (smoothstep(0.24, 0.36, big) * head * 0.8)[..., None]); return flat(c * (1 + 0.15 * fine)[..., None], relief(0.0006 * fine * head, 0.08 / w, 0.7 / h), 1 - 0.2 * head, 0.62 + 0.3 * head)


def finger_map(w, h, seed=15):
    v = (1 - (np.arange(h) + 0.5) / h)[:, None] * np.ones((1, w)); u = ((np.arange(w) + 0.5) / w)[None] * np.ones((h, 1)); fine = fbm(w, h, 8, 24, 3, 0.6, seed); big = fbm(w, h, 2, 4, 3, 0.5, seed + 1); keel = smoothstep(0.10, 0.0, np.abs(((u * 3) % 1.0) - 0.5) * -1 + 0.5); c = lerp(lin(86, 106, 58), lin(118, 136, 78), np.clip(0.45 + 0.6 * big + 0.4 * fine, 0, 1)[..., None])
    c = lerp(c, lin(172, 86, 62), (np.clip(0.45 * keel + smoothstep(0.50, 1.0, v + 0.15 * big), 0, 1) * 0.85)[..., None]); return flat(c, relief(0.0002 * fine, 0.04 / w, 0.09 / h), 0.55 + 0.45 * smoothstep(0, 0.4, v), 0.42, 0.16)


# ================================================================================================ baking
def pack(sizes, n=32):
    """Skyline packing of the rectangles, trying shuffled orders until everything fits (fixed seed)."""
    rng = np.random.default_rng(1); names = sorted(sizes, key=lambda k: (-sizes[k][1], -sizes[k][0]))
    for tr in range(4000):
        o = names if tr == 0 else sorted(names, key=lambda k: -(sizes[k][1] + 0.6 * sizes[k][0]) + rng.normal(0, 1.2 + tr / 800)); sky = np.zeros(n, int); out = {}
        for k in o:
            w, h = sizes[k]; y = np.array([sky[x:x + w].max() for x in range(n - w + 1)]); waste = np.array([(y[x] - sky[x:x + w]).sum() for x in range(n - w + 1)]); x = int(np.argmin(y * 4 + waste)); out[k] = (x, int(y[x]))
            if y[x] + h > n:
                break
            sky[x:x + w] = y[x] + h
        else:
            return out
    raise SystemExit("atlas is too full")


def gain(rgb=(1, 1, 1), trans=None):
    """Last correction of a baked cell: colour in linear light, translucency as one value where it matters."""
    def f(c):
        from shrubs import tone
        c["rgb"] = tone(c, rgb)["rgb"]
        if trans is not None:
            c["trans"] = np.where(c["a"] > 0.02, np.maximum(c["trans"], trans), 0)
    return f


GLOW = dict(plume=gain((1, 1, 1), 0.92), fern=gain((0.95, 0.90, 0.85)), spike=gain((0.80, 0.80, 0.85)), grass=gain((1, 1, 1), 0.55), cea=gain((1.05, 1.05, 1.0)))


def jobs():
    T = {}                                              # name: (soup, cell height in m, palette, occlusion, soft normals)
    card = lambda nm, S, h, pal, ao=0.80, soft=0.0, blur=0.0: T.__setitem__(nm, (S, h, pal, ao, soft, blur))
    card("cea_1", lambda: cea_sprig(1), 0.40, CEA); card("cea_2", lambda: cea_sprig(2, sides=10, flowers=0.45), 0.40, CEA); card("man_1", lambda: man_sprig(3), 0.42, MAN); card("man_2", lambda: man_sprig(4, sides=5, berries=1), 0.42, MAN)
    card("plume_1", lambda: plume(5), 0.72, None, 0.50, 0.6, 1.2); card("plume_2", lambda: plume(9), 0.72, None, 0.50, 0.6, 1.2); card("fern_1", lambda: frond(7), 0.72, FERN, 0.7); card("fern_2", lambda: frond(8), 0.72, FERN, 0.7)
    card("ice_1", lambda: ice_sprig(21), 0.20, None, 0.9); card("ice_2", lambda: ice_sprig(22, flower=True), 0.20, None, 0.9); card("dock_1", lambda: dock_leaf(31), 0.30, DOCK, 0.5); card("dock_2", lambda: dock_leaf(32, old=True), 0.30, DOCK, 0.5)
    card("spike_1", lambda: dock_spike(33), 0.50, DOCK, 0.7, 0.5); card("spike_2", lambda: dock_spike(34), 0.50, DOCK, 0.7, 0.5); card("sow", lambda: sow_sprig(35), 0.50, SOW, 0.8); card("sow_l", lambda: sow_leaf(36), 0.24, SOW, 0.5); card("grass", lambda: grass_card(37), 0.36, None, 0.7, 0.4, 0.8)
    card("lone_1", lambda: lone(41, 0, 0.07), 0.075, OAKD, 0.4); card("lone_2", lambda: lone(43, 1, 0.14), 0.15, OAKD, 0.4); card("lone_3", lambda: lone(47, 0, 0.07), 0.075, OAKD, 0.4); return T


def make(only=()):
    t0 = time.time(); f = f"{WORK}/cells_nature.pkl"; C = pickle.load(open(f, "rb")) if os.path.exists(f) else {}; want = lambda k: not only or k in only or k not in C; J = jobs(); TW = {}
    for nm, (fn, h, pal, ao, soft, blur) in J.items():
        q = nm.split("_")[0]; tuft = q in ("cea", "man") and want(q + "_c")
        if not want(nm) and not tuft:
            continue
        S = fn(); fw, fh = SIZES[nm]; w = h * fw / fh; k, bx = fit(S, w, h, 0.004 * h / 0.4); TW[nm] = (S, bx)
        if want(nm):
            c = bake_cell(S, w, h, fw * U, fh * U, under=(pal or {}).get("under"), seed=300, ao_dirs=40, ao_strength=ao, soft=soft, nblur=blur); c.update(size=h / k, bx=bx / h + 0.5); GLOW.get(nm.split("_")[0], lambda c: None)(c); C[nm] = c; print(f"  {nm} {time.time() - t0:.0f}s", flush=True)
    for q, col, sz, n, ts in (("cea", CEA, 0.70, 15, 0.88), ("man", MAN, 0.78, 13, 1.0)):
        if want(q + "_c"):
            S = bough(55, [TW[q + "_1"], TW[q + "_2"]], sz, n, ts, 0.007, col=col["stem"], tilt=0.7, lift=0.7, tree=True); k, bx = fit(S, sz, sz, 0.01); c = bake_cell(S, sz, sz, 256, 256, under=col["under"], seed=55, ao_dirs=32, ao_strength=0.9, soft=0.3); c.update(size=sz / k, bx=bx / sz + 0.5); C[q + "_c"] = c
    # maps used through plain rectangles
    px = lambda nm: (SIZES[nm][0] * U, SIZES[nm][1] * U)
    for nm, (fn, w, h, ao, soft) in dict(pam_a=(lambda: pam_blades(11), 0.10, 1.6, 0.6, 0.3), pam_b=(lambda: pam_blades(12, True), 0.10, 1.6, 0.6, 0.3), reed=(lambda: reed_blades(13), 0.09, 1.5, 0.5, 0.2), ice_m=(lambda: ice_mat(23), 1.0, 1.0, 0.72, 0.4), litter=(lambda: litter_mat(24), 1.30, 1.30, 0.8, 0.3), flower_1=(lambda: flower_top(25), 0.09, 0.09, 0.6, 0.2), flower_2=(lambda: flower_top(26, tone=0.86), 0.09, 0.09, 0.6, 0.2)).items():
        if want(nm):
            C[nm] = bake_cell(fn(), w, h, *px(nm), under=lin(140, 120, 90), seed=9, ao_dirs=40, ao_strength=ao, soft=soft); print(f"  {nm} {time.time() - t0:.0f}s", flush=True)
    for nm, fn in dict(bark=bark_map, rings=lambda w, h: rings_map(w), drift=drift_map, man_bark=man_bark, cattail=cattail_map, ice_f=finger_map, stem=lambda w, h: SH.stem_map(7, lin(84, 66, 50), lin(142, 122, 98), w, h)).items():
        if want(nm):
            C[nm] = fn(*px(nm))
    pickle.dump(C, open(f, "wb")); show(C); print("cells %.0fs" % (time.time() - t0), flush=True)


def show(C):
    from PIL import Image
    spot = pack(SIZES); n = ATLAS; rgb = np.ones((n, n, 3)) * (0.50, 0.57, 0.66)
    for k, c in C.items():
        if k in spot:
            x, y = (q * U for q in spot[k]); h, w = c["a"].shape; m = (c["a"] > 0.5)[..., None]; rgb[y:y + h, x:x + w] = np.where(m, c["rgb"] * c["ao"][..., None] ** 0.8, rgb[y:y + h, x:x + w])
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/tw_nature_full.png"); Image.open(f"{WORK}/tw_nature_full.png").resize((1000, 1000), Image.LANCZOS).save(f"{WORK}/tw_nature.png"); print("cover", {k: round(float((c["a"] > 0.5).mean()), 2) for k, c in C.items()})


if __name__ == "__main__":
    make(sys.argv[1:])
