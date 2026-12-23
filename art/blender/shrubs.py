"""Chaparral of the Duskline hills: sage, coyote brush, chamise, toyon, dead brush and agave -> shrubs.glb

    python art/blender/shrubs.py cells              twigs leaf by leaf, baked to $DK_WORK/cells_shrubs.pkl, sheet tw_shrubs.png
    python art/blender/shrubs.py build [noblend]    the six plants with three levels each -> public/assets/models/shrubs.glb
    python art/blender/shrubs.py look [names]       contact sheets in game light (front, back, side, close)
    python art/blender/shrubs.py match | hill       light and cover of each level against LOD0 | a slope full of them

Every plant is a set of hand-placed leaf lobes with ragged tops, stems from the root crown to the lobes, dead twigs around the foot.
All six share one 2048 atlas and one material, so a plant is a single draw.  Blender axes in here: z up, front -Y.
"""
from trees_lib import *
from trees_twigs import lin, enc, blade, basis, shoot, bake_cell, fit, bough, tone, OAK
from trees import Atlas, Cards, outline, facing, dome_normal, pick_n, density_grid, coverage, to_object, slim, ATLAS, WORK
import pickle

G = ATLAS // 8                         # the atlas is an 8 x 8 grid of 256 texel fields


# ================================================================================================ twigs
SAGE = dict(dark=lin(88, 98, 72), light=lin(136, 142, 110), tip=lin(152, 156, 122), stem=lin(120, 100, 76), dead=lin(140, 112, 80), under=lin(140, 142, 118))
COY = dict(dark=lin(72, 84, 44), light=lin(112, 118, 62), tip=lin(132, 138, 72), stem=lin(112, 90, 66), dead=lin(128, 94, 60), under=lin(118, 122, 80))
CHAM = dict(dark=lin(60, 74, 42), light=lin(92, 104, 56), tip=lin(118, 124, 66), stem=lin(122, 92, 70), dead=lin(120, 84, 56), under=lin(88, 98, 60))
TOY = dict(dark=lin(56, 74, 40), light=lin(88, 106, 54), tip=lin(118, 128, 64), stem=lin(110, 92, 72), dead=lin(134, 92, 54), under=lin(126, 134, 94))
DRY = dict(dark=lin(104, 78, 56), light=lin(150, 124, 94), tip=lin(158, 138, 110), stem=lin(128, 98, 70), dead=lin(132, 86, 50), under=lin(140, 110, 78))


def rod(S, P, r0, r1, c, rng, sides=5, rough=0.8, kind=STEM, trans=0.0, c1=None):
    V, T, st = tube(P, np.linspace(r0, r1, len(P)), sides); c = np.asarray(c) if c1 is None else lerp(np.asarray(c), np.asarray(c1), st[:, :1])
    S.add(V, T, attrs(len(V), c * rng.uniform(0.88, 1.12), rough, trans, st[:, 0], st[:, 1], kind, rng.random()))


def bead(S, p, r, c, rng, rough=0.6, trans=0.05, kind=FRUIT, n=(6, 4)):
    """A small ball."""
    a = np.arange(n[0] + 1) / n[0] * TAU; b = np.linspace(-math.pi / 2, math.pi / 2, n[1]); V = np.stack([np.cos(b)[:, None] * np.cos(a), np.sin(b)[:, None] * np.ones(len(a)), np.cos(b)[:, None] * np.sin(a)], -1).reshape(-1, 3) * r * rng.uniform(0.85, 1.1, 3) + p
    k = len(a); i = np.arange(n[1] - 1)[:, None] * k + np.arange(n[0])[None]; q = np.stack([i, i + 1, i + k + 1, i + k], -1).reshape(-1, 4)
    S.add(V, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), attrs(len(V), c, rough, trans, 0.5, 0.5, kind, rng.random()))


def along(P, f):
    x = min(max(f, 0.0), 0.999) * (len(P) - 1); i = int(x); return lerp(P[i], P[i + 1], x - i), norm(P[i + 1] - P[i])


def sidestep(t, ang, rng, sg=None, flat=0.7):
    """Direction at `ang` radians from t; sg = -1 / +1 keeps it near the card plane."""
    o = np.array([-t[1], t[0], 0.0]) * (rng.choice([-1, 1]) if sg is None else sg) + np.array([0, 0, rng.normal(0, flat)]); o = norm(o - t * (o @ t)); return t * math.cos(ang) + o * math.sin(ang)


def leaf(S, p, d, n, L, W, rng, pal, rows=7, teeth=0.0, widest=0.5, blunt=0.55, cup=(0.2, 0.6), arch=(0.1, 0.4), rough=0.46, trans=0.55, age=None, petiole=0.08, yellow=0.03, dead=0.02):
    u = rng.random() if age is None else float(np.clip(age, 0, 1)); c = lerp(pal["dark"], pal["light"], u) * rng.uniform(0.86, 1.14); tr = trans * (0.8 + 0.4 * u); v = rng.random()
    if v < dead:
        c = pal["dead"] * rng.uniform(0.8, 1.15); tr *= 0.5
    elif v < dead + yellow:
        c = lerp(c, lin(168, 140, 66), 0.7)
    elif u > 0.8:
        c = lerp(c, pal["tip"], 0.7)
    V, T, s, t = blade(L, W, rows=rows, cup=rng.uniform(*cup), arch=rng.uniform(*arch), teeth=teeth, curl=rng.uniform(-0.5, 0.5), rng=rng, widest=widest, blunt=blunt); M = basis(d, n)
    S.add(V @ M.T + p + M[:, 1] * L * petiole, T, attrs(len(V), c, rough + 0.1 * rng.random(), tr, s, t, LEAF, rng.random()))


def fork(S, p, d, L, r, lv, rng, c0, c1, ang=(22, 48), kids=(2, 4), keep=0.62, shrink=(0.55, 0.85), bend=0.12, wob=0.16, ends=None, flat=0.6, rmin=0.0006):
    """A bare twig that forks `lv` more times."""
    P = shoot(p, d, L, rng, bend=bend, wob=wob, n=6); u = rng.random(); rod(S, P, max(r, rmin), max(r * 0.72, rmin), lerp(c0, c1, u), rng, 5 if r > 0.0012 else 4)
    if ends is not None:
        ends.append((P, lv))
    if lv > 0:
        m = rng.integers(kids[0], kids[1] + 1); sg = rng.choice([-1, 1])
        for k in range(m):
            f = 1.0 if k == 0 else rng.uniform(0.25, 0.95); q, t = along(P, f); sg = -sg
            fork(S, q, sidestep(t, math.radians(rng.uniform(*ang) * (0.5 if k == 0 else 1)), rng, sg, flat), L * rng.uniform(*shrink), r * keep * (1.15 if k == 0 else 0.9), lv - 1, rng, c0, c1, ang, kids, keep, shrink, bend, wob, ends, flat, rmin)


def sage_wand(seed, h=0.42, sides=11, spikes=False):
    """California sagebrush: soft grey threads in tufts along a slender upright wand; some wands carry dry seed spikes."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.12, 0.12), 1, 0.02), h * 0.9, rng, bend=0.3, wob=0.07, n=12); runs = [(main, 0.0019, True)]; sg = 1
    for k in range(sides):
        f = 0.10 + 0.80 * (k + rng.uniform(-0.3, 0.3)) / sides; p, t = along(main, f); sg = -sg
        runs.append((shoot(p, sidestep(t, math.radians(rng.uniform(26, 50)), rng, sg, 0.5), h * (0.36 - 0.22 * f) * rng.uniform(0.65, 1.25), rng, bend=0.9, wob=0.09, n=7), 0.0011, False))
    for P, r, first in runs:
        rod(S, P, r, r * 0.5, SAGE["stem"], rng, 5, c1=lerp(SAGE["stem"], SAGE["light"], 0.5)); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(4, int(L / 0.0068)); f0 = 0.05 if first else 0.10
        for k in range(n):
            f = f0 + (1 - f0) * (k + rng.random()) / n; p, t = along(P, f); dry = spikes and f > 0.55 and rng.random() < 0.8
            for _ in range(2 if dry else rng.integers(4, 7)):
                d = sidestep(t, math.radians(rng.uniform(18, 66)), rng, None, 1.0)
                if dry:
                    bead(S, p + d * rng.uniform(0.001, 0.006), rng.uniform(0.0011, 0.0019), lerp(lin(128, 100, 68), lin(160, 136, 96), rng.random()), rng, 0.8, 0.1, CORD, (5, 3))
                    continue
                u = rng.random(); c = lerp(SAGE["dark"], SAGE["light"], 0.25 + 0.75 * u) if f < 0.8 or u < 0.5 else SAGE["tip"]; c = SAGE["dead"] if rng.random() < (0.10 if f < 0.25 else 0.015) else c
                rod(S, shoot(p, d, rng.uniform(0.014, 0.031) * (1.1 - 0.4 * f), rng, bend=0.7, wob=0.12, n=4), 0.00080, 0.00045, c, rng, 3, 0.72, CORD, 0.34)
    return S


def chamise_wand(seed, h=0.42, sides=8, panicle=0.0):
    """Chamise: stiff wands packed with tufts of needles 6 to 10 mm long; the upper part may end in a rust-brown dry flower head."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.08, 0.08), 1, 0.02), h * 0.93, rng, bend=0.3, wob=0.05, n=12); runs = [(main, 0.0023, 1.0)]; sg = 1
    for k in range(sides):
        f = 0.08 + 0.78 * (k + rng.uniform(-0.3, 0.3)) / sides; p, t = along(main, f); sg = -sg
        runs.append((shoot(p, sidestep(t, math.radians(rng.uniform(18, 40)), rng, sg, 0.6), h * (0.36 - 0.20 * f) * rng.uniform(0.6, 1.25), rng, bend=0.6, wob=0.06, n=7), 0.0013, 0.6))
    for P, r, w in runs:
        rod(S, P, r, r * 0.45, CHAM["stem"], rng, 5); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(4, int(L / 0.0056)); top = 1 - panicle * (1.0 if w == 1 else 0.7)
        for k in range(n):
            f = 0.04 + 0.96 * (k + rng.random()) / n; p, t = along(P, f)
            if f > top:                                 # flower head: beads on short side branches
                d = sidestep(t, math.radians(rng.uniform(25, 60)), rng, None, 1.0); q = shoot(p, d, rng.uniform(0.008, 0.026) * (1.25 - 0.8 * (f - top) / max(1 - top, 1e-3)), rng, 0.6, 0.1, 4); c = lerp(lin(122, 78, 48), lin(164, 116, 72), rng.random()); rod(S, q, 0.0007, 0.0005, c * 0.8, rng, 3)
                for g in np.arange(0.25, 1.01, 0.15):
                    bead(S, along(q, g)[0] + rng.normal(size=3) * 0.0012, rng.uniform(0.0010, 0.0017), c * rng.uniform(0.75, 1.25), rng, 0.85, 0.08, CORD, (5, 3))
                continue
            for _ in range(rng.integers(6, 10)):
                u = rng.random(); c = lerp(CHAM["dark"], CHAM["light"], u); c = lerp(c, CHAM["tip"], 0.7 * smoothstep(0.75, 1.0, f) * u); c = CHAM["dead"] if rng.random() < (0.14 if f < 0.22 else 0.02) else c
                rod(S, shoot(p, sidestep(t, math.radians(rng.uniform(22, 68)), rng, None, 1.0), rng.uniform(0.007, 0.0115), rng, 0.3, 0.05, 3), 0.00078, 0.00042, c, rng, 3, 0.5, CORD, 0.24)
    return S


def coyote_sprig(seed, s=0.36, sides=12, fluff=0.0):
    """Coyote brush: crowded little toothed leaves on a much-branched sprig; `fluff` = share of tips with cottony seed heads."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.12, 0.12), 1, 0.02), s * 0.84, rng, bend=0.25, wob=0.12, n=11); runs = [(main, 0.0028)]; sg = 1
    for k in range(sides):
        f = 0.06 + 0.86 * (k + rng.uniform(-0.3, 0.3)) / sides; p, t = along(main, f); sg = -sg; L = s * (0.50 - 0.30 * f) * rng.uniform(0.7, 1.2); q = shoot(p, sidestep(t, math.radians(rng.uniform(32, 62)), rng, sg, 0.55), L, rng, bend=0.7, wob=0.12, n=7); runs.append((q, 0.0017)); s2 = 1
        for g in np.arange(0.28, 0.9, 0.030 / max(L, 0.03)):
            s2 = -s2; p2, t2 = along(q, g); runs.append((shoot(p2, sidestep(t2, math.radians(rng.uniform(30, 58)), rng, s2, 0.8), L * 0.45 * (1.1 - 0.6 * g) * rng.uniform(0.7, 1.2), rng, bend=0.6, wob=0.1, n=5), 0.0011))
    for P, r in runs:
        rod(S, P, r, r * 0.5, COY["stem"], rng, 5, c1=lerp(COY["stem"], COY["light"], 0.5)); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(3, int(L / 0.0068))
        for k in range(n):
            f = 0.10 + 0.90 * (k + rng.random()) / n; p, t = along(P, f); d = sidestep(t, math.radians(rng.uniform(30, 72) * (1 - 0.55 * smoothstep(0.75, 1, f))), rng, None, 0.9); L_ = rng.uniform(0.013, 0.023)
            leaf(S, p, d, norm(np.array([0, 0, 0.9]) + t * 0.35 + rng.normal(size=3) * 0.45), L_, L_ * rng.uniform(0.48, 0.64), rng, COY, rows=7, teeth=0.30, widest=0.62, blunt=0.6, rough=0.44, trans=0.50, age=0.15 + 0.6 * rng.random() + 0.35 * smoothstep(0.7, 1, f))
        if rng.random() < fluff and r < 0.0025:
            tip = P[-1]
            for _ in range(rng.integers(9, 16)):
                bead(S, tip + rng.normal(size=3) * (0.006, 0.007, 0.005), rng.uniform(0.0016, 0.0030), lerp(lin(196, 188, 164), lin(222, 214, 192), rng.random()), rng, 0.9, 0.35, CORD, (5, 3))
    return S


def toyon_sprig(seed, s=0.44, sides=6, berries=0):
    """Toyon: leathery, finely toothed leaves 6 to 9 cm long, whorled toward the ends; scarlet berries in flat bunches."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.12, 0.12), 1, 0.02), s * 0.74, rng, bend=0.25, wob=0.10, n=11); runs = [(main, 0.0040)]; sg = 1
    for k in range(sides):
        f = 0.12 + 0.76 * (k + rng.uniform(-0.25, 0.25)) / sides; p, t = along(main, f); sg = -sg; runs.append((shoot(p, sidestep(t, math.radians(rng.uniform(32, 60)), rng, sg, 0.5), s * (0.40 - 0.22 * f) * rng.uniform(0.75, 1.2), rng, bend=0.6, wob=0.10, n=7), 0.0024))
    for P, r in runs:
        rod(S, P, r, r * 0.55, TOY["stem"], rng, 6, c1=lerp(TOY["stem"], TOY["light"], 0.4)); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = max(5, int(L / 0.0125)); sg = 1
        for k in range(n):
            f = 0.20 + 0.80 * ((k + rng.random()) / n) ** 0.7; p, t = along(P, f); sg = -sg; end = smoothstep(0.8, 1, f); d = sidestep(t, math.radians(lerp(rng.uniform(42, 76), rng.uniform(8, 58), end)), rng, sg, 0.55); L_ = rng.uniform(0.058, 0.088) * (1 - 0.15 * end)
            leaf(S, p, d, norm(np.array([0, 0, 1.0]) + rng.normal(size=3) * (0.38, 0.38, 0.1)), L_, L_ * rng.uniform(0.31, 0.40), rng, TOY, rows=13, teeth=0.10, widest=0.52, blunt=0.62, cup=(0.25, 0.7), arch=(0.1, 0.5), rough=0.38, trans=0.42, age=0.1 + 0.6 * rng.random() + 0.35 * end * rng.random(), petiole=0.14)
    order = rng.permutation(len(runs))[:berries]
    for j in order:
        P, r = runs[j]; tip = P[-1]; t = norm(P[-1] - P[-3])
        for _ in range(rng.integers(20, 32)):
            o = np.array([rng.normal(0, 0.020), rng.normal(0.004, 0.011), rng.uniform(0.006, 0.030)]); q = tip + t * 0.012 + o; rod(S, np.array([tip, lerp(tip, q, 0.55) + t * 0.006, q]), 0.0006, 0.0005, lin(122, 92, 58), rng, 3); bead(S, q, rng.uniform(0.0034, 0.0046), lerp(lin(150, 32, 20), lin(200, 62, 32), rng.random() ** 1.5), rng, 0.30, 0.10, FRUIT, (8, 6))
    return S


def dry_fan(seed, L=0.17, spread=(20, 46), lv=4, kids=(2, 3), leaves=0.35, start=1, lean=0.0, grey=0.5):
    """Dead brush: brittle grey and rust twigs with a few curled leaves still on them."""
    rng = np.random.default_rng(seed); S = Soup(); ends = []
    for k in range(start):
        a = (k - (start - 1) / 2) * 0.42 + rng.normal(0, 0.10) + lean; fork(S, np.array([0.004 * k, 0, 0]), np.array([math.sin(a), math.cos(a), rng.uniform(-0.1, 0.1)]), L * rng.uniform(0.85, 1.15), 0.0030, lv, rng, DRY["dark"], lerp(DRY["light"], DRY["tip"], grey), spread, kids, 0.66, (0.58, 0.88), 0.10, 0.15, ends, 0.6, 0.00075)
    for P, l in ends:
        if l <= 1:
            for f in np.arange(0.2, 1.0, 0.25):
                if rng.random() < leaves:
                    p, t = along(P, f); L_ = rng.uniform(0.008, 0.018); leaf(S, p, sidestep(t, math.radians(rng.uniform(30, 80)), rng, None, 1.0), rng.normal(size=3) + (0, 0, 0.6), L_, L_ * rng.uniform(0.35, 0.6), rng, DRY, rows=6, cup=(0.8, 1.6), arch=(0.4, 1.2), rough=0.85, trans=0.25, yellow=0, dead=0.4)
    return S


def bunch(seed, twigs, size, n, wide=0.34, rise=0.42, fan=1.0, scale=(0.80, 1.15), col=None):
    """A ragged tuft of upright wands: what a card of the lower levels shows. twigs = (Soup in its fitted cell, stem x, fit factor)."""
    rng = np.random.default_rng(seed); S = Soup(); xs = (np.arange(n) + rng.uniform(-0.45, 0.45, n)) / (n - 1) - 0.5; rng.shuffle(xs)
    for x in xs:
        tw, bx, k = twigs[rng.integers(len(twigs))]; V, T, A = tw.arrays(); A = A.copy(); sc = rng.uniform(*scale) / k; h = V[:, 1].max() * sc; a = x * fan * 1.1 + rng.normal(0, 0.10); d = np.array([math.sin(a), math.cos(a), rng.normal(0, 0.12)])
        top = size * (1 - 0.55 * abs(x * 2) ** 2.0 - rng.random() ** 2 * 0.30); b = np.array([x * wide * 2 * size * 0.62, max(top - h, 0.0) * rng.uniform(0.35, 1.0) if rise else 0.0, rng.uniform(-0.12, 0.12) * size]); A[:, A_RND] = (A[:, A_RND] + rng.random()) % 1.0; A[:, A_RGB] *= rng.uniform(0.82, 1.16)
        M = basis(norm(d), norm(np.array([0, 0, 1.0]) + rng.normal(size=3) * 0.7)); S.add((V - (bx, 0, 0)) * sc @ M.T + b, T, A)
        if b[1] > 0.02:
            foot = np.array([b[0] * 0.45, 0, b[2] * 0.5]); m = lerp(foot, b, 0.55) + rng.normal(size=3) * 0.012; rod(S, catmull(np.array([foot, m, b]), 0.05), 0.0040, 0.0026, SAGE["stem"] if col is None else col, rng, 5)
    return S


# ------------------------------------------------------------------------------------------------ flat maps
def agave_map(seed, old=False, w=128, h=1024):
    """Agave leaf from base (bottom) to spine (top): waxy grey green, bud prints, horny margin with hooked teeth cut out by alpha."""
    rng = np.random.default_rng(seed); s = 1 - (np.arange(h) + 0.5)[:, None] / h * np.ones((1, w)); t = ((np.arange(w) + 0.5) / w * 2 - 1)[None] * np.ones((h, 1)); at = np.abs(t); st = fbm(w, h, 10, 2, 4, 0.55, seed); big = fbm(w, h, 2, 5, 4, 0.55, seed + 3); fine = fbm(w, h, 24, 90, 3, 0.6, seed + 5)
    c = lerp(lin(98, 116, 96), lin(136, 150, 126), np.clip(0.5 + 0.8 * st + 0.6 * big, 0, 1)[..., None])
    c = lerp(lin(178, 180, 150), c, smoothstep(0.0, 0.20, s + 0.05 * big)[..., None])
    pr = np.zeros((h, w))                               # prints of the neighbours' teeth, left while the leaves were still packed in the bud
    for k in range(4):
        s0 = 0.16 + 0.17 * k + rng.uniform(-0.02, 0.02); half = 0.62 - 0.06 * k; e = s0 + 0.34 * (1 - (np.clip(at / half, 0, 1)) ** 2.2) + 0.006 * np.abs(((at * 9) % 1) - 0.5); d = s - e
        pr += np.exp(-(d / 0.0035) ** 2) * (at < half) - 0.55 * np.exp(-((d + 0.02) / 0.02) ** 2) * (at < half)
    c = c * (1 + 0.16 * np.clip(pr, -1, 1) + 0.10 * st + 0.10 * fine)[..., None]; c = c * (0.86 + 0.14 * smoothstep(0.0, 0.35, at))[..., None]
    if old:
        dry = smoothstep(0.35, 0.95, s + 0.5 * big + 0.25 * at); c = lerp(c * np.array([1.12, 1.02, 0.82]), lin(146, 118, 82) * (1 + 0.35 * st + 0.2 * fine)[..., None], dry[..., None])
    edge = 0.80; c = lerp(c, lin(128, 104, 70), (0.8 * smoothstep(edge - 0.045, edge - 0.01, at))[..., None]); tooth = np.zeros((h, w), bool)
    for sd in (-1, 1):
        x = 0.05 + rng.uniform(0, 0.02)
        while x < 0.93:
            k = (at - edge) / (1 - edge) * (np.sign(t) == sd); hw = 0.0125 * (1 - k) ** 1.3; tooth |= (k > 0) & (np.abs(s - x - 0.007 * k ** 1.5) < hw); x += rng.uniform(0.034, 0.052)
    a = (at < edge + 0.012 * fbm(w, h, 2, 60, 2, 0.5, seed + 9)) | tooth; tip = smoothstep(0.935, 0.955, s); brown = lin(74, 50, 38)
    c = np.where((tooth & (at > edge - 0.01))[..., None], brown * (1 + 0.4 * fine)[..., None], c); c = lerp(c, brown, tip[..., None]); a = a.astype(np.float32)
    H = 0.0009 * st + 0.0005 * np.clip(pr, -1, 1) + 0.0004 * fine; gx, gy = np.gradient(H, axis=1) * w / 0.10, -np.gradient(H, axis=0) * h / 0.62; n = norm(np.stack([-gx, -gy, np.ones_like(gx)], -1))
    return dict(rgb=enc(np.clip(c, 0, 1)), a=a, n=n, ao=0.86 + 0.14 * smoothstep(0.0, 0.5, at), rough=np.clip(0.46 + 0.18 * big + (0.25 if old else 0), 0.3, 0.9), trans=np.where(tip > 0.5, 0, 0.16 + 0.10 * at))


def stem_map(seed, dark, light, w=128, h=1024):
    """Stringy bark of the stems, 5 cm around and 0.7 m long."""
    fib = fbm(w, h, 9, 5, 5, 0.6, seed, (fbm(w, h, 2, 4, 3, 0.5, seed + 1) * 0.4, 0)); big = fbm(w, h, 2, 6, 4, 0.55, seed + 2); fine = fbm(w, h, 40, 60, 3, 0.6, seed + 4); crack = smoothstep(0.0, 0.10, np.abs(fbm(w, h, 6, 3, 4, 0.55, seed + 6)))
    c = lerp(dark, light, np.clip(0.55 + 0.7 * fib + 0.5 * big, 0, 1)[..., None]) * (0.62 + 0.38 * crack)[..., None] * (1 + 0.25 * fine)[..., None]; H = (0.5 * fib + 0.5 * crack + 0.15 * fine) * 0.0022
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * w / 0.10; gy = -(np.roll(H, -1, 0) - np.roll(H, 1, 0)) * h / 1.4; n = norm(np.stack([-gx, -gy, np.ones_like(gx)], -1))
    return dict(rgb=enc(np.clip(c, 0, 1)), a=np.ones((h, w), np.float32), n=n, ao=0.70 + 0.30 * crack, rough=np.full((h, w), 0.86), trans=np.zeros((h, w)))


# ------------------------------------------------------------------------------------------------ the shared atlas
# name: (column, row, width, height) in fields of 256 texels
FIELDS = dict(sage_1=(0, 0, 1, 2), sage_2=(1, 0, 1, 2), sage_3=(2, 0, 1, 2), sage_c=(3, 0, 1, 1), sage_d=(3, 1, 1, 1), cham_1=(4, 0, 1, 2), cham_2=(5, 0, 1, 2), cham_3=(6, 0, 1, 2), cham_c=(7, 0, 1, 1), cham_d=(7, 1, 1, 1),
              coy_1=(0, 2, 2, 2), coy_2=(2, 2, 2, 2), coy_c=(4, 2, 1, 1), coy_d=(4, 3, 1, 1), toy_1=(0, 4, 2, 2), toy_2=(2, 4, 2, 2), toy_c=(4, 4, 1, 1), toy_d=(4, 5, 1, 1), dry_1=(0, 6, 2, 2), dry_2=(2, 6, 2, 2), dry_c=(4, 6, 1, 1), dry_d=(4, 7, 1, 1),
              coy_3=(5, 6, 2, 2), dead_1=(7, 6, 1, 2), toy_3=(6, 4, 2, 2), dead_2=(7, 2, 1, 2), agave=(5, 2, 0.5, 4), agave_old=(5.5, 2, 0.5, 4), stem=(6, 2, 0.5, 2), stem_dead=(6.5, 2, 0.5, 2))


def make_cells():
    t0 = time.time(); C = {}; TW = {}
    jobs = dict(sage_1=(sage_wand, dict(seed=1), SAGE), sage_2=(sage_wand, dict(seed=2, sides=9), SAGE), sage_3=(sage_wand, dict(seed=3, sides=10, spikes=True), SAGE),
                cham_1=(chamise_wand, dict(seed=11), CHAM), cham_2=(chamise_wand, dict(seed=12, sides=10), CHAM), cham_3=(chamise_wand, dict(seed=13, panicle=0.34), CHAM),
                coy_1=(coyote_sprig, dict(seed=21), COY), coy_2=(coyote_sprig, dict(seed=22, sides=11), COY), coy_3=(coyote_sprig, dict(seed=23, sides=12, fluff=0.30), COY),
                toy_1=(toyon_sprig, dict(seed=31), TOY), toy_2=(toyon_sprig, dict(seed=32, sides=5), TOY), toy_3=(toyon_sprig, dict(seed=33, berries=3), TOY),
                dry_1=(dry_fan, dict(seed=41, start=2), DRY), dry_2=(dry_fan, dict(seed=42, start=3, L=0.15, leaves=0.5, grey=0.2), DRY), dead_1=(dry_fan, dict(seed=43, spread=(10, 26), L=0.16, lv=3, leaves=0.15), DRY), dead_2=(dry_fan, dict(seed=44, spread=(12, 28), L=0.15, lv=3, leaves=0.05, grey=1.0), DRY))
    for nm, (fn, kw, pal) in jobs.items():
        _, _, fw, fh = FIELDS[nm]; h = 0.40; w = h * fw / fh; S = fn(**kw); k, bx = fit(S, w, h, 0.004); TW[nm] = (S, bx, k); cord = nm[:4] in ("sage", "cham")
        c = bake_cell(S, w, h, int(fw * G), int(fh * G), under=pal["under"], seed=kw["seed"] + 300, ao_dirs=40, ao_strength=0.80, soft=0.5 if cord else 0.0, nblur=0.9 if cord else 0.0); c.update(size=h / k, bx=bx / h + 0.5); C[nm] = c
    group = lambda q: [TW[f"{q}_{i}"] for i in (1, 2, 3) if f"{q}_{i}" in TW]; pair = lambda q: [(S, bx) for S, bx, k in group(q)]
    tufts = dict(sage_c=(bunch, dict(seed=51, twigs=group("sage"), size=0.62, n=13, wide=0.40), SAGE), sage_d=(bunch, dict(seed=52, twigs=group("sage"), size=0.62, n=10, wide=0.42, fan=1.3), SAGE),
                 cham_c=(bunch, dict(seed=53, twigs=group("cham"), size=0.66, n=14, wide=0.38, fan=0.8), CHAM), cham_d=(bunch, dict(seed=54, twigs=group("cham"), size=0.66, n=11, wide=0.42, fan=1.0), CHAM),
                 coy_c=(bough, dict(seed=55, twigs=pair("coy"), size=0.66, n=15, twig_scale=0.78, stem=0.006, col=COY["stem"], tilt=0.7, lift=0.7, tree=True), COY), coy_d=(bough, dict(seed=56, twigs=pair("coy"), size=0.66, n=12, twig_scale=0.84, stem=0.006, col=COY["stem"], tilt=0.7, lift=0.7, tree=True), COY),
                 toy_c=(bough, dict(seed=57, twigs=pair("toy"), size=0.90, n=13, twig_scale=1.15, stem=0.009, col=TOY["stem"], tilt=0.6, lift=0.6, tree=True), TOY), toy_d=(bough, dict(seed=58, twigs=pair("toy"), size=0.90, n=11, twig_scale=1.20, stem=0.009, col=TOY["stem"], tilt=0.6, lift=0.6, tree=True), TOY),
                 dry_c=(bunch, dict(seed=59, twigs=group("dry"), size=0.66, n=8, wide=0.36, rise=0.3, scale=(0.8, 1.2), col=DRY["stem"]), DRY), dry_d=(bunch, dict(seed=60, twigs=group("dry"), size=0.66, n=6, wide=0.40, rise=0.3, fan=1.3, scale=(0.9, 1.3), col=DRY["stem"]), DRY))
    for nm, (fn, kw, pal) in tufts.items():
        S = fn(**kw); sz = kw["size"]; k, bx = fit(S, sz, sz, 0.01); cord = nm[:4] in ("sage", "cham"); c = bake_cell(S, sz, sz, G, G, under=pal["under"], seed=kw["seed"], ao_dirs=32, ao_strength=0.9, soft=0.8 if cord else 0.3, nblur=0.9 if cord else 0.0); c.update(size=sz / k, bx=bx / sz + 0.5); C[nm] = c
    C["agave"], C["agave_old"] = agave_map(5), agave_map(6, True); C["stem"] = stem_map(7, lin(84, 66, 50), lin(142, 122, 98), h=512); C["stem_dead"] = stem_map(8, lin(100, 74, 54), lin(166, 146, 120), h=512)
    with open(f"{WORK}/cells_shrubs.pkl", "wb") as f:
        pickle.dump(C, f)
    from PIL import Image
    A = ShrubAtlas(C); m = (A.a > 0.5)[..., None]; bg = np.array([0.50, 0.57, 0.66]); im = np.concatenate([A.rgb * A.orm[..., :1] ** 0.8 * m + bg * (1 - m), np.where(m, A.n * 0.5 + 0.5, 0)], 1); Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(f"{WORK}/tw_shrubs.png")
    print("cells", {k: (round(v["size"], 2), round(float((v["a"] > 0.5).mean()), 2)) for k, v in C.items() if "size" in v}, "%.0fs" % (time.time() - t0), flush=True)


class ShrubAtlas(Atlas):
    def __init__(s, C):
        n = ATLAS; s.rgb = np.zeros((n, n, 3), np.float32); s.a = np.zeros((n, n), np.float32); s.n = np.zeros((n, n, 3), np.float32); s.n[..., 2] = 1; s.orm = np.zeros((n, n, 3), np.float32); s.orm[..., 0] = 1; s.orm[..., 1] = 0.6; s.cells = {}; s.strip = {}
        for nm, c in C.items():
            x, y, w, h = (int(q * G) for q in FIELDS[nm]); s.put(x, y, c)
            if "size" in c:                             # narrow fields count as the middle of a square one
                pad = (h - w) // 2; al = np.pad(c["a"], ((0, 0), (pad, pad))); s.cells[nm] = dict(u0=(x - pad) / n, v1=1 - y / n, du=h / n, size=c["size"], bx=c["bx"], alpha=al, **outline(al))
            else:
                s.strip[nm] = (x / n, (x + w) / n, 1 - (y + h) / n, 1 - y / n)


# ================================================================================================ plants
# lobes: x, y, z, radii x, y, z, share of the leaves.  turn = how leafy shoots point: lobe normal, up, away from the root
PLANTS = dict(
    shrub_sage=dict(
        seed=3, cells=("sage_1", "sage_2", "sage_3"), w=(1, 1, 0.55), tufts=("sage_c", "sage_d"), turn=(0.50, 1.00, 0.45), cards=430, size=(0.78, 1.18), over=(0.72, 1.12), stem=(0.0075, 0.0030), foot=0.07, dead=20, back=0.92, low=0.05, wild=0.10, own=0.50, sway=0.85, gain=1.10,
        lobes=[(0.04, 0.02, 0.62, 0.20, 0.19, 0.27, 1.2), (0.31, 0.08, 0.50, 0.19, 0.20, 0.23, 1), (-0.26, 0.13, 0.55, 0.17, 0.19, 0.25, 1), (0.10, -0.30, 0.44, 0.21, 0.17, 0.21, 1), (0.02, 0.34, 0.42, 0.19, 0.17, 0.20, 1), (-0.27, -0.22, 0.38, 0.18, 0.18, 0.19, 1),
               (0.40, -0.21, 0.30, 0.16, 0.16, 0.17, 0.8), (-0.46, 0.08, 0.31, 0.14, 0.18, 0.16, 0.8), (0.38, 0.33, 0.27, 0.15, 0.15, 0.15, 0.7), (-0.20, 0.42, 0.25, 0.16, 0.13, 0.14, 0.6)]),
    shrub_coyote=dict(
        seed=5, cells=("coy_1", "coy_2", "coy_3"), w=(1, 1, 0.45), tufts=("coy_c", "coy_d"), turn=(1.0, 0.45, 0.20), cards=440, size=(0.92, 1.30), over=(0.78, 1.08), stem=(0.013, 0.0045), foot=0.10, dead=16, back=0.85, low=0.06, wild=0.05, own=0.42, sway=0.45, gain=1.10,
        lobes=[(0.05, 0.05, 0.86, 0.40, 0.38, 0.36, 1.2), (0.50, 0.12, 0.66, 0.33, 0.34, 0.33, 1), (-0.42, 0.18, 0.73, 0.33, 0.36, 0.34, 1), (0.15, -0.46, 0.60, 0.38, 0.31, 0.32, 1), (0.06, 0.55, 0.56, 0.36, 0.28, 0.31, 1), (-0.40, -0.38, 0.49, 0.31, 0.30, 0.29, 1),
               (0.60, -0.36, 0.36, 0.27, 0.27, 0.26, 0.9), (-0.73, -0.02, 0.38, 0.22, 0.30, 0.27, 0.9), (0.56, 0.50, 0.33, 0.26, 0.25, 0.24, 0.8), (-0.42, 0.60, 0.31, 0.28, 0.22, 0.23, 0.8), (0.24, 0.10, 1.10, 0.20, 0.18, 0.18, 0.6), (-0.12, -0.72, 0.24, 0.24, 0.18, 0.18, 0.6)]),
    shrub_chamise=dict(
        seed=7, cells=("cham_1", "cham_2", "cham_3"), w=(1, 1, 0.65), tufts=("cham_c", "cham_d"), turn=(0.22, 1.35, 0.42), cards=430, size=(0.85, 1.35), over=(0.66, 1.14), stem=(0.011, 0.0040), foot=0.09, dead=22, back=0.95, low=0.10, wild=0.12, own=0.50, sway=0.60, gain=1.12,
        lobes=[(0.02, 0.04, 1.00, 0.24, 0.23, 0.36, 1.2), (0.36, 0.10, 0.86, 0.23, 0.23, 0.33, 1), (-0.33, 0.12, 0.92, 0.22, 0.24, 0.35, 1), (0.10, -0.37, 0.80, 0.25, 0.21, 0.31, 1), (0.04, 0.41, 0.74, 0.24, 0.20, 0.30, 1), (-0.35, -0.30, 0.68, 0.22, 0.21, 0.28, 1),
               (0.50, -0.26, 0.58, 0.20, 0.20, 0.25, 0.8), (-0.59, 0.03, 0.55, 0.17, 0.22, 0.25, 0.8), (0.46, 0.42, 0.50, 0.19, 0.18, 0.23, 0.7), (-0.30, 0.50, 0.44, 0.20, 0.17, 0.21, 0.6)]),
    shrub_toyon=dict(
        seed=9, cells=("toy_1", "toy_2", "toy_3"), w=(1, 1, 0.55), tufts=("toy_c", "toy_d"), turn=(0.9, 0.55, 0.20), cards=430, size=(0.86, 1.18), over=(0.76, 1.08), stem=(0.030, 0.0085), foot=0.13, dead=10, back=0.85, low=0.30, wild=0.05, own=0.44, sway=0.55, gain=1.08,
        lobes=[(0.05, 0.05, 1.72, 0.46, 0.44, 0.42, 1.2), (0.58, 0.15, 1.38, 0.42, 0.42, 0.40, 1), (-0.52, 0.22, 1.48, 0.42, 0.44, 0.42, 1), (0.18, -0.58, 1.26, 0.46, 0.40, 0.38, 1), (0.05, 0.68, 1.18, 0.44, 0.38, 0.38, 1), (-0.52, -0.46, 1.10, 0.40, 0.40, 0.36, 1),
               (0.84, -0.32, 0.88, 0.32, 0.34, 0.32, 0.8), (-0.92, 0.05, 0.92, 0.28, 0.36, 0.32, 0.8), (0.72, 0.62, 0.80, 0.33, 0.30, 0.30, 0.8), (-0.46, 0.80, 0.74, 0.34, 0.28, 0.28, 0.7), (0.30, 0.02, 2.00, 0.26, 0.24, 0.22, 0.6), (-0.22, -0.86, 0.66, 0.30, 0.24, 0.24, 0.6)]),
    shrub_dry=dict(
        seed=13, cells=("dry_1", "dry_2", "dead_1"), w=(1, 1, 0.5), tufts=("dry_c", "dry_d"), turn=(0.55, 0.75, 0.55), cards=360, size=(0.75, 1.20), over=(0.70, 1.15), stem=(0.0085, 0.0032), foot=0.07, dead=20, back=0.96, low=0.03, wild=0.14, own=0.55, sway=0.35, gain=1.06, twigs=5, wood="stem_dead",
        lobes=[(0.03, 0.02, 0.50, 0.19, 0.18, 0.24, 1.2), (0.27, 0.12, 0.42, 0.18, 0.19, 0.21, 1), (-0.27, 0.08, 0.44, 0.17, 0.20, 0.23, 1), (0.10, -0.29, 0.36, 0.20, 0.17, 0.19, 1), (-0.05, 0.33, 0.33, 0.19, 0.16, 0.18, 1), (-0.30, -0.25, 0.28, 0.17, 0.17, 0.17, 0.9), (0.42, -0.14, 0.24, 0.14, 0.16, 0.15, 0.8), (-0.47, 0.14, 0.22, 0.12, 0.16, 0.14, 0.7)]),
    agave_a=dict(seed=17, sway=0.10))


def shell_sites(sp, lob, n, rng, step=1.0):
    """Points spread evenly over the outside of the lobes, with the outward direction there and the lobe they belong to."""
    P, N, Q, W = [], [], [], []
    for k, (x, y, z, a, b, c, w) in enumerate(lob):
        d = norm(sphere_dirs(int(900 * w)) + rng.normal(size=(int(900 * w), 3)) * 0.06); r = np.array([a, b, c]); p = np.array([x, y, z]) + d * r * rng.uniform(*sp["over"], (len(d), 1)) ** step; m = norm(d / r); ok = (p[:, 2] > sp["low"]) & (d[:, 2] > -0.55)
        for j, o in enumerate(lob):                     # what lies deep inside a neighbour would never be seen
            if j != k:
                ok &= np.linalg.norm((p - np.array(o[:3])) / np.array(o[3:6]), axis=1) > 0.72
        P.append(p[ok]); N.append(m[ok]); Q.append(np.full(ok.sum(), k)); W.append(rng.random(ok.sum()) * (0.55 + 0.45 * w))
    P, N, Q, W = map(np.concatenate, (P, N, Q, W)); i = pick_n(P, W, n); return P[i], N[i], Q[i]


def put_cards(sp, atlas, P, N, names, weights, rng, size, style=None, per=1, root=(0, 0, 0)):
    """Leaf cards whose tips lie at P. Upright plants point their shoots up, mounds point them outward."""
    C = Cards(); wn, wu, wo = sp["turn"]; w = np.array(weights, float); w /= w.sum()
    for i, (p, n) in enumerate(zip(P, N)):
        out = norm((p - np.array(root)) * (1, 1, 0.35)); prev = []; ph = rng.random()
        for j in range(per):
            a = norm(n * wn + np.array([0, 0, wu]) + out * wo + rng.normal(size=3) * 0.24); nm = names[int(rng.choice(len(names), p=w))]; c = atlas.cells[nm]; L = c["size"] * rng.uniform(*size) * (1.22 if rng.random() < sp["wild"] else 1.0); f = facing(a, norm(n + (0, 0, 0.2) + rng.normal(size=3) * 0.45), rng, prev or None, views=1.0); prev.append(f); q = p - a * L * sp["back"] * rng.uniform(0.86, 1.04)
            if q[2] < -0.05:
                q[2] = rng.uniform(-0.05, 0.03)
            st = (1 if rng.random() < 0.6 else 0) if style is None else style; C.add(q, a, f, L, nm, st, 0.0 if st == 2 else rng.uniform(-0.45, 0.45), 0.0 if st == 2 else rng.uniform(0.05, 0.30), 0.0, i, ph)
    return C


def dead_cards(sp, atlas, lob, n, rng, size=(0.55, 1.05)):
    """Bare grey twigs that stick out around the foot of the plant."""
    C = Cards(); rad = max(np.abs(lob[:, 0]).max(), np.abs(lob[:, 1]).max())
    for i in range(n):
        az = TAU * (i + rng.uniform(-0.4, 0.4)) / n; e = math.radians(rng.uniform(8, 58)); d = np.array([math.cos(az) * math.cos(e), math.sin(az) * math.cos(e), math.sin(e)]); p = np.array([math.cos(az), math.sin(az), 0]) * rad * rng.uniform(0.12, 0.62) + (0, 0, rng.uniform(0.0, 0.10)); nm = ("dead_1", "dead_2")[rng.integers(2)]
        C.add(p, d, facing(d, norm(d * (1, 1, 0) + (0, 0, 0.4)), rng), atlas.cells[nm]["size"] * rng.uniform(*size) * max(1.0, rad / 0.75), nm, 0, rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.25), 0.0, -1, rng.random())
    return C


def stems(sp, atlas, lob, rng, detail=1.0):
    """Woody stems from the root crown to every lobe, forking inside it."""
    out = dict(P=[], N=[], UV=[], T=[], H=[]); b0 = 0; r0, r1 = sp["stem"]

    def add(P, ra, rb, sides, wood):
        nonlocal b0
        V, T, st = tube(P, np.linspace(ra, rb, len(P)), sides); u0, u1, v0, v1 = atlas.strip[wood]; L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); k = min(L / 0.7, 1.0); o = rng.uniform(0, 1 - k) if k < 1 else 0.0
        out["P"].append(V); out["N"].append(norm(V - np.repeat(P, sides + 1, 0))); out["UV"].append(np.stack([u0 + (0.04 + 0.92 * st[:, 1]) * (u1 - u0), v0 + (0.01 + 0.98 * (o + k * st[:, 0])) * (v1 - v0)], 1)); out["T"].append(T + b0); out["H"].append(V[:, 2]); b0 += len(V)
    wood = sp.get("wood", "stem"); order = np.argsort(-lob[:, 6])
    for q, k in enumerate(order):
        x, y, z, a, b, c, w = lob[k]; az = math.atan2(y, x) + rng.normal(0, 0.35); s = sp["foot"] * rng.uniform(0.3, 1.0); p0 = np.array([math.cos(az) * s, math.sin(az) * s, -0.06]); p3 = np.array([x, y, z - 0.25 * c]); d = p3 - p0; side = perp(norm(d)) * rng.uniform(-0.10, 0.10) * np.linalg.norm(d); up = 0.10 * np.linalg.norm(d[:2])
        pts = np.array([p0, lerp(p0, p3, 0.30) + side + (0, 0, -up), lerp(p0, p3, 0.66) - side * 0.7 + (0, 0, -0.4 * up), p3]); main = catmull(pts, np.linalg.norm(d) / (5 if detail > 0.6 else 2.4)); add(main, r0 * rng.uniform(0.75, 1.15), r1 * 1.3, 5 if detail > 0.6 and r0 > 0.02 else 4 if detail > 0.6 else 3, wood)
        if detail > 0.6:
            for j in range(sp.get("twigs", 2)):
                dd = norm(sphere_dirs(24)[rng.integers(24)] * (1, 1, 0.5) + norm(d) * 0.6 + (0, 0, 0.3)); g, _ = along(main, rng.uniform(0.45, 0.95)); e = np.array([x, y, z]) + dd * np.array([a, b, c]) * rng.uniform(0.75, 1.05); add(np.array([g, lerp(g, e, 0.55) + rng.normal(size=3) * 0.05 * np.linalg.norm(e - g), e]), r1 * 1.05, r1 * 0.45, 3, wood)
    if detail > 0.6:                                    # dead sticks low down
        for j in range(5):
            az = rng.uniform(0, TAU); e = math.radians(rng.uniform(12, 50)); d = np.array([math.cos(az) * math.cos(e), math.sin(az) * math.cos(e), math.sin(e)]); L = np.linalg.norm(lob[:, :2], axis=1).max() * rng.uniform(0.7, 1.15); add(np.array([d * 0.03 - (0, 0, 0.03), d * L * 0.5 + rng.normal(size=3) * 0.03, d * L + (0, 0, rng.uniform(-0.02, 0.06))]), r1 * 1.3, r1 * 0.5, 3, "stem_dead")
    return {k: np.concatenate(v) for k, v in out.items()}


OCC = sphere_dirs(48)


def shade_ao(P, N, grid, floor=0.12, gain=1.20, wrap=0.75, tmax=1.7):
    g, lo, cell, _ = grid; d = OCC[OCC[:, 2] > -0.35]; reps = np.concatenate([d, d[d[:, 2] > 0.1], d[d[:, 2] > 0.45]]); v = grid_visibility(g, lo.astype(np.float64), cell, P.astype(np.float64), N.astype(np.float64), reps.astype(np.float64), wrap, 0.05, tmax)
    return np.clip(floor + (gain - floor) * v, 0, 1) * (0.55 + 0.45 * smoothstep(-0.02, 0.32, P[:, 2]))


def leaf_mesh(sp, R, C, atlas, grid, rng, top, scale=1.0, noise=0.16, dim=1.0):
    """Cards -> mesh with normals bent to the lobes, and the wind, occlusion and phase colours."""
    M = C.mesh(atlas, scale); N, _ = dome_normal(M["P"], R); F = M["F"]; F = np.where((F * N).sum(1, keepdims=True) < 0, -F, F); M["N"] = norm(N * (1 - sp["own"]) + F * sp["own"] + rng.normal(size=(len(C.rows), 3))[M["own"]] * noise)
    ao = np.ones(len(N)) if grid is None else shade_ao(M["P"] + N * 0.03, N, grid) * dim; ph = np.array([q[10] for q in C.rows])[M["own"]]; z = np.clip(M["P"][:, 2] / top, 0, 1.1); M["C"] = np.stack([0.10 + 0.75 * M["H"] ** 1.3, np.clip(sp["sway"] * z ** 1.3, 0, 1), ao, ph], 1); return M


def join(parts):
    n = 0; out = {k: [] for k in ("P", "N", "UV", "C", "T")}
    for p in parts:
        for k in ("P", "N", "UV", "C"):
            out[k].append(p[k])
        out["T"].append(p["T"] + n); n += len(p["P"])
    M = {k: np.concatenate(v) for k, v in out.items()}; M["mat"] = np.zeros(len(M["T"]), int); return M


def agave(sp, atlas, lod, scale=1.0):
    """A rosette: every leaf is a closed, gutter-shaped blade with its own bend; the lowest leaves are dry."""
    rng = np.random.default_rng(sp["seed"]); n = (46, 29, 15)[lod]; rows = np.array([(0, 0.10, 0.27, 0.48, 0.68, 0.86, 1.0), (0, 0.22, 0.52, 0.80, 1.0), (0.05, 0.55, 1.0)][lod]); out = dict(P=[], N=[], UV=[], T=[], C=[]); base = 0
    prof = lambda s: np.interp(s, [0, 0.10, 0.28, 0.52, 0.72, 0.86, 0.94, 1.0], [0.86, 0.70, 0.84, 1.0, 0.84, 0.52, 0.26, 0.03])
    for i in range(n):
        u = (i + 0.5) / n; az = i * 2.39996 + rng.normal(0, 0.10); el = math.radians(lerp(84, 6, u ** 0.80) + rng.normal(0, 4)); L = lerp(0.44, 0.74, min(u * 1.7, 1) ** 0.7) * rng.uniform(0.90, 1.08) * (1 - 0.12 * smoothstep(0.85, 1, u)); W = lerp(0.070, 0.150, min(u * 1.5, 1)) * rng.uniform(0.9, 1.1) * scale * (1, 1.12, 1.25)[lod]; bend = lerp(0.05, 0.75, u) * rng.uniform(0.3, 1.2); old = u > 0.84 and rng.random() < 0.75
        fold = 1.1 if rng.random() < 0.10 and u > 0.4 else 0.0; s = np.linspace(0, 1, 25); e = el + 0.22 - bend * s ** 1.5 * (1 if u < 0.6 else 1.15) + 0.35 * bend * smoothstep(0.6, 1, s) - fold * smoothstep(0.52, 0.62, s); yaw = az + rng.normal(0, 0.10) * s; d = np.stack([np.cos(yaw) * np.cos(e), np.sin(yaw) * np.cos(e), np.sin(e)], 1)
        r0 = lerp(0.012, 0.060, u); C = np.array([math.cos(az) * r0, math.sin(az) * r0, lerp(0.17, 0.035, u)]) + np.r_[np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) / 2, axis=0)] * L / 24; j = np.clip(np.rint(rows * 24).astype(int), 0, 24); C, d, y = C[j], d[j], yaw[j]; w = W * prof(rows); side = np.stack([-np.sin(y), np.cos(y), 0 * y], 1); up = norm(np.cross(d, side)); up = np.where(up[:, 2:] < 0, -up, up) if u > 0.3 else -norm(np.stack([np.cos(y), np.sin(y), 0 * y], 1) - d * (np.stack([np.cos(y), np.sin(y), 0 * y], 1) * d).sum(1, keepdims=True))
        roll = rng.normal(0, 0.16); side, up = side * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - side * math.sin(roll); gut = 0.30 * w[:, None] * (1.0 - 0.3 * rows[:, None]); th = (0.22 * w * (1.25 - 0.55 * rows) + 0.004)[:, None]; a, b, v0, v1 = atlas.strip["agave_old" if old else "agave"]; m = len(rows)
        Lp, Rp = C + side * w[:, None] / 2 + up * gut, C - side * w[:, None] / 2 + up * gut; uu = lambda t: a + (b - a) * (0.03 + 0.94 * t); vv = v0 + (0.004 + 0.992 * rows) * (v1 - v0); sheets = [np.stack([Lp, C, Rp], 1), np.stack([Rp, C - up * th, Lp], 1)] if lod == 0 else [np.stack([Lp, Rp], 1), np.stack([Rp, C - up * th, Lp], 1)] if lod == 1 else [np.stack([Lp, Rp], 1)]
        for q, V in enumerate(sheets):
            k = V.shape[1]; tt = np.linspace(0, 1, k); g = np.arange(m - 1)[:, None] * k + np.arange(k - 1)[None]; g = np.stack([g, g + 1, g + k + 1, g + k], -1).reshape(-1, 4); T = np.concatenate([g[:, [0, 1, 2]], g[:, [0, 2, 3]]]); P = V.reshape(-1, 3); nn = vertex_normals(P, T); want = np.repeat(up if q == 0 else -up, k, 0); nn = np.where((nn * want).sum(1, keepdims=True) < 0, -nn, nn)
            if q == 0 and lod > 0:                      # the flat top of the lower levels still shades like a gutter
                nn = norm(nn - 0.35 * np.repeat(side, k, 0) * np.tile([1, -1], m)[:, None] * (1 if lod == 1 else 0.3))
            if lod == 2:
                nn = norm(0.35 * nn + norm(P - (0, 0, 0.02)))
            deep = smoothstep(0.0, 0.55, np.repeat(rows, k)); ao = np.clip((0.34 + 0.66 * deep) * (1 if q == 0 else 0.62 + 0.25 * deep) * (0.78 + 0.22 * smoothstep(0, 0.35, P[:, 2])), 0, 1); s_ = np.repeat(rows, k)
            out["P"].append(P); out["N"].append(nn); out["T"].append(T + base); out["UV"].append(np.stack([np.tile(uu(tt if q == 0 else 1 - tt), m), np.repeat(vv, k)], 1)); out["C"].append(np.stack([0 * ao, sp["sway"] * s_ ** 2, ao, np.full(len(P), rng.random())], 1)); base += len(P)
    M = {k: np.concatenate(v) for k, v in out.items()}; M["mat"] = np.zeros(len(M["T"]), int); return M


SWITCH = (100.0, 31.0)                  # pixels per metre at 1080 lines where the engine hands over to LOD1 (9 m) and LOD2 (30 m)


def texture(atlas):
    """The atlas as the software renderer wants it."""
    import trees_view as V
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8); one = np.full(atlas.a.shape + (1,), 255, np.uint8)
    TX, lev = V.pack_textures([dict(base=np.concatenate([u8(atlas.rgb), u8(atlas.a)[..., None]], -1), normal=np.concatenate([u8(atlas.n * .5 + .5), one], -1), orm=np.concatenate([u8(atlas.orm), one], -1), alpha=True)], False); return TX, lev, np.array([True])


def solve(make, want, tex, box, px, lo=0.55, hi=1.6, steps=6):
    """Card scale at which a lower level covers as many pixels as LOD0 does at the switch."""
    for _ in range(steps):
        s = 0.5 * (lo + hi); c = np.mean([q.mean() for q in coverage(make(s), tex, box, px)]); lo, hi = (s, hi) if c < want else (lo, s)
    return s, c


def plant(name, atlas, tex):
    sp = PLANTS[name]; rng = np.random.default_rng(sp["seed"]); t0 = time.time()
    if name.startswith("agave"):
        A = agave(sp, atlas, 0); box = bounds(A); out = [A]
        for l in (1, 2):
            want = np.mean([q.mean() for q in coverage(A, tex, box, SWITCH[l - 1])]); s, c = solve(lambda k: agave(sp, atlas, l, k), want, tex, box, SWITCH[l - 1]); out.append(agave(sp, atlas, l, s)); print(f"   LOD{l} width x {s:.2f}, cover {c:.3f} of {want:.3f}", flush=True)
        return out
    lob = np.array(sp["lobes"], float); top = (lob[:, 2] + lob[:, 5]).max(); c = (lob[:, :3] * lob[:, 6:]).sum(0) / lob[:, 6].sum(); R = dict(masses=lob[:, :6].tolist(), crown=((c[0], c[1], 0.45 * c[2]), (np.abs(lob[:, 0]).max() + 0.2, np.abs(lob[:, 1]).max() + 0.2, top - 0.45 * c[2])), mass_shade=0.60, up_shade=0.10)
    # LOD0: single shoots, stems, dead twigs
    wood = stems(sp, atlas, lob, rng); dead = dead_cards(sp, atlas, lob, sp["dead"], rng); n0 = min(sp["cards"], (2490 - len(wood["T"])) // 4 - len(dead.rows)); P, N, _ = shell_sites(sp, lob, n0 // 2, rng); K = put_cards(sp, atlas, P, N, sp["cells"], sp["w"], rng, sp["size"], per=2)
    grid = density_grid([(K.mesh(atlas), K)], atlas, cell=0.07, k=0.5)

    def bark(W, dim=1.0):
        z = np.clip(W["H"] / top, 0, 1); ao = shade_ao(W["P"] + W["N"] * 0.02, W["N"], grid, wrap=0.5) * dim; W["C"] = np.stack([0 * ao, sp["sway"] * z ** 1.3, ao, 0 * ao + 0.5], 1); return W
    out = [join([bark(wood), leaf_mesh(sp, R, dead, atlas, grid, rng, top), leaf_mesh(sp, R, K, atlas, grid, rng, top)])]; box = bounds(out[0]); info = [len(K.rows)]
    # LOD1 and LOD2: tufts instead of single shoots
    for l, (count, per, style, dn, shrink) in enumerate((((690 - 0) // 4, 2, None, 8, 0.75), (28, 1, 2, 2, 0.70)), 1):
        parts = []
        if l == 1:
            w1 = bark(stems(sp, atlas, lob, np.random.default_rng(sp["seed"]), 0.4)); parts.append(w1); count = (690 - len(w1["T"])) // 4 - dn
        d1 = dead_cards(sp, atlas, lob, dn, rng, (0.8, 1.2))
        if l == 2:
            d1.rows = [q[:5] + (2, 0.0, 0.0, 0.0) + q[9:] for q in d1.rows]
        sq = dict(sp, over=(sp["over"][0] * 0.92, sp["over"][1] * 0.94), wild=sp["wild"] * 0.5, back=sp["back"] * 0.92); P, N, _ = shell_sites(sq, lob, count // per, rng); K = put_cards(sq, atlas, P, N, sp["tufts"], (1, 0.8), rng, (shrink, shrink * 1.35), style, per)
        want = np.mean([q.mean() for q in coverage(out[0], tex, box, SWITCH[l - 1])]); mk = lambda s: join(parts + [leaf_mesh(sp, R, d1, atlas, None, rng, top), leaf_mesh(sp, R, K, atlas, None, rng, top, s)]); s, c = solve(mk, want, tex, box, SWITCH[l - 1])
        out.append(join(parts + [leaf_mesh(sp, R, d1, atlas, grid, rng, top), leaf_mesh(sp, R, K, atlas, grid, rng, top, s)])); info.append((len(K.rows), f"x {s:.2f}", f"cover {c:.3f} of {want:.3f}"))
    print(f"   cards {info}  {time.time() - t0:.0f}s", flush=True); return out


def bounds(M):
    P = M["P"]; e = np.linalg.norm(P[:, :2], axis=1).max() + 0.03; return (-e, e, min(P[:, 2].min(), 0) - 0.02, P[:, 2].max() + 0.03)


def build(blend=True):
    import dk, bpy
    t0 = time.time()
    with open(f"{WORK}/cells_shrubs.pkl", "rb") as f:
        C = pickle.load(f)
    for nm, c in C.items():                             # tufts stand in for several layers of shoots
        if nm.endswith(("_c", "_d")):
            c["trans"] = c["trans"] * 0.85
    for k, g in (("sage", 1.10), ("coy", 1.10), ("cham", 1.12), ("toy", 1.08), ("dry", 1.06), ("dead", 1.06)):       # the world tints every plant between 0.74 and 1.0, so the maps start a little brighter
        for nm in C:
            if nm.startswith(k + "_"):
                C[nm] = tone(C[nm], (g, g, g))
    atlas = ShrubAtlas(C); tex = texture(atlas); atlas.finish(f"{WORK}/shrubs_leaves", 78, 74, 66); dk.reset(); f = f"{WORK}/shrubs_leaves"; mat = [dk.material("leaves", f + "_b.webp", f + "_n.jpg", f + "_o.jpg", shader="foliage", cutout=True, two_sided=True)]; obs = []
    for name in PLANTS:
        print("==", name, flush=True); L = plant(name, atlas, tex); o = [to_object(f"{name}_LOD{i}", M, mat) for i, M in enumerate(L)]; b = bounds(L[0]); print(f"   tris {[dk.tris(q) for q in o]}  verts {[len(M['P']) for M in L]}  radius {b[1]:.2f} m, height {b[3]:.2f} m", flush=True); obs += o
    path = slim(dk.export_glb("shrubs.glb", obs)); print(f"built shrubs: {os.path.getsize(path) / 1e6:.2f} MB  {time.time() - t0:.0f}s", flush=True)
    if blend:
        for o in obs:
            hide = not o.name.endswith("LOD0"); o.hide_set(hide); o.hide_render = hide
        dk.save_blend("shrubs.blend")


# ================================================================================================ looking at them
DIST = dict(shrub_sage=(2.7, 0.42), shrub_coyote=(3.6, 0.58), shrub_chamise=(3.7, 0.68), shrub_toyon=(5.2, 1.0), shrub_dry=(2.4, 0.34), agave_a=(2.6, 0.34))


def look(names):
    import trees_view as V, dk
    f = os.path.join(dk.MODELS, "shrubs.glb"); sc = V.Scene(); ims, lab = [], []
    for nm in names:
        d, h = DIST[nm]
        for lod, az, sun, k in ((0, 20, 60, 1.0), (0, 200, 40, 1.0), (0, 110, 190, 1.0), (1, 20, 60, 1.0), (2, 20, 60, 1.0), (2, 200, 40, 1.0)):
            sc.clear(); sc.add(f, f"{nm}_LOD{lod}"); ims.append(sc.render(V.orbit(az, d * k, 1.15), (0, h, 0), (640, 480), 42, sun)); lab.append(f"{nm} LOD{lod} view {az} sun {sun}")
    return V.grid(ims, 6 if len(names) > 1 else 3, f"{WORK}/shrubs_look.png" if len(names) > 1 else f"{WORK}/{names[0]}_look.png", lab)


def match(names):
    """Cover and light of each lower level against LOD0 at the distance where the engine switches."""
    import trees_view as V, dk
    f = os.path.join(dk.MODELS, "shrubs.glb"); sc = V.Scene()
    for nm in names:
        for l, px in ((1, SWITCH[0]), (2, SWITCH[1])):
            d = 1080 / (2 * px * math.tan(math.radians(30))); res = (360, 300) if l == 1 else (140, 110); fov = math.degrees(2 * math.atan(res[1] / 2 / (px * d))); row = []
            for off in (15, 90, 165):
                r = []
                for lod in (0, l):
                    sc.clear(); sc.add(f, f"{nm}_LOD{lod}"); a = []
                    for az in (30, 150, 270):
                        im = sc.render(V.orbit(az, d, 1.6), (0, DIST[nm][1], 0), res, fov, az + off, raw=True, ss=2, hills=False, sm=768); m = (sc.last >= 0).reshape(res[1], 2, res[0], 2).mean((1, 3)); a.append((m.sum(), (im * (m > 0.99)[..., None]).sum((0, 1)) / max((m > 0.99).sum(), 1)))
                    r.append((np.mean([q[0] for q in a]), np.mean([q[1] for q in a], 0)))
                row.append(f"cover {r[1][0] / r[0][0]:.2f} light {np.round(r[1][1] / r[0][1], 2)}")
            print(f"  {nm} LOD{l}  front {row[0]}  side {row[1]}  back {row[2]}", flush=True)


def hill(path=None):
    """A slope planted the way the world plants it, seen from the road: sun behind the camera, beside it, and in front."""
    import trees_view as V, dk
    f = os.path.join(dk.MODELS, "shrubs.glb"); names = list(PLANTS); w = np.array([1.0, 0.9, 0.7, 0.25, 0.3, 0.12]); w /= w.sum(); ims, lab = [], []
    for k, (sun, tag) in enumerate(((150, "sun behind"), (90, "sun beside"), (5, "sun ahead"))):
        rng = np.random.default_rng(4); sc = V.Scene(); X = []
        for _ in range(4000):
            z = -rng.uniform(1.5, 70); x = rng.uniform(-0.75, 0.75) * (6 - z); s = float(np.clip(rng.lognormal(0.02, 0.26), 0.5, 1.7))
            if all((x - a) ** 2 + (z - b) ** 2 > (0.8 * (s + c)) ** 2 for a, b, c in X) and len(X) < 230:
                X.append((x, z, s)); d = math.hypot(x, z - 4); nm = names[int(rng.choice(6, p=w))]; sc.add(f, f"{nm}_LOD{0 if d < 9.5 else 1 if d < 30 else 2}", (x, max(-z - 3, 0) * 0.16, z), rng.uniform(0, TAU), s)
        ims.append(sc.render((0, 1.5, 4.0), (0, 1.9, -10), (1280, 640), 50, 180 + sun if sun != 5 else 185, sm=4096)); lab.append(tag)
    return V.grid(ims, 1, path or f"{WORK}/shrubs_hill.png", lab)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"; names = [a for a in sys.argv[2:] if a in PLANTS] or list(PLANTS)
    if cmd == "cells":
        make_cells()
    if cmd == "build":
        build("noblend" not in sys.argv)
    if cmd == "look" or "look" in sys.argv[2:]:
        look(names)
    if cmd == "match" or "match" in sys.argv[2:]:
        match(names)
    if cmd == "hill" or "hill" in sys.argv[2:]:
        hill()
