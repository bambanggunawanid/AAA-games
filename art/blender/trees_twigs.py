"""Twigs for the foliage atlases, modelled leaf by leaf and baked straight down to atlas cells.

    python art/blender/trees_twigs.py oak        -> $DK_WORK/tw_oak.png (contact sheet of the baked cells)

A twig is a Soup in card space: x right, y along the twig (base at y = 0), z toward the viewer, metres.
bake_cell() returns base colour (sRGB) + alpha, tangent-space normal, occlusion, roughness and translucency.
"""
from trees_lib import *
from PIL import Image


def lin(r, g, b):
    c = np.array([r, g, b], float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def enc(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)


def noise2(shape, cell, seed, octaves=3):
    """Cheap smooth value noise image, about -1..1."""
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed); H, W = shape; out = np.zeros(shape, np.float32); a = 1.0; tot = 0
    for o in range(octaves):
        c = max(cell / 2 ** o, 2); gh, gw = int(H / c) + 3, int(W / c) + 3
        g = rng.uniform(-1, 1, (gh, gw)).astype(np.float32)
        z = zoom(g, (H / (gh - 2), W / (gw - 2)), order=1)[:H, :W]
        out[:z.shape[0], :z.shape[1]] += a * z; tot += a; a *= 0.55
    return out / tot


# ------------------------------------------------------------------------------------------------ parts
def blade(L, W, rows=13, cup=0.6, arch=0.35, groove=0.05, teeth=0.0, widest=0.45, blunt=0.55, curl=0.0, rng=None):
    """One leaf blade along +y, upper side +z, margins rolled down by `cup`, spiny margin if `teeth`."""
    s = np.linspace(0, 1, rows); T = np.array([-1, -0.55, 0, 0.55, 1.0])
    p = math.log(0.5) / math.log(widest)
    h = W / 2 * np.power(np.clip(np.sin(math.pi * np.clip(s, 1e-4, 1 - 1e-4) ** p), 0, 1), blunt)
    h[0] = W * 0.03; h[-1] = W * 0.012
    X = T[None] * h[:, None]; Y = np.repeat((s * L)[:, None], 5, 1)
    if teeth:
        odd = np.arange(rows) % 2 == 1                      # a few irregular forward-pointing spines, shallow bays between them
        for c in (0, 4):
            j = rng.random(rows); k = np.where(odd, 1 + teeth * (j ** 2 * 1.9), 1 - teeth * 0.45 * j); k[0] = k[-1] = 1
            X[:, c] *= k; f = np.where(odd, L * 0.03 * j, 0); f[-1] = 0; Y[:, c] += f
    Z = -cup * h[:, None] * T[None] ** 2 - arch * L * ((s - 0.3) ** 2)[:, None] * np.where(s > 0.3, 1, 0.5)[:, None]
    Z[:, 2] -= groove * W * np.sin(math.pi * s)
    if curl:
        a = curl * (s - 0.2); c, sn = np.cos(a)[:, None], np.sin(a)[:, None]
        X, Z = X * c - Z * sn, X * sn + Z * c
    i = np.arange(rows - 1)[:, None] * 5 + np.arange(4)[None]
    q = np.stack([i, i + 1, i + 6, i + 5], -1).reshape(-1, 4)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return np.stack([X, Y, Z], -1).reshape(-1, 3), tri, np.repeat(s, 5), np.tile(T, rows)


def basis(y, z):
    """Columns x, y, z of a frame whose y is exact and whose z is as near as possible to the one asked for."""
    y = norm(y); x = np.cross(y, z); x = x / max(np.linalg.norm(x), 1e-9)
    return np.stack([x, y, np.cross(x, y)], 1)


OAK = dict(dark=lin(70, 82, 42), light=lin(103, 114, 58), young=lin(118, 132, 62), yellow=lin(152, 132, 70), dead=lin(122, 88, 56),
           under=lin(122, 126, 92), stem=lin(104, 90, 68), green_stem=lin(104, 104, 62))


def put_leaf(S, p, d, n, L, W, rng, pal, kind="oak", age=None, petiole=0.1):
    u = rng.random() if age is None else age
    c = lerp(pal["dark"], pal["light"], u ** 1.2) * rng.uniform(0.88, 1.12)
    tr = 0.62 + 0.2 * u
    v = rng.random()
    if v < 0.035:
        c = pal["yellow"] * rng.uniform(0.85, 1.1); tr = 0.8
    elif v < 0.05:
        c = pal["dead"] * rng.uniform(0.8, 1.1); tr = 0.45
    elif u > 0.8:
        c = lerp(c, pal["young"], 0.6); tr = 0.9
    V, T, s, t = blade(L, W, cup=rng.uniform(0.35, 0.85), arch=rng.uniform(0.1, 0.5), teeth=rng.uniform(0.1, 0.2), curl=rng.uniform(-0.5, 0.5), rng=rng,
                       widest=rng.uniform(0.4, 0.5))
    M = basis(d, n); r = rng.random()
    V = V @ M.T + p + M[:, 1] * L * petiole
    A = attrs(len(V), c, 0.46 + 0.1 * rng.random(), tr, s, t, LEAF, r)
    A[:, A_RGB] *= (0.94 + 0.12 * s[:, None])
    S.add(V, T, A)
    q = np.stack([p, p + M[:, 1] * L * petiole * 0.6 + M[:, 2] * L * 0.02, p + M[:, 1] * L * (petiole + 0.06)])
    Vp, Tp, st = tube(q, [L * 0.018, L * 0.014, L * 0.012], 4)
    S.add(Vp, Tp, attrs(len(Vp), lerp(pal["green_stem"], c, 0.4), 0.6, 0.15, st[:, 0], st[:, 1], STEM, r))


def shoot(p, d, L, rng, bend=0.35, wob=0.12, n=7, up=(0, 1, 0)):
    """A sinuous shoot polyline that leans toward `up` as it goes."""
    P = [np.asarray(p, float)]; d = norm(d); step = L / (n - 1)
    for i in range(n - 1):
        d = norm(d + np.asarray(up) * bend / n + rng.normal(size=3) * (wob, wob, wob * 0.7)); P.append(P[-1] + d * step)
    return np.array(P)


def oak_twig(seed, leaves=50, side=7, h=0.36, width=0.27, leaf=(0.052, 0.074), spread=48, bare=0.05, flat=0.6):
    rng = np.random.default_rng(seed); S = Soup()
    main = shoot((0, 0, 0), (rng.uniform(-0.12, 0.12), 1, 0.04), h * 0.80, rng, bend=0.2, wob=0.10, n=10)
    runs = [(main, 0.0044, 1.0)]
    sgn = rng.choice([-1, 1])
    for k in range(side):
        f = bare + 0.06 + (0.86 - bare) * (k + rng.uniform(-0.2, 0.2)) / max(side - 1, 1)
        x = np.clip(f, 0.05, 0.93) * (len(main) - 1); i = int(x); p = lerp(main[i], main[min(i + 1, len(main) - 1)], x - i)
        t = norm(main[min(i + 1, len(main) - 1)] - main[max(i - 1, 0)])
        a = math.radians(spread * rng.uniform(0.75, 1.3)); sgn = -sgn
        o = norm(np.array([sgn, 0, rng.uniform(-0.7, 0.8) * (1 - flat) * 2]))
        d = t * math.cos(a) + o * math.sin(a)
        L = width * (0.62 - 0.36 * abs(f - 0.34)) * rng.uniform(0.75, 1.15) * (1.0 if f < 0.75 else 0.72)
        runs.append((shoot(p, d, L, rng, bend=0.5, n=7), 0.0026, 0.62))
        if L > 0.1 and rng.random() < 0.55:
            q = runs[-1][0]; j = rng.integers(2, 5); s2 = rng.choice([-1, 1])
            t2 = norm(q[j + 1] - q[j - 1]); o2 = np.array([-t2[1], t2[0], 0]) * s2
            runs.append((shoot(q[j], t2 * 0.75 + o2 * 0.65 + (0, 0, rng.uniform(-0.3, 0.3)), L * rng.uniform(0.35, 0.55), rng, bend=0.4, n=5), 0.0018, 0.4))
    for P, r, _ in runs:
        V, T, st = tube(P, np.linspace(r, r * 0.45, len(P)), 6)
        c = lerp(OAK["stem"], OAK["green_stem"], st[:, :1] * 0.7) * rng.uniform(0.9, 1.1)
        S.add(V, T, attrs(len(V), c, 0.82, 0.0, st[:, 0], st[:, 1], STEM, rng.random()))
    want = np.array([w * len(P) for P, _, w in runs]); want = want / want.sum() * leaves
    for (P, r, _), m in zip(runs, want):
        m = max(3, int(round(m))); main_run = r > 0.004
        side_ = rng.choice([-1, 1])
        lo = 0.24 if main_run else 0.16
        for k in range(m):
            f = lo + (1 - lo) * ((k + 0.5) / m) ** 0.85
            x = min(f, 0.999) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); t = norm(P[i + 1] - P[i])
            side_ = -side_
            tipness = smoothstep(0.75, 1.0, f)
            a = math.radians(lerp(rng.uniform(42, 78), rng.uniform(5, 40), tipness))
            o = np.array([-t[1], t[0], 0.0]) * side_
            o = norm(o + np.array([0, 0, rng.normal(0, 0.45)]))
            d = t * math.cos(a) + o * math.sin(a) + np.array([0, 0, rng.normal(0, 0.16)])
            nrm = norm(np.array([0, 0, 1.0]) + rng.normal(size=3) * (0.42, 0.42, 0.1))
            if rng.random() < 0.10:
                nrm = -nrm                                  # a few show the pale underside
            L = rng.uniform(*leaf) * (1.0 if f < 0.9 else 0.82)
            put_leaf(S, p, d, nrm, L, L * rng.uniform(0.52, 0.68), rng, OAK, age=np.clip(rng.beta(1.6, 2.2) + 0.25 * tipness, 0, 1))
    return S


OAK_TWIGS = [dict(seed=11, leaves=60, side=8), dict(seed=12, leaves=58, side=7), dict(seed=13, leaves=54, side=7), dict(seed=14, leaves=36, side=5, spread=40),
             dict(seed=15, leaves=60, side=8, spread=55), dict(seed=16, leaves=56, side=7), dict(seed=17, leaves=48, side=6, spread=60), dict(seed=18, leaves=30, side=4, spread=42)]


def spray(seed, twigs, size, n=9, twig_scale=1.55, stem=0.010, fan=70, col=None, reach=0.50, bend=0.25, tilt=0.4):
    """A bough: n twigs (Soup, stem x) on one branch, about `size` metres across.  Lower LODs use these, so leaf size stays the same."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.15, 0.15), 1, 0), size * reach, rng, bend=bend, wob=0.13, n=11)
    col = OAK["stem"] if col is None else col; sg = rng.choice([-1, 1]); tubes = [(main, stem)]
    for k in range(n):
        f = 1.0 if k == n - 1 else 0.03 + 0.90 * (k + rng.uniform(-0.25, 0.25)) / (n - 1); x = np.clip(f, 0.05, 1) * (len(main) - 1.001); i = int(x); p = lerp(main[i], main[i + 1], x - i); t = norm(main[i + 1] - main[i]); sg = -sg
        a = math.radians(rng.uniform(0.6, 1.2) * fan) * (1.15 - 0.75 * f) if k < n - 1 else math.radians(rng.uniform(-12, 12)); o = np.array([sg, 0, rng.uniform(-0.6, 0.6)])
        d = norm(t * math.cos(a) + norm(o) * math.sin(a)); L = size * (0.22 - 0.16 * f) * rng.uniform(0.5, 1.1)
        if k < n - 1 and L > 0.05:
            q = shoot(p, d, L, rng, bend=0.3, n=5); tubes.append((q, stem * 0.5)); p = q[-1]; d = norm(q[-1] - q[-2])
        tw, bx = twigs[rng.integers(len(twigs))]; M = basis(d, norm(np.array([0, 0, 1.0]) + rng.normal(size=3) * tilt)); sc = twig_scale * rng.uniform(0.82, 1.12)
        V, T, A = tw.arrays(); A = A.copy(); A[:, A_RND] = (A[:, A_RND] + rng.random()) % 1.0; A[:, A_RGB] *= rng.uniform(0.88, 1.12)
        S.add(((V - (bx, 0, 0)) * sc) @ M.T + p, T, A)
    for P, r in tubes:
        V, T, st = tube(P, np.linspace(r, r * 0.4, len(P)), 6); S.add(V, T, attrs(len(V), col * 0.9, 0.85, 0, st[:, 0], st[:, 1], STEM, rng.random()))
    return S


CYP = dict(dark=lin(50, 64, 40), light=lin(78, 92, 54), tip=lin(98, 112, 60), dead=lin(112, 82, 54), under=lin(70, 82, 52), stem=lin(100, 78, 58))


def cyp_twig(seed, h=0.30, lite=False, width=0.44, pal=CYP):
    """Monterey cypress: scale-leaf cords 2 to 4 mm thick, branching three times into a dense upswept plume."""
    rng = np.random.default_rng(seed); S = Soup(); cords = []; k = 1.45 if lite else 1.0
    main = shoot((0, 0, 0), (rng.uniform(-0.1, 0.1), 1, 0.03), h * 0.84, rng, bend=0.25, wob=0.10, n=12); cords.append((main, 0.0022, 0, 0.35))

    def side(P, f, ang, L, n, sg, flat):
        x = min(f, 0.995) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); t = norm(P[i + 1] - P[i]); o = norm(np.array([sg * abs(t[1]) + 0.2 * sg, -t[0] * sg, rng.uniform(-1, 1) * flat])); o = norm(o - t * (o @ t))
        return shoot(p, t * math.cos(ang) + o * math.sin(ang), L, rng, bend=0.55, wob=0.10, n=n)
    sg = 1
    for f in np.arange(0.05, 0.99, 0.044 if not lite else 0.055):
        for rep in range(2 if not lite else 1):
            sg = -sg; L = h * width * (1.05 - 0.78 * f) * rng.uniform(0.6, 1.15); a1 = side(main, f + rng.uniform(-0.01, 0.01), math.radians(rng.uniform(32, 60)), L, 7, sg, 1.1); cords.append((a1, 0.0017, 1, rng.random())); s2 = 1
            for g in np.arange(0.14, 0.97, 0.0095 / max(L, 0.02) * (1.6 if lite else 1.15)):
                s2 = -s2; L2 = max(L * 0.42 * (1.05 - 0.65 * g) * rng.uniform(0.55, 1.2), 0.009); a2 = side(a1, g, math.radians(rng.uniform(30, 58)), L2, 4, s2, 0.9); cords.append((a2, 0.00135, 2, rng.random()))
                if L2 > 0.020 and not lite:
                    for q in np.arange(0.25, 0.9, 0.0085 / L2):
                        cords.append((side(a2, q, math.radians(rng.uniform(30, 55)), rng.uniform(0.007, 0.014), 3, rng.choice([-1, 1]), 0.9), 0.00115, 3, rng.random()))
    for P, r, lv, u in cords:
        V, T, st = tube(P, np.linspace(r, r * 0.66, len(P)) * k * (1 if lv < 2 or not lite else 1.15), 4 if not lite else 3); dead = rng.random() < 0.02 and lv > 1
        t = np.clip(0.15 + 0.55 * u + 0.45 * st[:, :1] * (lv > 0), 0, 1); c = lerp(pal["dark"], pal["light"], t); c = lerp(c, pal["tip"], 0.75 * smoothstep(0.55, 1.0, st[:, :1]) * (lv >= 2) * (u > 0.35)); c = lerp(c, pal["dead"], 0.9 if dead else 0.0)
        if lv == 0:
            c = lerp(pal["stem"], c, smoothstep(0.25, 0.7, st[:, :1]))
        S.add(V, T, attrs(len(V), c * rng.uniform(0.86, 1.14), 0.62, 0.10 if dead else 0.16 + 0.14 * u, st[:, 0], st[:, 1], CORD, u))
    return S


def bough(seed, twigs, size, n, twig_scale, stem, half=0.47, gap=0.16, col=None, tilt=0.42, depth=0.12, lift=0.45, lean=0.5):
    """A flat bough whose twigs are spread evenly over a ragged fan, so that it reads as many small leaves and not as a few lobes."""
    rng = np.random.default_rng(seed); S = Soup(); col = OAK["stem"] if col is None else col
    main = shoot((0, 0, 0), (rng.uniform(-0.14, 0.14), 1, 0), size * 0.66, rng, bend=0.25, wob=0.16, n=13); tubes = [(main, stem)]
    ph = rng.uniform(0, TAU, 3); pts = []

    def inside(x, y):
        f = np.clip(y, 0, 1); w = half * np.sin(math.pi * (0.10 + 0.86 * f ** 0.8)) ** 0.55; a = np.arctan2(x, y - 0.3); w = w * (1 + 0.16 * np.sin(3 * a + ph[0]) + 0.12 * np.sin(5 * a + ph[1])); return abs(x) < w
    for k in range(n):                                  # best of many candidates: far from the others
        C = [q for q in np.c_[rng.uniform(-0.5, 0.5, 60), rng.uniform(0.12, 0.93, 60)] if inside(*q)]
        pts.append(max(C, key=lambda q: min([math.hypot(q[0] - r[0], q[1] - r[1]) for r in pts] + [9]) * rng.uniform(0.75, 1.0)) if pts else np.array([main[-1][0] / size, 0.80]))
    for k, (x, y) in enumerate(sorted(pts, key=lambda q: q[1])):
        c = np.array([x * size, y * size, rng.uniform(-depth, depth) * size]); tw, bx = twigs[rng.integers(len(twigs))]; sc = twig_scale * rng.uniform(0.80, 1.18); L = 0.30 * sc
        dx = abs(c[0] - np.interp(c[1], main[:, 1], main[:, 0])); h = np.clip(c[1] - dx * rng.uniform(0.55, 1.0) - 0.4 * L, 0.03 * size, main[-1, 1]); i = int(np.argmin(np.abs(main[:, 1] - h))); p = main[i]
        d = norm(norm(c - p) * (1, 1, 0.5) + np.array([0, lift, 0]) + rng.normal(size=3) * 0.16); b = c - d * L * lean; q = b - p; dist = np.linalg.norm(q)
        if q[1] < 0.02 * size or dist < 0.04 * size:
            b = p + d * 0.01 * size
        else:
            m = p + q * 0.5 + np.array([np.sign(q[0]) * 0.10 * dist, -0.07 * dist, 0]) + rng.normal(size=3) * 0.03 * dist; tubes.append((catmull(np.array([p, m, b]), dist / 5), stem * 0.45))
        M = basis(d, norm(np.array([0, 0, 1.0]) + rng.normal(size=3) * tilt)); V, T, A = tw.arrays(); A = A.copy(); A[:, A_RND] = (A[:, A_RND] + rng.random()) % 1.0; A[:, A_RGB] *= rng.uniform(0.84, 1.16)
        S.add(((V - (bx, 0, 0)) * sc) @ M.T + b, T, A)
    for P, r in tubes:
        V, T, st = tube(P, np.linspace(r, r * 0.4, len(P)), 6); S.add(V, T, attrs(len(V), col * 0.9, 0.85, 0, st[:, 0], st[:, 1], STEM, rng.random()))
    return S


# ------------------------------------------------------------------------------------------------ baking
def shade_leaf(s, t, back, rnd, rgb, under, veins=8.0, slant=1.5):
    """Midrib, side veins and thin margin. Returns colour and a height (metres) for the relief."""
    at = np.abs(t)
    mid = np.exp(-(at / 0.065) ** 2) * smoothstep(1.02, 0.8, s)
    ph = s * veins - at * slant + rnd * 3.0
    v = smoothstep(0.80, 1.0, np.abs((ph % 1.0) - 0.5) * 2) * (1 - np.exp(-(at / 0.1) ** 2)) * smoothstep(1.0, 0.8, at)
    c = np.where(back[:, None], lerp(under, rgb, 0.3), rgb)
    c = c * (1 + 0.45 * mid[:, None] + 0.13 * v[:, None])
    c = c * (1 - 0.10 * smoothstep(0.25, 0.0, at) * (1 - mid))[:, None] + np.array([0.05, 0.04, 0.0]) * (0.35 * smoothstep(0.86, 1.0, at))[:, None]
    return c, (0.0005 * mid + 0.00022 * v) * np.where(back, 1.4, -1.0)


def bake_cell(S, w, h, pxw, pxh, under=None, ss=4, y0=0.0, ao_strength=0.85, ao_dirs=64, seed=1, thin_pow=0.55, x0=None, soft=0.0, nblur=0.0):
    """Orthographic bake of a Soup into one atlas cell covering x in -w/2..w/2, y in y0..y0+h."""
    under = OAK["under"] if under is None else under
    V, T, A = S.arrays(); W, H = pxw * ss, pxh * ss
    x0 = -w / 2 if x0 is None else x0
    tid, b1, b2, zb, cnt = raster_ortho(V.astype(np.float32), T, W, H, x0, y0 + h, W / w, H / h)
    N = vertex_normals(V, T).astype(np.float32)
    m = tid >= 0; f = T[tid[m]]; u, v = b1[m][:, None], b2[m][:, None]
    att = A[f[:, 0]] * (1 - u - v) + A[f[:, 1]] * u + A[f[:, 2]] * v
    n = norm(N[f[:, 0]] * (1 - u - v) + N[f[:, 1]] * u + N[f[:, 2]] * v)
    back = n[:, 2] < 0; n = np.where(back[:, None], -n, n)
    kind = np.rint(A[f[:, 0], A_KIND]).astype(int); rgb = att[:, A_RGB].astype(float)
    hgt = np.zeros(len(rgb)); rough = att[:, A_ROUGH].copy(); trans = att[:, A_TRANS].copy()
    lf = kind == LEAF
    if lf.any():
        c, hh = shade_leaf(att[lf, A_S], att[lf, A_T], back[lf], att[lf, A_RND], rgb[lf], under)
        rgb[lf] = c; hgt[lf] = hh
        rough[lf] = np.where(back[lf], 0.72, rough[lf])
    fr = kind == FRUIT
    # surface mottling
    nz = noise2((H, W), 26 * ss, seed, 4); fine = noise2((H, W), 5 * ss, seed + 5, 2)
    rgb *= (1 + 0.11 * nz[m] + 0.07 * fine[m])[:, None]
    rough = np.clip(rough + 0.07 * nz[m], 0.25, 0.95)
    # relief of veins and bark flecks -> normals, only inside one part
    Hm = np.zeros((H, W), np.float32); idm = np.full((H, W), -1.0, np.float32)
    Hm[m] = hgt + np.where(kind == STEM, 0.0002 * fine[m], 0); idm[m] = A[f[:, 0], A_RND]
    gx = (np.roll(Hm, -1, 1) - np.roll(Hm, 1, 1)) * (np.roll(idm, -1, 1) == np.roll(idm, 1, 1)) * W / (2 * w)
    gy = (np.roll(Hm, 1, 0) - np.roll(Hm, -1, 0)) * (np.roll(idm, -1, 0) == np.roll(idm, 1, 0)) * H / (2 * h)
    n = norm(n - np.stack([np.clip(gx[m], -0.6, 0.6), np.clip(gy[m], -0.6, 0.6), 0 * gx[m]], 1))
    n[:, 2] = np.maximum(n[:, 2], 0.12); n = norm(n)
    # light has to cross every leaf in the stack
    trans = trans * np.power(np.maximum(cnt[m], 1).astype(float), -1.0 / max(thin_pow, 1e-3) * 0.5)

    def down(x, wt=None):
        full = np.zeros((H, W) + x.shape[1:], np.float32); full[m] = x
        d = full.reshape(pxh, ss, pxw, ss, *x.shape[1:]).mean((1, 3))
        return d
    cov = m.reshape(pxh, ss, pxw, ss).mean((1, 3)); q = np.maximum(cov, 1e-6)
    rgb_, n_, r_, tr_ = down(rgb) / q[..., None], down(n), down(rough) / q, down(trans) / q
    if nblur:                                           # cords are only a few texels wide: calm their normals so that they survive the mips and the compression
        from scipy.ndimage import gaussian_filter
        n_ = np.stack([gaussian_filter(n_[..., k], nblur) for k in range(3)], -1)
    if soft:
        n_ = n_ + np.array([0, 0, soft]) * cov[..., None]
    # occlusion at output resolution
    zc = np.where(m, zb, -1e9).reshape(pxh, ss, pxw, ss).max((1, 3)); pm = cov > 0.02
    yy, xx = np.nonzero(pm)
    P = np.stack([x0 + (xx + 0.5) / pxw * w, y0 + h - (yy + 0.5) / pxh * h, zc[pm]], 1).astype(np.float32)
    Np = norm(n_[pm] + (0, 0, 0.4)).astype(np.float32)
    c = (V.max(0) + V.min(0)) / 2; rad = float(np.linalg.norm(V.max(0) - V.min(0)) / 2) * 1.02
    dirs = sphere_dirs(ao_dirs * 2); dirs = dirs[dirs[:, 2] > -0.15].astype(np.float32)
    ao = np.ones((pxh, pxw)); ao[pm] = ambient(V.astype(np.float32), T, P, Np, dirs, 384, 0.004, c.astype(np.float32), rad)
    from scipy.ndimage import gaussian_filter
    wts = gaussian_filter(pm.astype(float), 0.8); ao = gaussian_filter(np.where(pm, ao, 0), 0.8) / np.maximum(wts, 1e-6)
    ao = 1 - ao_strength * (1 - ao)
    return dict(rgb=enc(rgb_), a=cov, n=norm(n_ + (0, 0, 1e-6)), ao=np.where(pm, ao, 1), rough=np.where(pm, r_, 0.6), trans=np.where(pm, tr_, 0))


def fit(S, w, h, margin=0.006):
    """Scale a twig uniformly to fill its cell and centre it. Returns (scale, x of the stem base in the cell)."""
    V = np.concatenate(S.v); lo, hi = V[:, 0].min(), V[:, 0].max()
    k = min((w - 2 * margin) / (hi - lo), (h - margin) / max(V[:, 1].max(), 1e-6)); c = (lo + hi) / 2 * k
    for a in S.v:
        a *= k; a[:, 0] -= c
    return k, -c


def sheet(cells, path, cols=4, bg=(120, 140, 165)):
    """Contact sheet: base over a sky tone, normal, translucency and occlusion."""
    H, W = cells[0]["a"].shape; rows = math.ceil(len(cells) / cols)
    out = np.zeros((rows * H * 2, cols * W * 2 // 2 * 2, 3)); out[:] = np.array(bg) / 255
    big = Image.new("RGB", (cols * W, rows * H * 2), bg)
    for i, c in enumerate(cells):
        x, y = (i % cols) * W, (i // cols) * H * 2
        a = (c["a"] > 0.5)[..., None]
        im = c["rgb"] * c["ao"][..., None] ** 0.8 * a + np.array(bg) / 255 * (1 - a)
        big.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)), (x, y))
        nm = np.concatenate([(c["n"] * 0.5 + 0.5)[:, :W // 2], np.stack([c["ao"], c["rough"], c["trans"]], -1)[:, W // 2:]], 1) * a
        big.paste(Image.fromarray((np.clip(nm, 0, 1) * 255).astype(np.uint8)), (x, y + H))
    big.save(path); return path


TONES = ((1.00, 1.00, 1.00), (0.84, 0.90, 0.92), (1.04, 1.08, 0.92), (1.10, 1.12, 0.86), (0.90, 0.95, 0.92), (0.98, 1.03, 0.90), (0.80, 0.86, 0.92), (1.08, 1.10, 0.86))


def tone(c, k):
    c["rgb"] = enc(lin(*(np.array([255, 255, 255]))) * 0 + np.where(c["rgb"] <= 0.04045, c["rgb"] / 12.92, ((c["rgb"] + 0.055) / 1.055) ** 2.4) * np.array(k)); return c


def oak_cells():
    """8 small boughs (0.62 m, 13 to 23 of the modelled twigs, leaves 3 to 5 cm) and 4 large ones (1.25 m) for the lower LODs."""
    tw, out = [], []
    for q in OAK_TWIGS:
        S = oak_twig(**q); k, bx = fit(S, 0.34, 0.34); tw.append((S, bx))
    for i, (n, sd, sc) in enumerate(((21, 51, 0.60), (20, 52, 0.62), (19, 53, 0.64), (13, 54, 0.64), (23, 55, 0.58), (20, 56, 0.62), (18, 57, 0.66), (13, 58, 0.60))):
        S = bough(sd, tw, 0.62, n, sc, 0.0050); k, bx = fit(S, 0.62, 0.62, 0.008); c = tone(bake_cell(S, 0.62, 0.62, 512, 512, seed=sd), TONES[i]); c.update(size=0.62 / k, bx=bx / 0.62 + 0.5); out.append(c)
    for i, (n, sd) in enumerate(((46, 31), (44, 32), (48, 33), (38, 34))):
        S = bough(sd, tw, 1.25, n, 0.84, 0.0095); k, bx = fit(S, 1.25, 1.25, 0.02); c = bake_cell(S, 1.25, 1.25, 512, 512, seed=sd, ss=3, ao_strength=0.95); c.update(size=1.25 / k, bx=bx / 1.25 + 0.5); out.append(c)
    print("sizes", [round(float(c["size"]), 2) for c in out]); return out, tw


def cypress_cells():
    """8 plumes (0.62 m) and 4 pads (1.25 m) of cypress."""
    fine = [cyp_twig(200 + i, h=0.30 + 0.02 * (i % 3), width=0.40 + 0.05 * (i % 4)) for i in range(6)]; lite = [cyp_twig(230 + i, h=0.31, lite=True, width=0.40 + 0.04 * (i % 4)) for i in range(5)]; out = []; tw = []
    for g in (fine, lite):
        r = []
        for S in g:
            k, bx = fit(S, 0.34, 0.34); r.append((S, bx))
        tw.append(r)
    kw = dict(col=CYP["stem"], lift=1.15, tilt=0.55, depth=0.16)
    for i, (n, sd, sc) in enumerate(((15, 71, 0.80), (14, 72, 0.84), (13, 73, 0.88), (10, 74, 0.84), (16, 75, 0.78), (14, 76, 0.84), (12, 77, 0.90), (9, 78, 0.86))):
        S = bough(sd, tw[0], 0.62, n, sc, 0.0046, **kw); k, bx = fit(S, 0.62, 0.62, 0.008); c = tone(bake_cell(S, 0.62, 0.62, 512, 512, under=CYP["under"], seed=sd, ao_dirs=32, soft=0.7, nblur=1.2), TONES[i]); c.update(size=0.62 / k, bx=bx / 0.62 + 0.5); out.append(c)
    for i, (n, sd) in enumerate(((40, 81), (38, 82), (42, 83), (34, 84))):
        S = bough(sd, tw[1], 1.25, n, 1.05, 0.0095, **kw); k, bx = fit(S, 1.25, 1.25, 0.02); c = bake_cell(S, 1.25, 1.25, 512, 512, under=CYP["under"], seed=sd, ss=4, ao_strength=0.95, ao_dirs=32, soft=0.9, nblur=1.2); c.update(size=1.25 / k, bx=bx / 1.25 + 0.5); out.append(c)
    print("sizes", [round(float(c["size"]), 2) for c in out]); return out, tw


def save_cells(path, cells):
    d = {}
    for i, c in enumerate(cells):
        for k in ("rgb", "a", "n", "ao", "rough", "trans"):
            d[f"{k}_{i}"] = np.asarray(c[k], np.float32)
        d[f"meta_{i}"] = np.array([c["size"], c["bx"]])
    np.savez(path, n=len(cells), **d)


def load_cells(path):
    z = np.load(path); return [dict(**{k: z[f"{k}_{i}"] for k in ("rgb", "a", "n", "ao", "rough", "trans")}, size=float(z[f"meta_{i}"][0]), bx=float(z[f"meta_{i}"][1])) for i in range(int(z["n"]))]


if __name__ == "__main__":
    W = os.environ["DK_WORK"]; t0 = time.time()
    for what in sys.argv[1:] or ["oak"]:
        cells, tw = globals()[what + "_cells"](); save_cells(f"{W}/cells_{what}.npz", cells)
        print(what, "cover", [round(float((c["a"] > 0.5).mean()), 2) for c in cells], "%.1fs" % (time.time() - t0)); print(sheet(cells, f"{W}/tw_{what}.png"))
