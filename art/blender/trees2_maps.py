"""Maps for trees2.glb: twigs of Monterey pine, eucalyptus and fan palm modelled leaf by leaf and baked to atlas cells, and one bark map for all three.

    python art/blender/trees2_maps.py pine | euca | palm     -> $DK_WORK/cells2_<kind>.npz and a contact sheet tw2_<kind>.png
    python art/blender/trees2_maps.py bark                   -> $DK_WORK/bark2_{b.webp,n.jpg,o.jpg} (2048 x 1024) and a preview bark2.png

Cells are 512 px.  pine: 4 boughs + 1 large bough, euca: 4 hanging sprays + 1 large one, palm: green fan (with its stalk below the hub) and two dead
folded leaves side by side.  The bark map holds five strips side by side that each tile on their own (STRIPS).
"""
from trees_lib import *
from trees_twigs import lin, enc, shoot, bake_cell, fit, sheet, save_cells, tone, basis, blade
from PIL import Image

PINE = dict(dark=lin(42, 58, 38), light=lin(70, 88, 52), tip=lin(108, 118, 66), dead=lin(136, 98, 60), stem=lin(96, 76, 58))
EUCA = dict(dark=lin(74, 90, 70), light=lin(112, 126, 96), young=lin(136, 146, 100), red=lin(142, 104, 70), dead=lin(150, 118, 78), under=lin(120, 132, 108), stem=lin(146, 112, 82))
PALM = dict(dark=lin(62, 82, 42), light=lin(104, 122, 62), tip=lin(160, 146, 86), stalk=lin(126, 128, 66), thorn=lin(116, 74, 42), dead=lin(166, 134, 92), dead2=lin(112, 90, 66), grey=lin(146, 132, 112))


# ------------------------------------------------------------------------------------------------ pine
def needles(S, P, rng, n, L, w, a0=0.0, age=0.5, dead=0.0):
    """Bundles of three long needles around a shoot, spread wide behind and closing to a brush at the tip."""
    t = np.vstack([np.diff(P, axis=0), P[-1:] - P[-2:-1]]); t = norm(t)
    for k in range(n):
        f = a0 + (1 - a0) * ((k + rng.random()) / n) ** 0.8; x = min(f, 0.999) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); d = t[i]
        u = perp(d); v = np.cross(d, u); ph = rng.uniform(0, TAU); o = u * math.cos(ph) + v * math.sin(ph); tip = smoothstep(0.80, 1.0, f); br = rng.random() < dead
        for j in range(3):
            a = math.radians(lerp(rng.uniform(34, 66), rng.uniform(4, 40), tip)); dd = norm(d * math.cos(a) + norm(o + rng.normal(size=3) * 0.28) * math.sin(a)); l = L * rng.uniform(0.72, 1.08) * (1 - 0.15 * tip)
            sag = np.array([0, 0.10, -0.10]) * l * rng.uniform(0.2, 1.2); C = np.array([p, p + dd * l * 0.4 + sag * 0.25, p + dd * l * 0.75 + sag * 0.6, p + dd * l + sag]); V, T, st = tube(C, np.array([1, 1, 0.85, 0.35]) * w, 3)
            q = np.clip(0.10 + 0.55 * age * rng.uniform(0.6, 1.4) + 0.30 * st[:, :1], 0, 1); c = lerp(PINE["dark"], PINE["light"], q); c = lerp(c, PINE["tip"], 0.55 * smoothstep(0.55, 1, st[:, :1]) * age)
            if br:
                c = lerp(c, PINE["dead"], 0.85)
            S.add(V, T, attrs(len(V), c * rng.uniform(0.82, 1.18), 0.50, 0.10 if br else 0.62 + 0.30 * age, st[:, 0], st[:, 1], CORD, rng.random()))


def pine_bough(seed, size, tufts, L, w, stem, per=52, half=0.60, brown=0.03):
    """Upswept shoots that each end in a dense brush of needles; bare wood shows between them."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.1, 0.1), 1, 0.03), size * 0.74, rng, bend=0.2, wob=0.14, n=12); runs = [(main, stem, 1.0)]; sg = rng.choice([-1, 1]); cand = [main]
    for k in range(tufts - 1):
        P = cand[0] if k < tufts * 0.62 or len(cand) < 2 else cand[rng.integers(1, len(cand))]; f = rng.uniform(0.15, 0.6) if P is not main else 0.16 + 0.76 * (k + rng.uniform(-0.25, 0.25)) / max(tufts * 0.62, 1); x = np.clip(f, 0.08, 0.94) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); t = norm(P[i + 1] - P[i]); sg = -sg
        a = math.radians(rng.uniform(42, 74)); o = norm(np.array([t[1] * sg, -t[0] * sg, rng.uniform(-0.8, 0.8)])); l = size * half * (1.0 - 0.62 * f) * rng.uniform(0.65, 1.1) * (1 if P is main else 0.6); q = shoot(p, t * math.cos(a) + o * math.sin(a), l, rng, bend=0.55, wob=0.10, n=8); runs.append((q, stem * 0.6, l)); cand.append(q)
    for P, r, l in runs:
        V, T, st = tube(P, np.linspace(r, r * 0.5, len(P)), 5); S.add(V, T, attrs(len(V), PINE["stem"] * rng.uniform(0.8, 1.15), 0.85, 0, st[:, 0], st[:, 1], STEM, rng.random())); ln = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); a0 = max(0.0, 1 - 1.55 * L / ln)
        needles(S, P, rng, int(per * rng.uniform(0.85, 1.15)), L, w, a0, rng.uniform(0.15, 1.0), brown)
        if a0 > 0.25 and rng.random() < 0.6:            # last year's needles, thinner
            needles(S, P[:max(int(len(P) * (a0 + 0.12)), 3)], rng, int(per * 0.35), L * 0.85, w, 0.35, 0.05, brown * 4)
    return S


def pine_cells():
    out = []
    for i, (n, sd) in enumerate(((13, 301), (15, 302), (12, 303), (16, 304))):
        S = pine_bough(sd, 0.62, n, 0.105, 0.00185, 0.0055, per=20); k, bx = fit(S, 0.62, 0.62, 0.008); c = tone(bake_cell(S, 0.62, 0.62, 512, 512, under=PINE["light"], seed=sd, ao_dirs=32, soft=0.7, nblur=1.0), ((1, 1, 1), (0.88, 0.93, 0.94), (1.06, 1.08, 0.94), (0.95, 0.98, 0.92))[i]); c.update(size=0.62 / k, bx=bx / 0.62 + 0.5); out.append(c)
    S = pine_bough(311, 1.25, 38, 0.140, 0.0032, 0.011, per=19); k, bx = fit(S, 1.25, 1.25, 0.02); c = bake_cell(S, 1.25, 1.25, 512, 512, under=PINE["light"], seed=7, ss=3, ao_strength=0.95, ao_dirs=32, soft=0.9, nblur=1.2); c.update(size=1.25 / k, bx=bx / 1.25 + 0.5); out.append(c); return out


# ------------------------------------------------------------------------------------------------ eucalyptus
def sickle(S, p, d, n, L, W, rng, age):
    """Long hanging sickle leaf on a thin stalk."""
    c = lerp(EUCA["dark"], EUCA["light"], age) * rng.uniform(0.86, 1.14); tr = 0.50 + 0.25 * age; v = rng.random()
    if v < 0.05:
        c = EUCA["red"] * rng.uniform(0.85, 1.1); tr = 0.7
    elif v < 0.08:
        c = EUCA["dead"] * rng.uniform(0.8, 1.1); tr = 0.5
    elif age > 0.8:
        c = lerp(c, EUCA["young"], 0.7); tr = 0.85
    V, T, s, t = blade(L, W, rows=11, cup=rng.uniform(0.1, 0.4), arch=rng.uniform(0.0, 0.25), widest=rng.uniform(0.28, 0.38), blunt=0.80, curl=rng.uniform(-0.9, 0.9), rng=rng, groove=0.02); V[:, 0] += rng.choice([-1, 1]) * rng.uniform(0.05, 0.20) * L * (s - 0.1) ** 2
    M = basis(d, n); V = V @ M.T + p + M[:, 1] * L * 0.13; r = rng.random(); A = attrs(len(V), c, 0.40 + 0.1 * rng.random(), tr, s, t, LEAF, r); A[:, A_RGB] *= 0.93 + 0.14 * s[:, None]; S.add(V, T, A)
    V, T, st = tube(np.stack([p, p + M[:, 1] * L * 0.07 + M[:, 0] * 0.01 * L, p + M[:, 1] * L * 0.15]), L * 0.010, 4); S.add(V, T, attrs(len(V), EUCA["red"], 0.6, 0.2, st[:, 0], st[:, 1], STEM, r))


def euca_spray(seed, size, runs_n, leaves, leaf, ratio, stem, half=0.52):
    """Pendulous branchlets: everything trails along +y (the card hangs), leaves alternate and hang loose with gaps between."""
    rng = np.random.default_rng(seed); S = Soup(); main = shoot((0, 0, 0), (rng.uniform(-0.15, 0.15), 1, 0), size * 0.76, rng, bend=0.1, wob=0.13, n=12); runs = [(main, stem)]; sg = 1
    for k in range(runs_n):
        P = main if k < runs_n * 0.65 else runs[rng.integers(1, len(runs))][0]; f = 0.06 + 0.70 * (k + rng.uniform(-0.3, 0.3)) / max(runs_n * 0.65, 1) if P is main else rng.uniform(0.2, 0.6); x = np.clip(f, 0.03, 0.9) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); t = norm(P[i + 1] - P[i]); sg = -sg; a = math.radians(rng.uniform(42, 78))
        o = norm(np.array([t[1] * sg, -t[0] * sg, rng.uniform(-0.6, 0.6)])); l = size * half * 1.35 * (1 - 0.6 * f) * rng.uniform(0.7, 1.15) * (1 if P is main else 0.6); runs.append((shoot(p, t * math.cos(a) + o * math.sin(a), l, rng, bend=1.0, wob=0.10, n=8), stem * 0.55))
    ln = np.array([np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P, _ in runs])
    for (P, r), m in zip(runs, np.maximum(3, np.rint(ln / ln.sum() * leaves).astype(int))):
        V, T, st = tube(P, np.linspace(r, r * 0.35, len(P)), 5); S.add(V, T, attrs(len(V), EUCA["stem"] * rng.uniform(0.8, 1.1), 0.7, 0, st[:, 0], st[:, 1], STEM, rng.random())); s2 = rng.choice([-1, 1])
        for k in range(m):
            f = 0.12 + 0.88 * (k + 0.5) / m; x = min(f, 0.999) * (len(P) - 1); i = int(x); p = lerp(P[i], P[i + 1], x - i); t = norm(P[i + 1] - P[i]); s2 = -s2; a = rng.uniform(0.25, 0.85) * (1 - 0.6 * smoothstep(0.8, 1, f))
            d = norm(t * 0.55 + np.array([s2 * a, 0.55, rng.normal(0, 0.3)])); L = rng.uniform(*leaf) * (0.85 if f > 0.9 else 1); sickle(S, p, d, norm(np.array([rng.normal(0, 0.7), rng.normal(0, 0.2), 1.0])), L, L * rng.uniform(*ratio), rng, float(np.clip(rng.beta(1.8, 2.0) + 0.25 * smoothstep(0.75, 1, f), 0, 1)))
    return S


def euca_cells():
    out = []
    for i, (n, lv, sd) in enumerate(((9, 76, 401), (10, 84, 402), (8, 66, 403), (11, 88, 404))):
        S = euca_spray(sd, 0.62, n, lv, (0.115, 0.165), (0.17, 0.23), 0.0036); k, bx = fit(S, 0.62, 0.62, 0.008); c = tone(bake_cell(S, 0.62, 0.62, 512, 512, under=EUCA["under"], seed=sd, soft=0.2), ((1, 1, 1), (0.88, 0.95, 0.98), (1.08, 1.06, 0.92), (0.95, 1.0, 0.94))[i]); c.update(size=0.62 / k, bx=bx / 0.62 + 0.5); out.append(c)
    S = euca_spray(411, 1.25, 20, 230, (0.155, 0.215), (0.20, 0.26), 0.0075); k, bx = fit(S, 1.25, 1.25, 0.02); c = bake_cell(S, 1.25, 1.25, 512, 512, under=EUCA["under"], seed=9, ss=3, ao_strength=0.95, soft=0.3); c.update(size=1.25 / k, bx=bx / 1.25 + 0.5); out.append(c); return out


# ------------------------------------------------------------------------------------------------ fan palm
HUB = 0.33                                               # height of the hub in the fan cell (cell = 1 x 1), the stalk is drawn below it, 0.036 wide
FAN = math.radians(128)


def fan_radius(th):
    """Outline of the green fan (cell units) by angle from its middle rib."""
    return 0.655 - 0.17 * smoothstep(0.5, 1.7, np.abs(th)) - 0.10 * smoothstep(1.7, 2.3, np.abs(th))


def palm_fan(rng, n=34):
    S = Soup()
    for k in range(n):
        th = lerp(-FAN, FAN, (k + 0.5) / n) + rng.normal(0, 0.010); R = float(fan_radius(th)) * rng.uniform(0.93, 1.0); d = np.array([math.sin(th), math.cos(th)]); e = np.array([d[1], -d[0]]); dth = 2 * FAN / n; split = rng.uniform(0.50, 0.62); r = np.linspace(0.02, 1, 26) * R; age = rng.random(); hang = rng.normal(0, 0.05)
        for sd, sh in ((-1, 0.0), (1, 1.0)):            # every segment is a folded V: one half faces the light
            hw = r * math.tan(dth / 2) * 1.04; q = np.clip((r / R - split) / (1 - split), 0, 1); hw = np.where(r / R > split, split * R * math.tan(dth / 2) * 1.04 * (1 - q) ** 0.75, hw) + 0.0009; mid = np.stack([d[0] * r + e[0] * hang * q ** 2 * 0.25, HUB + d[1] * r + e[1] * hang * q ** 2 * 0.25 - 0.05 * q ** 2 * abs(math.sin(th))], 1); z = 0.010 * np.sin(math.pi * np.minimum(r / R / split, 1) * 0.5)
            a = np.c_[mid, 0.012 + z]; b = np.c_[mid + e * (sd * hw)[:, None], 0.012 - 0.45 * hw]; V = np.stack([a, b], 1).reshape(-1, 3); i = np.arange(len(r) - 1)[:, None] * 2; T = np.concatenate([i + [0, 1, 3], i + [0, 3, 2]]); s = np.repeat(r / R, 2)
            c = lerp(PALM["dark"], PALM["light"], np.clip(0.2 + 0.4 * age + 0.35 * s, 0, 1)[:, None]); c = lerp(c, PALM["tip"], (0.75 * smoothstep(0.80, 1.0, s) + 0.10 * (1 - smoothstep(0, 0.2, s)))[:, None]) * rng.uniform(0.93, 1.07) * (1.10 - 0.18 * sh); c = c * (1 + 0.35 * (np.arange(len(V)) % 2 == 0))[:, None]
            S.add(V, T, attrs(len(V), c, 0.42, 0.62 - 0.2 * smoothstep(0.85, 1, s), s, 0.5, CORD, rng.random()))
        if rng.random() < 0.7:                          # loose threads at the splits
            p = np.array([d[0] * split * R, HUB + d[1] * split * R]) + e * split * R * math.tan(dth / 2); C = np.array([[*p, 0.01], [*(p + d * 0.05 + e * rng.normal(0, 0.01)), 0.02], [*(p + d * 0.10 + e * rng.normal(0, 0.03) + (0, -0.02)), 0.02]]); V, T, st = tube(C, 0.0011, 3); S.add(V, T, attrs(len(V), PALM["tip"], 0.7, 0.3, 0, 0, STEM, rng.random()))
    y = np.linspace(-0.01, HUB + 0.05, 14); w = 0.018 * np.interp(y, [0, HUB, HUB + 0.05], [1, 0.95, 0.2]); X = np.array([-1.0, -0.8, 0, 0.8, 1.0]); V = np.stack([X[None] * w[:, None], np.repeat(y[:, None], 5, 1), 0.03 - 0.010 * np.abs(X)[None] ** 2 + 0 * y[:, None]], -1).reshape(-1, 3); i = (np.arange(13)[:, None] * 5 + np.arange(4)[None]).reshape(-1, 1)
    T = np.concatenate([i + [0, 1, 6], i + [0, 6, 5]]); edge = np.tile(np.abs(X), 14); c = lerp(PALM["stalk"], PALM["thorn"], (0.9 * smoothstep(0.75, 0.95, edge))[:, None]); S.add(V, T, attrs(len(V), c, 0.5, 0.05, 0, 0, STEM, 0.3)); return S


def palm_dead(rng, x0, w, n=44):
    """A dry leaf that folded shut and hangs: base at y = 0, tips at y = 1, segments crowded, bent and torn."""
    S = Soup()
    for k in range(n):
        u = (k + 0.5) / n * 2 - 1; L = rng.uniform(0.70, 0.98) * (1 - 0.18 * u * u); y = np.linspace(0, 1, 18); xs = x0 + w * (u * 0.42 * smoothstep(-0.12, 0.42, y) + rng.normal(0, 0.05) * y ** 1.5 + 0.03 * np.sin(y * 7 + rng.uniform(0, 6))); hw = w * 0.040 * np.where(y < 0.55, 0.45 + 0.55 * smoothstep(0, 0.35, y), np.maximum(1 - (y - 0.55) / 0.45, 0) ** 0.7) + 0.0010
        zc = 0.06 * (1 - u * u) * np.sin(y * 2.6) + rng.uniform(-0.03, 0.03) * y; ph = rng.uniform(-0.7, 0.7) + 0.6 * y * rng.normal(); tone_ = rng.random(); old = rng.random()
        for sd in (-1, 1):
            a = np.stack([xs, y * L, zc + 0.35 * hw], 1); b = np.stack([xs + sd * hw * np.cos(ph), y * L, zc - 0.6 * hw + sd * hw * np.sin(ph)], 1); V = np.stack([a, b], 1).reshape(-1, 3); i = np.arange(17)[:, None] * 2; T = np.concatenate([i + [0, 1, 3], i + [0, 3, 2]]); s = np.repeat(y, 2)
            c = lerp(lerp(PALM["dead2"], PALM["dead"], tone_), PALM["grey"], 0.6 * (old > 0.55)); c = c * (0.62 + 0.42 * s)[:, None] * rng.uniform(0.85, 1.12); S.add(V, T, attrs(len(V), c, 0.78, 0.24, s, 0.5, CORD, rng.random()))
    V, T, st = tube(np.array([[x0, -0.01, 0.05], [x0, 0.12, 0.06], [x0, 0.22, 0.05]]), np.array([0.055, 0.045, 0.01]) * w, 6); S.add(V, T, attrs(len(V), PALM["dead2"], 0.8, 0, st[:, 0], st[:, 1], STEM, 0.5)); return S


def palm_cells():
    rng = np.random.default_rng(501); a = bake_cell(palm_fan(rng), 1.0, 1.0, 512, 512, under=PALM["light"], seed=5, soft=0.15, ao_strength=0.7); a.update(size=1.0, bx=0.5)
    S = Soup(); S.merge(palm_dead(rng, -0.25, 0.5)); S.merge(palm_dead(rng, 0.25, 0.46, 36)); b = bake_cell(S, 1.0, 1.0, 512, 512, under=PALM["dead"], seed=6, soft=0.15, ao_strength=0.8); b.update(size=1.0, bx=0.5); return [a, b]


# ------------------------------------------------------------------------------------------------ bark
BW, BH = 2048, 1024
STRIPS = dict(pine_old=(0, 512, 0.62), pine_young=(512, 160, 0.20), euca_old=(672, 640, 0.80), euca_young=(1312, 160, 0.20), palm=(1472, 576, 0.66))     # x, width in texels, width in metres


def strip_uv(name, pad=5):
    x, w, _ = STRIPS[name]; return ((x + pad) / BW, (x + w - pad) / BW)


def euca_bark(w, h, young=False):
    """Smooth pale skin where the bark has peeled, in layers of different age, with a few long brown strips that still hold on."""
    from trees_bark import wf
    k = 1 if not young else 0; W1 = wf(w, h, 5, 2, 0.35, 201); a = fbm(w, h, 4 if k else 2, 2, 5, 0.55, 203, W1); b = fbm(w, h, 6 if k else 3, 3, 5, 0.55, 207, W1); s = fbm(w, h, 9 if k else 3, 1, 5, 0.6, 211, wf(w, h, 9 if k else 3, 1, 0.22, 213)); st = fbm(w, h, 30 if k else 10, 3, 4, 0.6, 217); fine = fbm(w, h, 90 if k else 30, 60, 3, 0.6, 219); big = fbm(w, h, 2, 2, 3, 0.5, 223)
    cream, grey, tan, olive, strip = lin(184, 168, 140), lin(132, 128, 117), lin(158, 118, 88), lin(112, 111, 90), lin(94, 68, 50); L1 = smoothstep(0.00, 0.03, a + 0.03 * st); L2 = smoothstep(0.10, 0.13, b + 0.04 * st); L3 = smoothstep(0.24, 0.27, s + 0.05 * st) * (1 if k else 0.5)
    c = lerp(cream[None, None], tan[None, None], np.clip(0.30 + 0.9 * big, 0, 0.8)[..., None]); c = lerp(c, grey, 0.85 * L1[..., None]); c = lerp(c, olive, 0.6 * L2[..., None]); c = lerp(c, strip * np.exp(0.9 * st)[..., None], L3[..., None]); edge = np.exp(-((a + 0.03 * st - 0.0) / 0.018) ** 2) + np.exp(-((b + 0.04 * st - 0.10) / 0.018) ** 2) + 1.4 * np.exp(-((s + 0.05 * st - 0.235) / 0.02) ** 2)
    c = c * (1 - 0.30 * np.clip(edge, 0, 1.3))[..., None] * np.exp(0.28 * st + 0.22 * fine)[..., None]; dr = smoothstep(0.18, 0.45, fbm(w, h, 14 if k else 5, 2, 4, 0.6, 229)); c = c * (1 - 0.30 * dr)[..., None]
    H = 0.0016 * L1 + 0.0014 * L2 + 0.0045 * L3 * (1 + 0.5 * st) + 0.0010 * big + 0.0006 * st + 0.0003 * fine; return c, np.clip(0.62 + 0.18 * L3 + 0.10 * st + 0.1 * fine, 0.4, 0.95), H


def palm_bark(w, h):
    """Grey brown trunk: close rings of old leaf scars, split by short upright cracks."""
    from trees_bark import wf
    W1 = wf(w, h, 4, 30, 0.05, 231); x = fbm(w, h, 3, 10, 4, 0.5, 233); X, Y = np.meshgrid(np.arange(w) / w, np.arange(h) / h); n = 34; y = (Y * n + 0.55 * x + 0.25 * fbm(w, h, 12, 20, 3, 0.5, 235)) % 1.0; ring = smoothstep(0, 0.16, y) * smoothstep(1.0, 0.72, y); cr = np.abs(fbm(w, h, 22, 14, 4, 0.55, 237, wf(w, h, 22, 14, 0.25, 239))); crack = smoothstep(0.0, 0.07, cr)
    big = fbm(w, h, 3, 4, 4, 0.55, 241); fib = fbm(w, h, 70, 16, 4, 0.6, 243); H = 0.0065 * ring * (0.8 + 0.4 * x) * (0.35 + 0.65 * crack) + 0.0012 * fib; c = lerp(lin(66, 54, 44), lerp(lin(120, 106, 90), lin(150, 138, 120), np.clip(0.5 + big, 0, 1)[..., None]), (ring * (0.4 + 0.6 * crack))[..., None]) * np.exp(0.7 * fib)[..., None]
    return c, np.clip(0.86 + 0.08 * fib, 0.6, 0.97), H


def bark_maps(out):
    import dk
    import trees_bark as TB
    pal = dict(top=lin(132, 117, 104), mid=lin(96, 80, 68), deep=lin(38, 30, 26), inner=lin(112, 70, 48), lichen=lin(142, 140, 120), moss=lin(92, 90, 60), y_light=lin(128, 108, 88), y_dark=lin(84, 68, 55)); rows = []
    for nm, (x, w, m) in STRIPS.items():
        if nm == "pine_old":
            H, f = TB.oak_old(w, BH); c, r = TB.colour_old(f, w, BH, pal); H = H * 1.15
        elif nm == "pine_young":
            H, f = TB.oak_young(w, BH); c, r = TB.colour_young(f, w, BH, pal)
        else:
            c, r, H = euca_bark(w, BH, nm == "euca_young") if nm.startswith("euca") else palm_bark(w, BH)
        px = m / w; ao = np.clip((TB.horizon_ao(H.astype(np.float32), px) - 0.12) / 0.80, 0, 1); rows.append((c * (0.72 + 0.28 * ao[..., None]), dk.normal_from_height(H / px, 1.0), r, ao))
    C, N, R, A = [np.concatenate([q[k] for q in rows], 1) for k in range(4)]; dk.save_img(f"{out}/bark2_b.webp", enc(np.clip(C, 0.012, 0.86)), 78); dk.save_normal(f"{out}/bark2_n.jpg", N, 62); orm = np.stack([A, R, 0 * R], -1).reshape(BH // 2, 2, BW // 2, 2, 3).mean((1, 3)); dk.save_img(f"{out}/bark2_o.jpg", orm, 70)
    L = norm(np.array([-0.75, 0.25, 0.45])); d = np.clip((N * L).sum(-1), 0, 1)[..., None]; lit = enc(C * (0.35 * A[..., None] * np.array([0.7, 0.85, 1.2]) + 1.9 * d * np.array([1, .78, .5]))); Image.fromarray((np.clip(lit, 0, 1) * 255).astype(np.uint8)).resize((1000, 500), Image.LANCZOS).save(f"{out}/bark2.png")
    print("bark", [os.path.getsize(f"{out}/bark2_{k}") // 1024 for k in ("b.webp", "n.jpg", "o.jpg")], "KB")


if __name__ == "__main__":
    W = os.environ["DK_WORK"]; t0 = time.time()
    for what in sys.argv[1:]:
        if what == "bark":
            bark_maps(W)
        else:
            c = globals()[what + "_cells"](); save_cells(f"{W}/cells2_{what}.npz", c); sheet(c, f"{W}/tw2_{what}.png", cols=len(c)); print(what, "cover", [round(float((q["a"] > 0.5).mean()), 2) for q in c], [round(float(q["size"]), 2) for q in c])
        print("%.1fs" % (time.time() - t0), flush=True)
