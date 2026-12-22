"""Dry grass thatch, 3 m tile, 1024: tens of thousands of real flattened stems, blades, seed heads and scraps lying over each
other on soil, rendered straight down in Blender (colour as emission, normal, height).

    drygrass.py passes [scale]   build the geometry and render the passes (cached in DK_WORK)
    drygrass.py build            passes -> public/assets/tex/drygrass_{a.webp,n.jpg}
    drygrass.py lit              the geometry itself in golden-hour light, from low down
"""
from blendlib import *

T = 3.0
RES = 2048
CACHE = os.path.join(WORK, "drygrass_pass.npz")

STRAW = [  # share, sRGB, spread
    (0.22, (192, 162, 108), 0.10),     # gold
    (0.29, (172, 144, 98), 0.13),      # straw
    (0.17, (212, 193, 154), 0.08),     # bleached
    (0.20, (150, 135, 111), 0.14),     # weathered grey
    (0.12, (122, 98, 68), 0.15),       # last year's, brown
]


def flow_maps(seed=3):
    """Lie of the grass: swirls about a forearm long, plus a little order from the slope and the wind."""
    a = 1.9 * band(512, 2, 40, 1.8, seed)
    return np.dstack([np.cos(a), np.sin(a)])


def relief():
    """Hummocks and combed waves a hand to a forearm wide: the low sun reads these before it reads single stems."""
    a = band(512, 6.5, 40, 1.7, 31); b = band(512, 9, 30, 1.0, 37)
    return 0.0085 * a + 0.0045 * (np.abs(b) - 0.8)


def patches():
    """Paler and browner areas, a foot across."""
    return 0.45 * band(512, 6, 40, 1.4, 41)


def stem_paths(n, rng, flow, length, segs, z0, z1, spread=0.55, curl=1.6, kink=0.22, arch=0.010, pos=None, theta=None, follow=0.5):
    """Centre lines (n, segs+1, 3) that drift with the flow, sag, spring up a little and break."""
    p = segs + 1
    x = rng.uniform(0, T, n) if pos is None else pos[0].copy(); y = rng.uniform(0, T, n) if pos is None else pos[1].copy()
    f = sample_wrap(flow, x % T, y % T, T)
    th = np.arctan2(f[..., 1], f[..., 0]) + rng.normal(0, spread, n) + np.pi * rng.integers(0, 2, n) if theta is None else theta.copy()
    ds = length / segs
    kap = rng.normal(0, curl, n)
    P = np.zeros((n, p, 3), np.float32); P[:, 0, 0] = x; P[:, 0, 1] = y
    kk = np.where(rng.random(n) < kink, rng.integers(1, segs, n), -1); ka = rng.normal(0, 0.75, n)
    for i in range(1, p):
        f = sample_wrap(flow, x % T, y % T, T); fa = np.arctan2(f[..., 1], f[..., 0])
        d = np.arctan2(np.sin(fa - th), np.cos(fa - th)); d = np.where(np.abs(d) > np.pi / 2, d - np.sign(d) * np.pi, d)
        th = th + kap * ds + follow * d * ds * 4 + rng.normal(0, 0.05, n) + np.where(kk == i, ka, 0)
        x = x + np.cos(th) * ds; y = y + np.sin(th) * ds
        P[:, i, 0] = x; P[:, i, 1] = y
    t = np.linspace(0, 1, p)[None]
    tilt = rng.normal(0, 0.055, n)[:, None] * length[:, None] * (t - 0.5)
    a = (rng.random(n) ** 2 * arch)[:, None] * np.sin(np.pi * t) * (length / 0.25)[:, None]
    P[..., 2] = np.maximum(rng.uniform(0, 1, n)[:, None] * (z1 - z0) + z0 + tilt + a, 0.0015)
    return P


def paint(n, p, rng, z, zmax, bias, tipfade=0.12, dark=0.55, table=STRAW):
    """Linear colour per ring: kind of straw, paler towards the tip, joints, blotches; deeper means older and browner."""
    sh = np.array([k[0] for k in table]); k = rng.choice(len(table), n, p=sh / sh.sum())
    c = np.stack([rgb8(*q[1]) for q in table])[k] * np.exp(rng.normal(0, 1, n) * np.array([q[2] for q in table])[k])[:, None]
    c = c * np.exp((rng.normal(0, 0.03, n) - 0.02 * bias)[:, None] * np.array([1.0, 0.1, -1.2]) + 0.15 * bias[:, None])
    t = np.linspace(-1, 1, p)[None]
    m = np.exp(tipfade * t * rng.choice([-1, 1], n)[:, None] + rng.normal(0, 0.10, (n, p)))
    c = c[:, None, :] * m[..., None]
    old = rgb8(80, 66, 49)[None, None]
    d = dark * np.clip(1.12 - z / zmax, 0, 1) ** 0.9
    return c * (1 - d[..., None]) + old * d[..., None]


def ribbons(name, P, w, rng, mat, zmax, roll=0.5, ridge=0.42, taper=0.55, rough=(0.62, 0.86), **kw):
    n, p, _ = P.shape
    t = np.linspace(0, 1, p)[None]
    W = w[:, None] * (1 - taper * np.abs(2 * t - 1) ** 2.2) * np.exp(rng.normal(0, 0.10, (n, p)))
    r = rng.normal(0, roll, n)[:, None] + rng.normal(0, roll * 1.2, n)[:, None] * (t - 0.5)
    V = ribbon_verts(P, W, r, ridge)
    V[..., 2] += sample_wrap(RELIEF, V[..., 0] % T, V[..., 1] % T, T)
    bias = sample_wrap(PATCH, P[:, 0, 0] % T, P[:, 0, 1] % T, T)
    C = np.repeat(paint(n, p, rng, P[..., 2], zmax, bias, **kw), 3, axis=1)
    C = C * np.tile(np.array([0.95, 1.05, 0.95]), p)[None, :, None]          # the rib is polished, the edges fray
    R = np.repeat(rng.uniform(*rough, n)[:, None], p * 3, 1)
    o = scatter_mesh(name, V, ribbon_faces(p), T, C, R)
    dk.set_material(o, mat)
    return o


def scene(scale=1.0):
    global RELIEF, PATCH
    RELIEF = relief(); PATCH = patches()
    dk.reset(); mat = attr_material()
    rng = np.random.default_rng(5); flow = flow_maps(); K = lambda n: int(n * scale)
    Z = 0.040
    # soil and duff under everything
    g = 700
    u, v = grid(g); X, Y = u * T, v * T
    gh = 0.004 * fbm(g, 22, 4, 0.55, 4) + 0.0016 * noise(g, 230, 9) + sample_wrap(RELIEF, X, Y, T)
    soil = rgb8(100, 84, 65) * np.exp(0.18 * fbm(g, 60, 3, 0.6, 12) + 0.10 * noise(g, 300, 15))[..., None]
    idx = np.arange(g * g).reshape(g, g)
    pad = lambda a, s=0.0: a
    o = fast_mesh("soil", np.stack([X.ravel(), Y.ravel(), gh.ravel()], 1),
                  np.stack([idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel(), idx[:-1, :-1].ravel()], 1),
                  attrs={"col": soil.reshape(-1, 3), "rgh": np.full(g * g, 0.93)}, smooth=True)
    dk.set_material(o, mat)
    b = fast_mesh("bed", [(-1, -1, -0.06), (T + 1, -1, -0.06), (T + 1, T + 1, -0.06), (-1, T + 1, -0.06)], [(0, 1, 2, 3)],
                  attrs={"col": np.tile(rgb8(100, 80, 56), (4, 1)), "rgh": np.full(4, 0.93)})
    dk.set_material(b, mat)
    # chaff: short scraps trodden into the soil
    n = K(110000)
    P = stem_paths(n, rng, flow, rng.uniform(0.012, 0.060, n), 2, 0.002, 0.020, spread=1.1, arch=0.002)
    ribbons("chaff", P, rng.uniform(0.0014, 0.0042, n), rng, mat, Z, roll=0.6, taper=0.3, dark=0.95)
    # stems, bottom to top
    n = K(56000)
    L = np.clip(rng.lognormal(math.log(0.17), 0.42, n), 0.06, 0.46)
    P = stem_paths(n, rng, flow, L, 6, 0.003, 0.034, spread=0.62)
    ribbons("stems", P, np.clip(rng.lognormal(math.log(0.0021), 0.28, n), 0.0011, 0.0040), rng, mat, Z, roll=0.4, ridge=0.45, dark=0.80)
    # leaf blades: wider, limp, twisted
    n = K(30000)
    P = stem_paths(n, rng, flow, np.clip(rng.lognormal(math.log(0.12), 0.38, n), 0.04, 0.30), 6, 0.006, 0.036, spread=0.75, curl=5.0, kink=0.35)
    ribbons("blades", P, np.clip(rng.lognormal(math.log(0.0042), 0.25, n), 0.0025, 0.0075), rng, mat, Z, roll=0.9, ridge=0.16, taper=0.85, rough=(0.55, 0.8), dark=0.72)
    # small tufts whose stems splay from one root
    n = K(150); s = 26
    cx, cy = rng.uniform(0, T, n), rng.uniform(0, T, n)
    th = (rng.uniform(0, 2 * np.pi, n)[:, None] + rng.normal(0, 0.95, (n, s))).ravel()
    px = (cx[:, None] + rng.normal(0, 0.008, (n, s))).ravel(); py = (cy[:, None] + rng.normal(0, 0.008, (n, s))).ravel()
    L = np.clip(rng.lognormal(math.log(0.14), 0.35, n * s), 0.05, 0.32)
    P = stem_paths(n * s, rng, flow, L, 6, 0.012, 0.034, pos=(px, py), theta=th, curl=2.4, follow=0.15, arch=0.02)
    ribbons("tufts", P, np.clip(rng.lognormal(math.log(0.0026), 0.25, n * s), 0.0014, 0.0045), rng, mat, Z, taper=0.75, dark=0.35)
    # wild-oat husks and seed heads on top: two husks and an awn each
    n = K(5200)
    c = stem_paths(n, rng, flow, rng.uniform(0.016, 0.026, n), 4, 0.016, 0.040, spread=0.9, arch=0.002, kink=0)
    for q in (-1, 1):
        P = c.copy(); P[..., 0] += q * 0.0011 * np.linspace(0, 1, 5)[None]; P[..., 1] += q * 0.0014 * np.linspace(0, 1, 5)[None]
        ribbons(f"husk{q}", P, rng.uniform(0.0036, 0.0060, n), rng, mat, Z, roll=0.35, ridge=0.5, taper=0.9, dark=0.2,
                table=[(0.6, (205, 180, 128), 0.07), (0.4, (178, 144, 96), 0.1)])
    # short scraps that lie on top
    n = K(16000)
    P = stem_paths(n, rng, flow, rng.uniform(0.012, 0.050, n), 2, 0.018, 0.040, spread=1.3, arch=0.002)
    ribbons("scraps", P, rng.uniform(0.0014, 0.0045, n), rng, mat, Z, roll=0.5, taper=0.25, dark=0.2)
    # the last loose stalks, long, on top of the mat
    n = K(3400)
    P = stem_paths(n, rng, flow, rng.uniform(0.16, 0.46, n), 9, 0.026, 0.042, spread=0.75, arch=0.012, curl=1.4, kink=0.08)
    ribbons("stalks", P, rng.uniform(0.0022, 0.0038, n), rng, mat, Z, roll=0.25, ridge=0.5, dark=0.1)
    return mat


def passes(scale=1.0):
    mat = scene(scale)
    P = ortho_passes(T, RES, mat, samples=5)
    np.savez(CACHE, **{k: v.astype(np.float32) for k, v in P.items()})
    log("height mm p1 p50 p99", np.percentile(P["height"], (1, 50, 99)) * 1000)


def build():
    P = np.load(CACHE); P = {k: P[k] for k in P.files}
    finish_ground("drygrass", T, P, 1024, (150, 120, 78), 0.100, 0.60, keep=0.15, relief=0.34, smax=1.1, contrast=1.15)


if __name__ == "__main__":
    a = sys.argv[1:] or ["passes", "build"]
    if "passes" in a:
        i = a.index("passes"); passes(float(a[i + 1]) if len(a) > i + 1 and a[i + 1][0].isdigit() else 1.0)
    if "build" in a:
        build()
    if "lit" in a:
        scene(1.0); lit_preview(os.path.join(WORK, "drygrass_lit.png"), T, [(165, "sun behind"), (15, "backlit")])
    if "blend" in a:
        scene(1.0); save_sample("drygrass", 0.75, (T / 2, T / 2))
