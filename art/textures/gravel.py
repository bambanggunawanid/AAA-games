"""Road-shoulder gravel, 2 m tile, 1024: crushed stone 3 to 45 mm graded from large to small, seated in sandy fines, with a
few straws and twigs blown in.  Real chamfered solids on a wrapped tile, rendered straight down in Blender.

    gravel.py passes | build | lit | blend
"""
from blendlib import *
from drygrass import stem_paths, STRAW

T = 2.0
RES = 2048
CACHE = os.path.join(WORK, "gravel_pass.npz")
KINDS = [  # share, sRGB, spread
    (0.30, (152, 139, 119), 0.12),     # grey-tan greywacke
    (0.20, (168, 147, 116), 0.11),     # sandstone
    (0.17, (131, 126, 116), 0.13),     # grey
    (0.10, (104, 98, 90), 0.12),       # dark
    (0.09, (186, 174, 152), 0.08),     # pale
    (0.03, (200, 192, 174), 0.05),     # quartz
    (0.09, (149, 118, 88), 0.10),      # rusty
]
FINES = (134, 115, 90)


def colours(n, rng, table):
    sh = np.array([k[0] for k in table]); k = rng.choice(len(table), n, p=sh / sh.sum())
    c = np.stack([rgb8(*q[1]) for q in table])[k] * np.exp(rng.normal(0, 1, n) * np.array([q[2] for q in table])[k])[:, None]
    return c * np.exp(rng.normal(0, 0.025, n)[:, None] * np.array([1.0, 0.1, -1.0]))


def stones(name, xyz, size, rng, mat, variants, tilt=0.25, dust=0.26, table=KINDS, rough=(0.62, 0.86), smooth=False, tile=None, grain=0.05, dustcol=FINES):
    """Scatters variants; each facet has its own tone, upward faces hold dust."""
    tile = tile or T
    which = rng.integers(0, len(variants), len(size)); C = colours(len(size), rng, table)
    for i, (v, t) in enumerate(variants):
        m = np.nonzero(which == i)[0]
        if not len(m):
            continue
        if not smooth:
            vv, tt = split_faces(v, t)
        else:
            vv, tt = v, t
        P = place(vv, xyz[m], size[m], rng.uniform(0, 2 * np.pi, len(m)), rng.normal(0, tilt, len(m)),
                  np.stack([rng.uniform(0.9, 1.15, len(m)), rng.uniform(0.85, 1.05, len(m)), rng.uniform(0.75, 1.25, len(m))], 1))
        c = np.repeat(C[m][:, None], vv.shape[0], 1)
        if not smooth:
            f = P.reshape(len(m), -1, 3, 3); nrm = np.cross(f[:, :, 1] - f[:, :, 0], f[:, :, 2] - f[:, :, 0])
            nz = nrm[..., 2] / (np.linalg.norm(nrm, axis=2) + 1e-12)
            tone = np.exp(rng.normal(0, 0.07, nz.shape)); nz = np.repeat(nz, 3, 1); tone = np.repeat(tone, 3, 1)
        else:
            nz = np.ones(c.shape[:2]); tone = 1.0
        c = c * (tone * np.exp(rng.normal(0, grain, c.shape[:2])))[..., None]
        d = (dust * smooth_(0.35, 1.0, nz) * rng.uniform(0.3, 1.3, len(m))[:, None])[..., None]
        c = c * (1 - d) + rgb8(*dustcol) * d
        r = np.repeat(rng.uniform(*rough, len(m))[:, None], vv.shape[0], 1)
        o = scatter_mesh(f"{name}{i}", P, tt, tile, c, r, smooth=smooth)
        dk.set_material(o, mat)


smooth_ = globals()["smooth"]


def straws(n, rng, mat, z, tile, T_=None, lengths=(0.03, 0.16), w=(0.0014, 0.0030)):
    """A few loose stems lying about."""
    import drygrass as dg
    old, dg.T = dg.T, tile
    dg.RELIEF = np.zeros((8, 8), np.float32); dg.PATCH = np.zeros((8, 8), np.float32)
    P = stem_paths(n, rng, np.dstack([np.ones((8, 8)), np.zeros((8, 8))]), rng.uniform(*lengths, n), 6, *z, spread=9, arch=0.003, follow=0)
    dg.ribbons("straw", P, rng.uniform(*w, n), rng, mat, z[1], roll=0.3, dark=0.0)
    dg.T = old


def scene():
    dk.reset(); mat = attr_material(); rng = np.random.default_rng(21)
    # fines: sandy, dished between stones
    g = 1000
    relief = 0.0018 * band(g, 8, 34, 1.6, 3) + 0.0011 * band(g, 30, 160, 1.0, 4) + 0.00045 * band(g, 160, 480, 0.4, 5)
    c = rgb8(*FINES) * np.exp(0.10 * band(g, 8, 120, 1.0, 6) + 0.13 * band(g, 150, 490, 0.2, 7))[..., None]
    ground_mesh("fines", relief, T, c, 0.92, mat)
    H = lambda x, y: sample_wrap(relief, x % T, y % T, T)
    # graded stone, large to small, each class settles between the bigger ones
    d = np.exp(rng.normal(math.log(0.0125), 0.52, 60000)); d = np.sort(d[(d > 0.0045) & (d < 0.044)])
    rng.shuffle(d); d = d[: np.searchsorted(np.cumsum(np.pi * d * d / 4), 0.80 * T * T)]; d = np.sort(d)[::-1]
    x, y, ok = pack_discs(d / 2, T, 0.86, 160, 9)
    x, y, d = x[ok], y[ok], d[ok]; log("stones", len(d), "coverage", float((np.pi * d * d / 4).sum() / T / T))
    big = [stone_variant(rng, int(rng.integers(10, 17)), rng.uniform(0.08, 0.22), rng.uniform(0.5, 0.78), rng.uniform(1.0, 1.55)) for _ in range(22)]
    mid = [stone_variant(rng, int(rng.integers(9, 14)), 0.12 * (i % 2), rng.uniform(0.55, 0.85), rng.uniform(1.0, 1.5)) for i in range(14)]
    small = [stone_variant(rng, int(rng.integers(7, 9)), 0.0, 0.75, 1.2) for _ in range(10)]
    # sunk between a third and two thirds into the bed
    z = H(x, y) + d * rng.uniform(-0.02, 0.24, len(d))
    b = d > 0.017; m = (d <= 0.017) & (d > 0.008); s = d <= 0.008
    for nm, k, var in (("big", b, big), ("mid", m, mid), ("small", s, small)):
        log(nm, int(k.sum())); stones(nm, np.stack([x[k], y[k], z[k]], 1), d[k] * 1.12, rng, mat, var, tilt=0.22)
    # loose stones on top of the seated ones, fewer
    n = 900; dd = rng.uniform(0.007, 0.024, n); xx, yy = rng.uniform(0, T, n), rng.uniform(0, T, n)
    stones("loose", np.stack([xx, yy, H(xx, yy) + 0.006 + dd * 0.30], 1), dd, rng, mat, mid, tilt=0.4, dust=0.2)
    # grit
    n = 62000; dd = np.clip(rng.lognormal(math.log(0.0032), 0.35, n), 0.0018, 0.0065); xx, yy = rng.uniform(0, T, n), rng.uniform(0, T, n)
    stones("grit", np.stack([xx, yy, H(xx, yy) + dd * rng.uniform(0.0, 0.35, n)], 1), dd, rng, mat, small, tilt=0.6, dust=0.3)
    straws(110, rng, mat, (0.006, 0.013), T)
    return mat


def passes():
    mat = scene(); P = ortho_passes(T, RES, mat, samples=5)
    np.savez(CACHE, **{k: v.astype(np.float32) for k, v in P.items()})
    log("height mm p1 p50 p99", np.percentile(P["height"], (1, 50, 99)) * 1000)


def build():
    P = np.load(CACHE); P = {k: P[k] for k in P.files}
    finish_ground("gravel", T, P, 1024, (150, 136, 116), 0.040, 0.40, keep=0.15, relief=0.45, smax=1.2, contrast=1.2)


if __name__ == "__main__":
    a = sys.argv[1:] or ["passes", "build"]
    if "passes" in a:
        passes()
    if "build" in a:
        build()
    if "lit" in a:
        scene(); lit_preview(os.path.join(WORK, "gravel_lit.png"), T, [(165, "sun behind"), (15, "backlit")], start=0.05, look=0.9, camh=0.45)
    if "blend" in a:
        scene(); save_sample("gravel", 0.7, (T / 2, T / 2))
