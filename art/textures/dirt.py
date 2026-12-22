"""Dry bare earth, 3 m tile, 1024: trodden crust with crumbs and clods, shrinkage cracks where silt settled, half-buried pebbles,
bits of straw and root.  Height field plus real scattered solids, rendered straight down in Blender.

    dirt.py passes | build | lit | blend
"""
from blendlib import *
import gravel
from gravel import stones, straws, colours

T = 3.0
RES = 2048
CACHE = os.path.join(WORK, "dirt_pass.npz")
EARTH = [(0.45, (150, 118, 84), 0.09), (0.30, (134, 104, 72), 0.10), (0.25, (166, 136, 101), 0.08)]


def soil(g):
    """Height (m) and linear colour of the crust."""
    uv = grid(g)
    w1, w2 = noise(g, 26, 31) * 0.006 + noise(g, 70, 32) * 0.002, noise(g, 26, 33) * 0.006 + noise(g, 70, 34) * 0.002
    wuv = warp(uv, w1, w2)
    broad = band(g, 7, 34, 1.5, 1)
    h = 0.0026 * broad + 0.0011 * band(g, 34, 120, 1.1, 2) + 0.00042 * band(g, 120, 500, 0.5, 3)
    # clods and crumbs pressed into the crust
    for cells, hgt, seed, share in ((64, 0.0042, 11, 0.30), (130, 0.0030, 12, 0.40), (260, 0.0017, 13, 0.5)):
        f1, f2, i = worley(g, cells, seed, 1.0, wuv)
        r = np.random.default_rng(seed).random(cells * cells)[i]
        k = np.where(r < share, r / share, 0)
        h = h + hgt * k * smooth(0.0, 0.75, np.clip(1 - (f1 / 0.62) ** 2, 0, 1))
    # shrinkage cracks in the flats
    f1, f2, i = worley(g, 27, 21, 1.0, wuv); f1b, f2b, _ = worley(g, 61, 22, 1.0, wuv)
    flat = smooth(0.05, 1.0, -broad + 0.8 * band(g, 4, 14, 1.0, 5))
    c1 = (1 - smooth(0.0, 0.050, f2 - f1)) * flat; c2 = (1 - smooth(0.0, 0.060, f2b - f1b)) * smooth(0.45, 1.3, flat + 0.4 * band(g, 6, 20, 1.0, 6)) * 0.6
    crack = np.maximum(c1, c2)
    h = h - 0.0032 * crack + 0.0007 * flat * smooth(0.22, 0.05, f2 - f1)
    dust = smooth(-2.2, 2.4, band(g, 14, 160, 0.9, 7) + 0.5 * broad + 0.35 * band(g, 120, 420, 0.2, 14))
    c = mix(rgb8(130, 100, 69)[None, None], rgb8(166, 135, 100)[None, None], dust[..., None])
    red = 0.5 * band(g, 5, 18, 1.0, 8)
    c = c * np.exp(red[..., None] * np.array([0.05, 0.0, -0.05])) * np.exp(0.07 * band(g, 60, 300, 0.6, 9) + 0.08 * band(g, 250, 500, 0.0, 10))[..., None]
    c = mix(c, rgb8(92, 68, 47)[None, None], (0.62 * crack)[..., None])
    return h.astype(np.float32), c.astype(np.float32)


def scene():
    dk.reset(); mat = attr_material(); rng = np.random.default_rng(33)
    g = 1200; h, c = soil(g)
    ground_mesh("soil", h, T, c, np.clip(0.93 + 0.02 * noise(g, 40, 3), 0, 1), mat)
    H = lambda x, y: sample_wrap(h, x % T, y % T, T)
    pts = lambda n: (rng.uniform(0, T, n), rng.uniform(0, T, n))
    big = [stone_variant(rng, int(rng.integers(12, 20)), rng.uniform(0.12, 0.24), rng.uniform(0.5, 0.75), rng.uniform(1.0, 1.5)) for _ in range(14)]
    mid = [stone_variant(rng, int(rng.integers(9, 13)), 0.1 * (i % 2), rng.uniform(0.6, 0.85), rng.uniform(1.0, 1.4)) for i in range(10)]
    small = [stone_variant(rng, int(rng.integers(7, 9)), 0.0, 0.8, 1.2) for _ in range(8)]
    # pebbles, well spread so that no group stands out
    d = np.sort(np.clip(rng.lognormal(math.log(0.0112), 0.50, 7600), 0.0055, 0.038))[::-1]
    x, y, ok = pack_discs(d / 2 + 0.006, T, 1.0, 200, 5); x, y, d = x[ok], y[ok], d[ok]
    z = H(x, y) + d * rng.uniform(-0.16, 0.16, len(d)); b = d > 0.012
    for nm, k, v in (("peb", b, big), ("pebs", ~b, mid)):
        stones(nm, np.stack([x[k], y[k], z[k]], 1), d[k], rng, mat, v, tilt=0.25, dust=0.38, dustcol=(152, 121, 87), tile=T)
    # crumbs of the same earth
    n = 95000; dd = np.clip(rng.lognormal(math.log(0.0046), 0.48, n), 0.0022, 0.019); x, y = pts(n)
    stones("crumb", np.stack([x, y, H(x, y) + dd * rng.uniform(-0.05, 0.28, n)], 1), dd, rng, mat, small, tilt=0.6, dust=0.15, table=EARTH, rough=(0.86, 0.96), tile=T)
    n = 24000; dd = np.clip(rng.lognormal(math.log(0.0038), 0.3, n), 0.002, 0.007); x, y = pts(n)
    stones("grit", np.stack([x, y, H(x, y) + dd * 0.2], 1), dd, rng, mat, small, tilt=0.6, dust=0.25, tile=T)
    straws(520, rng, mat, (0.003, 0.009), T, lengths=(0.02, 0.14), w=(0.0012, 0.0028))
    return mat


def passes():
    mat = scene(); P = ortho_passes(T, RES, mat, samples=5)
    np.savez(CACHE, **{k: v.astype(np.float32) for k, v in P.items()})
    log("height mm p1 p50 p99", np.percentile(P["height"], (1, 50, 99)) * 1000)


def build():
    P = np.load(CACHE); P = {k: P[k] for k in P.files}
    finish_ground("dirt", T, P, 1024, (146, 114, 80), 0.030, 0.55, keep=0.15, relief=0.40, smax=1.1, contrast=1.1)


if __name__ == "__main__":
    a = sys.argv[1:] or ["passes", "build"]
    if "passes" in a:
        passes()
    if "build" in a:
        build()
    if "lit" in a:
        scene(); lit_preview(os.path.join(WORK, "dirt_lit.png"), T, [(165, "sun behind"), (15, "backlit")], start=0.05, look=1.0, camh=0.5)
    if "blend" in a:
        scene(); save_sample("dirt", 0.9, (T / 2, T / 2))
