"""Ground under oaks and coastal scrub, 4 m tile, 1024: dry earth with curled dead oak leaves, broken leaf, twigs, bark chips,
grass stems and a few stones.  All of it real geometry on a wrapped tile, rendered straight down in Blender.

    scrub.py passes | build | lit | blend
"""
from blendlib import *
from gravel import stones, straws, colours
import dirt

T = 4.0
RES = 2048
CACHE = os.path.join(WORK, "scrub_pass.npz")
LEAF = [(0.15, (192, 166, 128), 0.08), (0.24, (160, 126, 86), 0.11), (0.23, (124, 90, 59), 0.13), (0.15, (90, 68, 49), 0.12), (0.12, (136, 119, 98), 0.10), (0.11, (144, 91, 56), 0.11)]
TWIG = [(0.45, (118, 88, 62), 0.12), (0.35, (131, 114, 94), 0.10), (0.20, (92, 70, 50), 0.12)]
BARK = [(0.6, (104, 82, 62), 0.14), (0.4, (134, 110, 84), 0.12)]


def twig_paths(n, rng, length, p, x, y, z, bend=0.35, lift=0.006):
    """Crooked sticks: (n,p,3) centred on x, y."""
    a = rng.uniform(0, 2 * np.pi, n)[:, None] + np.cumsum(rng.normal(0, bend / math.sqrt(p), (n, p)), 1) + 0.5 * bend * rng.normal(0, 1, n)[:, None] * np.linspace(-1, 1, p)
    st = (length / (p - 1))[:, None]
    dx, dy = np.cumsum(np.cos(a) * st, 1), np.cumsum(np.sin(a) * st, 1)
    P = np.stack([dx - dx.mean(1, keepdims=True) + x[:, None], dy - dy.mean(1, keepdims=True) + y[:, None], np.zeros((n, p))], -1)
    P[..., 2] = z(P[..., 0], P[..., 1]).mean(1, keepdims=True) * 0.6 + z(P[..., 0], P[..., 1]) * 0.4 + lift * np.abs(rng.normal(0, 1, (n, 1))) * np.linspace(-0.4, 1, p)[None] ** 2
    return P


def scene():
    dk.reset(); mat = attr_material(); rng = np.random.default_rng(55)
    g = 1200; h, c = dirt.soil(g)
    c = c * np.array([0.60, 0.585, 0.58]); h = h * 1.2 + 0.0035 * band(g, 7, 26, 1.4, 71)
    ground_mesh("soil", h, T, c, 0.93, mat)
    H = lambda x, y: sample_wrap(h, x % T, y % T, T)
    pts = lambda n: (rng.uniform(0, T, n), rng.uniform(0, T, n))
    cover = band(400, 7, 40, 1.0, 72)                                   # where litter gathers; no patch wider than half a metre

    def drift(n, bias):
        x, y = pts(n * 3); k = rng.random(n * 3) < 1 / (1 + np.exp(-bias * sample_wrap(cover, x, y, T)))
        return x[k][:n], y[k][:n]

    small = [stone_variant(rng, int(rng.integers(7, 10)), 0.0, 0.8, 1.2) for _ in range(8)]
    mid = [stone_variant(rng, int(rng.integers(10, 15)), 0.12, 0.65, 1.3) for _ in range(10)]
    chip = [stone_variant(rng, int(rng.integers(8, 11)), 0.0, 0.18, 1.9) for _ in range(8)]
    # crumbs and stones of the soil itself
    n = 26000; dd = np.clip(rng.lognormal(math.log(0.0060), 0.45, n), 0.003, 0.022); x, y = pts(n)
    stones("crumb", np.stack([x, y, H(x, y) + dd * rng.uniform(-0.05, 0.25, n)], 1), dd, rng, mat, small, tilt=0.6, dust=0.1, tile=T,
           table=[(0.6, (124, 98, 71), 0.12), (0.4, (106, 82, 59), 0.12)], rough=(0.86, 0.96))
    d = np.sort(np.clip(rng.lognormal(math.log(0.014), 0.45, 1500), 0.007, 0.045))[::-1]; x, y, ok = pack_discs(d / 2 + 0.02, T, 1.0, 200, 7)
    x, y, d = x[ok], y[ok], d[ok]
    stones("peb", np.stack([x, y, H(x, y) + d * rng.uniform(-0.05, 0.2, len(d))], 1), d, rng, mat, mid, tilt=0.25, dust=0.3, dustcol=(140, 112, 80), tile=T)
    # broken leaf and duff
    F = ribbon_faces(7, 2)
    def leaves(name, n, lo, hi, bias, z0, z1, tilt, cup, st=7, table=LEAF, ratio=(0.42, 0.66), teeth=0.16):
        x, y = drift(n, bias); m = len(x); L = np.exp(rng.uniform(math.log(lo), math.log(hi), m))
        V = leaf_verts(m, rng, L, rng.uniform(*ratio, m), rng.normal(cup, 0.35, m), rng.normal(0.5, 0.8, m), teeth, st)
        z = H(x, y) + rng.uniform(z0, z1, m)
        V = pose(V, np.stack([x, y, z], 1), rng.uniform(0, 2 * np.pi, m), rng.normal(0, tilt, m), 5)
        col = colours(m, rng, table); col = np.repeat(col[:, None], st * 3, 1).reshape(m, st, 3, 3)
        col = col * np.exp(rng.normal(0, 0.06, (m, st, 1, 1)) + rng.normal(0, 0.05, (m, st, 3, 1)))
        col[:, :, 1] *= 1.12                                            # paler midrib
        col *= (0.70 + 0.30 * smooth(z0 - 0.002, z1, z - H(x, y)))[:, None, None, None]
        f = leaf_faces(st)
        o = scatter_mesh(name, V, f, T, col.reshape(m, -1, 3), np.repeat(rng.uniform(0.58, 0.86, m)[:, None], st * 3, 1))
        dk.set_material(o, mat)
    leaves("frag", 30000, 0.008, 0.022, 1.2, 0.001, 0.010, 0.45, 0.2, 5, ratio=(0.4, 0.9), teeth=0.5)
    leaves("under", 8500, 0.026, 0.055, 1.6, 0.002, 0.009, 0.25, 0.25, 13)
    leaves("top", 6200, 0.030, 0.064, 2.2, 0.008, 0.017, 0.30, 0.40, 13)
    # bark chips
    n = 1500; dd = np.clip(rng.lognormal(math.log(0.021), 0.45, n), 0.010, 0.060); x, y = drift(n, 1.0); n = len(x); dd = dd[:n]
    stones("bark", np.stack([x, y, H(x, y) + 0.010], 1), dd, rng, mat, chip, tilt=0.22, dust=0.0, table=BARK, rough=(0.80, 0.94), tile=T)
    # twigs, thin to thick
    for name, n, lo, hi, r0, r1, p, zz in (("fine", 5200, 0.02, 0.09, 0.0006, 0.0012, 5, 0.009), ("twig", 1300, 0.07, 0.24, 0.0012, 0.0026, 9, 0.013), ("stick", 120, 0.18, 0.46, 0.0026, 0.0052, 12, 0.014)):
        if name == "stick":
            x, y, ok = pack_discs(np.full(n, 0.12), T, 1.0, 300, 3); x, y = x[ok], y[ok]
        else:
            x, y = pts(n)
        n = len(x); L = np.exp(rng.uniform(math.log(lo), math.log(hi), n)); P = twig_paths(n, rng, L, p, x, y, H)
        R = np.exp(rng.uniform(math.log(r0), math.log(r1), n))
        P[..., 2] += zz * rng.uniform(0.7, 1.2, n)[:, None] + R[:, None]
        rad = R[:, None] * np.linspace(1.0, 0.55, p)[None] * np.exp(rng.normal(0, 0.08, (n, p))); k = 5
        col = np.repeat(np.repeat(colours(n, rng, TWIG)[:, None], p, 1) * np.exp(rng.normal(0, 0.07, (n, p, 1))), k, 1)
        o = scatter_mesh(name, tube_verts(P, rad, k), tube_faces(p, k), T, col, np.full((n, p * k), 0.86))
        dk.set_material(o, mat)
    straws(5200, rng, mat, (0.008, 0.020), T, lengths=(0.04, 0.26), w=(0.0014, 0.0032))
    return mat


def passes():
    mat = scene(); P = ortho_passes(T, RES, mat, samples=5)
    np.savez(CACHE, **{k: v.astype(np.float32) for k, v in P.items()})
    log("height mm p1 p50 p99", np.percentile(P["height"], (1, 50, 99)) * 1000)


def build():
    P = np.load(CACHE); P = {k: P[k] for k in P.files}
    finish_ground("scrub", T, P, 1024, (128, 102, 72), 0.060, 0.55, keep=0.15, relief=0.45, smax=1.2, contrast=1.15)


if __name__ == "__main__":
    a = sys.argv[1:] or ["passes", "build"]
    if "passes" in a:
        passes()
    if "build" in a:
        build()
    if "lit" in a:
        scene(); lit_preview(os.path.join(WORK, "scrub_lit.png"), T, [(165, "sun behind"), (15, "backlit")], start=0.05, look=1.1, camh=0.6)
    if "blend" in a:
        scene(); save_sample("scrub", 1.2, (T / 2, T / 2))
