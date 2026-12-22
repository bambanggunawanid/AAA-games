"""cracks.webp: road damage and wear masks for an 8 m wide, 12 m long piece of road, 2048 x 2048, lossless.

u = across the road (0..1 is d = -4..+4 m, so the masks line up with the lanes), v = along it (12 m, up the image).
    R  cracks        0.5 is the edge of the crack, the ramp is 8 mm wide so a shader can sharpen it against the stone height
    G  sealant       0.5 is the edge of the tar, 0.7..1 inside is its thickness
    B  patches       utility cuts, soft ragged edge
    A  stains        tyre-dark lanes, oil drips between them, dirt along the cracks
Nothing but the lanes crosses v = 0, and those are symmetric there, so every 12 m cell can be mirrored in u or v, or
faded, on its own.
"""
from texlib import *
from skimage.graph import route_through_array
from scipy.spatial import Voronoi

N = 2048; SS = 2; M = N * SS
WU, WV = 8.0, 12.0
PU, PV = WU / M, WV / M                       # metres per working texel
CELL = 1 / 128.0; GU, GV = 1024, 1536         # routing grid, square cells
rng = np.random.default_rng(42)


# ---------------------------------------------------------------- drawing in metres on the stretched grid
@nb.njit(fastmath=True, cache=True)
def _capsules(F, x0, y0, x1, y1, w0, w1, pad, pu, pv):
    """F = max(F, half width - distance), metres.  y runs up the image; wraps."""
    M = F.shape[0]
    for q in range(len(x0)):
        dx = x1[q] - x0[q]; dy = y1[q] - y0[q]; l2 = dx * dx + dy * dy + 1e-12
        r = max(w0[q], w1[q]) * 0.5 + pad
        i0 = int(math.floor((min(x0[q], x1[q]) - r) / pu)); i1 = int(math.ceil((max(x0[q], x1[q]) + r) / pu))
        j0 = int(math.floor((min(y0[q], y1[q]) - r) / pv)); j1 = int(math.ceil((max(y0[q], y1[q]) + r) / pv))
        for jj in range(j0, j1 + 1):
            py = (jj + 0.5) * pv - y0[q]
            row = (M - 1 - jj) % M
            for ii in range(i0, i1 + 1):
                px = (ii + 0.5) * pu - x0[q]
                t = min(max((px * dx + py * dy) / l2, 0.0), 1.0)
                d = math.sqrt((px - dx * t) ** 2 + (py - dy * t) ** 2)
                v = (w0[q] + (w1[q] - w0[q]) * t) * 0.5 - d
                i = ii % M
                if v > F[row, i]:
                    F[row, i] = v


def draw(F, path, width, pad):
    p = np.asarray(path, float); w = np.broadcast_to(np.asarray(width, float), (len(p),))
    _capsules(F, p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1], w[:-1].copy(), w[1:].copy(), pad, PU, PV)


# ---------------------------------------------------------------- paths of least resistance
def _cost():
    r = np.random.default_rng(8)
    a = ndi.gaussian_filter(r.standard_normal((GV, GU)), 1.0, mode="wrap"); a /= a.std()
    b = ndi.gaussian_filter(r.standard_normal((GV, GU)), 7.0, mode="wrap"); b /= b.std()
    return np.exp(0.95 * a + 0.55 * b)


COST = _cost()


def route(p, q, pad=0.35):
    """Crack from p to q (metres: x across 0..8, y along 0..12)."""
    a = np.round(np.array([p[1], p[0]]) / CELL).astype(int); b = np.round(np.array([q[1], q[0]]) / CELL).astype(int)
    k = int(pad / CELL); lo = np.minimum(a, b) - k; hi = np.maximum(a, b) + k + 1
    win = COST[np.ix_(np.arange(lo[0], hi[0]) % GV, np.arange(lo[1], hi[1]) % GU)]
    idx, _ = route_through_array(win, tuple(a - lo), tuple(b - lo), fully_connected=True, geometric=True)
    s = (np.array(idx, float) + lo) * CELL
    s = ndi.gaussian_filter1d(s, 0.9, axis=0, mode="nearest") + rng.normal(0, 0.0011, s.shape)
    s[0] = (p[1], p[0]); s[-1] = (q[1], q[0])
    return s[:, ::-1]


def width(n, base, var=0.45, taper=(0, 0)):
    """Width along a path of n points: slow swelling, sudden pinches; taper = metres over which each end closes."""
    a = ndi.gaussian_filter1d(rng.standard_normal(n + 40), 14)[20:-20]; a /= a.std() + 1e-9
    b = ndi.gaussian_filter1d(rng.standard_normal(n + 40), 2.5)[20:-20]; b /= b.std() + 1e-9
    w = base * np.clip(1 + var * a + 0.25 * b, 0.18, 2.1)
    s = np.arange(n) * CELL * 1.15
    if taper[0]:
        w = w * np.clip(s / taper[0], 0, 1) ** 0.6
    if taper[1]:
        w = w * np.clip((s[-1] - s) / taper[1], 0, 1) ** 0.6
    return np.minimum(w, 0.016)


def cracks():
    """-> list of (path, widths) and the ones that get sealed."""
    C = []; seal = []
    X = lambda d: d + 4.0
    # two transverse cracks right across; they leave and enter at the same place so the tile also wraps across
    t1 = np.concatenate([route((X(-4), 2.55), (X(-1.6), 2.42)), route((X(-1.6), 2.42), (X(1.25), 2.78))[1:], route((X(1.25), 2.78), (X(4), 2.55))[1:]])
    C.append((t1, width(len(t1), 0.0075)))
    t2 = np.concatenate([route((X(-4), 8.05), (X(-0.4), 8.32)), route((X(-0.4), 8.32), (X(2.1), 7.86))[1:], route((X(2.1), 7.86), (X(4), 8.05))[1:]])
    C.append((t2, width(len(t2), 0.0085)))
    b1 = route(t2[int(len(t2) * 0.62)], (X(2.35), 8.95)); C.append((b1, width(len(b1), 0.005, taper=(0, 0.5))))
    # partial ones that grow in from the edges
    t3 = route((X(3.98), 5.32), (X(0.75), 5.62)); C.append((t3, width(len(t3), 0.0065, taper=(0, 1.6))))
    t4 = route((X(-3.98), 10.72), (X(-1.35), 10.55)); C.append((t4, width(len(t4), 0.007, taper=(0, 1.0))))
    t5 = route((X(-3.98), 5.05), (X(-2.7), 4.86)); C.append((t5, width(len(t5), 0.0045, taper=(0, 0.8))))
    # paving joint near the centre line, broken into runs; meets v = 0 exactly on the axis
    j = np.concatenate([route((X(0), 0), (X(0.07), 4.1), 0.12), route((X(0.07), 4.1), (X(-0.05), 7.9), 0.12)[1:], route((X(-0.05), 7.9), (X(0), 12), 0.12)[1:]])
    gate = np.clip(ndi.gaussian_filter1d(rng.standard_normal(len(j)), 38) * 14 + 0.55, 0, 1)
    gate[:30] = np.maximum(gate[:30], 0.7); gate[-30:] = np.maximum(gate[-30:], 0.7)
    C.append((j, width(len(j), 0.0045) * gate))
    # wheel path and edge cracks along the road
    l1 = route((X(2.92), 2.9), (X(3.02), 7.95)); C.append((l1, width(len(l1), 0.0065, taper=(0.4, 0))))
    l2 = np.concatenate([route((X(-1.02), 4.55), (X(-1.22), 7.2)), route((X(-1.22), 7.2), (X(-0.92), 11.2))[1:]])
    C.append((l2, width(len(l2), 0.0055, taper=(0.8, 0.8))))
    l3 = route((X(3.58), 8.5), (X(3.45), 11.45)); C.append((l3, width(len(l3), 0.0055, taper=(0.6, 0.6))))
    l4 = route((X(-2.88), 0.75), (X(-2.95), 2.5)); C.append((l4, width(len(l4), 0.004, taper=(0.6, 0))))
    # fine branches that leave the long ones and die out
    for base in (t1, t2, t2, t3, l1, l1, l2, l3, t4):
        p = base[rng.integers(len(base) // 6, 5 * len(base) // 6)]
        a = rng.uniform(0, 2 * np.pi); L = rng.uniform(0.25, 0.8)
        q = p + L * np.array([math.cos(a), math.sin(a)])
        if 0.45 < q[1] < 11.55 and 0.1 < q[0] < 7.9:
            r = route(p, q); C.append((r, width(len(r), 0.0035, taper=(0, L * 0.7))))
    # alligator areas: a net of blocks a hand to a foot wide in the wheel paths
    pops = []
    for (cx, cy, rx, ry, cell, w, seed) in ((X(2.82), 4.65, 0.62, 1.75, 0.185, 0.0062, 3), (X(-1.12), 9.35, 0.52, 1.05, 0.165, 0.0052, 4),
                                            (X(1.05), 7.55, 0.36, 0.62, 0.15, 0.0042, 5)):
        rr = np.random.default_rng(seed); pts = []
        for _ in range(9000):
            q = np.array([rr.uniform(-rx * 1.5, rx * 1.5), rr.uniform(-ry * 1.4, ry * 1.4)])
            if all(np.hypot((q[0] - o[0]) * 1.12, (q[1] - o[1]) * 0.86) > cell * o[2] for o in pts):
                pts.append((q[0], q[1], rr.uniform(0.75, 1.35)))
        P = np.array(pts)[:, :2]; V = Voronoi(P)
        inside = lambda p: 1 - np.hypot(p[0] / rx, p[1] / ry) + 0.22 * math.sin(p[1] * 5.1 + seed) * math.cos(p[0] * 7.3)
        for a, b in V.ridge_vertices:
            if a < 0 or b < 0:
                continue
            p, q = V.vertices[a], V.vertices[b]; m = min(inside(p), inside(q)); L = np.hypot(*(p - q))
            if m < -0.10 or L < 0.02 or rr.random() < 0.10:
                continue
            r = route((p[0] + cx, p[1] + cy), (q[0] + cx, q[1] + cy), 0.10)
            k = float(np.clip(0.35 + 1.1 * m, 0.25, 1.15))
            C.append((r, width(len(r), w * k)))
            if m > 0.25 and rr.random() < 0.06:
                pops.append((p[0] + cx, p[1] + cy, rr.uniform(0.012, 0.026)))
    seal += [("t1", t1[: int(len(t1) * 0.66)]), ("t4", t4[: int(len(t4) * 0.86)]), ("l2", l2[int(len(l2) * 0.06): int(len(l2) * 0.72)]),
             ("t3", t3[int(len(t3) * 0.02): int(len(t3) * 0.30)])]
    log("cracks", len(C), "paths,", sum(len(p) for p, _ in C) * CELL, "m")
    return C, seal, pops


# ---------------------------------------------------------------- tar
def tar_path(crack):
    """The wand follows the crack loosely: smoothed, a few cm off, with little swings."""
    p = crack[::3].copy(); s = 3.6
    p = np.stack([ndi.gaussian_filter1d(p[:, k], s, mode="nearest") for k in (0, 1)], 1)
    t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    o = ndi.gaussian_filter1d(rng.standard_normal(len(p) + 60), 13)[30:-30]; o /= o.std() + 1e-9
    return p + n * (0.008 * o)[:, None]


def build():
    u, v = grid(M)
    x = u * WU; y = v * WV; d = x - 4.0
    uv = (u, v)
    cells = lambda size: (max(1, round(WU / size)), max(1, round(WV / size)))
    C, seal, pops = cracks()
    F = np.full((M, M), -1.0, np.float32)
    for p, w in C:
        draw(F, p, w, 0.012)
    for px, py, r in pops:
        a = np.linspace(0, 1, 4)[:, None]; e = rng.normal(0, r * 0.5, 2)
        draw(F, np.array([px, py]) + a * e, r * 1.5, 0.012)
    n1 = noise(M, cells(0.022), 3, uv)
    F = F + np.where(F > -0.02, 0.0012 * n1, 0)
    log("crack field")

    # tar lines, several passes: start and stop blobs, width follows the pour
    S = np.full((M, M), -1.0, np.float32); TH = np.zeros((M, M), np.float32)
    for name, c in seal:
        p = tar_path(c); n = len(p)
        w = ndi.gaussian_filter1d(rng.standard_normal(n + 80), 9)[40:-40]; w = 0.066 + 0.010 * w / (w.std() + 1e-9)
        k = ndi.gaussian_filter1d(rng.standard_normal(n + 80), 2.5)[40:-40]; w = w + 0.004 * k / (k.std() + 1e-9)
        s = np.arange(n) * CELL * 3
        for k in (0, -1):
            w = w + 0.018 * np.exp(-((s - s[k]) / 0.05) ** 2)
        w = np.clip(w, 0.048, 0.094)
        cuts = [0] + sorted(rng.choice(np.arange(n // 6, 5 * n // 6), 2, replace=False).tolist()) + [n - 1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            q = p[a:b + 4] + rng.normal(0, 0.006, 2)
            draw(S, q, w[a:b + 4], 0.04)
    # overbanding round the two patches
    n2 = noise(M, cells(0.035), 5, uv); n3 = noise(M, cells(0.16), 6, uv); n4 = noise(M, cells(0.6), 7, uv)

    def rect(cx, cy, hx, hy, ang=0.0, rag=0.010):
        c, sn = math.cos(ang), math.sin(ang)
        dy = y - cy; dx = d - cx
        a = np.abs(dx * c + dy * sn) - hx; b = np.abs(-dx * sn + dy * c) - hy
        r = 0.035
        q = np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) + np.minimum(np.maximum(a + r, b + r), 0) - r
        return q + rag * n3 + 0.4 * rag * n2
    p1 = rect(-2.35, 6.42, 1.72, 0.33, 0.012)                 # trench cut from the edge into the left lane
    p2 = rect(1.72, 10.02, 0.52, 1.05, -0.006)                # utility patch in the right lane
    p3 = rect(-3.05, 3.72, 0.30, 0.30, 0.03)                  # test hole
    patch = np.minimum(np.minimum(p1, p2), p3)
    B = 1 - smooth(-0.022, 0.020, patch)
    B *= np.clip(0.90 + 0.07 * n4 + 0.05 * n3, 0, 1)
    band = np.maximum(0.030 + 0.007 * n3 - np.abs(p1 + 0.004), 0.027 + 0.008 * n3 - np.abs(p2 + 0.002) - 0.05 * smooth(-0.35, 0.1, n4))
    rag = 0.0042 * n3 + 0.0040 * n2 + 0.0024 * n1
    S = np.maximum(S + np.where(S > -0.06, rag, 0), np.where(patch < 0.12, band + 0.7 * rag, -1))
    # runs: the hot tar creeps off sideways in a few places
    run = smooth(0.42, 0.85, noise(M, cells(0.11), 9, uv)) * smooth(-0.045, 0.0, S)
    S = np.maximum(S, np.where(S > -0.045, S + 0.022 * run, S))
    G = np.clip(0.5 + S / 0.012, 0, 1)
    thick = np.clip(0.82 + 0.12 * n3 + 0.07 * n2 + 7.0 * np.clip(S - 0.012, -0.02, 0.02), 0.66, 1)
    G = np.where(G > 0.5, 0.5 + (G - 0.5) * 2 * (thick - 0.5), G)
    # cracks stop at patches, run under tar and only here and there break through it again
    F = np.where(patch < 0.0, -1.0, F)
    reopen = smooth(0.25, 0.6, n4)
    F = np.where(S > 0.0, np.minimum(F - 0.0015, 0.0025) * 1.0 - (1 - reopen) * 0.02, F)
    R = np.clip(0.5 + F / 0.008, 0, 1)
    log("tar and patches")

    # stains
    lane = lambda c, w: np.exp(-((np.abs(d) - c) / w) ** 2)
    base = 0.50 * lane(1.10, 0.33) + 0.56 * lane(2.80, 0.35) + 0.22 * lane(1.95, 0.30)
    lone = 0.6 * noise(M, (40, 2), 11, uv) + 0.5 * noise(M, (90, 4), 12, uv) + 0.55 * noise(M, (14, 3), 13, uv)
    edge = smooth(0, 0.6, y) * smooth(0, 0.6, WV - y)          # quiet near the ends of the tile
    A = base * (1 + 0.45 * lone * edge) + 0.05
    A += 0.05 * n4 * edge
    # dirt that collects along open cracks
    near = np.exp(np.minimum(blur(np.maximum(F, -0.05), 5, 4), 0) / 0.016)
    A += 0.16 * near * (0.7 + 0.5 * n3)
    # oil: drips strung out between the wheel paths, thicker where cars slow down, some smeared by tyres
    O = np.zeros((M, M), np.float32); r = np.random.default_rng(19)
    spots = []
    for _ in range(330):
        side = 1 if r.random() < 0.5 else -1
        cl = np.array([1.6, 5.9, 9.8])[r.integers(3)]
        yy = r.normal(cl, 0.85) if r.random() < 0.55 else r.uniform(0.5, 11.5)
        if not 0.45 < yy < 11.55:
            continue
        spots.append((side * 1.95 + r.normal(0, 0.17), yy, float(np.clip(r.lognormal(math.log(0.013), 0.62), 0.005, 0.075)), r.uniform(0.35, 1)))
    for sx, sy, rad, k in spots:
        q = rad * 2.4
        i = np.arange(int((sx + 4 - q) / PU), int((sx + 4 + q) / PU) + 1); jj = np.arange(int((sy - q * 1.5) / PV), int((sy + q * 1.5) / PV) + 1)
        ix = np.ix_((M - 1 - jj) % M, i % M)
        X, Y = np.meshgrid((i + 0.5) * PU - 4 - sx, (jj + 0.5) * PV - sy)
        e = np.hypot(X, Y / 1.18) / rad + 0.34 * n2[ix] + 0.25 * n3[ix]
        O[ix] = np.maximum(O[ix], (1 - smooth(0.55, 1.35, e)) * k)
    O = np.maximum(O, 0.30 * np.clip(lane(1.95, 0.20) * (0.55 + 0.8 * n4 + 0.4 * n3) - 0.25, 0, 1) * edge)
    A = 1 - (1 - np.clip(A, 0, 1)) * (1 - 0.72 * O)
    A = np.where(B > 0.5, A * 0.55, A)
    out = np.stack([down(c.astype(np.float32), SS) for c in (R, G, B, A)], -1)
    log("stains")
    np.save(os.path.join(WORK, "cracks.npy"), out.astype(np.float32))
    write(out)


def write(out):
    # sealant and patches stop a hand short of the tile's left and right edge (d = -4 and +4 m), so u wraps as well as v
    n = out.shape[0]; uu, _ = grid(n); du = np.minimum(uu, 1 - uu) * WU
    w = smooth(0.030, 0.075, du + 0.016 * noise(n, (1, 90), 501) + 0.008 * noise(n, (1, 320), 502)); out = out.copy(); out[..., 1] *= w; out[..., 2] *= w
    q = lambda a, n: np.round(np.clip(a, 0, 1) * n) / n
    im = np.stack([q(out[..., 0], 24), q(out[..., 1], 24), q(out[..., 2], 24), q(ndi.gaussian_filter(out[..., 3], 0.8, mode="wrap"), 128)], -1)
    p = os.path.join(TEX, "cracks.webp"); os.makedirs(TEX, exist_ok=True)
    mb = save_webp(p, im, 100, 100, lossless=True)
    cov = [round(float((im[..., k] > 0.5).mean()), 4) for k in range(4)]
    record("cracks", tile=[WU, WV], size=N, channels="R crack, G sealant, B patch, A stains", coverage=cov, meanStain=round(float(im[..., 3].mean()), 3), mb=[round(mb, 2)])
    log("cracks.webp", round(mb, 2), "MB, share above 0.5 per channel", cov)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["build"]:
        if a == "build":
            build()
        elif a == "write":
            write(np.load(os.path.join(WORK, "cracks.npy")))
