"""Aged coastal chip seal, 2048 x 2048 for 3 m x 3 m (1.46 mm per texel, built at 2 x 2 super-sampling).

Every stone is an explicit little convex solid: a packed disc cut by 5 to 8 steep planes, one or two natural top facets and
the wear plane that traffic polished.  Binder fills the gaps with a meniscus on the stones, some stones are gone and leave
their print, hairline cracks run through the binder around the stones.

    asphalt.py stones   pack and rasterise (cached in DK_WORK)
    asphalt.py build    surface, colour, roughness, normal -> public/assets/tex/asphalt_{a.webp,n.jpg}
    asphalt.py truth    crop rendered with real displacement and shadows, to compare with the normal-mapped plane
"""
from texlib import *

T = 3.0
N = 2048
SS = int(os.environ.get("DK_SS", "2"))
M = N * SS
TMM = T * 1000.0
PX = TMM / M                     # mm per working texel
CACHE = os.path.join(WORK, f"asphalt_stones_{M}.npz")
HRANGE = 0.008                   # metres covered by alpha 0..1


# ---------------------------------------------------------------- packing
@nb.njit(cache=True)
def _pack(radii, size, cell, k, tries, seed):
    np.random.seed(seed)
    ng = int(size / cell); cell = size / ng
    head = -np.ones((ng, ng), np.int32); nxt = -np.ones(len(radii), np.int32)
    cx = np.zeros(len(radii)); cy = np.zeros(len(radii)); rr = np.zeros(len(radii)); n = 0
    for q in range(len(radii)):
        r = radii[q]
        for t in range(tries):
            x = np.random.random() * size; y = np.random.random() * size
            gx = int(x / cell) % ng; gy = int(y / cell) % ng
            ok = True
            for oy in range(-1, 2):
                for ox in range(-1, 2):
                    j = head[(gy + oy) % ng, (gx + ox) % ng]
                    while j >= 0:
                        dx = abs(x - cx[j]); dy = abs(y - cy[j])
                        dx = min(dx, size - dx); dy = min(dy, size - dy)
                        s = (r + rr[j]) * k
                        if dx * dx + dy * dy < s * s:
                            ok = False
                            break
                        j = nxt[j]
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                cx[n] = x; cy[n] = y; rr[n] = r; nxt[n] = head[gy, gx]; head[gy, gx] = n; n += 1
                break
    return cx[:n], cy[:n], rr[:n]


@nb.njit(cache=True)
def _relax(cx, cy, rr, size, cell, k, iters):
    """Pushes overlapping stones apart so that gaps even out, the way rollers seat chips."""
    ng = int(size / cell); cell = size / ng; n = len(cx)
    nxt = np.empty(n, np.int32)
    for it in range(iters):
        head = -np.ones((ng, ng), np.int32)
        for i in range(n):
            gx = int(cx[i] / cell) % ng; gy = int(cy[i] / cell) % ng
            nxt[i] = head[gy, gx]; head[gy, gx] = i
        mx = np.zeros(n); my = np.zeros(n)
        for i in range(n):
            gx = int(cx[i] / cell) % ng; gy = int(cy[i] / cell) % ng
            for oy in range(-1, 2):
                for ox in range(-1, 2):
                    j = head[(gy + oy) % ng, (gx + ox) % ng]
                    while j >= 0:
                        if j > i:
                            dx = cx[i] - cx[j]; dy = cy[i] - cy[j]
                            if dx > size / 2: dx -= size
                            if dx < -size / 2: dx += size
                            if dy > size / 2: dy -= size
                            if dy < -size / 2: dy += size
                            d2 = dx * dx + dy * dy; s = (rr[i] + rr[j]) * k
                            if d2 < s * s and d2 > 1e-9:
                                d = math.sqrt(d2); p = 0.42 * (s - d) / d
                                wi = rr[j] / (rr[i] + rr[j])
                                mx[i] += dx * p * wi; my[i] += dy * p * wi
                                mx[j] -= dx * p * (1 - wi); my[j] -= dy * p * (1 - wi)
                        j = nxt[j]
        for i in range(n):
            cx[i] = (cx[i] + mx[i]) % size; cy[i] = (cy[i] + my[i]) % size
    return cx, cy


@nb.njit(cache=True)
def _spread(cx, cy, order, want, dmin, size):
    """Picks `want` stones that keep dmin from one another: salient chips must not clump, or the clump gives the tile away."""
    cell = dmin; ng = max(1, int(size / cell)); cell = size / ng
    head = -np.ones((ng, ng), np.int32); nxt = -np.ones(len(cx), np.int32); out = np.zeros(len(cx), np.bool_); n = 0
    for i in order:
        gx = int(cx[i] / cell) % ng; gy = int(cy[i] / cell) % ng; ok = True
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                j = head[(gy + oy) % ng, (gx + ox) % ng]
                while j >= 0:
                    dx = abs(cx[i] - cx[j]); dy = abs(cy[i] - cy[j]); dx = min(dx, size - dx); dy = min(dy, size - dy)
                    if dx * dx + dy * dy < dmin * dmin:
                        ok = False
                    j = nxt[j]
        if ok:
            out[i] = True; nxt[i] = head[gy, gx]; head[gy, gx] = i; n += 1
            if n >= want:
                break
    return out


# ---------------------------------------------------------------- rasterising convex stones
@nb.njit(parallel=True, fastmath=True, cache=True)
def _raster(M, px, cx, cy, rb, nk, ca, sa, dist, slope, top, wear, bstart, blist, bands, H, ID, KIND):
    """z = min(side planes, two top planes, wear plane); keeps the highest stone per texel."""
    bh = M // bands
    for b in nb.prange(bands):
        y0 = b * bh; y1 = y0 + bh
        for q in range(bstart[b], bstart[b + 1]):
            s = blist[q]
            x = cx[s] / px; y = cy[s] / px; r = rb[s] / px
            i0 = int(math.floor(x - r)); i1 = int(math.ceil(x + r)); j0 = int(math.floor(y - r)); j1 = int(math.ceil(y + r))
            for jj in range(j0, j1 + 1):
                j = jj % M
                if j < y0 or j >= y1:
                    continue
                dy = (jj + 0.5 - y) * px
                for ii in range(i0, i1 + 1):
                    dx = (ii + 0.5 - x) * px
                    i = ii % M
                    lim = H[j, i]
                    z = wear[s]; kd = 0
                    a = top[s, 0] + top[s, 1] * dx + top[s, 2] * dy
                    if a < z:
                        z = a; kd = 1
                    a = top[s, 3] + top[s, 4] * dx + top[s, 5] * dy
                    if a < z:
                        z = a; kd = 2
                    if z <= lim:
                        continue
                    for k in range(nk[s]):
                        a = slope[s, k] * (dist[s, k] - dx * ca[s, k] - dy * sa[s, k])
                        if a < z:
                            z = a; kd = 3 + k
                            if z <= lim:
                                break
                    if z > lim:
                        H[j, i] = z; ID[j, i] = s; KIND[j, i] = kd


def _bands(cy, rb, M, px, bands):
    """Which stones touch which horizontal band (with wrap)."""
    bh = M // bands * px
    lo = np.floor((cy - rb) / bh).astype(int) - 1; hi = np.floor((cy + rb) / bh).astype(int) + 1
    idx = []; ban = []
    span = (hi - lo).max() + 1
    for d in range(span):
        k = lo + d; ok = k <= hi
        idx.append(np.nonzero(ok)[0]); ban.append(np.mod(k[ok], bands))
    idx = np.concatenate(idx); ban = np.concatenate(ban)
    o = np.lexsort((idx, ban)); idx = idx[o]; ban = ban[o]
    keep = np.ones(len(idx), bool); keep[1:] = (idx[1:] != idx[:-1]) | (ban[1:] != ban[:-1])
    idx = idx[keep]; ban = ban[keep]
    start = np.searchsorted(ban, np.arange(bands + 1))
    return start.astype(np.int64), idx.astype(np.int64)


def make_stones(cx, cy, r, rng, peak, tilt=(0.02, 0.22), steep=(1.3, 3.8), wear=None, elong=1.55):
    """Random crushed solids around the given discs."""
    n = len(cx); K = 8
    nk = rng.integers(5, K + 1, n)
    th = rng.uniform(0, 2 * np.pi, n)
    asp = 1 + (elong - 1) * rng.random(n) ** 1.4
    a = r * np.sqrt(asp); b = r / np.sqrt(asp)
    k = np.arange(K)[None, :]
    phi = th[:, None] + (k + rng.uniform(-0.36, 0.36, (n, K))) * 2 * np.pi / nk[:, None]
    loc = phi - th[:, None]
    sup = np.sqrt((a[:, None] * np.cos(loc)) ** 2 + (b[:, None] * np.sin(loc)) ** 2)
    dist = sup * rng.uniform(0.80, 1.06, (n, K))
    slope = rng.uniform(steep[0], steep[1], (n, K))
    # one side in four is a long low facet: crushed stone breaks that way
    low = rng.random((n, K)) < 0.15
    slope[low] = rng.uniform(0.5, 1.0, low.sum())
    top = np.empty((n, 6))
    t1 = rng.uniform(*tilt, n); f1 = rng.uniform(0, 2 * np.pi, n)
    t2 = rng.uniform(0.10, 0.52, n); f2 = rng.uniform(0, 2 * np.pi, n)
    top[:, 0] = peak; top[:, 1] = t1 * np.cos(f1); top[:, 2] = t1 * np.sin(f1)
    off = rng.uniform(0.05, 0.75, n) * r
    top[:, 3] = peak + t2 * off; top[:, 4] = -t2 * np.cos(f2); top[:, 5] = -t2 * np.sin(f2)
    if wear is None:
        wear = np.full(n, 1e3)
    return dict(cx=cx, cy=cy, rb=a * 1.42, nk=nk.astype(np.int64), ca=np.cos(phi), sa=np.sin(phi), dist=dist, slope=slope, top=top, wear=wear)


def raster(st, H, ID, KIND, bands=64):
    bs, bl = _bands(st["cy"], st["rb"], M, PX, bands)
    _raster(M, PX, st["cx"], st["cy"], st["rb"], st["nk"], st["ca"], st["sa"], st["dist"], st["slope"], st["top"], st["wear"],
            bs, bl, bands, H, ID, KIND)


def stones():
    rng = np.random.default_rng(11)
    d = np.exp(rng.normal(math.log(8.0), 0.25, 400000)); d = d[(d > 4.4) & (d < 12.4)]
    area = np.cumsum(np.pi * (d / 2) ** 2)
    d = d[:np.searchsorted(area, 0.755 * TMM * TMM)]
    r = np.sort(d / 2)[::-1]
    cx, cy, rr = _pack(r, TMM, 12.6, 0.84, 260, 5)
    log(f"packed {len(cx)} of {len(r)} stones, disc coverage {np.pi * (rr ** 2).sum() / TMM ** 2:.3f}")
    cx, cy = _relax(cx, cy, rr, TMM, 12.6, 1.0, 40)
    n = len(cx)
    # how deep each chip sits: slow variation over a hand's width, the rest is chance
    lvl = noise(512, 21, 21); lvl2 = noise(512, 70, 22)
    gi = (np.clip((cy / TMM * 512).astype(int), 0, 511), np.clip((cx / TMM * 512).astype(int), 0, 511))
    sit = 0.30 * lvl[gi] + 0.24 * lvl2[gi]
    peak = rng.normal(2.45, 0.55, n) + sit + (rr - 4.0) * 0.14
    wear = 1.95 + rng.normal(0, 0.11, n) + 0.5 * sit
    st = make_stones(cx, cy, rr * 1.04, rng, peak, wear=wear)
    lost = _spread(cx, cy, np.random.default_rng(14).permutation(n), int(0.030 * n), 22.0, TMM)
    H = np.full((M, M), -9.0, np.float32); ID = np.full((M, M), -1, np.int32); KIND = np.zeros((M, M), np.uint8)
    sub = lambda s, m: {k: v[m] for k, v in s.items()}
    st["wear"][lost] = -20.0                                  # keeps ids aligned: a missing chip has no volume
    raster(st, H, ID, KIND)
    # prints of the missing chips
    rng2 = np.random.default_rng(12)
    ps = make_stones(cx[lost], cy[lost], rr[lost] * 1.0, rng2, rng2.uniform(1.0, 2.3, lost.sum()), steep=(1.0, 2.2))
    P = np.zeros((M, M), np.float32); PI = np.full((M, M), -1, np.int32); PK = np.zeros((M, M), np.uint8)
    raster(ps, P, PI, PK)
    # grit between the chips
    rng3 = np.random.default_rng(13); g = 330000
    gr = np.clip(np.exp(rng3.normal(math.log(1.05), 0.33, g)), 0.6, 2.0)
    gs = make_stones(rng3.uniform(0, TMM, g), rng3.uniform(0, TMM, g), gr, rng3, rng3.normal(0.55, 0.32, g), tilt=(0.05, 0.5), steep=(0.8, 2.2))
    GH = np.full((M, M), -9.0, np.float32); GI = np.full((M, M), -1, np.int32); GK = np.zeros((M, M), np.uint8)
    raster(gs, GH, GI, GK)
    np.savez(CACHE, H=H, ID=ID, KIND=KIND, P=P, GH=GH, GI=GI, GK=GK, r=rr, lost=lost, cx=cx, cy=cy)
    log("stones", n, "lost", int(lost.sum()), "footprint", float((H > 0).mean()), "grit", float((GH > 0.1).mean()))


# ---------------------------------------------------------------- hairline cracks
@nb.njit(fastmath=True, cache=True)
def _draw(cov, x0, y0, x1, y1, w0, w1, a0, a1):
    """Capsule lines (texel units), coverage with one texel of anti-aliasing, keeps the maximum."""
    M = cov.shape[0]
    for q in range(len(x0)):
        dx = x1[q] - x0[q]; dy = y1[q] - y0[q]; l2 = dx * dx + dy * dy + 1e-9
        r = max(w0[q], w1[q]) * 0.5 + 1.5
        for jj in range(int(math.floor(min(y0[q], y1[q]) - r)), int(math.ceil(max(y0[q], y1[q]) + r)) + 1):
            for ii in range(int(math.floor(min(x0[q], x1[q]) - r)), int(math.ceil(max(x0[q], x1[q]) + r)) + 1):
                px = ii + 0.5 - x0[q]; py = jj + 0.5 - y0[q]
                t = min(max((px * dx + py * dy) / l2, 0.0), 1.0)
                d = math.sqrt((px - dx * t) ** 2 + (py - dy * t) ** 2)
                w = w0[q] + (w1[q] - w0[q]) * t; a = a0[q] + (a1[q] - a0[q]) * t
                c = min(max(w * 0.5 - d + 0.5, 0.0), 1.0) * min(w, 1.0) * a
                j = jj % M; i = ii % M
                if c > cov[j, i]:
                    cov[j, i] = c


def hairlines(stone_mask, seed=31, count=64):
    """Least-cost paths through the binder: cracks go round the chips, now and then across a small one."""
    from skimage.graph import route_through_array
    rng = np.random.default_rng(seed)
    f = M // N
    cost = 1.0 + 9.0 * down(stone_mask.astype(np.float32), f) + 1.4 * np.abs(noise(N, 420, 41)) + 3.0 * np.clip(noise(N, 60, 42), 0, 1)
    cov = np.zeros((M, M), np.float32)
    pts = []
    def far(p):
        return all(np.hypot((p[0] - q[0] + 0.5) % 1 - 0.5, (p[1] - q[1] + 0.5) % 1 - 0.5) > 0.085 for q in pts)
    segs = 0
    for c in range(count):
        for _ in range(60):
            p = rng.random(2)
            if far(p):
                break
        pts.append(p)
        lens = rng.uniform(0.10, 0.34)                                   # metres
        ang = rng.choice([math.pi / 2, 0.0], p=[0.65, 0.35]) + rng.normal(0, 0.38)
        def path(start, ang, lens):
            d = np.array([math.sin(ang), math.cos(ang)]) * lens / T * N   # row, col
            a = np.floor(start).astype(int); b = np.floor(start + d).astype(int)
            pad = 40
            lo = np.minimum(a, b) - pad; hi = np.maximum(a, b) + pad
            win = cost[np.ix_(np.arange(lo[0], hi[0]) % N, np.arange(lo[1], hi[1]) % N)]
            idx, _ = route_through_array(win, tuple(a - lo), tuple(b - lo), fully_connected=True, geometric=True)
            q = np.array(idx, float) + lo + 0.5
            q = ndi.gaussian_filter1d(q, 1.1, axis=0, mode="nearest") + rng.normal(0, 0.12, q.shape)
            return q * f
        main = path(p * N, ang, lens)
        lines = [(main, rng.uniform(0.75, 1.25))]
        if rng.random() < 0.55 and len(main) > 60:
            k = rng.integers(len(main) // 4, 3 * len(main) // 4)
            lines.append((path(main[k] / f, ang + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2), lens * rng.uniform(0.25, 0.55)), rng.uniform(0.5, 0.8)))
        for q, w in lines:
            t = np.linspace(0, 1, len(q)); fade = np.minimum(1, np.minimum(t, 1 - t) * 6) ** 0.7
            wd = w / PX * (0.65 + 0.5 * np.abs(ndi.gaussian_filter1d(rng.normal(0, 1, len(q)), 3) * 2.4)) * (0.35 + 0.65 * fade)
            al = fade * np.clip(0.75 + 0.5 * ndi.gaussian_filter1d(rng.normal(0, 1, len(q)), 5) * 3, 0.15, 1)
            _draw(cov, q[:-1, 1], q[:-1, 0], q[1:, 1], q[1:, 0], wd[:-1], wd[1:], al[:-1], al[1:]); segs += len(q)
    log("hairlines", count, "segments", segs)
    return cov


# ---------------------------------------------------------------- surface
KINDS = [  # share, sRGB, brightness spread, speckle
    (0.34, (119, 116, 110), 0.17, 0.7),    # greywacke
    (0.19, (101, 101, 99), 0.15, 0.5),     # blue-grey basalt
    (0.12, (82, 80, 77), 0.12, 0.4),       # dark basalt
    (0.22, (136, 124, 106), 0.15, 0.7),    # tan chert and sandstone
    (0.09, (152, 147, 137), 0.10, 0.9),    # pale granite
    (0.04, (114, 112, 99), 0.12, 0.6),     # greenish
    (0.0, (196, 191, 180), 0.06, 0.5),     # quartz, placed with a minimum spacing
    (0.0, (133, 104, 82), 0.12, 0.6),      # rust, same
]


def surface():
    z = np.load(CACHE)
    H, ID, KIND, P, GH, GI = (z[k] for k in ("H", "ID", "KIND", "P", "GH", "GI"))
    r, lost = z["r"], z["lost"]; ns = len(r)
    rng = np.random.default_rng(77)

    # binder level: undulating, rides up the chips, sags in wide gaps
    foot = H > 0.0
    gap = edt_wrap(~foot, 48) * PX
    big = noise(M, 38, 51); mid = fbm(M, 170, 3, 0.55, 52)
    fine = fbm(M, 900, 2, 0.8, 54)
    flush = noise(M, 17, 55)
    B = 0.24 * big + 0.26 * flush + 0.20 * mid + 0.10 * fine + 0.62 * np.exp(-gap / 0.75) - 0.40 * (1 - np.exp(-gap / 2.6))
    white = np.random.default_rng(5).standard_normal((M, M), np.float32)
    B += 0.075 * white
    grit = GH + 0.55 * B
    Bg = np.maximum(B, grit); isgrit = (grit > B + 0.05)
    pit = P * smooth(0.0, 0.5, P)
    Bp = Bg - pit
    isgrit &= pit < 0.3
    Z = np.maximum(H, Bp); chip = H > Bp
    above = np.clip(Z - B, 0, 9)
    log("binder", "chips visible", float(chip.mean()), "grit", float((isgrit & ~chip).mean()), "pits", float(((pit > 0.3) & ~chip).mean()))

    crack = hairlines(foot)
    Z = Z - 1.5 * crack

    shape = ndi.gaussian_filter(Z.astype(np.float32), 0.8 * SS / 2, mode="wrap")        # the height channel keeps form, not grain
    # rough break texture on natural facets, next to none on the polished tops
    worn = chip & (KIND == 0)
    grain = 0.055 * white + 0.05 * fine
    Z = Z + np.where(chip, np.where(worn, 0.25, 1.0), 0.0) * grain
    Z = ndi.gaussian_filter(Z.astype(np.float32), 0.42 / PX * 0.73, mode="wrap")

    # ------------------------------------------------ colour, linear
    share = np.array([k[0] for k in KINDS]); cls = rng.choice(len(KINDS), ns, p=share / share.sum())
    cls[_spread(z["cx"], z["cy"], np.random.default_rng(15).permutation(ns), int(0.026 * ns), 27.0, TMM)] = 6
    cls[_spread(z["cx"], z["cy"], np.random.default_rng(16).permutation(ns), int(0.034 * ns), 23.0, TMM)] = 7
    base = np.stack([rgb8(*k[1]) for k in KINDS])[cls]
    br = np.exp(rng.normal(0, 1, ns) * np.array([k[2] for k in KINDS])[cls])
    warm = rng.normal(0, 0.035, ns)                                       # hue drifts between cool and warm only
    base = base * br[:, None] * np.exp(warm[:, None] * np.array([1.0, 0.1, -1.0]))
    speck = np.array([k[3] for k in KINDS])[cls] * rng.uniform(0.3, 1.5, ns)
    film = np.where(rng.random(ns) < 0.14, rng.uniform(0.25, 0.8, ns), rng.uniform(0.0, 0.14, ns))      # bitumen left on top
    skirt = rng.uniform(0.35, 1.0, ns)
    rs = np.where(np.isin(cls, (1, 2)), rng.uniform(0.37, 0.50, ns), rng.uniform(0.40, 0.58, ns))       # polished top
    rf = np.clip(rs + rng.uniform(0.10, 0.22, ns), 0, 0.76)                                            # broken facet

    binder = rgb8(63, 60, 56); dust = rgb8(118, 106, 90); fresh = rgb8(45, 43, 41); traffic = rgb8(108, 105, 100)
    nmid = fbm(M, 120, 3, 0.6, 61)
    dusty = np.clip(0.20 + 0.22 * nmid - 0.10 * mid + 0.05 * white, 0, 0.7)
    col = binder[None, None] * np.exp(0.10 * fine + 0.09 * white + 0.10 * nmid)[..., None]
    col = mix(col, dust[None, None], (dusty * np.exp(-np.maximum(B + 0.2, 0) * 1.2))[..., None])
    rough = 0.76 + 0.05 * nmid + 0.02 * white
    # grit takes stone colours, half covered
    gn = int(GI.max()) + 1
    gcls = rng.choice(len(KINDS), gn, p=share / share.sum())
    gcol = np.stack([rgb8(*k[1]) for k in KINDS])[gcls] * np.exp(rng.normal(-0.10, 0.2, gn))[:, None]
    gm = np.where(isgrit, 0.62, 0.0)[..., None]
    col = mix(col, gcol[np.maximum(GI, 0)], gm); rough = np.where(isgrit, 0.70, rough)
    # prints: bitumen that was covered until lately
    pm = smooth(0.25, 0.9, pit) * ~chip
    col = mix(col, mix(fresh, dust, 0.12)[None, None], (0.75 * pm)[..., None]); rough = mix(rough, 0.66, pm)

    i = np.maximum(ID, 0)
    # small tone step per facet: broken faces weather differently
    fh = (_facet(ID, KIND) - 0.5)
    c = base[i] * np.exp(0.16 * fh + speck[i] * (0.10 * white + 0.10 * fine))[..., None]
    c = np.where(worn[..., None], mix(c, traffic[None, None], 0.20), c)
    coat = np.clip(film[i] * (0.75 + 0.5 * nmid) + skirt[i] * (1 - smooth(0.25, 1.35, above)), 0, 0.92)
    c = mix(c, binder[None, None] * 0.95, coat[..., None])
    rr = np.where(worn, rs[i], rf[i]) + 0.02 * white
    rr = mix(rr, 0.74, coat * 0.7)
    col = np.where(chip[..., None], c, col); rough = np.where(chip, rr, rough)
    log("colour")

    # streaks along the road, oil, cracks
    st = 0.8 * noise(M, (38, 1), 70) + 0.8 * noise(M, (74, 2), 71) + 0.6 * noise(M, (170, 5), 72)
    col *= np.exp(0.060 * st)[..., None]; rough = rough - 0.030 * st
    oil = np.zeros((M, M), np.float32)
    o = np.random.default_rng(9); ou, ov = grid(M)
    for _ in range(34):
        q = o.random(2); rad = o.uniform(0.006, 0.017) / T
        w = int(rad * 3 * M); cx, cy = int(q[0] * M), int(q[1] * M)
        jj = np.arange(cy - w, cy + w); ii = np.arange(cx - w, cx + w)
        y, x = np.meshgrid(jj - cy, ii - cx, indexing="ij")
        ix = np.ix_(jj % M, ii % M)
        d = np.hypot(x, y) / (rad * M) + 0.30 * mid[ix] + 0.25 * nmid[ix]
        oil[ix] = np.maximum(oil[ix], (1 - smooth(0.55, 1.35, d)) * o.uniform(0.35, 1.0))
    col *= (1 - 0.17 * oil)[..., None]; rough -= 0.07 * oil
    ck = np.clip(crack, 0, 1)
    col = mix(col, rgb8(40, 37, 34)[None, None], (0.72 * ck)[..., None]); rough = mix(rough, 0.85, 0.6 * ck)
    return Z / 1000.0, shape / 1000.0, col.astype(np.float32), np.clip(rough, 0.34, 0.92).astype(np.float32)


@nb.njit(parallel=True, cache=True)
def _facet(ID, KIND):
    out = np.empty(ID.shape, np.float32)
    for j in nb.prange(ID.shape[0]):
        for i in range(ID.shape[1]):
            h = np.uint32(ID[j, i] * 16 + KIND[j, i]) * np.uint32(2654435761)
            h = (h ^ (h >> np.uint32(15))) * np.uint32(2246822519)
            out[j, i] = ((h ^ (h >> np.uint32(13))) & np.uint32(0xFFFF)) / 65535.0
    return out


SLOPE_LIMIT = 1.15


def finish(Z, shape, col, rough):
    """Down to 2048 with filtered slopes, roughness widened by the slopes a texel cannot show, no slow blotches."""
    px = T / M
    sx, su = slopes(Z, px)
    sx, su = soft_limit(sx, su, SLOPE_LIMIT)
    a2 = rough ** 4
    mx, mu = down(sx, SS), down(su, SS)
    var = down(sx * sx + su * su, SS) - mx * mx - mu * mu
    R = np.clip(down(a2, SS) + 0.35 * np.maximum(var, 0), 0, 1) ** 0.25
    c = down(col, SS); h = down(shape, SS)
    c = flatten_color(c, 0.42, T, keep=0.10)
    R = np.clip(highpass_gain(R, 0.42, T, keep=0.12), 0.34, 0.95)
    h = highpass_gain(h, 0.60, T, keep=0.05)
    c = match_mean(c, (98, 96, 92))
    return h, c, mx, mu, R


def build():
    Z, shape, col, rough = surface()
    h, c, sx, su, R = finish(Z, shape, col, rough)
    np.savez(os.path.join(WORK, "asphalt_hi.npz"), Z=Z[:1400, :1400].astype(np.float32), col=col[:1400, :1400], rough=rough[:1400, :1400])
    save_set("asphalt", T, c, h, sx, su, R, HRANGE, quality=80, levels=42, nq=78)


if __name__ == "__main__":
    for a in sys.argv[1:] or ["stones", "build"]:
        {"stones": stones, "build": build}[a]()
