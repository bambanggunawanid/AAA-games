"""Atlas, procedural painting, occlusion bake and GLB writer for the Duskline vehicles.

Every texel of an atlas knows its place on the car (position, normal, chart coordinates), so dust, spray, wood grain and
wear are painted in car space and run across panel gaps without a seam.  Three materials per vehicle:

  <name>_paint  body colour: base (alpha = tint mask), ORM
  <name>_trim   everything else that is opaque: base, normal, ORM
  <name>_glass  windows and lamp covers: base with opacity
"""
from vehicles_parts import *
import json, struct
from scipy import ndimage as ndi

LUM = np.array([.2126, .7152, .0722])
F32 = np.float32


def lin(r, g=None, b=None):
    """sRGB 0..255 -> linear."""
    c = np.array([r, g, b] if g is not None else [r, r, r], float) / 255
    return to_linear(c)


DUST, MUD, RUST = lin(172, 154, 128), lin(104, 88, 70), lin(112, 66, 40)


# ------------------------------------------------------------------------------------------------ atlas
def is_sw(k):
    return k[1].startswith("sw:")


def boxes(car):
    """uv bounding box per chart for one level."""
    b = {}
    for p in car.parts:
        k = (p.slot, p.chart); lo, hi = p.geo.uv.min(0), p.geo.uv.max(0)
        if k in b:
            b[k][0] = np.minimum(b[k][0], lo); b[k][1] = np.maximum(b[k][1], hi)
        else:
            b[k] = [lo, hi]
    return b


def skyline(items, W):
    """Bottom-left packing.  items: (key, w, h) in px; returns positions or None when they do not fit into W x W."""
    sky = [(0, 0, W)]; out = {}
    for k, w, h in items:
        best = None
        for i in range(len(sky)):
            x = sky[i][0]
            if x + w > W:
                break
            y, j, left = 0, i, w
            while left > 0:
                y = max(y, sky[j][1]); left -= sky[j][2] - (x - sky[j][0] if j == i else 0); j += 1
            if y + h <= W and (best is None or (y + h, x) < best[:2]):
                best = (y + h, x, y)
        if best is None:
            return None
        top, x, y = best; out[k] = (x, y); new = []
        for sx, sy, sw_ in sky:
            if sx + sw_ <= x or sx >= x + w:
                new.append((sx, sy, sw_)); continue
            if sx < x:
                new.append((sx, sy, x - sx))
            if sx + sw_ > x + w:
                new.append((x + w, sy, sx + sw_ - x - w))
        new.append((x, top, w)); new.sort(); sky = [new[0]]
        for s in new[1:]:
            if s[1] == sky[-1][1]:
                sky[-1] = (sky[-1][0], s[1], sky[-1][2] + s[2])
            else:
                sky.append(s)
    return out


class Atlas:
    """Places charts of one material.  Coordinates are kept for a 2048 sheet, whatever size is painted."""
    def __init__(s, slot, cars, W=2048, pad=5, swpx=44):
        s.slot, s.W, s.pad = slot, W, pad; b = {}; d = {}
        for car in cars:
            for k, (lo, hi) in boxes(car).items():
                if k[0] == slot:
                    b[k] = [np.minimum(b[k][0], lo), np.maximum(b[k][1], hi)] if k in b else [lo, hi]
            for p in car.parts:
                if p.slot == slot:
                    d[(p.slot, p.chart)] = p.dens
        s.sw = swpx; s.rect = {}; lo_, hi_ = 40.0, 4000.0
        size = {k: np.maximum(b[k][1] - b[k][0], .004) * d[k] for k in b if not is_sw(k)}

        def attempt(ppm):
            it = []
            for k in b:
                w, h = (swpx, swpx) if is_sw(k) else np.ceil(size[k] * ppm).astype(int) + 2 * pad
                r = (not is_sw(k)) and h > w
                it.append((k, int(h if r else w), int(w if r else h), r))
            it.sort(key=lambda t: (-t[2], -t[1])); pos = skyline([(k, w, h) for k, w, h, r in it], W)
            return None if pos is None else {k: NS(x=pos[k][0], y=pos[k][1], w=w, h=h, r=r, sw=is_sw(k), ppm=ppm * d[k]) for k, w, h, r in it}
        for _ in range(16):
            m = .5 * (lo_ + hi_); a = attempt(m)
            if a is None:
                hi_ = m
            else:
                lo_, s.rect = m, a
        s.ppm = lo_; used = sum(r.w * r.h for r in s.rect.values()) / W ** 2
        log(f"atlas {slot}: {len(s.rect)} charts, {lo_:.0f} px/m, {used * 100:.0f}% used")

    def place(s, part, box):
        """Atlas uv (0..1, v down) for a part whose chart has this bounding box."""
        r = s.rect[(part.slot, part.chart)]; uv = part.geo.uv
        if r.sw:
            lo, hi = uv.min(0), uv.max(0); t = (uv - lo) / np.maximum(hi - lo, 1e-6); m = 12; return (np.stack([r.x + m + t[:, 0] * (r.w - 2 * m), r.y + m + t[:, 1] * (r.h - 2 * m)], 1)) / s.W
        lo, hi = box; t = np.clip((uv - lo) / np.maximum(hi - lo, 1e-6), 0, 1); w, h = r.w - 2 * s.pad, r.h - 2 * s.pad
        if r.r:
            return np.stack([r.x + s.pad + t[:, 1] * w, r.y + s.pad + t[:, 0] * h], 1) / s.W
        return np.stack([r.x + s.pad + t[:, 0] * w, r.y + s.pad + t[:, 1] * h], 1) / s.W


# ------------------------------------------------------------------------------------------------ rasteriser
def raster(tri2, attrs, W, grow=.75):
    """tri2 (m,3,2) in texels, attrs (m,3,k) -> index map and interpolated attributes, slightly conservative at the borders."""
    m = len(tri2); k = attrs.shape[2]; buf = np.zeros((W * W, k), F32); hit = np.zeros(W * W, bool)
    lo = np.floor(tri2.min(1) - grow).astype(int); hi = np.ceil(tri2.max(1) + grow).astype(int); ext = (hi - lo).max(1) + 1
    a, b, c = tri2[:, 0], tri2[:, 1], tri2[:, 2]; ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = np.abs(ar) > 1e-9; ha = np.abs(ar)[:, None] / np.maximum(np.stack([np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(b - a, axis=1)], 1), 1e-9)
    for passn in (0, 1):                                    # borders first, then exact interiors on top
        eps = grow if passn == 0 else 1e-4
        done = np.zeros(m, bool)
        for sz in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            sel = np.where(good & ~done & (ext <= sz))[0]; done[sel] = True
            if not len(sel):
                continue
            g = np.arange(sz); gx, gy = np.meshgrid(g, g, indexing="xy"); gx, gy = gx.ravel(), gy.ravel(); step = max(1, 3000000 // (sz * sz))
            for i in range(0, len(sel), step):
                t = sel[i:i + step]; x = lo[t, 0:1] + gx[None]; y = lo[t, 1:2] + gy[None]; px, py = x + .5, y + .5
                w0 = ((b[t, 0:1] - px) * (c[t, 1:2] - py) - (b[t, 1:2] - py) * (c[t, 0:1] - px)) / ar[t, None]
                w1 = ((c[t, 0:1] - px) * (a[t, 1:2] - py) - (c[t, 1:2] - py) * (a[t, 0:1] - px)) / ar[t, None]; w2 = 1 - w0 - w1
                ok = (w0 * ha[t, 0:1] >= -eps) & (w1 * ha[t, 1:2] >= -eps) & (w2 * ha[t, 2:3] >= -eps) & (x >= 0) & (y >= 0) & (x < W) & (y < W)
                ti, gi = np.where(ok); q = y[ti, gi] * W + x[ti, gi]; tt = t[ti]
                buf[q] = (attrs[tt, 0] * w0[ti, gi, None] + attrs[tt, 1] * w1[ti, gi, None] + attrs[tt, 2] * w2[ti, gi, None]).astype(F32); hit[q] = True
    return buf, hit


# ------------------------------------------------------------------------------------------------ noise
class Noise:
    """Tiling noise sheets, sampled in metres."""
    def __init__(s, size=1024):
        p = os.path.join(WORK, f"noise_{size}.npz")
        if os.path.exists(p):
            z = np.load(p); s.t = {k: z[k] for k in z.files}; return
        def unit(a):
            lo, hi = np.percentile(a, (1, 99)); return np.clip((a - lo) / (hi - lo), 0, 1).astype(F32)
        s.t = dict(cloud=unit(tile(fbm3, size, 6, octaves=6, gain=.52, seed=11)), grit=unit(tile(fbm3, size, 48, octaves=4, gain=.6, seed=12)),
                   ridge=unit(tile(ridged3, size, 8, octaves=5, seed=13)), line=unit(ndi.gaussian_filter1d(np.random.default_rng(5).normal(size=(size, size)), 26, axis=1, mode="wrap")),
                   blot=unit(tile(fbm3, size, 14, octaves=3, gain=.45, seed=14)))
        np.savez_compressed(p, **s.t)

    def __call__(s, name, u, v):
        t = s.t[name]; n = t.shape[0]
        return ndi.map_coordinates(t, [np.asarray(v, F32) * n, np.asarray(u, F32) * n], order=1, mode="grid-wrap", prefilter=False)


def h01(i, j, seed):
    """Integer hash to 0..1."""
    n = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1274126177) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff; n = ((n ^ (n >> 16)) * 2246822519) & 0xffffffff
    return ((n ^ (n >> 15)) & 0xffffff) / float(0xffffff)


def dots(u, v, cell, seed, rmin, rmax, prob, stretch=1.0, soft=.3):
    """Scattered spots with random size: chips, bugs, rust, dried drops.  Returns (mask, random id per spot)."""
    gu, gv = np.floor(u / cell), np.floor(v / cell); m = np.zeros(len(u), F32); rid = np.zeros(len(u), F32)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = gu + di, gv + dj; on = h01(i, j, seed + 3) < prob
            if not on.any():
                continue
            r = rmin + (rmax - rmin) * h01(i, j, seed + 2) ** 2; dx = u - (i + h01(i, j, seed)) * cell; dy = (v - (j + h01(i, j, seed + 1)) * cell) / stretch
            q = np.where(on, np.clip((1 + soft - np.hypot(dx, dy) / r) / (2 * soft), 0, 1), 0); k = q > m; m = np.where(k, q, m); rid = np.where(k, h01(i, j, seed + 7), rid)
    return m, rid


class Ctx:
    """Texels of one chart or one kind of surface: position P, normal N, chart coordinates uv (metres), edge distance."""
    def __init__(s, P, N, uv, edge, noise, cfg, parts, ppm):
        s.P, s.N, s.uv, s.edge, s.noise, s.cfg, s.parts, s.ppm = P, N, uv, edge, noise, cfg, parts, ppm; s.n = len(P)
        s.x, s.y, s.z = P[:, 0], P[:, 1], P[:, 2]

    def tri(s, name, k, kz=None, seed=0.0):
        """Triplanar sample, k tiles per metre."""
        kz = k if kz is None else kz; w = np.abs(s.N) ** 4; w /= w.sum(1, keepdims=True); o = np.zeros(s.n, F32)
        for ax, (a, b, ka, kb) in enumerate(((1, 2, k, kz), (0, 2, k, kz), (0, 1, k, k))):
            m = w[:, ax] > .02
            if m.any():
                o[m] += w[m, ax] * s.noise(name, s.P[m, a] * ka + seed, s.P[m, b] * kb + seed * 1.7)
        return o / np.maximum((w * (w > .02)).sum(1), 1e-6)

    def uvn(s, name, ku, kv=None, seed=0.0):
        return s.noise(name, s.uv[:, 0] * ku + seed, s.uv[:, 1] * (ku if kv is None else kv) + seed * 1.7)

    def full(s, v):
        return np.repeat(np.asarray(v, float)[None], s.n, 0) if np.ndim(v) else np.full(s.n, float(v))


def lerp(a, b, t):
    t = np.asarray(t); t = t[:, None] if np.ndim(a) == 2 or np.ndim(b) == 2 else t
    return a * (1 - t) + b * t


# ------------------------------------------------------------------------------------------------ dirt shared by all outside surfaces
def grime(c, amount=1.0):
    """Coverage 0..1 of road dust: sills, spray behind the wheels, wake at the back, film on whatever faces up."""
    g = c.cfg; big, mid, fine = c.tri("cloud", .55), c.tri("cloud", 2.3, seed=.3), c.tri("grit", 1.4, seed=.6)
    z = c.z; streak = c.noise("line", c.z * .35 + .2, (c.y + c.x) * 1.6)
    d = .60 * sstep(g.dust_top, .22, z + (big - .5) * .34) * (.40 + .75 * mid) * (.75 + .5 * fine)
    for ay, az, ar in g.arch:
        b = c.y - ay; back = np.exp(-np.maximum(b - ar * .8, 0) / .55) * sstep(-.05, ar * .7, b); low = sstep(az + ar * 1.25, az - .05, z + (mid - .5) * .22)
        d = np.maximum(d, back * low * (.38 + .55 * mid) * (.70 + .5 * fine))
        rim = np.exp(-np.abs(np.hypot((c.y - ay) / ar, (z - az) / (ar * .95)) - 1.0) / .05); d = np.maximum(d, rim * (.25 + .35 * mid) * sstep(az + ar * 1.3, az, z))
    up = np.clip(c.N[:, 2], 0, 1); d = d + up ** 2 * (.05 + .16 * mid) * (.6 + .6 * fine)
    d = d + g.wake * sstep(g.y1 - .35, g.y1, c.y) * (.35 + .65 * mid) * sstep(1.2, .5, z)
    d = d * (.72 + .5 * streak) + np.exp(-c.edge / .007) * .16
    return np.clip(d * amount, 0, .92)


def nose(c, scale=1.0):
    """Bugs and stone chips where the air hits the car.  Returns (bug mask, colour, chip mask)."""
    g = c.cfg; f = sstep(.05, .45, -c.N[:, 1]) * sstep(g.y0 + 1.6, g.y0 + .1, c.y); u, v = c.x, c.z * .8 + c.y * .6
    b1, r1 = dots(u, v, .075, 21, .0016, .0056, .60, 1.5); b2, r2 = dots(u, v, .034, 22, .0009, .0022, .55); b = np.maximum(b1, b2 * .8) * sstep(.10, .5, f)
    col = lerp(np.repeat(lin(58, 48, 36)[None], c.n, 0), np.repeat(lin(196, 178, 128)[None], c.n, 0), (np.where(b1 > b2, r1, r2) > .62) * 1.0)
    ch, _ = dots(u, v, .042, 31, .0008, .0022, .5 * scale, 1.0, .2); return b * .85, col, ch * f


# ------------------------------------------------------------------------------------------------ body colour
def p_paint(c):
    g = c.cfg; d = grime(c); big, mid, fine = c.tri("cloud", .7, seed=.1), c.tri("cloud", 3.1, seed=.7), c.tri("grit", 2.2)
    up = np.clip(c.N[:, 2], 0, 1); high = sstep(1.05, 1.35, c.z) * up
    base = np.repeat(lin(236, 235, 232)[None], c.n, 0) * (.965 + .05 * big + .02 * (fine - .5))[:, None]
    fade = up ** 3 * (.10 + .10 * mid) + high * (.10 + .16 * mid); spot, _ = dots(c.x, c.y, .030, 41, .002, .007, .55); ring = np.clip(spot * (1 - spot) * 4, 0, 1) * up ** 4
    cover = np.clip(1 - (1 - d) * (1 - fade) * (1 - .13 * ring), 0, .95); film = lerp(np.repeat(lin(214, 210, 202)[None], c.n, 0), np.repeat(DUST[None], c.n, 0), np.clip(d / np.maximum(d + fade + .1 * ring, 1e-4), 0, 1))
    if g.two is not None:
        t, col = g.two(c); keep = 1 - t
        body = lerp(base, col * (.96 + .06 * big)[:, None], t)
    else:
        keep = np.ones(c.n); body = base
    if getattr(g, "decal", None) is not None:
        t, col = g.decal(c); body = lerp(body, col, t); keep = keep * (1 - t)
    b, bc, chip = nose(c); body = lerp(body, np.repeat(lin(92, 86, 80)[None], c.n, 0), chip); keep = keep * (1 - chip)
    seam = 1 - .30 * np.exp(-c.edge / .0035)
    B = lerp(body, film, cover); B = lerp(B, bc, b); A = keep * (1 - b) * (body @ LUM) * (1 - cover) / np.maximum(B @ LUM, 1e-4)
    rough = .17 + .06 * mid + .10 * np.clip(fade * 2.2, 0, 1) + .58 * np.clip(d * 1.25, 0, 1) + .25 * ring * .4; rough = np.maximum(rough, b * .6)
    return dict(base=B * seam[:, None], a=np.clip(A, 0, 1), rough=rough, metal=c.full(0.0))


def wood(c, along, across, dark=(74, 46, 28), light=(146, 101, 63), scale=1.0):
    """Sun-bleached walnut print: growth rings, streaks, pores.  along / across in metres."""
    n = c.noise; w = (n("cloud", along * .30, across * 1.1) - .5) * .20 + (n("cloud", along * .9 + .4, across * 3.2) - .5) * .045
    r = (across + w) * 21 * scale; saw = r - np.floor(r); ring = np.clip(saw * 1.12, 0, 1) ** 2.4 * (1 - sstep(.90, 1.0, saw)); id_ = h01(np.floor(r), np.zeros(c.n), 5)
    streak = n("line", along * .50, across * 3.1); pore = np.clip((n("line", along * 3.1, across * 9.0) - .66) * 3.2, 0, 1); cloud = n("cloud", along * .8, across * 2.0)
    v = np.clip(.58 - .42 * ring + .30 * (streak - .5) + .22 * (id_ - .5) + .20 * (cloud - .5), 0, 1)
    return lerp(np.repeat(lin(*dark)[None], c.n, 0), np.repeat(lin(*light)[None], c.n, 0), v) * (1 - .42 * pore * (.4 + .6 * ring))[:, None], v


def p_wood(c):
    rear = np.abs(c.N[:, 1]) > .7; al = np.where(rear, c.x, c.y); col, v = wood(c, al, c.z); d = grime(c) * .9; mid = c.tri("cloud", 1.7, seed=.2); fade = sstep(.45, .85, c.z) * (.10 + .12 * mid)
    col = lerp(col, np.repeat(lin(186, 156, 120)[None], c.n, 0), fade); scr = np.clip((c.noise("line", al * .22 + .1, c.z * 1.5 + .37) - .93) * 14, 0, 1) * (c.tri("cloud", 4.0) > .55)
    col = lerp(col, np.repeat(lin(190, 168, 140)[None], c.n, 0), scr * .35); B = lerp(col, np.repeat(DUST[None], c.n, 0), d)
    return dict(base=B * (1 - .25 * np.exp(-c.edge / .003))[:, None], a=c.full(0.0), rough=.30 + .10 * (1 - v) + .10 * mid + .45 * d + .15 * scr, metal=c.full(0.0))


# ------------------------------------------------------------------------------------------------ trim
def flat(rgb, rough, metal=0.0, dust=0.0, var=.12, h=None):
    """Plain material with some life in it."""
    col = lin(*rgb) if len(rgb) == 3 else lin(rgb[0])

    def f(c):
        m = c.uvn("cloud", 3.0) if c.sw else c.tri("cloud", 2.5); g = c.uvn("grit", 2.0) if c.sw else c.tri("grit", 2.0); d = np.clip(dust * (.4 + 1.1 * m) * (.7 + .6 * g), 0, .9)
        if dust and not c.sw:
            d = np.clip(d + grime(c) * .8, 0, .9)
        B = lerp(np.repeat(col[None], c.n, 0) * (1 + var * (m - .5) * 2)[:, None], np.repeat(DUST[None], c.n, 0), d)
        return dict(base=B, rough=np.clip(rough + .12 * (g - .5) + .5 * d, .05, 1), metal=np.clip(metal * (1 - d * 1.3), 0, 1))
    return f


def p_chrome(c):
    m, g = (c.uvn("cloud", 2.0), c.uvn("grit", 2.0)) if c.sw else (c.tri("cloud", 2.0), c.tri("grit", 2.0))
    d = np.full(c.n, .06) + .06 * m if c.sw else grime(c) * .75; B = np.repeat(lin(214, 214, 213)[None], c.n, 0) * (.95 + .08 * m)[:, None]; r = .085 + .10 * m * g; me = c.full(1.0)
    if not c.sw:
        u, v = c.uv[:, 0], c.uv[:, 1]; ru, _ = dots(u, v, .050, 61, .0008, .0034, .40); halo, _ = dots(u, v, .050, 61, .003, .010, .40, 1.0, .8); low = sstep(.62, .40, c.z)
        k = np.clip(ru * (.35 + low) + halo * .28 * low, 0, 1); B = lerp(B, np.repeat(RUST[None], c.n, 0), k); r = r + .55 * k; me = me * (1 - k); b, bc, _ = nose(c); B = lerp(B, bc, b); r = np.maximum(r, b * .6); me = me * (1 - b)
    B = lerp(B, np.repeat(DUST[None], c.n, 0), d); return dict(base=B, rough=np.clip(r + .55 * d, .05, 1), metal=np.clip(me * (1 - 1.35 * d), 0, 1))


# a small stroke alphabet, drawn here: unit height, strokes are polylines
_bx = [(.22, 0), (.58, 0), (.80, .22), (.80, .78), (.58, 1), (.22, 1), (0, .78), (0, .22), (.22, 0)]
GLYPH = {"D": [[(0, 0), (0, 1), (.50, 1), (.80, .76), (.80, .24), (.50, 0), (0, 0)]], "U": [[(0, 1), (0, .22), (.22, 0), (.58, 0), (.80, .22), (.80, 1)]],
         "S": [[(.80, .80), (.60, 1), (.20, 1), (0, .82), (0, .68), (.18, .53), (.62, .47), (.80, .33), (.80, .18), (.60, 0), (.20, 0), (0, .20)]],
         "K": [[(0, 0), (0, 1)], [(.78, 1), (.02, .36)], [(.30, .60), (.82, 0)]], "0": [_bx], "O": [_bx], "1": [[(.16, .78), (.44, 1), (.44, 0)], [(.16, 0), (.72, 0)]],
         "L": [[(0, 1), (0, 0), (.70, 0)]], "I": [[(.40, 0), (.40, 1)]], "N": [[(0, 0), (0, 1), (.78, 0), (.78, 1)]], "E": [[(.74, 1), (0, 1), (0, 0), (.74, 0)], [(0, .52), (.62, .52)]],
         "T": [[(0, 1), (.80, 1)], [(.40, 1), (.40, 0)]], "R": [[(0, 0), (0, 1), (.58, 1), (.80, .82), (.80, .64), (.58, .48), (0, .48)], [(.42, .48), (.82, 0)]],
         "G": [[(.80, .80), (.60, 1), (.20, 1), (0, .78), (0, .22), (.20, 0), (.60, 0), (.80, .20), (.80, .46), (.46, .46)]], "A": [[(0, 0), (.40, 1), (.80, 0)], [(.16, .36), (.64, .36)]],
         "2": [[(0, .80), (.20, 1), (.60, 1), (.80, .80), (.80, .62), (0, 0), (.82, 0)]], "5": [[(.76, 1), (.06, 1), (0, .54), (.58, .60), (.80, .42), (.80, .18), (.60, 0), (.20, 0), (0, .16)]],
         "7": [[(0, 1), (.80, 1), (.30, 0)]], "C": [[(.80, .80), (.60, 1), (.20, 1), (0, .78), (0, .22), (.20, 0), (.60, 0), (.80, .20)]], "Y": [[(0, 1), (.40, .48), (.80, 1)], [(.40, .48), (.40, 0)]],
         "H": [[(0, 0), (0, 1)], [(.80, 0), (.80, 1)], [(0, .5), (.80, .5)]], "P": [[(0, 0), (0, 1), (.58, 1), (.80, .82), (.80, .62), (.58, .45), (0, .45)]], "-": [[(.12, .5), (.68, .5)]], " ": []}


def text(u, v, s, x, y, h, w=.80, gap=.34, weight=.075):
    """Distance based lettering: centre (x, y), letter height h.  Returns coverage 0..1 (soft edge) in chart metres."""
    adv = h * (w * .80 + gap); L = adv * len(s) - gap * h; o = np.full(len(u), 1e3, F32); near = (np.abs(v - y) < h * .8) & (np.abs(u - x) < L / 2 + h * .5); idx = np.where(near)[0]
    if not len(idx):
        return o
    U, V = u[idx], v[idx]; D = np.full(len(idx), 1e3)
    for i, ch in enumerate(s):
        ox = x - L / 2 + i * adv
        for st in GLYPH[ch]:
            p = np.array(st) * (h * w, h) + (ox, y - h / 2)
            for a, b in zip(p[:-1], p[1:]):
                ab = b - a; t = np.clip(((U - a[0]) * ab[0] + (V - a[1]) * ab[1]) / (ab @ ab), 0, 1); D = np.minimum(D, np.hypot(U - a[0] - t * ab[0], V - a[1] - t * ab[1]))
    o[idx] = D - weight * h; return o


def cov(d, aa=.0006):
    return np.clip(.5 - d / (2 * aa), 0, 1)


def p_plate(c):
    """Cream plate, evening sky band, dark embossed figures."""
    u, v = c.uv[:, 0], c.uv[:, 1]; W, H = .305, .153; t = text(u, v, "DUSK 01", W / 2, .062, .070, .52, .165, .088); k = cov(t, .0007); m = c.uvn("cloud", 3); g = c.uvn("grit", 3)
    B = np.repeat(lin(228, 220, 198)[None], c.n, 0); sky = sstep(.104, .150, v); B = lerp(B, np.repeat(lin(222, 128, 62)[None], c.n, 0), sky * .92)
    sun = cov(np.hypot(u - W * .72, v - .112) - .017, .0008) * (v > .112); B = lerp(B, np.repeat(lin(238, 196, 96)[None], c.n, 0), sun)
    hill = cov(v - (.112 + .006 * np.sin(u * 34) + .004 * np.sin(u * 71 + 1)), .0008) * cov(.1035 - v, .0008); B = lerp(B, np.repeat(lin(70, 62, 74)[None], c.n, 0), hill)
    B = lerp(B, np.repeat(lin(38, 42, 62)[None], c.n, 0), k); bolt = np.zeros(c.n)
    for x in (.052, W - .052):
        for y in (.014, H - .014):
            bolt = np.maximum(bolt, cov(np.hypot(u - x, v - y) - .0052, .0007))
    B = lerp(B, np.repeat(lin(150)[None], c.n, 0), bolt); d = np.clip(.10 + .30 * m * g + .30 * np.exp(-c.edge / .006), 0, .7); B = lerp(B, np.repeat(DUST[None], c.n, 0), d)
    rim = cov(np.abs(c.edge - .006) - .0015, .0012); return dict(base=B, rough=.38 + .35 * d, metal=bolt * .8, h=.0012 * np.clip(.5 - t / .0024, 0, 1) + .0008 * rim + .0015 * bolt)


def p_reflector(c):
    u, v = (c.uv[:, 0], c.uv[:, 1]); fl = .5 + .5 * np.cos(u * 2 * math.pi / .0125); e = np.exp(-c.edge / .010) if not c.sw else c.full(0.0); m = c.uvn("cloud", 6)
    B = np.repeat(lin(226, 228, 230)[None], c.n, 0) * (.62 + .38 * fl)[:, None] * (1 - .75 * e)[:, None]
    return dict(base=B, rough=.13 + .10 * m, metal=c.full(1.0), h=None if c.sw else .0011 * fl + .0007 * np.cos(v * 2 * math.pi / .030))


def lens_paint(rgb, dark, white=None):
    """Moulded plastic lens: prisms behind a smooth skin, darker towards the housing."""
    def f(c):
        al = c.x - c.y * .9 if not c.sw else c.uv[:, 0]; fl = np.abs(((al / .016) % 1) * 2 - 1); fl2 = np.abs(((c.z / .016) % 1) * 2 - 1); bar = np.clip(1.35 - np.abs(((c.z / .062 + .17) % 1) * 2 - 1) * 1.6, 0, 1) if not c.sw else c.full(.5)
        k = (.30 + .45 * fl * (.5 + .5 * fl2) + .32 * bar) * (1 - .55 * np.exp(-c.edge / .006)); B = lerp(np.repeat(lin(*dark)[None], c.n, 0), np.repeat(lin(*rgb)[None], c.n, 0), np.clip(k, 0, 1))
        if white is not None and not c.sw:
            w = cov(np.abs(c.z - white[0]) - white[1], .001); B = lerp(B, lerp(np.repeat(lin(120)[None], c.n, 0), np.repeat(lin(216, 214, 206)[None], c.n, 0), np.clip(k + .15, 0, 1)), w)
            B = B * (1 - .7 * cov(np.abs(np.abs(c.z - white[0]) - white[1]) - .0016, .0008))[:, None]
        d = grime(c) * .55 if not c.sw else .08; B = lerp(B, np.repeat(DUST[None], c.n, 0), d * np.ones(c.n)); return dict(base=B, rough=.10 + .45 * d * np.ones(c.n), metal=c.full(0.0))
    return f


def p_hubcap(c):
    """Bright full wheel cover: turned rings, radial vanes with black slots, small centre badge without any emblem."""
    r = np.hypot(c.y, c.z); a = np.arctan2(c.z, c.y); n = 40; s = np.abs(((a / (2 * math.pi) * n) % 1) * 2 - 1); m, g = c.uvn("cloud", 2.5), c.uvn("grit", 2)
    band = sstep(.107, .114, r) * sstep(.160, .152, r); slot = band * sstep(.52, .66, s); B = np.repeat(lin(208, 208, 207)[None], c.n, 0) * (.94 + .08 * m)[:, None]; dk = np.repeat(lin(34, 33, 32)[None], c.n, 0)
    B = lerp(B, dk, slot); ring = cov(np.abs(r - .100) - .0035, .0008); B = lerp(B, dk, ring * .8); cap = cov(r - .030, .0008); B = lerp(B, np.repeat(lin(96, 40, 32)[None], c.n, 0), cap); cr = cov(np.abs(r - .024) - .0014, .0008); B = lerp(B, np.repeat(lin(206)[None], c.n, 0), cr)
    d = np.clip(.10 + .16 * m + .34 * np.exp(-(.200 - r) / .016) + .22 * slot + .2 * np.exp(-np.abs(r - .165) / .006), 0, .8) * (.65 + .6 * g); B = lerp(B, np.repeat(lerp(DUST[None], MUD[None], np.array([.45])), c.n, 0), d)
    me = np.clip((1 - slot) * (1 - ring * .8) * (1 - cap * (1 - cr)) * (1 - 1.2 * d), 0, 1); br = .5 + .5 * c.noise("line", a / (2 * math.pi) * .2, r * 6)
    return dict(base=B, rough=np.clip(.11 + .10 * br + .5 * d + .4 * slot, .05, 1), metal=me, h=.0032 * band * (1 - sstep(.40, .74, s)) - .0010 * ring + .0008 * cr)


def p_steel(rgb=(176, 176, 174), holes=8, r0=.139, half_r=.017, cap=None):
    """Steel wheel face: rounded windows, brake dust, a little rust on the edges."""
    def f(c):
        r = np.hypot(c.y, c.z); a = np.arctan2(c.z, c.y); s = np.abs(((a / (2 * math.pi) * holes) % 1) - .5) * 2 * math.pi / holes * r0; w = 2 * math.pi * r0 / holes * .27; m, g = c.uvn("cloud", 3), c.uvn("grit", 3); q = np.hypot(np.maximum(np.abs(r - r0) - half_r + .012, 0), np.maximum(s - w + .012, 0)) - .012; hole = cov(q, .001)
        B = np.repeat(lin(*rgb)[None], c.n, 0) * (.92 + .1 * m)[:, None]; d = np.clip(.12 + .28 * m * g + .40 * np.exp(-np.maximum(.196 - r, 0) / .010) + .35 * np.exp(-np.maximum(q, 0) / .008), 0, .85); B = lerp(B, np.repeat(MUD[None], c.n, 0), d * .85); rust = np.clip(c.uvn("blot", 6) - .74, 0, 1) * 3 * np.exp(-np.maximum(q, 0) / .006); B = lerp(B, np.repeat(RUST[None], c.n, 0), np.clip(rust, 0, .8)); B = lerp(B, np.repeat(lin(31)[None], c.n, 0), hole)
        nut = np.zeros(c.n)
        for k in range(5):
            t = 2 * math.pi * k / 5 + .3; nut = np.maximum(nut, cov(np.hypot(c.y - .068 * math.cos(t), c.z - .068 * math.sin(t)) - .0085, .001))
        B = lerp(B, np.repeat(lin(150, 146, 140)[None], c.n, 0), nut * (r < .1)); return dict(base=B, rough=np.clip(.32 + .5 * d + .5 * hole, 0, 1), metal=nut * .7, h=-.004 * hole + .004 * nut * (r < .1), ao=1 - .7 * hole)
    return f


def tyre_paint(white=None, words="DUSKLINE TOURING"):
    def f(c):
        r = np.hypot(c.y, c.z); u = c.uv[:, 0]; m, g = c.uvn("cloud", 2), c.uvn("grit", 3); B = np.repeat(lin(46, 45, 44)[None], c.n, 0) * (.9 + .2 * m)[:, None]; h = np.zeros(c.n)
        for rr in (.216, .224, .291, .297, .303):
            h += .0009 * cov(np.abs(r - rr) - .0013, .0009)
        rad = .5 + .5 * np.cos(u * 2 * math.pi / .0062); h += .0006 * rad * cov(np.abs(r - .309) - .0045, .001)
        v = r - .278; t = np.minimum(text(u * .81, v, words, .270, 0, .0125, .75, .42, .09), text(u * .81, v, "215 75 15", .700, 0, .0105, .75, .42, .09)); k = cov(t, .0006); h += .0011 * k; B = lerp(B, B * 1.35, k)
        if white is not None:
            w = cov(np.abs(r - white[0]) - white[1], .0009); B = lerp(B, np.repeat(lin(212, 206, 190)[None], c.n, 0) * (.86 + .16 * m)[:, None], w * (1 - .25 * g)); h += .0007 * w
        d = np.clip(.16 + .34 * m * g + .45 * np.exp(-np.maximum(.336 - r, 0) / .012), 0, .85); B = lerp(B, np.repeat(lerp(DUST[None], MUD[None], np.array([.3])), c.n, 0), d * .8)
        return dict(base=B, rough=np.clip(.70 + .2 * d, 0, 1), metal=c.full(0.0), h=h, ao=1 - .55 * np.exp(-(r - .192) / .010))
    return f


def p_tread(c):
    x, u = c.x, c.uv[:, 0]; g = np.zeros(c.n)
    for x0 in (-.050, -.018, .018, .050):
        g = np.maximum(g, cov(np.abs(x - x0 - .0018 * np.sin(u * 2 * math.pi / .0337)) - .0036, .0012))
    side_ = np.abs(x) > .052; sl = ((u + np.where(side_, .012 * np.sign(x), .30 * x)) / .02245) % 1; g = np.maximum(g, cov(np.abs(sl - .5) * .02245 - np.where(side_, .0026, .0011), .0011) * (np.abs(x) > .020)); m = c.uvn("grit", 3)
    B = lerp(np.repeat(lin(66, 62, 57)[None], c.n, 0) * (.85 + .3 * m)[:, None], np.repeat(lin(33, 32, 31)[None], c.n, 0), g); return dict(base=B, rough=.88 + .1 * g, metal=c.full(0.0), h=-.0052 * g, ao=1 - .6 * g)


def surfboard_paint(base, stripe, kind=0):
    def f(c):
        p = c.parts[0]; L = p.local; q = c.P @ L[:3, :3].T + L[:3, 3]; x, y = q[:, 0], q[:, 1]; m, g = c.uvn("cloud", 1.2), c.uvn("grit", 2)
        B = np.repeat(lin(*base)[None], c.n, 0) * (.93 + .10 * m)[:, None]; s = np.repeat(lin(*stripe)[None], c.n, 0)
        if kind == 0:
            for y0, w in ((-.62, .060), (-.50, .022)):
                B = lerp(B, s, cov(np.abs(y - y0 - .10 * np.abs(x)) - w, .001) * .92)
            B = lerp(B, np.repeat(lin(84, 58, 38)[None], c.n, 0), cov(np.abs(x) - .0032, .0008))
        else:
            e = np.abs(x) * 1.0; B = lerp(B, s, cov(e - (.105 + .05 * np.cos(y * 2.1)), .001) * .94); B = lerp(B, np.repeat(lin(226, 214, 186)[None], c.n, 0), cov(np.abs(e - (.105 + .05 * np.cos(y * 2.1))) - .0045, .001)); B = lerp(B, np.repeat(lin(96, 70, 46)[None], c.n, 0), cov(np.abs(x) - .0025, .0008))
        deck = c.N[:, 2] < -.2; wax = deck * np.clip(m * 1.3 - .25, 0, .75) * (y > -.7); B = lerp(B, np.repeat(lin(206, 200, 184)[None], c.n, 0), wax * .55); ding, _ = dots(x, y, .30, 71, .004, .012, .4); B = lerp(B, np.repeat(lin(196, 178, 140)[None], c.n, 0), ding * .6)
        d = (.05 + .14 * m) * (~deck); B = lerp(B, np.repeat(DUST[None], c.n, 0), d); return dict(base=B, rough=.16 + .10 * g + .5 * wax + .5 * d + .2 * ding, metal=c.full(0.0))
    return f


def p_strap(c):
    v = c.uv[:, 1]; s = cov(np.abs(v - v.mean()) - .020, .006); return dict(base=lerp(np.repeat(lin(52, 58, 74)[None], c.n, 0), np.repeat(lin(206, 96, 46)[None], c.n, 0), s), rough=c.full(.8), metal=c.full(0.0))


def cloth_paint(rgb, rgb2, pleat=.055):
    def f(c):
        u = c.x; s = np.abs(((u / pleat) % 1) * 2 - 1); m, g = c.uvn("cloud", 2), c.uvn("grit", 3); B = lerp(np.repeat(lin(*rgb)[None], c.n, 0), np.repeat(lin(*rgb2)[None], c.n, 0), sstep(.55, .75, s) * .7) * (.85 + .25 * m + .1 * g)[:, None]
        return dict(base=B, rough=c.full(.86), metal=c.full(0.0), h=.0035 * (1 - s ** 4))
    return f


def p_dash(c):
    x, y, z = c.x, c.y, c.z; m = c.tri("cloud", 3); B = np.repeat(lin(66, 50, 42)[None], c.n, 0) * (.9 + .2 * m)[:, None]; face = (y > -.56) & (z > .73) & (z < .915); w = cov(np.abs(x - .375) - .165, .002) * cov(np.abs(z - .845) - .040, .002) * face
    B = lerp(B, np.repeat(lin(32)[None], c.n, 0), w)
    for x0, r in ((.30, .032), (.45, .032)):
        q = np.hypot(x - x0, z - .845); tick = (np.abs(((np.arctan2(z - .845, x - x0) / (2 * math.pi) * 24) % 1) - .5) > .36); B = lerp(B, np.repeat(lin(224, 218, 196)[None], c.n, 0), cov(np.abs(q - r * .86) - .003, .0012) * tick * face)
    v = cov(np.abs(x + .05) - .075, .002) * cov(np.abs(z - .85) - .022, .002) * face * (((z / .008) % 1) > .4); B = lerp(B, np.repeat(lin(33)[None], c.n, 0), v); B = lerp(B, np.repeat(DUST[None], c.n, 0), np.clip(c.N[:, 2], 0, 1) * .12)
    return dict(base=B, rough=.55 + .15 * m - .2 * w, metal=c.full(0.0))


def driver_paint(shirt=(196, 178, 142), check=(150, 74, 48), skin=(206, 158, 124), hair=(70, 52, 38), jeans=(74, 92, 122), beard=False):
    def f(c):
        i = c.parts[0].info; P = c.P.astype(float); m, g = c.uvn("cloud", 3), c.uvn("grit", 3); sk = np.repeat(lin(*skin)[None], c.n, 0) * (.92 + .14 * m)[:, None]
        cl = np.repeat(lin(*shirt)[None], c.n, 0) * (.88 + .2 * m)[:, None]; ck = np.maximum(np.abs(((c.uv[:, 0] / .036) % 1) - .5) < .16, 0) * .5 + np.maximum(np.abs(((c.uv[:, 1] / .036) % 1) - .5) < .16, 0) * .5; cl = lerp(cl, np.repeat(lin(*check)[None], c.n, 0), ck * .85)
        B = cl; r = c.full(.85); H = i["hip"]; low = sstep(H[2] + .085, H[2] + .075, P[:, 2]); B = lerp(B, np.repeat(lin(*jeans)[None], c.n, 0) * (.8 + .35 * m)[:, None], low)
        arm = c.full(0.0)
        for e, s, k in zip(i["elbow"], i["sho"], i["grip"]):
            t = ((P - e) @ (k - e)) / ((k - e) @ (k - e)); q = e + np.clip(t, 0, 1)[:, None] * (k - e); near = np.linalg.norm(P - q, axis=1) < .075; arm = np.maximum(arm, near * sstep(.02, .06, t)); u = ((P - s) @ (e - s)) / ((e - s) @ (e - s)); near = np.linalg.norm(P - (s + np.clip(u, 0, 1)[:, None] * (e - s)), axis=1) < .070; arm = np.maximum(arm, near * sstep(.70, .74, u) * (u < 1.6))
        hd = i["head"]; q = P - hd; face = (q[:, 2] > -.135) & (np.linalg.norm(q, axis=1) < .20); sk_ = np.maximum(arm, face); B = lerp(B, sk, sk_); r = lerp(r, c.full(.52), sk_)
        hr = (np.abs(hair_sdf(P, hd, i["scale"])) < .007) & (skull_sdf(P, hd, i["scale"]) > .002) & face; B = lerp(B, np.repeat(lin(*hair)[None], c.n, 0) * (.8 + .4 * g)[:, None], hr * 1.0); r = np.where(hr, .6, r)
        fr = (q[:, 1] < -.045) & face; sg = np.maximum(cov(np.hypot((np.abs(q[:, 0]) - .031) / 1.25, q[:, 2] - .006) - .0165, .0012), cov(np.abs(q[:, 2] - .013) - .0028, .001) * (np.abs(q[:, 0]) < .075)) * fr; B = lerp(B, np.repeat(lin(33, 32, 34)[None], c.n, 0), sg); r = lerp(r, c.full(.12), sg)
        mo = cov(np.hypot(q[:, 0] / 3.2, q[:, 2] + .062) - .0055, .0015) * fr; B = lerp(B, np.repeat(lin(150, 92, 78)[None], c.n, 0), mo * .7)
        if beard:
            bd = sstep(-.040, -.058, q[:, 2]) * face * (q[:, 1] < .02) * (q[:, 2] > -.125) * (1 - mo); B = lerp(B, np.repeat(lin(*hair)[None], c.n, 0), bd * .75)
        return dict(base=B, rough=r, metal=c.full(0.0))
    return f


def p_grille_far(c):
    s = ((c.uv[:, 1] / .020) % 1); B = lerp(np.repeat(lin(36)[None], c.n, 0), np.repeat(lin(180)[None], c.n, 0), (s < .42) * 1.0); return dict(base=B, rough=c.full(.35), metal=(s < .42) * .8)


def p_cowl(c):
    s = np.abs(((c.x / .024) % 1) * 2 - 1); k = cov(np.abs(np.abs(c.x) - .40) - .30, .002) * sstep(.45, .6, s); d = .22 + .25 * c.tri("cloud", 3)
    B = lerp(np.repeat(lin(44)[None], c.n, 0), np.repeat(lin(30)[None], c.n, 0), k); return dict(base=lerp(B, np.repeat(DUST[None], c.n, 0), d * (1 - .7 * k)), rough=.6 + .3 * d, metal=c.full(0.0), h=-.003 * k)


TRIM = dict(chrome=p_chrome, rubber=flat((48,), .72, 0, .13), plastic=flat((50,), .58, 0, .10), blackmetal=flat((40,), .42, 0, .08), gap=flat((30,), .95, 0, 0), reflector=p_reflector, bulb=flat((236, 232, 220), .25), plate=p_plate, handlecup=flat((120,), .35, .8, .10),
            exhaust=flat((112, 92, 76), .62, .5, .15, .3), cowl=p_cowl, board_a=surfboard_paint((228, 212, 172), (204, 92, 44)), board_b=surfboard_paint((74, 128, 130), (224, 208, 170), 1), fin=flat((38, 40, 44), .22), strap=p_strap, mirror=flat((216, 218, 220), .05, 1.0, 0, .02),
            vinyl=flat((92, 66, 52), .62), headliner=flat((150, 134, 112), .9), carpet=flat((58, 44, 38), .95), dash=p_dash, cloth=cloth_paint((116, 72, 56), (84, 50, 42)), driver=driver_paint(), cooler=flat((66, 104, 132), .45), under=flat((40, 37, 34), .92, 0, .10, .3), tread=p_tread,
            sidewall=tyre_paint((.2485, .0125)), hubcap=p_hubcap, grille_far=p_grille_far, lens_amber=lens_paint((236, 130, 32), (96, 38, 14)), lens_corner=lens_paint((238, 134, 34), (100, 40, 14)), lens_tail=lens_paint((206, 30, 24), (66, 14, 14), (.646, .026)), lens_red=lens_paint((190, 28, 22), (90, 14, 14)))
AOC = dict(under=.45, gap=.25, rubber=.8, plastic=.75, cloth=.55, vinyl=.5, carpet=.35, headliner=.55, blackmetal=.7, exhaust=.6, handlecup=.6, bulb=1.0, reflector=.9)


# ------------------------------------------------------------------------------------------------ glass
def p_glass(c):
    """Tint by window, dust along the seals, the fan the wipers keep clean, a shade band across the top."""
    g = c.cfg; m, f = c.tri("cloud", 1.6), c.tri("grit", 2.0); ws = c.N[:, 1] < -.35; rear = c.N[:, 1] > .5; a = np.where(ws, .22, np.where(rear, .56, np.where(c.y > g.y_front_glass, getattr(g, "a_rear", .52), .34)))
    base = np.repeat(lin(44, 50, 48)[None], c.n, 0); d = .035 + .07 * m * f + .34 * np.exp(-c.edge / .020) * (.4 + .8 * m); d += rear * (.10 + .16 * m)
    if ws.any():
        clean = np.zeros(c.n)
        for px, pz, r0, r1 in g.wiper:
            r = np.hypot(c.x - px, (c.z - pz) * g.ws_scale); an = np.degrees(np.arctan2((c.z - pz) * g.ws_scale, c.x - px)); clean = np.maximum(clean, sstep(r0 - .01, r0 + .01, r) * sstep(r1 + .012, r1 - .004, r) * sstep(3, 9, an) * sstep(172, 164, an))
        edge_line = np.clip(clean * (1 - clean) * 4, 0, 1); d = np.where(ws, d * (1 - .82 * clean) + (1 - clean) * (.10 + .10 * m) + .10 * edge_line, d); band = sstep(g.z_band - .02, g.z_band + .05, c.z) * ws; a = a + band * .38; base = lerp(base, np.repeat(lin(36, 58, 66)[None], c.n, 0), band)
        b, bc, _ = nose(c); b = b * ws * .9; base = lerp(base, bc, b); a = np.maximum(a, b * .9)
    d = np.clip(d, 0, .8); A = 1 - (1 - a) * (1 - d * .8); B = lerp(base, np.repeat(DUST[None], c.n, 0), np.clip(d * .8 / np.maximum(A, 1e-3), 0, 1)); return dict(base=B, a=A, rough=.05 + .4 * d, metal=c.full(0.0))


def p_lens(c):
    fl = np.abs(((c.uv[:, 0] / .0125) % 1) * 2 - 1); k = sstep(.70, .95, fl); e = np.exp(-c.edge / .006); m = c.uvn("cloud", 4); a = .13 + .16 * k + .30 * e + .10 * m
    return dict(base=lerp(np.repeat(lin(226, 230, 232)[None], c.n, 0), np.repeat(DUST[None], c.n, 0), .3 * e + .15 * m), a=a, rough=c.full(.06), metal=c.full(0.0))


GLASS = dict(glass=p_glass, lens_clear=p_lens)


# ------------------------------------------------------------------------------------------------ painting a sheet
def paint_sheet(atlas, cars, W, cfg, painters, noise, ao=None, far=()):
    """cars: LOD0 body and wheel, far: other levels, which may use small patches of their own.  Returns dict of full maps (W, W): base (linear), a, rough, metal, normal, ao, mask."""
    sc = W / atlas.W; tri, att, ids, plist = [], [], [], [];
    for car in cars:
        box = boxes(car)
        for p in car.parts:
            if p.slot != atlas.slot:
                continue
            k = (p.slot, p.chart); uv = atlas.place(p, box[k]) * W; f = p.geo.f; tri.append(uv[f]); r = atlas.rect[k]
            loc = p.geo.uv - (0 if r.sw else box[k][0]); a = np.concatenate([p.geo.v[f], p.geo.n[f], loc[f]], 2); att.append(a); ids.append(np.full(len(f), len(plist))); plist.append(p)
    tri, att, ids = np.vstack(tri), np.vstack(att), np.concatenate(ids); swt = np.array([atlas.rect[(p.slot, p.chart)].sw for p in plist])
    keep = ~swt[ids]; buf, hit = raster(tri[keep], np.concatenate([att[keep], np.repeat(ids[keep, None, None], 3, 1)], 2), W)
    out = {k: np.zeros((W * W, 3) if k == "base" else W * W, F32) for k in ("base", "a", "rough", "metal", "H", "ao")}; out["a"][:] = 1; out["ao"][:] = 1; done = np.zeros(W * W, bool)
    pid = np.where(hit, np.round(buf[:, 8]), -1).astype(int); charts = {}
    for i, p in enumerate(plist):
        charts.setdefault((p.chart, p.surf), []).append(i)
    for car in far:
        for p in car.parts:
            if p.slot == atlas.slot and atlas.rect[(p.slot, p.chart)].sw and (p.chart, p.surf) not in charts:
                charts[(p.chart, p.surf)] = [len(plist)]; plist.append(p)
    for (chart, srf), idx in charts.items():
        r = atlas.rect[(atlas.slot, chart)]
        if srf not in painters:
            raise KeyError(f"no painter for {srf}")
        if r.sw:                                          # small shared patch: noise only
            y, x = np.mgrid[int(r.y * sc):int((r.y + r.h) * sc), int(r.x * sc):int((r.x + r.w) * sc)]; q = (y * W + x).ravel(); n = len(q); uv = np.stack([(x.ravel() - x.min()) / 150, (y.ravel() - y.min()) / 150], 1) * (2048 / W)
            c = Ctx(np.zeros((n, 3), F32), np.repeat(Z[None], n, 0).astype(F32), uv, np.full(n, 1.0), noise, cfg, [plist[i] for i in idx], 150.0); c.sw = True
        else:
            sub = pid[int(r.y * sc):int((r.y + r.h) * sc), int(r.x * sc):int((r.x + r.w) * sc)] if False else None
            y0, y1, x0, x1 = int(r.y * sc), int(math.ceil((r.y + r.h) * sc)), int(r.x * sc), int(math.ceil((r.x + r.w) * sc)); M = np.isin(pid.reshape(W, W)[y0:y1, x0:x1], idx)
            full = (pid.reshape(W, W)[y0:y1, x0:x1] >= 0); ed = ndi.distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1]; yy, xx = np.where(M); q = (yy + y0) * W + xx + x0
            if not len(q):
                continue
            c = Ctx(buf[q, 0:3], nrm(buf[q, 3:6]).astype(F32), buf[q, 6:8], (ed[yy, xx] - .5) / (r.ppm * sc), noise, cfg, [plist[i] for i in idx], r.ppm * sc); c.sw = False
        m = painters[srf](c); out["base"][q] = m["base"]; out["rough"][q] = m["rough"]; out["metal"][q] = m["metal"]; done[q] = True
        if "a" in m:
            out["a"][q] = m["a"]
        if m.get("h") is not None:
            out["H"][q] = m["h"] * c.ppm
        out["ao"][q] = np.clip((AOC.get(srf, 1.0) if r.sw else 1.0) * m.get("ao", 1.0), 0, 1)
    if ao is not None:
        big = np.asarray(Image.fromarray((ao * 255).astype(np.uint8)).resize((W, W), Image.BILINEAR), F32) / 255; sm = np.zeros(W * W, bool)
        for (chart, srf), idx in charts.items():
            if not atlas.rect[(atlas.slot, chart)].sw and srf not in ("sidewall", "tread", "hubcap", "cloth", "glass", "lens_clear"):
                sm |= np.isin(pid, idx)
        out["ao"][sm] *= big.ravel()[sm]
    d = done.reshape(W, W); i = ndi.distance_transform_edt(~d, return_distances=False, return_indices=True); g = i[0] * W + i[1]
    for k in out:
        out[k] = out[k].reshape(W * W, -1)[g.ravel()].reshape((W, W, 3) if k == "base" else (W, W))
    H = out.pop("H"); out["normal"] = normal_from_height(H, 1.0, wrap=False); out["mask"] = d
    # height steps between neighbouring charts must not leave a groove in the padding
    return out


def half(a):
    """2x2 box average."""
    return .25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def save_sheet(m, folder, name, normal=True, orm_half=True, q=(86, 90, 88)):
    os.makedirs(folder, exist_ok=True); b = np.clip(srgb(m["base"]), 30 / 255, 240 / 255); o = {}
    o["base"] = save_img(f"{folder}/{name}_base.webp", np.dstack([b, m["a"]]), q[0]); orm = np.dstack([m["ao"], np.clip(m["rough"], .045, 1), np.clip(m["metal"], 0, 1)]); o["orm"] = save_img(f"{folder}/{name}_orm.jpg", half(orm) if orm_half else orm, q[2])
    if normal:
        o["normal"] = save_normal(f"{folder}/{name}_normal.jpg", m["normal"], q[1])
    log(name, {k: f"{os.path.getsize(v) / 1024:.0f} KB" for k, v in o.items()}); return o


# ------------------------------------------------------------------------------------------------ meshes
def assemble(car, atlases, sides="lr"):
    """{slot: (v, n, uv, f)} for one level, mirrored parts written out."""
    out = {}; box = boxes(car)
    for p in car.parts:
        uv = atlases[p.slot].place(p, box[(p.slot, p.chart)]); g = Geo(p.geo.v, p.geo.n, uv, p.geo.f); L = out.setdefault(p.slot, [])
        if "l" in sides:
            L.append(g)
        if p.mirror and "r" in sides:
            L.append(g.mirror())
    return {k: Geo.cat(v) for k, v in out.items()}


def weld(g):
    """Share identical vertices, drop unused ones and slivers."""
    f = g.f; a = np.linalg.norm(np.cross(g.v[f[:, 1]] - g.v[f[:, 0]], g.v[f[:, 2]] - g.v[f[:, 0]]), axis=1); f = f[a > 1e-9]
    key = np.round(np.concatenate([g.v * 2e4, g.n * 500, g.uv * 2e4], 1)).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; u, k = np.unique(f, return_inverse=True); i = first[u]; return Geo(g.v[i], g.n[i], g.uv[i], k.reshape(-1, 3))


def tangents(g):
    """Per-vertex tangents for an OpenGL normal map; uv has v running down."""
    v, f = g.v, g.f; uv = g.uv * (1, -1); e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]; d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; r = np.where(np.abs(det) < 1e-14, 0, 1 / np.where(np.abs(det) < 1e-14, 1, det))[:, None]; T = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; B = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    ar = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True); t, b = np.zeros_like(v), np.zeros_like(v)
    for k in range(3):
        np.add.at(t, f[:, k], nrm(T) * ar); np.add.at(b, f[:, k], nrm(B) * ar)
    t = t - g.n * (t * g.n).sum(1, keepdims=True); bad = np.linalg.norm(t, axis=1) < 1e-9; ref = np.where(np.abs(g.n[:, 2:3]) < .9, Z[None], X[None]); t = np.where(bad[:, None], np.cross(g.n, ref), t); t = nrm(t)
    w = np.where((np.cross(g.n, t) * b).sum(1) < 0, -1.0, 1.0); return np.column_stack([t, w])


def write_glb(path, name, levels, wheels, tex, tint=True):
    """levels: {node name: {slot: Geo}}, wheels: (left {slot: Geo}, right {slot: Geo}, {node: position}), tex: {slot: {base, orm, normal}} file names."""
    blob = bytearray(); views, acc, meshes, nodes, images, textures, mats = [], [], [], [], [], [], []

    def view(b, target=None):
        while len(blob) % 4:
            blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(b)); blob.extend(b)
        if target:
            v["target"] = target
        views.append(v); return len(views) - 1

    def accessor(a, typ, comp, norm=False, mm=False, target=34962):
        a = np.ascontiguousarray(a); d = dict(bufferView=view(a.tobytes(), target), componentType=comp, count=len(a) if typ != "SCALAR" else a.size, type=typ)
        if norm:
            d["normalized"] = True
        if mm:
            d["min"], d["max"] = a.min(0).astype(float).tolist(), a.max(0).astype(float).tolist()
        acc.append(d); return len(acc) - 1

    def image(p):
        webp = p.endswith(".webp"); images.append(dict(name=os.path.splitext(os.path.basename(p))[0], mimeType="image/webp" if webp else "image/jpeg", bufferView=view(open(p, "rb").read())))
        textures.append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=len(images) - 1))) if webp else dict(sampler=0, source=len(images) - 1)); return len(textures) - 1
    slots = {}
    for s, t in tex.items():
        b = image(t["base"]); pbr = dict(baseColorTexture=dict(index=b)); m = dict(name=f"{name}_{s}", pbrMetallicRoughness=pbr, extras=dict(dk_shader={"paint": "paint", "trim": "standard", "glass": "glass"}[s]))
        if t.get("orm"):
            o = image(t["orm"]); pbr["metallicRoughnessTexture"] = dict(index=o); m["occlusionTexture"] = dict(index=o)
        else:
            pbr.update(roughnessFactor=.05, metallicFactor=0.0)
        if t.get("normal"):
            m["normalTexture"] = dict(index=image(t["normal"]))
        if s == "paint" and tint:
            m["extras"]["dk_tint"] = 1
        if s == "glass":
            m["alphaMode"] = "BLEND"
        slots[s] = len(mats); mats.append(m)
    ax = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)

    def mesh(nm, geos):
        pr = []
        for s in ("paint", "trim", "glass"):
            if s not in geos or not len(geos[s].f):
                continue
            g = weld(geos[s]); at = dict(POSITION=accessor(ax(g.v).astype("<f4"), "VEC3", 5126, mm=True), NORMAL=accessor(ax(nrm(g.n)).astype("<f4"), "VEC3", 5126), TEXCOORD_0=accessor(np.round(np.clip(g.uv, 0, 1) * 65535).astype("<u2"), "VEC2", 5123, True))
            if "normalTexture" in mats[slots[s]]:
                t = tangents(g); at["TANGENT"] = accessor(np.column_stack([ax(t[:, :3]), t[:, 3]]).astype("<f4"), "VEC4", 5126)
            ix = g.f.astype("<u2" if len(g.v) < 65535 else "<u4").ravel(); pr.append(dict(attributes=at, indices=accessor(ix, "SCALAR", 5123 if len(g.v) < 65535 else 5125, target=34963), material=slots[s]))
        meshes.append(dict(name=nm, primitives=pr)); return len(meshes) - 1
    for nm, geos in levels.items():
        nodes.append(dict(name=nm, mesh=mesh(nm, geos)))
    if wheels:
        l, r, at = wheels; ml, mr = mesh("wheel_left", l), mesh("wheel_right", r)
        for nm, p in at.items():
            nodes.append(dict(name=nm, mesh=ml if p[0] > 0 else mr, translation=[float(p[0]), float(p[2]), float(-p[1])]))
    while len(blob) % 4:
        blob.append(0)
    g = dict(asset=dict(version="2.0", generator="Duskline vehicles"), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, materials=mats, textures=textures, images=images,
             samplers=[dict(magFilter=9729, minFilter=9987)], accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))], extensionsUsed=["EXT_texture_webp"], extensionsRequired=["EXT_texture_webp"])
    j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    log(f"wrote {path}  {os.path.getsize(path) / 1e6:.2f} MB")


# ------------------------------------------------------------------------------------------------ Blender side: bake, preview, .blend
def geo_object(name, geos, mats):
    """Object from {slot: Geo} with final uv (flipped to Blender's v-up) and exact normals."""
    ks = [k for k in ("paint", "trim", "glass") if k in geos and len(geos[k].f)]; L = [Geo(geos[k].v, geos[k].n, geos[k].uv * (1, -1) + (0, 1), geos[k].f) for k in ks]
    return to_object(name, L, [mats[k] for k in ks], range(len(ks)))


def bake_ao(car, wheels_, atlas, size=1024, samples=20, dist=.7):
    """Occlusion of one material's sheet, with the whole car, its wheels and the road around it."""
    reset(); s = bpy.context.scene; w = s.world or bpy.data.worlds.new("World"); s.world = w; w.light_settings.distance = dist; m = material("plain")
    A = {atlas.slot: atlas}; box = boxes(car); mine, rest = [], []
    for p in car.parts:
        if p.slot == "glass":
            continue
        own = p.slot == atlas.slot and not atlas.rect[(p.slot, p.chart)].sw and p.surf not in ("cloth", "gap")
        (mine if own else rest).append(Geo(p.geo.v, p.geo.n, atlas.place(p, box[(p.slot, p.chart)]) * (1, -1) + (0, 1) if own else p.geo.uv, p.geo.f))
        if p.mirror:
            rest.append(p.geo.mirror())
    lg = [p.geo for p in wheels_[0].parts]
    for nm, at in wheels_[1].items():
        rest += [(g if at[0] > 0 else g.mirror()).move(at) for g in lg]
    low = to_object("low", mine, [m], [0] * len(mine)); to_object("rest", rest, [m], [0] * len(rest)); bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0)); set_material(bpy.context.object, m)
    a = bake(low, size=size, kind="AO", samples=samples, margin=6)[..., 0]; a = ndi.median_filter(a, 3); return np.clip(a, 0, 1)


def view_mats(name, tex, tint=(0xc7, 0xa8, 0x78)):
    """Preview materials that shade like the engine: tint mask in alpha, clear coat on the paint, see-through glass."""
    out = {}
    for s, t in tex.items():
        m = material(f"{name}_{s}", t["base"], t.get("normal"), t.get("orm"), {"paint": "paint", "trim": "standard", "glass": "glass"}[s], s == "paint", rough=.05); nt = m.node_tree; b = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]; im = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image.filepath == t["base"]][0]
        if s == "paint" and tint is not None:
            mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; col = lin(*tint); mx.inputs[7].default_value = (*col, 1); nt.links.new(im.outputs["Alpha"], mx.inputs[0]); nt.links.new(im.outputs["Color"], mx.inputs[6]); nt.links.new(mx.outputs[2], b.inputs["Base Color"]); b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = .03
        if s == "glass":
            nt.links.new(im.outputs["Alpha"], b.inputs["Alpha"])
        im.image.alpha_mode = "CHANNEL_PACKED"; out[s] = m             # alpha 0 means "not tinted", the colour under it still counts
    return out


def export_mats(name, tex):
    out = {s: material(f"{name}_{s}", t["base"], t.get("normal"), t.get("orm"), {"paint": "paint", "trim": "standard", "glass": "glass"}[s], s == "paint", rough=.05) for s, t in tex.items()}
    for m in out.values():
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.filepath.endswith(".webp"):
                n.image.alpha_mode = "CHANNEL_PACKED"
    return out
