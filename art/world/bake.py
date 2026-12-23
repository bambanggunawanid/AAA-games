"""Maps the shaders read.

    python art/world/bake.py sun       sunvis.png and the sky visibility          -> sky.npz
    python art/world/bake.py cover     control.png and the masks placement needs  -> cover.npz
    python art/world/bake.py light     light.png, needs instances.json for the shade of the trees
"""
from __future__ import annotations
import sys
import numpy as np
import numba as nb
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt
from common import *
import road as roadmod
from corridor import LOT, TURNOUTS, turnout, lot_frame, rounded

M = 1024                                     # control and light maps: 4 m per texel


@nb.njit(inline="always")
def _at(a, x, z, half):
    n = a.shape[0]; u = min(max((x + half) * n / (2 * half) - 0.5, 0.0), n - 1.001); v = min(max((z + half) * n / (2 * half) - 0.5, 0.0), n - 1.001)
    i = int(u); j = int(v); fx = u - i; fy = v - j
    return (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy


@nb.njit(parallel=True)
def sun_march(h, fh, half, fhalf, sx, sz, rise):
    """Share of the sun's disc that clears the land, for every texel.  Steps grow with the clearance of the ray."""
    n = h.shape[0]; out = np.empty((n, n), np.float32); cell = 2 * half / n; top = max(h.max(), fh.max())
    for j in nb.prange(n):
        for i in range(n):
            x = -half + (i + 0.5) * cell; z = -half + (j + 0.5) * cell; y = max(h[j, i], 0.0) + 0.25; v = 1.0; t = cell * 0.9
            for _ in range(400):
                ry = y + rise * t
                if ry > top: break
                px = x + sx * t; pz = z + sz * t; m = max(abs(px), abs(pz))
                if m > fhalf - 40: break
                g = _at(h, px, pz, half) if m < half - 1 else _at(fh, px, pz, fhalf)
                c = (ry - g) / (0.0046 * t + 0.55)                    # the disc is half a degree wide, the texels blur a little more
                if c < 1:
                    if c <= -1: v = 0.0; break
                    q = 0.5 + 0.5 * c; v = min(v, q * q * (3 - 2 * q))
                t += max(cell * 0.7, (ry - g) * 0.7)
            out[j, i] = v
    return out


@nb.njit(parallel=True)
def sky_march(h, fh, half, fhalf, dirs):
    """Part of the sky a patch of ground sees, relative to its own tangent plane."""
    n = h.shape[0]; out = np.empty((n, n), np.float32); cell = 2 * half / n
    for j in nb.prange(n):
        for i in range(n):
            x = -half + (i + 0.5) * cell; z = -half + (j + 0.5) * cell; y = max(h[j, i], 0.0); s = 0.0
            gx = (h[j, min(i + 1, n - 1)] - h[j, max(i - 1, 0)]) / (2 * cell); gz = (h[min(j + 1, n - 1), i] - h[max(j - 1, 0), i]) / (2 * cell)
            for k in range(dirs):
                a = (k + 0.5 * ((i ^ j) & 1)) * 2 * math.pi / dirs; dx = math.cos(a); dz = math.sin(a); best = -9.0; t = cell * 1.2
                while t < 1900:
                    px = x + dx * t; pz = z + dz * t
                    g = _at(h, px, pz, half) if max(abs(px), abs(pz)) < half - 3 else _at(fh, px, pz, fhalf)
                    best = max(best, (g - y) / t); t *= 1.42
                o = max(math.atan(best) - math.atan(gx * dx + gz * dz), 0.0); s += math.cos(o) ** 2
            out[j, i] = s / dirs
    return out


def finished(r):
    gr, g = load_ground(r); return gr, g, gr.raster()


def far_height():
    w = json.load(open(os.path.join(OUT, "world.json")))["far"]
    return np.asarray(Image.open(os.path.join(OUT, "far_height.png")), float) / 65535 * (w["max"] - w["min"]) + w["min"]


def half_size(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))


def sun():
    r = load_road(); gr, g, h = finished(r); fh = far_height()
    v = sun_march(h, fh, HALF, FHALF, SUN_H[0], SUN_H[1], SUN_TAN); log(f"sun: {v.mean() * 100:.0f} % lit")
    Image.fromarray(quant(v, 64)).save(os.path.join(OUT, "sunvis.png"), optimize=True)
    k = sky_march(half_size(h), fh, HALF, FHALF, 16); log(f"sky: mean {k.mean():.2f}, darkest {k.min():.2f}")
    save("sky", sky=k, sun=v)


def paths(r, h, m):
    """Foot trails: cheapest ways over the land between places people walk to."""
    from skimage.graph import route_through_array
    cost = 1 + (m * 3.2) ** 2 + 6 * (m > 0.8); half = HALF; n = h.shape[0]; ij = lambda p: (int((p[1] + half) * n / (2 * half)), int((p[0] + half) * n / (2 * half)))
    at = lambda s, d: tuple(float(v) for v in np.array(r.point(float(s), float(d)))[[0, 2]])
    legs = [(at(20, -20), (1010, -300)), (at(20, -20), (1290, -640)), (at(766, -13), (560, -560)), (at(1370, -14), (120, -880)), (at(1370, -14), (180, -790)),
            (at(2300, 13), (30, -640)), (at(2300, 13), (-250, -1010)), (at(3096, 13), (-1008, -308)), (at(3096, 13), (-880, -430)),
            (at(3468, 13), (-812, 40)), (at(3954, 15), (-815, 190)), (at(4400, -22), (-1000, 640)), (at(4400, 18), (-985, 520)), (at(4400, -22), (-760, 700))]
    out = np.zeros(h.shape); ways = []
    for a, b in legs:
        p, _ = route_through_array(cost, ij(a), ij(b), fully_connected=True, geometric=True); p = np.array(p); ways.append(p); out[p[:, 0], p[:, 1]] = 1
    return out, ways


def cover():
    r = load_road(); gr, g, h = finished(r); X, Z = grid(N, HALF); d = g["d"].astype(float); s = g["s"].astype(float)
    off = np.where(s >= 0, g["off"], 1e3).astype(float); a = np.abs(off); side = np.sign(off)
    gx, gz, m = slope(gaussian_filter(h, 1.0), 2.0); up = 1 / np.sqrt(1 + m * m); bend = gaussian_filter(h, 9) - gaussian_filter(h, 4)          # > 0 in hollows, < 0 on ridges
    wide = gaussian_filter(h, 34) - gaussian_filter(h, 9); la = load("land"); from land import EDGE
    flow = resample(np.log10(np.maximum(la["area"], 16)), N, HALF, EDGE); far_ = np.maximum(np.abs(X), np.abs(Z))
    sky = load("sky"); lit = resample(gaussian_filter(sky["sun"].astype(float), 2), N)
    n90, n28, n10, n5 = (fbm(X, Z, w, 3, seed=200 + i) for i, w in enumerate((95, 30, 11, 5))); log("fields")
    # shady side as the engine's far hills have it, so nothing changes where the near maps end
    face = (-gx * 0.6 - gz * 0.8) * up; shade = np.clip(0.5 - 0.9 * face, 0, 1); gully = sstep(0.1, 1.3, bend) + 0.6 * sstep(0.3, 4, wide); ridge = sstep(0.1, 1.1, -bend)
    hw = np.where(side > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl)); e = np.where(s >= 0, a - hw, 1e3)
    rail = lambda k: np.interp(s, r.s, gaussian_filter1d(r.has(k).astype(float), 3)); cutf = np.where(side > 0, rail("cut_r"), rail("cut_l")) * (e < 34)
    # ---------------------------------------------------------------- rock
    cliff = sstep(0.98, 1.4, m + 0.22 * n10 + 0.12 * n28); sea_cliff = (d > -8) * (d < 90) * sstep(0.75, 1.1, m + 0.15 * n10)
    crown = sstep(0.50, 0.74, n28 * 0.8 + n10 * 0.6 + 0.25 * ridge) * sstep(0.45, 0.72, m) * ridge                                         # outcrops on steep spurs
    walls = cutf * sstep(5.6, 7.4, e + 0.5 * n5) * sstep(0.55, 0.95, m) * sstep(-0.55, 0.1, n10 + 0.5)
    canyon = np.where((s > roadmod.DECK0 - 5) & (s < roadmod.DECK1 + 5) & (a < 168), sstep(0.72, 1.0, m + 0.22 * n10 + 0.12 * n28), 0)
    rock = np.clip(np.maximum.reduce([cliff, sea_cliff, crown * 0.9, walls, canyon * 0.9]), 0, 1)
    # ---------------------------------------------------------------- bare ground
    p, t, n_, _, _ = lot_frame(r); lu = (X - p[0]) * t[0] + (Z - p[1]) * t[1]; lv = (X - p[0]) * n_[0] + (Z - p[1]) * n_[1]
    lot = 1 - sstep(-3, 5, rounded(lu, lv, 4 - LOT["half_len"], 4 + LOT["half_len"], -LOT["left"], LOT["right"], 17) + 3.5 * n10 + 2 * n5)
    o0 = np.array([r.tx[0], r.tz[0]]); ou = (X - r.x[0]) * o0[0] + (Z - r.z[0]) * o0[1]; ov = -(X - r.x[0]) * o0[1] + (Z - r.z[0]) * o0[0]
    look = 1 - sstep(-3, 3, rounded(ou, ov, -16, 50, -24, 11, 10) + 3 * n10 + 1.5 * n5)
    bay = turnout(s, side); bays = (s >= 0) * (bay > 1.5) * (1 - sstep(bay + 4.5, bay + 7.5, e + 2.2 * n10 + n5)) * (0.85 + 0.3 * n10)
    y0 = np.interp(s, r.s, r.y); bank = (h - y0 > 1.2) * (e < 40)                                                                              # the cut above the road
    toe = np.where(e < 40, sstep(3.0, 5.0, e) * (1 - sstep(7.0, 11.0, e + 2.5 * n10)) * sstep(0.8, 3.0, sample_out(gr, r, s, side, hw)), 0) * (0.75 + 0.5 * n5)
    soil = bank * sstep(0.62, 0.86, m) * (1 - sstep(12, 30, e)) * (0.62 + 0.55 * n10) * (1 - walls)
    fill = (h - y0 < -0.8) * (e < 26) * sstep(0.5, 0.64, m) * (0.42 + 0.5 * n10 + 0.3 * n5)
    # where the turf has slipped
    scar = sstep(0.52, 0.78, n28 * 0.95 + n10 * 0.55 + 0.22 * sstep(0.62, 0.92, m) - 0.25 * shade) * sstep(0.55, 0.80, m) * 0.85
    bald = sstep(0.50, 0.80, ridge * 0.42 + n10 * 0.75 + n28 * 0.55) * 0.62
    small = half_size(h); tr, ways = paths(r, small, half_size(m)); tr = np.clip(gaussian_filter(tr, 0.55) * 1.6, 0, 1); tr = resample(tr, N) * (0.75 + 0.5 * n10); log("trails")
    terr = resample(g["terraces"], N) * (0.16 + 0.2 * n10)
    dirt = np.clip(np.maximum.reduce([lot, look, bays, toe, soil, fill, scar * 0.8, bald, tr, terr]), 0, 1) * (1 - rock)
    # ---------------------------------------------------------------- scrub, in patches with firm edges
    coast = np.exp(-np.maximum(d - 15, 0) / 95); ragged = np.where(e < 200, e + 26 * n28 + 9 * n10, 1e3); verge = 1 - sstep(3, 14, ragged)
    along = lambda s0, s1: sstep(s0 - 30, s0 + 30, s) * (1 - sstep(s1 - 30, s1 + 30, s))
    mile = along(1930, 2480) * (1 - sstep(10, 90, ragged)); n240 = fbm(X, Z, 240, 3, seed=204)
    field = 0.86 * shade + 0.42 * np.minimum(gully, 1.2) + 0.42 * coast + 0.12 * sstep(3.6, 4.6, flow) - 0.34 * ridge
    field += 0.75 * n240 + 0.62 * n90 + 0.52 * n28 + 0.32 * n10 + 0.12 * n5
    field = field - 0.5 * verge - 0.7 * mile - 0.3 * along(0, 430) * (1 - sstep(18, 70, ragged))
    scrub = sstep(0.92, 1.16, field) * (0.72 + 0.28 * sstep(-0.3, 0.4, n10)); thin = sstep(0.62, 0.95, field) * 0.22
    beach_h = np.where(g["beach"] > 0.35, 1.0, 0.0)
    sand = beach_h * (1 - sstep(3.0, 5.6, h + 1.0 * n10 + 1.6 * n28 + 0.6 * n5)) * (d > -40)
    blow = beach_h * sstep(0.12, 0.42, n10 + 0.4 * n28) * (1 - sstep(5, 10, h)) * (d < 130) * 0.7
    sand = np.clip(np.maximum(sand, blow) * (1 - sstep(0.75, 1.05, m)), 0, 1) * (1 - 0.8 * lot); sand = np.maximum(sand, np.where((d <= 0) & (h < 0.4), 0.85 * beach_h, 0))
    keep = (1 - rock) * (1 - 0.92 * dirt); scrub = np.maximum(scrub, thin) * keep * (1 - 0.95 * sand) * (d > 0)
    # ---------------------------------------------------------------- grass
    lush = 0.84 + 0.24 * n90 + 0.22 * n28 + 0.18 * n10 - 0.14 * ridge - 0.42 * sstep(0.75, 1.1, m) + 0.28 * verge + 0.24 * mile + 0.1 * sstep(3.4, 4.4, flow)
    grass = np.clip(lush, 0.15, 1) * (1 - rock) * (1 - 0.9 * dirt) * (1 - 0.62 * scrub) * (1 - sand) * (d > 0)
    # towards the border the maps turn into what the engine paints on the far land
    w = sstep(HALF - 260, HALF - 20, far_); big = np.clip(shade + 0.75 * n90, 0, 1); far_rock = sstep(0.34, 0.55, 1 - up); inland = d > 0
    grass, scrub, dirt, rock = (lerp(x, y * inland, w) for x, y in ((grass, 1 - big), (scrub, big * 0.9), (dirt, 0.12), (rock, far_rock)))
    c = np.stack([half_size(np.clip(v, 0, 1)) for v in (grass, scrub, dirt, rock)], -1)
    log("cover " + ", ".join(f"{n} {v:.2f}" for n, v in zip(("grass", "scrub", "dirt", "rock"), c[half_size(d) > 0].mean(0))))
    Image.fromarray(np.stack([quant(c[..., i], 24) for i in range(4)], -1)).save(os.path.join(OUT, "control.png"), optimize=True)
    green = 0.75 * sstep(4.0, 5.2, flow + 0.35 * n28) * sstep(0.0, 0.6, gully) + 0.25 * sstep(0.5, 1.1, gully + 0.3 * n28)
    green += 0.42 * sstep(0.62, 0.95, shade + 0.2 * n28) * (1 - lit * 0.4) + 0.15 * coast * n28; green = np.clip(green, 0, 1) * (d > 0) * (1 - sand)
    f = lambda v: half_size(v).astype(np.float32)
    save("cover", grass=f(grass), scrub=f(scrub), dirt=f(dirt), rock=f(rock), sand=f(sand), green=f(green), slope=f(m), gully=f(gully), ridge=f(ridge),
            shade=f(shade), coast=f(d), edge=f(np.minimum(e, 999)), flow=f(flow), hollow=f(wide), lit=f(lit), n90=f(n90), n28=f(n28))
    np.savez(os.path.join(WORK, "trails.npz"), **{f"w{i}": w_ for i, w_ in enumerate(ways)})
    view = np.stack([c[..., 0] * 210 + c[..., 1] * 70 + c[..., 2] * 150 + c[..., 3] * 120,
            c[..., 0] * 175 + c[..., 1] * 85 + c[..., 2] * 110 + c[..., 3] * 115, c[..., 0] * 95 + c[..., 1] * 45 + c[..., 2] * 75 + c[..., 3] * 110], -1)
    view = view * (0.35 + 0.75 * half_size(shade_(h)))[..., None]; sa = f(sand)[..., None]; view = view * (1 - sa) + np.array([225, 205, 160]) * sa
    view[(f(h) < 0)] = (45, 75, 95)
    Image.fromarray(np.clip(view, 0, 255).astype(np.uint8)).save(os.path.join(WORK, "dev_cover.png"))


def shade_(h):
    return shade(h, 2.0, sun=(-0.75, 0.55, 0.25))


def sample_out(gr, r, s, side, hw):
    """How high the ground stands above the road ten metres beyond the edge: tells cuts from fills."""
    q = np.arange(r.n, dtype=float); out = {}
    for sd in (-1, 1):
        w = r.hw(q, sd) + 9.5; x, y, z = r.point(q, sd * w); out[sd] = gaussian_filter1d(gr.y(x, z) - y, 3)
    return np.where(side > 0, np.interp(s, q, out[1]), np.interp(s, q, out[-1]))


# ---------------------------------------------------------------- shade of the trees
@nb.njit(parallel=False)
def crowns(h, light, dark, c, rad, sx, sy, sz, half):
    """For every crown (an ellipsoid with soft edges) the ground from which it covers the sun, and the gloom under it."""
    n = h.shape[0]; cell = 2 * half / n; hx = sx / math.hypot(sx, sz); hz = sz / math.hypot(sx, sz)
    for k in range(c.shape[0]):
        cx, cy, cz = c[k]; rx, ry = rad[k]; reach = 150.0
        x0, x1 = cx - hx * reach, cx + hx * rx; z0, z1 = cz - hz * reach, cz + hz * rx
        i0 = max(0, int((min(x0, x1) - rx - 2 + half) / cell)); i1 = min(n - 1, int((max(x0, x1) + rx + 2 + half) / cell))
        j0 = max(0, int((min(z0, z1) - rx - 2 + half) / cell)); j1 = min(n - 1, int((max(z0, z1) + rx + 2 + half) / cell))
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                x = -half + (i + 0.5) * cell; z = -half + (j + 0.5) * cell; ax = x - cx; az = z - cz
                across = abs(ax * hz - az * hx)
                if across > rx + 2: continue
                y = h[j, i]; px, py, pz = ax / rx, (y - cy) / ry, az / rx; dx, dy, dz = sx / rx, sy / ry, sz / rx; l2 = dx * dx + dy * dy + dz * dz
                t = -(px * dx + py * dy + pz * dz) / l2
                if t > 0:
                    q = (px + t * dx) ** 2 + (py + t * dy) ** 2 + (pz + t * dz) ** 2
                    if q < 1: light[j, i] *= 1 - 0.86 * math.sqrt(1 - q)
                r2 = (ax * ax + az * az) / (rx * rx)
                if r2 < 1.7 and y < cy + ry: dark[j, i] *= 1 - 0.62 * math.exp(-1.5 * r2)


def light():
    r = load_road(); gr, g, h = finished(r); co = load("cover"); sky = load("sky"); I = json.load(open(os.path.join(OUT, "instances.json"))); box = models()
    P = np.array(I["pos"], float).reshape(-1, 3) / 100; Sc = np.array(I["scale"], float) / 1000; T = np.array(I["type"]); li = np.ones((N, N))
    da = np.ones((N, N)); names = np.array(I["types"])[T]
    big = np.array([n.startswith(("oak", "cypress")) for n in names]); lo = np.array([box[n][0] if n in box else (0, 0, 0) for n in names])
    hi = np.array([box[n][1] if n in box else (0, 0, 0) for n in names])
    w = (hi - lo) * Sc[:, None]; q = np.array([n.startswith("cypress") for n in names]); cy = P[:, 1] + hi[:, 1] * Sc * np.where(q, 0.66, 0.62)
    rad = np.stack([np.maximum(w[:, 0], w[:, 2]) * 0.42, hi[:, 1] * Sc * 0.36], -1)
    crowns(h, li, da, np.stack([P[:, 0], cy, P[:, 2]], -1)[big], rad[big], *SUN, HALF); log("crowns", int(big.sum()))
    small = np.array([n.startswith(("shrub", "agave", "rock", "outcrop", "cliff")) for n in names]) & (np.maximum(w[:, 0], w[:, 2]) > 0.8); area = w[:, 0] * w[:, 2]
    i, j = ((P[:, 0] + HALF) / 2).astype(int), ((P[:, 2] + HALF) / 2).astype(int); ok = small & (i >= 0) & (i < N) & (j >= 0) & (j < N)
    cov = np.zeros((N, N)); np.add.at(cov, (j[ok], i[ok]), area[ok] / 4)
    da *= 1 - 0.42 * np.clip(gaussian_filter(np.minimum(cov, 3), 0.7), 0, 1); tree = 1 - li * da
    under = sstep(0.15, 0.7, 1 - da); green = np.clip(co["green"] + 0.35 * half_size(under), 0, 1)
    c = [np.clip(sky["sky"], 0, 1), half_size(np.clip(tree, 0, 1)), co["sand"], green]
    Image.fromarray(np.stack([quant(c[0], 40), quant(c[1], 24), quant(c[2], 20), quant(c[3], 16)], -1)).save(os.path.join(OUT, "light.png"), optimize=True)
    size = os.path.getsize(os.path.join(OUT, "light.png")) / 1e6
    log(f"light.png: sky {c[0].mean():.2f}, shade {c[1].mean():.3f}, sand {c[2].mean():.3f}, green {c[3].mean():.2f}, {size:.2f} MB")
    Image.fromarray((np.stack([c[0], 1 - c[1], 1 - c[3]], -1) * 255).astype(np.uint8)).save(os.path.join(WORK, "dev_light.png"))


if __name__ == "__main__":
    for k in sys.argv[1:] or ["sun", "cover"]:
        dict(sun=sun, cover=cover, light=light)[k]()
    for f in ("sunvis.png", "control.png", "light.png"):
        if os.path.exists(os.path.join(OUT, f)): log(f, f"{os.path.getsize(os.path.join(OUT, f)) / 1e6:.2f} MB")
