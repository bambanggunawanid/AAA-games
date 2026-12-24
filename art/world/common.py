"""Shared by all stages of the world generator: frames, paths, noise, rasters and the road as arrays.

World frame (docs/CONTRACTS.md): Y up, metres, +x east, -x west (the sea), +z south.  Rasters are indexed [row, col] = [z, x],
row 0 is north, texel centres at -half + (i + 0.5) * size / n.
"""
from __future__ import annotations
import json, math, os, re, tempfile, time
import numpy as np
import numba as nb
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("DK_OUT", os.path.join(ROOT, "public", "assets", "world"))
MODELS = os.path.join(ROOT, "public", "assets", "models")
WORK = os.environ.get("DK_WORK", os.path.join(tempfile.gettempdir(), "dk-world"))
THREADS = max(1, int(os.environ.get("DK_THREADS", "2")))
nb.set_num_threads(min(THREADS, nb.get_num_threads()))
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)

HALF, N = 2048.0, 2048                       # near world
FHALF, FN = 16384.0, 1024                    # far world
with open(os.path.join(ROOT, "src", "engine", "evening.ts")) as _f: _up = math.radians(float(re.search(r"height: ([0-9.]+)", _f.read())[1]))      # the engine says how high the sun stands
SUN = np.array([-0.932 / math.hypot(0.932, 0.303) * math.cos(_up), math.sin(_up), 0.303 / math.hypot(0.932, 0.303) * math.cos(_up)])
SUN_H = SUN[[0, 2]] / np.hypot(SUN[0], SUN[2])      # horizontal direction to the sun, (x, z)
SUN_TAN = SUN[1] / np.hypot(SUN[0], SUN[2])
G = 9.81
SHOULDER, BLEND, FALL = 2.2, 6.0, 0.05       # corridor: shoulder width, end of the blend zone (both from the asphalt edge), shoulder fall
F = dict(rail_l=1, rail_r=2, bridge=4, cut_l=8, cut_r=16, canopy=32, sea_l=64, sea_r=128, hairpin=256)

_t0 = time.time()


def log(*a):
    print(f"[world {time.time() - _t0:6.1f}s]", *a, flush=True)


def save(name, **arrays):
    np.savez(os.path.join(WORK, name + ".npz"), **arrays)


def load(name):
    with np.load(os.path.join(WORK, name + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def axis(n, half):
    return -half + (np.arange(n) + 0.5) * 2 * half / n


def grid(n, half):
    a = axis(n, half)
    return np.meshgrid(a, a)                 # X, Z


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


# ---------------------------------------------------------------- noise
_ang = np.arange(256) * 2 * np.pi / 256
_GX, _GY = np.cos(_ang), np.sin(_ang)


@nb.njit(inline="always")
def _hash(i, j, seed):
    h = (i * 374761393 + j * 668265263 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
    return h ^ (h >> 16)


@nb.njit
def _gn(x, y, seed):
    i, j = math.floor(x), math.floor(y)
    fx, fy = x - i, y - j
    i, j = int(i), int(j)
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10); v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a = _hash(i, j, seed) & 255; b = _hash(i + 1, j, seed) & 255; c = _hash(i, j + 1, seed) & 255; d = _hash(i + 1, j + 1, seed) & 255
    na = _GX[a] * fx + _GY[a] * fy; nb_ = _GX[b] * (fx - 1) + _GY[b] * fy
    nc = _GX[c] * fx + _GY[c] * (fy - 1); nd = _GX[d] * (fx - 1) + _GY[d] * (fy - 1)
    return 1.5 * ((na + (nb_ - na) * u) * (1 - v) + (nc + (nd - nc) * u) * v)


@nb.njit(parallel=True)
def _fbm(x, y, freq, octaves, gain, lac, seed, mode):
    out = np.empty(x.size)
    for k in nb.prange(x.size):
        px, py = x[k] * freq, y[k] * freq
        s = 0.0; a = 1.0; n = 0.0; prev = 1.0
        for o in range(octaves):
            v = _gn(px + 17.3 * o, py - 9.1 * o, seed + 101 * o)
            if mode == 1:                                    # ridged
                v = 1 - abs(v) * 1.25
                v = max(v, 0.0) ** 2 * prev; prev = min(1.0, v * 1.6)
            elif mode == 2:                                  # billow
                v = abs(v) * 1.6 - 0.5
            s += a * v; n += a; a *= gain
            px, py = (px * 0.8 - py * 0.6) * lac, (px * 0.6 + py * 0.8) * lac
        out[k] = s / n
    return out


def fbm(x, y, size, octaves=5, gain=0.5, lac=2.03, seed=0, mode=0):
    """Gradient noise, feature size in metres, about -1..1.  mode 1 = ridged 0..1, 2 = billow."""
    x = np.asarray(x, float); y = np.broadcast_to(np.asarray(y, float), x.shape)
    return _fbm(x.ravel(), y.ravel().copy(), 1.0 / size, octaves, gain, lac, seed, mode).reshape(x.shape)


@nb.njit(parallel=True)
def _bilin(a, u, v):
    h, w = a.shape; out = np.empty(u.size)
    for k in nb.prange(u.size):
        x = min(max(u[k], 0.0), w - 1.0); y = min(max(v[k], 0.0), h - 1.0)
        i = min(int(x), w - 2); j = min(int(y), h - 2); fx = x - i; fy = y - j
        out[k] = (a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy
    return out


def sample(a, x, z, half=HALF):
    """Bilinear lookup of a raster at world points, the way the engine reads it (clamped at the edge)."""
    x = np.asarray(x, float); z = np.asarray(z, float); n = a.shape[0]
    return _bilin(np.asarray(a, float), ((x.ravel() + half) * n / (2 * half) - 0.5), ((z.ravel() + half) * n / (2 * half) - 0.5)).reshape(x.shape)


@nb.njit(parallel=True)
def _bicub(a, u, v):
    h, w = a.shape; out = np.empty(u.size)
    for k in nb.prange(u.size):
        x = min(max(u[k], 0.0), w - 1.0); y = min(max(v[k], 0.0), h - 1.0)
        i = min(int(x), w - 2); j = min(int(y), h - 2); fx = x - i; fy = y - j
        r = 0.0
        for m in range(-1, 3):
            q = min(max(j + m, 0), h - 1)
            p0 = a[q, max(i - 1, 0)]; p1 = a[q, i]; p2 = a[q, i + 1]; p3 = a[q, min(i + 2, w - 1)]
            row = p1 + 0.5 * fx * (p2 - p0 + fx * (2 * p0 - 5 * p1 + 4 * p2 - p3 + fx * (3 * (p1 - p2) + p3 - p0)))
            t = abs(m - fy)
            wt = (1.5 * t - 2.5) * t * t + 1 if t < 1 else ((-0.5 * t + 2.5) * t - 4) * t + 2
            r += row * wt
        out[k] = r
    return out


def resample(a, n, half=HALF, src_half=None):
    """Bicubic resize of a raster to n x n texels covering [-half, half] (which may be a part of the source)."""
    src_half = src_half or half
    X, Z = grid(n, half); m = a.shape[0]
    return _bicub(np.asarray(a, float), ((X.ravel() + src_half) * m / (2 * src_half) - 0.5), ((Z.ravel() + src_half) * m / (2 * src_half) - 0.5)).reshape(n, n)


def slope(h, cell):
    gz, gx = np.gradient(h, cell)
    return gx, gz, np.hypot(gx, gz)


def quant(x, levels):
    """0..1 mask to 8 bit with few levels: smooth masks compress far better and look the same after filtering."""
    return (np.round(np.clip(x, 0, 1) * levels) * 255 / levels + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- road
class Road:
    """track.json columns as arrays, plus tangents, right vectors and curvature."""

    def __init__(self, data):
        self.data = data; c = data["cols"]
        for k, v in c.items():
            setattr(self, k, np.asarray(v, int if k == "flags" else float))
        self.n = data["count"]; self.s = np.arange(self.n) * float(data["step"])
        gx, gy, gz = np.gradient(self.x), np.gradient(self.y), np.gradient(self.z)
        p = np.hypot(gx, gz); self.tx, self.tz = gx / p, gz / p; self.grade = gy / np.sqrt(p * p + gy * gy)
        self.rx, self.rz = -self.tz, self.tx
        self.yaw = np.unwrap(np.arctan2(self.tx, self.tz))
        self.kappa = -np.gradient(self.yaw) / p
        self.bridge = data["bridge"]

    def has(self, name):
        return (self.flags & F[name]) != 0

    def point(self, s, d=0.0):
        """World x, y (road plane), z at road coordinates."""
        i = lambda a: np.interp(s, self.s, a)
        tx, tz = i(self.tx), i(self.tz); q = np.hypot(tx, tz)
        return i(self.x) - tz / q * d, i(self.y) - np.tan(i(self.bank)) * d, i(self.z) + tx / q * d

    def hw(self, s, side):
        return np.interp(s, self.s, self.hwr if side > 0 else self.hwl)


def load_road(path=None):
    with open(path or os.path.join(OUT, "track.json")) as f:
        return Road(json.load(f))


@nb.njit(parallel=True)
def _nearest(X, Z, rx, rz, tx, tz, reach, skip):
    """Per texel the nearest and second nearest pass: index (float) and signed offset.  Passes closer than `skip` samples count as one."""
    h, w = X.shape; n = rx.size; cell = 64.0
    S = np.full((h, w, 2), -1.0, np.float32); D = np.full((h, w, 2), 1e9, np.float32)
    for r in nb.prange(h):
        for c in range(w):
            x, z = X[r, c], Z[r, c]; best = reach * reach; bi = -1; i = 0
            while i < n:                                      # stride by distance: samples are at most 1 m apart
                d2 = (rx[i] - x) ** 2 + (rz[i] - z) ** 2
                if d2 < best: best = d2; bi = i
                i += max(1, int(math.sqrt(d2) - math.sqrt(best)))
            if bi < 0: continue
            for m in range(2):
                if m == 1:
                    best = reach * reach; bj = -1; i = 0; prev = bi
                    while i < n:
                        if abs(i - prev) < skip: i = prev + skip if i <= prev else i + 1; continue
                        d2 = (rx[i] - x) ** 2 + (rz[i] - z) ** 2
                        if d2 < best: best = d2; bj = i
                        i += max(1, int(math.sqrt(d2) - math.sqrt(best)))
                    if bj < 0: break
                    # a local minimum only, not the end of the skipped window
                    if abs(bj - prev) == skip: break
                    bi = bj
                u = (x - rx[bi]) * tx[bi] + (z - rz[bi]) * tz[bi]
                sg = -(x - rx[bi]) * tz[bi] + (z - rz[bi]) * tx[bi]
                S[r, c, m] = min(max(bi + u, 0.0), n - 1.0)
                D[r, c, m] = math.sqrt(best) if sg >= 0 else -math.sqrt(best)
                if abs(u) <= 1.0: D[r, c, m] = sg             # inside the road's length: the exact offset
    return S, D


def nearest(road, X, Z, reach=150.0, skip=60):
    return _nearest(X, Z, road.x, road.z, road.tx, road.tz, reach, skip)


# ---------------------------------------------------------------- pictures for our own eyes
def shade(h, cell, sun=(-0.6, 0.55, -0.58), z=1.0):
    gx, gz, _ = slope(h * z, cell)
    n = np.stack([-gx, np.ones_like(h), -gz], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip((n * np.array(sun)).sum(-1), 0, 1)


def save_png(path, a):
    Image.fromarray(np.asarray(a)).save(path, optimize=True)
    log("wrote", os.path.relpath(path, ROOT) if path.startswith(ROOT) else path, f"{os.path.getsize(path) / 1e6:.2f} MB")


# ---------------------------------------------------------------- the finished ground, as the engine puts it together
class Ground:
    """Height map plus road corridor, the same arithmetic as src/engine/land.ts.  `y` is the surface the player sees."""

    def __init__(self, r, h, s, off):
        self.r, self.h = r, h.astype(float); s = s.astype(float); a = np.abs(off).astype(float); near_ = (s >= 0) & (a < 26); side = np.sign(off)
        hw = np.where(side > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl)); e = np.where(near_, a - hw, 60.0)
        plane = np.interp(s, r.s, r.y) - side * a * np.tan(np.interp(s, r.s, r.bank)) - np.clip(e, 0, BLEND) * FALL
        deck = r.has("bridge")[np.clip(s.astype(int), 0, r.n - 1)] & near_
        self.edge = np.where(deck, np.maximum(e, 7), e); self.add = np.where(near_, np.clip(plane - self.h, -6, 6), 0)

    def raster(self):
        """Finished surface on the 2 m grid (without the bridge deck)."""
        return self.h + self.add * (1 - sstep(SHOULDER, BLEND, self.edge))

    def y(self, x, z):
        from scipy.ndimage import map_coordinates
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        if x.ndim == 0: return self.y(x[None], z[None])[0]
        # beyond the road mesh the shader draws a B-spline through the texels
        u = (z + HALF) * N / (2 * HALF) - 0.5, (x + HALF) * N / (2 * HALF) - 0.5; e = sample(self.edge, x, z)
        smooth = map_coordinates(self.h, u, order=3, prefilter=False, mode="nearest")
        return np.where(e < BLEND, sample(self.h, x, z) + sample(self.add, x, z) * (1 - sstep(SHOULDER, BLEND, e)), smooth)

    def normal(self, x, z, step=1.5):
        gx = (self.y(x + step, z) - self.y(x - step, z)) / (2 * step); gz = (self.y(x, z + step) - self.y(x, z - step)) / (2 * step)
        n = np.stack([-gx, np.ones_like(gx), -gz], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True)


def load_ground(r):
    g = load("ground"); return Ground(r, g["h"], g["s"], g["off"]), g


# size of every model: lowest and highest corner, from the finished files, or as the contract describes them while a file is missing
NOMINAL = dict( oak_a=((-7, -0.5, -6.3), (7, 9.1, 6.3)), oak_b=((-5.5, -0.5, -5.5), (5.5, 7.8, 5.5)), oak_c=((-6, -0.5, -5), (6, 8, 5)),
        cypress_a=((-4, -0.5, -4), (5, 11, 4)), cypress_b=((-3.5, -0.5, -3.5), (5.5, 9, 3.5)), shrub_sage=((-0.6, 0, -0.6), (0.6, 0.9, 0.6)),
        shrub_coyote=((-0.9, 0, -0.9), (0.9, 1.3, 0.9)), shrub_chamise=((-0.8, 0, -0.8), (0.8, 1.4, 0.8)), shrub_toyon=((-1.2, 0, -1.2), (1.2, 2.2, 1.2)),
        shrub_dry=((-0.6, 0, -0.6), (0.6, 0.8, 0.6)), agave_a=((-0.7, 0, -0.7), (0.7, 0.8, 0.7)), pebbles_a=((-0.6, -0.05, -0.6), (0.6, 0.1, 0.6)),
        seastack_a=((-10, -6, -8), (10, 24, 8)), seastack_b=((-8, -6, -8), (8, 16, 8)), seastack_c=((-6, -6, -6), (6, 12, 6)),
        guardrail=((-0.12, -0.6, -2.0), (0.35, 0.8, 2.0)), wagon=((-0.9, 0, -2.4), (0.9, 1.5, 2.4)), van=((-0.95, 0, -2.4), (0.95, 2.1, 2.4)),
        pickup=((-0.95, 0, -2.6), (0.95, 1.8, 2.6)))
NOMINAL.update({f"rock_{k}": ((-0.5, -0.3, -0.5), (0.5, 0.45, 0.5)) for k in "abcdef"}); NOMINAL.update({f"outcrop_{k}": ((-2, -0.8, -1.6), (2, 2.4, 1.6)) for k in "ab"})
NOMINAL.update({f"cliff_{k}": ((-4.7, -0.6, -1.5), (4.7, 5.3, 1.4)) for k in "abcd"})
NOMINAL.update({k: ((-1.15, -1.2, -0.2), (1.15, 9.6, 0.4)) for k in ("pole", "pole_transformer")})
NOMINAL.update({k: ((-0.42, -0.3, -0.06), (0.42, 2.5, 0.06)) for k in ("sign_turn_l", "sign_turn_r", "sign_hairpin_l", "sign_hairpin_r", "sign_winding",
        "sign_grade", "sign_speed")})
NOMINAL.update({k: ((-0.32, -0.3, -0.06), (0.32, 1.9, 0.06)) for k in ("chevron", "chevron_l")})
NOMINAL.update(guardrail_end=((-0.2, -0.6, 0), (0.35, 0.8, 1.2)), delineator=((-0.06, -0.2, -0.05), (0.06, 1.0, 0.05)),
        fence=((-1.5, -0.3, -0.08), (1.5, 1.25, 0.08)), cone=((-0.19, 0, -0.19), (0.19, 0.72, 0.19)), haybale=((-0.52, 0, -0.24), (0.52, 0.4, 0.24)),
        mailbox=((-0.15, -0.3, -0.3), (0.15, 1.3, 0.3)), trash_can=((-0.32, 0, -0.32), (0.32, 1.0, 0.32)), boulder_sign=((-1.1, -0.2, -0.3), (1.1, 1.5, 0.3)))


def models():
    """name -> (low corner, high corner) of the finest level."""
    import glob, re, struct
    out = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in NOMINAL.items()}
    for f in sorted(glob.glob(os.path.join(MODELS, "*.glb"))):
        with open(f, "rb") as fo:
            head = fo.read(20); j = json.loads(fo.read(struct.unpack("<I", head[12:16])[0]))
        for nd in j.get("nodes", []):
            m = re.match(r"(.+)_LOD0$", nd.get("name", ""))
            if not m or "mesh" not in nd: continue
            ps = [j["accessors"][p["attributes"]["POSITION"]] for p in j["meshes"][nd["mesh"]]["primitives"]]
            out[m[1]] = (np.min([p["min"] for p in ps], 0), np.max([p["max"] for p in ps], 0))
    return out
