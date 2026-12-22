"""Shared helpers for the tiling surface textures (docs/CONTRACTS.md, section 7).

Conventions
  * arrays are top-down (row 0 = top of the image); u runs right, v (direction of travel) runs up the image.
  * colour is worked on in linear light and written as sRGB; heights are metres; slopes are dh/du and dh/d(up).
  * every generator writes <name>_a.webp (RGB sRGB base colour, A = height, mean 0.5) and
    <name>_n.jpg (R, G = OpenGL normal xy, B = roughness) and a record in public/assets/tex/tex.json.
"""
from __future__ import annotations
import os, sys, math, json, time, fcntl

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WORK = os.environ.get("DK_WORK") or os.path.join(ROOT, ".cache", "art")
os.makedirs(WORK, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(WORK, "numba"))
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
sys.path.insert(0, os.path.join(ROOT, "art", "lib"))

import numpy as np
import numba as nb
from scipy import fft as sfft
from scipy import ndimage as ndi
from PIL import Image

TEX = os.path.join(ROOT, "public", "assets", "tex")
THREADS = int(os.environ.get("DK_THREADS", "2"))
nb.set_num_threads(max(1, min(THREADS, nb.config.NUMBA_NUM_THREADS)))
_T0 = time.time()


def log(*a):
    print(f"[tex {time.time() - _T0:6.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- colour
def srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055).astype(np.float32)


def lin(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb8(r, g, b):
    """0..255 sRGB triple -> linear float triple."""
    return lin(np.array([r, g, b], np.float32) / 255.0)


def lum(c):
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- periodic noise
@nb.njit(inline="always")
def _h2(ix, iy, seed):
    h = np.uint32(ix) * np.uint32(374761393) + np.uint32(iy) * np.uint32(668265263) + np.uint32(seed) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(15))) * np.uint32(2246822519)
    return h ^ (h >> np.uint32(16))


@nb.njit(inline="always")
def _u01(h):
    return (h & np.uint32(0xFFFFFF)) / 16777216.0


@nb.njit(inline="always")
def _grad(h, x, y):
    a = (h & np.uint32(0xFFFF)) * (6.283185307 / 65536.0)
    return math.cos(a) * x + math.sin(a) * y


@nb.njit(parallel=True, fastmath=True, cache=True)
def _gnoise(u, v, cx, cy, seed, out):
    """Adds nothing, writes gradient noise (about -1..1) sampled at u, v (tile units); lattice cx by cy wraps."""
    H, W = u.shape
    for j in nb.prange(H):
        for i in range(W):
            x = u[j, i] * cx; y = v[j, i] * cy
            fx = math.floor(x); fy = math.floor(y)
            dx = x - fx; dy = y - fy
            x0 = int(fx) % cx; y0 = int(fy) % cy
            x1 = (x0 + 1) % cx; y1 = (y0 + 1) % cy
            sx = dx * dx * dx * (dx * (dx * 6 - 15) + 10); sy = dy * dy * dy * (dy * (dy * 6 - 15) + 10)
            a = _grad(_h2(x0, y0, seed), dx, dy); b = _grad(_h2(x1, y0, seed), dx - 1, dy)
            c = _grad(_h2(x0, y1, seed), dx, dy - 1); d = _grad(_h2(x1, y1, seed), dx - 1, dy - 1)
            ab = a + (b - a) * sx; cd = c + (d - c) * sx
            out[j, i] = (ab + (cd - ab) * sy) * 1.5


_GRID = {}


def grid(n, m=None):
    """u, v (up) sample positions of an n x m image in tile units."""
    m = m or n
    if (n, m) not in _GRID:
        _GRID.clear()
        u = np.broadcast_to((np.arange(m, dtype=np.float32) + 0.5) / m, (n, m)).copy()
        v = np.broadcast_to(1.0 - (np.arange(n, dtype=np.float32)[:, None] + 0.5) / n, (n, m)).copy()
        _GRID[(n, m)] = (u, v)
    return _GRID[(n, m)]


def noise(n, cells, seed=0, uv=None):
    """Periodic gradient noise.  cells: int or (cells_u, cells_v)."""
    cu, cv = (cells, cells) if np.isscalar(cells) else cells
    u, v = uv if uv is not None else grid(n)
    out = np.empty(u.shape, np.float32)
    _gnoise(u, v, int(cu), int(cv), int(seed), out)
    return out


def fbm(n, cells, octaves=5, gain=0.5, seed=0, uv=None, ridged=False):
    cu, cv = (cells, cells) if np.isscalar(cells) else cells
    s = 0.0; a = 1.0; t = 0.0
    for o in range(octaves):
        k = noise(n, (cu << o, cv << o), seed + 101 * o, uv)
        if ridged:
            k = 1.0 - 2.0 * np.abs(k)
        s = s + a * k; t += a * a; a *= gain
    return (s / math.sqrt(t)).astype(np.float32)


def warp(uv, du, dv):
    return ((uv[0] + du).astype(np.float32), (uv[1] + dv).astype(np.float32))


@nb.njit(parallel=True, fastmath=True, cache=True)
def _worley(u, v, cx, cy, seed, jitter, F1, F2, ID):
    H, W = u.shape
    for j in nb.prange(H):
        for i in range(W):
            x = u[j, i] * cx; y = v[j, i] * cy
            ix = int(math.floor(x)); iy = int(math.floor(y))
            b1 = 1e9; b2 = 1e9; bid = 0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    qx = (ix + ox) % cx; qy = (iy + oy) % cy
                    h = _h2(qx, qy, seed)
                    px = ix + ox + 0.5 + (_u01(h) - 0.5) * jitter - x
                    py = iy + oy + 0.5 + (_u01(_h2(qx, qy, seed + 7)) - 0.5) * jitter - y
                    d = px * px + py * py
                    if d < b1:
                        b2 = b1; b1 = d; bid = qy * cx + qx
                    elif d < b2:
                        b2 = d
            F1[j, i] = math.sqrt(b1); F2[j, i] = math.sqrt(b2); ID[j, i] = bid


def worley(n, cells, seed=0, jitter=1.0, uv=None):
    """F1, F2 (cell units), nearest cell id."""
    cu, cv = (cells, cells) if np.isscalar(cells) else cells
    u, v = uv if uv is not None else grid(n)
    a = np.empty(u.shape, np.float32); b = np.empty(u.shape, np.float32); c = np.empty(u.shape, np.int32)
    _worley(u, v, int(cu), int(cv), int(seed), float(jitter), a, b, c)
    return a, b, c


# ---------------------------------------------------------------- filters (all wrap around)
def _freq(n, m):
    fy = sfft.fftfreq(n, 1.0 / n).astype(np.float32)[:, None]      # cycles per tile
    fx = sfft.rfftfreq(m, 1.0 / m).astype(np.float32)[None, :]
    return fx, fy


def spectral_filter(a, fn):
    """Multiplies the spectrum by fn(fx, fy); frequencies in cycles per tile."""
    a = np.asarray(a, np.float32)
    F = sfft.rfft2(a, workers=THREADS)
    fx, fy = _freq(*a.shape)
    F *= fn(fx, fy).astype(np.float32)
    return sfft.irfft2(F, s=a.shape, workers=THREADS).astype(np.float32)


def blur(a, sigma, sigma_v=None):
    """Periodic Gaussian blur, sigma in texels (u, then optionally v)."""
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma, sigma_v) for i in range(a.shape[2])], -1)
    sv = sigma if sigma_v is None else sigma_v
    n, m = a.shape
    if max(sigma, sv) < 12:
        return ndi.gaussian_filter(np.asarray(a, np.float32), (sv, sigma), mode="wrap", truncate=3.5)
    return spectral_filter(a, lambda fx, fy: np.exp(-2 * np.pi ** 2 * ((fx * sigma / m) ** 2 + (fy * sv / n) ** 2)))


def spectral_noise(n, fn, seed=0):
    """Gaussian noise shaped by amplitude fn(fx, fy), zero mean, unit deviation."""
    rng = np.random.default_rng(seed)
    a = spectral_filter(rng.standard_normal((n, n), dtype=np.float32), fn)
    a -= a.mean()
    return (a / a.std()).astype(np.float32)


def band(n, lo, hi, beta=1.5, seed=0):
    """Isotropic noise between lo and hi cycles per tile (soft ends), amplitude falling as f^-beta; unit deviation.
    No lattice, so no axis-aligned creases; use it for forms wider than a hand."""
    def fn(fx, fy):
        f = np.sqrt(fx * fx + fy * fy) + 1e-6
        return np.where(f < 0.5, 0, f ** -beta * (1 - np.exp(-(f / lo) ** 4)) * np.exp(-(f / hi) ** 2))
    return spectral_noise(n, fn, seed)


def highpass_gain(a, wave_m, tile_m, keep=0.1, power=2.0):
    """Removes structure longer than wave_m so that the tile does not show its repeat; keep = fraction left."""
    f0 = tile_m / wave_m
    def fn(fx, fy):
        r = np.sqrt(fx * fx + fy * fy)
        g = 1.0 - (1.0 - keep) * np.exp(-(r / f0) ** power)
        g[0, 0] = 1.0
        return g
    return spectral_filter(a, fn)


def flatten_color(rgb, wave_m, tile_m, keep=0.1):
    """Divides out slow brightness and hue changes."""
    out = np.empty_like(rgb)
    s = wave_m / tile_m * rgb.shape[0] / 4.4
    for c in range(3):
        l = blur(rgb[..., c], s); m = float(rgb[..., c].mean())
        out[..., c] = rgb[..., c] * (m / np.maximum(l, 1e-4)) ** (1 - keep)
    return out


def tame(rgb, tile_m, sizes=(0.018, 0.04, 0.08), knee=1.1, limit=2.0):
    """Pulls in the few spots that are much darker, paler or redder than the rest at the given sizes (m), because those are
    what the eye picks out when a tile repeats.  Everything within `knee` deviations is left alone."""
    out = rgb.copy(); n = rgb.shape[0]
    for sz in sizes:
        for c in range(3):
            d = np.log(np.maximum(blur(out[..., c], sz / tile_m * n / 2.0), 1e-4)); d -= d.mean(); s = float(d.std()) + 1e-6
            a = np.abs(d); k, l = knee * s, limit * s
            lim = np.where(a <= k, a, k + (l - k) * np.tanh((a - k) / (l - k)))
            out[..., c] *= np.exp(np.sign(d) * (lim - a))
    return out


def edt_wrap(mask, pad=64):
    """Distance (texels) to the nearest False texel, wrapping."""
    p = np.pad(mask, pad, mode="wrap")
    return ndi.distance_transform_edt(p)[pad:-pad, pad:-pad].astype(np.float32)


def slopes(h, px):
    """dh/du and dh/d(up) of a height map with texel size px (same unit as h)."""
    sx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * (0.5 / px)
    su = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * (0.5 / px)
    return sx.astype(np.float32), su.astype(np.float32)


def down(a, f):
    if f == 1:
        return a
    n, m = a.shape[0] // f, a.shape[1] // f
    if a.ndim == 2:
        return a.reshape(n, f, m, f).mean((1, 3)).astype(np.float32)
    return a.reshape(n, f, m, f, a.shape[2]).mean((1, 3)).astype(np.float32)


def soft_limit(sx, sy, smax):
    """Compresses steep slopes: a texel cannot show more than about atan(smax)."""
    k = 1.0 / np.sqrt(1.0 + (sx * sx + sy * sy) / (smax * smax))
    return sx * k, sy * k


def normal_xy(sx, su):
    k = 1.0 / np.sqrt(1.0 + sx * sx + su * su)
    return -sx * k, -su * k


# ---------------------------------------------------------------- output
def save_webp(path, rgba01, quality=86, alpha_quality=80, lossless=False):
    a = (np.clip(rgba01, 0, 1) * 255 + 0.5).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(a).save(path, quality=quality, method=6, exact=True, alpha_quality=alpha_quality, lossless=lossless)
    return os.path.getsize(path) / 1e6


PREVIEW = "TEX_N" in os.environ            # half-size trial build: goes to DK_WORK/prev, never to public/


def record(name, **kw):
    """Merges facts about a texture into tex.json (several scripts may run at the same time)."""
    path = os.path.join(TEX, "tex.json")
    os.makedirs(TEX, exist_ok=True)
    with open(os.path.join(WORK, "tex.json.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = json.load(open(path)) if os.path.exists(path) else {}
        d[name] = kw
        with open(path + ".tmp", "w") as f:
            json.dump(dict(sorted(d.items())), f, indent=1)
        os.replace(path + ".tmp", path)


def match_mean(rgb, target8, weight=None):
    """Scales linear colour so that its mean is the palette colour (what a far mip level shows)."""
    t = rgb8(*target8)
    return rgb * (t / rgb.reshape(-1, 3).mean(0))


def save_set(name, tile_m, rgb, h, sx, su, rough, hrange, quality=82, levels=0, nq=80, out=None):
    """rgb linear, h metres, slopes, roughness 0..1.  hrange = metres covered by the alpha channel 0..1.
    levels: steps kept in the height channel (it is stored losslessly, noise in it is expensive), 0 = all 256."""
    out = out or (os.path.join(WORK, "prev") if PREVIEW else TEX); os.makedirs(out, exist_ok=True)
    alpha_quality = 100
    c8 = np.clip(srgb(rgb), 30 / 255, 240 / 255)
    a = 0.5 + (h - h.mean()) / hrange
    if levels:
        a = np.round(a * levels) / levels
    clip = float(((a < 0) | (a > 1)).mean())
    pa = os.path.join(out, f"{name}_a.webp"); pn = os.path.join(out, f"{name}_n.jpg")
    mb_a = save_webp(pa, np.dstack([c8, a]), quality, alpha_quality)
    nx, ny = normal_xy(sx, su)
    n = np.dstack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, rough])
    Image.fromarray((np.clip(n, 0, 1) * 255 + 0.5).astype(np.uint8)).save(pn, quality=nq, subsampling=0, optimize=True, progressive=True)
    mb_n = os.path.getsize(pn) / 1e6
    mean = srgb(lin(c8).reshape(-1, 3).mean(0)) * 255
    var = float((nx * nx + ny * ny).mean())
    info = dict(tile=tile_m, size=int(h.shape[0]), heightRange=round(float(hrange), 5),
                meanColor=[int(round(float(x))) for x in mean], meanRoughness=round(float(rough.mean()), 3),
                normalVariance=round(var, 4), mb=[round(mb_a, 2), round(mb_n, 2)])
    if out == TEX:
        record(name, **info)
    else:
        json.dump(info, open(os.path.join(out, f"{name}.json"), "w"))
    log(f"{name}: {info}  alpha clipped {clip * 100:.3f}%  alpha p1..p99 {np.percentile(a, 1):.2f}..{np.percentile(a, 99):.2f}"
        f"  rough p5..p95 {np.percentile(rough, 5):.2f}..{np.percentile(rough, 95):.2f}")
    return info


def load_set(name, folder=None):
    """-> linear rgb, height 0..1, nx, ny, rough"""
    folder = folder or TEX
    a = np.asarray(Image.open(os.path.join(folder, f"{name}_a.webp")).convert("RGBA"), np.float32) / 255
    n = np.asarray(Image.open(os.path.join(folder, f"{name}_n.jpg")).convert("RGB"), np.float32) / 255
    return lin(a[..., :3]), a[..., 3], n[..., 0] * 2 - 1, n[..., 1] * 2 - 1, n[..., 2]
