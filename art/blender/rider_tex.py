"""UV-space work for the riders: rasteriser, normal transfer in tangent space, height-field details, the emblem, noise.

Images are top-down float arrays (row 0 is v=1). Heights are in metres, positive outwards.
"""
from __future__ import annotations
import math, os
import numpy as np
import numba as nb
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage as ndi
import rider_lib as R
from rider_lib import log


# ------------------------------------------------------------------------------------------------ rasteriser
@nb.njit(cache=True, fastmath=True)
def _raster(uv, H, W, tid, bar, grow):
    for t in range(len(uv)):
        x0 = uv[t, 0, 0] * W - 0.5; y0 = (1 - uv[t, 0, 1]) * H - 0.5; x1 = uv[t, 1, 0] * W - 0.5; y1 = (1 - uv[t, 1, 1]) * H - 0.5; x2 = uv[t, 2, 0] * W - 0.5; y2 = (1 - uv[t, 2, 1]) * H - 0.5
        den = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(den) < 1e-12: continue
        e0 = math.hypot(x2 - x1, y2 - y1); e1 = math.hypot(x0 - x2, y0 - y2); e2 = math.hypot(x1 - x0, y1 - y0); a = abs(den)
        g0 = -grow * e0 / a; g1 = -grow * e1 / a; g2 = -grow * e2 / a
        for y in range(max(0, int(math.ceil(min(y0, y1, y2) - grow))), min(H - 1, int(math.floor(max(y0, y1, y2) + grow))) + 1):
            for x in range(max(0, int(math.ceil(min(x0, x1, x2) - grow))), min(W - 1, int(math.floor(max(x0, x1, x2) + grow))) + 1):
                b1 = ((x - x0) * (y2 - y0) - (y - y0) * (x2 - x0)) / den; b2 = ((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / den; b0 = 1 - b1 - b2
                if b0 >= g0 and b1 >= g1 and b2 >= g2:
                    m = min(b0, b1, b2)
                    if tid[y, x] < 0 or m > bar[y, x, 3]:
                        tid[y, x] = t; bar[y, x, 0] = b0; bar[y, x, 1] = b1; bar[y, x, 2] = b2; bar[y, x, 3] = m


class Raster:
    """Texels of a UV layout. tri_uv: (T,3,2). Call with a per-corner array (T,3,k) to get an (H,W,k) image."""

    def __init__(self, tri_uv, size, grow=0.75):
        H, W = (size, size) if np.isscalar(size) else size
        self.tid = -np.ones((H, W), np.int32); b = np.full((H, W, 4), -1e9, np.float32); _raster(np.ascontiguousarray(tri_uv, np.float64), H, W, self.tid, b, grow)
        self.mask = self.tid >= 0; self.y, self.x = np.nonzero(self.mask); self.t = self.tid[self.mask]; b = np.clip(b[self.mask][:, :3], 0, 1); self.b = b / b.sum(1, keepdims=True); self.shape = (H, W)

    def flat(self, corner):
        """Values at the covered texels only, shape (n, k)."""
        c = np.asarray(corner); return np.einsum("nk,nk...->n...", self.b, c[self.t])

    def image(self, flat, fill=0.0):
        flat = np.asarray(flat); out = np.full(self.shape + flat.shape[1:], fill, np.float32); out[self.mask] = flat; return out

    def __call__(self, corner, fill=0.0):
        return self.image(self.flat(corner), fill)


def spread(img, mask, px=24):
    """Bleed the islands outwards by copying the nearest covered texel."""
    d, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True); m = (d > 0) & (d <= px); out = img.copy(); out[m] = img[iy[m], ix[m]]; far = d > px
    if far.any():
        mean = img[mask].mean(0) if mask.any() else 0; out[far] = mean
    return out


def tangent_frame(obj):
    """Per-corner uv, normal, tangent and handedness of a triangulated Blender mesh, the data the exporter writes."""
    me = obj.data; me.calc_tangents(uvmap=me.uv_layers.active.name); n = len(me.loops)
    N = np.zeros(n * 3, np.float32); T = np.zeros(n * 3, np.float32); s = np.zeros(n, np.float32); uv = np.zeros(n * 2, np.float32); vi = np.zeros(n, np.int32)
    me.loops.foreach_get("normal", N); me.loops.foreach_get("tangent", T); me.loops.foreach_get("bitangent_sign", s); me.loops.foreach_get("vertex_index", vi); me.uv_layers.active.data.foreach_get("uv", uv)
    me.free_tangents(); co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    assert n == 3 * len(me.polygons), "triangulate first"
    f = lambda a, k: a.reshape(-1, 3, k)
    return dict(uv=f(uv, 2), N=f(N, 3), T=f(T, 3), s=s.reshape(-1, 3), vi=vi.reshape(-1, 3), P=co.reshape(-1, 3)[vi].reshape(-1, 3, 3))


def to_tangent(ras, fr, nw):
    """World-space normals (n,3) at the covered texels expressed in the low mesh's tangent space."""
    N = ras.flat(fr["N"]); T = ras.flat(fr["T"]); s = np.sign(ras.flat(fr["s"][..., None])[:, 0]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    T -= N * (T * N).sum(1, keepdims=True); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); B = np.cross(N, T) * s[:, None]
    out = np.stack([(nw * T).sum(1), (nw * B).sum(1), (nw * N).sum(1)], 1); out[:, 2] = np.maximum(out[:, 2], 0.12); return out / np.linalg.norm(out, axis=1, keepdims=True)


def add_height(n, h, texel, mask=None, strength=1.0):
    """Adds the slopes of a height field (metres, texel size in metres, scalar or (du,dv)) to a tangent-space normal image."""
    du, dv = texel if isinstance(texel, tuple) else (texel, texel)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * du); gy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) / (2 * dv)        # +y is up in the image
    if mask is not None:
        e = ndi.binary_erosion(mask, iterations=1); gx = np.where(e, gx, 0); gy = np.where(e, gy, 0)
    z = np.maximum(n[..., 2], 0.05); x = n[..., 0] / z - strength * gx; y = n[..., 1] / z - strength * gy
    out = np.stack([x, y, np.ones_like(x)], -1); return (out / np.linalg.norm(out, axis=-1, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ noise and painting helpers
def smooth_noise(shape, cell, seed=0, octaves=1, gain=0.5):
    """Value noise with bicubic interpolation, about -1..1; cell = feature size in pixels (or (y,x))."""
    rng = np.random.default_rng(seed); cy, cx = (cell, cell) if np.isscalar(cell) else cell; out = np.zeros(shape, np.float32); a = 1.0; tot = 0
    for _ in range(octaves):
        ny, nx = int(shape[0] / cy) + 5, int(shape[1] / cx) + 5; g = rng.uniform(-1, 1, (ny, nx)).astype(np.float32); oy, ox = rng.uniform(0, 1, 2)
        yy = (np.arange(shape[0]) / cy + 1.5 + oy * .9); xx = (np.arange(shape[1]) / cx + 1.5 + ox * .9)
        g = _cubic(g, yy, 0); g = _cubic(g, xx, 1); out += a * g; tot += a; a *= gain; cy, cx = max(cy / 2, 1), max(cx / 2, 1)
    return out / tot * 1.35


def _cubic(g, t, axis):
    i = np.clip(np.floor(t).astype(int), 1, g.shape[axis] - 3); f = (t - i).astype(np.float32); w = [-.5 * f + f * f - .5 * f ** 3, 1 - 2.5 * f * f + 1.5 * f ** 3, .5 * f + 2 * f * f - 1.5 * f ** 3, -.5 * f * f + .5 * f ** 3]
    out = 0
    for k in range(4):
        s = np.take(g, i + k - 1, axis=axis); out = out + s * (w[k][:, None] if axis == 0 else w[k][None])
    return out


def noise3(p, scale, seed=0, octaves=3, gain=0.5):
    """Perlin noise at points in space; scale = feature size in metres. About -1..1, seamless across UV islands."""
    import dk
    q = np.asarray(p, np.float64) / scale
    return dk.fbm3(q, octaves=octaves, gain=gain, seed=seed) * 1.6


def lerp(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(a) > np.ndim(t) or np.ndim(b) > np.ndim(t) else t
    return a + (np.asarray(b) - a) * t


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def srgb8(*c):
    """sRGB 0..255 triple as floats."""
    return np.array(c, np.float32) / 255.0


# ------------------------------------------------------------------------------------------------ the emblem
def font(size, weight="Black", family="InterDisplay"):
    return ImageFont.truetype(f"/usr/share/fonts/opentype/inter/{family}-{weight}.otf", size)


def spaced_text(draw, xy, text, fnt, fill, tracking, anchor="mm"):
    w = [fnt.getlength(c) for c in text]; tot = sum(w) + tracking * (len(text) - 1); x = xy[0] - tot / 2
    for c, a in zip(text, w):
        draw.text((x + a / 2, xy[1]), c, font=fnt, fill=fill, anchor=anchor); x += a + tracking
    return tot


def emblem(width_px, ss=2, seed=7):
    """Half sun on a road that narrows to a vanishing point, DUSKLINE under it. Returns rgb (sRGB) and coverage, both float,
    height = 1.0 * width. Distances below are in units of the emblem width."""
    n = width_px * ss; yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); x = (xx + .5) / n - .5; y = .5 - (yy + .5) / n + 0.03           # y up, horizon at y = 0
    aa = 1.2 / n; cov = np.zeros((n, n), np.float32); step = lambda d: np.clip(d / aa + .5, 0, 1)                        # signed distance, inside positive
    r = np.hypot(x, y)
    # half sun with cuts that get thicker towards the horizon
    sun = step(0.300 - r) * step(y - 0.004)
    for k, (yc, th) in enumerate([(0.020, 0.0125), (0.052, 0.0105), (0.083, 0.0085), (0.113, 0.0068), (0.142, 0.0052), (0.170, 0.0038)]):
        sun *= 1 - step(th * .5 - np.abs(y - yc))
    # rays: short bars round the disc
    ang = np.arctan2(y, x); k = np.round((ang - math.pi / 2) / (math.pi / 13)); a0 = math.pi / 2 + k * math.pi / 13; u = x * np.cos(a0) + y * np.sin(a0); w = -x * np.sin(a0) + y * np.cos(a0)
    ln = np.where(np.abs(k) % 2 == 0, 0.052, 0.030); ray = step(np.minimum(np.minimum(u - 0.327, 0.327 + ln - u), (0.0068 - 0.045 * (u - 0.327)) - np.abs(w))) * (np.abs(k) <= 5) * step(y - 0.012)
    # hills left and right of the horizon
    hill = lambda c, s, a: a * np.exp(-((x - c) / s) ** 2)
    ridge = hill(-0.41, 0.105, 0.052) + hill(-0.29, 0.055, 0.020) + hill(0.43, 0.12, 0.066) + hill(0.31, 0.050, 0.020) + 0.0022 * np.sin(x * 61) * np.clip((np.abs(x) - 0.26) * 12, 0, 1)
    ridge = ridge * np.clip((0.472 - np.abs(x)) / 0.10, 0, 1) ** 0.75
    land = step(ridge - y) * step(y - 0.004) * step(0.47 - np.abs(x)) * (1 - step(0.312 - r))
    # road: from the bottom edge to the vanishing point, slightly curved like a mountain road, with a dashed centre line
    d = np.clip(-y, 0, 1); bend = 0.030 * np.sin(d / 0.232 * 2.6) * (1 - d / 0.232); half = 0.006 + d * 0.80; q = x - bend
    road = step(half - np.abs(q)) * step(-0.006 - y) * step(y + 0.232)
    edge = step(half * 0.055 - np.abs(np.abs(q) - half * 0.86)); s = np.log(d + 0.018); dash = (np.floor(s * 3.1) % 2 == 0); centre = step(half * 0.042 - np.abs(q)) * dash
    road *= 1 - np.maximum(edge, centre)
    # horizon line that carries the word below
    hor = step(0.0034 - np.abs(y - 0.0)) * step(0.47 - np.abs(x)) * (1 - step(half + 0.004 - np.abs(q)))
    side = np.zeros_like(cov)
    for yc, a, th in [(-0.046, 0.40, 0.0052), (-0.092, 0.335, 0.0062), (-0.140, 0.27, 0.0072), (-0.190, 0.235, 0.0080)]:
        side = np.maximum(side, step(th * .5 - np.abs(y - yc)) * step(np.minimum(np.abs(q) - half - 0.020, a + 0.05 - np.abs(x))))
    cov = np.maximum.reduce([sun, ray, land, road, hor, side])
    im = Image.new("L", (n, n), 0); dr = ImageDraw.Draw(im); size = int(n * 0.158); f = font(size, "Black"); ty = int(n * (0.5 + 0.03 + 0.232 + 0.092)); w0 = spaced_text(dr, (n / 2, ty), "DUSKLINE", f, 255, 0)
    im = Image.new("L", (n, n), 0); dr = ImageDraw.Draw(im); spaced_text(dr, (n / 2, ty), "DUSKLINE", f, 255, (0.94 * n - w0) / 7)
    f2 = font(int(n * 0.034), "Bold"); spaced_text(dr, (n / 2, ty + int(n * 0.097)), "DOWNHILL  CO.  /  RIDE THE LAST LIGHT", f2, 255, n * 0.0052)
    cov = np.maximum(cov, np.asarray(im, np.float32) / 255)
    # colour: warm orange at the top of the sun to deep red at the bottom
    t = np.clip((0.30 - y) / 0.62, 0, 1); stops = np.array([[250, 158, 44], [240, 104, 34], [214, 58, 34], [160, 30, 34]], np.float32) / 255; tt = np.array([0, .36, .68, 1.0]); rgb = np.stack([np.interp(t, tt, stops[:, c]) for c in range(3)], -1).astype(np.float32)
    # plastisol wear: hairline cracks, pinholes, thin spots
    rng = np.random.default_rng(seed); pts = rng.uniform(0, 1, (5200, 2)) * n
    from scipy.spatial import cKDTree
    wob = np.stack([smooth_noise((n, n), n / 60, 3), smooth_noise((n, n), n / 60, 4)], -1) * n * 0.006; qy, qx = yy + wob[..., 0], xx + wob[..., 1]
    m = cov > 0.02; dd, _ = cKDTree(pts).query(np.stack([qy[m], qx[m]], 1), k=2, workers=2); cr = np.full((n, n), 9.0, np.float32); cr[m] = (dd[:, 1] - dd[:, 0]) / n
    wear = smoothstep(-0.10, 0.75, smooth_noise((n, n), n / 7, 11, 3)); crack = (1 - smoothstep(0.0004, 0.0016, cr)) * (0.10 + 0.72 * wear)
    pin = smoothstep(0.60, 0.80, smooth_noise((n, n), max(2.2, n / 700), 21)) * (0.18 + 0.55 * wear); cov = cov * np.clip(1 - 0.85 * crack - pin, 0, 1) * (0.93 + 0.07 * smooth_noise((n, n), n / 90, 31, 2))
    if ss > 1:
        cov = cov.reshape(width_px, ss, width_px, ss).mean((1, 3)); rgb = rgb.reshape(width_px, ss, width_px, ss, 3).mean((1, 3))
    return rgb, np.clip(cov, 0, 1)


def sample_image(img, x, y):
    """Bilinear lookup at pixel coordinates (float arrays); 0 outside."""
    if img.ndim == 2:
        return ndi.map_coordinates(img, [y, x], order=1, mode="constant")
    return np.stack([ndi.map_coordinates(img[..., k], [y, x], order=1, mode="nearest") for k in range(img.shape[2])], -1)


# ------------------------------------------------------------------------------------------------ writing
def save_maps(name, base, normal, rough, metal, ao, mask, alpha=None, q_base=90, q_normal=88, q_orm=85, orm_size=None, px=24, cut=None):
    """base sRGB 0..1 (H,W,3), normal tangent space, the others (H,W) 0..1. Returns the three file paths."""
    import dk
    p = lambda k, e: os.path.join(R.WORK, f"{name}_{k}.{e}"); base = spread(np.clip(base, 0, 1).astype(np.float32), mask, px); n = spread(normal.astype(np.float32), mask, px)
    if alpha is not None:
        base = np.concatenate([base, spread(np.clip(alpha, 0, 1).astype(np.float32), mask, px)[..., None]], -1)
    if cut is not None:                                                       # cut-out: the alpha itself, not bled outwards
        base = np.concatenate([base[..., :3], np.clip(cut, 0, 1).astype(np.float32)[..., None]], -1)
    orm = spread(np.clip(np.stack([ao, rough, metal], -1), 0, 1).astype(np.float32), mask, px)
    if orm_size and orm_size != orm.shape[0]:
        k = orm.shape[0] // orm_size; orm = orm.reshape(orm_size, k, orm_size, k, 3).mean((1, 3))
    dk.save_img(p("base", "webp"), base, quality=q_base); dk.save_normal(p("normal", "jpg"), n, quality=q_normal); dk.save_img(p("orm", "jpg"), orm, quality=q_orm)
    log(name, "maps", *(f"{os.path.getsize(p(k, e)) / 1024:.0f} KB" for k, e in (("base", "webp"), ("normal", "jpg"), ("orm", "jpg"))))
    return p("base", "webp"), p("normal", "jpg"), p("orm", "jpg")
