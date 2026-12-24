"""Clouds of the evening sky, computed once and stored as a panorama.

Three layers: a far bank of low cloud over the sea and the hills (ray-marched), a broken field of altocumulus,
and combed cirrus. Output: public/assets/world/clouds.jpg, 4096 x 1024,
R = sunlight scattered towards the eye, G = sky light, B = cover (all premultiplied by cover).
Mapping (cloudUv in src/engine/wgsl/common.ts): u = atan2(x, -z) / 2pi + 0.5, v = 1 - sqrt((elevation + 0.02) / 1.2).

    python art/world/sky.py [--size 4096] [--view out.png] [--write]
"""
import math, os, sys, time
import numpy as np
from numba import njit, prange
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUN = np.array([-0.932, 0.199, 0.303]); SUN /= np.linalg.norm(SUN)          # 11.5 degrees: higher than in src/engine/evening.ts on purpose, lower down the clouds shade themselves and lose their glow
RE = 6371e3


@njit(cache=True, fastmath=True)
def h3(i, j, k, s):
    n = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (s * 40503 * 65599)
    n = (n ^ (n >> 13)) * 1274126177 & 0x7fffffff
    n = (n ^ (n >> 16)) * 1911520717 & 0x7fffffff
    return (n ^ (n >> 15)) & 0x7fffffff


@njit(cache=True, fastmath=True)
def smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)


@njit(cache=True, fastmath=True)
def n3(x, y, z, s):
    i = int(math.floor(x)); j = int(math.floor(y)); k = int(math.floor(z)); x -= i; y -= j; z -= k
    u = x * x * x * (x * (x * 6 - 15) + 10); v = y * y * y * (y * (y * 6 - 15) + 10); w = z * z * z * (z * (z * 6 - 15) + 10); r = 0.0
    for c in range(8):
        a, b, d = c & 1, (c >> 1) & 1, c >> 2; g = h3(i + a, j + b, k + d, s) % 12; X, Y, Z = x - a, y - b, z - d
        p = X if g < 8 else Y; q = Y if g < 4 else (X if g == 12 or g == 14 else Z); t = (p if g & 1 else -p) + (q if g & 2 else -q)
        r += t * (u if a else 1 - u) * (v if b else 1 - v) * (w if d else 1 - w)
    return r


@njit(cache=True, fastmath=True)
def n2(x, y, s):
    i = int(math.floor(x)); j = int(math.floor(y)); x -= i; y -= j; u = x * x * x * (x * (x * 6 - 15) + 10); v = y * y * y * (y * (y * 6 - 15) + 10); r = 0.0
    for c in range(4):
        a, b = c & 1, c >> 1; g = h3(i + a, j + b, 17, s) * (2 * math.pi / 2147483647.0); r += (math.cos(g) * (x - a) + math.sin(g) * (y - b)) * (u if a else 1 - u) * (v if b else 1 - v)
    return r * 1.4


@njit(cache=True, fastmath=True)
def f2(x, y, o, s, gain=.5):
    r = 0.0; a = 1.0; t = 0.0
    for i in range(o): r += a * n2(x, y, s + i); t += a; a *= gain; x, y = x * 1.62 - y * 1.18 + 7.1, x * 1.18 + y * 1.62 - 3.3
    return r / t


@njit(cache=True, fastmath=True)
def puffs(x, y, s):
    """Round billows of different sizes that melt into each other, 0..1."""
    i = int(math.floor(x)); j = int(math.floor(y)); r = 0.0
    for p in range(-1, 2):
        for q in range(-1, 2):
            h = h3(i + p, j + q, 5, s); dx = i + p + .12 + .76 * (h & 1023) / 1023. - x; dy = j + q + .12 + .76 * ((h >> 10) & 1023) / 1023. - y; k = .32 + .42 * ((h >> 20) & 1023) / 1023.
            r += math.exp(-(dx * dx + dy * dy) / (k * k) * 1.9)
    return min(1.0, r)


# ---- low clouds, only from a few kilometres out ----------------------------------------------------------------
BASE = 1150.


@njit(cache=True, fastmath=True)
def low_cover(x, z, sunward):
    """Groups of fair-weather clouds with gaps between them, closing up to a bank in the distance; the sun keeps a clear window."""
    r = math.sqrt(x * x + z * z); bank = .5 + .5 * f2(x / 15500. + 3.7, z / 15500. - 1.9, 3, 41, .55) * 1.55; group = .5 + .5 * f2(x / 5200. - 6.1, z / 5200. + 2.4, 4, 47, .58) * 1.6
    k = smooth(9000., 26000., r); c = (group * .72 + bank * .28) * (1 - k) + bank * k
    return smooth(.515, .86, c) * smooth(3400., 8000., r) * (1 - sunward * (1 - .55 * k))


@njit(cache=True, fastmath=True)
def low_density(x, h, z, cov, fine):
    top = BASE + 140 + 1050 * cov ** 1.25; a = (h - BASE) / (top - BASE)
    if a <= -.05 or a >= 1.15 or cov < .02: return 0.0
    # the wind has pulled the outlines about a little
    q = 1 / 620.; x += 95 * n3(x * q, h * q, z * q, 71); z += 95 * n3(x * q + 5, h * q, z * q, 72); h2 = h + 45 * n3(x * q, h * q + 9, z * q, 73)
    b = 0.0; amp = 1.0; t = 0.0; f = 1 / 1450.
    for i in range(4 if fine else 3): b += amp * (1 - 2 * abs(n3(x * f, h2 * f * 1.25, z * f, 60 + i))); t += amp; amp *= .50; f *= 2.13
    b = .5 + .5 * b / t; edge = smooth(-.02, .09, a) * (1 - smooth(.35, 1.12, a)); d = b * .82 + .55 * edge * (.45 + .55 * cov) - .80
    if d <= -.02: return 0.0
    if fine:                                                      # wisps: small billows eat into the skin, less towards the core
        w = (.5 + .5 * n3(x / 150., h2 / 120., z / 150., 81)) * .5 + (.5 + .5 * n3(x / 66., h2 / 54., z / 66., 82)) * .3 + (.5 + .5 * n3(x / 29., h2 / 25., z / 29., 83)) * .2; d -= w * .17 * (1 - smooth(.02, .30, d))
    return min(1.0, max(0.0, d * 3.0)) * edge


# ---- altocumulus ------------------------------------------------------------------------------------------------
MID = 3900.


@njit(cache=True, fastmath=True)
def mid(x, z, fine):
    ca, sa = math.cos(-.35), math.sin(-.35); u, w = x * ca + z * sa, -x * sa + z * ca
    big = .5 + .5 * f2(u / 34000. - 4.2, w / 16000. + 1.3, 4, 90, .55) * 1.7; m = smooth(.50, .90, big)
    if m <= 0: return 0.0
    wx = f2(u / 1500., w / 1500., 3, 101) * .85; wz = f2(u / 1500. + 9, w / 1500., 3, 105) * .85; roll = .5 + .5 * math.sin(w / 1900. * 6.283 + n2(u / 5200., w / 5200., 109) * 5)
    c = puffs(u / 1250. + wx, w / 760. + wz, 7); b = .5 + .5 * f2(u / 620., w / 420., 5 if fine else 3, 110, .62) * 1.5
    return max(0.0, m * (.55 * c + .45 * b + .22 * roll) - .40 + .16 * m) * 1.9


# ---- cirrus -----------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def high(x, z):
    ca, sa = math.cos(.58), math.sin(.58); u, w = (x * ca + z * sa) / 1000., (-x * sa + z * ca) / 1000.
    w += n2(u / 46., w / 40., 131) * 13 + n2(u / 17., w / 19., 132) * 2.6; u += n2(u / 30., w / 30., 133) * 9
    patch = smooth(.42, .84, .5 + .5 * f2(u / 62., w / 27., 3, 140, .5) * 1.7); a = .5 + .5 * f2(u / 34., w / 3.1, 3, 150, .55) * 1.5; b = .5 + .5 * f2(u / 19., w / 1.05, 3, 160, .6) * 1.5; c = .5 + .5 * f2(u / 7.5, w / .36, 2, 170, .6) * 1.4
    v = a * .50 + b * .32 + c * .18; return patch * smooth(.36, .92, v) + .10 * smooth(.35, .8, .5 + .5 * f2(u / 80., w / 45., 3, 180) * 1.6)


@njit(parallel=True, cache=True, fastmath=True)
def render(W, H, sx, sy, sz, seed, j0, j1):
    out = np.zeros((j1 - j0, W, 3), np.float32); saz = math.atan2(sx, -sz); eye = 120.; sl = math.sqrt(sx * sx + sz * sz)
    for j in prange(j0, j1):
        q = 1 - (j + .5) / H; el = max(q * q * 1.2 - .02, .0012); se, ce = math.sin(el), math.cos(el); R = eye + RE
        for i in range(W):
            r = h3(i, j, 7, seed); az = ((i + (r % 101) / 101.) / W - .5) * 2 * math.pi; dx, dy, dz = ce * math.sin(az), se, -ce * math.cos(az); daz = math.atan2(math.sin(az - saz), math.cos(az - saz)); sunward = math.exp(-(daz / .78) ** 2)
            cosv = dx * sx + dy * sy + dz * sz; T = 1.0; cr = cg = 0.0; b0 = -R * se; b1 = R * R * se * se - R * R
            t0 = b0 + math.sqrt(b1 + (RE + BASE) ** 2); t1 = min(b0 + math.sqrt(b1 + (RE + BASE + 1250) ** 2), t0 + 34000.)
            if t0 < 90000. and t1 > 2300.:
                n = 64 + int(40 * smooth(2000., 12000., t1 - t0)); dt = (t1 - t0) / n; jit = ((r >> 8) % 1009) / 1009.
                for k in range(n):
                    t = t0 + (k + jit) * dt; x, z = dx * t, dz * t; h = math.sqrt(R * R + t * t + 2 * R * t * se) - RE; cov = low_cover(x, z, sunward)
                    if cov <= .02: continue
                    d = low_density(x, h, z, cov, True)
                    if d <= .003: continue
                    od = 0.0; st = 70.; tt = 0.0
                    for m in range(6): tt += st; px, pz = x + sx * tt, z + sz * tt; od += low_density(px, h + sy * tt, pz, low_cover(px, pz, sunward), m < 1) * st; st *= 1.8
                    od *= .030; sun = .60 * math.exp(-od) + .28 * math.exp(-od * .3) + .12 * math.exp(-od * .08); a = min(1.0, (h - BASE) / 900.); e = math.exp(-d * .030 * dt * .8); w = T * (1 - e); cr += w * sun; cg += w * (.42 + .58 * a); T *= e
                    if T < .01: break
                haze = math.exp(-t0 / 60000.); cr *= haze; cg = cg * haze + (1 - T) * (1 - haze) * .6; T = 1 - (1 - T) * (.35 + .65 * haze)
            # altocumulus: a thin layer, shaded by looking a little way towards the sun
            tm = b0 + math.sqrt(b1 + (RE + MID) ** 2); x, z = dx * tm, dz * tm; d = mid(x, z, True)
            if d > .004 and tm < 60000.:
                od = 0.0
                for m in range(5): s = 130. + 210. * m + (r % 97); od += mid(x + sx / sl * s, z + sz / sl * s, True) * .62
                sun = .72 * math.exp(-od * 1.25) + .28 * math.exp(-od * .35); al = (1 - math.exp(-d * 2.1)) * (1 - .30 * sunward * math.exp(-((el - .2) / .16) ** 2)) * smooth(60000., 26000., tm); w = T * al
                cr += w * sun; cg += w * (.62 + .3 * math.exp(-d * 1.5)); T *= 1 - al
            tc = b0 + math.sqrt(b1 + (RE + 8600) ** 2); ci = high(dx * tc, dz * tc) * .62 * smooth(.02, .16, el) * (1 - .25 * sunward); al = min(.8, ci); cr += T * al * .95; cg += T * al * .80; T *= 1 - al
            fade = smooth(0.0, .03, el); out[j - j0, i, 0] = cr * fade; out[j - j0, i, 1] = cg * fade; out[j - j0, i, 2] = (1 - T) * fade
    return out


def picture(im, f, crop=None):
    H, W = im.shape[:2]; j = (np.arange(H) + .5) / H; el = (1 - j) ** 2 * 1.2 - .02; az = ((np.arange(W) + .5) / W - .5) * 2 * np.pi; ce = np.cos(el)[:, None]
    cs = np.clip(ce * np.sin(az)[None] * SUN[0] + np.sin(el)[:, None] * SUN[1] - ce * np.cos(az)[None] * SUN[2], -1, 1); halo = (.55 + 2.4 * np.clip(cs, 0, 1) ** 9 + .35 * np.clip(-cs, 0, 1))[..., None]
    g = np.clip(el / .8, 0, 1)[:, None, None]; sky = (np.array([1.0, .80, .55]) * .75 * (1 - g) ** 4 + np.array([.16, .30, .62]) * .75 * (1 - (1 - g) ** 3)) * (1 + 1.6 * np.clip(cs, 0, 1)[..., None] ** 24)
    c = sky * (1 - im[..., 2:]) + np.array([3.6, 2.6, 1.5]) * .30 * im[..., :1] * halo + np.array([.17, .27, .45]) * 1.6 * im[..., 1:2]; out = (np.clip(1 - np.exp(-c * 1.25), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8); Image.fromarray(out).save(f); print(f, flush=True)


def main():
    arg = lambda n, d: type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
    W = arg("--size", 4096); H = W // 4; t = time.time(); im = np.zeros((H, W, 3), np.float32); passes = arg("--passes", 3)
    for p in range(passes):
        for a in range(0, H, 128): im[a:a + 128] += render(W, H, *SUN, 11 + p, a, min(H, a + 128))
        print(f"pass {p + 1}/{passes} at {time.time() - t:.0f} s", flush=True)
    im /= passes; v = arg("--view", "")
    if v: picture(im, v)
    if W >= 2048 or "--write" in sys.argv:
        out = os.path.join(ROOT, "public/assets/world/clouds.jpg"); Image.fromarray(np.clip(im * 255 + np.random.default_rng(0).random(im.shape), 0, 255).astype(np.uint8)).save(out, quality=91, subsampling=0, optimize=True); print(out, round(os.path.getsize(out) / 1e6, 2), "MB")


if __name__ == "__main__": main()
