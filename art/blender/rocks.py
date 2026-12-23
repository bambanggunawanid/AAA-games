"""Duskline rocks: cliff_a..d, outcrop_a..b, rock_a..f, pebbles_a  ->  public/assets/models/rocks.glb

How it works
  1. A rock mass is a soup of convex blocks.  Bedding planes and joint sets split a volume again and again, blocks are
     knocked out, shifted and tilted, corners are broken off.  (class Mass, make_*)
  2. The soup is evaluated as a signed distance field in numba, with chipped edges, fracture relief, laminations, cracks
     and pits in several octaves.  (sdf)
  3. Dual contouring of the coarse field gives a clean sculpt, collapsed to LOD0, LOD1 and LOD2; every LOD gets its own
     charts in a shared atlas.  (stage lods, stage atlas)
  4. Normal, occlusion and all colour masks are ray-marched from the field itself at every texel, so the maps hold real
     shape down to the texel.  (stage bake)

    tools/heavy.sh /opt/blenv/bin/python art/blender/rocks.py all
    ... rocks.py sculpt cliff_a | lods cliff_a | atlas cliffs_ab | bake cliffs_ab | export | preview cliff_a
Intermediate files live in $DK_WORK.
"""
import os, sys, math, time, json, heapq
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib")); sys.path.insert(0, HERE)
WORK = os.environ.get("DK_WORK", os.path.join(HERE, "..", "..", ".cache", "art"))
os.makedirs(WORK, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(WORK, "nbcache"))
import numpy as np
import numba as nb
from numba import njit, prange
from collections import namedtuple

nb.set_num_threads(min(nb.get_num_threads(), int(os.environ.get("DK_THREADS", "2"))))
T0 = time.time()


def say(*a):
    print(f"[rock {time.time() - T0:6.1f}s]", *a, flush=True)


# ====================================================================== noise kernels
@njit(cache=True, inline="always")
def h3(ix, iy, iz, s):
    h = (ix * 374761393 + iy * 668265263 + iz * 1440662683 + s * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return h ^ (h >> 16)


@njit(cache=True, inline="always")
def _grad(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if (h == 12 or h == 14) else z)
    return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)


@njit(cache=True, fastmath=True)
def pn(x, y, z, s):
    """Gradient noise, about -1..1."""
    fx = math.floor(x); fy = math.floor(y); fz = math.floor(z)
    ix = int(fx); iy = int(fy); iz = int(fz)
    x -= fx; y -= fy; z -= fz
    u = x * x * x * (x * (x * 6 - 15) + 10); v = y * y * y * (y * (y * 6 - 15) + 10); w = z * z * z * (z * (z * 6 - 15) + 10)
    a = _grad(h3(ix, iy, iz, s), x, y, z); b = _grad(h3(ix + 1, iy, iz, s), x - 1, y, z)
    c = _grad(h3(ix, iy + 1, iz, s), x, y - 1, z); d = _grad(h3(ix + 1, iy + 1, iz, s), x - 1, y - 1, z)
    e = _grad(h3(ix, iy, iz + 1, s), x, y, z - 1); f = _grad(h3(ix + 1, iy, iz + 1, s), x - 1, y, z - 1)
    g = _grad(h3(ix, iy + 1, iz + 1, s), x, y - 1, z - 1); h = _grad(h3(ix + 1, iy + 1, iz + 1, s), x - 1, y - 1, z - 1)
    p = a + u * (b - a); q = c + u * (d - c); r = e + u * (f - e); t = g + u * (h - g)
    p += v * (q - p); r += v * (t - r)
    return p + w * (r - p)


_ORD = (0, -1, 1)


@njit(cache=True, fastmath=True)
def wor(x, y, z, s):
    """Cell noise: distance to the nearest and second nearest point, hash of the nearest."""
    fx = math.floor(x); fy = math.floor(y); fz = math.floor(z)
    ix = int(fx); iy = int(fy); iz = int(fz)
    x -= fx; y -= fy; z -= fz
    f1 = 9.0; f2 = 9.0; hid = 0
    for a in _ORD:
        qa = 0.0 if a == 0 else (x * x if a < 0 else (1 - x) * (1 - x))
        if qa > f2:
            continue
        for b in _ORD:
            qb = qa + (0.0 if b == 0 else (y * y if b < 0 else (1 - y) * (1 - y)))
            if qb > f2:
                continue
            for c in _ORD:
                if qb + (0.0 if c == 0 else (z * z if c < 0 else (1 - z) * (1 - z))) > f2:
                    continue
                h = h3(ix + a, iy + b, iz + c, s)
                dx = a + (h & 1023) / 1023.0 - x; dy = b + ((h >> 10) & 1023) / 1023.0 - y; dz = c + ((h >> 20) & 1023) / 1023.0 - z
                d = dx * dx + dy * dy + dz * dz
                if d < f1:
                    f2 = f1; f1 = d; hid = h
                elif d < f2:
                    f2 = d
    return math.sqrt(f1), math.sqrt(f2), hid


@njit(cache=True, fastmath=True)
def bites(x, y, z, s, r0, r1, dens):
    """Signed distance (in cells) to a random cloud of spheres: scooped chips with crisp rims."""
    fx = math.floor(x); fy = math.floor(y); fz = math.floor(z)
    ix = int(fx); iy = int(fy); iz = int(fz)
    x -= fx; y -= fy; z -= fz
    m = 9.0
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                h = h3(ix + a, iy + b, iz + c, s)
                k = ((h * 48271) & 0xFFFFFF) / 16777215.0
                if k > dens:
                    continue
                dx = a + (h & 1023) / 1023.0 - x; dy = b + ((h >> 10) & 1023) / 1023.0 - y; dz = c + ((h >> 20) & 1023) / 1023.0 - z
                d = math.sqrt(dx * dx + dy * dy + dz * dz) - (r0 + (r1 - r0) * k / dens)
                if d < m:
                    m = d
    return m


@njit(cache=True, fastmath=True)
def facet(x, y, z, s, tilt, step):
    """Broken stone: every cell is a flat facet with its own tilt and height.  Returns height (cells) and F2-F1."""
    fx = math.floor(x); fy = math.floor(y); fz = math.floor(z)
    ix = int(fx); iy = int(fy); iz = int(fz)
    x -= fx; y -= fy; z -= fz
    f1 = 9.0; f2 = 9.0; hid = 0; ex = ey = ez = 0.0
    for a in _ORD:
        qa = 0.0 if a == 0 else (x * x if a < 0 else (1 - x) * (1 - x))
        if qa > f2:
            continue
        for b in _ORD:
            qb = qa + (0.0 if b == 0 else (y * y if b < 0 else (1 - y) * (1 - y)))
            if qb > f2:
                continue
            for c in _ORD:
                if qb + (0.0 if c == 0 else (z * z if c < 0 else (1 - z) * (1 - z))) > f2:
                    continue
                h = h3(ix + a, iy + b, iz + c, s)
                dx = x - a - (h & 1023) / 1023.0; dy = y - b - ((h >> 10) & 1023) / 1023.0; dz = z - c - ((h >> 20) & 1023) / 1023.0
                d = dx * dx + dy * dy + dz * dz
                if d < f1:
                    f2 = f1; f1 = d; hid = h; ex = dx; ey = dy; ez = dz
                elif d < f2:
                    f2 = d
    h = (hid * 1103515245 + 12345) & 0x7FFFFFFF
    gx = (h & 255) / 127.5 - 1; gy = ((h >> 8) & 255) / 127.5 - 1; gz = ((h >> 16) & 255) / 127.5 - 1
    return tilt * (gx * ex + gy * ey + gz * ez) + step * (((hid >> 6) & 255) / 127.5 - 1), math.sqrt(f2) - math.sqrt(f1)


@njit(cache=True, fastmath=True)
def layer(t, s):
    """Irregular layers along t (mean thickness 1): index and distance to the nearest boundary."""
    i = math.floor(t); f = t - i; k = int(i)
    b = 0.15 + 0.7 * ((h3(k, 3, 9, s) & 1023) / 1023.0)
    if f >= b:
        n = 1 + 0.15 + 0.7 * ((h3(k + 1, 3, 9, s) & 1023) / 1023.0)
        return k + 1, min(f - b, n - f)
    p = -1 + 0.15 + 0.7 * ((h3(k - 1, 3, 9, s) & 1023) / 1023.0)
    return k, min(b - f, f - p)


@njit(cache=True, fastmath=True)
def fbm(x, y, z, s, n, gain):
    a = 1.0; t = 0.0; w = 0.0
    for o in range(n):
        t += a * pn(x, y, z, s + 13 * o); w += a
        x = x * 2.03 + 1.7; y = y * 2.03 + 9.2; z = z * 2.03 + 3.1; a *= gain
    return t / w


# ====================================================================== the rock field
# planes pl[i] = nx,ny,nz,d,d0 (inside: n.p <= d; d0 = offset with hairline joints closed, for mode 0); block b owns planes bs[b]..bs[b+1]; bp[b] = parameters, see BP
Rock = namedtuple("Rock", "pl bs bp go gs gd cs cl g sph ss sl")
BP = {k: i for i, k in enumerate(
    ["r",        # weathered rounding radius of the edges, m
     "R1", "c1", "k1",    # big chips: zone depth from the edge, cell size, density 0..1
     "R2", "c2", "k2",    # small chips
     "hack",     # hackly fracture relief, m
     "coarse",   # broken (not jointed) face: hand-wide facets, m
     "plate",    # height of broken plates, m
     "lam",      # lamination ribs, m
     "ledge",    # bed-parallel steps a hand high, m
     "grain",    # fine relief, m
     "crack",    # crack depth, m
     "pit",      # tafoni pits, m
     "soft",     # 1 = crumbly shale
     "ox", "oy", "oz",    # noise offset
     "rnd", "bed", "typ", "fresh"])}
NP = len(BP)
# global parameters g[]: 0..2 bedding normal, 3 warp amp big, 4 warp size big, 5 warp amp small, 6 warp size small,
# 7 seed, 8 unit scale (1 = metres for road-side rock, larger for sea stacks), 9 far distance of the bins,
# 10 macro dilation, 11..13 crack frame, 14 pit cell size
_iR, _iR1, _ic1, _ik1, _iR2, _ic2, _ik2, _iH, _iCo, _iPl, _iL, _iLe, _iG, _iC, _iP, _iS, _iox, _ioy, _ioz, _irnd, _ibed, _ityp, _ifr = range(NP)


@njit(cache=True, fastmath=True)
def sdf(x, y, z, S, mode):
    """Signed distance (approximate), nearest block, distance of the second nearest block.
    mode 0: blocks and big chips only, dilated by g[10] (closes hairline joints, used for the low poly)
    mode 1: + chips, relief down to about 2 cm;  mode 2: everything."""
    g = S.g; u = g[8]; sd = int(g[7])
    # gentle bend of the whole mass so that no joint is ruler straight
    a = g[4]
    wx = pn(x / a + 3.1, y / a, z / a, sd + 1); wy = pn(x / a, y / a + 7.7, z / a, sd + 2); wz = pn(x / a, y / a, z / a + 5.3, sd + 3)
    X = x + g[3] * wx; Y = y + g[3] * wy; Z = z + g[3] * wz
    if g[5] > 0:
        a = g[6]
        X += g[5] * pn(x / a + 1.3, y / a, z / a, sd + 4); Y += g[5] * pn(x / a, y / a + 2.9, z / a, sd + 5); Z += g[5] * pn(x / a, y / a, z / a + 4.1, sd + 6)
    far = g[9]
    i = int(math.floor((X - S.go[0]) / S.gs)); j = int(math.floor((Y - S.go[1]) / S.gs)); k = int(math.floor((Z - S.go[2]) / S.gs))
    if i < 0 or j < 0 or k < 0 or i >= S.gd[0] or j >= S.gd[1] or k >= S.gd[2]:
        return far, -1, far
    c = (i * S.gd[1] + j) * S.gd[2] + k
    best = far; sec = far; bi = -1
    b1 = 9.0; b2 = 9.0; have = 0; co = 4 if mode == 0 else 3
    for q in range(S.cs[c], S.cs[c + 1]):
        b = S.cl[q]
        r = S.bp[b, _iR]; R1 = S.bp[b, _iR1]; R2 = S.bp[b, _iR2]
        m = -1e9; s0 = 0.0; s1 = 0.0; s2 = 0.0; skip = False
        lim = sec + 0.02 * u
        for p in range(S.bs[b], S.bs[b + 1]):
            d = S.pl[p, 0] * X + S.pl[p, 1] * Y + S.pl[p, 2] * Z - S.pl[p, co]
            if d > lim:
                skip = True
                break
            if d > m:
                m = d
            e = d + r
            if e > 0:
                s0 += e * e
            e = d + R1
            if e > 0:
                s1 += e * e
            e = d + R2
            if e > 0:
                s2 += e * e
        if skip:
            continue
        ds = m if m < -r else math.sqrt(s0) - r
        if ds < sec and ds > -0.35 * u and ds < 0.12 * u:
            d1 = (m if m < -R1 else math.sqrt(s1) - R1)
            if S.bp[b, _ik1] > 0 and d1 > ds + 1e-5:
                if (have & 1) == 0:
                    cc = S.bp[b, _ic1]
                    b1 = bites(X / cc, Y / cc, Z / cc, sd + 21, 0.35, 0.72, S.bp[b, _ik1]) * cc
                    have |= 1
                ds = max(ds, min(d1, -b1))
            if mode > 0 and S.bp[b, _ik2] > 0:
                d2 = (m if m < -R2 else math.sqrt(s2) - R2)
                if d2 > ds + 1e-5:
                    if (have & 2) == 0:
                        cc = S.bp[b, _ic2]
                        b2 = bites(X / cc, Y / cc, Z / cc, sd + 22, 0.35, 0.75, S.bp[b, _ik2]) * cc
                        have |= 2
                    ds = max(ds, min(d2, -b2))
        if ds < best:
            sec = best; best = ds; bi = b
        elif ds < sec:
            sec = ds
    if bi < 0:
        return far, -1, far
    # explicit scoops (spalls, sockets, arches): spheres x,y,z,r with a depth limit
    if S.sph.shape[0] > 0:
        for q in range(S.ss[c], S.ss[c + 1]):
            t = S.sl[q]
            if S.sph[t, 8] >= 0 and int(S.sph[t, 8]) != bi:
                continue
            dx = (X - S.sph[t, 0]) * S.sph[t, 5]; dy = (Y - S.sph[t, 1]) * S.sph[t, 6]; dz = (Z - S.sph[t, 2]) * S.sph[t, 7]
            e = S.sph[t, 3] - math.sqrt(dx * dx + dy * dy + dz * dz) + 0.013 * u * pn(X / (0.15 * u), Y / (0.15 * u), Z / (0.15 * u), sd + 30) + 0.050 * u * pn(X / (0.42 * u), Y / (0.42 * u), Z / (0.42 * u), sd + 31)
            if e > best:
                lim = best + S.sph[t, 4]
                best = max(best, min(e, lim))
    if mode == 0:
        if S.bp[bi, _iCo] > 0 and best < 0.12 * u:
            P = S.bp[bi]; qx = (x + P[_iox]) / u; qy = (y + P[_ioy]) / u; qz = (z + P[_ioz]) / u
            jx = 0.35 * pn(qx / 0.09, qy / 0.09, qz / 0.09, sd + 51)
            mask = min(1.0, max(0.0, 0.5 + 0.9 * pn(qx / 0.55, qy / 0.55, qz / 0.55, sd + 50)))
            best -= u * P[_iCo] * (0.35 + 0.65 * mask) * facet(qx / 0.44 + jx * 0.4 + 0.25 * wx, qy / 0.44, qz / 0.25 + jx * 0.4, sd + 49, 0.9, 0.35)[0]
        return best - g[10], bi, sec
    if best > 0.10 * u or best < -0.12 * u:
        return best, bi, sec
    P = S.bp[bi]
    qx = (x + P[_iox]) / u; qy = (y + P[_ioy]) / u; qz = (z + P[_ioz]) / u
    w = (x * g[0] + y * g[1] + z * g[2]) / u + 0.35 * P[_irnd] * 0.03
    # in-plane coordinates of the bedding
    ax = x / u - w * g[0]; ay = y / u - w * g[1]
    h = 0.0
    if P[_iS] > 0.5:                                            # shale: a stack of thin leaves with ragged edges
        t = w / 0.026 + 1.6 * pn(w / 0.13, ax / 1.3, ay / 1.3, sd + 38) + 0.35 * pn(ax / 0.28, ay / 0.28, w / 0.2, sd + 39)
        lf, e = layer(t, sd + 40); hh = h3(int(lf), 17, 5, sd + 40)
        h += P[_iH] * ((hh & 255) / 255.0 - 0.62) + 0.7 * P[_iH] * pn(ax / 0.23, ay / 0.23, lf * 7.3, sd + 41)
        if mode > 0:
            f1, f2 = facet(ax / 0.085, ay / 0.085, lf * 3.1, sd + 42, 0.5, 0.5)
            h += 0.45 * P[_iH] * f1
            if e < 0.10:
                h -= 0.30 * P[_iH] * (1 - e / 0.10)
            f1, f2 = facet(qx / 0.024, qy / 0.024, qz / 0.014, sd + 43, 0.6, 0.6)
            h += P[_iG] * 1.7 * f1
    else:
        mask = 0.5 + 0.9 * pn(qx / 0.55, qy / 0.55, qz / 0.55, sd + 50)          # rough here, planar there
        mask = 0.0 if mask < 0 else (1.0 if mask > 1 else mask)
        jx = 0.35 * pn(qx / 0.09, qy / 0.09, qz / 0.09, sd + 51)
        if P[_iCo] > 0:                                          # broken face: hand-wide facets that meet in edges
            f1, f2 = facet(qx / 0.44 + jx * 0.4 + 0.25 * wx, qy / 0.44, qz / 0.25 + jx * 0.4, sd + 49, 0.9, 0.35)
            h += P[_iCo] * (0.35 + 0.65 * mask) * f1
        if P[_iLe] > 0:                                          # ledges: layers inside the bed that broke off at different depths
            t = w / 0.15 + 1.1 * pn(w / 0.55, ax / 2.5, ay / 2.5, sd + 47) + 0.10 * pn(ax / 0.30, ay / 0.30, w / 0.3, sd + 46) + 0.03 * pn(ax / 0.06, ay / 0.06, w / 0.06, sd + 46)
            k1, e = layer(t, sd + 44)
            t = 0.7 * (h3(k1, 1, 7, sd + 45) & 255) / 255.0 - 0.35 + 0.9 * pn(ax / 0.55 + P[_iox], ay / 0.55, k1 * 7.31, sd + 45)
            t = min(1.0, max(-1.0, t * 2.2))
            h += P[_iLe] * t
        if P[_iPl] > 0:                                          # broken plates: flat patches at different depths
            f1, f2 = facet(ax / 0.34 + jx * 0.5 + P[_iox], ay / 0.34 + P[_ioy], w / 0.19 + jx * 0.35, sd + 52, 0.35, 0.5)
            h += P[_iPl] * (0.35 + 0.65 * mask) * f1
        if P[_iH] > 0:                                           # hackle: facets a few centimetres wide, two octaves
            am = P[_iH] * (0.30 + 0.70 * mask)
            f1, f2 = facet(qx / 0.125 + jx * 0.35, qy / 0.125, qz / 0.095 + jx * 0.35, sd + 53, 1.0, 0.30)
            h += am * f1
            f1, f2 = facet(qx / 0.050, qy / 0.050, qz / 0.040, sd + 54, 1.0, 0.45)
            h += am * 0.45 * f1
        h += P[_iG] * 1.6 * pn(qx / 0.24, qy / 0.24, qz / 0.20, sd + 48)
        if P[_iL] > 0:                                           # laminations: ribs that follow the bedding
            t = pn(ax * 0.9, ay * 0.9, w / 0.042, sd + 55) + 0.6 * pn(ax * 1.7, ay * 1.7, w / 0.017, sd + 56)
            am = 0.35 + 0.9 * pn(ax / 0.8, ay / 0.8, w / 0.5, sd + 57)
            if am > 0:
                h += P[_iL] * am * t
        if P[_iP] > 0:                                           # tafoni: rounded hollows in clusters
            am = pn(qx / 0.7 + 4.4, qy / 0.7, qz / 0.5, sd + 58) * 1.6 + 0.35
            if am > 0:
                cs = g[14]
                e = bites(ax / cs, ay / cs, w / (cs * 0.75), sd + 59, 0.16, 0.50, 0.75) * cs
                pd = P[_iP] * (1.0 if am > 1 else am)
                if e < 0:
                    e = -e
                    h -= pd * (1.0 - math.exp(-e / (0.28 * cs)))
        if P[_iC] > 0:                                           # cracks that run through a block
            op = 0.35 + 1.3 * pn(qx / 0.34, qy / 0.34, qz / 0.34, sd + 61)
            if op > 0:
                f1, f2, hid = wor(qx / 0.62 + 0.05 * wx + 0.05 * jx, qy / 0.75, qz / 0.95 + 0.05 * jx, sd + 60)
                e = (f2 - f1) * 0.62; wd = 0.003 + 0.007 * op
                if e < wd * 2:
                    h -= P[_iC] * (1.0 if op > 1 else op) * (1 - e / (wd * 2))
        if mode > 1:                                             # sand grains and small pits
            f1, f2 = facet(qx / 0.0215, qy / 0.0215, qz / 0.018, sd + 62, 1.0, 0.6)
            h += P[_iG] * f1
            t = pn(qx / 0.0125, qy / 0.0125, qz / 0.011, sd + 63)
            h += P[_iG] * 0.7 * t
            f1, f2, hid = wor(qx / 0.045, qy / 0.045, qz / 0.040, sd + 64)          # pock marks
            if ((hid >> 5) & 7) < 3 and f1 < 0.33:
                t = 1 - f1 / 0.33
                h -= P[_iG] * 2.8 * t * (2 - t)
    return best - h * u, bi, sec


@njit(cache=True, parallel=True, fastmath=True)
def sdf_many(p, S, mode):
    n = len(p); d = np.empty(n, np.float32); b = np.empty(n, np.int32); s = np.empty(n, np.float32)
    for i in prange(n):
        d[i], b[i], s[i] = sdf(p[i, 0], p[i, 1], p[i, 2], S, mode)
    return d, b, s


@njit(cache=True, parallel=True, fastmath=True)
def eval_grid(S, org, h, dim, mode, out):
    """Dense grid, evaluated only in bricks near the surface; other bricks hold the distance of their centre."""
    B = 8
    nx = (dim[0] + B - 1) // B; ny = (dim[1] + B - 1) // B; nz = (dim[2] + B - 1) // B
    half = 0.5 * math.sqrt(3.0) * B * h; mar = 0.07 * S.g[8]
    for q in prange(nx * ny * nz):
        i0 = (q // (ny * nz)) * B; j0 = ((q // nz) % ny) * B; k0 = (q % nz) * B
        i1 = min(i0 + B, dim[0]); j1 = min(j0 + B, dim[1]); k1 = min(k0 + B, dim[2])
        d, b, s = sdf(org[0] + (i0 + 3.5) * h, org[1] + (j0 + 3.5) * h, org[2] + (k0 + 3.5) * h, S, 0)
        if abs(d + S.g[10]) > half + mar or (b < 0 and S.g[9] > half + mar):
            d = d - half if d > 0 else d + half                 # a bound that holds for the whole brick
            for i in range(i0, i1):
                for j in range(j0, j1):
                    for k in range(k0, k1):
                        out[i, j, k] = d
        else:
            for i in range(i0, i1):
                for j in range(j0, j1):
                    for k in range(k0, k1):
                        out[i, j, k] = sdf(org[0] + i * h, org[1] + j * h, org[2] + k * h, S, mode)[0]


@njit(cache=True, fastmath=True)
def gradient(x, y, z, S, mode, e):
    a = sdf(x + e, y - e, z - e, S, mode)[0]; b = sdf(x - e, y - e, z + e, S, mode)[0]
    c = sdf(x - e, y + e, z - e, S, mode)[0]; d = sdf(x + e, y + e, z + e, S, mode)[0]
    gx = a - b - c + d; gy = -a - b + c + d; gz = -a + b - c + d
    l = math.sqrt(gx * gx + gy * gy + gz * gz) + 1e-20
    return gx / l, gy / l, gz / l


# ====================================================================== meshing
@njit(cache=True)
def _nets_count(D):
    nx, ny, nz = D.shape
    vid = np.full((nx - 1, ny - 1, nz - 1), -1, np.int32); n = 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                s = 0
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            if D[i + a, j + b, k + c] < 0:
                                s += 1
                if s > 0 and s < 8:
                    vid[i, j, k] = n; n += 1
    return vid, n


@njit(cache=True)
def _nets_faces(D, vid):
    nx, ny, nz = D.shape
    out = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                a = D[i, j, k] < 0
                if j > 0 and k > 0 and a != (D[i + 1, j, k] < 0):
                    q = (vid[i, j - 1, k - 1], vid[i, j, k - 1], vid[i, j, k], vid[i, j - 1, k])
                    out.append(q if a else (q[3], q[2], q[1], q[0]))
                if i > 0 and k > 0 and a != (D[i, j + 1, k] < 0):
                    q = (vid[i - 1, j, k - 1], vid[i - 1, j, k], vid[i, j, k], vid[i, j, k - 1])
                    out.append(q if a else (q[3], q[2], q[1], q[0]))
                if i > 0 and j > 0 and a != (D[i, j, k + 1] < 0):
                    q = (vid[i - 1, j - 1, k], vid[i, j - 1, k], vid[i, j, k], vid[i - 1, j, k])
                    out.append(q if a else (q[3], q[2], q[1], q[0]))
    r = np.empty((len(out), 4), np.int32)
    for i in range(len(out)):
        for c in range(4):
            r[i, c] = out[i][c]
    return r


@njit(cache=True, parallel=True, fastmath=True)
def _nets_verts(D, vid, n, org, h, S, mode, sharp):
    """Dual contouring: one vertex per cell, placed where the tangent planes at the edge crossings meet."""
    nx, ny, nz = D.shape
    P = np.zeros((n, 3), np.float32)
    E = np.array([[0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 1],
                  [0, 0, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 1], [1, 0, 1, 1, 1, 1],
                  [0, 0, 0, 0, 0, 1], [1, 0, 0, 1, 0, 1], [0, 1, 0, 0, 1, 1], [1, 1, 0, 1, 1, 1]], np.int64)
    for i in prange(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v = vid[i, j, k]
                if v < 0:
                    continue
                m0 = 0.0; m1 = 0.0; m2 = 0.0; c = 0
                a00 = a01 = a02 = a11 = a12 = a22 = b0 = b1 = b2 = 0.0
                px = np.zeros(12); py = np.zeros(12); pz = np.zeros(12)
                for e in range(12):
                    da = D[i + E[e, 0], j + E[e, 1], k + E[e, 2]]; db = D[i + E[e, 3], j + E[e, 4], k + E[e, 5]]
                    if (da < 0) == (db < 0):
                        continue
                    t = da / (da - db)
                    px[c] = E[e, 0] + t * (E[e, 3] - E[e, 0]); py[c] = E[e, 1] + t * (E[e, 4] - E[e, 1]); pz[c] = E[e, 2] + t * (E[e, 5] - E[e, 2])
                    m0 += px[c]; m1 += py[c]; m2 += pz[c]; c += 1
                m0 /= c; m1 /= c; m2 /= c
                if sharp > 0 and abs(sdf(org[0] + (i + m0) * h, org[1] + (j + m1) * h, org[2] + (k + m2) * h, S, mode)[0]) < 0.6 * h:
                    for q in range(c):
                        gx, gy, gz = gradient(org[0] + (i + px[q]) * h, org[1] + (j + py[q]) * h, org[2] + (k + pz[q]) * h, S, mode, 0.12 * h)
                        d = gx * (px[q] - m0) + gy * (py[q] - m1) + gz * (pz[q] - m2)
                        a00 += gx * gx; a01 += gx * gy; a02 += gx * gz; a11 += gy * gy; a12 += gy * gz; a22 += gz * gz
                        b0 += gx * d; b1 += gy * d; b2 += gz * d
                    lam = 0.12 * c / sharp
                    a00 += lam; a11 += lam; a22 += lam
                    det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02)
                    if abs(det) > 1e-12:
                        x = (b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a12 - a11 * b2)) / det
                        y = (a00 * (b1 * a22 - a12 * b2) - b0 * (a01 * a22 - a12 * a02) + a02 * (a01 * b2 - b1 * a02)) / det
                        z = (a00 * (a11 * b2 - b1 * a12) - a01 * (a01 * b2 - b1 * a02) + b0 * (a01 * a12 - a11 * a02)) / det
                        l = max(abs(x), abs(y), abs(z))
                        f = 1.0 if l < 0.9 else 0.9 / l
                        m0 += x * f; m1 += y * f; m2 += z * f
                P[v, 0] = org[0] + (i + m0) * h; P[v, 1] = org[1] + (j + m1) * h; P[v, 2] = org[2] + (k + m2) * h
    return P


@njit(cache=True, fastmath=True)
def redistance(D, h):
    """True signed distance to the zero level of D (fast sweeping)."""
    nx, ny, nz = D.shape; big = 1e6
    U = np.full((nx, ny, nz), big, np.float32); fix = np.zeros((nx, ny, nz), np.bool_)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                d = D[i, j, k]; s = 0.0
                for ax in range(3):
                    a = big
                    for q in (-1, 1):
                        ii = i + (q if ax == 0 else 0); jj = j + (q if ax == 1 else 0); kk = k + (q if ax == 2 else 0)
                        if ii < 0 or jj < 0 or kk < 0 or ii >= nx or jj >= ny or kk >= nz:
                            continue
                        e = D[ii, jj, kk]
                        if (d < 0) != (e < 0):
                            a = min(a, abs(d) / (abs(d) + abs(e) + 1e-12))
                    if a < big:
                        s += 1.0 / (a * a + 1e-6)
                if s > 0:
                    U[i, j, k] = h / math.sqrt(s); fix[i, j, k] = True
    for it in range(8):
        r0 = range(nx) if it & 1 == 0 else range(nx - 1, -1, -1)
        for i in r0:
            for jj in range(ny):
                j = jj if it & 2 == 0 else ny - 1 - jj
                for kk in range(nz):
                    k = kk if it & 4 == 0 else nz - 1 - kk
                    if fix[i, j, k]:
                        continue
                    a = min(U[i - 1, j, k] if i > 0 else big, U[i + 1, j, k] if i < nx - 1 else big)
                    b = min(U[i, j - 1, k] if j > 0 else big, U[i, j + 1, k] if j < ny - 1 else big)
                    c = min(U[i, j, k - 1] if k > 0 else big, U[i, j, k + 1] if k < nz - 1 else big)
                    if a > b:
                        a, b = b, a
                    if b > c:
                        b, c = c, b
                    if a > b:
                        a, b = b, a
                    t = a + h
                    if t > b:
                        t = 0.5 * (a + b + math.sqrt(max(0.0, 2 * h * h - (a - b) ** 2)))
                        if t > c:
                            q = a + b + c
                            t = (q + math.sqrt(max(0.0, q * q - 3 * (a * a + b * b + c * c - h * h)))) / 3
                    if t < U[i, j, k]:
                        U[i, j, k] = t
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if D[i, j, k] < 0:
                    U[i, j, k] = -U[i, j, k]
    return U


def closed_mesh(S, lo, hi, h, r, sharp=1.0):
    """Sculpt with every joint narrower than 2r filled: fewer tunnels, better triangles."""
    lo = np.asarray(lo, float); dim = np.ceil((np.asarray(hi, float) - lo) / h).astype(np.int64) + 1; t = time.time()
    D = np.empty(tuple(dim), np.float32); eval_grid(S, lo, h, dim, 0, D)
    P = redistance(redistance(D, h) - r, h) + r; P = np.minimum(P, redistance(D, h))
    vid, n = _nets_count(P); F = _nets_faces(P, vid); V = _nets_verts(P, vid, n, lo, h, S, 0, sharp)
    say(f"closed_mesh h={h} r={r} dim={tuple(int(x) for x in dim)} {len(F)} quads, {time.time() - t:.1f}s")
    return V, F, P


def mesh_field(S, lo, hi, h, mode, sharp=1.0):
    """Quad mesh of the field inside the box lo..hi.  The surface stays open where it leaves the box."""
    lo = np.asarray(lo, float); dim = np.ceil((np.asarray(hi, float) - lo) / h).astype(np.int64) + 1
    D = np.empty(tuple(dim), np.float32)
    t = time.time(); eval_grid(S, lo, h, dim, mode, D); t1 = time.time()
    vid, n = _nets_count(D)
    F = _nets_faces(D, vid); V = _nets_verts(D, vid, n, lo, h, S, mode, sharp)
    say(f"mesh_field h={h} dim={tuple(int(x) for x in dim)} field {t1 - t:.1f}s mesh {time.time() - t1:.1f}s  {len(F)} quads")
    return V, F, D


def keep_parts(V, F, min_faces=400, keep=None):
    """Drops loose crumbs and closed bubbles; returns compacted arrays."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    a = np.concatenate([F[:, i] for i in range(F.shape[1])]); b = np.concatenate([F[:, (i + 1) % F.shape[1]] for i in range(F.shape[1])])
    k, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    fl = lab[F[:, 0]]; cnt = np.bincount(fl, minlength=k)
    ok = cnt >= min_faces
    if keep is not None:
        ok &= keep(lab, k, V)
    F = F[ok[fl]]
    used = np.zeros(n, bool); used[F.ravel()] = True
    m = np.cumsum(used) - 1
    return V[used], m[F].astype(np.int32)


# ====================================================================== convex blocks
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def box_poly(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    q = lambda *i: [v[k] for k in i]
    return [((-1., 0., 0.), -x0, "edge", q(0, 1, 3, 2)), ((1., 0., 0.), x1, "edge", q(4, 5, 7, 6)),
            ((0., -1., 0.), -y0, "edge", q(0, 1, 5, 4)), ((0., 1., 0.), y1, "edge", q(2, 3, 7, 6)),
            ((0., 0., -1.), -z0, "edge", q(0, 2, 6, 4)), ((0., 0., 1.), z1, "edge", q(1, 3, 7, 5))]


def clip(F, n, d, tag, eps=1e-6):
    """Part of the convex polyhedron F with n.p <= d, or None."""
    n = (float(n[0]), float(n[1]), float(n[2])); d = float(d)
    out = []; cap = []; cut = False; inside = False
    for face in F:
        pts = face[3]; s = [dot(n, p) - d for p in pts]
        hi = max(s); lo = min(s)
        if hi <= eps:
            out.append(face); inside = inside or lo < -eps
            continue
        cut = True
        if lo >= -eps:
            continue
        inside = True
        poly = []
        for i in range(len(pts)):
            a = pts[i]; b = pts[(i + 1) % len(pts)]; sa = s[i]; sb = s[(i + 1) % len(pts)]
            if sa <= 0:
                poly.append(a)
            if (sa < 0 < sb) or (sb < 0 < sa):
                t = sa / (sa - sb); p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
                poly.append(p); cap.append(p)
            elif sa == 0:
                cap.append(a)
        if len(poly) >= 3:
            out.append((face[0], face[1], face[2], poly))
    if not cut:
        return F
    if not inside or len(cap) < 3:
        return None
    c = np.mean(cap, 0); a = unit(np.cross(n, (0.3, 0.5, 0.81) if abs(n[0]) > 0.5 else (0.9, 0.1, 0.2))); b = np.cross(n, a)
    q = np.asarray(cap) - c; o = np.argsort(np.arctan2(q @ b, q @ a))
    out.append((n, d, tag, [cap[i] for i in o]))
    return out


def split(F, n, d, tag):
    A = clip(F, n, d, tag); B = clip(F, (-n[0], -n[1], -n[2]), -d, tag)
    return A, B


def pts_of(F):
    return np.asarray([p for f in F for p in f[3]])


def extent(F, n):
    s = pts_of(F) @ np.asarray(n); return s.min(), s.max()


def centre(F):
    return pts_of(F).mean(0)


def rot_axis(ax, ang):
    ax = unit(ax); c, s = math.cos(ang), math.sin(ang); x, y, z = ax
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


class Mass:
    """A growing list of blocks plus the settings of the field."""
    DEFAULT = dict(r=0.008, R1=0.07, c1=0.30, k1=0.45, R2=0.028, c2=0.10, k2=0.6, hack=0.010, coarse=0.0, plate=0.012, lam=0.003, ledge=0.010, grain=0.0016,
                   crack=0.0, pit=0.0, soft=0.0, fresh=0.0)

    def __init__(self, seed, bedding=(0, 0, 1), warp=(0.05, 1.7, 0.008, 0.35), unit_scale=1.0, bin_size=0.2, far=0.24, macro=0.0, pit_cell=0.14):
        self.rng = np.random.default_rng(seed); self.seed = seed; self.B = unit(bedding)
        self.warp = warp; self.u = unit_scale; self.bin = bin_size; self.far = far; self.macro = macro; self.pit_cell = pit_cell
        self.F = []; self.P = []; self.scoops = []

    def add(self, F, gap=None, move=None, **par):
        """gap: dict tag -> joint half width; move: (rotation matrix, translation) about the block centre."""
        pl = []
        gap = gap or {}
        for n, d, tag, pts in F:
            g = gap.get(tag, gap.get("*", 0.0))
            pl.append([n[0], n[1], n[2], d - g, d - g if g > 0.028 * self.u else d + 0.007 * self.u])
        pl = np.asarray(pl); v = pts_of(F)
        if move is not None:
            R, t = move; c = v.mean(0)
            n = pl[:, :3] @ R.T; pl[:, 3:5] += (n @ (c + t) - pl[:, :3] @ c)[:, None]; pl[:, :3] = n
            v = (v - c) @ R.T + c + t
        p = dict(self.DEFAULT); p.update(par)
        rng = self.rng
        p.setdefault("rnd", rng.random()); p.setdefault("bed", 0); p.setdefault("typ", 0)
        o = rng.uniform(-40, 40, 3)
        p["ox"], p["oy"], p["oz"] = o
        self.F.append((pl, v.min(0), v.max(0))); self.P.append([float(p[k]) for k in BP])
        return len(self.F) - 1

    def scoop(self, c, r, depth=1e9, squash=(1, 1, 1), block=-1):
        self.scoops.append([*map(float, c), float(r), float(depth), *map(float, squash), float(block)])

    def field(self):
        bs = np.cumsum([0] + [len(f[0]) for f in self.F]).astype(np.int32); pl = np.concatenate([f[0] for f in self.F])
        lo = np.array([f[1] for f in self.F]) - self.far; hi = np.array([f[2] for f in self.F]) + self.far
        go = lo.min(0); gd = np.maximum(np.ceil((hi.max(0) - go) / self.bin).astype(np.int64), 1)

        def bins(lo, hi):
            a = np.clip(np.floor((lo - go) / self.bin).astype(int), 0, gd - 1); b = np.clip(np.floor((hi - go) / self.bin).astype(int), 0, gd - 1)
            cells = []; who = []
            for i in range(len(a)):
                g = np.meshgrid(*[np.arange(a[i, k], b[i, k] + 1) for k in range(3)], indexing="ij")
                c = ((g[0] * gd[1] + g[1]) * gd[2] + g[2]).ravel(); cells.append(c); who.append(np.full(len(c), i))
            if not cells:
                return np.zeros(int(gd.prod()) + 1, np.int32), np.zeros(0, np.int32)
            cells = np.concatenate(cells); who = np.concatenate(who); o = np.argsort(cells, kind="stable")
            return np.concatenate([[0], np.cumsum(np.bincount(cells, minlength=int(gd.prod())))]).astype(np.int32), who[o].astype(np.int32)

        cs, cl = bins(lo, hi)
        sph = np.asarray(self.scoops, float).reshape(-1, 9)
        rr = sph[:, 3:4] / np.maximum(sph[:, 5:8], 1e-6)
        ss, sl = bins(sph[:, :3] - rr - 0.02, sph[:, :3] + rr + 0.02)
        g = np.zeros(16); g[0:3] = self.B; g[3:7] = self.warp; g[7] = self.seed * 101 % 100000; g[8] = self.u; g[9] = self.far; g[10] = self.macro
        g[14] = self.pit_cell
        return Rock(pl, bs, np.asarray(self.P), go.astype(float), float(self.bin), gd, cs, cl, g, sph, ss, sl)


def save_field(S, path, **extra):
    np.savez(path, **{k: getattr(S, k) for k in Rock._fields}, **extra)


def load_field(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in Rock._fields}; d["gs"] = float(d["gs"])
    return Rock(**d), z


# ====================================================================== generators
def shatter(F, axes, size, rng, wobble=0.10, tags=("J1", "J2", "J3"), loose=0.45, depth=0):
    """Recursive splitting along the joint directions until pieces are about `size`.  Joints end at older joints."""
    ex = [extent(F, a) for a in axes]
    ratio = [(e[1] - e[0]) / s for e, s in zip(ex, size)]
    k = int(np.argmax(ratio))
    if ratio[k] < 1.0 + loose * rng.random() or depth > 14:
        return [F]
    n = unit(axes[k] + rng.normal(0, wobble, 3)); lo, hi = extent(F, n)
    if ratio[k] > 2.6:
        t = rng.uniform(0.3, 0.7)
    else:
        t = rng.uniform(0.33, 0.67)
    A, B = split(F, n, lo + t * (hi - lo), tags[k])
    out = []
    for P in (A, B):
        if P is not None:
            out += shatter(P, axes, size, rng, wobble, tags, loose, depth + 1)
    return out


def chunk(size, rng, n=9, flat=(1, 1, 1), at=(0, 0, 0)):
    """A free angular stone: a box cut by random planes."""
    s = np.asarray(size, float) * 0.5
    F = box_poly(-s, s)
    for _ in range(n):
        d = unit(rng.normal(size=3)); reach = np.abs(d * s).sum()
        G = clip(F, d, reach * rng.uniform(0.52, 0.86), "chip")
        F = G or F
    R = rot_axis(rng.normal(size=3), rng.uniform(0, math.pi)) @ np.diag(flat)
    return [((0, 0, 0), 0, f[2], [tuple(R @ np.asarray(p) + at) for p in f[3]]) for f in F]


def replane(F):
    """Recomputes the planes from the vertices (after a free transform)."""
    c = pts_of(F).mean(0); out = []
    for n, d, tag, pts in F:
        p = np.asarray(pts); q = p.mean(0); a = p - q
        n = np.zeros(3)
        for i in range(len(p)):
            n += np.cross(a[i], a[(i + 1) % len(p)])
        if np.linalg.norm(n) < 1e-12:
            continue
        n = unit(n)
        if n @ (q - c) < 0:
            n = -n
        out.append((tuple(n), float(n @ q), tag, pts))
    return out


def exposure(blocks, eps=0.05):
    """For each block and face: is the space just outside it empty?  Returns a list of bool lists."""
    planes = [np.asarray([[*f[0], f[1]] for f in F]) for F in blocks]
    lo = np.array([pts_of(F).min(0) for F in blocks]); hi = np.array([pts_of(F).max(0) for F in blocks])
    res = []
    for i, F in enumerate(blocks):
        r = []
        for f in F:
            p = np.asarray(f[3]); c = p.mean(0); q = np.concatenate([[c], c + 0.6 * (p - c)]) + np.asarray(f[0]) * eps
            free = np.ones(len(q), bool)
            near = np.where((lo < q.max(0)).all(1) & (hi > q.min(0)).all(1))[0]
            for j in near:
                if j != i:
                    free &= ~((q @ planes[j][:, :3].T - planes[j][:, 3]) < 0).all(1)
            r.append(free.mean())
        res.append(r)
    return res


def break_block(F, exp, axes, rng, hard, under=True):
    """Breaks exposed corners and edges off a block.  Returns the pieces that stay: list of (F, kind)."""
    pieces = [(F, 0)]
    c = centre(F); dims = np.array([extent(F, a)[1] - extent(F, a)[0] for a in axes])
    ev = {}
    for f, e in zip(F, exp):
        if e > 0.5:
            for p in f[3]:
                k = tuple(np.round(p, 4)); ev[k] = ev.get(k, 0) + 1
    corners = [np.asarray(k) for k, n in ev.items() if n >= 2]
    if not corners:
        return pieces
    # stepped notches along joint directions
    for _ in range(rng.poisson(1.1 * hard)):
        v = corners[rng.integers(len(corners))]; i, j = rng.permutation(3)[:2]
        na = unit(axes[i] + rng.normal(0, 0.10, 3)) * np.sign((v - c) @ axes[i]); nb_ = unit(axes[j] + rng.normal(0, 0.12, 3)) * np.sign((v - c) @ axes[j])
        da = na @ v - dims[i] * rng.uniform(0.10, 0.42); db = nb_ @ v - dims[j] * rng.uniform(0.12, 0.45)
        new = []
        for P, kind in pieces:
            A, B = split(P, na, da, "brk")
            if A is not None:
                new.append((A, kind))
            if B is not None:
                C = clip(B, nb_, db, "brk")
                if C is not None:
                    new.append((C, kind))
        pieces = new or pieces
    # oblique corner breaks
    for _ in range(rng.poisson(1.6 * hard)):
        v = corners[rng.integers(len(corners))]
        n = unit((v - c) / np.maximum(dims, 0.05) + rng.normal(0, 0.30, 3)); q = v - (v - c) * rng.uniform(0.10, 0.38)
        if not under and n[2] < 0.05:                             # free-standing blocks must keep their seat
            continue
        new = []
        for P, kind in pieces:
            A = clip(P, n, n @ q, "brk")
            if A is not None:
                new.append((A, kind))
        pieces = new or pieces
    return pieces


def smooth01(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def pn1(s, *q):
    return pn(float(q[0]), float(q[1]) if len(q) > 1 else 0.37, float(q[2]) if len(q) > 2 else 0.61, int(s))


def sheets(F, n, step, rng, tag, jit=0.03):
    """Cuts F into parallel sheets about `step` thick."""
    lo, hi = extent(F, n); out = []; d = lo + step * rng.uniform(0.3, 1.0)
    while F is not None and d < hi - 0.25 * step:
        m = unit(n + rng.normal(0, jit, 3)); c = centre(F); q = c + n * (d - n @ c)
        A, F = split(F, m, m @ q, tag)
        if A is not None:
            out.append(A)
        d += step * rng.uniform(0.7, 1.45)
    if F is not None:
        out.append(F)
    return out


def make_cliff(seed, beds, joint=1.9, turn=14, master=((-1.6, 0.05), (1.5, 0.04)), shear=(), batter=78, relief=0.30, panel=0.28, hard=1.0, tilt=(15, 5),
               crush=0.18, weather=0.35, top=5.0, shape=None, hackle=0.013, pit=0.0, jitter=1.0, plate=0.012, debris=34, spall=0.35, depth=0.60,
               socket=0.10, open_=0.22, rough=0.35, ledge=0.016, fallen=4, stones=260, columns=0.0):
    """beds: list of (thickness, kind) with kind 'hard' | 'soft', repeated from the bottom up.
    joint: joint spacing as a multiple of bed thickness;  depth: the same for the joints that run along the face;
    master: (x, half gap) of joints through every bed;  shear: (x at z=2.5, lean in degrees, half gap) of oblique ones;
    open_: share of joints that gape;  socket: share of front blocks that fell out;  rough: share of broken, unjointed faces."""
    a, b = math.radians(tilt[0]), math.radians(tilt[1])
    B = unit((math.sin(a), math.sin(b), math.cos(a) * math.cos(b)))
    M = Mass(seed, B, warp=(0.055, 1.9, 0.010, 0.42)); rng = M.rng
    x = unit(np.array([1.0, 0, 0]) - B[0] * B); x = rot_axis(B, math.radians(turn)) @ x; y = np.cross(B, x)
    axes = [x, y, B]
    ph = rng.uniform(0, 50, 4)

    def face(px, pz):
        """y of the rock face at (x, z): batter, buttresses, set back at both ends of the module."""
        px = np.atleast_1d(np.asarray(px, float)); pz = np.atleast_1d(np.asarray(pz, float))
        f = -1.30 + (pz + 0.6) / math.tan(math.radians(batter))
        n = np.array([pn1(seed, X / 2.6 + ph[0], ph[1], Z / 2.2 + ph[2]) for X, Z in zip(px, pz)])
        f = f + relief * n * 1.4 + 1.15 * np.clip((np.abs(px) - 3.2) / 1.2, 0, 2) ** 1.6
        return f + shape(px, pz) if shape is not None else f

    lo = (-4.75, -2.3, -0.62); hi = (4.75, 1.55, 6.3)
    vol = box_poly(lo, hi); w0, w1 = extent(vol, B)
    slabs = []; w = w0 - rng.uniform(0, beds[0][0]); k = 0; rest = vol; planes = []                 # bedding
    while rest is not None and w < w1:
        t, kind = beds[k % len(beds)]; t *= rng.uniform(0.88, 1.14); w += t
        n = unit(B + rng.normal(0, 0.010, 3)); A, rest = split(rest, n, w * (n @ B), "bed"); planes.append((n, w * (n @ B), k))
        if A is not None:
            slabs.append((A, kind, k, t))
        k += 1
    cuts = [(unit(x + np.array([0, rng.normal(0, 0.05), rng.normal(0, 0.05)])), mx, 0.0, mg) for mx, mg in master]
    for sx, lean, mg in shear:
        l = math.radians(lean); cuts.append((unit((math.cos(l), rng.uniform(-0.2, 0.2), math.sin(l))), sx, 2.5, mg))
    blocks = []; info = []; panel_off = {}; panel_up = rng.uniform(-1, 1, 64)
    for F, kind, k, t in slabs:
        pieces = [(F, 0)]
        for mi, (n, mx, mz, mg) in enumerate(cuts):                                                  # joints that cut every bed
            new = []; m = unit(n + rng.normal(0, 0.012, 3))
            for P, pid in pieces:
                A, C = split(P, m, m @ (mx + rng.normal(0, 0.025), -1.0, mz), f"M{mi}")
                new += [(q, i) for q, i in ((A, pid), (C, pid + (1 << mi))) if q is not None]
            pieces = new
        for P, pid in pieces:
            if pid not in panel_off:
                panel_off[pid] = rng.uniform(-1, 1) * panel
            off = panel_off[pid] + rng.normal(0, 0.30) * panel
            if kind == "soft":
                for q in sheets(P, unit(x), 0.55, rng, "J1"):
                    c = centre(q); rec = float(face(c[0], c[2])[0]) + off + rng.uniform(0.10, 0.26)
                    n = unit((0.0, -1.0, 1 / math.tan(math.radians(batter)))); q = clip(q, n, n @ (c[0], rec, c[2]), "J2")
                    if q is not None:
                        blocks.append(q); info.append((kind, k, t, pid, off))
                continue
            span = joint * max(t, 0.32); sheet = depth * max(t, 0.4) ** 0.6
            jo = unit(x + rng.normal(0, 0.06, 3)); e = extent(P, jo); pos = []; d = e[0] + span * rng.uniform(0.2, 1.0)
            while d < e[1] - 0.2 * span:
                pos.append((unit(jo + rng.normal(0, 0.07, 3)), d)); d += span * float(np.clip(rng.lognormal(0, 0.45), 0.35, 2.2))
            for q in sheets(P, unit(y + rng.normal(0, 0.03, 3)), sheet, rng, "J2", 0.035):
                parts = [q]
                for n, d in pos:
                    if rng.random() < 0.18:
                        continue
                    new = []
                    for g in parts:
                        c = centre(g); r = c + n * (d + rng.normal(0, 0.05) - n @ c)
                        new += [v for v in split(g, n, n @ r, "J1") if v is not None]
                    parts = new
                for v in parts:
                    blocks.append(v); info.append((kind, k, t, pid, off))
    # take away everything in front of the face, above the crest and beyond the ragged ends
    keep = []; cs = np.array([centre(F) for F in blocks]); fy = face(cs[:, 0], cs[:, 2])
    for i, F in enumerate(blocks):
        kind, k, t, pid, off = info[i]; c = cs[i]; e = extent(F, (0, 1, 0)); dy = min(e[1] - e[0], 0.8)
        s = c[1] - fy[i] - off - (0.03 if kind == "soft" else 0.0) + rng.normal(0, 0.07 * jitter) * dy
        endx = 4.05 + 0.7 * pn1(seed + 6, k * 0.7 + ph[0], math.copysign(3.3, c[0]), c[1] * 0.8) - (0.5 if kind == "soft" else 0)
        crest = top + 0.75 * pn1(seed + 5, c[0] / 1.6 + ph[1], ph[2]) + 0.10 * (c[1] - 0.3) + columns * panel_up[pid % 64]
        if s < 0 or abs(c[0]) > endx or c[2] > crest or c[1] > 1.3 + 0.45 * c[2]:
            continue
        if abs(c[0]) > 3.1 and rng.random() < 0.42 * min(1.0, (abs(c[0]) - 3.1) / 0.8) and s < 1.0:
            continue
        keep.append(i)
    blocks = [blocks[i] for i in keep]; info = [info[i] for i in keep]
    ex = exposure(blocks)
    gone = [max(e or [0]) > 0.6 and info[i][0] == "hard" and rng.random() < socket and centre(blocks[i])[2] > 0.5 for i, e in enumerate(ex)]
    blocks = [b_ for b_, g in zip(blocks, gone) if not g]; info = [b_ for b_, g in zip(info, gone) if not g]
    say(f"cliff: {len(slabs)} beds, {len(blocks)} blocks")
    for i, F in enumerate(blocks):                                                                   # noses that stick out too far break off
        c = centre(F); lim = float(face(c[0], c[2])[0]) + info[i][4] - rng.uniform(0.25, 0.55) * jitter
        if extent(F, (0, 1, 0))[0] < lim:
            n = unit((rng.normal(0, 0.20), -1, rng.normal(0.08, 0.16))); q = np.array([c[0], lim, c[2]])
            blocks[i] = clip(F, n, n @ q, "brk") or F
    for i, F in enumerate(blocks):                                                                   # nothing pointed on the crest
        c = centre(F); lim = top + 0.28 + 0.75 * pn1(seed + 5, c[0] / 1.6 + ph[1], ph[2]) + 0.10 * (c[1] - 0.3) + columns * panel_up[info[i][3] % 64]; e = extent(F, (0, 0, 1))
        if e[1] > lim:
            n = unit((rng.normal(0.20, 0.14), rng.normal(-0.05, 0.16), 1)); g = clip(F, n, n @ (c[0], c[1], max(lim - rng.uniform(0, 0.15), e[0] + 0.3 * (e[1] - e[0]))), "brk")
            blocks[i] = g or F
    hard_ = [(np.asarray([[*f[0], f[1]] for f in F]), pts_of(F).min(0), pts_of(F).max(0)) for F, q in zip(blocks, info) if q[0] == "hard"]

    def front_at(px, pz):
        """y where a level line of sight into the cut meets hard rock."""
        y_ = np.arange(-2.2, 1.6, 0.03); q = np.stack([np.full_like(y_, px), y_, np.full_like(y_, pz)], 1); m = 1.5
        for pl, a_, b_ in hard_:
            if a_[0] <= px <= b_[0] and a_[2] <= pz <= b_[2] and a_[1] < m:
                w_ = ((q @ pl[:, :3].T - pl[:, 3]) < 0).all(1)
                if w_.any():
                    m = min(m, y_[w_].min())
        return m

    for i, F in enumerate(blocks):                                                                   # shale weathers back behind the beds that hold it
        if info[i][0] == "soft":
            c = centre(F); e = extent(F, B); xs = extent(F, (1, 0, 0)); t = info[i][2]; ys = []
            for X in np.linspace(xs[0] + 0.08, xs[1] - 0.08, 3):
                zc = c[2] - (X - c[0]) * B[0] / B[2]; ys += [front_at(X, zc + t * 0.5 + 0.06), front_at(X, zc - t * 0.5 - 0.06)]
            y_ = float(np.max(ys)) + rng.uniform(0.05, 0.16); n = unit((rng.normal(0, 0.12), -1.0, 1 / math.tan(math.radians(batter))))
            blocks[i] = clip(F, n, n @ (c[0], y_, c[2]), "J2") if y_ < 1.4 else None
    info = [q for F, q in zip(blocks, info) if F is not None]; blocks = [F for F in blocks if F is not None]; count = 0
    for _ in range(6):                                                                               # nothing hangs in the air at the ragged ends
        ex = exposure(blocks); held = [abs(centre(F)[0]) < 2.8 or centre(F)[2] < 0.4 or any(f[0][2] < -0.6 and q < 0.55 for f, q in zip(F, e)) for F, e in zip(blocks, ex)]
        if all(held):
            break
        blocks = [F for F, h in zip(blocks, held) if h]; info = [q for q, h in zip(info, held) if h]
    else:
        ex = exposure(blocks)                                                                        # the list changed in the last round
    for i, F in enumerate(blocks):
        kind, k, t, pid, off = info[i]; c = centre(F); front = max(ex[i] or [0]) > 0.4
        wea = weather * (0.30 + 0.70 * float(smooth01(c[2], top - 2.2, top)))
        zone = 0.5 + 1.1 * pn1(seed + 8, c[0] / 1.5 + 9, c[2] / 1.2, ph[3])                          # massive .. crushed
        if not front:
            M.add(F, gap={"*": -0.006}, bed=k, typ=0, hack=hackle, r=0.01, k1=0, k2=0)
            continue
        if kind == "soft":
            M.add(F, gap={"*": -0.004}, bed=k, typ=1, soft=1.0, r=0.012, R1=0.05, k1=0.0, R2=0.03, k2=0.0, hack=0.055, grain=0.0024)
            continue
        crushed = zone > 1 - crush * 2.2 + rng.normal(0, 0.10)
        parts = [(P, 0) for P, _ in break_block(F, ex[i], axes, rng, hard * (1.3 if crushed else 0.75))]
        size = float(np.cbrt(np.prod([extent(F, q)[1] - extent(F, q)[0] for q in axes])))
        shift = np.array([0, rng.normal(0, 0.016), 0]) * jitter; swing = rot_axis(rng.normal(size=3), rng.normal(0, 0.010) * jitter)
        more = []
        for P, _ in parts:
            u = rng.random()
            if crushed:                                               # shards of very different size
                sz = rng.uniform(0.20, 0.50)
                more += [(q, 2) for q in shatter(P, axes, (sz * rng.uniform(0.8, 1.6), sz, sz * rng.uniform(0.7, 1.3)), rng, 0.34, ("S", "S", "S"), 1.3)]
            elif u < 0.25 and size > 0.4:                             # one or two cracks right through
                Q = [P]
                for _ in range(1 + int(rng.random() < 0.4)):
                    v = Q.pop(int(rng.integers(len(Q)))); n = unit(axes[int(rng.choice([0, 0, 1, 2]))] + rng.normal(0, 0.30, 3)); e = extent(v, n)
                    Q += [q for q in split(v, n, e[0] + rng.uniform(0.25, 0.75) * (e[1] - e[0]), "S") if q is not None]
                more += [(q, 1) for q in Q]
            else:
                more.append((P, 0))
        gape = {t_: (rng.uniform(0.012, 0.030) if rng.random() < open_ else -0.0015) for t_ in ("J1", "J2", "bed", "S")}
        gape["S"] = -0.0012 if rng.random() < 0.8 else 0.008
        for mi, cut in enumerate(cuts):
            gape[f"M{mi}"] = cut[3] * rng.uniform(0.6, 1.2)
        gape.update({"brk": 0.0, "edge": 0.0, "*": -0.0015})
        broken = rng.random() < rough
        for P, kd in more:
            pc = centre(P); v = pts_of(P); dim = v.max(0) - v.min(0); sz = float(np.cbrt(max(dim.prod(), 1e-6)))
            if sz < 0.06 or (kd == 2 and pc[1] < float(face(pc[0], pc[2])[0]) + off + 0.04 and rng.random() < 0.40):
                continue                                              # too small, or fell out
            R = swing if kd < 2 else rot_axis(rng.normal(size=3), rng.normal(0, 0.07) * jitter)
            tr = shift + np.array([rng.normal(0, 0.002), rng.normal(0, (0.0, 0.010, 0.040)[kd]), 0]) * jitter
            sm = float(np.clip(sz / 0.5, 0.30, 1.0)); fresh = float(rng.random() < (0.25 if kd < 2 else 0.6))
            id_ = M.add(P, gap=gape, move=(R, tr), bed=k, typ=0, fresh=fresh, r=((0.006 if kd < 2 else 0.003) + 0.045 * wea) * sm, R1=(0.060 + 0.06 * wea) * sm, k1=0.38, c1=0.26 * sm,
                        R2=0.024 * sm ** 0.5, k2=0.6, c2=0.085, coarse=rng.uniform(0.03, 0.07) * sm if broken else 0.0,
                        hack=hackle * (rng.uniform(0.45, 1.0) + 0.9 * fresh) * sm, plate=plate * rng.uniform(0.2, 1.3) * sm, lam=rng.uniform(0.0008, 0.0045), ledge=ledge * rng.uniform(0.2, 1.4) * sm, grain=rng.uniform(0.0014, 0.0026),
                        crack=0.028 if kd == 0 and rng.random() < 0.55 and sz > 0.5 else 0.0, pit=pit * float(rng.random() < 0.6))
            count += 1
            if sz > 0.40 and kd < 2 and rng.random() < spall:          # a conchoidal scar on the open face
                fr = min(P, key=lambda f: f[0][1]); q = np.asarray(fr[3]); e0 = q[rng.integers(len(q))]; s_ = e0 + (q.mean(0) - e0) * rng.uniform(-0.05, 0.45)
                rad = rng.uniform(0.7, 2.0); dep = rng.uniform(0.015, 0.045); M.scoop(s_ + np.asarray(fr[0]) * (rad - dep), rad, 0.07, block=id_)
    X = -3.75                                                                                        # solid core with the same beds: no holes through the wall
    while X < 3.7:
        X1 = min(X + rng.uniform(0.55, 1.55), 3.8); xm = 0.5 * (X + X1); q = face(np.array([X, xm, X1] * 2), np.array([0.0] * 3 + [5.0] * 3)); y0 = q[:3].max() + 0.74; y1 = q[3:].max() + 0.74
        zt = top - 0.55 - 0.42 * max(0.0, abs(xm) - 2.0) ** 1.3 + 0.5 * pn1(seed + 5, xm / 1.6 + ph[1], ph[2])
        n = unit((rng.normal(0, 0.05), -5.0, y1 - y0)); C = clip(box_poly((X - 0.01, -2.3, -0.62), (X1 + 0.01, 1.55, zt)), n, n @ (xm, y0, 0.0), "core")
        for m, d, k in planes:
            if C is None:
                break
            A, C = split(C, m, d, "bed")
            if A is not None:
                soft = beds[k % len(beds)][1] == "soft"
                M.add(A, gap={"*": -0.004}, move=(np.eye(3), np.array([0, (0.10 if soft else 0.0) + rng.uniform(-0.09, 0.05), 0])), bed=k, typ=int(soft), soft=float(soft), r=0.014, R1=0.07, c1=0.27, k1=0.0 if soft else 0.4,
                      R2=0.026, c2=0.09, k2=0.0 if soft else 0.5, hack=0.05 if soft else hackle, coarse=0.0 if soft else 0.05, plate=plate, ledge=ledge, grain=0.002)
        X = X1
    for _ in range(debris):                                                                          # stones that came to rest at the foot
        px = rng.uniform(-3.9, 3.9); f = float(face(px, 0.0)[0]); s = float(np.clip(rng.lognormal(math.log(0.15), 0.6), 0.07, 0.6))
        at = (px, f - rng.uniform(-0.1, 0.45) * (0.5 + s), s * 0.12 - 0.04)
        M.add(replane(chunk((s, s * rng.uniform(0.6, 0.9), s * rng.uniform(0.4, 0.7)), rng, 8, at=at)), bed=int(rng.integers(0, 9)), typ=2, r=0.006, R1=0.05 * s / 0.3, c1=0.2, k1=0.5,
              hack=0.006, plate=0.004, grain=0.0018, fresh=0.5)
    for _ in range(fallen):                                                                          # a few big ones fell and stayed
        px = rng.uniform(-3.4, 3.4); f = float(face(px, 0.0)[0]); s = rng.uniform(0.45, 0.95)
        boulder(M, (s, s * rng.uniform(0.6, 0.9), s * rng.uniform(0.45, 0.8)), (px, f - rng.uniform(0.0, 0.35), s * 0.02), rng, bed=int(rng.integers(0, 9)))
    ledge_stones(M, (lo, hi), stones, rng)
    say(f"cliff: {len(M.F)} pieces in the field, {count} in the front")
    return M, axes, face


def boulder(M, size, at, rng, cuts=7, breaks=1.4, wea=0.0, turn=True, **par):
    """One free block: planes, stepped breaks, cracks.  Adds one to four pieces to the mass."""
    s = np.asarray(size, float); F = replane(chunk(s, rng, cuts)); R = rot_axis(rng.normal(size=3), rng.uniform(0, 0.5 if turn else 0.12)); ax = [R[:, 0], R[:, 1], R[:, 2]]
    parts = [P for P, _ in break_block(F, [1.0] * len(F), ax, rng, breaks)]; m = float(np.cbrt(s.prod())); sm = float(np.clip(m / 0.5, 0.3, 1.3)); o = []
    for P in parts:
        P = [(n, d + float(np.dot(n, at)), t, [tuple(np.asarray(q) + at) for q in v]) for n, d, t, v in P]
        q = dict(typ=2, r=(0.006 + 0.05 * wea) * sm, R1=(0.075 + 0.07 * wea) * sm, c1=0.27 * sm, k1=0.5, R2=0.026 * sm, c2=0.085, k2=0.6, hack=0.012 * sm, coarse=0.035 * sm, plate=0.012 * sm,
                 ledge=0.012 * sm, lam=0.003, grain=0.0019, crack=0.022 if rng.random() < 0.6 and m > 0.4 else 0.0, fresh=float(rng.random() < 0.5))
        q.update(par); o.append(M.add(P, gap={"brk": -0.001}, move=(rot_axis(rng.normal(size=3), rng.normal(0, 0.01)), rng.normal(0, 0.004, 3) * sm), **q))
    return o


def ledge_stones(M, box, n, rng, med=0.055, sig=0.5, smax=0.22, h=0.04):
    """Crumbs of rock that lie on ledges, most of them against the wall behind."""
    S = M.field(); lo = np.asarray(box[0], float); dim = np.ceil((np.asarray(box[1]) - lo) / h).astype(np.int64) + 1
    D = np.empty(tuple(dim), np.float32); eval_grid(S, lo, h, dim, 0, D); 
    solid = D < 0; m = 5
    top = solid[:, :, :-m] & ~solid[:, :, 1:-m + 1] & ~solid[:, :, m:]; top[:, -7:] = False; top[:, :, :14] = False
    gz = D[:, :, 2:-m + 2] - D[:, :, :-m]
    wall = np.zeros_like(top); wall[:, :-6] = solid[:, 6:, 3:-m + 3] | solid[:, 3:-3, 3:-m + 3]
    open_front = ~solid[:, :, 3:-m + 3]
    i, j, k = np.where(top & (gz > 0.055) & open_front); w = np.where(wall[i, j, k], 1.0, 0.22)
    if len(i) == 0:
        return
    for q in rng.choice(len(i), min(n, len(i)), replace=False, p=w / w.sum()):
        s = float(np.clip(rng.lognormal(math.log(med), sig), 0.025, smax)); z0, z1 = D[i[q], j[q], k[q]], D[i[q], j[q], k[q] + 1]
        at = lo + (np.array([i[q], j[q], k[q] + z0 / (z0 - z1)]) + [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0]) * h + [0, 0, s * 0.20]
        M.add(replane(chunk((s, s * rng.uniform(0.6, 0.95), s * rng.uniform(0.45, 0.8)), rng, 7, at=at)), bed=int(rng.integers(0, 9)), typ=2, r=0.003, R1=0.02, c1=0.1, k1=0.4, k2=0.0,
              hack=0.004, plate=0.0, ledge=0.0, lam=0.0, grain=0.0016, fresh=0.7)


def cliff_a():
    """Thick and thin beds with shale partings: the classic cut."""
    beds = [(1.05, "hard"), (0.12, "soft"), (0.60, "hard"), (1.35, "hard"), (0.22, "soft"), (0.50, "hard"), (0.28, "hard"), (0.08, "soft")]
    return make_cliff(11, beds, joint=1.9, turn=15, master=((-1.9, 0.05), (1.6, 0.035)), shear=((0.6, 33, 0.04), (-3.0, -24, 0.02)))


def cliff_b():
    """Massive sandstone: slabs of two metres, spall scars, hollows weathering out of the upper bed."""
    beds = [(2.10, "hard"), (0.12, "soft"), (1.55, "hard"), (2.45, "hard"), (0.26, "soft"), (0.95, "hard")]
    return make_cliff(23, beds, joint=1.15, turn=-13, master=((-2.35, 0.06), (0.85, 0.045)), shear=((2.2, -30, 0.05), (-0.6, 38, 0.02)), relief=0.42, panel=0.36, hard=0.8,
                      crush=-0.4, socket=0.05, spall=0.95, rough=0.5, pit=0.055, ledge=0.020, plate=0.020, depth=0.55, weather=0.5, open_=0.3, stones=170, fallen=3, batter=80)


def cliff_c():
    """Thin beds, much broken, with a niche where blocks have come down."""
    beds = [(0.34, "hard"), (0.06, "soft"), (0.26, "hard"), (0.48, "hard"), (0.13, "soft"), (0.20, "hard"), (0.72, "hard"), (0.07, "soft"), (0.38, "hard"), (0.18, "soft")]
    niche = lambda x, z: 0.75 * np.exp(-((x - 0.7) / 1.25) ** 2 - ((z - 1.5) / 1.35) ** 2)
    return make_cliff(37, beds, joint=2.0, turn=20, master=((-2.2, 0.04), (2.3, 0.05)), shear=((-0.4, 27, 0.05),), shape=niche, relief=0.36, panel=0.30, hard=1.1, crush=0.26, socket=0.12,
                      spall=0.2, rough=0.4, debris=70, fallen=7, stones=420, top=4.75, depth=0.75, batter=74)


def cliff_d():
    """Fins and columns between open vertical joints."""
    beds = [(1.50, "hard"), (0.09, "soft"), (1.10, "hard"), (1.75, "hard"), (0.16, "soft"), (0.70, "hard")]
    return make_cliff(52, beds, joint=0.95, turn=27, master=((-2.9, 0.06), (-1.35, 0.09), (0.35, 0.05), (2.0, 0.085)), shear=((-0.3, -16, 0.04), (3.0, 20, 0.03)), relief=0.35, panel=0.62, hard=0.9,
                      crush=0.12, socket=0.07, spall=0.6, rough=0.45, top=4.9, columns=0.55, depth=0.60, batter=81, open_=0.35, stones=200)


def inset(F, amount, keep=("bed",), ex=None):
    """Moves the side faces of a block inwards (ex: only the exposed ones)."""
    for i, f in enumerate(list(F)):
        if f[2] not in keep and (ex is None or ex[i] > 0.4) and F is not None:
            F = clip(F, f[0], f[1] - amount, f[2])
    return F


def make_outcrop(seed, beds, tilt, turn, envelope, joint=1.7, joint2=1.4, weather=0.4, hard=1.0, gapes=0.45, gap=(0.010, 0.035), fallen=5, stones=70, reach=(2.6, 1.9), hackle=0.013, pit=0.0,
                 coarse=0.05, ledge=0.018, spall=0.3, debris=16, swing=0.014, drop=0.10, top=3.4, warp=0.06, master=()):
    """Bedrock that stands out of a hillside: beds and joints like the cuts, envelope(x, y) gives the height of what is left."""
    a, b = math.radians(tilt[0]), math.radians(tilt[1]); B = unit((math.sin(a), math.sin(b), math.cos(a) * math.cos(b)))
    M = Mass(seed, B, warp=(warp, 1.7, 0.010, 0.40)); rng = M.rng; x = unit(np.array([1.0, 0, 0]) - B[0] * B); x = rot_axis(B, math.radians(turn)) @ x; y = np.cross(B, x); axes = [x, y, B]
    through = [(unit((x, y)[q] + rng.normal(0, 0.05, 3)), d) for q, d in master]                      # joints that run through all beds
    rest = box_poly((-reach[0], -reach[1], -0.62), (reach[0], reach[1], top)); w0, w1 = extent(rest, B); w = w0 - rng.uniform(0, beds[0][0]); k = 0; blocks = []; info = []
    while rest is not None and w < w1:
        t, kind = beds[k % len(beds)]; t *= rng.uniform(0.86, 1.16); w += t; n = unit(B + rng.normal(0, 0.014, 3)); A, rest = split(rest, n, w * (n @ B), "bed")
        if A is not None:
            q = max(t, 0.3); cols = [A]
            for m, d in through:
                cols = [v for C in cols for v in split(C, m, d + rng.normal(0, 0.012), "J1") if v is not None and np.ptp(pts_of(v), 0).min() > 0.12]
            for F in (F for C in cols for F in shatter(C, [unit(x + rng.normal(0, 0.05, 3)), unit(y + rng.normal(0, 0.05, 3))], (joint * q, joint2 * q), rng, 0.07, ("J1", "J2"), 0.55)):
                blocks.append(F); info.append((kind, k, t))
        k += 1
    keep = []
    for F, q in zip(blocks, info):
        c = centre(F); e = extent(F, (0, 0, 1)); h = envelope(c[0], c[1]) + 0.10 * rng.normal() * (e[1] - e[0])
        if c[2] < h - (0.05 if q[0] == "soft" else 0) and not (c[2] > 0.35 and rng.random() < drop and h - c[2] < 0.7):
            keep.append((F, q))
    for _ in range(8):                                                                              # nothing hangs in the air
        ex = exposure([F for F, _ in keep]); held = [centre(F)[2] < 0.35 or any(f[0][2] < -0.6 and v < 0.5 for f, v in zip(F, e)) for (F, _), e in zip(keep, ex)]
        if all(held):
            break
        keep = [q for q, h in zip(keep, held) if h]
    else:
        ex = exposure([F for F, _ in keep])
    out = []
    for (F, q), e in zip(keep, ex):                                                                 # soft partings sit back
        F = inset(F, rng.uniform(0.07, 0.17), ex=e) if q[0] == "soft" else F
        if F is not None:
            out.append((F, q))
    ex = exposure([F for F, _ in out])
    for (F, (kind, k, t)), e in zip(out, ex):
        c = centre(F)
        if max(e) < 0.3:
            M.add(F, gap={"*": -0.006}, bed=k, r=0.01, k1=0, k2=0); continue
        if kind == "soft":
            M.add(F, gap={"*": -0.004}, bed=k, typ=1, soft=1.0, r=0.014, k1=0.0, k2=0.0, hack=0.045, grain=0.0024); continue
        size = float(np.cbrt(np.prod([extent(F, q)[1] - extent(F, q)[0] for q in axes]))); wea = weather * rng.uniform(0.5, 1.3) * (0.6 + 0.4 * float(smooth01(c[2], 0, 1.4)))
        gape = {t_: (rng.uniform(*gap) if rng.random() < gapes else -0.0015) for t_ in ("J1", "J2", "bed")}; gape["S"] = -0.0012 if rng.random() < 0.6 else 0.008; gape["*"] = -0.0015
        R = rot_axis(rng.normal(size=3), rng.normal(0, swing)); tr = np.array([rng.normal(0, 0.014), rng.normal(0, 0.014), 0])
        for P, _ in break_block(F, e, axes, rng, hard, under=False):
            parts = [P]
            if size > 0.45 and rng.random() < 0.3:
                n = unit(axes[int(rng.choice([0, 0, 1, 2]))] + rng.normal(0, 0.3, 3)); q = extent(P, n); parts = [v for v in split(P, n, q[0] + rng.uniform(0.25, 0.75) * (q[1] - q[0]), "S") if v is not None]
            for P in parts:
                v = pts_of(P); sz = float(np.cbrt(max((v.max(0) - v.min(0)).prod(), 1e-6))); sm = float(np.clip(sz / 0.5, 0.3, 1.25))
                if sz < 0.07:
                    continue
                fresh = float(rng.random() < 0.15 * (1 - weather)); thin = min(extent(P, q)[1] - extent(P, q)[0] for q in axes)
                i = M.add(P, gap=gape, move=(R, tr), bed=k, typ=0, fresh=fresh, r=min((0.008 + 0.16 * wea * wea + 0.03 * wea) * sm, 0.20 * thin), R1=(0.07 + 0.09 * wea) * sm, k1=0.42 - 0.2 * weather, c1=0.27 * sm, R2=0.026 * sm ** 0.5, k2=0.55, c2=0.085,
                          coarse=coarse * rng.uniform(0.3, 1.2) * sm, hack=hackle * rng.uniform(0.6, 1.2) * sm, plate=0.014 * rng.uniform(0.2, 1.2) * sm, lam=rng.uniform(0.001, 0.0045), ledge=ledge * rng.uniform(0.3, 1.4) * sm,
                          grain=rng.uniform(0.0015, 0.0026), crack=0.026 if rng.random() < 0.5 and sz > 0.45 else 0.0, pit=pit * float(rng.random() < 0.7))
                if sz > 0.4 and rng.random() < spall:
                    fr = P[int(rng.integers(len(P)))]; q = np.asarray(fr[3]); e0 = q[rng.integers(len(q))]; s_ = e0 + (q.mean(0) - e0) * rng.uniform(-0.05, 0.4); rad = rng.uniform(0.5, 1.4); dep = rng.uniform(0.015, 0.045)
                    M.scoop(s_ + np.asarray(fr[0]) * (rad - dep), rad, 0.07, block=i)

    def spot(r0, r1):
        """A place on the ground just outside the mass."""
        for _ in range(60):
            q = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(q) * reach[0], math.sin(q) * reach[1]]); f = 1.0
            while f > 0.1 and envelope(*(d * f)) < 0.05:
                f -= 0.03
            at = d * f * (1 + rng.uniform(r0, r1))
            if (np.abs(at) < np.array(reach) * 1.0).all():
                return at
        return d * 0.8

    for _ in range(fallen):
        s_ = rng.uniform(0.35, 0.8); at = spot(0.02, 0.22)
        boulder(M, (s_, s_ * rng.uniform(0.6, 0.9), s_ * rng.uniform(0.45, 0.75)), (*at, s_ * 0.06), rng, wea=weather * 0.8, bed=int(rng.integers(0, 9)))
    for _ in range(debris):
        s_ = float(np.clip(rng.lognormal(math.log(0.13), 0.5), 0.06, 0.32)); at = spot(0.0, 0.30)
        M.add(replane(chunk((s_, s_ * rng.uniform(0.6, 0.9), s_ * rng.uniform(0.45, 0.7)), rng, 8, at=(*at, s_ * 0.10 - 0.02))), bed=int(rng.integers(0, 9)), typ=2, r=0.006 + 0.03 * weather * s_, R1=0.05 * s_ / 0.3, c1=0.2, k1=0.5,
              hack=0.006, plate=0.004, grain=0.0018, fresh=0.3)
    ledge_stones(M, ((-reach[0], -reach[1], -0.6), (reach[0], reach[1], top)), stones, rng, med=0.05, smax=0.16); say(f"outcrop: {len(M.F)} pieces")
    return M, axes, None


def hump(x, y, *p):
    """Sum of soft bumps (x, y, rx, ry, height, sharpness)."""
    return max(h * max(0.0, 1.15 - (((x - a) / rx) ** 2 + ((y - b) / ry) ** 2) ** (q * 0.5) * 1.15) for a, b, rx, ry, h, q in p)


def outcrop_a():
    """Tilted beds: the scarp shows their broken ends, the long side is a dip slope."""
    beds = [(0.74, "hard"), (0.10, "soft"), (0.42, "hard"), (0.98, "hard"), (0.13, "soft"), (0.36, "hard"), (0.60, "hard")]
    env = lambda x, y: 2.42 - 0.42 * (x + 1.45) + 0.30 * pn1(71, x / 0.9, y / 0.6) - 3.0 * max(0.0, abs(y - 0.12 * x) - 0.78 - 0.18 * pn1(72, x / 0.7)) ** 1.5 - 9.0 * max(0.0, -x - 1.62) ** 1.4 - 3.5 * max(0.0, x - 1.55) ** 1.5
    return make_outcrop(71, beds, (22, 6), 13, env, joint=3.1, joint2=2.3, weather=0.42, gapes=0.18, gap=(0.006, 0.018), swing=0.005, drop=0.05, hard=1.1, fallen=5, spall=0.5, coarse=0.06, stones=90)


def outcrop_b():
    """A tor: a few big blocks rounded by weather; the joints between them run from bed to bed."""
    beds = [(1.02, "hard"), (0.62, "hard"), (1.16, "hard"), (0.80, "hard")]
    env = lambda x, y: hump(x, y, (-0.50, 0.0, 1.75, 1.45, 2.75, 5.0), (1.30, 0.10, 1.05, 1.15, 1.55, 4.5), (-1.85, -0.1, 0.75, 0.95, 0.95, 4.0)) + 0.10 * pn1(92, x / 0.8, y / 0.8) - 0.05
    return make_outcrop(103, beds, (7, -4), -24, env, joint=3.4, joint2=3.0, weather=1.0, hard=0.30, gapes=0.80, gap=(0.010, 0.030), pit=0.055, coarse=0.030, ledge=0.026, spall=0.12, swing=0.012, drop=0.0, fallen=4, hackle=0.009, warp=0.11,
                        master=((0, -1.30), (0, 0.22), (0, 1.38), (1, -0.42), (1, 0.85)))


def free_rock(seed, size, cuts, wea, breaks=1.4, turn=None, sink=0.10, bed_tilt=(8, 5), layers=None, warp=0.035, reach=(0.60, 0.88), pit_cell=0.14, **par):
    """One boulder about a metre across.  layers: list of (thickness, inset) of beds that weather differently."""
    a, b = math.radians(bed_tilt[0]), math.radians(bed_tilt[1]); B = unit((math.sin(a), math.sin(b), math.cos(a) * math.cos(b))); M = Mass(seed, B, warp=(warp, 0.8, 0.007, 0.25), bin_size=0.12, pit_cell=pit_cell); rng = M.rng
    s = np.asarray(size, float); h = s * 0.5; F = box_poly(-h, h)
    for _ in range(cuts):                                                                            # corners go first, faces keep their joint planes
        d = unit(rng.normal(size=3) * (1, 1, 0.8)); r = np.abs(d * h).sum(); F = clip(F, d, r * rng.uniform(*reach), "chip") or F
    R = rot_axis((0, 0, 1), rng.uniform(0, 6.28) if turn is None else math.radians(turn)); T = rot_axis(np.cross((0, 0, 1), B) + 1e-9, math.acos(min(1.0, B[2]))) @ R; axes = [T[:, 0], T[:, 1], T[:, 2]]
    F = replane([(f[0], f[1], f[2], [tuple(T @ np.asarray(p)) for p in f[3]]) for f in F]); v = pts_of(F); up = np.array([0, 0, -v[:, 2].min() - sink * np.ptp(v[:, 2])])
    F = [(n, d + float(np.dot(n, up)), t, [tuple(np.asarray(p) + up) for p in q]) for n, d, t, q in F]; m = float(np.cbrt(s.prod())); sm = m / 0.75
    for P, _ in break_block(F, [1.0] * len(F), axes, rng, breaks):
        mv = (rot_axis(rng.normal(size=3), rng.normal(0, 0.006)), rng.normal(0, 0.004, 3)); slabs = [(P, 0.0, 0)]
        if layers:
            slabs = []; e = extent(F, B); w = e[0]; rest = P; k = 0; r2 = np.random.default_rng(seed + 1)
            while rest is not None and w < e[1] + 0.3:
                t, ins = layers[k % len(layers)]; w += t * r2.uniform(0.85, 1.15); n = unit(B + r2.normal(0, 0.012, 3)); A, rest = split(rest, n, n @ (B * w), "bed")
                A = inset(A, ins * rng.uniform(0.7, 1.2)) if A is not None and ins > 0 else A
                if A is not None:
                    slabs.append((A, ins, k))
                k += 1
        thin = min(extent(P, q)[1] - extent(P, q)[0] for q in axes)
        for A, ins, k in slabs:
            q = dict(typ=0, bed=k, r=min((0.006 + 0.03 * wea + 0.26 * wea * wea) * sm, 0.24 * thin), R1=(0.07 + 0.10 * wea) * sm, c1=0.26 * sm, k1=0.45, R2=0.024, c2=0.075, k2=0.6, hack=0.012, coarse=0.045 * (1 - 0.6 * wea), plate=0.012, ledge=0.014,
                     lam=0.0035, grain=0.0019, crack=0.012, fresh=0.0)
            if ins > 0.012:
                q.update(ledge=0.016, lam=0.006, crack=0.0, r=0.006)
            q.update(par); M.add(A, gap={"bed": -0.0015, "brk": -0.001}, move=mv, **q)
    return M, axes, None


def rock_a():
    """Slab: bedding plane on top, broken ends."""
    return free_rock(301, (1.35, 0.95, 0.46), 5, 0.12, breaks=2.2, bed_tilt=(8, -5), layers=[(0.17, 0.0), (0.035, 0.022), (0.30, 0.0)], sink=0.22, plate=0.016, ledge=0.012, crack=0.012)


def rock_b():
    """Angular block straight from a rock fall."""
    return free_rock(312, (1.08, 0.92, 0.98), 6, 0.06, breaks=2.6, bed_tilt=(21, 10), sink=0.32, fresh=0.6, coarse=0.06, hack=0.015, crack=0.012)


def rock_c():
    """Wedge, split by a joint; one half has slipped."""
    a = dict(bed_tilt=(28, -12), sink=0.34); M, ax, _ = free_rock(329, (1.22, 0.88, 1.05), 4, 0.10, breaks=0.0, **a); rng = M.rng; pl, lo, hi = M.F[0]; M.F, M.P = [], []; F = box_poly(lo - 0.05, hi + 0.05)
    for q in pl:
        F = clip(F, unit(q[:3]), float(q[3]), "face") or F
    c = centre(F); n = unit(ax[0] + 0.25 * ax[2] + rng.normal(0, 0.05, 3)); A, C = split(F, n, n @ c + 0.12, "S"); top_ = unit((-0.55, -0.20, 1.0)); A = clip(A, top_, top_ @ c + 0.20, "brk") or A
    for P, dz in ((A, np.zeros(3)), (C, np.array([0.030, -0.045, -0.075]))):
        for Q, _ in break_block(P, [float(f[2] != "S") for f in P], ax, rng, 0.9):
            M.add(Q, gap={"S": 0.006, "brk": -0.001}, move=(rot_axis((0.2, 1, 0.1), 0.045 if dz.any() else 0.0), dz), bed=int(dz.any()), r=0.010, R1=0.075, c1=0.25, k1=0.5, R2=0.024, c2=0.075, k2=0.6, hack=0.014, coarse=0.05, plate=0.014,
                  ledge=0.014, lam=0.003, grain=0.0019, crack=0.010, fresh=0.4 if dz.any() else 0.0)
    return M, ax, None


def rock_d():
    """Layered: slabs that weather back by different amounts, each resting on the one below."""
    M, ax, _ = free_rock(361, (1.18, 1.00, 0.98), 8, 0.2, breaks=0.0, bed_tilt=(14, 8), sink=0.24); rng = M.rng; pl, lo, hi = M.F[0]; M.F, M.P = [], []; F = box_poly(lo - 0.05, hi + 0.05); B = M.B
    for q in pl:
        F = clip(F, unit(q[:3]), float(q[3]), "face") or F
    e = extent(F, B); w = e[0]; rest = F
    for k, (t, ins) in enumerate(((0.30, 0.0), (0.10, 0.040), (0.22, 0.006), (0.15, 0.030), (0.24, 0.0), (0.09, 0.034), (0.60, 0.012))):
        w += t; n = unit(B + rng.normal(0, 0.014, 3)); A, rest = split(rest, n, n @ (B * w), "bed") if rest is not None else (None, None)
        A = inset(A, ins) if A is not None and ins > 0 else A
        if A is None:
            continue
        mv = (rot_axis(B, rng.normal(0, 0.02)), (ax[0] * rng.normal(0, 0.008) + ax[1] * rng.normal(0, 0.008)))
        for P, _ in break_block(A, [float(f[2] != "bed") for f in A], ax, rng, 0.8 if ins < 0.02 else 0.0, under=False):
            thin = min(extent(P, q)[1] - extent(P, q)[0] for q in ax)
            M.add(P, gap={"bed": 0.0012, "brk": -0.001}, move=mv, bed=k, r=min(0.022 if ins > 0.02 else 0.012, 0.2 * thin), R1=0.07, c1=0.22, k1=0.45, R2=0.022, c2=0.07, k2=0.6, hack=0.011, coarse=0.030 if ins < 0.02 else 0.012, plate=0.010, ledge=0.020,
                  lam=0.005, grain=0.0019, crack=0.012 if ins < 0.02 else 0.0)
    return M, ax, None


def rock_e():
    """Half rounded, honeycombed on its weather side."""
    M, axes, _ = free_rock(371, (1.12, 1.02, 0.96), 8, 0.50, breaks=0.6, bed_tilt=(12, -10), sink=0.24, reach=(0.70, 0.92), pit_cell=0.17, pit=0.065, coarse=0.032, hack=0.010, crack=0.010); rng = M.rng
    for ax, ay, az in ((-0.42, -0.30, 0.34), (0.30, -0.42, 0.22)):                                   # two hollows, each a cluster of overlapping scoops
        for _ in range(5):
            r = rng.uniform(0.06, 0.12); M.scoop((ax + rng.normal(0, 0.075), ay + rng.normal(0, 0.075), az + rng.normal(0, 0.045)), r, 0.12, squash=(rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2), rng.uniform(1.2, 1.8)))
    return M, axes, None


def rock_f():
    """Weathered round; thin shells have come away."""
    M, axes, _ = free_rock(389, (1.10, 1.02, 0.98), 15, 0.86, breaks=0.0, bed_tilt=(10, 8), sink=0.25, reach=(0.64, 0.86), coarse=0.026, hack=0.009, plate=0.008, ledge=0.012, crack=0.014, k1=0.3); pl, lo, hi = M.F[0]; c = 0.5 * (lo + hi)
    for d, dep, r, o in (((-0.7, -0.6, 0.50), 0.034, 0.62, 0.78), ((0.6, 0.35, 0.75), 0.028, 0.66, 0.84), ((0.75, -0.55, 0.0), 0.022, 0.50, 0.76)):
        M.scoop(c + unit(d) * o, r, dep, squash=(1.0, 1.15, 0.9))
    return M, axes, None


def pebbles_a():
    """Twenty-six loose stones, from slivers to fist size."""
    M = Mass(411, (0.05, 0.03, 1), warp=(0.0, 1.0, 0.0, 0.3), unit_scale=0.16, bin_size=0.03, far=0.04); rng = M.rng; at = []; sizes = np.sort(np.clip(rng.lognormal(math.log(0.062), 0.42, 26), 0.03, 0.12))[::-1]
    for s in sizes:
        for _ in range(400):
            q = rng.normal(0, 0.27, 2); q *= min(1.0, (0.60 - s * 0.6) / max(np.linalg.norm(q), 1e-6))
            if all(np.linalg.norm(q - p) > 0.52 * (s + r) for p, r in at):
                break
        at.append((q, s)); round_ = float(np.clip(rng.beta(1.6, 1.8), 0.05, 0.95)); F = replane(chunk((s, s * rng.uniform(0.62, 0.92), s * rng.uniform(0.38, 0.70)), rng, 9 + int(6 * round_))); T = rot_axis((rng.normal(), rng.normal(), 0.01), rng.uniform(0, 0.35))
        F = replane([(f[0], f[1], f[2], [tuple(T @ np.asarray(p)) for p in f[3]]) for f in F]); v = pts_of(F); up = np.array([q[0], q[1], -v[:, 2].min() - rng.uniform(0.08, 0.26) * np.ptp(v[:, 2])])
        F = [(n, d + float(np.dot(n, up)), t, [tuple(np.asarray(p) + up) for p in w]) for n, d, t, w in F]
        M.add(F, bed=int(rng.integers(0, 40)), typ=2, r=s * (0.025 + 0.24 * round_), R1=s * 0.10, c1=s * 0.40, k1=0.45, R2=s * 0.04, c2=s * 0.15, k2=0.4, hack=0.030 * s / 0.08 * (1 - 0.6 * round_), coarse=0.0, plate=0.02 * s / 0.08, ledge=0.03 * s / 0.08 * float(rng.random() < 0.4),
              lam=0.004, grain=0.006, fresh=float(rng.random() < 0.3))
    return M, [np.eye(3)[0], np.eye(3)[1], M.B], None


CLIFF = dict(box=((-4.9, -2.45, -0.60), (4.9, 1.5, 6.2)), voxel=0.018, sculpt=((0.030, 0.022), (0.042, 0.05), (0.075, 0.15)), lods=(9000, 2250, 540), back=1.45, ground=0.0, reach=0.16)
OUTCROP = dict(box=((-2.75, -2.05, -0.55), (2.75, 2.05, 3.35)), voxel=0.013, sculpt=((0.019, 0.014), (0.030, 0.04), (0.055, 0.12)), lods=(4000, 1000, 240), back=1e9, ground=0.0, reach=0.13, part=(0.06, 0.14, 0.35),
               charts=(190, 60, 20), foot_h=0.35, lichen=1.25)
BOULDER = dict(box=((-0.95, -0.95, -0.22), (0.95, 0.95, 1.15)), voxel=0.0065, sculpt=((0.0085, 0.006), (0.015, 0.02), (0.030, 0.06)), lods=(4000, 1000, 240), back=1e9, ground=0.0, reach=0.06, part=(0.02, 0.06, 0.12),
               charts=(100, 40, 16), foot_h=0.16, lichen=1.25)
ASSETS = {
    "cliff_a": dict(CLIFF, make=cliff_a), "cliff_b": dict(CLIFF, make=cliff_b), "cliff_c": dict(CLIFF, make=cliff_c), "cliff_d": dict(CLIFF, make=cliff_d),
    "outcrop_a": dict(OUTCROP, make=outcrop_a), "outcrop_b": dict(OUTCROP, make=outcrop_b),
    **{f"rock_{q}": dict(BOULDER, make=globals()[f"rock_{q}"]) for q in "abcdef"},
    "pebbles_a": dict(box=((-0.72, -0.72, -0.03), (0.72, 0.72, 0.13)), voxel=0.0030, sculpt=((0.0030, 0.0018), (0.0045, 0.004), (0.008, 0.008)), lods=(4000, 1000, 240), back=1e9, ground=0.0, reach=0.008, part=(0.0, 0.0, 0.03), min_part=60,
                      charts=(110, 60, 30), foot_h=0.012, lichen=0.35, make=pebbles_a),
}
ATLASES = {
    "cliffs_ab": dict(size=2048, items=["cliff_a", "cliff_b", "outcrop_a"], density={"outcrop_a": 0.80}),
    "cliffs_cd": dict(size=2048, items=["cliff_c", "cliff_d", "outcrop_b"], density={"outcrop_b": 0.80}),
    "boulders": dict(size=1024, items=["rock_a", "rock_b", "rock_c", "rock_d", "rock_e", "rock_f", "pebbles_a"], density={"pebbles_a": 3.2}),
}
LOD_SCALE = (1.0, 0.36, 0.17)          # texel density of the lower LODs in the shared atlas


# camera position, target, lens, sun azimuth (0 = straight at the face, + from the right)
CLOSE = [((-0.9, -4.2, 1.3), (0.2, -0.7, 1.35), 21, 50), ((-3.6, -3.9, 1.3), (-0.6, -0.7, 1.5), 24, -62)]
ROAD = [((-6.2, -4.6, 1.3), (0.6, -0.6, 1.9), 26, 62), ((5.6, -4.8, 1.3), (-0.8, -0.6, 1.9), 26, 62), ((0.3, -7.5, 1.5), (0, 0, 2.3), 26, -48), ((-1.6, -4.3, 1.4), (0.4, -0.8, 1.6), 30, 40)]


# ====================================================================== visibility, occlusion
@njit(cache=True, fastmath=True, inline="always")
def tri3(D, x, y, z):
    """Trilinear sample in grid units; the caller keeps the point inside."""
    i = int(x); j = int(y); k = int(z); u = x - i; v = y - j; w = z - k
    a = D[i, j, k] * (1 - u) + D[i + 1, j, k] * u; b = D[i, j + 1, k] * (1 - u) + D[i + 1, j + 1, k] * u
    c = D[i, j, k + 1] * (1 - u) + D[i + 1, j, k + 1] * u; d = D[i, j + 1, k + 1] * (1 - u) + D[i + 1, j + 1, k + 1] * u
    return (a * (1 - v) + b * v) * (1 - w) + (c * (1 - v) + d * v) * w


@njit(cache=True, fastmath=True)
def cast(D, org, h, x, y, z, dx, dy, dz, far, ground, back):
    """Distance a ray travels before it meets rock, soil or the hill behind (back); `far` if it escapes."""
    nx, ny, nz = D.shape; t = 0.0
    for _ in range(96):
        px = x + dx * t; py = y + dy * t; pz = z + dz * t
        if pz < ground or py > back:
            return t
        gx = (px - org[0]) / h; gy = (py - org[1]) / h; gz = (pz - org[2]) / h
        if gx < 0 or gy < 0 or gz < 0 or gx >= nx - 1.001 or gy >= ny - 1.001 or gz >= nz - 1.001:
            # outside the grid: still count the soil plane
            if dz < 0 and ground > -1e8:
                q = (ground - z) / dz
                return q if q < far else far
            return far
        d = tri3(D, gx, gy, gz)
        if d < 0.10 * h:
            return t
        t += max(d * 0.9, 0.35 * h)
        if t > far:
            return far
    return t


@njit(cache=True, parallel=True, fastmath=True)
def openness(P, N, D, org, h, rays, far, ground, back, lift, falloff):
    """Cosine-weighted share of open sky around each point; falloff > 0 counts far hits as partly open."""
    out = np.empty(len(P), np.float32); ga = math.pi * (3 - math.sqrt(5.0))
    for q in prange(len(P)):
        nx, ny, nz = N[q, 0], N[q, 1], N[q, 2]
        if nx * nx + ny * ny + nz * nz < 0.5:                     # degenerate face
            nx, ny, nz = 0.0, 0.0, 1.0
        if abs(nz) < 0.9:
            l = math.sqrt(nx * nx + ny * ny); tx, ty, tz = -ny / l, nx / l, 0.0
        else:
            l = math.sqrt(ny * ny + nz * nz); tx, ty, tz = 0.0, -nz / l, ny / l
        bx = ny * tz - nz * ty; by = nz * tx - nx * tz; bz = nx * ty - ny * tx
        x = P[q, 0] + nx * lift; y = P[q, 1] + ny * lift; z = P[q, 2] + nz * lift
        ph = (h3(q, 7, 3, 1) & 1023) / 1023.0 * 6.2832; s = 0.0
        for r in range(rays):
            u = (r + 0.5) / rays; rad = math.sqrt(u); w = math.sqrt(1 - u); a = ph + ga * r
            c = rad * math.cos(a); e = rad * math.sin(a)
            t = cast(D, org, h, x, y, z, tx * c + bx * e + nx * w, ty * c + by * e + ny * w, tz * c + bz * e + nz * w, far, ground, back)
            s += 1.0 if t >= far else (0.0 if falloff <= 0 else (t / far) ** falloff)
        out[q] = s / rays
    return out


# ====================================================================== simplifier (quadric edge collapse with weights)
@njit(cache=True, fastmath=True)
def _solve(q, ax, ay, az, bx, by, bz):
    """Best point for the quadric, kept near the edge a-b."""
    a00, a01, a02, a03, a11, a12, a13, a22, a23, a33 = q
    mx = (ax + bx) * 0.5; my = (ay + by) * 0.5; mz = (az + bz) * 0.5
    tr = a00 + a11 + a22 + 1e-18; e = tr * 1e-4                                   # pull towards the middle where the surface is flat
    m00 = a00 + e; m11 = a11 + e; m22 = a22 + e; r0 = -a03 + e * mx; r1 = -a13 + e * my; r2 = -a23 + e * mz
    det = m00 * (m11 * m22 - a12 * a12) - a01 * (a01 * m22 - a12 * a02) + a02 * (a01 * a12 - m11 * a02)
    x, y, z = mx, my, mz
    if abs(det) > 1e-14 * tr * tr * tr:
        x = (r0 * (m11 * m22 - a12 * a12) - a01 * (r1 * m22 - a12 * r2) + a02 * (r1 * a12 - m11 * r2)) / det
        y = (m00 * (r1 * m22 - a12 * r2) - r0 * (a01 * m22 - a12 * a02) + a02 * (a01 * r2 - r1 * a02)) / det
        z = (m00 * (m11 * r2 - r1 * a12) - a01 * (a01 * r2 - r1 * a02) + r0 * (a01 * a12 - m11 * a02)) / det
        L = (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
        if (x - mx) ** 2 + (y - my) ** 2 + (z - mz) ** 2 > 1.5 * L:
            x, y, z = mx, my, mz
    err = (a00 * x * x + 2 * a01 * x * y + 2 * a02 * x * z + 2 * a03 * x + a11 * y * y + 2 * a12 * y * z + 2 * a13 * y + a22 * z * z + 2 * a23 * z + a33)
    return x, y, z, max(err, 0.0)


@njit(cache=True, fastmath=True)
def _simplify(V, F, W, target, reg, flip, needle):
    n = len(V); m = len(F)
    Q = np.zeros((n, 10)); nxt = np.full(3 * m, -1, np.int64); head = np.full(n, -1, np.int64)
    ver = np.zeros(n, np.int64); dead = np.zeros(n, np.bool_); live = np.ones(m, np.bool_); mark = np.zeros(n, np.int64); mark2 = np.zeros(n, np.int64)
    for f in range(m):
        a, b, c = F[f, 0], F[f, 1], F[f, 2]
        e1 = V[b] - V[a]; e2 = V[c] - V[a]
        nx = e1[1] * e2[2] - e1[2] * e2[1]; ny = e1[2] * e2[0] - e1[0] * e2[2]; nz = e1[0] * e2[1] - e1[1] * e2[0]
        l = math.sqrt(nx * nx + ny * ny + nz * nz)
        for k in range(3):
            nxt[3 * f + k] = head[F[f, k]]; head[F[f, k]] = 3 * f + k
        if l < 1e-14:
            continue
        nx /= l; ny /= l; nz /= l; d = -(nx * V[a, 0] + ny * V[a, 1] + nz * V[a, 2]); w = 0.5 * l * W[f]
        K = (nx * nx * w, nx * ny * w, nx * nz * w, nx * d * w, ny * ny * w, ny * nz * w, ny * d * w, nz * nz * w, nz * d * w, d * d * w)
        for k in range(3):
            for t in range(10):
                Q[F[f, k], t] += K[t]
    tick = 0
    # open borders keep their outline
    for f in range(m):
        for k in range(3):
            a = F[f, k]; b = F[f, (k + 1) % 3]; cnt = 0; c = head[a]
            while c >= 0:
                g = c // 3
                if F[g, 0] == b or F[g, 1] == b or F[g, 2] == b:
                    cnt += 1
                c = nxt[c]
            if cnt == 1:
                o = F[f, (k + 2) % 3]
                e = V[b] - V[a]; L2 = e[0] ** 2 + e[1] ** 2 + e[2] ** 2 + 1e-18; p = V[o] - V[a]; t = (e[0] * p[0] + e[1] * p[1] + e[2] * p[2]) / L2
                q0 = p[0] - t * e[0]; q1 = p[1] - t * e[1]; q2 = p[2] - t * e[2]; l = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2) + 1e-18
                nx = q0 / l; ny = q1 / l; nz = q2 / l; d = -(nx * V[a, 0] + ny * V[a, 1] + nz * V[a, 2]); w = L2 * W[f] * 0.6
                K = (nx * nx * w, nx * ny * w, nx * nz * w, nx * d * w, ny * ny * w, ny * nz * w, ny * d * w, nz * nz * w, nz * d * w, d * d * w)
                for t in range(10):
                    Q[a, t] += K[t]; Q[b, t] += K[t]
    WV = np.zeros(n)
    for f in range(m):
        for k in range(3):
            WV[F[f, k]] = max(WV[F[f, k]], W[f])

    def cost(i, j):
        s = Q[i] + Q[j]
        x, y, z, e = _solve((s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]), V[i, 0], V[i, 1], V[i, 2], V[j, 0], V[j, 1], V[j, 2])
        L2 = (V[i, 0] - V[j, 0]) ** 2 + (V[i, 1] - V[j, 1]) ** 2 + (V[i, 2] - V[j, 2]) ** 2
        return e + reg * L2 * L2 * max(WV[i], WV[j]), x, y, z

    heap = [(0.0, 0, 0, 0, 0)]; heap.pop()
    for f in range(m):
        for k in range(3):
            a = F[f, k]; b = F[f, (k + 1) % 3]
            if a < b:
                heap.append((cost(a, b)[0], a, b, 0, 0))
            else:                                                 # only add the reversed half edge when nobody else does
                c = head[a]; twin = False
                while c >= 0:
                    g = c // 3; q = c % 3
                    if F[g, (q + 1) % 3] == b and g != f:
                        twin = True
                    c = nxt[c]
                c = head[b]
                while c >= 0:
                    g = c // 3; q = c % 3
                    if F[g, (q + 1) % 3] == a:
                        twin = True
                    c = nxt[c]
                if not twin:
                    heap.append((cost(b, a)[0], b, a, 0, 0))
    heapq.heapify(heap)
    nf = m
    while nf > target and len(heap) > 0:
        c0, i, j, vi, vj = heapq.heappop(heap)
        if dead[i] or dead[j] or ver[i] != vi or ver[j] != vj:
            continue
        cc, x, y, z = cost(i, j)
        # link condition
        tick += 1; shared = 0; common = 0
        c = head[i]
        while c >= 0:
            f = c // 3
            if live[f]:
                for k in range(3):
                    mark[F[f, k]] = tick
                if F[f, 0] == j or F[f, 1] == j or F[f, 2] == j:
                    shared += 1
            c = nxt[c]
        c = head[j]
        while c >= 0:
            f = c // 3
            if live[f]:
                for k in range(3):
                    v = F[f, k]
                    if v != i and v != j and mark[v] == tick and mark2[v] != tick:
                        mark2[v] = tick; common += 1
            c = nxt[c]
        if shared == 0 or common != shared:
            continue
        ok = True
        for s in range(2):                                        # no flipped or needle triangles
            v0 = i if s == 0 else j; o = j if s == 0 else i; c = head[v0]
            while c >= 0 and ok:
                f = c // 3; k = c % 3
                if live[f] and F[f, 0] != o and F[f, 1] != o and F[f, 2] != o:
                    p = V[F[f, (k + 1) % 3]]; q = V[F[f, (k + 2) % 3]]; r = V[v0]
                    a0 = p[0] - r[0]; a1 = p[1] - r[1]; a2 = p[2] - r[2]; b0 = q[0] - r[0]; b1 = q[1] - r[1]; b2 = q[2] - r[2]
                    n0 = a1 * b2 - a2 * b1; n1 = a2 * b0 - a0 * b2; n2 = a0 * b1 - a1 * b0
                    a0 = p[0] - x; a1 = p[1] - y; a2 = p[2] - z; b0 = q[0] - x; b1 = q[1] - y; b2 = q[2] - z
                    m0 = a1 * b2 - a2 * b1; m1 = a2 * b0 - a0 * b2; m2 = a0 * b1 - a1 * b0
                    ln = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-20; lm = math.sqrt(m0 * m0 + m1 * m1 + m2 * m2) + 1e-20
                    if (n0 * m0 + n1 * m1 + n2 * m2) < flip * ln * lm:
                        ok = False
                    e = a0 * a0 + a1 * a1 + a2 * a2 + b0 * b0 + b1 * b1 + b2 * b2 + (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
                    if lm < needle * e:
                        ok = False
                c = nxt[c]
        if not ok:
            continue
        V[i, 0] = x; V[i, 1] = y; V[i, 2] = z; dead[j] = True; WV[i] = max(WV[i], WV[j])
        for t in range(10):
            Q[i, t] += Q[j, t]
        # join the corner lists
        new = -1
        for s in range(2):
            c = head[i] if s == 0 else head[j]
            while c >= 0:
                q = nxt[c]; f = c // 3
                if live[f]:
                    F[f, c % 3] = i
                    if (F[f, 0] == i) + (F[f, 1] == i) + (F[f, 2] == i) > 1:
                        live[f] = False; nf -= 1
                    else:
                        nxt[c] = new; new = c
                c = q
        # a face killed by its second corner may still hang in the list: filtered by `live`
        head[i] = new; ver[i] += 1; tick += 1; mark[i] = tick
        c = head[i]
        while c >= 0:
            f = c // 3
            if live[f]:
                for k in range(3):
                    v = F[f, k]
                    if mark[v] != tick:
                        mark[v] = tick
                        heapq.heappush(heap, (cost(i, v)[0], i, v, ver[i], ver[v]))
            c = nxt[c]
    return F, live


def big_parts(V, F, size):
    """Face mask of the connected parts that measure at least `size`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k, lab = connected_components(coo_matrix((np.ones(2 * len(F), np.int8), (F[:, [0, 1]].T.ravel(), F[:, [1, 2]].T.ravel())), shape=(len(V), len(V))), directed=False)
    lo = np.full((k, 3), 1e9); hi = -lo; np.minimum.at(lo, lab, V); np.maximum.at(hi, lab, V)
    return ((hi - lo).max(1) >= size)[lab[F[:, 0]]]


def simplify(V, F, target, W=None, reg=2e-5, part=0.0):
    V = np.asarray(V, np.float64).copy(); F = np.asarray(F, np.int64).copy()
    W = np.ones(len(F)) if W is None else np.asarray(W, np.float64)
    for flip, needle in ((0.35, 0.035), (0.10, 0.018), (-0.15, 0.006), (-0.5, 0.001)):
        V, F = untangle(V, F); F, live = _simplify(V, F, W, int(target), reg, flip, needle)
        W = W[live]; V, F = compact(V, F[live])
        if part > 0:
            ok = big_parts(V, F, part); W = W[ok]; V, F = compact(V, F[ok])
        if len(F) <= target * 1.01:
            break
    q = np.sort(F, 1); _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)      # no pillows, no slits
    ok = (cnt[inv.ravel()] == 1) & (face_normals(V, F)[1] > 1e-9)
    return compact(V, F[ok])


def untangle(V, F):
    """Gives every fan of faces its own vertex, so that sheets that only touch become separate manifolds."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(F); n = len(V); c0 = np.arange(3 * m); a = F.ravel(); nx = c0 - c0 % 3 + (c0 + 1) % 3; b = a[nx]
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b); fwd = a < b
    o = np.lexsort((~fwd, key)); k = key[o]; st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]); cnt = np.diff(np.r_[st, len(k)])
    P = []; Q = []
    for c in (2, 4, 6):
        s0 = st[cnt == c]; h = c // 2
        for q in range(h):
            i, j = o[s0 + q], o[s0 + h + q]; ok = fwd[i] & ~fwd[j]; P.append(i[ok]); Q.append(j[ok])
    i = np.concatenate(P); j = np.concatenate(Q)                   # half edge i: a->b, half edge j: b->a
    r = np.concatenate([i, nx[i]]); t = np.concatenate([nx[j], j])
    k, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, t)), shape=(3 * m, 3 * m)), directed=False)
    nv = np.zeros((k, 3)); nv[lab] = V[a]
    return nv, lab.reshape(-1, 3).astype(np.int64)


def compact(V, F):
    used = np.zeros(len(V), bool); used[F.ravel()] = True; m = np.cumsum(used) - 1
    return V[used], m[F].astype(np.int32)


def quads_to_tris(V, F):
    """Splits quads along the diagonal that bends less."""
    a, b, c, d = (V[F[:, i]] for i in range(4))
    n = lambda p, q, r: np.cross(q - p, r - p)
    u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-20)
    s1 = (u(n(a, b, c)) * u(n(a, c, d))).sum(1); s2 = (u(n(a, b, d)) * u(n(b, c, d))).sum(1)
    k = s1 >= s2
    return np.concatenate([np.where(k[:, None], F[:, [0, 1, 2]], F[:, [0, 1, 3]]), np.where(k[:, None], F[:, [0, 2, 3]], F[:, [1, 2, 3]])])


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); l = np.linalg.norm(n, axis=1)
    return n / (l[:, None] + 1e-20), 0.5 * l


# ====================================================================== charts
def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def make_charts(V, F, count, cone=76):
    """Merges triangles into `count` or more charts: least growth in normal variance first, borders on sharp edges."""
    N, A = face_normals(V, F); m = len(F); E = {}
    for k in range(3):
        for f, (a, b) in enumerate(zip(F[:, k], F[:, (k + 1) % 3])):
            E.setdefault((min(a, b), max(a, b)), []).append(f)
    nsum = N * A[:, None]; area = A + 1e-12; per = np.zeros(m); nb = [dict() for _ in range(m)]; mem = [[f] for f in range(m)]
    for (a, b), fs in E.items():
        L = float(np.linalg.norm(V[a] - V[b])) + 1e-9
        for f in fs:
            per[f] += L
        if len(fs) == 2 and fs[0] != fs[1]:
            f, g = fs; sharp = 1 - float(N[f] @ N[g])
            for p, q in ((f, g), (g, f)):
                l0, s0 = nb[p].get(q, (0.0, 0.0)); nb[p][q] = (l0 + L, s0 + L * sharp)
    ver = np.zeros(m, int); alive = np.ones(m, bool); unit_a = A.sum() / count

    def cost(i, j):
        ni = nsum[i] / area[i]; nj = nsum[j] / area[j]; d = ni - nj; L, S = nb[i][j]; h = area[i] * area[j] / (area[i] + area[j])
        P = per[i] + per[j] - 2 * L; an = area[i] + area[j]
        return h * (d @ d + 0.5 * S / L) + 0.020 * unit_a * max(0.0, P / math.sqrt(an) / 4 - 1.1) + 0.02 * an

    heap = [(cost(i, j), i, j, 0, 0) for i in range(m) for j in nb[i] if i < j]; heapq.heapify(heap); left = m

    def fits(i, j, c):
        n = nsum[i] + nsum[j]; l = np.linalg.norm(n)
        if l < 1e-12:
            return False
        ids = mem[i] + mem[j]
        return (N[ids] @ (n / l)).min() > c

    def merge(i, j):
        nsum[i] += nsum[j]; area[i] += area[j]; L = nb[i][j][0]; per[i] += per[j] - 2 * L; mem[i] += mem[j]; mem[j] = []; alive[j] = False; ver[i] += 1
        for k, (l, s_) in nb[j].items():
            del nb[k][j]
            if k != i:
                l0, s0 = nb[i].get(k, (0.0, 0.0)); nb[i][k] = nb[k][i] = (l0 + l, s0 + s_)

    lim = math.cos(math.radians(cone))
    while heap and left > count:
        c, i, j, vi, vj = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or ver[i] != vi or ver[j] != vj or not fits(i, j, lim):
            continue
        if len(mem[i]) < len(mem[j]):
            i, j = j, i
        merge(i, j); left -= 1
        for k in nb[i]:
            heapq.heappush(heap, (cost(i, k), i, k, ver[i], ver[k]))
    for c in (math.cos(math.radians(84)), 0.02):                  # swallow crumbs
        for i in np.argsort(area):
            if alive[i] and nb[i] and (area[i] < 0.06 * unit_a or len(mem[i]) < 3):
                for k, _ in sorted(nb[i].items(), key=lambda t: t[1][1] / t[1][0] - t[1][0] / per[i]):
                    if fits(i, k, c):
                        merge(k, i)
                        break
    out = np.zeros(m, np.int32)
    for c, i in enumerate(np.where(alive)[0]):
        out[mem[i]] = c
    return out


def corner_normals(V, F, chart, crease=48):
    """Area-weighted normals, shared inside a chart and across soft chart borders only.  Also the fully smooth ones."""
    N, A = face_normals(V, F); inc = [[] for _ in range(len(V))]
    for f in range(len(F)):
        for k in range(3):
            inc[F[f, k]].append(f)
    W = np.empty((len(F), 3))                                     # corner angle x area
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]; b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        W[:, k] = np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-20), -1, 1))
    S = np.zeros((len(V), 3)); np.add.at(S, F.ravel(), (N[:, None] * (W * A[:, None])[..., None]).reshape(-1, 3))
    S0 = np.zeros((len(V), 3)); np.add.at(S0, F.ravel(), (N[:, None] * W[..., None]).reshape(-1, 3))
    out = np.empty((len(F), 3, 3)); cc = math.cos(math.radians(crease))
    for f in range(len(F)):
        for k in range(3):
            n = np.zeros(3)
            for g in inc[F[f, k]]:
                if chart[g] == chart[f] or N[g] @ N[f] > cc:
                    kk = 0 if F[g, 0] == F[f, k] else (1 if F[g, 1] == F[f, k] else 2)
                    n += N[g] * A[g] * W[g, kk]
            l = np.linalg.norm(n); out[f, k] = n / l if l > 1e-20 else N[f]
    S0 /= np.linalg.norm(S0, axis=1, keepdims=True) + 1e-20
    return out, S0


@njit(cache=True)
def _raster_mask(P, grid, w, h, val):
    """Marks every cell that a triangle touches (P: n,3,2 in cells)."""
    for t in range(len(P)):
        x0, y0, x1, y1, x2, y2 = P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1]
        ax = max(0, int(math.floor(min(x0, x1, x2)))); bx = min(w - 1, int(math.floor(max(x0, x1, x2))))
        ay = max(0, int(math.floor(min(y0, y1, y2)))); by = min(h - 1, int(math.floor(max(y0, y1, y2))))
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if ar < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
        e = ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0))
        for i in range(ay, by + 1):
            for j in range(ax, bx + 1):
                ok = True
                for q in range(3):
                    dx = e[q][2] - e[q][0]; dy = e[q][3] - e[q][1]
                    # support point of the unit cell against this edge
                    cx = j + (0.0 if dy > 0 else 1.0); cy = i + (1.0 if dx > 0 else 0.0)
                    if dx * (cy - e[q][1]) - dy * (cx - e[q][0]) < 0:
                        ok = False
                        break
                if ok:
                    grid[i, j] = val


@njit(cache=True)
def _place(occ, xs, ys, w, h, G):
    """Lowest free position for a list of cells (sorted so that rejects come early)."""
    for y in range(G - h + 1):
        for x in range(G - w + 1):
            ok = True
            for q in range(len(xs)):
                if occ[y + ys[q], x + xs[q]]:
                    ok = False
                    break
            if ok:
                return x, y
    return -1, -1


def pack(charts, size, margin=2, cell=2):
    """charts: list of (n,3,2) triangle uv arrays in metres x weight.  Returns uv arrays in 0..1 and the texels per metre."""
    G = size // cell
    prep = []
    for P in charts:
        q = P.reshape(-1, 2); best = None
        for a in np.linspace(0, math.pi / 2, 31)[:-1]:            # tightest upright box
            c, s = math.cos(a), math.sin(a); r = q @ np.array([[c, -s], [s, c]]); d = np.ptp(r, 0)
            if best is None or d[0] * d[1] < best[0]:
                best = (d[0] * d[1], r)
        r = best[1] - best[1].min(0); prep.append(r.reshape(-1, 3, 2))
    order = np.argsort([-max(np.ptp(p.reshape(-1, 2), 0)) for p in prep])
    area = sum(np.abs(cross2(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])).sum() * 0.5 for p in prep)

    def attempt(sc):                                              # sc: cells per unit
        occ = np.zeros((G, G), np.bool_); res = [None] * len(prep); pad = margin / cell
        for i in order:
            best = None
            for r in range(4):
                p = prep[i] * sc
                for _ in range(r):
                    p = np.stack([-p[..., 1], p[..., 0]], -1)
                p = p - p.reshape(-1, 2).min(0) + pad; d = np.ceil(p.reshape(-1, 2).max(0) + pad).astype(int) + 1
                if d[0] > G or d[1] > G:
                    continue
                g = np.zeros((d[1], d[0]), np.bool_)
                for ox, oy in ((-pad, -pad), (pad, -pad), (-pad, pad), (pad, pad), (0, 0)):
                    _raster_mask(p + (ox, oy), g, d[0], d[1], True)
                ys, xs = np.where(g); per_ = np.random.default_rng(i).permutation(len(xs))
                x, y = _place(occ, xs[per_].astype(np.int64), ys[per_].astype(np.int64), int(d[0]), int(d[1]), G)
                if x >= 0:
                    key = (y + d[1], x)
                    if best is None or key < best[0]:
                        best = (key, p + (x, y), xs + x, ys + y)
            if best is None:
                return None
            occ[best[3], best[2]] = True; res[i] = best[1] / G
        return res

    lo = math.sqrt(0.55 * G * G / area); hi = math.sqrt(0.86 * G * G / area); res = None
    while attempt(lo) is None:
        hi = lo; lo *= 0.88
    for _ in range(5):
        mid = 0.5 * (lo + hi); r = attempt(mid)
        if r is None:
            hi = mid
        else:
            lo, res = mid, r
    res = res or attempt(lo)
    say(f"pack: {len(prep)} charts, fill {area * lo * lo / G / G * 100:.0f}%, {lo * cell:.0f} texels per metre")
    return res, lo * cell


# ====================================================================== baking from the field
@njit(cache=True)
def _raster(UV, W, H, tid, b1, b2, grow):
    """Triangle id and barycentrics per texel (rows run top-down).  Second pass spreads each chart by `grow` texels."""
    for ps in range(2):
        for t in range(len(UV)):
            x0 = UV[t, 0, 0] * W - 0.5; y0 = (1 - UV[t, 0, 1]) * H - 0.5; x1 = UV[t, 1, 0] * W - 0.5; y1 = (1 - UV[t, 1, 1]) * H - 0.5
            x2 = UV[t, 2, 0] * W - 0.5; y2 = (1 - UV[t, 2, 1]) * H - 0.5
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(ar) < 1e-9:
                continue
            g = 0.0 if ps == 0 else grow
            ax = max(0, int(math.floor(min(x0, x1, x2) - g))); bx = min(W - 1, int(math.ceil(max(x0, x1, x2) + g)))
            ay = max(0, int(math.floor(min(y0, y1, y2) - g))); by = min(H - 1, int(math.ceil(max(y0, y1, y2) + g)))
            l0 = math.hypot(x2 - x1, y2 - y1); l1 = math.hypot(x0 - x2, y0 - y2); l2 = math.hypot(x1 - x0, y1 - y0); aa = abs(ar)
            for y in range(ay, by + 1):
                for x in range(ax, bx + 1):
                    if tid[y, x] >= 0:
                        continue
                    u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / ar; v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / ar; w = 1 - u - v
                    if ps == 0:
                        if u >= 0 and v >= 0 and w >= 0:
                            tid[y, x] = t; b1[y, x] = u; b2[y, x] = v
                    else:
                        d = max(-w * aa / l0, -u * aa / l1, -v * aa / l2)      # distance outside, texels
                        if d <= g:
                            tid[y, x] = t; b1[y, x] = u; b2[y, x] = v


@njit(cache=True, fastmath=True)
def hit(x, y, z, nx, ny, nz, S, mode, din, dout, step, guess, tol):
    """Crossing of the surface nearest to the start along the normal.  Returns signed travel and whether it was found."""
    if guess < 1e8:                                               # a neighbour's answer: usually two corrections are enough
        t = guess
        for _ in range(3):
            d = sdf(x + nx * t, y + ny * t, z + nz * t, S, mode)[0]; t -= d
            if abs(d) < tol:
                return t, True
    d = sdf(x, y, z, S, mode)[0]; sg = -1.0 if d >= 0 else 1.0; lim = din if d >= 0 else dout; t = 0.0
    while t < lim:
        p = t; dp = d; t += min(max(0.65 * abs(d), step), 0.05 * S.g[8])
        d = sdf(x + sg * nx * t, y + sg * ny * t, z + sg * nz * t, S, mode)[0]
        if (d < 0) != (dp < 0):
            a = p; da = dp; b = t; db = d
            for _ in range(3):
                c = a + (b - a) * min(0.9, max(0.1, da / (da - db)))
                dc = sdf(x + sg * nx * c, y + sg * ny * c, z + sg * nz * c, S, mode)[0]
                if abs(dc) < tol:
                    return sg * c, True
                if (dc < 0) == (da < 0):
                    a = c; da = dc
                else:
                    b = c; db = dc
            return sg * 0.5 * (a + b), True
    return (-t if sg < 0 else 0.0), False


@njit(cache=True, parallel=True, fastmath=True)
def bake_texels(tid, b1, b2, P, Ns, Nc, Tc, sg, dudx, S, din, dout, ss, r1, r2, H, Nw, Nt, bid, cv, jd):
    """For each texel: point on the detailed surface, world and tangent-space normal, block id, two curvature scales, joint distance."""
    for q in prange(len(tid)):
        t = tid[q]
        ax = ay = az = 0.0; hx = hy = hz = 0.0; got = 0; first = True; gs = 1e9
        for a in range(ss):
            for b in range(ss):
                ox = (a + 0.5) / ss - 0.5; oy = (b + 0.5) / ss - 0.5
                u = b1[q] + ox * dudx[t, 0] + oy * dudx[t, 1]; v = b2[q] + ox * dudx[t, 2] + oy * dudx[t, 3]; w = 1 - u - v
                x = w * P[t, 0, 0] + u * P[t, 1, 0] + v * P[t, 2, 0]; y = w * P[t, 0, 1] + u * P[t, 1, 1] + v * P[t, 2, 1]; z = w * P[t, 0, 2] + u * P[t, 1, 2] + v * P[t, 2, 2]
                nx = w * Ns[t, 0, 0] + u * Ns[t, 1, 0] + v * Ns[t, 2, 0]; ny = w * Ns[t, 0, 1] + u * Ns[t, 1, 1] + v * Ns[t, 2, 1]; nz = w * Ns[t, 0, 2] + u * Ns[t, 1, 2] + v * Ns[t, 2, 2]
                l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-20; nx /= l; ny /= l; nz /= l
                s, ok = hit(x, y, z, nx, ny, nz, S, 2, din[t], dout[t], r1 * 0.35, gs, r1 * 0.12)
                if ok:
                    gs = s
                x += nx * s; y += ny * s; z += nz * s
                if ok:
                    gx, gy, gz = gradient(x, y, z, S, 2, r1 * 0.30)
                    ax += gx; ay += gy; az += gz; got += 1
                if first or ok:
                    hx = x; hy = y; hz = z; first = False
        u = b1[q]; v = b2[q]; w = 1 - u - v
        n0 = w * Nc[t, 0, 0] + u * Nc[t, 1, 0] + v * Nc[t, 2, 0]; n1 = w * Nc[t, 0, 1] + u * Nc[t, 1, 1] + v * Nc[t, 2, 1]; n2 = w * Nc[t, 0, 2] + u * Nc[t, 1, 2] + v * Nc[t, 2, 2]
        l = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-20; n0 /= l; n1 /= l; n2 /= l
        t0 = w * Tc[t, 0, 0] + u * Tc[t, 1, 0] + v * Tc[t, 2, 0]; t1 = w * Tc[t, 0, 1] + u * Tc[t, 1, 1] + v * Tc[t, 2, 1]; t2 = w * Tc[t, 0, 2] + u * Tc[t, 1, 2] + v * Tc[t, 2, 2]
        l = math.sqrt(t0 * t0 + t1 * t1 + t2 * t2) + 1e-20; t0 /= l; t1 /= l; t2 /= l
        c0 = sg[t] * (n1 * t2 - n2 * t1); c1 = sg[t] * (n2 * t0 - n0 * t2); c2 = sg[t] * (n0 * t1 - n1 * t0)
        if got == 0:
            ax, ay, az = n0, n1, n2
        l = math.sqrt(ax * ax + ay * ay + az * az) + 1e-20; ax /= l; ay /= l; az /= l
        # world normal -> weights of T, B, N (they are not quite orthogonal after interpolation)
        d01 = t0 * n0 + t1 * n1 + t2 * n2
        a = ax * t0 + ay * t1 + az * t2; c = ax * n0 + ay * n1 + az * n2; det = 1 - d01 * d01
        kt = (a - d01 * c) / det; kn = (c - d01 * a) / det; kb = (ax * c0 + ay * c1 + az * c2) / (c0 * c0 + c1 * c1 + c2 * c2 + 1e-20)
        if kn < 0.08:
            kn = 0.08
        l = math.sqrt(kt * kt + kb * kb + kn * kn)
        Nt[q, 0] = kt / l; Nt[q, 1] = kb / l; Nt[q, 2] = kn / l
        H[q, 0] = hx; H[q, 1] = hy; H[q, 2] = hz; Nw[q, 0] = ax; Nw[q, 1] = ay; Nw[q, 2] = az
        d, bi, sec = sdf(hx, hy, hz, S, 1); bid[q] = bi if got > 0 else -1; jd[q] = sec
        for s in range(2):                                        # mean field on a small sphere: + edge, - cavity
            r = r1 * 3.0 if s == 0 else r2
            e = 0.0
            for g in range(6):
                k = 0.7071
                vx, vy, vz = ((k, k, 0.0), (-k, -k, 0.0), (0.0, k, k), (0.0, -k, -k), (k, 0.0, -k), (-k, 0.0, k))[g]
                f = sdf(hx + r * vx, hy + r * vy, hz + r * vz, S, 1)[0]
                e += min(max(f, -1.2 * r), 1.2 * r)
            cv[q, s] = e / (6 * r)


def gutter_fill(img, mask, near=3):
    """Copies the nearest texel into the first few gutter texels and a soft pyramid average beyond them."""
    from scipy.ndimage import distance_transform_edt
    d, (fy, fx) = distance_transform_edt(~mask, return_indices=True); near_ = img[fy, fx]
    lv = [(img * mask[..., None], mask.astype(np.float32))]                          # pull
    while lv[-1][1].shape[0] > 4:
        a, w = lv[-1]; n = a.shape[0] // 2; lv.append((a.reshape(n, 2, n, 2, -1).sum((1, 3)), w.reshape(n, 2, n, 2).sum((1, 3))))
    out = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, w in lv[-2::-1]:                                                          # push
        up = out.repeat(2, 0).repeat(2, 1); up = (up + np.roll(up, 1, 0) + np.roll(up, 1, 1) + np.roll(up, (1, 1), (0, 1))) * 0.25
        k = np.minimum(w, 1)[..., None]; out = up * (1 - k) + a / np.maximum(w, 1e-6)[..., None] * k
    t = np.clip((d - near) / 4.0, 0, 1)[..., None].astype(np.float32)
    return near_ * (1 - t) + out * t
# ====================================================================== stages
def P_(name):
    return os.path.join(WORK, name)


def bl_mesh(name, V, F, smooth=True, colors=None, uv=None):
    """Fast mesh creation for large arrays (triangles or quads)."""
    import bpy
    me = bpy.data.meshes.new(name); n = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", np.asarray(F, np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, n, dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    me.update(calc_edges=True)
    if me.validate():
        say(name, "mesh needed repair", len(F), "->", len(me.polygons))
    if smooth:
        me.shade_smooth()
    if colors is not None:
        at = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        at.data.foreach_set("color", np.asarray(colors, np.float32).ravel())
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def stage_blocks(name):
    M, axes, face = ASSETS[name]["make"]()
    S = M.field()
    save_field(S, P_(f"{name}_field.npz"), axes=np.asarray(axes))
    say(f"{name}: {len(S.bp)} blocks, {len(S.pl)} planes, bins {S.gd}, {len(S.cl)} refs")
    return S


@njit(cache=True)
def _flow(V, N, order, st, nb_, src, L, out):
    """Water running down the surface: every vertex hands its load to the lower neighbours."""
    for q in range(len(order)):
        i = order[q]; out[i] += src[i]
        if out[i] < 1e-5:
            continue
        s = 0.0
        for k in range(st[i], st[i + 1]):
            j = nb_[k]; dz = V[i, 2] - V[j, 2]
            if dz > 0:
                d = math.sqrt((V[i, 0] - V[j, 0]) ** 2 + (V[i, 1] - V[j, 1]) ** 2 + dz * dz); s += (dz / d) ** 6
        if s < 1e-9:
            continue
        drip = 1.0 if N[i, 2] > -0.25 else 0.55
        for k in range(st[i], st[i + 1]):
            j = nb_[k]; dz = V[i, 2] - V[j, 2]
            if dz > 0:
                d = math.sqrt((V[i, 0] - V[j, 0]) ** 2 + (V[i, 1] - V[j, 1]) ** 2 + dz * dz)
                out[j] += out[i] * drip * (dz / d) ** 6 / s * math.exp(-d / L)


def flow(V, F, N, src, L):
    a = np.concatenate([F[:, i] for i in range(F.shape[1])] + [F[:, (i + 1) % F.shape[1]] for i in range(F.shape[1])])
    b = np.concatenate([F[:, (i + 1) % F.shape[1]] for i in range(F.shape[1])] + [F[:, i] for i in range(F.shape[1])])
    key = np.unique(a.astype(np.int64) * len(V) + b); a, b = key // len(V), key % len(V)
    st = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=len(V)))]); out = np.zeros(len(V))
    _flow(np.asarray(V, float), N, np.argsort(-V[:, 2]), st, b, np.asarray(src, float), L, out)
    return out


def noise_at(P, size, seed, octaves=1, gain=0.5):
    q = np.asarray(P, float) / np.asarray(size, float); t = np.zeros(len(q)); w = 0; a = 1.0
    for o in range(octaves):
        t += a * _pn_many(q * 2.03 ** o + o * 3.7, seed + o); w += a; a *= gain
    return t / w


@njit(cache=True, parallel=True, fastmath=True)
def _pn_many(q, s):
    out = np.empty(len(q))
    for i in prange(len(q)):
        out[i] = pn(q[i, 0], q[i, 1], q[i, 2], s)
    return out


def prune(name, V, F, D, h, min_part):
    """Triangles, visibility and normals without anything that cannot be seen from outside."""
    a = ASSETS[name]; u = a.get("unit", 1.0); lo = np.asarray(a["box"][0], float)
    V, F = keep_parts(V, F, min_part); T = quads_to_tris(V, F); N, A = face_normals(V, T)
    see = lambda V, T, N: openness(V[T].mean(1).astype(float), N.astype(float), D, lo, h, 96, 7.0 * u, a["ground"] - 0.25 * u, a["back"], 0.9 * h, 0.0)
    vis = see(V, T, N); seen = vis > 0.005
    for _ in range(3):                                            # keep a rim around everything visible
        v = np.zeros(len(V), bool); v[T[seen].ravel()] = True; seen = seen | v[T].any(1)
    V, T = compact(V, T[seen]); V, T = keep_parts(V, T, min_part); N, A = face_normals(V, T); vis = see(V, T, N)
    say(f"{name}: sculpt h={h} {len(T)} tris, {(~seen).sum()} hidden removed")
    return V, T, vis


def stage_sculpt(name):
    """Clean dual-contoured sculpts for the LODs, plus water paths."""
    a = ASSETS[name]; S, z = load_field(P_(f"{name}_field.npz")); u = S.g[8]; out = {}
    for i, (h, r) in enumerate(a["sculpt"]):
        V, F, D = closed_mesh(S, a["box"][0], a["box"][1], h, r)
        out[f"V{i}"], out[f"T{i}"], out[f"vis{i}"] = prune(name, V, F, D, h, a.get("min_part", 300) // (1 + 3 * i))
    V, T = out["V0"], out["T0"]; N, A = face_normals(V, T)
    vn = np.zeros((len(V), 3)); np.add.at(vn, T.ravel(), np.repeat(N * A[:, None], 3, 0)); vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-20
    d, b, sec = sdf_many(V.astype(float), S, 1); P = S.bp[np.maximum(b, 0)]
    near = np.exp(-np.maximum(sec, 0) / (0.03 * u)); soft = P[:, _iS] > 0.5
    n1 = noise_at(V, (0.55 * u, 0.55 * u, 0.8 * u), 71, 2); n2 = noise_at(V, (0.07 * u, 0.07 * u, 0.5 * u), 72)
    iron = flow(V, T, vn, np.clip(n1 * 2.6 - 0.25, 0, 1) * np.clip(0.35 + n2 * 2, 0, 1) * np.maximum(near, 0.8 * soft) * 0.45, 0.75 * u)
    n3 = noise_at(V, (0.22 * u, 0.22 * u, 1.0 * u), 73, 2)
    dark = flow(V, T, vn, np.clip(n3 * 3.0 - 0.2, 0, 1) * np.clip(vn[:, 2] * 2 - 0.6, 0, 1) * 0.35, 1.3 * u)
    np.savez(P_(f"{name}_sculpt.npz"), flow=np.stack([1 - np.exp(-iron), 1 - np.exp(-dark)], 1), **out)


def importance(name, C, N, vis):
    """Where triangles and texels matter: the face you ride past, less on tops, sides and in deep joints."""
    a = ASSETS[name]
    w = np.clip(vis * 2.2, 0.12, 1.0)
    if a.get("back") is not None and a["back"] < 1e6:
        w *= np.where(C[:, 2] < -0.12, 0.25, 1.0)
        w *= np.where((N[:, 2] > 0.75) & (C[:, 2] > 3.2), 0.35, 1.0)
        w *= np.where(np.abs(C[:, 0]) > 3.9, 0.7, 1.0)
    else:
        w *= np.where(C[:, 2] < a.get("water", a["ground"] - 0.02), 0.15, 1.0)
        w *= np.where(N[:, 2] < -0.6, 0.4, 1.0)
    return w


def stage_lods(name):
    from scipy.spatial import cKDTree
    a = ASSETS[name]; z = np.load(P_(f"{name}_sculpt.npz")); out = {}; part = a.get("part", (0.06, 0.16, 0.40))
    for i, n in enumerate(a["lods"]):
        j = min(i, len(a["sculpt"]) - 1); V, T, vis = z[f"V{j}"], z[f"T{j}"], z[f"vis{j}"]; src = cKDTree(V[T].mean(1))
        look_ = lambda v, t: importance(name, v[t].mean(1), face_normals(v, t)[0], vis[src.query(v[t].mean(1))[1]])
        v, t = simplify(V, T, max(n * 5, 3000), look_(V, T), part=part[i] * 0.7)
        v, t = simplify(v, t, n, look_(v, t), part=part[i])
        out[f"V{i}"] = v; out[f"T{i}"] = t; out[f"W{i}"] = look_(v, t)
        say(f"{name}: LOD{i} {len(T)} -> {len(t)} tris, {len(v)} verts")
    np.savez(P_(f"{name}_lods.npz"), **out)


def stage_charts(name):
    """Charts and their unwrap for every LOD of one asset."""
    import dk, bpy
    a = ASSETS[name]; z = np.load(P_(f"{name}_lods.npz")); out = {}
    for i in range(len(a["lods"])):
        V, T, W = z[f"V{i}"], z[f"T{i}"], z[f"W{i}"]; N, A = face_normals(V, T)
        ch = split_islands(T, make_charts(V, T, a.get("charts", (320, 90, 26))[i]))
        for tries in range(6):
            dk.reset(); ob = bl_mesh(f"u{i}", V, T); me = ob.data; seam = {}
            for k in range(3):
                for f, (p, q) in enumerate(zip(T[:, k], T[:, (k + 1) % 3])):
                    seam.setdefault((min(p, q), max(p, q)), []).append(ch[f])
            ev = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
            me.edges.foreach_set("use_seam", [len(set(seam.get((min(p, q), max(p, q)), [0, 1]))) > 1 for p, q in ev.tolist()])
            me.uv_layers.new(name="UVMap"); dk.select(ob); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", iterations=12, no_flip=True, margin=0.0, correct_aspect=False)
            bpy.ops.object.mode_set(mode="OBJECT")
            uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers["UVMap"].data.foreach_get("uv", uv); uv = uv.reshape(-1, 3, 2).astype(float); bad = []; flat = 0

            def fit(f, g):
                """Metric scale; returns the chart or None when it folds over itself."""
                q = 0.5 * cross2(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0])
                if q.sum() < 0:
                    g = g * (-1, 1); q = -q
                e = np.ptp(g.reshape(-1, 2), 0).max()
                if not np.isfinite(g).all() or e < 1e-6 or q.sum() < 0.02 * e * e * A[f].sum() / max(np.ptp(V[T[f]].reshape(-1, 3), 0).max(), 1e-9) ** 2:
                    return None
                g = (g - g.reshape(-1, 2).min(0)) * math.sqrt(A[f].sum() / q.sum()); d = np.ptp(g.reshape(-1, 2), 0).max(); G = 160
                cov = _coverage(g / d * (G - 1), G)
                return None if len(f) > 2 and ((cov > 1).sum() > 0.02 * (cov > 0).sum() or (q < 0).mean() > 0.03) else g

            for c in range(ch.max() + 1):
                f = np.where(ch == c)[0]; g = fit(f, uv[f])
                if g is None:                                    # the solver gave up: try a plain projection
                    n = unit((N[f] * A[f][:, None]).sum(0)); t = unit(np.cross(n, (0.0, 0.3, 1.0) if abs(n[2]) < 0.8 else (1.0, 0.2, 0.0))); g = fit(f, np.stack([V[T[f]] @ t, V[T[f]] @ np.cross(n, t)], -1)); flat += 1
                if g is None:
                    bad.append(c)
                else:
                    uv[f] = g
            if not bad:
                break
            nx = ch.max() + 1
            for c in bad:                                        # cut a chart that folds over itself
                f = np.where(ch == c)[0]; C = V[T[f]].mean(1); _, _, vt = np.linalg.svd(C - C.mean(0), full_matrices=False)
                side = (C - C.mean(0)) @ vt[0] > 0; ch[f[side]] = nx; nx += 1
            ch = split_islands(T, ch)
        st = np.abs(np.log(np.maximum(np.abs(cross2(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])) * 0.5, 1e-12) / np.maximum(A, 1e-12)))
        say(f"{name}: LOD{i} {ch.max() + 1} charts, {len(bad)} still folded, {flat} projected, area stretch median {np.exp(np.median(st)):.2f}, 95% {np.exp(np.percentile(st, 95)):.2f}")
        out[f"ch{i}"] = ch; out[f"uv{i}"] = uv
    np.savez(P_(f"{name}_charts.npz"), **out)


def split_islands(T, ch):
    """Renumbers charts so that each is one connected piece."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = {}; a = []; b = []
    for k in range(3):
        for f, (p, q) in enumerate(zip(T[:, k], T[:, (k + 1) % 3])):
            e = (min(p, q), max(p, q))
            if e in E and ch[E[e]] == ch[f]:
                a.append(E[e]); b.append(f)
            E[e] = f
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(T), len(T))), directed=False)[1].astype(np.int32)


@njit(cache=True)
def _coverage(P, G):
    c = np.zeros((G, G), np.int32)
    for t in range(len(P)):
        x0, y0, x1, y1, x2, y2 = P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-9:
            continue
        for y in range(max(0, int(min(y0, y1, y2))), min(G - 1, int(max(y0, y1, y2)) + 1) + 1):
            for x in range(max(0, int(min(x0, x1, x2))), min(G - 1, int(max(x0, x1, x2)) + 1) + 1):
                u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / ar; v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / ar
                if u > 0.02 and v > 0.02 and u + v < 0.98:
                    c[y, x] += 1
    return c


def stage_atlas(atlas):
    """Packs the charts of all assets and LODs into one square, then builds normals and tangents for the bake."""
    import dk, bpy
    at = ATLASES[atlas]; charts = []; key = []; size = {}
    for name in at["items"]:
        z = np.load(P_(f"{name}_charts.npz")); l = np.load(P_(f"{name}_lods.npz"))
        for i in range(len(ASSETS[name]["lods"])):
            ch, uv, W = z[f"ch{i}"], z[f"uv{i}"], l[f"W{i}"]; A = face_normals(l[f"V{i}"], l[f"T{i}"])[1]; size[name, i] = len(ch)
            for c in range(ch.max() + 1):
                f = np.where(ch == c)[0]; w = float((W[f] * A[f]).sum() / A[f].sum()); sc = LOD_SCALE[i] * (0.42 + 0.58 * min(1.0, w * 1.15)) * at.get("density", {}).get(name, 1.0)
                charts.append(uv[f] * sc); key.append((name, i, f))
    res, den = pack(charts, at["size"])
    UV = {}
    for (name, i, f), r in zip(key, res):
        UV.setdefault((name, i), np.zeros((size[name, i], 3, 2)))[f] = r
    dk.reset()
    for name in at["items"]:
        l = np.load(P_(f"{name}_lods.npz")); z = np.load(P_(f"{name}_charts.npz")); out = {}
        for i in range(len(ASSETS[name]["lods"])):
            V, T = l[f"V{i}"], l[f"T{i}"]; nc, ns = corner_normals(V, T, z[f"ch{i}"])
            ob = build_lod(f"{name}_t{i}", V, T, UV[name, i], nc); me = ob.data; me.calc_tangents(uvmap="UVMap"); n = len(me.loops)
            g = lambda k, w: (lambda a_: (me.loops.foreach_get(k, a_), a_.reshape(-1, 3, w) if w > 1 else a_.reshape(-1, 3))[1])(np.empty(n * w, np.float32))
            out[f"Tc{i}"] = g("tangent", 3); out[f"Nc{i}"] = g("normal", 3); out[f"sg{i}"] = g("bitangent_sign", 1)[:, 0]
            out[f"uv{i}"] = UV[name, i]; out[f"V{i}"] = V; out[f"T{i}"] = T; out[f"Ns{i}"] = ns[T]; out[f"nc{i}"] = nc
        np.savez(P_(f"{name}_uv.npz"), density=den, **out)
    say(f"{atlas}: atlas ready")


def build_lod(name, V, T, uv, nc):
    ob = bl_mesh(name, V, T, uv=uv); ob.data.normals_split_custom_set(np.asarray(nc, float).reshape(-1, 3).tolist()); ob.data.update()
    return ob


def stage_bake(atlas, name, ss=2):
    """Marches from every texel of the low meshes to the detailed field and stores what the painter needs."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    at = ATLASES[atlas]; a = ASSETS[name]; W = at["size"]; S, _ = load_field(P_(f"{name}_field.npz")); u = S.g[8]; z = np.load(P_(f"{name}_uv.npz"))
    P = []; Ns = []; Nc = []; Tc = []; sg = []; UV = []; din = []; dout = []; lod = []
    for i in range(len(a["lods"])):
        T = z[f"T{i}"]; P.append(z[f"V{i}"][T]); Ns.append(z[f"Ns{i}"]); Nc.append(z[f"Nc{i}"]); Tc.append(z[f"Tc{i}"]); sg.append(z[f"sg{i}"]); UV.append(z[f"uv{i}"])
        din.append(np.full(len(T), a["reach"] * (1.0, 1.6, 3.0)[i])); dout.append(np.full(len(T), a["reach"] * (0.8, 1.5, 3.0)[i])); lod.append(np.full(len(T), i))
    P, Ns, Nc, Tc, sg, UV, din, dout, lod = (np.concatenate(q).astype(np.float64) for q in (P, Ns, Nc, Tc, sg, UV, din, dout, lod))
    tid = np.full((W, W), -1, np.int32); b1 = np.zeros((W, W), np.float32); b2 = np.zeros((W, W), np.float32)
    _raster(UV, W, W, tid, b1, b2, 1.6)
    x = UV[..., 0] * W; y = (1 - UV[..., 1]) * W; ar = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]); ar = np.where(np.abs(ar) < 1e-9, 1e-9, ar)
    dudx = np.stack([(y[:, 2] - y[:, 0]) / ar, -(x[:, 2] - x[:, 0]) / ar, -(y[:, 1] - y[:, 0]) / ar, (x[:, 1] - x[:, 0]) / ar], 1)
    idx = np.flatnonzero(tid.ravel() >= 0); t = tid.ravel()[idx].astype(np.int64); n = len(idx); tex = 1.0 / (float(z["density"]) * at.get("density", {}).get(name, 1.0))
    H = np.empty((n, 3), np.float32); Nw = np.empty((n, 3), np.float32); Nt = np.empty((n, 3), np.float32); bid = np.empty(n, np.int32); cv = np.empty((n, 2), np.float32); jd = np.empty(n, np.float32)
    say(f"{name}: baking {n / 1e6:.2f} M texels, texel {tex * 1000:.1f} mm")
    bake_texels(t, b1.ravel()[idx].astype(float), b2.ravel()[idx].astype(float), P, Ns, Nc, Tc, sg, dudx, S, din, dout, ss, tex, max(0.05 * u, tex * 6), H, Nw, Nt, bid, cv, jd)
    say(f"{name}: surface done, {(bid < 0).mean() * 100:.1f}% in open joints")
    # occlusion on every second texel against a finer grid of the field
    h = a["voxel"] * 1.35; lo = np.asarray(a["box"][0], float) - 2 * h; dim = np.ceil((np.asarray(a["box"][1]) + 2 * h - lo) / h).astype(np.int64) + 1
    D = np.empty(tuple(dim), np.float32); eval_grid(S, lo, h, dim, 1, D)
    yy, xx = idx // W, idx % W; half = (yy // 2) * (W // 2) + xx // 2; first = np.unique(half, return_index=True)
    ao = openness(H[first[1]].astype(float), Nw[first[1]].astype(float), D, lo, h, 48, 1.5 * u, a["ground"] - 0.15 * u, a["back"] + 0.6 * u, 1.3 * h, 0.8)
    g = np.zeros((W // 2) ** 2, np.float32); m = np.zeros_like(g); g[first[0]] = ao; m[first[0]] = 1; g = g.reshape(W // 2, -1); m = m.reshape(W // 2, -1)
    g = gaussian_filter(g, 0.6) / np.maximum(gaussian_filter(m, 0.6), 1e-6); ao = g.ravel()[half]
    c = np.load(P_(f"{name}_sculpt.npz")); dd, ii = cKDTree(c["V0"]).query(H, k=4, workers=2); w = 1 / (dd + 0.004 * u); fl = (c["flow"][ii] * w[..., None]).sum(1) / w.sum(1)[:, None]
    np.savez(P_(f"{name}_bake.npz"), idx=idx, H=H, Nw=Nw, Nt=Nt, bid=bid, cv=cv, jd=jd, ao=ao.astype(np.float32), fl=fl.astype(np.float32), lod=lod[t].astype(np.int8), tex=tex)
    say(f"{name}: baked")


# ====================================================================== paint
def C_(*rgb):
    return np.asarray(rgb, np.float32) / 255.0


def mix(a, b, t):
    return a + (b - a) * np.asarray(t, np.float32)[..., None]


def rand_of(i, seed, n=1):
    """Stable random numbers per integer id."""
    t = np.random.default_rng(seed).random((4096, n)).astype(np.float32); r = t[np.asarray(i) % 4096]
    return r[..., 0] if n == 1 else r


SAND = dict(body=[(180, 149, 109), (196, 168, 130), (186, 141, 92), (163, 137, 108), (176, 154, 124), (170, 132, 94)], shale=[(124, 104, 82), (138, 100, 70), (110, 98, 84)],
            fresh=(208, 178, 134), crust=(146, 127, 103), cavity=(94, 73, 52), iron=(152, 100, 60), rust=(120, 76, 48), streak=(92, 80, 66), dust=(190, 163, 122),
            lichen=[(170, 163, 124), (184, 178, 152), (126, 122, 96), (178, 128, 66)], soil=(146, 116, 82), ochre=(188, 128, 70))


def paint_rock(name, pal=SAND):
    """Base colour (sRGB 0..1), occlusion and roughness per texel from the baked masks."""
    a = ASSETS[name]; S, _ = load_field(P_(f"{name}_field.npz")); z = np.load(P_(f"{name}_bake.npz")); u = S.g[8]; sd = int(S.g[7]) % 9973
    H = z["H"].astype(float); N = z["Nw"]; b = np.maximum(z["bid"], 0); hole = z["bid"] < 0; ao = z["ao"]; cv = z["cv"]; fl = z["fl"]; P = S.bp[b]
    B = S.g[:3]; w = H @ B; bed = P[:, _ibed].astype(int); typ = P[:, _ityp].astype(int); rnd = P[:, _irnd].astype(np.float32); fresh = P[:, _ifr].astype(np.float32)
    nz = lambda size, o=1, k=0: noise_at(H, np.asarray(size, float) * u, sd + 100 + k, o).astype(np.float32)
    plane = np.stack([H[:, 0], H[:, 1], w], 1); lay = lambda size, k: noise_at(plane, np.asarray(size, float) * u, sd + 200 + k).astype(np.float32)
    ss = lambda x, lo, hi: smooth01(x, lo, hi).astype(np.float32)
    body = np.asarray(pal["body"], np.float32) / 255; shale = np.asarray(pal["shale"], np.float32) / 255
    big = nz((1.6, 1.6, 1.0), 2, 1); mid = nz((0.38, 0.38, 0.26), 3, 2); small = nz((0.075, 0.075, 0.06), 2, 3)
    # stone: bed colour, block to block change, laminae, rusty bands
    k = rand_of(bed + sd, 1); i0 = (rand_of(bed + sd, 2) * len(body)).astype(int); i1 = (rand_of(b + sd, 3) * len(body)).astype(int)
    c = mix(body[i0], body[i1], 0.40 * np.ones(len(i0))) * (0.92 + 0.15 * k)[:, None]; c = mix(c, body[2], ss(big, 0.05, 0.6) * 0.45)
    lam = lay((1.6, 1.6, 0.030), 1) * 0.6 + lay((2.2, 2.2, 0.011), 2) * 0.4; bands = lay((1.1, 1.1, 0.17), 3)
    near = np.exp(-np.maximum(z["jd"], 0) / (0.05 * u)).astype(np.float32)
    c = c * (1 + 0.22 * (rnd - 0.5) + 0.075 * lam + 0.05 * bands + 0.08 * mid + 0.06 * big)[:, None]
    rust = ss(lay((0.9, 0.9, 0.055), 4) + 0.5 * bands, 0.34, 0.75) * ss(rand_of(bed + sd, 4), 0.35, 0.75)
    c = mix(c, C_(*pal["iron"]), 0.42 * rust)
    zone = ss(nz((0.95, 0.95, 0.50), 2, 6) + 0.30 * mid + 0.22 * near + 0.10 * bands, 0.16, 0.52); c = mix(c, C_(*pal["ochre"]) * (1 + 0.10 * lam)[:, None], 0.52 * zone * (1 - 0.6 * fresh))
    sh = typ == 1; c[sh] = (shale[(rand_of(bed + sd, 5) * len(shale)).astype(int)] * (1 + 0.16 * lam + 0.10 * mid)[:, None])[sh]
    # weathered crust against fresh breaks
    old = (1 - fresh) * ss(0.5 + big + 0.7 * mid, 0.25, 0.9); c = mix(c, C_(*pal["crust"]) * (1 + 0.10 * mid)[:, None], 0.58 * old * ~sh); c = mix(c, C_(*pal["fresh"]), 0.45 * fresh * ~sh)
    edge = ss(cv[:, 0] + 0.10 * small, 0.07, 0.30); edge2 = ss(cv[:, 1], 0.10, 0.38); cav = ss(-cv[:, 0] - 0.06 * small, 0.05, 0.30); cav2 = ss(-cv[:, 1], 0.08, 0.40)
    # rain and iron
    st = ss(nz((0.045, 0.045, 0.9), 2, 5) + 0.4 * small, -0.35, 0.45)
    c = mix(c, C_(*pal["iron"]), np.clip(fl[:, 0] * 1.5, 0, 1) * (0.35 + 0.65 * st) * 0.62); c = mix(c, C_(*pal["rust"]), ss(fl[:, 0], 0.45, 1.0) * st * 0.38)
    c = mix(c, C_(*pal["streak"]), np.clip(fl[:, 1] * 1.9, 0, 1) * st * 0.62 * (1 - 0.6 * fresh))
    # dirt in hollows, pale broken edges
    c = mix(c, C_(*pal["cavity"]), np.clip(0.50 * cav + 0.30 * cav2 + 0.42 * ss(1 - ao, 0.55, 1.0), 0, 0.80))
    c = mix(c, np.minimum(c * 1.20 + 0.035, C_(222, 196, 156)), np.clip(0.60 * edge + 0.35 * edge2, 0, 0.8) * (0.55 + 0.45 * ss(mid, -0.4, 0.4)))
    # dust on ledges
    dust = ss(N[:, 2] + 0.18 * mid + 0.10 * small, 0.62, 0.93) * ss(ao, 0.05, 0.5); c = mix(c, C_(*pal["dust"]) * (1 + 0.06 * small)[:, None], 0.62 * dust)
    fh = a.get("foot_h", 0.55 * u); foot = ss(fh * (1 + 0.65 * big) - H[:, 2], 0.0, 1.3 * fh) * float(a.get("foot", 1.0)); c = mix(c, C_(*pal["soil"]), 0.38 * foot)
    # lichen: tops and the shaded side
    face = np.clip(0.75 * N[:, 2] + 0.55 * -N[:, 0] + 0.15, 0, 1) if a.get("back", 1e9) < 1e6 else np.clip(0.85 * N[:, 2] + 0.45 * N[:, 1] + 0.1, 0, 1)
    li = np.zeros(len(c), np.float32); lt = np.asarray(pal["lichen"], np.float32) / 255; rag = np.stack([small, mid, -small], 1)
    for j, (sz, thr) in enumerate(((0.115, 0.44), (0.060, 0.42), (0.150, 0.40), (0.045, 0.36))):
        f1, f2, hid = _wor_many(H / (sz * u) + 0.30 * rag, sd + 300 + j); r_ = thr * (0.45 + 0.55 * ((hid >> 8) % 256) / 255.0)
        colony = ss(nz((0.55, 0.55, 0.45), 2, 20 + j) + 0.75 * face - 0.42, 0.08, 0.34) * (1 - 0.9 * fresh) * (hid % 7 < (5, 4, 3, 2)[j])
        m = ss(r_ - f1 + 0.10 * small, -0.04, 0.05) * colony * a.get("lichen", 1.0) * ~sh * (1 - dust * 0.6); rim = m * (1 - ss(r_ - f1, 0.02, 0.16))
        c = mix(c, lt[j] * (0.93 + 0.14 * small + 0.16 * rim)[:, None], m * (0.66, 0.60, 0.50, 0.55)[j]); li = np.maximum(li, m)
    # sand grains
    g = noise_at(H, 0.0105 * u, sd + 400).astype(np.float32); g2 = noise_at(H, 0.021 * u, sd + 401).astype(np.float32)
    c = c * (1 + 0.075 * g + 0.055 * g2)[:, None]; c = np.where((g < -0.52)[:, None], c * 0.80, c)
    c[hole] = c[hole] * 0.45 + 0.35 * C_(*pal["cavity"])
    rough = 0.86 + 0.05 * dust + 0.04 * cav - 0.05 * edge - 0.12 * np.clip(fl[:, 1], 0, 1) * st + 0.03 * mid + 0.03 * li - 0.02 * (typ == 0) * (1 - fresh) + 0.02 * g
    occ = np.clip(ao * (1 - 0.30 * cav - 0.15 * cav2), 0.03, 1); occ[hole] = np.minimum(occ[hole], 0.08)
    return np.clip(c, 30 / 255, 240 / 255), occ.astype(np.float32), np.clip(rough, 0.45, 0.97).astype(np.float32)


@njit(cache=True, parallel=True, fastmath=True)
def _wor_many(q, s):
    a = np.empty(len(q), np.float32); b = np.empty(len(q), np.float32); c = np.empty(len(q), np.int64)
    for i in prange(len(q)):
        a[i], b[i], c[i] = wor(q[i, 0], q[i, 1], q[i, 2], s)
    return a, b, c


def stage_paint(atlas):
    import dk
    from PIL import Image
    at = ATLASES[atlas]; W = at["size"]; col = np.zeros((W * W, 3), np.float32); nrm = np.zeros((W * W, 3), np.float32); nrm[:, 2] = 1; orm = np.zeros((W * W, 3), np.float32); has = np.zeros(W * W, bool)
    for name in at["items"]:
        z = np.load(P_(f"{name}_bake.npz")); i = z["idx"]; c, o, r = at.get("paint", paint_rock)(name)
        col[i] = c; nrm[i] = z["Nt"]; orm[i, 0] = o; orm[i, 1] = r; has[i] = (z["bid"] >= 0) | (z["jd"] < 0.07 * ASSETS[name].get("unit", 1.0))
        say(f"{name}: painted, mean colour {np.round(c.mean(0) * 255)}, occlusion {o.mean():.2f}")
    m = has.reshape(W, W); col, nrm, orm = (gutter_fill(q.reshape(W, W, 3), m) for q in (col, nrm, orm))
    from scipy.ndimage import gaussian_filter                     # the last texel of grain belongs to the engine's tiling detail and only costs bytes here
    nrm = 0.35 * nrm + 0.65 * gaussian_filter(nrm, (at.get("soft", 0.55),) * 2 + (0,)); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-9
    dk.save_img(P_(f"{atlas}_b.webp"), col, at.get("qb", 80)); dk.save_normal(P_(f"{atlas}_n.jpg"), nrm, at.get("qn", 78))
    small = orm.reshape(W // 2, 2, W // 2, 2, 3).mean((1, 3)); dk.save_img(P_(f"{atlas}_o.jpg"), small, at.get("qo", 80))
    say(atlas, *[f"{k}: {os.path.getsize(P_(atlas + '_' + k)) / 1e6:.2f} MB" for k in ("b.webp", "n.jpg", "o.jpg")])


def load_lods(items, lods=None, mats=None):
    """Final objects <asset>_LOD<n> with their shared atlas materials."""
    import dk
    mats = mats if mats is not None else {}; obs = []
    for atlas, at in ATLASES.items():
        for name in at["items"]:
            if name not in items:
                continue
            if atlas not in mats:
                mats[atlas] = dk.material(at.get("material", atlas), P_(f"{atlas}_b.webp"), P_(f"{atlas}_n.jpg"), P_(f"{atlas}_o.jpg"), shader="rock", tint=True)
            z = np.load(P_(f"{name}_uv.npz"))
            for i in range(len(ASSETS[name]["lods"])):
                if lods is None or i in lods:
                    ob = build_lod(f"{name}_LOD{i}", z[f"V{i}"], z[f"T{i}"], z[f"uv{i}"], z[f"nc{i}"]); dk.set_material(ob, mats[atlas]); obs.append(ob)
    return obs


def export_all(out, items, step=9.0):
    """The GLB with identity transforms, then an editable .blend with every asset in its own collection."""
    import dk, bpy
    dk.reset(); obs = load_lods(items); dk.export_glb(f"{out}.glb", obs); root = bpy.context.scene.collection; x = 0.0
    for n in items:
        co = bpy.data.collections.new(n); root.children.link(co); lo, hi = ASSETS[n]["box"]; x -= lo[0]
        for ob in [o for o in obs if o.name.rsplit("_LOD", 1)[0] == n]:
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            co.objects.link(ob); ob.location.x = x; ob.hide_set(not ob.name.endswith("LOD0"))
        x += hi[0] + 0.1 * (hi[0] - lo[0])
    bpy.data.texts.new("README").write(f"{out}: built by art/blender/{out}.py (block soup, distance field, ray-marched bake).\nEvery LOD has its own charts in the shared atlas.  Assets are spread along X for viewing: "
                                       "set the location back to 0 before exporting.  LOD1 and LOD2 are hidden.\n")
    dk.save_blend(f"{out}.blend")


def load_glb(path):
    """Imports a finished GLB into an empty scene, the honest check of UVs, normals and tangents."""
    import dk, bpy
    dk.reset(); bpy.ops.import_scene.gltf(filepath=path); obs = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
    for o in obs.values():
        o.hide_render = True
    return obs


def strip(path, glb, order=("cliff_a", "cliff_c", "cliff_b", "cliff_d", "cliff_a"), gap=7.0, lod=0, res=(1280, 560), samples=16):
    """The cuts side by side along a road with the bank behind them, seen from the board."""
    import dk, bpy
    obs = load_glb(glb); n = len(order)
    for i, q in enumerate(order):
        o = obs[f"{q}_LOD{lod}"].copy(); bpy.context.scene.collection.objects.link(o); o.hide_render = False; o.location = ((i - (n - 1) / 2) * gap, 0.12 * math.sin(i * 2.3), 0)
    L = gap * n; soil = dk.material("bank", color=(0.33, 0.24, 0.14), rough=0.95); road = dk.material("road", color=(0.105, 0.100, 0.092), rough=0.8)
    bl = bl_mesh("bank", np.array([(-L, 0.10, 0.0), (L, 0.10, 0.0), (L, 2.3, 4.7), (-L, 2.3, 4.7), (L, 22, 11.0), (-L, 22, 11.0)]), np.array([(0, 1, 2), (0, 2, 3), (3, 2, 4), (3, 4, 5)]), smooth=False); dk.set_material(bl, soil)
    rd = bl_mesh("road", np.array([(-L, -3.4, 0.012), (-L, -10.4, 0.012), (L, -10.4, 0.012), (L, -3.4, 0.012)]), np.array([(0, 1, 2), (0, 2, 3)]), smooth=False); dk.set_material(rd, road)
    look(path, [((-11.5, -4.6, 1.3), (2.0, -1.4, 1.9), 24, 40), ((11.5, -4.6, 1.3), (-2.0, -1.4, 1.9), 24, 48), ((-9.0, -5.4, 1.3), (4.0, -1.2, 1.9), 24, -58)], res=res, samples=samples, cols=1)


def stage_clay(name, h=None, mode=1, crop=None, sharp=0.0):
    """Quick look at the shape without textures."""
    S, z = load_field(P_(f"{name}_field.npz")); a = ASSETS[name]
    lo, hi = crop or a["box"]
    V, F, D = mesh_field(S, lo, hi, h or a["voxel"], mode, sharp)
    V, F = keep_parts(V, F, 300)
    import dk
    dk.reset(); ob = bl_mesh(name, V, F)
    dk.set_material(ob, dk.material("clay", color=(0.44, 0.30, 0.165), rough=0.9))
    say("blender mesh ready", len(F))
    return S, ob


def look(path, shots, res=(800, 500), samples=16, cols=2, ground=True, ground_z=0.0, sun_el=11.5):
    """Contact sheet at golden hour from explicit cameras."""
    import dk, bpy
    from mathutils import Vector
    from PIL import Image
    s = bpy.context.scene; dk.golden_hour(ground=ground, sun_elevation=sun_el, ground_z=ground_z)
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 4; s.cycles.use_adaptive_sampling = True
    s.render.resolution_x, s.render.resolution_y = res; s.render.use_persistent_data = True
    cam = bpy.data.objects.new("look", bpy.data.cameras.new("look")); s.collection.objects.link(cam); s.camera = cam; cam.data.clip_end = 5000
    ims = []
    for i, (pos, tgt, lens, az) in enumerate(shots):
        cam.location = pos; cam.data.lens = lens; cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        bpy.data.objects["dk_sun"].rotation_euler = (math.radians(90 - sun_el), 0, math.radians(az))
        p = P_(f"_lk_{os.getpid()}.png"); s.render.filepath = p; s.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True); ims.append(Image.open(p).convert("RGB")); os.remove(p)
    r = math.ceil(len(ims) / cols); sheet = Image.new("RGB", (cols * res[0], r * res[1]))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * res[0], (i // cols) * res[1]))
    sheet.save(path); say("look", path)


def shots_of(name):
    """Cameras that suit an asset: along the road for the cuts, around it for everything else."""
    if name.startswith("cliff"):
        return ROAD
    lo, hi = (np.asarray(q, float) for q in ASSETS[name]["box"]); r = 0.5 * max(hi[0] - lo[0], hi[1] - lo[1]); z = 0.42 * hi[2]; eye = (0.62 * r + 0.25) if r < 1.5 else 1.35
    return [((2.5 * r * math.sin(math.radians(q)), -2.5 * r * math.cos(math.radians(q)), eye), (0, 0, z), 40, q + az) for q, az in ((-20, 55), (70, -50), (160, 60), (250, 165))]


def make(atlas, steps=("shape", "atlas", "bake", "paint")):
    at = ATLASES[atlas]
    if "shape" in steps:
        for n in at["items"]:
            stage_blocks(n); stage_sculpt(n); stage_lods(n); stage_charts(n)
    if "atlas" in steps:
        stage_atlas(atlas)
    if "bake" in steps:
        for n in at["items"]:
            stage_bake(atlas, n)
    if "paint" in steps:
        stage_paint(atlas)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    arg = sys.argv[2:]
    if cmd == "blocks":
        stage_blocks(arg[0])
    elif cmd == "clay":
        n = arg[0]
        if "keep" not in arg:
            stage_blocks(n)
        if "close" in arg:
            stage_clay(n, h=0.0075, mode=2, crop=((-2.0, -2.2, 0.2), (0.9, -0.1, 2.5)))
            look(P_(f"{n}_close.png"), [((-3.0, -4.0, 1.3), (-0.6, -0.9, 1.35), 38, 58), ((-0.4, -3.9, 1.3), (-0.6, -0.9, 1.35), 38, -40)], res=(800, 560), samples=12)
            sys.exit()
        a_ = ASSETS[n]; stage_clay(n, h=a_["voxel"] * 1.35)
        look(P_(f"{n}_clay.png"), shots_of(n)[:3], res=(600, 380), samples=6, cols=3)
    elif cmd == "sculpt":
        stage_blocks(arg[0]); stage_sculpt(arg[0])
    elif cmd == "shape":                                           # everything up to the unwrap, for the small ones
        stage_blocks(arg[0]); stage_sculpt(arg[0]); stage_lods(arg[0]); stage_charts(arg[0])
    elif cmd == "lods":
        stage_lods(arg[0])
    elif cmd == "charts":
        stage_charts(arg[0])
    elif cmd == "atlas":
        stage_atlas(arg[0])
    elif cmd == "bake":
        stage_bake(arg[0], arg[1])
    elif cmd == "paint":
        stage_paint(arg[0])
    elif cmd == "look":                                            # look <asset> [lod]: the finished low poly at golden hour
        import dk
        dk.reset(); i = int(arg[1]) if len(arg) > 1 else 0; load_lods([arg[0]], [i])
        look(P_(f"{arg[0]}_look{i}.png"), shots_of(arg[0]), res=(800, 500), samples=16)
    elif cmd == "make":                                            # make <atlas> [steps]
        make(arg[0], arg[1:] or ("shape", "atlas", "bake", "paint"))
    elif cmd == "close":
        import dk
        dk.reset(); load_lods([arg[0]], [0]); look(P_(f"{arg[0]}_near.png"), CLOSE, res=(1280, 720), samples=16, cols=1)
    elif cmd == "export":
        export_all("rocks", list(ASSETS))
    elif cmd == "strip":
        import dk
        strip(P_("strip.png"), os.path.join(dk.MODELS, "rocks.glb"))
    elif cmd == "check":                                           # check <asset> ...: renders the assets as they come out of the GLB
        import dk
        for n in arg:
            obs = load_glb(os.path.join(dk.MODELS, "rocks.glb")); obs[f"{n}_LOD0"].hide_render = False; look(P_(f"{n}_glb.png"), shots_of(n), res=(800, 500), samples=16)
    elif cmd == "all":
        for q in ATLASES:
            make(q)
        export_all("rocks", list(ASSETS))
