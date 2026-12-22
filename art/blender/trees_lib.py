"""Shared code for the Duskline plants (oaks, cypresses, shrubs).

What is in here
  * a small numba rasteriser: bakes modelled twigs to atlas cells, bakes the far cards and drives the game-light viewer
  * occlusion: many orthographic depth maps for twigs, a density grid for whole crowns
  * tree growth by space colonisation, droop, elbows, pipe-model radii
  * trunk and limb meshing: swept tubes pulled onto one smooth-union surface so that forks have webs and collars
  * leaf cards: bent, twisted strips cut to the outline of their atlas cell
  * mesh and material helpers for Blender

Everything works in Blender space: metres, Z up, and is deterministic for a given seed.
"""
import os, sys, math, time

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("DK_WORK", "/tmp"), "numba"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

TAU = 2 * math.pi


def norm(v, axis=-1):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def perp(a):
    """A unit vector at right angles to each a."""
    a = np.asarray(a, float)
    h = np.where(np.abs(a[..., 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    return norm(np.cross(a, h))


def sphere_dirs(n):
    """Fibonacci sphere."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n; r = np.sqrt(1 - z * z); f = i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(f), r * np.sin(f), z], 1)


def catmull(P, step):
    """Dense Catmull-Rom curve through the rows of P (any width), resampled so that xyz advances about `step`."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1:]); C = np.vstack(out)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, :3], axis=0), axis=1))]
    n = max(2, int(round(s[-1] / step)) + 1)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, C[:, k]) for k in range(C.shape[1])], 1)


# ------------------------------------------------------------------------------------------------ fast tiling noise (2D)
@njit(cache=True, fastmath=True, inline="always")
def _h2(x, y, s):
    n = (x * 374761393 + y * 668265263 + s * 974711) & 0xffffffff; n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return n ^ (n >> 16)


@njit(cache=True, parallel=True, fastmath=True)
def _fbm2(X, Y, px, py, octaves, gain, seed):
    out = np.zeros(X.shape, np.float32)
    for r in prange(X.shape[0]):
        for c in range(X.shape[1]):
            a = 1.0; tot = 0.0; v = 0.0; f = 1
            for o in range(octaves):
                x = X[r, c] * f; y = Y[r, c] * f; ix = int(math.floor(x)); iy = int(math.floor(y)); fx = x - ix; fy = y - iy
                u = fx * fx * fx * (fx * (fx * 6 - 15) + 10); w = fy * fy * fy * (fy * (fy * 6 - 15) + 10); g = 0.0
                for j in range(2):
                    for i in range(2):
                        h = _h2((ix + i) % (px * f), (iy + j) % (py * f), seed + o * 17); t = (h & 1023) / 1023.0 * 6.2831853
                        g += (math.cos(t) * (fx - i) + math.sin(t) * (fy - j)) * (u if i else 1 - u) * (w if j else 1 - w)
                v += a * g * 1.5; tot += a; a *= gain; f *= 2
            out[r, c] = v / tot
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _worley2(X, Y, px, py, jitter, seed):
    F1 = np.empty(X.shape, np.float32); F2 = np.empty(X.shape, np.float32); ID = np.empty(X.shape, np.float32)
    for r in prange(X.shape[0]):
        for c in range(X.shape[1]):
            x = X[r, c]; y = Y[r, c]; ix = int(math.floor(x)); iy = int(math.floor(y)); a = 9.0; b = 9.0; k = 0
            for j in range(-1, 2):
                for i in range(-1, 2):
                    h = _h2((ix + i) % px, (iy + j) % py, seed); ox = ix + i + 0.5 + ((h & 1023) / 1023.0 - 0.5) * jitter; oy = iy + j + 0.5 + (((h >> 10) & 1023) / 1023.0 - 0.5) * jitter
                    d = math.sqrt((ox - x) ** 2 + (oy - y) ** 2)
                    if d < a:
                        b = a; a = d; k = h
                    elif d < b:
                        b = d
            F1[r, c] = a; F2[r, c] = b; ID[r, c] = ((k >> 20) & 1023) / 1023.0
    return F1, F2, ID


def fbm(w, h, cx, cy, octaves=4, gain=0.5, seed=0, warp=None):
    """Seamless gradient noise on a w x h image with cx x cy base cells, about -1..1.  warp = (dx, dy) in cells."""
    X, Y = np.meshgrid((np.arange(w) + 0.5) / w * cx, (np.arange(h) + 0.5) / h * cy)
    if warp is not None:
        X = X + warp[0]; Y = Y + warp[1]
    return _fbm2(X.astype(np.float64), Y.astype(np.float64), cx, cy, octaves, gain, seed)


def worley(w, h, cx, cy, seed=0, warp=None, jitter=1.0):
    X, Y = np.meshgrid((np.arange(w) + 0.5) / w * cx, (np.arange(h) + 0.5) / h * cy)
    if warp is not None:
        X = X + warp[0]; Y = Y + warp[1]
    return _worley2(X.astype(np.float64), Y.astype(np.float64), cx, cy, jitter, seed)


# ------------------------------------------------------------------------------------------------ rasteriser
@njit(cache=True, parallel=True, fastmath=True)
def raster_ortho(V, T, W, H, x0, y0, sx, sy, nb=8):
    """Looks down -z (viewer at +z). Pixel x = (vx-x0)*sx, y = (y0-vy)*sy (y0 = top edge).
    Returns triangle id, two barycentrics, and how many surfaces each sample goes through."""
    tid = np.full((H, W), -1, np.int32); zb = np.full((H, W), -1e9, np.float32)
    b1 = np.zeros((H, W), np.float32); b2 = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.uint8)
    for band in prange(nb):
        yb0 = band * H // nb; yb1 = (band + 1) * H // nb
        for t in range(T.shape[0]):
            a, b, c = T[t, 0], T[t, 1], T[t, 2]
            ax = (V[a, 0] - x0) * sx; ay = (y0 - V[a, 1]) * sy
            bx = (V[b, 0] - x0) * sx; by = (y0 - V[b, 1]) * sy
            cx = (V[c, 0] - x0) * sx; cy = (y0 - V[c, 1]) * sy
            ymin = max(yb0, int(math.floor(min(ay, by, cy) - 0.5))); ymax = min(yb1 - 1, int(math.ceil(max(ay, by, cy) - 0.5)))
            if ymin > ymax:
                continue
            xmin = max(0, int(math.floor(min(ax, bx, cx) - 0.5))); xmax = min(W - 1, int(math.ceil(max(ax, bx, cx) - 0.5)))
            if xmin > xmax:
                continue
            det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(det) < 1e-9:
                continue
            inv = 1.0 / det
            za, zb_, zc = V[a, 2], V[b, 2], V[c, 2]
            for y in range(ymin, ymax + 1):
                py = y + 0.5 - ay
                for x in range(xmin, xmax + 1):
                    px = x + 0.5 - ax
                    u = (px * (cy - ay) - (cx - ax) * py) * inv
                    v = ((bx - ax) * py - px * (by - ay)) * inv
                    if u < 0 or v < 0 or u + v > 1:
                        continue
                    if cnt[y, x] < 255:
                        cnt[y, x] += 1
                    z = za + (zb_ - za) * u + (zc - za) * v
                    if z > zb[y, x]:
                        zb[y, x] = z; tid[y, x] = t; b1[y, x] = u; b2[y, x] = v
    return tid, b1, b2, zb, cnt


@njit(cache=True, fastmath=True)
def _depth_from(V, T, R, res, cx, cy, cz, rad):
    """Depth map (largest = nearest to the viewer) of the mesh seen along -R[2]."""
    n = V.shape[0]
    P = np.empty((n, 3), np.float32)
    s = res / (2 * rad)
    for i in range(n):
        x, y, z = V[i, 0] - cx, V[i, 1] - cy, V[i, 2] - cz
        P[i, 0] = (R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + rad) * s
        P[i, 1] = (R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + rad) * s
        P[i, 2] = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
    D = np.full((res, res), -1e9, np.float32)
    for t in range(T.shape[0]):
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        ax, ay, bx, by, cx_, cy_ = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        det = (bx - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay)
        if abs(det) < 1e-9:
            continue
        inv = 1.0 / det
        x0 = max(0, int(min(ax, bx, cx_) - 0.5)); x1 = min(res - 1, int(max(ax, bx, cx_) + 0.5))
        y0 = max(0, int(min(ay, by, cy_) - 0.5)); y1 = min(res - 1, int(max(ay, by, cy_) + 0.5))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5 - ax, y + 0.5 - ay
                u = (px * (cy_ - ay) - (cx_ - ax) * py) * inv; v = ((bx - ax) * py - px * (by - ay)) * inv
                if u < -1e-4 or v < -1e-4 or u + v > 1.0001:
                    continue
                z = P[a, 2] + (P[b, 2] - P[a, 2]) * u + (P[c, 2] - P[a, 2]) * v
                if z > D[y, x]:
                    D[y, x] = z
    return D


@njit(cache=True, parallel=True, fastmath=True)
def ambient(V, T, P, N, dirs, res, bias, c, rad):
    """Cosine-weighted visibility of points P (normals N) against the mesh, from one depth map per direction."""
    nd = dirs.shape[0]; n = P.shape[0]
    nthr = 8
    acc = np.zeros((nthr, n), np.float32); wgt = np.zeros((nthr, n), np.float32)
    for k in prange(nthr):
        for i in range(k, nd, nthr):
            d = dirs[i]
            hx, hy, hz = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)
            ux, uy, uz = hy * d[2] - hz * d[1], hz * d[0] - hx * d[2], hx * d[1] - hy * d[0]
            l = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz); ux *= l; uy *= l; uz *= l
            vx, vy, vz = d[1] * uz - d[2] * uy, d[2] * ux - d[0] * uz, d[0] * uy - d[1] * ux
            R = np.empty((3, 3), np.float32)
            R[0, 0] = ux; R[0, 1] = uy; R[0, 2] = uz; R[1, 0] = vx; R[1, 1] = vy; R[1, 2] = vz; R[2, 0] = d[0]; R[2, 1] = d[1]; R[2, 2] = d[2]
            D = _depth_from(V, T, R, res, c[0], c[1], c[2], rad)
            s = res / (2 * rad)
            for j in range(n):
                w = N[j, 0] * d[0] + N[j, 1] * d[1] + N[j, 2] * d[2]
                if w <= 0.02:
                    continue
                x, y, z = P[j, 0] - c[0], P[j, 1] - c[1], P[j, 2] - c[2]
                px = int((R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + rad) * s); py = int((R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + rad) * s)
                wgt[k, j] += w
                if px < 0 or py < 0 or px >= res or py >= res:
                    acc[k, j] += w; continue
                if D[py, px] <= R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + bias:
                    acc[k, j] += w
    out = np.ones(n, np.float32)
    for j in prange(n):
        a = 0.0; w = 0.0
        for k in range(nthr):
            a += acc[k, j]; w += wgt[k, j]
        if w > 0:
            out[j] = a / w
    return out


@njit(cache=True, parallel=True, fastmath=True)
def grid_visibility(G, org, cell, P, N, dirs, wrap, step, tmax):
    """Mean transmittance from P through a density grid (extinction per metre), weighted by a wrapped cosine about N.
    Smooth, cheap occlusion for a whole crown."""
    nx, ny, nz = G.shape
    out = np.zeros(P.shape[0], np.float32)
    for j in prange(P.shape[0]):
        a = 0.0; ws = 0.0
        for i in range(dirs.shape[0]):
            d0, d1, d2 = dirs[i, 0], dirs[i, 1], dirs[i, 2]
            w = (N[j, 0] * d0 + N[j, 1] * d1 + N[j, 2] * d2 + wrap) / (1 + wrap)
            if w <= 0:
                continue
            od = 0.0; t = step * 0.7
            while t < tmax:
                x = (P[j, 0] + d0 * t - org[0]) / cell - 0.5; y = (P[j, 1] + d1 * t - org[1]) / cell - 0.5; z = (P[j, 2] + d2 * t - org[2]) / cell - 0.5
                ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
                if ix < 0 or iy < 0 or iz < 0 or ix >= nx - 1 or iy >= ny - 1 or iz >= nz - 1:
                    break
                fx, fy, fz = x - ix, y - iy, z - iz
                g = ((G[ix, iy, iz] * (1 - fz) + G[ix, iy, iz + 1] * fz) * (1 - fy) + (G[ix, iy + 1, iz] * (1 - fz) + G[ix, iy + 1, iz + 1] * fz) * fy) * (1 - fx) \
                    + ((G[ix + 1, iy, iz] * (1 - fz) + G[ix + 1, iy, iz + 1] * fz) * (1 - fy) + (G[ix + 1, iy + 1, iz] * (1 - fz) + G[ix + 1, iy + 1, iz + 1] * fz) * fy) * fx
                od += g * step
                if od > 6:
                    break
                t += step
            a += w * math.exp(-od); ws += w
        out[j] = a / max(ws, 1e-6)
    return out


# ------------------------------------------------------------------------------------------------ source geometry
A_RGB, A_ROUGH, A_TRANS, A_S, A_T, A_KIND, A_RND, NATTR = slice(0, 3), 3, 4, 5, 6, 7, 8, 9
STEM, LEAF, FRUIT, CORD = 0, 1, 2, 3


class Soup:
    """Triangle soup with shading attributes per vertex: what a twig is modelled as before it is baked."""

    def __init__(self):
        self.v, self.t, self.a, self.n = [], [], [], 0

    def add(self, V, T, A):
        self.v.append(np.asarray(V, np.float32)); self.t.append(np.asarray(T, np.int32) + self.n)
        self.a.append(np.asarray(A, np.float32)); self.n += len(V)

    def merge(self, other, M=None, offset=(0, 0, 0)):
        V, T, A = other.arrays()
        if M is not None:
            V = V @ np.asarray(M, np.float32).T
        self.add(V + np.asarray(offset, np.float32), T, A)

    def arrays(self):
        return np.concatenate(self.v), np.concatenate(self.t), np.concatenate(self.a)


def attrs(n, rgb, rough, trans, s, t, kind, rnd):
    A = np.zeros((n, NATTR), np.float32)
    A[:, A_RGB] = rgb; A[:, A_ROUGH] = rough; A[:, A_TRANS] = trans; A[:, A_S] = s; A[:, A_T] = t; A[:, A_KIND] = kind; A[:, A_RND] = rnd
    return A


def frames(P):
    """Parallel-transported (tangent, u, w) along a polyline."""
    P = np.asarray(P, float); n = len(P)
    t = np.empty_like(P); t[1:-1] = P[2:] - P[:-2]; t[0] = P[1] - P[0]; t[-1] = P[-1] - P[-2]; t = norm(t)
    u = np.empty_like(P); u[0] = perp(t[0])
    for i in range(1, n):
        v = u[i - 1] - t[i] * (u[i - 1] @ t[i])
        l = np.linalg.norm(v); u[i] = v / l if l > 1e-6 else perp(t[i])
    return t, u, np.cross(t, u)


def tube(P, R, sides, cap=False):
    """Swept tube. Returns verts, tris, (along 0..1, around 0..1) per vertex; the seam column is doubled."""
    P = np.asarray(P, float); R = np.broadcast_to(np.asarray(R, float), (len(P),))
    t, u, w = frames(P); k = sides + 1
    a = np.arange(k) / sides * TAU
    V = P[:, None] + (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None]) * R[:, None, None]
    i = np.arange(len(P) - 1)[:, None] * k + np.arange(sides)[None]
    q = np.stack([i, i + 1, i + k + 1, i + k], -1).reshape(-1, 4)
    T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = s / max(s[-1], 1e-9)
    st = np.stack([np.repeat(s, k), np.tile(np.arange(k) / sides, len(P))], 1)
    V = V.reshape(-1, 3)
    if cap:
        c = len(V); V = np.vstack([V, P[-1:]]); st = np.vstack([st, [[1, 0.5]]]); b = (len(P) - 1) * k
        T = np.vstack([T, [[b + j, b + j + 1, c] for j in range(sides)]])
    return V, T, st


def vertex_normals(V, T):
    V = np.asarray(V, float)
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, T[:, k], f)
    return norm(n)


# ------------------------------------------------------------------------------------------------ growth
def grow(nodes, parent, points, step=0.16, reach=2.6, kill=0.36, tropism=(0, 0, 0.0), wander=0.12, seed=0, max_iter=400, limit=60000):
    """Space colonisation (Runions et al. 2007). `nodes`, `parent` is the skeleton built so far (the hand-placed limbs);
    `points` are the places leaves want to be. Returns the finished skeleton."""
    rng = np.random.default_rng(seed)
    X = np.empty((limit, 3)); par = np.full(limit, -1, np.int64); n = len(nodes)
    X[:n] = nodes; par[:n] = parent
    P = np.asarray(points, float); alive = np.ones(len(P), bool)
    d, near = cKDTree(X[:n]).query(P); trop = np.asarray(tropism, float)
    last = {}
    stuck = 0
    for it in range(max_iter):
        alive &= d > kill
        act = np.nonzero(alive & (d < reach))[0]
        if len(act) == 0:
            if alive.any() and stuck < 40:
                reach *= 1.25; stuck += 1; continue
            break
        dirs = norm(P[act] - X[near[act]])
        acc = np.zeros((n, 3)); np.add.at(acc, near[act], dirs)
        src = np.unique(near[act])
        g = norm(acc[src]) + trop + rng.normal(size=(len(src), 3)) * wander
        new = X[src] + norm(g) * step
        keep = []
        for q, s in zip(new, src):                      # do not regrow the same shoot when two points pull it back and forth
            kids = last.setdefault(int(s), [])
            if any(np.dot(q - k, q - k) < (0.35 * step) ** 2 for k in kids) or len(kids) > 3:
                keep.append(False)
            else:
                kids.append(q); keep.append(True)
        keep = np.array(keep)
        if not keep.any():
            for s in src:                               # unreachable from here: give up on the points that keep pulling on it
                alive[(near == s) & alive & (d < reach)] = False
            continue
        new, src = new[keep], src[keep]; m = len(new)
        X[n:n + m] = new; par[n:n + m] = src
        dn, jn = cKDTree(new).query(P)
        better = dn < d; d = np.where(better, dn, d); near = np.where(better, jn + n, near); n += m
        if n > limit - 4000:
            break
    return X[:n].copy(), par[:n].copy()


def children_of(par):
    ch = [[] for _ in par]
    for i, p in enumerate(par):
        if p >= 0:
            ch[p].append(i)
    return ch


def order_topdown(par):
    ch = children_of(par); out = []; st = [i for i, p in enumerate(par) if p < 0]
    while st:
        i = st.pop(); out.append(i); st.extend(ch[i])
    return np.array(out), ch


def pipe_radii(X, par, tip_r, trunk_r, trunk_node=0, dead=0.012):
    """r^e = sum of child r^e (da Vinci / pipe model), e solved so the tips have tip_r and the trunk trunk_r."""
    order, ch = order_topdown(par); up = order[::-1]
    seg = np.r_[0, 0]
    L = np.zeros(len(X)); p = par.copy(); has = p >= 0; L[has] = np.linalg.norm(X[has] - X[p[has]], axis=1)

    def solve(e):
        a = np.zeros(len(X))
        for i in up:
            if not ch[i]:
                a[i] = tip_r ** e
            a[i] += L[i] * dead * tip_r ** (e - 1)
            if par[i] >= 0:
                a[par[i]] += a[i]
        return a ** (1 / e)
    lo, hi = 1.05, 4.0
    for _ in range(22):
        e = 0.5 * (lo + hi); r = solve(e)
        if r[trunk_node] > trunk_r:
            lo = e
        else:
            hi = e
    r = solve(e)
    r = r * trunk_r / r[trunk_node] * smoothstep(0, 1, 1) if False else r
    for _ in range(3):                                  # even out the steps at small forks
        rr = r.copy()
        for i in up:
            if par[i] >= 0 and ch[i]:
                big = max(ch[i], key=lambda k: r[k])
                rr[i] = 0.5 * r[i] + 0.25 * (r[par[i]] if r[par[i]] < 1.8 * r[i] else r[i]) + 0.25 * max(r[big], 0.55 * r[i])
        r = np.maximum(rr, tip_r * 0.8)
    return r, e, order, ch


def chains(par, r, ch):
    """Split the skeleton into runs that follow the thickest child. Each later run starts on its parent's axis."""
    out = []; st = [(i, None) for i, p in enumerate(par) if p < 0]
    while st:
        i, base = st.pop(); run = ([base] if base is not None else []) + [i]
        while ch[i]:
            k = max(ch[i], key=lambda q: r[q])
            st.extend((q, i) for q in ch[i] if q != k)
            i = k; run.append(i)
        out.append(np.array(run))
    return out


def droop_and_elbow(X, par, r, order, ch, droop=0.5, elbow=0.35, jitter=0.05, seed=0, stiff=0.05, guide=None):
    """Bend thin limbs down, make main limbs step sideways where a side limb leaves, add small kinks. Keeps lengths."""
    rng = np.random.default_rng(seed)
    Y = X.copy(); n = len(X)
    J = rng.normal(size=(n, 3))
    turn = np.zeros((n, 3))
    for i in order:
        p = par[i]
        if p < 0:
            continue
        d = X[i] - X[p]; L = np.linalg.norm(d) + 1e-9; d = d / L
        k = droop * stiff / (stiff + r[i]) * math.sqrt(max(0.0, 1 - d[2] * d[2]))
        d = d + np.array([0, 0, -k]) + turn[p]
        sib = [c for c in ch[p] if c != i]
        t = turn[p] * 0.55                              # the deflection dies out along the limb, so it reads as an elbow
        if sib:
            s = max(sib, key=lambda q: r[q]); ds = norm(X[s] - X[p])
            w = r[s] ** 2 / (r[s] ** 2 + r[i] ** 2)
            side = ds - d * (ds @ d)
            t = t - side * elbow * w
            d = d - side * elbow * w
        j = jitter * (0.4 + 0.6 * stiff / (stiff + r[i]))
        d = d + J[i] * j
        turn[i] = t
        Y[i] = Y[p] + norm(d) * L
    return Y


# ------------------------------------------------------------------------------------------------ limbs as one smooth surface
@njit(cache=True, fastmath=True)
def _chain_dist(px, py, pz, SA, SB, RA, RB, a, b):
    """Distance to one tapered chain (segments a..b) and its radius there."""
    best = 1e9; rad = 0.0
    for s in range(a, b):
        bx, by, bz = SB[s, 0] - SA[s, 0], SB[s, 1] - SA[s, 1], SB[s, 2] - SA[s, 2]; qx, qy, qz = px - SA[s, 0], py - SA[s, 1], pz - SA[s, 2]
        t = min(max((qx * bx + qy * by + qz * bz) / max(bx * bx + by * by + bz * bz, 1e-12), 0.0), 1.0); rr = RA[s] + (RB[s] - RA[s]) * t
        dx, dy, dz = qx - bx * t, qy - by * t, qz - bz * t; d = math.sqrt(dx * dx + dy * dy + dz * dz) - rr
        if d < best:
            best = d; rad = rr
    return best, rad


@njit(cache=True, parallel=True, fastmath=True)
def nearest_on_mesh(P, V, N, T):
    """Closest point on a triangle mesh, its smooth normal there and the signed distance (negative = inside)."""
    n = P.shape[0]; C = np.zeros((n, 3)); M = np.zeros((n, 3)); S = np.zeros(n)
    for i in prange(n):
        best = 1e18; ti = 0; bu = 0.0; bv = 0.0
        for t in range(T.shape[0]):
            a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
            e0x, e0y, e0z = b[0] - a[0], b[1] - a[1], b[2] - a[2]; e1x, e1y, e1z = c[0] - a[0], c[1] - a[1], c[2] - a[2]; px, py, pz = P[i, 0] - a[0], P[i, 1] - a[1], P[i, 2] - a[2]
            d00 = e0x * e0x + e0y * e0y + e0z * e0z; d01 = e0x * e1x + e0y * e1y + e0z * e1z; d11 = e1x * e1x + e1y * e1y + e1z * e1z; d20 = px * e0x + py * e0y + pz * e0z; d21 = px * e1x + py * e1y + pz * e1z
            den = d00 * d11 - d01 * d01
            if den < 1e-16:
                continue
            u = (d11 * d20 - d01 * d21) / den; v = (d00 * d21 - d01 * d20) / den
            if u < 0 or v < 0 or u + v > 1:             # the closest point lies on an edge
                q = 1e18; u0 = u; v0 = v
                for e in range(3):
                    if e == 0:
                        w = min(max(d20 / d00, 0.0), 1.0); uu = w; vv = 0.0
                    elif e == 1:
                        w = min(max(d21 / d11, 0.0), 1.0); uu = 0.0; vv = w
                    else:
                        w = min(max((d21 - d20 + d00 - d01) / max(d00 - 2 * d01 + d11, 1e-16), 0.0), 1.0); uu = 1 - w; vv = w
                    dx, dy, dz = px - e0x * uu - e1x * vv, py - e0y * uu - e1y * vv, pz - e0z * uu - e1z * vv; r = dx * dx + dy * dy + dz * dz
                    if r < q:
                        q = r; u0 = uu; v0 = vv
                u = u0; v = v0
            dx, dy, dz = px - e0x * u - e1x * v, py - e0y * u - e1y * v, pz - e0z * u - e1z * v; r = dx * dx + dy * dy + dz * dz
            if r < best:
                best = r; ti = t; bu = u; bv = v
        a, b, c = T[ti]; l = 0.0
        for k in range(3):
            C[i, k] = V[a, k] * (1 - bu - bv) + V[b, k] * bu + V[c, k] * bv; M[i, k] = N[a, k] * (1 - bu - bv) + N[b, k] * bu + N[c, k] * bv; l += M[i, k] ** 2
        l = math.sqrt(max(l, 1e-12)); s = 0.0
        for k in range(3):
            M[i, k] /= l; s += (P[i, k] - C[i, k]) * M[i, k]
        S[i] = math.sqrt(best) if s >= 0 else -math.sqrt(best)
    return C, M, S


def weld(P, D, R0, mesh, kf):
    """Forks.  P are limb vertices with outward directions D and limb radii R0, mesh = (V, N, T) of the parent as it was built.
    Above the fork line the limb widens like a branch collar; below it the skin does not dive into the wood but spreads over the
    parent's bark and slips under it at a shallow angle, taking over its shading normal, so that neither a step nor a crease shows.
    Returns the points, how far each is into the fork (0..1) and the normals to use there."""
    V, N, T = mesh; k = np.maximum(kf * R0, 1e-6)[:, None]; C, n, d = nearest_on_mesh(P, V, N, T); u = d[:, None] / k; t = np.maximum(-u, 0)
    h = 1 - np.minimum(np.abs(u), 1); al = 0.5 * h
    def swell(D, n):
        G = (1 - al) * D + al * n; g2 = np.maximum((G * G).sum(-1, keepdims=True), 0.35); return G * 0.25 * k * h * h / g2, norm(G)
    m, g = swell(D, n); Q = np.where(u < 1, P + m, P); nor = np.where(u < 1, g, D); web = np.where(u < 0, 1.0, h * h * (3 - 2 * h)) * (k > 1e-4)
    i = np.nonzero((t[:, 0] > 0) & (t[:, 0] < 1.05) & (k[:, 0] > 1e-4))[0]
    if len(i):
        Dt = D[i] - (D[i] * n[i]).sum(-1, keepdims=True) * n[i]; C1, n1, _ = nearest_on_mesh(C[i] + Dt * np.minimum(t[i], 0.6) * k[i], V, N, T)
        G = (1 - al[i]) * n1 + al[i] * D[i]; m = G * 0.25 * k[i] * h[i] ** 2 / np.maximum((G * G).sum(-1, keepdims=True), 0.35); f = 1 - smoothstep(0.5, 1.0, t[i])
        Q[i] = P[i] * (1 - f) + (C1 + m - n1 * (0.003 + 0.16 * k[i] * t[i])) * f; w = smoothstep(0, 0.5, t[i]); nor[i] = norm(norm(G) * (1 - w) + n1 * w)
    return Q, web[:, 0], nor


@njit(cache=True, parallel=True, fastmath=True)
def chain_distance(P, chain, SA, SB, RA, RB, cs):
    out = np.zeros(P.shape[0])
    for i in prange(P.shape[0]):
        out[i] = _chain_dist(P[i, 0], P[i, 1], P[i, 2], SA, SB, RA, RB, cs[chain[i]], cs[chain[i] + 1])[0]
    return out


@njit(cache=True, parallel=True, fastmath=True)
def through(G, org, cell, P, d, step, tmax):
    """Share of light that crosses the crown from far away along d (pointing toward the light) to each point."""
    n = len(P); out = np.empty(n); sx, sy, sz = G.shape
    for i in prange(n):
        t = 0.12; a = 0.0
        while t < tmax:
            x = (P[i, 0] + d[0] * t - org[0]) / cell; y = (P[i, 1] + d[1] * t - org[1]) / cell; z = (P[i, 2] + d[2] * t - org[2]) / cell
            if x < 0 or y < 0 or z < 0 or x >= sx or y >= sy or z >= sz:
                break
            a += G[int(x), int(y), int(z)] * step; t += step
        out[i] = math.exp(-a)
    return out
