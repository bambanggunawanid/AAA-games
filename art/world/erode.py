"""Erosion kernels (numba).

`evolve` is a landscape evolution model: rivers cut with drainage area and slope (implicit stream power), hillslopes creep
downhill and turn unstable near a critical slope, and a slow uplift holds the large shape at the drawn target.  It gives
branching V-shaped gullies with rounded shoulders between them.  `droplets` then adds the small rills and fans on the fine
grid, `thermal` lets anything too steep slide.
"""
from __future__ import annotations
import math
import numpy as np
import numba as nb
from scipy.ndimage import gaussian_filter

_DX = np.array([1, 1, 0, -1, -1, -1, 0, 1]); _DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])
_DD = np.array([1, math.sqrt(2)] * 4)


@nb.njit(cache=True)
def _push(hk, hi, n, k, i):
    hk[n] = k; hi[n] = i; c = n
    while c > 0:
        p = (c - 1) >> 1
        if hk[p] <= hk[c]: break
        hk[p], hk[c] = hk[c], hk[p]; hi[p], hi[c] = hi[c], hi[p]; c = p
    return n + 1


@nb.njit(cache=True)
def _pop(hk, hi, n):
    k, i = hk[0], hi[0]; n -= 1
    hk[0] = hk[n]; hi[0] = hi[n]; c = 0
    while True:
        l = 2 * c + 1
        if l >= n: break
        if l + 1 < n and hk[l + 1] < hk[l]: l += 1
        if hk[c] <= hk[l]: break
        hk[l], hk[c] = hk[c], hk[l]; hi[l], hi[c] = hi[c], hi[l]; c = l
    return k, i, n


@nb.njit(cache=True)
def route(h, base, cell, eps, seed):
    """Fills pits from the base cells inwards.  Returns filled height, receiver, distance to it, and an order in which every
    receiver comes before the cells that drain into it.  Receivers are drawn at random in proportion to slope, which
    keeps the valleys from locking onto the eight grid directions."""
    H, W = h.shape; n = H * W
    f = h.copy().ravel(); done = np.zeros(n, np.uint8); order = np.empty(n, np.int32); rec = np.arange(n).astype(np.int32); dist = np.full(n, cell)
    hk = np.empty(n + 8); hi = np.empty(n + 8, np.int64); m = 0; b = base.ravel(); np.random.seed(seed)
    for i in range(n):
        if b[i]: m = _push(hk, hi, m, f[i], i); done[i] = 1
    q = 0
    while m > 0:
        k, i, m = _pop(hk, hi, m); order[q] = i; q += 1
        y, x = divmod(i, W)
        if not b[i]:                                          # all lower neighbours are popped by now
            tot = 0.0; pick = -1; pd = cell
            for a in range(8):
                xx, yy = x + _DX[a], y + _DY[a]
                if xx < 0 or yy < 0 or xx >= W or yy >= H: continue
                j = yy * W + xx
                if done[j] == 2:
                    s = (f[i] - f[j]) / _DD[a]
                    if s > 0:
                        w = s ** 3; tot += w
                        if np.random.random() * tot < w: pick = j; pd = cell * _DD[a]
            if pick >= 0: rec[i] = pick; dist[i] = pd
        done[i] = 2
        for a in range(8):
            xx, yy = x + _DX[a], y + _DY[a]
            if xx < 0 or yy < 0 or xx >= W or yy >= H: continue
            j = yy * W + xx
            if done[j] == 0:
                done[j] = 1
                if f[j] <= f[i]: f[j] = f[i] + eps * _DD[a]
                m = _push(hk, hi, m, f[j], j)
    return f, rec, dist, order


@nb.njit(cache=True)
def incise(f, rec, dist, order, base, K, m, area0):
    n = f.size; A = area0.copy().ravel(); b = base.ravel(); k = K.ravel()
    for q in range(n - 1, -1, -1):
        i = order[q]
        if rec[i] != i: A[rec[i]] += A[i]
    for q in range(n):
        i = order[q]; r = rec[i]
        if b[i] or r == i: continue
        c = k[i] * A[i] ** m / dist[i]
        if f[r] < f[i]: f[i] = (f[i] + c * f[r]) / (1 + c)
    return A


@nb.njit(parallel=True, cache=True)
def creep(h, base, D, cell, Sc, steps):
    """Slope-dependent creep, explicit, flux grows without limit towards the critical slope Sc."""
    H, W = h.shape; a = h.copy(); b = h.copy(); c2 = cell * cell
    for _ in range(steps):
        for y in nb.prange(H):
            for x in range(W):
                if base[y, x]: b[y, x] = a[y, x]; continue
                s = 0.0; r = min(D[y, x], 0.08 * c2)
                for k in range(0, 8, 2):
                    xx = min(max(x + _DX[k], 0), W - 1); yy = min(max(y + _DY[k], 0), H - 1)
                    d = a[yy, xx] - a[y, x]; g = min(abs(d) / cell / Sc, 0.74)
                    s += d / (1 - g * g)
                b[y, x] = a[y, x] + r * s / c2
        a, b = b, a
    return a


def evolve(h, target, base, cell, iters, K, D=30.0, Sc=0.8, m=0.45, sigma=140.0, hold=0.5, seed=0, area0=None, pin=None):
    """iters steps of routing, incision, creep and restoring uplift.  D is m2 per step, K scales the cutting,
    pin 0..1 per cell pulls straight to the target (used along the road)."""
    h = h.astype(float).copy(); K = np.broadcast_to(np.asarray(K, float), h.shape).copy(); D = np.broadcast_to(np.asarray(D, float), h.shape).copy()
    area0 = np.full(h.shape, cell * cell) if area0 is None else area0
    sub = max(1, int(np.ceil(np.percentile(D, 99.5) / (cell * cell) / 0.065)))       # well inside the stable step, or a checkerboard grows on steep ground
    land = ~base; A = None
    norm = np.maximum(gaussian_filter(land.astype(float), sigma / cell, truncate=2.5), 1e-3)
    ref = gaussian_filter(np.where(land, target, 0), sigma / cell, truncate=2.5) / norm
    for it in range(iters):
        f, rec, dist, order = route(h, base, cell, 1e-3 * cell, seed * 1000 + it)
        A = incise(f, rec, dist, order, base, K, m, area0)
        h = creep(f.reshape(h.shape), base, D / sub, cell, Sc, sub)
        mean = gaussian_filter(np.where(land, h, 0), sigma / cell, truncate=2.5) / norm
        h = np.where(land, h + hold * (ref - mean), h)
        if pin is not None: h = np.where(land, h + pin * (target - h), h)
    return h, A.reshape(h.shape)


@nb.njit(cache=True)
def droplets(h, hard, count, seed, life=70, inertia=0.12, capacity=5.0, min_slope=0.004, erode=0.32, deposit=0.22, evap=0.018, cell=2.0, limit=2.2):
    """Classic particle erosion.  `hard` 0..1 resists.  The change is limited so the drawn shapes survive."""
    H, W = h.shape; np.random.seed(seed); h0 = h.copy()
    r = 2; off = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = math.hypot(dx, dy)
            if d < r + 0.5: off.append((dy, dx, r + 0.5 - d))
    ws = sum([o[2] for o in off])
    for _ in range(count):
        x = np.random.random() * (W - 8) + 3; y = np.random.random() * (H - 8) + 3
        dx = dy = 0.0; v = 1.0; water = 1.0; sed = 0.0
        for _ in range(life):
            i, j = int(x), int(y); fx, fy = x - i, y - j
            a, b, c, d = h[j, i], h[j, i + 1], h[j + 1, i], h[j + 1, i + 1]
            gx = ((b - a) * (1 - fy) + (d - c) * fy); gy = ((c - a) * (1 - fx) + (d - b) * fx)
            z0 = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
            dx = dx * inertia - gx * (1 - inertia); dy = dy * inertia - gy * (1 - inertia); l = math.hypot(dx, dy)
            if l < 1e-9: break
            dx /= l; dy /= l; x += dx; y += dy
            if x < 3 or y < 3 or x > W - 5 or y > H - 5: break
            ii, jj = int(x), int(y); gx2, gy2 = x - ii, y - jj
            z1 = (h[jj, ii] * (1 - gx2) + h[jj, ii + 1] * gx2) * (1 - gy2) + (h[jj + 1, ii] * (1 - gx2) + h[jj + 1, ii + 1] * gx2) * gy2
            if z1 < 0.3: break
            dz = z1 - z0; cap = max(-dz / cell, min_slope) * v * water * capacity
            if sed > cap or dz > 0:
                q = min(dz, sed) if dz > 0 else (sed - cap) * deposit
                sed -= q
                h[j, i] += q * (1 - fx) * (1 - fy); h[j, i + 1] += q * fx * (1 - fy); h[j + 1, i] += q * (1 - fx) * fy; h[j + 1, i + 1] += q * fx * fy
            else:
                q = min((cap - sed) * erode * (1 - hard[j, i]), -dz)
                for oy, ox, w in off:
                    yy, xx = j + oy, i + ox; e = q * w / ws
                    if h0[yy, xx] - h[yy, xx] < limit: h[yy, xx] -= e; sed += e
            v = math.sqrt(max(0.01, v * v - dz * 0.6)); water *= 1 - evap
    return h


@nb.njit(parallel=True, cache=True)
def thermal(h, talus, fixed, cell, iters, rate=0.22):
    """Material on slopes steeper than `talus` (per texel, rise over run) moves to the lower neighbours."""
    H, W = h.shape; a = h.copy(); d = np.empty_like(h)
    for _ in range(iters):
        for y in nb.prange(H):
            for x in range(W):
                s = 0.0
                for k in range(8):
                    xx = x + _DX[k]; yy = y + _DY[k]
                    if xx < 0 or yy < 0 or xx >= W or yy >= H: continue
                    lim = 0.5 * (talus[y, x] + talus[yy, xx]) * cell * _DD[k]; e = a[yy, xx] - a[y, x]
                    if e > lim: s += (e - lim)
                    elif e < -lim: s += (e + lim)
                d[y, x] = 0.0 if fixed[y, x] else s * rate * 0.25
        for y in nb.prange(H):
            for x in range(W): a[y, x] += d[y, x]
    return a
