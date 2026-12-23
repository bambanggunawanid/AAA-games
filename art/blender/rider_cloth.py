"""Garments sewn from flat patterns and draped with a small XPBD cloth solver.

A pattern is a set of panels, each a closed outline in metres on the flat cloth (x across the grain, y along it).  Panels are
sampled with near-equilateral triangles, sewn along named edges and simulated around the moving body.  Because the flat
pattern is both the rest shape and the UV space, the weave, the print and the stitching follow the cloth without distortion,
and every LOD can be resampled from the draped surface at the same pattern coordinates.
"""
from __future__ import annotations
import math
import numpy as np
import numba as nb
from scipy.spatial import Delaunay, cKDTree
from rider_lib import Surface, vertex_normals, edges_of, log, timer


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


# ------------------------------------------------------------------------------------------------ curves
def polyline_length(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def resample(p, n):
    """n+1 points at equal arc length."""
    p = np.asarray(p, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)


def bezier(*c, n=48):
    c = np.asarray(c, float); t = np.linspace(0, 1, n + 1)[:, None]; q = [np.repeat(x[None], n + 1, 0) for x in c]
    while len(q) > 1:
        q = [(1 - t) * a + t * b for a, b in zip(q[:-1], q[1:])]
    return q[0]


def spline(points, n=24):
    """Centripetal Catmull-Rom through the points."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        t0 = 0; t1 = t0 + max(np.linalg.norm(b - a), 1e-9) ** .5; t2 = t1 + max(np.linalg.norm(c - b), 1e-9) ** .5; t3 = t2 + max(np.linalg.norm(d - c), 1e-9) ** .5
        t = np.linspace(t1, t2, n, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b; A2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        A3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2; B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out.append(p[-2][None])
    return np.vstack(out)


@nb.njit(cache=True)
def inside_polygon(P, poly):
    out = np.zeros(len(P), np.bool_); n = len(poly)
    for q in range(len(P)):
        x, y = P[q, 0], P[q, 1]; c = False; j = n - 1
        for i in range(n):
            if (poly[i, 1] > y) != (poly[j, 1] > y) and x < (poly[j, 0] - poly[i, 0]) * (y - poly[i, 1]) / (poly[j, 1] - poly[i, 1]) + poly[i, 0]:
                c = not c
            j = i
        out[q] = c
    return out


def dist_to_polyline(P, poly):
    """Distance from points to an open polyline and the arc-length parameter of the closest point."""
    a, b = poly[:-1], poly[1:]; ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-18); s0 = np.r_[0, np.cumsum(np.sqrt(L2))[:-1]]
    best = np.full(len(P), 1e9); arc = np.zeros(len(P))
    for i in range(len(a)):
        t = np.clip(((P - a[i]) @ ab[i]) / L2[i], 0, 1); d = np.linalg.norm(P - (a[i] + t[:, None] * ab[i]), axis=1)
        m = d < best; best[m] = d[m]; arc[m] = s0[i] + t[m] * math.sqrt(L2[i])
    return best, arc


# ------------------------------------------------------------------------------------------------ pattern
class Pattern:
    """panels: {name: [(edge_name, polyline), ...]} running counter-clockwise, each edge ending where the next begins.
    seams: [((panel, edge), (panel, edge), flip)], flip=True when the two edges run in opposite directions."""

    def __init__(self, panels, seams):
        self.panels, self.seams = panels, seams
        self.edge = {(p, e): np.asarray(c, float) for p, es in panels.items() for e, c in es}

    def outline(self, p):
        return np.vstack([c[:-1] for _, c in self.panels[p]])

    def sample(self, h, density=None, seed=1, relax=6):
        """Garment sampled with triangles of edge length h (metres). density(panel, points) -> factor on h (adaptive LODs)."""
        count = {}
        for p, es in self.panels.items():
            for e, c in es:
                c = np.asarray(c, float); f = 1.0 if density is None else float(np.mean(density(p, resample(c, 12))))
                count[(p, e)] = max(2, int(round(polyline_length(c) / (h * f))))
        for a, b, _ in self.seams:
            count[a] = count[b] = max(count[a], count[b])
        uv, tri, pan, off, eidx = [], [], [], 0, {}
        for ip, (p, es) in enumerate(self.panels.items()):
            bnd, start = [], 0
            for e, c in es:
                q = resample(c, count[(p, e)]); bnd.append(q[:-1]); eidx[(p, e)] = off + np.arange(start, start + count[(p, e)] + 1); start += count[(p, e)]
            bnd = np.vstack(bnd); n = len(bnd)
            for e, _ in es:
                i = eidx[(p, e)] - off; eidx[(p, e)] = off + np.where(i == n, 0, i)
            pts = self._fill(p, bnd, h, density, seed + ip)
            allp = np.vstack([bnd, pts])
            for _ in range(relax):                                      # Lloyd-like relaxation towards equilateral triangles
                T = self._tri(allp, bnd); e = edges_of(T); acc = np.zeros_like(allp); w = np.zeros(len(allp))
                np.add.at(acc, e[:, 0], allp[e[:, 1]]); np.add.at(acc, e[:, 1], allp[e[:, 0]]); np.add.at(w, e.ravel(), 1)
                q = acc / np.maximum(w, 1)[:, None]; allp[n:] += 0.6 * (q[n:] - allp[n:])
            T = self._tri(allp, bnd)
            uv.append(allp); tri.append(T + off); pan.append(np.full(len(allp), ip)); off += len(allp)
        uv = np.vstack(uv); tri = np.vstack(tri); pan = np.concatenate(pan)
        root = np.arange(len(uv))
        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]; i = root[i]
            return i
        for a, b, flip in self.seams:
            ia, ib = eidx[a], eidx[b][::-1] if flip else eidx[b]
            for i, j in zip(ia, ib):
                ri, rj = find(i), find(j)
                if ri != rj:
                    root[max(ri, rj)] = min(ri, rj)
        r = np.array([find(i) for i in range(len(uv))]); u, sv = np.unique(r, return_inverse=True)
        return Garment(self, h, uv, tri, pan, sv, eidx)

    def _fill(self, p, bnd, h, density, seed):
        rng = np.random.default_rng(seed); lo, hi = bnd.min(0), bnd.max(0)
        if density is None:
            dy = h * math.sqrt(3) / 2; ys = np.arange(lo[1] + dy, hi[1], dy); rows = []
            for k, y in enumerate(ys):
                xs = np.arange(lo[0] + (h / 2 if k % 2 else 0), hi[0], h); rows.append(np.stack([xs, np.full(len(xs), y)], 1))
            P = np.vstack(rows) + rng.normal(0, h * 0.02, (sum(len(r) for r in rows), 2)); keep = 0.62 * h
            P = P[inside_polygon(P, bnd)]; d, _ = cKDTree(_dense(bnd)).query(P)
            return P[d > keep]
        # adaptive blue noise by dart throwing on a jittered fine grid, densest first
        g = h * 0.28; xs, ys = np.meshgrid(np.arange(lo[0], hi[0], g), np.arange(lo[1], hi[1], g))
        P = np.stack([xs.ravel(), ys.ravel()], 1) + rng.uniform(-g / 2, g / 2, (xs.size, 2)); P = P[inside_polygon(P, bnd)]
        r = h * density(p, P); d, _ = cKDTree(_dense(bnd)).query(P); ok = d > 0.55 * r; P, r = P[ok], r[ok]
        if not len(P):                                                          # a strip narrower than one triangle
            return P
        o = rng.permutation(len(P)); P, r = P[o], r[o]
        return P[_darts(P, r * 0.86, lo, float(r.min()) * 0.86)]

    @staticmethod
    def _tri(P, bnd):
        T = Delaunay(P).simplices; c = P[T].mean(1); T = T[inside_polygon(c, bnd)]
        a = cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); T = T[np.abs(a) > 1e-12]; a = a[np.abs(a) > 1e-12]
        T[a < 0] = T[a < 0][:, ::-1]
        return T


def _dense(bnd, k=4):
    q = np.vstack([bnd, bnd[:1]]); return np.vstack([q[:-1] + (q[1:] - q[:-1]) * t for t in np.arange(k) / k])


@nb.njit(cache=True)
def _darts(P, r, lo, rmin):
    cs = rmin / math.sqrt(2); nx = int((P[:, 0].max() - lo[0]) / cs) + 3; ny = int((P[:, 1].max() - lo[1]) / cs) + 3
    grid = -np.ones((nx, ny), np.int64); keep = np.zeros(len(P), np.bool_)
    for i in range(len(P)):
        gx, gy = int((P[i, 0] - lo[0]) / cs) + 1, int((P[i, 1] - lo[1]) / cs) + 1; R = int(math.ceil(r[i] / cs)); ok = True
        for a in range(max(0, gx - R), min(nx, gx + R + 1)):
            for b in range(max(0, gy - R), min(ny, gy + R + 1)):
                j = grid[a, b]
                if j >= 0:
                    d = math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
                    if d < 0.5 * (r[i] + r[j]):
                        ok = False; break
            if not ok: break
        if ok:
            keep[i] = True; grid[gx, gy] = i
    return keep


class Garment:
    """uv: pattern coordinates per panel vertex; tri: triangles on panel vertices; pan: panel id; sv: welded (sim) vertex id."""

    def __init__(self, pattern, h, uv, tri, pan, sv, eidx):
        self.pattern, self.h, self.uv, self.tri, self.pan, self.sv, self.eidx = pattern, h, uv, tri, pan, sv, eidx
        self.names = list(pattern.panels); self.ns = sv.max() + 1; self.T = sv[tri]

    def weld(self, a):
        """Average a per-panel-vertex array onto the welded vertices."""
        a = np.asarray(a, float); out = np.zeros((self.ns,) + a.shape[1:]); c = np.bincount(self.sv, minlength=self.ns)
        np.add.at(out, self.sv, a); return out / c.reshape([-1] + [1] * (a.ndim - 1))

    def edge_sv(self, p, e):
        return self.sv[self.eidx[(p, e)]]

    def sel(self, p):
        return self.pan == self.names.index(p)

    def locate(self, other_uv, other_pan):
        """For points in pattern space: triangle of this garment and barycentric coordinates."""
        tri = np.zeros(len(other_uv), np.int64); bar = np.zeros((len(other_uv), 3))
        for ip in range(len(self.names)):
            q = np.where(other_pan == ip)[0]
            if not len(q):
                continue
            tt = np.where(self.pan[self.tri[:, 0]] == ip)[0]; A = self.uv[self.tri[tt]]
            t, b = _locate2d(other_uv[q], A); tri[q] = tt[t]; bar[q] = b
        return tri, bar

    def sample_attr(self, attr_pv, tri, bar):
        return np.einsum("nk,nk...->n...", bar, np.asarray(attr_pv)[self.tri[tri]])


@nb.njit(cache=True)
def _locate2d(P, A):
    n = len(A); lo0 = A[:, :, 0].min(); lo1 = A[:, :, 1].min(); hi0 = A[:, :, 0].max(); hi1 = A[:, :, 1].max()
    cs = max((hi0 - lo0), (hi1 - lo1)) / max(8, int(math.sqrt(n) * 0.7)) + 1e-9
    nx = int((hi0 - lo0) / cs) + 2; ny = int((hi1 - lo1) / cs) + 2
    cnt = np.zeros((nx, ny), np.int64)
    for ps in (0, 1):
        if ps == 1:
            st = np.zeros(nx * ny + 1, np.int64); c = 0
            for i in range(nx):
                for j in range(ny):
                    st[i * ny + j] = c; c += cnt[i, j]
            st[nx * ny] = c; items = np.zeros(c, np.int64); fill = st[:-1].copy()
        for t in range(n):
            a0 = int((min(A[t, 0, 0], A[t, 1, 0], A[t, 2, 0]) - lo0) / cs); a1 = int((max(A[t, 0, 0], A[t, 1, 0], A[t, 2, 0]) - lo0) / cs)
            b0 = int((min(A[t, 0, 1], A[t, 1, 1], A[t, 2, 1]) - lo1) / cs); b1 = int((max(A[t, 0, 1], A[t, 1, 1], A[t, 2, 1]) - lo1) / cs)
            for i in range(a0, a1 + 1):
                for j in range(b0, b1 + 1):
                    if ps == 0: cnt[i, j] += 1
                    else:
                        items[fill[i * ny + j]] = t; fill[i * ny + j] += 1
    out = np.zeros(len(P), np.int64); bar = np.zeros((len(P), 3))
    for q in range(len(P)):
        x, y = P[q, 0], P[q, 1]; ci = min(max(int((x - lo0) / cs), 0), nx - 1); cj = min(max(int((y - lo1) / cs), 0), ny - 1)
        best = -1e30; bt = 0; b0 = 1.0; b1 = 0.0; b2 = 0.0; R = 0
        while R < 6:
            for i in range(max(0, ci - R), min(nx, ci + R + 1)):
                for j in range(max(0, cj - R), min(ny, cj + R + 1)):
                    if R > 0 and abs(i - ci) < R and abs(j - cj) < R: continue
                    for k in range(st[i * ny + j], st[i * ny + j + 1]):
                        t = items[k]; ax, ay = A[t, 0, 0], A[t, 0, 1]; ux, uy = A[t, 1, 0] - ax, A[t, 1, 1] - ay; vx, vy = A[t, 2, 0] - ax, A[t, 2, 1] - ay
                        den = ux * vy - uy * vx
                        if abs(den) < 1e-18: continue
                        px, py = x - ax, y - ay; v = (px * vy - py * vx) / den; w = (ux * py - uy * px) / den; u = 1 - v - w
                        m = min(u, v, w)
                        if m > best: best = m; bt = t; b0 = u; b1 = v; b2 = w
            if best > -0.02 or (best > -1e29 and R >= 2): break
            R += 1
        b0 = max(b0, 0.0); b1 = max(b1, 0.0); b2 = max(b2, 0.0); s = b0 + b1 + b2
        out[q] = bt; bar[q, 0] = b0 / s; bar[q, 1] = b1 / s; bar[q, 2] = b2 / s
    return out, bar


# ------------------------------------------------------------------------------------------------ solver
@nb.njit(cache=True, fastmath=True)
def _frame(x, v, w, E, L0, Ce, B, K, Cb, pairs, dself, cp0, cp1, cn, cd, mu, npart, pin, pinpos0, pinpos1, pink,
           force, nsub, dt, g, damp, it_e, vmax, ordp, ords):
    h = dt / nsub; h2 = h * h; n = len(x); xp = x.copy(); kd = math.exp(-damp * h); ne = len(E); nb_ = len(B)
    for s in range(nsub):
        f = (s + 1) / nsub
        for i in range(n):
            if w[i] == 0: continue
            for k in range(3):
                v[i, k] = (v[i, k] + force[i, k] * h) * kd
            v[i, 2] -= g * h
            sp = math.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            if sp > vmax:
                for k in range(3): v[i, k] *= vmax / sp
            for k in range(3):
                xp[i, k] = x[i, k]; x[i, k] += v[i, k] * h
        for it in range(it_e):
            fwd = (s + it) % 2 == 0
            for q in range(ne):
                e = q if fwd else ne - 1 - q
                i, j = E[e, 0], E[e, 1]; ws = w[i] + w[j]
                if ws == 0: continue
                d0 = x[j, 0] - x[i, 0]; d1 = x[j, 1] - x[i, 1]; d2 = x[j, 2] - x[i, 2]; l = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                if l < 1e-9: continue
                c = l - L0[e]
                lam = c / (ws + Ce[e] / h2) / l
                a = w[i] * lam; b = w[j] * lam
                x[i, 0] += a * d0; x[i, 1] += a * d1; x[i, 2] += a * d2
                x[j, 0] -= b * d0; x[j, 1] -= b * d1; x[j, 2] -= b * d2
        for e in range(nb_):
            i, j, k, l_ = B[e, 0], B[e, 1], B[e, 2], B[e, 3]; a, b, c, d = K[e, 0], K[e, 1], K[e, 2], K[e, 3]
            den = w[i] * a * a + w[j] * b * b + w[k] * c * c + w[l_] * d * d + Cb[e] / h2
            for m in range(3):
                L = (a * x[i, m] + b * x[j, m] + c * x[k, m] + d * x[l_, m]) / den
                x[i, m] -= w[i] * a * L; x[j, m] -= w[j] * b * L; x[k, m] -= w[k] * c * L; x[l_, m] -= w[l_] * d * L
        for q in range(len(pairs)):
            i, j = pairs[q, 0], pairs[q, 1]; ws = w[i] + w[j]
            if ws == 0: continue
            d0 = x[j, 0] - x[i, 0]; d1 = x[j, 1] - x[i, 1]; d2 = x[j, 2] - x[i, 2]; l2 = d0 * d0 + d1 * d1 + d2 * d2
            if l2 < dself * dself and l2 > 1e-14:
                l = math.sqrt(l2); c = 0.5 * (dself - l) / l / ws
                x[i, 0] -= w[i] * c * d0; x[i, 1] -= w[i] * c * d1; x[i, 2] -= w[i] * c * d2
                x[j, 0] += w[j] * c * d0; x[j, 1] += w[j] * c * d1; x[j, 2] += w[j] * c * d2
                for m in range(3):                                  # a little cloth-on-cloth friction
                    vi = x[i, m] - xp[i, m]; vj = x[j, m] - xp[j, m]; av = 0.5 * (vi + vj)
                    x[i, m] += 0.10 * (av - vi) * (w[i] > 0); x[j, m] += 0.10 * (av - vj) * (w[j] > 0)
        for q in range(len(ordp)):                                  # hem order: cloth further up the leg stays above cloth further down
            i, j = ordp[q, 0], ordp[q, 1]; ws = w[i] + w[j]; c = ords[q] - (x[i, 2] - x[j, 2])
            if c > 0 and ws > 0:
                x[i, 2] += 0.5 * c * w[i] / ws; x[j, 2] -= 0.5 * c * w[j] / ws
        for i in range(n):
            if w[i] == 0: continue
            for p in range(npart):
                nx, ny, nz = cn[p, i, 0], cn[p, i, 1], cn[p, i, 2]
                qx = cp0[p, i, 0] + (cp1[p, i, 0] - cp0[p, i, 0]) * f; qy = cp0[p, i, 1] + (cp1[p, i, 1] - cp0[p, i, 1]) * f; qz = cp0[p, i, 2] + (cp1[p, i, 2] - cp0[p, i, 2]) * f
                d = (x[i, 0] - qx) * nx + (x[i, 1] - qy) * ny + (x[i, 2] - qz) * nz - cd[p, i]
                if d < 0:
                    dd = min(-d, 0.004)
                    x[i, 0] += nx * dd; x[i, 1] += ny * dd; x[i, 2] += nz * dd
                    tx = x[i, 0] - xp[i, 0] - (cp1[p, i, 0] - cp0[p, i, 0]) / nsub; ty = x[i, 1] - xp[i, 1] - (cp1[p, i, 1] - cp0[p, i, 1]) / nsub
                    tz = x[i, 2] - xp[i, 2] - (cp1[p, i, 2] - cp0[p, i, 2]) / nsub
                    tn = tx * nx + ty * ny + tz * nz; tx -= tn * nx; ty -= tn * ny; tz -= tn * nz
                    tl = math.sqrt(tx * tx + ty * ty + tz * tz)
                    if tl > 1e-12:
                        r = min(1.0, mu[p] * dd / tl)
                        x[i, 0] -= tx * r; x[i, 1] -= ty * r; x[i, 2] -= tz * r
        for q in range(len(pin)):
            i = pin[q]
            for m in range(3):
                t = pinpos0[q, m] + (pinpos1[q, m] - pinpos0[q, m]) * f
                x[i, m] += (t - x[i, m]) * pink[q]
        for i in range(n):
            for m in range(3):
                v[i, m] = (x[i, m] - xp[i, m]) / h
    return x, v


class Cloth:
    """density kg/m2, bend N m (jersey 1.5e-5, denim 1e-4), stretch/shear N/m."""

    def __init__(self, G, x0, density=0.24, bend=1.5e-5, stretch=600.0, shear=120.0, edge_scale=None, bend_scale=None, mass_scale=None):
        self.G = G; self.x = np.ascontiguousarray(x0, float).copy(); self.v = np.zeros_like(self.x); T, uv, tri = G.T, G.uv, G.tri
        a = np.abs(cross2(uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]])) / 2; self.area = a
        ms = np.ones(len(tri)) if mass_scale is None else mass_scale
        m = np.zeros(G.ns); np.add.at(m, T.ravel(), np.repeat(a * density * ms / 3, 3)); self.m = m; self.w = 1 / m
        # stretch: one spring per welded edge, rest length and direction from the flat pattern
        k3 = np.array([[0, 1], [1, 2], [2, 0]]); he = np.concatenate([T[:, k] for k in k3]); hp = np.concatenate([tri[:, k] for k in k3])
        opp = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); opp_p = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]]); ar = np.tile(a, 3); tid = np.tile(np.arange(len(tri)), 3)
        d = uv[hp[:, 1]] - uv[hp[:, 0]]; L = np.linalg.norm(d, axis=1); ang = np.arctan2(d[:, 1], d[:, 0])
        key = np.sort(he, 1); u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
        L0 = np.zeros(len(u)); np.add.at(L0, inv, L); L0 /= cnt
        s2 = np.zeros(len(u)); np.add.at(s2, inv, np.sin(2 * ang) ** 2); s2 /= cnt
        wd = np.zeros(len(u)); np.add.at(wd, inv, 2 * ar / np.maximum(L, 1e-9) * (1 / math.sqrt(3)) ); self.E = u.astype(np.int64)
        k_e = (stretch * (1 - s2) + shear * s2) * wd / np.maximum(L0, 1e-9)
        es = np.ones(len(u)) if edge_scale is None else edge_scale(u, L0)
        self.L0 = L0 * es; self.Ce = 1 / np.maximum(k_e, 1e-9)
        ey = np.zeros(len(u)); np.add.at(ey, inv, np.abs(d[:, 1])); ey /= cnt
        p = np.random.default_rng(5).permutation(len(u)); self.E, self.L0, self.Ce = self.E[p], self.L0[p], self.Ce[p]
        self.Lfull = self.L0.copy(); self.ey = np.minimum(ey[p] * (es if np.isscalar(es) else es[p]), self.Lfull)
        # quadratic isometric bending on interior edges (rest state is flat)
        o = np.argsort(inv, kind="stable"); i2 = np.where(cnt == 2)[0]; first = np.r_[0, np.cumsum(cnt)[:-1]][i2]; h0, h1 = o[first], o[first + 1]
        def cots(h):
            p0, p1, q = uv[hp[h, 0]], uv[hp[h, 1]], uv[opp_p[h]]
            cr = np.abs(cross2(p1 - p0, q - p0)); c0 = ((p1 - p0) * (q - p0)).sum(1) / np.maximum(cr, 1e-14); c1 = ((p0 - p1) * (q - p1)).sum(1) / np.maximum(cr, 1e-14)
            return c0, c1
        a0, a1 = cots(h0); b0, b1 = cots(h1); sw = he[h1, 0] != he[h0, 0]; b0, b1 = np.where(sw, b1, b0), np.where(sw, b0, b1)
        self.B = np.stack([he[h0, 0], he[h0, 1], opp[h0], opp[h1]], 1).astype(np.int64)
        self.K = np.stack([a1 + b1, a0 + b0, -(a0 + a1), -(b0 + b1)], 1)
        kb = bend * 3 / (ar[h0] + ar[h1])
        if bend_scale is not None:
            kb = kb * bend_scale(self.B)
        self.Cb = 1 / np.maximum(kb, 1e-12)
        self.seam_edge = G.pan[hp[h0, 0]] != G.pan[hp[h1, 0]]
        # self-collision: ignore pairs that are close on the flat cloth
        self.nbr = None
        self.parts = []; self.pin = np.zeros(0, np.int64); self.pin0 = np.zeros((0, 3)); self.pin1 = np.zeros((0, 3)); self.pink = np.zeros(0)
        self.ordp = np.zeros((0, 2), np.int64); self.ords = np.zeros(0)

    def lengthwise(self, scale):
        """Shrink the cloth along the grain: scale is a factor per vertex or a number. 1 gives the true pattern back."""
        s = np.broadcast_to(np.asarray(scale, float), (self.G.ns,)); s = 0.5 * (s[self.E[:, 0]] + s[self.E[:, 1]])
        self.L0 = np.sqrt(np.maximum(self.Lfull ** 2 - self.ey ** 2, 0) + (self.ey * s) ** 2)

    def keep_order(self, panels, lo, hi, rules):
        """Cloth between pattern heights lo and hi may stack in folds but never turn upside down. rules: (distance along the
        grain, smallest height difference it may be pressed to)."""
        G = self.G; P, S = [], []
        for p in panels:
            m = np.where(G.sel(p))[0]; tree = cKDTree(G.uv[m]); q = m[(G.uv[m, 1] > lo) & (G.uv[m, 1] < hi)]
            for d, sep in rules:
                r, i = tree.query(G.uv[q] + (0, d)); ok = r < G.h; a, b = G.sv[m[i[ok]]], G.sv[q[ok]]; k = a != b; P.append(np.stack([a[k], b[k]], 1)); S.append(np.full(k.sum(), sep))
        self.ordp = np.vstack(P).astype(np.int64); self.ords = np.concatenate(S)

    def normals(self):
        return vertex_normals(self.x, self.G.T)

    def set_pins(self, idx, pos, k=1.0):
        self.pin = np.asarray(idx, np.int64); self.pin0 = self.pin1 if len(self.pin1) == len(idx) else np.asarray(pos, float); self.pin1 = np.asarray(pos, float)
        self.pink = np.broadcast_to(np.asarray(k, float), (len(idx),)).copy()

    def self_pairs(self, r):
        p = cKDTree(self.x).query_pairs(r, output_type="ndarray").astype(np.int64)
        if self.nbr is None:                                     # pairs that are neighbours on the cloth itself: within 2 rings
            import scipy.sparse as sp
            n = self.G.ns; A = sp.csr_matrix((np.ones(2 * len(self.E)), (np.r_[self.E[:, 0], self.E[:, 1]], np.r_[self.E[:, 1], self.E[:, 0]])), shape=(n, n))
            A2 = ((A @ A + A) > 0).tocoo(); self.nbr = np.unique(np.minimum(A2.row, A2.col).astype(np.int64) * n + np.maximum(A2.row, A2.col))
        k = np.minimum(p[:, 0], p[:, 1]) * self.G.ns + np.maximum(p[:, 0], p[:, 1])
        i = np.searchsorted(self.nbr, k); i[i == len(self.nbr)] = 0
        return p[self.nbr[i] != k]

    def step(self, parts, dt=1 / 60, nsub=20, g=9.81, damp=1.0, wind=None, dself=0.0, it_e=1, vmax=4.0, floor=None):
        """parts: list of (Surface at frame start, vertices at frame end, clearance, friction)."""
        n = self.G.ns; P = len(parts) + (floor is not None); cp0 = np.zeros((P, n, 3)); cp1 = np.zeros((P, n, 3)); cn = np.zeros((P, n, 3)); cd = np.full((P, n), -1e9); mu = np.zeros(P)
        for k, (S, v1, clear, fr) in enumerate(parts):
            mu[k] = fr; lo, hi = S.v.min(0) - 0.05, S.v.max(0) + 0.05; q = np.where(((self.x > lo) & (self.x < hi)).all(1))[0]
            if not len(q):
                continue
            xq = self.x[q]; t, b, d = S.query(xq); c0 = S.interp(S.v, t, b); nn = S.interp(S.n, t, b); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            c1 = np.einsum("nk,nkj->nj", b, v1[S.t[t]])
            # once outside, trust the direction from the surface: smoother over edges than the interpolated normal
            sd = ((xq - c0) * nn).sum(1); far = (sd > 0.004) & (d > 0.004)
            dirv = (xq - c0) / np.maximum(d, 1e-9)[:, None]; nn[far] = dirv[far]; cl = np.full(len(q), clear)
            cl[(d > 0.004) & (np.abs(sd) < 0.75 * d) & ~far] = -1e9         # nearest point lies on the open rim of a partial collider
            cl[d > 0.12] = -1e9
            cp0[k][q], cp1[k][q], cn[k][q], cd[k][q] = c0, c1, nn, cl
        if floor is not None:
            cp0[-1] = cp1[-1] = self.x * (1, 1, 0); cn[-1] = (0, 0, 1); cd[-1] = floor; mu[-1] = 0.4
        force = np.zeros((n, 3))
        if wind is not None:
            nrm = self.normals(); A = np.zeros(n); np.add.at(A, self.G.T.ravel(), np.repeat(self.area / 3, 3))
            rel = wind(self.x) - self.v; vn = (rel * nrm).sum(1); f = 0.5 * 1.2 * 1.1 * np.abs(vn) * vn * A
            force = nrm * (f / self.m)[:, None] + rel * 0.25
        pairs = self.self_pairs(dself * 1.8) if dself > 0 else np.zeros((0, 2), np.int64)
        _frame(self.x, self.v, self.w, self.E, self.L0, self.Ce, self.B, self.K, self.Cb, pairs, dself, cp0, cp1, cn, cd, mu, P,
               self.pin, self.pin0, self.pin1, self.pink, force, nsub, dt, g, damp, it_e, vmax, self.ordp, self.ords)
        self.pin0 = self.pin1.copy()

    def strain(self):
        l = np.linalg.norm(self.x[self.E[:, 1]] - self.x[self.E[:, 0]], axis=1); return l / self.L0 - 1


