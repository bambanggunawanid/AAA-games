"""Hard goods: skate shoes, slide gloves, helmet, sunglasses, hair.  Mostly parametric surfaces, so one function yields the
low mesh, the high mesh for the normal map and the collider for the cloth."""
from __future__ import annotations
import math
import numpy as np
from scipy.interpolate import CubicSpline
import rider_lib as R
from rider_lib import log


# ------------------------------------------------------------------------------------------------ small geometry kit
def periodic(t, p, n=None):
    """Periodic cubic spline through points p at parameters t in [0,1)."""
    t = np.asarray(t, float); p = np.asarray(p, float); cs = CubicSpline(np.r_[t, t[0] + 1], np.vstack([p, p[:1]]) if p.ndim > 1 else np.r_[p, p[0]], bc_type="periodic")
    return lambda u: cs(np.mod(np.asarray(u, float) - t[0], 1) + t[0])


def closed_arc(points, n=1024):
    """Closed smooth curve through points, reparametrised by arc length; returns f(u), u in [0,1)."""
    p = np.asarray(points, float); d = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1) ** 0.5; t = np.r_[0, np.cumsum(d)[:-1]] / d.sum()
    f = periodic(t, p); q = f(np.linspace(0, 1, n, endpoint=False)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1))]
    L = s[-1]; s = s / L; uu = np.linspace(0, 1, n + 1); g = lambda u: f(np.interp(np.mod(u, 1), s, uu)); g.length = L
    return g


def grid_faces(nu, nv, wrap_u=False, flip=False):
    """Quads of an (nu, nv) vertex grid stored u-major."""
    iu = np.arange(nu if wrap_u else nu - 1); a, b = np.meshgrid(iu, np.arange(nv - 1), indexing="ij"); a, b = a.ravel(), b.ravel(); a2 = (a + 1) % nu
    q = np.stack([a * nv + b, a2 * nv + b, a2 * nv + b + 1, a * nv + b + 1], 1)
    return q[:, ::-1] if flip else q


def bez3(p0, p1, p2, p3, v):
    v = np.asarray(v, float)[None, :, None]; w = 1 - v
    return w ** 3 * p0[:, None] + 3 * w * w * v * p1[:, None] + 3 * w * v * v * p2[:, None] + v ** 3 * p3[:, None]


def ribbon(path, normal, width, thick=0.0):
    """Strip along a path: returns (n, 2 or 4, 3) grid across the width; with thickness the edges turn down."""
    path = np.asarray(path, float); normal = np.broadcast_to(np.asarray(normal, float), path.shape); t = np.gradient(path, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = normal - (normal * t).sum(1, keepdims=True) * t; n /= np.linalg.norm(n, axis=1, keepdims=True); s = np.cross(t, n)
    w = np.broadcast_to(np.asarray(width, float), (len(path),))[:, None] / 2
    if thick <= 0:
        return np.stack([path - s * w, path + s * w], 1)
    return np.stack([path - s * w - n * thick, path - s * w * 0.92, path + s * w * 0.92, path + s * w - n * thick], 1)


# ------------------------------------------------------------------------------------------------ skate shoe
class Shoe:
    """Left skate shoe in its own frame: x to the outside, y from heel to toe, z up, millimetres; origin below the heel's back."""
    OUT = [(0, 0), (23, 4), (36, 21), (40.5, 52), (41, 95), (46, 140), (53, 182), (53.5, 214), (47, 249), (33, 278), (12, 295), (-9, 297.5),
           (-28, 282), (-41, 252), (-47.5, 216), (-46.5, 180), (-39, 134), (-37, 92), (-39.5, 52), (-35.5, 21), (-22, 4)]

    def __init__(self):
        self.o = closed_arc(self.OUT); u = np.linspace(0, 1, 2048, endpoint=False); q = self.o(u); self._u, self._q = u, q
        lat = u[:np.argmax(q[:, 1])]; ql = q[:len(lat)]; med = u[len(lat):]; qm = q[len(lat):]
        self.at_l = lambda y: np.interp(y, ql[:, 1], lat); self.at_m = lambda y: np.interp(-np.asarray(y, float), -qm[:, 1], med); self.toe = u[len(lat)]
        a, b = self.at_l, self.at_m
        # opening edge: heel tab, ankle, top of the throat, throat, bottom of the throat (lateral, then back on the medial side)
        k = [(0.0, (0, 5, 93), (0, 5, -20)), (float(a(12)), (17, 12, 90), (6, 2, -20)), (float(a(48)), (33, 47, 80), (8, 0, -20)), (float(a(88)), (35, 86, 75), (8, 0, -18)),
             (float(a(126)), (30, 122, 83), (12, 0, -16)), (float(a(156)), (23, 147, 96), (17, 1, -14)), (float(a(192)), (16.5, 172, 84), (19, 7, -9)),
             (float(a(236)), (12, 194, 73), (19, 20, -6)), (float(a(276)), (7.5, 206, 67.5), (12, 40, -5)), (float(self.toe), (0, 210, 66), (-1, 46, -5)),
             (float(b(276)), (-7.5, 206, 67.5), (-10, 41, -5)), (float(b(236)), (-12, 194, 73), (-17, 22, -6)), (float(b(192)), (-16.5, 172, 84), (-18, 8, -9)),
             (float(b(156)), (-23, 147, 96), (-15, 1, -14)), (float(b(126)), (-29.5, 122, 85), (-10, 0, -16)), (float(b(88)), (-33.5, 86, 79), (-7, 0, -18)),
             (float(b(48)), (-32, 47, 83), (-7, 0, -20)), (float(b(12)), (-17, 12, 91), (-6, 2, -20))]
        tt = [x[0] for x in k]; self.E = periodic(tt, [x[1] for x in k]); self.D = periodic(tt, [x[2] for x in k])

    def out_dir(self, u):
        e = 1e-3; t = self.o(np.asarray(u) + e) - self.o(np.asarray(u) - e); t /= np.linalg.norm(t, axis=1, keepdims=True); return np.stack([t[:, 1], -t[:, 0]], 1)

    def spring(self, y):                                    # the toe lifts off the ground
        return 8.0 * np.clip((y - 222) / 78, 0, 1) ** 1.8

    def wall(self, y):                                      # height of the cupsole's top edge
        return np.interp(y, [0, 40, 110, 190, 250, 285, 300], [31, 29.5, 27, 26, 28, 32, 33])

    def sole(self, u, prof):
        """Cupsole side wall: prof holds (inset mm, height 0..1) pairs from the ground edge to the shelf under the upper."""
        q = self.o(u); n = self.out_dir(u); z0 = self.spring(q[:, 1]); h = self.wall(q[:, 1]); P = np.zeros((len(u), len(prof), 3))
        for j, (ins, f) in enumerate(prof):
            P[:, j, :2] = q - n * ins; P[:, j, 2] = z0 * (1 - 0.35 * f) + h * f
        return P

    SOLE_LO = [(5.0, 0.0), (0.9, 0.09), (0.0, 0.34), (0.35, 0.72), (0.6, 0.93), (3.4, 1.0), (5.2, 0.97)]

    def upper(self, u, v):
        q = self.o(u); n = self.out_dir(u); z0 = self.spring(q[:, 1]) * 0.65; h = self.wall(q[:, 1]) + z0; toe = np.clip((q[:, 1] - 215) / 70, 0, 1)
        P0 = np.column_stack([q - n * 4.6, h - 3.0]); E = self.E(u); D = self.D(u)
        P1 = P0 + np.column_stack([n * (1.6 + 1.0 * toe)[:, None], 15 + 11 * toe]); P2 = E + D
        return bez3(P0, P1, P2, E, v)

    def collar(self, u, steps=((1.8, 2.2), (6.0, 1.5), (9.0, -4.0), (9.5, -24.0))):
        """Padded lip rolling from the opening edge to the inside; steps are (inwards, up) in mm."""
        E = self.E(u); e = 1e-3; t = self.E(np.asarray(u) + e) - self.E(np.asarray(u) - e); t /= np.linalg.norm(t, axis=1, keepdims=True)
        inn = np.cross(np.broadcast_to([0, 0, 1.0], t.shape), t); inn /= np.linalg.norm(inn, axis=1, keepdims=True)
        thr = np.clip((E[:, 1] - 140) / 14, 0, 1)[:, None]                         # thin leather at the throat, foam round the ankle
        return np.stack([E + inn * a * (1 - 0.72 * thr) + np.array([0, 0, 1.0]) * b * (1 - 0.62 * thr) for a, b in steps], 1)

    def tongue(self, nu, nv):
        c = CubicSpline(np.linspace(0, 1, 6), [(0, 214, 57), (0, 196, 68), (0, 176, 80), (0, 157, 93), (0, 141, 108), (0, 131, 122)])
        s = np.linspace(0, 1, nu); p = c(s); w = np.interp(s, [0, 0.5, 1], [17, 25, 32]); a = np.linspace(-1, 1, nv); t = c(s, 1); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.cross([1.0, 0, 0], t); P = p[:, None] + np.stack([w[:, None] * a[None], np.zeros((nu, nv)), np.zeros((nu, nv))], -1)
        return P - n[:, None] * (np.abs(a)[None, :, None] ** 2.2 * np.interp(s, [0, 0.5, 1], [6, 11, 9])[:, None, None])

    def lace_rows(self, n=6):
        """Eyelet positions along the throat (lateral, medial) and the lace paths between them."""
        ul = self.at_l(np.linspace(252, 158, n)); um = self.at_m(np.linspace(252, 158, n)); v = np.array([0.93])
        L = self.upper(ul, v)[:, 0]; M = self.upper(um, v)[:, 0]
        return L, M


def mm_to_foot(P, side, foot):
    """Shoe millimetres -> world. foot = dict(heel=(x,y), dir=unit xy vector to the toes, k=scale)."""
    P = np.asarray(P, float) * 0.001 * foot["k"]; d = np.array(foot["dir"], float); s = 1.0 if side == "l" else -1.0; lat = np.array([d[1], -d[0]]) * (-1.0)
    lat = np.array([-d[1], d[0]]); lat = lat if lat[0] * s > 0 else -lat
    xy = np.array(foot["heel"]) + P[..., 0:1] * lat + P[..., 1:2] * d
    return np.concatenate([xy, P[..., 2:3]], -1)


def fit_foot(v, W, ix, side):
    """Where the shoe goes: from the posed bare foot (flat on the ground)."""
    m = W[:, [ix[f"foot_{side}"], ix[f"ball_{side}"]]].sum(1) > 0.6; p = v[m]; p = p[p[:, 2] < p[:, 2].min() + 0.05]
    heel_y, toe_y = p[:, 1].max(), p[:, 1].min(); L = heel_y - toe_y
    hb = p[p[:, 1] > heel_y - 0.05]; tb = p[(p[:, 1] < heel_y - 0.66 * L) & (p[:, 1] > heel_y - 0.80 * L)]
    a = np.array([(hb[:, 0].min() + hb[:, 0].max()) / 2, heel_y - 0.03]); b = np.array([(tb[:, 0].min() + tb[:, 0].max()) / 2, heel_y - 0.73 * L]); d = b - a; d /= np.linalg.norm(d)
    k = L / 0.2775; s = 1 if side == "l" else -1
    # the ball of the shoe is 3 mm wider outside than inside: shift so that the foot sits in the middle
    lat = np.array([-d[1], d[0]]); lat = lat if lat[0] * s > 0 else -lat
    heel = a - d * (0.03 + 0.0095 * k) - lat * 0.0012
    return dict(heel=heel.tolist(), dir=d.tolist(), k=float(k), side=side)


def shoe_collider(foot, side, leg_rings):
    """Shoe and ankle as one closed smooth boot, so that a trouser leg can slide over tongue, collar and heel tab.
    leg_rings: [(z, centre_xy, radius_xy)] of the bare leg above the shoe, world metres."""
    S = Shoe(); n = 128; u = np.linspace(0, 1, n, endpoint=False); v = np.linspace(0, 1, 13)
    E = S.E(u); up = S.upper(u, v); thr = np.clip((E[:, 1] - 128) / 26, 0, 1)
    up[:, -1] += np.column_stack([-E[:, 0] * 0.35 * thr, 0 * thr, 7 * thr]); up[:, -2] += np.column_stack([0 * thr, 0 * thr, 4 * thr])
    P = np.concatenate([S.sole(u, S.SOLE_LO[:-1]), up], 1); W = mm_to_foot(P, side, foot); Ew = W[:, -1]
    rings = []; c0 = np.array(leg_rings[0][1]); d = Ew[:, :2] - c0; ang = np.arctan2(d[:, 1], d[:, 0])
    top = Ew[:, 2]
    for i, (z, c, r) in enumerate(leg_rings):
        ring = np.column_stack([c[0] + r[0] * np.cos(ang), c[1] + r[1] * np.sin(ang), np.full(n, z)])
        if i == 0:                                              # tongue and collar lean in to the ankle
            ring = 0.5 * ring + 0.5 * Ew; ring[:, 2] = np.maximum(ring[:, 2], top + 0.012)
        rings.append(ring)
    V = np.concatenate([W, np.stack(rings, 1)], 1); nv = V.shape[1]; V = V.reshape(-1, 3)
    f = grid_faces(n, nv, wrap_u=True)
    c = len(V); V = np.vstack([V, W[:, 0].mean(0)]); cap = np.stack([np.arange(n) * nv, ((np.arange(n) + 1) % n) * nv, np.full(n, c)], 1)
    T = np.vstack([R.tri_of(f), cap[:, ::-1]]); e = R.edges_of(T); fix = np.zeros(len(V), bool); fix[: n * nv] = np.tile(np.arange(nv) < len(S.SOLE_LO) + 6, n)
    V = R.smooth(V, e, 6, 0.5, mask=~fix); nrm = R.face_normals(V, T)
    if ((V[T].mean(1) - V.mean(0)) * nrm).sum() < 0:
        T = T[:, ::-1]
    return V, T


def orient_out(V, T, nshell):
    c = V[:nshell].mean(0); m = T.max(1) < nshell; n = R.face_normals(V, T[m]); s = ((V[T[m]].mean(1) - c) * n).sum()
    T = T.copy()
    if s < 0:
        T[m] = T[m][:, ::-1]
    n = R.face_normals(V, T[~m])
    if n[:, 2].sum() < 0:
        T[~m] = T[~m][:, ::-1]
    return T
