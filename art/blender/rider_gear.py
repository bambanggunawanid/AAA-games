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
        c = CubicSpline(np.linspace(0, 1, 6), [(0, 214, 57), (0, 196, 68), (0, 176, 80), (0, 157, 92), (0, 140, 104), (0, 127, 113)])
        s = np.linspace(0, 1, nu); p = c(s); w = np.interp(s, [0, 0.5, 0.85, 1], [17, 23, 25, 19]); a = np.linspace(-1, 1, nv); t = c(s, 1); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.cross([1.0, 0, 0], t); P = p[:, None] + np.stack([w[:, None] * a[None], np.zeros((nu, nv)), np.zeros((nu, nv))], -1)
        return P - n[:, None] * (np.abs(a)[None, :, None] ** 2.2 * np.interp(s, [0, 0.5, 1], [6, 12, 15])[:, None, None])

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


# ------------------------------------------------------------------------------------------------ pieces of one material
class Kit:
    """Collects the pieces of one material. Every corner carries atlas uv and local coordinates st, so textures are painted by
    piece name in st space or by 3D position; pieces may bring dense normals to bake."""

    def __init__(self, bones):
        self.bones = list(bones); self.pieces = []; self.names = []

    def weights(self, w, nv):
        """w: bone name, {bone: weight array or number}, or full matrix."""
        if isinstance(w, np.ndarray) and w.ndim == 2:
            return w
        W = np.zeros((nv, len(self.bones)))
        for b, a in ({w: 1.0} if isinstance(w, str) else w).items():
            W[:, self.bones.index(b)] += a
        return W / np.maximum(W.sum(1, keepdims=True), 1e-9)

    def add(self, name, v, f, uv, w, st=None, n=None, hi=None, ref=None):
        """f (T,3), uv and st per corner (T,3,2). hi: dense normal grid (nu, nv, 3) over st in 0..1. ref: positions used for painting."""
        v = np.asarray(v, float); f = np.asarray(f); n = R.vertex_normals(v, f) if n is None else n; st = uv if st is None else st
        if name not in self.names:
            self.names.append(name)
        self.pieces.append(dict(name=name, v=v, f=f, uv=np.asarray(uv, float), st=np.asarray(st, float), W=self.weights(w, len(v)), n=n, hi=hi, ref=v if ref is None else ref)); return self.pieces[-1]

    def grid(self, name, P, rect, w, wrap=False, flip=False, su=None, sv=None, hi=None, ref=None, n=None, swap=False):
        """P (nu, nv, 3) -> quads split into triangles, mapped to rect = (x0, y0, x1, y1); u runs along x."""
        nu, nv = P.shape[:2]; ncol = nu + (1 if wrap else 0); su = np.linspace(0, 1, ncol) if su is None else np.asarray(su, float); sv = np.linspace(0, 1, nv) if sv is None else np.asarray(sv, float)
        a, b = np.meshgrid(np.arange(ncol - 1), np.arange(nv - 1), indexing="ij"); a, b = a.ravel(), b.ravel(); iu = np.stack([a, a + 1, a + 1, a], 1); iv = np.stack([b, b, b + 1, b + 1], 1)
        if flip:
            iu, iv = iu[:, ::-1], iv[:, ::-1]
        iu = np.vstack([iu[:, [0, 1, 2]], iu[:, [0, 2, 3]]]); iv = np.vstack([iv[:, [0, 1, 2]], iv[:, [0, 2, 3]]]); st = np.stack([su[iu], sv[iv]], -1)
        q = st[..., ::-1] if swap else st; uv = np.stack([rect[0] + (rect[2] - rect[0]) * q[..., 0], rect[1] + (rect[3] - rect[1]) * q[..., 1]], -1)
        return self.add(name, P.reshape(-1, 3), (iu % nu) * nv + iv, uv, w, st, None if n is None else n.reshape(-1, 3), hi, None if ref is None else ref.reshape(-1, 3))

    def fan(self, name, ring, centre, rect, w, flip=False, plane=None, n=None):
        """Closed ring joined to its centre, mapped by a planar projection plane = (origin, ex, ey, size)."""
        ring = np.asarray(ring, float); k = len(ring); v = np.vstack([ring, np.asarray(centre, float)[None]]); f = np.stack([np.arange(k), (np.arange(k) + 1) % k, np.full(k, k)], 1); f = f[:, ::-1] if flip else f
        o, ex, ey, s = plane; q = np.stack([(v - o) @ np.asarray(ex, float), (v - o) @ np.asarray(ey, float)], 1) / s + 0.5; st = q[f]; uv = np.stack([rect[0] + (rect[2] - rect[0]) * st[..., 0], rect[1] + (rect[3] - rect[1]) * st[..., 1]], -1); return self.add(name, v, f, uv, w, st, n)

    def merged(self, mat):
        """One part for rider_build.skinned plus the painting data per triangle."""
        off = np.cumsum([0] + [len(p["v"]) for p in self.pieces]); part = dict(v=np.vstack([p["v"] for p in self.pieces]), n=np.vstack([p["n"] for p in self.pieces]), W=np.vstack([p["W"] for p in self.pieces]),
              f=np.vstack([p["f"] + o for p, o in zip(self.pieces, off)]), uv=np.vstack([p["uv"] for p in self.pieces]), mat=mat)
        part["st"] = np.vstack([p["st"] for p in self.pieces]); part["pid"] = np.concatenate([np.full(len(p["f"]), i) for i, p in enumerate(self.pieces)]); part["ref"] = np.vstack([p["ref"][p["f"]] for p in self.pieces]); return part


class Canvas:
    """Painting surface of a Kit: covered texels with piece, st, reference position and texel size in metres."""

    def __init__(self, kit: Kit, part, obj, size, keep=None):
        import rider_tex as X
        self.X, self.kit, self.size = X, kit, size; fr = X.tangent_frame(obj); self.T = np.arange(len(fr["uv"])) if keep is None else np.where(keep)[0]; assert len(fr["uv"]) == len(part["f"]), "degenerate triangles were dropped"
        fr = {k: v[self.T] for k, v in fr.items()}; self.fr = fr; self.ras = X.Raster(fr["uv"], size, grow=1.5); self.mask = self.ras.mask; t = self.ras.t; self.pid = part["pid"][self.T][t]; self.st = self.ras.flat(part["st"][self.T]); self.pos = self.ras.flat(part["ref"][self.T])
        n = self.ras.flat(fr["N"]); self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        P, U = part["v"][part["f"][self.T]], fr["uv"]; a3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1); d1, d2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        pidt = part["pid"][self.T]; k = len(kit.pieces); s = np.sqrt(np.bincount(pidt, a3, k) / np.maximum(np.bincount(pidt, a2, k), 1e-12)) / size; self.texel = s[self.pid]; m = len(self.pid)
        self.h = np.zeros(m, np.float32); self.col = np.full((m, 3), 0.8, np.float32); self.rough = np.full(m, 0.7, np.float32); self.metal = np.zeros(m, np.float32); self.ao = np.ones(m, np.float32); self.alpha = np.ones(m, np.float32)
        self.nw = self.n.copy()
        for i, p in enumerate(kit.pieces):
            if p["hi"] is not None:
                q = np.where(self.pid == i)[0]; H = p["hi"]
                if len(q):
                    v = X.sample_image(np.asarray(H, np.float32), np.clip(self.st[q, 1], 0, 1) * (H.shape[1] - 1), np.clip(self.st[q, 0], 0, 1) * (H.shape[0] - 1)); self.nw[q] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def sel(self, *names):
        ids = [i for i, p in enumerate(self.kit.pieces) if p["name"] in names]; return np.where(np.isin(self.pid, ids))[0]

    def noise(self, cell_px, seed, octaves=1, gain=0.5):
        return self.X.smooth_noise((self.size, self.size), cell_px, seed, octaves, gain)[self.mask]

    def save(self, name, tint=True, detail=1.0, **kw):
        X = self.X; n = self.ras.image(X.to_tangent(self.ras, self.fr, self.nw)); n[~self.mask] = (0, 0, 1); tx = self.ras.image(self.texel, 0.001); n = X.add_height(n, self.ras.image(self.h), tx, self.mask, detail)
        im = self.ras.image; return X.save_maps(name, im(self.col, 0.5), n, im(self.rough, 0.7), im(self.metal), im(self.ao, 1), self.mask, im(self.alpha, 1) if tint else None, **kw)


def rows_of(P):
    """Normals of a dense (nu, nv, 3) grid by finite differences; u is periodic if the first and last columns nearly touch."""
    wrap = np.linalg.norm(P[0] - P[-1]).max() < 1e-9 if len(P) > 2 else False
    du = np.gradient(P, axis=0) if not wrap else np.concatenate([(P[1:2] - P[-2:-1]) / 2, np.gradient(P, axis=0)[1:-1], (P[1:2] - P[-2:-1]) / 2]); dv = np.gradient(P, axis=1); n = np.cross(du, dv); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------------------------ shoes, built
SHOE_RECT = dict(wall=(0.008, 0.872, 0.992, 0.992), upper=(0.008, 0.420, 0.992, 0.862), collar=(0.008, 0.340, 0.992, 0.410), bottom=(0.008, 0.008, 0.440, 0.170), tongue=(0.450, 0.008, 0.640, 0.170),
                 lace=(0.650, 0.008, 0.800, 0.170), sock=(0.810, 0.008, 0.992, 0.170), bottom_n=(0.0, 0.0, 1.0, 1.0))


def build_shoe(kit: Kit, side, foot, legs, nu=46, nv=8, laces=True, detail=2):
    """One shoe in world space. legs: [(z, centre, radius)] of the ankle for the sock. detail 2, 1, 0 = LOD0..2."""
    S = Shoe(); m = lambda P: mm_to_foot(P, side, foot); right = side == "r"; u = np.linspace(0, 1, nu, endpoint=False); su = np.linspace(0, 1, nu + 1); ud = np.linspace(0, 1, 385); vd = np.linspace(0, 1, 49); fb, bb = f"foot_{side}", f"ball_{side}"
    ref = lambda P: np.asarray(P) * 0.001                                                    # painting works in the left shoe's frame
    def w(P):                                                                                  # the sole bends at the ball of the foot
        y = np.asarray(P).reshape(-1, 3)[:, 1]; b = np.clip((y - 190) / 38, 0, 1); b = b * b * (3 - 2 * b); return {fb: 1 - b, bb: b}
    prof = S.SOLE_LO if detail == 2 else [S.SOLE_LO[i] for i in ((0, 2, 4, 5) if detail == 1 else (0, 2, 5))]; dense = [tuple(np.array([np.interp(t, np.linspace(0, 1, len(S.SOLE_LO)), [p[k] for p in S.SOLE_LO]) for k in (0, 1)])) for t in np.linspace(0, 1, 25)]
    sv = np.array([p[1] for p in prof]) * 0.90; sv[-1] = 1.0; P = S.sole(u, prof); fl = right
    g = lambda name, P, rect, hi=None, **k: kit.grid(name, m(P), rect, w(P), hi=None if hi is None else _mir(rows_of(m(hi)), fl), ref=ref(P), flip=fl, **k)
    g("wall", P, SHOE_RECT["wall"], wrap=True, su=su, sv=sv)
    v = np.linspace(0, 1, nv) ** 0.92; Q = S.upper(u, v); dq = S.upper(ud % 1.0, vd); dq[-1] = dq[0]; g("upper", Q, SHOE_RECT["upper"], hi=dq, wrap=True, su=su, sv=v)
    st = ((1.8, 2.2), (6.0, 1.5), (9.0, -4.0), (9.5, -24.0)) if detail == 2 else ((4.0, 1.8), (9.5, -20.0)); C = np.concatenate([Q[:, -1:], S.collar(u, st)], 1); g("collar", C, SHOE_RECT["collar"], wrap=True, su=su)
    r = P[:, 0]; c = r.mean(0); c[2] = 0.0; kit.fan("bottom", m(r), m(c), SHOE_RECT["bottom"], w(np.vstack([r, c])), flip=not fl, plane=(m(np.array([2.0, 150, 0])), (m([0, 1e3, 0]) - m([0, 0, 0])) / np.linalg.norm(m([0, 1e3, 0]) - m([0, 0, 0])), (m([1e3, 0, 0]) - m([0, 0, 0])) / np.linalg.norm(m([1e3, 0, 0]) - m([0, 0, 0])), 0.31 * foot["k"]))
    if detail:
        T = S.tongue(7 if detail == 2 else 4, 5 if detail == 2 else 3); g("tongue", T, SHOE_RECT["tongue"], hi=S.tongue(65, 33))
    if laces and detail == 2:
        L, M = S.lace_rows(6); mid = S.tongue(65, 3)[:, 1]
        def strap(a, b, name="lace", lift=3.4, n=6, width=7.0):
            t = np.linspace(0, 1, n); p = a + (b - a) * t[:, None]; cr = np.array([np.interp(q, -mid[:, 1], mid[:, 2]) for q in -p[:, 1]]) + lift; k = np.sin(np.pi * t) ** 0.45; p[:, 2] = np.maximum(p[:, 2] + 1.6 * k, p[:, 2] * (1 - k) + cr * k); up = np.array([0, 0.45, 1.0]); G = ribbon(p, up, width, 1.3); G = np.stack([G[:, 0], G[:, 1], G[:, 2], G[:, 3]], 1); kit.grid("lace", m(G), SHOE_RECT["lace"], w(G), flip=not fl, sv=[0, 0.12, 0.88, 1], ref=ref(G))
        strap(L[0], M[0])
        for i in range(5):
            strap(M[i] + (0, 0, 0.2), L[i + 1], lift=2.6); strap(L[i] + (0, 0, 0.2), M[i + 1], lift=4.2)
        top = (L[5] + M[5]) / 2; top[2] = np.interp(-top[1], -mid[:, 1], mid[:, 2]) + 5.0                     # bow, tucked to the sides
        for sg, (dx, dy, dz) in ((1, (40, 16, -14)), (-1, (-38, 22, -14))):
            for loop in (1, 0):
                e = top + np.array([dx, dy, dz]) * (1.0 if loop else 0.82) + (0, -26 * (1 - loop), 6 * loop); c1 = top + (e - top) * 0.5 + (0, 0, 13); p = np.stack([(1 - t) ** 2 * top + 2 * t * (1 - t) * c1 + t * t * e for t in np.linspace(0, 1, 6)]); p[:, 2] += 1.5 * loop; G = ribbon(p, np.array([0.15 * sg, 0.4, 1.0]), 6.6 if loop else 5.6, 1.2); kit.grid("lace", m(G), SHOE_RECT["lace"], w(G), flip=not fl, sv=[0, 0.12, 0.88, 1], ref=ref(G))
    # ribbed sock between shoe and trouser leg
    a = np.linspace(0, 2 * np.pi, 18 if detail == 2 else 9, endpoint=False); s = 1 if side == "l" else -1; slim = lambda z: np.interp(z, [0.10, 0.14, 0.20], [1.0, 0.90, 0.74]); ring = np.stack([np.stack([c[0] + s * (r[0] + 0.0022) * slim(z) * np.cos(a), c[1] + (r[1] + 0.0022) * slim(z) * np.sin(a), np.full(len(a), z)], 1) for z, c, r in legs], 1); zz = np.array([l[0] for l in legs]); k = np.clip((np.tile(zz, len(a)) - 0.085) / 0.06, 0, 1); kit.grid("sock", ring, SHOE_RECT["sock"], {fb: 1 - k, f"calf_{side}": k}, wrap=True, flip=fl)


def _mir(n, flip):
    return -n if flip else n


def leg_rings(v, f, W, ix, side, heights):
    """Ellipses round the bare ankle at the given heights."""
    e = R.edges_of(f); m = W[:, [ix[f"calf_{side}"], ix[f"foot_{side}"]]].sum(1) > 0.6; out = []
    for h in heights:
        a, b = v[e[:, 0]], v[e[:, 1]]; q = ((a[:, 2] - h) * (b[:, 2] - h) < 0) & m[e[:, 0]] & m[e[:, 1]]; p = a[q] + (b[q] - a[q]) * ((h - a[q, 2]) / (b[q, 2] - a[q, 2]))[:, None]; lo, hi = p.min(0), p.max(0); out.append((h, (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2))
    return out


def paint_shoe(C: Canvas, name):
    """Suede upper with stitched panels, gum cupsole with foxing, tread, laces, sock."""
    X = C.X; ss = X.smoothstep; S = Shoe(); from rider_cut import poly_dist
    n1, n2, n3 = C.noise(2.2, 1), C.noise(7, 2, 2), C.noise(46, 3, 3); uy = lambda u: S.o(u)[:, 1]
    def stitch(i, d, s, pitch=0.0032, w=0.0006, h=0.00035):
        f = (s / pitch) % 1; a = np.sqrt(np.clip(1 - (d / w) ** 2, 0, 1)) * np.clip((0.36 - np.abs(f - 0.5)) / 0.1, 0, 1); C.h[i] += h * a - 0.0003 * np.exp(-(d / (2.2 * w)) ** 2); return a
    # upper
    i = C.sel("upper"); u, v = C.st[i, 0], C.st[i, 1]; q = S.o(u % 1.0); y = q[:, 1]; lat = u < S.toe; z = C.pos[i, 2] * 1000; per = S.o.length; sgn = np.where(lat, 1.0, -1.0); a = np.abs(u - S.toe) * per * sgn                                                      # mm along the outline from the toe
    flat = np.stack([np.where(lat, 1, -1) * 0 + np.abs(a), v * 86.0], 1) * 0.001                    # approximate unrolled side, metres
    nap = np.zeros(len(n1), np.float32); nap[i] = 0.55 * X.noise3(C.pos[i], 0.0016, 31, 2) + 0.55 * X.noise3(C.pos[i] * (1, 0.45, 1), 0.0060, 32, 2); n3 = n3.copy(); n3[i] = X.noise3(C.pos[i], 0.034, 33, 3); C.col[i] = (0.86 + 0.045 * nap[i] + 0.050 * n3[i])[:, None]; C.rough[i] = 0.93 + 0.03 * n1[i]; C.h[i] += 0.00006 * nap[i] + 0.00012 * n2[i]
    toe_len = float(a[lat].max()) if lat.any() else 380.0; along = lambda yy: np.interp(yy, *_outline_arc(S))         # y (mm) -> arc length from the toe tip, lateral
    P2 = np.stack([np.interp(np.abs(a), _outline_arc(S)[1][::-1], _outline_arc(S)[0][::-1]), v * 86.0], 1) * 0.001     # (y from the heel, height on the side) in metres
    thread = np.zeros(len(i)); panel = np.zeros(len(i))
    def seam(pts, both=True, step=0.0007, inside=1, rows=(0.0022, 0.0052)):
        c = np.array(pts, float) * 0.001; c = np.stack([CubicSpline(np.linspace(0, 1, len(c)), c[:, k])(np.linspace(0, 1, 60)) for k in (0, 1)], 1); d, s, zz = poly_dist(P2.astype(np.float64), c); sd = d * zz * inside; C.h[i] += step * ss(-0.0004, 0.0005, sd) * np.exp(-np.clip(sd, 0, 1) / 0.030); C.ao[i] *= 1 - 0.42 * np.exp(-((sd + 0.0005) / 0.0010) ** 2); C.col[i] *= (1 - 0.20 * np.exp(-((sd + 0.0004) / 0.0010) ** 2))[:, None]
        for r in rows:
            thread[:] = np.maximum(thread, stitch(i, np.abs(sd - r), s))
        return sd
    seam([(214, 100), (228, 72), (236, 42), (238, 14), (238, -6)], inside=-1)                   # toe cap over the vamp
    seam([(4, 92), (34, 74), (58, 44), (74, 14), (78, -6)], inside=1)                             # heel counter
    seam([(218, 78), (190, 70), (160, 70), (132, 66), (112, 46), (100, 18), (96, -6)], inside=1, rows=(0.0022,))          # eyestay and quarter
    # road wedge on the side: the emblem's road, light leather
    yy, hh = P2[:, 0] * 1000, P2[:, 1] * 1000; t = np.clip((66 - hh) / 72, 0, 1.1); cx = 150 - 42 * t; half = 2.2 + 10.5 * t; dd = half - np.abs(yy - cx); on = ss(-0.35, 0.35, dd) * (hh < 66); dash = (np.abs(yy - cx) < 0.7 + 0.6 * t) & (np.floor(t * 7.0) % 2 == 0); on2 = on * (1 - dash); C.h[i] += 0.0006 * on2; C.col[i] = C.col[i] * (1 - on2[:, None]) + on2[:, None] * np.array([0.90, 0.86, 0.77]) * (0.97 + 0.04 * n2[i])[:, None]; C.alpha[i] *= 1 - on2; C.rough[i] = C.rough[i] * (1 - on2) + 0.62 * on2; thread = np.maximum(thread, stitch(i, np.abs(dd - 1.5) * 0.001, hh * 0.001) * (hh < 64)); C.ao[i] *= 1 - 0.3 * np.exp(-(dd / 0.9) ** 2)
    # padded collar and eyelets
    pad = ss(0.70, 0.80, v) * (1 - ss(0.95, 1.0, v)) * (1 - ss(118, 134, y)); C.h[i] += 0.0016 * pad; C.ao[i] *= 1 - 0.25 * np.exp(-((v - 0.70) / 0.018) ** 2) * (y < 126)
    ul, um = S.at_l(np.linspace(252, 158, 6)), S.at_m(np.linspace(252, 158, 6))
    for uc in np.r_[ul, um]:
        r = np.hypot((u - uc) * per, (v - 0.93) * 86); C.h[i] += 0.0006 * np.exp(-((r - 3.0) / 0.9) ** 2) - 0.0012 * (r < 2.2); hole = ss(2.5, 2.0, r); C.col[i] *= (1 - 0.85 * hole)[:, None]; C.ao[i] *= 1 - 0.8 * hole
    # wear: ollie side, toe, grip-tape dust near the sole
    scuff = ss(0.25, 0.75, n3[i] + 0.35 * n1[i]) * (ss(195, 235, y) * (1 - ss(0.45, 0.75, v)) + 0.35 * np.exp(-(((v - 0.10) / 0.10) ** 2))); C.col[i] = C.col[i] + (0.98 - C.col[i]) * (0.35 * scuff * C.alpha[i])[:, None]; C.rough[i] -= 0.10 * scuff; dirt = np.exp(-(v / 0.085)) * (0.65 + 0.35 * n2[i]); C.col[i] *= (1 - 0.40 * dirt)[:, None]; C.ao[i] *= 1 - 0.35 * np.exp(-(v / 0.035) ** 2)
    C.col[i] = C.col[i] * (1 - 0.85 * thread[:, None]) + 0.85 * thread[:, None] * np.array([0.86, 0.79, 0.66]); C.alpha[i] *= 1 - 0.9 * thread
    # gum cupsole: v 0..0.9 is the wall, above it the shelf under the upper
    i = C.sel("wall"); u, v = C.st[i, 0], C.st[i, 1] / 0.9; s = u * S.o.length * 0.001; y = S.o(u % 1.0)[:, 1]; g = np.array([0.700, 0.462, 0.248]); C.col[i] = g * (0.97 + 0.05 * n3[i] + 0.03 * n1[i])[:, None]; C.rough[i] = 0.58 + 0.08 * n2[i]; C.alpha[i] = 0
    C.h[i] -= 0.0010 * np.exp(-((v - 0.80) / 0.030) ** 2); a = np.sqrt(np.clip(1 - ((v - 0.80) / 0.028) ** 2, 0, 1)) * np.clip((0.34 - np.abs((s / 0.0048) % 1 - 0.5)) / 0.08, 0, 1); C.h[i] += 0.0011 * a; C.col[i] = C.col[i] * (1 - a[:, None]) + a[:, None] * np.array([0.88, 0.80, 0.64]); C.h[i] -= 0.0007 * np.exp(-((v - 0.44) / 0.020) ** 2); C.ao[i] *= (1 - 0.35 * np.exp(-((v - 0.44) / 0.03) ** 2)) * (1 - 0.3 * np.exp(-((v - 0.80) / 0.05) ** 2)) * (1 - 0.55 * ss(0.99, 1.06, v))
    fox = ss(0.05, 0.10, v) * (1 - ss(0.38, 0.41, v)); C.h[i] += 0.00035 * fox * np.sign(np.sin(s * 2 * np.pi / 0.0042)) * np.clip(ss(228, 240, y) + ss(26, 16, y), 0, 1) + 0.00012 * fox * np.sin((s + v * 0.02) * 2 * np.pi / 0.0026)
    dirt = np.clip(np.exp(-(v / 0.16)) * 0.75 + 0.35 * ss(0.15, 0.7, n3[i] + 0.4 * n2[i]) + 0.4 * np.exp(-((v - 0.44) / 0.03) ** 2), 0, 1); C.col[i] *= (1 - 0.55 * dirt[:, None] * np.array([0.85, 0.95, 1.0])); C.rough[i] += 0.22 * dirt
    # the rest
    i = C.sel("collar"); v = C.st[i, 1]; mesh = np.sin(C.st[i, 0] * S.o.length / 1.9 * np.pi) * np.sin(v * 34); C.col[i] = (0.62 + 0.05 * n1[i] + 0.03 * mesh)[:, None]; C.h[i] += 0.00010 * mesh; C.ao[i] = 1 - 0.80 * ss(0.30, 0.95, v); C.rough[i] = 0.9
    i = C.sel("bottom"); x, y = C.pos[i, 0], C.pos[i, 1]; t = np.abs(((y + np.abs(((x / 0.013) % 2) - 1) * 0.008) / 0.0052) % 1 - 0.5) * 2; C.col[i] = np.array([0.60, 0.40, 0.22]) * (0.60 + 0.35 * ss(0.3, 0.7, t) + 0.06 * n2[i])[:, None]; C.h[i] += 0.0012 * ss(0.35, 0.65, t); C.rough[i] = 0.78; C.ao[i] = 0.6 + 0.4 * ss(0.2, 0.7, t); C.alpha[i] = 0
    i = C.sel("tongue"); st = C.st[i]; C.col[i] = (0.80 + 0.05 * n2[i] + 0.03 * n1[i])[:, None]; C.h[i] += 0.0001 * n1[i] + 0.0009 * ss(0.03, 0.08, np.minimum(st[:, 1], 1 - st[:, 1])); C.ao[i] = 0.45 + 0.55 * ss(0.62, 0.95, st[:, 0]); C.rough[i] = 0.92
    i = C.sel("lace"); st = C.st[i]; wv = np.sin((st[:, 0] * 9 + np.abs(st[:, 1] - 0.5) * 1.2) * 2 * np.pi) * np.sin(st[:, 1] * 7 * np.pi); C.col[i] = np.array([0.86, 0.81, 0.70]) * (0.93 + 0.07 * wv + 0.05 * n2[i])[:, None]; C.h[i] += 0.00018 * wv; C.alpha[i] = 0; C.rough[i] = 0.85; C.ao[i] = 0.72 + 0.28 * np.sin(np.pi * np.clip(st[:, 1], 0, 1)) ** 0.5
    i = C.sel("sock"); st = C.st[i]; rb = np.abs(np.sin(st[:, 0] * 44 * np.pi)); C.col[i] = np.array([0.80, 0.78, 0.74]) * (0.82 + 0.16 * rb + 0.04 * n2[i])[:, None]; C.h[i] += 0.0005 * rb; C.alpha[i] = 0; C.rough[i] = 0.93; C.ao[i] = 0.55
    return C.save(name, q_base=88, q_normal=87, q_orm=82)


def _outline_arc(S):
    """(y descending from the toe, arc length from the toe tip) on the lateral side, for unrolling the shoe's flank."""
    if not hasattr(S, "_arc"):
        u = np.linspace(0, S.toe, 400); q = S.o(u); s = (S.toe - u) * S.o.length; o = np.argsort(q[:, 1]); S._arc = (q[o, 1], s[o])
    return S._arc
