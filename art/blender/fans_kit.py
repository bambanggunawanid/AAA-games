"""Tools for the roadside crowd (fans.py): posed MakeHuman bodies, garments cut from them and draped, soft shapes from distance fields.

Blender axes: Z up, the person faces -Y, the person's left hand is at +X.  A mesh is a dict: v (n,3), f (m,3), uv (m,3,2) per corner,
p0 (n,3) the point in the straight A-pose (or any local frame a pattern needs), wr / wl (n,) weight of the right / left arm,
ed (n,) distance to the edge of the garment."""
from __future__ import annotations
import math, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
from scipy.spatial import cKDTree
import rider_lib as R
from rider_lib import log, rot, rot_between
import rider_tex as X

unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)
ss = X.smoothstep


# ------------------------------------------------------------------------------------------------ mesh dicts
def mesh(v, f, uv=None, p0=None, wr=None, wl=None, ed=1.0):
    v = np.asarray(v, float); f = np.asarray(f, int); n = len(v)
    return dict(v=v, f=f, uv=np.zeros((len(f), 3, 2)) if uv is None else np.asarray(uv, float), p0=v.copy() if p0 is None else np.asarray(p0, float),
                wr=np.zeros(n) if wr is None else np.broadcast_to(np.asarray(wr, float), (n,)).copy(), wl=np.zeros(n) if wl is None else np.broadcast_to(np.asarray(wl, float), (n,)).copy(),
                ed=np.broadcast_to(np.asarray(ed, float), (n,)).copy())


VA = ("v", "p0", "wr", "wl", "ed")


def merge(ms):
    off = np.cumsum([0] + [len(m["v"]) for m in ms]); out = {k: np.concatenate([m[k] for m in ms]) for k in VA}
    out["f"] = np.concatenate([m["f"] + o for m, o in zip(ms, off)]); out["uv"] = np.concatenate([m["uv"] for m in ms]); return out


def take(m, faces):
    """Sub-mesh of some faces, unused vertices dropped."""
    f = m["f"][faces]; used, inv = np.unique(f, return_inverse=True); out = {k: m[k][used] for k in VA}; out["f"] = inv.reshape(-1, 3); out["uv"] = m["uv"][faces]; return out


def clip(m, s):
    """Keep the part of a triangle mesh where the per-vertex field s is positive; new edge points lie exactly on s = 0."""
    s = np.where(np.abs(s) < 1e-7, 1e-7, s); f = m["f"]; k = (s[f] > 0).sum(1); full = f[k == 3]; uvf = m["uv"][k == 3]; new = {}; add = {a: [] for a in VA}; nv = len(m["v"]); F, U = [], []
    def cut(a, b):
        key = (min(a, b), max(a, b)); t = s[a] / (s[a] - s[b])
        if key not in new:
            new[key] = nv + len(new)
            for q in VA: add[q].append(m[q][a] + (m[q][b] - m[q][a]) * t)
        return new[key], t
    for i in np.where((k == 1) | (k == 2))[0]:
        t, u = f[i], m["uv"][i]; P, Q = [], []
        for j in range(3):
            a, b = t[j], t[(j + 1) % 3]; ua, ub = u[j], u[(j + 1) % 3]
            if s[a] > 0: P.append(a); Q.append(ua)
            if (s[a] > 0) != (s[b] > 0): c, w = cut(a, b); P.append(c); Q.append(ua + (ub - ua) * w)
        for j in range(1, len(P) - 1): F.append((P[0], P[j], P[j + 1])); U.append((Q[0], Q[j], Q[j + 1]))
    out = {q: np.concatenate([m[q], np.array(add[q]).reshape((-1,) + m[q].shape[1:])]) for q in VA}; out["f"] = np.concatenate([full, np.array(F, int).reshape(-1, 3)]); out["uv"] = np.concatenate([uvf, np.array(U).reshape(-1, 3, 2)])
    return take(out, np.arange(len(out["f"])))


def biggest(m, least=0.15):
    """Drop loose crumbs."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    e = R.edges_of(m["f"]); n = len(m["v"]); lab = connected_components(sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]; c = np.bincount(lab); return take(m, np.where((c[lab] > least * c.max())[m["f"][:, 0]])[0])


def transform(m, M):
    m = dict(m); m["v"] = m["v"] @ M[:3, :3].T + M[:3, 3]; return m


def grid(G, wrap=False, flip=False, uvbox=(0, 0, 1, 1), p0=None):
    """Mesh from a (rows, cols, 3) lattice; uv runs over uvbox (u along the columns)."""
    G = np.asarray(G, float); r, c = G.shape[:2]; n = c if wrap else c - 1; i, j = np.meshgrid(np.arange(r - 1), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); jj = (j + 1) % c; q = np.stack([i * c + j, i * c + jj, (i + 1) * c + jj, (i + 1) * c + j], 1)
    a, b, x, y = uvbox; U = lambda ii, jj: np.stack([a + (x - a) * jj / n, b + (y - b) * ii / (r - 1)], -1); uq = np.stack([U(i, j), U(i, j + 1), U(i + 1, j + 1), U(i + 1, j)], 1)
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); uv = np.concatenate([uq[:, [0, 1, 2]], uq[:, [0, 2, 3]]])
    if flip: f = f[:, ::-1]; uv = uv[:, ::-1]
    return mesh(G.reshape(-1, 3), f, uv, None if p0 is None else np.asarray(p0).reshape(-1, 3))


def box(lo, hi, M=np.eye(4)):
    """Six faces with own corners (hard edges), uv in a 3 x 2 cross; p0 = local coordinates."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); ms = []
    for k in range(6):
        ax = k // 2; s = 1 if k % 2 else 0; a, b = [(1, 2), (2, 0), (0, 1)][ax]; P = []
        for u, w in ((0, 0), (1, 0), (1, 1), (0, 1)):
            q = np.empty(3); q[ax] = hi[ax] if s else lo[ax]; q[a] = hi[a] if u else lo[a]; q[b] = hi[b] if w else lo[b]; P.append(q)
        f = np.array([[0, 1, 2], [0, 2, 3]]) if s else np.array([[2, 1, 0], [3, 2, 0]]); t = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float) * [0.32, 0.48] + [(k % 3) / 3 + .005, (k // 3) / 2 + .01]; ms.append(mesh(P, f, t[f]))
    m = merge(ms); m["p0"] = m["v"].copy(); return transform(m, M)


def lathe(prof, n=24, M=np.eye(4), sx=1.0, sy=1.0, flip=False):
    """prof: (r, z) rows from top to bottom."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False); G = np.array([[(r * math.cos(t) * sx, r * math.sin(t) * sy, z) for t in a] for r, z in prof]); m = grid(G, True, flip); m["p0"] = m["v"].copy(); return transform(m, M)


def frame(o, x=None, y=None, z=None):
    """4x4 with origin o; two of the axes given, the first one exactly."""
    if z is not None and x is not None: z = unit(z); y = unit(np.cross(z, x)); x = np.cross(y, z)
    elif z is not None: z = unit(z); y = unit(np.asarray(y, float) - z * (z @ y)); x = np.cross(y, z)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, o; return M


# ------------------------------------------------------------------------------------------------ distance fields
def marching(field, lo, hi, h, smooth=1):
    """field(points) -> distance, negative inside.  Triangles of the zero surface, outward."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]; P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); D = np.asarray(field(P)).reshape(n)
    if smooth:
        from scipy import ndimage as ndi
        D = ndi.gaussian_filter(D, smooth * 0.6)
    D[[0, -1]] = np.maximum(D[[0, -1]], h); D[:, [0, -1]] = np.maximum(D[:, [0, -1]], h); D[:, :, [0, -1]] = np.maximum(D[:, :, [0, -1]], h)
    v, f, _, _ = marching_cubes(D, 0.0, spacing=(h, h, h)); v = v + lo
    if (np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) < 0: f = f[:, ::-1]
    return mesh(v, f)


def capsule_d(P, a, b, ra, rb=None, squash=None):
    """Distance to a cone with round ends; squash = (axis, factor) flattens it."""
    rb = ra if rb is None else rb; a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((P - a) @ d) / max(d @ d, 1e-12), 0, 1); q = P - a - t[:, None] * d
    if squash is not None: n, k = unit(squash[0]), squash[1]; q = q + (q @ n)[:, None] * n * (1 / k - 1)
    return np.linalg.norm(q, axis=1) - (ra + (rb - ra) * t)


def tube_d(P, pts, rad, squash=None):
    pts = np.asarray(pts, float); rad = np.broadcast_to(np.asarray(rad, float), (len(pts),)); d = np.full(len(P), 9.0)
    for i in range(len(pts) - 1): d = np.minimum(d, capsule_d(P, pts[i], pts[i + 1], rad[i], rad[i + 1], squash))
    return d


def smin(a, b, k): h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)


def ellipsoid_d(P, c, r): q = (P - np.asarray(c)) / np.asarray(r); k = np.linalg.norm(q, axis=1); return (k - 1) * np.min(r)


# ------------------------------------------------------------------------------------------------ the body
def knots(u): return np.max([ss(0.040, 0.022, np.linalg.norm(u - c, axis=1)) for c in ((.324, .698), (.436, .698), (.380, .566))], 0)


class Body:
    """Morphed body in the A-pose (v0) and in the cheering pose (v), feet on the ground, shoulders over the origin."""

    def __init__(self, spec):
        raw, f, ft, vt = R.load_base(); vb = R.to_blender(R.morph(raw, spec["targets"])); used = np.unique(f); lo, hi = vb[used, 2].min(), vb[used, 2].max(); vb = (vb - (0, 0, lo)) * (spec["height"] / (hi - lo)); self.spec, self.f, self.ft, self.vt = spec, f, ft, vt
        self.rig = r = R.Rig.from_mpfb(vb, R.joint_cubes()); self.W = R.weights_matrix(r.names, len(vb)); self.v0 = vb; self.nb = nb = used.max() + 1
        self.G = self._pose(spec["pose"]); v = R.skin(vb, self.W, self.G); T = np.zeros(3); sh = 0.5 * (self.at("upperarm_l") + self.at("upperarm_r")); T[:2] = -sh[:2]; T[2] = spec.get("sole", 0.024) - v[:nb, 2].min(); self.G[:, :3, 3] += T; self.v = v = v + T
        u = np.zeros((nb, 2)); u[f.ravel()] = vt[ft.ravel()]; v[:nb] = R.smooth(v[:nb], R.edges_of(f), 80, 0.6, knots(u))                       # everybody is dressed: no nipples or navel to press through the cloth
        self.arm = {s: self._armw(s) for s in "lr"}; self.groups = self._groups(); from rider_head import Head
        self.H = Head(dict(v0=vb[:nb], f=f, ft=ft, vt=vt, W=self.W[:nb], names=np.array(r.names))); self.hs = self.H.sx / 0.0756; self.Gh = self.G[r.idx["head"]]
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        e = R.edges_of(ft); lab = connected_components(sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(vt),) * 2), directed=False)[1][ft[:, 0]]; U = vt[ft].mean(1); at = lambda u, w: lab[np.argmin(((U - (u, w)) ** 2).sum(1))]
        self.inner = np.isin(lab, [at(.84, .08), at(.042, .59), at(.12, .59)])

    def at(self, n, tail=False):
        i = self.rig.idx[n]; return (self.G[i] @ np.append(self.rig.tail(n) if tail else self.rig.head(n), 1))[:3]

    def wsum(self, *keys): return self.W[:, [i for i, n in enumerate(self.rig.names) if any(n.startswith(k) for k in keys)]].sum(1)

    def _armw(self, s):
        """0 at the shoulder, 1 from the elbow on.  Short people get a slower rise: the engine turns every arm about the same height."""
        ks = [f"lowerarm_{s}", f"hand_{s}"] + [f"{k}_0{i}_{s}" for k in ("index", "middle", "ring", "pinky", "thumb") for i in (1, 2, 3)]; low = self.W[:, [self.rig.idx[k] for k in ks]].sum(1); up = self.W[:, self.rig.idx[f"upperarm_{s}"]]; a, b, c = (self.rig.head(f"{k}_{s}") for k in ("upperarm", "lowerarm", "hand")); ax = b - a; t = np.clip((self.v0 - a) @ ax / (ax @ ax), 0, 1); w = low + up * t
        e = self.spec.get("elbow", 1.0)
        if e < 1: q = np.clip((self.v0 - b) @ (c - b) / ((c - b) @ (c - b)), 0, 1); w = up * t * e + low * (e + (1 - e) * q)
        return np.clip(w, 0, 1)

    def _pose(self, pose):
        r = self.rig; G = np.zeros((len(r.names), 4, 4))
        for i, n in enumerate(r.names):
            p = r.parent[i]; h = r.M[i, :3, 3]; H = h if p < 0 else (G[p] @ np.append(h, 1))[:3]; D = np.eye(3) if p < 0 else G[p][:3, :3].copy(); k, s = (n[:-2], n[-1]) if n[-2:] in ("_l", "_r") else (n, ""); m = np.array([-1.0 if s == "r" else 1.0, 1, 1]); arm = pose.get("arm_" + s, {}); d0 = D @ r.M[i, :3, 1]
            if k in ("upperarm", "lowerarm", "hand", "clavicle") and k in arm:
                want = unit(np.array(arm[k], float) * m); D = rot_between(d0, want) @ D
                if k == "upperarm": D = rot(want, (-1 if s == "r" else 1) * arm.get("twist", 0)) @ D
                if k == "lowerarm" and "palm" in arm:
                    c = self._palm(s); c = D @ c; w = np.array(arm["palm"], float) * m; c = unit(c - want * (c @ want)); w = unit(w - want * (w @ want)); a = math.degrees(math.atan2(np.cross(c, w) @ want, c @ w)); D = rot(want, a) @ D
            elif k in ("foot", "ball"): D = rot("z", pose.get("yaw_" + s, 0))
            elif k[:-3] in ("thumb", "index", "middle", "ring", "pinky") and "curl" in arm:
                c = arm["curl"]; c = c.get(k[:-3], c.get("all", 0)) if isinstance(c, dict) else c; pn = G[r.idx[f"hand_{s}"]][:3, :3] @ self._palm(s)
                if k[:-3] == "thumb": across = G[r.idx[f"hand_{s}"]][:3, :3] @ unit(r.head(f"pinky_01_{s}") - r.head(f"index_01_{s}")); pn = unit(pn * 0.6 + across)
                D = rot(np.cross(d0, pn), c * (0.45 if k[:-3] == "thumb" else 1.0)) @ D
            elif n in pose:
                for ax, a in pose[n]: D = rot(ax, a) @ D
            G[i] = np.eye(4); G[i, :3, :3] = D; G[i, :3, 3] = H - D @ h
        return G

    def _palm(self, s):
        r = self.rig; h, a, b = (r.head(f"{k}_{s}") for k in ("hand", "index_01", "pinky_01")); n = unit(np.cross(a - h, b - h)); d = np.array([-0.7 if s == "l" else 0.7, 0, -0.7]); return n if n @ d > 0 else -n

    def hand(self, s):
        """Grip point in the palm, direction of the fingers, palm normal, thumb direction in the posed state."""
        r = self.rig; D = self.G[r.idx[f"hand_{s}"]][:3, :3]; pn = D @ self._palm(s); k = 0.5 * (self.at(f"middle_01_{s}") + self.at(f"ring_01_{s}")); h = self.at(f"hand_{s}"); d = unit(k - h); th = unit(self.at(f"index_01_{s}") - self.at(f"pinky_01_{s}")); return k + pn * 0.027 * self.spec["height"] / 1.75 - d * 0.004, d, pn, th

    def _groups(self):
        g, out = "", {}
        with open(R.mp_file("3dobjs/base.obj")) as fh:
            for line in fh:
                if line.startswith("g "): g = line.split()[1]
                elif line.startswith("f ") and g in ("helper-l-eye", "helper-r-eye", "helper-upper-teeth", "helper-lower-teeth", "helper-tongue"): out.setdefault(g[7:], []).append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
        return {k: np.array(v) for k, v in out.items()}

    def full(self, level=1):
        """Body skin as a triangle mesh dict with field 'W' (weights), subdivided `level` times."""
        f, ft = self.f, self.ft; n = self.nb; A = np.concatenate([self.v[:n], self.v0[:n], self.arm["r"][:n, None], self.arm["l"][:n, None], self.W[:n]], 1); vt = self.vt; inner = self.inner
        for _ in range(level): S, q = R.subdiv(f, len(A)); St, qt = R.subdiv(ft, len(vt)); A = S @ A; vt = St @ vt; f, ft = q, qt; inner = np.tile(inner, 4)
        t = R.tri_of(f); m = mesh(A[:, :3], t, vt[R.tri_of(ft)], A[:, 3:6], A[:, 6], A[:, 7]); return m, A[:, 8:], np.concatenate([inner, inner])

    def extra(self, k):
        q = self.groups[k]; m = mesh(self.v, R.tri_of(q), None, self.v0); return take(m, np.arange(len(m["f"])))


# ------------------------------------------------------------------------------------------------ cloth
def bl(name, m, smooth=True):
    import dk
    o = dk.mesh_from_arrays(name, m["v"], m["f"], smooth=smooth); return o


def push_out(v, S, gap, it=1):
    for _ in range(it): c, n, d = S.signed(v); v = v + n * (np.clip(gap - d, 0, None) * (d > -0.045))[:, None]      # far "inside" is only the open end of another garment
    return v


def drape(m, solids, frames=36, pin=None, stiff=8.0, bend=0.4, mass=0.25, wind=(0, 0, 0), grow=0.0, gap=0.004, press=0.0, quality=6):
    """Blender's cloth solver: the given mesh is the rest shape, solids are (v, f) collision meshes. Returns the settled vertices."""
    import bpy, dk
    if os.environ.get("FANS_FAST"): return m["v"].copy()
    dk.reset(); s = bpy.context.scene; s.gravity = (0, 0, -9.81); s.frame_start = 1; s.frame_end = frames
    for i, (v, f) in enumerate(solids):
        c = dk.mesh_from_arrays(f"solid{i}", v, R.tri_of(f)); q = c.modifiers.new("c", "COLLISION"); c.collision.thickness_outer = gap; c.collision.thickness_inner = 0.02; c.collision.cloth_friction = 12; c.collision.damping = 0.6
    o = bl("cloth", m); md = o.modifiers.new("cloth", "CLOTH"); st = md.settings; st.quality = quality; st.mass = mass; st.tension_stiffness = st.compression_stiffness = stiff; st.shear_stiffness = stiff * 0.5; st.bending_stiffness = bend; st.air_damping = 2.0; st.tension_damping = st.compression_damping = 8; st.shrink_min = -grow
    if press: st.use_pressure = True; st.uniform_pressure_force = press
    md.collision_settings.use_collision = True; md.collision_settings.distance_min = gap; md.collision_settings.collision_quality = 3; md.collision_settings.use_self_collision = False; md.point_cache.frame_start = 1; md.point_cache.frame_end = frames
    if pin is not None:
        g = o.vertex_groups.new(name="pin")
        for w in np.unique(np.round(pin, 2)):
            if w > 0: g.add(np.where(np.round(pin, 2) == w)[0].tolist(), float(w), "REPLACE")
        st.vertex_group_mass = "pin"; st.pin_stiffness = 1.0
    if any(wind):
        w = np.asarray(wind, float); bpy.ops.object.effector_add(type="WIND"); e = bpy.context.object; from mathutils import Vector
        e.rotation_euler = Vector(w).to_track_quat("Z", "Y").to_euler(); e.field.strength = float(np.linalg.norm(w)); e.field.noise = 2.0; e.field.flow = 0.3
    for k in range(1, frames + 1): s.frame_set(k)
    ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); a = np.empty(len(m["v"]) * 3, np.float32); ev.data.vertices.foreach_get("co", a); v = a.reshape(-1, 3).astype(float); bad = ~np.isfinite(v).all(1)
    if bad.any(): log("cloth blew up", bad.sum()); v[bad] = m["v"][bad]
    return v


def hems(m, thick=0.003, depth=0.020, only=None, inset=0.35):
    """Turns every open edge in: a lip of `thick`, then a band going back up inside, so that no edge is paper thin."""
    m = dict(m); m["v"] = v = m["v"].copy(); f = m["f"]
    for L in R.boundary_loops(f):                                       # a sewn edge does not ripple like a torn one
        if len(L) > 8 and (only is None or only(v[L])):
            q = v[L]
            for _ in range(10): q = 0.4 * q + 0.3 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
            v[L] = q
    v[:] = R.smooth(v, R.edges_of(f), 2, 0.5, (m["ed"] < 0.012) * 1.0); n = R.vertex_normals(v, f); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); ms = [m]; cen = {}
    fv = v[f].mean(1); acc = np.zeros_like(v); cnt = np.zeros(len(v))
    for k in range(3): np.add.at(acc, f[:, k], fv); np.add.at(cnt, f[:, k], 1)
    acc /= np.maximum(cnt, 1)[:, None]
    for L in R.boundary_loops(f):
        if len(L) < 8 or (only is not None and not only(v[L])): continue
        p, q = v[L], n[L]; t = np.roll(p, -1, 0) - np.roll(p, 1, 0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); d = acc[L] - p; d -= t * (d * t).sum(1, keepdims=True); d -= q * (d * q).sum(1, keepdims=True); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        for _ in range(4): d = 0.5 * d + 0.25 * (np.roll(d, 1, 0) + np.roll(d, -1, 0)); q = 0.5 * q + 0.25 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
        G = np.stack([p, p - q * thick - d * 0.001, p - q * (thick + depth * inset) + d * depth]); g = grid(G, True); a = np.tile(L, 3); g["p0"] = m["p0"][a] + np.repeat([0, 0, 1], len(L))[:, None] * 0; g["wr"] = m["wr"][a]; g["wl"] = m["wl"][a]; g["ed"][:] = 0
        # uv of the lip: the uv of the edge vertex
        first = {}; fl = f.ravel(); order = np.argsort(fl, kind="stable"); pos = np.searchsorted(fl[order], L); u = m["uv"].reshape(-1, 2)[order[pos]]; g["uv"] = np.tile(u, (3, 1))[g["f"]]
        fn = np.cross(g["v"][g["f"][:, 1]] - g["v"][g["f"][:, 0]], g["v"][g["f"][:, 2]] - g["v"][g["f"][:, 0]]); base = np.zeros(len(g["f"])); r0 = (g["f"] < len(L)).any(1)
        if (fn[r0] * (-np.tile(d, (3, 1)))[g["f"][r0, 0]]).sum() < 0: g["f"] = g["f"][:, ::-1]; g["uv"] = g["uv"][:, ::-1]
        ms.append(g)
    return weld(merge(ms))


def weld(m, eps=1e-6):
    key = np.round(m["v"] / eps).astype(np.int64); _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); f = inv[m["f"]]; ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]); out = {k: m[k][i] for k in VA}; out["f"] = f[ok]; out["uv"] = m["uv"][ok]; return out


def inflate(m, ease, it=6, S=None, gap=0.006, mask=None):
    e = R.edges_of(m["f"]); v = m["v"]; u = np.zeros((len(v), 2)); u[m["f"].ravel()] = m["uv"].reshape(-1, 2); knot = knots(u)
    if knot.max() > 0: v = R.smooth(v, e, 60, 0.6, knot)              # nipples and navel do not belong into cloth
    v = R.smooth(v, e, it, 0.5, mask); n = R.vertex_normals(v, m["f"]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); n = R.smooth(n, e, 4, 0.5); v = v + n * np.broadcast_to(ease, (len(v),))[:, None]; v = R.smooth(v, e, 3, 0.5)
    return push_out(v, S, gap, 2) if S is not None else v


def hang(v, zc, sel, slack=1.0, bins=48):
    """Below height zc the cloth falls straight from whatever sticks out above: radius per direction never shrinks downwards."""
    c = np.array([0.5 * (v[sel, 0].min() + v[sel, 0].max()), 0.5 * (v[sel, 1].min() + v[sel, 1].max())]); d = v[:, :2] - c; r = np.linalg.norm(d, axis=1); th = np.arctan2(d[:, 1], d[:, 0]); b = ((th + math.pi) / (2 * math.pi) * bins).astype(int) % bins; q = sel & (np.abs(v[:, 2] - zc) < 0.05); top = np.zeros(bins)
    np.maximum.at(top, b[q], r[q]); k = np.array([.25, .5, .25]); top[top == 0] = np.median(top[top > 0]); top = np.convolve(np.r_[top[-1], top, top[0]], k, "valid"); x = (th + math.pi) / (2 * math.pi) * bins - .5; i = np.floor(x).astype(int); w = x - i; want = (top[i % bins] * (1 - w) + top[(i + 1) % bins] * w) * slack
    t = ss(zc, zc - 0.10, v[:, 2]) * sel; rn = np.maximum(r, r + (want - r) * t); out = v.copy(); out[:, :2] = c + d * (rn / np.maximum(r, 1e-6))[:, None]; return out
