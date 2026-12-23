"""Sculpting and baking tools for the aliens (art/blender/aliens.py) and their boards (art/blender/hover.py).

Shapes are signed distance functions f(p) -> metres (negative inside), meshed with marching cubes into a dense "high" mesh and an
edge-collapsed "low" mesh.  One Sheet collects the pieces of one material: it unwraps and packs them, paints them by position, takes
the normals from the high meshes and hands out every LOD.  Metres, Blender axes (Z up, front -Y, the wearer's left +X).
"""
from __future__ import annotations
import math, os
import numpy as np
import bpy, bmesh
from scipy import ndimage as ndi
import dk
import rider_lib as R
import rider_tex as X
from rider_lib import log, Surface

ss = X.smoothstep
V3 = lambda *a: np.array(a, float)
unit = lambda v: np.asarray(v, float) / max(1e-12, np.linalg.norm(v))


# ------------------------------------------------------------------------------------------------ distance functions
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k): return -smin(-a, -b, k)


def cone(p, a, b, ra, rb):
    """Capsule whose radius runs from ra to rb."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((p - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(p - a - t[:, None] * d, axis=1) - (ra + (rb - ra) * t)


def ball(p, c, r, A=None):
    """Ellipsoid with radii r (number or 3), axes in the columns of A."""
    q = p - np.asarray(c, float); q = q if A is None else q @ A; r = np.broadcast_to(np.asarray(r, float), (3,)); k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1); return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def box(p, c, h, r=0.0, A=None):
    """Box of half sizes h with edges rounded by r."""
    q = p - np.asarray(c, float); q = np.abs(q if A is None else q @ A) - (np.asarray(h, float) - r); return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def tube(p, pts, r):
    """Polyline pipe with radii r (number or one per point)."""
    r = np.broadcast_to(np.asarray(r, float), (len(pts),)); d = np.full(len(p), 9.0)
    for i in range(len(pts) - 1): d = np.minimum(d, cone(p, pts[i], pts[i + 1], r[i], r[i + 1]))
    return d


def cyl(p, a, b, r, e=0.0):
    """Flat ended cylinder with edges rounded by e."""
    a, b = np.asarray(a, float), np.asarray(b, float); ax = b - a; L = np.linalg.norm(ax); ax = ax / L; q = p - (a + b) / 2; y = q @ ax; x = np.linalg.norm(q - y[:, None] * ax, axis=1); d = np.stack([x - r + e, np.abs(y) - L / 2 + e], 1); return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - e


def bend(pts, n=24):
    """Smooth curve through points."""
    from scipy.interpolate import CubicSpline
    pts = np.asarray(pts, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; return CubicSpline(t, pts)(np.linspace(0, t[-1], n))


def iso(fn, lo, hi, h, level=0.0):
    """Marching cubes in a box, coarse to fine. Returns vertices and outward triangles."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); H = h * 4; n = np.ceil((hi - lo) / H).astype(int) + 1; ax = [lo[k] + H * np.arange(n[k]) for k in range(3)]; g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); c = fn(g).reshape(n) - level
    N = (n - 1) * 4 + 1; D = ndi.zoom(c, N / n, order=1, grid_mode=False, mode="nearest").astype(np.float32); near = np.abs(D) < H * 1.6; i = np.argwhere(near); val = np.empty(len(i), np.float32)
    for k in range(0, len(i), 400000): val[k:k + 400000] = fn(lo + i[k:k + 400000] * h) - level
    D[near] = val; v, f, _, _ = marching_cubes(D, 0.0); v = lo + v * h; t = np.asarray(f)
    k = max(1, len(t) // 500); q = v[t[::k]].mean(1); s = np.sum(R.face_normals(v, t[::k]) * grad(fn, q, h)); return v, (t if s > 0 else t[:, ::-1]).astype(np.int64)

def grad(fn, p, e=0.001):
    g = np.stack([fn(p + d) - fn(p - d) for d in np.eye(3) * e], 1); return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def decimated(v, f, target, planar=False):
    """Edge-collapse copy with about `target` triangles."""
    if len(f) <= target: return v, f
    me = bpy.data.meshes.new("d"); me.from_pydata(v.tolist(), [], np.asarray(f).tolist()); b = bmesh.new(); b.from_mesh(me); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-4); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=1e-4); bmesh.ops.triangulate(b, faces=b.faces); b.to_mesh(me); b.free(); o = bpy.data.objects.new("d", me); dk.link(o); m = o.modifiers.new("d", "DECIMATE"); m.ratio = min(1.0, target / max(1, len(me.polygons))); m.use_collapse_triangulate = True; dk.apply_mods(o); v, f = arrays(o); me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me); bpy.context.view_layer.update(); return v, good(v, f)


def good(v, f):
    """Triangles that have an area."""
    return f[np.linalg.norm(R.face_normals(np.asarray(v, float), f), axis=1) > 2e-9]


def arrays(o):
    me = o.data; me.calc_loop_triangles(); v = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); t = np.zeros(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", t); return v.reshape(-1, 3).astype(float), t.reshape(-1, 3).astype(np.int64)


def keep_parts(v, f, least=0.02):
    """Drops loose crumbs of marching cubes."""
    from scipy.sparse.csgraph import connected_components
    n, lab = connected_components(R.adjacency(len(v), R.edges_of(f)), directed=False); c = np.bincount(lab[f[:, 0]], minlength=n); ok = c[lab[f[:, 0]]] > least * len(f); q = R.compact(v, f[ok]); return q[0], q[1]


# ------------------------------------------------------------------------------------------------ one material
class Sheet:
    """Pieces that share one texture set."""

    def __init__(self, mat, bones):
        self.mat, self.bones, self.p = mat, list(bones), []

    def add(self, name, v, f, W, hi=None, n=None, chart=None, scale=1.0, lods=(1.0, 0.27, 0.075), mirror=None, attrs=None, angle=66, flat=False, hard=False):
        """W: matrix, bone name or fn(v) -> matrix. hi: (v, f) dense mesh for the normals. chart: fn(v, f) -> island number per
        triangle, else smart projection. mirror: {bone: bone} adds the copy at -X with the same texture. scale: share of the texels.
        lods: share of the triangles per LOD, 0 drops the piece.  hard: plates; big faces rule the vertex normals."""
        v = np.asarray(v, float); f = np.asarray(f, np.int64)
        if callable(W): W = W(v)
        if isinstance(W, str): w = np.zeros((len(v), len(self.bones))); w[:, self.bones.index(W)] = 1; W = w
        hv = None
        if hi is not None: a = np.linalg.norm(R.face_normals(np.asarray(hi[0], float), hi[1]), axis=1); hv = Surface(hi[0], np.asarray(hi[1])[a > 1e-11])
        if n is None:
            if flat: q = f.ravel(); v, W, f = v[q], W[q], np.arange(len(q)).reshape(-1, 3); n = R.vertex_normals(v, f)
            elif hv is not None and not hard: t, b, _ = hv.query(v); n = hv.interp(hv.n, t, b); g = R.vertex_normals(v, f); n = np.where(((n * g).sum(1) < 0.2)[:, None], g, n)
            else: n = R.vertex_normals(v, f)
        self.p.append(dict(name=name, v=v, f=f, W=np.asarray(W, float), n=n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9), hi=hv, chart=chart, scale=scale, lods=lods, mirror=mirror, angle=angle, attrs=attrs or {}, uv=None)); return self.p[-1]

    def unwrap(self, size, margin_px=5):
        """Islands for every piece, packed into the unit square with even texel density times the piece's scale."""
        off = np.cumsum([0] + [len(p["v"]) for p in self.p]); V = np.vstack([p["v"] for p in self.p]); F = np.vstack([p["f"] + o for p, o in zip(self.p, off)]); pid = np.concatenate([np.full(len(p["f"]), i) for i, p in enumerate(self.p)])
        me = bpy.data.meshes.new("uv"); me.from_pydata(V.tolist(), [], F.tolist()); me.update(); assert len(me.polygons) == len(F); o = bpy.data.objects.new("uv", me); dk.link(o); me.uv_layers.new(name="UVMap")
        lab = np.concatenate([p["chart"](p["v"], p["f"]) if p["chart"] is not None else np.zeros(len(p["f"]), int) for p in self.p]); free = np.concatenate([np.full(len(p["f"]), p["chart"] is not None) for p in self.p])
        he = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); fi = np.tile(np.arange(len(F)), 3); od = np.lexsort((he[:, 1], he[:, 0])); he, fi = he[od], fi[od]; same = (he[1:] == he[:-1]).all(1); cut = same & (lab[fi[1:]] != lab[fi[:-1]]); seams = set(map(tuple, he[1:][cut].tolist()))
        for e in me.edges: e.use_seam = tuple(sorted(e.vertices)) in seams
        def pick(m): me.polygons.foreach_set("select", m); me.edges.foreach_set("select", np.zeros(len(me.edges), bool)); me.vertices.foreach_set("select", np.zeros(len(me.vertices), bool)); [setattr(me.polygons[i], "select", True) for i in np.nonzero(m)[0].tolist()]
        bpy.context.view_layer.update(); dk.select([o]); bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True)
        for a in sorted({p["angle"] for p in self.p if p["chart"] is None}):
            m = np.concatenate([np.full(len(p["f"]), p["chart"] is None and p["angle"] == a) for p in self.p]); pick(m); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.smart_project(angle_limit=math.radians(a), island_margin=0.0); bpy.ops.object.mode_set(mode="OBJECT")
        if free.any(): pick(free); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.0); bpy.ops.uv.minimize_stretch(iterations=20); bpy.ops.object.mode_set(mode="OBJECT")
        pick(np.ones(len(F), bool)); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT")
        uv = np.zeros(len(F) * 6, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 3, 2) * np.array([p["scale"] for p in self.p])[pid][:, None, None]; me.uv_layers.active.data.foreach_set("uv", uv.ravel())
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin_method="FRACTION", margin=margin_px / size, rotate=True, shape_method="CONCAVE"); bpy.ops.object.mode_set(mode="OBJECT")
        me.uv_layers.active.data.foreach_get("uv", uvf := np.zeros(len(F) * 6, np.float32)); uv = uvf.reshape(-1, 3, 2).astype(float); e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; a = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2; log(self.mat, "uv fill", round(float(a.sum()), 2), "tris", len(F)); bpy.data.objects.remove(o); bpy.data.meshes.remove(me); bpy.context.view_layer.update()
        for i, p in enumerate(self.p): p["uv"] = np.clip(uv[pid == i], 0, 1)

    def save(self, name): np.save(R.cache(f"{name}_uv.npy"), np.array([p["uv"] for p in self.p] + [None], dtype=object), allow_pickle=True)

    def load(self, name):
        q = np.load(R.cache(f"{name}_uv.npy"), allow_pickle=True)
        for p, u in zip(self.p, q[:-1]): assert len(u) == len(p["f"]), p["name"]; p["uv"] = u

    def kit(self):
        import rider_gear as Gr
        K = Gr.Kit(self.bones); [K.add(p["name"], p["v"], p["f"], p["uv"], p["W"], n=p["n"]) for p in self.p]; return K

    def canvas(self, size):
        """Painting surface: texels with position, normal (from the high mesh) and piece."""
        import rider_gear as Gr, rider_build as B
        K = self.kit(); part = K.merged(self.mat); C = Gr.Canvas(K, part, B.skinned("cv", [part], self.bones, {self.mat: dk.material("cv")}), size); C.W = C.ras.flat(part["W"][part["f"]].astype(np.float32)); C.a = C.pos.copy(); C.cv = np.zeros(len(C.pid), np.float32); C.low = C.pos.copy()
        for i, p in enumerate(self.p):
            if p["hi"] is None: continue
            q = np.where(C.pid == i)[0]
            if not len(q): continue
            t, b, d = p["hi"].query(C.pos[q]); n = p["hi"].interp(p["hi"].n, t, b); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); bad = (n * C.n[q]).sum(1) < 0.25; n[bad] = C.n[q][bad]; C.nw[q] = n; C.pos[q] = p["hi"].interp(p["hi"].v, t, b)
            for k, x in p["attrs"].items(): getattr(C, k)[q] = p["hi"].interp(x, t, b)
        return C

    def part(self, lod):
        """Everything at one LOD as a part for rider_build.skinned, mirrored copies included. Remembers the pieces of the LOD in self.last."""
        import rider_build as B
        out = []
        for p in self.p:
            k = p["lods"][lod]
            if k <= 0: continue
            q = dict(v=p["v"], n=p["n"], W=p["W"], f=p["f"], uv=p["uv"], mat=self.mat); q = q if k >= 1 else B.decimate(q, max(8, int(len(p["f"]) * k)), self.bones); out.append(q)
            if p["mirror"] is not None: out.append(mirrored(q, self.bones))
        off = np.cumsum([0] + [len(q["v"]) for q in out]); return dict(v=np.vstack([q["v"] for q in out]), n=np.vstack([q["n"] for q in out]), W=np.vstack([q["W"] for q in out]), f=np.vstack([q["f"] + o for q, o in zip(out, off)]), uv=np.vstack([q["uv"] for q in out]), mat=self.mat)


def swap(b): return b[:-1] + {"l": "r", "r": "l"}[b[-1]] if b[-2:] in ("_l", "_r") else b


def mirrored(q, bones):
    s = np.array([-1.0, 1, 1]); W = np.zeros_like(q["W"]); W[:, [bones.index(swap(b)) for b in bones]] = q["W"]; return dict(q, v=q["v"] * s, n=q["n"] * s, W=W, f=q["f"][:, ::-1], uv=q["uv"][:, ::-1])


def by_side(axis=0, at=0.0, rounds=3):
    """Chart function: two halves of a shape along an axis (index or fn(points) -> signed value), with a tidy border."""
    def chart(v, f):
        c = v[f].mean(1); s = (axis(c) if callable(axis) else c[:, axis] - at).astype(float); return _tidy(f, (s > 0).astype(int), rounds)
    return chart


def by_label(fn, rounds=3): return lambda v, f: _tidy(f, fn(v[f].mean(1), R.face_normals(v, f)).astype(int), rounds)


def _tidy(f, lab, rounds):
    he = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); fi = np.tile(np.arange(len(f)), 3); od = np.lexsort((he[:, 1], he[:, 0])); he, fi = he[od], fi[od]; m = (he[1:] == he[:-1]).all(1); a, b = fi[1:][m], fi[:-1][m]
    for _ in range(rounds):
        k = lab.max() + 1; c = np.zeros((len(f), k)); np.add.at(c, (a, lab[b]), 1); np.add.at(c, (b, lab[a]), 1); c[np.arange(len(f)), lab] += 0.5; lab = c.argmax(1)
    return lab


# ------------------------------------------------------------------------------------------------ weights
def chain_weights(bones, segs, v, tau=0.35):
    """segs: [(bone, a, b, ra, rb)]. Every point leans to the capsules nearest to it; soft where two of them meet."""
    W = np.zeros((len(v), len(bones))); D = np.stack([cone(v, a, b, ra, rb) for _, a, b, ra, rb in segs], 1); r = np.array([(s[3] + s[4]) / 2 for s in segs]); d0 = D.min(1, keepdims=True); E = np.exp(-(D - d0) / (tau * r))
    for j, s in enumerate(segs): W[:, bones.index(s[0])] += E[:, j]
    return W / W.sum(1, keepdims=True)


def strips(sv, sf, sW, path, width, lift, rise=0.5, n0=None):
    """A flat raised band along a path on a surface; follows it when the surface is skinned. Returns v, f, W, n, uv(0..1 along, across)."""
    S = Surface(sv, sf[np.linalg.norm(R.face_normals(sv, sf), axis=1) > 1e-10]); path = np.asarray(path, float); L = np.stack([np.arange(len(path) - 1), np.arange(1, len(path))], 1); fix = np.ones(len(path)); fix[[0, -1]] = 0
    for _ in range(3): path = R.smooth(path, L, max(2, len(path) // 6), .5, mask=fix); t, b, _ = S.query(path); path = S.interp(S.v, t, b)
    path = R.smooth(path, L, 2, .5, mask=fix); t, b, _ = S.query(path); c = S.interp(S.v, t, b); n = S.interp(S.n, t, b); n /= np.linalg.norm(n, axis=1, keepdims=True); d = np.gradient(c, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); s = np.cross(d, n); s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    w = np.broadcast_to(np.asarray(width, float), (len(path),))[:, None] / 2; P = []; Wt = []; N = []
    for k, (a, up) in enumerate(((-1.0, -0.3), (-rise, 1.0), (rise, 1.0), (1.0, -0.3))):
        q = c + s * w * a; t, b, _ = S.query(q); m = S.interp(S.n, t, b); m /= np.linalg.norm(m, axis=1, keepdims=True); P.append(S.interp(S.v, t, b) + m * lift * up); Wt.append(S.interp(sW, t, b)); N.append(m)
    m = len(path); v = np.stack(P, 1).reshape(-1, 3); W = np.stack(Wt, 1).reshape(m * 4, -1); N = np.stack(N, 1).reshape(-1, 3); i, j = np.meshgrid(np.arange(m - 1), np.arange(3), indexing="ij"); i, j = i.ravel(), j.ravel(); q = np.stack([i * 4 + j, i * 4 + j + 1, i * 4 + j + 5, i * 4 + j + 4], 1); f = R.tri_of(q); s = (R.face_normals(v, f) * N[f[:, 0]]).sum()
    return v, (f if s > 0 else f[:, ::-1]), W, N


def curvature(v, f, h):
    """About +1 on sharp convex edges, -1 in grooves, 0 where flat."""
    e = R.edges_of(f); n = R.vertex_normals(v, f); d = -((R.smooth(v, e, 5, .5) - v) * n).sum(1) / h; return np.clip(R.smooth(d, e, 1, .5) * 2.2, -1.5, 1.5).astype(np.float32)
