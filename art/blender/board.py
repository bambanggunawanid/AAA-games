"""Duskline longboard: public/assets/models/board.glb   (plus the hard-surface texturing kit that props.py reuses)

    export DK_WORK=... DK_LOCKS=...
    tools/heavy.sh /opt/blenv/bin/python art/blender/board.py mesh       # geometry only, workbench sheets
    tools/heavy.sh /opt/blenv/bin/python art/blender/board.py graphic    # the four deck graphics (atlas 1)
    tools/heavy.sh /opt/blenv/bin/python art/blender/board.py bake       # AO, then the hardware atlas (atlas 2)
    tools/heavy.sh /opt/blenv/bin/python art/blender/board.py export     # board.glb + board.blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/board.py look game  # Cycles golden-hour previews

Modelling frame: Blender Z up, board forward = -Y, rider's left = +X.  The exporter turns that into glTF +Z / +X.
All lengths are metres.
"""
from __future__ import annotations
import os, sys, math, time
_WORK = os.environ.get("DK_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".cache", "art"))
os.makedirs(_WORK, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_WORK, "numba"))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import dk
from dk import *            # noqa: F401,F403   (np, bpy, bmesh, math, Vector, Matrix, Image, save_img, material, ...)
from numba import njit, prange
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom, map_coordinates
from scipy.spatial import cKDTree

W_ = dk.WORK


# =====================================================================================================================
#  KIT 1: fast noise on (n,3) points (numba)
# =====================================================================================================================
@njit(inline="always")
def _h(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return h ^ (h >> 16)


@njit(inline="always")
def _g(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)


@njit(inline="always")
def _pn(x, y, z, seed):
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = x - ix, y - iy, z - iz
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10); v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    w = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    s = 0.0
    for cx in range(2):
        a = u if cx else 1 - u
        for cy in range(2):
            b = v if cy else 1 - v
            for cz in range(2):
                c = w if cz else 1 - w
                s += a * b * c * _g(_h(ix + cx, iy + cy, iz + cz, seed), fx - cx, fy - cy, fz - cz)
    return s


@njit(parallel=True, cache=True)
def _fbm_nb(p, octv, lac, gain, seed, mode):
    n = p.shape[0]; out = np.empty(n, np.float32)
    for i in prange(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        s = 0.0; a = 1.0; t = 0.0; prev = 1.0
        for o in range(octv):
            q = _pn(x, y, z, seed + o * 17)
            if mode == 1:                                        # ridged
                r = 1 - abs(q) * 1.6
                r = 0.0 if r < 0 else r * r
                s += a * r * prev; prev = min(1.0, r * 1.5)
            else:
                s += a * q
            t += a; a *= gain; x *= lac; y *= lac; z *= lac
        out[i] = s / t
    return out


@njit(parallel=True, cache=True)
def _wor_nb(p, seed, jit):
    n = p.shape[0]; f1o = np.empty(n, np.float32); f2o = np.empty(n, np.float32); ido = np.empty(n, np.float32)
    for i in prange(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        f1 = 9.0; f2 = 9.0; cid = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    h = _h(ix + dx, iy + dy, iz + dz, seed)
                    ox = ((h & 1023) / 1023.0 - 0.5) * jit + 0.5; oy = (((h >> 10) & 1023) / 1023.0 - 0.5) * jit + 0.5
                    oz = (((h >> 20) & 1023) / 1023.0 - 0.5) * jit + 0.5
                    a = ix + dx + ox - x; b = iy + dy + oy - y; c = iz + dz + oz - z
                    d = math.sqrt(a * a + b * b + c * c)
                    if d < f1:
                        f2 = f1; f1 = d; cid = _h(ix + dx, iy + dy, iz + dz, seed + 99)
                    elif d < f2:
                        f2 = d
        f1o[i] = f1; f2o[i] = f2; ido[i] = (cid & 65535) / 65535.0
    return f1o, f2o, ido


def _pts(p, scale):
    p = np.asarray(p, np.float64)
    return np.ascontiguousarray(p * np.asarray(scale, float))


def nz(p, scale=1.0, octaves=4, seed=0, gain=0.5, lac=2.03):
    """fbm about -1..1 at `scale` cells per metre (scalar or per axis)."""
    return _fbm_nb(_pts(p, scale), octaves, lac, gain, seed, 0)


def nr(p, scale=1.0, octaves=4, seed=0, gain=0.5, lac=2.03):
    """ridged fbm 0..1"""
    return _fbm_nb(_pts(p, scale), octaves, lac, gain, seed, 1)


def nw(p, scale=1.0, seed=0, jitter=1.0):
    """worley: F1, F2, cell value"""
    return _wor_nb(_pts(p, scale), seed, jitter)


def sst(a, b, x):
    """smoothstep"""
    t = np.clip((np.asarray(x, np.float32) - a) / (b - a + 1e-12), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, np.float32)
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    if a.ndim == 1 and a.shape[0] in (3, 4) and t.ndim >= 1:
        a = a.reshape((1,) * t.ndim + (-1,))
    if b.ndim == 1 and b.shape[0] in (3, 4) and t.ndim >= 1:
        b = b.reshape((1,) * t.ndim + (-1,))
    if max(a.ndim, b.ndim) == t.ndim + 1:
        t = t[..., None]
    return a + (b - a) * t


class TintLayers:
    """Splits a surface into light that the instance tint multiplies and light it must not touch, then folds both into
    one base colour plus the alpha mask the engine expects: colour * mix(1, tint, alpha), in linear light."""

    def __init__(self, srgb_colour, n):
        self.t = np.tile(to_linear(np.asarray(srgb_colour)).astype(np.float32), (n, 1)); self.u = np.zeros((n, 3), np.float32)

    def shade(self, k):
        self.t *= np.asarray(k, np.float32)[:, None]

    def over(self, srgb_colour, a):
        c = to_linear(np.asarray(srgb_colour)).astype(np.float32); a = np.clip(np.asarray(a, np.float32), 0, 1)[:, None]
        self.t *= 1 - a; self.u = self.u * (1 - a) + (c if c.ndim == 2 else c[None]) * a

    def result(self):
        w = np.array([0.2126, 0.7152, 0.0722], np.float32); lt, lu = self.t @ w, self.u @ w
        return srgb(self.t + self.u).astype(np.float32), lt / np.maximum(lt + lu, 1e-6)


def C(r, g, b):
    """sRGB 0..255 -> 0..1"""
    return np.array([r, g, b], np.float32) / 255.0


# =====================================================================================================================
#  KIT 2: mesh building.  Parts are bmesh/numpy shells with an int face attribute `part` that names the surface recipe.
# =====================================================================================================================
def obj_from(name, verts, faces, part=0, uvs=None, smooth=True, coll=None):
    """uvs: per corner (list aligned with faces) or None."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [list(map(int, f)) for f in faces])
    me.update()
    if smooth:
        me.shade_smooth()
    at = me.attributes.new("part", "INT", "FACE")
    pa = np.broadcast_to(np.asarray(part, np.int32), (len(me.polygons),)).copy()
    at.data.foreach_set("value", pa)
    if uvs is not None:
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", np.asarray(uvs, np.float32).ravel())
    o = bpy.data.objects.new(name, me)
    return link(o, coll)


def bm_obj(name, bm, part=0, smooth=True, coll=None):
    me = bpy.data.meshes.new(name)
    bm.normal_update(); bm.to_mesh(me); bm.free()
    if smooth:
        me.shade_smooth()
    if "part" not in me.attributes:
        at = me.attributes.new("part", "INT", "FACE")
        at.data.foreach_set("value", np.full(len(me.polygons), part, np.int32))
    return link(bpy.data.objects.new(name, me), coll)


def set_part(obj, part):
    me = obj.data
    if "part" not in me.attributes:
        me.attributes.new("part", "INT", "FACE")
    me.attributes["part"].data.foreach_set("value", np.broadcast_to(np.asarray(part, np.int32), (len(me.polygons),)).copy())
    return obj


def get_part(obj):
    a = np.empty(len(obj.data.polygons), np.int32)
    obj.data.attributes["part"].data.foreach_get("value", a)
    return a


def xf(obj, m):
    """apply a matrix to the mesh data (keeps winding right for mirrors)"""
    obj.data.transform(m)
    if m.determinant() < 0:
        obj.data.flip_normals()
    obj.data.update()
    return obj


def T(x=0, y=0, z=0):
    return Matrix.Translation((x, y, z))


def R(axis, deg):
    return Matrix.Rotation(math.radians(deg), 4, axis)


def S(x, y, z):
    return Matrix.Diagonal((x, y, z, 1))


def bevel(obj, width, segs=1, angle=30, clamp=True, profile=0.5):
    m = obj.modifiers.new("b", "BEVEL")
    m.width = width; m.segments = segs; m.limit_method = "ANGLE"; m.angle_limit = math.radians(angle)
    m.use_clamp_overlap = clamp; m.profile = profile; m.miter_outer = "MITER_SHARP"
    m.harden_normals = False
    return apply_mods(obj)


def boolean(a, b, op="DIFFERENCE", keep_b=False):
    m = a.modifiers.new("bool", "BOOLEAN"); m.operation = op; m.object = b; m.solver = "EXACT"
    apply_mods(a)
    if not keep_b:
        bpy.data.objects.remove(b, do_unlink=True)
    return a


def box(name, size, loc=(0, 0, 0), part=0, bev=0.0, segs=1):
    sx, sy, sz = [s * 0.5 for s in size]
    v = [(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = obj_from(name, v, f, part)
    if bev:
        bevel(o, bev, segs)
    return xf(o, T(*loc))


def lathe(name, prof, segs=24, axis="Z", part=0, parts=None, closed=False, caps=False, phase=0.0, loc=(0, 0, 0)):
    """prof: list of (r, h) from low h to high h (outside surface).  Revolves around `axis`.
    A point with r == 0 becomes a pole.  parts: one surface id per profile segment."""
    prof = [(max(0.0, r), h) for r, h in prof]
    V, F, P = [], [], []
    rings = []
    for r, h in prof:
        if r < 1e-9:
            rings.append([len(V)]); V.append((0, 0, h))
        else:
            idx = []
            for k in range(segs):
                a = 2 * math.pi * (k + phase) / segs
                idx.append(len(V)); V.append((r * math.cos(a), r * math.sin(a), h))
            rings.append(idx)
    n = len(rings)
    for i in range(n if closed else n - 1):
        A, B = rings[i], rings[(i + 1) % n]
        pt = parts[i] if parts is not None else part
        if len(A) == 1 and len(B) == 1:
            continue
        for k in range(segs):
            k2 = (k + 1) % segs
            if len(A) == 1:
                F.append((A[0], B[k2], B[k]))
            elif len(B) == 1:
                F.append((A[k], A[k2], B[0]))
            else:
                F.append((A[k], A[k2], B[k2], B[k]))
            P.append(pt)
    if caps:
        for rg, flip in ((rings[0], True), (rings[-1], False)):
            if len(rg) > 1:
                F.append(tuple(reversed(rg)) if flip else tuple(rg)); P.append(parts[0 if flip else -1] if parts is not None else part)
    o = obj_from(name, V, F, np.array(P, np.int32))
    if axis == "X":
        xf(o, R("Y", 90))          # +Z -> +X
    elif axis == "Y":
        xf(o, R("X", -90))         # +Z -> +Y
    return xf(o, T(*loc))


def loft(name, rings, part=0, closed_ring=True, cap=(True, True), parts=None):
    """rings: list of (k,3) arrays with the same k, ordered; quads between consecutive rings.
    Winding: ring seen from the end point (looking back along the path) must run clockwise for outward normals: fixed up here."""
    rings = [np.asarray(r, float) for r in rings]
    k = len(rings[0]); V = np.concatenate(rings); F = []; P = []
    for i in range(len(rings) - 1):
        a, b = i * k, (i + 1) * k
        for j in range(k if closed_ring else k - 1):
            j2 = (j + 1) % k
            F.append((a + j, a + j2, b + j2, b + j)); P.append(parts[i] if parts is not None else part)
    if closed_ring and cap[0]:
        F.append(tuple(range(k - 1, -1, -1))); P.append(parts[0] if parts is not None else part)
    if closed_ring and cap[1]:
        a = (len(rings) - 1) * k
        F.append(tuple(a + j for j in range(k))); P.append(parts[-1] if parts is not None else part)
    o = obj_from(name, V, F, np.array(P, np.int32))
    if closed_ring:
        fix_normals(o)
    return o


def fix_normals(obj):
    bm = bmesh.new(); bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return obj


def prism(name, poly, depth, part=0, bev=0.0, segs=1, side_part=None):
    """2D polygon (x, z) counter-clockwise seen from the front (-Y), extruded from y=0 to y=+depth."""
    poly = [tuple(p) for p in poly]; n = len(poly)
    V = [(x, 0, z) for x, z in poly] + [(x, depth, z) for x, z in poly]
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    P = [part, part]
    for i in range(n):
        j = (i + 1) % n
        F.append((j, i, n + i, n + j)); P.append(part if side_part is None else side_part)
    o = obj_from(name, V, F, np.array(P, np.int32))
    fix_normals(o)
    if bev:
        bevel(o, bev, segs)
    return o


def rounded_rect(w, h, r, seg=4):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for i in range(seg + 1):
            a = math.radians(a0 + 90 * i / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def finish_normals(obj, angle=32, weighted=True):
    """smooth everywhere except edges sharper than `angle`; face-weighted so bevels carry the highlight"""
    obj.data.shade_smooth()
    obj.data.set_sharp_from_angle(angle=math.radians(angle))
    if weighted:
        m = obj.modifiers.new("wn", "WEIGHTED_NORMAL"); m.keep_sharp = True; m.weight = 60
        apply_mods(obj)
    return obj


def merge(objs, name):
    """join copies (originals are consumed); keeps UVMap and part"""
    return dk.join(objs, name) if len(objs) > 1 else _ren(objs[0], name)


def purge(objs):
    for o in objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()


def _ren(o, name):
    o.name = name; o.data.name = name
    return o


def kill_faces(obj, test):
    bm = bmesh.new(); bm.from_mesh(obj.data); bm.normal_update()
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if test(f.calc_center_median(), f.normal)], context="FACES")
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return obj


def drop_loose(obj, dist=1e-6):
    bm = bmesh.new(); bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=dist)
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return obj


# =====================================================================================================================
#  KIT 3: UV islands in real scale and a skyline packer that fills a rectangle of the atlas
# =====================================================================================================================
def _loops(me):
    nl = len(me.loops)
    vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi)
    ls = np.empty(len(me.polygons), np.int32); lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls); me.polygons.foreach_get("loop_total", lt)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    return vi, ls, lt, co.reshape(-1, 3)


def get_uv(obj):
    me = obj.data
    a = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", a)
    return a.reshape(-1, 2)


def set_uv(obj, uv):
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    me.uv_layers.active.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())


def loop_tris(obj):
    """(T,3) corner indices, (T,) face index"""
    me = obj.data; me.calc_loop_triangles(); n = len(me.loop_triangles)
    lt = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("loops", lt)
    pi = np.empty(n, np.int32); me.loop_triangles.foreach_get("polygon_index", pi)
    return lt.reshape(-1, 3), pi


def uv_islands(obj, eps=1e-5):
    """island id per face, faces joined when they share an edge with equal UVs on both sides"""
    me = obj.data; vi, ls, lt, co = _loops(me); uv = get_uv(obj)
    parent = np.arange(len(ls))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ed = {}
    for f in range(len(ls)):
        s, n = ls[f], lt[f]
        for k in range(n):
            a, b = s + k, s + (k + 1) % n
            va, vb = vi[a], vi[b]
            key = (va, vb) if va < vb else (vb, va)
            ua, ub = (uv[a], uv[b]) if va < vb else (uv[b], uv[a])
            if key in ed:
                for (g, wa, wb) in ed[key]:
                    if abs(wa[0] - ua[0]) < eps and abs(wa[1] - ua[1]) < eps and abs(wb[0] - ub[0]) < eps and abs(wb[1] - ub[1]) < eps:
                        ra, rb = find(f), find(g)
                        if ra != rb:
                            parent[ra] = rb
                ed[key].append((f, ua, ub))
            else:
                ed[key] = [(f, ua, ub)]
    r = np.array([find(f) for f in range(len(ls))])
    _, ids = np.unique(r, return_inverse=True)
    return ids


def smart_metric_uv(obj, angle=60, dens=1.0):
    """smart projection, islands rescaled to `dens` UV units per metre"""
    dk.smart_uv(obj, angle=angle, margin=0.0)
    metric_scale(obj, dens)
    return obj


def metric_scale(obj, dens=1.0):
    ids = uv_islands(obj); uv = get_uv(obj).astype(np.float64); lt, pi = loop_tris(obj)
    vi, ls, ltt, co = _loops(obj.data)
    p = co[vi[lt]]; q = uv[lt]
    a3 = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    n = ids.max() + 1
    A3 = np.bincount(ids[pi], a3, n); A2 = np.bincount(ids[pi], a2, n)
    sc = np.sqrt(A3 / np.maximum(A2, 1e-14)) * dens
    fl = np.repeat(np.arange(len(ls)), ltt)
    order = np.concatenate([np.arange(s, s + t) for s, t in zip(ls, ltt)])
    lid = np.empty(len(uv), np.int64); lid[order] = ids[fl]
    set_uv(obj, uv * sc[lid][:, None])


def pack(objs, rect, size, margin=4, weights=None, rotate=True, log_name=""):
    """Pack every UV island of `objs` (UVs in metres) into rect=(x0,y0,x1,y1) pixels of a (W,H) texture, y down.
    weights: texel density multiplier per object.  Returns pixels per metre at weight 1."""
    x0, y0, x1, y1 = rect; Wt, Ht = size
    isl = []
    for oi, o in enumerate(objs):
        ids = uv_islands(o); uv = get_uv(o).astype(np.float64); vi, ls, lt, co = _loops(o.data)
        w = 1.0 if weights is None else weights[oi]
        order = np.concatenate([np.arange(s, s + t) for s, t in zip(ls, lt)])
        lid = np.empty(len(uv), np.int64); lid[order] = np.repeat(ids, lt)
        for k in range(ids.max() + 1):
            sel = np.nonzero(lid == k)[0]; q = uv[sel] * w
            best = None
            if rotate:                                            # smallest bounding box over the hull directions
                c = q - q.mean(0)
                for ang in np.linspace(0, math.pi / 2, 46)[:-1]:
                    ca, sa = math.cos(ang), math.sin(ang)
                    r = np.stack([c[:, 0] * ca - c[:, 1] * sa, c[:, 0] * sa + c[:, 1] * ca], 1)
                    e = r.max(0) - r.min(0)
                    if best is None or e[0] * e[1] < best[0] * 0.999:
                        best = (e[0] * e[1], r)
                q = best[1]
            q = q - q.min(0); e = q.max(0)
            isl.append([o, sel, q, e[0], e[1]])
    area = sum(i[3] * i[4] for i in isl)
    RW, RH = x1 - x0, y1 - y0

    def attempt(sc):
        items = []
        for n, i in enumerate(isl):
            w, h = i[3] * sc + 2 * margin, i[4] * sc + 2 * margin
            r = False
            if rotate and w > h:                                   # tall first packs well on a skyline
                w, h, r = h, w, True
            items.append((h, w, n, r))
        items.sort(reverse=True)
        sky = [(0.0, 0.0, float(RW))]                              # x, y, width
        out = {}
        for h, w, n, r in items:
            best = None
            for (hh, ww, rr) in ((h, w, r), (w, h, not r)) if rotate else ((h, w, r),):
                for si in range(len(sky)):
                    x = sky[si][0]
                    if x + ww > RW + 1e-6:
                        break
                    y = 0.0; rem = ww; j = si
                    while rem > 1e-9 and j < len(sky):
                        y = max(y, sky[j][1]); rem -= sky[j][2]; j += 1
                    if y + hh > RH + 1e-6:
                        continue
                    key = (y + hh, x)
                    if best is None or key < best[0]:
                        best = (key, x, y, ww, hh, rr)
            if best is None:
                return None
            _, x, y, ww, hh, rr = best
            out[n] = (x, y, rr)
            new = []
            for sx, sy, sw in sky:
                a, b = sx, sx + sw
                if b <= x or a >= x + ww:
                    new.append((sx, sy, sw))
                else:
                    if a < x: new.append((a, sy, x - a))
                    if b > x + ww: new.append((x + ww, sy, b - x - ww))
            new.append((x, y + hh, ww)); new.sort()
            sky = []
            for s in new:
                if sky and abs(sky[-1][1] - s[1]) < 1e-9:
                    sky[-1] = (sky[-1][0], s[1], sky[-1][2] + s[2])
                else:
                    sky.append(s)
        return out
    lo, hi = 0.0, math.sqrt(RW * RH / max(area, 1e-12)) * 1.02; sol = None
    for _ in range(15):
        m = (lo + hi) / 2; r = attempt(m)
        if r is None:
            hi = m
        else:
            lo, sol = m, r
    sc = lo
    uvs = {o.name: get_uv(o).astype(np.float64) for o in objs}
    for n, (o, sel, q, w, h) in enumerate(isl):
        x, y, rr = sol[n]; p = q * sc
        if rr:
            p = np.stack([p[:, 1], w * sc - p[:, 0]], 1)
        px = x0 + x + margin + p[:, 0]; py = y0 + y + margin + (p[:, 1])
        uvs[o.name][sel] = np.stack([px / Wt, 1 - py / Ht], 1)
        # (p.y grows downwards in the image; the v flip above mirrors the island, so flip it back)
        ph = (w if rr else h) * sc
        py = y0 + y + margin + ph - p[:, 1]
        uvs[o.name][sel, 1] = 1 - py / Ht
    for o in objs:
        set_uv(o, uvs[o.name])
    log(f"pack {log_name}: {len(isl)} islands, {sc:.0f} px/m, fill {area * sc * sc / (RW * RH) * 100:.0f}%")
    return sc


# =====================================================================================================================
#  KIT 4: rasterise a UV-mapped mesh into texel space, then paint with 3D position, normal, part id, edge distance and AO
# =====================================================================================================================
@njit(cache=True)
def _raster_nb(px, py, W, H, tid, b0, b1, wrap):
    """texel centres inside each triangle, with a third of a texel of slack so thin parts are not lost"""
    T_ = px.shape[0]
    for t in range(T_):
        x0, x1, x2 = px[t, 0], px[t, 1], px[t, 2]; y0, y1, y2 = py[t, 0], py[t, 1], py[t, 2]
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 1e-9:
            continue
        inv = 1.0 / det
        l0 = math.hypot(x2 - x1, y2 - y1); l1 = math.hypot(x2 - x0, y2 - y0); l2 = math.hypot(x1 - x0, y1 - y0)
        e0 = 0.35 * l0 * abs(inv); e1 = 0.35 * l1 * abs(inv); e2 = 0.35 * l2 * abs(inv)
        xa = int(math.floor(min(x0, x1, x2) - 0.9)); xb = int(math.ceil(max(x0, x1, x2) + 0.9))
        ya = int(math.floor(min(y0, y1, y2) - 0.9)); yb = int(math.ceil(max(y0, y1, y2) + 0.9))
        for j in range(ya, yb + 1):
            jj = j % H if wrap else j
            if jj < 0 or jj >= H:
                continue
            for i in range(xa, xb + 1):
                ii = i % W if wrap else i
                if ii < 0 or ii >= W:
                    continue
                cx, cy = i + 0.5, j + 0.5
                a = ((cx - x0) * (y2 - y0) - (x2 - x0) * (cy - y0)) * inv      # weight of corner 1
                b = ((x1 - x0) * (cy - y0) - (cx - x0) * (y1 - y0)) * inv      # weight of corner 2
                c = 1 - a - b
                if a >= -e1 and b >= -e2 and c >= -e0:
                    inside = a >= 0 and b >= 0 and c >= 0
                    if tid[jj, ii] >= 0 and not inside:
                        continue
                    tid[jj, ii] = t; b0[jj, ii] = a; b1[jj, ii] = b
    return


class Texels:
    """Flat arrays over the covered texels of an atlas."""

    def __init__(self, objs, W, H=None, wrap=False):
        H = H or W
        self.W, self.H = W, H
        P, N, U, PART, OBJ = [], [], [], [], []
        for oi, o in enumerate(objs if isinstance(objs, (list, tuple)) else [objs]):
            me = o.data; lt, pi = loop_tris(o); vi, ls, ltt, co = _loops(me)
            nn = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get("vector", nn); nn = nn.reshape(-1, 3)
            mw = np.array(o.matrix_world, np.float64)
            pw = co[vi[lt]] @ mw[:3, :3].T + mw[:3, 3]
            nw_ = nn[lt] @ mw[:3, :3].T
            P.append(pw); N.append(nw_); U.append(get_uv(o)[lt]); PART.append(get_part(o)[pi]); OBJ.append(np.full(len(lt), oi, np.int32))
        P = np.concatenate(P); N = np.concatenate(N); U = np.concatenate(U).astype(np.float64)
        PART = np.concatenate(PART); OBJ = np.concatenate(OBJ)
        px = U[..., 0] * W; py = (1 - U[..., 1]) * H
        tid = np.full((H, W), -1, np.int32); b0 = np.zeros((H, W), np.float32); b1 = np.zeros((H, W), np.float32)
        _raster_nb(px, py, W, H, tid, b0, b1, wrap)
        self.tid = tid
        self.yy, self.xx = np.nonzero(tid >= 0)
        t = tid[self.yy, self.xx]; a = np.clip(b0[self.yy, self.xx], 0, 1); b = np.clip(b1[self.yy, self.xx], 0, 1)
        c = np.clip(1 - a - b, 0, 1); s = a + b + c; a, b, c = a / s, b / s, c / s
        self.t = t
        self.p = (P[t, 0] * c[:, None] + P[t, 1] * a[:, None] + P[t, 2] * b[:, None]).astype(np.float32)
        n = N[t, 0] * c[:, None] + N[t, 1] * a[:, None] + N[t, 2] * b[:, None]
        self.n = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)).astype(np.float32)
        self.part = PART[t]; self.obj = OBJ[t]
        # metres per texel along +u and along +row for every triangle (for height -> normal)
        du1, dv1 = px[:, 1] - px[:, 0], py[:, 1] - py[:, 0]; du2, dv2 = px[:, 2] - px[:, 0], py[:, 2] - py[:, 0]
        det = du1 * dv2 - du2 * dv1; det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        dpu = (e1 * dv2[:, None] - e2 * dv1[:, None]) / det[:, None]; dpv = (e2 * du1[:, None] - e1 * du2[:, None]) / det[:, None]
        self.mu = np.linalg.norm(dpu, axis=1).astype(np.float32)[t]; self.mv = np.linalg.norm(dpv, axis=1).astype(np.float32)[t]
        self.mask = tid >= 0
        self.n_tex = len(t)
        self._near = None
        log(f"texels {W}x{H}: {self.n_tex} covered ({100 * self.n_tex / (W * H):.0f}%)")

    # ---- scatter / gather
    def img(self, a, fill=True):
        """flat -> image, empty texels take the nearest covered value"""
        a = np.asarray(a, np.float32)
        out = np.zeros((self.H, self.W) + a.shape[1:], np.float32); out[self.yy, self.xx] = a
        if fill:
            if self._near is None:
                self._near = distance_transform_edt(~self.mask, return_distances=False, return_indices=True).astype(np.int32)
            out = out[self._near[0], self._near[1]]
        return out

    def take(self, im):
        """image of any size -> flat, bilinear"""
        im = np.asarray(im, np.float32)
        if im.shape[0] == self.H and im.shape[1] == self.W:
            return im[self.yy, self.xx]
        y = (self.yy + 0.5) * im.shape[0] / self.H - 0.5; x = (self.xx + 0.5) * im.shape[1] / self.W - 0.5
        if im.ndim == 2:
            return map_coordinates(im, [y, x], order=1, mode="nearest")
        return np.stack([map_coordinates(im[..., k], [y, x], order=1, mode="nearest") for k in range(im.shape[2])], -1)

    def blur(self, a, sigma):
        """blur inside islands only (normalised convolution)"""
        w = gaussian_filter(self.mask.astype(np.float32), sigma)
        z = gaussian_filter(self.img(a, fill=False), sigma)
        return (z / np.maximum(w, 1e-6))[self.yy, self.xx]

    def normal(self, h, strength=1.0):
        """tangent-space normal map from a flat height field in metres"""
        H = self.img(h); mu = self.img(self.mu); mv = self.img(self.mv)
        m = self.mask
        gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * 0.5
        gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * 0.5
        n = np.stack([-gx / np.maximum(mu, 1e-7) * strength, gy / np.maximum(mv, 1e-7) * strength, np.ones_like(H)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        out = n[self.yy, self.xx]
        return self.img(out)


def edge_samples(objs, angle=25, step=0.0015):
    """points along sharp edges: convex set and concave set, (n,4) with a 4th coordinate that separates objects"""
    cx, cc = [], []
    for oi, o in enumerate(objs if isinstance(objs, (list, tuple)) else [objs]):
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.normal_update()
        for e in bm.edges:
            if len(e.link_faces) != 2:
                if len(e.link_faces) == 1:
                    pass
                else:
                    continue
                ang, conv = 9.0, True
            else:
                f, g = e.link_faces
                if f.normal.length < 0.5 or g.normal.length < 0.5:
                    continue
                ang = f.normal.angle(g.normal)
                conv = (g.calc_center_median() - f.calc_center_median()).dot(f.normal) < 0
            if ang < math.radians(angle):
                continue
            a, b = e.verts[0].co, e.verts[1].co; L = (b - a).length
            k = max(1, int(L / step))
            for i in range(k + 1):
                q = a.lerp(b, i / k); q = o.matrix_world @ q
                (cx if conv else cc).append((q.x, q.y, q.z, oi * 100.0))
        bm.free()
    return np.array(cx, np.float32).reshape(-1, 4), np.array(cc, np.float32).reshape(-1, 4)


def edge_dist(tx, objs, angle=25, step=0.0015, reach=0.02):
    """flat distances (metres, capped) to the nearest convex and concave edge"""
    a, b = edge_samples(objs, angle, step); q = np.concatenate([tx.p, tx.obj[:, None] * 100.0], 1)
    out = []
    for s in (a, b):
        if len(s) == 0:
            out.append(np.full(tx.n_tex, reach, np.float32)); continue
        d, _ = cKDTree(s).query(q, distance_upper_bound=reach, workers=dk.THREADS)
        out.append(np.minimum(d, reach).astype(np.float32))
    return out


def bake_ao(obj, size, samples=32, dist=0.25):
    """ambient occlusion of `obj` with everything visible in the scene as occluder; returns (size,size) 0..1"""
    s = bpy.context.scene
    if s.world is None:
        s.world = bpy.data.worlds.new("World")
    s.world.light_settings.distance = dist
    a = dk.bake(obj, None, size, "AO", samples=samples, margin=6)
    return a[..., 0]


# =====================================================================================================================
#  KIT 5: signed distance drawing (signs, graphics, routed letters).  Images are top-down, x right, y DOWN in the unit you pass.
# =====================================================================================================================
@njit(parallel=True, cache=True)
def _seg_dist(X, Y, S_):
    """distance to a set of segments (n,4), plus arc-length parameter is not kept"""
    H, W = X.shape; out = np.empty((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            x, y = X[j, i], Y[j, i]; best = 1e18
            for k in range(S_.shape[0]):
                ax, ay, bx, by = S_[k, 0], S_[k, 1], S_[k, 2], S_[k, 3]
                dx, dy = bx - ax, by - ay; L = dx * dx + dy * dy
                t = 0.0 if L < 1e-18 else ((x - ax) * dx + (y - ay) * dy) / L
                t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                qx, qy = x - ax - t * dx, y - ay - t * dy
                d = qx * qx + qy * qy
                if d < best:
                    best = d
            out[j, i] = math.sqrt(best)
    return out


@njit(parallel=True, cache=True)
def _poly_in(X, Y, P):
    H, W = X.shape; n = P.shape[0]; out = np.empty((H, W), np.bool_)
    for j in prange(H):
        for i in range(W):
            x, y = X[j, i], Y[j, i]; c = False; k = n - 1
            for q in range(n):
                if (P[q, 1] > y) != (P[k, 1] > y) and x < (P[k, 0] - P[q, 0]) * (y - P[q, 1]) / (P[k, 1] - P[q, 1]) + P[q, 0]:
                    c = not c
                k = q
            out[j, i] = c
    return out


class Canvas:
    """w x h units drawn at `ppu` pixels per unit.  Every shape returns coverage 0..1 with one pixel of anti-aliasing."""

    def __init__(self, w, h, ppu, origin="topleft"):
        self.ppu = ppu; self.W = int(round(w * ppu)); self.H = int(round(h * ppu)); self.w, self.h = w, h
        x = (np.arange(self.W) + 0.5) / ppu; y = (np.arange(self.H) + 0.5) / ppu
        if origin == "center":
            x = x - w / 2; y = y - h / 2
        self.X, self.Y = np.meshgrid(x.astype(np.float64), y.astype(np.float64))

    def cov(self, sd, soft=1.0):
        return np.clip(0.5 - np.asarray(sd) * self.ppu / soft, 0, 1).astype(np.float32)

    def d_line(self, pts, closed=False):
        p = np.asarray(pts, float)
        q = np.concatenate([p, p[:1]]) if closed else p
        return _seg_dist(self.X, self.Y, np.concatenate([q[:-1], q[1:]], 1).astype(np.float64))

    def d_poly(self, pts):
        p = np.asarray(pts, float); d = self.d_line(p, True)
        return np.where(_poly_in(self.X, self.Y, p), -d, d)

    def poly(self, pts, soft=1.0):
        return self.cov(self.d_poly(pts), soft)

    def stroke(self, pts, width, closed=False, caps="round"):
        d = self.d_line(pts, closed) - width / 2
        if caps == "butt" and not closed:
            p = np.asarray(pts, float)
            for a, b in ((p[0], p[1]), (p[-1], p[-2])):
                t = (b - a) / np.linalg.norm(b - a)
                d = np.maximum(d, -((self.X - a[0]) * t[0] + (self.Y - a[1]) * t[1]) if True else d)
        return self.cov(d)

    def rrect(self, cx, cy, w, h, r):
        qx = np.abs(self.X - cx) - (w / 2 - r); qy = np.abs(self.Y - cy) - (h / 2 - r)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

    def circle(self, cx, cy, r):
        return np.hypot(self.X - cx, self.Y - cy) - r


def arc(cx, cy, r, a0, a1, n=24, ry=None):
    """points on an arc, degrees, y down, angle 0 = +x, 90 = +y (down)"""
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(a), cy + (ry if ry is not None else r) * np.sin(a)], 1)


# ---- a constant-stroke sign alphabet drawn from scratch: cap height 1, y down (0 = top, 1 = baseline), centre lines of the strokes
def _glyphs():
    s = 0.15; t = s / 2; b = 1 - t                   # stroke, top centre line, bottom centre line
    def A(*a, **k): return arc(*a, **k)
    G = {}
    def add(ch, width, *strokes): G[ch] = (width, [np.asarray(q, float) for q in strokes])
    w = 0.60; L = t; Rr = w - t
    add("A", 0.72, [(0.075, 1), (0.36, 0.05), (0.645, 1)], [(0.19, 0.70), (0.53, 0.70)])
    add("B", w, [(L, 0), (L, 1)], np.concatenate([[(L, t)], A(0.33, 0.285, 0.21, -90, 90, 16), [(L, 0.495)]]),
        np.concatenate([[(L, 0.495)], A(0.31, 0.71, 0.215, -90, 90, 16), [(L, b)]]))
    add("C", w, np.concatenate([[(Rr, 0.335)], A(0.30, 0.30, 0.225, 0, -180, 20), A(0.30, 0.70, 0.225, 180, 0, 20), [(Rr, 0.665)]]))
    add("D", 0.62, [(L, 0), (L, 1)], np.concatenate([[(L, t)], A(0.295, 0.325, 0.25, -90, 0, 12), A(0.295, 0.675, 0.25, 0, 90, 12), [(L, b)]]))
    add("E", 0.54, [(L, 0), (L, 1)], [(L, t), (0.54, t)], [(L, 0.49), (0.47, 0.49)], [(L, b), (0.54, b)])
    add("F", 0.52, [(L, 0), (L, 1)], [(L, t), (0.52, t)], [(L, 0.49), (0.45, 0.49)])
    add("G", 0.62, np.concatenate([[(0.545, 0.325)], A(0.31, 0.30, 0.235, 0, -180, 20), A(0.31, 0.70, 0.235, 180, 0, 20), [(0.545, 0.545), (0.34, 0.545)]]))
    add("H", w, [(L, 0), (L, 1)], [(Rr, 0), (Rr, 1)], [(L, 0.49), (Rr, 0.49)])
    add("I", s, [(t, 0), (t, 1)])
    add("J", 0.52, np.concatenate([[(0.445, 0)], A(0.26, 0.74, 0.185, 0, 180, 18), [(0.075, 0.66)]]))
    add("K", 0.62, [(L, 0), (L, 1)], [(0.56, 0), (0.10, 0.60)], [(0.24, 0.44), (0.57, 1)])
    add("L", 0.52, [(L, 0), (L, b), (0.52, b)])
    add("M", 0.74, [(L, 1), (L, 0.0)], [(0.09, 0.05), (0.37, 0.74), (0.65, 0.05)], [(0.665, 0.0), (0.665, 1)])
    add("N", 0.62, [(L, 1), (L, 0)], [(0.09, 0.05), (0.53, 0.95)], [(0.545, 0), (0.545, 1)])
    add("O", 0.62, np.concatenate([A(0.31, 0.31, 0.235, -180, 0, 22), A(0.31, 0.69, 0.235, 0, 180, 22), [(0.075, 0.31)]]))
    add("P", w, [(L, 0), (L, 1)], np.concatenate([[(L, t)], A(0.31, 0.31, 0.215 + 0.02, -90, 90, 16), [(L, 0.545)]]))
    add("R", 0.62, [(L, 0), (L, 1)], np.concatenate([[(L, t)], A(0.32, 0.30, 0.225, -90, 90, 16), [(L, 0.525)]]), [(0.33, 0.53), (0.55, 1)])
    add("S", w, np.concatenate([[(0.52, 0.29)], A(0.30, 0.285, 0.215, 0, -180, 18), A(0.30, 0.285, 0.215, 180, 118, 8),
                                A(0.30, 0.715, 0.215, -62, 0, 8), A(0.30, 0.715, 0.215, 0, 180, 18), [(0.08, 0.71)]]))
    add("T", 0.56, [(0, t), (0.56, t)], [(0.28, 0), (0.28, 1)])
    add("U", 0.62, np.concatenate([[(L, 0)], A(0.31, 0.69, 0.235, 180, 0, 22), [(0.545, 0)]]))
    add("V", 0.70, [(0.075, 0), (0.35, 0.95), (0.625, 0)])
    add("W", 0.92, [(0.075, 0), (0.26, 0.95), (0.46, 0.12), (0.66, 0.95), (0.845, 0)])
    add("X", 0.66, [(0.08, 0), (0.58, 1)], [(0.58, 0), (0.08, 1)])
    add("Y", 0.68, [(0.075, 0), (0.34, 0.54), (0.605, 0)], [(0.34, 0.5), (0.34, 1)])
    add("0", 0.60, np.concatenate([A(0.30, 0.31, 0.225, -180, 0, 22), A(0.30, 0.69, 0.225, 0, 180, 22), [(0.075, 0.31)]]))
    add("1", 0.30, [(0.225, 0), (0.225, 1)], [(0.02, 0.24), (0.21, 0.07)])
    add("2", 0.58, np.concatenate([A(0.285, 0.30, 0.22, -178, 25, 22), [(0.10, b)]]), [(0.02, b), (0.58, b)])
    add("3", 0.58, np.concatenate([[(0.03, t), (0.50, t), (0.27, 0.41)], A(0.28, 0.70, 0.225, -82, 165, 26)]))
    add("4", 0.62, [(0.44, 1), (0.44, 0.03), (0.07, 0.70), (0.62, 0.70)])
    add("5", 0.58, np.concatenate([[(0.52, t), (0.12, t), (0.10, 0.44)], A(0.28, 0.68, 0.23, -120, 160, 26)]))
    add("6", w, np.concatenate([A(0.32, 0.32, 0.245, -40, -180, 20), A(0.30, 0.69, 0.225, 180, -180, 34)]))
    add("7", 0.56, [(0.02, t), (0.49, t), (0.20, 1)])
    add("8", w, A(0.30, 0.275, 0.20, 0, 360, 34), A(0.30, 0.70, 0.225, 0, 360, 34))
    add("9", w, np.concatenate([A(0.28, 0.68, 0.245, 140, 0, 20), A(0.30, 0.31, 0.225, 0, -360, 34)]))
    add("%", 0.86, A(0.185, 0.24, 0.12, 0, 360, 22, ry=0.165), A(0.675, 0.76, 0.12, 0, 360, 22, ry=0.165), [(0.66, 0.02), (0.20, 0.98)])
    add(".", s, [(t, b), (t, b + 0.001)])
    add("-", 0.36, [(0.02, 0.5), (0.34, 0.5)])
    add("'", s, [(t, 0.02), (t, 0.22)])
    add("/", 0.5, [(0.46, 0), (0.04, 1)])
    add("&", 0.70, np.concatenate([[(0.66, 1), (0.16, 0.36)], A(0.30, 0.235, 0.155, 150, 390, 18), [(0.12, 0.60)], A(0.29, 0.73, 0.20, 215, 20, 18), [(0.62, 0.52)]]))
    add(" ", 0.30)
    return G


GLYPH = _glyphs()


def text_width(txt, h, track=0.16):
    return sum(GLYPH[c][0] + track for c in txt) * h - track * h


def text_dist(cv, txt, x, y, h, track=0.16, align="center", sx=1.0):
    """distance to the letter centre lines; stroke = 0.15 h.  y = top of the caps."""
    w = text_width(txt, h, track) * sx
    x0 = x - (w / 2 if align == "center" else (w if align == "right" else 0))
    segs = []
    for c in txt:
        gw, st = GLYPH[c]
        for q in st:
            p = q * (h * sx, h) + (x0, y)
            segs.append(np.concatenate([p[:-1], p[1:]], 1))
        x0 += (gw + track) * h * sx
    return _seg_dist(cv.X, cv.Y, np.concatenate(segs).astype(np.float64))


def text(cv, txt, x, y, h, track=0.16, align="center", weight=0.15, sx=1.0, square=True):
    """sign lettering: butt ends are faked by clipping to the cap band"""
    d = text_dist(cv, txt, x, y, h, track, align, sx) - weight * h / 2
    if square:
        d = np.maximum(d, np.maximum(y - cv.Y, cv.Y - (y + h)))
    return cv.cov(d)


def lathe_uv(name, prof, segs=24, axis="X", parts=None, part=0, phase=0.0, sharp=None, scale=1.0):
    """Lathe with its own unwrapping: runs of the profile that are mostly axial become strips, mostly radial runs become
    discs (polar layout by arc length).  prof = [(r, h)...] low h -> high h gives outward normals.  UVs in metres."""
    prof = [(float(r) * scale, float(h) * scale) for r, h in prof]; n = len(prof)
    kinds = []
    for i in range(n - 1):
        dr, dh = prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]
        kinds.append("strip" if abs(dh) > abs(dr) * 1.05 else ("in" if dr < 0 else "out"))
    runs = []; i = 0
    while i < n - 1:
        j = i
        while j + 1 < n - 1 and kinds[j + 1] == kinds[i] and not (sharp and (j + 1) in sharp):
            j += 1
        runs.append((i, j + 1, kinds[i])); i = j + 1
    V = []; rings = []
    for r, h in prof:
        if r < 1e-9:
            rings.append([len(V)]); V.append((0, 0, h))
        else:
            rings.append([len(V) + k for k in range(segs)])
            V += [(r * math.cos(2 * math.pi * (k + phase) / segs), r * math.sin(2 * math.pi * (k + phase) / segs), h) for k in range(segs)]
    F, U, P = [], [], []; off = 0.0
    for a, b, kind in runs:
        L = [0.0]
        for i in range(a, b):
            L.append(L[-1] + math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]))
        rm = max(prof[i][0] for i in range(a, b + 1))

        def uv(i, k):
            if kind == "strip":
                return (off + 2 * math.pi * rm * k / segs, L[i - a])
            r0 = prof[a][0] + L[i - a] if kind == "out" else prof[b][0] + (L[-1] - L[i - a])
            t = 2 * math.pi * (k + phase) / segs * (-1 if kind == "out" else 1)
            return (off + r0 * math.cos(t), r0 * math.sin(t))
        for i in range(a, b):
            A, B_ = rings[i], rings[i + 1]; pt = parts[i] if parts is not None else part
            for k in range(segs):
                k2 = (k + 1) % segs
                if len(A) == 1:
                    F.append((A[0], B_[k2], B_[k])); U += [uv(i, k + 0.5), uv(i + 1, k + 1), uv(i + 1, k)]
                elif len(B_) == 1:
                    F.append((A[k], A[k2], B_[0])); U += [uv(i, k), uv(i, k + 1), uv(i + 1, k + 0.5)]
                else:
                    F.append((A[k], A[k2], B_[k2], B_[k])); U += [uv(i, k), uv(i, k + 1), uv(i + 1, k + 1), uv(i + 1, k)]
                P.append(pt)
        off += 10.0
    o = obj_from(name, V, F, np.array(P, np.int32), uvs=U)
    if axis == "X":
        xf(o, R("Y", 90))
    elif axis == "Y":
        xf(o, R("X", -90))
    return o


# =====================================================================================================================
#  THE BOARD
# =====================================================================================================================
MM = 0.001
WHEEL_R, WHEEL_W = 36 * MM, 60 * MM
AXLE_Z = WHEEL_R                       # axle height over the ground
TRUCK_H = 58 * MM                      # axle to base plate top
RISER = 3 * MM
THICK = 12 * MM                        # nine plies plus grip
MOUNT_F = 0.330                        # truck centre from the middle of the board (wheelbase 0.66)
BASE_Z = AXLE_Z + TRUCK_H              # top of the base plate
DECK_BOT = BASE_Z + RISER              # deck underside at the trucks
DECK_TOP = DECK_BOT + THICK            # deck top at the trucks, on the centre line
HANGER_HALF = 65 * MM
WHEEL_X = HANGER_HALF + 1.5 * MM + WHEEL_W / 2
HL, HW = 0.470, 0.1225                 # half length, half width

# surface ids
GRIP, PLY, PAINT, BASE, HANGER, STEEL, BUSH, CUP, TREAD, SIDE_O, SIDE_I, CORE, BEAR, RACE, RUBBER, BOLT, NYLON, WASH, BOLT2 = range(1, 20)


def _outline_curve():
    from scipy.interpolate import CubicSpline
    P = np.array([(0, -0.470), (0.040, -0.4688), (0.069, -0.4595), (0.0865, -0.4395), (0.0985, -0.4080), (0.1105, -0.3620), (0.1188, -0.3000),
                  (0.1223, -0.2250), (0.1210, -0.1200), (0.1192, 0.0000), (0.1207, 0.1200), (0.1223, 0.2250), (0.1180, 0.3020),
                  (0.1072, 0.3640), (0.0930, 0.4100), (0.0790, 0.4395), (0.0610, 0.4585), (0.0345, 0.4682), (0, 0.4700)])
    full = np.concatenate([P, P[-2:0:-1] * (-1, 1), P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))])
    c = CubicSpline(s, full, bc_type="periodic")
    t = np.linspace(0, s[-1], 6001)[:-1]; q = c(t); d = c(t, 1)
    nrm = np.stack([d[:, 1], -d[:, 0]], 1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return q, nrm                                                    # x>0 half first, from the tail (f=-HL) round the nose


def half_width(f):
    if not hasattr(half_width, "t"):
        q, _ = _outline_curve(); h = q[: len(q) // 2 + 1]; half_width.t = (h[:, 1], h[:, 0])
    return np.maximum(np.interp(np.clip(f, -HL, HL), *half_width.t), 0.03)


def deck_top(x, f):
    """height of the standing surface (grip) over the ground"""
    x = np.asarray(x, float); f = np.asarray(f, float); a = np.abs(f)
    w = half_width(f); u = np.clip(np.abs(x) / w, 0, 1.02)
    z = np.full(np.broadcast(x, f).shape, DECK_TOP)
    z = z - 7.0 * MM * np.clip(1 - (a / 0.275) ** 2, 0, 1) ** 1.15                                   # rocker
    z = z + 5.0 * MM * np.clip((a - 0.375) / 0.095, 0, 1.05) ** 2                                    # ends lift a touch
    hc = 11.5 * MM * (1 - sst(0.24, 0.36, a)) + 4.5 * MM * sst(0.24, 0.36, a) * (1 - sst(0.38, 0.465, a))   # concave
    z = z + hc * np.clip((u - 0.40) / 0.60, 0, 1.03) ** 1.75
    ww = sst(-0.275, -0.215, f) * (1 - sst(-0.02, 0.07, f)) + 0.55 * sst(0.07, 0.13, f) * (1 - sst(0.215, 0.27, f))
    z = z + 3.0 * MM * ww * np.exp(-(x / 0.0165) ** 2)                                               # W
    for fa, s in ((MOUNT_F, 1.0), (-MOUNT_F, 1.0)):
        z = z + 6.5 * MM * np.exp(-((f - fa) / 0.047) ** 2) * sst(0.56, 1.0, u)                      # wheel flares
    for fa in (0.232, -0.232):
        z = z + 4.6 * MM * np.exp(-((f - fa) / 0.030) ** 2) * sst(0.50, 0.96, u)                     # gas pedals
    return z


def deck_mesh(ns=38, nt=12, edge=True, name="deck_shell", profile="full"):
    """returns object with parts GRIP / PLY / PAINT.  uv: grip and paint planar in metres (x, f), edge = (half arc length, profile length)"""
    q, nm = _outline_curve(); n = len(q)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([q, q[:1]]), axis=0), axis=1))]); per = s[-1]
    # patch corners: where the outline normal passes 45 degrees
    ang = np.degrees(np.arctan2(nm[:, 1], nm[:, 0]))
    half = n // 2
    i_tail = int(np.argmin(np.abs(ang[:half // 2] + 45))); i_nose = half // 2 + int(np.argmin(np.abs(ang[half // 2:half] - 45)))
    st, sn = s[i_tail], s[i_nose]
    # boundary parameters: rail (tail corner -> nose corner) and the two ends, denser where the outline or the relief bends
    fr = np.linspace(0, 1, ns + 1)
    rail = st + (sn - st) * fr
    end_n = np.linspace(0, 1, nt + 1)                               # across the nose from right corner(+x) to left(-x)
    nose = sn + (per / 2 - sn) * 2 * end_n
    tail = -st + 2 * st * end_n                                    # from -x corner to +x corner

    def at(sv):
        sv = np.mod(sv, per)
        i = np.interp(sv, s, np.arange(n + 1)); i0 = np.floor(i).astype(int) % n; i1 = (i0 + 1) % n; t = (i - np.floor(i))[:, None]
        p = q[i0] * (1 - t) + q[i1] * t; m = nm[i0] * (1 - t) + nm[i1] * t
        return p, m / np.linalg.norm(m, axis=1, keepdims=True)
    # one closed boundary loop of parameters, order: right rail up, nose, left rail down, tail
    loop = np.concatenate([rail[:-1], nose[:-1], per - rail[::-1][:-1], tail[:-1]])
    pl, ml = at(loop); k = len(loop)

    def grid(inset):
        """Coons patch over the inset outline -> (ns+1, nt+1, 2)"""
        b = pl - ml * inset
        right = b[0:ns + 1]; ns_, nt_ = ns, nt
        nose_ = b[ns_: ns_ + nt_ + 1]                               # +x -> -x
        left = b[ns_ + nt_: 2 * ns_ + nt_ + 1][::-1]                # tail -> nose
        tail_ = np.concatenate([b[2 * ns_ + nt_:], b[:1]])          # -x -> +x
        tail_r = tail_[::-1]                                        # +x -> -x
        S_ = np.linspace(0, 1, ns_ + 1)[:, None, None]; T_ = np.linspace(0, 1, nt_ + 1)[None, :, None]
        Lc = (1 - T_) * right[:, None] + T_ * left[:, None]
        Ld = (1 - S_) * tail_r[None] + S_ * nose_[None]
        B = ((1 - S_) * (1 - T_) * right[0] + (1 - S_) * T_ * left[0] + S_ * (1 - T_) * right[-1] + S_ * T_ * left[-1])
        return Lc + Ld - B
    prof_full = [(-3.4, 0.0), (-1.2, -0.7), (-0.1, -2.6), (0.0, -8.6), (-1.0, -10.9), (-3.6, -12.0)]
    prof_low = [(-2.0, 0.0), (0.0, -2.2), (0.0, -9.6), (-2.6, -12.0)]
    prof = [(a * MM, b * MM) for a, b in (prof_full if profile == "full" else prof_low)]
    V, F, U, P = [], [], [], []

    def bpt(p, z):
        return (p[0], -p[1], z)
    ztop = lambda p: deck_top(p[..., 0], p[..., 1])
    zout = ztop(pl)
    g_top = grid(-prof[0][0]); g_bot = grid(-prof[-1][0])
    # height of the first ring follows the true surface; the rest of the edge profile hangs from the outline height
    idx_t = np.arange((ns + 1) * (nt + 1)).reshape(ns + 1, nt + 1); base = 0
    V += [bpt(p, float(z)) for p, z in zip(g_top.reshape(-1, 2), ztop(g_top).ravel())]
    idx_b = idx_t + len(V)
    V += [bpt(p, float(z) - THICK) for p, z in zip(g_bot.reshape(-1, 2), ztop(g_bot).ravel())]
    for i in range(ns):
        for j in range(nt):
            a, b, c, d = idx_t[i, j], idx_t[i + 1, j], idx_t[i + 1, j + 1], idx_t[i, j + 1]
            F.append((a, b, c, d)); P.append(GRIP); U += [(V[m][0], -V[m][1]) for m in (a, b, c, d)]
            a, b, c, d = idx_b[i, j], idx_b[i, j + 1], idx_b[i + 1, j + 1], idx_b[i + 1, j]
            F.append((a, b, c, d)); P.append(PAINT); U += [(V[m][0], -V[m][1]) for m in (a, b, c, d)]

    def ring_of(idx):
        r = [idx[i, 0] for i in range(ns)] + [idx[ns, j] for j in range(nt)] + [idx[i, nt] for i in range(ns, 0, -1)] + [idx[0, j] for j in range(nt, 0, -1)]
        return r
    if edge:
        rings = [ring_of(idx_t)]
        for dn, dz in prof[1:-1]:
            rings.append(list(range(len(V), len(V) + k)))
            V += [bpt(p + m * dn, float(z) + dz) for p, m, z in zip(pl, ml, zout)]
        rings.append(ring_of(idx_b))
        acc = np.concatenate([[0], np.cumsum([math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]) for i in range(len(prof) - 1)])])
        hs = np.minimum(np.mod(loop, per), per - np.mod(loop, per))    # both rails share the same strip
        hs2 = np.concatenate([hs, hs[:1]])
        for i in range(len(rings) - 1):
            for j in range(k):
                j2 = (j + 1) % k
                F.append((rings[i][j], rings[i + 1][j], rings[i + 1][j2], rings[i][j2])); P.append(PLY)
                U += [(hs2[j], acc[i]), (hs2[j], acc[i + 1]), (hs2[j + 1], acc[i + 1]), (hs2[j + 1], acc[i])]
    o = obj_from(name, V, F, np.array(P, np.int32), uvs=U)
    fix = o.data.polygons[0].normal.z                               # top must face up
    if fix < 0:
        o.data.flip_normals()
    o["edge_len"] = per / 2; o["edge_w"] = float(acc[-1]) if edge else 0.0
    return o


# ---------------------------------------------------------------- truck, front truck frame: x lateral, y = -outward, z up, z=0 at the base plate top
def _uz(u, z):
    """truck side-view point in mm (u outward, z up) -> (y, z) metres"""
    return (-u * MM, z * MM)


_A = np.array([0.0, -58.0])                                         # axle
_R = np.array([12.0, -20.5])                                        # hanger ring centre
_P = np.array([-22.0, -50.0])                                       # pivot tip
_D = (_P - _R) / np.linalg.norm(_P - _R)                            # steering axis, ring -> pivot
_N = np.array([-_D[1], _D[0]])                                      # king pin direction, away from the deck
STEER_DEG = math.degrees(math.atan2(abs(_D[1]), abs(_D[0])))


def _side_prism(name, poly_uz, half, part, bev=0.0, segs=1):
    """side-view polygon (u, z in mm) extruded across x"""
    n = len(poly_uz); V = []
    for sx in (-half, half):
        for u, z in poly_uz:
            y, zz = _uz(u, z); V.append((sx * MM, y, zz))
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)]
    o = obj_from(name, V, F, part); fix_normals(o)
    if bev:
        bevel(o, bev * MM, segs)
    return o


def _on_axis(o, origin_uz, dir_uz):
    """place a +Z lathe so its axis runs along dir (u, z) starting at origin"""
    y, z = _uz(*origin_uz); d = Vector((0, -dir_uz[0], dir_uz[1])).normalized()
    q = Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
    return xf(o, T(0, y, z) @ q)


def base_plate():
    """machined base plate with king pin seat and a pivot tower that hooks over the pivot cup"""
    P = _P; D = _D; N = _N
    pl = rounded_rect(58, 84, 7, 3)
    V = [(x * MM, y * MM, 0) for x, y in pl] + [(x * MM, y * MM, -7.0 * MM) for x, y in pl]; n = len(pl)
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)]
    plate = obj_from("bp_plate", V, F, BASE); fix_normals(plate); xf(plate, T(0, 3 * MM, 0))
    f0 = P - D * 3.5
    tower = [(-41, -4), (-24.5, -4), (-25.5, -31), tuple(f0 - N * 9.0), tuple(f0 + N * 9.0), tuple(f0 + N * 9.0 + D * 10), (-34, -58.5), (-41.5, -40), (-44, -7)]
    tw = _side_prism("bp_tower", tower, 13.0, BASE)
    # lightening pockets, both sides
    for sx in (-1, 1):
        pk = _side_prism("pk", [(-39.5, -11), (-28.5, -11), (-29, -32), (-30.5, -47), (-34.5, -51), (-39, -36)], 4.0, BASE)
        xf(pk, T(sx * 13.0 * MM, 0, 0)); boolean(tw, pk)
    # gusset wedge under the king pin seat
    seat0 = _R - N * 18.0
    wedge = [(5.0, -4), tuple(seat0 + N * 0.6 - D * 1.0), tuple(seat0 + N * 0.6 + D * 14.5), (-15.5, -19.0), (-19.5, -4)]
    wd = _side_prism("bp_wedge", wedge, 14.0, BASE)
    boolean(plate, tw, "UNION"); boolean(plate, wd, "UNION")
    drop_loose(plate, 2e-5)
    bevel(plate, 0.9 * MM, 1, 28)
    kill_faces(plate, lambda c, n: n.z > 0.9 and c.z > -0.1 * MM)          # glued to the riser, never seen
    return _ren(plate, "base_plate")


def truck_static():
    """bushings, washers, king pin, nut, pivot cup, riser: bolted to the deck, do not steer"""
    R0, N, D, P = _R, _N, _D, _P
    out = []
    up = -1
    # board side barrel bushing, from the seat to the ring
    b1 = lathe_uv("bush_board", [(12.2, 0), (13.3, 2.4), (13.3, 11.0), (12.4, 13.4)], 16, "Z", part=BUSH, scale=MM); _on_axis(b1, R0 - N * 18.0, N); out.append(b1)
    b2 = lathe_uv("bush_road", [(12.3, 0), (13.1, 2.2), (12.6, 10.4), (11.6, 12.6)], 18, "Z", part=BUSH, scale=MM); _on_axis(b2, R0 + N * 4.6, N); out.append(b2)
    w = lathe_uv("washer", [(14.2, -0.2), (14.2, 1.6), (13.4, 2.2), (6.0, 2.2)], 20, "Z", part=WASH, scale=MM); _on_axis(w, R0 + N * 16.8, N); out.append(w)
    nut = lathe_uv("kp_nut", [(8.6, 0), (9.0, 0.6), (9.0, 6.0), (8.2, 6.9), (6.4, 7.4)], 6, "Z", part=STEEL, scale=MM); _on_axis(nut, R0 + N * 19.0, N); out.append(nut)
    nyl = lathe_uv("kp_nylon", [(6.9, 7.0), (6.7, 9.6), (4.7, 9.8)], 12, "Z", part=NYLON, scale=MM); _on_axis(nyl, R0 + N * 19.0, N); out.append(nyl)
    pin = lathe_uv("kp_end", [(4.8, 9.0), (4.8, 11.6), (4.0, 12.6), (0, 12.6)], 10, "Z", part=STEEL, scale=MM); _on_axis(pin, R0 + N * 19.0, N); out.append(pin)
    cup = lathe_uv("pivot_cup", [(8.2, -0.6), (8.0, 2.0), (5.0, 2.2), (4.4, -0.6)], 14, "Z", part=CUP, scale=MM); _on_axis(cup, P - D * 3.5, -D); out.append(cup)
    ris = obj_from("riser", *_plate_arrays(58.6, 84.6, 7, 0.0, 3.2), RUBBER); xf(ris, T(0, 3 * MM, 0)); fix_normals(ris)
    kill_faces(ris, lambda c, n: abs(n.z) > 0.9); smart_metric_uv(ris); out.append(ris)
    return out


def _plate_arrays(w, h, r, z0, z1):
    pl = rounded_rect(w, h, r, 3); n = len(pl)
    V = [(x * MM, y * MM, z0 * MM) for x, y in pl] + [(x * MM, y * MM, z1 * MM) for x, y in pl]
    F = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return V, F


BOLTS = [(x, u) for u in (-27 - 3, 27 - 3) for x in (-20.6, 20.6)]    # truck frame, mm


def hanger():
    """machined hanger: side-profile yoke, tapered milled arms with pockets, pivot pin.  Truck frame."""
    R0, N, D, P, A = _R, _N, _D, _P, _A
    def q(d, n):                                                     # yoke frame -> (u, z)
        return tuple(R0 + D * d + N * n)
    a_d, a_n = float((A - R0) @ D), float((A - R0) @ N)
    # yoke: ring plate running along the steering axis, dropping to the axle bar
    yoke = [q(-15.5, -4.5), q(26.5, -4.5), q(29.5, 1.5), q(a_d + 9.0, a_n - 7.0), q(a_d + 10.0, a_n + 3.0), q(a_d + 3.5, a_n + 10.0), q(a_d - 6.5, a_n + 9.0),
            q(a_d - 11.5, a_n - 1.5), q(16.0, 4.5), q(-15.5, 4.5)]
    y = _side_prism("hg_yoke", yoke, 14.5, HANGER)
    ring = lathe("hg_ring", [(16.2, -4.5), (16.2, 4.5)], 24, "Z", part=HANGER, caps=True, loc=(0, 0, 0)); xf(ring, S(MM, MM, MM)); _on_axis(ring, R0, N)
    # trim the square end of the yoke plate so the round ring shows
    for sx in (-1, 1):
        c = obj_from("cut", [(0, 0, -8 * MM), (0, 0, 8 * MM), (30 * MM, 0, 8 * MM), (30 * MM, 0, -8 * MM), (0, -40 * MM, -8 * MM), (0, -40 * MM, 8 * MM), (30 * MM, -40 * MM, 8 * MM), (30 * MM, -40 * MM, -8 * MM)],
                     [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], HANGER); fix_normals(c)
        xf(c, T(8.0 * MM, 0, 0)); xf(c, T(0, 2 * MM, 0))
        if sx < 0: xf(c, S(-1, 1, 1))
        # orient: local z -> N, local -y -> -D (outboard end of the ring)
        dy, dz = -(-D[0]) , -D[1]
        m = Matrix(((1, 0, 0, 0), (0, D[0] * -1, -N[0], 0), (0, D[1], N[1], 0), (0, 0, 0, 1)))
        # columns: x, local y (+y = D direction inboard), local z (= N)
        m = Matrix(((1, 0, 0, 0), (0, -D[0], -N[0], 0), (0, D[1], N[1], 0), (0, 0, 0, 1)))
        yy, zz = _uz(*R0); xf(c, T(0, yy, zz) @ m)
        boolean(y, c)
    boolean(y, ring, "UNION")
    # arms: eight-sided sections lofted along x, a milled I-section between the yoke and the end boss
    ay, az = _uz(*A)

    def sect(x, hy, hz, c, lift=0.0, back=0.0):
        """octagon half sizes hy (fore-aft), hz (vertical) with chamfer c, centred on the axle"""
        pts = [(hy, hz - c), (hy - c, hz), (-hy + c, hz), (-hy, hz - c), (-hy, -hz + c), (-hy + c, -hz), (hy - c, -hz), (hy, -hz + c)]
        return [(x * MM, ay + (p + back) * MM, az + (z + lift) * MM) for p, z in pts]
    stations = [(0, 9.6, 10.4, 3.2, 0.6, 0), (15, 9.6, 10.4, 3.2, 0.6, 0), (20, 9.4, 10.6, 3.0, 0.8, 0), (30, 9.0, 9.4, 2.8, 0.4, 0), (50, 8.4, 8.2, 2.6, 0, 0), (57.5, 8.2, 8.0, 2.6, 0, 0)]
    left = [sect(-x, *r) for x, *r in reversed(stations)]; right = [sect(x, *r) for x, *r in stations[1:]]
    bar = loft("hg_bar", left + right, HANGER)
    # pockets on the front and the back face of each arm: long milled triangles-ish trapezoids
    for sx in (-1, 1):
        for sy in (-1, 1):
            z0 = az + 0.3 * MM
            pk = [(21.5, 6.0), (48.0, 4.0), (51.0, 2.0), (51.0, -2.6), (48.0, -4.4), (21.5, -6.0), (19.0, -3.5), (19.0, 3.5)]
            Vp = [(sx * x * MM, ay + sy * 5.4 * MM, z0 + z * MM) for x, z in pk] + [(sx * x * MM, ay + sy * 14 * MM, z0 + z * MM) for x, z in pk]; n = len(pk)
            Fp = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)]
            c = obj_from("pk", Vp, Fp, HANGER); fix_normals(c); boolean(bar, c)
    boolean(bar, y, "UNION")
    drop_loose(bar, 3e-5)
    bevel(bar, 0.75 * MM, 1, 50)
    parts = [bar]
    # end bosses, axle, speed rings, axle nuts
    boss = lathe_uv("hg_boss", [(7.8, 57.0), (7.8, 63.8), (7.1, 65.0), (4.0, 65.0)], 18, "X", part=HANGER, scale=MM)
    ax_in = lathe_uv("ax_in", [(6.4, 64.8), (6.4, 66.6), (3.9, 66.6), (3.9, 78.0)], 10, "X", part=STEEL, scale=MM)
    wo = WHEEL_X / MM + 13.6
    ax_out = lathe_uv("ax_out", [(6.6, wo + 0.1), (6.6, wo + 1.2), (4.0, wo + 1.2)], 12, "X", part=WASH, scale=MM)
    nut = lathe_uv("ax_nut", [(7.5, wo + 1.2), (7.5, wo + 6.0), (6.5, wo + 7.0), (5.7, wo + 7.2)], 6, "X", part=STEEL, scale=MM)
    nyl = lathe_uv("ax_nyl", [(5.9, wo + 7.0), (5.6, wo + 8.8), (3.9, wo + 8.9)], 12, "X", part=NYLON, scale=MM)
    end = lathe_uv("ax_end", [(3.9, wo + 8.6), (3.9, wo + 10.6), (3.2, wo + 11.3), (0, wo + 11.3)], 10, "X", part=STEEL, scale=MM)
    side = [boss, ax_in, ax_out, nut, nyl, end]
    for o in side:
        xf(o, T(0, ay, az))
    pin = lathe_uv("pivot_pin", [(8.2, 0), (6.6, 5.0), (5.6, 14.5), (4.3, 17.5)], 14, "Z", part=HANGER, scale=MM); _on_axis(pin, R0 + D * 25.0, D)
    return bar, side, pin


def wheel(segs=34, name="wheel_mesh", low=False):
    """72 x 60 square lip, offset core.  +X is the outer (street) side.  Pivot = hub centre."""
    if low:
        prof = [(11.0, -19.5), (20.0, -21.0), (34.4, -30.0), (36.0, -28.8), (36.0, 28.8), (34.4, 30.0), (19.5, 16.5), (11.0, 13.6), (0, 13.6)]
        parts = [CORE, SIDE_I, SIDE_I, TREAD, SIDE_O, SIDE_O, CORE, BEAR]
        return lathe_uv(name, prof, segs, "X", parts=parts, scale=MM)
    prof = [(4.0, -19.4), (10.9, -19.4), (11.3, -20.6), (18.6, -20.8), (31.2, -28.6), (34.4, -30.0), (35.5, -29.6), (35.85, -28.8),
            (36.0, 28.8), (35.6, 29.65), (34.6, 30.0), (31.4, 28.7), (25.5, 22.4), (19.7, 16.9), (18.2, 15.7), (11.4, 14.9), (10.9, 13.6), (4.0, 13.6)]
    parts = [BEAR, CORE, CORE, SIDE_I, SIDE_I, SIDE_I, SIDE_I, TREAD, SIDE_O, SIDE_O, SIDE_O, SIDE_O, SIDE_O, CORE, CORE, CORE, BEAR]
    return lathe_uv(name, prof, segs, "X", parts=parts, scale=MM)


def deck_bolt(part=None):
    return lathe_uv("deck_bolt", [(5.1, -0.6), (5.0, 0.6), (4.2, 1.2), (0, 1.2)], 10, "Z", part=part or BOLT, scale=MM)


def deck_nut():
    a = lathe_uv("deck_nut", [(5.5, 0), (5.5, 3.2), (4.8, 3.9), (2.6, 4.2)], 6, "Z", part=STEEL, scale=MM)
    b = lathe_uv("deck_stud", [(2.4, 3.9), (2.3, 7.4), (0, 7.6)], 7, "Z", part=STEEL, scale=MM)
    o = join([a, b], "deck_nut"); xf(o, S(1, 1, -1)); return o


def transfer_uv(low, high, normal_weight=0.02, parts=True):
    """give a hand-built low mesh the texels of `high`: each low face picks the island under it, then every corner is mapped
    through the plane of the nearest triangle of that same island (so faces never straddle a seam)"""
    from mathutils.bvhtree import BVHTree
    me = high.data; me.calc_loop_triangles(); co = verts_of(high).astype(np.float64); uv = get_uv(high).astype(np.float64)
    tv = np.array([tuple(t.vertices) for t in me.loop_triangles]); tl = np.array([tuple(t.loops) for t in me.loop_triangles]); tp = np.array([t.polygon_index for t in me.loop_triangles])
    isl = uv_islands(high)[tp]; hp = get_part(high)[tp]; nrm = np.cross(co[tv[:, 1]] - co[tv[:, 0]], co[tv[:, 2]] - co[tv[:, 0]]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-20
    lp = get_part(low); lme = low.data; trees = {}
    def tree(key, sel):
        if key not in trees:
            idx = np.nonzero(sel)[0]; trees[key] = (BVHTree.FromPolygons([tuple(c) for c in co], [tuple(int(i) for i in tv[k]) for k in idx]), idx)
        return trees[key]
    lco = verts_of(low).astype(np.float64); out = np.zeros((len(lme.loops), 2))
    for f in lme.polygons:
        c = np.array(f.center); n = np.array(f.normal); sel = (hp == lp[f.index]) if parts and (hp == lp[f.index]).any() else np.ones(len(hp), bool)
        # nearest triangle that also faces the same way
        key = ("n", int(lp[f.index]) if parts else 0, tuple(np.round(n * 1.5).astype(int))); s2 = sel & (nrm @ n > 0.25)
        if not s2.any(): key = ("p", int(lp[f.index]) if parts else 0); s2 = sel
        bv, idx = tree(key, s2); hit = bv.find_nearest(Vector(c)); i = int(isl[idx[hit[2]]])
        bv, idx = tree(("i", i), isl == i)
        for li, vi in zip(f.loop_indices, f.vertices):
            h = bv.find_nearest(Vector(lco[vi])); t = idx[h[2]]; A, B_, C_ = co[tv[t]]; e1, e2, d = B_ - A, C_ - A, np.array(h[0]) - A
            m = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]]); r = np.array([d @ e1, d @ e2]); w = np.linalg.solve(m + np.eye(2) * 1e-18, r); u = uv[tl[t]]
            out[li] = u[0] + w[0] * (u[1] - u[0]) + w[1] * (u[2] - u[0])
    set_uv(low, out); return low


# ---------------------------------------------------------------- unique parts, UVs, assembly
HW_SIZE = 2048
GRIP_PPM, GRIP_CX = 2100.0, 272.0                                     # grip region of the hardware atlas
EDGE_X0, EDGE_X1 = 554.0, 614.0                                       # ply edge strip, full height
HW_RECT = (624, 4, 2044, 2044)
GFX_PPM = 2048.0                                                      # underside graphic: 512 px = 0.25 m per variant


def map_deck_uv(o, edge_len, edge_w):
    """planar / strip UVs in metres -> atlas UVs.  Grip and edge live in the hardware atlas, the paint in the graphic atlas"""
    uv = get_uv(o).astype(np.float64); part = get_part(o); vi, ls, lt, co = _loops(o.data)
    lp = np.repeat(part, lt); out = np.empty_like(uv)
    g = lp == GRIP
    out[g, 0] = (GRIP_CX + uv[g, 0] * GRIP_PPM) / HW_SIZE; out[g, 1] = 1 - (HW_SIZE / 2 - uv[g, 1] * GRIP_PPM) / HW_SIZE
    e = lp == PLY
    out[e, 0] = (EDGE_X0 + uv[e, 1] / edge_w * (EDGE_X1 - EDGE_X0)) / HW_SIZE
    out[e, 1] = (4 + uv[e, 0] / edge_len * (HW_SIZE - 8)) / HW_SIZE
    b = lp == PAINT
    out[b, 0] = (256 + uv[b, 0] * GFX_PPM) / 2048.0; out[b, 1] = 1 - (1024 - uv[b, 1] * GFX_PPM) / 2048.0
    set_uv(o, out)
    return o


def build_unique():
    """every distinct part once, UVs packed into the atlases.  Returns a dict; truck parts are in the truck frame, the wheel at its hub"""
    d = {}
    d["deck"] = deck_mesh(); el, ew = d["deck"]["edge_len"], d["deck"]["edge_w"]
    map_deck_uv(d["deck"], el, ew); finish_normals(d["deck"], 40, False)
    d["base"] = base_plate(); finish_normals(d["base"], 30); smart_metric_uv(d["base"], 50)
    st = truck_static()
    for o in st: finish_normals(o, 34, False)
    d["static"] = merge(st, "truck_static")
    bar, side, pin = hanger(); finish_normals(bar, 30); smart_metric_uv(bar, 50); d["bar"] = bar
    for o in side + [pin]: finish_normals(o, 34, False)
    d["axle"] = merge(side, "axle_side"); d["pin"] = pin
    d["wheel"] = wheel(); finish_normals(d["wheel"], 34, False)
    d["bolt"] = deck_bolt(); d["bolt2"] = deck_bolt(BOLT2); _ren(d["bolt2"], "deck_bolt2"); d["nut"] = deck_nut()
    for k in ("bolt", "bolt2", "nut"): finish_normals(d[k], 34, False)
    keys = ["wheel", "bar", "base", "static", "axle", "pin", "bolt", "bolt2", "nut"]
    w = {"wheel": 1.30, "bar": 1.0, "base": 0.92, "static": 0.95, "axle": 1.0, "pin": 0.8, "bolt": 1.6, "bolt2": 1.6, "nut": 0.8}
    pack([d[k] for k in keys], HW_RECT, (HW_SIZE, HW_SIZE), margin=5, weights=[w[k] for k in keys], log_name="hardware")
    return d


def truck_xf(front):
    return T(0, -MOUNT_F, BASE_Z) if front else T(0, MOUNT_F, BASE_Z) @ R("Z", 180)


def place(d, keys_deck=True, wheels=True):
    """assembled copies: returns dict node -> list of objects in board space"""
    out = {"deck": [duplicate(d["deck"])], "truck_front": [], "truck_rear": [], "wheels": []}
    for front in (True, False):
        X = truck_xf(front); nm = "truck_front" if front else "truck_rear"
        for k in ("base", "static"):
            out["deck"].append(xf(duplicate(d[k]), X))
        for i, (x, u) in enumerate(BOLTS):
            p = X @ Vector((x * MM, -u * MM, 0)); f = -p.y
            zt = float(deck_top(p.x, f))
            h = duplicate(d["bolt2" if (front and i == 2) else "bolt"]); out["deck"].append(xf(h, T(p.x, p.y, zt) @ R("Z", 37 * i)))
            out["deck"].append(xf(duplicate(d["nut"]), T(p.x, p.y, BASE_Z - 7 * MM) @ R("Z", 23 * i)))
        out[nm] += [xf(duplicate(d["bar"]), X), xf(duplicate(d["pin"]), X), xf(duplicate(d["axle"]), X), xf(duplicate(d["axle"]), X @ R("Z", 180) @ T(0, 0, 0))]
    if wheels:
        for nm, x, y in (("wheel_fl", 1, -1), ("wheel_fr", -1, -1), ("wheel_rl", 1, 1), ("wheel_rr", -1, 1)):
            w = duplicate(d["wheel"]); xf(w, T(x * WHEEL_X, y * MOUNT_F, AXLE_Z) @ (R("Z", 0) if x > 0 else R("Z", 180)))
            out["wheels"].append(w)
    return out


# =====================================================================================================================
#  HARDWARE ATLAS: grip, plies, trucks, wheels
# =====================================================================================================================
def stage_ao():
    """occlusion for the assembled board and for a lone wheel (it spins, so nothing else may shade it)"""
    reset(); d = build_unique(); size = 1024
    asm = place(d)
    # targets: one copy of every unique island where it sits on the board
    X = truck_xf(True)
    tg = [duplicate(d["deck"])] + [xf(duplicate(d[k]), X) for k in ("base", "static", "bar", "pin", "axle")]
    p = X @ Vector((BOLTS[0][0] * MM, -BOLTS[0][1] * MM, 0)); zt = float(deck_top(p.x, -p.y))
    tg += [xf(duplicate(d["bolt"]), T(p.x, p.y, zt)), xf(duplicate(d["bolt2"]), T(p.x, p.y, zt)), xf(duplicate(d["nut"]), T(p.x, p.y, BASE_Z - 7 * MM))]
    for k in d: d[k].hide_render = True
    for o in tg: set_material(o, _plain())
    low = merge(tg, "ao_low")
    # hide the assembled twins of what is being baked, keep the rest as occluders
    for o in asm["deck"] + asm["truck_front"]: o.hide_render = True
    for o in asm["truck_rear"] + asm["wheels"]: set_material(o, _plain())
    # paint faces belong to another atlas: bake them on their own
    paint = duplicate(low, "ao_paint"); drop_part(paint, PAINT, keep=True); drop_part(low, PAINT, keep=False)
    t = time.time()
    a = bake_ao(low, size, 40, 0.10); paint.hide_render = True
    b = bake_ao(low, size, 24, 0.012)
    paint.hide_render = False; low.hide_render = False
    c = bake_ao(paint, 512, 40, 0.12)
    for o in bpy.data.objects: o.hide_render = True
    w = duplicate(d["wheel"], "ao_wheel"); set_material(w, _plain()); w.hide_render = False
    e = bake_ao(w, size, 32, 0.05)
    np.savez_compressed(os.path.join(W_, "board_ao.npz"), wide=a.astype(np.float16), fine=b.astype(np.float16), paint=c.astype(np.float16), wheel=e.astype(np.float16))
    save_img(os.path.join(W_, "board_ao.png"), np.concatenate([a, b, e], 1)); save_img(os.path.join(W_, "board_ao_paint.png"), c)
    log(f"AO stage {time.time() - t:.0f}s")


def _plain():
    m = bpy.data.materials.get("plain")
    if m is None:
        m = bpy.data.materials.new("plain")
        if m.node_tree is None: m.use_nodes = True
    return m


def drop_part(obj, part, keep):
    """delete faces whose part is (keep=False) or is not (keep=True) `part`"""
    bm = bmesh.new(); bm.from_mesh(obj.data); L = bm.faces.layers.int["part"]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f[L] != part) == keep], context="FACES")
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return obj

def _grip_art(cv):
    """laser-cut windows in the grip, canvas in metres centred on the deck, y down = towards the tail.  Returns (cut mask, orange ink)"""
    X, Y = cv.X, cv.Y
    cy = -0.004; r = 0.036
    sun = cv.circle(0, cy, r)
    bands = np.zeros_like(X)
    half = np.maximum(sun, Y - (cy - 0.0008))                       # upper half disc
    gaps = 1e9 * np.ones_like(X)
    for y0, g in ((-0.0095, 0.0016), (-0.0165, 0.0013), (-0.0225, 0.0010)):
        gaps = np.minimum(gaps, np.abs(Y - (cy + y0)) - g / 2)
    half = np.maximum(half, -gaps)
    # road below, vanishing under the sun
    t = np.clip((Y - (cy + 0.003)) / 0.050, 0, 1)
    edge = 0.0016 + 0.030 * t
    below = np.maximum(-(Y - (cy + 0.003)), Y - (cy + 0.053))
    rail = np.maximum(np.abs(np.abs(X) - edge) - (0.0005 + 0.0013 * t), below)
    dash = np.full_like(X, 1e9)
    for a, b in ((0.10, 0.17), (0.24, 0.36), (0.46, 0.64), (0.78, 1.0)):
        tw = 0.0004 + 0.0013 * (a + b) / 2
        dash = np.minimum(dash, np.maximum(np.abs(X) - tw, np.abs(Y - (cy + 0.003 + 0.05 * (a + b) / 2)) - 0.05 * (b - a) / 2))
    cut = np.maximum(np.maximum(cv.cov(half), cv.cov(rail)), cv.cov(dash))
    # two thin cut lines across the board, broken in the middle, where the sheets of grip meet
    for y0, s_ in ((-0.170, 1), (0.170, -1)):
        yy = Y - y0 - 0.010 * s_ * (np.abs(X) / 0.12) ** 2
        cut = np.maximum(cut, cv.cov(np.maximum(np.abs(yy) - 0.0011, 0.020 - np.abs(X))))
    # word near the tail, reads from behind
    word = text(cv, "DUSKLINE", 0, 0.4135, 0.0125, track=0.42, weight=0.19, sx=1.25)
    return np.maximum(cut, word)


def _foot_mask(x, f, cx, cf, deg, L=0.285, W=0.105):
    """soft sole shape, metres; returns 0..1 inside and the along-foot coordinate"""
    a = math.radians(deg); u = (x - cx) * math.cos(a) + (f - cf) * math.sin(a); v = -(x - cx) * math.sin(a) + (f - cf) * math.cos(a)
    w = W / 2 * (0.80 + 0.22 * np.sin(np.clip((u / L + 0.5), 0, 1) * math.pi * 1.55 - 0.45))
    d = np.maximum(np.abs(u) - L / 2 + 0.02, 0) ** 2 / 0.02 ** 2 + (v / np.maximum(w, 0.02)) ** 2
    return np.exp(-np.clip(d, 0, 30) ** 1.6 * 0.55), u, v


def stage_paint():
    """base colour + tint mask, normal, ORM for everything except the painted underside"""
    reset(); d = build_unique(); t0 = time.time(); N_ = HW_SIZE
    keys = ["deck", "base", "static", "bar", "axle", "pin", "wheel", "bolt", "bolt2", "nut"]
    deck = drop_part(duplicate(d["deck"]), PAINT, keep=False)
    objs = [deck] + [d[k] for k in keys[1:]]
    tx = Texels(objs, N_)
    ao = np.load(os.path.join(W_, "board_ao.npz"))
    wide, fine, wh = [tx.take(ao[k].astype(np.float32)) for k in ("wide", "fine", "wheel")]
    is_w = tx.obj == keys.index("wheel")
    wide = np.where(is_w, wh, wide); fine = np.where(is_w, np.clip(wh * 1.15, 0, 1), fine)
    ew, ec = edge_dist(tx, objs, 28, 0.0012, 0.02)
    p, n, part = tx.p, tx.n, tx.part
    rng = np.random.default_rng(11)
    white = rng.random(tx.n_tex).astype(np.float32); white2 = rng.random(tx.n_tex).astype(np.float32)
    col = np.zeros((tx.n_tex, 3), np.float32); rough = np.full(tx.n_tex, 0.6, np.float32); metal = np.zeros(tx.n_tex, np.float32)
    h = np.zeros(tx.n_tex, np.float32); alpha = np.zeros(tx.n_tex, np.float32); aoo = wide.copy()

    n1 = nz(p, 60, 5, 1); n2 = nz(p, 400, 4, 2); n3 = nz(p, 1600, 2, 3)
    wearn = nz(p, 260, 4, 5)

    # ------------------------------------------------------------ grip
    m = part == GRIP; q = p[m]; x, f = q[:, 0], -q[:, 1]
    cv = Canvas(0.27, 1.0, GRIP_PPM, "center"); art = _grip_art(cv)
    ix = np.clip(((0.135 - x) * GRIP_PPM), 0, cv.W - 1).astype(int); iy = np.clip(((0.5 - f) * GRIP_PPM), 0, cv.H - 1).astype(int)
    cut = art[iy, ix]
    grain = tx.blur(np.where(m, white, 0.5), 0.62)[m]; grain = (grain - 0.5) / 0.115
    grain2 = tx.blur(np.where(m, white2, 0.5), 1.5)[m]; grain2 = (grain2 - 0.5) / 0.055
    g = np.array([0.150, 0.147, 0.144], np.float32) * (1 + 0.17 * np.clip(grain, -2.2, 3.0) + 0.05 * grain2 + 0.10 * nz(q, 9, 4, 21))[:, None]
    r_ = 0.93 - 0.05 * np.clip(grain, -2, 2)
    hh = 0.000085 * np.clip(grain, -2, 2.5) + 0.00003 * grain2
    # shoes: polished and greyed sole prints, smears that follow the pivot of the foot
    wear = np.zeros(len(x), np.float32); smear = np.zeros(len(x), np.float32); gum = np.zeros(len(x), np.float32)
    for (cx, cf, dg, s0) in ((0.004, 0.292, 38, 31), (-0.004, -0.300, 14, 47)):
        fm, u, v = _foot_mask(x, f, cx, cf, dg)
        ball = np.exp(-((np.abs(u) - 0.088) / 0.045) ** 2 - (v / 0.040) ** 2)
        wear = np.maximum(wear, fm * (0.45 + 0.55 * ball) * sst(-0.55, 0.45, nz(q, 26, 4, s0)))
        for k, (dd, amp) in enumerate(((0, 1.0), (16, 0.7), (-12, 0.75), (34, 0.35))):
            a = math.radians(dg + 90 + dd); su = x * math.cos(a) + f * math.sin(a); sv = -x * math.sin(a) + f * math.cos(a)
            st = nz(np.stack([su * 14, sv * 230, np.full_like(su, k * 7.3 + s0)], 1), 1.0, 3, s0 + k)
            halo = np.exp(-np.clip(((x - cx) / 0.115) ** 2 + ((f - cf) / 0.085) ** 2, 0, 20) ** 1.5)
            smear = np.maximum(smear, amp * halo * sst(0.16, 0.55, st))
        gum = np.maximum(gum, fm * ball * sst(0.0, 0.6, nz(q, 45, 3, s0 + 9)))
    dust = sst(0.05, 0.75, nz(q, 13, 5, 61)) * 0.5 + 0.55 * sst(0.0, 0.5, nz(q, 5, 3, 62)) * sst(0.30, 0.47, np.abs(f))
    g = mix(g, C(126, 114, 98) * (0.92 + 0.10 * grain[:, None]), 0.26 * dust)
    halo2 = np.zeros(len(x), np.float32)                                                 # the traffic lane: greyed grip all around the feet
    for (cx, cf, sx_, sf_) in ((0.004, 0.290, 0.110, 0.085), (-0.004, -0.300, 0.112, 0.070), (0.03, 0.02, 0.085, 0.17)):
        halo2 = np.maximum(halo2, np.exp(-np.clip(((x - cx) / sx_) ** 2 + ((f - cf) / sf_) ** 2, 0, 20) ** 1.3) * (1.0 if abs(cf) > 0.1 else 0.45))
    g = mix(g, C(92, 86, 78), np.clip(0.34 * halo2 * (0.75 + 0.9 * nz(q, 34, 4, 63)), 0, 0.6))
    g = mix(g, C(134, 127, 117), np.clip(0.60 * smear, 0, 1))
    g = mix(g, C(116, 94, 68), 0.42 * gum)
    g = mix(g, C(52, 50, 48), 0.30 * wear * (1 - 0.7 * smear))
    r_ = mix(r_, 0.58 + 0.06 * grain, 0.78 * wear); r_ = mix(r_, 0.72, 0.5 * smear)
    hh = hh * (1 - 0.72 * wear) * (1 - 0.35 * smear)
    # silicon carbide glints: rare bright flat grains, a few big enough to survive the mip chain
    glint = tx.blur(np.where(m & (white > 0.9945), 1.0, 0.0), 0.55)[m] * 2.4; big = tx.blur(np.where(m & (white2 > 0.99915), 1.0, 0.0), 0.95)[m] * 5.2
    gl = np.clip(glint + big, 0, 1) * (1 - 0.75 * wear) * (1 - 0.5 * dust)
    g = mix(g, np.array([0.70, 0.69, 0.66], np.float32), 0.66 * gl); r_ = mix(r_, 0.20, gl)
    # the windows show the top veneer, dirty at the rim
    if cut.max() > 0:
        wood = mix(C(196, 156, 104), C(158, 116, 72), sst(-0.4, 0.5, nz(np.stack([x * 260, f * 9, x * 0], 1), 1.0, 4, 77)))
        wood = mix(wood, C(92, 76, 58), 0.30 + 0.35 * sst(-0.2, 0.6, nz(q, 60, 4, 78)))
        g = mix(g, wood, cut); r_ = mix(r_, 0.52, cut); hh = hh * (1 - cut) - 0.00045 * cut
    col[m] = g; rough[m] = r_; h[m] = hh

    # ------------------------------------------------------------ nine plies
    m = part == PLY; q = p[m]; xx = tx.xx[m] + 0.5; yy = tx.yy[m] + 0.5
    s_len = (N_ - 4 - yy) / (N_ - 8) * float(d["deck"]["edge_len"])                        # along the rail, tail -> nose
    dep = (float_top := deck_top(q[:, 0], -q[:, 1])) - q[:, 2]                             # depth under the top surface
    dep = np.clip(dep, 0, THICK) / MM
    # the outline height is taken at the rim, so the strip starts at 0 and ends at 12 mm
    v = np.clip((dep - 0.95) / (12.0 - 0.95), 0, 0.9999) * 9
    wob = 0.05 * nz(np.stack([s_len * 40, dep * 0.4, s_len * 0], 1), 1.0, 3, 81)
    v = np.clip(v + wob, 0, 8.999); ply = np.floor(v).astype(int); fr = v - ply
    P3 = np.stack([s_len, dep * MM, np.zeros_like(s_len)], 1)
    longg = nz(P3, (55, 9000, 1), 4, 82); pores = nz(P3, (2600, 5200, 1), 3, 83); tone = nz(np.stack([s_len * 6, ply * 13.7, ply * 3.1], 1), 1.0, 3, 84)
    light = mix(C(216, 180, 130), C(188, 146, 96), sst(-0.5, 0.55, longg)); cross = mix(C(176, 132, 86), C(126, 88, 54), sst(-0.35, 0.5, pores))
    dye = mix(C(204, 74, 34), C(156, 48, 24), sst(-0.4, 0.5, longg)); dark = mix(C(64, 52, 46), C(44, 36, 33), sst(-0.4, 0.5, longg))
    table = [light, cross, dye, light, cross, light, dark, cross, light]
    c = np.zeros((len(ply), 3), np.float32)
    for i, tb in enumerate(table):
        c[ply == i] = tb[ply == i]
    c = c * (1 + 0.10 * tone)[:, None]
    glue = np.exp(-(np.minimum(fr, 1 - fr) / 0.055) ** 2); c = mix(c, C(84, 58, 38), 0.55 * glue)
    r_ = 0.36 + 0.10 * sst(-0.3, 0.6, nz(P3, (120, 900, 1), 3, 85)); hh = -0.00006 * glue - 0.00004 * np.where(np.isin(ply, [1, 4, 7]), pores + 0.3, 0)
    griprim = 1 - sst(0.75, 1.05, dep + 0.18 * nz(P3, (420, 420, 1), 3, 86))                # cut edge of the grip sheet, filed grey
    c = mix(c, C(66, 64, 62) * (0.8 + 0.5 * white[m][:, None]), griprim); r_ = mix(r_, 0.92, griprim)
    # knocks, dirt in the bottom roundover, bare fibres at nose and tail
    ends = sst(0.17, 0.02, np.minimum(s_len, s_len.max() - s_len)); belly = sst(8.5, 12.0, dep)
    dirt = np.clip(0.16 + 0.42 * sst(0.0, 0.6, nz(P3, (26, 260, 1), 4, 87)) + 0.30 * ends + 0.22 * belly, 0, 0.85)
    chip = sst(0.30, 0.42, nz(P3, (70, 330, 1), 4, 88) + 0.16 * ends + 0.06 * np.exp(-((dep - 2.4) / 1.6) ** 2))
    c = mix(c, C(78, 64, 50), dirt * (1 - griprim)); r_ = mix(r_, 0.80, 0.8 * dirt)
    c = mix(c, C(206, 172, 128), 0.75 * chip * (1 - griprim)); r_ = mix(r_, 0.88, chip); hh = hh - 0.00028 * chip
    scr = sst(0.42, 0.5, nz(P3, (18, 2600, 1), 2, 89)); c = mix(c, C(222, 196, 156), 0.35 * scr * (1 - griprim)); hh = hh - 0.00005 * scr
    col[m] = c; rough[m] = r_; h[m] = hh

    # ------------------------------------------------------------ metals and mouldings
    def metalset(mask, base, r0, wear_base=None, edge=0.0008, tool=(0, 0, 0), seed=0, dirt=0.55, is_metal=1.0):
        q = p[mask]; k = mask
        tl = nz(np.stack([q[:, 0] * tool[0], q[:, 1] * tool[1], q[:, 2] * tool[2]], 1), 1.0, 2, 101 + seed)
        c = np.asarray(base, np.float32)[None] * (1 + 0.055 * tl + 0.05 * n1[k])[:, None]
        r = r0 + 0.07 * n2[k] + 0.05 * tl
        mt = np.full(len(q), is_metal, np.float32); hh = 0.000010 * tl + 0.000008 * n3[k]
        # fine scratches in two directions
        a = nz(np.stack([(q[:, 0] + 0.6 * q[:, 2]) * 60, (q[:, 1] - 0.4 * q[:, 0]) * 2400, (q[:, 2] + 0.3 * q[:, 1]) * 2400], 1), 1.0, 2, 111 + seed)
        sc = sst(0.45, 0.55, a); c = mix(c, C(208, 206, 202) if is_metal > 0.5 else C(120, 118, 114), 0.30 * sc); r = r + 0.10 * sc; hh -= 0.000012 * sc
        if wear_base is not None:                                                        # paint or anodising rubbed off the corners
            e = ew[k] * (1 + 0.9 * wearn[k]) ; w = 1 - sst(edge * 0.35, edge, e); w = np.clip(w, 0, 1) * sst(-0.35, 0.15, n1[k] + 0.55 * n2[k])
            c = mix(c, wear_base, w); mt = np.maximum(mt, w); r = mix(r, 0.36, w); hh -= 0.00002 * w
        else:
            w = 1 - sst(edge * 0.2, edge, ew[k] * (1 + 0.6 * wearn[k])); c = c * (1 + 0.13 * w)[:, None]; r = r - 0.08 * w
        cav = np.clip(1.25 - fine[k] * 1.25, 0, 1) + 0.35 * np.clip(0.75 - wide[k], 0, 1)
        gr = np.clip(cav * (1.1 + 0.8 * n1[k]) * dirt + 0.22 * dirt * sst(0.05, 0.7, n1[k]) * np.clip(0.4 + 0.6 * n[k][:, 2], 0, 1), 0, 0.9)
        c = mix(c, C(74, 64, 53), gr); mt = mt * (1 - 0.85 * gr); r = mix(r, 0.88, gr)
        col[k] = c; rough[k] = r; metal[k] = mt; h[k] = hh
        return gr
    metalset(part == BASE, C(44, 44, 47), 0.44, wear_base=C(188, 188, 190), edge=0.0011, tool=(1500, 0, 0), seed=1, is_metal=0.0)
    metalset(part == HANGER, C(178, 179, 181), 0.34, tool=(0, 1700, 1700), seed=2)
    metalset(part == STEEL, C(170, 165, 152), 0.40, tool=(700, 700, 700), seed=3, dirt=0.7)
    metalset(part == WASH, C(182, 178, 166), 0.36, tool=(500, 500, 500), seed=4, dirt=0.6)
    metalset(part == BOLT, C(48, 47, 47), 0.42, wear_base=C(160, 158, 154), edge=0.0007, seed=5, is_metal=0.15)
    metalset(part == BOLT2, C(214, 74, 28), 0.40, wear_base=C(176, 174, 170), edge=0.0006, seed=6, is_metal=0.25)
    # rust freckles on steel
    k = (part == STEEL) | (part == WASH); ru = sst(0.22, 0.45, nz(p[k], 520, 4, 131)) * 0.55; col[k] = mix(col[k], C(122, 72, 40), ru); metal[k] *= 1 - 0.8 * ru; rough[k] = mix(rough[k], 0.85, ru)
    # hex sockets in the deck bolts
    for pt, key in ((BOLT, "bolt"), (BOLT2, "bolt2")):
        k = part == pt; q = p[k] / MM; a = np.arctan2(q[:, 1], q[:, 0]); r = np.hypot(q[:, 0], q[:, 1])
        hexr = r * np.cos(np.mod(a, math.pi / 3) - math.pi / 6); top = n[k][:, 2] > 0.7
        sk = np.where(top, 1 - sst(1.85, 2.05, hexr), 0)
        col[k] = mix(col[k], C(20, 19, 18), sk); rough[k] = mix(rough[k], 0.8, sk); metal[k] *= 1 - sk; h[k] -= 0.0011 * sk; aoo[k] *= 1 - 0.65 * sk
    for pt, base, r0, seed in ((BUSH, C(206, 142, 60), 0.42, 7), (CUP, C(176, 44, 30), 0.5, 8), (NYLON, C(206, 203, 190), 0.55, 9), (RUBBER, C(40, 39, 39), 0.86, 10)):
        k = part == pt; c = np.asarray(base)[None] * (1 + 0.08 * n1[k] + 0.05 * n2[k])[:, None]
        cav = np.clip(1.15 - fine[k], 0, 1); gr = np.clip(cav * 0.75 + 0.35 * sst(-0.05, 0.55, n1[k]), 0, 0.85)
        col[k] = mix(c, C(84, 70, 54), gr); rough[k] = mix(r0 + 0.06 * n2[k], 0.85, gr); h[k] = 0.00002 * n2[k]

    # ------------------------------------------------------------ wheel, hub at the origin, +X outside
    # kept as two linear layers: what the wheel tint multiplies (lay.t) and what it must not touch (dirt, ink, core, bearing)
    k = is_w; q = p[k]; xh = q[:, 0] / MM; r = np.hypot(q[:, 1], q[:, 2]) / MM; th = np.arctan2(q[:, 2], q[:, 1]); pt = part[k]
    ring = np.stack([np.cos(th) * 36, np.sin(th) * 36, xh], 1) * MM
    lay = TintLayers(np.array([0.925, 0.912, 0.895], np.float32), k.sum()); lay.shade(1 + 0.05 * nz(q, 70, 4, 201))
    rr = np.full(k.sum(), 0.40, np.float32); mt = np.zeros(k.sum(), np.float32); hh = np.zeros(k.sum(), np.float32); ao_k = aoo[k].copy()
    tr = pt == TREAD
    # contact patch: matte, dusted, with slide marks across and grinder lines around
    lip = 30 - np.abs(xh); band = sst(0.6, 6.0, lip + 1.5 * nz(np.stack([np.cos(th) * 5, np.sin(th) * 5, xh * 0.02], 1), 1.0, 3, 202))
    around = nz(np.stack([np.cos(th) * 1.3, np.sin(th) * 1.3, xh * 0.42], 1), 1.0, 3, 203)
    fam = lambda sl, f, sd_: nz(np.stack([np.cos(th + xh * sl) * f, np.sin(th + xh * sl) * f, xh * 0.03], 1), 1.0, 4, sd_, gain=0.62)
    across = mix(fam(0.003, 20, 204), fam(-0.015, 17, 214), sst(-0.06, 0.06, nz(ring, 26, 3, 216)))   # every slide had its own angle; no two patches agree, or it reads as cloth
    here = sst(-0.22, 0.30, nz(ring, 15, 3, 217)); blot = nz(ring, 48, 5, 215)
    pit = sst(0.26, 0.40, nz(ring, 430, 3, 205)) * sst(-0.1, 0.3, nz(ring, 40, 3, 218)); st_ = sst(0.02, 0.34, across) * here
    film = np.clip(0.30 + 0.22 * around + 0.44 * st_ + 0.46 * blot, 0, 0.86) * band * tr
    lay.over(mix(C(128, 108, 92), C(64, 55, 50), sst(-0.2, 0.5, st_ - 0.3 + 0.8 * blot)), film * 0.78)
    lay.over(C(204, 186, 160), 0.20 * band * tr * sst(-0.1, 0.6, around - 0.4 * blot))
    rr = np.where(tr, mix(0.40, 0.76 + 0.08 * blot - 0.05 * st_, band), rr)
    hh = np.where(tr, (-0.000150 * pit - 0.000030 * st_ + 0.000030 * blot) * band, 0)
    # side walls: smooth cast urethane, scuffed at the lip, dust towards the core
    sd = (pt == SIDE_O) | (pt == SIDE_I)
    dustk = np.clip(0.03 + 0.26 * sst(26, 19, r) + 0.24 * sst(0.0, 0.6, nz(q, 60, 4, 206)), 0, 0.55) * sd
    lay.over(C(150, 126, 102), dustk); rr = np.where(sd, 0.34 + 0.55 * dustk + 0.05 * nz(q, 300, 3, 207), rr)
    lipw = sst(32.8, 34.8, r) * sd * sst(-0.25, 0.35, nz(ring, 160, 3, 208)); lay.over(C(104, 88, 76), 0.30 * lipw); rr = np.where(sd, mix(rr, 0.70, lipw), rr)
    # printed lettering on the street side, laid out in millimetres along the r = 27.4 circle
    RM = 27.4; strip = Canvas(2 * math.pi * RM, 11.4, 12.0); per = 2 * math.pi * RM
    ink = np.maximum(text(strip, "DUSKLINE", per * 0.25, 2.3, 6.6, track=0.30, weight=0.205, sx=1.06), text(strip, "72 MM  78A", per * 0.75, 3.5, 4.4, track=0.30, weight=0.17, sx=1.06))
    for a0 in (0.0, 0.5, 1.0):
        for o_ in (-3.0, 0.0, 3.0):
            ink = np.maximum(ink, strip.cov(np.maximum(np.abs(strip.X - a0 * per - o_ + 0.35 * (strip.Y - 5.7)) - 0.72, np.abs(strip.Y - 5.7) - 2.6)))
    so = pt == SIDE_O; ry = 33.0 - r; aa = np.mod(math.pi - th, 2 * math.pi)
    iv = map_coordinates(ink, [ry * 12 - 0.5, aa * RM * 12 - 0.5], order=1, mode="constant") * so
    iv = iv * (1 - 0.80 * sst(0.24, 0.50, nz(ring, 330, 4, 209) + 0.10 * sst(29, 32.5, r)))
    lay.over(C(240, 232, 214), iv); rr = mix(rr, 0.55, iv * 0.5)
    # core: glass-filled nylon with moulded windows
    co_ = pt == CORE; win = sst(0.10, 0.40, np.cos(th * 9)) * sst(12.7, 13.3, r) * sst(17.7, 17.1, r) * co_
    cc = mix(C(56, 55, 56), C(40, 39, 40), sst(-0.3, 0.5, nz(q, 240, 3, 210))); lay.over(mix(cc, C(28, 27, 27), 0.85 * win), co_.astype(np.float32))
    rr = np.where(co_, 0.46 + 0.30 * win, rr); hh = np.where(co_, -0.0007 * win, hh); ao_k = np.where(co_, ao_k * (1 - 0.45 * win), ao_k)
    cd = np.clip(0.16 + 0.45 * sst(-0.1, 0.6, nz(q, 90, 4, 211)), 0, 0.7) * co_; lay.over(C(134, 114, 92), 0.42 * cd); rr = np.where(co_, mix(rr, 0.85, cd), rr)
    # bearing: races in steel, orange rubber shield
    be = pt == BEAR; sh = sst(6.1, 6.35, r) * sst(9.65, 9.4, r)
    groove = np.clip(np.maximum(np.exp(-((r - 6.2) / 0.22) ** 2), np.exp(-((r - 9.55) / 0.22) ** 2)) + np.exp(-((r - 10.9) / 0.25) ** 2), 0, 1)
    bd = np.clip(0.15 + 0.5 * sst(-0.1, 0.6, nz(q, 230, 4, 212)), 0, 0.8)
    bc = mix(mix(mix(C(176, 174, 168), C(196, 62, 26), sh), C(28, 26, 25), groove * 0.85), C(92, 78, 62), 0.55 * bd); lay.over(bc, be.astype(np.float32))
    rr = np.where(be, mix(0.30 + 0.22 * sh, 0.80, bd * 0.6 + 0.4 * groove), rr)
    mt = np.where(be, (1 - sh) * (1 - 0.7 * bd) * (1 - groove), 0); hh = np.where(be, 0.0002 * sh - 0.00045 * groove, hh)
    col[k], alpha[k] = lay.result(); rough[k] = rr; metal[k] = mt; h[k] = hh; aoo[k] = ao_k

    # ------------------------------------------------------------ write
    aoo = np.clip(aoo * (0.55 + 0.45 * np.clip(fine * 1.1, 0, 1)), 0.05, 1)
    lo = 28 / 255.0
    base = np.concatenate([np.clip(col, lo, 0.945), np.clip(alpha, 0, 1)[:, None]], 1)
    nm = tx.normal(h)
    save_img(os.path.join(W_, "board_hw_base.webp"), tx.img(base), 88)
    save_normal(os.path.join(W_, "board_hw_normal.jpg"), nm, 88)
    save_img(os.path.join(W_, "board_hw_orm.jpg"), tx.img(np.stack([aoo, np.clip(rough, 0.08, 1), np.clip(metal, 0, 1)], 1)), 88)
    for fn in ("board_hw_base.webp", "board_hw_normal.jpg", "board_hw_orm.jpg"):
        log(fn, f"{os.path.getsize(os.path.join(W_, fn)) / 1024:.0f} KB")
    log(f"paint stage {time.time() - t0:.0f}s")


# =====================================================================================================================
#  THE FOUR DECK GRAPHICS.  One 2048 atlas, each variant is a 512 px column (0.25 m x 1.0 m), nose at the top.
#  Variant k = u + 0.25 k.
# =====================================================================================================================
def _over(img, color, a):
    return img + (np.asarray(color, np.float32) - img) * np.clip(a, 0, 1)[..., None]


def _noise2(cv, scale, octaves=4, seed=0, kind=nz):
    p = np.stack([cv.X.ravel(), cv.Y.ravel(), np.zeros(cv.X.size)], 1)
    return kind(p, scale, octaves, seed).reshape(cv.X.shape)


def _text_len(cv, txt, x, yc, h, track, weight, sx, square=True):
    """lettering that runs along the board: reads with the nose to the right"""
    c2 = Canvas(cv.h, cv.w, cv.ppu, "center"); a = text(c2, txt, yc, -h / 2 - x, h, track, "center", weight, sx, square)
    return np.rot90(a, 1)


def gfx_dusk(cv):
    X, Y = cv.X, cv.Y; H = -0.035; img = np.zeros((cv.H, cv.W, 3), np.float32)
    up = H - Y; r = np.sqrt((X * 0.62) ** 2 + np.maximum(up, 0) ** 2)
    edges = [0.0, 0.074, 0.092, 0.115, 0.145, 0.183, 0.230, 0.288, 0.358, 0.440]
    cols = [C(253, 220, 142), C(251, 192, 98), C(246, 156, 66), C(235, 118, 50), C(212, 82, 50), C(174, 56, 60), C(128, 42, 68), C(84, 36, 70), C(48, 32, 62), C(30, 26, 48)]
    img[:] = cols[0]
    for e, c in zip(edges[1:], cols[1:]):
        img = _over(img, c, cv.cov(e - r))
    # sun with slits
    sun = cv.circle(0, H, 0.062); gaps = np.full_like(X, 1e9)
    for y0, g in ((0.0085, 0.0036), (0.0190, 0.0029), (0.0285, 0.0022), (0.0370, 0.0015)):
        gaps = np.minimum(gaps, np.abs(up - y0) - g / 2)
    img = _over(img, C(255, 243, 206), cv.cov(np.maximum(sun, -gaps)))
    # two ridges either side of the bay
    for k, (c, amp, base, sx) in enumerate(((C(112, 48, 62), 0.030, 0.012, 1), (C(62, 32, 50), 0.034, 0.002, 1))):
        rd = base + amp * (0.5 + 0.9 * np.interp(X[0], np.linspace(-0.125, 0.125, 41), np.asarray(nz(np.stack([np.linspace(0, 1, 41) * 3.1, np.full(41, k * 5.0), np.zeros(41)], 1), 1.0, 4, 70 + k)))) * np.clip(np.abs(X[0]) / 0.10 - 0.18, 0, 1) ** 0.8 - 0.004
        img = _over(img, c, cv.cov(np.maximum(up - rd[None], -up - 0.02)))
    # ground: wedges that run to the vanishing point
    dn = np.maximum(-up, 1e-6); u = X / dn; below = cv.cov(up)
    g = np.zeros_like(img); g[:] = C(36, 62, 84)
    px = 1.0 / cv.ppu / dn                                                      # one pixel in u
    cu = lambda a: np.clip(0.5 + a / px, 0, 1)
    for a, c in ((-1.15, C(48, 84, 100)), (-0.78, C(206, 164, 108)), (-0.62, C(150, 70, 48)), (-0.42, C(196, 112, 54)), (-0.262, C(226, 172, 92))):
        g = _over(g, c, cu(u - a))
    g = _over(g, C(40, 36, 42), cu(u + 0.215))
    for a, c in ((0.215, C(226, 172, 92)), (0.262, C(204, 120, 56)), (0.46, C(158, 76, 48)), (0.72, C(108, 50, 56)), (1.10, C(66, 34, 54))):
        g = _over(g, c, cu(u - a))
    road = cu(0.215 - np.abs(u)); glow = np.exp(-dn / 0.075)
    g = _over(g, C(232, 128, 66), road * glow * 0.85 * np.exp(-(u / 0.16) ** 2))
    g = _over(g, C(244, 232, 204), cu(np.minimum(0.196 - np.abs(u), np.abs(u) - 0.180)))
    z = 0.330 / dn; ph = np.mod(z + 0.30, 1.0); dash = np.minimum(ph - 0.10, 0.60 - ph) * dn * dn / 0.330 * cv.ppu
    g = _over(g, C(248, 192, 64), cu(0.0125 - np.abs(u)) * np.clip(0.5 + dash, 0, 1) * (dn > 0.016))
    img = img * (1 - below)[..., None] + g * below[..., None]
    img = _over(img, C(255, 243, 206), cv.cov(np.abs(up) - 0.0007) * 0.9)
    img = _over(img, C(252, 210, 130), text(cv, "DUSKLINE", 0, -0.4465, 0.0085, track=0.75, weight=0.17, sx=1.2) * 0.95)
    return img


def gfx_switchback(cv):
    X, Y = cv.X, cv.Y
    def field(dx=0.0, dy=0.0):
        p = np.stack([(X + dx).ravel(), (Y + dy).ravel(), np.zeros(X.size)], 1)
        return (((X + dx) * 5.6 + 0.22) + 0.62 * nz(p, (9.0, 6.5, 1), 4, 33, gain=0.42).reshape(X.shape) * 1.35 + 0.10 * np.sin((Y + dy) * 9))
    f0 = field(); fs = field(0.0032, -0.0040)
    lev = [-0.32, -0.16, -0.05, 0.10, 0.26, 0.43, 0.62, 0.84]
    cols = [C(26, 72, 88), C(42, 100, 112), C(88, 144, 138), C(232, 204, 150), C(226, 172, 96), C(212, 136, 66), C(182, 98, 52), C(140, 66, 48), C(94, 44, 48)]
    img = np.zeros((cv.H, cv.W, 3), np.float32); img[:] = cols[0]
    gx, gy = np.gradient(f0, 1.0 / cv.ppu); sl = np.maximum(np.hypot(gx, gy), 0.8)
    for l, c in zip(lev, cols[1:]):
        img = img * (1 - 0.34 * np.clip((fs - l) / sl * 520 + 0.5, 0, 1) * np.clip((l - f0) / sl * 9000 + 0.5, 0, 1))[..., None]
        img = _over(img, c, np.clip((f0 - l) / sl * cv.ppu + 0.5, 0, 1))
        img = _over(img, np.minimum(c * 1.16 + 0.03, 1), np.clip(1 - np.abs((f0 - l) / sl * cv.ppu - 1.6) / 1.3, 0, 1) * 0.55)
    # the road: hairpins from tail to nose
    t = np.linspace(0, 1, 420); y = 0.56 - 1.12 * t; ph = 2 * math.pi * (y / 0.262 + 0.12)
    x = 0.064 * np.sin(ph) * (0.84 + 0.16 * np.cos(y * 17)); y2 = y + 0.0105 * np.sin(2 * ph)
    P = np.stack([x, y2], 1)
    ds = cv.d_line(P + (0.0030, 0.0042)); img = img * (1 - 0.40 * cv.cov(ds - 0.0135, 7))[..., None]
    d = cv.d_line(P); img = _over(img, C(238, 224, 190), cv.cov(d - 0.0128)); img = _over(img, C(45, 43, 47), cv.cov(d - 0.0118))
    # dashed centre line by arc length
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = int(s[-1] / 0.017)
    dd = np.full_like(X, 1e9)
    segs = []
    for i in range(n):
        a, b = i * 0.017, i * 0.017 + 0.0095
        q = np.stack([np.interp(np.linspace(a, b, 4), s, P[:, 0]), np.interp(np.linspace(a, b, 4), s, P[:, 1])], 1); segs.append(np.concatenate([q[:-1], q[1:]], 1))
    dd = _seg_dist(X, Y, np.concatenate(segs)); img = _over(img, C(248, 190, 62), cv.cov(dd - 0.00085))
    # start and finish marks, lettering on the sea side
    for i, (a, c) in enumerate(((0.10, C(248, 190, 62)), (0.885, C(214, 66, 36)))):
        k = int(a * len(P)); img = _over(img, C(246, 236, 212), cv.cov(cv.circle(P[k, 0], P[k, 1], 0.0095))); img = _over(img, c, cv.cov(cv.circle(P[k, 0], P[k, 1], 0.0068)))
    img = _over(img, C(240, 226, 192), _text_len(cv, "DUSKLINE", 0.093, 0.0, 0.0165, 0.50, 0.17, 1.25) * 0.96)
    img = _over(img, C(240, 226, 192), _text_len(cv, "COAST ROAD  4460 M", 0.1085, 0.0, 0.0058, 0.50, 0.15, 1.1) * 0.85)
    return img


def gfx_night(cv):
    X, Y = cv.X, cv.Y; img = np.zeros((cv.H, cv.W, 3), np.float32); img[:] = C(23, 28, 44)
    img = _over(img, C(33, 42, 64), np.clip((Y + 0.5) / 1.1, 0, 1) * 0.75)
    cy = -0.105
    r = np.where(Y < cy, np.hypot(X, Y - cy), np.abs(X))
    sun = cv.circle(0, cy, 0.0175); img = _over(img, C(253, 226, 158), cv.cov(sun))
    cols = [C(250, 190, 84), C(243, 146, 58), C(228, 100, 44), C(200, 62, 46), C(158, 44, 58), C(112, 38, 72), C(70, 40, 84)]
    r0 = 0.0235
    for i, c in enumerate(cols):
        w = 0.0098 - 0.0002 * i; g = 0.0030
        a = np.maximum(r0 - r, r - (r0 + w)); fade = 1.0
        img = _over(img, c, cv.cov(a) * fade); r0 += w + g
    # the inner lane is the road: dashes fall away to the tail
    y = Y - (cy + 0.034); per = 0.052; ph = np.mod(y, per)
    dash = np.maximum(np.maximum(np.abs(X) - 0.0024, np.abs(ph - per * 0.30) - per * 0.26), -y)
    img = _over(img, C(247, 238, 214), cv.cov(dash))
    # stars over the arch
    rng = np.random.default_rng(5)
    for _ in range(46):
        sx, sy = rng.uniform(-0.115, 0.115), rng.uniform(-0.475, -0.225); rr = rng.uniform(0.00035, 0.0010)
        if math.hypot(sx, sy - cy) > 0.118: img = _over(img, C(238, 230, 208), cv.cov(cv.circle(sx, sy, rr)) * rng.uniform(0.5, 1))
    img = _over(img, C(247, 238, 214), text(cv, "DUSKLINE", 0, -0.2560, 0.0195, track=0.34, weight=0.20, sx=1.30))
    img = _over(img, C(228, 100, 44), text(cv, "RIDE TILL DARK", 0, -0.2265, 0.0062, track=0.55, weight=0.16, sx=1.1))
    return img


def gfx_heritage(cv):
    X, Y = cv.X, cv.Y; img = np.zeros((cv.H, cv.W, 3), np.float32); img[:] = C(231, 221, 198)
    # four stripes swing from the left rail at the tail to the right rail at the nose
    c0 = -0.082 + 0.164 * sst(0.335, -0.335, Y); dc = np.gradient(c0[:, 0], 1.0 / cv.ppu)[:, None]; nrm = np.sqrt(1 + dc ** 2)
    off = (X - c0) / nrm
    w = 0.0112
    for i, c in enumerate((C(232, 172, 62), C(226, 108, 44), C(188, 52, 40), C(92, 34, 50))):
        a = off - (-1.5 + i) * (w + 0.0016); img = _over(img, c, cv.cov(np.abs(a) - w / 2))
    # half suns on the baseline of the lettering (drawn lying down like the words)
    c2 = Canvas(cv.h, cv.w, cv.ppu, "center")
    for (lx, by, col) in ((0.252, -0.025, C(226, 108, 44)), (-0.252, 0.075, C(226, 108, 44))):
        d = np.maximum(c2.circle(lx, by, 0.034), c2.Y - by); gaps = np.full_like(c2.X, 1e9)
        for y0, g in ((0.0060, 0.0026), (0.0130, 0.0020), (0.0192, 0.0015)): gaps = np.minimum(gaps, np.abs(by - c2.Y - y0) - g / 2)
        img = _over(img, col, np.rot90(c2.cov(np.maximum(d, -gaps)), 1))
    word = _text_len(cv, "DUSK", 0.050, 0.095, 0.050, 0.16, 0.235, 0.98); img = _over(img, C(92, 34, 50), word)
    word = _text_len(cv, "LINE", -0.050, -0.095, 0.050, 0.16, 0.235, 0.98); img = _over(img, C(92, 34, 50), word)
    img = _over(img, C(92, 34, 50), text(cv, "COAST ROAD DOWNHILL", 0, -0.4500, 0.0066, track=0.42, weight=0.16))
    img = _over(img, C(92, 34, 50), text(cv, "94 X 24.5  NINE PLY", 0, 0.4430, 0.0066, track=0.42, weight=0.16))
    return img


def stage_graphic():
    t0 = time.time(); K = 2048; W4 = 512
    base = np.zeros((K, K, 3), np.float32); orm = np.zeros((K, K, 3), np.float32); nrm = np.zeros((K, K, 3), np.float32)
    aof = os.path.join(W_, "board_ao.npz")
    ao = np.ones((K, W4), np.float32)
    if os.path.exists(aof):
        a = np.load(aof)["paint"].astype(np.float32); n = a.shape[0]; a = a[:, : n // 4]
        ao = np.clip(zoom(a, (K / n, W4 / (n // 4)), order=1), 0, 1)
    for k, fn in enumerate((gfx_dusk, gfx_switchback, gfx_night, gfx_heritage)):
        cv = Canvas(0.25, 1.0, 2048, "center"); X, Y = cv.X, cv.Y; img = fn(cv); rng = np.random.default_rng(40 + k); sd = 300 + 50 * k
        # a little print and lacquer life
        img = img * (1 + 0.030 * _noise2(cv, 14, 4, sd) + 0.018 * _noise2(cv, 900, 2, sd + 1))[..., None]
        hw = np.interp(-Y[:, 0], np.linspace(-0.47, 0.47, 400), half_width(np.linspace(-0.47, 0.47, 400)))[:, None]
        rim = np.minimum(hw - np.abs(X), 0.470 - np.abs(Y)); f = -Y
        # bare veneer under the paint
        gr = nz(np.stack([X.ravel() * 420, Y.ravel() * 14, np.zeros(X.size)], 1), 1.0, 4, sd + 2).reshape(X.shape)
        wood = mix(C(214, 178, 128), C(176, 134, 88), sst(-0.5, 0.5, gr)); wood = mix(wood, C(120, 98, 74), 0.30 * sst(-0.2, 0.5, _noise2(cv, 40, 4, sd + 3)))
        # chips: along the rails, at nose and tail, worst between the trucks
        nn = _noise2(cv, 95, 5, sd + 4); near = np.exp(-np.maximum(rim, 0) / 0.0045); ends = sst(0.395, 0.47, np.abs(Y))
        chip = sst(0.62, 0.68, nn * 0.78 + near * 0.55 + ends * 0.13 * (0.6 + _noise2(cv, 22, 3, sd + 5)) + 0.10 * _noise2(cv, 7, 3, sd + 12))
        # drags from kerbs, rock and car boots: long scratches with broken edges
        segs = []; wid = []
        for _ in range(17):
            a0 = rng.normal(math.pi / 2, 0.30) if rng.random() < 0.65 else rng.uniform(0, math.pi); cx_, cy_ = rng.uniform(-0.11, 0.11), rng.uniform(-0.46, 0.46); L0 = rng.uniform(0.012, 0.10)
            for _k in range(int(rng.integers(1, 7))):
                a = a0 + rng.normal(0, 0.035); L = L0 * rng.uniform(0.25, 1.1); x0 = cx_ + rng.normal(0, 0.006); y0 = cy_ + rng.normal(0, 0.010); dx, dy = math.cos(a) * L / 2, math.sin(a) * L / 2; bnd = rng.normal(0, 0.05) * L
                p = [(x0 - dx, y0 - dy), (x0 - bnd * dy / L, y0 + bnd * dx / L), (x0 + dx, y0 + dy)]; segs += [(*p[0], *p[1]), (*p[1], *p[2])]
        ds = _seg_dist(X, Y, np.array(segs, np.float64)); br = _noise2(cv, 160, 4, sd + 6)
        deep = np.clip(0.5 - (ds - 0.00042 * (0.5 + br * 1.6)) * cv.ppu, 0, 1)
        segs = []
        for _ in range(260):
            a = rng.normal(math.pi / 2, 0.5); L = rng.uniform(0.006, 0.06); x0, y0 = rng.uniform(-0.12, 0.12), rng.uniform(-0.47, 0.47); segs.append((x0, y0, x0 + math.cos(a) * L, y0 + math.sin(a) * L))
        hair = np.clip(1 - _seg_dist(X, Y, np.array(segs, np.float64)) * cv.ppu / 0.75, 0, 1) * sst(-0.3, 0.3, br)
        # road film: spray off the wheels, dust that sits in the lee of the trucks
        wheelz = np.exp(-((np.abs(Y) - 0.315) / 0.070) ** 2) * sst(0.050, 0.095, np.abs(X)); film = np.clip(0.10 + 0.26 * sst(-0.05, 0.6, _noise2(cv, 9, 5, sd + 7)) + 0.52 * wheelz * (0.65 + 0.7 * _noise2(cv, 34, 4, sd + 8)), 0, 0.72)
        spat = sst(0.44, 0.50, _noise2(cv, 330, 2, sd + 9) + 0.12 * wheelz) * (0.35 + 0.65 * np.clip(wheelz * 1.6, 0, 1)); film = np.maximum(film, 0.55 * spat)
        img = mix(img, C(230, 224, 212), 0.24 * hair); img = _over(img, C(0, 0, 0), 0 * hair)
        w_ = np.maximum(chip, deep * 0.9)
        halo = np.clip(gaussian_filter(w_, 1.6) * 1.5 - w_, 0, 1); img = img * (1 - 0.30 * halo)[..., None]
        img = img * (1 - w_)[..., None] + wood * w_[..., None]
        img = mix(img, C(112, 96, 78), film * 0.62)
        ro = 0.33 + 0.05 * _noise2(cv, 60, 3, sd + 10); ro = mix(ro, 0.62, hair * 0.6); ro = mix(ro, 0.82, w_); ro = mix(ro, 0.86, np.clip(film * 1.15, 0, 1))
        hh = -0.00014 * gaussian_filter(w_, 0.7) + 0.000014 * gr - 0.00001 * hair + 0.00001 * film
        x0 = k * W4
        base[:, x0:x0 + W4] = img; aa = ao * (1 - 0.10 * halo)
        orm[:, x0:x0 + W4] = np.stack([aa, np.clip(ro, 0.1, 1), np.zeros_like(ro)], -1)
        nrm[:, x0:x0 + W4] = normal_from_height(hh * 2048.0, 1.0, wrap=False)
    save_img(os.path.join(W_, "deck_gfx_base.webp"), np.clip(base, 28 / 255, 0.945), 88)
    half = lambda a: a.reshape(K // 2, 2, K // 2, 2, 3).mean((1, 3))
    n2 = half(nrm); n2 /= np.linalg.norm(n2, axis=-1, keepdims=True)
    save_normal(os.path.join(W_, "deck_gfx_normal.jpg"), n2, 88); save_img(os.path.join(W_, "deck_gfx_orm.jpg"), half(orm), 86)
    for fn in ("deck_gfx_base.webp", "deck_gfx_normal.jpg", "deck_gfx_orm.jpg"): log(fn, f"{os.path.getsize(os.path.join(W_, fn)) / 1024:.0f} KB")
    log(f"graphic stage {time.time() - t0:.0f}s")


# =====================================================================================================================
#  PREVIEW: the engine's tint and variant logic, emulated in the shader graph (never exported)
# =====================================================================================================================
WHEEL_TINT = (0.914, 0.255, 0.063)                                     # sRGB, the default orange red


def preview_tint(mat, rgb_srgb, u_offset=0.0):
    """base * mix(1, tint, base alpha), and a U shift for the deck graphic"""
    nt = mat.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bl = next(l for l in nt.links if l.to_socket == b.inputs["Base Color"]); t = bl.from_node; t.image.alpha_mode = "CHANNEL_PACKED"
    if rgb_srgb is not None:
        lin = to_linear(np.array(rgb_srgb))
        m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MULTIPLY"
        cin = [i for i in m.inputs if i.type == "RGBA"]; fac = next(i for i in m.inputs if i.type == "VALUE")
        nt.links.new(t.outputs["Color"], cin[0]); cin[1].default_value = (*lin, 1); nt.links.new(t.outputs["Alpha"], fac)
        nt.links.new(next(o for o in m.outputs if o.type == "RGBA"), b.inputs["Base Color"])
    if u_offset:
        uv = nt.nodes.new("ShaderNodeUVMap"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Location"].default_value = (u_offset, 0, 0)
        nt.links.new(uv.outputs[0], mp.inputs[0])
        for n in nt.nodes:
            if n.type == "TEX_IMAGE": nt.links.new(mp.outputs[0], n.inputs[0])
    return mat


def shoot(path, shots, res=(480, 360), cols=2, samples=16, engine="CYCLES", exposure=0.0):
    """shots: list of dict(loc, tgt, lens) in Blender space -> contact sheet"""
    s = bpy.context.scene; s.render.engine = engine; s.view_settings.exposure = exposure
    if os.environ.get("DK_QUICK"): samples, res = 1, (res[0] // 6, res[1] // 6)
    if engine == "CYCLES":
        s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 5; s.cycles.use_adaptive_sampling = True
        s.render.threads_mode = "FIXED"; s.render.threads = dk.THREADS
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.image_settings.file_format = "PNG"
    c = bpy.data.objects.get("dk_cam")
    if c is None:
        c = bpy.data.objects.new("dk_cam", bpy.data.cameras.new("dk_cam")); link(c)
    s.camera = c; c.data.clip_start = 0.01; c.data.clip_end = 5000; ims = []; t = time.time()
    for i, sh in enumerate(shots):
        c.data.lens = sh.get("lens", 50); c.location = Vector(sh["loc"]); c.rotation_euler = (Vector(sh["tgt"]) - c.location).to_track_quat("-Z", "Y").to_euler()
        if "roll" in sh: c.rotation_euler.rotate_axis("Z", math.radians(sh["roll"]))
        p = os.path.join(W_, f"_s_{os.getpid()}_{i}.png"); s.render.filepath = p; bpy.ops.render.render(write_still=True); ims.append(Image.open(p).convert("RGB").copy()); os.remove(p)
    rows = math.ceil(len(ims) / cols); sheet = Image.new("RGB", (cols * res[0], rows * res[1]))
    for i, im in enumerate(ims): sheet.paste(im, ((i % cols) * res[0], (i // cols) * res[1]))
    sheet.save(path); log(f"shoot {path} {time.time() - t:.0f}s")


def asphalt_ground(z=0.0, size=60):
    """neutral worn asphalt so the board is judged on the colour it lives on (preview only)"""
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z)); g = bpy.context.object; g.name = "pv_ground"
    f = os.path.join(W_, "pv_asphalt.png"); fn = os.path.join(W_, "pv_asphalt_n.png")
    if not os.path.exists(f):
        n = 1024; a = tile(worley3, n, 90, seed=3)[0] if False else tile(fbm3, n, 60, octaves=4, seed=3); b = tile(fbm3, n, 6, octaves=4, seed=9)
        c = np.clip(0.36 + 0.16 * a / a.std() * 0.55 + 0.05 * b, 0.12, 0.7); save_img(f, np.stack([c * 1.02, c, c * 0.95], -1)); save_img(fn, normal_from_height(a * 2.2) * 0.5 + 0.5)
    m = material("pv_asphalt", f, fn, rough=0.78, normal_strength=0.8); nt = m.node_tree
    uv = nt.nodes.new("ShaderNodeUVMap"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (size / 0.5,) * 3; nt.links.new(uv.outputs[0], mp.inputs[0])
    for n_ in nt.nodes:
        if n_.type == "TEX_IMAGE": nt.links.new(mp.outputs[0], n_.inputs[0])
    set_material(g, m); return g


def board_materials(preview=False, variant=0, tint=WHEEL_TINT):
    w = lambda f: os.path.join(W_, f)
    hw = material("board_hardware", w("board_hw_base.webp"), w("board_hw_normal.jpg"), w("board_hw_orm.jpg"), shader="standard", tint=True,
                  extra={"dk_tint_default": "#E94110"})
    if os.path.exists(w("deck_gfx_base.webp")):
        gf = material("deck_graphic", w("deck_gfx_base.webp"), w("deck_gfx_normal.jpg"), w("deck_gfx_orm.jpg"), shader="standard",
                      extra={"dk_variants": 4, "dk_variant_du": 0.25})
    else:
        gf = material("deck_graphic", color=(0.35, 0.06, 0.05), rough=0.45)
    if preview:
        preview_tint(hw, tint); 
        if variant and os.path.exists(w("deck_gfx_base.webp")): preview_tint(gf, None, 0.25 * variant)
    return hw, gf


def assign_mats(o, hw, gf):
    pt = get_part(o); o.data.materials.clear()
    if (pt == PAINT).any():
        o.data.materials.append(hw); o.data.materials.append(gf); o.data.polygons.foreach_set("material_index", (pt == PAINT).astype(np.int32))
    else:
        o.data.materials.append(hw); o.data.polygons.foreach_set("material_index", np.zeros(len(pt), np.int32))
    return o


def stage_look(which="game", variant=0):
    reset(); d = build_unique(); hw, gf = board_materials(True, variant)
    asm = place(d)
    purge(d.values())
    allo = [o for v in asm.values() for o in v]
    for o in allo: assign_mats(o, hw, gf)
    b = merge(allo, "board")
    back = Vector((0, 1, 0))                                          # camera side: behind the rider = +Y
    if which == "game":                                               # in play: sun ahead-left, then behind; level and leaning into a turn
        golden_hour(ground=False, sun_azimuth=150, sun_elevation=11.5); asphalt_ground()
        sun = bpy.data.objects["dk_sun"]
        cam = dict(loc=(0.25, 2.5, 1.30), tgt=(0.0, 0.0, 0.10), lens=70)
        cam2 = dict(loc=(-0.55, 1.35, 0.62), tgt=(0.0, 0.05, 0.08), lens=60)
        shoot(os.path.join(W_, "look_game_a.png"), [cam, cam2], (620, 440), 2, 16)
        sun.rotation_euler = (math.radians(90 - 11.5), 0, math.radians(35))
        shoot(os.path.join(W_, "look_game_b.png"), [cam, cam2], (620, 440), 2, 16)
    elif which == "close":
        golden_hour(ground=False, sun_azimuth=40, sun_elevation=11.5); asphalt_ground()
        shoot(os.path.join(W_, "look_close.png"), [dict(loc=(0.42, 0.95, 0.22), tgt=(0.03, 0.33, 0.06), lens=70), dict(loc=(-0.55, -0.80, 0.16), tgt=(0.0, -0.33, 0.06), lens=70),
                                                   dict(loc=(0.62, 0.42, 0.09), tgt=(0.11, 0.33, 0.045), lens=85), dict(loc=(0.05, 0.75, 0.55), tgt=(0.0, 0.10, 0.10), lens=50)], (620, 460), 2, 16)
    elif which == "flip":                                             # underside and trucks, board on its side as after a bail
        golden_hour(ground=False, sun_azimuth=20, sun_elevation=11.5); asphalt_ground()
        b.matrix_world = T(0, 0, 0.16) @ R("Z", 90) @ R("Y", 0) @ R("X", 0) @ R("Y", 100) @ T(0, 0, -0.06)
        shoot(os.path.join(W_, f"look_flip_{variant}.png"), [dict(loc=(0.0, -2.0, 0.55), tgt=(0, 0, 0.13), lens=70), dict(loc=(0.75, -0.95, 0.32), tgt=(0.30, 0, 0.13), lens=70)], (760, 440), 1, 16)


MOUNT_Z = 0.1135                                                       # the sole plane: rests in the concave, rails rise beside the shoe


def low_board(d, hw, gf):
    """the whole board as one light mesh for riders far away"""
    L = []
    dk_ = deck_mesh(ns=16, nt=4, name="deck_low", profile="low"); map_deck_uv(dk_, dk_["edge_len"], dk_["edge_w"]); L.append(dk_)
    # truck block: decimated copies keep their UVs, small parts are left out
    def dec(o, n):
        r = min(1.0, n / tris(o)); q = dk.lod(o, o.name + "_low", r); return q
    st = duplicate(d["static"]); pt = get_part(st)
    parts = [dec(d["base"], 72), dec(d["bar"], 190), dec(d["static"], 110)]
    for f in (True, False):
        X = truck_xf(f)
        for o in parts: L.append(xf(duplicate(o), X))
        # axle nuts are the only part of the axle one can see
        for sx in (1, -1):
            nt_ = lathe_uv("nut_low", [(7.5, 109.0), (7.5, 114.0), (4.0, 118.5), (0, 118.5)], 6, "X", part=STEEL, scale=MM); xf(nt_, T(0, 0, AXLE_Z - BASE_Z)); transfer_uv(nt_, d["axle"])
            if sx < 0: xf(nt_, R("Z", 180))
            L.append(xf(nt_, X))
    purge(parts + [st])
    wl = wheel(16, "wheel_low", low=True); transfer_uv(wl, d["wheel"])
    for x, y in ((1, -1), (-1, -1), (1, 1), (-1, 1)):
        L.append(xf(duplicate(wl), T(x * WHEEL_X, y * MOUNT_F, AXLE_Z) @ (R("Z", 0) if x > 0 else R("Z", 180))))
    purge([wl])
    for o in L: assign_mats(o, hw, gf); finish_normals(o, 45, False)
    return merge(L, "deck_LOD1")


def triangulate(o):
    """the exporter only writes tangents for triangles and quads; fix the split here so every tool agrees on it"""
    m = o.modifiers.new("tri", "TRIANGULATE"); m.quad_method = "BEAUTY"; m.ngon_method = "BEAUTY"; m.keep_custom_normals = True
    return apply_mods(o)


def triangulate_shared(o, users):
    """same, for a mesh that several nodes point at"""
    twins = [u for u in users if u.type == "MESH" and u is not o and u.data == o.data]; triangulate(o)
    for u in twins: u.data = o.data
    return o


def _center(o, loc):
    """origin of the object to `loc`, mesh follows"""
    o.data.transform(T(*[-c for c in loc])); o.matrix_world = T(*loc); return o


def stage_export():
    reset(); d = build_unique(); hw, gf = board_materials(False); asm = place(d); X = []
    for k in ("deck", "truck_front", "truck_rear"):
        for o in asm[k]: assign_mats(o, hw, gf)
    deck = merge(asm["deck"], "deck_LOD0"); X.append(deck)
    ring_y, ring_z = _uz(*_R)
    for k, s_ in (("truck_front", 1), ("truck_rear", -1)):
        o = merge(asm[k], k); X.append(_center(o, (0, s_ * (-MOUNT_F + ring_y), BASE_Z + ring_z)))
    # wheels: one mesh for both sides of the board, the right-hand one is the left turned round so the print stays outside
    left, right = asm["wheels"][0], asm["wheels"][1]
    for o in (left, right): assign_mats(o, hw, gf)
    wl = _center(left, (WHEEL_X, -MOUNT_F, AXLE_Z)); wr = _center(right, (-WHEEL_X, -MOUNT_F, AXLE_Z)); _ren(wl, "wheel_fl"); _ren(wr, "wheel_fr")
    purge(asm["wheels"][2:])
    for nm, src, x in (("wheel_rl", wl, 1), ("wheel_rr", wr, -1)):
        o = src.copy(); o.name = nm; link(o); o.matrix_world = T(x * WHEEL_X, MOUNT_F, AXLE_Z); X.append(o)
    X += [wl, wr]
    lo = low_board(d, hw, gf); lo["dk_whole_board"] = 1; X.append(lo)
    e = bpy.data.objects.new("mount", None); link(e); e.empty_display_size = 0.05; e.location = (0, 0, MOUNT_Z); X.append(e)
    purge(d.values())
    for o in {o.data.name: o for o in X if o.type == "MESH"}.values(): triangulate_shared(o, X)
    for o in X:
        if o.type == "MESH":
            at = o.data.attributes.get("part")
            if at: o.data.attributes.remove(at)
            log(f"{o.name:14s} {tris(o):6d} tris  origin {tuple(round(v, 4) for v in o.matrix_world.translation)}")
    total = sum(tris(o) for o in X if o.type == "MESH" and not o.name.endswith("LOD1")); log("board LOD0 total", total)
    bpy.context.view_layer.update()
    dk.export_glb("board.glb", X)
    lo.location.x = 0.6; e.show_name = True
    dk.save_blend("board.blend")


def main(argv):
    what = argv[0] if argv else "all"
    if what in ("ao", "bake"): stage_ao()
    if what == "graphic": stage_graphic()
    if what in ("paint", "bake"): stage_paint()
    if what == "export": stage_export()
    if what == "look": stage_look(*(argv[1:2] or ["game"]), variant=int(argv[2]) if len(argv) > 2 else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
