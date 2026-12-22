"""bridge.glb : 1930s open-spandrel concrete arch bridge, 160 m deck, about 100 m arch.

    tools/heavy.sh /opt/blenv/bin/python art/blender/bridge.py tex        # two texture sets into $DK_WORK/bridge
    tools/heavy.sh /opt/blenv/bin/python art/blender/bridge.py build      # meshes, vertex colours, GLB and .blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/bridge.py shot <view> [<view> ...]   # Cycles previews of the GLB
    tools/heavy.sh /opt/blenv/bin/python art/blender/bridge.py shape      # Workbench contact sheet

Everything is modelled in the glTF frame of docs/CONTRACTS.md (x left, y up, z along the deck) and turned into Blender's
frame when the mesh is created.  Two materials:
  bridge_trim      2048x1024 trim sheet, 400 px/m, repeats along u every 5.12 m: parapet, posts, kerb, gutter, joints
  bridge_concrete  1024x1024 tile, 6 m: board-marked concrete for the arch, piers, columns, girders
COLOR_0:  R = stain (dark run-off), G = salt / efflorescence (pale), B = ambient occlusion, A = 1.

The first part of this file is a small texture and mesh toolkit that arch.py, village.py and gull.py also import.
"""
import os, sys, math, time
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "lib"))
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("DK_WORK", "/tmp"), "numba"))
from dk import *
import numba as nb
from scipy import ndimage as ndi

# =====================================================================================================================
#  texture toolkit
# =====================================================================================================================
F32 = np.float32


def rng(seed):
    return np.random.default_rng(seed)


@nb.njit(cache=True, fastmath=True)
def _gn_warp(H, W, cx, cy, gx, gy, du, dv):
    out = np.empty((H, W), np.float32)
    for j in range(H):
        for i in range(W):
            x = ((i + 0.5) / W + du[j, i]) * cx
            y = ((j + 0.5) / H + dv[j, i]) * cy
            ix = math.floor(x); iy = math.floor(y)
            fx = x - ix; fy = y - iy
            ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10); uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
            x0 = int(ix) % cx; x1 = (x0 + 1) % cx; y0 = int(iy) % cy; y1 = (y0 + 1) % cy
            a = gx[y0, x0] * fx + gy[y0, x0] * fy
            b = gx[y0, x1] * (fx - 1) + gy[y0, x1] * fy
            c = gx[y1, x0] * fx + gy[y1, x0] * (fy - 1)
            d = gx[y1, x1] * (fx - 1) + gy[y1, x1] * (fy - 1)
            out[j, i] = ((a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy) * 1.5
    return out


def gn(H, W, cx, cy, seed, warp=None):
    """Tiling gradient noise with cx by cy cells over the image, about -1..1.  warp = (du, dv) in image fractions."""
    cx, cy = max(1, int(round(cx))), max(1, int(round(cy)))
    a = rng(seed).random((cy, cx)) * 2 * np.pi
    gx, gy = np.cos(a), np.sin(a)
    if warp is not None:
        return _gn_warp(H, W, cx, cy, gx, gy, np.asarray(warp[0], F32), np.asarray(warp[1], F32))
    x = (np.arange(W) + 0.5) / W * cx; y = (np.arange(H) + 0.5) / H * cy
    ix = np.floor(x).astype(int); iy = np.floor(y).astype(int)
    fx = (x - ix).astype(F32); fy = (y - iy).astype(F32)[:, None]
    ux = fx ** 3 * (fx * (fx * 6 - 15) + 10); uy = fy ** 3 * (fy * (fy * 6 - 15) + 10)
    out = np.zeros((H, W), F32)
    for dy in (0, 1):
        for dx in (0, 1):
            jj = (iy + dy) % cy; ii = (ix + dx) % cx
            d = gx[jj][:, ii] * (fx - dx) + gy[jj][:, ii] * (fy - dy)
            out += ((ux if dx else 1 - ux) * (uy if dy else 1 - uy) * d).astype(F32)
    return out * 1.5


def fbm(H, W, cx, cy, seed, octaves=5, gain=0.5, warp=None):
    s = np.zeros((H, W), F32); a = 1.0; n = 0.0
    for o in range(octaves):
        kx, ky = cx * 2 ** o, cy * 2 ** o
        if kx > W / 2 and ky > H / 2:
            break
        s += a * gn(H, W, min(kx, W // 2), min(ky, H // 2), seed + o * 101, warp)
        n += a * a; a *= gain
    return s / math.sqrt(n)


@nb.njit(cache=True, fastmath=True)
def _worley(H, W, cx, cy, px, py, pid, du, dv):
    f1 = np.empty((H, W), np.float32); f2 = np.empty((H, W), np.float32); cid = np.empty((H, W), np.float32)
    wj, wi = du.shape
    for j in range(H):
        for i in range(W):
            x = ((i + 0.5) / W + du[j % wj, i % wi]) * cx; y = ((j + 0.5) / H + dv[j % wj, i % wi]) * cy
            ix = int(math.floor(x)); iy = int(math.floor(y)); b1 = 99.0; b2 = 99.0; bi = 0.0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    qx = (ix + dx) % cx; qy = (iy + dy) % cy
                    ex = ix + dx + px[qy, qx] - x; ey = iy + dy + py[qy, qx] - y
                    d = ex * ex + ey * ey
                    if d < b1:
                        b2 = b1; b1 = d; bi = pid[qy, qx]
                    elif d < b2:
                        b2 = d
            f1[j, i] = math.sqrt(b1); f2[j, i] = math.sqrt(b2); cid[j, i] = bi
    return f1, f2, cid


def worley(H, W, cx, cy, seed, jitter=0.9, warp=None):
    """Tiling cell noise: F1, F2 (in cells) and a random id per cell.  warp = (du, dv) in image fractions."""
    cx, cy = max(3, int(round(cx))), max(3, int(round(cy)))
    r = rng(seed)
    px = 0.5 + (r.random((cy, cx)) - 0.5) * jitter; py = 0.5 + (r.random((cy, cx)) - 0.5) * jitter
    z = np.zeros((1, 1), F32); du, dv = (z, z) if warp is None else (np.asarray(warp[0], F32), np.asarray(warp[1], F32))
    return _worley(H, W, cx, cy, px, py, r.random((cy, cx)), du, dv)


@nb.njit(cache=True, fastmath=True)
def _stamp(h, m, xs, ys, rs, ds, el, wrapv):
    H, W = h.shape
    for k in range(len(xs)):
        r = rs[k]; R = int(r + 2)
        for dj in range(-R, R + 1):
            for di in range(-R, R + 1):
                q = math.sqrt((di / el[k]) ** 2 + (dj * el[k]) ** 2) / r
                if q >= 1.0:
                    continue
                j = int(ys[k]) + dj; i = (int(xs[k]) + di) % W
                if wrapv:
                    j %= H
                elif j < 0 or j >= H:
                    continue
                v = ds[k] * math.sqrt(1 - q * q)
                if v > m[j, i]:
                    m[j, i] = v


def pits(H, W, n, rmin, rmax, seed, power=3.0, wrapv=False, density=None):
    """Hemispherical holes (air voids), radius in pixels, more small than large.  Returns depth in pixels."""
    r = rng(seed); m = np.zeros((H, W), F32)
    xs = r.random(n) * W; ys = r.random(n) * H
    if density is not None:
        keep = density[ys.astype(int).clip(0, H - 1), xs.astype(int).clip(0, W - 1)] > r.random(n)
        xs, ys = xs[keep], ys[keep]
    rs = rmin + (rmax - rmin) * r.random(len(xs)) ** power
    _stamp(m, m, xs, ys, rs, rs * 0.8, 1 + (r.random(len(xs)) - 0.5) * 0.4, wrapv)
    return m


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def rgb(r, g, b):
    return np.array([r, g, b], F32) / 255.0


def mixc(img, col, m):
    """Blend a colour (or image) over img by mask m."""
    return img + (np.asarray(col, F32) - img) * np.asarray(m, F32)[..., None]


def blurw(a, s, wrapv=False):
    """Gaussian blur, wrapping along u and, for tiles, along v."""
    sy, sx = s if isinstance(s, tuple) else (s, s)
    return ndi.gaussian_filter(np.asarray(a, F32), (sy, sx), mode=("wrap" if wrapv else "nearest", "wrap"))


def cavity(h_px, wrapv=False, scales=(1.5, 4, 10, 24), k=(0.9, 0.7, 0.5, 0.35)):
    """Occlusion from a height map in pixels: how far a texel lies below its blurred surroundings, at a few scales."""
    ao = np.ones_like(h_px, F32)
    for s, w in zip(scales, k):
        d = blurw(h_px, s, wrapv) - h_px
        ao *= 1 - np.clip(d / s * w, 0, 0.75)
    return ao


def normals(h_px, wrapv=False, strength=1.0):
    """OpenGL tangent normals from a height map in pixels; wraps along u."""
    dx = (np.roll(h_px, -1, 1) - np.roll(h_px, 1, 1)) * 0.5
    if wrapv:
        dy = (np.roll(h_px, -1, 0) - np.roll(h_px, 1, 0)) * 0.5
    else:
        dy = np.gradient(h_px, axis=0)
    n = np.stack([-dx * strength, dy * strength, np.ones_like(h_px)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def streaks(H, W, cells, seed, sharp=0.35, length=0.35):
    """Vertical run-off marks: noise fine along u and long along v, 0..1."""
    wob = gn(H, W, max(2, cells // 6), max(2, H / W * cells / 3), seed + 5) * 0.0025
    zero = np.zeros((H, W), F32)
    a = gn(H, W, cells, max(1, length), seed, (wob, zero)) * 0.6 + gn(H, W, cells * 2.7, max(1, length * 2), seed + 1, (wob, zero)) * 0.45
    return sstep(sharp - 0.3, sharp + 0.55, a)


TILE_M = 6.0            # metres per repeat of the bridge's concrete tile, also the default scale of cap UVs


# =====================================================================================================================
#  mesh toolkit: builds in the glTF frame, keeps UVs per corner
# =====================================================================================================================
class MB:
    """Mesh builder.  Vertices at the same place are welded inside one part; UVs live on corners; shading comes later
    from face angles, so chamfered shapes share their normals the way a bevel + weighted normals does."""

    def __init__(self):
        self.v = []; self.f = []; self.uv = []; self.m = []; self.tag = []; self.p = []; self.n = 0; self.part = 0

    def next(self):
        self.part += 1
        return self.part

    def add(self, verts, faces, uvs, mat=0, tag=0):
        """verts (n,3) glTF frame; faces: index lists; uvs: per face list of (u, v) with v up, or (n,2) per vertex."""
        verts = np.asarray(verts, float).reshape(-1, 3)
        per_vertex = isinstance(uvs, np.ndarray) and len(uvs) == len(verts)
        b = self.n
        self.v.append(verts); self.n += len(verts)
        self.tag.append(np.full(len(verts), tag, np.int32)); self.p.append(np.full(len(verts), self.part, np.int32))
        for k, f in enumerate(faces):
            g = [b + int(i) for i in f]; t = [tuple(uvs[i]) for i in f] if per_vertex else [tuple(q) for q in uvs[k]]
            cut = [range(len(g))] if len(g) <= 4 else [(0, i, i + 1) for i in range(1, len(g) - 1)]     # tangents need tris or quads
            for c in cut:
                self.f.append([g[i] for i in c]); self.uv.append([t[i] for i in c]); self.m.append(mat)
        return b

    def weld(self, eps=1e-4):
        v = np.concatenate(self.v); t = np.concatenate(self.tag); p = np.concatenate(self.p)
        key = np.column_stack([np.round(v / eps).astype(np.int64), p])
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel(); order = np.argsort(first); rank = np.empty(len(order), int); rank[order] = np.arange(len(order))
        self.v = [v[first[order]]]; self.tag = [t[first[order]]]; self.p = [p[first[order]]]; self.n = len(order)
        F, U, M = [], [], []
        for f, u, m in zip(self.f, self.uv, self.m):
            g = [int(rank[inv[i]]) for i in f]
            keep = [i for i in range(len(g)) if g[i] != g[i - 1]]
            if len(set(g[i] for i in keep)) >= 3:
                F.append([g[i] for i in keep]); U.append([u[i] for i in keep]); M.append(m)
        self.f, self.uv, self.m = F, U, M
        return self

    def verts(self):
        return np.concatenate(self.v) if self.v else np.zeros((0, 3))

    def tags(self):
        return np.concatenate(self.tag)

    def ntris(self):
        return sum(len(f) - 2 for f in self.f)

    def to_object(self, name, mats, crease=50.0, soft=None):
        """Blender mesh with sharp edges by angle and face-weighted normals.  soft(vertex positions a, b) -> True keeps
        an edge smooth whatever its angle."""
        self.weld(); v = self.verts()
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).tolist(), [], self.f)
        uv = np.array([c for f in self.uv for c in f], F32)
        if len(uv) != len(me.loops):
            raise RuntimeError(f"{name}: a degenerate face changed the loop count")
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
        me.polygons.foreach_set("material_index", np.array(self.m, np.int32))
        for m in mats:
            me.materials.append(m)
        me.update()
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(crease))
        if soft is not None:
            e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e); e = e.reshape(-1, 2)
            k = soft(v[e[:, 0]], v[e[:, 1]], self.tags()[e[:, 0]])
            at = me.attributes["sharp_edge"]; q = np.empty(len(me.edges), bool); at.data.foreach_get("value", q)
            at.data.foreach_set("value", q & ~k)
        o = link(bpy.data.objects.new(name, me))
        md = o.modifiers.new("wn", "WEIGHTED_NORMAL"); md.keep_sharp = True; md.weight = 85
        apply_mods(o)
        return o


def newell(p):
    q = np.roll(p, -1, 0)
    n = np.array([((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(), ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                  ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum()])
    return n / max(1e-12, np.linalg.norm(n))


def cut(F):
    """Quads -> triangles along the diagonal 0-2.  Two skins of one sheet must share their diagonals, or creases poke through."""
    return [t for f in F for t in ([list(f)] if len(f) == 3 else [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])]


def loft(mb, rings, uv_of, mat=0, closed=True, cap0=False, cap1=False, tag=0, face=None, cap_uv=None):
    """Skin between rings of equal point count.  rings: list of (k,3).  uv_of(ring, point) -> (u, v), called with
    point = k at the seam of a closed ring.  Closed lofts orient themselves outwards; for an open sheet give `face`,
    the rough direction its first quad should look."""
    R = [np.asarray(r, float) for r in rings]; k = len(R[0]); verts = np.concatenate(R)
    kk = k if closed else k - 1; quads, uvs = [], []
    for i in range(len(R) - 1):
        for j in range(kk):
            j2 = (j + 1) % k
            quads.append([i * k + j, i * k + j2, (i + 1) * k + j2, (i + 1) * k + j])
            uvs.append([uv_of(i, j), uv_of(i, j + 1), uv_of(i + 1, j + 1), uv_of(i + 1, j)])
    q = np.array(quads); a, b, c, d = (verts[q[:, i]] for i in range(4)); nn = np.cross(c - a, d - b)
    if closed:
        ctr = np.concatenate([np.repeat(r.mean(0)[None], kk, 0) for r in R[:-1]]) * 0.5 + np.concatenate([np.repeat(r.mean(0)[None], kk, 0) for r in R[1:]]) * 0.5
        flip = (nn * ((a + b + c + d) / 4 - ctr)).sum() < 0
    else:
        flip = float(np.dot(nn[0], np.asarray(face, float))) < 0
    if flip:
        for f, t in zip(quads, uvs):
            f.reverse(); t.reverse()
    for on, ring, other in ((cap0, 0, 1), (cap1, len(R) - 1, len(R) - 2)):
        if on:
            idx = [ring * k + j for j in range(k)]; n = newell(verts[idx]); out = R[ring].mean(0) - R[other].mean(0)
            if np.dot(n, out) < 0:
                idx.reverse()
            p = verts[idx]; ax = [(2, 1), (0, 2), (0, 1)][int(np.argmax(np.abs(n)))]
            quads.append(idx); uvs.append([(w[ax[0]] / TILE_M, w[ax[1]] / TILE_M) if cap_uv is None else cap_uv(w) for w in p])
    mb.add(verts, quads, uvs, mat, tag)


def chamfer_rect(w, h, c):
    """8-point chamfered rectangle, counter-clockwise, starting at the lower left end of the bottom edge."""
    x, y = w / 2, h / 2
    return np.array([(-x + c, -y), (x - c, -y), (x, -y + c), (x, y - c), (x - c, y), (-x + c, y), (-x, y - c), (-x, -y + c)])


def perimeter(p, closed=True):
    q = np.vstack([p, p[:1]]) if closed else p
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])


def _in_poly(p, poly):
    x, y = p; c = False; n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]; x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            c = not c
    return c


def tessellate(outer, holes):
    """Triangulate a polygon with holes (2D): constrained Delaunay, then drop triangles inside holes."""
    from mathutils.geometry import delaunay_2d_cdt
    pts = [Vector((float(a), float(b))) for a, b in outer]; loops = [list(range(len(outer)))]
    for h in holes:
        loops.append(list(range(len(pts), len(pts) + len(h)))); pts += [Vector((float(a), float(b))) for a, b in h]
    edges = [(l[i], l[(i + 1) % len(l)]) for l in loops for i in range(len(l))]
    V, _, T, *_ = delaunay_2d_cdt(pts, edges, [], 0, 1e-6)
    V = np.array([tuple(p) for p in V]); keep = []
    for t in T:
        c = V[list(t)].mean(0)
        if _in_poly(c, outer) and not any(_in_poly(c, h) for h in holes):
            a, b, d = V[list(t)]
            if (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]) < 0:
                t = t[::-1]
            keep.append(tuple(t))
    return V, keep


# =====================================================================================================================
#  bridge textures
# =====================================================================================================================
OUT = os.path.join(WORK, "bridge"); os.makedirs(OUT, exist_ok=True)
PPM = 400.0; TW, TH = 2048, 1024                          # trim sheet: pixels per metre and size
CELLS = 15; PITCH = TW / PPM / CELLS                      # slot pitch 0.3413 m, 15 slots per repeat
SLOT_W, SLOT_Y0, SLOT_YS = 0.170, 0.225, 0.655            # slot width, sill height, spring line of the round head
WALL_Y0, WALL_Y1 = 0.17, 0.79                             # slotted wall between kerb and cap
ROW = dict(wall=(0, 248), cap=(251, 447), kerb=(450, 554), post=(557, 721), gutter=(724, 1024))
POSTS = 5; POST_L = 320                                   # post faces lie on their side: 0.80 m = 320 px each along u

PASTE = rgb(178, 169, 152)      # cement skin, warm grey
BLACK = rgb(82, 75, 64)         # biological film and soot in run-off tracks
SALT = rgb(206, 201, 188)       # efflorescence
RUST = rgb(112, 70, 44); RUST_PALE = rgb(152, 112, 76)
SANDC = rgb(172, 148, 114)      # blown sand
STONES = np.array([rgb(150, 139, 126), rgb(178, 161, 137), rgb(118, 112, 106), rgb(188, 179, 163), rgb(141, 118, 97), rgb(162, 150, 140)])


def concrete(H, W, ppm, seed, bw=0.0, wrapv=False, erode=0.35, voids=1.0, tone=PASTE, grain=1.0):
    """Old cast concrete.  Returns height in metres, sRGB colour, roughness."""
    Lx, Ly = W / ppm, H / ppm
    X = lambda m: Lx / m
    Y = lambda m: Ly / m
    r = rng(seed)
    h = 0.0011 * fbm(H, W, X(0.9), Y(0.9), seed, 3)
    c = np.empty((H, W, 3), F32); c[:] = tone
    c *= (1 + 0.075 * fbm(H, W, X(0.55), Y(0.55), seed + 1, 6, 0.6))[..., None]
    c *= 1 + fbm(H, W, X(1.3), Y(1.3), seed + 2, 3)[..., None] * np.array([0.028, 0.0, -0.04], F32)
    ro = 0.86 + 0.04 * fbm(H, W, X(0.4), Y(0.4), seed + 3, 4)
    if bw:                                                              # boards of the formwork, printed in the paste
        n = max(1, int(round(Ly / bw))); b = (np.arange(H) + 0.5) / H * n
        bb = b[:, None] + gn(H, W, X(1.7), n, seed + 7) * 0.035
        bi = np.floor(bb).astype(int); bf = (bb - bi).astype(F32); bi %= n
        ucoord = (np.arange(W) + 0.5) / W
        seg = np.zeros((n, W), int); near = np.full((n, W), 9.0, F32)
        nbut = max(1, int(round(Lx / 3.2)))
        for i in range(n):
            q = np.sort((np.arange(nbut) + r.random(nbut) * 0.8) / nbut)
            seg[i] = np.searchsorted(q, ucoord) % nbut
            d = np.abs(ucoord[:, None] - q[None]); near[i] = np.minimum(d, 1 - d).min(1) * Lx
        cols = np.arange(W)[None].repeat(H, 0)
        pick = lambda a: a[bi, seg[bi, cols]]
        h += pick(r.normal(0, 0.0008, (n, nbut)).astype(F32)) + pick(r.normal(0, 0.0010, (n, nbut)).astype(F32)) * (bf - 0.5)
        c *= (1 + pick(r.normal(0, 0.034, (n, nbut)).astype(F32)))[..., None]
        shift = pick(r.random((n, nbut)).astype(F32))
        wav = gn(H, W, X(0.45), Y(0.10), seed + 8) * (0.010 / Ly)
        g = fbm(H, W, X(0.6), Y(0.013), seed + 11, 3, 0.6, warp=(shift, wav + shift))
        patch = 0.25 + 0.75 * sstep(-0.35, 0.55, fbm(H, W, X(0.7), Y(0.35), seed + 12, 3))
        h += 0.00042 * g * patch * grain
        c *= (1 - 0.045 * np.clip(-g, 0, 1) * patch)[..., None]
        d = np.minimum(bf, 1 - bf) * bw; k = gn(H, W, X(0.23), n, seed + 13)
        w = max(0.0018, 0.8 / ppm); fin = np.exp(-(d / w) ** 2)
        h += fin * np.where(k > -0.05, 0.0015 * sstep(-0.05, 0.5, k), -0.0016 * sstep(0.05, 0.5, -k))
        c *= (1 - 0.13 * fin * sstep(0.1, -0.5, k))[..., None]
        e = np.exp(-(near[bi, cols] / w) ** 2); h -= 0.0012 * e; c *= (1 - 0.10 * e)[..., None]
    n_v = int(voids * Lx * Ly * 330)
    dens = sstep(-0.5, 0.7, fbm(H, W, X(0.5), Y(0.3), seed + 21, 3))
    p = pits(H, W, n_v, 0.7, 0.0062 * ppm, seed + 22, 5.0, wrapv, dens)
    h -= p / ppm * 0.75; c *= (1 - np.clip(p * 0.13, 0, 0.38))[..., None]
    q = fbm(H, W, X(0.75), Y(0.55), seed + 41, 5, 0.55)                  # dried water leaves a dark rim where it stopped
    part = sstep(0.0, 0.7, fbm(H, W, X(0.45), Y(0.45), seed + 42, 3))
    for lv, k in ((-0.10, 0.10), (0.42, 0.13)):
        c *= (1 - k * part * np.exp(-((q - lv) / 0.030) ** 2) - 0.5 * k * sstep(lv, lv + 0.45, q))[..., None]
    if erode > 0:                                                       # salt eats the skin: first sand shows, then stone
        e = fbm(H, W, X(0.50), Y(0.50), seed + 31, 7, 0.64) + 0.10 * fbm(H, W, X(0.05), Y(0.05), seed + 32, 3)
        E1 = sstep(0.95 - erode * 1.6, 1.55 - erode * 1.6, e + 0.30); E2 = sstep(1.42 - erode * 1.6, 1.85 - erode * 1.6, e + 0.30)
        grit = blurw(r.normal(size=(H, W)), 0.6, wrapv)
        a_ = 0.0035; wp = (fbm(H, W, X(0.02), Y(0.02), seed + 35, 2) * a_ / Lx, fbm(H, W, X(0.02), Y(0.02), seed + 36, 2) * a_ / Ly)
        st = np.zeros((H, W), F32); sid = np.zeros((H, W), F32)
        for cell, lim, sd_ in ((max(0.027, 5.5 / ppm), 0.62, 33), (max(0.0135, 3.0 / ppm), 0.66, 34)):
            f1, f2, cid = worley(H, W, X(cell), Y(cell), seed + sd_, warp=wp)
            k = np.clip(1 - (f1 / (0.20 + 0.32 * (cid - lim) / (1 - lim))) ** 2, 0, 1) * (cid > lim); m = k > st; st = np.where(m, k, st); sid = np.where(m, cid, sid)
        st = np.sqrt(st)
        h += -0.0011 * E1 + 0.00040 * grit * E1 + E2 * (-0.0017 + 0.0019 * st)
        c = mixc(c, tone * np.array([0.91, 0.875, 0.81], F32) * (1 + 0.055 * grit[..., None]), E1 * 0.72)
        c = mixc(c, STONES[(sid * 997).astype(int) % len(STONES)], E2 * sstep(0.1, 0.6, st) * 0.55)
        c *= (1 - 0.10 * E2 * sstep(0.35, 0.0, st))[..., None]
        ro += 0.05 * E1
    fine = blurw(r.normal(size=(H, W)), 0.75, wrapv)
    h += 0.00022 * fine * grain; c *= (1 + 0.035 * fine)[..., None]
    return h.astype(F32), c, ro.astype(F32)


def crack_map(H, W, ppm, cell, seed, width=0.0012, keep=0.25, wrapv=False):
    """Hairline cracks: warped cell borders, most of them suppressed.  Returns 0..1."""
    Lx, Ly = W / ppm, H / ppm
    f1, f2, cid = worley(H, W, Lx / cell, Ly / cell, seed, 1.0)
    e = (f2 - f1) * cell
    a = 0.05 * ppm
    dy = fbm(H, W, Lx / 0.25, Ly / 0.25, seed + 1, 5, 0.6) * a; dx = fbm(H, W, Lx / 0.25, Ly / 0.25, seed + 2, 5, 0.6) * a
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    e = ndi.map_coordinates(e, [(yy + dy) % H if wrapv else np.clip(yy + dy, 0, H - 1), (xx + dx) % W], order=1, mode="grid-wrap")
    m = sstep(1 - keep * 1.6, 1.25 - keep * 1.6, fbm(H, W, Lx / 0.8, Ly / 0.8, seed + 3, 3) + 0.45)
    w = max(width, 0.75 / ppm)
    return np.exp(-(e / w) ** 2) * m


def drip(H, W, ppm, cells_per_m, seed, start=None, reach=0.35, sharp=0.3):
    """Run-off marks hanging from the top of the image (or from a per-column start row), fading over `reach` metres."""
    Lx = W / ppm; n = max(3, int(cells_per_m * Lx))
    s = streaks(H, W, n, seed, sharp, 0.6)
    ln = 0.35 + 0.65 * sstep(-0.6, 0.8, gn(1, W, n * 0.7, 1, seed + 40))
    y = (np.arange(H)[:, None] - (0 if start is None else start)) / ppm
    return s * sstep(0, 0.012, y) * np.clip(1 - y / (reach * ln), 0, 1) ** 1.3


def trim():
    """The parapet trim sheet.  Every strip is painted on its own and repeats along u."""
    Hm = np.zeros((TH, TW), F32); C = np.zeros((TH, TW, 3), F32); C[:] = PASTE; R = np.full((TH, TW), 0.88, F32)
    A = np.ones((TH, TW), F32); M = np.zeros((TH, TW), F32)
    u = (np.arange(TW) + 0.5) / PPM

    def put(name, h, c, r, ao, u0=0, metal=None):
        a, b = ROW[name]; H = b - a; w = h.shape[1]
        lo, hi = max(0, a - 1), min(TH, b + 2)                          # one or two rows of bleed on each side
        idx = np.clip(np.arange(lo, hi) - a, 0, H - 1)
        Hm[lo:hi, u0:u0 + w] = h[idx]; C[lo:hi, u0:u0 + w] = c[idx]; R[lo:hi, u0:u0 + w] = r[idx]; A[lo:hi, u0:u0 + w] = ao[idx]
        if metal is not None:
            M[lo:hi, u0:u0 + w] = metal[idx]

    # ---- slotted wall, cells 0..12 plain, cells 12.5..14.5 carry the spall with bleeding rust
    H = ROW["wall"][1] - ROW["wall"][0]; h, c, r = concrete(H, TW, PPM, 11, bw=0.155, erode=0.50)
    y = WALL_Y1 - (np.arange(H)[:, None] + 0.5) / PPM
    x = (np.mod(u / PITCH, 1) - 0.5)[None] * PITCH
    dx = np.abs(x) - SLOT_W / 2; dy = SLOT_Y0 - y
    box = np.where((dx > 0) & (dy > 0), np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)), np.maximum(dx, dy))
    sd = np.where(y > SLOT_YS, np.hypot(x, y - SLOT_YS) - SLOT_W / 2, box).astype(F32)
    n1 = fbm(H, TW, 5.12 / 0.09, 0.62 / 0.09, 51, 5, 0.6)
    sdn = sd + 0.0022 * n1
    b = 0.014; h -= np.clip(b - np.abs(sdn), 0, None) ** 2 / (2 * b) * 0.95
    chip = sstep(0.30, 0.62, fbm(H, TW, 5.12 / 0.055, 0.62 / 0.055, 57, 4, 0.55)) * sstep(0.030, 0.006, np.abs(sd)) * (sd > -0.03)
    h -= 0.0045 * chip * (0.8 + 0.3 * n1)
    c = mixc(c, PASTE * np.array([0.93, 0.90, 0.84], F32), chip * 0.7)
    c *= (1 + 0.07 * np.exp(-(sdn / 0.007) ** 2))[..., None]
    out = sd > 0
    d1 = np.maximum(drip(H, TW, PPM, 5, 61, reach=0.62, sharp=0.10) * 0.8, drip(H, TW, PPM, 21, 62, reach=0.50, sharp=0.16)) * out
    sill = (WALL_Y1 - SLOT_Y0) * PPM
    lip = np.exp(-((np.abs(x) - SLOT_W / 2 + 0.012) / 0.020) ** 2)
    d2 = lip * sstep(sill - 2, sill + 6, np.arange(H)[:, None]) * (0.4 + 0.6 * sstep(-0.2, 0.5, gn(H, TW, CELLS * 2, 1, 63)))
    c = mixc(c, BLACK, np.clip(d1 * 0.78 + d2 * 0.50, 0, 0.8))
    film = sstep(0.05, 0.9, fbm(H, TW, 5.12 / 0.30, 0.62 / 0.45, 65, 5, 0.6)) * sstep(0.62, 0.79, y) * out
    c = mixc(c, BLACK * 1.15, film * 0.52)
    salt = sstep(0.25, 0.85, fbm(H, TW, 5.12 / 0.20, 0.62 / 0.20, 67, 5, 0.62)) * out
    c = mixc(c, SALT, salt * 0.38)
    foot = sstep(0.055, 0.0, y - WALL_Y0) * (0.6 + 0.4 * n1)
    c = mixc(c, SANDC * 0.86, np.clip(foot, 0, 1) * 0.55)
    ins = sstep(0.0, -0.012, sd)                                        # inside a slot: the jambs unfold towards the middle
    c = mixc(c, c * 0.86, ins); sand = ins * sstep(0.075, 0.012, y - SLOT_Y0) * sstep(0.10, 0.02, np.abs(x))
    c = mixc(c, SANDC * 0.92, sand * 0.75); r = lerp(r, 0.95, sand)
    ao = cavity(h * PPM) * (1 - 0.42 * sstep(0.055, 0.0, WALL_Y1 - y) * out) * (1 - 0.30 * sstep(0.045, 0.0, y - WALL_Y0) * out)
    ao *= 1 - ins * (0.18 + 0.32 * sstep(0.0, -0.075, sd))
    # spall on the baluster between slots 13 and 14
    xs = u[None] - 14 * PITCH; q = np.hypot(xs / 0.052, (y - 0.50) / 0.155) + 0.30 * fbm(H, TW, 5.12 / 0.10, 0.62 / 0.10, 71, 5, 0.6)
    sp = sstep(1.02, 0.90, q); rough = fbm(H, TW, 5.12 / 0.035, 0.62 / 0.035, 73, 4, 0.6)
    h -= sp * (0.011 + 0.0035 * rough)
    c = mixc(c, PASTE * np.array([0.86, 0.80, 0.71], F32) * (1 + 0.10 * rough[..., None]), sp * 0.9)
    bar = np.clip(1 - ((xs + 0.006 + 0.002 * np.sin(y * 9)) / 0.0068) ** 2, 0, 1) * sp
    h += np.sqrt(bar) * 0.0085; rn = fbm(H, TW, 5.12 / 0.02, 0.62 / 0.02, 75, 3)
    c = mixc(c, RUST * (1 + 0.22 * rn[..., None]), (bar > 0.02) * 1.0)
    halo = np.exp(-np.clip(q - 0.9, 0, None) ** 2 / 0.06) * (1 - sp)
    run = streaks(H, TW, int(5.12 * 42), 77, 0.1, 0.8) * np.exp(-(xs / 0.050) ** 2) * sstep(0.54, 0.40, y) * out
    c = mixc(c, RUST_PALE, np.clip(halo * 0.45 + run * 0.85, 0, 0.85)); c = mixc(c, RUST, np.clip(run * 0.4 * sstep(0.45, 0.33, y), 0, 1))
    r = lerp(r, 0.93, sp)
    ck = crack_map(H, TW, PPM, 0.55, 81, keep=0.22) * out
    h -= 0.0016 * ck; c = mixc(c, BLACK * 0.8, ck * 0.75)
    put("wall", h, c, r, ao)

    # ---- cap: s = 0 at the lower edge of the side, 0.11 side, 0.035 chamfer, 0.27 top, 0.035 chamfer
    H = ROW["cap"][1] - ROW["cap"][0]; h, c, r = concrete(H, TW, PPM, 111, bw=0, erode=0.48, voids=0.7)
    s = (H - np.arange(H)[:, None] - 0.5) / PPM; n1 = fbm(H, TW, 5.12 / 0.07, 0.49 / 0.07, 113, 5, 0.6)
    top = sstep(0.115, 0.15, s)
    for e in (0.1275, 0.4325):                                          # worn arrises
        d = np.abs(s - e); h -= 0.0016 * np.exp(-(d / 0.012) ** 2) * (0.7 + 0.6 * n1)
        ch = sstep(0.34, 0.60, fbm(H, TW, 5.12 / 0.10, 0.49 / 0.05, 117 + int(e * 100), 5, 0.6)) * sstep(0.036, 0.012, d)
        h -= ch * (0.0065 + 0.0025 * n1); c = mixc(c, PASTE * np.array([0.90, 0.86, 0.79], F32) * (1 + 0.08 * n1[..., None]), ch * 0.8)
        c *= (1 + 0.05 * np.exp(-(d / 0.010) ** 2))[..., None]
    c = mixc(c, SALT * 0.98, top * 0.22 * (0.7 + 0.3 * n1))
    lich = sstep(0.38, 0.62, fbm(H, TW, 5.12 / 0.12, 0.49 / 0.12, 121, 5, 0.65)) * top
    f1, f2, cid = worley(H, TW, 5.12 / 0.05, 0.49 / 0.05, 123)
    spot = sstep(0.46, 0.30, f1 + 0.10 * n1) * (cid > 0.80) * top
    c = mixc(c, rgb(122, 118, 98), lich * 0.45); c = mixc(c, rgb(178, 172, 140), spot * 0.45); h += 0.0006 * spot
    soot = sstep(0.1, 0.8, fbm(H, TW, 5.12 / 0.35, 0.49 / 0.12, 125, 5, 0.6)); c = mixc(c, BLACK * 1.1, soot * top * 0.46)
    dr = drip(H, TW, PPM, 11, 127, start=(0.49 - 0.125) * PPM, reach=0.20, sharp=0.15); c = mixc(c, BLACK, dr * 0.75 * (s < 0.13))
    splat = np.zeros((H, TW), F32); rr = rng(129)
    for k in range(3):                                                  # gulls sit here
        cx, cs = rr.random() * 5.12, 0.18 + rr.random() * 0.2; du = np.abs(u[None] - cx); du = np.minimum(du, 5.12 - du)
        splat = np.maximum(splat, sstep(0.030, 0.018, np.hypot(du, (s - cs) * 1.2) + 0.010 * n1))
    c = mixc(c, rgb(222, 220, 210), splat * 0.75); h += 0.0004 * splat
    ck = crack_map(H, TW, PPM, 0.8, 131, keep=0.30); h -= 0.0018 * ck; c = mixc(c, BLACK * 0.8, ck * 0.8)
    ao = cavity(h * PPM) * (1 - 0.25 * sstep(0.03, 0.0, s))
    put("cap", h, c, r, ao)

    # ---- kerb: s = 0 at the gutter, 0.20 face, 0.04 chamfer
    H = ROW["kerb"][1] - ROW["kerb"][0]; h, c, r = concrete(H, TW, PPM, 211, bw=0, erode=0.62, voids=0.8)
    s = (H - np.arange(H)[:, None] - 0.5) / PPM; n1 = fbm(H, TW, 5.12 / 0.08, 0.26 / 0.08, 213, 5, 0.6)
    d = np.abs(s - 0.21); h -= 0.0025 * np.exp(-(d / 0.016) ** 2) * (0.7 + 0.6 * n1)
    ch = sstep(0.20, 0.50, fbm(H, TW, 5.12 / 0.12, 0.26 / 0.06, 215, 5, 0.6)) * sstep(0.055, 0.015, d)
    h -= ch * (0.0085 + 0.003 * n1); c = mixc(c, PASTE * np.array([0.88, 0.83, 0.75], F32) * (1 + 0.1 * n1[..., None]), ch * 0.85)
    c = mixc(c, SANDC * 0.80, sstep(0.10, 0.0, s + 0.03 * n1) * 0.65); c = mixc(c, BLACK, sstep(0.030, 0.0, s) * 0.45)
    rub = sstep(0.36, 0.80, fbm(H, TW, 5.12 / 1.3, 0.26 / 0.075, 217, 4, 0.5)) * sstep(0.03, 0.07, s) * sstep(0.20, 0.14, s) * sstep(-0.25, 0.35, fbm(H, TW, 5.12 / 0.16, 0.26 / 0.02, 218, 4, 0.6))
    c = mixc(c, rgb(66, 62, 58), rub * 0.60); r = lerp(r, 0.70, rub * 0.7); h += 0.0003 * rub
    dr = drip(H, TW, PPM, 10, 219, reach=0.26, sharp=0.2); c = mixc(c, BLACK, dr * 0.30)
    ao = cavity(h * PPM) * (1 - 0.45 * sstep(0.045, 0.0, s))
    put("kerb", h, c, r, ao)

    # ---- post faces, lying on their side: u runs up the post (0 at the kerb), three flutes
    H = ROW["post"][1] - ROW["post"][0]
    h0, c0, r0 = concrete(H, POST_L * POSTS, PPM, 311, bw=0, erode=0.40)
    for k in range(POSTS):
        sl = slice(k * POST_L, (k + 1) * POST_L); h, c, r = h0[:, sl].copy(), c0[:, sl].copy(), r0[:, sl].copy()
        up = (np.arange(POST_L)[None] + 0.5) / PPM; w = ((np.arange(H)[:, None] + 0.5) / PPM - 0.205)
        n1 = fbm(H, POST_L, 9, 5, 313 + k, 5, 0.6); n2 = gn(H, POST_L, 26, 1.5, 331 + k)
        fl = np.zeros((H, POST_L), F32)
        for m in (-1, 0, 1):
            cy = m * 0.082; hw = 0.0265; e0, e1 = 0.115 + abs(m) * 0.0, 0.665 - abs(m) * 0.055     # stepped heads
            dd = np.maximum(np.abs(w - cy) - hw, np.maximum(e0 - up, up - e1)) + 0.0016 * n1
            fl = np.maximum(fl, sstep(0.0045, -0.0045, dd))
        h -= 0.015 * fl
        edge = np.minimum(0.205 - np.abs(w), 0.80 - up); b = 0.018; h -= np.clip(b - edge, 0, None) ** 2 / (2 * b) * 0.8
        ch = sstep(0.32, 0.58, fbm(H, POST_L, 13, 7, 341 + k, 5, 0.6)) * sstep(0.042, 0.010, edge); h -= ch * (0.007 + 0.003 * n1)
        c = mixc(c, PASTE * np.array([0.89, 0.84, 0.76], F32) * (1 + 0.1 * n1[..., None]), ch * 0.8)
        run = sstep(-0.1, 0.7, gn(H, POST_L, 1.6, 15, 351 + k) * 0.7 + 0.3 * n1) * sstep(0.10, 0.80, up)
        c = mixc(c, BLACK, run * (0.22 + 0.33 * fl)); c = mixc(c, BLACK, fl * 0.12)
        c = mixc(c, SALT, sstep(0.25, 0.8, n1) * 0.35 * (1 - fl)); c = mixc(c, SANDC * 0.85, sstep(0.10, 0.0, up + 0.03 * n1) * 0.5)
        ck = crack_map(H, POST_L, PPM, 0.35, 361 + k, keep=0.25); h -= 0.0015 * ck; c = mixc(c, BLACK * 0.8, ck * 0.7)
        if k == 2:                                                      # one post has let its steel go
            q = np.hypot((up - 0.36) / 0.14, (w + 0.15) / 0.045) + 0.32 * n1; sp = sstep(1.0, 0.88, q)
            h -= sp * (0.012 + 0.004 * n1); c = mixc(c, PASTE * np.array([0.84, 0.78, 0.69], F32) * (1 + 0.12 * n1[..., None]), sp * 0.9)
            bar = np.clip(1 - ((w + 0.152 + 0.002 * np.sin(up * 14)) / 0.0065) ** 2, 0, 1) * sp; h += np.sqrt(bar) * 0.009
            c = mixc(c, RUST * (1 + 0.2 * n2[..., None]), bar > 0.02)
            tr = np.exp(-((w + 0.150) / 0.036) ** 2) * sstep(0.44, 0.24, up) * (0.55 + 0.45 * n2)
            c = mixc(c, RUST_PALE, np.clip(tr + np.exp(-np.clip(q - 0.9, 0, None) ** 2 / 0.05) * (1 - sp) * 0.5, 0, 0.85))
        ao = cavity(h * PPM) * (1 - 0.25 * fl)
        put("post", h, c, r, ao, u0=sl.start)

    # ---- extras at the end of the post row: date plaque, scupper grate, armoured joint
    u0 = POST_L * POSTS; W = TW - u0; h, c, r = concrete(H, W, PPM, 411, erode=0.3); me = np.zeros((H, W), F32)
    yy = (np.arange(H)[:, None] + 0.5); xx = (np.arange(W)[None] + 0.5); n1 = fbm(H, W, 16, 6, 413, 5, 0.6)
    from PIL import ImageDraw, ImageFont                                # numerals drawn as strokes: square Deco figures
    S = 4; im = Image.new("L", (160 * S, H * S), 0); dr = ImageDraw.Draw(im)
    def seg(x0, y0, x1, y1): dr.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=255)
    X0, Y0, w_, g_, t = 17, 52, 27, 6, 6
    for i, ch_ in enumerate("1932"):
        a = X0 + i * (w_ + g_); b = Y0 + 62
        if ch_ == "1": seg(a + 11, Y0, a + 11 + t + 1, b); seg(a + 4, Y0, a + 12, Y0 + t)
        else:
            seg(a, Y0, a + w_, Y0 + t); seg(a, b - t, a + w_, b); seg(a + w_ - t, Y0, a + w_, b if ch_ != "2" else Y0 + 31)
            seg(a, Y0 + 28, a + w_, Y0 + 28 + t)
            if ch_ == "9": seg(a, Y0, a + t, Y0 + 31)
            if ch_ == "2": seg(a, Y0 + 28, a + t, b)
    seg(17, 40, 143, 42.5); seg(17, 124, 143, 126.5)
    num = np.asarray(im.resize((160, H), Image.LANCZOS), F32) / 255
    pan = np.zeros((H, W), F32); pan[:, :160] = num
    dd = np.maximum(np.abs(xx - 80) - 70, np.abs(yy - H / 2) - 70); rec = sstep(1.5, -1.5, dd + n1) * (xx < 160)
    h -= 0.012 * rec; h += 0.011 * blurw(pan, 0.7) * rec; c = mixc(c, BLACK * 1.2, rec * (1 - pan) * 0.30); c = mixc(c, SALT, pan * rec * 0.35)
    gx, gy = xx - 170, yy - 14                                          # scupper: cast iron, 112 x 48 px
    ing = (gx > 0) & (gx < 112) & (gy > 0) & (gy < 48); bars = (np.mod(gx - 6, 14) < 7) & (gy > 7) & (gy < 41) & (gx > 6) & (gx < 106)
    iron = rgb(92, 74, 60) * (1 + 0.25 * n1[..., None]); c = np.where(ing[..., None], iron, c); h = np.where(ing, 0.004 - 0.018 * bars, h)
    c = np.where((ing & bars)[..., None], rgb(38, 35, 32), c); r = np.where(ing, 0.72 + 0.1 * n1, r); me = np.where(ing & ~bars, 0.55, me)
    gy = yy - 76; inj = (xx > 168) & (gy > 0) & (gy < 80); v = gy / 80     # deck joint: two steel angles with a rubber seal between
    steel = rgb(132, 122, 112) * (1 + 0.16 * n1[..., None]); st = mixc(steel, RUST, sstep(-0.1, 0.6, fbm(H, W, 22, 9, 417, 4)) * 0.8)
    c = np.where(inj[..., None], st, c); seal = inj & (np.abs(v - 0.5) < 0.13); c = np.where(seal[..., None], rgb(40, 38, 37), c)
    h = np.where(inj, 0.0004 * n1, h); h = np.where(seal, -0.008 + 0.002 * n1, h); r = np.where(inj, 0.55 + 0.15 * n1, r); r = np.where(seal, 0.8, r)
    me = np.where(inj & ~seal, 0.65, me)
    put("post", h.astype(F32), c, r, cavity(h * PPM), u0=u0, metal=me)

    # ---- gutter: s = 0 at the asphalt, 0.75 at the kerb
    H = ROW["gutter"][1] - ROW["gutter"][0]; h, c, r = concrete(H, TW, PPM, 511, erode=0.62, voids=0.6, tone=PASTE * 0.93)
    s = (H - np.arange(H)[:, None] - 0.5) / PPM; n1 = fbm(H, TW, 5.12 / 0.22, 0.75 / 0.22, 513, 6, 0.62); n2 = fbm(H, TW, 5.12 / 0.9, 0.75 / 0.22, 515, 5, 0.6)
    broom = gn(H, TW, 5.12 / 0.012, 0.75 / 0.25, 517); h += 0.00035 * broom
    c = mixc(c, BLACK * 1.25, sstep(-0.3, 0.9, n2) * 0.34)
    tar = sstep(0.055, 0.0, s + 0.05 * n1) ; c = mixc(c, rgb(52, 50, 48), tar * 0.85); h += 0.002 * tar
    dust = sstep(0.42, 0.75, s + 0.10 * n2 + 0.06 * n1); c = mixc(c, SANDC * 0.90 * (1 + 0.05 * n1[..., None]), dust * 0.82)
    grit = blurw(rng(519).normal(size=(H, TW)), 0.7); h += dust * (0.0030 + 0.0022 * n1 + 0.0010 * grit); r = lerp(r, 0.96, dust)
    pe = pits(H, TW, 900, 0.8, 3.6, 521, 4.0, False, np.broadcast_to(0.12 + 0.88 * sstep(0.35, 0.72, s), (H, TW)))
    h += pe / PPM * 0.9; c = mixc(c, STONES[(np.arange(H * TW).reshape(H, TW) // 7919) % 6] * 0.95, np.clip(pe, 0, 1) * 0.7)
    ck = crack_map(H, TW, PPM, 0.9, 523, width=0.0018, keep=0.42); h -= 0.0030 * ck * (1 - dust); c = mixc(c, BLACK * 0.7, ck * 0.85 * (1 - 0.7 * dust))
    ao = cavity(h * PPM) * (1 - 0.40 * sstep(0.06, 0.0, 0.75 - s))
    put("gutter", h, c, r, ao)
    return Hm, C, R, A, M


def tile_concrete():
    """6 m of mass concrete: 0.2 m boards, a pour line every 3 m, long tide marks of run-off."""
    N = 1024; ppm = N / TILE_M; h, c, r = concrete(N, N, ppm, 611, bw=0.2, wrapv=True, erode=0.30, voids=0.5, grain=1.6)
    y = (np.arange(N)[:, None] + 0.5) / ppm; n1 = fbm(N, N, 14, 14, 613, 6, 0.6); n2 = fbm(N, N, 5, 5, 615, 5, 0.55)
    for k, yl in enumerate((0.35, 3.35)):                               # pour lines: honeycomb above, bleed below
        d = y - yl - 0.035 * gn(N, N, 7, 1, 617 + k); br = 0.25 + 0.75 * sstep(-0.35, 0.45, gn(N, N, 17, 2, 645 + k)); h -= 0.006 * br * np.exp(-(d / 0.014) ** 2); c = mixc(c, BLACK, br * np.exp(-(d / 0.022) ** 2) * 0.55)
        comb = np.exp(-(np.clip(-d, 0, None) / 0.10) ** 2) * (d < 0) * sstep(0.0, 0.6, n1); p = pits(N, N, 5200, 0.8, 2.6, 621 + k, 2.0, True, comb)
        h -= p / ppm * 0.6; c *= (1 - np.clip(p * 0.16, 0, 0.4))[..., None]
        ef = sstep(0.05, 0.75, gn(N, N, 26, 2, 625 + k) * 0.8 + 0.35 * n1) * np.where(d > 0, np.exp(-d / 0.55), 0); c = mixc(c, SALT, ef * 0.46)
        dk_ = sstep(0.1, 0.8, gn(N, N, 34, 2, 629 + k) * 0.8 + 0.3 * n1) * np.where(d > 0, np.exp(-d / 0.9), 0); c = mixc(c, BLACK, dk_ * 0.34)
        band = 0.045 * (1 if k else -1); c *= (1 + band * ((y > yl) if k == 0 else (y > yl)))[..., None] if k == 1 else 1.0
    st = np.maximum(streaks(N, N, 40, 633, 0.30, 1), streaks(N, N, 13, 634, 0.35, 1) * 0.8); c = mixc(c, BLACK, st * np.clip(0.42 + 0.30 * n2, 0, 0.75))
    c = mixc(c, SALT, sstep(0.35, 0.9, n2 + 0.4 * n1) * 0.35)
    ck = crack_map(N, N, ppm, 1.4, 637, keep=0.26, wrapv=True); h -= 0.002 * ck; c = mixc(c, BLACK * 0.8, ck * 0.55)
    for (a, b, s_) in ((1.32, 4.5, 0.10), (4.75, 1.65, 0.075)):         # two small spalls that bleed
        dx = (np.arange(N)[None] + 0.5) / ppm - a; q = np.hypot(dx, (y - b) * 0.8) / s_ + 0.35 * n1; sp = sstep(1.0, 0.85, q)
        h -= sp * 0.012; c = mixc(c, PASTE * 0.80, sp * 0.8); c = mixc(c, RUST, sp * sstep(0.02, 0.0, np.abs(dx + 0.01)))
        run = np.exp(-(dx / (s_ * 0.8)) ** 2) * np.where(y > b, np.exp(-(y - b) / 0.45), 0) * sstep(-0.4, 0.5, gn(N, N, 60, 3, 641)); c = mixc(c, RUST_PALE, np.clip(run * 0.8, 0, 0.75))
    return h, c, r, cavity(h * ppm, True)


def stage_tex():
    t = time.time(); h, c, r, ao, m = trim()
    n = normals(h * PPM)
    save_img(f"{OUT}/trim_a.webp", np.clip(c, 0.12, 0.94), 90); save_normal(f"{OUT}/trim_n.jpg", n, 89)
    orm = np.stack([ao, np.clip(r, 0.4, 1), m], -1).reshape(TH // 2, 2, TW // 2, 2, 3).mean((1, 3)); save_img(f"{OUT}/trim_o.jpg", orm, 86)
    np.save(f"{OUT}/trim_h.npy", h); log(f"trim {time.time() - t:.1f}s"); t = time.time()
    h, c, r, ao = tile_concrete(); n = normals(h * 1024 / TILE_M, True)
    save_img(f"{OUT}/tile_a.webp", np.clip(c, 0.12, 0.94), 84); save_normal(f"{OUT}/tile_n.jpg", n, 86)
    orm = np.stack([ao, np.clip(r, 0.4, 1), r * 0], -1).reshape(512, 2, 512, 2, 3).mean((1, 3)); save_img(f"{OUT}/tile_o.jpg", orm, 86)
    log(f"tile {time.time() - t:.1f}s"); log({f: os.path.getsize(f"{OUT}/{f}") // 1024 for f in sorted(os.listdir(OUT)) if f[:2] in ("tr", "ti")})


# =====================================================================================================================
#  bridge geometry (glTF frame: x across, y up, z along the deck)
# =====================================================================================================================
L, NB = 160.0, 23                                         # deck length, bays
BAY = L / NB; PANEL = BAY / 2; POST_W = PANEL - 9 * PITCH # 6.957 m between columns, 3.478 m between posts, 9 slots each
# The canyon that art/world cut is a V: the slopes stand 23 m below the deck at the towers and 31 m where the ribs land.  The arch is
# fitted to it (84 m between springings, 30 m rise).  BRIDGE_DEEP=1 gives the first design for a steep-sided canyon: 100 m wide,
# footings 48 m down; it needs ground at y = -46 .. -50 at z = 28 and z = 132.
DEEP = os.environ.get("BRIDGE_DEEP") == "1"; TB = 4 if DEEP else 5                     # bays from an abutment to a tower
P1, P2, ZC = TB * BAY, (NB - TB) * BAY, L / 2             # tower centres and mid span
XK, XW, XO = 4.80, 4.86, 5.06                             # kerb face (clear width 9.6 m), wall faces inside and outside
RIBX, RIBW = 3.10, 1.40                                   # arch rib centre line and width
HALF, YS, YCR = (50.0, -48.0, -2.15) if DEEP else (42.0, -32.0, -2.15)       # half span between springings, axis height there and at the crown
TOWERS = {0, 2 * TB, 46 - 2 * TB, 46}                      # panel lines that carry pylons
TRIM, TILE = 0, 1
T_WALL, T_CAP, T_KERB, T_POST, T_GUT, T_DECK, T_GIRD, T_COL, T_RIB, T_PIER, T_FOOT, T_JOINT, T_SLOT = range(1, 14)


def rowv(name, s_from_bottom):
    """v (up) of a trim strip at `s` metres above the strip's lower edge."""
    return 1 - (ROW[name][1] - s_from_bottom * PPM) / TH


def arch_y(z):
    return YCR - (YCR - YS) * ((z - ZC) / HALF) ** 2


def rib_depth(z):
    return 1.45 + 1.25 * (abs(z - ZC) / HALF) ** 1.6


def rib_top(z):
    d = 2 * (YCR - YS) * (z - ZC) / HALF ** 2             # vertical thickness of a member of slope d
    return arch_y(z) + rib_depth(z) / 2 * math.sqrt(1 + d * d)


def slot_outline(seg):
    a = np.linspace(0, math.pi, seg + 1); r = SLOT_W / 2
    return np.vstack([[(-r, SLOT_Y0), (r, SLOT_Y0)], np.stack([r * np.cos(a), SLOT_YS + r * np.sin(a)], 1)])     # ccw in (z, y)


def parapet(mb, R, lod=0):
    """Both parapets, kerbs, gutters, posts and pylons."""
    nsl = 9 if lod == 0 else 3; pit = 9 * PITCH / nsl; r = SLOT_W / 2; ext = 0.012
    near = slot_outline(5); far = np.array([(-r, SLOT_Y0), (r, SLOT_Y0), (r, SLOT_YS + 0.03), (0, SLOT_YS + r + 0.006), (-r, SLOT_YS + 0.03)])
    if lod:                                                             # three wide openings per panel keep the solid / void ratio
        w = pit * 0.25; near = far = np.array([(-w, SLOT_Y0), (w, SLOT_Y0), (w, 0.72), (-w, 0.72)])
    # the jamb skin between the eight points of the road-side rim and the five of the sea-side rim: ring indices per triangle
    rim = [(0, 1, "f1"), (0, "f1", "f0"), (1, 2, "f2"), (1, "f2", "f1"), (2, 3, "f2"), (3, 4, "f3"), (3, "f3", "f2"), (4, 5, "f3"), (5, 6, "f4"), (5, "f4", "f3"), (6, 7, "f4"), (7, 0, "f0"), (7, "f0", "f4")]
    rect = [(-ext, WALL_Y0), (9 * PITCH + ext, WALL_Y0), (9 * PITCH + ext, WALL_Y1), (-ext, WALL_Y1)]
    faces = [tessellate(rect, [o + ((k + 0.5) * pit, 0) for k in range(nsl)]) for o in (near, far)]
    faces = [(V, [list(map(int, t)) for t in T]) for V, T in faces]
    pylons = TOWERS
    for sg in (1, -1):
        for i in range(46):
            z0 = i * PANEL + POST_W / 2; feature = R.random() < 0.17
            k0 = int(R.integers(6, 14)) if feature else int(R.integers(0, 5)); mir = R.random() < 0.5
            for face, X in ((0, XW), (1, XO)):                          # road face, sea face
                mb.next(); kk = k0 if face == 0 else int(R.integers(0, 15)); PV, PT = faces[face]
                uz = (lambda z: (kk * PITCH + (9 * PITCH - z if mir else z)) / 5.12)
                V = np.stack([np.full(len(PV), sg * X), PV[:, 1], z0 + PV[:, 0]], 1)
                UV = np.stack([[uz(z) for z in PV[:, 0]], [rowv("wall", y - WALL_Y0) for y in PV[:, 1]]], 1)
                rev = (sg > 0) == (face == 1)
                mb.add(V, [t[::-1] if rev else t for t in PT], UV, TRIM, T_WALL)
                if face == 0 and lod == 0:
                    for k in range(nsl):                                # the jambs unfold into the slot area of the sheet
                        mb.next(); c = (k + 0.5) * pit; a, b = near + (c, 0), far + (c, 0); n = len(a)
                        inner = np.stack([c + (b[:, 0] - c) * 0.12, np.where(b[:, 1] < 0.3, b[:, 1] + 0.075, SLOT_YS + (b[:, 1] - SLOT_YS) * 0.15)], 1)
                        P = np.vstack([np.stack([np.full(n, sg * XW), a[:, 1], z0 + a[:, 0]], 1), np.stack([np.full(len(b), sg * XO), b[:, 1], z0 + b[:, 0]], 1)])
                        U = np.array([(uz(q[0]), rowv("wall", q[1] - WALL_Y0)) for q in np.vstack([a, inner])])
                        F = [[(int(q[1:]) + n) if isinstance(q, str) else q for q in t] for t in rim]
                        mb.add(P, [f[::-1] for f in F] if sg > 0 else F, U, TRIM, T_SLOT)
        # cap, kerb and gutter run through; stations at every post, plus one between for colour
        st = np.linspace(0, L, 47 if lod == 0 else 7)
        co, ko, go = R.random(3) * 5.12
        cap = np.array([(4.86, 0.79), (4.80, 0.79), (4.80, 0.875), (4.825, 0.90), (5.095, 0.90), (5.12, 0.875), (5.12, 0.79), (5.06, 0.79)])
        cs = [0.0, 0.0, 0.110, 0.145, 0.415, 0.450, None, None]
        wx, wy = R.random(2) * 40; jog = [(0.0055 * math.sin(z * 0.16 + wx) + 0.0035 * math.sin(z * 0.53 + wy) + R.normal(0, 0.0014), 0.006 * math.sin(z * 0.21 + wy) + R.normal(0, 0.0022)) for z in st]   # eighty years of settling
        def strip(pts, svals, row, off, tag, face, us=1.0):
            mb.next(); P = np.array(pts)
            loft(mb, [np.stack([sg * (P[:, 0] + jog[a][0]), P[:, 1] + jog[a][1], np.full(len(P), z)], 1) for a, z in enumerate(st)],
                 lambda a, b: ((st[a] * us + off) / 5.12, rowv(row, svals[b])), TRIM, False, tag=tag, face=(sg * face[0], face[1], 0))
        if lod:
            strip([(4.80, 0.79), (4.80, 0.897), (5.12, 0.897)], [0.012, 0.130, 0.450], "cap", co, T_CAP, (-1, 0)); strip([(5.12, 0.897), (5.12, 0.79)], [0.110, 0.012], "cap", co + 2.2, T_CAP, (1, 0))
        else:
            strip(cap[1:6], [0.012, 0.110, 0.145, 0.415, 0.450], "cap", co, T_CAP, (-1, 0)); strip(cap[5:7], [0.110, 0.012], "cap", co + 2.2, T_CAP, (1, 0))
            strip([cap[1], cap[0]], [0.0, 0.05], "kerb", co, T_CAP, (0, -1)); strip([cap[6], cap[7]], [0.0, 0.05], "kerb", co, T_CAP, (0, -1))
        strip([(XK, -0.06), (XK, 0.135), (XK + 0.035, 0.17), (XW + 0.004, 0.17)] if lod == 0 else [(XK, -0.06), (XK + 0.01, 0.17), (XW + 0.004, 0.17)], [0.004, 0.196, 0.240, 0.256] if lod == 0 else [0.004, 0.225, 0.256], "kerb", ko, T_KERB, (-1, 0))
        strip([(3.84, -0.06), (4.35, -0.06), (XK, -0.06)] if lod == 0 else [(3.84, -0.06), (XK, -0.06)], [0.0, 0.40, 0.748] if lod == 0 else [0.0, 0.748], "gutter", go, T_GUT, (0, 1), 0.78)
        mb.next(); loft(mb, [np.array([(sg * 0.0, -0.06, z), (sg * 3.84, -0.06, z)]) for z in np.linspace(0, L, 24 if lod == 0 else 2)],
                        lambda a, b: (a * L / (23 if lod == 0 else 1) / TILE_M, b * 3.84 / TILE_M), TILE, False, tag=T_GUT, face=(0, 1, 0))
        # posts
        for i in range(47):
            z = i * PANEL
            if i in pylons:
                pylon(mb, R, sg, z, lod, end=i in (0, 46)); continue
            k = 2 if R.random() < 0.10 else int(R.choice([0, 1, 3, 4]))
            post(mb, sg, z, k, R.random() < 0.5, lod)


def post(mb, sg, z, k, mir, lod, x0=4.785, x1=5.135, w=POST_W, y0=-0.06, y1=0.925, top=0.975, c=0.028):
    """Parapet post: fluted faces from the sheet, chamfered corners, a low pyramid on top."""
    mb.next(); hw = w / 2; xc = (x0 + x1) / 2
    vb, vt = 1 - (ROW["post"][1] - 6) / TH, 1 - (ROW["post"][0] + 6) / TH; vm = (vb + vt) / 2
    U = lambda y: (k * POST_L + 5 + (y - y0) / (y1 - y0) * (POST_L - 18)) / TW
    V = lambda t: vm + (vt - vb) * (t if not mir else -t)                # t = -0.5..0.5 across the face
    if lod:
        ring = [(x0, -hw), (x0, hw), (x1, hw), (x1, -hw)]; ts = [-0.5, 0.5, 0.36, -0.36]
        verts = np.array([(sg * a, y, z + b) for y in (y0, y1 + 0.03) for a, b in ring]); F, T = [[4, 5, 6, 7]], [[(U(y1), V(q)) for q in ts]]
        for a in range(4):
            b = (a + 1) % 4; F.append([a, b, 4 + b, 4 + a]); T.append([(U(y0), V(ts[a])), (U(y0), V(ts[b])), (U(y1), V(ts[b])), (U(y1), V(ts[a]))])
        fix(mb, verts, F, T, TRIM, T_POST, (sg * xc, 0.4, z)); return
    # ring order: road face, corner, side, corner, sea face, corner, side, corner; one continuous strip of UVs, so no splits
    ring = [(x0, -hw + c), (x0, hw - c), (x0 + c, hw), (x1 - c, hw), (x1, hw - c), (x1, -hw + c), (x1 - c, -hw), (x0 + c, -hw)]
    f = 0.5 - c / w; e = 0.5 - 0.004; ts = [-f, f, e, 0.34, f, -f, -e, -0.34]; q = 0.034
    R0 = np.array([(sg * a, y0, z + b) for a, b in ring]); R1 = np.array([(sg * a, y1, z + b) for a, b in ring])
    R2 = np.array([(sg * (xc + (a - xc) * (1 - q / (x1 - xc))), y1 + 0.025, z + b * (1 - q / hw)) for a, b in ring])
    verts = np.vstack([R0, R1, R2, [(sg * xc, top, z)]]); F, T = [], []
    pu = lambda p: ((p[2] + 1.3 * k) / 5.12, rowv("cap", 0.28 + (abs(p[0]) - xc) * 0.8))
    for j in range(8):
        a, b = j, (j + 1) % 8; ta, tb = ts[a], ts[b]
        F.append([a, b, 8 + b, 8 + a]); T.append([(U(y0), V(ta)), (U(y0), V(tb)), (U(y1), V(tb)), (U(y1), V(ta))])
        F.append([8 + a, 8 + b, 16 + b, 16 + a]); T.append([(U(y1), V(ta)), (U(y1), V(tb)), (U(y1) + 10 / TW, V(tb * 0.93)), (U(y1) + 10 / TW, V(ta * 0.93))])
        F.append([16 + a, 16 + b, 24]); T.append([pu(verts[16 + a]), pu(verts[16 + b]), pu(verts[24])])
    fix(mb, verts, F, T, TRIM, T_POST, (sg * xc, 0.4, z))


def fix(mb, verts, F, T, mat, tag, inside):
    """Add a convex-ish solid whose faces must look away from the point `inside`."""
    verts = np.asarray(verts, float); inside = np.asarray(inside, float)
    for f, t in zip(F, T):
        p = verts[f]; n = newell(p)
        if np.dot(n, p.mean(0) - inside) < 0:
            f.reverse(); t.reverse()
    mb.add(verts, F, T, mat, tag)


def stepped(mb, rects, mat_uv, mat, tag, c=0.03, cap=True):
    """Tower of chamfered rectangles: rects = [(y, x0, x1, z0, z1)], skinned from first to last."""
    mb.next(); rings, per = [], None
    for y, x0, x1, z0, z1 in rects:
        ring = np.array([(x0, z0 + c), (x0, z1 - c), (x0 + c, z1), (x1 - c, z1), (x1, z1 - c), (x1, z0 + c), (x1 - c, z0), (x0 + c, z0)])
        if per is None or True:
            per = perimeter(ring)
        rings.append(np.stack([ring[:, 0], np.full(8, y), ring[:, 1]], 1))
    d = np.concatenate([[0], np.cumsum([np.linalg.norm(rings[i + 1][0] - rings[i][0]) for i in range(len(rings) - 1)])])
    loft(mb, rings, lambda a, b: mat_uv(per[b], d[a], b), mat, True, cap0=False, cap1=cap, tag=tag, cap_uv=lambda w: mat_uv(w[2], w[0], 0))


def pylon(mb, R, sg, z, lod, end=False):
    """Tall Art Deco post at the piers and at both ends: a fluted shaft between two setbacks and a stepped crown."""
    hz = 0.46 if end else 0.62; x0, x1 = 4.76, (5.36 if end else 5.86); H = 1.42 if end else 1.62
    zc = z + (0.30 if z == 0 else -0.30 if z >= L - 0.01 else 0.0)
    a, b = sorted((sg * x0, sg * x1))
    off = R.random() * 5.12
    uv = lambda s, y, j: ((s + off) / 5.12, rowv("gutter", 0.03 + (y * 0.22) % 0.70))
    tu = lambda s, y, j: ((s * 1.0 + off) / TILE_M, y / TILE_M + 0.31)
    k = 0.07; base = -0.06 if end else -0.46
    rects = [(base, a - k * (sg < 0) * 0, b, zc - hz, zc + hz), (0.20, a, b, zc - hz, zc + hz), (0.25, a + 0.05, b - 0.05, zc - hz + 0.05, zc + hz - 0.05),
             (H - 0.36, a + 0.05, b - 0.05, zc - hz + 0.05, zc + hz - 0.05), (H - 0.31, a + 0.10, b - 0.10, zc - hz + 0.10, zc + hz - 0.10),
             (H - 0.15, a + 0.10, b - 0.10, zc - hz + 0.10, zc + hz - 0.10), (H - 0.11, a + 0.155, b - 0.155, zc - hz + 0.155, zc + hz - 0.155),
             (H, a + 0.155, b - 0.155, zc - hz + 0.155, zc + hz - 0.155)]
    if lod:
        rects = [rects[0], rects[3], rects[4], rects[7]]
    stepped(mb, rects, tu, TILE, T_POST, c=0.03 if lod == 0 else 0.02)
    if lod:
        return
    # fluted panels on the road face and on the faces that meet the traffic: post art, 1.35 times life size
    def panel(org, du, dv, w, h, uu, vv, n):
        P = np.array([org, org + du * w, org + du * w + dv * h, org + dv * h]); nn = np.cross(du, dv)
        t = [(uu[0], vv[0]), (uu[0], vv[1]), (uu[1], vv[1]), (uu[1], vv[0])]; f = [0, 1, 2, 3]
        if np.dot(nn, n) < 0:
            f.reverse(); t.reverse()
        mb.next(); mb.add(P + np.asarray(n) * 0.004, [f], [t], TRIM, T_POST)
    kk = int(R.choice([0, 1, 3, 4])); vb, vt = 1 - (ROW["post"][1] - 12) / TH, 1 - (ROW["post"][0] + 12) / TH
    uu = ((kk * POST_L + 28) / TW, (kk * POST_L + POST_L - 30) / TW); h = H - 0.36 - 0.27; w = min(2 * hz - 0.14, 0.62)
    panel(np.array([sg * (x0 + 0.05), 0.262, zc - w / 2]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), w, h, uu, (vb, vt), (-sg, 0, 0))
    wz = min(x1 - x0 - 0.16, 0.62); xc = (x0 + x1) / 2
    for s2 in (-1, 1):
        if end and ((s2 < 0) == (z == 0)):                              # the date faces the road that arrives
            u0 = POST_L * POSTS; pu = ((u0 + 6) / TW, (u0 + 154) / TW); pv = (1 - (ROW["post"][0] + 156) / TH, 1 - (ROW["post"][0] + 8) / TH); q = 0.40
            P = np.array([(sg * xc - q / 2, 0.50, 0), (sg * xc + q / 2, 0.50, 0), (sg * xc + q / 2, 0.50 + q, 0), (sg * xc - q / 2, 0.50 + q, 0)]); P[:, 2] = zc + s2 * (hz - 0.05 + 0.004)
            t = [(pu[0], pv[0]), (pu[1], pv[0]), (pu[1], pv[1]), (pu[0], pv[1])]; f = [0, 1, 2, 3]
            if s2 < 0:                                                  # seen from -z, x runs to the left
                t = [t[1], t[0], t[3], t[2]]; f = f[::-1]; t = t[::-1]
            mb.next(); mb.add(P, [f], [t], TRIM, T_POST)
        else:
            panel(np.array([sg * xc - wz / 2, 0.262, zc + s2 * (hz - 0.05)]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), wz, h, uu, (vb, vt), (0, 0, s2))


def deck(mb, R, lod=0):
    """Edge beam, soffit, girders with arched haunches, floor beams and corbels, all in the tile."""
    st = np.linspace(0, L, 47 if lod == 0 else 7)
    prof = np.array([(5.06, 0.17), (5.06, -0.02), (5.235, -0.045), (5.265, -0.08), (5.265, -0.40), (5.235, -0.43), (5.03, -0.43), (4.99, -0.36), (3.30, -0.34)])
    if lod:
        prof = prof[[0, 1, 3, 4, 6, 8]]
    for sg in (1, -1):
        s = perimeter(prof, False); ou = R.random() * 6
        mb.next(); jog = R.normal(0, 0.003, (len(st), 2))
        loft(mb, [np.stack([sg * (prof[:, 0] + jog[a, 0] * (prof[:, 0] > 5.1)), prof[:, 1] + jog[a, 1] * (prof[:, 1] < -0.3), np.full(len(prof), z)], 1) for a, z in enumerate(st)],
             lambda a, b: ((st[a] + ou) / TILE_M, 0.93 - s[b] / TILE_M), TILE, False, tag=T_DECK, face=(sg, 0, 0))
    mb.next(); loft(mb, [np.array([(-3.3, -0.34, z), (3.3, -0.34, z)]) for z in (st if lod == 0 else st[[0, -1]])], lambda a, b: (st[a if lod == 0 else a * -1] / TILE_M, b * 1.1), TILE, False, tag=T_DECK, face=(0, -1, 0))
    ns = 6 if lod == 0 else 2
    def soffit(z):
        t = (z / BAY) % 1.0
        return -1.02 - 0.62 * abs(2 * t - 1) ** 2.2
    for sg in (1, -1):
        ou = R.random() * 6; zs = np.array([b * BAY + BAY * q / ns for b in range(NB) for q in range(ns)] + [L])
        if lod:
            zs = np.array([b * BAY + BAY * q / 2 for b in range(NB) for q in range(2)] + [L])
        c = 0.05
        def ring(z):
            y = soffit(z)
            return np.array([(sg * 3.36, -0.33, z), (sg * 3.36, y + c, z), (sg * (3.36 - c), y, z), (sg * (2.84 + c), y, z), (sg * 2.84, y + c, z), (sg * 2.84, -0.33, z)]) if lod == 0 \
                else np.array([(sg * 3.36, -0.33, z), (sg * 3.36, y, z), (sg * 2.84, y, z), (sg * 2.84, -0.33, z)])
        rg = [ring(z) for z in zs]
        mb.next(); loft(mb, rg, lambda a, b: ((zs[a] + ou) / TILE_M, 0.62 + (rg[a][b][1] if b < (3 if lod == 0 else 2) else (-1.2 - 0.09 * b)) / TILE_M), TILE, False, tag=T_GIRD, face=(sg, 0, 0))
    def beam(z, w, y_end, y_mid, n, x=2.86, top=-0.33, tag=T_GIRD):
        """Transverse beam with an arched soffit between the girders or towers."""
        xs = np.linspace(-x, x, n + 1); yb = y_end + (y_mid - y_end) * (1 - np.abs(xs / x) ** 2.4); ou = R.random() * 6; mb.next()
        rg = [np.array([(a, top, z - w / 2), (a, b, z - w / 2), (a, b, z + w / 2), (a, top, z + w / 2)]) for a, b in zip(xs, yb)]
        loft(mb, rg, lambda a, b: ((xs[a] + ou) / TILE_M, 0.55 + ((rg[a][b][1] if b != 2 else rg[a][1][1] - w)) / TILE_M), TILE, False, tag=tag, face=(0, 0, -1))
    for i in range(1, 46):
        z = i * PANEL
        if lod == 0 and i % 2 == 1:
            beam(z, 0.30, -0.95, -0.95, 1)
        elif i % 2 == 0 and i not in TOWERS:
            beam(z, 0.52, -1.62, -1.10, 6 if lod == 0 else 1)
    beam.fn = beam
    # corbels under the overhang, one below every post
    for sg in (1, -1):
        for i in range(47):
            if i in TOWERS or (lod and i % 2):
                continue
            z = i * PANEL; w = 0.34; n = 4 if lod == 0 else 1; t = np.linspace(0, 1, n + 1); big = i % 2 == 0
            x = 3.35 + 1.64 * t; y = -0.47 - (0.95 if big else 0.62) * (1 - t) ** 2.0 - 0.02; ou = R.random() * 6
            if lod:
                y = np.array([-1.2, -0.50])
            mb.next(); rg = [np.array([(sg * a, -0.35, z - w / 2), (sg * a, b, z - w / 2), (sg * a, b, z + w / 2), (sg * a, -0.35, z + w / 2)]) for a, b in zip(x, y)]
            loft(mb, rg, lambda a, b: ((x[a] + ou) / TILE_M, 0.5 + (rg[a][b][1] if b != 2 else rg[a][1][1] - w) / TILE_M), TILE, False, tag=T_DECK, face=(0, 0, -1))
            mb.add(rg[-1], [[0, 1, 2, 3] if sg < 0 else [3, 2, 1, 0]], [[(q[2] / TILE_M, q[1] / TILE_M) for q in (rg[-1] if sg < 0 else rg[-1][::-1])]], TILE, T_DECK)
    return beam


def column(mb, R, x, z, yb, yt, lod, wx=0.62, wz=0.74, foot=False):
    c = 0.07; ys = [yb]
    if lod == 0:
        ys += [yb + 0.55] if yt - yb > 2.6 else []
        n = int((yt - 1.0 - ys[-1]) // 6.5); ys += list(np.linspace(ys[-1], yt - 0.95, n + 2)[1:-1]) if n > 0 else []
        if yt - 0.95 > ys[-1] + 0.05:
            ys.append(yt - 0.95)
        prof = [(y, 0) for y in ys] + [(yt - 0.42, 0.10), (yt + 0.02, 0.34)]
    else:
        prof = [(yb, 0), (yt - 0.8, 0), (yt, 0.30)]
    ou = R.random() * 6; ov = R.random() * 0.08; mb.next(); rings, pers = [], []
    for y, g in prof:
        p = chamfer_rect(wx, wz + 2 * g, c) if lod == 0 else np.array([(-wx / 2, -wz / 2 - g), (wx / 2, -wz / 2 - g), (wx / 2, wz / 2 + g), (-wx / 2, wz / 2 + g)])
        rings.append(np.stack([x + p[:, 0], np.full(len(p), y), z + p[:, 1]], 1)); pers.append(perimeter(chamfer_rect(wx, wz, c) if lod == 0 else p))
    loft(mb, rings, lambda a, b: ((pers[0][b] + ou) / TILE_M, prof[a][0] / TILE_M + ov), TILE, True, tag=T_COL)


def strut(mb, R, z, y, w, d, x, n, lod, tag=T_COL):
    """Cross strut between columns or ribs, haunched at both ends."""
    xs = np.linspace(-x, x, n + 1); q = np.abs(xs / x) ** 3; yt = y + d / 2 + 0.35 * d * q; yb = y - d / 2 - 0.55 * d * q; ou = R.random() * 6; mb.next()
    rg = [np.array([(a, t, z - w / 2), (a, b, z - w / 2), (a, b, z + w / 2), (a, t, z + w / 2)]) for a, t, b in zip(xs, yt, yb)]
    per = np.array([0, d, d + w, 2 * d + w, 2 * d + 2 * w])
    loft(mb, rg, lambda a, b: ((xs[a] + ou) / TILE_M, 0.4 - per[b] / TILE_M), TILE, True, tag=tag)


def arch(mb, R, lod=0):
    n = 44 if lod == 0 else 14; zs = ZC + (HALF + 1.6) * np.sin(np.linspace(-1, 1, n + 1) * math.pi / 2 * 0.86) / math.sin(math.pi / 2 * 0.86); c = 0.10
    ax = np.stack([zs, [arch_y(z) for z in zs]], 1); s = perimeter(ax, False)
    for sg in (1, -1):
        rings = []
        for z, y in ax:
            d = 2 * (YCR - YS) * (z - ZC) / HALF ** 2; t = np.array([1, -d]) / math.hypot(1, d); nrm = np.array([-t[1], t[0]])     # up and out of the arch
            D = rib_depth(z) / 2; W = RIBW / 2
            if lod == 0:                                                # outer side bottom to top, extrados, inner side, intrados
                pr = [(W, -D + c), (W, 0.0), (W, D - c), (W - c, D), (-W + c, D), (-W, D - c), (-W, 0.0), (-W, -D + c), (-W + c, -D), (W - c, -D)]
            else:
                pr = [(W, -D), (W, D), (-W, D), (-W, -D)]
            rings.append(np.array([(sg * (RIBX + a), y + nrm[1] * b, z + nrm[0] * b) for a, b in pr]))
        ou = R.random() * 6
        def uv(a, b):                                                   # both flanks keep v pointing up; the seam hides on the soffit
            D = rib_depth(ax[a][0]) / 2; k = len(rings[0]); hi = 0.86
            if lod:
                return ((s[a] + ou) / TILE_M, [hi - 2 * D / TILE_M, hi, hi + RIBW / TILE_M, hi + (RIBW + 2 * D) / TILE_M, hi - (2 * D + RIBW) / TILE_M][b])
            h = [hi - (2 * D - c) / TILE_M, hi - D / TILE_M, hi - c / TILE_M, hi + 0.004, hi + RIBW / TILE_M, hi + (RIBW + c) / TILE_M,
                 hi + (RIBW + D) / TILE_M, hi + (RIBW + 2 * D - c) / TILE_M, hi + (RIBW + 2 * D) / TILE_M, hi - (2 * D + 0.05) / TILE_M, hi - (2 * D - c) / TILE_M]
            return ((s[a] + ou) / TILE_M, h[b])
        mb.next(); loft(mb, rings, uv, TILE, True, tag=T_RIB)
    # spandrel columns and struts: column lines sit between the 15 bays of the arch
    for i in range(TB + 1, NB - TB):
        z = i * BAY; top = rib_top(z); t = (z / BAY) % 1; under = -1.62
        if under - top > 0.35:
            for sg in (1, -1):
                column(mb, R, sg * RIBX, z, top - 0.75, under, lod)
            hgt = under - top
            for y in ([top + hgt * 0.5] if 13 < hgt < 24 else [top + hgt / 3, top + hgt * 2 / 3] if hgt >= 24 else []):
                strut(mb, R, z, y, 0.46, 0.62, RIBX - 0.30, 4 if lod == 0 else 1, lod)
        if DEEP or TB + 1 < i < NB - TB - 1:                            # the outermost would stand against the block
            strut(mb, R, z, arch_y(z), 0.75, 0.9 if hgt_ok(z) else 0.7, RIBX - RIBW / 2 + 0.02, 4 if lod == 0 else 1, lod, T_RIB)
    # solid spandrel at the crown
    for sg in (1, -1):
        zz = np.linspace(ZC - 1.62 * BAY, ZC + 1.62 * BAY, 9 if lod == 0 else 3); ou = R.random() * 6
        for xx, f in ((RIBX + 0.21, sg), (RIBX - 0.21, -sg)):
            mb.next(); rg = [np.array([(sg * xx, arch_y(z) + 0.2, z), (sg * xx, -0.9, z)]) for z in zz]
            loft(mb, rg, lambda a, b: ((zz[a] + ou) / TILE_M, 0.55 + rg[a][b][1] / TILE_M), TILE, False, tag=T_GIRD, face=(f, 0, 0))


def hgt_ok(z):
    return abs(z - ZC) > 20


def piers(mb, R, beam, lod=0):
    """Two pairs of towers: chamfered shafts with a fluted pilaster on the outside, growing in three weathered setbacks."""
    if DEEP:
        steps = [(-0.45, 0), (-3.2, 0), (-8.8, 0), (-9.7, 1), (-15.5, 1), (-20.8, 1), (-21.9, 2), (-28.0, 2), (-34.6, 2), (-35.9, 3), (-42.0, 3), (-49.0, 3), (-66.0, 3)]; far = (0, 2, 3, 5, 6, 8, 9, 12)
        portals = ((-0.35, -5.6, -2.6, 1.9), (-19.4, -23.2, -21.1, 1.7), (-33.6, -37.6, -35.4, 1.9)); blocks = ((-6.9, 6.9, -2.9, 6.4, -47.2, -68.0), (-6.3, 6.3, -2.4, 4.4, -44.6, -47.4)); bents = ((1, -40, (-9.0,)), (2, -50, (-10.0, -20.0)), (3, -64, (-10.0, -20.0, -30.0)))
    else:
        steps = [(-0.45, 0), (-3.2, 0), (-7.3, 0), (-8.15, 1), (-14.2, 1), (-15.2, 2), (-21.0, 2), (-22.1, 3), (-27.0, 3), (-34.0, 3)]; far = (0, 2, 3, 4, 5, 6, 7, 9)
        portals = ((-0.35, -5.2, -2.5, 1.9), (-13.6, -17.3, -15.2, 1.8)); blocks = ((-8.5, 8.5, -3.9, 6.3, -25.3, -46.0), (-8.1, 8.1, -3.5, 3.9, -23.6, -25.6)); bents = ((1, -9, ()), (2, -13, ()), (3, -19, (-6.2,)), (4, -27, (-6.2, -12.4)))
    if lod:
        steps = [steps[i] for i in far]
    c = 0.12
    for zp in (P1, P2):
        for sg in (1, -1):
            rings, per = [], []
            for y, k in steps:
                xi, xo, zh, p, e = 2.35 - 0.05 * k, 5.22 + 0.46 * k, 1.45 + 0.52 * k, 0.86 + 0.14 * k, 0.46 + 0.20 * k
                if lod == 0:
                    g = 0.27 + 0.03 * k; a = (2 * p - 3 * g) / 4; X = xo + e; dp = 0.15; b = 0.05
                    pts = [(xi, zh - c), (xi, -zh + c), (xi + c, -zh), (xo - c, -zh), (xo, -zh + c), (xo, -p), (X - b, -p), (X, -p + b)]
                    for m in range(3):
                        q = -p + a + m * (a + g); pts += [(X, q), (X - dp, q + 0.05), (X - dp, q + g - 0.05), (X, q + g)]
                    pts += [(X, p - b), (X - b, p), (xo, p), (xo, zh - c), (xo - c, zh), (xi + c, zh)]
                else:
                    X = xo + e; pts = [(xi, zh), (xi, -zh), (xo, -zh), (xo, -p), (X, -p), (X, p), (xo, p), (xo, zh)]
                pts = np.array(pts); per.append(perimeter(pts)); rings.append(np.stack([sg * pts[:, 0], np.full(len(pts), y), zp + pts[:, 1]], 1))
            ou = R.random() * 6; mb.next()
            loft(mb, rings, lambda a, b: ((per[a][b] - per[a][len(per[a]) // 2] + ou) / TILE_M, steps[a][0] / TILE_M + 0.07), TILE, True, tag=T_PIER)
        # portal beams between the towers, each with an arched soffit
        for y1, y2, y3, w in portals:
            n = 8 if lod == 0 else 2; x = 2.42; xs = np.linspace(-x, x, n + 1); yb = y2 + (y3 - y2) * np.sqrt(np.clip(1 - (xs / x) ** 2, 0, 1)); ou = R.random() * 6
            rg = [np.array([(a, y1, zp - w / 2), (a, b, zp - w / 2), (a, b, zp + w / 2), (a, y1, zp + w / 2)]) for a, b in zip(xs, yb)]
            mb.next(); loft(mb, rg, lambda a, b: ((xs[a] + ou) / TILE_M, (rg[a][b % 4][1] if b % 4 != 2 else rg[a][1][1] - w) / TILE_M + (0 if b < 4 else w / TILE_M)), TILE, y1 < -1, tag=T_PIER, face=(0, 0, -1))
        # thrust block the arch springs from
        d = 1 if zp == P1 else -1
        for x0, x1, z0, z1, ya, yb in blocks:
            lo, hi = sorted((zp + d * z0, zp + d * z1)); mb.next(); b = 0.35
            pts = [(x0 + b, lo), (x1 - b, lo), (x1, lo + b), (x1, hi - b), (x1 - b, hi), (x0 + b, hi), (x0, hi - b), (x0, lo + b)]; pr = perimeter(np.array(pts))
            rg = [np.array([(a * (1 - i_), y, q) if False else (a - np.sign(a) * i_, y, q + (i_ if q < (lo + hi) / 2 else -i_)) for a, q in pts]) for y, i_ in ((yb, 0), (ya - 0.3, 0), (ya, 0.3))]
            ys = [yb, ya - 0.3, ya]; loft(mb, rg, lambda a, b_: (pr[b_] / TILE_M, ys[a] / TILE_M), TILE, True, cap1=True, tag=T_FOOT)
        if not DEEP:                                                    # skewbacks: pads square to the ribs, half sunk into the block
            for sg in (1, -1):
                rg, sl = [], [0.0]
                for q, g in ((37.55, -0.13), (37.67, 0.0), (40.9, 0.0)):
                    z = ZC - d * q; k = 2 * (YCR - YS) * (z - ZC) / HALF ** 2; t = np.array([1, -k]) / math.hypot(1, k); m = np.array([-t[1], t[0]]); W, D = RIBW / 2 + 0.34 + g, rib_depth(z) / 2 + 0.42 + g; b = 0.10 if lod == 0 else 0
                    pr = [(W, -D + b), (W, D - b), (W - b, D), (-W + b, D), (-W, D - b), (-W, -D + b), (-W + b, -D), (W - b, -D)] if lod == 0 else [(W, -D), (W, D), (-W, D), (-W, -D)]
                    rg.append(np.array([(sg * (RIBX + a), arch_y(z) + m[1] * h, z + m[0] * h) for a, h in pr])); sl.append(q)
                rg = rg if lod == 0 else rg[1:]; pp = perimeter(rg[-1]); ou = R.random() * 6; mb.next(); loft(mb, rg, lambda a, b_: ((pp[b_] + ou) / TILE_M, 0.3 + a * (0.13 if a < 2 and lod == 0 else 3.6) / TILE_M), TILE, True, cap0=True, tag=T_FOOT)
    # approach bents: pairs of columns that run on into the hillside
    for b_, yb, ys in bents:
        for z in (b_ * BAY, (NB - b_) * BAY):
            for sg in (1, -1):
                column(mb, R, sg * RIBX, z, yb, -1.62, lod, 0.72, 0.82)
            for y in ys:
                strut(mb, R, z, y, 0.5, 0.66, RIBX - 0.34, 4 if lod == 0 else 1, lod)
    # abutments
    for z0, z1 in ((-2.6, 0.75), (L - 0.75, L + 2.6)):
        mb.next(); pts = [(-5.28, z0), (5.28, z0), (5.28, z1), (-5.28, z1)]; pr = perimeter(np.array(pts)); ys = [-18, -6, -0.43 if True else 0]
        loft(mb, [np.array([(a, y, q) for a, q in pts]) for y in ys], lambda a, b: (pr[b] / TILE_M, ys[a] / TILE_M), TILE, True, cap1=True, tag=T_FOOT)


def joints(mb, R):
    """Armoured expansion joints across the roadway (tops at y = +0.008) and scupper grates in the kerb."""
    u0 = POST_L * POSTS; row = ROW["post"][0]
    va, vb = 1 - (row + 156) / TH, 1 - (row + 77) / TH; ua, ub = (u0 + 169) / TW, (TW - 1) / TW
    for z in (0.16, P1, P2, L - 0.16):
        w = 0.13; n = 8; xs = np.linspace(-4.795, 4.795, n + 1); mb.next()
        for k in range(n):
            a, b = xs[k], xs[k + 1]; y = 0.008
            P = np.array([(a, y, z - w), (b, y, z - w), (b, y, z + w), (a, y, z + w), (a, -0.06, z - w - 0.02), (b, -0.06, z - w - 0.02), (b, -0.06, z + w + 0.02), (a, -0.06, z + w + 0.02)])
            q = (ua, ub) if k % 2 else (ub, ua)
            F = [[3, 2, 1, 0], [4, 0, 1, 5][::-1], [3, 7, 6, 2][::-1]]
            T = [[(q[0], vb), (q[1], vb), (q[1], va), (q[0], va)], [(q[0], va), (q[0], va + 0.006), (q[1], va + 0.006), (q[1], va)][::-1], [(q[0], vb - 0.006), (q[0], vb), (q[1], vb), (q[1], vb - 0.006)][::-1]]
            fix(mb, P, F, T, TRIM, T_JOINT, (0.5 * (a + b), -0.4, z))
    gu, gv = ((u0 + 170) / TW, (u0 + 282) / TW), (1 - (row + 62) / TH, 1 - (row + 14) / TH)
    for sg in (1, -1):
        for b in range(NB):
            z = (b + 0.25) * BAY + 0.0; w, y0, y1, X = 0.17, -0.045, 0.095, XK - 0.006
            P = np.array([(sg * X, y0, z - w), (sg * X, y0, z + w), (sg * X, y1, z + w), (sg * X, y1, z - w)]); f = [0, 1, 2, 3]
            t = [(gu[0], gv[0]), (gu[1], gv[0]), (gu[1], gv[1]), (gu[0], gv[1])]
            if newell(P)[0] * -sg < 0:
                f.reverse(); t.reverse()
            mb.next(); mb.add(P, [f], [t], TRIM, T_JOINT)


# ---------------------------------------------------------------- vertex colours
def vertex_ao(obj, rays=40, dist=9.0, seed=5, others=()):
    """Cosine-weighted sky visibility per vertex by ray casting against the mesh (and `others`), 0..1."""
    from mathutils.bvhtree import BVHTree
    me = obj.data; me.calc_loop_triangles()
    V = verts_of(obj).astype(float); T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
    for o in others:
        o.data.calc_loop_triangles(); t = np.empty(len(o.data.loop_triangles) * 3, np.int32); o.data.loop_triangles.foreach_get("vertices", t)
        T = np.vstack([T, t.reshape(-1, 3) + len(V)]); V = np.vstack([V, verts_of(o)])
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    N = normals_of(obj).astype(float); n = len(me.vertices); r = rng(seed)
    a = (np.arange(rays) + 0.5) / rays; ph = np.arange(rays) * 2.399963; z = np.sqrt(1 - a); s = np.sqrt(a)
    loc = np.stack([s * np.cos(ph), s * np.sin(ph), z], 1)
    out = np.ones(n); cast = bvh.ray_cast
    for i in range(n):
        nn = N[i]; t = np.array([1.0, 0, 0]) if abs(nn[0]) < 0.7 else np.array([0, 1.0, 0]); t = np.cross(nn, t); t /= np.linalg.norm(t); b = np.cross(nn, t)
        w = r.random() * 6.283; c, d = math.cos(w), math.sin(w)
        D = loc[:, :1] * (t * c + b * d) + loc[:, 1:2] * (b * c - t * d) + loc[:, 2:] * nn; o = Vector(V[i] + nn * 0.02); hit = 0.0; back = 0
        for k in range(rays):
            _, hn, _, ds = cast(o, Vector(D[k]), dist)
            if ds is not None:
                hit += 1 - (ds / dist) ** 1.5 * 0.9
                if hn is not None and D[k] @ np.array(hn) > 0:
                    back += 1
        out[i] = -1.0 if back > rays * 0.5 else 1 - hit / rays           # -1: buried in another solid
    bad = out < 0
    if bad.any():                                                       # buried vertices borrow from the ones they are joined to
        e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e); e = e.reshape(-1, 2)
        for _ in range(3):
            acc = np.zeros(n); cnt = np.zeros(n)
            for x, y in ((0, 1), (1, 0)):
                ok = out[e[:, y]] >= 0; np.add.at(acc, e[ok, x], out[e[ok, y]]); np.add.at(cnt, e[ok, x], 1)
            f = (out < 0) & (cnt > 0); out[f] = acc[f] / cnt[f] * 0.55
        out[out < 0] = 0.4
    return out


def bridge_colors(obj, mb):
    V = verts_of(obj).astype(float); x, y, z = V[:, 0], V[:, 2], -V[:, 1]; tag = mb.tags(); N = normals_of(obj)
    ny = N[:, 2]; ao = vertex_ao(obj); P = np.stack([x, y, z], 1)
    near = np.isin(tag, (T_WALL, T_SLOT, T_CAP, T_KERB, T_POST, T_GUT, T_JOINT))
    ao = np.where(near, 0.35 + 0.65 * ao, ao)                           # the sheet carries its own small-scale occlusion
    ao = np.where(tag == T_GUT, np.maximum(ao, 0.72), ao)
    big = fbm3(P * (0.11, 0.05, 0.11), 4, seed=3); run = fbm3(P * (0.9, 0.06, 0.9), 4, seed=9); fine = fbm3(P * (0.5, 0.35, 0.5), 3, seed=21)
    st = 0.10 + 0.22 * big + 0.42 * np.clip(run + 0.12, 0, 1)
    d_joint = np.min(np.stack([np.abs(z - q) for q in (0, P1, P2, L)]), 0); bay = np.abs(((z / BAY - 0.25) % 1 + 0.5) % 1 - 0.5) * BAY
    leak = np.exp(-(bay / 0.55) ** 2) * np.clip(1 + (y + 0.05) / 2.2, 0, 1)
    fascia = (tag == T_DECK) & (np.abs(x) > 5.0); st = np.where(fascia, st + 0.34 * leak + 0.22 * np.clip(run + 0.3, 0, 1) + 0.12, st)
    st = np.where(tag == T_GIRD, st + 0.25 * leak + 0.10, st)
    st = np.where(tag == T_RIB, st + 0.42 * np.clip(ny, 0, 1) + 0.16 * np.clip(run + 0.2, 0, 1), st)      # rain sits on the extrados
    top_of = np.clip(1 + (y + 0.4) / 9.0, 0, 1)
    st = np.where(np.isin(tag, (T_PIER, T_COL)), st + 0.34 * top_of * np.clip(run + 0.45, 0, 1) + 0.30 * np.clip(ny, 0, 1), st)
    st = np.where(tag == T_PIER, st + 0.18 * np.exp(-d_joint / 1.5) * np.clip(run + 0.6, 0, 1), st)
    wet = np.clip(((-41.0 if DEEP else -22.5) - y) / (9.0 if DEEP else 8.0), 0, 1); st = np.where(y < (-38 if DEEP else -22.5), st + 0.45 * wet, st)      # splash and soil near the ground
    para = np.isin(tag, (T_WALL, T_SLOT, T_CAP, T_KERB, T_POST)); st = np.where(para, 0.10 + 0.55 * np.clip(big * 0.8 + run * 0.7 + 0.10, 0, 1) + 0.22 * leak * (y < 0.25), st)
    st = np.where(tag == T_GUT, 0.10 + 0.5 * np.clip(big + 0.4 * run, 0, 1), st); st = np.where(tag == T_JOINT, 0.12, st)
    sea = np.clip(-x / 5.0, -1, 1) * 0.5 + 0.5                           # the weather side is x < 0 when the deck runs south
    salt = np.clip(0.10 + 0.45 * np.clip(fine + 0.25 * big, -0.2, 1) + 0.12 * sea, 0, 1) * np.clip(1 - st, 0, 1)
    return np.stack([np.clip(st, 0, 1), np.clip(salt, 0, 1), np.clip(ao, 0.04, 1), np.ones(len(x))], 1)


def bridge_mesh(lod):
    R = rng(77); mb = MB()
    parapet(mb, R, lod); a = mb.ntris(); beam = deck(mb, R, lod); b = mb.ntris(); arch(mb, R, lod); c = mb.ntris(); piers(mb, R, beam, lod); d = mb.ntris()
    if lod == 0:
        joints(mb, R)
    log(f"LOD{lod}: parapet {a}  deck {b - a}  arch {c - b}  piers {d - c}  joints {mb.ntris() - d}  total {mb.ntris()}")
    return mb


def split_report(o, mb):
    """Vertices after the exporter splits them at UV seams and hard edges, per part, to see where the bytes go."""
    me = o.data; n = len(me.loops); vi = np.empty(n, np.int32); me.loops.foreach_get("vertex_index", vi)
    nr = np.empty(n * 3, F32); me.corner_normals.foreach_get("vector", nr); uv = np.empty(n * 2, F32); me.uv_layers[0].data.foreach_get("uv", uv)
    k = np.unique(np.column_stack([vi, np.round(nr.reshape(-1, 3) * 500), np.round(uv.reshape(-1, 2) * 8192)]).astype(np.int64), axis=0)[:, 0]
    t = mb.tags()[k]; names = "- wall cap kerb post gutter deck girder column rib pier foot joint slot".split()
    log("split verts", {names[i]: int((t == i).sum()) for i in range(1, 14)}, "total", len(k))


def stage_build(ao=True):
    reset(); t = time.time()
    ex = {"dk_ao": 1, "dk_stain": 1}; trim_m = material("bridge_trim", f"{OUT}/trim_a.webp", f"{OUT}/trim_n.jpg", f"{OUT}/trim_o.jpg", extra=ex)
    tile_m = material("bridge_concrete", f"{OUT}/tile_a.webp", f"{OUT}/tile_n.jpg", f"{OUT}/tile_o.jpg", extra=ex)
    objs = []
    for lod in (0, 1):
        mb = bridge_mesh(lod); o = mb.to_object(f"bridge_LOD{lod}", [trim_m, tile_m], soft=lambda a, b, t: (t == T_SLOT))
        col = bridge_colors(o, mb) if ao else np.ones((len(o.data.vertices), 4)) * (0, 0, 1, 1)
        split_report(o, mb); set_colors_from_vertex(o.data, col); objs.append(o); log(f"LOD{lod}: {tris(o)} tris, {len(o.data.vertices)} welded verts, {time.time() - t:.1f}s")
    export_glb("bridge.glb", objs); save_blend("bridge.blend")


# =====================================================================================================================
#  previews of an exported GLB (used by all landmark scripts)
# =====================================================================================================================
def load_glb(path, keep=None):
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if keep is not None and o.type == "MESH" and not keep(o.name):
            o.hide_render = True; o.hide_set(True)
    return new


def base_texture(nt):
    """The sRGB image node of an imported material (the importer multiplies COLOR_0 in after it)."""
    return next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n.image.colorspace_settings.name == "sRGB"), None)


def ignore_vertex_colour():
    """COLOR_0 is data (sway, occlusion), but Blender's importer multiplies it into the base colour: wire the image straight in."""
    for m in bpy.data.materials:
        if m.node_tree is None:
            continue
        t, b = base_texture(m.node_tree), next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if t is not None and b is not None:
            m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])


def color_layer_preview(prefix="bridge_", stain=(0.36, 0.32, 0.27), salt=(0.62, 0.58, 0.51)):
    """What the engine is asked to do with COLOR_0 on the bridge: darken by R, bleach by G, occlude ambient light by B."""
    for m in bpy.data.materials:
        if not m.name.startswith(prefix) or m.node_tree is None or base_texture(m.node_tree) is None:
            continue
        nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); src = base_texture(nt).outputs[0]
        at = nt.nodes.new("ShaderNodeVertexColor"); at.layer_name = "Color"; sp = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(at.outputs[0], sp.inputs[0])
        def mix(a, colr, fac, mode):
            n = nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode; nt.links.new(fac, n.inputs[0]); nt.links.new(a, n.inputs[6]); n.inputs[7].default_value = (*colr, 1); return n.outputs[2]
        k = nt.nodes.new("ShaderNodeMath"); k.operation = "MULTIPLY"; k.inputs[1].default_value = 0.5; nt.links.new(sp.outputs[1], k.inputs[0])
        nt.links.new(mix(mix(src, stain, sp.outputs[0], "MULTIPLY"), salt, k.outputs[0], "MIX"), b.inputs["Base Color"])


def only_ao(channel="Blue"):
    """Preview of one channel of COLOR_0 as plain grey light."""
    for m in bpy.data.materials:
        if m.node_tree is None or not any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes):
            continue
        nt = m.node_tree; o = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); at = nt.nodes.new("ShaderNodeVertexColor"); at.layer_name = "Color"; sp = nt.nodes.new("ShaderNodeSeparateColor"); em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(at.outputs[0], sp.inputs[0]); nt.links.new(sp.outputs[channel], em.inputs[0]); nt.links.new(em.outputs[0], o.inputs["Surface"])


def shot(path, cam, look, lens=32, res=(960, 540), samples=16, engine="CYCLES", dof=None):
    """One frame from a camera in the glTF frame."""
    s = bpy.context.scene; c = bpy.data.objects.get("dk_cam")
    if c is None:
        c = bpy.data.objects.new("dk_cam", bpy.data.cameras.new("dk_cam")); link(c)
    s.camera = c; c.data.lens = lens; c.data.clip_start = 0.05; c.data.clip_end = 9000
    g = lambda p: Vector((p[0], -p[2], p[1])); c.location = g(cam); c.rotation_euler = (g(look) - g(cam)).to_track_quat("-Z", "Y").to_euler()
    s.render.engine = engine
    if engine == "CYCLES":
        s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 4; s.cycles.use_adaptive_sampling = True; s.cycles.adaptive_threshold = 0.05
    else:
        s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.color_type = "TEXTURE"
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.image_settings.file_format = "PNG"; s.render.filepath = path
    t = time.time(); bpy.ops.render.render(write_still=True); log(f"{os.path.basename(path)} {time.time() - t:.1f}s")


def light(sun_az=-72, elev=11.5, ground=False):
    golden_hour(ground=ground, sun_azimuth=sun_az, sun_elevation=elev)


BRIDGE_VIEWS = {                       # camera, target, lens: rider's height unless it is a view of the whole
    "ride": ((-1.7, 1.35, 34), (-1.2, 0.75, 60), 26), "ride_back": ((-1.7, 1.35, 120), (-1.0, 0.8, 90), 26),
    "rail": ((-3.0, 1.05, 60), (-4.95, 0.42, 62.2), 30), "rail_sun": ((2.7, 1.15, 60), (4.95, 0.42, 62.4), 30),
    "pylon": ((-1.9, 1.35, P1 - 4.2), (-5.0, 0.7, P1), 34), "entry": ((-0.6, 1.35, -9.0), (-0.9, 0.9, 6), 28),
    "card": ((-118, 10, -34), (6, -20, 78), 38), "card_back": ((95, 12, -40), (0, -18, 78), 34), "low": ((-46, -40, 58), (2, -10, 74), 24),
    "side": ((-210, -14, 80), (0, -24, 80), 42), "under": ((-9, -9.0, 22), (3, -14, 62), 26)}


def bridge_context():
    """Stand-ins for what the engine draws around the bridge: asphalt, canyon and sea."""
    asphalt = material("dk_asphalt", color=(0.105, 0.10, 0.094), rough=0.55); line = material("dk_line", color=(0.62, 0.36, 0.06), rough=0.6)
    white = material("dk_white", color=(0.62, 0.58, 0.50), rough=0.6); hill = material("dk_hill", color=(0.27, 0.20, 0.115), rough=0.95); sea = material("dk_sea", color=(0.02, 0.05, 0.07), rough=0.12)
    def quad(x0, x1, z0, z1, y, m, name):
        o = mesh_from_arrays(name, [(x0, -z0, y), (x1, -z0, y), (x1, -z1, y), (x0, -z1, y)], [[3, 2, 1, 0]], smooth=False); set_material(o, m)
        if o.data.polygons[0].normal.z < 0:
            o.data.flip_normals()
    quad(-3.9, 3.9, -60, 220, 0.0, asphalt, "road")
    for x in (-0.12, 0.12):
        quad(x - 0.05, x + 0.05, -60, 220, 0.004, line, "line")
    for x in (-3.65, 3.65):
        quad(x - 0.05, x + 0.05, -60, 220, 0.004, white, "edge")
    n = 170; gx = np.linspace(-190, 150, n); gz = np.linspace(-130, 300, n); X, Z = np.meshgrid(gx, gz); p = np.stack([X.ravel(), Z.ravel(), X.ravel() * 0], 1)
    f = fbm3(p * 0.018, 5, seed=4).reshape(n, n); f2 = fbm3(p * 0.09, 4, seed=8).reshape(n, n); q = np.abs(Z - 80 - 7 * f) / 82.0
    Y = -0.6 - 58 * np.clip(1.12 - q ** 2.6 * 1.12, 0, 1) + 3.0 * f2 * np.clip(1.6 - q, 0, 1) + 22 * np.clip((X - 30) / 100, 0, 1.4) * np.clip(q - 0.6, 0, 1) - 55 * np.clip((-X - 45 - 18 * f) / 70, 0, 1.3) * np.clip(q - 0.2, 0, 1)
    flat = (np.abs(X) < 9) & ((Z < 0) | (Z > 160)); Y = np.where(flat, -0.35, Y)
    idx = np.arange(n * n).reshape(n, n); F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    o = mesh_from_arrays("hill", np.stack([X.ravel(), -Z.ravel(), Y.ravel()], 1), F); set_material(o, hill)
    if o.data.polygons[0].normal.z < 0:
        o.data.flip_normals()
    quad(-6000, 400, -3000, 3000, -54.0, sea, "sea")


WORLD_VIEWS = {                        # the same bridge on the land that art/world built; y = "g+2" stands on the ground there
    "w_card": ((-40, "g+6", -44), (0, -8, 100), 35), "w_sea": ((-150, -34, 40), (0, -22, 84), 40), "w_low": ((-44, "g+2", 62), (2, -12, 88), 22), "w_foot": ((-24, "g+4", 66), (-3, -30, 36), 28),
    "w_inland": ((85, "g+10", 170), (0, -14, 70), 34), "w_rim": ((-26, "g+3", 6), (-3, -14, 60), 26)}


def world_frame():
    """Height sampler of the finished near world, in the frame of the bridge."""
    import json
    t = json.load(open(os.path.join(ROOT, "public/assets/world/track.json"))); w = json.load(open(os.path.join(ROOT, "public/assets/world/world.json"))); b = t["bridge"]
    if os.environ.get("BRIDGE_AT"):                                     # the place the height map on disk was cut for, if the road has moved since
        b = dict(zip(("x", "y", "z", "yaw", "pitch"), map(float, os.environ["BRIDGE_AT"].split(","))))
    H = np.asarray(Image.open(os.path.join(ROOT, "public/assets/world/height.png"))).astype(float) / 65535 * (w["near"]["max"] - w["near"]["min"]) + w["near"]["min"]
    cy, sy, cp, sp = math.cos(b["yaw"]), math.sin(b["yaw"]), math.cos(-b["pitch"]), math.sin(-b["pitch"]); O = np.array([b["x"], b["y"], b["z"]])
    A = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])             # local -> world

    def ground(X, Z):
        """height above the deck plane of the land at local x, z (two rounds, because the frame leans with the grade)"""
        Y = np.zeros_like(X, float)
        for _ in range(3):
            P = np.stack([X, Y, Z], -1) @ A.T + O; h = ndi.map_coordinates(H, [(P[..., 2].ravel() + 2048) / 2 - 0.5, (P[..., 0].ravel() + 2048) / 2 - 0.5], order=1, mode="nearest").reshape(X.shape); Y = Y + (h - P[..., 1])
        return Y
    return ground, A, O


def world_context():
    ground, A, O = world_frame(); asphalt = material("dk_asphalt", color=(0.105, 0.10, 0.094), rough=0.55); land = material("dk_land", color=(0.3, 0.2, 0.1), rough=0.95); sea = material("dk_sea", color=(0.02, 0.05, 0.07), rough=0.12)
    ax = lambda a, b, c, m: np.unique(np.concatenate([np.linspace(a, b, m), np.linspace(b, c, 90), np.linspace(c, -a if False else 420, m)])); gx, gz = ax(-420, -80, 80, 60), ax(-300, -10, 170, 50); X, Z = np.meshgrid(gx, gz); Y = ground(X, Z); n, m = X.shape
    idx = np.arange(n * m).reshape(n, m); F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4); o = mesh_from_arrays("land", np.stack([X.ravel(), -Z.ravel(), Y.ravel()], 1), F); set_material(o, land)
    if o.data.polygons[0].normal.z < 0:
        o.data.flip_normals()
    nt = land.node_tree; b = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED"); g = nt.nodes.new("ShaderNodeNewGeometry"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.25; nz.inputs["Detail"].default_value = 8; ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = 0.5; rp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(g.outputs["Position"], nz.inputs["Vector"]); nt.links.new(g.outputs["Normal"], sp.inputs[0]); nt.links.new(nz.outputs[0], ad.inputs[0]); nt.links.new(sp.outputs[2], ad.inputs[2]); nt.links.new(ad.outputs[0], rp.inputs[0]); nt.links.new(rp.outputs[0], b.inputs["Base Color"]); rp.color_ramp.elements[0].position = 0.80; rp.color_ramp.elements[0].color = (0.17, 0.125, 0.085, 1); rp.color_ramp.elements[1].position = 1.0; rp.color_ramp.elements[1].color = (0.36, 0.245, 0.105, 1)
    for z0, z1 in ((-60, 0), (0, L), (L, 220)):
        q = mesh_from_arrays("road", [(-3.9, -z0, 0), (3.9, -z0, 0), (3.9, -z1, 0), (-3.9, -z1, 0)], [[0, 1, 2, 3]], smooth=False); set_material(q, asphalt)
        if q.data.polygons[0].normal.z < 0:
            q.data.flip_normals()
    W_ = (np.array([(-6000, 0, -6000), (2000, 0, -6000), (2000, 0, 6000), (-6000, 0, 6000)], float) + (O[0], 0, O[2]) - O) @ A; q = mesh_from_arrays("sea", [(a, -c, b_) for a, b_, c in W_], [[0, 1, 2, 3]], smooth=False); set_material(q, sea)
    if q.data.polygons[0].normal.z < 0:
        q.data.flip_normals()
    return ground


def stage_world(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "720x405").split("x"))), lod=int(os.environ.get("LODN", "0"))):
    reset(); load_glb(os.path.join(MODELS, "bridge.glb"), lambda n: n.endswith(f"LOD{lod}")); color_layer_preview(); light(sun_az=float(os.environ.get("SUN", "-37"))); ground = world_context()
    for v in views:
        c, l, f = WORLD_VIEWS[v]; c = list(c)
        if isinstance(c[1], str):
            c[1] = float(ground(np.array([float(c[0])]), np.array([float(c[2])]))[0]) + float(c[1][1:])
        shot(f"{WORK}/bridge_{v}{'' if lod == 0 else '_lod1'}{os.environ.get('TAG', '')}.png", c, l, f, res, engine=engine)


def stage_shot(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "720x405").split("x"))), lod=0, path=None):
    reset(); load_glb(path or os.path.join(MODELS, "bridge.glb"), lambda n: n.endswith(f"LOD{lod}")); (only_ao if os.environ.get("AO") else color_layer_preview)(); light(); bridge_context()
    for v in views:
        c, l, f = BRIDGE_VIEWS[v]; shot(f"{WORK}/bridge_{v}{'' if lod == 0 else '_lod1'}{'_wb' if engine != 'CYCLES' else ''}{os.environ.get('TAG', '')}.png", c, l, f, res, engine=engine)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("tex", "all"):
        stage_tex()
    if cmd in ("build", "all"):
        stage_build()
    if cmd == "fast":
        stage_build(ao=False)
    if cmd == "shot":
        stage_shot(sys.argv[2:] or list(BRIDGE_VIEWS))
    if cmd == "shape":
        stage_shot(sys.argv[2:] or list(BRIDGE_VIEWS), "BLENDER_WORKBENCH")
    if cmd == "lod1":
        stage_shot(sys.argv[2:] or ["card", "side"], lod=1)
    if cmd == "world":
        stage_world(sys.argv[2:] or list(WORLD_VIEWS))
