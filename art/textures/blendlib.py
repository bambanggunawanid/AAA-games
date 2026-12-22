"""Blender side of the surface textures: fast meshes from numpy, wrapped scattering, straight-down orthographic passes."""
from texlib import *
from packing import pack_discs
import dk
from dk import bpy
from mathutils import Vector


def fast_mesh(name, verts, faces, uvs=None, attrs=None, smooth=False, coll=None):
    """verts (n,3); faces (m,3) or (m,4).  uvs per vertex (n,2).  attrs: {name: (n,3|4) or (n,) float per vertex}."""
    v = np.asarray(verts, np.float32); f = np.asarray(faces, np.int32); k = f.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, k, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, np.float32)[f.ravel()].ravel())
    for key, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        if a.ndim == 1:
            me.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", a)
        else:
            if a.shape[1] == 3:
                a = np.concatenate([a, np.ones((len(a), 1), np.float32)], 1)
            me.attributes.new(key, "FLOAT_COLOR", "POINT").data.foreach_set("color", a.ravel())
    return dk.link(bpy.data.objects.new(name, me), coll)


def grid_mesh(name, h, px, uv0=(0.0, 0.0), uv1=(1.0, 1.0), smooth=False):
    """Height field (top-down rows) as real geometry centred on the origin, image up = +Y."""
    n, m = h.shape
    x = (np.arange(m) + 0.5) * px - m * px / 2; y = n * px / 2 - (np.arange(n) + 0.5) * px
    X, Y = np.meshgrid(x, y)
    v = np.stack([X.ravel(), Y.ravel(), h.ravel()], 1)
    i = np.arange(n * m).reshape(n, m)
    f = np.stack([i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(), i[:-1, :-1].ravel()], 1)
    U, V = np.meshgrid(uv0[0] + (np.arange(m) + 0.5) / m * (uv1[0] - uv0[0]), uv1[1] - (np.arange(n) + 0.5) / n * (uv1[1] - uv0[1]))
    return fast_mesh(name, v, f, np.stack([U.ravel(), V.ravel()], 1), smooth=smooth)


def read_exr(path):
    """-> top-down float array H x W x 4"""
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1].copy()


# ---------------------------------------------------------------- wrapped scattering
def sample_wrap(img, x, y, tile):
    """Bilinear lookup of a periodic map (top-down rows) at metres x (right), y (up)."""
    n, m = img.shape[:2]
    fx = np.asarray(x) / tile * m - 0.5; fy = (1 - np.asarray(y) / tile) * n - 0.5
    x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int); ax = fx - x0; ay = fy - y0
    if img.ndim == 3:
        ax = ax[..., None]; ay = ay[..., None]
    g = lambda j, i: img[np.mod(j, n), np.mod(i, m)]
    return (g(y0, x0) * (1 - ax) + g(y0, x0 + 1) * ax) * (1 - ay) + (g(y0 + 1, x0) * (1 - ax) + g(y0 + 1, x0 + 1) * ax) * ay


def wrap_copies(verts, tile, margin=0.004):
    """verts (n, k, 3): n little objects of k vertices.  -> (which, shift) so that every object that pokes over an edge also
    comes in on the other side."""
    lo = verts[..., :2].min(1); hi = verts[..., :2].max(1)
    which = []; shift = []
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            d = np.array([sx * tile, sy * tile], np.float32)
            ok = np.all((hi + d > -margin) & (lo + d < tile + margin), axis=1)
            i = np.nonzero(ok)[0]; which.append(i); shift.append(np.broadcast_to(d, (len(i), 2)))
    return np.concatenate(which), np.concatenate(shift)


def scatter_mesh(name, verts, faces, tile, col, rgh, smooth=True):
    """One mesh from n objects that share a topology.  verts (n,k,3), faces (f,4) or (f,3), col (n,k,3), rgh (n,k)."""
    w, sh = wrap_copies(verts, tile)
    v = verts[w].astype(np.float32).copy(); v[..., 0] += sh[:, None, 0]; v[..., 1] += sh[:, None, 1]
    k = verts.shape[1]
    f = (faces[None] + (np.arange(len(w)) * k)[:, None, None]).reshape(-1, faces.shape[1])
    o = fast_mesh(name, v.reshape(-1, 3), f, attrs={"col": col[w].reshape(-1, 3), "rgh": np.broadcast_to(rgh, verts.shape[:2])[w].reshape(-1)}, smooth=smooth)
    if len(f) > 150000:
        log(f"{name}: {len(verts)} objects, {len(w)} with wrap copies, {len(f) * (faces.shape[1] - 2) / 1e6:.2f} M triangles")
    return o


def ribbon_faces(p, across=3):
    """Quads of a strip with p rings of `across` vertices."""
    q = []
    for i in range(p - 1):
        for a in range(across - 1):
            b = i * across + a
            q.append((b, b + 1, b + across + 1, b + across))
    return np.array(q, np.int32)


def ribbon_verts(path, width, roll=0.0, ridge=0.35):
    """path (n,p,3), width (n,p).  Three vertices per ring: edge, raised rib, edge.  roll turns the blade about its axis."""
    t = np.gradient(path, axis=1); t /= np.linalg.norm(t, axis=2, keepdims=True) + 1e-9
    up = np.zeros_like(t); up[..., 2] = 1
    side = np.cross(t, up); side /= np.linalg.norm(side, axis=2, keepdims=True) + 1e-9
    nrm = np.cross(side, t)
    r = np.broadcast_to(np.asarray(roll, float), width.shape)[..., None]
    s2 = side * np.cos(r) + nrm * np.sin(r); n2 = -side * np.sin(r) + nrm * np.cos(r)
    w = width[..., None] * 0.5
    out = np.stack([path - s2 * w, path + n2 * w * 2 * ridge, path + s2 * w], 2)
    return out.reshape(path.shape[0], -1, 3)


# ---------------------------------------------------------------- orthographic passes
def attr_material(shade=False):
    """Colour and roughness from vertex attributes.  shade=False: emission for the passes, True: lit, for previews."""
    m = bpy.data.materials.new("attr"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "col"; a.name = "col"
    r = nt.nodes.new("ShaderNodeAttribute"); r.attribute_name = "rgh"; r.name = "rgh"
    if shade:
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"]); nt.links.new(r.outputs["Fac"], b.inputs["Roughness"])
        nt.links.new(b.outputs[0], out.inputs[0])
        return m
    e = nt.nodes.new("ShaderNodeEmission"); e.name = "emit"; nt.links.new(e.outputs[0], out.inputs[0])
    g = nt.nodes.new("ShaderNodeNewGeometry")
    v = nt.nodes.new("ShaderNodeVectorMath"); v.operation = "MULTIPLY_ADD"; v.name = "nrm"
    v.inputs[1].default_value = (0.5, 0.5, 0.5); v.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(g.outputs["Normal"], v.inputs[0])
    s = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Position"], s.inputs[0])
    mz = nt.nodes.new("ShaderNodeMath"); mz.operation = "ADD"; mz.inputs[1].default_value = 1.0; nt.links.new(s.outputs["Z"], mz.inputs[0])
    c = nt.nodes.new("ShaderNodeCombineXYZ"); c.name = "geo"
    nt.links.new(mz.outputs[0], c.inputs[0]); nt.links.new(r.outputs["Fac"], c.inputs[1])
    return m


def ortho_passes(tile, size, mat, samples=4, top=2.0):
    """Straight-down render of [0, tile]^2 -> dict(color, normal, height, rough), top-down arrays of size x size."""
    s = bpy.context.scene
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False
    s.cycles.max_bounces = 0; s.cycles.pixel_filter_type = "BOX"; s.cycles.filter_width = 1.0
    s.render.use_persistent_data = True; s.render.resolution_x = s.render.resolution_y = size; s.render.resolution_percentage = 100
    s.render.film_transparent = False
    if s.world.node_tree is None:
        s.world.use_nodes = True
    for n in s.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            n.inputs[0].default_value = (0, 0, 0, 1); n.inputs[1].default_value = 0
    c = bpy.data.objects.new("ortho", bpy.data.cameras.new("ortho")); dk.link(c); s.camera = c
    c.data.type = "ORTHO"; c.data.ortho_scale = tile; c.data.clip_start = 0.01; c.data.clip_end = top + 2
    c.location = (tile / 2, tile / 2, top)
    s.render.image_settings.file_format = "OPEN_EXR"; s.render.image_settings.color_depth = "32"; s.render.image_settings.color_mode = "RGB"
    nt = mat.node_tree; e = nt.nodes["emit"]; res = {}
    for key, node, sock in (("color", "col", "Color"), ("normal", "nrm", "Vector"), ("geo", "geo", "Vector")):
        nt.links.new(nt.nodes[node].outputs[sock], e.inputs["Color"])
        p = os.path.join(WORK, f"_pass_{os.getpid()}_{key}.exr"); s.render.filepath = p
        t0 = time.time(); bpy.ops.render.render(write_still=True)
        res[key] = read_exr(p)[..., :3]; os.remove(p)
        log(f"pass {key} {time.time() - t0:.1f}s")
    s.render.use_persistent_data = False
    bpy.data.objects.remove(c)
    n = res["normal"] * 2 - 1
    return dict(color=res["color"], normal=n, height=res["geo"][..., 0] - 1.0, rough=res["geo"][..., 1])


def lit_preview(path, tile, views, res=(640, 400), samples=16, lens=35, camh=0.55, exposure=1.2, look=1.4, start=0.25):
    """The scattered geometry itself in golden-hour light, seen from low down: the reference the flat tile has to match."""
    s = bpy.context.scene
    dk.golden_hour(ground=False, sun_azimuth=0, sun_elevation=11.5)
    m = attr_material(shade=True)
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            dk.set_material(o, m)
    s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.max_bounces = 4; s.cycles.use_denoising = True
    s.render.resolution_x, s.render.resolution_y = res; s.render.image_settings.file_format = "PNG"; s.render.image_settings.color_depth = "8"
    s.view_settings.exposure = exposure
    c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); dk.link(c); s.camera = c; c.data.lens = lens; c.data.clip_start = 0.01
    c.location = (tile / 2, start, camh); d = Vector((tile / 2, start + look, 0)) - Vector(c.location)
    c.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    shots = []
    for az, lab in views:
        bpy.data.objects["dk_sun"].rotation_euler[2] = math.radians(180 - az)
        p = os.path.join(WORK, f"_lit_{os.getpid()}.png"); s.render.filepath = p
        t0 = time.time(); bpy.ops.render.render(write_still=True); log(f"lit {lab} {time.time() - t0:.1f}s")
        shots.append(Image.open(p).convert("RGB").copy()); os.remove(p)
    from look import sheet
    return sheet(shots, 2, path, [l for _, l in views])


def finish_ground(name, tile, P, size, mean8, hrange, flat_wave, keep=0.12, relief=0.35, smax=1.2, rough_widen=0.25, quality=82, nq=80,
                  levels=64, sat=1.0, contrast=1.0, hkeep=0.15):
    """Passes -> texture set.  Normal = averaged surface normals plus part of the height gradient between overlapping pieces."""
    f = P["height"].shape[0] // size
    c = down(P["color"], f); h = down(P["height"], f); r = down(P["rough"], f)
    n = down(P["normal"], f); L = np.linalg.norm(n, axis=2)
    nz = np.maximum(n[..., 2], 0.15)
    sx, su = -n[..., 0] / nz, -n[..., 1] / nz
    px = tile / size
    hx, hu = slopes(ndi.gaussian_filter(h, 0.6, mode="wrap"), px)
    sx, su = soft_limit(sx + relief * hx, su + relief * hu, smax)
    # what a texel cannot show of the finer slopes goes into roughness
    k = np.clip((1 - L) / np.maximum(L, 0.2), 0, 0.6)
    R = np.clip(r ** 4 + rough_widen * k, 0, 1) ** 0.25
    c = flatten_color(np.maximum(c, 1e-4), flat_wave, tile, keep)
    if contrast != 1.0:
        g = np.maximum(blur(lum(c), 0.10 / px), 1e-4); c = c * ((np.maximum(lum(c), 1e-4) / g) ** (contrast - 1))[..., None]
    if sat != 1.0:
        g = lum(c)[..., None]; c = np.maximum(g + (c - g) * sat, 1e-4)
    c = match_mean(tame(c, tile), mean8)
    R = np.clip(highpass_gain(R, flat_wave, tile, 0.2), 0.3, 0.98)
    h = highpass_gain(h, flat_wave * 1.6, tile, hkeep)
    np.savez(os.path.join(WORK, f"{name}_out.npz"), c=c.astype(np.float16), h=h, sx=sx, su=su, R=R)
    return save_set(name, tile, c, h, sx, su, R, hrange, quality=quality, levels=levels, nq=nq)


# ---------------------------------------------------------------- little solids
def _hull(p):
    """Convex hull with outward triangles and unused points dropped."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(p); t = h.simplices.copy(); c = p[h.vertices].mean(0)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    flip = (n * (p[t].mean(1) - c)).sum(1) < 0
    t[flip] = t[flip][:, ::-1]
    used = np.unique(t); m = np.full(len(p), -1); m[used] = np.arange(len(used))
    return p[used], m[t]


def stone_variant(rng, faces=12, chamfer=0.16, flat=0.62, long=1.35, jitter=0.30, spread=(0.70, 1.0)):
    """Broken stone of unit size (longest side about 1), thin axis up: a block bounded by `faces` planes, edges worn back by
    `chamfer`.  Few faces and a wide spread give crushed rock, many faces and a narrow spread a pebble."""
    from scipy.spatial import HalfspaceIntersection
    i = np.arange(faces) + 0.5
    ph = np.arccos(1 - 2 * i / faces); th = np.pi * (1 + 5 ** 0.5) * i + rng.uniform(0, 6.28)
    n = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
    q = rng.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q                     # random turn, so no axis shows
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    n = n @ R.T + rng.normal(0, jitter, (faces, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    hs = HalfspaceIntersection(np.c_[n, -rng.uniform(*spread, faces)], np.zeros(3))
    V = hs.intersections; inc = hs.dual_facets
    if chamfer:
        cen = [V[[k for k, f in enumerate(inc) if p in f]].mean(0) if any(p in f for f in inc) else None for p in range(faces)]
        P = np.array([V[k] * (1 - chamfer * rng.uniform(0.6, 1.4)) + cen[p] * chamfer for k, f in enumerate(inc) for p in f])
    else:
        P = V
    v, t = _hull(P + rng.normal(0, 1e-4, P.shape))
    v = v * np.array([long, 1.0, flat * rng.uniform(0.85, 1.2)])
    v = v - (v.max(0) + v.min(0)) / 2
    return (v / np.ptp(v[:, :2], axis=0).max()).astype(np.float32), t.astype(np.int32)


def place(v, xyz, size, yaw, tilt, squash=None):
    """n copies of one variant: v (k,3) -> (n,k,3)."""
    n = len(xyz); s = np.asarray(size, float)[:, None, None]
    p = np.broadcast_to(v, (n,) + v.shape) * s
    if squash is not None:
        p = p * squash[:, None, :]
    ax = np.random.default_rng(len(xyz)).uniform(0, 2 * np.pi, n)          # tilt about a random horizontal axis
    a, b = np.cos(tilt)[:, None], np.sin(tilt)[:, None]
    u = np.stack([np.cos(ax), np.sin(ax), np.zeros(n)], 1)[:, None, :]
    p = p * a[..., None] + np.cross(np.broadcast_to(u, p.shape), p) * b[..., None] + u * (p * u).sum(2, keepdims=True) * (1 - a[..., None])
    c, d = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    q = np.stack([p[..., 0] * c - p[..., 1] * d, p[..., 0] * d + p[..., 1] * c, p[..., 2]], -1)
    return (q + np.asarray(xyz)[:, None, :]).astype(np.float32)


def split_faces(v, t):
    """Every triangle gets its own corners, so facets stay crisp and can carry their own colour."""
    return v[t].reshape(-1, 3), np.arange(len(t) * 3, dtype=np.int32).reshape(-1, 3)


def ground_mesh(name, h, tile, col, rgh, mat):
    """Wrapped height field (top-down n x n) as a mesh over [0, tile]^2 with one extra row and column so it closes."""
    n = h.shape[0]; e = lambda a: np.concatenate([np.concatenate([a, a[:, :1]], 1), np.concatenate([a, a[:, :1]], 1)[:1]], 0)
    H, C, R = e(h), e(col), e(np.broadcast_to(rgh, h.shape))
    x = (np.arange(n + 1) + 0.5) / n * tile; y = tile - (np.arange(n + 1) + 0.5) / n * tile
    X, Y = np.meshgrid(x, y)
    i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    f = np.stack([i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(), i[:-1, :-1].ravel()], 1)
    V = np.stack([X.ravel(), Y.ravel(), H.ravel()], 1); C = C.reshape(-1, 3); R = R.ravel()
    # second copy half a cell strip on the left and top closes the last half texel
    objs = []
    for dx, dy in ((0, 0), (-tile, 0), (0, tile), (-tile, tile)):
        if (dx, dy) == (0, 0):
            vv, ff = V, f
        else:
            keep = np.all((V[f][..., 0] + dx > -0.02) & (V[f][..., 1] + dy < tile + 0.02), axis=1)
            ff = f[keep]; vv = V
            u = np.unique(ff); m = np.full(len(V), -1); m[u] = np.arange(len(u)); ff = m[ff]
            o = fast_mesh(name + "_e", V[u] + np.array([dx, dy, 0]), ff, attrs={"col": C[u], "rgh": R[u]}, smooth=True)
            dk.set_material(o, mat); objs.append(o)
            continue
        o = fast_mesh(name, vv, ff, attrs={"col": C, "rgh": R}, smooth=True)
        dk.set_material(o, mat); objs.append(o)
    return objs


# ---------------------------------------------------------------- tubes and leaves
def tube_faces(p, k):
    q = []
    for i in range(p - 1):
        for a in range(k):
            b = (a + 1) % k
            q.append((i * k + a, i * k + b, (i + 1) * k + b, (i + 1) * k + a))
    return np.array(q, np.int32)


def tube_verts(path, radius, k=5):
    """path (n,p,3), radius (n,p) -> (n, p*k, 3)"""
    t = np.gradient(path, axis=1); t /= np.linalg.norm(t, axis=2, keepdims=True) + 1e-9
    up = np.zeros_like(t); up[..., 2] = 1; up[np.abs(t[..., 2]) > 0.95] = (1, 0, 0)
    a = np.cross(t, up); a /= np.linalg.norm(a, axis=2, keepdims=True) + 1e-9; b = np.cross(a, t)
    ang = np.arange(k) / k * 2 * np.pi
    out = path[:, :, None] + (a[:, :, None] * np.cos(ang)[None, None, :, None] + b[:, :, None] * np.sin(ang)[None, None, :, None]) * radius[:, :, None, None]
    return out.reshape(path.shape[0], -1, 3)


def leaf_verts(n, rng, length, ratio, cup, bend, teeth=0.16, stations=13):
    """Dead leaves lying flat along +X, midrib in the middle: (n, stations*3, 3).  cup > 0 arches the blade over the rib,
    < 0 turns the edges up; bend curls it along its length; every second station can carry a tooth."""
    t = np.linspace(0, 1, stations)[None]
    W = (length * ratio)[:, None] * 0.5 * np.sin(np.pi * np.clip(t, 0, 1) ** 0.82) ** 0.72
    tooth = 1 + teeth * np.where(np.arange(stations) % 2 == 1, 1, -0.6)[None] * rng.uniform(0, 1.4, n)[:, None]
    WL, WR = W * tooth * np.exp(rng.normal(0, 0.05, (n, stations))), W * tooth * np.exp(rng.normal(0, 0.05, (n, stations)))
    a = bend[:, None] * (t - 0.5); s = length[:, None] / np.where(np.abs(bend) < 1e-3, 1e-3, bend)[:, None]
    X = np.sin(a) * s; Z = -(1 - np.cos(a)) * s
    sway = (rng.normal(0, 0.05, n) * length)[:, None] * np.sin(np.pi * t)
    out = np.empty((n, stations, 3, 3), np.float32)
    zl = -cup[:, None] * WL * (1 + 0.5 * rng.normal(0, 1, n)[:, None]); zr = -cup[:, None] * WR * (1 + 0.5 * rng.normal(0, 1, n)[:, None])
    cw = np.sqrt(1 / (1 + cup ** 2))[:, None]
    out[:, :, 0] = np.stack([X, sway + WL * cw, Z + zl], -1)
    out[:, :, 1] = np.stack([X, sway, Z], -1)
    out[:, :, 2] = np.stack([X, sway - WR * cw, Z + zr], -1)
    return out.reshape(n, -1, 3)


def leaf_faces(stations=13):
    i = np.arange(stations - 1)[:, None] * 3
    a = i + np.array([[0, 1]])
    return np.stack([a, a + 1, a + 4, a + 3], -1).reshape(-1, 4).astype(np.int32)


def pose(v, xyz, yaw, tilt, seed=0):
    """Turns and places (n,k,3) pieces that already have their size."""
    n = len(v); ax = np.random.default_rng(seed + n).uniform(0, 2 * np.pi, n)
    a, b = np.cos(tilt)[:, None, None], np.sin(tilt)[:, None, None]
    u = np.stack([np.cos(ax), np.sin(ax), np.zeros(n)], 1)[:, None, :]
    p = v * a + np.cross(np.broadcast_to(u, v.shape), v) * b + u * (v * u).sum(2, keepdims=True) * (1 - a)
    c, d = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    q = np.stack([p[..., 0] * c - p[..., 1] * d, p[..., 0] * d + p[..., 1] * c, p[..., 2]], -1)
    return (q + np.asarray(xyz)[:, None, :]).astype(np.float32)


# ---------------------------------------------------------------- editable sample
def save_sample(name, win, at):
    """Cuts a win x win metre square out of the scattered scene at full density and saves it lit, one object per layer, colour and
    roughness as vertex attributes: art/blend/textures_<name>.blend.  The whole tile would be hundreds of megabytes."""
    mat = attr_material(shade=True); mat.name = f"tex_{name}"; total = 0
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        me = o.data; nm = o.name; smooth_ = bool(len(me.polygons)) and me.polygons[0].use_smooth
        v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
        f = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", f); f = f.reshape(len(me.polygons), -1)
        col = np.empty(len(v) * 4, np.float32); me.attributes["col"].data.foreach_get("color", col)
        rgh = np.empty(len(v), np.float32); me.attributes["rgh"].data.foreach_get("value", rgh)
        c = v[f].mean(1); k = (np.abs(c[:, 0] - at[0]) < win / 2) & (np.abs(c[:, 1] - at[1]) < win / 2)
        bpy.data.objects.remove(o, do_unlink=True); bpy.data.meshes.remove(me)
        if not k.any():
            continue
        f = f[k]; u = np.unique(f); m = np.zeros(len(v), np.int32); m[u] = np.arange(len(u)); total += len(f) * (f.shape[1] - 2)
        n = fast_mesh(nm, v[u] - np.array([at[0], at[1], 0], np.float32), m[f], attrs={"col": col.reshape(-1, 4)[u], "rgh": rgh[u]}, smooth=smooth_)
        dk.set_material(n, mat)
    dk.golden_hour(ground=False, sun_azimuth=35, sun_elevation=11.5)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); dk.link(cam); bpy.context.scene.camera = cam; cam.data.lens = 40; cam.data.clip_start = 0.01
    cam.location = (0, -win * 1.1, win * 0.55); cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    log(name, "sample", win, "m,", total, "triangles"); dk.save_blend(f"textures_{name}.blend")
