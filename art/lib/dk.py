"""Shared Blender toolkit for Duskline assets.

Run asset scripts with the Blender-as-a-module environment, through the job limiter for anything heavy:

    tools/heavy.sh /opt/blenv/bin/python art/blender/rocks.py

Conventions (see docs/CONTRACTS.md):
  * metres, Blender Z-up while modelling; the exporter converts to glTF Y-up. Model "forward" is Blender -Y (glTF +Z).
  * every render mesh is named <asset>_LOD0.._LOD3; materials carry `dk_shader` / `dk_tint` custom properties.
  * texture files are written top-down with Pillow (`save_img`) and referenced from image nodes, so the exporter embeds
    the file bytes unchanged.  Base colour = WebP, normal and ORM = JPEG 4:4:4 (WebP chroma subsampling ruins normals).
"""
from __future__ import annotations
import bpy, bmesh, math, os, sys, time, json
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "public", "assets", "models")
TEX = os.path.join(ROOT, "public", "assets", "tex")
BLEND = os.path.join(ROOT, "art", "blend")
WORK = os.environ.get("DK_WORK", os.path.join(ROOT, ".cache", "art"))
THREADS = int(os.environ.get("DK_THREADS", "2"))
for _d in (MODELS, TEX, BLEND, WORK):
    os.makedirs(_d, exist_ok=True)


def log(*a):
    print("[dk]", *a, flush=True)


# ---------------------------------------------------------------- scene
def reset():
    """Empty file, metric units, Cycles on CPU with a small thread count."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.render.threads_mode = "FIXED"
    s.render.threads = THREADS
    s.view_settings.view_transform = "AgX"
    if s.world is None:
        s.world = bpy.data.worlds.new("World")
    return s


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def select(objs, active=None):
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]


def apply_mods(obj):
    """Bake the modifier stack into the mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    obj.modifiers.clear()
    old = obj.data
    obj.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return obj


def apply_xform(obj):
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    return obj


def duplicate(obj, name=None, coll=None):
    o = obj.copy()
    o.data = obj.data.copy()
    if name:
        o.name = name
        o.data.name = name
    return link(o, coll)


def join(objs, name=None):
    select(objs, objs[0])
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    if name:
        o.name = name
        o.data.name = name
    return o


def tris(obj):
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


# ---------------------------------------------------------------- mesh <-> numpy
def mesh_from_arrays(name, verts, faces, uvs=None, colors=None, smooth=True, coll=None):
    """faces: (n,3) or (n,4) int array or list of polygons. uvs: per-vertex (v,2) or per-corner (loops,2).
    colors: per-vertex (v,4) floats, written to a corner byte colour attribute named 'Color' (glTF COLOR_0)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], [list(map(int, f)) for f in faces])
    me.validate()
    me.update()
    if smooth:
        me.shade_smooth()
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    if uvs is not None:
        uvs = np.asarray(uvs, np.float32)
        if len(uvs) == len(me.vertices):
            uvs = uvs[li]
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.ravel())
    if colors is not None:
        set_colors_from_vertex(me, np.asarray(colors, np.float32))
    return link(bpy.data.objects.new(name, me), coll)


def verts_of(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def normals_of(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("normal", a)
    return a.reshape(-1, 3)


def set_verts(obj, co):
    obj.data.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    obj.data.update()


def set_colors_from_vertex(me, rgba, name="Color"):
    """Linear per-vertex RGBA -> COLOR_0.  For foliage: R=leaf flutter, G=branch sway, B=AO, A=phase."""
    if name in me.color_attributes:
        me.color_attributes.remove(me.color_attributes[name])
    at = me.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    at.data.foreach_set("color", np.asarray(rgba, np.float32).reshape(-1, 4).ravel())
    me.color_attributes.active_color = at
    me.color_attributes.render_color_index = me.color_attributes.find(name)


def smart_uv(obj, angle=66, margin=0.004, area_weight=0.0):
    select(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=area_weight)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def lod(obj, name, ratio, planar=None):
    """Decimated copy that keeps UVs, materials and colours."""
    o = duplicate(obj, name)
    m = o.modifiers.new("d", "DECIMATE")
    m.ratio = ratio
    m.use_collapse_triangulate = True
    apply_mods(o)
    o.data.shade_smooth()
    return o


def weighted_normals(obj, keep_sharp=True):
    m = obj.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.keep_sharp = keep_sharp
    return apply_mods(obj)


# ---------------------------------------------------------------- noise (vectorised)
def _hash3(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * 374761393 + iy.astype(np.uint32) * 668265263 + iz.astype(np.uint32) * 2147483647
         + np.uint32(seed) * np.uint32(1274126177))
    h = (h ^ (h >> 13)) * np.uint32(1274126177)
    return h ^ (h >> 16)


def perlin3(p, seed=0, period=None):
    """Gradient noise on (n,3) points, about -1..1.  `period` (int or 3 ints) makes it tile."""
    p = np.asarray(p, np.float64)
    i = np.floor(p).astype(np.int64)
    f = p - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    if period is not None:
        per = np.broadcast_to(np.asarray(period, np.int64), (3,))
    out = np.zeros(len(p))
    G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                  [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]], float)
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                c = i + (cx, cy, cz)
                if period is not None:
                    c = np.mod(c, per)
                g = G[_hash3(c[:, 0], c[:, 1], c[:, 2], seed) & 15]
                d = f - (cx, cy, cz)
                w = ((u[:, 0] if cx else 1 - u[:, 0]) * (u[:, 1] if cy else 1 - u[:, 1]) * (u[:, 2] if cz else 1 - u[:, 2]))
                out += w * (g * d).sum(1)
    return out


def fbm3(p, octaves=5, lacunarity=2.0, gain=0.5, seed=0, period=None):
    p = np.asarray(p, float)
    s = np.zeros(len(p)); a = 1.0; n = 0.0; f = 1.0
    for o in range(octaves):
        per = None if period is None else (np.asarray(period) * int(round(f))).astype(int)
        s += a * perlin3(p * f, seed + o * 17, per)
        n += a; a *= gain; f *= lacunarity
    return s / n


def ridged3(p, octaves=5, lacunarity=2.0, gain=0.5, seed=0, period=None):
    p = np.asarray(p, float)
    s = np.zeros(len(p)); a = 1.0; n = 0.0; f = 1.0; prev = 1.0
    for o in range(octaves):
        per = None if period is None else (np.asarray(period) * int(round(f))).astype(int)
        r = 1 - np.abs(perlin3(p * f, seed + o * 31, per)) * 1.6
        r = np.clip(r, 0, 1) ** 2
        s += a * r * prev; prev = np.clip(r * 1.5, 0, 1)
        n += a; a *= gain; f *= lacunarity
    return s / n


def worley3(p, seed=0, period=None, jitter=1.0):
    """Returns F1, F2 distances and a random value per nearest cell."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f1 = np.full(len(p), 9.0); f2 = np.full(len(p), 9.0); cid = np.zeros(len(p))
    if period is not None:
        per = np.broadcast_to(np.asarray(period, np.int64), (3,))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + (dx, dy, dz)
                q = np.mod(c, per) if period is not None else c
                h = _hash3(q[:, 0], q[:, 1], q[:, 2], seed)
                o = np.stack([(h & 1023) / 1023.0, ((h >> 10) & 1023) / 1023.0, ((h >> 20) & 1023) / 1023.0], 1)
                d = np.linalg.norm(c + 0.5 + (o - 0.5) * jitter - p, axis=1)
                nearer = d < f1
                f2 = np.where(nearer, f1, np.minimum(f2, d))
                cid = np.where(nearer, (_hash3(q[:, 0], q[:, 1], q[:, 2], seed + 99) & 65535) / 65535.0, cid)
                f1 = np.where(nearer, d, f1)
    return f1, f2, cid


def grid2(size, cells):
    """(size*size,3) sample points covering `cells` lattice cells: feed to the noises with period=cells for tiling maps."""
    a = (np.arange(size) + 0.5) / size * cells
    x, y = np.meshgrid(a, a)
    return np.stack([x.ravel(), y.ravel(), np.zeros(size * size)], 1)


def tile(fn, size, cells, **kw):
    """tile(fbm3, 1024, 8, octaves=6, seed=3) -> (1024,1024) seamless map."""
    return np.asarray(fn(grid2(size, cells), period=(cells, cells, 1024), **kw)).reshape(size, size)


def normal_from_height(h, strength=1.0, wrap=True):
    """Tangent-space normal (OpenGL, +Y up in the image) from a height map given in units of texels."""
    if wrap:
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
        dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    else:
        dy, dx = np.gradient(h)
    n = np.stack([-dx * strength, dy * strength, np.ones_like(h)], -1)   # rows run downwards, so +dy flips
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ---------------------------------------------------------------- images
def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)


def to_linear(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def save_img(path, arr, quality=None):
    """arr: top-down float HxW[xC] in 0..1, already in the encoding to store (sRGB for colour).
    .webp keeps alpha and colour under it; .jpg is saved 4:4:4 for data maps."""
    a = np.clip(np.asarray(arr, float), 0, 1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    im = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".webp"):
        im.save(path, quality=quality or 90, method=6, exact=True)
    elif path.endswith(".jpg"):
        im.convert("RGB").save(path, quality=quality or 92, subsampling=0, optimize=True)
    else:
        im.save(path, optimize=True)
    return path


def save_normal(path, n, quality=93):
    return save_img(path, np.asarray(n) * 0.5 + 0.5, quality)


def load_img(path, colorspace="sRGB"):
    im = bpy.data.images.load(path, check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def dilate_rgb(rgb, mask, iters=64):
    """Grow colour into empty texels so mip levels do not pick up black fringes."""
    out = np.array(rgb, float); m = np.array(mask, bool)
    for _ in range(iters):
        if m.all():
            break
        acc = np.zeros_like(out); cnt = np.zeros(m.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            mm = np.roll(m, (dy, dx), (0, 1)); acc += np.roll(out, (dy, dx), (0, 1)) * mm[..., None]; cnt += mm
        new = (~m) & (cnt > 0)
        out[new] = acc[new] / cnt[new][:, None]
        m |= new
    if not m.all() and m.any():
        out[~m] = out[m].mean(0)
    return out


# ---------------------------------------------------------------- materials
def _occlusion_group():
    g = bpy.data.node_groups.get("glTF Material Output")
    if g is None:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return g


def material(name, base=None, normal=None, orm=None, shader="standard", tint=False, cutout=False, two_sided=False,
             color=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, normal_strength=1.0, emission=None, extra=None):
    """Principled material wired the way the glTF exporter reads it.

    base   : path to an sRGB image (its alpha is the cut-out mask if cutout=True, the tint mask if tint=True)
    normal : path to an OpenGL normal map;  orm : path to R=occlusion G=roughness B=metallic (foliage: B=translucency)
    shader : standard | foliage | glass | paint | skin | cloth | rock   -> custom property the engine reads
    """
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    b.inputs["Base Color"].default_value = (*color[:3], 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if base:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = load_img(base, "sRGB")
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if cutout:
            r = nt.nodes.new("ShaderNodeMath"); r.operation = "ROUND"
            nt.links.new(t.outputs["Alpha"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Alpha"])
    if normal:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = load_img(normal, "Non-Color")
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(t.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if orm:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = load_img(orm, "Non-Color")
        sp = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(t.outputs["Color"], sp.inputs["Color"])
        nt.links.new(sp.outputs["Green"], b.inputs["Roughness"]); nt.links.new(sp.outputs["Blue"], b.inputs["Metallic"])
        g = nt.nodes.new("ShaderNodeGroup"); g.node_tree = _occlusion_group()
        nt.links.new(sp.outputs["Red"], g.inputs["Occlusion"])
    if emission:
        b.inputs["Emission Color"].default_value = (*emission[:3], 1); b.inputs["Emission Strength"].default_value = 1.0
    m.use_backface_culling = not two_sided
    m["dk_shader"] = shader
    if tint:
        m["dk_tint"] = 1
    for k, v in (extra or {}).items():
        m[k] = v
    return m


def set_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------- baking
def bake(low, high=None, size=1024, kind="NORMAL", cage=0.05, dist=0.0, samples=None, margin=8):
    """Cycles bake to a top-down float array (H,W,3).  kind: NORMAL | AO | EMIT | COLOR | ROUGHNESS.
    With `high` (object or list) the detail is projected onto `low`, which needs UVs."""
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = samples or {"NORMAL": 4, "AO": 48}.get(kind, 4)
    s.cycles.use_denoising = False
    img = bpy.data.images.new("bake_tmp", size, size, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    keep = [ms.material for ms in low.material_slots]
    m = bpy.data.materials.new("bake_tmp")
    if m.node_tree is None:
        m.use_nodes = True
    n = m.node_tree.nodes.new("ShaderNodeTexImage"); n.image = img
    m.node_tree.nodes.active = n
    originals = None
    if high is None:                       # bake the object's own materials: add the target node to each of them
        originals = []
        for mm in keep:
            k = mm.node_tree.nodes.new("ShaderNodeTexImage"); k.image = img; mm.node_tree.nodes.active = k
            originals.append((mm, k))
    else:
        low.data.materials.clear(); low.data.materials.append(m)
        low.data.polygons.foreach_set("material_index", np.zeros(len(low.data.polygons), np.int32))
    highs = [] if high is None else (list(high) if isinstance(high, (list, tuple)) else [high])
    select(highs + [low], low)
    b = s.render.bake
    b.use_selected_to_active = bool(highs); b.cage_extrusion = cage; b.max_ray_distance = dist
    b.margin = margin; b.use_clear = True
    t = time.time()
    kw = {}
    typ = kind
    if kind == "COLOR":
        typ = "DIFFUSE"; kw["pass_filter"] = {"COLOR"}
    bpy.ops.object.bake(type=typ, **kw)
    px = np.empty(size * size * 4, np.float32); img.pixels.foreach_get(px)
    arr = px.reshape(size, size, 4)[::-1, :, :3].copy()
    bpy.data.images.remove(img)
    if originals is not None:
        for mm, k in originals:
            mm.node_tree.nodes.remove(k)
    else:
        low.data.materials.clear()
        for mm in keep:
            low.data.materials.append(mm)
    bpy.data.materials.remove(m)
    log(f"bake {kind} {size} {low.name}: {time.time() - t:.1f}s")
    return arr


# ---------------------------------------------------------------- export
def export_glb(filename, objs, animations=False, folder=MODELS):
    """Exports the given objects (and children you pass) with tangents, extras and vertex colours."""
    path = filename if os.path.isabs(filename) else os.path.join(folder, filename)
    select(objs)
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_apply=not animations, export_yup=True,
        export_tangents=True, export_extras=True, export_image_format="AUTO", export_vertex_color="ACTIVE",
        export_animations=animations, export_animation_mode="ACTIONS", export_skins=True, export_influence_nb=4,
        export_def_bones=animations, export_morph=False)
    log(f"wrote {os.path.relpath(path, ROOT)}  {os.path.getsize(path) / 1e6:.2f} MB")
    return path


def save_blend(name):
    """Editable source for artists, compressed, with textures packed."""
    p = os.path.join(BLEND, name)
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        log("pack:", e)
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
    log(f"wrote {os.path.relpath(p, ROOT)}  {os.path.getsize(p) / 1e6:.2f} MB")


# ---------------------------------------------------------------- golden-hour preview
def golden_hour(ground=True, sun_azimuth=35, sun_elevation=12, ground_z=0.0):
    """Low warm sun, blue fill, straw-coloured ground.  Judge assets in this light, it is the light of the game."""
    s = bpy.context.scene
    w = s.world or bpy.data.worlds.new("World"); s.world = w
    if w.node_tree is None:
        w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ"); r = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0]); nt.links.new(sep.outputs["Z"], r.inputs[0])
    e = r.color_ramp.elements
    e[0].position = 0.0; e[0].color = (0.62, 0.50, 0.38, 1)
    e[1].position = 0.55; e[1].color = (0.10, 0.20, 0.42, 1)
    k = e.new(0.12); k.color = (0.42, 0.50, 0.62, 1)
    nt.links.new(r.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 0.75
    nt.links.new(bg.outputs[0], o.inputs[0])
    l = bpy.data.lights.new("dk_sun", "SUN"); l.energy = 5.2; l.color = (1.0, 0.72, 0.43); l.angle = math.radians(0.7)
    lo = bpy.data.objects.new("dk_sun", l); link(lo)
    lo.rotation_euler = (math.radians(90 - sun_elevation), 0, math.radians(sun_azimuth))
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, ground_z)); g = bpy.context.object; g.name = "dk_ground"
        set_material(g, material("dk_ground", color=(0.33, 0.25, 0.15), rough=0.95))
    s.view_settings.look = "AgX - Medium High Contrast" if "AgX - Medium High Contrast" in [
        i.identifier for i in s.view_settings.bl_rna.properties["look"].enum_items] else "None"


def camera_to(target, dist, azim, elev, lens=50):
    s = bpy.context.scene
    c = bpy.data.objects.get("dk_cam")
    if c is None:
        c = bpy.data.objects.new("dk_cam", bpy.data.cameras.new("dk_cam")); link(c)
    s.camera = c; c.data.lens = lens; c.data.clip_end = 5000
    a, e = math.radians(azim), math.radians(elev)
    t = Vector(target)
    c.location = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    c.rotation_euler = (t - c.location).to_track_quat("-Z", "Y").to_euler()
    return c


def preview(path, target=(0, 0, 0.5), dist=4, views=((20, 8), (110, 12), (200, 8), (300, 25)), res=(640, 480), lens=50,
            samples=32, cols=2, engine="CYCLES"):
    """Renders the scene from several (azimuth, elevation) angles into one contact sheet you can open with Read.
    engine='BLENDER_WORKBENCH' is near instant for shape checks (this machine has a software GPU)."""
    s = bpy.context.scene
    s.render.engine = engine
    if engine == "CYCLES":
        s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 5
        s.cycles.use_adaptive_sampling = True
    elif engine == "BLENDER_WORKBENCH":
        s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.color_type = "TEXTURE"
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    t = time.time(); shots = []
    for i, (az, el) in enumerate(views):
        camera_to(target, dist, az, el, lens)
        p = os.path.join(WORK, f"_pv_{os.getpid()}_{i}.png"); s.render.filepath = p
        bpy.ops.render.render(write_still=True); shots.append(Image.open(p).convert("RGB"));
    rows = math.ceil(len(shots) / cols)
    sheet = Image.new("RGB", (cols * res[0], rows * res[1]))
    for i, im in enumerate(shots):
        sheet.paste(im, ((i % cols) * res[0], (i // cols) * res[1]))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sheet.save(path)
    for i in range(len(shots)):
        os.remove(os.path.join(WORK, f"_pv_{os.getpid()}_{i}.png"))
    log(f"preview {path}  {time.time() - t:.1f}s")
    return path
