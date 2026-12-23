"""Pictures to judge the world by.  Everything goes to the work folder (DK_WORK/preview).

    python art/world/preview.py map                      the whole near world from above, and the road at one metre per pixel
    python art/world/preview.py views [n ...]            what the rider's camera sees at fixed places (all, or the given numbers)
    python art/world/preview.py shots [n ...]            the camera places for the title film
    python art/world/preview.py sheet                    all rendered pictures on one sheet
      --size 800x450  --samples 20

The views use the real height maps, the road strip and the finished models where they exist; simple stand-ins take the place of missing ones.
"""
from __future__ import annotations
import glob, sys
import numpy as np
from PIL import ImageDraw, ImageFont
from common import *

DIR = os.path.join(WORK, "preview"); os.makedirs(DIR, exist_ok=True)
VIEWS = [("Overlook", 26), ("The Oaks", 130), ("The Oaks, end", 330), ("Sweepers", 520), ("Sweepers, golden hills", 706), ("The Cut", 962),
        ("The Cut, inside", 1128), ("Out of the cut", 1395), ("Hairpin one", 1512), ("Hairpin two", 1650), ("Golden Mile", 1962),
        ("Golden Mile, sun ahead", 2180), ("Before the bridge", 2492), ("On the bridge", 2590), ("Cypress Point", 2868), ("Cypress Point, rail", 3080),
        ("Esses", 3402), ("Esses, middle", 3580), ("Run-out", 3905), ("Finish", 4205), ("The lot", 4392)]
GRASS, SCRUB, DIRT, ROCK, SAND, GREEN = (np.array(c) for c in ((0.42, 0.31, 0.135), (0.105, 0.105, 0.05), (0.33, 0.235, 0.15), (0.33, 0.24, 0.16),
        (0.52, 0.42, 0.29), (0.17, 0.19, 0.07)))


def heights():
    w = json.load(open(os.path.join(OUT, "world.json"))); f = lambda n, k: np.asarray(Image.open(os.path.join(OUT, n)), float) / 65535 * (w[k]["max"] - w[k]["min"]) + w[k]["min"]
    return f("height.png", "near"), f("far_height.png", "far"), w


def finished_ground(r, h):
    X, Z = grid(N, HALF); S, D = nearest(r, X, Z, 40); return Ground(r, h, S[..., 0], D[..., 0])


def albedo():
    """Colour of the near ground from the two control maps, linear light, 1024 x 1024."""
    c = np.asarray(Image.open(os.path.join(OUT, "control.png")), float) / 255
    l = np.asarray(Image.open(os.path.join(OUT, "light.png")), float) / 255 if os.path.exists(os.path.join(OUT, "light.png")) else np.zeros((1024, 1024, 4))
    w = np.stack([c[..., 0] * 0.95 + 0.06, c[..., 1] * 0.95, c[..., 2], c[..., 3], l[..., 2] * 1.3], -1); w /= w.sum(-1, keepdims=True)
    col = w @ np.stack([GRASS, SCRUB, DIRT, ROCK, SAND])
    return lerp(col, col * 0.5 + GREEN * 0.5, l[..., 3:4] * 0.8), l


def instances():
    I = json.load(open(os.path.join(OUT, "instances.json"))); t = np.array(I["types"], dtype=object)[np.array(I["type"])]; q = np.array(I["quat"], float).reshape(-1, 4) / 32767
    return t, np.array(I["pos"], float).reshape(-1, 3) / 100, q, np.array(I["scale"], float) / 1000, np.array(I["tint"])


# ================================================================ from above
DOTS = [("shrub", (70, 74, 38), 0.6), ("agave", (90, 120, 80), 0.6), ("rock", (150, 138, 124), 0.5), ("outcrop", (120, 104, 90), 2.0),
        ("cliff", (110, 70, 45), 3.4), ("oak", (32, 48, 20), 5.0), ("cypress", (14, 54, 44), 4.0), ("seastack", (90, 80, 74), 9),
        ("guardrail", (235, 235, 240), 1.2), ("fence", (120, 84, 50), 1.2), ("chevron", (255, 210, 0), 1.5), ("sign", (255, 120, 0), 2),
        ("delineator", (255, 255, 255), 0.7), ("haybale", (240, 200, 90), 0.8), ("pole", (0, 0, 0), 1.6), ("wagon", (220, 40, 40), 2),
        ("van", (220, 40, 40), 2), ("pickup", (220, 40, 40), 2), ("beach_shack", (200, 30, 90), 3.5), ("lifeguard", (200, 30, 90), 3),
        ("pier", (200, 30, 90), 3), ("arch", (255, 0, 80), 3)]
TONES = [(255, 236, 190), (255, 196, 120), (255, 236, 190), (255, 160, 110), (255, 236, 190), (255, 210, 90), (210, 220, 255), (255, 236, 190), (255, 170, 130), (255, 236, 190)]


def picture(x0, z0, x1, z1, px):
    """Map of a rectangle with `px` pixels to the metre."""
    r = load_road(); h, _, W = heights(); w, k = int((x1 - x0) * px), int((z1 - z0) * px)
    X, Z = np.meshgrid(x0 + (np.arange(w) + 0.5) / px, z0 + (np.arange(k) + 0.5) / px); H = sample(h, X, Z); col, l = albedo()
    C = np.stack([sample(col[..., i], X, Z) for i in range(3)], -1)
    sh = shade(h, 2.0, sun=(-0.72, 0.60, 0.35)); C = (np.clip(C * (0.30 + 1.5 * sample(sh, X, Z))[..., None], 0, 1) ** (1 / 2.2)) * 255 * 1.06
    dep = np.clip(-H / 34, 0, 1)[..., None] ** 0.6; C = np.where(H[..., None] < 0, lerp(np.array([104, 158, 164.0]), np.array([24, 58, 92.0]), dep), C)
    im = Image.fromarray(np.clip(C, 0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im); at = lambda x, z: ((x - x0) * px, (z - z0) * px)
    font = ImageFont.load_default(size=int(15 * max(1, px))); i = np.arange(r.n)
    for m, c in ((r.hwl + 2.2, (150, 130, 104)), (r.hwl, (70, 70, 76))):
        dr.line([at(x, z) for x, z in zip(r.x, r.z)], fill=c, width=max(1, int(2 * m.mean() * px)), joint="curve")
    if os.path.exists(os.path.join(OUT, "instances.json")):
        t, P, _, s, _ = instances(); radius = {"oak": 6.4, "cypress": 4.4, "cliff": 4.0}
        for k_, c, q in DOTS:
            m = np.array([v.startswith(k_) for v in t])
            for (x, _, z), sc in zip(P[m], s[m]):
                a, b = at(x, z); e = max(0.6, q * px * (sc if k_ in ("oak", "cypress", "outcrop") else 1))
                if -9 < a < w + 9 and -9 < b < k + 9: dr.ellipse((a - e, b - e, a + e, b + e), fill=c)
        for line in W.get("poles", []): dr.line([at(P[j][0], P[j][2]) for j in line], fill=(20, 20, 20), width=1)
    for q, c in zip(r.data["sections"], TONES):
        s = slice(q["s0"], q["s1"] + 1); dr.line([at(x, z) for x, z in zip(r.x[s], r.z[s])], fill=c, width=max(1, int(1.2 * px)))
        m = (q["s0"] + q["s1"]) // 2; a, b = at(r.x[m] + r.rx[m] * 46, r.z[m] + r.rz[m] * 46)
        dr.text((a, b), q["name"], fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(20, 20, 20), anchor="mm")
    for s in range(0, r.n, 100):
        a, b = at(r.x[s], r.z[s]); dr.ellipse((a - 2, b - 2, a + 2, b + 2), fill=(255, 255, 255))
        dr.text(at(r.x[s] - r.rx[s] * 14, r.z[s] - r.rz[s] * 14), str(s), fill=(255, 255, 255), font=ImageFont.load_default(size=int(9 * max(1, px))),
                stroke_width=1, stroke_fill=(0, 0, 0), anchor="mm")
    for v in W.get("shots", []):
        a = at(v["x"], v["z"]); b = np.array([v["tx"] - v["x"], v["tz"] - v["z"]]); b = b / np.hypot(*b) * 40
        dr.line([a, at(v["x"] + b[0], v["z"] + b[1])], fill=(80, 220, 255), width=2)
        dr.ellipse((a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4), fill=(80, 220, 255))
    return im


def top():
    picture(-HALF, -HALF, HALF, HALF, 0.5).save(os.path.join(DIR, "map.png")); im = picture(-1300, -1380, 1320, 860, 1.0)
    im.save(os.path.join(DIR, "map_road.png")); log("wrote", DIR + "/map.png and map_road.png")


# ================================================================ Blender
class Stage:
    def __init__(self, size, samples):
        import bpy
        self.bpy = bpy; bpy.ops.wm.read_factory_settings(use_empty=True); sc = self.sc = bpy.context.scene; sc.render.engine = "CYCLES"; c = sc.cycles
        c.device = "CPU"; c.samples = samples; c.use_denoising = True; c.max_bounces = 5; c.diffuse_bounces = 2; c.glossy_bounces = 2
        c.transmission_bounces = 2; c.transparent_max_bounces = 32
        c.use_adaptive_sampling = True; c.adaptive_threshold = 0.03; c.sample_clamp_indirect = 4; sc.render.use_persistent_data = True
        sc.render.threads_mode = "FIXED"; sc.render.threads = THREADS; sc.render.resolution_x, sc.render.resolution_y = size
        sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = 0.15
        self.r = load_road(); h, self.fh, self.W = heights(); self.g = finished_ground(self.r, h); self.h = h; self.fog = self.haze(); self.sky(); self.col, self.l = albedo()

    def obj(self, name, me, mats=()):
        o = self.bpy.data.objects.new(name, me); self.sc.collection.objects.link(o)
        for m in mats: me.materials.append(m)
        return o

    def mesh(self, name, v, f, mat=None, smooth=True):
        """v (n, 3) in game coordinates, f (m, 3 or 4)."""
        me = self.bpy.data.meshes.new(name); v = np.asarray(v, float); f = np.asarray(f, int); me.vertices.add(len(v))
        me.vertices.foreach_set("co", np.stack([v[:, 0], -v[:, 2], v[:, 1]], -1).astype(np.float32).ravel()); k = f.shape[1]
        me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel().astype(np.int32)); me.polygons.add(len(f))
        me.polygons.foreach_set("loop_start", np.arange(0, f.size, k, dtype=np.int32)); me.polygons.foreach_set("use_smooth", np.full(len(f), smooth))
        me.update(calc_edges=True); me.validate(); return self.obj(name, me, [mat] if mat else [])

    def tree(self, m):
        m.use_nodes = True; return m.node_tree, m.node_tree.nodes, m.node_tree.links

    # ---- light and air: a painted sky, a warm sun, haze that thickens towards the sun
    def air_nodes(self, nodes, links, direction):
        """Colour of the horizon in `direction` (a socket with the view vector pointing away from the camera)."""
        d = nodes.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"; d.inputs[1].default_value = (SUN[0], -SUN[2], SUN[1])
        links.new(direction, d.inputs[0]); a = nodes.new("ShaderNodeMapRange"); a.interpolation_type = "SMOOTHSTEP"; a.inputs["From Min"].default_value = -0.2
        a.inputs["From Max"].default_value = 1.0; links.new(d.outputs["Value"], a.inputs["Value"])
        p = nodes.new("ShaderNodeMath"); p.operation = "POWER"; p.inputs[1].default_value = 2.2; links.new(a.outputs[0], p.inputs[0])
        m = nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.inputs["A"].default_value = (0.40, 0.44, 0.55, 1)
        m.inputs["B"].default_value = (1.45, 0.92, 0.50, 1); m.inputs[6].default_value = (0.40, 0.44, 0.55, 1)
        m.inputs[7].default_value = (1.45, 0.92, 0.50, 1); links.new(p.outputs[0], m.inputs[0]); return m.outputs[2], d.outputs["Value"]

    def sky(self):
        bpy = self.bpy; w = bpy.data.worlds.new("sky"); self.sc.world = w; w.use_nodes = True; n, l = w.node_tree.nodes, w.node_tree.links; n.clear()
        g = n.new("ShaderNodeNewGeometry"); inv = n.new("ShaderNodeVectorMath"); inv.operation = "SCALE"; inv.inputs["Scale"].default_value = -1
        l.new(g.outputs["Incoming"], inv.inputs[0])
        hor, sun = self.air_nodes(n, l, inv.outputs[0]); sep = n.new("ShaderNodeSeparateXYZ"); l.new(inv.outputs[0], sep.inputs[0])
        up = n.new("ShaderNodeMapRange"); up.inputs["From Min"].default_value = 0.0; up.inputs["From Max"].default_value = 0.62
        l.new(sep.outputs["Z"], up.inputs["Value"]); q = n.new("ShaderNodeMath"); q.operation = "POWER"; q.inputs[1].default_value = 0.62
        l.new(up.outputs[0], q.inputs[0])
        m = n.new("ShaderNodeMix"); m.data_type = "RGBA"; l.new(q.outputs[0], m.inputs[0]); l.new(hor, m.inputs[6])
        m.inputs[7].default_value = (0.13, 0.24, 0.47, 1); glow = n.new("ShaderNodeMapRange"); glow.inputs["From Min"].default_value = 0.9991
        glow.inputs["From Max"].default_value = 0.99994; glow.interpolation_type = "SMOOTHERSTEP"; glow.inputs["To Max"].default_value = 22
        l.new(sun, glow.inputs["Value"])
        halo = n.new("ShaderNodeMath"); halo.operation = "POWER"; halo.inputs[1].default_value = 70; halo.use_clamp = True; l.new(sun, halo.inputs[0])
        both = n.new("ShaderNodeMath"); l.new(glow.outputs[0], both.inputs[0]); l.new(halo.outputs[0], both.inputs[1])
        e = n.new("ShaderNodeMix"); e.data_type = "RGBA"; e.blend_type = "ADD"; e.inputs[0].default_value = 1; l.new(m.outputs[2], e.inputs[6])
        c = n.new("ShaderNodeVectorMath"); c.operation = "SCALE"; c.inputs[0].default_value = (1.0, 0.72, 0.42); l.new(both.outputs[0], c.inputs["Scale"])
        l.new(c.outputs[0], e.inputs[7]); b = n.new("ShaderNodeBackground"); b.inputs["Strength"].default_value = 0.9; l.new(e.outputs[2], b.inputs["Color"])
        o = n.new("ShaderNodeOutputWorld"); l.new(b.outputs[0], o.inputs[0])
        s = bpy.data.lights.new("sun", "SUN"); s.energy = 5.2; s.color = (1.0, 0.77, 0.53); s.angle = 0.0095; so = self.obj("sun", s)
        from mathutils import Vector; so.rotation_mode = "QUATERNION"; so.rotation_quaternion = Vector((SUN[0], -SUN[2], SUN[1])).to_track_quat("Z", "Y")

    def haze(self):
        g = self.bpy.data.node_groups.new("haze", "ShaderNodeTree"); g.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
        g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader"); n, l = g.nodes, g.links
        i, o = n.new("NodeGroupInput"), n.new("NodeGroupOutput"); cam = n.new("ShaderNodeCameraData"); lp = n.new("ShaderNodeLightPath")
        f = n.new("ShaderNodeMath"); f.operation = "MULTIPLY"; f.inputs[1].default_value = -1 / 7000; l.new(cam.outputs["View Distance"], f.inputs[0])
        e = n.new("ShaderNodeMath"); e.operation = "EXPONENT"; l.new(f.outputs[0], e.inputs[0]); v = n.new("ShaderNodeMath"); v.operation = "SUBTRACT"
        v.inputs[0].default_value = 1; l.new(e.outputs[0], v.inputs[1]); k = n.new("ShaderNodeMath"); k.operation = "MULTIPLY"
        l.new(v.outputs[0], k.inputs[0]); l.new(lp.outputs["Is Camera Ray"], k.inputs[1])
        geo = n.new("ShaderNodeNewGeometry"); inv = n.new("ShaderNodeVectorMath"); inv.operation = "SCALE"; inv.inputs["Scale"].default_value = -1
        l.new(geo.outputs["Incoming"], inv.inputs[0]); c, _ = self.air_nodes(n, l, inv.outputs[0]); em = n.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 0.8; l.new(c, em.inputs[0]); m = n.new("ShaderNodeMixShader"); l.new(k.outputs[0], m.inputs[0])
        l.new(i.outputs[0], m.inputs[1]); l.new(em.outputs[0], m.inputs[2]); l.new(m.outputs[0], o.inputs[0]); return g

    def air(self, m):
        """Puts the haze between the surface and the camera; leaves keep their cut-out."""
        t, n, l = self.tree(m); out = next(x for x in n if x.type == "OUTPUT_MATERIAL"); src = out.inputs[0].links[0].from_socket
        g = n.new("ShaderNodeGroup"); g.node_tree = self.fog; p = next((x for x in n if x.type == "BSDF_PRINCIPLED"), None)
        alpha = p.inputs["Alpha"].links[0].from_socket if p and p.inputs["Alpha"].links else None
        if alpha is None: l.new(src, g.inputs[0]); l.new(g.outputs[0], out.inputs[0]); return m
        l.remove(p.inputs["Alpha"].links[0]); p.inputs["Alpha"].default_value = 1; l.new(src, g.inputs[0]); tr = n.new("ShaderNodeBsdfTransparent")
        mx = n.new("ShaderNodeMixShader"); cut = n.new("ShaderNodeMath"); cut.operation = "GREATER_THAN"; cut.inputs[1].default_value = 0.42
        l.new(alpha, cut.inputs[0]); l.new(cut.outputs[0], mx.inputs[0]); l.new(tr.outputs[0], mx.inputs[1]); l.new(g.outputs[0], mx.inputs[2])
        l.new(mx.outputs[0], out.inputs[0]); return m

    def paint(self, name, rgb, rough=0.9, bump=0.0, size=4.0, vary=0.15, metal=0.0):
        m = self.bpy.data.materials.new(name); t, n, l = self.tree(m); p = next(x for x in n if x.type == "BSDF_PRINCIPLED")
        p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal; p.inputs["Specular IOR Level"].default_value = 0.3
        c = np.array(rgb, float); g = n.new("ShaderNodeNewGeometry"); no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 1 / size
        no.inputs["Detail"].default_value = 6; l.new(g.outputs["Position"], no.inputs["Vector"])
        r = n.new("ShaderNodeMapRange"); r.inputs["To Min"].default_value = 1 - vary; r.inputs["To Max"].default_value = 1 + vary
        l.new(no.outputs[0], r.inputs["Value"]); v = n.new("ShaderNodeVectorMath"); v.operation = "SCALE"; v.inputs[0].default_value = tuple(c)
        l.new(r.outputs[0], v.inputs["Scale"]); l.new(v.outputs[0], p.inputs["Base Color"])
        if bump:
            b = n.new("ShaderNodeBump"); b.inputs["Strength"].default_value = bump; b.inputs["Distance"].default_value = size * 0.12
            l.new(no.outputs[0], b.inputs["Height"]); l.new(b.outputs[0], p.inputs["Normal"])
        return self.air(m)

    def ground_paint(self, name, rgb, half):
        """Base colour from an image that covers the world from -half to half."""
        k = rgb.shape[0]; im = self.bpy.data.images.new(name, k, k, float_buffer=True, alpha=False); im.colorspace_settings.name = "Linear Rec.709"
        im.pixels.foreach_set(np.concatenate([rgb[::-1], np.ones((k, k, 1))], -1).astype(np.float32).ravel()); im.update()
        m = self.bpy.data.materials.new(name); t, n, l = self.tree(m); p = next(x for x in n if x.type == "BSDF_PRINCIPLED")
        p.inputs["Roughness"].default_value = 0.95; p.inputs["Specular IOR Level"].default_value = 0.15
        g = n.new("ShaderNodeNewGeometry"); mp = n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.5 / half, 0.5 / half, 0)
        mp.inputs["Location"].default_value = (0.5, 0.5, 0); l.new(g.outputs["Position"], mp.inputs["Vector"]); tx = n.new("ShaderNodeTexImage")
        tx.image = im; tx.interpolation = "Cubic"; tx.extension = "EXTEND"; l.new(mp.outputs[0], tx.inputs[0])
        no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 0.6; no.inputs["Detail"].default_value = 8
        no.inputs["Roughness"].default_value = 0.7; l.new(g.outputs["Position"], no.inputs["Vector"]); r = n.new("ShaderNodeMapRange")
        r.inputs["From Min"].default_value = 0.25; r.inputs["From Max"].default_value = 0.75; r.inputs["To Min"].default_value = 0.68
        r.inputs["To Max"].default_value = 1.3; l.new(no.outputs[0], r.inputs["Value"])
        v = n.new("ShaderNodeVectorMath"); v.operation = "SCALE"; l.new(tx.outputs[0], v.inputs[0]); l.new(r.outputs[0], v.inputs["Scale"])
        l.new(v.outputs[0], p.inputs["Base Color"]); b = n.new("ShaderNodeBump"); b.inputs["Strength"].default_value = 0.6
        b.inputs["Distance"].default_value = 0.25; l.new(no.outputs[0], b.inputs["Height"]); l.new(b.outputs[0], p.inputs["Normal"]); return self.air(m)

    # ---- land, sea, road
    def cells(self, name, xs, zs, y, keep, mat):
        """Mesh of the kept cells of a grid of heights y[z, x]."""
        n, m = y.shape; j, i = np.nonzero(keep); a = j * m + i; f = np.stack([a, a + m, a + m + 1, a + 1], -1); used = np.unique(f)
        X, Z = np.meshgrid(xs, zs); v = np.stack([X.ravel()[used], y.ravel()[used], Z.ravel()[used]], -1); back = np.zeros(n * m, int)
        back[used] = np.arange(len(used)); return self.mesh(name, v, back[f], mat)

    def land(self, eyes):
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        r, g = self.r, self.g; y = g.raster(); ex = sample(g.edge, *grid(N, HALF)); duck = 0.45 * (1 - sstep(4.6, 6.3, g.edge))
        y = np.where(g.edge < 60, y - duck, y); near_ = self.ground_paint("near", self.col, HALF); ax = axis(N, HALF); road_ = np.ones((N, N), bool)
        road_[np.clip(((r.z + HALF) / 2).astype(int), 0, N - 1), np.clip(((r.x + HALF) / 2).astype(int), 0, N - 1)] = False
        close = distance_transform_edt(road_) * 2 < 74; X, Z = np.meshgrid(ax, ax)
        for e in eyes: close |= np.hypot(X - e[0], Z - e[2]) < 210
        y = np.where(close, y, y); self.cells("fine", ax, ax, y, close[:-1, :-1], near_); k = 4; c = y.reshape(N // k, k, N // k, k).mean((1, 3))
        inner = close.reshape(N // k, k, N // k, k).all((1, 3)); from scipy.ndimage import binary_erosion; hide = binary_erosion(inner, iterations=2)
        lower = np.where(binary_erosion(close.reshape(N // k, k, N // k, k).any((1, 3)), iterations=1), 0.6, 0)
        self.cells("coarse", axis(N // k, HALF), axis(N // k, HALF), c - lower, ~hide[:-1, :-1], near_)
        fh = self.fh; X, Z = grid(FN, FHALF); gx, gz, m = slope(fh, 32.0); up = 1 / np.sqrt(1 + m * m); big = fbm(X, Z, 420, 3, seed=9)
        sh = np.clip(0.5 - 0.9 * (-gx * 0.6 - gz * 0.8) * up + big * 0.8, 0, 1)[..., None]; rock = sstep(0.34, 0.55, 1 - up)[..., None]
        col = lerp(GRASS, SCRUB, sh * 0.9); col = lerp(lerp(col, DIRT, 0.12), ROCK, rock); far_ = self.ground_paint("far", col, FHALF); a = axis(FN, FHALF)
        m = np.maximum(np.abs(X), np.abs(Z)); wet = fh < -6
        self.cells("far", a, a, fh, ((m > 2010) & (m < 7000) & ~wet)[:-1, :-1], far_); q = fh.reshape(FN // 4, 4, FN // 4, 4).mean((1, 3))
        b = axis(FN // 4, FHALF); mm = np.maximum(*np.abs(np.meshgrid(b, b))); self.cells("farther", b, b, q, ((mm > 6900) & (q > -8))[:-1, :-1], far_)
        # the sea
        m = self.bpy.data.materials.new("sea"); t, n, l = self.tree(m); p = next(x for x in n if x.type == "BSDF_PRINCIPLED")
        p.inputs["Base Color"].default_value = (0.012, 0.045, 0.06, 1); p.inputs["Roughness"].default_value = 0.16; p.inputs["IOR"].default_value = 1.33
        g_ = n.new("ShaderNodeNewGeometry"); last = None
        for size, amp in ((34, 0.55), (7, 0.16), (1.4, 0.035)):
            no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 1 / size; no.inputs["Detail"].default_value = 3
            l.new(g_.outputs["Position"], no.inputs["Vector"]); b = n.new("ShaderNodeBump"); b.inputs["Strength"].default_value = 1
            b.inputs["Distance"].default_value = amp * 2.2; l.new(no.outputs[0], b.inputs["Height"]); last and l.new(last, b.inputs["Normal"])
            last = b.outputs[0]
        l.new(last, p.inputs["Normal"]); self.air(m); S = 60000; self.mesh("sea", [(-S, 0, -S), (-S, 0, S), (S, 0, S), (S, 0, -S)], [(0, 1, 2, 3)], m)

    def strip(self, name, s, cols, mat):
        """cols: list of (offset, height) arrays along s."""
        r = self.r; V = [np.stack([*(lambda p: (p[0], y, p[2]))(r.point(s, d))], -1) for d, y in cols]; k = len(cols); v = np.stack(V, 1).reshape(-1, 3)
        i = np.arange(len(s) - 1)[:, None] * k + np.arange(k - 1)[None]; i = i.ravel()
        return self.mesh(name, v, np.stack([i, i + 1, i + k + 1, i + k], -1), mat)

    def road(self):
        r = self.r; s = np.arange(0, r.n - 0.5, 1.0); y = r.y; tb = np.tan(r.bank); f = lambda d, up=0.0: (d, y - d * tb + up)
        asphalt = self.paint("asphalt", (0.065, 0.062, 0.060), 0.82, 0.25, 0.35, 0.25); white = self.paint("white", (0.62, 0.60, 0.55), 0.7, 0, 0.6, 0.2)
        yellow = self.paint("yellow", (0.62, 0.36, 0.05), 0.7, 0, 0.6, 0.2); gravel = self.paint("gravel", (0.27, 0.215, 0.155), 0.95, 0.5, 0.5, 0.35)
        self.strip("asphalt", s, [f(-r.hwl * q) for q in (1, 0.5)] + [f(0 * y)] + [f(r.hwr * q) for q in (0.5, 1)], asphalt)
        for a in (-0.17, 0.07): self.strip("yellow", s, [f(np.full(r.n, a), 0.008), f(np.full(r.n, a + 0.10), 0.008)], yellow)
        self.strip("white", s, [f(-r.hwl + 0.18, 0.008), f(-r.hwl + 0.30, 0.008)], white)
        self.strip("white", s, [f(r.hwr - 0.30, 0.008), f(r.hwr - 0.18, 0.008)], white); deck = r.has("bridge")
        for a, b in ((0, r.bridge["s0"] + 1), (r.bridge["s1"], r.n)):
            q = np.arange(a, b); rr = type("R", (), {})()
            for sd, hw in ((-1, r.hwl), (1, r.hwr)):
                cols = []
                for e in (0.0, 1.1, 2.2, 3.2, 4.4, 5.6, 6.7):
                    d = sd * (hw + e); p = y - d * tb - min(e, 2.2) * FALL; x, _, z = r.point(r.s, d); g = self.g.y(x, z)
                    cols.append((d, np.where(e <= 2.2, p, np.maximum(g, sample(self.h, x, z) + 0.02))))
                cols = [(d[q], h[q]) for d, h in cols][::sd]; me = [(d, h) for d, h in cols]
                V = np.stack([np.stack([r.point(q.astype(float), d)[0], h, r.point(q.astype(float), d)[2]], -1) for d, h in me], 1); k = len(me)
                i = (np.arange(len(q) - 1)[:, None] * k + np.arange(k - 1)[None]).ravel()
                self.mesh("shoulder", V.reshape(-1, 3), np.stack([i, i + 1, i + k + 1, i + k], -1), gravel)

    # ---- things
    def models(self):
        """name -> {lod: object}, taken from the finished files."""
        bpy = self.bpy; out = {}; hidden = bpy.data.collections.new("parts"); self.sc.collection.children.link(hidden); import re
        for f in sorted(glob.glob(os.path.join(MODELS, "*.glb"))):
            if os.path.basename(f)[:5] in ("rider", "board"): continue
            before = set(bpy.data.objects); mats = set(bpy.data.materials)
            try: bpy.ops.import_scene.gltf(filepath=f)
            except Exception as e: log("left out", f, str(e)[:120]); continue
            for o in set(bpy.data.objects) - before:
                m = re.match(r"(.+)_LOD(\d)$", o.name)
                for c in list(o.users_collection): c.objects.unlink(o)
                hidden.objects.link(o); o.parent = None
                if m and o.type == "MESH": out.setdefault(m[1], {})[int(m[2])] = o
            for m in set(bpy.data.materials) - mats: self.dress(m)
        hidden.hide_render = True; hidden.hide_viewport = False; self.sc.view_layers[0].layer_collection.children["parts"].exclude = False; self.parts = hidden; return out

    def dress(self, m):
        """Imported material: tint of the instance, thin leaves, haze."""
        if not m.node_tree: return
        t, n, l = self.tree(m); p = next((x for x in n if x.type == "BSDF_PRINCIPLED"), None); kind = m.get("dk_shader", "")
        if p is None: return
        if kind in ("foliage", "rock") or m.get("dk_tint"):
            b = p.inputs["Base Color"]; a = n.new("ShaderNodeAttribute"); a.attribute_type = "INSTANCER"; a.attribute_name = "tint"
            x = n.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1
            if b.links: l.new(b.links[0].from_socket, x.inputs[6])
            else: x.inputs[6].default_value = b.default_value
            l.new(a.outputs["Color"], x.inputs[7]); l.new(x.outputs[2], b)
        if kind == "foliage":
            for k in ("Metallic",):
                for q in list(p.inputs[k].links): l.remove(q)
                p.inputs[k].default_value = 0
            tl = n.new("ShaderNodeBsdfTranslucent"); src = p.inputs["Base Color"].links[0].from_socket if p.inputs["Base Color"].links else None
            src and l.new(src, tl.inputs[0]); mx = n.new("ShaderNodeMixShader"); mx.inputs[0].default_value = 0.46
            o = next(x for x in n if x.type == "OUTPUT_MATERIAL"); l.new(o.inputs[0].links[0].from_socket, mx.inputs[1]); l.new(tl.outputs[0], mx.inputs[2])
            l.new(mx.outputs[0], o.inputs[0])
        self.air(m)

    def stand_in(self, name):
        """A simple shape of the right size where a model is still missing."""
        lo, hi = models().get(name, (np.array([-0.3, 0, -0.3]), np.array([0.3, 1.2, 0.3]))); rng = np.random.default_rng(abs(hash(name)) % 999)
        c = lambda k, rgb, **q: self.mat.setdefault(k, None) or self.mat.__setitem__(k, self.paint(k, rgb, **q)) or self.mat[k]
        def ball(cx, cy, cz, rx, ry, rz, n=10, rough=0.25, tilt=0): 
            a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), np.linspace(0, np.pi, n)); k = 1 + rough * rng.uniform(-1, 1, a.shape)
            k[0] = k[0, 0]; k[-1] = k[-1, 0]
            v = np.stack([cx + rx * k * np.sin(b) * np.cos(a), cy + ry * k * np.cos(b), cz + rz * k * np.sin(b) * np.sin(a)], -1).reshape(-1, 3)
            j, i = np.meshgrid(np.arange(n - 1), np.arange(2 * n), indexing="ij"); q = lambda j, i: j * 2 * n + i % (2 * n)
            return v, np.stack([q(j, i), q(j, i + 1), q(j + 1, i + 1), q(j + 1, i)], -1).reshape(-1, 4)
        def box(x0, y0, z0, x1, y1, z1):
            v = np.array([(x, y, z) for y in (y0, y1) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))], float)
            return v, np.array([(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
        w = hi - lo; parts = []
        if name.startswith(("oak", "cypress")):
            cy = name[0] == "c"
            bark, leaf = c("bark", (0.10, 0.075, 0.055)), c("cypress" if cy else "oak leaf", (0.028, 0.045, 0.022) if cy else (0.055, 0.068, 0.026), bump=1.0, size=0.7, vary=0.5)
            parts.append((*box(-0.3, -0.5, -0.3, 0.3, hi[1] * 0.5, 0.3), bark))
            for k in range(9):
                a = rng.uniform(0, 6.28); d = rng.uniform(0.1, 0.5)
                parts.append((*ball(np.cos(a) * d * w[0] * 0.5 + (0.9 if cy else 0), hi[1] * rng.uniform(0.52, 0.8), np.sin(a) * d * w[2] * 0.5, w[0] * 0.24,
                        hi[1] * (0.10 if cy else 0.17), w[2] * 0.24), leaf))
        elif name.startswith(("shrub", "agave")):
            parts.append((*ball(0, hi[1] * 0.42, 0, w[0] * 0.5, hi[1] * 0.55, w[2] * 0.5, 9, 0.35), c("shrub", (0.075, 0.08, 0.04), bump=1, size=0.3, vary=0.5)))
        elif name.startswith(("rock", "outcrop", "seastack", "pebbles")):
            parts.append((*ball(0, (lo[1] + hi[1]) / 2, 0, w[0] / 2, w[1] / 2, w[2] / 2, 9, 0.22), c("rock", (0.30, 0.225, 0.155), bump=0.8, size=1.2, vary=0.3)))
        elif name.startswith("cliff"): parts.append((*box(lo[0], lo[1], lo[2], hi[0], hi[1] * 0.92, hi[2] * 0.6), c("rock", (0.30, 0.225, 0.155), bump=0.8, size=1.2, vary=0.3)))
        elif name.startswith("pole"): m = c("wood", (0.13, 0.095, 0.07)); parts += [(*box(-0.15, -1, -0.15, 0.15, 9.5, 0.15), m), (*box(-1.1, 8.7, -0.06, 1.1, 8.85, 0.06), m)]
        elif name.startswith(("sign", "chevron")):
            parts += [(*box(-0.04, -0.2, -0.04, 0.04, 2.2, 0.0), c("steel", (0.4, 0.4, 0.4), rough=0.5, metal=0.8)),
                    (*box(-0.38, 1.45, 0.0, 0.38, 2.25, 0.03), c("sign", (0.85, 0.55, 0.03), rough=0.5))]
        elif name == "guardrail":
            m = c("steel", (0.42, 0.42, 0.43), rough=0.45, metal=0.8)
            parts += [(*box(-0.1, 0.44, -2.02, 0.0, 0.76, 2.02), m), (*box(0.0, -0.6, -0.08, 0.15, 0.72, 0.08), m)]
        elif name == "bridge":
            m = c("concrete", (0.42, 0.39, 0.35), size=3)
            parts += [(*box(-5, -1.4, 0, 5, -0.02, 160), m), (*box(-5, 0, 0, -4.6, 0.95, 160), m), (*box(4.6, 0, 0, 5, 0.95, 160), m)]
        else: parts.append((*box(lo[0], max(lo[1], 0), lo[2], hi[0], hi[1], hi[2]), c("prop", (0.4, 0.3, 0.2))))
        V, F, M, mats, at = [], [], [], [], 0
        for v, f, m in parts:
            if m not in mats: mats.append(m)
            V.append(v); F.append(f + at); M += [mats.index(m)] * len(f); at += len(v)
        o = self.mesh("proxy_" + name, np.concatenate(V), np.concatenate(F), None, True)
        for m in mats: o.data.materials.append(m)
        o.data.polygons.foreach_set("material_index", np.array(M, np.int32)); self.sc.collection.objects.unlink(o); self.parts.objects.link(o); return o

    def scatter(self, name, o, P, Q, S, T):
        bpy = self.bpy; me = bpy.data.meshes.new(name); n = len(P); me.vertices.add(n)
        me.vertices.foreach_set("co", np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1).astype(np.float32).ravel())
        a = me.attributes.new("rot", "QUATERNION", "POINT")
        a.data.foreach_set("value", np.stack([Q[:, 3], Q[:, 0], -Q[:, 2], Q[:, 1]], -1).astype(np.float32).ravel())
        me.attributes.new("size", "FLOAT", "POINT").data.foreach_set("value", S.astype(np.float32))
        c = np.stack([(T >> 16 & 255) / 255, (T >> 8 & 255) / 255, (T & 255) / 255, np.ones(n)], -1)
        me.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", c.astype(np.float32).ravel()); ob = self.obj(name, me)
        g = bpy.data.node_groups.new(name, "GeometryNodeTree"); g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); N_, L = g.nodes, g.links
        i, out, ins, info = N_.new("NodeGroupInput"), N_.new("NodeGroupOutput"), N_.new("GeometryNodeInstanceOnPoints"), N_.new("GeometryNodeObjectInfo")
        info.inputs["Object"].default_value = o; info.inputs["As Instance"].default_value = True; f = N_.new("GeometryNodeInputNamedAttribute")
        f.data_type = "QUATERNION"; f.inputs["Name"].default_value = "rot"; s = N_.new("GeometryNodeInputNamedAttribute"); s.data_type = "FLOAT"
        s.inputs["Name"].default_value = "size"
        L.new(i.outputs[0], ins.inputs["Points"]); L.new(info.outputs["Geometry"], ins.inputs["Instance"])
        L.new(next(q for q in f.outputs if q.enabled), ins.inputs["Rotation"]); L.new(next(q for q in s.outputs if q.enabled), ins.inputs["Scale"])
        L.new(ins.outputs[0], out.inputs[0]); mod = ob.modifiers.new("scatter", "NODES"); mod.node_group = g; return ob

    def things(self, eyes):
        self.mat = {}; M = self.models(); self.M = M; t, P, Q, S, T = instances(); E = np.array(eyes)
        d = np.min([np.hypot(P[:, 0] - e[0], P[:, 2] - e[2]) for e in E], 0); missing = []
        for k in sorted(set(t)):
            m = t == k; lods = M.get(k)
            if not lods: missing.append(k); self.scatter(k, self.stand_in(k), P[m], Q[m], S[m], T[m]); continue
            small = k.startswith(("shrub", "agave", "rock", "pebbles")); use = sorted(q for q in lods if q < 3); a, b = (16, 60) if small else (45, 170)
            for i, q in enumerate(use):
                lo = (0, a, b)[i]; hi = (a, b, 1e9)[i] if i < len(use) - 1 else 1e9; w = m & (d >= lo) & (d < hi)
                if small: w &= d < 900
                if w.any(): self.scatter(f"{k}_{q}", lods[q], P[w], Q[w], S[w], T[w])
        log("things in place" + (f", stand-ins for {', '.join(missing)}" if missing else "")); self.wires(t, P, Q)

    def wires(self, t, P, Q):
        m = self.paint("wire", (0.02, 0.02, 0.02), 0.5); V, F, at = [], [], 0
        for line in self.W.get("poles", []):
            l = np.array(line)
            for v in ((-0.95, 9.1, 0), (0, 9.55, 0), (0.95, 9.1, 0)):
                u = Q[l][:, :3]; w = np.tile(np.array(v, float), (len(l), 1)); tt = 2 * np.cross(u, w); a = P[l] + w + Q[l][:, 3:] * tt + np.cross(u, tt)
                for p, q in zip(a[:-1], a[1:]):
                    L = np.hypot(q[0] - p[0], q[2] - p[2]); k = np.linspace(0, 1, 17)[:, None]; c = p * (1 - k) + q * k
                    c[:, 1] -= (0.2 + L * L * 0.00055) * 4 * k[:, 0] * (1 - k[:, 0]); n = len(c)
                    for off in ((0, 0.012, 0), (0.012, -0.008, 0), (-0.012, -0.008, 0)): V.append(c + off)
                    i = np.arange(n - 1)
                    F += [np.stack([at + a_ * n + i, at + a_ * n + i + 1, at + b_ * n + i + 1, at + b_ * n + i], -1) for a_, b_ in ((0, 1), (1, 2), (2, 0))]
                    at += 3 * n
        if V: self.mesh("wires", np.concatenate(V), np.concatenate(F), m)

    def grass(self, eye, look):
        """Tufts in front of the camera, thinned by the control map the way the engine does it."""
        for o in list(self.bpy.data.objects):
            if o.name.startswith("tuft"): self.bpy.data.objects.remove(o)
        M = self.M; kinds = [k for k in ("grass_tall_a", "grass_tall_b", "grass_oat_a", "grass_short_a") if k in M]
        if not kinds: return
        rng = np.random.default_rng(3); n = 150000; d = 78 * np.sqrt(rng.random(n)) ** 1.5; a = np.arctan2(look[2], look[0]) + rng.uniform(-1.05, 1.05, n)
        x, z = eye[0] + np.cos(a) * d, eye[2] + np.sin(a) * d; c = np.asarray(Image.open(os.path.join(OUT, "control.png")), float) / 255
        e = sample(self.g.edge, x, z)
        p = sample(c[..., 0], x, z) * (0.55 + 0.75 * sstep(-0.35, 0.35, fbm(x, z, 7, 2, seed=5))) * (1 - 0.85 * sample(c[..., 3], x,
                z)) * (1 - 0.6 * sample(c[..., 1], x, z)) * (1 - sample(self.l[..., 2], x, z)) * sstep(0.5, 2.6, e) * (sample(self.h, x, z) > 1.6)
        w = rng.random(n) < p; x, z, d = x[w], z[w], d[w]
        k = rng.choice(len(kinds), len(x), p=np.array([0.36, 0.3, 0.22, 0.12][: len(kinds)]) / sum([0.36, 0.3, 0.22, 0.12][: len(kinds)])); y = self.g.y(x, z)
        yaw = rng.uniform(0, 6.283, len(x)); q = np.stack([rng.normal(0, 0.05, len(x)), np.sin(yaw / 2), rng.normal(0, 0.05, len(x)), np.cos(yaw / 2)], -1)
        q /= np.linalg.norm(q, axis=1, keepdims=True); s = rng.uniform(0.8, 1.3, len(x)) * (1 + d / 90); v = rng.uniform(0.75, 1, len(x))
        T = (v * 255).astype(int) << 16 | (v * 250).astype(int) << 8 | (v * 235).astype(int)
        for i, name in enumerate(kinds):
            for far_ in (0, 1):
                m = (k == i) & ((d > 14) == bool(far_)); L = M[name]
                m.any() and self.scatter(f"tuft_{name}_{far_}", L[min(far_, max(L))], np.stack([x, y, z], -1)[m], q[m], s[m], T[m])

    def shoot(self, name, eye, to, fov):
        from mathutils import Vector
        bpy = self.bpy; cam = bpy.data.cameras.new("cam"); o = self.obj("cam", cam); cam.sensor_fit = "VERTICAL"; cam.angle = fov; cam.clip_start = 0.05
        cam.clip_end = 90000; b = lambda p: Vector((p[0], -p[2], p[1])); o.location = b(eye)
        o.rotation_euler = (b(to) - b(eye)).to_track_quat("-Z", "Y").to_euler(); self.sc.camera = o; self.grass(np.array(eye), np.array(to) - np.array(eye))
        f = os.path.join(DIR, name + ".png"); self.sc.render.filepath = f; bpy.ops.render.render(write_still=True); bpy.data.objects.remove(o)
        log("wrote", f)


def rider_camera(r, s, lane=1.5):
    """1.6 m above the road, four metres behind a rider at s, looking along the road."""
    a, b = max(s - 4.0, 0.0), min(s + 14.0, r.n - 1.0); e = np.array([float(v) for v in r.point(a, lane)]) + (0, 1.6, 0)
    t = np.array([float(v) for v in r.point(b, lane * 0.8)]) + (0, 1.15, 0)
    if s + 14 > r.n - 1: t = t + np.array([r.tx[-1], r.grade[-1], r.tz[-1]]) * (s + 14 - r.n + 1)
    return e, t


def render(kind, only, size, samples):
    r = load_road(); W = json.load(open(os.path.join(OUT, "world.json"))); jobs = []
    if kind == "views": jobs = [(f"v{i:02d}", *rider_camera(r, float(s)), np.radians(60)) for i, (_, s) in enumerate(VIEWS)]
    else: jobs = [(f"s{i:02d}", np.array([v["x"], v["y"], v["z"]]), np.array([v["tx"], v["ty"], v["tz"]]), np.radians(42)) for i, v in enumerate(W["shots"])]
    jobs = [j for i, j in enumerate(jobs) if not only or i in only]; st = Stage(size, samples); eyes = [j[1] for j in jobs]; st.land(eyes); st.road()
    st.things(eyes); log("scene ready")
    for name, e, t, f in jobs: st.shoot(name, e, t, f)


def sheet():
    r = load_road(); W = json.load(open(os.path.join(OUT, "world.json")))
    label = {f"v{i:02d}": f"{n}, {s} m" for i, (n, s) in enumerate(VIEWS)} | {f"s{i:02d}": "shot: " + v["name"] for i, v in enumerate(W.get("shots", []))}
    for k in "vs":
        fs = [f for f in sorted(glob.glob(os.path.join(DIR, k + "[0-9][0-9].png")))]
        if not fs: continue
        ims = [Image.open(f).convert("RGB") for f in fs]; w, h = 640, int(640 * ims[0].height / ims[0].width); c = 3
        out = Image.new("RGB", (c * w, ((len(ims) + c - 1) // c) * h)); dr = ImageDraw.Draw(out)
        for i, (f, im) in enumerate(zip(fs, ims)):
            x, y = i % c * w, i // c * h; out.paste(im.resize((w, h), Image.LANCZOS), (x, y))
            dr.text((x + 8, y + 6), label.get(os.path.basename(f)[:-4], ""), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0), font=ImageFont.load_default(size=17))
        p = os.path.join(DIR, f"sheet_{'views' if k == 'v' else 'shots'}.png"); out.save(p); log("wrote", p)


if __name__ == "__main__":
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d; size = tuple(int(v) for v in opt("--size", "800x450").split("x"))
    samples = int(opt("--samples", "20")); words = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    what = words[0] if words else "map"; nums = {int(v) for v in words[1:]}
    if what == "map": top()
    elif what == "sheet": sheet()
    else: render(what, nums, size, samples)
