"""Hoverboards of the aliens: public/assets/models/hover.glb.  hover_a (Zix) is a slim blade of dark ceramic with violet light lines and a
split tail, hover_b (Brugg) a thick slab of armour and pipes with orange emitters.

    tools/heavy.sh /opt/blenv/bin/python art/blender/hover.py sculpt      dense and low meshes of every part
    ... hover.py maps      unwrap, paint (one 1024 atlas for both boards)
    ... hover.py build     LODs, light sources, empties, GLB and .blend
    ... hover.py view      contact sheet
Blender axes: nose -Y, left +X, ground z = 0, deck top z = 0.34."""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_lib as R
import aliens_kit as K
from aliens_kit import V3, smin, smax, cone, ball, box, tube, cyl, bend, ss
from rider_lib import log, timer, save_npz, load_npz

TOP = .34


def sym(p): q = p.copy(); q[:, 0] = np.abs(q[:, 0]); return q


# ------------------------------------------------------------------------------------------------ Zix: the blade
def width_a(y): return np.interp(y, [-.525, -.505, -.46, -.38, -.25, -.05, .15, .30, .42, .505, .530], [.004, .030, .066, .105, .137, .150, .146, .150, .158, .150, .128])


def rise_a(y): return .030 * ss(-.36, -.53, y) ** 1.5 + .022 * ss(.36, .53, y) ** 1.4          # kicked nose and tail


def blade(p):
    q = sym(p); y = q[:, 1]; w = width_a(np.clip(y, -.525, .530)); z = q[:, 2] - rise_a(y); u = np.clip(q[:, 0] / np.maximum(w, .004), 0, 1.4)
    top = TOP - .0035 * (1 - u ** 2) * 0 + .006 * ss(.55, 1.0, u) - .0; th = .034 * (1 - .62 * u ** 2.2) * ss(-.545, -.40, y) ** .6 * ss(.60, .38, y) ** .5 + .009; low = TOP - .0 - th
    d = np.maximum(np.maximum(z - top, low - z), (q[:, 0] - w) * .92); d = smax(d, np.maximum(-.528 - y, y - .530), .006)
    slot = np.maximum(q[:, 0] - np.interp(y, [.26, .32, .54], [.0, .016, .040]), .262 - y); d = smax(d, -slot, .008)                                        # split tail
    keel = smax(np.maximum(np.abs(q[:, 0] - .078 - .02 * y) - .020 * ss(.45, .1, np.abs(y)), .0), np.maximum(z - low - .004, low - .016 - z) + 0, .004); d = smin(d, smax(np.abs(q[:, 0] - .070) - .019, np.maximum(np.maximum(z - low - .006, low - .013 - z), np.abs(y) - .37), .008), .010)
    return d


def blade_cut(p):
    q = sym(p); y = q[:, 1]; z = q[:, 2] - rise_a(y); d = blade(p); w = width_a(np.clip(y, -.525, .530))
    g = np.maximum(np.abs(q[:, 0] - w + .021) - .0036, np.abs(y) - .455 + .02); d = smax(d, -np.maximum(g, TOP + .001 - z), .0015)                                                  # channels of the light lines
    for c in (-.415, -.13, .13): d = smax(d, -np.maximum(np.abs(y - c + .30 * (q[:, 0] - .05)) - .0012, TOP - .0025 - z), .0012)                             # panel joints
    for c in (-.215, .215): r = np.hypot(q[:, 0], y - c); d = smax(d, -np.maximum(r - .046, .300 - z) if False else -np.maximum(np.maximum(r - .058, TOP - .070 - z), z - TOP + .024), .003)      # emitter wells below
    d = smax(d, -np.maximum(np.maximum(np.abs(q[:, 0] - .070) - .0055, np.abs(y) - .33), z - TOP + .0405), .002); return d


def emitter_a(p):
    d = np.full(len(p), 9.0)
    for c in (-.215, .215): q = p - V3(0, c, TOP - .036); r = np.hypot(q[:, 0], q[:, 1]); d = np.minimum(d, np.hypot(np.maximum(np.abs(r - .050) - .0035, 0), np.maximum(np.abs(q[:, 2]) - .009, 0)) - .0025); d = np.minimum(d, ball(q, (0, 0, .004), (.017, .017, .013)))
    for c in (-.215, .215):
        for a in (0, 1, 2): v = V3(np.cos(a * 2.094 + .5), np.sin(a * 2.094 + .5), 0); d = np.minimum(d, cone(p - V3(0, c, TOP - .036), V3(0, 0, 0), v * .049, .0038, .0030))
    return d


def grips_a(p):
    """Two pads of dark rubber where the feet stand, with raised chevrons."""
    q = sym(p); d = np.full(len(p), 9.0); z = p[:, 2] - TOP
    for c in (-.29, .235):
        e = np.maximum(np.maximum(q[:, 0] - width_a(np.clip(p[:, 1], -.5, .5)) + .036, np.abs(p[:, 1] - c) - .070), np.maximum(z - .0024 - rise_a(p[:, 1]), -.004 - z)); chev = np.maximum(np.abs(((p[:, 1] + .45 * q[:, 0]) / .017) % 1 - .5) * .017 - .0032, .0008 - z + rise_a(p[:, 1])); d = np.minimum(d, smax(e, -chev, .0008))
    return d


# ------------------------------------------------------------------------------------------------ Brugg: the slab
def half_b(y): return np.interp(y, [-.525, -.50, -.40, -.30, .34, .43, .505, .525], [.090, .112, .158, .170, .170, .160, .130, .118])


def slab_b(p):
    q = sym(p); y = q[:, 1]; w = half_b(y); z = q[:, 2]; low = .252 + .034 * ss(-.36, -.52, y) + .020 * ss(.40, .52, y); d = smax(np.maximum(q[:, 0] - w, np.maximum(-.52 - y, y - .52)), np.maximum(z - TOP + .010, low - z), .010); return smax(d, -np.maximum(np.maximum(np.abs(q[:, 0] - .172) - .018, np.abs(y) - .24), np.abs(z - .287) - .012), .004)


PLATES = [(-.405, .098, .148), (-.185, .103, .158), (.0375, .100, .158), (.255, .098, .158), (.435, .070, .142)]      # centre, half length, half width


def plates_b(p):
    """Cut plates bolted on top, gaps between them, worn corners; bent guards at nose and tail."""
    q = sym(p); z = p[:, 2]; d = np.full(len(p), 9.0)
    for k, (c, l, w) in enumerate(PLATES):
        y = p[:, 1] - c; e = np.maximum(np.abs(y + .012 * np.sin(k * 2.1) * p[:, 0] / .1) - l + .004, q[:, 0] - np.minimum(w, half_b(p[:, 1]) - .006)); e = np.maximum(e, (np.abs(y) + q[:, 0] - l - w + .026) * .7); d = np.minimum(d, smax(smax(e, np.abs(z - TOP + .007) - .007, .002), -np.maximum(np.maximum(np.abs(q[:, 0] - .052) - .007, np.abs(y) - l * .50), .338 - z) if k in (2,) else 0 * z - 9, .0015))
    for s, a in ((-1, .515), (1, .512)):
        y = p[:, 1] * s; g = np.maximum(np.maximum(np.abs(y - a) - .010, q[:, 0] - .100 - .2 * (a - y)), np.maximum(z - .352, .262 - z)); d = smin(np.where(np.abs(y - a) < .06, smax(g, (q[:, 0] + z - .352 - .085) * .7, .003), 9), d, .002)
    for c, l, w in PLATES:
        for sx in (-1, 1):
            for sy in (-1, 1): a = V3(sx * (min(w, float(half_b(c + sy * l * .75)) - .006) - .020), c + sy * (l - .024), TOP + .0005); d = np.minimum(d, ball(p, a, (.0076, .0076, .0048)))
    return d


def pipes_b(p):
    q = sym(p); d = tube(q, bend([(.120, -.455, .285), (.168, -.36, .283), (.186, -.24, .286), (.186, .0, .286), (.186, .24, .286), (.166, .37, .284), (.118, .47, .284)], 26), .0125)
    for y in (-.33, -.22, .0, .22, .33): x = float(np.interp(y, [-.36, -.24, .24, .37], [.168, .186, .186, .166])); d = smin(d, cyl(q, (x, y - .010, .286), (x, y + .010, .286), .0170, .002), .001); d = smin(d, box(q, (x - .018, y, .286), (.014, .007, .006), .002), .002)
    t = np.linspace(0, 1, 30); c = np.stack([.052 + .010 * np.sin(t * 9), -.40 + .80 * t, .243 + .004 * np.sin(t * 14)], 1); return np.minimum(d, tube(q, c, .0075))


def pods_b(p):
    """Two emitter drums and a tank below."""
    d = np.full(len(p), 9.0)
    for c in (-.275, .275):
        e = cyl(p, (0, c, .222), (0, c, .262), .098, .005); e = smax(e, -cyl(p, (0, c, .20), (0, c, .238), .078, .003), .002); e = smin(e, smax(cyl(p, (0, c, .226), (0, c, .240), .104, .003), -cyl(p, (0, c, .2), (0, c, .3), .09, .001), .002), .002); a = np.arctan2(p[:, 0], p[:, 1] - c); r = np.hypot(p[:, 0], p[:, 1] - c); e = np.minimum(e, np.maximum(np.maximum(np.abs(np.sin(a * 2)) * r - .0045, np.abs(p[:, 2] - .2285) - .0035), r - .080)); d = np.minimum(d, e)
        for k in range(8): v = V3(np.sin(k * .7854 + .3927) * .090, c + np.cos(k * .7854 + .3927) * .090, .2225); d = np.minimum(d, ball(p, v, (.0062, .0062, .0040)))
    e = cyl(p, (-.10, 0, .246), (.10, 0, .246), .022, .009)
    for x in (-.055, .055): e = smin(e, cyl(p, (x - .007, 0, .246), (x + .007, 0, .246), .0245, .002), .001)
    return np.minimum(d, e)


PARTS = [("a_blade", blade_cut, (-.17, -.55, .27), (.17, .555, .385), .0022, 4600, (1, .15), "ceramic"), ("a_emit", emitter_a, (-.07, -.29, .285), (.07, .29, .325), .0016, 1900, (1, .10), "dark"), ("a_grip", grips_a, (-.15, -.37, .33), (.15, .32, .36), .0011, 1100, (1, 0), "rubber"),
         ("b_slab", slab_b, (-.19, -.54, .24), (.19, .54, .35), .0032, 1000, (1, .20), "steel"), ("b_plates", plates_b, (-.19, -.55, .25), (.19, .55, .362), .0020, 3700, (1, .16), "paint"), ("b_pipes", pipes_b, (-.22, -.49, .22), (.22, .50, .315), .0020, 2100, (1, .14), "pipe"), ("b_pods", pods_b, (-.13, -.395, .205), (.13, .395, .28), .0020, 1900, (1, .13), "steel")]


def stage_sculpt(only=""):
    import dk
    dk.reset()
    for nm, fn, lo, hi, h, n, _, _ in PARTS:
        if only and nm not in only.split("+"): continue
        with timer(nm): v, f = K.iso(fn, lo, hi, h); v, f = K.keep_parts(v, f, .002); lv, lf = K.decimated(v, f, n); save_npz(f"hover_{nm}.npz", hv=v.astype(np.float32), hf=f, lv=lv, lf=lf); log(nm, len(f), "->", len(lf), v.min(0).round(3), v.max(0).round(3))


def sheet():
    S = K.Sheet("hover", ["x"])
    for nm, fn, lo, hi, h, n, lods, kind in PARTS: z = load_npz(f"hover_{nm}.npz"); hv = z["hv"].astype(float); p = S.add(nm, z["lv"], K.good(z["lv"], z["lf"]), "x", hi=(hv, z["hf"]), attrs=dict(cv=K.curvature(hv, z["hf"], h)), lods=lods, scale=1.0 if nm not in ("b_slab",) else .7, angle=50, hard=nm != "a_blade", chart=K.by_label(lambda c, n: np.where(n[:, 2] > 0, 0, 1), 5) if nm == "a_blade" else None); p["kind"] = kind
    return S


def stage_maps(size=1024):
    import dk, rider_tex as X, aliens_paint as Pa
    dk.reset(); S = sheet(); S.unwrap(size, 4); S.save("hover"); C = S.canvas(size); a = C.pos; n3 = X.noise3; bell = Pa.bell; ix = {"b": type("I", (), {})}
    for p in S.p:
        i = C.sel(p["name"]); q = a[i]; k = p["kind"]; m1, m2, f = n3(q, .06, 1, 3), n3(q, .014, 2, 3), n3(q, .0026, 3, 2)
        if k in ("ceramic", "dark"):
            Pa.ceramic(C, i, q, 0, (.20, .21, .25) if k == "ceramic" else (.17, .17, .20))
            if k == "ceramic":
                w = width_a(q[:, 1]); x = np.abs(q[:, 0]); up = C.n[i][:, 2] > .2; lam = np.sin((q[:, 0] * .35 + q[:, 1]) * 2 * np.pi / .011 + 5 * n3(q, .10, 9, 2)); C.col[i] *= (1 + .05 * lam)[:, None]; C.rough[i] -= .05; inl = (np.abs(x - w * .52 + .004) < .0035) & up & (np.abs(q[:, 1]) > .10); Pa.put(C, i, (.50, .46, .62), .75 * inl); C.metal[i] = .6 * inl; edge = ss(.012, .006, w - x) * up; Pa.put(C, i, (.34, .31, .46), .6 * edge)
                g = np.maximum(np.abs(q[:, 1] + .005) - .016, np.abs(np.abs(q[:, 0]) - .010 - np.abs(q[:, 1] + .005) * .8) - .0035); Pa.put(C, i, (.62, .60, .70), .8 * ss(.0006, -.0006, g) * up); sc = ss(.50, .62, n3(q * (1, .16, 1), .008, 12, 2)); Pa.put(C, i, (.40, .40, .46), .4 * sc * up); C.rough[i] += .14 * sc * up; pad = np.maximum(x - w + .037, np.minimum(np.abs(q[:, 1] + .29), np.abs(q[:, 1] - .235)) - .070); pad = ss(.001, -.001, pad) * up; chev = np.abs(((q[:, 1] + .45 * x) / .017) % 1 - .5) * .017 < .0032; Pa.put(C, i, (.19, .185, .20), pad); C.rough[i] = C.rough[i] * (1 - pad) + .9 * pad; C.h[i] += .0012 * pad * chev          # what is left of the pads far away
                dust = ss(.1, .7, m1 + .5 * m2) * up; Pa.put(C, i, (.50, .43, .35), .22 * dust); C.rough[i] += .10 * dust
        elif k == "rubber": C.col[i] = np.array([.19, .185, .20]) * (1 + .10 * m2)[:, None]; C.rough[i] = .90; C.h[i] += .00008 * f; Pa.cavity(C, i, .2, .6); Pa.put(C, i, (.46, .40, .33), .35 * ss(-.1, .7, m1 + .4 * m2)); Pa.put(C, i, (.34, .33, .34), .5 * ss(.2, .8, C.cv[i] + .4 * m2))
        else:
            paint = 0.0
            if k == "paint": pi = np.argmin(np.abs(q[:, 1:2] - np.array([c for c, _, _ in PLATES])), 1); paint = np.isin(pi, (0, 2, 4)).astype(float); hz = (np.abs(((q[:, 1] + q[:, 0]) / .050) % 1 - .5) < .25) & (pi == 4); 
            Pa.scrap(C, i, q, paint, {"steel": 10, "paint": 20, "pipe": 30}[k]); al = C.alpha[i].copy(); C.col[i] = C.col[i] * (1 - al[:, None]) + C.col[i] * al[:, None] * np.array([.92, .46, .16]); C.metal[i] = np.minimum(C.metal[i], .9)
            if k == "paint":
                Pa.put(C, i, (.20, .19, .18), .9 * hz * al); num = np.zeros(len(i)); heat = np.exp(-((np.hypot(q[:, 0], q[:, 1] + .29) - .02) / .05) ** 2); tread = np.abs(np.sin((q[:, 0] + q[:, 1]) * np.pi / .016)) * np.abs(np.sin((q[:, 0] - q[:, 1]) * np.pi / .016)); pl = np.isin(pi, (1, 3)); C.h[i] += .0012 * pl * ss(.62, .80, tread); Pa.put(C, i, (.70, .69, .66), .5 * pl * ss(.62, .80, tread)); C.rough[i] -= .08 * pl * ss(.7, .85, tread)
                sc = ss(.45, .58, n3(q * (.2, 1, 1), .010, 33, 2)); Pa.put(C, i, (.60, .59, .57), .55 * sc); C.metal[i] = np.maximum(C.metal[i], .7 * sc)
            if k == "pipe": Pa.put(C, i, (.66, .44, .27), .55 * (np.abs(q[:, 0]) < .09)); soot = ss(.30, .44, q[:, 1]); Pa.put(C, i, (.20, .18, .17), .6 * soot)
    C.alpha[:] = 1; import rider_lib; sd = [(p["v"], p["f"]) for p in S.p]
    return C.save("hover", tint=False, q_base=90, q_normal=88, q_orm=84)


HUE = dict(violet=.125, cyan=.375, orange=.625)


def lights(which, lod):
    """Emitters and light lines, uv into the shared picture of light sources (aliens.glow_image)."""
    out = []; m = (28, 9)[lod]
    def add(v, f, uv): out.append((np.asarray(v, float), np.asarray(f), np.asarray(uv, float)))
    def strip(pts, w, up, hue, n):
        q = K.bend(pts, (n, max(3, n // 4))[lod]); t = np.gradient(q, axis=0); s = np.cross(t, up); s /= np.linalg.norm(s, axis=1, keepdims=True); v = np.stack([q - s * w / 2, q + s * w / 2], 1).reshape(-1, 3); k = np.arange(len(q) - 1) * 2; f = np.vstack([np.stack([k, k + 1, k + 3], 1), np.stack([k, k + 3, k + 2], 1)]); g = R.face_normals(v, f); f = f if (g @ np.asarray(up, float)).sum() > 0 else f[:, ::-1]; uv = np.stack([np.repeat(np.linspace(.05, .45, len(q)), 2), np.tile([-.1, .1], len(q)) + HUE[hue]], 1)[f]; add(v, f, uv)
    def disc(c, r, sgn, hue=None, r0=0.0):
        t = np.linspace(0, 2 * np.pi, m, endpoint=False); e = np.stack([np.cos(t), np.sin(t), 0 * t], 1); i = np.arange(m); j = (i + 1) % m; v = np.vstack([c + e * r, c + e * r0 if r0 else [c]]); f = np.vstack([np.stack([i, j, j + m], 1), np.stack([i, j + m, i + m], 1)]) if r0 else np.stack([i, j, 0 * i + m], 1); f = f if (R.face_normals(v, f)[:, 2] * sgn).sum() > 0 else f[:, ::-1]
        uv = np.stack([.75 + (v[:, 0] - c[0]) / r * .235, .25 + (v[:, 1] - c[1]) / r * .235], 1)[f] if hue is None else np.stack([np.full(2 * m, .25), np.r_[np.full(m, -.1), np.full(m, .1)] + HUE[hue]], 1)[f]; add(v, f, uv)
    if which == "a":
        for s in (-1, 1):
            y = np.linspace(-.425, .425, 40); strip(np.stack([s * (width_a(y) - .021), y, TOP + rise_a(y) + .0022 + 0 * y], 1), .0062, (0, 0, 1), "violet", 40); strip(np.stack([s * .070 + 0 * y[:12], np.linspace(-.32, .32, 12), np.full(12, TOP - .0418)], 1), .0090, (0, 0, -1), "violet", 12)
            y = np.linspace(.30, .515, 10); strip(np.stack([s * (np.interp(y, [.26, .32, .54], [.0, .016, .040]) - .0005), y, TOP + rise_a(y) - .008], 1), .0080, (s * -1.0, 0, .25), "cyan", 10)
        for c in (-.215, .215): disc(V3(0, c, TOP - .0335), .0465, -1, "violet", .0175)
    else:
        for c in (-.275, .275): disc(V3(0, c, .2365), .0775, -1)
        for s in (-1, 1): strip([(s * .0520, -.012, .3360), (s * .0520, .0375, .3360), (s * .0520, .087, .3360)], .0120, (0, 0, 1), "orange", 6); strip([(s * .1545, -.236, .287), (s * .1545, .0, .287), (s * .1545, .236, .287)], .0200, (s, 0, 0), "orange", 8)
        strip([(-.070, .5235, .306), (0, .5235, .306), (.070, .5235, .306)], .0150, (0, 1, 0), "orange", 6)
    off = np.cumsum([0] + [len(v) for v, _, _ in out]); return np.vstack([v for v, _, _ in out]), np.vstack([f + o for (_, f, _), o in zip(out, off)]), np.vstack([u for _, _, u in out])


def stage_build():
    import bpy, dk, rider_build as Rb, rider_skin as Sk, aliens
    from scipy.spatial import cKDTree
    dk.reset(); S = sheet(); S.load("hover"); t = tuple(os.path.join(R.WORK, "hover_" + e) for e in ("base.webp", "normal.jpg", "orm.jpg")); mats = {"hover": dk.material("hover", *t), "glow": dk.material("glow", base=aliens.glow_image("hover"), shader="glow", rough=1.0, extra={"dk_glow": 7.0})}; objs = []
    for w in "ab":
        ref = None; T = K.Sheet("hover", ["x"]); T.p = [p for p in S.p if p["name"].startswith(w + "_")]
        for lod in (0, 1):
            p = T.part(lod)
            if lod == 0: ao = Sk.occlusion(p["v"], p["n"], [(p["v"], p["f"])], rays=48, reach=.14, short=.006); ref = (cKDTree(np.c_[p["v"], p["n"] * .02]), ao)
            else: d, i = ref[0].query(np.c_[p["v"], p["n"] * .02], k=3); ao = ref[1][i].mean(1)
            v, f, uv = lights(w, lod); g = dict(v=v, f=f, uv=uv, n=R.vertex_normals(v, f), W=np.zeros((len(v), 1)), mat="glow"); p["ao"] = ao; o = Rb.skinned(f"hover_{w}_LOD{lod}", [p, g], ["x"], mats); [o.vertex_groups.remove(x) for x in list(o.vertex_groups)]; objs.append(o); log(o.name, len(p["f"]), "+", len(f), v.min(0).round(3))
    for n, y in (("glow_f", -.245), ("glow_r", .245)): e = bpy.data.objects.new(n, None); e.location = (0, y, .222); e.empty_display_size = .05; dk.link(e); objs.append(e)
    dk.export_glb("hover.glb", objs); dk.save_blend("hover.blend")


def stage_view(engine="CYCLES"):
    import bpy, dk
    from PIL import Image
    bpy.ops.wm.open_mainfile(filepath=os.path.join(dk.BLEND, "hover.blend")); m = bpy.data.materials["glow"]; b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); t = next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"); m.node_tree.links.new(t.outputs["Color"], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = 5
    for w in "ab":
        o = bpy.data.objects[f"hover_{w}_LOD0"]; o.location = (-.27 if w == "a" else .27, 0, 0); l = bpy.data.objects[f"hover_{w}_LOD1"]; l.location = (-.27 if w == "a" else .27, 0, 0); l.hide_render = True
    dk.golden_hour(sun_azimuth=50); dk.preview(os.path.join(R.WORK, "hover_top.png"), target=(0, 0, .30), dist=1.75, views=((30, 34), (160, 24)), res=(500, 400), lens=50, samples=16)
    bpy.data.objects["dk_ground"].hide_render = True; dk.preview(os.path.join(R.WORK, "hover_low.png"), target=(0, 0, .28), dist=1.6, views=((35, -32),), res=(500, 400), lens=50, samples=16, cols=1)
    for w in "ab": bpy.data.objects[f"hover_{w}_LOD0"].hide_render = True; bpy.data.objects[f"hover_{w}_LOD1"].hide_render = False
    dk.preview(os.path.join(R.WORK, "hover_lod.png"), target=(0, 0, .30), dist=1.75, views=((30, 34),), res=(500, 400), lens=50, samples=12, cols=1); s = Image.new("RGB", (1000, 800)); s.paste(Image.open(os.path.join(R.WORK, "hover_top.png")), (0, 0)); s.paste(Image.open(os.path.join(R.WORK, "hover_low.png")), (0, 400)); s.paste(Image.open(os.path.join(R.WORK, "hover_lod.png")), (500, 400)); s.save(os.path.join(R.WORK, "hover.png"))


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        with timer(st): {k[6:]: v for k, v in globals().items() if k.startswith("stage_")}[st.split(":")[0]](*st.split(":")[1:])
