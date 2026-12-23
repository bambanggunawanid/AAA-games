"""Builds the roadside crowd public/assets/models/crowd.glb: fan_a .. fan_h with three levels of detail on one 2048 atlas.

    tools/heavy.sh /opt/blenv/bin/python art/blender/fans.py <stage>[,<stage>] [letters]

Stages (each caches its result in $DK_WORK, so one can be redone alone):
    make   body from the MakeHuman data, pose, draped clothes, hair, shoes, hats, props as detailed meshes      (per letter)
    touch  the same without clothes: skin, hair and hats again, into the stored garments                      (per letter)
    low    light meshes LOD0 and LOD2 with their own texture coordinates                                       (per letter)
    pack   the islands of one person into his ninth of the atlas; `far` does the LOD2 of all eight             (per letter)
    bake   occlusion, normals and painted surfaces of one person into the atlas                                (per letter)
    build  atlas files, LOD1, arm weights, GLB and .blend
    shape / view   contact sheets: Workbench of the detailed meshes / Cycles of the finished file
"""
from __future__ import annotations
import os, sys, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_lib as R
from rider_lib import log, timer, cache
import fans_kit as K
from fans_cast import CAST

ALL = "abcdefgh"; SIZE = int(os.environ.get("FANS_SIZE", 2048))
LETTERS = os.environ.get("FANS", "abcdefgh")


def GLB():
    """The real file for the full cast, a trial file in $DK_WORK for a part of it (FANS=ab)."""
    import dk
    return os.path.join(dk.MODELS, "crowd.glb") if LETTERS == ALL else cache("crowd.glb")


def put(name, obj): a = np.empty((), object); a[()] = obj; np.save(cache(name + ".npy"), a, allow_pickle=True)
def get(name): return np.load(cache(name + ".npy"), allow_pickle=True).item()


def stage_make(c):
    from fans_make import Maker
    with timer("body " + c): mk = Maker(K.Body(CAST[c]))
    with timer("dress " + c): ps = mk.dress()
    put(f"make_{c}", dict(pieces=[dict(p) for p in ps], C0=mk.C0, hs=mk.hs, eye=mk.B.H.eye, sx=mk.B.H.sx, y0=mk.B.H.y0, S=mk.S, E=mk.E, Wr=mk.Wr, waist=mk.waist, crotch=mk.crotch, neck=mk.neck, k=mk.k, foot=mk.B.rig.head("foot_l"), line=(list(mk.LINE[0]), list(mk.LINE[1])), shoulder=(mk.B.at("upperarm_r"), mk.B.at("upperarm_l"))))
    v = np.vstack([p["m"]["v"] for p in ps]); log(c, "pieces", len(ps), "triangles", sum(len(p["m"]["f"]) for p in ps), "box", v.min(0).round(2), v.max(0).round(2), "shoulders", mk.B.at("upperarm_r").round(3), mk.B.at("upperarm_l").round(3))


def stage_touch(c):
    """Skin, hair, beard and hats alone, into the finished clothes of stage make."""
    from fans_make import Maker, Piece
    z = get(f"make_{c}"); mk = Maker(K.Body(CAST[c])); new = {"hair": lambda: mk.hair(mk.spec["hair"]), "beard": mk.beard, "mustache": mk.mustache}
    for p in z["pieces"]:
        if p["name"] in new: p["m"] = new[p["name"]]()
        if p["name"] == "hat": p["m"], p["low"] = mk.hat(mk.spec["hat"], 56), mk.hat(mk.spec["hat"], 14)
    mine = lambda p: p["kind"] in ("skin", "inner", "eye", "teeth", "tongue"); mk.pieces = [Piece(p) for p in z["pieces"] if p["kind"] in ("shirt", "bodice", "hood", "collar", "scarf", "shorts", "jeans", "denim", "trousers", "skirt", "dress_skirt")]; n = len(mk.pieces); mk.skin(mk.spec["prop"] == "foam"); z["pieces"] = [p for p in z["pieces"] if not mine(p)] + [dict(p) for p in mk.pieces[n:]]
    put(f"make_{c}", z); log("touch", c, {p["name"]: len(p["m"]["f"]) for p in z["pieces"] if p["name"] in new})


TONES = dict(skin=(.78, .55, .42), hair=(.2, .14, .1), shirt=(.75, .72, .66), bodice=(.75, .72, .66), dress_skirt=(.75, .72, .66), collar=(.8, .77, .7), hood=(.7, .67, .62), scarf=(.7, .4, .2), hat=(.6, .3, .2), glasses=(.05, .05, .05), sneaker=(.8, .78, .72), eye=(.95, .95, .95), teeth=(.95, .93, .88), inner=(.3, .08, .08), tongue=(.6, .2, .2), beard=(.6, .57, .54), foam=(.9, .65, .15))


def stage_shape(letters, views=((0, 3), (-55, 4), (170, 6)), name="shape", dist=9.0, tz=1.0, res=(330, 480), lens=125, pick=None):
    """Detailed meshes in plain colours."""
    import bpy, dk
    dk.reset(); shots = []; from PIL import Image
    for c in letters:
        for o in list(bpy.data.objects): bpy.data.objects.remove(o)
        z = get(f"make_{c}")
        for p in z["pieces"]:
            o = K.bl(p["name"], p["m"]); mt = bpy.data.materials.new(p["name"]); mt.diffuse_color = (*TONES.get(p["kind"], (.42, .44, .5)), 1); o.data.materials.append(mt)
        s = bpy.context.scene; tgt = (0, 0, tz) if pick is None else (0, -0.03, max(p["m"]["v"][:, 2].max() for p in z["pieces"] if p["name"] == "skin") * 0 + float(np.mean(z["shoulder"], 0)[2]) + 0.17)
        s.render.engine = "BLENDER_WORKBENCH"; s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.color_type = "MATERIAL"; s.render.resolution_x, s.render.resolution_y = res; s.render.image_settings.file_format = "PNG"
        for a, e in views: dk.camera_to(tgt, dist, a, e, lens); s.render.filepath = cache("_s.png"); bpy.ops.render.render(write_still=True); shots.append(Image.open(cache("_s.png")).convert("RGB").copy())
    n = len(views); cols = n; rows = -(-len(shots) // cols); im = Image.new("RGB", (cols * res[0], rows * res[1]))
    for i, q in enumerate(shots): im.paste(q, (i % cols * res[0], i // cols * res[1]))
    if im.width > 1000: im = im.resize((1000, int(im.height * 1000 / im.width)), Image.LANCZOS)
    im.save(cache(name + ".png")); log("sheet", cache(name + ".png"))


# ------------------------------------------------------------------------------------------------ light meshes
def from_obj(o):
    """Triangles of a Blender object as a mesh dict; the object is removed."""
    import bpy
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); f = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("vertices", f); li = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("loops", li); uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v)
    out = K.mesh(v.reshape(-1, 3), f.reshape(-1, 3), uv.reshape(-1, 2)[li].reshape(-1, 3, 2)); bpy.data.objects.remove(o); return out


def decimate(m, target, weight=None, factor=3.0):
    """Collapse to about `target` triangles; texture coordinates travel along. weight (per vertex, 0..1) keeps detail."""
    import bpy, dk
    if len(m["f"]) <= target: return dict(m)
    o = dk.mesh_from_arrays("dec", m["v"], m["f"], uvs=m["uv"].reshape(-1, 2)); md = o.modifiers.new("d", "DECIMATE"); md.ratio = target / len(m["f"]); md.use_collapse_triangulate = True
    if weight is not None:
        g = o.vertex_groups.new(name="w"); q = np.round(weight, 1)
        for w in np.unique(q): g.add(np.where(q == w)[0].tolist(), float(w), "REPLACE")
        md.vertex_group = "w"; md.vertex_group_factor = factor
    dk.apply_mods(o); return from_obj(o)


def unwrap(m, angle=72):
    import bpy, dk
    o = dk.mesh_from_arrays("uw", m["v"], m["f"], uvs=np.zeros((len(m["f"]) * 3, 2))); bpy.context.view_layer.update(); dk.smart_uv(o, angle, 0.01); return from_obj(o)


def clean(m):
    """Blender drops doubled and empty triangles when it takes a mesh over: do that once, before anything counts triangles."""
    import dk
    return from_obj(dk.mesh_from_arrays("cl", m["v"], m["f"], uvs=m["uv"].reshape(-1, 2)))


def corner_islands(f, uv):
    """Island number per triangle: corners joined where vertex and texture coordinate agree."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    key = np.concatenate([f.reshape(-1, 1), np.round(uv.reshape(-1, 2) * 1e5).astype(np.int64)], 1); _, i = np.unique(key, axis=0, return_inverse=True); i = i.ravel().reshape(-1, 3); n = i.max() + 1; e = np.concatenate([i[:, [0, 1]], i[:, [1, 2]]]); return connected_components(sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1][i[:, 0]]


def to_metres(m, dens):
    """Scale every island so that texture units are metres times the wanted density (scalar or per triangle)."""
    f, uv = m["f"], m["uv"].copy(); isl = corner_islands(f, uv); v = m["v"]; a3 = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1); d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); dens = np.broadcast_to(dens, (len(f),))
    for k in np.unique(isl): q = isl == k; uv[q] = (uv[q] - uv[q].reshape(-1, 2).mean(0)) * np.sqrt(a3[q].sum() / max(a2[q].sum(), 1e-12)) * dens[q].mean()
    return dict(m, uv=uv)


OWN_UV = ("skin", "shirt", "bodice", "shorts", "jeans", "denim", "trousers", "skirt", "dress_skirt", "collar")


def fill_face(m, headw):
    """Lids over the open eyes and mouth, so that the light head is closed; the picture on them comes from what lies behind."""
    loops, m = R.boundary_loops(m["f"]), dict(m); eyes, mouth, F, U, V, P = [], None, [], [], [], []; nv = len(m["v"]); fl = m["f"].ravel(); order = np.argsort(fl, kind="stable"); at = lambda L: m["uv"].reshape(-1, 2)[order[np.searchsorted(fl[order], L)]]
    for L in loops:
        p = m["v"][L]; ln = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1).sum()
        if len(L) < 12 or headw[L].min() < 0.5 or ln > 0.32: continue
        if abs(m["p0"][L, 0].mean()) > 0.012: eyes.append(m["p0"][L])
        else: mouth = m["p0"][L]
        c = nv + len(V); V.append(p.mean(0)); P.append(m["p0"][L].mean(0)); u = at(L); uc = u.mean(0)
        for i in range(len(L)): j = (i + 1) % len(L); F.append((L[j], L[i], c)); U.append((u[j], u[i], uc))
    if V:
        n = len(V); m["v"] = np.vstack([m["v"], V]); m["p0"] = np.vstack([m["p0"], P]); m["f"] = np.vstack([m["f"], F]); m["uv"] = np.concatenate([m["uv"], np.array(U)])
        for k in ("wr", "wl", "ed"): m[k] = np.r_[m[k], np.zeros(n)]
    log("  closed", len(eyes), "eyes,", "mouth" if mouth is not None else "no mouth"); return m, eyes, mouth, np.r_[headw, np.ones(len(V))]


def far_body(ps, target, neck):
    """One closed skin over everything, for the smallest level of detail."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    rng = np.random.default_rng(1); P = []
    for p in ps:
        m = p["m"]; f = m["f"]; v = m["v"]; a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; n = int(a.sum() / 0.006 ** 2 * 1.2) + 50; t = rng.choice(len(f), n, p=a / a.sum()); b = rng.dirichlet((1, 1, 1), n); P.append(np.einsum("nk,nkj->nj", b, v[f[t]]))
    P = np.vstack(P); h = 0.014; lo = P.min(0) - 0.13; n = np.ceil((P.max(0) + 0.13 - lo) / h).astype(int) + 1; near = np.ones(n, bool); near[tuple(np.round((P - lo) / h).astype(int).T)] = False; d = ndi.distance_transform_edt(near) * h; shell = d < 0.021; lab, _ = ndi.label(~shell); solid = lab != lab[0, 0, 0]
    for i in range(n[2]): solid[:, :, i] = ndi.binary_fill_holes(solid[:, :, i])                         # nothing hollow: skirts, sleeves
    wide = ndi.distance_transform_edt(~solid) * h < 0.030; solid = (ndi.distance_transform_edt(wide) * h > 0.030) | solid; sd = ndi.distance_transform_edt(solid) - ndi.distance_transform_edt(~solid); D = ndi.gaussian_filter(-(sd * h - 0.013), 1.1); v, f, _, _ = marching_cubes(D, 0.0, spacing=(h,) * 3); v = v + lo
    if np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0: f = f[:, ::-1]
    v[:, 2] = np.maximum(v[:, 2], 0.0); m = K.biggest(K.mesh(v, f), 0.3)
    # the head gets its own little ball drawn over whatever is there (hair, hat), the rest is collapsed without it
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    q = m["v"]; box = lambda p: (np.abs(p[:, 0]) < 0.19) & (p[:, 1] > -0.27) & (p[:, 1] < 0.24); hd = q[box(q) & (q[:, 2] > neck + 0.02) & (np.linalg.norm(q - (0, -0.02, neck + 0.12), axis=1) < 0.30)]; c = np.array([0.5 * (hd[:, 0].min() + hd[:, 0].max()), -0.035, 0.5 * (neck + hd[:, 2].max()) + 0.01]); bvh = BVHTree.FromPolygons(m["v"].tolist(), m["f"].tolist(), all_triangles=True); G = []
    for a in np.radians([-62, -30, 2, 34, 63]):
        row = []
        for t in np.linspace(0, 2 * np.pi, 7, endpoint=False):
            d = np.array([np.sin(t) * np.cos(a), -np.cos(t) * np.cos(a), np.sin(a)]); h = bvh.ray_cast((c + d * 0.24).tolist(), (-d).tolist(), 0.20); row.append(c + d * (max(0.24 - h[3], 0.05) * 1.05 if h[3] is not None else 0.08))
        G.append(row)
    G = np.array(G); top = G[-1].mean(0); h = bvh.ray_cast((c + (0, 0, 0.30)).tolist(), (0, 0, -1), 0.28); top[2] = c[2] + 0.30 - h[3] if h[3] is not None else top[2] + 0.03; head = K.grid(G, True); n = len(G[0]); r = 7 * 4; cap = K.mesh(np.vstack([G[-1], top]), [[k, (k + 1) % n, n] for k in range(n)]); head = K.weld(K.merge([head, cap])); fc = np.cross(head["v"][head["f"][:, 1]] - head["v"][head["f"][:, 0]], head["v"][head["f"][:, 2]] - head["v"][head["f"][:, 0]])
    if np.einsum("ij,ij->", fc, head["v"][head["f"]].mean(1) - c) < 0: head["f"] = head["f"][:, ::-1]; head["uv"] = head["uv"][:, ::-1]
    s = np.where(box(q) & (np.linalg.norm(q - c, axis=1) < 0.32), neck + 0.035 - q[:, 2], 1.0); body = K.biggest(K.clip(m, s), 0.3); e = R.edges_of(body["f"]); body["v"] = R.smooth(body["v"], e, 6, 0.5, taubin=True); return K.merge([decimate(body, target - len(head["f"])), head])


def planar(m, dens):
    """Front and back pictures: triangles are laid out by the side they face."""
    v, f = m["v"], m["f"]; n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); back = n[:, 1] > 0; uv = v[f][:, :, [0, 2]].copy(); uv[back, :, 0] = -uv[back, :, 0] + 5.0; return dict(m, uv=uv * dens)


def stage_low(c):
    import dk
    from rider_skin import ray_hidden, spread_rings
    dk.reset(); z = get(f"make_{c}"); out = []
    with timer("low " + c):
        use = [p for p in z["pieces"] if not p.get("bake_only")]; fixed = sum(len(p["low"]["f"]) for p in use if p["low"] is not None); room = min(1.0, (2385 - fixed) / sum(p["tris"] for p in use if p["low"] is None))
        for p in use:
            p["tris"] = int(p["tris"] * room)
            m = p["m"]; w = None
            if p["low"] is not None: lm = dict(p["low"])
            else:
                if p["kind"] == "skin": m, z["lids"], z["mouth"], hw = fill_face(m, p["headw"]); front = (np.r_[m["p0"]][:, 1] < z["C0"][1] - 0.01); w = np.clip(0.15 + 0.85 * hw * front + 0.25 * np.r_[p["handw"], np.zeros(len(hw) - len(p["handw"]))], 0, 1)
                elif p["name"] in ("pants", "skirt") and p["kind"] != "dress_skirt":        # nothing is kept that a shirt covers for good
                    top = next(q for q in z["pieces"] if q["name"] == "shirt")["m"]; n = R.vertex_normals(m["v"], m["f"]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); hid = ray_hidden(m["v"] - n * 0.004, n, [(top["v"], top["f"])], 0.14); far = spread_rings(~hid, R.edges_of(m["f"]), 0.06, m["v"]); keep = far < 0.045; m = dict(m); m["v"] = m["v"] - n * (0.006 * hid)[:, None]; m = K.take(m, np.where(keep[m["f"]].all(1))[0]); w = 0.35 + 0.65 * (m["ed"] < 0.004)
                elif p["kind"] in OWN_UV: w = 0.15 + 0.85 * (m["ed"] < 0.004)           # hems keep their line
                lm = decimate(m, p["tris"], w); k = 0
                while len(lm["f"]) > 1.06 * p["tris"] and k < 6: k += 1; m = dict(m, v=R.smooth(m["v"], R.edges_of(m["f"]), 8, 0.5)); lm = decimate(m, p["tris"], w)          # rough curls resist collapsing
                if p["kind"] not in OWN_UV: lm = unwrap(lm)
            d = p["dens"]
            if p["kind"] == "skin": q = R.Surface(m["v"], m["f"]); t, b, _ = q.query(lm["v"][lm["f"]].mean(1)); hd = q.interp(hw, t, b); d = 0.80 + 1.6 * (hd > 0.5)
            lm = to_metres(lm, d) if p["kind"] not in ("sign", "flag") else dict(lm, uv=lm["uv"] * (np.array([.66, .46]) if p["kind"] == "sign" else np.array([.40, .26])) * d + (0, 0)); 
            if p["kind"] in ("sign", "flag"): lm = to_metres(lm, d)
            out.append(dict(name=p["name"], kind=p["kind"], m=clean(lm), far=p.get("far", True)))
        solid = [p for p in z["pieces"] if not p.get("bake_only") and p["name"] not in ("sign", "stick", "flag", "strap", "earrings", "glasses")]; far = planar(far_body(solid, 164 if c in "ad" else 180, float(np.mean(z["shoulder"], 0)[2]) + 0.05 * z["k"]), 0.30)
        for p in z["pieces"]:
            if p["name"] in ("sign", "flag"):
                q = p["low"]; v = q["v"][q["f"][:, 0]]; g = p["m"]; nx = 25 if p["name"] == "sign" else 41; nz = 19 if p["name"] == "sign" else 25; k = [0, nx - 1, nx * nz - 1, nx * (nz - 1)]; a = g["v"][:nx * nz][k]; mid = g["v"][:nx * nz][[nx // 2, nx * (nz - 1) + nx // 2]]; fr = [[0, 4, 5], [0, 5, 3], [4, 1, 2], [4, 2, 5]]; V = np.vstack([a, mid]); W_ = (1, .7) if p["name"] == "sign" else (1, .65); u = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (.5, 1)], float) * W_; F = np.array(fr); nn = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]); want = R.vertex_normals(g["v"], g["f"])[nx * (nz // 2) + nx // 2]; F = F if nn @ want > 0 else F[:, ::-1]
                far = K.merge([far, to_metres(K.mesh(V, F, u[F]), .42), to_metres(K.mesh(V - want * 0.006, F[:, ::-1], u[F[:, ::-1]] + (3, 0)), .42)])
        far = clean(far); put(f"make_{c}", z); put(f"low_{c}", dict(pieces=out, far=far)); log(c, {p["name"]: len(p["m"]["f"]) for p in out}, "LOD0", sum(len(p["m"]["f"]) for p in out), "LOD2", len(far["f"]))


def pack(ms):
    """Islands of several meshes into the unit square; returns one (m,3,2) array per mesh."""
    import bpy, dk
    dk.reset(); m = K.merge(ms); uv = m["uv"]; tw = lambda a: 0.5 * np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])).sum(); s = 0.8 / np.sqrt(tw(uv)); o = dk.mesh_from_arrays("all", m["v"], m["f"], uvs=(uv * s).reshape(-1, 2)); dk.select(o); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="ANY", scale=True, margin_method="FRACTION", margin=0.0045, shape_method="CONCAVE"); bpy.ops.object.mode_set(mode="OBJECT"); a = np.empty(len(uv) * 6, np.float32); o.data.uv_layers.active.data.foreach_get("uv", a); a = a.reshape(-1, 3, 2).astype(float); lo, hi = a.min((0, 1)), a.max((0, 1)); a = (a - lo) / (hi - lo).max() * 0.990 + 0.005; log("islands", corner_islands(m["f"], uv).max() + 1, "area", tw(uv).round(2), "filled", tw(a).round(3), "metres per texel at density 1:", np.round(np.sqrt(tw(uv) / tw(a)) / (SIZE / 3), 5)); i = 0; out = []
    for q in ms: out.append(a[i:i + len(q["f"])]); i += len(q["f"])
    return out


CELL = lambda i: np.array([i % 3, 2 - i // 3]) / 3.0


def stage_pack(c):
    """One person into his own ninth of the atlas."""
    with timer("pack " + c): put(f"pack_{c}", [a / 3 + CELL(ALL.index(c)) for a in pack([p["m"] for p in get(f"low_{c}")["pieces"]])])


def stage_far():
    """The far levels of all eight share the last ninth."""
    fs = {c: get(f"low_{c}")["far"] for c in LETTERS}; a = pack(list(fs.values())); put("pack_far", {c: q / 3 + CELL(8) for c, q in zip(fs, a)})


# ------------------------------------------------------------------------------------------------ baking


def vertex_ao(m, reach=0.40, samples=14):
    """Cycles occlusion straight into the vertices of the detailed person."""
    import bpy, dk
    dk.reset(); o = dk.mesh_from_arrays("ao", m["v"], m["f"]); at = o.data.color_attributes.new(name="ao", type="FLOAT_COLOR", domain="POINT"); o.data.color_attributes.active_color = at; bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.002)); s = bpy.context.scene; w = bpy.data.worlds.new("w"); s.world = w; w.light_settings.distance = reach; mt = bpy.data.materials.new("m"); mt.use_nodes = True; o.data.materials.append(mt); s.render.engine = "CYCLES"; s.cycles.samples = samples; s.render.bake.target = "VERTEX_COLORS"; dk.select(o); bpy.ops.object.bake(type="AO"); at = o.data.color_attributes["ao"]; a = np.empty(len(m["v"]) * 4, np.float32); at.data.foreach_get("color", a); a = np.clip(a.reshape(-1, 4)[:, 0].astype(float), 0, 1); return R.smooth(a, R.edges_of(m["f"]), 5, 0.5)


class High:
    """The detailed pieces, ready to be asked by ray."""

    def __init__(self, c, z, ps):
        from mathutils.bvhtree import BVHTree
        self.z, self.sp, self.ps = z, CAST[c], ps; self.bvh = [BVHTree.FromPolygons(p["m"]["v"].tolist(), p["m"]["f"].tolist(), all_triangles=True) for p in ps]; self.n = []; self.names = [p["name"] for p in ps]
        for p in ps: n = R.vertex_normals(p["m"]["v"], p["m"]["f"]); self.n.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))

    def shoot(self, P, D, front, back, idx, nearest=True):
        """First surface met from outside, among the pieces idx: piece, triangle, point."""
        n = len(P); pi, tr, hit = -np.ones(n, int), np.zeros(n, int), P.copy(); O = (P + D * front).tolist(); Q = (-D).tolist(); L = front + back; tools = [(i, self.bvh[i].ray_cast) for i in idx]; near = [(i, self.bvh[i].find_nearest) for i in idx]; PL = P.tolist()
        for k in range(n):
            best = L; o, q = O[k], Q[k]
            for i, ray in tools:
                h, nn, t, d = ray(o, q, best)
                if t is not None and d < best and nn[0] * q[0] + nn[1] * q[1] + nn[2] * q[2] < 0.05: best = d; pi[k] = i; tr[k] = t; hit[k] = h
            if pi[k] < 0 and nearest:
                b2 = 9.0
                for i, fn in near:
                    h, nn, t, d = fn(PL[k])
                    if t is not None and d < b2: b2 = d; pi[k] = i; tr[k] = t; hit[k] = h
        return pi, tr, hit

    def surface(self, pi, tr, hit):
        """Paint and shape at the hit points."""
        import fans_paint as F
        from scipy.spatial import cKDTree
        n = len(pi); col, tint, rough, h, nw, ao = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, 3)), np.ones(n); z = self.z
        for i in np.unique(pi):
            q = np.where(pi == i)[0]; p = self.ps[i]; m = p["m"]; f = m["f"][tr[q]]; A, B, C = (m["v"][f[:, j]] for j in range(3)); e0, e1, e2 = B - A, C - A, hit[q] - A; d00, d01, d11, d20, d21 = ((x * y).sum(1) for x, y in ((e0, e0), (e0, e1), (e1, e1), (e2, e0), (e2, e1))); den = np.maximum(d00 * d11 - d01 * d01, 1e-18); b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1); b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1); b = np.stack([1 - b1 - b2, b1, b2], 1); g = lambda a: np.einsum("nk,nk...->n...", b, np.asarray(a)[f])
            pt = g(m["p0"]); ln = np.cross(m["p0"][f[:, 1]] - m["p0"][f[:, 0]], m["p0"][f[:, 2]] - m["p0"][f[:, 0]]); ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-12); S = dict(p=pt, v=g(m["v"]), n=g(self.n[i]), ed=g(m["ed"]), uv=np.einsum("nk,nkj->nj", b, m["uv"][tr[q]]), arm=g(np.maximum(m["wr"], m["wl"])), kind=p["kind"], ln=ln, rel=pt)
            if p["kind"] == "skin":
                S["rel"] = (pt - z["C0"]) / z["hs"]; S["head"] = g(p["headw"]); S["under"] = g(p["n_under"]); mir = pt * np.where(pt[:, :1] < 0, -1, 1) ** np.array([1, 0, 0]); S["bony"] = np.exp(-(np.linalg.norm(mir - z["E"], axis=1) / .035) ** 2) + np.exp(-((pt[:, 2] - .49 * z["k"]) / .04) ** 2) * (np.abs(pt[:, 0]) < .3 * z["k"]) * (g(p["handw"]) < .1) + .6 * g(p["handw"])
                if z.get("lids"): S["lid"] = cKDTree(np.vstack([np.vstack([a + (np.roll(a, -1, 0) - a) * t for t in np.linspace(0, .9, 6)]) for a in z["lids"]])).query(pt)[0] / z["hs"]
                if z.get("mouth") is not None: S["rim"] = cKDTree(z["mouth"]).query(pt)[0] / z["hs"]
                if self.sp["shoes"] == "sandal": fy, fz = z["foot"][1:]; k = z["k"]; low = pt[:, 2] < fz + .02 * k; S["strap"] = np.clip(F.ss(.0125, .0105, np.abs(pt[:, 1] - fy + .088 * k + .25 * (pt[:, 2] - .03))) * low * (pt[:, 2] > .006) + F.ss(.0085, .0065, np.abs(pt[:, 2] - fz - .012 * k)) + F.ss(.007, .005, np.abs(pt[:, 1] - fy + .035 * k)) * low * (pt[:, 2] > .01) * (pt[:, 2] < fz), 0, 1)
            if p["kind"] == "shirt": a, bb, w = z["S"], z["E"], z["Wr"]; mir = pt * np.where(pt[:, :1] < 0, -1, 1) ** np.array([1, 0, 0]); S["along"] = (mir - a) @ K.unit(bb - a)
            o = F.KINDS[p["kind"]](S, z, self.sp); col[q] = np.clip(o.col, 0, 1); tint[q] = np.clip(o.tint, 0, 1); rough[q] = np.clip(o.rough, .08, 1); h[q] = o.h; nw[q] = S["n"]; ao[q] = g(p["ao"]) if "ao" in p else (0.35 if p["kind"] in ("inner", "tongue") else 0.75)
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9); return col, tint, rough, h, nw, ao


REACH = dict(skin=(.012, .055), sneaker=(.012, .03), sandal=(.01, .02), hair=(.022, .05), glasses=(.004, .01), hat=(.010, .02), sign=(.02, .03), flag=(.02, .03), phone=(.003, .01), wood=(.004, .01), bell=(.006, .012), leather=(.004, .008), gold=(.004, .008))


def stage_bake(c):
    import bpy, dk
    import rider_tex as X
    from collections import namedtuple
    z = get(f"make_{c}"); L = get(f"low_{c}"); pk = get(f"pack_{c}") + [get("pack_far")[c]]; ps = z["pieces"]; vis = [p for p in ps if not p.get("bake_only")]
    with timer("ao " + c):
        a = vertex_ao(K.merge([p["m"] for p in vis])); i = 0
        for p in vis: n = len(p["m"]["v"]); p["ao"] = np.maximum(a[i:i + n], np.where((p["m"]["ed"] < 0.002) | (p["n_under"] > 0.5 if p["kind"] == "skin" else False), 0.70, 0.25)); i += n          # turned-in hems are seen at the edge of a light mesh
        put(f"ao_{c}", {p["name"]: p["ao"] for p in vis})
    dk.reset(); H = High(c, z, ps); byname = {p["name"]: i for i, p in enumerate(ps)}; inner = [i for i, p in enumerate(ps) if p.get("bake_only")]; res = dict(y=[], x=[], col=[], tint=[], rough=[], ao=[], nrm=[], h=[], tex=[])
    parts = [(p["m"], pk[i], [byname[p["name"]]] + (inner if p["kind"] == "skin" else []), REACH.get(p["kind"], (.028, .045))) for i, p in enumerate(L["pieces"])]
    m0 = K.merge([a[0] for a in parts]); uv0 = np.concatenate([a[1] for a in parts]); owner = np.concatenate([np.full(len(a[0]["f"]), i) for i, a in enumerate(parts)])
    for m, uv, own, tag in ((m0, uv0, owner, "LOD0"), (L["far"], pk[-1], None, "LOD2")):
        with timer(f"bake {c} {tag}"):
            o = dk.mesh_from_arrays("low", m["v"], m["f"], uvs=uv.reshape(-1, 2)); o.data.shade_smooth(); fr = X.tangent_frame(o); ras = X.Raster(fr["uv"], SIZE, 0.75); P = ras.flat(fr["P"]).astype(float); D = ras.flat(fr["N"]).astype(float); D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9); n = len(P); pi, tr, hit = np.zeros(n, int), np.zeros(n, int), np.zeros((n, 3))
            if own is not None:
                for i, (_, _, idx, (a, b)) in enumerate(parts): 
                    q = np.where(own[ras.t] == i)[0]
                    if len(idx) > 1:                                      # skin first; eyes, teeth and mouth only where it has a hole
                        pi[q], tr[q], hit[q] = H.shoot(P[q], D[q], a, 0.010, idx[:1], False); q = q[pi[q] < 0]; idx = idx[1:]
                    pi[q], tr[q], hit[q] = H.shoot(P[q], D[q], a, b, idx)
            else: pi, tr, hit = H.shoot(P, D, .11, .12, range(len(ps)))
            col, tint, rough, h, nw, ao = H.surface(pi, tr, hit); nt = X.to_tangent(ras, fr, nw.astype(np.float32)); e1, e2 = fr["P"][:, 1] - fr["P"][:, 0], fr["P"][:, 2] - fr["P"][:, 0]; u1, u2 = fr["uv"][:, 1] - fr["uv"][:, 0], fr["uv"][:, 2] - fr["uv"][:, 0]; tx = (np.sqrt(np.linalg.norm(np.cross(e1, e2), axis=1) / np.maximum(np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]), 1e-12)) / SIZE)[ras.t]
            if own is not None:
                img = ras.image(nt.astype(np.float32)); img = X.add_height(img, ras.image(h.astype(np.float32)), np.maximum(ras.image(tx.astype(np.float32)), 5e-4), ras.mask); nt = img[ras.mask]
            for k, v in zip(res, (ras.y, ras.x, col, tint, rough, ao, nt, h, tx)): res[k].append(np.asarray(v, np.float32) if k not in ("y", "x") else v)
            log(c, tag, "texels", n, "metres per texel", np.median(tx).round(5)); bpy.data.objects.remove(o)
    np.savez(cache(f"bake_{c}.npz"), **{k: np.concatenate(v) for k, v in res.items()})


# ------------------------------------------------------------------------------------------------ the file
def stage_build():
    import bpy, dk
    import rider_tex as X
    from scipy.spatial import cKDTree
    dk.reset(); S = SIZE; col = np.zeros((S, S, 3), np.float32); nrm = np.zeros((S, S, 3), np.float32); nrm[..., 2] = 1; al, ro, ao = (np.zeros((S, S), np.float32) for _ in range(3)); mask = np.zeros((S, S), bool)
    for c in LETTERS:
        if not os.path.exists(cache(f"bake_{c}.npz")): log("no bake for", c); continue
        b = np.load(cache(f"bake_{c}.npz")); y, x = b["y"], b["x"]; col[y, x] = b["col"]; al[y, x] = b["tint"]; ro[y, x] = b["rough"]; ao[y, x] = np.sqrt(np.clip(b["ao"], .02, 1)); nrm[y, x] = b["nrm"]; mask[y, x] = True
    files = X.save_maps("crowd", col, nrm, ro, np.zeros_like(ro), ao, mask, al, q_base=86, q_normal=84, q_orm=80, orm_size=1024, px=10); mat = dk.material("crowd", *files, shader="crowd", tint=True, rough=1.0); objs = []
    for c in LETTERS:
        z, L, pk, AO = get(f"make_{c}"), get(f"low_{c}"), get(f"pack_{c}") + [get("pack_far")[c]], get(f"ao_{c}") if os.path.exists(cache(f"ao_{c}.npy")) else None; vis = [p for p in z["pieces"] if not p.get("bake_only")]; hs = {p["name"]: (cKDTree(p["m"]["v"]), p) for p in vis}; allm = K.merge([p["m"] for p in vis]); alls = cKDTree(allm["v"]); aoa = np.concatenate([AO[p["name"]] for p in vis]) if AO else np.ones(len(allm["v"]))
        def arms(m, name=None):
            if name is None: s, wr, wl, a = alls, allm["wr"], allm["wl"], aoa
            else: s, p = hs[name]; wr, wl, a = p["m"]["wr"], p["m"]["wl"], AO[name] if AO else np.ones(len(p["m"]["v"]))
            d, j = s.query(m["v"], k=3); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); g = lambda q: np.clip((q[j] * w).sum(1), 0, 1); return np.stack([g(wr), g(wl), np.sqrt(np.clip(g(a), .02, 1)), np.ones(len(m["v"]))], 1)
        lods = [[], [], []]
        for p, uv in zip(L["pieces"], pk):
            m = dict(p["m"], uv=uv); lods[0].append((m, p["name"])); n = len(m["f"])
            if p["name"] in ("earrings", "strap"): continue
            if p["name"] == "glasses" and p["kind"] == "glasses": k = 44 if CAST[c]["glasses"] == "sun" else 40
            else: k = dict(skin=.30, hair=.30, shirt=.28, pants=.28, skirt=.30, hood=.26, scarf=.30, foam=.32, beard=.32, hat=.42, sign=.6, stick=.5, flag=.6, phone=1.0).get(p["name"], .25) * n
            lods[1].append((m, p["name"], k))
        room = min(1.0, 690 / sum(q[2] for q in lods[1])); lods[1] = [(decimate(m, int(k * room)), q) for m, q, k in lods[1]]
        lods[2] = [(dict(L["far"], uv=pk[-1]), None)]
        for i, ms in enumerate(lods):
            m = K.merge([a for a, _ in ms]); o = dk.mesh_from_arrays(f"fan_{c}_LOD{i}", m["v"], m["f"], uvs=m["uv"].reshape(-1, 2)); o.data.shade_smooth(); dk.set_colors_from_vertex(o.data, np.concatenate([arms(a, q) for a, q in ms])); dk.set_material(o, mat); objs.append(o); log(o.name, len(m["f"]), "size", np.ptp(m["v"], axis=0).round(2))
    for i, o in enumerate(objs): o.hide_render = False
    bpy.context.view_layer.update(); dk.export_glb(GLB(), objs)
    if LETTERS == ALL: dk.save_blend("crowd.blend")


VIEW_TINT = dict(a=(70, 104, 120), b=(238, 232, 220), c=(214, 82, 48), d=(224, 158, 48), e=(60, 66, 76), f=(44, 110, 116), g=(196, 70, 62), h=(226, 214, 190))


def load_file(letters, lod, gap=1.25, turn=0.0, own=None):
    """The finished file as the game shows it: tint and vertex occlusion multiplied in."""
    import bpy, dk
    from mathutils import Matrix
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=GLB()); keep = []
    for o in list(set(bpy.data.objects) - before):
        n = o.name.split("_"); 
        if o.type != "MESH" or n[1] not in letters or not n[2].startswith(f"LOD{lod}"): bpy.data.objects.remove(o); continue
        c = n[1]; i = letters.index(c); o.matrix_world = Matrix.Translation(((i - (len(letters) - 1) / 2) * gap, 0, 0)) @ Matrix.Rotation(np.radians(turn), 4, "Z") @ o.matrix_world; mt = o.data.materials[0].copy(); o.data.materials[0] = mt; nt = mt.node_tree; bs = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED"); lk = bs.inputs["Base Color"].links[0]; src = lk.from_socket; tex = next(q for q in nt.nodes if q.type == "TEX_IMAGE" and "base" in q.image.name)
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (1, 1, 1, 1); t = dk.to_linear(np.array(VIEW_TINT[c]) / 255.0); mx.inputs[7].default_value = (*t.tolist(), 1); nt.links.new(tex.outputs["Alpha"], mx.inputs[0]); ml = nt.nodes.new("ShaderNodeMix"); ml.data_type = "RGBA"; ml.blend_type = "MULTIPLY"; ml.inputs[0].default_value = 1; nt.links.new(tex.outputs["Color"], ml.inputs[6]); nt.links.new(mx.outputs[2], ml.inputs[7]); nt.links.new(ml.outputs[2], bs.inputs["Base Color"])
        for l in list(bs.inputs["Alpha"].links): nt.links.remove(l)
        bs.inputs["Alpha"].default_value = 1; keep.append(o)
    return keep


def sheet(name, shots, cols):
    from PIL import Image
    h = max(i.height for i in shots); w = shots[0].width; rows = -(-len(shots) // cols); im = Image.new("RGB", (cols * w, rows * h))
    for i, q in enumerate(shots): im.paste(q, (i % cols * w, i // cols * h))
    im.save(cache(name + ".png")); log("sheet", cache(name + ".png"))


def shot(tgt, dist, a, e, lens, res, samples=16):
    import bpy, dk
    from PIL import Image
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 3; s.render.resolution_x, s.render.resolution_y = res; s.render.image_settings.file_format = "PNG"; dk.camera_to(tgt, dist, a, e, lens); s.render.filepath = cache("_v.png"); bpy.ops.render.render(write_still=True); return Image.open(cache("_v.png")).convert("RGB").copy()


def stage_view(letters):
    """Front and back of LOD0 in the light of the game."""
    import dk
    dk.reset(); dk.golden_hour(sun_azimuth=48, sun_elevation=14); shots = []
    for i in range(0, len(letters), 4):
        q = letters[i:i + 4]; ks = load_file(q, 0, 1.35); shots.append(shot((0, 0, 1.30), 11, 0, 4, 72, (990, 500))); import bpy
        for o in ks: bpy.data.objects.remove(o)
    sheet("view", shots, 1)


def stage_check(letters):
    """One row per person: front, back, face, LOD1, LOD2."""
    import bpy, dk
    from PIL import Image
    shots = []; T = (200, 300)
    dk.reset(); dk.golden_hour(sun_azimuth=48, sun_elevation=16)
    for c in letters:
        for lod, views in ((0, ((0, 1.12, 11, 0, 4, 150), (0, 1.12, 11, 160, 6, 150), (1, 0, 3.2, 14, 3, 170))), (1, ((0, 1.12, 11, -20, 4, 150),)), (2, ((0, 1.12, 11, -20, 4, 150),))):
            ks = load_file(c, lod); z = get(f"make_{c}"); hz = float(np.mean(z["shoulder"], 0)[2]) + 0.16 * z["hs"]
            for face, h, d, a, e, lens in views: shots.append(shot((0, -0.02, hz) if face else (0, 0, h), d, a, e, lens, T))
            for o in ks: bpy.data.objects.remove(o)
            bpy.context.view_layer.update()
    sheet("check", shots, 5); w = Image.open(cache("check.png")); half = 300 * 4; [w.crop((0, i, 1000, min(i + half, w.height))).save(cache(f"check{i // half}.png")) for i in range(0, w.height, half)]


def stage_heads(letters): stage_shape(letters, ((-12, 2), (-60, 4), (150, 10)), "heads", 3.0, 0, (330, 330), 170, pick=1)


if __name__ == "__main__":
    letters = sys.argv[2] if len(sys.argv) > 2 else LETTERS
    for st in sys.argv[1].split(","):
        f = globals()["stage_" + st]
        if st in ("make", "touch", "low", "pack", "bake"):
            import traceback
            for c in letters:
                try: f(c)
                except Exception: log("FAILED", st, c); traceback.print_exc()
        elif st in ("shape", "view", "heads", "check"): f(letters)
        else: f()
