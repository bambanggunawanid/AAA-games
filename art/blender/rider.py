"""Builds the riders (public/assets/models/rider_a.glb, rider_b.glb) from the CC0 MakeHuman body data and code.

    tools/heavy.sh /opt/blenv/bin/python art/blender/rider.py <stage>[,<stage>...] rider_a

Stages, in order (each caches its result in $DK_WORK, so one can be redone alone):
    body      morph recipe, rig, ready-stance rest pose
    jeans     tailor, sew and drape the jeans over body and shoes
    shirt     tailor, sew and drape the T-shirt over body and jeans, with head wind
    braid     long hair only: lay the braid over neck and shirt, add its bones
    maps_shirt, maps_pants, maps_skin, maps_gear    textures
    build     all LODs on one skeleton, ambient occlusion, GLB and .blend
    view      contact sheets from the .blend; "poses" does the same in extreme poses
"""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_lib as R
from rider_lib import log, timer, save_npz, load_npz, rot

# ------------------------------------------------------------------------------------------------ who they are
PEOPLE = {
    "rider_a": dict(
        height=1.80, sole=0.020,
        macro=dict(gender="male", age_old=0.05, muscle=0.68, weight=0.31, ideal=0.6, height=0.0, race=(0.62, 0.23, 0.15)),
        detail={"torso/torso-scale-horiz-decr": 0.22, "neck/neck-scale-horiz-incr": 0.18, "neck/neck-scale-depth-incr": 0.12,
                "arms/l-lowerarm-muscle-incr": 0.45, "arms/r-lowerarm-muscle-incr": 0.5, "arms/l-lowerarm-fat-decr": 0.3,
                "arms/r-lowerarm-fat-decr": 0.3, "head/head-oval": 0.25, "chin/chin-width-incr": 0.25,
                "chin/chin-prominent-incr": 0.25, "chin/chin-jaw-drop-decr": 0.15, "cheek/l-cheek-bones-incr": 0.35,
                "cheek/r-cheek-bones-incr": 0.35, "cheek/l-cheek-volume-decr": 0.2, "cheek/r-cheek-volume-decr": 0.2,
                "nose/nose-hump-incr": 0.2, "nose/nose-width1-incr": 0.15, "mouth/mouth-lowerlip-volume-incr": 0.35,
                "mouth/mouth-upperlip-volume-incr": 0.3, "mouth/mouth-angles-up": 0.25, "asym/asym-nose-1-l": 0.25,
                "asym/asym-mouth-1-r": 0.2, "asym/asym-jaw-1-l": 0.2, "asym/asym-ear-1-r": 0.3, "ears/l-ear-wing-incr": 0.1,
                "ears/r-ear-wing-incr": 0.2, "hands/l-hand-scale-incr": 0.25, "hands/r-hand-scale-incr": 0.25}),
    "rider_b": dict(
        height=1.70, sole=0.020, beard=0.0, look=dict(hair="long", helmet="sun", glasses="rose"),
        tints=dict(shirt=0x35555a, pants=0xb8a27c, helmet=0xe8dcc4, shoes=0x4a4441, skin=0xbd8a63, hair=0x5a3822),
        macro=dict(gender="female", age_old=0.03, muscle=0.62, weight=0.42, ideal=0.8, height=0.0, race=(0.4, 0.3, 0.3), cup=-0.3),
        detail={"head/head-oval": 0.35, "cheek/l-cheek-bones-incr": 0.35, "cheek/r-cheek-bones-incr": 0.35, "cheek/l-cheek-volume-decr": 0.15,
                "cheek/r-cheek-volume-decr": 0.15, "chin/chin-triangle": 0.25, "mouth/mouth-upperlip-volume-incr": 0.35,
                "mouth/mouth-lowerlip-volume-incr": 0.35, "mouth/mouth-angles-up": 0.35, "nose/nose-scale-horiz-decr": 0.25,
                "nose/nose-point-up": 0.15, "asym/asym-mouth-1-r": 0.15, "asym/asym-nose-1-l": 0.15, "neck/neck-scale-vert-incr": 0.15,
                "arms/l-lowerarm-muscle-incr": 0.35, "arms/r-lowerarm-muscle-incr": 0.38,
                "arms/l-upperarm-muscle-incr": 0.35, "arms/r-upperarm-muscle-incr": 0.35, "chin/chin-width-decr": 0.35, "chin/chin-jaw-drop-decr": 0.2,
                "torso/torso-scale-horiz-incr": 0.12}),
}

# Ready stance: degrees about world axes, person faces -Y.  Mid-range flexion everywhere, so that neither standing tall nor a
# deep crouch bends the linear skinning by more than about 80 degrees.
READY = {
    "pelvis": [("x", 7)], "spine_01": [("x", 4)], "spine_02": [("x", 4)], "spine_03": [("x", 4)], "neck_01": [("x", -5)], "head": [("x", -7)],
    "thigh_l": [("x", -47), ("y", -5)], "thigh_r": [("x", -47), ("y", 5)], "calf_l": [("x", 54), ("y", 1)], "calf_r": [("x", 54), ("y", -1)],
    "foot_l": [("x", -14), ("y", 4)], "foot_r": [("x", -14), ("y", -4)],
    "upperarm_l": [("y", -6)], "upperarm_r": [("y", 6)],
}


def ready_pose(t=1.0):
    out = {}
    for b, seq in READY.items():
        m = np.eye(3)
        for ax, a in seq:
            m = rot(ax, a * t) @ m
        out[b] = m
    return out


def ground(v, rig, G, sole):
    """Shift skinning matrices so the bare soles sit `sole` above y=0 and the arches are centred on the origin."""
    p = R.skin(v["body"], v["W"], G)
    feet = v["W"][:, [rig.idx["foot_l"], rig.idx["foot_r"], rig.idx["ball_l"], rig.idx["ball_r"]]].sum(1) > 0.9
    dz = sole - p[feet, 2].min()
    mid = np.mean([(G[rig.idx[b]] @ np.append(rig.head(b), 1))[:3] for b in ("foot_l", "foot_r", "ball_l", "ball_r")], 0)
    T = np.eye(4); T[:3, 3] = (0, -mid[1], dz)
    return np.einsum("ij,njk->nik", T, G)


def pose_like(rig0, ra):
    """Ready stance for another body: arms and legs exactly parallel to rider_a's, soles flat, torso and head turned by the same angles."""
    D0 = rig0.fk(ready_pose())[:, :3, :3]; G = np.zeros((len(rig0.names), 4, 4))
    for i, n in enumerate(rig0.names):
        p = rig0.parent[i]; h = rig0.M[i, :3, 3]; H = h if p < 0 else (G[p] @ np.append(h, 1))[:3]; k = n[:-2]
        if k in ("thigh", "calf", "upperarm", "lowerarm"): D = ra.M[ra.idx[n], :3, :3] @ rig0.M[i, :3, :3].T
        elif k in ("foot", "ball") or p < 0: D = np.eye(3)
        elif k == "hand" or k[:-3] in ("thumb", "index", "middle", "ring", "pinky"): D = G[p][:3, :3]
        else: D = D0[i]
        G[i] = np.eye(4); G[i, :3, :3] = D; G[i, :3, 3] = H - D @ h
    return G


BRAID = dict(length=0.330)


def stage_braid(who):
    """Lays the braid over nape and shirt and adds three bones down its middle, children of the head, so that it can swing."""
    if PEOPLE[who].get("look", {}).get("hair") != "long":
        return
    import bpy
    from mathutils.bvhtree import BVHTree
    z = load_npz(f"{who}_body.npz"); n0 = [i for i, n in enumerate(z["names"]) if not str(n).startswith("hair_")]; names = [str(z["names"][i]) for i in n0]; par, M0, M, L, G, W = list(z["parent"][n0]), list(z["M0"][n0]), list(z["M"][n0]), list(z["length"][n0]), list(z["G"][n0]), z["W"][:, n0]
    s = load_npz(f"{who}_shirt.npz"); T = [BVHTree.FromPolygons(v.tolist(), f.tolist()) for v, f in ((z["v"], z["f"]), (s["x"], s["T"]))]; ih = names.index("head"); hz = M[ih][2, 3]
    zs = np.linspace(hz + 0.052, hz - 0.42, 320); back = np.array([max(h[0][1] if h[0] is not None else -9.0 for h in (t.ray_cast((0.0013, 0.8, float(q)), (0, -1, 0)) for t in T)) for q in zs]); q = np.stack([0 * zs, np.maximum.accumulate(back), zs], 1)
    k = np.hanning(41)[1:-1]; q[:, 1] = np.convolve(np.pad(q[:, 1], 19, mode="edge"), k / k.sum(), "valid"); q[:, 1] = np.maximum(q[:, 1], back)
    t = np.gradient(q, axis=0); nrm = np.stack([0 * zs, -t[:, 2], t[:, 1]], 1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); arc = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    q = q + nrm * np.interp(arc(q), [0, 0.035, 0.09, 0.20, 0.33], [0.004, 0.014, 0.019, 0.022, 0.026])[:, None]; a = arc(q); u = np.linspace(0, BRAID["length"], 80); p = np.stack([np.interp(u, a, q[:, k]) for k in range(3)], 1)
    Gi = np.linalg.inv(G[ih]); J = [p[int(round(t * 79))] for t in (0.10, 0.40, 0.70, 1.0)]
    for k in range(3):
        d = J[k + 1] - J[k]; ln = np.linalg.norm(d); y = d / ln; zz = np.array([0, 1.0, 0]) - y * y[1]; zz /= np.linalg.norm(zz); m = np.eye(4); m[:3, :3] = np.stack([np.cross(y, zz), y, zz], 1); m[:3, 3] = J[k]
        par.append(ih if k == 0 else len(names) - 1); names.append(f"hair_{k + 1:02d}"); M.append(m); M0.append(Gi @ m); L.append(ln); G.append(G[ih])
    z.update(names=np.array(names), parent=np.array(par), M=np.array(M), M0=np.array(M0), length=np.array(L), G=np.array(G), W=np.concatenate([W, np.zeros((len(W), 3), W.dtype)], 1), braid=p @ Gi[:3, :3].T + Gi[:3, 3])
    save_npz(f"{who}_body.npz", **z); log(who, "braid from", p[0].round(3), "to", p[-1].round(3), len(names), "bones")


def stage_body(who):
    P = PEOPLE[who]
    base, f, ft, vt = R.load_base(); cubes = R.joint_cubes()
    spec = R.macro(**P["macro"]); spec.update(P["detail"])
    v = R.to_blender(R.morph(base, spec)); nb = 13380
    v[:, 2] -= v[:nb, 2].min(); v *= P["height"] / v[:nb, 2].max()
    rig0 = R.Rig.from_mpfb(v, cubes)
    i = rig0.idx["Root"]; rig0.M[i, :3, 3] = 0
    W = R.weights_matrix(rig0.names, nb)
    d = dict(body=v[:nb], W=W)
    G = ground(d, rig0, rig0.fk(ready_pose()), P["sole"])
    G[i] = np.eye(4)
    rig = rig0.posed(G)
    if who != "rider_a":            # same rest rotations as rider_a, so one set of clips drives both
        a = load_npz("rider_a_body.npz"); ra = R.Rig(a["names"], a["parent"], a["M"], a["length"])
        G = pose_like(rig0, ra); G = ground(d, rig0, G, P["sole"]); G[i] = np.eye(4); rig = rig0.posed(G)
        for n in rig.names:
            rig.M[rig.idx[n], :3, :3] = ra.M[ra.idx[n], :3, :3]
    posed = R.skin(v[:nb], W, G)
    save_npz(f"{who}_body.npz", v0=v[:nb], v=posed, f=f, ft=ft, vt=vt, W=W, names=np.array(rig.names), parent=rig.parent,
             M0=rig0.M, M=rig.M, length=rig.length, G=G, extra=v[nb:])
    log(who, "stands", round(posed[:, 2].max(), 3), "m tall in the ready stance")
    for b in ("pelvis", "thigh_l", "calf_l", "foot_l", "ball_l", "spine_03", "upperarm_l", "lowerarm_l", "hand_l", "head"):
        log(f"  {b:11s}", np.round(rig.head(b), 3))


def save_garment(name, z, G, info, C, **kw):
    """Draped garment: welded positions, pattern coordinates and everything needed to resample it."""
    ed = np.array([(p, e) for p, e in G.eidx], dtype=object); save_npz(name, x=C.x, uv=G.uv, tri=G.tri, pan=G.pan, sv=G.sv, names=np.array(G.names), h=G.h, **kw)


def stage_jeans(who):
    import rider_wear as Wr
    z, G, info, C, soup = Wr.drape_jeans(who)
    save_garment(f"{who}_jeans.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])
    np.savez_compressed(R.cache(f"{who}_shoesoup.npz"), va=soup[0][0], ta=soup[0][1], vb=soup[1][0], tb=soup[1][1])


def stage_shirt(who):
    import rider_wear as Wr
    z, G, info, C = Wr.drape_shirt(who)
    save_garment(f"{who}_shirt.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])


# ------------------------------------------------------------------------------------------------ from the drape to the game mesh
#            shirt  jeans  lips  skin  glove hand  shoe detail
LODS = [dict(shirt=0.0152, jeans=0.0154, lips=2, skin=0, hand=1750, shoes=2),
        dict(shirt=0.0255, jeans=0.0262, lips=1, skin=2500, hand=460, shoes=1),
        dict(shirt=0.0475, jeans=0.0500, lips=0, skin=560, hand=170, shoes=0)]


class Wardrobe:
    """Everything a rider wears, built on demand at any level of detail, always with the same uv layouts."""

    def __init__(self, who):
        import rider_cut as Ct, rider_head as Hd, rider_skin as Sk
        self.who, self.P = who, Sk.Person(who); self.H = Hd.Head(self.P.z); self.S = Hd.Shell(self.H); self.D = {}; self.names = self.P.names; self.look = PEOPLE[who].get("look", {})

    def drape(self, part):
        import rider_cut as Ct
        if part not in self.D:
            D = Ct.Draped(self.who, part); rows = [["front", "back"], ["sleeve_l", "sleeve_r"], ["rib"]] if part == "shirt" else [["front_l", "front_r", "back_l", "back_r"]]
            for size in np.arange(0.9, 1.6, 0.01):
                try:
                    at = Ct.pack_rows(D.pattern, rows, D.out, float(size)); break
                except AssertionError:
                    continue
            log(part, "atlas", round(float(size), 2), "m"); self.D[part] = (D, at)
        return self.D[part]

    def garment(self, part, lod):
        import rider_cut as Ct
        D, at = self.drape(part); L = Ct.garment_lod(D, at, LODS[lod]["shirt" if part == "shirt" else "jeans"], lips=LODS[lod]["lips"]); return D, at, L

    def to_rest(self, part):
        """A-pose head gear to the rest pose."""
        W = R.limit_influences(part["W"], 4); return dict(part, v=self.P.rest(part["v"], W), n=self.P.rest_n(part["n"], W), W=W)

    def head_gear(self, what, lod, paint=False):
        import rider_gear as Gr, rider_head as Hd
        K = Gr.Kit(self.names)
        if what == "helmet": Hd.build_helmet(K, self.H, lod, paint)
        elif what == "glasses": Hd.build_glasses(K, self.H, lod)
        else: Hd.build_hair(K, self.H, lod, style=self.look.get("hair", "short"))
        return K, K.merged(what)

    def helmet_solid(self):
        import rider_head as Hd
        t = np.linspace(-np.pi, np.pi, 72, endpoint=False); r = np.interp(t, self.S.th, self.S.arim); q, T = Hd.flat_mesh(np.stack([r * np.cos(t), r * np.sin(t)], 1), [], 0.02); v, _ = self.S.at(q[:, 0], q[:, 1]); G = self.P.G[self.P.ix["head"]]; return v @ G[:3, :3].T + G[:3, 3], T

    def skin(self):
        import rider_skin as Sk
        c = [(self.drape(p)[0].x, self.drape(p)[0].G.T) for p in ("shirt", "jeans")]; K = Sk.build_skin(self.P, self.H, c, self.helmet_solid()); part = K.merged("skin"); part["under"] = np.concatenate([p["under"] for p in K.pieces]); part["v"], part["W"] = self.drape("shirt")[0].fit_neck(part["v"], part["W"].astype(float), self.names); return K, part

    def gloves(self, lod):
        import rider_skin as Sk
        K, fr = Sk.build_glove(self.P, lod, LODS[lod]["hand"]); return K, fr, Sk.pair_of_gloves(self.P, K)

    def shoes(self, lod):
        import rider_gear as Gr
        z = self.P.z; K = Gr.Kit(self.names); hs = ((0.078, 0.105, 0.14, 0.20), (0.080, 0.13, 0.19), (0.09, 0.17))[lod]
        for s in "lr":
            Gr.build_shoe(K, s, Gr.fit_foot(z["v"], z["W"], self.P.ix, s), Gr.leg_rings(z["v"], z["f"], z["W"], self.P.ix, s, hs), nu=(46, 22, 12)[lod], nv=(8, 4, 3)[lod], detail=(2, 1, 0)[lod])
        part = K.merged("shoes"); part["v"], part["W"] = self.drape("jeans")[0].fit_shoes(part["v"], part["W"].astype(float)); return K, part


def _plain(name, part, names):
    import dk, rider_build as B
    return B.skinned(name, [part], names, {part["mat"]: dk.material(part["mat"])})


def stage_maps_shirt(who, size=2048):
    import dk, rider_cut as Ct
    dk.reset(); w = Wardrobe(who); D, at, L = w.garment("shirt", 0); o = _plain("t", dict(v=L["v"], n=L["n"], W=L["W"], f=L["f"], uv=L["uv"], mat="shirt"), w.names); Ct.paint_shirt(D, Ct.Sheet(D, at, L, o, size), Ct.fold_occlusion(D, [(w.P.v, w.P.f)]))


def stage_maps_pants(who, size=2048):
    import dk, rider_cut as Ct
    dk.reset(); w = Wardrobe(who); D, at, L = w.garment("jeans", 0); o = _plain("t", dict(v=L["v"], n=L["n"], W=L["W"], f=L["f"], uv=L["uv"], mat="pants"), w.names); Ct.paint_jeans(D, Ct.Sheet(D, at, L, o, size), Ct.fold_occlusion(D, [(w.P.v, w.P.f)]))


def stage_maps_skin(who, size=2048):
    import dk, rider_gear as Gr, rider_skin as Sk
    dk.reset(); w = Wardrobe(who); K, part = w.skin(); Sk.paint_skin(Gr.Canvas(K, part, _plain("t", part, w.names), size), f"{who}_skin", w.P, w.H, part, beard=PEOPLE[who].get("beard", 1.0), fem=float(PEOPLE[who]["macro"]["gender"] == "female"))


def stage_maps_gear(who):
    import dk, rider_gear as Gr, rider_head as Hd, rider_skin as Sk
    dk.reset(); w = Wardrobe(who); K, part = w.head_gear("helmet", 0, True); Hd.paint_helmet(Gr.Canvas(K, part, _plain("h", part, w.names), 1024), f"{who}_helmet", w.S, style=w.look.get("helmet", "road"))
    K, part = w.head_gear("glasses", 0); Hd.paint_glasses(Gr.Canvas(K, part, _plain("g", part, w.names), 512), f"{who}_glasses", style=w.look.get("glasses", "amber"))
    K, fr, _ = w.gloves(0); part = K.merged("gloves"); Sk.paint_gloves(Gr.Canvas(K, part, _plain("v", part, w.names), 1024), f"{who}_gloves", w.P, fr)
    K, part = w.shoes(0); Gr.paint_shoe(Gr.Canvas(K, part, _plain("s", part, w.names), 1024, keep=np.isin(part["pid"], np.arange(len(K.pieces) // 2))), f"{who}_shoes")
    Hd.paint_hair(f"{who}_hair")


def rider_materials(who):
    import dk
    m = lambda k, e: os.path.join(R.WORK, f"{who}_{k}_{e}"); t = lambda k: (m(k, "base.webp"), m(k, "normal.jpg"), m(k, "orm.jpg"))
    return {"skin": dk.material("skin", *t("skin"), shader="skin", tint=True), "hair": dk.material("hair", *t("hair"), shader="standard", tint=True, cutout=True, two_sided=True), "shirt": dk.material("shirt", *t("shirt"), shader="cloth", tint=True),
            "pants": dk.material("pants", *t("pants"), shader="cloth", tint=True), "shoes": dk.material("shoes", *t("shoes"), tint=True), "gloves": dk.material("gloves", *t("gloves")), "helmet": dk.material("helmet", *t("helmet"), tint=True), "glasses": dk.material("glasses", *t("glasses"))}


def stage_build(who):
    """LOD meshes on one skeleton with ambient occlusion in the colours, GLB for the game, .blend for the animator."""
    import bpy, dk, rider_build as B, rider_skin as Sk
    from scipy.spatial import cKDTree
    dk.reset(); w = Wardrobe(who); arm = B.armature(w.P.rig); mats = rider_materials(who); skin0 = w.skin()[1]; objs = []; ref = None
    for lod, L in enumerate(LODS):
        parts = [skin0 if lod == 0 else B.decimate(skin0, L["skin"], w.names), w.to_rest(w.head_gear("hair", lod)[1])]
        for p, m in (("shirt", "shirt"), ("jeans", "pants")):
            g = w.garment(p, lod)[2]; parts.append(dict(v=g["v"], n=g["n"], W=g["W"], f=g["f"], uv=g["uv"], mat=m, wind=g["wind"], dark=g["dark"]))
        parts += [w.shoes(lod)[1], w.gloves(lod)[2], w.to_rest(w.head_gear("helmet", lod)[1]), w.to_rest(w.head_gear("glasses", lod)[1])]
        if lod == 0:
            solids = [(p["v"], p["f"]) for p in parts if p["mat"] != "hair"]; ref = {}
            with timer("occlusion"):
                for p in parts:
                    if p["mat"] not in ("shirt", "pants", "skin"): continue
                    n = p["n"] / np.maximum(np.linalg.norm(p["n"], axis=1, keepdims=True), 1e-9); a = Sk.occlusion(p["v"], n, solids, rays=48, reach=0.26, short=0.0 if p["mat"] == "skin" else 0.09); a = np.clip(a, 0, 1) ** (0.9 if p["mat"] == "skin" else 0.8); a = R.smooth(a, R.edges_of(p["f"]), 1, 0.5); p["ao"] = a * p.get("dark", 1.0); ref[p["mat"]] = (cKDTree(np.c_[p["v"], n * 0.03]), p["ao"], a)
        else:
            for p in parts:
                if p["mat"] in ref:
                    n = p["n"] / np.maximum(np.linalg.norm(p["n"], axis=1, keepdims=True), 1e-9); t, _, a = ref[p["mat"]]; d, i = t.query(np.c_[p["v"], n * 0.03], k=4); q = 1 / np.maximum(d, 1e-4); p["ao"] = (a[i] * q).sum(1) / q.sum(1) * p.get("dark", 1.0)
        log(f"LOD{lod}", {p["mat"]: len(p["f"]) for p in parts}, "sum", sum(len(p["f"]) for p in parts)); objs.append(B.skinned(f"{who}_LOD{lod}", parts, w.names, mats, arm))
    dk.export_glb(f"{who}.glb", [arm] + objs); dk.save_blend(f"{who}.blend")
    np.savez(R.cache(f"{who}_rig.npz"), names=np.array(w.P.rig.names), parent=w.P.rig.parent, M=w.P.rig.M, length=w.P.rig.length)


# test poses, degrees about world axes in the rest pose (person faces -Y, left is +X)
POSES = {
    "tuck": {"pelvis": [("x", 42)], "spine_01": [("x", 14)], "spine_02": [("x", 12)], "spine_03": [("x", 8)], "neck_01": [("x", -26)], "head": [("x", -34)], "thigh_l": [("x", -88)], "thigh_r": [("x", -80)], "calf_l": [("x", 46)], "calf_r": [("x", 50)], "foot_l": [("x", 0)], "foot_r": [("x", -12)],
             "upperarm_l": [("y", 28), ("x", 62)], "upperarm_r": [("y", -28), ("x", 62)], "lowerarm_l": [("z", -26), ("x", 30)], "lowerarm_r": [("z", 26), ("x", 30)]},
    "slide": {"pelvis": [("x", 16), ("y", 24), ("z", -20)], "spine_01": [("x", 10), ("y", 8)], "spine_02": [("x", 10), ("y", 10), ("z", -10)], "spine_03": [("x", 6), ("y", 8), ("z", -14)], "neck_01": [("y", -16)], "head": [("y", -18), ("z", 24)], "thigh_l": [("x", -66), ("y", -22)], "thigh_r": [("x", -52), ("y", -14)], "calf_l": [("x", 66)], "calf_r": [("x", 62)], "foot_l": [("x", -8)], "foot_r": [("x", -20)],
              "upperarm_l": [("y", 16), ("x", -18)], "lowerarm_l": [("x", -12)], "hand_l": [("x", -40)], "upperarm_r": [("y", 74), ("x", -22)], "lowerarm_r": [("x", -30)]},
    "stand": {"pelvis": [("x", -7)], "spine_01": [("x", -4)], "spine_02": [("x", -4)], "spine_03": [("x", -4)], "neck_01": [("x", 5)], "head": [("x", 7)], "thigh_l": [("x", 47)], "thigh_r": [("x", 47)], "calf_l": [("x", -54)], "calf_r": [("x", -54)], "foot_l": [("x", 14)], "foot_r": [("x", 14)], "upperarm_l": [("y", 30)], "upperarm_r": [("y", -30)]},
    "cheer": {"spine_03": [("x", -8)], "head": [("x", -8)], "upperarm_l": [("y", -100)], "upperarm_r": [("y", 96)], "lowerarm_l": [("y", -40)], "lowerarm_r": [("y", 44)], "clavicle_l": [("y", -14)], "clavicle_r": [("y", 14)]},
}


def _open(who):
    import bpy, dk, rider_build as B
    bpy.ops.wm.open_mainfile(filepath=os.path.join(dk.BLEND, f"{who}.blend")); a = bpy.data.objects["rig"]; a.hide_render = True; r = np.load(R.cache(f"{who}_rig.npz")); return a, [bpy.data.objects[f"{who}_LOD{i}"] for i in range(3)], R.Rig(r["names"], r["parent"], r["M"], r["length"])


def stage_view(who, shots="back,face"):
    import bpy, dk, rider_build as B
    a, lods, rig = _open(who); [setattr(o, "hide_render", i != 0) for i, o in enumerate(lods)]; B.preview_tints(PEOPLE[who].get("tints")); dk.golden_hour(); h = rig.head("head"); s = PEOPLE[who]["height"] / 1.80
    S = {"back": dict(target=(0, 0.05, 0.82 * s), dist=3.0, views=((180, 5), (218, 6), (142, 6)), res=(640, 860), lens=52, cols=3), "back_lit": dict(target=(0, 0.08, 1.16 * s), dist=1.7, views=((160, 6), (30, 5)), res=(720, 720), lens=52, cols=2),
         "face": dict(target=tuple(h + (0, -0.04, 0.05)), dist=0.95, views=((18, 0), (-38, 2), (90, 2), (196, 8)), res=(560, 560), lens=62, cols=4), "front": dict(target=(0, 0.0, 0.84 * s), dist=3.0, views=((0, 4), (38, 6), (-60, 6)), res=(640, 860), lens=52, cols=3),
         "legs": dict(target=(0, 0.0, 0.34 * s), dist=1.7, views=((180, 7), (222, 8), (20, 10)), res=(640, 640), lens=52, cols=3)}
    for k in shots.split(","):
        dk.preview(os.path.join(R.WORK, f"{who}_{k}.png"), samples=20, **S[k])


def stage_poses(who, which="tuck,slide,stand,cheer", engine="BLENDER_WORKBENCH", lod=0):
    import bpy, dk, rider_build as B
    a, lods, rig = _open(who); [setattr(o, "hide_render", i != lod) for i, o in enumerate(lods)]
    if engine != "BLENDER_WORKBENCH":
        B.preview_tints(PEOPLE[who].get("tints")); dk.golden_hour()
    else:
        bpy.context.scene.display.shading.color_type = "MATERIAL"
        for m in bpy.data.materials: m.diffuse_color = {"skin": (.55, .36, .26, 1), "shirt": (.80, .76, .68, 1), "pants": (.22, .28, .42, 1), "helmet": (.10, .10, .10, 1), "hair": (.13, .09, .07, 1), "shoes": (.40, .25, .15, 1), "gloves": (.12, .12, .13, 1), "glasses": (.4, .16, .05, 1)}.get(m.name, (.5, .5, .5, 1))
    for k in which.split(","):
        G = B.pose(a, rig, POSES[k]); feet = [(G[rig.idx[b]] @ np.append(rig.head(b), 1))[:3] for b in ("ball_l", "ball_r", "foot_l", "foot_r")]; c = np.mean(feet, 0); t = (c[0], c[1], 0.62 if k in ("tuck", "slide") else 0.9)
        dk.preview(os.path.join(R.WORK, f"{who}_pose_{k}.png"), target=t, dist=3.0, views=((180, 5), (225, 8), (90, 5), (0, 5), (315, 8), (270, 5)), res=(560, 620), lens=50, samples=12, cols=3, engine=engine)


STAGES = {"body": stage_body, "jeans": stage_jeans, "shirt": stage_shirt, "braid": stage_braid, "maps_shirt": stage_maps_shirt, "maps_pants": stage_maps_pants, "maps_skin": stage_maps_skin, "maps_gear": stage_maps_gear, "build": stage_build, "view": stage_view, "poses": stage_poses}

if __name__ == "__main__":
    for st in sys.argv[1].split(","):                                          # stage or stage:argument, e.g. "view:back"
        for who in (sys.argv[2:] or ["rider_a"]):
            with timer(f"{st} {who}"):
                STAGES[st.split(":")[0]](who, *[a.replace("+", ",") for a in st.split(":")[1:]])
