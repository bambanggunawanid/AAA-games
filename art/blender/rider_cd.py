"""Builds Big Otto (rider_c.glb) and Pip (rider_d.glb).

    tools/heavy.sh /opt/blenv/bin/python art/blender/rider_cd.py <stage>[,<stage>...] rider_c

Same stages as rider.py: body, jeans (the shorts), shirt, maps_shirt, maps_pants, maps_skin, maps_gear, build, view.  Each caches in $DK_WORK."""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_cd_people
import rider as Rd, rider_lib as R
from rider_lib import log, timer


def stage_body(who):
    if not os.path.exists(R.cache("rider_a_body.npz")): Rd.stage_body("rider_a")
    Rd.stage_body(who)


def stage_jeans(who):
    import rider_cd_wear as Cw
    z, G, info, C = Cw.drape_shorts(who); Rd.save_garment(f"{who}_jeans.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])


def stage_shirt(who):
    import rider_cd_wear as Cw
    z, G, info, C = Cw.drape_top(who); Rd.save_garment(f"{who}_shirt.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])


# ------------------------------------------------------------------------------------------------ levels of detail
#   top, shorts: edge length of the cloth; skin: triangles after thinning (0 all); budgets for hand, sock and shoe detail
LODS = {"rider_c": [dict(shirt=0.0172, jeans=0.0168, lips=2, skin=0, hand=820, sock=0, shoes=2, fingers=760), dict(shirt=0.0295, jeans=0.0300, lips=1, skin=2500, hand=260, sock=260, shoes=1), dict(shirt=0.0560, jeans=0.0520, lips=0, skin=700, hand=90, sock=80, shoes=0)],
        "rider_d": [dict(shirt=0.0185, jeans=0.0165, lips=2, skin=0, hand=900, sock=0, shoes=2, fingers=760), dict(shirt=0.0330, jeans=0.0300, lips=1, skin=2400, hand=320, sock=260, shoes=1), dict(shirt=0.0600, jeans=0.0560, lips=0, skin=650, hand=90, sock=80, shoes=0)]}
SHOE = {"rider_c": dict(k=1.030, wide=1.05, sock=0.205), "rider_d": dict(k=1.000, wide=1.03, sock=0.285)}
SOCK = (0.008, 0.180, 0.992, 0.332)


def tidy(K):
    """Drops triangles without area, which the painting surface does not accept."""
    for p in K.pieces:
        f = p["f"]; ok = (np.linalg.norm(R.face_normals(p["v"], f), axis=1) > 3e-10) & (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]); p["f"], p["uv"], p["st"] = f[ok], p["uv"][ok], p["st"][ok]
    return K


class Wardrobe(Rd.Wardrobe):
    def __init__(self, who):
        import rider_cd_wear as Cw, rider_cd_head as Ch
        Cw.use(who); Ch.use(Rd.PEOPLE[who]["look"]["helmet"]); super().__init__(who); self.otto = who == "rider_c"; self.L = LODS[who]; self.cov = None

    def drape(self, part):
        import rider_cut as Ct, rider_cd_cut as Cc
        if part not in self.D: D = Ct.Draped(self.who, part); self.D[part] = (D, Cc.fit_atlas(D))
        return self.D[part]

    def garment(self, part, lod):
        import rider_cd_cut as Cc
        D, at = self.drape(part); q = self.L[lod]; return D, at, Cc.garment(D, at, q["shirt" if part == "shirt" else "jeans"], q["lips"], lod)

    def head_gear(self, what, lod, paint=False):
        import rider_gear as Gr, rider_head as Hd, rider_cd_head as Ch
        K = Gr.Kit(self.names)
        if what == "helmet": Hd.build_helmet(K, self.H, lod, paint)
        else:
            Hd.build_hair(K, self.H, lod, style="short")
            if self.otto: Ch.beard(K, self.P, self.H, lod)
            else: K.pieces = [p for p in K.pieces if p["name"] == "cap"]; Ch.twists(K, self.H, lod)
        tidy(K); return K, K.merged(what)

    def gloves(self, lod):
        import rider_skin as Sk, rider_cd_skin as Cs
        K, fr = Cs.build_hands(self.P, lod, self.L[lod]["hand"], guard=not self.otto)
        if self.otto: Cs.build_pads(self.P, K, lod)
        tidy(K); part = Sk.pair_of_gloves(self.P, K)
        if self.otto: self.under_shorts(K, part, ("pad",))
        return K, fr, part

    def under_shorts(self, K, part, names):
        """Skin and pads below the hem of the shorts move with the cloth and stay inside it."""
        u = np.unique(part["f"][np.isin(part["pid"], [i for i, p in enumerate(K.pieces) if p["name"] in names])]); v, W = self.drape("jeans")[0].fit_shoes(part["v"][u], part["W"][u].astype(float)); part["W"] = part["W"].astype(float); part["v"][u], part["W"][u] = v, W

    def covers(self):
        import rider_gear as Gr, rider_cd_skin as Cs
        if self.cov is None:
            K = Gr.Kit(self.names); self.cov = [Cs.hand_shell(self.P, not self.otto)[0], Cs.build_sock(self.P, K, "l", SOCK, 0, SHOE[self.who]["sock"])] + ([Cs.build_pads(self.P, K, 0)] if self.otto else [])
        return self.cov

    def shoes(self, lod):
        import rider_gear as Gr, rider_cd_skin as Cs
        z, S = self.P.z, SHOE[self.who]; K = Gr.Kit(self.names); q = self.L[lod]; real = Gr.mm_to_foot; Gr.mm_to_foot = lambda P, side, foot: real(np.asarray(P, float) * (S["wide"], 1, 1), side, foot)
        for s in "lr":
            foot = Gr.fit_foot(z["v"], z["W"], self.P.ix, s); foot["k"] *= S["k"]; foot["heel"] = (np.array(foot["heel"]) - np.array(foot["dir"]) * 0.0040 * (S["k"] - 1) / 0.03).tolist(); Gr.build_shoe(K, s, foot, Gr.leg_rings(z["v"], z["f"], z["W"], self.P.ix, s, (0.078, 0.095, 0.110)), nu=(44, 20, 10)[lod], nv=(8, 4, 2)[lod], detail=(2, 1, 0)[lod]); K.pieces = [p for p in K.pieces if p["name"] != "sock"]; k = len(K.pieces); Cs.build_sock(self.P, K, s, SOCK, q["sock"], S["sock"], lod=lod)
            for p in K.pieces[k:]: W = R.limit_influences(p["W"], 4); p["n"] = self.P.rest_n(p["n"], W); p["v"] = self.P.rest(p["v"], W); p["W"] = W
        Gr.mm_to_foot = real; self.foot = foot; tidy(K); return K, K.merged("shoes")

    def skin(self):
        import rider_cd_skin as Cs
        c = [(self.drape(p)[0].x, self.drape(p)[0].G.T) for p in ("shirt", "jeans")]; K, part = Cs.build_skin(self.P, self.H, c, self.helmet_solid(), self.covers(), self.L[0]["fingers"], teeth=not self.otto); part["v"], part["W"] = self.drape("shirt")[0].fit_neck(part["v"], part["W"].astype(float), self.names); self.under_shorts(K, part, ("leg_l", "leg_r")); lo = {"teeth": 0.78, "mouth": 0.22, "eye": 0.62}; part["least"] = np.concatenate([np.full(len(p["v"]), lo.get(p["name"], 0.0)) for p in K.pieces]); return K, part


def stage_maps_shirt(who, size=2048):
    import dk, rider_cut as Ct, rider_cd_cut as Cc
    dk.reset(); w = Wardrobe(who); D, at, L = w.garment("shirt", 0); o = Rd._plain("t", dict(v=L["v"], n=L["n"], W=L["W"], f=L["f"], uv=L["uv"], mat="shirt"), w.names); (Cc.paint_tank if w.otto else Cc.paint_hoodie)(D, Cc.Sheet(D, at, L, o, size), Ct.fold_occlusion(D, [(w.P.v, w.P.f)]))


def stage_maps_pants(who, size=1024):
    import dk, rider_cut as Ct, rider_cd_cut as Cc
    dk.reset(); w = Wardrobe(who); D, at, L = w.garment("jeans", 0); o = Rd._plain("t", dict(v=L["v"], n=L["n"], W=L["W"], f=L["f"], uv=L["uv"], mat="pants"), w.names); Cc.paint_shorts(D, Cc.Sheet(D, at, L, o, size), Ct.fold_occlusion(D, [(w.P.v, w.P.f)]), w.otto)


def stage_maps_skin(who):
    import dk, rider_cd_skin as Cs
    dk.reset(); w = Wardrobe(who); K, part = w.skin(); o = Rd._plain("t", part, w.names); q = dict(brow=(0.58, 0.37, 0.20), beard=0.45, fem=0.0, hairy=1.0, palm_light=0.0) if w.otto else dict(brow=(0.20, 0.22, 0.25), beard=0.0, fem=0.35, hairy=0.0, palm_light=0.55); Cs.paint_skin(part, K, o, who, w.P, w.H, **q)


def stage_maps_gear(who):
    import dk, rider_gear as Gr, rider_head as Hd, rider_skin as Sk, rider_cd_head as Ch, rider_cd_paint as Cp
    dk.reset(); w = Wardrobe(who); K, part = w.head_gear("helmet", 0, True); Ch.paint_helmet(Gr.Canvas(K, part, Rd._plain("h", part, w.names), 1024), f"{who}_helmet", w.S, w.look["helmet"])
    K, fr, _ = w.gloves(0); part = K.merged("gloves"); Cp.gloves(Gr.Canvas(K, part, Rd._plain("v", part, w.names), 1024), f"{who}_gloves", w.P, fr, w.otto)
    K, part = w.shoes(0); Cp.shoes(Gr.Canvas(K, part, Rd._plain("s", part, w.names), 1024, keep=np.isin(part["pid"], [i for i, p in enumerate(K.pieces) if i < len(K.pieces) // 2 or p["name"] == "longsock"])), f"{who}_shoes", w.otto)
    Hd.paint_hair(f"{who}_hair", size=512 if not w.otto else 1024, seed=3 if w.otto else 8, curl=1.6); shrink(who, "hair", 82)


def shrink(who, part, quality):
    """Normal and ORM of the hair at half size: cards never show more."""
    from PIL import Image
    p = R.cache(f"{who}_{part}_base.webp"); Image.open(p).save(p, quality=quality, method=6)
    for k in ("normal", "orm"): p = R.cache(f"{who}_{part}_{k}.jpg"); im = Image.open(p).convert("RGB"); im.resize((im.width // 2, im.height // 2), Image.BOX).save(p, quality=84, subsampling=0)


def materials(who):
    import dk
    m = lambda k, e: os.path.join(R.WORK, f"{who}_{k}_{e}"); t = lambda k: (m(k, "base.webp"), m(k, "normal.jpg"), m(k, "orm.jpg"))
    return {"skin": dk.material("skin", *t("skin"), shader="skin", tint=True), "hair": dk.material("hair", *t("hair"), tint=True, cutout=True, two_sided=True), "shirt": dk.material("shirt", *t("shirt"), shader="cloth", tint=True), "pants": dk.material("pants", *t("pants"), shader="cloth", tint=True), "shoes": dk.material("shoes", *t("shoes"), tint=True), "gloves": dk.material("gloves", *t("gloves")), "helmet": dk.material("helmet", *t("helmet"), tint=True)}


def stage_build(who, plain=0):
    """LOD meshes on one skeleton with ambient occlusion in the colours, GLB and .blend. plain=1: shapes only, into $DK_WORK."""
    import dk, rider_build as B, rider_skin as Sk
    from scipy.spatial import cKDTree
    dk.reset(); w = Wardrobe(who); arm = B.armature(w.P.rig); mats = materials(who) if not plain else {k: dk.material(k) for k in ("skin", "hair", "shirt", "pants", "shoes", "gloves", "helmet")}; skin0 = w.skin()[1]; objs = []; ref = {}; unit = lambda n: n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    for lod, L in enumerate(w.L):
        parts = [skin0 if lod == 0 else B.decimate(skin0, L["skin"], w.names), w.to_rest(w.head_gear("hair", lod)[1])]
        for p, m in (("shirt", "shirt"), ("jeans", "pants")): g = w.garment(p, lod)[2]; parts.append(dict(v=g["v"], n=g["n"], W=g["W"], f=g["f"], uv=g["uv"], mat=m, wind=g["wind"], dark=g["dark"], rimv=g["rimv"]))
        parts += [w.shoes(lod)[1], w.gloves(lod)[2], w.to_rest(w.head_gear("helmet", lod)[1])]
        if not plain:
            if lod == 0:
                solids = [(p["v"], p["f"]) for p in parts if p["mat"] != "hair"]
                for p in parts:
                    if p["mat"] in ("helmet",): continue
                    n = unit(p["n"]); s = p["mat"] in ("skin", "hair"); a = np.clip(Sk.occlusion(p["v"], n, solids, rays=40, reach=0.26, short=0.0 if s else 0.09), 0, 1) ** (0.9 if s else 0.8); a[p.get("rimv", [])] = 0.80; a = np.maximum(R.smooth(a, R.edges_of(p["f"]), 1, 0.5), p.get("least", 0.0)); p["ao"] = a * p.get("dark", 1.0); ref[p["mat"]] = (cKDTree(np.c_[p["v"], n * 0.03]), a)
            else:
                for p in parts:
                    if p["mat"] in ref: t, a = ref[p["mat"]]; d, i = t.query(np.c_[p["v"], unit(p["n"]) * 0.03], k=4); q = 1 / np.maximum(d, 1e-4); p["ao"] = (a[i] * q).sum(1) / q.sum(1) * p.get("dark", 1.0)
        log(f"LOD{lod}", {p["mat"]: len(p["f"]) for p in parts}, "sum", sum(len(p["f"]) for p in parts)); objs.append(B.skinned(f"{who}_LOD{lod}", parts, w.names, mats, arm))
    log("shoe length", round(0.2975 * w.foot["k"], 3), "width", round(0.101 * w.foot["k"] * SHOE[who]["wide"], 3)); np.savez(R.cache(f"{who}_rig.npz"), names=np.array(w.P.rig.names), parent=w.P.rig.parent, M=w.P.rig.M, length=w.P.rig.length)
    if plain: dk.export_glb(R.cache(f"{who}_plain.glb"), [arm] + objs)
    else: dk.export_glb(f"{who}.glb", [arm] + objs); dk.save_blend(f"{who}.blend")


def stage_view(who, shots="back,face"): Rd.stage_view(who, shots)


STAGES = {"body": stage_body, "jeans": stage_jeans, "shirt": stage_shirt, "maps_shirt": stage_maps_shirt, "maps_pants": stage_maps_pants, "maps_skin": stage_maps_skin, "maps_gear": stage_maps_gear, "build": stage_build, "plain": lambda who: stage_build(who, 1), "view": stage_view}
if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        for who in (sys.argv[2:] or ["rider_c", "rider_d"]):
            with timer(f"{st} {who}"): STAGES[st.split(":")[0]](who, *[a.replace("+", ",") for a in st.split(":")[1:]])
