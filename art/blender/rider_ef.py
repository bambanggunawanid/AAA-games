"""Builds Vance (rider_e.glb) and Nova (rider_f.glb).

    tools/heavy.sh /opt/blenv/bin/python art/blender/rider_ef.py <stage>[,<stage>...] rider_e

Stages, in order (each caches its result in $DK_WORK):
    body        morph recipe, rig, ready-stance rest pose
    suit        the one-piece suit: leathers pushed out of the body and creased, or the overall draped by the cloth solver
    occ         short-range occlusion of the folds
    maps_shirt, maps_pants, maps_skin, maps_gear    textures
    build       all LODs on one skeleton, ambient occlusion, GLB and .blend ("plain" does it without textures, into $DK_WORK)
    view        contact sheets from the .blend, e.g. view:back,face"""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_ef_people
import rider as Rd, rider_lib as R
from rider_lib import log, timer

LODS = {"rider_e": [dict(suit=20500, skin=0, hand=1500), dict(suit=6400, skin=420, hand=330), dict(suit=1980, skin=150, hand=110)],
        "rider_f": [dict(suit=15800, skin=0, hand=700, fingers=560), dict(suit=5000, skin=2100, hand=260), dict(suit=1400, skin=600, hand=80)]}
HOOD = {"rider_e": "aero", "rider_f": "pilot"}


def clean(w):
    """The unwrap leaves the scene with removed objects; start the export from an empty one."""
    import dk
    dk.reset(); return w


def stage_body(who):
    if not os.path.exists(R.cache("rider_a_body.npz")): Rd.stage_body("rider_a")
    Rd.stage_body(who)


def stage_suit(who):
    import dk, rider_ef_suit as Su
    dk.reset()
    if who == "rider_e": S = Su.crease_leathers(Su.Suit(who))
    else: S = Su.drape_overall(Su.Suit(who, 1))
    Su.save(S)


class Wardrobe:
    def __init__(self, who):
        import rider_skin as Sk, rider_head as Hd, rider_ef_head as Eh, rider_ef_suit as Su, rider_ef_paint as Ep
        self.who, self.P, self.L, self.nova = who, Sk.Person(who), LODS[who], who == "rider_f"; self.H = Hd.Head(self.P.z); self.D = Eh.Dome(self.H, HOOD[who]); self.names = self.P.names; self.S = Su.load(who)
        if self.nova: Ep.relief(self.S)

    def suit(self, lod, open_=False):
        import rider_ef_suit as Su
        L = Su.thin(self.S, self.L[lod]["suit"])
        if lod < 2 and not open_: L = Su.lips(L, self.S, (0.030, 0.034), (0.0024, 0.0034))
        return Su.split(L)

    def to_rest(self, part):
        W = R.limit_influences(part["W"], 4); return dict(part, v=self.P.rest(part["v"], W), n=self.P.rest_n(part["n"], W), W=W)

    def kit(self, what, lod, paint=False):
        import rider_gear as Gr, rider_ef_head as Eh, rider_cd as Cd
        K = Gr.Kit(self.names)
        if what == "helmet": Eh.build_helmet(K, self.D, lod, paint)
        elif what == "glasses": Eh.build_glasses(K, self.D, lod)
        else: Eh.build_hair(K, self.H, self.D, lod, self.nova)
        return Cd.tidy(K)

    def gloves(self, lod):
        """Kit to paint, part for the mesh: the pair of gloves, and sliders or harness in the same atlas."""
        import rider_skin as Sk, rider_cd_skin as Cs, rider_ef_gear as Eg, rider_cd as Cd, rider_gear as Gr
        K, fr = (Cs.build_hands(self.P, lod, self.L[lod]["hand"]) if self.nova else Sk.build_glove(self.P, lod, self.L[lod]["hand"])); Cd.tidy(K); pair = Sk.pair_of_gloves(self.P, K); X = Cd.tidy(Eg.build_web(self.S, self.P, self.names, lod, self.H) if self.nova else Eg.build_sliders(self.S, self.P, self.names, lod)); both = Gr.Kit(self.names); both.pieces = K.pieces + X.pieces; m = X.merged("gloves"); k = len(pair["v"]); part = dict(mat="gloves", f=np.vstack([pair["f"], m["f"] + k]), **{a: np.concatenate([pair[a], m[a]]) for a in ("v", "n", "W", "uv")}); return both, fr, part

    def shoes(self, lod):
        import rider_ef_gear as Eg, rider_cd as Cd
        return Cd.tidy(Eg.build_shoes(self.who, self.P, self.names, lod))

    def skin(self, paint=False):
        import rider_cd_skin as Cs, rider_gear as Gr
        G = self.P.G[self.P.ix["head"]]; v, T = self.D.solid(); solid = (v @ G[:3, :3].T + G[:3, 3], T); cov = [Cs.hand_shell(self.P, False)[0]] if self.nova else []; K, part = Cs.build_skin(self.P, self.H, [(self.S.x, self.S.T)], solid, cov, self.L[0].get("fingers", 700), teeth=False)
        for p in K.pieces:                                         # nothing below the collar
            if p["name"] == "throat": m = (p["ref"][p["f"]][:, :, 2] > self.S.F.neck[2] - 0.055).any(1); p["f"], p["uv"], p["st"] = p["f"][m], p["uv"][m], p["st"][m]
        for p in K.pieces:                                         # nor inside the helmet
            if p["name"] == "head": m = ~self.D.inside(p["ref"] + (0, 0, -0.012), 0.004)[p["f"]].all(1); p["f"], p["uv"], p["st"] = p["f"][m], p["uv"][m], p["st"][m]
        if not self.nova:                                          # below helmet and above collar only
            K2 = Gr.Kit(self.names); K2.eyes = K.eyes; K2.pieces = [p for p in K.pieces if p["name"] in (("head", "throat", "eye") if paint else ("head", "throat"))]; K = K2; part = K.merged("skin"); part["under"] = np.concatenate([p["under"] for p in K.pieces])
        else: K.pieces = [p for p in K.pieces if not p["name"].startswith("leg")]; under = [p["under"] for p in K.pieces]; part = K.merged("skin"); part["under"] = np.concatenate(under)
        part["least"] = np.concatenate([np.full(len(p["v"]), 0.62 if p["name"] == "eye" else 0.0) for p in K.pieces]); return K, part


def stage_occ(who):
    import dk, rider_ef_paint as Ep
    dk.reset(); w = Wardrobe(who); R.save_npz(f"{who}_occ.npz", a=Ep.occlusion(w.S))


def stage_maps(who, part, size):
    import dk, rider_ef_paint as Ep
    dk.reset(); w = Wardrobe(who); q = {p["mat"]: p for p in w.suit(0, True)}[part]; C = Ep.Cloth(w.S, part, q, size, R.load_npz(f"{who}_occ.npz")["a"]); (Ep.overall if w.nova else Ep.leathers)(C); C.save(f"{who}_{part}", orm=1024 if size > 1024 else 512)


def stage_maps_skin(who):
    import dk, rider_cd_skin as Cs, rider_gear as Gr
    dk.reset(); w = Wardrobe(who); K, part = w.skin(True); o = Rd._plain("t", part, w.names); Real = Gr.Canvas

    class Freckled(Real):
        def save(self, *a, **k):
            if w.nova: freckles(self, w.H)
            return Real.save(self, *a, **k)
    Cs.Canvas = Freckled; q = dict(brow=(0.60, 0.33, 0.18), beard=0.0, fem=1.0, hairy=0.0, palm_light=0.10) if w.nova else dict(brow=(0.26, 0.18, 0.13), beard=0.25, fem=0.0, hairy=0.5, palm_light=0.0); Cs.paint_skin(part, K, o, who, w.P, w.H, **q)


def freckles(C, H):
    """Small brown spots, dense over nose and cheekbones, thinner on forehead, neck and forearms; grey-green eyes."""
    ss = C.X.smoothstep; rng = np.random.default_rng(8); p = C.pos; e = H.eye; i = C.sel("head", "throat", "arm_l", "hand_l"); q = p[i]; from scipy.spatial import cKDTree
    head = np.isin(C.pid[i], [k for k, x in enumerate(C.kit.pieces) if x["name"] == "head"]); face = np.exp(-((q[:, 2] - e[2] + 0.026) / 0.026) ** 2) * ss(-0.02, -0.075, q[:, 1] - H.cy) * head; dens = np.clip(0.10 + 0.95 * face + 0.16 * head * (q[:, 2] > e[2]), 0, 1); dens[~head] = 0.16; pick = rng.permutation(len(i))[:9000]; pick = pick[rng.random(len(pick)) < dens[pick] * np.where(head[pick], 0.26, 0.10)]; r = np.where(rng.random(len(pick)) < 0.2, rng.uniform(0.0011, 0.0016, len(pick)), rng.uniform(0.0006, 0.0011, len(pick))); s = rng.uniform(0.40, 0.95, len(pick)); d, j = cKDTree(q[pick]).query(q, k=3); m = (ss(1.15, 0.55, d / r[j]) * s[j]).max(1); m *= 1 - ss(0.012, 0.007, np.linalg.norm((np.abs(q) * (1, 0, 0) + q * (0, 0, 1) - (e[0], 0, e[2])) * (0.55, 0, 1), axis=1)) * head
    C.col[i] *= 1 - m[:, None] * np.array([0.20, 0.40, 0.50]); k = C.sel("eye"); g = C.col[k]; w = (g.max(1) - g.min(1) > 0.10) & (g.max(1) < 0.62) & (g[:, 0] > g[:, 2]); C.col[k[w]] = g[w].mean(1, keepdims=True) * np.array([0.95, 1.22, 0.92]) * 1.15; blush = np.exp(-(((np.abs(q[:, 0]) - 0.042) / 0.016) ** 2 + ((q[:, 2] - e[2] + 0.036) / 0.016) ** 2)) * head * ss(0, -0.05, q[:, 1] - H.cy); C.col[i] *= 1 - 0.8 * blush[:, None] * np.array([0.0, 0.09, 0.08]); C.col = np.clip(C.col, 0, 1)


def stage_maps_gear(who):
    import dk, rider_gear as Gr, rider_head as Hd, rider_ef_head as Eh, rider_ef_gear as Eg, rider_cd as Cd
    dk.reset(); w = Wardrobe(who); K = w.kit("helmet", 0, True); part = K.merged("helmet"); Eh.paint_helmet(Gr.Canvas(K, part, Rd._plain("h", part, w.names), 1024), f"{who}_helmet", w.D)
    K = w.kit("glasses", 0); part = K.merged("glasses"); Eh.paint_glasses(Gr.Canvas(K, part, Rd._plain("g", part, w.names), 512), f"{who}_glasses", w.D.kind)
    K, fr, _ = w.gloves(0); part = K.merged("gloves"); first = lambda n: next((i for i, p in enumerate(K.pieces) if p["name"] == n), -1); half = [i for i, p in enumerate(K.pieces) if p["name"] != "slider" or i == first("slider")]; Eg.paint_gloves(Gr.Canvas(K, part, Rd._plain("v", part, w.names), 1024, keep=np.isin(part["pid"], half)), f"{who}_gloves", w.P, fr, w.nova)
    K = w.shoes(0); part = K.merged("shoes"); Eg.paint_shoes(Gr.Canvas(K, part, Rd._plain("s", part, w.names), 1024, keep=np.isin(part["pid"], np.arange(len(K.pieces) // 2))), f"{who}_shoes", w.nova); Hd.paint_hair(f"{who}_hair", size=1024 if w.nova else 512, seed=5, curl=1.0); Cd.shrink(who, "hair", 84); Cd.shrink(who, "shoes", 84)          # normal and ORM at half size


def materials(who):
    import dk
    m = lambda k, e: os.path.join(R.WORK, f"{who}_{k}_{e}"); t = lambda k: (m(k, "base.webp"), m(k, "normal.jpg"), m(k, "orm.jpg")); sh = "cloth" if who == "rider_f" else "standard"
    return {"skin": dk.material("skin", *t("skin"), shader="skin", tint=True), "hair": dk.material("hair", *t("hair"), tint=True, cutout=True, two_sided=True), "shirt": dk.material("shirt", *t("shirt"), shader=sh, tint=True), "pants": dk.material("pants", *t("pants"), shader=sh, tint=True), "shoes": dk.material("shoes", *t("shoes"), tint=True), "gloves": dk.material("gloves", *t("gloves")), "helmet": dk.material("helmet", *t("helmet"), tint=True), "glasses": dk.material("glasses", *t("glasses"))}


def stage_build(who, plain=0):
    """LOD meshes on one skeleton with ambient occlusion in the colours, GLB and .blend. plain=1: shapes only, into $DK_WORK."""
    import dk, rider_build as B, rider_skin as Sk
    from scipy.spatial import cKDTree
    dk.reset(); w = clean(Wardrobe(who)); arm = B.armature(w.P.rig); mats = materials(who) if not plain else {k: dk.material(k) for k in ("skin", "hair", "shirt", "pants", "shoes", "gloves", "helmet", "glasses")}; skin0 = w.skin()[1]; objs = []; ref = {}; unit = lambda n: n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    for lod, L in enumerate(w.L):
        parts = [skin0 if lod == 0 else B.decimate(skin0, L["skin"], w.names)] + w.suit(lod) + [w.to_rest(w.kit(k, lod).merged(k)) for k in ("hair", "helmet", "glasses")] + [w.shoes(lod).merged("shoes"), w.gloves(lod)[2]]; parts = [p for p in parts if len(p["f"])]
        if not plain:
            if lod == 0:
                solids = [(p["v"], p["f"]) for p in parts if p["mat"] != "hair"]
                for p in parts:
                    if p["mat"] in ("helmet", "glasses"): continue
                    n = unit(p["n"]); s = p["mat"] in ("skin", "hair"); a = np.clip(Sk.occlusion(p["v"], n, solids, rays=36, reach=0.26, short=0.0 if s else 0.085), 0, 1) ** (0.9 if s else 0.8); a = np.maximum(R.smooth(a, R.edges_of(p["f"]), 1, 0.5), p.get("least", 0.0)); ref[p["mat"]] = (cKDTree(np.c_[p["v"], n * 0.03]), a); p["ao"] = a * p.get("dark", 1.0)
            else:
                for p in parts:
                    if p["mat"] in ref: t, a = ref[p["mat"]]; d, i = t.query(np.c_[p["v"], unit(p["n"]) * 0.03], k=4); q = 1 / np.maximum(d, 1e-4); p["ao"] = (a[i] * q).sum(1) / q.sum(1) * p.get("dark", 1.0)
        log(f"LOD{lod}", {p["mat"]: len(p["f"]) for p in parts}, "sum", sum(len(p["f"]) for p in parts)); objs.append(B.skinned(f"{who}_LOD{lod}", parts, w.names, mats, arm))
    np.savez(R.cache(f"{who}_rig.npz"), names=np.array(w.P.rig.names), parent=w.P.rig.parent, M=w.P.rig.M, length=w.P.rig.length)
    if plain: dk.export_glb(R.cache(f"{who}_plain.glb"), [arm] + objs)
    else: dk.export_glb(f"{who}.glb", [arm] + objs); dk.save_blend(f"{who}.blend")


STAGES = {"body": stage_body, "suit": stage_suit, "occ": stage_occ, "maps_shirt": lambda who: stage_maps(who, "shirt", 2048), "maps_pants": lambda who: stage_maps(who, "pants", 1024), "maps_skin": stage_maps_skin, "maps_gear": stage_maps_gear, "build": stage_build, "plain": lambda who: stage_build(who, 1), "view": lambda who, shots="back,face": Rd.stage_view(who, shots)}
if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        for who in (sys.argv[2:] or ["rider_e", "rider_f"]):
            with timer(f"{st} {who}"): STAGES[st.split(":")[0]](who, *[a.replace("+", ",") for a in st.split(":")[1:]])
