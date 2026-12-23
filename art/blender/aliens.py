"""Builds the aliens (public/assets/models/alien_a.glb Zix, alien_b.glb Brugg) on the riders' skeleton.

    tools/heavy.sh /opt/blenv/bin/python art/blender/aliens.py <stage>[,<stage>...] [alien_a] [alien_b]

Stages, in order (each caches its result in $DK_WORK; "stage:x+y" passes "x,y"):
    body      MakeHuman body with every bone stretched and widened, rider_a's rest rotations, spare fingers removed
    cloth     a one-piece suit draped over it by Blender's cloth solver (1.5 minutes each)
    sculpt    heads, hands, boots, armour: distance functions of aliens_parts.py -> dense and low meshes; sculpt:head+hand redoes some
    trim      only after lowering triangle numbers in aliens_parts.py
    uv, maps  one atlas per material, painted by aliens_paint.py; maps:skin+shirt redoes some
    build     LODs, occlusion, glowing seams, GLB and .blend
    view:body|face|back|legs, poses:tuck+hv_tuck, clay    contact sheets in $DK_WORK
The first run also builds rider_a's bare body through rider.py, because its rest rotations are the common ones."""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_lib as R
from rider_lib import log, timer, save_npz, load_npz

# macro: MakeHuman body to start from.  bones: (length, width across, depth) factors per bone.  drop: fingers this one has not got.
WHO = {
    "alien_a": dict(name="Zix", height=1.70, sole=0.030, macro=dict(gender="male", age_old=0.0, muscle=0.50, weight=0.12, ideal=0.55), drop=("pinky",),
        bones={"spine_01": (1.0, .90, .92), "spine_02": (1.02, .90, .92), "spine_03": (1.02, .94, .94), "neck_01": (1.75, .82, .82), "pelvis": (1.0, .90, .92),
               "clavicle": (.90, 1, 1), "upperarm": (1.10, .90, .90), "lowerarm": (1.20, .86, .86), "hand": (1.10, .88, .88), "thigh": (1.07, .86, .88), "calf": (1.10, .88, .90), "foot": (1.0, .95, 1.0), "digit": (1.22, 1, 1), "thumb": (1.15, 1, 1)}, fan=dict(index=-.004, middle=.010, ring=.024)),
    "alien_b": dict(name="Brugg", height=1.865, sole=0.050, macro=dict(gender="male", age_old=0.0, muscle=1.0, weight=0.62, ideal=0.0), drop=("ring", "pinky"),
        bones={"pelvis": (1.0, 1.24, 1.18), "spine_01": (1.0, 1.36, 1.28), "spine_02": (1.02, 1.46, 1.32), "spine_03": (1.02, 1.44, 1.32), "neck_01": (.34, 1.5, 1.5), "clavicle": (1.26, 1.30, 1.30),
               "upperarm": (1.0, 1.42, 1.42), "lowerarm": (1.06, 1.55, 1.55), "hand": (1.05, 1.4, 1.4), "thigh": (.98, 1.22, 1.18), "calf": (1.0, 1.22, 1.20), "foot": (1.0, 1.2, 1.1), "digit": (.92, 1, 1), "thumb": (1.05, 1, 1)}, fan=dict(index=.004, middle=.040)),
}


def key(b): return b[:-2] if b[-2:] in ("_l", "_r") else b


def reshape(v, W, rig, spec):
    """Scales every bone of a body along and across itself; joints move with their parents, skin follows by its weights."""
    n = len(rig.names); S = [np.diag([spec.get(key(b), spec["digit"] if key(b)[:-3] in ("index", "middle", "ring", "pinky") else spec["thumb"] if b.startswith("thumb") else (1, 1, 1))[k] for k in (1, 0, 2)]) for b in rig.names]; H = rig.M[:, :3, 3].copy(); h0 = H.copy(); A = np.zeros((n, 3, 3))
    for i, b in enumerate(rig.names):
        B = rig.M[i, :3, :3]; A[i] = B @ S[i] @ B.T; p = rig.parent[i]
        if p >= 0: H[i] = H[p] + (A[p] @ (h0[i] - h0[p]) if rig.names[p] != "Root" else h0[i] - h0[p])
        rig.length[i] *= S[i][1, 1]
    out = np.zeros_like(v)
    for i in range(n): out += W[:, i:i + 1] * (H[i] + (v - h0[i]) @ A[i].T)
    rig.M[:, :3, 3] = H; return out


def stage_body(who):
    import rider as Rd
    if not os.path.exists(R.cache("rider_a_body.npz")): Rd.stage_body("rider_a")
    P = WHO[who]; base, f, ft, vt = R.load_base(); cubes = R.joint_cubes(); v = R.to_blender(R.morph(base, R.macro(**P["macro"]))); nb = 13380; v[:, 2] -= v[:nb, 2].min(); v *= P["height"] / v[:nb, 2].max()
    rig0 = R.Rig.from_mpfb(v, cubes); i = rig0.idx["Root"]; rig0.M[i, :3, 3] = 0; W = R.weights_matrix(rig0.names, nb)
    b = reshape(v[:nb], W, rig0, P["bones"]); a = load_npz("rider_a_body.npz"); ra = R.Rig(a["names"], a["parent"], a["M"], a["length"]); d = dict(body=b, W=W); G = Rd.pose_like(rig0, ra); G = Rd.ground(d, rig0, G, P["sole"]); G[i] = np.eye(4); rig = rig0.posed(G)
    for n in rig.names: rig.M[rig.idx[n], :3, :3] = ra.M[ra.idx[n], :3, :3]
    for sd in "lr":                                                              # the fingers that are left share the whole palm
        e = rig.head(f"pinky_01_{sd}") - rig.head(f"index_01_{sd}"); e /= np.linalg.norm(e)
        for fg, at in P["fan"].items():
            for k in (1, 2, 3):
                for m in (rig.M, rig0.M): j = rig.idx[f"{fg}_0{k}_{sd}"]; q = rig.idx[f"hand_{sd}"]; m[j, :3, 3] += (e if m is rig.M else G[q][:3, :3].T @ e) * at
    keep = [k for k, n in enumerate(rig.names) if not any(n.startswith(x) for x in P["drop"])]; par = [keep.index(rig.parent[k]) if rig.parent[k] >= 0 else -1 for k in keep]; full = W; W = W.copy()
    for k, n in enumerate(rig.names):
        if k not in keep: W[:, rig.idx["hand_" + n[-1]]] += W[:, k]
    rg = [k for k, n in enumerate(rig.names) if n.startswith(("pelvis", "spine", "thigh"))]; m = full[:, rg].sum(1); cz = rig0.head("thigh_l")[2]; near = np.exp(-(np.abs(b[:, 2] - cz + .03) / .17) ** 4); e = R.edges_of(f)      # cloth spans hollows: fill the folds of hips and trunk
    for it in range(260):
        n = R.vertex_normals(b, f); q = R.smooth(b, e, 1, .5) - b; b = b + n * np.maximum((q * n).sum(1), 0)[:, None] * (m * (near if it > 24 else np.maximum(near, .8)))[:, None] * 1.4
    b = b + (R.smooth(b, e, 10, .5) - b) * (m * near)[:, None]; p = R.skin(b, full, G); save_npz(f"{who}_body.npz", v0=b, v=p, f=f, ft=ft, vt=vt, W=W[:, keep], names=np.array(rig.names)[keep], parent=np.array(par), M0=rig0.M[keep], M=rig.M[keep], length=rig.length[keep], G=G[keep])
    log(P["name"], "bare body stands", round(b[:, 2].max() - b[:, 2].min(), 3), "in the ready stance", round(p[:, 2].max(), 3), len(keep), "bones")
    for q in ("pelvis", "thigh_l", "calf_l", "foot_l", "ball_l", "spine_03", "neck_01", "head", "upperarm_l", "lowerarm_l", "hand_l", "index_01_l"):
        ra_h = ra.head(q); log(f"  {q:11s}", np.round(rig.head(q), 3), "rider_a", np.round(ra_h, 3))


REGION = {"torso": ("pelvis", "spine", "clavicle"), "arm": ("upperarm", "lowerarm"), "leg": ("thigh", "calf")}


class Body:
    """The bare body as a tailor's dummy: A-pose (v0) and rest pose (v), fine surfaces of both, weights."""

    def __init__(self, who):
        z = self.z = load_npz(f"{who}_body.npz"); self.who, self.names = who, [str(n) for n in z["names"]]; self.ix = {n: i for i, n in enumerate(self.names)}; self.rig = R.Rig(self.names, z["parent"], z["M"], z["length"]); self.rig0 = R.Rig(self.names, z["parent"], z["M0"], z["length"]); self.G = z["G"]
        S, q = R.subdiv(z["f"], len(z["v0"])); self.v0, self.v, self.W, self.f = S @ z["v0"], S @ z["v"], np.asarray(S @ z["W"].astype(float)), q; self.W = R.smooth(self.W, R.edges_of(q), 6, 0.5)
        self.S0, self.S1 = R.Surface(self.v0, q), R.Surface(self.v, q); self.sum = lambda W, *k: W[:, [i for i, n in enumerate(self.names) if n.startswith(tuple(k))]].sum(1); self.side = lambda W, s: W[:, [i for i, n in enumerate(self.names) if n.endswith("_" + s)]].sum(1)

    def h(self, n): return self.rig0.head(n)                                     # joints in the A-pose
    def t(self, n): return self.rig0.tail(n)
    def sd(self, p): return self.S0.signed(p)[2]
    def near(self, p, rest=False): S = self.S1 if rest else self.S0; t, b, _ = S.query(p); return S.interp(self.W, t, b)
    def to_a(self, p): t, b, _ = self.S1.query(p); return self.S1.interp(self.v0, t, b), self.S1.interp(self.S0.n, t, b), self.S1.interp(self.W, t, b)   # what lies under a point of the rest pose
    def rest(self, v, W): return R.skin(v, R.limit_influences(np.asarray(W, float), 4), self.G)


# suit: grow = how much more cloth than skin (torso, limbs); lift = distance from the skin
CLOTH = {"alien_a": dict(lift=.007, grow=(-.030, -.095), frames=36, steps=1), "alien_b": dict(lift=.012, loose=.024, grow=(-.055, -.10), frames=40, steps=1)}


def stage_cloth(who):
    """One-piece suit: the fine body mesh a little too large, dropped onto the body by the cloth solver, so that it wrinkles where a
    crouching body makes cloth wrinkle."""
    import bpy, dk
    dk.reset(); B = Body(who); C = CLOTH[who]; Wv = B.W; f = B.f; bare = B.sum(Wv, "head", "neck") + B.sum(Wv, "hand", "thumb", "index", "middle", "ring", "pinky") + B.sum(Wv, "foot", "ball"); limb = B.sum(Wv, "thigh", "calf", "upperarm", "lowerarm"); arm = B.sum(Wv, "upperarm", "lowerarm")
    if who == "alien_b": bare = bare + np.where(arm > .62, 1, 0)
    ok = (bare[f] < .5).all(1); v, q, used = R.compact(B.v, f[ok]); n = B.S1.n[used]; e = R.edges_of(q); lb = limb[used]; leg = B.sum(Wv, "thigh", "calf")[used]; loose = C.get("loose", 0) * np.clip(leg, 0, 1) * np.clip((B.v0[used][:, 2] - B.h("foot_l")[2] - .13) / .12, 0, 1) * np.clip((B.h("pelvis")[2] + .04 - B.v0[used][:, 2]) / .10, 0, 1); x = R.smooth(v + n * (C["lift"] + loose)[:, None], e, 8, .5)
    pin = np.zeros(len(v)); pin[np.concatenate(R.boundary_loops(q))] = 1; z0 = B.v0[used][:, 2]; hip = B.h("pelvis")[2] + .055; pin = np.maximum(pin, np.exp(-((z0 - hip) / .012) ** 2) * (arm[used] < .3)); a = R.smooth(pin, e, 2, .5); pin = np.clip(np.maximum(pin, a), 0, 1)
    body = dk.mesh_from_arrays("body", B.v, f); body.modifiers.new("c", "COLLISION"); body.collision.thickness_outer = .002; body.collision.cloth_friction = 8
    o = dk.mesh_from_arrays("suit", x, q); g = o.vertex_groups.new(name="pin"); h = o.vertex_groups.new(name="grow"); [g.add([i], float(p), "REPLACE") for i, p in enumerate(pin)]; w = np.clip(lb if who == "alien_a" else leg, 0, 1); [h.add([i], float(p), "REPLACE") for i, p in enumerate(w)]
    m = o.modifiers.new("cloth", "CLOTH"); s = m.settings; s.quality = 6; s.mass = .25; s.vertex_group_mass = "pin"; s.vertex_group_shrink = "grow"; s.shrink_min, s.shrink_max = C["grow"]; s.tension_stiffness = s.compression_stiffness = 18; s.shear_stiffness = 6; s.bending_stiffness = .35; s.tension_damping = s.compression_damping = 8
    m.collision_settings.distance_min = .003; m.collision_settings.collision_quality = 3; sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, C["frames"]; m.point_cache.frame_start, m.point_cache.frame_end = 1, C["frames"]
    for k in range(1, C["frames"] + 1): sc.frame_set(k)
    dk.apply_mods(o); y = dk.verts_of(o).astype(float); d = np.linalg.norm(y - x, axis=1); _, _, sd = B.S1.signed(y); y += B.S1.signed(y)[1] * np.clip(.0025 - sd, 0, .02)[:, None]; y = R.smooth(y, e, 1, .4)
    log(who, "suit", len(q), "quads moved mean", d.mean().round(4), "max", d.max().round(3)); save_npz(f"{who}_suit.npz", v=y, f=q, used=used)


def limited(W): return R.limit_influences(np.asarray(W, float), 4)


def stage_sculpt(who, only=""):
    """Meshes every distance-function part: dense and low, in A-pose and rest pose."""
    import dk, aliens_kit as K, aliens_parts as Pt
    dk.reset(); B = Body(who)
    for d in Pt.PARTS[who](B):
        if only and d["name"] not in only.split(","): continue
        lo, hi = np.asarray(d["box"][0], float), np.asarray(d["box"][1], float); lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        with timer(d["name"]):
            v, f = K.iso(d["fn"], lo, hi, d["h"]); v, f = K.keep_parts(v, f); edge = ((v.min(0) - lo < d["h"]) | (hi - v.max(0) < d["h"])); Pt.BOLTS = False; probe = v[:: max(1, len(v) // 4000)]; plain = np.abs(d["fn"](probe)).max() > d["h"]; lv, lf = K.decimated(*(K.keep_parts(*K.iso(d["fn"], lo, hi, d["h"])) if plain else (v, f)), d["tris"]); Pt.BOLTS = True; W = d["W"]; out = {}
            for k, q in (("h", v), ("l", lv)):
                w = W(q) if callable(W) else np.zeros((len(q), len(B.names)))
                if not callable(W): [w.__setitem__((slice(None), B.ix[b]), x) for b, x in ({W: 1.0} if isinstance(W, str) else W).items()]
                w = limited(w); out[k + "a"], out[k + "W"], out[k + "r"] = q, w.astype(np.float32), B.rest(q, w)
            log(who, d["name"], len(f), "->", len(lf), "box hit" if edge.any() else "", edge if edge.any() else ""); save_npz(f"{who}_p_{d['name']}.npz", hf=f, lf=lf, **{k: x.astype(np.float32) for k, x in out.items()})


def stage_clay(who, views="0/4,140/8", only="", lod=0):
    """Fast look at everything together."""
    import bpy, dk, aliens_kit as K, aliens_parts as Pt
    dk.reset(); B = Body(who); tone = dict(skin=(.45, .62, .55), helmet=(.55, .45, .75) if who == "alien_a" else (.75, .45, .25), shoes=(.25, .25, .28), eyes=(.3, .9, 1)); s = load_npz(f"{who}_suit.npz"); objs = []
    def put(v, f, c): o = dk.mesh_from_arrays("c", v, f); m = bpy.data.materials.new("c"); m.diffuse_color = (*c, 1); o.data.materials.append(m); objs.append(o)
    if not only: put(s["v"], s["f"], (.38, .38, .44))
    for d in Pt.PARTS[who](B):
        if (only and d["name"] not in only.split("+")) or not os.path.exists(R.cache(f"{who}_p_{d['name']}.npz")): continue
        z = load_npz(f"{who}_p_{d['name']}.npz"); c = tone[d["mat"]] if d["name"] != "eye" else (.03, .03, .05); put(z["lr"], z["lf"], c)
        if d.get("mirror"): put(z["lr"] * (-1, 1, 1), z["lf"][:, ::-1], c)
    if who == "alien_b":
        G = B.G[B.ix["head"]]
        for (x, y, z), r, _ in Pt.BRUGG_EYES:
            for sg in (1, -1): t = np.linspace(0, np.pi, 13); u = np.linspace(0, 2 * np.pi, 25); g = np.stack([np.outer(np.sin(t), np.cos(u)), np.outer(np.sin(t), np.sin(u)), np.outer(np.cos(t), np.ones(25))], -1).reshape(-1, 3) * r + Pt.brugg_head_joint(B) + (x * sg, y, z); i, j = [a.ravel() for a in np.meshgrid(np.arange(12), np.arange(24), indexing="ij")]; put(g @ G[:3, :3].T + G[:3, 3], np.stack([i * 25 + j, i * 25 + 25 + j, i * 25 + 26 + j, i * 25 + j + 1], 1), (1, .6, .1))
    h = B.rig.head("head"); near = bool(only) or lod == "face"; vs = [tuple(map(float, x.split("/"))) for x in views.split(",")]; o = np.vstack([dk.verts_of(q) for q in objs]) if near else None; tg = tuple((o.min(0) + o.max(0)) / 2) if only else tuple(h + (0, .02, .06)) if near else (0, .05, .82); ds = float(np.linalg.norm(o.max(0) - o.min(0))) * 1.75 if only else .95 if near else 3.4
    bpy.context.scene.view_settings.view_transform = "Standard"; bpy.context.scene.display.shading.background_type = "VIEWPORT"; bpy.context.scene.display.shading.background_color = (.45, .47, .5); [setattr(q, "color", (1, 1, 1, 1)) for q in objs]; _wb(); dk_preview(os.path.join(R.WORK, f"{who}_clay.png"), tg, ds, vs)


def _wb():
    import bpy
    sh = bpy.context.scene.display.shading; sh.light = "STUDIO"; sh.show_cavity = True; sh.cavity_type = "BOTH"; sh.show_shadows = True; sh.color_type = "MATERIAL"


def dk_preview(path, target, dist, views, res=(500, 500), cols=4, lens=55):
    """dk.preview resets the shading of Workbench, so this one keeps it."""
    import bpy, dk
    from PIL import Image
    s = bpy.context.scene; s.render.engine = "BLENDER_WORKBENCH"; s.render.resolution_x, s.render.resolution_y = res; s.render.image_settings.file_format = "PNG"; im = []
    for i, (a, e) in enumerate(views): dk.camera_to(target, dist, a, e, lens); p = os.path.join(R.WORK, f"_c{os.getpid()}.png"); s.render.filepath = p; bpy.ops.render.render(write_still=True); im.append(Image.open(p).convert("RGB").copy())
    c = min(cols, len(im)); sh = Image.new("RGB", (c * res[0], -(-len(im) // c) * res[1])); [sh.paste(m, ((i % c) * res[0], i // c * res[1])) for i, m in enumerate(im)]; sh.save(path)


# ------------------------------------------------------------------------------------------------ meshes of the game
SUIT = {"alien_a": dict(shirt=7000, pants=4200, boot=.215, waist=.055), "alien_b": dict(shirt=4600, pants=4600, boot=.150, waist=.055)}


def cloth_pieces(who, B):
    """Shirt and trousers from the draped suit: low mesh, dense normals, charts (front and back of trunk, sleeves, legs)."""
    import aliens_kit as K
    s = load_npz(f"{who}_suit.npz"); C = SUIT[who]; a, W, q = B.v0[s["used"]], B.W[s["used"]], s["f"]; e = R.edges_of(q); W = R.smooth(W, e, 5, .5); S, hq = R.subdiv(q, len(a)); hv, ha, hW = S @ s["v"], S @ a, S @ W; hf = R.tri_of(hq); cv = K.curvature(hv, hf, .005)
    c = R.cache(f"{who}_suitlow.npz")
    if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(R.cache(f"{who}_suit.npz")): z = np.load(c); lv, lf = z["v"], K.good(z["v"], z["f"])
    else: lv, lf = K.decimated(s["v"], R.tri_of(q), C["shirt"] + C["pants"] + 600); np.savez(c, v=lv, f=lf)
    H = R.Surface(hv, hf); t, b, _ = H.query(lv); la, lW = H.interp(ha, t, b), H.interp(hW, t, b); na = H.interp(R.vertex_normals(ha, hf), t, b); m = la[lf].mean(1); w = lW[lf].mean(1); arm = B.sum(w, "upperarm", "lowerarm") > .55; zb = B.h("pelvis")[2] + C["waist"]; top = arm | (m[:, 2] > zb); keep = (la[lf][:, :, 2] > B.h("foot_l")[2] + C["boot"]).any(1); ny = na[lf].mean(1)
    trunk = np.abs(m[:, 0]); lab = np.where(arm, 2 + 2 * (m[:, 0] > 0), np.where(top, 0, 6 + 2 * (m[:, 0] > 0))) + (ny[:, 1] > 0); lab = K._tidy(lf, lab, 8); out = {}
    for nm, sel in (("shirt", top & keep), ("pants", ~top & keep)):
        v, f, used = R.compact(lv, lf[sel]); u = np.unique(lab[sel], return_inverse=True)[1]; out[nm] = dict(name=nm, v=v, f=f, W=limited(lW[used]), hi=(hv, hf), attrs=dict(a=ha.astype(np.float32), cv=cv), chart=lambda v, f, u=u: u, a=la[used])
    return out


def sheets(who, B, uv=True):
    """The five materials with all their pieces."""
    import aliens_kit as K, aliens_parts as Pt
    S = {m: K.Sheet(m, B.names) for m in ("skin", "shirt", "pants", "shoes", "helmet")}; g = cloth_pieces(who, B); S["low"] = {}
    for nm, d in g.items(): a = d.pop("a"); p = S[nm].add(**d, lods=(1, .25, .065) if nm == "shirt" else (1, .25, .07)); p["a"] = a; S["low"][nm] = p
    for d in Pt.PARTS[who](B):
        z = load_npz(f"{who}_p_{d['name']}.npz"); ch = d.get("chart"); la, lf = z["la"].astype(float), z["lf"]; lf = K.good(z["lr"], lf); u = ch(la, lf) if ch else None; h = np.linalg.norm(z["ha"][z["hf"][:, 0]] - z["ha"][z["hf"][:, 1]], axis=1).mean()
        p = S[d["mat"]].add(d["name"], z["lr"].astype(float), lf, z["lW"], hi=(z["hr"].astype(float), z["hf"]), attrs=dict(a=z["ha"], cv=K.curvature(z["ha"].astype(float), z["hf"], h)), chart=None if u is None else (lambda v, f, u=u: u), scale=d.get("scale", 1), lods=d.get("lods", Pt.LOD), mirror=d.get("mirror"), angle=60, hard=d["mat"] == "helmet"); p["a"] = la; S["low"][d["name"]] = p
    if uv: [S[m].load(f"{who}_{m}") for m in S if m != "low"]
    return S


def stage_trim(who):
    """Brings low meshes down to the triangle numbers of aliens_parts without sculpting again."""
    import dk, aliens_kit as K, aliens_parts as Pt
    dk.reset(); B = Body(who)
    if os.path.exists(R.cache(f"{who}_suitlow.npz")): os.remove(R.cache(f"{who}_suitlow.npz"))
    for d in Pt.PARTS[who](B):
        n = f"{who}_p_{d['name']}.npz"; z = load_npz(n)
        if len(z["lf"]) <= d["tris"] * 1.02: continue
        v, f = K.decimated(z["la"].astype(float), z["lf"], d["tris"]); S = R.Surface(z["la"].astype(float), z["lf"][np.linalg.norm(R.face_normals(z["la"].astype(float), z["lf"]), axis=1) > 1e-10]); t, b, _ = S.query(v); w = limited(S.interp(z["lW"], t, b)); z.update(la=v.astype(np.float32), lf=f, lW=w.astype(np.float32), lr=B.rest(v, w).astype(np.float32)); save_npz(n, **z); log(who, d["name"], len(f))


def stage_uv(who):
    import dk, aliens_paint as Pa
    dk.reset(); B = Body(who); S = sheets(who, B, False)
    for m in Pa.PAINT[who]: S[m].unwrap(Pa.PAINT[who][m][1]); S[m].save(f"{who}_{m}")


def stage_maps(who, which="skin,shirt,pants,helmet,shoes"):
    import dk, aliens_paint as Pa
    dk.reset(); B = Body(who); S = sheets(who, B)
    for m in which.split(","):
        with timer("paint " + m): fn, size = Pa.PAINT[who][m]; fn(S[m].canvas(size), B, f"{who}_{m}")


GLOW = {"alien_a": 5.0, "alien_b": 5.0}


def glow_image(who):
    """Light sources share one 128 pixel picture: three bands with a hot middle, a slit-eyed iris and a reactor disc."""
    import dk
    n = 128; y, x = np.mgrid[0:n, 0:n] + .5; v = 1 - y / n; im = np.zeros((n, n, 3)); hue = [(.42, .13, 1.0), (.08, .85, 1.0), (1.0, .38, .07)]
    for k, c in enumerate(hue): t = np.abs(v - (k + .5) / 3 * .75) / .125; m = t < 1.0; hot = np.clip(1 - t * 1.5, 0, 1)[..., None]; im[m] = (np.array(c) * (.55 + .45 * np.clip(1.3 - t, 0, 1))[..., None] + (1 - np.array(c)) * hot * .28)[m]
    cx, cy = .75 * n, .25 * n; r = np.hypot(x - cx, y - cy) / (.24 * n); th = np.arctan2(y - cy, x - cx); e = np.array([1.0, .50, .05]) * (1 - .35 * r ** 2 + .10 * np.sin(th * 17) * r)[..., None] + np.array([0, .22, .08]) * np.clip(1 - np.abs(r - .42) / .2, 0, 1)[..., None]; pup = np.clip((1 - np.hypot((x - cx) / (.050 * n), (y - cy) / (.135 * n))) * 5, 0, 1)[..., None]; e = e * (1 - pup) + np.array([.10, .035, .02]) * pup; e *= np.clip((1.12 - r) * 5, .25, 1)[..., None]; q = (x > n / 2) & (y < n / 2); im[q] = e[q]
    cy = .75 * n; r = np.hypot(x - cx, y - cy) / (.24 * n); th = np.arctan2(y - cy, x - cx); e = np.array([1.0, .46, .10]) * np.clip(1.15 - .6 * r, .3, 1)[..., None] + np.array([0, .42, .45]) * np.clip(1 - r * 1.9, 0, 1)[..., None]; e *= np.where((np.abs(r - .62) < .07) | ((np.abs(np.sin(th * 3)) < .16) & (r > .62)), .22, 1)[..., None]; q = (x > n / 2) & (y > n / 2) & (y > n / 2); im[q] = e[q]; return dk.save_img(os.path.join(R.WORK, f"{who}_eyes_base.webp"), np.clip(im, 0, 1), 92)


BAND = dict(violet=.125, cyan=.375, orange=.625)


def glow_parts(who, B, S, part, lod):
    """Seams, rings, vents and eyes of one LOD, laid on the meshes of that LOD."""
    import aliens_kit as K, aliens_parts as Pt
    out = []; n0, h = B.h("neck_01"), B.h("head"); step = (1, 2.2, 5)[lod]
    def add(v, f, W, n, uv): out.append(dict(v=np.asarray(v, float), f=np.asarray(f), W=limited(W), n=np.asarray(n, float), uv=np.asarray(uv, float), mat="eyes"))
    def line(piece, pts, width, lift, hue, n=30, mirror=True, host=None):
        p = S["low"][piece]; pa = K.bend(np.array(pts, float), max(3, int(n / step))); A = R.Surface(p["a"], p["f"]); t, b, _ = A.query(pa); rest = R.Surface(p["v"], p["f"]).interp(p["v"], t, b); q = part[host or piece]; k = width * (1, 1.15, 1.5)[lod]; v, f, W, nn = K.strips(q["v"], q["f"], q["W"], rest, k, lift * (1, 1.25, 1.8)[lod]); m = len(v) // 4; vv = np.tile(np.array([-.105, -.05, .05, .105]) + BAND[hue], m); uu = np.repeat(np.linspace(.06, .44, m), 4); uv = np.stack([uu, vv], 1)[f]; add(v, f, W, nn, uv)
        if mirror: z = K.mirrored(dict(v=v, n=nn, W=W, f=f, uv=uv), B.names); add(z["v"], z["f"], z["W"], z["n"], z["uv"])
    def slab(c, half, A, bone, hue, mirror=False, disc=None):
        """Box of light in A-pose, bound to one bone (or shares)."""
        c = np.asarray(c, float); A = np.eye(3) if A is None else A
        if disc: t = np.linspace(0, 2 * np.pi, (24, 12, 6)[lod], endpoint=False); q = np.stack([np.sin(t), 0 * t, np.cos(t)], 1); v = np.vstack([q * half[0], q * half[0] * .96 - (0, half[1], 0), [[0, -half[1], 0]]]); m = len(t); i = np.arange(m); j = (i + 1) % m; f = np.vstack([np.stack([i, i + m, j + m], 1), np.stack([i, j + m, j], 1), np.stack([i + m, 0 * i + 2 * m, j + m], 1)]); uv = np.stack([.75 + v[:, 0] / half[0] * .235, disc + v[:, 2] / half[0] * .235], 1)[f]
        else: v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half; f = R.tri_of(np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])); uv = np.broadcast_to(np.array([.25, BAND[hue]]), (len(f), 3, 2)) + np.stack([v[:, 0] / half[0] * .1, np.where(np.abs(v[:, 2]) > 0, np.sign(v[:, 2]) * .05, 0)], 1)[f]
        n = v - 0; n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); s = (R.face_normals(v, f) * (v[f].mean(1) - v.mean(0))).sum(); f = f if s > 0 else f[:, ::-1]; uv = uv if s > 0 else uv[:, ::-1]; a = c + v @ A.T; W = np.zeros((len(v), len(B.names))); [W.__setitem__((slice(None), B.ix[b]), x) for b, x in ({bone: 1.0} if isinstance(bone, str) else bone).items()]; r = B.rest(a, W); nn = np.einsum("nij,nj->ni", np.tensordot(W, B.G, (1, 0))[:, :3, :3], n @ A.T); add(r, f, W, nn, uv)
        if mirror: z = K.mirrored(dict(v=r, n=nn, W=W, f=f, uv=uv), B.names); add(z["v"], z["f"], z["W"], z["n"], z["uv"])
    sh, el, wr, hp, kn, an = (B.h(b) for b in ("upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l")); du, fd = K.unit(el - sh), K.unit(wr - el); zb = B.h("pelvis")[2] + .055; V = K.V3
    if who == "alien_a":
        ec, er, eA = Pt.zix_eye(B); m = (40, 18, 9)[lod]; t = np.linspace(0, 2 * np.pi, m, endpoint=False); rows = []
        for k, up in ((.50, .0002), (.57, .0009), (.64, .0002)): u = np.stack([np.cos(t) * k, -np.sqrt(1 - k * k) + 0 * t, np.sin(t) * k], 1); rows.append(ec + (u * (er + up)) @ eA.T)
        v = np.vstack(rows); i = np.arange(m); j = (i + 1) % m; f = np.vstack([np.vstack([np.stack([i + a, j + a, j + a + m], 1), np.stack([i + a, j + a + m, i + a + m], 1)]) for a in (0, m)]); W = np.zeros((len(v), len(B.names))); W[:, B.ix["head"]] = 1; r = B.rest(v, W); n = np.tile(B.G[B.ix["head"]][:3, :3] @ (eA @ V(0, -1, 0)), (len(v), 1)); s = (R.face_normals(r, f) @ n[0]).sum(); f = f if s > 0 else f[:, ::-1]; uv = np.stack([np.full(3 * m, .25), np.repeat([-.08, 0, .08], m) + BAND["cyan"]], 1)[f]; add(r, f, W, n, uv); z = K.mirrored(dict(v=r, n=n, W=W, f=f, uv=uv), B.names); add(z["v"], z["f"], z["W"], z["n"], z["uv"])
        line("shirt", [(.088, -.10, n0[2] - .115), (.082, -.13, n0[2] - .20), (.055, -.13, n0[2] - .31), (.050, -.13, zb + .024)], .0062, .0016, "violet", 30)
        line("shirt", [(.105, .06, n0[2] - .06), (.088, .09, n0[2] - .16), (.052, .08, n0[2] - .27), (.040, .06, n0[2] - .36), (.050, .08, zb + .024)], .0062, .0016, "violet", 40)
        up = K.unit(np.cross(du, (0, 1, 0))); up = up if up[2] > 0 else -up; line("shirt", [sh + du * .12 + up * .08, sh + du * .19 + up * .08, el + (up + K.unit(V(.5, .5, .6))) * .035 - du * .02, el + fd * .075 + K.unit(V(.55, .55, .5)) * .06], .0062, .0016, "violet", 26)
        line("pants", [(hp[0] + .10, hp[1] + .01, zb - .025), (hp[0] + .11, hp[1] + .005, hp[2] - .13), (kn[0] + .07, kn[1] + .015, kn[2] + .10), (kn[0] + .07, kn[1] + .02, kn[2] - .02), (kn[0] + .07, kn[1] + .02, an[2] + .27)], .0062, .0016, "violet", 44)
        t = np.linspace(-2.95, 2.95, 19); H = .030 + .088 * ((1 - np.cos(t)) / 2) ** 1.15 - .0265; q = n0 + V(0, -.002, 0) + np.stack([np.sin(t) * .085, -np.cos(t) * .09, H], 1) + np.outer(H, (0, -.12, 0)); line("collar", q, .0046, .0012, "violet", 64, False)
        bc = V(0, .078, n0[2] - .165); A = R.rot("x", -4); [slab(bc + A @ V(s * .030, .029, .014), (.0034, .0035, .043), A @ R.rot("y", -10 * s), "spine_03", "violet") for s in (1, -1)]; slab(bc + A @ V(0, .0245, -.052), (.0135, .003, .0045), A, "spine_03", "cyan")
        Af = Pt.frame(fd, K.unit(V(.55, .55, .5) - fd * (V(.55, .55, .5) @ fd))); L = np.linalg.norm(wr - el); line("bracer", [el + fd * L * u + Af[:, 2] * .06 * np.cos(1.35) + Af[:, 0] * .06 * np.sin(1.35) for u in (.52, .7, .90)], .0046, .0010, "violet", 12)
        line("boot", [(an[0] + .08, an[1] + .02, an[2] + .225), (an[0] + .08, an[1] + .015, an[2] + .16), (an[0] + .08, an[1] + .01, an[2] + .10)], .0050, .0010, "violet", 10); z0 = B.v0[:, 2].min() - .030; y = B.h("ball_l"); line("boot", [(an[0] + .012, an[1] + .10, z0 + .019), (an[0] - .02 + .075, an[1] + .05, z0 + .019), (an[0] + .070, an[1] - .06, z0 + .019), (y[0] + .075, y[1] - .02, z0 + .019)], .0070, .0008, "violet", 22); slab((0, -.0 + float(B.v0[np.abs(B.v0[:, 0]) < .01][:, 1][np.abs(B.v0[np.abs(B.v0[:, 0]) < .01][:, 2] - zb) < .02].min()) - .0225, zb), (.018, .0018, .0040), None, {"pelvis": .5, "spine_01": .5}, "violet")
    else:
        hj = Pt.brugg_head_joint(B)
        for (x, y, z), r, yaw in Pt.BRUGG_EYES:
            na, nb = (16, 10, 7)[lod], (6, 4, 2)[lod]; ph = np.linspace(0, 2 * np.pi, na, endpoint=False); th = np.linspace(.02, 1.75, nb + 1); g = np.stack([np.outer(np.sin(th), np.cos(ph)), -np.outer(np.cos(th), np.ones(na)), np.outer(np.sin(th), np.sin(ph))], -1).reshape(-1, 3); T = R.rot("z", yaw) @ R.rot("x", 4); v = hj + (x, y, z) + g @ T.T * r; i, j = [q.ravel() for q in np.meshgrid(np.arange(nb), np.arange(na), indexing="ij")]; k = (j + 1) % na; f = R.tri_of(np.stack([i * na + j, i * na + k, i * na + na + k, i * na + na + j], 1)); W = np.zeros((len(v), len(B.names))); W[:, B.ix["head"]] = 1; n = g @ T.T @ B.G[B.ix["head"]][:3, :3].T; rr = B.rest(v, W); s = (R.face_normals(rr, f) * n[f[:, 0]]).sum(); f = f if s > 0 else f[:, ::-1]; uv = np.stack([.75 + g[:, 0] * .235, .75 + g[:, 2] * .235], 1)[f]; add(rr, f, W, n, uv); q = K.mirrored(dict(v=rr, n=n, W=W, f=f, uv=uv), B.names); add(q["v"], q["f"], q["W"], q["n"], q["uv"])
        bc = V(0, .150, n0[2] - .215); A = R.rot("x", 4); ws = {"spine_03": .8, "spine_02": .2}
        for z in (-.052, -.028, -.004, .020): slab(bc + A @ V(0, .0480, z), (.048, .0030, .0050), A, ws, "orange")
        zc = n0[2] - .185; c, nn, d = B.S0.signed(np.array([(0.0, -.30, zc)])); c = c[0] + nn[0] * .016; w = B.near(c[None]); wd = {B.names[k]: float(w[0, k]) for k in np.nonzero(w[0] > .05)[0]}; slab(c + V(0, -.0105, 0), (.0290, .0030, .0290), None, wd, "orange", disc=.25)
        Af = Pt.frame(fd, K.unit(V(.55, .55, .5) - fd * (V(.55, .55, .5) @ fd))); L = np.linalg.norm(wr - el)
        for u in (.54, .62, .70): p = el + fd * L * u; q, nn, d = B.S0.signed((p + Af[:, 2] * .12)[None]); slab(q[0] + nn[0] * .0205, (.0185, .0036, .0026), np.stack([Af[:, 0], fd, Af[:, 2]], 1), "lowerarm_l", "orange", True)
        zc = B.S0.signed(np.array([(0, -.4, zb)]))[0][0]; slab(zc + V(0, -.0330, 0), (.032, .0025, .0065), None, {"pelvis": .5, "spine_01": .5}, "orange")
    off = np.cumsum([0] + [len(p["v"]) for p in out]); return dict(v=np.vstack([p["v"] for p in out]), n=np.vstack([p["n"] for p in out]), W=np.vstack([p["W"] for p in out]), f=np.vstack([p["f"] + o for p, o in zip(out, off)]), uv=np.vstack([p["uv"] for p in out]), mat="eyes")


def materials(who):
    import dk
    t = lambda k: tuple(os.path.join(R.WORK, f"{who}_{k}_{e}") for e in ("base.webp", "normal.jpg", "orm.jpg")); two = {}
    return {"skin": dk.material("skin", *t("skin"), shader="skin", tint=True), "shirt": dk.material("shirt", *t("shirt"), shader="standard" if who == "alien_b" else "cloth", tint=True), "pants": dk.material("pants", *t("pants"), shader="cloth", tint=True), "shoes": dk.material("shoes", *t("shoes"), tint=True), "helmet": dk.material("helmet", *t("helmet"), tint=True), "eyes": dk.material("eyes", base=glow_image(who), shader="glow", rough=1.0, extra={"dk_glow": GLOW[who]})}


def stage_build(who):
    import bpy, dk, rider_build as Rb, rider_skin as Sk
    from scipy.spatial import cKDTree
    dk.reset(); B = Body(who); S = sheets(who, B); arm = Rb.armature(B.rig); mats = materials(who); objs = []; ref = None
    for lod in range(3):
        part = {m: S[m].part(lod) for m in ("skin", "shirt", "pants", "shoes", "helmet")}; host = dict(part); host.update({k: part[p] for k, p in dict(collar="helmet", bracer="helmet", boot="shoes").items()}); parts = list(part.values())
        if lod == 0:
            sol = [(p["v"], p["f"]) for p in parts]; ref = {}
            with timer("occlusion"):
                for p in parts: a = Sk.occlusion(p["v"], p["n"], sol, rays=40, reach=.24, short=.03); a = np.clip(a, 0, 1) ** .85; p["ao"] = R.smooth(a, R.edges_of(p["f"]), 1, .5); ref[p["mat"]] = (cKDTree(np.c_[p["v"], p["n"] * .03]), p["ao"])
        else:
            for p in parts: t, a = ref[p["mat"]]; d, i = t.query(np.c_[p["v"], p["n"] * .03], k=4); q = 1 / np.maximum(d, 1e-4); p["ao"] = (a[i] * q).sum(1) / q.sum(1)
        parts.append(glow_parts(who, B, S, host, lod)); log(f"LOD{lod}", {p["mat"]: len(p["f"]) for p in parts}, "sum", sum(len(p["f"]) for p in parts)); objs.append(Rb.skinned(f"{who}_LOD{lod}", parts, B.names, mats, arm))
    dk.export_glb(f"{who}.glb", [arm] + objs); dk.save_blend(f"{who}.blend"); np.savez(R.cache(f"{who}_rig.npz"), names=np.array(B.names), parent=B.rig.parent, M=B.rig.M, length=B.rig.length)


LOOKS = {"alien_a": dict(shirt=0x2f3542, pants=0x2f3542, helmet=0x7c5cff, shoes=0x22262f, skin=0x86bfae), "alien_b": dict(shirt=0x5b4a3a, pants=0x3f3a33, helmet=0xff8a3c, shoes=0x2b2824, skin=0x7d9a4c)}


def _dress(who, lod=0):
    """The finished file with the colours of the game, lights on."""
    import bpy, dk, rider_build as Rb
    bpy.ops.wm.open_mainfile(filepath=os.path.join(dk.BLEND, f"{who}.blend")); rig = bpy.data.objects["rig"]; rig.hide_render = True
    for i in range(3): bpy.data.objects[f"{who}_LOD{i}"].hide_render = i != lod
    Rb.preview_tints(LOOKS[who]); m = bpy.data.materials["eyes"]; b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); t = next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"); m.node_tree.links.new(t.outputs["Color"], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = GLOW[who] * .8; r = np.load(R.cache(f"{who}_rig.npz")); return rig, R.Rig([str(n) for n in r["names"]], r["parent"], r["M"], r["length"])


def stage_view(who, shot="body", lod=0):
    import dk
    rig, g = _dress(who, int(lod)); dk.golden_hour(sun_azimuth=40); h = g.head("head"); hh = tuple(h + ((0, -.01, .07) if who == "alien_a" else (0, -.05, .02)))
    S = {"body": dict(target=(0, .04, .84), dist=3.3, views=((28, 4), (205, 6)), res=(500, 640), lens=50, cols=2), "face": dict(target=hh, dist=1.0, views=((25, 2), (120, 6)), res=(500, 460), lens=60, cols=2), "back": dict(target=(0, .1, 1.18), dist=1.7, views=((165, 6), (215, 10)), res=(500, 460), lens=50, cols=2), "legs": dict(target=(0, .02, .33), dist=1.7, views=((30, 8), (200, 8)), res=(500, 420), lens=50, cols=2)}[shot]
    dk.preview(os.path.join(R.WORK, f"{who}_{shot}{lod or ''}.png"), samples=16, **S)


def stage_poses(who, which="tuck,slide_heel,slide_toe,carve_toe", lod=0):
    """The finished file in the real riding poses of rider_poses.py: behind, heel side, front, toe side."""
    import bpy, dk
    from PIL import Image, ImageDraw
    import rider_poses as Po
    acts = dict(Po.ACTIONS)
    _dress(who, int(lod)); ob = bpy.data.objects[f"{who}_LOD{lod}"]; ob.modifiers.clear(); ob.parent = None; me = ob.data; v0 = dk.verts_of(ob).astype(float); r = np.load(R.cache(f"{who}_rig.npz")); names = [str(n) for n in r["names"]]; par, H = r["parent"], r["M"][:, :3, 3]; W = np.zeros((len(v0), len(names))); gi = {g.index: names.index(g.name) for g in ob.vertex_groups}
    for q in me.vertices:
        for g in q.groups: W[q.index, gi[g.group]] = g.weight
    ix = {n: i for i, n in enumerate(names)}; k = (H[ix["thigh_l"], 2] - H[ix["foot_l"], 2]) / (Po.H0[Po.ix["thigh_l"], 2] - Po.H0[Po.ix["foot_l"], 2]); cell = (250, 235); lst = which.split(","); sh = Image.new("RGB", (cell[0] * 4, cell[1] * len(lst))); _wb(); sc = bpy.context.scene; sc.display.shading.color_type = "TEXTURE"; sc.render.engine = "BLENDER_WORKBENCH"; sc.render.resolution_x, sc.render.resolution_y = cell; sc.display.shading.background_type = "VIEWPORT"; sc.display.shading.background_color = (.62, .66, .70); sc.view_settings.view_transform = "Standard"
    me.normals_split_custom_set([(0, 0, 0)] * len(me.loops)); d = dk.mesh_from_arrays("deck", [(x, y, z) for x in (-.15, .15) for y in (-.52, .52) for z in (-.05, 0)], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], smooth=False)
    for row, n in enumerate(lst):
        nm, _, ph = n.partition("@"); g = Po.solve(acts[nm][1](float(ph or 0))); O = np.zeros((len(names), 4, 4))
        for i, b in enumerate(names): j, p = Po.ix[b], par[i]; at = H[i] if p < 0 else H[i] + ((g[j] @ np.append(Po.H0[j], 1))[:3] - Po.H0[j]) * k if b == "pelvis" else (O[p] @ np.append(H[i], 1))[:3]; O[i] = np.eye(4); O[i, :3, :3] = g[j][:3, :3]; O[i, :3, 3] = at - g[j][:3, :3] @ H[i]
        me.vertices.foreach_set("co", R.skin(v0, W, O).astype(np.float32).ravel()); me.update()
        for c, (a, e) in enumerate(((180, 12), (90, 6), (0, 8), (-60, 10))): pc = R.skin(v0, W, O); dk.camera_to(tuple((pc.min(0) + pc.max(0)) / 2), 1.15 + 1.0 * float(np.linalg.norm(pc.max(0) - pc.min(0))) , a, e, 50); t = os.path.join(R.WORK, f"_p{os.getpid()}.png"); sc.render.filepath = t; bpy.ops.render.render(write_still=True); sh.paste(Image.open(t).convert("RGB"), (c * cell[0], row * cell[1])); os.remove(t)
        ImageDraw.Draw(sh).text((6, 4 + row * cell[1]), n, fill=(0, 0, 0))
    sh.save(os.path.join(R.WORK, f"{who}_poses.png"))


def stage_look(who):
    """Quick view of the bare body."""
    import dk
    dk.reset(); z = load_npz(f"{who}_body.npz"); o = dk.mesh_from_arrays("b", z["v"], z["f"]); a = load_npz("rider_a_body.npz"); s = load_npz(f"{who}_suit.npz"); dk.mesh_from_arrays("a", s["v"] + (1.1, 0, 0), s["f"]); dk.preview(os.path.join(R.WORK, f"{who}_bare.png"), target=(0.55, 0, .8), dist=4.0, views=((0, 3), (180, 3)), res=(500, 420), cols=2, engine="BLENDER_WORKBENCH")


STAGES = {k[6:]: v for k, v in list(globals().items()) if k.startswith("stage_")}
if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        for who in (sys.argv[2:] or ["alien_a", "alien_b"]):
            with timer(f"{st} {who}"): STAGES[st.split(":")[0]](who, *[a.replace("+", ",") for a in st.split(":")[1:]])
