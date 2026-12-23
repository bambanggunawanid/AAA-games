"""Clothes of Otto and Pip: sleeveless shirt, hoodie with its hood lying on the back, wide shorts, sewn-on pockets.

Works on top of rider_wear.py (patterns, colliders, solver phases) and rider_cut.py (LODs, fabric maps).  `use(who)` points the
functions of those modules at the patterns made here, for this process only."""
from __future__ import annotations
import math
import numpy as np
import rider_cd_people
import rider_lib as R, rider_wear as Wr, rider_cut as Ct
from rider_lib import log, Surface
from rider_cloth import Pattern, Cloth, bezier, spline, resample, polyline_length
from rider_wear import smoothstep, Tape, BodyPins, make_mover, head_wind, report

KIND = {"rider_c": "tank", "rider_d": "hoodie"}
M = np.array([-1.0, 1.0])
RIB_HEM, RIB_CUFF = 0.058, 0.055                                     # height of the knitted ribs of the hoodie
HOOD = dict(height=0.345, shrink=1.0)
_shirt, _jeans = Wr.shirt_pattern, Wr.jeans_pattern


# ------------------------------------------------------------------------------------------------ patterns
def top_pattern(F, kind):
    pat, info = _shirt(F); P = {k: list(v) for k, v in pat.panels.items()}; info["kind"] = kind; L = F["length"]
    if kind == "tank":
        P = {k: P[k] for k in ("front", "back", "rib")}; seams = [s for s in pat.seams if not any(p.startswith("sleeve") for p, _ in s[:2])]; return Pattern(P, seams), info
    # long sleeves that end in a ribbed cuff
    S, o, rb = F["sleeve"], F["opening"], F["cuff"]; under = dict(P["sleeve_l"])["under_p"][-1]; us = np.array([under, (F["elbow"], -S * 0.60), (o, -S + RIB_CUFF + 0.006), (rb, -S + RIB_CUFF - 0.004), (rb, -S)])
    for s in "lr":
        P[f"sleeve_{s}"] = [(e, {"cuff": np.array([(-rb, -S), (rb, -S)]), "under_p": us[::-1], "under_n": us * M}.get(e, c)) for e, c in P[f"sleeve_{s}"]]
    neck = {}
    for p in ("front", "back"):                                      # necklines split at the centre line, one half for each side of the hood
        es = []
        for e, c in P[p]:
            k = len(c) // 2; es += [("neck_p", c[: k + 1]), ("neck_n", c[k:])] if e == "neck" else [(e, c)]
        P[p] = es; neck[p] = polyline_length(dict(es)["neck_p"])
    a, X, H = neck["back"], neck["back"] + neck["front"], F["hood"]; info.update(hood_x=X, hood_a=a, hood_h=H)
    spine = np.vstack([bezier((X - 0.004, H), (X - 0.070, H + 0.022), (-0.045, H + 0.018), (-0.052, H * 0.62), n=40), bezier((-0.052, H * 0.62), (-0.056, H * 0.36), (-0.012, H * 0.16), (0, 0), n=24)[1:]])
    left = [("neck_b", np.array([(0, 0), (a, 0)])), ("neck_f", np.array([(a, 0), (X, 0)])), ("open", np.array([(X, 0), (X - 0.004, H)])), ("spine", spine)]
    P["hood_l"] = left; P["hood_r"] = [(e, (c * M)[::-1]) for e, c in left][::-1]; del P["rib"]
    seams = [s for s in pat.seams if not any(p == "rib" for p, _ in s[:2])]
    seams += [(("hood_l", "neck_b"), ("back", "neck_p"), True), (("hood_l", "neck_f"), ("front", "neck_p"), False), (("hood_r", "neck_b"), ("back", "neck_n"), True), (("hood_r", "neck_f"), ("front", "neck_n"), False), (("hood_l", "spine"), ("hood_r", "spine"), True)]
    return Pattern(P, seams), info


def shorts_pattern(t: Tape, F):
    """Wide shorts with the same rise as the jeans. Panel x runs from outseam (-) to inseam (+), y is height above the crotch line."""
    zc = t.crotch; waist = t.girth(t.torso(zc + F["rise_f"])) + F["waist_ease"]; hip = max(t.girth(t.torso(zc + d)) for d in (0.0, 0.03, 0.06, 0.09)) + F["hip_ease"]; hem, ins = F["hem"], F["inseam"]
    rf, rb = t.rise(zc + F["rise_f"], zc + F["rise_b"]); rf += F["rise_ease"] * 0.30; rb += F["rise_ease"] * 0.70; log(f"shorts cut: waist {waist:.3f} hip {hip:.3f} hem {hem:.3f} thigh {t.girth(t.leg(zc - 0.045)):.3f} rise {rf:.3f}+{rb:.3f} inseam {ins:.3f}")
    fh, bh = hip * 0.238, hip * 0.262; ext_f, ext_b = 0.045, 0.082; fm, bm = hem * 0.475 / 2, hem * 0.525 / 2; fw, bw = waist * 0.240, waist * 0.260; ys = F["rise_side"]
    def panel(half, side, hipw, ext, waistw, drop, slant, y_cf):
        tip = np.array([side + hipw + ext, -drop]); hx = side + hipw; mid = (tip[0] + side) / 2
        out = spline([(mid - half, -ins), (side * 0.6 + (mid - half) * 0.4 - 0.002, -ins * 0.5), (side - 0.004, 0.0), (side - 0.002, 0.085), (side + (hipw - waistw) * 0.52, ys)]); inn = spline([(mid + half, -ins), ((mid + half + tip[0]) / 2 - 0.006, -ins * 0.5), tuple(tip)])
        top = np.array([hx - slant, y_cf]); rise = np.vstack([bezier(tip, (tip[0] - ext * 0.62, -drop + 0.004), (hx + 0.002, 0.020), (hx - slant * 0.18, y_cf * 0.40), n=40), top[None]]); return out, inn, rise, top
    def fit(target, *a):
        lo, hi = 0.10, 0.42
        for _ in range(40):
            m = (lo + hi) / 2; r = panel(*a, m)[2]; lo, hi = (m, hi) if polyline_length(r) < target else (lo, m)
        return panel(*a, m)
    f, b = fit(rf, fm, -(fh + ext_f) / 2, fh, ext_f, fw, 0.0, 0.012), fit(rb, bm, -(bh + ext_b) / 2, bh, ext_b, bw, 0.012, 0.050)
    wc = lambda q: bezier(q[3], (q[3] + q[0][-1]) / 2 + (0, -0.005), q[0][-1]); fw_, bw_ = wc(f), wc(b)
    def half(q, w, flip):
        es = [("hem", np.array([q[0][0], q[1][0]])), ("inseam", q[1]), ("rise", q[2]), ("waist", w), ("outseam", q[0][::-1])]; return [(n, (c * M)[::-1]) for n, c in es][::-1] if flip else es
    P = {"front_l": half(f, fw_, False), "front_r": half(f, fw_, True), "back_l": half(b, bw_, True), "back_r": half(b, bw_, False)}; seams = [(("front_l", "rise"), ("front_r", "rise"), True), (("back_l", "rise"), ("back_r", "rise"), True)]
    for s in "lr": seams += [((f"front_{s}", "inseam"), (f"back_{s}", "inseam"), True), ((f"front_{s}", "outseam"), (f"back_{s}", "outseam"), True)]
    return Pattern(P, seams), dict(front=(f[0], f[1], f[2], fw_), back=(b[0], b[1], b[2], bw_), ins=ins, waist=waist, zc=zc, hem=hem, kind="shorts")


def use(who):
    """Points rider_wear and rider_cut at the clothes of this person."""
    kind = KIND[who]; Wr.shirt_pattern = Ct.shirt_pattern = lambda F: top_pattern(F, kind); Wr.jeans_pattern = Ct.jeans_pattern = shorts_pattern
    pat = top_pattern(Wr.SHIRT_FIT[who], kind)[0]; Ct.SHIRT_OUT = Wr.SHIRT_OUT = outward(pat); Ct.Draped = Draped; Ct.wind_mask = wind_mask
    legs = {f"hem_{s}": ([(f"front_{s}", "hem"), (f"back_{s}", "hem")], 0.085, 0.0030) for s in "lr"}
    top = {"hem": ([("front", "hem"), ("back", "hem")], 0.095, 0.0024), "hole_l": ([("front", "hole_p"), ("back", "hole_p")], 0.050, 0.0022), "hole_r": ([("front", "hole_n"), ("back", "hole_n")], 0.050, 0.0022), "collar": ([("rib", "top")], 0.034, 0.0032)} if kind == "tank" else {"hem": ([("front", "hem"), ("back", "hem")], 0.050, 0.0034), "cuff_l": ([("sleeve_l", "cuff")], 0.040, 0.0032), "cuff_r": ([("sleeve_r", "cuff")], 0.040, 0.0032)}
    Ct.OPENINGS = {"shirt": top, "jeans": legs}


def outward(pat):
    """Which way each flat panel faces: neighbours across a seam must run along it in opposite directions. The front shows its drawn side."""
    s = {"front": 1}; todo = True
    while todo:
        todo = False
        for (a, _), (b, _), flip in pat.seams:
            for p, q in ((a, b), (b, a)):
                if p in s and q not in s: s[q] = s[p] * (1 if flip else -1); todo = True
    return s


# ------------------------------------------------------------------------------------------------ first placement
def place_top(G, info, t, rig0, kind):
    """Body like the T-shirt; sleeves follow the bent arm; the hood starts folded over the back, its rim round the neck."""
    F = info; uv = G.uv; x = np.zeros((len(uv), 3)); sc = rig0.head("head")[2] / 1.647; top, el, wr = (rig0.head(f"{b}_l") for b in ("upperarm", "lowerarm", "hand")); z_hps = rig0.head("neck_01")[2] + 0.040 * sc + F.get("lift", 0.0)
    v = t.v; zz = np.linspace(0.42, 0.90, 25) * v[:, 2].max(); ext = np.array([[(lambda q: (q[:, 1].min(), q[:, 1].max()))(t.torso(z))] for z in zz])[:, 0]
    y0, y1 = np.minimum.accumulate(ext[::-1, 0])[::-1] * 0 + ext[:, 0], ext[:, 1]
    for p in ("front", "back"):
        m = G.sel(p); q = uv[m]; z = z_hps + q[:, 1]; w = np.interp(-q[:, 1], [0, F["drop"], F["armhole"], 0.45, F["length"]], [F["shoulder"], F["shoulder"], F["chest"], F["chest"], F["chest"]])
        c = np.interp(z, zz, (y0 + y1) / 2); dep = np.interp(z, zz, (y1 - y0) / 2) + 0.022 + 0.045 * smoothstep(-0.34, -F["length"], q[:, 1]); low = smoothstep(z_hps - 0.10, z_hps - 0.02, z); dep = dep * (1 - low) + 0.075 * low
        fall = np.clip((np.where(np.abs(q[:, 0]) < F["neck"], 0.0, (F["neck"] - np.abs(q[:, 0])) * F["drop"] / F["shoulder"]) - q[:, 1]) / 0.10, 0, 1) ** 0.6; y = dep * np.sqrt(np.clip(1 - (np.abs(q[:, 0]) / (w + 0.004)) ** 2.4, 0, 1)) * fall; x[m] = np.stack([q[:, 0], c + (-y if p == "front" else y), z], 1)
    if kind == "tank":
        nb_, nf = G.eidx[("back", "neck")], G.eidx[("front", "neck")]; m = G.sel("rib"); q = uv[m]; loop = np.vstack([x[nb_], x[nf][::-1][1:]]) if np.linalg.norm(x[nb_][-1] - x[nf][-1]) < np.linalg.norm(x[nb_][-1] - x[nf][0]) else np.vstack([x[nb_], x[nf][1:]])
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]; a = a / a[-1] * uv[m, 0].max(); P = np.stack([np.interp(q[:, 0], a, loop[:, k]) for k in range(3)], 1); inw = loop.mean(0) - P; inw[:, 2] = 0; inw /= np.maximum(np.linalg.norm(inw, axis=1, keepdims=True), 1e-6); x[m] = P + q[:, 1:2] * (inw * 0.55 + np.array([0, 0, 0.83])); return G.weld(x)
    d1, d2 = (el - top) / np.linalg.norm(el - top), (wr - el) / np.linalg.norm(wr - el); Le = np.linalg.norm(el - top); up = np.array([0, 0, 1.0]); S = F["sleeve"]; reach = Le + np.linalg.norm(wr - el) - F["cuff_gap"] - 0.030; k = reach / S
    for s, sg in (("sleeve_l", 1.0), ("sleeve_r", -1.0)):
        m = G.sel(s); q = uv[m]; half = np.interp(-q[:, 1], [0, F["cap"], S * 0.6, S - RIB_CUFF - 0.006, S - RIB_CUFF + 0.004, S], [F["biceps"], F["biceps"], F["elbow"], F["opening"], F["cuff"], F["cuff"]]); a = math.pi * np.clip(q[:, 0] / half, -1, 1); r = half / math.pi * 1.03; s_ = 0.030 - q[:, 1] * k; b = smoothstep(Le - 0.06, Le + 0.06, s_)[:, None]
        c = np.where(s_[:, None] < Le, top + d1 * s_[:, None], el + d2 * (s_ - Le)[:, None]); d = d1 * (1 - b) + d2 * b; d /= np.linalg.norm(d, axis=1, keepdims=True); n1 = up - d * (d @ up)[:, None]; n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(d, n1); n2 = np.where(n2[:, 1:2] < 0, n2, -n2); pt = c + r[:, None] * (np.cos(a)[:, None] * n1 + np.sin(a)[:, None] * n2 * sg); pt[:, 0] *= sg; x[m] = pt
    # hood: polar coordinates about the throat corner; every ray is one fold that leaves the neckline, drops down the back and returns to the rim
    X, Xn = F["hood_x"], F["hood_x"]; body = np.isin(G.pan, [G.names.index(p) for p in ("front", "back")]); tb = body[G.tri].all(1); u, inv = np.unique(G.tri[tb], return_inverse=True); xw = G.weld(np.where(body[:, None], x, np.nan)) if False else None
    Sf = Surface(x[u], (lambda f: np.where(G.pan[G.tri[tb][:, :1]] == G.names.index("front"), f, f[:, ::-1]))(inv.reshape(-1, 3)))
    for s, sg in (("hood_l", 1), ("hood_r", -1)):
        pb = x[G.eidx[("back", "neck_p" if sg > 0 else "neck_n")]]; pf = x[G.eidx[("front", "neck_p" if sg > 0 else "neck_n")]]; pb = pb[::-1] if sg > 0 else pb; pf = pf if sg > 0 else pf[::-1]; N = np.vstack([pb, pf[1:]]) if abs(pb[0, 0]) < 1e-3 else np.vstack([pb[::-1], pf[1:]])
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(N, axis=0), axis=1))]; a /= a[-1]; m = G.sel(s); q = uv[m] * (sg, 1); d = q - (X, 0); al = np.clip(np.arctan2(d[:, 1], -d[:, 0]) / (math.pi / 2), 0, 1); rho = np.linalg.norm(d, axis=1)
        out = np.vstack([c for e, c in G.pattern.panels["hood_l"] if e == "spine"]); ob = np.arctan2(out[:, 1], X - out[:, 0]) / (math.pi / 2); o = np.argsort(ob); rmax = np.interp(al, ob[o], np.linalg.norm(out - (X, 0), axis=1)[o]); tau = np.clip(rho / rmax, 0, 1)
        P0 = np.stack([np.interp(1 - tau, a, N[:, k]) for k in range(3)], 1); cen = np.array([0, N[:, 1].mean(), 0]); o_ = (P0 - cen) * (1, 1, 0); o_ /= np.maximum(np.linalg.norm(o_, axis=1, keepdims=True), 1e-6); ell = math.pi / 2 * rho; st = 0.030 * np.clip(ell / 0.12, 0, 1); dep = np.maximum((ell - 0.075) / 2, 0.0)
        kn = np.array([0, 0.09, 0.54, 0.60, 1.0]); f = lambda *c: np.stack([np.interp(al, kn, np.array(c)[:, 0] * 0 + 0) for _ in (0,)], 1)
        oo = np.stack([np.zeros_like(rho), 0.016 + 0 * rho, 0.030 + 0 * rho, 0.050 + 0 * rho, 0.052 + 0 * rho], 1); hh = np.stack([np.zeros_like(rho), st, -dep, -dep, st * 0.4], 1); j = np.clip(np.searchsorted(kn, al, side="right") - 1, 0, 3); w = (al - kn[j]) / (kn[j + 1] - kn[j]); i = np.arange(len(al)); pt = P0 + o_ * (oo[i, j] * (1 - w) + oo[i, j + 1] * w)[:, None] * np.clip(ell / 0.10, 0.12, 1)[:, None]; pt[:, 2] += hh[i, j] * (1 - w) + hh[i, j + 1] * w
        want = np.interp(al, [0, 0.05, 0.5, 0.62, 1.0], [0, 0.007, 0.007, 0.026, 0.026]) * np.clip(ell / 0.10, 0, 1)
        for _ in range(3):
            c, n, sd = Sf.signed(pt); pt = pt + n * np.clip(want - sd, 0, 0.12)[:, None]
        pt[al < 1e-6] = P0[al < 1e-6]; x[m] = pt
    return G.weld(x)


# ------------------------------------------------------------------------------------------------ draping
def drape_top(who, h=None, snapshot=None):
    use(who); kind = KIND[who]; F = Wr.SHIRT_FIT[who]; h = h or (0.0078 if kind == "tank" else 0.0086); z = R.load_npz(f"{who}_body.npz"); names = list(z["names"]); W, v0 = z["W"], z["v0"]
    far = W[:, [i for i, n in enumerate(names) if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb", "calf", "foot", "ball"))]].sum(1); top = R.Rig(names, z["parent"], z["M0"], z["length"]).head("head")[2] + 0.05; region = (far < 0.5) & (v0[:, 2] < top)
    Sb = Surface(z["v"], z["f"]); mv, rig0 = make_mover(who, z, region=region); room = dict(core=0.004, leg_l=0.009, leg_r=0.009); t = Tape(v0, z["f"], W, names); pat, info = top_pattern(F, kind); G = pat.sample(h); x = place_top(G, info, t, rig0, kind) + mv.pose_at(0)[0][:3, 3]; out = Ct.SHIRT_OUT
    for p, s in out.items():
        if s < 0: m = G.pan[G.tri[:, 0]] == G.names.index(p); G.tri[m] = G.tri[m][:, ::-1]
    G.T = G.sv[G.tri]; uv = G.uv; seam_v = np.zeros(G.ns, bool); L = info["length"]; body = G.sel("front") | G.sel("back")
    for a, b, _ in pat.seams: seam_v[G.edge_sv(*a)] = True
    hem = np.zeros(G.ns, bool); rib = np.zeros(G.ns); shrink = np.ones(G.ns)
    if kind == "tank":
        hem[G.sv[body & (uv[:, 1] < -L + 0.022)]] = True; m = G.sel("rib"); rib[G.sv[m]] = 0.35 + 0.65 * uv[m, 1] / info["rib"]; shrink = 1 - (1 - info["rib_len"]) * rib
        for p in ("front", "back"):
            for e in ("hole_p", "hole_n"): shrink[G.edge_sv(p, e)] = 0.975
        dens, bend = 0.24, 1.3e-5
    else:
        m = body & (uv[:, 1] < -L + RIB_HEM + 0.004); rib[G.sv[m]] = 1; shrink[G.sv[m]] = F["hem_len"]; m = (G.sel("sleeve_l") | G.sel("sleeve_r")) & (uv[:, 1] < -info["sleeve"] + RIB_CUFF); rib[G.sv[m]] = 1; shrink[G.sv[m]] = 0.93; hem[G.edge_sv("hood_l", "open")] = True; hem[G.edge_sv("hood_r", "open")] = True; dens, bend = 0.33, 4.0e-5
    def bend_scale(B):
        s = np.where(seam_v[B[:, 0]] & seam_v[B[:, 1]], 5.0, 1.0); s = s * np.where(hem[B].any(1), 3.5, 1.0); return s * np.where((rib[B] > 0).all(1), 7.0, 1.0)
    C = Cloth(G, x, density=dens, bend=bend, stretch=800, shear=170, bend_scale=bend_scale, edge_scale=lambda u, L0: 0.5 * (shrink[u[:, 0]] + shrink[u[:, 1]]), mass_scale=np.where(hem[G.T].any(1), 1.6, 1.0))
    C.keep_order(["front", "back"], -L - 0.02, -L + 0.09, [(0.022, 0.002), (0.044, 0.010)]); log(kind, G.ns, "vertices", len(C.E), "springs"); st = C.strain(); log("start strain", np.percentile(st, [1, 50, 99]).round(3))
    pins = []
    if kind == "hoodie":                                             # cuffs stay where they were pushed up to
        for s in "lr":
            i = G.edge_sv(f"sleeve_{s}", "cuff"); i = np.unique(i); a, b = rig0.head(f"hand_{s}"), rig0.head(f"lowerarm_{s}"); ax = (b - a) / np.linalg.norm(b - a); o = a + ax * F["cuff_gap"]; q = x[i] - mv.pose_at(0)[0][:3, 3]; r = q - o; r -= np.outer(r @ ax, ax); r /= np.linalg.norm(r, axis=1, keepdims=True); vb = v0[(W[:, names.index(f"lowerarm_{s}")] + W[:, names.index(f"hand_{s}")] > 0.8)]; tt = (vb - o) @ ax; vb = vb[np.abs(tt) < 0.015]; dv = vb - o; dv -= np.outer(dv @ ax, ax); rad = np.linalg.norm(dv, axis=1).max() + 0.003; pins.append((i, BodyPins(mv, o + r * rad, bone=names.index(f"lowerarm_{s}"))))
    sm = lambda a: a * a * (3 - 2 * a); wind = head_wind(1.5, (-0.45, 1, 0.0), seed=5, gust=0.55); frame = 0; parts = [b for b in ("core", "arm_l", "arm_r", "leg_l", "leg_r") if b in mv.sub]
    # the shorts are not a collider: their loose waistband would catch the hem; Draped._tuck_in lays them under the top
    phases = [(24, 0, 0, -0.018, 0.0030, 7.0, False, 14, 0.0, -0.018, 0.0020), (50, 0, 1, 0.0030, 0.0030, 2.0, True, 15, 0.4, 0.0020, 0.0020), (22, 1, 1, 0.0030, 0.0030, 2.5, True, 15, 0.4, 0.0020, 0.0020), (64, 1, 2, 0.0030, 0.0030, 1.5, True, 16, 0.5, 0.0020, 0.0020), (28, 1, 1, 0.0030, 0.0030, 2.5, True, 18, 1.0, 0.0020, 0.0020), (24, 1, 1, 0.0030, 0.0030, 9.0, True, 20, 1.0, 0.0020, 0.0020)]
    slack = np.zeros(len(uv)); yy = uv[:, 1]; amp = 0.8 if kind == "tank" else 0.5
    for p in ("front", "back"):
        m = G.sel(p); mid = smoothstep(-0.16, -0.40, yy[m]) * (1 - smoothstep(-L + 0.13, -L + 0.06, yy[m])); slack[m] = amp * ((0.030 + 0.105 * mid * (0.75 + 0.25 * np.cos(3.0 * uv[m, 0] / info["chest"] + 0.6))) if p == "back" else 0.02 + 0.045 * mid)
    slack = G.weld(slack); lift = G.weld(0.42 * body * smoothstep(-L + 0.30, -L + 0.16, yy)); grown = 0
    pz = z["M"][names.index("pelvis"), 2, 3]; cy = z["M"][names.index("pelvis"), 1, 3]
    def puff(q, f, cy):                                              # air under the hem while the hips bend, so that it never gets caught in the groin
        a = 6.5 * (1 - smoothstep(96, 122, f)) * smoothstep(pz + 0.22, pz + 0.04, q[:, 2]) * smoothstep(0, 10, f); d = q - (0, cy * smoothstep(24, 74, f) - 0.02, 0); d[:, 2] = 0; r = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6); d = d / r; return d * a[:, None] * np.where(d[:, 1:2] < 0.2, 1.0, 0.35)
    side = np.zeros(G.ns)
    if kind == "hoodie": side[G.sv[G.sel("hood_l")]] = 1; side[G.sv[G.sel("hood_r")]] = -1; side[G.edge_sv("hood_l", "spine")] = 9
    def keep_sides(f):                                               # the halves of the hood stay on their side of the middle until it has settled
        if f > 108 or kind != "hoodie": return
        bad = (np.abs(side) == 1) & (C.x[:, 0] * side < 0.001); C.x[bad, 0] = 0.001 * side[bad]; C.v[bad, 0] = 0; m = side == 9; C.x[m, 0] *= 0.6; C.v[m, 0] *= 0.6
    for n, s0, s1, c0, c1, damp, selfc, nsub, wk, j0, j1 in phases:
        for k in range(n):
            if frame > 108 and grown < 1: grown = min(1.0, grown + 1 / 50)
            if frame < 160: C.lengthwise(1 + slack * grown - lift * (1 - smoothstep(72, 108, frame)))          # the hem is held up while the hips bend, then laid over the thighs
            ta, tb = s0 + (s1 - s0) * sm(k / n), s0 + (s1 - s0) * sm((k + 1) / n); a = (k + 1) / n
            if pins: C.set_pins(np.concatenate([i for i, _ in pins]), np.vstack([p.at(tb) for _, p in pins]), 0.10)
            if pins and frame == 0: C.pin0 = C.pin1.copy()
            prt = [q for part in parts for q in mv.parts(ta, tb, [part], c0 + (c1 - c0) * a + room.get(part, 0) * min(1, frame / 24), 0.5)]; C.step(prt, nsub=nsub, damp=damp, dself=min(0.0050, h * 0.62) if selfc else 0.0, it_e=2, wind=(lambda q, f=frame, wk=wk, cy=cy: wk * wind(q, f / 60) + puff(q, f, cy))); keep_sides(frame); frame += 1
        report(C, G, frame)
        np.savez(R.cache(f"{who}_top_stage.npz"), x=C.x, T=G.T, body=mv.at(tb), f=mv.tri)
    return z, G, info, C


def drape_shorts(who, h=0.0078, coarse=0.0115):
    use(who); G, C = None, None
    for step in (coarse, h):
        z, G, info, C = _drape_shorts(who, step, None if C is None else (G, C.x))
    return z, G, info, C


def knee_pads(who):
    """Otto's knee pads as colliders, so that the hem of the shorts lies on them."""
    if KIND[who] != "tank": return []
    import rider_skin as Sk, rider_cd_skin as Cs, rider_gear as Gr
    P = Sk.Person(who); S = Cs.build_pads(P, Gr.Kit(P.names), 0); W = R.limit_influences(S.W, 4); swap = [P.ix[n[:-2] + "_r"] if n.endswith("_l") else (P.ix[n[:-2] + "_l"] if n.endswith("_r") else i) for i, n in enumerate(P.names)]; T = R.tri_of(S.f); return [("pad_l", S.v, T, W), ("pad_r", S.v * (-1, 1, 1), T[:, ::-1], W[:, swap])]


def _drape_shorts(who, h, start=None):
    z = R.load_npz(f"{who}_body.npz"); names = list(z["names"]); t = Tape(z["v0"], z["f"], z["W"], names); fit = Wr.JEANS_FIT[who]; low = t.crotch - fit["inseam"] - 0.12; mv, rig0 = make_mover(who, z, extra=knee_pads(who), region=(z["v0"][:, 2] < t.crotch + 0.36) & (z["v0"][:, 2] > low)); pat, info = shorts_pattern(t, fit); G = pat.sample(h)
    x = Wr.jeans_place(G, dict(info, ins=info["zc"] - 0.150), t, fit); ring = Wr.waist_ring(info, t, fit, 0); loop, pp = Wr.pin_waist(G, ring); pins = BodyPins(mv, pp, bone=rig0.idx["pelvis"]); grip = np.where(pp[:, 1] > -0.045, 0.35, 0.12); x = x + mv.pose_at(0)[0][:3, 3]; uv = G.weld(G.uv); hem = uv[:, 1] < -info["ins"] + 0.028; seam_v = np.zeros(G.ns, bool); waist_v = np.zeros(G.ns, bool)
    for a, b, _ in pat.seams: seam_v[G.edge_sv(*a)] = True
    for p in G.names: waist_v[G.edge_sv(p, "waist")] = True
    top = R.smooth(waist_v.astype(float), R.edges_of(G.T), int(round(0.03 / h)), 1.0) > 0.02
    def bend_scale(B): return np.where(seam_v[B[:, 0]] & seam_v[B[:, 1]], 6.0, 1.0) * np.where(hem[B].any(1), 4.0, 1.0) * np.where(top[B].any(1), 6.0, 1.0)
    C = Cloth(G, x, density=0.34, bend=6.0e-5, stretch=2600, shear=420, bend_scale=bend_scale, mass_scale=np.where(hem[G.T].any(1), 2.0, 1.0)); C.keep_order(G.names, -info["ins"] - 0.02, -info["ins"] + 0.13, [(0.022, 0.003), (0.044, 0.016), (0.080, 0.030)]); log("shorts", G.ns, "vertices"); sm = lambda a: a * a * (3 - 2 * a); wind = head_wind(1.6, (-0.35, 1, 0)); frame = 0; parts = [b for b in ("core", "leg_l", "leg_r") if b in mv.sub]; pads = list(mv.extra)
    phases = [(24, 0, 0, -0.018, 0.0036, 6.0, False, 14), (50, 0, 1, 0.0036, 0.0036, 2.0, True, 16), (46, 1, 1, 0.0036, 0.0036, 2.5, True, 18), (20, 1, 1, 0.0036, 0.0036, 9.0, True, 20)]
    if start is not None:
        G0, x0 = start; t0, b0 = G0.locate(G.uv, G.pan); C.x[:] = G.weld(G0.sample_attr(x0[G0.sv], t0, b0)); frame = 200; C.pin1 = pins.at(1.0); phases = [(16, 1, 1, 0.0036, 0.0036, 4.0, True, 18), (20, 1, 1, 0.0036, 0.0036, 9.0, True, 20)]
    for n, s0, s1, c0, c1, damp, selfc, nsub in phases:
        for k in range(n):
            ta, tb = s0 + (s1 - s0) * sm(k / n), s0 + (s1 - s0) * sm((k + 1) / n); C.set_pins(loop, pins.at(tb), grip if frame > 20 else 0.35)
            if frame == 0: C.pin0 = C.pin1.copy()
            C.step(mv.parts(ta, tb, parts, c0 + (c1 - c0) * (k + 1) / n, 0.35) + mv.parts(ta, tb, pads, 0.0030, 0.35), nsub=nsub, damp=damp, dself=min(0.0055, h * 0.74) if selfc else 0.0, wind=(lambda q, f=frame: wind(q, f / 60))); frame += 1
        report(C, G, frame)
    return z, G, info, C


# ------------------------------------------------------------------------------------------------ the draped original, with weights for these cuts
class Draped(Ct.Draped):
    def _ease_knees(self, z, names, G):
        return self.x

    def _weights(self, z, names):
        W = z["W"].astype(float).copy(); ix = {n: i for i, n in enumerate(names)}; G = self.G; y = self.uvw[:, 1]; kind = self.info["kind"]; on = lambda *ps: np.isin(np.arange(G.ns), np.concatenate([G.sv[G.sel(p)] for p in ps])); it = lambda r: int(round((r / G.h) ** 2 / 2)); norm = lambda w: w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        def give(src, dst, part=1.0):
            for a in src: m = W[:, ix[a]] * part; W[:, ix[a]] = W[:, ix[a]] - m; W[:, ix[dst]] += m
        hand = lambda s: [n for n in names if n.endswith("_" + s) and n.split("_")[0] in ("hand", "index", "middle", "ring", "pinky", "thumb")]
        for s in "lr":
            give(hand(s), f"lowerarm_{s}")
            if self.part == "jeans": give([f"foot_{s}", f"ball_{s}"], f"calf_{s}"); give([f"calf_{s}"], f"thigh_{s}", 0.92); give([f"lowerarm_{s}", f"upperarm_{s}"], "pelvis")
            else: give([f"thigh_{s}", f"calf_{s}", f"foot_{s}", f"ball_{s}"], "pelvis")
            if kind == "tank": give([f"lowerarm_{s}"], f"upperarm_{s}")
        if self.part != "jeans": give(["head"], "neck_01"); give(["neck_01"], "spine_03", 0.75)
        t, b, _ = self.surface.query(self.x); w = self.surface.interp(W, t, b)
        if self.part == "jeans":
            for s, o in ("lr", "rl"):
                k = on(f"front_{s}", f"back_{s}") * smoothstep(0.015, -0.045, y)
                for bone in ("thigh", "calf"): m = w[:, ix[f"{bone}_{o}"]] * k; w[:, ix[f"{bone}_{o}"]] -= m; w[:, ix[f"{bone}_{s}"]] += m
            return norm(R.smooth(w, self.e, it(0.050), 0.7))
        A = {s: [ix[f"upperarm_{s}"], ix[f"lowerarm_{s}"]] for s in "lr"}; arms = A["l"] + A["r"]; body = on("front", "back"); F = self.info; ah, L = F["armhole"], F["length"]; hood = on("hood_l", "hood_r") if kind == "hoodie" else np.zeros(G.ns, bool)
        f = body * smoothstep(-ah + 0.02, -ah - 0.05, y)
        if kind == "tank": f = np.maximum(f, body * 0.75)              # no sleeve pulls at it: the shoulder strap follows the collar bone
        m = w[:, arms].sum(1) * f; w[:, arms] *= (1 - f)[:, None]; low = smoothstep(-ah * 0.6, -ah, y)
        for s, sg in (("l", 1), ("r", -1)): k = m * (1 - low) * (self.uvw[:, 0] * sg > 0); w[:, ix[f"clavicle_{s}"]] += k
        w[:, ix["spine_02"]] += m * low * 0.6; w[:, ix["spine_03"]] += m * low * 0.4
        if kind == "hoodie":
            for s, o in ("lr", "rl"):
                sl = on(f"sleeve_{s}"); k = sl * smoothstep(-0.05, -0.14, y); keep = A[s]; q = np.ones(len(names), bool); q[keep] = False; m = w[:, q].sum(1) * k; w[:, q] *= (1 - k)[:, None]; w[:, keep[0]] += m; m = w[:, A[o]].sum(1) * sl; w[:, A[o]] *= (1 - sl)[:, None]; w[:, keep[0]] += m
                c = sl * smoothstep(-F["sleeve"] + 0.13, -F["sleeve"] + 0.08, y); w *= (1 - c)[:, None]; w[:, keep[1]] += c
            # the hood is a heavy bag: it hangs from the shoulders as one piece
            c = np.zeros(len(names)); c[ix["spine_03"]] = 0.82; c[ix["neck_01"]] = 0.18; dn = np.zeros(G.ns); hx = np.abs(self.uvw[:, 0]); hy = self.uvw[:, 1]; k = hood * smoothstep(0.010, 0.060, np.minimum(hy, 9)); w = w * (1 - k)[:, None] + c * k[:, None]
        k = body * smoothstep(-(L - 0.17), -(L - 0.03), y); hem = np.zeros(len(names)); hem[ix["pelvis"]] = 0.88; hem[ix["spine_01"]] = 0.12; w = w * (1 - k)[:, None] + hem * k[:, None]
        x = self.uvw[:, 0] / F["chest"]; front, back = on("front"), on("back"); LAP = dict(front=0.60, back=0.34, reach=0.26) if kind == "tank" else dict(front=0.50, back=0.28, reach=0.24); amount = LAP["front"] * front + LAP["back"] * (back & ~front); amount = R.smooth(amount, self.e, it(0.12), 0.7); lap = amount * smoothstep(-(L - LAP["reach"]), -L, y) * body; left = smoothstep(-0.36, 0.36, x); w *= (1 - lap)[:, None]; w[:, ix["thigh_l"]] += lap * left; w[:, ix["thigh_r"]] += lap * (1 - left)
        return norm(R.smooth(w, self.e, it(0.045), 0.7))


def wind_mask(D, g):
    if D.part != "shirt": return np.zeros(g.ns)
    L, ch = D.info["length"], D.info["chest"]; r = np.zeros(len(g.uv)); tank = D.info["kind"] == "tank"
    for ip, p in enumerate(g.names):
        m = g.pan == ip; x, y = g.uv[m, 0], -g.uv[m, 1]; mid = np.clip(1 - (np.abs(x) / ch) ** 2.2, 0, 1)
        if tank and p == "back": r[m] = np.maximum(smoothstep(0.13, 0.46, y) * (0.60 + 0.40 * mid), smoothstep(L - 0.24, L - 0.01, y))
        elif tank and p == "front": r[m] = np.maximum(0.40 * smoothstep(0.24, 0.50, y), smoothstep(L - 0.26, L - 0.01, y) * 0.85)
        elif p == "back": r[m] = 0.62 * smoothstep(0.12, 0.34, y) * (0.5 + 0.5 * mid) * (1 - 0.8 * smoothstep(L - 0.14, L - 0.05, y))
        elif p == "front": r[m] = 0.30 * smoothstep(0.24, 0.42, y) * (1 - 0.8 * smoothstep(L - 0.14, L - 0.05, y))
        elif p.startswith("sleeve"): r[m] = 0.45 * smoothstep(0.05, 0.25, y) * (1 - smoothstep(D.info["sleeve"] - 0.14, D.info["sleeve"] - 0.06, y))
    return g.weld(r)
