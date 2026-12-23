"""What the aliens are made of: heads, hands, boots and armour as distance functions in the A-pose of each body (Blender axes).

parts(B) yields dicts: name, mat, fn, box (lo, hi), h (cell of the dense mesh), tris (LOD0), W (weights: bone, {bone: share} or fn of the
A-pose points), mirror (also at -X), scale (texel share), chart, lods.  B is aliens.Body."""
from __future__ import annotations
import numpy as np
import rider_lib as R
from aliens_kit import V3, unit, smin, smax, cone, ball, box, tube, cyl, bend, chain_weights, by_side, by_label, ss

LOD = (1.0, .27, .075)


def frame(y, z):
    """Matrix with columns x, y, z from a main axis y and a rough z."""
    y = unit(y); x = unit(np.cross(y, z)); return np.stack([x, y, np.cross(x, y)], 1)


def turn(v, axis, deg): return R.rot(axis, deg) @ np.asarray(v, float)
def sym(p): q = p.copy(); q[:, 0] = np.abs(q[:, 0]); return q
def shell(sd, mid, half): return np.abs(sd - mid) - half
def along(p, a, b): d = np.asarray(b) - a; return ((p - a) @ d) / (d @ d)


def half_w(B, a, b, share=.5): return {a: share, b: 1 - share}


# ------------------------------------------------------------------------------------------------ hands
def hand(B, fingers, rf, rt, rp, wrist, k):
    """Left hand from the finger bones; returns the distance function, capsules for the weights and the box."""
    w = B.h("hand_l"); caps = []; joints = []
    for f in fingers:
        c = [B.h(f"{f}_0{i}_l") for i in (1, 2, 3)] + [B.t(f"{f}_03_l")]; r = rf if f != "thumb" else rt; caps += [(f"{f}_0{i + 1}_l", c[i], c[i + 1], r[i], r[i + 1]) for i in range(3)]; joints += [(c[0], r[0] * 1.10), (c[1], r[1] * 1.12), (c[2], r[2] * 1.10), (c[3], r[3] * 1.06)]
        caps.append(("hand_l", w, c[0], wrist, rp if f != "thumb" else rp * .95))
    fore = B.h("lowerarm_l"); d = unit(w - fore); caps.append(("lowerarm_l", w - d * .10, w, wrist * 1.12, wrist)); fin = {}
    def fn(p):
        palm = None; out = None
        for b, a, e, ra, rb in caps:
            q = cone(p, a, e, ra, rb)
            if b in ("hand_l", "lowerarm_l"): palm = q if palm is None else smin(palm, q, k)
            else: fin[b[:-5]] = q if b.endswith("01_l") else smin(fin[b[:-5]], q, .004)
        for f in fingers:
            for c, r in joints[4 * fingers.index(f):4 * fingers.index(f) + 4]: fin[f] = smin(fin[f], ball(p, c, r), .004)
            out = fin[f] if out is None else np.minimum(out, fin[f])
        return smin(palm, out, k * .75)
    P = np.array([c[1] for c in caps] + [c[2] for c in caps]); return fn, caps, (P.min(0) - .05, P.max(0) + .05)


def dorsal(B):
    """Direction of the back of the left hand."""
    a, b = B.h("index_01_l") - B.h("hand_l"), B.h("middle_01_l") - B.h("hand_l"); n = unit(np.cross(a, b)); th = B.t("thumb_03_l") - B.h("hand_l"); return n if n @ V3(.5, .0, .8) > 0 else -n


def fingers_chart(B):
    n = dorsal(B); w = B.h("hand_l"); m = B.h("middle_01_l"); return by_label(lambda c, nn: ((nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)) @ n > 0).astype(int), 6)


# ------------------------------------------------------------------------------------------------ boots
def boot(B, side, z0, sole, toes, heel, body_off, top, wide, k=.03):
    """toes: [(x, y, r)] offsets from the ball of the foot; top: (front, back) height of the shaft's rim above the ankle."""
    an, bl = B.h("foot_l"), B.h("ball_l"); hb = V3(an[0], an[1] + heel[0], z0 + sole); r_h = heel[1]
    def outline(p, e=0.0):
        q = p.copy(); q[:, 2] = 0; f = lambda v: V3(v[0], v[1], 0); d = cone(q, f(hb), f(bl), r_h + e, wide + e)
        for x, y, r in toes: d = smin(d, cone(q, f(bl), V3(bl[0] + x, bl[1] + y, 0), wide * .93 + e, r + e), .008)
        return d
    def fn(p):
        up = cone(p, V3(an[0], an[1] + .006, an[2] + .01), V3(bl[0], bl[1] + .01, z0 + sole + wide * .55), body_off[1], wide * .92); up = smin(up, ball(p, V3(hb[0], hb[1], z0 + sole + r_h * .7), (r_h * .98, r_h * 1.02, r_h * 1.25)), k)
        hgt = z0 + sole + np.interp(p[:, 1], [bl[1] - .11, bl[1] - .02, an[1] - .02, an[1] + .05], [wide * .85, wide * 1.35, r_h * 2.3, r_h * 2.0]); up = smin(up, smax(outline(p, -.003), p[:, 2] - hgt, .022), k); tt = None
        for x, y, r in toes: q = cone(p, V3(bl[0] + x * .5, bl[1], z0 + sole + wide * .5), V3(bl[0] + x, bl[1] + y, z0 + sole + r * .70), wide * .72, r); tt = q if tt is None else smin(tt, q, .006)
        up = smin(up, tt, k); sh = B.sd(p) - body_off[0]; rim = an[2] + np.interp(p[:, 1] - an[1], [-.07, .07], top); sh = smax(sh, p[:, 2] - rim, .006); sh = smax(sh, an[2] - .02 - p[:, 2], .01); up = smin(up, sh, k); up = smax(up, z0 + sole * .6 - p[:, 2], .003)
        s = smax(outline(p, .004), np.abs(p[:, 2] - z0 - sole * .5) - sole * .5, .006); return smin(up, s, .0025)
    def W(p): a = ss(an[2] + .015, an[2] + .085, p[:, 2]); b = ss(bl[1] + .022, bl[1] - .018, p[:, 1]) * (1 - a); w = np.zeros((len(p), len(B.names))); w[:, B.ix["calf_l"]] = a; w[:, B.ix["ball_l"]] = b; w[:, B.ix["foot_l"]] = 1 - a - b; return w
    lo = V3(an[0] - .13, bl[1] - .16, z0 - .012); hi = V3(an[0] + .13, an[1] + .15, an[2] + max(top) + .03); return fn, W, (lo, hi), outline


def boot_chart(B, z0, sole):
    an = B.h("foot_l"); return by_label(lambda c, n: np.where((n[:, 2] < -.7 * np.linalg.norm(n, axis=1)) & (c[:, 2] < z0 + sole * .5), 2, (c[:, 0] > an[0] + .001).astype(int)), 4)


# ------------------------------------------------------------------------------------------------ Zix
def zix_eye(B):
    h = B.h("head"); A = R.rot("z", 33) @ R.rot("y", -24) @ R.rot("x", 8); return h + V3(.0475, -.0635, .060), V3(.0355, .0215, .0255), A       # radii: long axis runs outwards, back and up


def zix(B):
    h, n0 = B.h("head"), B.h("neck_01"); ec, er, eA = zix_eye(B); sd = B.sd
    def skull(p):
        q = sym(p) - h; d = ball(q, (0, -.006, .082), (.0690, .088, .078)); d = smin(d, cone(q, (0, .030, .100), (0, .125, .140), .066, .042), .05); d = smin(d, cone(q, (0, .125, .140), (0, .222, .150), .042, .0105), .03)
        d = smin(d, ball(q, (0, -.044, .018), (.041, .046, .050)), .042); d = smin(d, ball(q, (0, -.070, -.018), (.021, .020, .018)), .026)                                     # jaw, chin
        d = smin(d, ball(q, (.050, -.040, .026), (.016, .030, .012), R.rot("z", 26) @ R.rot("x", -24)), .024)                                                          # cheek
        d = smin(d, tube(q, bend([(.016, -.090, .098), (.038, -.084, .103), (.064, -.056, .103), (.077, -.012, .104), (.066, .060, .124)], 14), np.interp(np.linspace(0, 1, 14), [0, .4, 1], [.004, .0068, .003])), .022)     # brow running back along the skull
        d = smin(d, tube(q, [(0, -.088, .118), (0, -.02, .158), (0, .05, .170), (0, .105, .170)], [.004, .006, .006, .002]), .03)                                        # low crest
        d = smin(d, tube(q, [(0, -.0935, .062), (0, -.0985, .040), (0, -.0985, .031)], [.004, .0065, .0072]), .014); d = smax(d, -tube(q, [(.0045, -.1055, .029), (.0075, -.1010, .036)], [.0014, .0010]), .002)            # nose and slits
        m = bend([(0, -.0935, .0065), (.012, -.0910, .0070), (.0235, -.0800, .0105)], 8); d = smin(d, tube(q, m + (0, .001, -.0055), .0042), .007); d = smin(d, tube(q, m + (0, .001, .0050), .0034), .006); d = smax(d, -tube(q, m + (0, -.001, 0), np.linspace(.0016, .0006, 8)), .0022)
        e = ball(q + h, ec, er * 1.07, eA); d = smin(d, np.abs(e) - .0022, .012); d = smax(d, -ball(q + h, ec, er * 1.02, eA), .002); u = (q + h - ec) @ eA; lid = (np.sqrt((u[:, 0] / (er[0] * .90)) ** 2 + ((u[:, 2] + .001 - .10 * u[:, 0]) / (er[2] * .72)) ** 2) - 1) * er[2] * .72; return smax(d, -np.maximum(lid, u[:, 1] + .002), .0030)
    na, nb = V3(0, .004, n0[2] - .05), h + V3(0, .012, .03)
    def neck(p):
        q = sym(p); d = tube(q, bend([na, n0 + V3(0, -.012, .05), (n0 + h) / 2 + V3(0, .006, 0), nb], 12), np.interp(np.linspace(0, 1, 12), [0, .5, 1], [.047, .0355, .038])); d = smin(d, tube(q, bend([h + V3(.040, .012, .012), (n0 + h) / 2 + V3(.024, -.016, .0), n0 + V3(.010, -.040, .010)], 10), .0085), .012); return smin(d, tube(q, bend([h + V3(.012, -.030, -.008), (n0 + h) / 2 + V3(.010, -.030, 0), n0 + V3(.008, -.044, .0)], 8), .008), .012)
    def head(p): return smin(skull(p), neck(p), .020)
    def Wh(p):
        t = along(p, n0, h); jaw = ss(.012, -.006, skull(p)); a = np.maximum(ss(.62, 1.12, t), jaw * ss(.45, .7, t)); b = ss(-.18, .34, t) * (1 - a); w = np.zeros((len(p), len(B.names))); w[:, B.ix["head"]] = a; w[:, B.ix["neck_01"]] = b; w[:, B.ix["spine_03"]] = 1 - a - b; return w
    yield dict(name="head", mat="skin", fn=head, box=(V3(-.105, h[1] - .125, n0[2] - .04), V3(.105, h[1] + .24, h[2] + .20)), h=.0017, tris=3000, W=Wh, chart=by_side(0, 0.0, 6), scale=1.30, lods=(1, .30, .10))
    yield dict(name="eye", mat="skin", fn=lambda p: ball(p, ec, er, eA), box=(ec - .045, ec + .045), h=.0016, tris=300, W="head", mirror=True, scale=.8, lods=(1, .34, .12), chart=by_side(lambda c: (c - ec) @ unit(ec - h - V3(0, 0, .06)), 0, 2))
    # ears: thin swept membranes on three ribs
    e0 = h + V3(.066, .016, .050); Ae = R.rot("z", -30) @ R.rot("x", 20) @ R.rot("y", 10)
    def ear(p):
        q = (p - e0) @ Ae; y = np.clip(q[:, 1], 0, .150); up = .038 * np.sin(np.pi * np.clip((y + .012) / .162, 0, 1) ** .75); lo_ = -.016 * np.sin(np.pi * np.clip((y + .012) / .100, 0, 1) ** .8) ; wave = .004 * np.sin(q[:, 1] * 60) * ss(.02, .1, q[:, 1]); d = np.maximum(np.abs(q[:, 0] - wave) - np.interp(q[:, 1], [0, .150], [.0032, .0020]), np.maximum(q[:, 2] - up - .004, lo_ - .004 - q[:, 2])); d = np.maximum(d, np.maximum(q[:, 1] - .150, -q[:, 1] - .012)) * .8
        for a, r in (((0, .142, .010), .0030), ((0, .104, .028), .0024), ((0, .078, -.012), .0022)): d = smin(d, cone(q - np.stack([wave, 0 * wave, 0 * wave], 1), V3(0, -.004, 0), a, r * 1.7, r * .5), .005)
        return smin(d, ball(q, (0, -.004, .002), (.010, .016, .016)), .008)
    yield dict(name="ear", mat="skin", fn=ear, box=(e0 - V3(.05, .04, .06), e0 + V3(.12, .165, .11)), h=.0012, tris=500, W="head", mirror=True, scale=1.0, lods=(1, .3, .14), chart=by_side(lambda c: (c - e0) @ Ae[:, 0], 0, 4))
    f0 = h + V3(.026, .012, .152); fp = bend([f0, f0 + V3(.007, .014, .026), f0 + V3(.014, .042, .046), f0 + V3(.018, .080, .054)], 14)
    def fin(p):
        r = np.interp(np.linspace(0, 1, 14), [0, .3, .7, 1], [.0120, .0125, .0105, .0030]); q = p - f0; fl = 2.6; o = fp - f0; t = np.clip(q[:, 1] / .080, 0, 1); cx = np.interp(q[:, 1], o[:, 1], o[:, 0]); u = q.copy(); u[:, 0] = (q[:, 0] - cx) * fl; c = o.copy(); c[:, 0] = 0; return tube(u, c, r) / 1.6
    yield dict(name="fin", mat="skin", fn=fin, box=(fp.min(0) - .022, fp.max(0) + .022), h=.0013, tris=250, W="head", mirror=True, scale=.9, lods=(1, .34, .16), chart=by_side(0, float(fp[:, 0].mean()), 2))
    fn, caps, bx = hand(B, ["index", "middle", "ring", "thumb"], (.0108, .0092, .0082, .0072), (.0120, .0102, .0090, .0078), .0125, .0225, .016)
    yield dict(name="hand", mat="skin", fn=fn, box=bx, h=.0015, tris=1050, W=lambda p: chain_weights(B.names, caps, p, .30), mirror=True, scale=1.0, lods=(1, .28, .085), chart=fingers_chart(B))

    # collar and yoke
    ax = unit(V3(0, -.12, 1)); top = lambda th: .030 + .088 * ((1 - np.cos(th)) / 2) ** 1.15
    def collar(p):
        q = p - n0 - V3(0, -.002, 0); z = q @ ax; r2 = q - z[:, None] * ax; r = np.hypot(r2[:, 0], r2[:, 1] * .93); th = np.arctan2(r2[:, 0], -r2[:, 1]); H = top(th); rs = .0590 + .021 * ss(.0, .12, z) ** 1.2 + .030 * ss(.0, -.05, z); d = smax(np.abs(r - rs) - .0040, z - H, .004); d = smin(d, np.hypot(r - rs - .001, z - H) - .0052, .003); d = smax(d, -z - .045, .003)
        for a in (.62, 1.45, 2.3): d = smax(d, -np.maximum(np.abs(np.abs(th) - a) * r - .0011, rs + .0022 - r), .0018)
        s = sd(p); y = smax(shell(s, .010, .0055), np.abs(p[:, 0]) * .80 + (n0[2] - .030 - p[:, 2]) * .62 - .098, .004); y = smax(y, -(np.hypot(p[:, 0], p[:, 1] - n0[1]) - .052), .004); y = smax(y, n0[2] - .20 - p[:, 2], .004); y = smax(y, z - .012, .004); g = np.abs(np.abs(p[:, 0]) * .80 + (n0[2] - .030 - p[:, 2]) * .62 - .080) - .0012; y = smax(y, -np.maximum(g, .012 - s), .0018); return smin(d, y, .010)
    def Wc(p): w = B.near(p); t = ss(.02, .11, (p - n0) @ ax); s3 = np.zeros_like(w); s3[:, B.ix["spine_03"]] = 1 - .34 * t; s3[:, B.ix["neck_01"]] = .34 * t; k = ss(-.075, -.015, (p - n0) @ ax)[:, None]; return w * (1 - k) + s3 * k
    yield dict(name="collar", mat="helmet", fn=collar, box=(V3(-.17, n0[1] - .16, n0[2] - .21), V3(.17, n0[1] + .15, n0[2] + .145)), h=.0024, tris=1900, W=Wc, scale=1.0, lods=(1, .30, .09))
    # back unit and spine
    yb = lambda z: float(np.interp(z, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [.075, .045, .059, .069, .059, .031])); bc = V3(0, .078, n0[2] - .165)
    def pod(p):
        q = p - bc; A = R.rot("x", -4); w = np.interp(q[:, 2], [-.09, .02, .08], [.034, .062, .050]); k = q.copy(); k[:, 0] = q[:, 0] / w * .060; d = box(k, (0, 0, 0), (.060, .024, .088), .016, A); d = smin(d, box(k, (0, .012, .012), (.040, .022, .055), .010, A), .006); d = smax(d, -box(sym(k), (.030, .036, .014), (.0042, .012, .046), .003, A @ R.rot("y", -10)), .003); d = smax(d, -box(k, (0, .036, -.052), (.016, .008, .006), .002, A), .002); s = sd(p)
        return smax(d, .003 - s, .004)
    yield dict(name="pod", mat="helmet", fn=pod, box=(bc - V3(.09, .06, .11), bc + V3(.09, .07, .11)), h=.0022, tris=900, W={"spine_03": 1.0}, scale=1.0, lods=(1, .28, .08))
    zs = n0[2] - V3(.285, .328, .371, .414, .455); ws = (.026, .025, .023, .021, .018)
    def spine(p):
        s = sd(p); d = np.full(len(p), 9.0); y = p[:, 1] > -.02
        for z, w in zip(zs, ws): d = np.minimum(d, box(np.stack([p[:, 0], (s - .009) * 1.0, p[:, 2] - .25 * np.abs(p[:, 0])], 1), (0, 0, z), (w, .0085, .0165), .005))
        return np.where(y, d, .05)
    yield dict(name="spine", mat="helmet", fn=spine, box=(V3(-.045, .02, zs[-1] - .04), V3(.045, .12, zs[0] + .04)), h=.0020, tris=700, W=lambda p: B.near(np.c_[0 * p[:, 0], yb(1.2) + 0 * p[:, 0], p[:, 2]]), scale=.9, lods=(1, .25, .1))
    # shoulder caps in two lames
    sh, el, wr = B.h("upperarm_l"), B.h("lowerarm_l"), B.h("hand_l"); du = unit(el - sh); out = unit(np.cross(du, (0, 1, 0))); out = out if out[2] > 0 else -out
    def cap(p):
        s = sd(p); q = p - sh; t = q @ du; o = q @ out; a = smax(shell(s, .0125, .0050), ball(p, sh + out * .035 + du * .018, (.082, .070, .072), frame(du, out)), .004); a = smax(a, .012 - o, .004); b = smax(shell(s, .0085, .0042), np.abs(t - .092 - .25 * np.abs(q[:, 1])) - .016, .004); b = smax(b, .010 - o, .004); r = np.abs(np.linalg.norm((q - out * .035 - du * .018) @ frame(du, out) / V3(.082, .070, .072), axis=1) - .80) * .07 - .0011; a = smax(a, -np.maximum(r, .0145 - s), .0018); return np.minimum(a, b)
    yield dict(name="cap", mat="helmet", fn=cap, box=(sh - V3(.09, .11, .14), sh + V3(.14, .11, .11)), h=.0022, tris=600, W={"upperarm_l": .62, "clavicle_l": .38}, mirror=True, scale=1.0, lods=(1, .28, .1))
    # bracer with a swept blade
    fd = unit(wr - el); fo = unit(V3(.55, .55, .5) - fd * (V3(.55, .55, .5) @ fd)); L = np.linalg.norm(wr - el); Af = frame(fd, fo)
    def bracer(p):
        s = sd(p); t = along(p, el, wr); th = np.arctan2((p - el) @ Af[:, 0], (p - el) @ Af[:, 2]); d = smax(shell(s, .0090, .0045), np.maximum(.42 + .07 * np.cos(th) - t, t - .955) * L, .004); g = np.abs(np.abs(th) - .62) * .035 - .0011; d = smax(d, -np.maximum(g, .0105 - s), .0016); d = smax(d, -np.maximum(np.abs(t - .60) * L - .0011, .0105 - s), .0016)
        q = (p - el) @ Af; b = np.maximum(np.abs(q[:, 0]) - .0034, np.abs(q[:, 2] - .040 - np.interp(q[:, 1], [.05 * L, .45 * L, .9 * L], [.030, .008, -.012])) - np.interp(q[:, 1], [.02 * L, .30 * L, .92 * L], [.001, .016, .004])); b = smax(b, np.maximum(.03 * L - q[:, 1], q[:, 1] - .90 * L), .003) * .8; return smin(d, b, .006)
    yield dict(name="bracer", mat="helmet", fn=bracer, box=(np.minimum(el, wr) - .075, np.maximum(el, wr) + V3(.08, .085, .085)), h=.0021, tris=760, W="lowerarm_l", mirror=True, scale=1.0, lods=(1, .26, .09))
    # belt with side cases
    zb = B.h("pelvis")[2] + .055
    def belt(p):
        s = sd(p); z = p[:, 2] - zb; q = sym(p); arm = p[:, 0] ** 2 > .24 ** 2; d = smax(shell(s, .0085, .0055), np.abs(z) - .0205, .004); d = smax(d, -np.maximum(np.abs(z) - .0010, .0125 - s), .0014); d = smin(d, box(np.stack([p[:, 0], s, z], 1), (0, .012, 0), (.030, .010, .026), .005) + 9 * (p[:, 1] > 0), .002); d = smin(d, box(np.stack([(p[:, 1] - .012) * 1.0, s, z + .012], 1), (0, .015, 0), (.034, .013, .036), .008) + 9 * (q[:, 0] < .09), .003); return np.where(arm, .05, d)
    yield dict(name="belt", mat="helmet", fn=belt, box=(V3(-.20, -.17, zb - .06), V3(.20, .14, zb + .04)), h=.0024, tris=1050, W=lambda p: B.near(p), scale=.9, lods=(1, .28, .09))
    kn = B.h("calf_l")
    def knee(p):
        s = sd(p); q = p - kn; d = smax(shell(s, .0115, .0050), ball(p, kn + V3(0, -.048, .004), (.043, .060, .066)), .004); d = smax(d, q[:, 1] + .012, .004); return smax(d, -np.maximum(np.abs(q[:, 2] + .020 - 6 * q[:, 0] ** 2) - .0011, .0130 - s), .0016)
    yield dict(name="knee", mat="helmet", fn=knee, box=(kn - V3(.07, .11, .09), kn + V3(.07, .03, .09)), h=.0021, tris=380, W={"thigh_l": .5, "calf_l": .5}, mirror=True, scale=.9, lods=(1, .3, .1))
    z0 = B.v0[:, 2].min() - .030; fb, Wb, bx, _ = boot(B, "l", z0, .030, [(-.022, -.100, .0215), (.026, -.090, .0200)], (.050, .031), (.0125, .040), (.285, .245), .042)
    an = B.h("foot_l")
    def boots(p):
        d = fb(p); z = p[:, 2] - an[2]; rim = np.interp(p[:, 1] - an[1], [-.07, .07], (.285, .245)); d = smin(d, smax(B.sd(p) - .0165, np.abs(z - rim + .012) - .010, .003), .002); d = smin(d, smax(B.sd(p) - .0180, np.abs(z - .075 - .5 * (p[:, 1] - an[1])) - .013, .003), .002)
        d = smax(d, -(np.abs(z - .135 + .4 * (p[:, 1] - an[1])) - .0012 + 9 * (d < -.0022)), .0014); d = smax(d, -(np.abs(p[:, 1] - an[1] + .085 + .35 * (z + .02)) - .0012 + 9 * (d < -.0022) + 9 * (z > .06)), .0014); tread = np.maximum(np.abs(((p[:, 1] + .35 * np.abs(p[:, 0] - an[0])) / .017) % 1 - .5) * .017 - .0030, p[:, 2] - z0 - .0055); return smax(d, -tread, .0012)
    yield dict(name="boot", mat="shoes", fn=boots, box=bx, h=.0023, tris=1700, W=Wb, mirror=True, scale=1.0, lods=(1, .26, .085), chart=boot_chart(B, z0, .030))


# ------------------------------------------------------------------------------------------------ Brugg
BRUGG_EYES = [((.0340, -.1140, .0610), .0158, 14), ((.0665, -.0905, .0660), .0118, 42)]                  # from the head joint, radius, how far it looks outwards


def brugg_head_joint(B): return B.h("head") + V3(0, -.030, -.006)                                       # the skull sits forward of the hump


BOLTS = True


def bolts(d, p, at, r, k=.0012):
    """Dome heads sitting on a surface; only the dense mesh has them, the game gets them as normals."""
    if not BOLTS: return d
    for a in at: d = smin(d, smax(ball(p, a, r), ball(p, a, r * 1.02), .001), k)
    return d


def brugg(B):
    h, n0 = brugg_head_joint(B), B.h("neck_01"); sd = B.sd
    def skull(p):
        q = sym(p) - h; d = ball(q, (0, -.002, .070), (.080, .092, .066)); d = smin(d, ball(q, (.030, -.045, .010), (.058, .062, .046)), .030)
        jaw = ball(q, (0, -.070, -.014), (.074, .062, .036)); jaw = smin(jaw, ball(q, (.062, -.030, .004), (.026, .040, .036)), .025); d = smin(d, jaw, .018)
        m = bend([(0, -.1340, .0140), (.030, -.1290, .0110), (.056, -.1080, .0120), (.074, -.076, .0200)], 14); d = smin(d, tube(q, m + (0, .006, -.012), np.interp(np.linspace(0, 1, 14), [0, .7, 1], [.0125, .0115, .006])), .009)     # lower lip, pushed out
        d = smin(d, tube(q, m + (0, .012, .0105), np.interp(np.linspace(0, 1, 14), [0, .7, 1], [.0090, .0085, .005])), .010); d = smax(d, -tube(q, m + (0, .001, .0005), np.linspace(.0036, .0014, 14)), .003)
        d = smin(d, ball(q, (0, -.112, .043), (.024, .022, .018)), .016); d = smin(d, ball(q, (.0165, -.113, .036), (.012, .012, .010)), .007); d = smax(d, -ball(q, (.0135, -.1245, .0335), (.0052, .0050, .0038)), .003)                # nose
        b = bend([(0, -.1080, .0830), (.030, -.1130, .0845), (.060, -.0970, .0890), (.084, -.052, .0930)], 14); d = smin(d, tube(q, b, np.interp(np.linspace(0, 1, 14), [0, .35, 1], [.0120, .0165, .0100])), .016); # heavy brow
        for (x, y, z), r, yaw in BRUGG_EYES:
            c = V3(x, y, z); d = smin(d, ball(q, c + V3(0, .004, 0), r * 1.16), .010); d = smax(d, -ball(q, c, r * 1.03), .002); g = R.rot("z", yaw) @ R.rot("x", 4); u = (q - c) @ g; d = smax(d, -np.maximum((np.hypot(u[:, 0] / .92, (u[:, 2] + .10 * r - .16 * u[:, 0]) / .70) - r) * .8, u[:, 1] + .10 * r), .0028)
        d = smin(d, ball(q, (.082, .004, .050), (.013, .020, .017)), .012); d = smax(d, -ball(q, (.095, -.002, .049), (.007, .010, .008)), .004)                         # small round ears
        t = np.arctan2(q[:, 1] + .02, q[:, 2] - .03); wide = np.exp(-(q[:, 0] / (.052 + .01 * np.cos(t))) ** 4); s = (t + .85) / .46; saw = (s % 1) ** 1.6; top = ss(-1.02, -.85, t) * ss(2.35, 2.0, t); d = d - (.0115 * (1 - saw) ** .7 + .001) * wide * top          # overlapping plates over the crown
        s2 = (t + .62) / .46; d = d - .0065 * (1 - (s2 % 1) ** 1.5) * np.exp(-((q[:, 0] - .066) / .018) ** 2) * ss(-.6, -.4, t) * ss(2.2, 1.9, t); return d
    def neck(p):
        q = sym(p); d = cone(q, V3(0, .010, n0[2] - .070), h + V3(0, .020, .030), .128, .076); d = smin(d, cone(q, V3(0, .052, n0[2] - .060), h + V3(0, .062, .040), .088, .044), .05); d = smin(d, cone(q, V3(.05, .02, n0[2] + .0), V3(.19, .005, n0[2] - .085), .062, .052), .05); s = q[:, 2] - .4 * q[:, 1]; return d - .0022 * np.sin(s * 2 * np.pi / .021) * ss(.02, .07, q[:, 1]) * ss(.11, .06, q[:, 0])
    def head(p): return smin(skull(p), neck(p), .026)
    def Wh(p):
        t = p[:, 2] - .25 * (p[:, 1] - h[1]) - h[2]; a = np.maximum(ss(-.045, .035, t), ss(.012, -.002, skull(p)) * ss(-.09, -.05, t)); w = B.near(p); b = ss(-.115, -.035, t); nk = np.zeros_like(w); nk[:, B.ix["neck_01"]] = .65; nk[:, B.ix["spine_03"]] = .35; w[:, B.ix["spine_03"]] += w[:, B.ix["head"]] + w[:, B.ix["neck_01"]]; w[:, [B.ix["head"], B.ix["neck_01"]]] = 0; w = w / np.maximum(w.sum(1, keepdims=True), 1e-9); w = w * (1 - b[:, None]) + nk * b[:, None]; hd = np.zeros_like(w); hd[:, B.ix["head"]] = 1; return w * (1 - a[:, None]) + hd * a[:, None]
    yield dict(name="head", mat="skin", fn=head, box=(V3(-.27, h[1] - .165, n0[2] - .20), V3(.27, h[1] + .20, h[2] + .175)), h=.0021, tris=4600, W=Wh, chart=by_side(0, 0.0, 6), scale=1.25, lods=(1, .30, .10))
    tk = [h + V3(.0440, -.1180, .000), h + V3(.0490, -.1330, .020), h + V3(.0530, -.1340, .043)]
    yield dict(name="tusk", mat="skin", fn=lambda p: tube(p, bend(tk, 8), np.interp(np.linspace(0, 1, 8), [0, .5, 1], [.0125, .0105, .0030])), box=(np.min(tk, 0) - .02, np.max(tk, 0) + .02), h=.0013, tris=200, W="head", mirror=True, scale=.8, lods=(1, .4, .2), chart=by_side(0, tk[1][0], 2))
    fn, caps, bx = hand(B, ["index", "middle", "thumb"], (.0265, .0235, .0215, .0190), (.0275, .0245, .0220, .0195), .030, .043, .030)
    dn = dorsal(B); sh, el, wr = B.h("upperarm_l"), B.h("lowerarm_l"), B.h("hand_l"); du, fd = unit(el - sh), unit(wr - el); L1, L2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el); up = unit(np.cross(du, (0, 1, 0))); up = up if up[2] > 0 else -up; fo = unit(V3(.55, .55, .5) - fd * (V3(.55, .55, .5) @ fd))
    nails = [(B.t(f"{f}_03_l"), unit(B.t(f"{f}_03_l") - B.h(f"{f}_03_l"))) for f in ("index", "middle", "thumb")]
    def arm(p):
        t2 = along(p, el, wr); d = smax(sd(p) - .003, (t2 - .93) * L2, .02); d = smax(d, .145 - p[:, 0], .01); d = smin(d, fn(p), .022); t1 = along(p, sh, el)
        a = ss(.35, .85, ((p - sh) @ up) / .075) * ss(-.02, .06, t1) * ss(1.0, .9, t1); u1 = t1 * 4.2 + .10 * np.abs((p - sh)[:, 1]) / .05; d = d - .0085 * (1 - (u1 % 1) ** 1.5) * a                    # scutes down the outer arm
        q = p - el; b = ss(.35, .85, (q @ fo) / .055) * ss(.02, .10, t2) * ss(.98, .90, t2); d = d - .0070 * (1 - ((t2 * 4.6) % 1) ** 1.5) * b; w = p - wr; m = ss(.012, .030, w @ dn) * ss(.02, .045, w @ unit(B.h("middle_01_l") - wr)) * ss(.135, .115, w @ unit(B.h("middle_01_l") - wr)); d = d - .0045 * (1 - (((w @ unit(B.h("middle_01_l") - wr)) / .036) % 1) ** 1.5) * m; return d
    def Wa(p): w = B.near(p); c = chain_weights(B.names, caps, p, .28); t = along(p, el, wr); k = ss(.80, 1.02, t)[:, None]; return w * (1 - k) + c * k
    lo = np.minimum(bx[0], V3(.13, -.20, 1.0)); yield dict(name="arm", mat="skin", fn=arm, box=(lo, np.maximum(bx[1], V3(.75, .13, sh[2] + .14))), h=.0030, tris=2900, W=Wa, mirror=True, scale=1.0, lods=(1, .27, .085), chart=by_label(lambda c, n: (np.where(along(c, el, wr) > .5, n @ dn, n @ V3(0, 1, 0)) > 0).astype(int) + 2 * (along(c, el, wr) > .95), 6))
    def nail(p):
        d = np.full(len(p), 9.0)
        for c, a in nails: d = np.minimum(d, ball(p, c + a * .010 + dn * .006, (.0135, .0190, .0085), frame(a, dn)))
        return d
    P = np.array([c for c, _ in nails]); yield dict(name="nail", mat="skin", fn=nail, box=(P.min(0) - .04, P.max(0) + .04), h=.0017, tris=160, W=lambda p: chain_weights(B.names, caps, p, .1), mirror=True, scale=.7, lods=(1, .4, 0))

    # ---- scrap armour.  Left shoulder: three heavy lames.  Right: one plate held by straps.
    F = frame(du, up); out = du
    def lame(p, s, t0, t1, mid, half, span=.030):
        q = p - sh; t = q @ du; o = q @ up; return smax(smax(shell(s, mid, half), np.maximum(t0 - t, t - t1) + .10 * np.abs(q[:, 1]) * 0, .005), span - o - .35 * t, .005)
    def on(at, off):
        """Points lifted to a distance from the body."""
        a = np.asarray(at, float).reshape(-1, 3); c, n, d = B.S0.signed(a); return c + n * off
    ring = lambda t, off, m, spread=1.05: on([sh + du * t + (up * np.cos(a) + F[:, 0] * np.sin(a)) * .12 for a in np.linspace(-spread, spread, m)], off)
    r1, r2, r3 = ring(-.012, .034, 5, .9), ring(.075, .0265, 5), ring(.135, .0195, 5)
    def pauldron(p):
        s = sd(p); a = lame(p, s, -.070, .048, .0270, .0070, .012); b = lame(p, s, .020, .100, .0190, .0060, .018); c = lame(p, s, .078, .158, .0120, .0055, .022); d = smin(smin(a, b, .002), c, .002); q = p - sh; ridge = smax(np.abs(q @ F[:, 0]) - .010, np.maximum(-.075 - q @ du, q @ du - .040), .004); d = smin(d, smax(ridge, shell(s, .038, .012), .005), .005); t = q @ du; d = smin(d, smax(smax(shell(s, .034, .0065), np.abs(t - .048) - .006, .003), .012 - q @ up - .35 * t, .004), .002)
        d = d - .0016 * ss(.2, .8, np.sin(p[:, 0] * 47 + p[:, 1] * 61) * np.sin(p[:, 2] * 53 + 1)) * (s > .012); return bolts(bolts(d, p, np.vstack([r1, r3]), .0068), p, r2, .0062)
    bs = (sh - V3(.15, .20, .19), sh + V3(.19, .16, .17)); yield dict(name="pauldron_l", mat="helmet", fn=pauldron, box=bs, h=.0026, tris=1250, W={"upperarm_l": .60, "clavicle_l": .40}, scale=1.0, lods=(1, .27, .085))
    mir = V3(-1, 1, 1); r4 = np.vstack([ring(-.045, .026, 4, .8), ring(.088, .0235, 4, .9)])
    def plate_r(p):
        p = p * mir; s = sd(p); d = lame(p, s, -.068, .108, .0180, .0060, .020); q = p - sh; d = smax(d, -np.maximum(np.abs(q @ du - .025 + .15 * (q @ F[:, 0])) - .0012, .021 - s), .002); st = smax(shell(s, .0085, .0035), np.abs(q @ du - .135) - .013, .003); return bolts(smin(d, st, .001), p, r4, .0066)
    yield dict(name="pauldron_r", mat="helmet", fn=plate_r, box=(V3(-bs[1][0], bs[0][1], bs[0][2]), V3(-bs[0][0], bs[1][1], bs[1][2])), h=.0026, tris=800, W={"upperarm_r": .60, "clavicle_r": .40}, scale=1.0, lods=(1, .27, .085))
    Af = frame(fd, fo); r5 = on([el + fd * L2 * t + (Af[:, 2] * np.cos(a) + Af[:, 0] * np.sin(a)) * .09 for t in (.40, .84) for a in (-.95, 0, .95)], .0235)
    def guard(p):
        s = sd(p); t = along(p, el, wr); q = (p - el) @ Af; th = np.arctan2(q[:, 0], q[:, 2]); d = smax(smax(shell(s, .0165, .0060), np.maximum(.30 - t, t - .93) * L2, .004), (np.abs(th) - 1.75) * .06, .004); w = smax(smax(shell(s, .0205, .0060), np.maximum(.44 - t, t - .80) * L2, .004), (np.abs(th) - .55) * .06, .004); d = smin(d, w, .002)
        for k in (.54, .62, .70): d = smax(d, -box(np.stack([q[:, 0], (t - k) * L2, s], 1), (0, 0, .027), (.020, .0042, .008), .002), .002)
        for k in (.40, .83): d = smin(d, smax(shell(s, .0090, .0040), np.abs(t - k) * L2 - .012, .003), .001)
        return bolts(d, p, r5, .0062)
    yield dict(name="guard", mat="helmet", fn=guard, box=(np.minimum(el, wr) - .12, np.maximum(el, wr) + V3(.12, .13, .13)), h=.0026, tris=760, W="lowerarm_l", mirror=True, scale=1.0, lods=(1, .27, .09))
    # gorget behind the head, harness strap, chest plate
    gc = V3(0, .012, n0[2] - .045)
    def gorget(p):
        q = p - gc; r = np.hypot(q[:, 0] * .84, q[:, 1]); th = np.arctan2(q[:, 0], q[:, 1]); H = .078 * np.cos(np.clip(th, -1.5, 1.5) * .72) + .004; rs = .186 + .030 * ss(-.02, .10, q[:, 2]); d = smax(np.abs(r - rs) - .0065, np.maximum(q[:, 2] - H, -.045 - q[:, 2]), .004); d = smax(d, (np.abs(th) - 1.62) * .15, .005); d = smin(d, smax(np.hypot(r - rs - .002, q[:, 2] - H) - .0085, (np.abs(th) - 1.60) * .15, .004), .003); d = smax(d, -(np.abs(np.abs(th) - .62) * r - .0012), .0016); a = [gc + V3(np.sin(t) * .212 / .84, np.cos(t) * .212, .028) for t in (-1.35, -.85, -.35, .35, .85, 1.35)]; return bolts(d, p, a, .0072)
    yield dict(name="gorget", mat="helmet", fn=gorget, box=(gc - V3(.29, .06, .07), gc + V3(.29, .26, .115)), h=.0028, tris=850, W={"spine_03": .86, "neck_01": .14}, scale=.9, lods=(1, .28, .09))
    zc = n0[2] - .185
    def strap(p):
        s = sd(p); f = (p[:, 0] * .80 + (p[:, 2] - zc) * -.60); d = smax(shell(s, .0165, .0050), np.abs(f) - .027, .003); d = smax(d, -np.maximum(np.abs(np.abs(f) - .021) - .0009, .020 - s), .0012); ok = (np.abs(p[:, 0]) < .245) & (p[:, 2] > zc - .27); c = on([(0.0, -.30, zc)], .016)[0]; pl = cyl(p, c + V3(0, .012, 0), c + V3(0, -.016, .0025), .060, .005); pl = smax(pl, -cyl(p, c + V3(0, -.010, 0), c + V3(0, -.03, 0), .031, .002), .002); a = [c + V3(np.sin(t) * .046, -.0165, np.cos(t) * .046) for t in np.arange(6) * np.pi / 3 + .3]; return bolts(smin(np.where(ok, d, .05), pl, .002), p, a, .0052)
    yield dict(name="strap", mat="helmet", fn=strap, box=(V3(-.26, -.29, zc - .29), V3(.26, .20, zc + .24)), h=.0032, tris=1100, W=lambda p: B.near(p), scale=.8, lods=(1, .28, .09))
    # power unit on the back with pipes over the shoulder blades
    bc = V3(0, .150, n0[2] - .215)
    def unit_(p):
        q = p - bc; d = box(q, (0, -.005, 0), (.092, .050, .105), .012, R.rot("x", 4)); d = smin(d, box(q, (0, .030, -.018), (.066, .028, .060), .006, R.rot("x", 4)), .002)
        for z in (-.052, -.028, -.004, .020): d = smax(d, -box(q, (0, .058, z), (.050, .012, .0062), .002, R.rot("x", 4)), .002)
        s = sym(q); d = smin(d, cyl(s, (.108, .010, -.085), (.108, .010, .085), .028, .006), .003); d = smin(d, cyl(s, (.108, .010, -.030), (.108, .010, -.018), .0315, .002), .001); d = smin(d, cyl(s, (.108, .010, .036), (.108, .010, .048), .0315, .002), .001); d = smin(d, tube(s, bend([(.108, .010, .085), (.112, .012, .118), (.128, -.012, .146), (.150, -.060, .150)], 10), .0125), .002); d = smin(d, cyl(s, (.108, .010, .085), (.108, .010, .098), .0180, .003), .001)
        a = [bc + V3(x, .046 + (.004 if z < 0 else -.004), z) for x in (-.078, .078) for z in (-.088, .088)]; return bolts(d, p, a, .0066)
    yield dict(name="unit", mat="helmet", fn=unit_, box=(bc - V3(.20, .10, .125), bc + V3(.20, .09, .185)), h=.0027, tris=1500, W={"spine_03": .8, "spine_02": .2}, scale=1.0, lods=(1, .27, .085))
    zb = B.h("pelvis")[2] + .055
    def belt(p):
        s = sd(p); z = p[:, 2] - zb; q = sym(p); d = smax(shell(s, .0165, .0060), np.abs(z) - .034, .004); d = smax(d, -np.maximum(np.abs(np.abs(z) - .026) - .0009, .0215 - s), .0013); e = np.stack([p[:, 0], s, z], 1); f = p[:, 1] < 0; b = box(e, (0, .024, 0), (.052, .010, .044), .006); b = smax(b, -box(e, (0, .034, 0), (.034, .006, .008), .003), .002); d = smin(d, np.where(f, b, 9), .002)
        th = np.arctan2(p[:, 0], p[:, 1] - .0); k = np.abs(((th / .42) % 1) - .5) * .42 * .2; d = smin(d, np.where((np.abs(th) < 2.3), smax(shell(s, .0240, .0045), np.maximum(k - .034 + .0 * z, np.abs(z) - .024), .003), 9), .002); return np.where(q[:, 0] > .33, .05, d)
    yield dict(name="belt", mat="helmet", fn=belt, box=(V3(-.33, -.27, zb - .06), V3(.33, .20, zb + .06)), h=.0030, tris=1150, W=lambda p: B.near(p), scale=.8, lods=(1, .27, .09))
    kn = B.h("calf_l"); r6 = on([kn + V3(x, -.12, z) for x in (-.040, .040) for z in (-.052, .052)], .0270)
    def knee(p):
        s = sd(p); q = p - kn; d = smax(shell(s, .0200, .0065), ball(p, kn + V3(0, -.075, 0), (.070, .085, .090)), .005); d = smax(d, q[:, 1] + .022, .005); d = smin(d, smax(smax(shell(s, .0265, .0060), np.abs(q[:, 0]) - .015, .004), np.maximum(np.abs(q[:, 2]) - .070, q[:, 1] + .03), .004), .002); return bolts(d, p, r6, .0062)
    yield dict(name="knee", mat="helmet", fn=knee, box=(kn - V3(.10, .19, .12), kn + V3(.10, .02, .12)), h=.0026, tris=440, W={"thigh_l": .5, "calf_l": .5}, mirror=True, scale=.9, lods=(1, .3, .1))
    z0 = B.v0[:, 2].min() - .050; an = B.h("foot_l"); fb, Wb, bx, line = boot(B, "l", z0, .046, [(-.014, -.078, .050), (.020, -.070, .046)], (.058, .052), (.020, .062), (.215, .185), .066, .04); tb = B.h("ball_l")
    def boots(p):
        d = fb(p); z = p[:, 2] - an[2]; y = p[:, 1] - an[1]; rim = np.interp(y, [-.07, .07], (.215, .185)); s = B.sd(p); d = smin(d, smax(s - .031, np.abs(z - rim + .012) - .016, .008), .004)
        for k, sl in ((.060, .55), (.125, .25)): d = smin(d, smax(s - .0275, np.abs(z - k - sl * y) - .013, .003), .002); d = smin(d, box(p, an + V3(.078, -.010, k - .005), (.012, .020, .018), .004), .002)
        cap = smax(fb(p) - .0055, p[:, 1] - tb[1] + .030 + .3 * np.abs(p[:, 0] - tb[0]), .003); cap = smax(cap, z0 + .038 - p[:, 2], .003); d = smin(d, cap, .001); lug = np.maximum(np.abs(((p[:, 1]) / .034) % 1 - .5) * .034 - .0065, p[:, 2] - z0 - .017); d = smax(d, -lug, .002); a = [V3(tb[0] + x, tb[1] - .046 - .25 * abs(x), z0 + .046 + .082 - 3.2 * x * x) for x in (-.05, 0, .05)]; return bolts(d, p, a, .0066)
    yield dict(name="boot", mat="shoes", fn=boots, box=bx, h=.0028, tris=1700, W=Wb, mirror=True, scale=1.0, lods=(1, .26, .085), chart=boot_chart(B, z0, .046))


PARTS = {"alien_a": zix, "alien_b": brugg}
