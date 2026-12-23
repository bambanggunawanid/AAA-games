"""What Vance and Nova wear on top of their suits: racing shoes, lace-up boots, gloves, knee and elbow sliders, harness webbing."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
import rider_lib as R, rider_gear as Gr, rider_skin as Sk, rider_cd_skin as Cs, rider_cd_paint as Cp, rider_head as Hd
from rider_gear import Kit, Canvas, ribbon
from rider_ef_suit import ss, rows, unit, BOOT_RINGS, BOOT_GAP
from rider_ef_head import fix, text_mask

SHAFT = (0.008, 0.180, 0.992, 0.332)
SHOE = {"rider_e": dict(k=1.015, wide=0.965), "rider_f": dict(k=1.030, wide=1.02)}


# ------------------------------------------------------------------------------------------------ shoes and boots
def build_shoes(who, P, names, lod):
    z, S = P.z, SHOE[who]; K = Kit(names); real = Gr.mm_to_foot; Gr.mm_to_foot = lambda Q, side, foot: real(np.asarray(Q, float) * (S["wide"], 1, 1), side, foot); nova = who == "rider_f"
    for s in "lr":
        foot = Gr.fit_foot(z["v"], z["W"], P.ix, s); foot["k"] *= S["k"]; foot["heel"] = (np.array(foot["heel"]) - np.array(foot["dir"]) * 0.0040 * (S["k"] - 1) / 0.03).tolist(); n0 = len(K.pieces)
        Gr.build_shoe(K, s, foot, Gr.leg_rings(z["v"], z["f"], z["W"], P.ix, s, (0.078, 0.095, 0.112)), nu=(44, 20, 10)[lod], nv=(8, 4, 2)[lod], detail=(2, 1, 0)[lod])
        if not nova: continue
        bow = [i for i in range(n0, len(K.pieces)) if K.pieces[i]["name"] == "lace"]; K.pieces = [p for i, p in enumerate(K.pieces) if i < n0 or p["name"] not in ("sock", "collar") and i not in bow[-4:]]
        rg = Gr.leg_rings(z["v"], z["f"], z["W"], P.ix, s, (0.086, 0.100, 0.118, 0.140, 0.162, 0.180)); d = np.array([*foot["dir"], 0.0]); m = 1.0 if s == "l" else -1.0; lat = np.array([-d[1], d[0], 0]); lat = lat if lat[0] * m > 0 else -lat; n = [36, 18, 9][lod]; a = np.linspace(0, 2 * math.pi, n, endpoint=False); rays = np.cos(a)[:, None] * d + np.sin(a)[:, None] * lat
        def ring(i, gap, dz=0.0):
            h, c, r = rg[i]; k = 1 / np.sqrt((rays[:, 0] / (r[0] + gap)) ** 2 + (rays[:, 1] / (r[1] + gap)) ** 2); return np.column_stack([c[0] + rays[:, 0] * k, c[1] + rays[:, 1] * k, np.full(n, h + dz)])
        fw = np.clip(np.cos(a), 0, 1)[:, None] ** 2 * d; G = [ring(0, 0.0135, -0.026) + fw * 0.012, ring(0, 0.0125, -0.004) + fw * 0.009, ring(1, 0.0118) + fw * 0.004, ring(2, 0.0108) + fw * 0.002, ring(3, 0.0104), ring(4, 0.0104), ring(5, 0.0108), ring(5, 0.0125, 0.007), ring(5, 0.0110, 0.0125), ring(5, 0.0070, 0.0115), ring(5, 0.0030, -0.004)]; q = list(range(11)) if lod == 0 else ([0, 2, 4, 6, 8, 10] if lod == 1 else [0, 3, 6, 8, 10]); G = np.stack([G[i] for i in q], 1); sv = np.array([0, 0.11, 0.21, 0.32, 0.46, 0.60, 0.74, 0.81, 0.87, 0.93, 1.0])[q]
        def w(Q): k = ss(0.080, 0.128, np.asarray(Q).reshape(-1, 3)[:, 2]); return {f"foot_{s}": 1 - k, f"calf_{s}": k}
        c = G.mean((0, 1)); p = K.grid("shaft", G, SHAFT, w(G), wrap=True, su=np.linspace(0, 1, n + 1), sv=sv); f = p["f"]; inner = np.zeros(G.shape[:2], bool); inner[:, -1] = True; out = G - np.array([c[0], c[1], 0]) * 1.0; out[..., 2] = 0; o = rows(out.reshape(-1, 3)); nn = R.face_normals(p["v"], f); outer = ~inner.reshape(-1)[f].any(1)
        if (nn[outer] * o[f[outer, 0]]).sum() < 0:
            for k in ("f", "uv", "st"): p[k] = p[k][:, ::-1]
        p["n"] = R.vertex_normals(p["v"], p["f"])
        if lod < 2:                                                # laces up the front of the shaft
            srf = R.Surface(p["v"], p["f"]); hs = np.linspace(0.088, 0.168, 6 if lod == 0 else 4); ln = [6, 3][lod]
            def pt(h, th): i = min(int(np.searchsorted([r[0] for r in rg], h)), len(rg) - 1); cc = rg[i][1]; ray = math.cos(th) * d + math.sin(th) * lat; q = np.array([cc[0], cc[1], h]) + ray * 0.075; t = srf.query(q[None]); b = srf.interp(srf.v, t[0], t[1])[0]; return np.array([*(b[:2]), h])
            for i in range(len(hs)):
                pairs = ((0.42, -0.42, hs[i], hs[min(i + 1, len(hs) - 1)], 0.0042), (-0.42, 0.42, hs[i], hs[min(i + 1, len(hs) - 1)], 0.0030)) if i < len(hs) - 1 else ((0.42, -0.42, hs[i], hs[i], 0.0036),)
                for t0, t1, h0, h1, lift in pairs:
                    t = np.linspace(0, 1, ln); Q = np.array([pt(h0 + (h1 - h0) * x, t0 + (t1 - t0) * x) for x in t]); nr = rows(Q - np.array([rg[2][1][0], rg[2][1][1], 0]) * (1, 1, 0) - Q * (0, 0, 1)); Q = Q + nr * (lift * np.sin(np.pi * np.clip(t, 0.06, 0.94)) ** 0.5)[:, None]; B = ribbon(Q, nr, 0.0062, 0.0012 if lod == 0 else 0); fix(K.grid("lace", B, Gr.SHOE_RECT["lace"], w(B)), np.repeat(nr, B.shape[1], 0))
            if lod == 0:                                           # a bow, ends tucked down
                b0 = pt(0.171, 0.0) + d * 0.004
                for sg in (1, -1):
                    for ln_, dr in ((0.030, -0.018), (0.040, -0.044)): t = np.linspace(0, 1, 6)[:, None]; Q = b0 + lat * sg * ln_ * t * (1 if dr > -0.03 else 0.6) + np.array([0, 0, 1.0]) * (dr * t ** 1.4 + 0.008 * np.sin(np.pi * t)) + d * (0.006 * np.sin(np.pi * t) - 0.013 * t ** 2); nr = np.tile(d + (0, 0, 0.4), (6, 1)); B = ribbon(Q, nr, 0.0060, 0.0012); fix(K.grid("lace", B, Gr.SHOE_RECT["lace"], w(B)), np.repeat(nr, B.shape[1], 0))
    Gr.mm_to_foot = real; return K


def paint_shoes(C, name, nova):
    real, kw = Cp._hook(C); Gr.paint_shoe(C, name); X = C.X; n1, n2, n3 = C.noise(1.6, 1), C.noise(7, 2, 2), C.noise(46, 3, 3); i = C.sel("wall"); lum = C.col[i].mean(1, keepdims=True) / 0.46; v = C.st[i, 1] / 0.9
    if nova:
        C.col[i] = np.clip(lum * np.array([0.150, 0.135, 0.122]), 0, 1); C.rough[i] = 0.82; lug = ss(0.42, 0.40, v) * ss(-0.1, 0.25, np.sin(C.st[i, 0] * 2 * np.pi * 46)); C.h[i] -= 0.0016 * lug; C.ao[i] *= 1 - 0.55 * lug; weld = np.exp(-((v - 0.80) / 0.03) ** 2); C.col[i] = C.col[i] * (1 - 0.8 * weld[:, None]) + 0.8 * weld[:, None] * np.array([0.60, 0.46, 0.26]) * (0.8 + 0.3 * np.sign(np.sin(C.st[i, 0] * 2 * np.pi * 130)))[:, None]
        k = C.sel("upper"); y = C.pos[k][:, 1]; cap = ss(0.226, 0.229, y); C.col[k] = np.clip(C.col[k].mean(1, keepdims=True) * np.array([1.04, 1.0, 0.95]) * 1.02, 0, 1); C.alpha[k] = 1; C.rough[k] = np.clip(C.rough[k] - 0.26, 0.42, 1) + 0.08 * n2[k]; C.h[k] += 0.0009 * cap - 0.0006 * np.exp(-((y - 0.2275) / 0.0010) ** 2) + 0.00010 * n1[k]; scuff = ss(0.45, 1.0, n3[k] + 0.4 * n2[k]) * (0.35 + 0.65 * ss(0.20, 0.28, y)); C.col[k] = C.col[k] * (1 - 0.30 * scuff[:, None]) + 0.30 * scuff[:, None]; C.alpha[k] *= 1 - 0.35 * scuff; C.rough[k] += 0.15 * scuff
        for r in (0.0035, 0.0065): st = np.exp(-((y - 0.2285 - r) / 0.0006) ** 2) * (np.sin(C.st[k, 0] * 2 * np.pi * 260) > -0.4); C.col[k] = C.col[k] * (1 - 0.6 * st[:, None]) + 0.6 * st[:, None] * np.array([0.72, 0.60, 0.42]); C.alpha[k] *= 1 - 0.6 * st
        k = C.sel("shaft"); u, v = C.st[k, 0], C.st[k, 1]; a = (u + 0.5) % 1 - 0.5; m = a * 0.36; z = v * 0.115; grain = X.noise3(np.c_[m, z, 0 * z], 0.0022, 61, 2); fold = X.noise3(np.c_[m * 0.5, z * 1.9 + 0.12 * np.abs(m), 0 * z], 0.016, 62, 2); base = 0.86 + 0.05 * n3[k] + 0.03 * grain; C.col[k] = base[:, None] * np.array([1.0, 0.97, 0.93]); C.alpha[k] = 1; C.rough[k] = 0.56 + 0.06 * n2[k]; C.h[k] = 0.00010 * grain + 0.0010 * fold * ss(0.60, 0.35, v); C.ao[k] = 1
        tongue = ss(0.0270, 0.0255, np.abs(m)) * ss(0.82, 0.80, v); C.h[k] -= 0.0020 * tongue; C.col[k] *= (1 - 0.28 * tongue)[:, None]; e = np.abs(np.abs(m) - 0.0265); C.ao[k] *= 1 - 0.5 * np.exp(-(e / 0.0020) ** 2) * tongue; hol = np.zeros(len(k))
        for h in np.linspace(0.088, 0.168, 6): d = np.hypot(np.abs(m) - 0.0335, z - (h - 0.060) * 0.92); on = ss(0.0046, 0.0040, d) * (1 - ss(0.0020, 0.0016, d)); C.col[k] = C.col[k] * (1 - on[:, None]) + on[:, None] * np.array([0.50, 0.44, 0.34]); C.metal[k] = np.maximum(C.metal[k], on * 0.9); C.alpha[k] *= 1 - on; C.rough[k] = C.rough[k] * (1 - on) + 0.4 * on; C.h[k] += 0.0008 * on
        pad = ss(0.795, 0.805, v); C.h[k] += 0.0008 * pad - 0.0010 * np.exp(-((v - 0.80) / 0.009) ** 2); C.col[k] = C.col[k] * (1 - pad[:, None]) + pad[:, None] * np.array([0.42, 0.33, 0.24]) * (1 + 0.06 * n2[k])[:, None]; C.alpha[k] *= 1 - pad; back = np.abs(np.abs(m) - 0.150)
        for e in (back, np.abs(np.abs(m) - 0.0405)):
            C.h[k] -= 0.0006 * np.exp(-(e / 0.0009) ** 2); st = np.exp(-((e - 0.0030) / 0.0006) ** 2) * (np.sin(z * 2 * np.pi / 0.0036) > -0.4) * (1 - pad); C.col[k] = C.col[k] * (1 - 0.6 * st[:, None]) + 0.6 * st[:, None] * np.array([0.72, 0.60, 0.42]); C.alpha[k] *= 1 - 0.6 * st; C.h[k] += 0.0002 * st
        scuff = ss(0.45, 1.0, n3[k] + 0.4 * n1[k]) * 0.3; C.col[k] = C.col[k] * (1 - scuff[:, None]) + scuff[:, None]; C.alpha[k] *= 1 - 0.4 * scuff; C.rough[k] += 0.2 * scuff; k = C.sel("lace"); C.col[k] = np.clip(np.array([0.62, 0.36, 0.14]) * (0.92 + 0.12 * n1[k])[:, None], 0, 1); C.alpha[k] = 0; C.rough[k] = 0.85
    else:
        C.col[i] = np.clip(lum * np.array([0.095, 0.093, 0.092]), 0, 1); on = ss(0.52, 0.55, v) * ss(0.66, 0.63, v); C.col[i] = C.col[i] * (1 - on[:, None]) + on[:, None] * np.array([0.84, 0.32, 0.10]); C.rough[i] = 0.70
        k = C.sel("upper", "tongue", "collar"); C.rough[k] = np.clip(C.rough[k] - 0.30, 0.36, 1); C.col[k] = np.clip(C.col[k].mean(1, keepdims=True) * np.array([1.0, 0.99, 0.97]) * 1.05, 0, 1); C.alpha[k] = 1; C.h[k] *= 0.8; k = C.sel("upper"); y, v = C.pos[k][:, 1], C.st[k, 1]; sw = (y - 0.075) - 0.13 * v; bar = ss(0.0006, -0.0006, np.abs(sw - 0.02) - 0.0085) + ss(0.0006, -0.0006, np.abs(sw - 0.045) - 0.0040); C.col[k] = C.col[k] * (1 - bar[:, None]) + bar[:, None] * np.array([0.90, 0.86, 0.77]); C.alpha[k] *= 1 - bar; C.h[k] += 0.0003 * bar; C.col[k] = np.clip(C.col[k], 0, 1)
        k = C.sel("lace"); C.col[k] = np.array([0.88, 0.85, 0.77]) * (0.94 + 0.1 * n1[k])[:, None]; C.alpha[k] = 0; k = C.sel("sock"); C.col[k] = 0.10; C.alpha[k] = 0
    C.col, C.metal = np.clip(C.col, 0, 1), np.clip(C.metal, 0, 1); return real(name, q_base=88, q_normal=85, q_orm=80, orm_size=512)


# ------------------------------------------------------------------------------------------------ sliders on the leathers
RS = (0.800, 0.110, 0.990, 0.300)


def build_sliders(S, P, names, lod):
    """Knee and elbow pucks, both sides, in the rest pose, on the finished surface of the suit."""
    K = Kit(names); srf = R.Surface(S.x, S.T); tr = cKDTree(S.x)
    for s, m in (("l", 1.0), ("r", -1.0)):
        h = lambda n: P.rig.head(f"{n}_{s}")
        for a, b, c, w, l, hgt, turn, off in (("thigh", "calf", "foot", 0.043, 0.064, 0.0165, 0.62, -0.012), ("upperarm", "lowerarm", "hand", 0.029, 0.042, 0.0105, 0.10, 0.020)):
            A, B, C_ = h(a), h(b), h(c); u1, u2 = unit(A - B), unit(C_ - B); fw = -unit(u1 + u2); up = unit(u1 - u2); up = unit(up - fw * (up @ fw)); sd = np.cross(up, fw); sd = sd if sd[0] * m > 0 else -sd; nr = unit(fw + sd * turn); ex = unit(np.cross(up, nr)); ex = ex if ex[0] * m > 0 else -ex; o = B - up * off; n = [24, 12, 6][lod]; t = np.linspace(0, 2 * math.pi, n, endpoint=False); e = 2 / 2.8; cx, cy = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e
            prof = [(1.0, -0.004), (1.0, hgt * 0.55), (0.95, hgt * 0.62), (0.90, hgt * 0.62), (0.88, hgt * 0.95), (0.80, hgt * 1.08), (0.45, hgt * 1.22)] if lod == 0 else ([(1.0, -0.004), (0.96, hgt * 0.60), (0.86, hgt), (0.45, hgt * 1.2)] if lod == 1 else [(1.0, -0.003), (0.80, hgt * 1.1)]); far = lambda q: (srf.signed(q + nr * 0.12)[0] - o) @ nr
            def base(q):                                            # height of the suit along nr below the points
                x = q.copy()
                for _ in range(4): cp, nn, d = srf.signed(x); x = x + nr * (((cp - x) * nn).sum(1) / np.clip(nn @ nr, 0.35, 1))[:, None]
                return (x - o) @ nr
            top = (srf.signed((o + nr * 0.15)[None])[0][0] - o) @ nr; rws = []; stt = []
            for r, lift in prof: q = o + ex * (cx * r * w)[:, None] + up * (cy * r * l)[:, None] + nr * top; zz = np.clip(base(q), top - 0.034, top + 0.01); zz = np.convolve(np.r_[zz[-2:], zz, zz[:2]], np.ones(5) / 5, "valid"); zz = zz * r + top * (1 - r) if r < 0.96 else zz; rws.append(o + (q - o) - nr * top + nr * (zz + lift)[:, None]); stt.append(np.stack([cx * r, cy * r], 1) / 2.06 + 0.5)
            cen = rws[-1].mean(0) + nr * 0.0010; V = np.vstack(rws + [cen[None]]); st = np.vstack(stt + [[[0.5, 0.5]]]); F = []; k = len(rws)
            for j in range(k - 1):
                for i in range(n): p, q = i, (i + 1) % n; F += [(j * n + p, j * n + q, j * n + n + q), (j * n + p, j * n + n + q, j * n + n + p)]
            F += [((k - 1) * n + i, (k - 1) * n + (i + 1) % n, k * n) for i in range(n)]; F = np.array(F); F = F if (R.face_normals(V, F) @ nr).sum() > 0 else F[:, ::-1]; W = S.W[tr.query(rws[0])[1]].mean(0); W = np.tile(W / W.sum(), (len(V), 1)); c4 = np.array(RS); K.add("slider", V, F, c4[:2] + st[F] * (c4[2:] - c4[:2]), W, st=st[F])
    return K


def paint_gloves(C, name, P, fr, nova):
    real, kw = Cp._hook(C); Sk.paint_gloves(C, name, P, fr); X = C.X; n1, n2, n3 = C.noise(1.6, 1), C.noise(7, 2, 2), C.noise(46, 3, 3); i = C.sel("hand", "binding"); lum = C.col[i].mean(1, keepdims=True)
    if nova:                                                       # tan leather, orange wrist strap
        C.col[i] = np.clip(lum * np.array([3.0, 2.05, 1.25]) * 0.92, 0, 1) * (1 + 0.12 * n3[i])[:, None]; C.rough[i] = np.clip(C.rough[i] - 0.14, 0.4, 1); k = C.sel("strap"); C.col[k] = np.clip(C.col[k].mean(1, keepdims=True) * np.array([1.4, 1.2, 1.0]), 0, 1); k = C.sel("palm"); C.col[k] = np.clip(C.col[k].mean(1, keepdims=True) * np.array([0.42, 0.40, 0.38]), 0, 1); k = C.sel("palm_side"); C.col[k] = np.array([0.12, 0.115, 0.11])
        webbing(C, n1, n2)
    else:                                                          # navy backs with a cream blade, black palms
        k = C.sel("hand"); q = C.pos[k] - fr["w"]; a, b, c = q @ fr["lon"], q @ fr["lat"], q @ fr["back"]; Lk = np.linalg.norm(fr["m1"] - fr["w"]); top = ss(-0.004, 0.004, c + 0.004); l = C.col[k].mean(1, keepdims=True); C.col[k] = C.col[k] * (1 - top[:, None]) + top[:, None] * np.clip(l * np.array([0.62, 0.86, 1.65]), 0, 1); bl = ss(0.0008, -0.0008, np.abs(b + 0.016 - 0.12 * a) - 0.0065) * top * ss(0.0, 0.004, a) * ss(Lk * 0.66, Lk * 0.63, a); C.col[k] = C.col[k] * (1 - bl[:, None]) + bl[:, None] * np.array([0.88, 0.85, 0.77]); C.h[k] += 0.0004 * bl; k = C.sel("palm", "tip", "palm_side", "tip_side"); C.col[k] = np.clip(C.col[k].mean(1, keepdims=True) * np.array([0.40, 0.40, 0.42]), 0, 1)
        k = C.sel("slider"); s = (C.st[k] - 0.5) * 2.06; x, y = s[:, 0], s[:, 1]; r = (np.abs(x) ** 2.8 + np.abs(y) ** 2.8) ** (1 / 2.8); face = ss(0.90, 0.885, r); org = np.array([0.86, 0.33, 0.10]); C.col[k] = np.array([0.075, 0.075, 0.08]) * (1 - face[:, None]) + face[:, None] * org * (1 + 0.05 * n3[k])[:, None]; g = ss(-0.1, 0.55, X.noise3(np.c_[x * 9 + y, y * 0.9 - 0.2 * x, 0 * x], 0.55, 71, 3)) * ss(0.86, 0.45, np.hypot(x * 0.9 - 0.1, y * 0.85 + 0.1)) ; C.col[k] = C.col[k] * (1 - 0.55 * g[:, None]) + 0.55 * g[:, None] * np.array([0.72, 0.60, 0.50]); C.rough[k] = 0.42 + 0.35 * g; C.h[k] -= 0.0003 * g; C.ao[k] = 1 - 0.5 * np.exp(-((r - 0.90) / 0.025) ** 2) - 0.3 * ss(0.96, 1.0, r)
        for yy in (-0.62, 0.62): d = np.hypot(x, y - yy); on = ss(0.075, 0.062, d); C.col[k] = C.col[k] * (1 - 0.75 * on[:, None]); C.h[k] -= 0.0014 * on; C.ao[k] *= 1 - 0.4 * on
    C.col, C.metal = np.clip(C.col, 0, 1), np.clip(C.metal, 0, 1); return real(name, tint=False, q_base=88, q_normal=85, q_orm=80, orm_size=512)


# ------------------------------------------------------------------------------------------------ harness
RW = dict(web=(0.004, 0.775, 0.740, 0.830), belt=(0.004, 0.850, 0.740, 0.930), qr=(0.752, 0.752, 0.996, 0.996), bar=(0.752, 0.560, 0.996, 0.740))


def build_web(S, P, names, lod, H):
    """Shoulder straps, chest strap, belt, round quick release: follow the overall and share its weights."""
    K = Kit(names); F = S.F; srf = R.Surface(S.x, S.T); trunk = (S.arm < 0.45) & (S.leg < 0.5); front = trunk & (np.abs(S.c["phi"]) < 1.75); back = trunk & (np.abs(S.c["phi"]) > 1.4); ti = np.where(trunk)[0]; T2 = cKDTree(S.x[ti]); zn, zw = F.neck[2], F.waist
    def lay(pts):
        """A-pose points (x, z, side: -1 front, 1 back) -> rest pose points on the cloth."""
        out = []
        for x, z, sd in pts: m = np.where(front if sd < 0 else back)[0]; out.append(S.x[m[np.argmin((S.p[m, 0] - x) ** 2 + (S.p[m, 2] - z) ** 2)]])
        return np.array(out)
    def band(name, path, width, n, lift, rect, it=60, closed=False):
        q, nr = Hd.taut(H, path[0], path[-1], via=path[1:-1], n=[n, n // 2, max(n // 4, 4)][lod], gap=lift, it=[it, it // 3, it // 8][lod], skin=srf); W = S.W[ti[T2.query(q)[1]]]; W = R.smooth(W, np.stack([np.arange(len(W) - 1), np.arange(1, len(W))], 1), 3, 0.5); t = rows(np.gradient(q, axis=0)); nr = rows(nr - t * (nr * t).sum(1, keepdims=True))
        if closed: q[-1], nr[-1], W[-1] = q[0], nr[0], W[0]
        G = ribbon(q, nr, width, 0.0030 if lod < 2 else 0); fix(K.grid(name, G, rect, np.repeat(W, G.shape[1], 0), sv=[0, 0.05, 0.95, 1] if G.shape[1] == 4 else None), np.repeat(nr, G.shape[1], 0)); return q, nr, W
    def box(o, nr, t, w, l, h, W, rect="bar"):
        if lod == 2: return
        nr = unit(nr); t = unit(t - nr * (t @ nr)); B = Hd.box_shape(o, np.cross(nr, t), t, nr, w, l, h, n=16 if lod == 0 else 8); WW = np.tile(W, (B.shape[0] * B.shape[1], 1)); fix(K.grid(rect, B, RW[rect], WW, wrap=True), (B - o).reshape(-1, 3)); K.pieces[-1]["st"] = K.pieces[-1]["st"] * 0 + 0.02; K.pieces[-1]["uv"] = np.array(RW[rect][:2]) + 0.01 + 0 * K.pieces[-1]["uv"]; pl = np.stack([(B.reshape(-1, 3) - o) @ np.cross(nr, t) / (w * 1.04), (B.reshape(-1, 3) - o) @ t / (l * 1.04)], 1) + 0.5; p = K.pieces[-1]; p["st"] = pl[p["f"]]; r = np.array(RW[rect]); p["uv"] = r[:2] + p["st"] * (r[2:] - r[:2]); q = B[:, -1]; K.fan(rect, q, q.mean(0), RW[rect], np.tile(W, (len(q) + 1, 1)), plane=(o, np.cross(nr, t), t, 1)); p = K.pieces[-1]; v = p["v"]; pl = np.stack([(v - o) @ np.cross(nr, t) / (w * 1.04), (v - o) @ t / (l * 1.04)], 1) + 0.5; p["st"] = pl[p["f"]]; p["uv"] = r[:2] + p["st"] * (r[2:] - r[:2]); fix(p, np.repeat(nr[None], len(v), 0))
    sh = lambda s: [(0.030 * s, zw + 0.055, -1), (0.045 * s, zw + 0.16, -1), (0.052 * s, zn - 0.17, -1), (0.058 * s, zn - 0.080, -1), (0.068 * s, zn - 0.028, -1), (0.074 * s, zn - 0.030, 1), (0.084 * s, zn - 0.10, 1), (0.092 * s, zn - 0.21, 1), (0.084 * s, zw + 0.10, 1), (0.070 * s, zw + 0.012, 1)]
    keep = []
    for s in (1, -1): q, nr, W = band("web", lay(sh(s)), 0.038, 44, 0.0028, RW["web"]); keep.append((q, nr, W))
    q, nr, W = band("web", lay([(0.052, zn - 0.205, -1), (0.02, zn - 0.212, -1), (-0.02, zn - 0.212, -1), (-0.052, zn - 0.205, -1)]), 0.026, 14, 0.0050, RW["web"], it=30); m = len(q) // 2; box(q[m] + nr[m] * 0.001, nr[m], q[m + 1] - q[m - 1], 0.034, 0.044, 0.0075, W[m])
    for q, nr, W in keep: k = int(len(q) * 0.21); box(q[k], nr[k], q[k + 1] - q[k - 1], 0.048, 0.030, 0.0065, W[k])
    ph = np.linspace(-math.pi, math.pi, 41); m = np.where(trunk & (np.abs(S.p[:, 2] - S.zw) < 0.010))[0]; q = np.array([S.x[m[np.argmin(np.abs(np.angle(np.exp(1j * (S.c["phi"][m] - a)))))]] for a in ph]); q[-1] = q[0]; e = np.stack([np.arange(40), np.arange(1, 41)], 1); sm = q[:-1].copy()
    for _ in range(6): sm = 0.5 * sm + 0.25 * (np.roll(sm, 1, 0) + np.roll(sm, -1, 0))
    q = np.vstack([sm, sm[:1]]); W = S.W[ti[T2.query(q)[1]]]; ws = W[:-1].copy()
    for _ in range(4): ws = 0.5 * ws + 0.25 * (np.roll(ws, 1, 0) + np.roll(ws, -1, 0))
    W = np.vstack([ws, ws[:1]]); c = q[:-1].mean(0); axb = unit(np.linalg.svd(q[:-1] - c)[2][2]); axb = axb if axb[2] > 0 else -axb; nr = rows(q - c - np.outer((q - c) @ axb, axb)); cp, nn, d = srf.signed(q); lift = np.clip(0.0052 - d, 0, 0.02); lift = np.maximum(lift, np.roll(lift, 1)); q = q + nr * lift[:, None]; st = [1, 2, 4][lod]; q, nr, W = q[::st], nr[::st], W[::st]; hw = 0.022
    G = np.stack([q + axb * a + nr * b for a, b in (((-hw, -0.004), (-hw * 0.94, 0.0), (hw * 0.94, 0.0), (hw, -0.004)) if lod < 2 else ((-hw, 0.0), (hw, 0.0)))], 1); fix(K.grid("belt", G, RW["belt"], np.repeat(W, G.shape[1], 0), sv=[0, 0.05, 0.95, 1] if G.shape[1] == 4 else None), np.repeat(nr, G.shape[1], 0))
    k = len(q) // 2; o, n = q[k] + nr[k] * 0.001, nr[k]; ex = unit(np.cross(axb, n)); kk = [28, 14, 8][lod]; t = np.linspace(0, 2 * math.pi, kk, endpoint=False); prof = [(1.0, -0.004), (1.0, 0.0065), (0.95, 0.0085), (0.72, 0.0085), (0.68, 0.0125), (0.30, 0.0140)] if lod == 0 else [(1.0, -0.003), (0.95, 0.008), (0.68, 0.0125)]; rad = 0.0310; B = np.stack([o + rad * r * (np.cos(t)[:, None] * ex + np.sin(t)[:, None] * axb) + n * h for r, h in prof], 1); r = np.array(RW["qr"]); p = K.grid("qr", B, RW["qr"], np.tile(W[k], (B.shape[0] * B.shape[1], 1)), wrap=True); fix(p, (B - o + n * 0.01).reshape(-1, 3)); K.fan("qr", B[:, -1], B[:, -1].mean(0), RW["qr"], np.tile(W[k], (kk + 1, 1)), plane=(o, ex, axb, 1)); fix(K.pieces[-1], np.repeat(n[None], kk + 1, 0))
    for p in K.pieces[-2:]: v = p["v"]; pl = np.stack([(v - o) @ ex, (v - o) @ axb], 1) / (rad * 2.04) + 0.5; p["st"] = pl[p["f"]]; p["uv"] = r[:2] + p["st"] * (r[2:] - r[:2])
    return K


def webbing(C, n1, n2):
    X = C.X
    for nm, reps, wd in (("web", 150, 0.038), ("belt", 130, 0.044)):
        k = C.sel(nm)
        if not len(k): continue
        u, v = C.st[k, 0], C.st[k, 1]; web = np.sin(u * 2 * np.pi * reps) * np.sin(v * 2 * np.pi * 9 + (np.floor(u * reps * 2) % 2) * np.pi); base = np.array([0.215, 0.225, 0.185]) if nm == "web" else np.array([0.185, 0.165, 0.140]); C.col[k] = base * (1 + 0.16 * web + 0.12 * n2[k])[:, None]; C.h[k] += 0.00018 * web; C.rough[k] = 0.80; e = np.minimum(v, 1 - v) * wd; line = ss(0.0012, 0.0004, np.abs(e - 0.0062)); C.col[k] = C.col[k] * (1 - 0.7 * line[:, None]) + 0.7 * line[:, None] * np.array([0.80, 0.72, 0.52]); C.ao[k] = 0.60 + 0.40 * ss(0, 0.003, e); worn = ss(0.0022, 0.0, e) * ss(-0.2, 0.6, n1[k]); C.col[k] = C.col[k] * (1 - 0.35 * worn[:, None]) + 0.35 * worn[:, None] * np.array([0.6, 0.57, 0.5])
    k = C.sel("bar")
    if len(k): x, y = (C.st[k, 0] - 0.5) * 2, (C.st[k, 1] - 0.5) * 2; e = np.maximum(np.abs(x), np.abs(y)); slot = ss(0.02, -0.02, np.maximum(np.abs(x) - 0.62, np.abs(np.abs(y) - 0.34) - 0.13)); C.col[k] = np.array([0.55, 0.55, 0.54]) * (1 + 0.10 * n2[k])[:, None] * (1 - 0.82 * slot[:, None]); C.metal[k] = 0.9 * (1 - slot); C.rough[k] = 0.36 + 0.10 * n1[k] + 0.3 * slot; C.h[k] -= 0.0012 * slot; C.ao[k] = 1 - 0.5 * slot
    k = C.sel("qr")
    if len(k):
        x, y = (C.st[k, 0] - 0.5) * 2.04, (C.st[k, 1] - 0.5) * 2.04; r, a = np.hypot(x, y), np.arctan2(y, x); red = ss(0.70, 0.66, r); C.col[k] = np.array([0.50, 0.50, 0.50]) * (1 + 0.10 * n2[k])[:, None] * (1 - red[:, None]) + red[:, None] * np.array([0.72, 0.17, 0.09]) * (1 + 0.06 * n2[k])[:, None]; C.metal[k] = 0.9 * (1 - red); C.rough[k] = 0.36 * (1 - red) + 0.48 * red; C.h[k] += 0.0004 * ss(0.3, 0.6, np.cos(a * 24)) * ss(0.80, 0.84, r); bar = ss(0.02, -0.02, np.maximum(np.abs(y) - 0.10, np.abs(x) - 0.44)); C.col[k] = C.col[k] * (1 - bar[:, None]) + bar[:, None] * np.array([0.90, 0.87, 0.80]); chip = ss(0.62, 0.70, r) * ss(0.70, 0.66, r) * ss(0.2, 0.5, n1[k]); C.col[k] = C.col[k] * (1 - chip[:, None]) + chip[:, None] * np.array([0.6, 0.6, 0.6]); C.ao[k] = 1 - 0.45 * np.exp(-((r - 0.70) / 0.03) ** 2)
