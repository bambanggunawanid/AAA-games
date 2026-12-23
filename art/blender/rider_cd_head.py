"""Heads of Otto and Pip: a half shell and a round skate helmet with stickers, a full beard, short twists."""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import rider_lib as R, rider_head as Hd, rider_skin as Sk, rider_tex as X
from rider_gear import Canvas, periodic
from rider_cd_skin import unit, smoothstep

STYLE = {
    # lowest edge of the shell above the eyes at 13 angles from the front (-90) to the back (90); room round the skull; vents
    "half": dict(rim=[0.050, 0.047, 0.043, 0.040, 0.034, 0.026, 0.022], fit=0.0240, vents=[(0.046, -0.060, 0.034, 0.0085, 5), (0.048, 0.004, 0.036, 0.0085, 0), (0.046, 0.068, 0.034, 0.0085, -5)]),
    "round": dict(rim=[0.041, 0.036, 0.025, 0.020, 0.008, -0.020, -0.034], fit=0.0275, vents=[(0.033, -0.104, 0.0235, 0.0200, 0), (0.036, -0.030, 0.0235, 0.0200, 0), (0.036, 0.046, 0.0235, 0.0200, 0), (0.033, 0.120, 0.0235, 0.0200, 0), (0.098, -0.070, 0.0215, 0.0185, 0), (0.100, 0.006, 0.0215, 0.0185, 0), (0.096, 0.080, 0.0215, 0.0185, 0)]),
}


def use(style):
    """rider_head builds its shell with this rim and these vents from now on."""
    P = STYLE[style]; Base = Hd.Shell if not hasattr(Hd, "_Shell") else Hd._Shell; Hd._Shell = Base; Hd.VENTS = P["vents"]
    class Shell(Base):
        def __init__(self, H, fit=P["fit"]):
            super().__init__(H, fit); e = H.eye[2]; k = H.sx / 0.0756; zr = [e + q * k for q in P["rim"]]; deg = [-90, -50, -18, 8, 34, 60, 90]; D = np.r_[deg, [180 - x for x in deg[-2:0:-1]]]; Z = np.r_[zr, zr[-2:0:-1]]; f = periodic((D + 90) / 360, Z); self.zrim = lambda t: f(((np.degrees(t) + 90) / 360) % 1.0)
            zt = self.zrim(self.th); self.arim = np.array([np.interp(-zt[i], -self.P[i, :, 2], self.arc[i]) for i in range(361)])
    Hd.Shell = Shell


# ------------------------------------------------------------------------------------------------ stickers
def _canvas(w, h, bg): im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)


def sticker(kind):
    """RGBA artwork with a white cut line, 0..1 float."""
    if kind == "ball":                                                 # a wrecking ball that grins
        im, d = _canvas(520, 520, None); d.ellipse((8, 8, 512, 512), fill=(240, 232, 214, 255)); d.ellipse((26, 26, 494, 494), fill=(240, 181, 47, 255))
        for k in range(12): a = k * math.pi / 6; d.polygon([(260 + 236 * math.cos(a - 0.10), 260 + 236 * math.sin(a - 0.10)), (260 + 236 * math.cos(a + 0.10), 260 + 236 * math.sin(a + 0.10)), (260, 260)], fill=(222, 128, 40, 255))
        for k in range(4): d.ellipse((242, 34 + 32 * k, 278, 76 + 32 * k), outline=(42, 38, 36, 255), width=11)
        d.ellipse((128, 150, 392, 414), fill=(42, 38, 36, 255)); d.pieslice((160, 180, 260, 280), 180, 262, fill=(96, 90, 86, 255)); d.ellipse((186, 232, 232, 286), fill=(240, 232, 214, 255)); d.ellipse((288, 232, 334, 286), fill=(240, 232, 214, 255)); d.ellipse((206, 250, 228, 276), fill=(42, 38, 36, 255)); d.ellipse((292, 250, 314, 276), fill=(42, 38, 36, 255)); d.chord((186, 270, 334, 382), 12, 168, fill=(240, 232, 214, 255))
        for x in (222, 260, 298): d.line((x, 334, x, 384), fill=(42, 38, 36, 255), width=6)
        d.text((260, 448), "BIG OTTO", font=X.font(62, "Black"), fill=(42, 38, 36, 255), anchor="mm")
    elif kind == "strip":
        im, d = _canvas(700, 150, None); d.rounded_rectangle((4, 4, 696, 146), 26, fill=(238, 230, 212, 255)); d.rounded_rectangle((16, 16, 684, 134), 18, fill=(176, 52, 36, 255)); X.spaced_text(d, (350, 76), "NO BRAKES CLUB", X.font(66, "Black"), (240, 228, 200, 255), 5)
    elif kind == "bolt":
        im, d = _canvas(400, 400, None); p = [(236, 14), (92, 224), (180, 226), (134, 386), (318, 156), (222, 158), (292, 22)]; d.line(p + [p[0], p[1]], fill=(242, 236, 222, 255), width=34, joint="curve"); d.polygon(p, fill=(238, 96, 62, 255))
    elif kind == "sun":
        im, d = _canvas(440, 440, None); d.ellipse((6, 6, 434, 434), fill=(242, 236, 222, 255)); d.ellipse((22, 22, 418, 418), fill=(46, 58, 92, 255)); d.pieslice((92, 110, 348, 366), 180, 360, fill=(246, 178, 60, 255))
        for k in range(7): a = math.pi * (1 + k / 6); d.line((220 + 146 * math.cos(a), 238 + 146 * math.sin(a), 220 + 184 * math.cos(a), 238 + 184 * math.sin(a)), fill=(246, 178, 60, 255), width=13)
        d.polygon([(206, 246), (234, 246), (318, 382), (122, 382)], fill=(242, 236, 222, 255)); d.polygon([(217, 262), (223, 262), (232, 382), (208, 382)], fill=(46, 58, 92, 255))
    else:
        im, d = _canvas(560, 250, None); d.rounded_rectangle((4, 4, 556, 246), 54, fill=(242, 236, 222, 255)); d.rounded_rectangle((20, 20, 540, 230), 42, fill=(238, 118, 104, 255)); X.spaced_text(d, (280, 128), "PIP", X.font(190, "Black"), (250, 244, 230, 255), 14)
    return np.asarray(im, np.float32) / 255


def paint_helmet(C: Canvas, name, S, style):
    """Hardware as on the other helmets; the shell gets its own colours, stickers and wear."""
    real = C.save; C.save = lambda *a, **k: None; Hd.paint_helmet(C, name, S, style="plain"); C.save = real; ss = X.smoothstep; i = C.sel("shell"); x, y = C.st[i, 0], C.st[i, 1]; n1, n2, n3 = C.noise(1.6, 1), C.noise(9, 2, 3), C.noise(70, 3, 3); th = np.arctan2(y, x); edge = np.interp(th, S.th, S.arim) - np.hypot(x, y); q = np.stack([x, y], 1).astype(np.float64); matt = style == "half"
    C.h[i] = 0.00003 * C.noise(5.5, 9, 2)[i] if not matt else 0.00006 * C.noise(3.0, 9, 2)[i]; C.col[i] = (0.93 + 0.02 * n3[i])[:, None]; C.rough[i] = (0.62 if matt else 0.20) + 0.05 * n3[i] + 0.03 * n2[i]; C.alpha[i] = 1; C.ao[i] = 1
    def lay(c, m, hgt=0.00012, r=0.35): C.col[i] = C.col[i] * (1 - m[:, None]) + np.asarray(c, float) * m[:, None]; C.alpha[i] *= 1 - m; C.h[i] += hgt * m; C.rough[i] = C.rough[i] * (1 - m) + r * m
    if not matt:                                                       # chequered band above the rim
        s = th * 0.125; b = ss(0.0125, 0.0131, edge) * ss(0.0275, 0.0269, edge); ck = (np.floor((edge - 0.0128) / 0.0072) + np.floor(s / 0.0082)) % 2; lay(np.where(ck[:, None] > 0.5, [0.94, 0.91, 0.84], [0.165, 0.19, 0.27]), b, 0.00004)
    else:                                                              # two worn pinstripes along the middle
        for o in (0.0085,): m = ss(0.0014, 0.0009, np.abs(np.abs(x) - o)) * ss(0.012, 0.016, edge) * (0.35 + 0.65 * ss(-0.35, 0.0, n2[i] + n3[i])); lay([0.86, 0.62, 0.26], m, 0.00003, 0.5)
    put = [("ball", 0.0, 0.122, 0.078, 180), ("strip", 0.122, -0.028, 0.082, 90)] if matt else [("sun", 0.0, 0.083, 0.052, 172), ("bolt", 0.068, 0.092, 0.044, 200), ("pip", -0.103, 0.046, 0.058, 262), ("bolt", -0.070, -0.075, 0.034, -40)]
    for kind, cx, cy, w, ang in put:                                   # ang: where the top of the sticker points, 180 = to the crown from the back
        im = sticker(kind); a = math.radians(ang); up = np.array([math.sin(a), math.cos(a)]); rt = np.array([up[1], -up[0]]); d = q - (cx, cy); u, v = (d @ rt) / w * im.shape[1], -(d @ up) / w * im.shape[1]; k = (np.abs(u) < im.shape[1] / 2) & (np.abs(v) < im.shape[0] / 2); s = np.zeros((len(i), 4), np.float32); s[k] = X.sample_image(im, u[k] + im.shape[1] / 2, v[k] + im.shape[0] / 2); wear = 1 - 0.65 * ss(0.45, 0.8, n2[i] * 0.6 + n3[i] * 0.7) * (0.4 + 0.6 * (n1[i] > 0)); lay(s[:, :3] / np.maximum(s[:, 3:], 1e-3), s[:, 3] * wear, 0.00012, 0.38)
    from rider_cut import poly_dist
    for vx, vy, l, w, t in Hd.VENTS:
        for s in (1, -1):
            o = Hd.capsule(s * vx, vy, l, w, s * t, 48); m = np.where((np.abs(x - s * vx) < l) & (np.abs(y - vy) < l))[0]; d, _, z = poly_dist(q[m], np.vstack([o, o[:1]])); d = d * -z; inn = ss(0.0006, -0.0002, d); k = np.zeros(len(i)); k[m] = inn; lay([0.045, 0.045, 0.048], k, 0, 0.9); C.ao[i[m]] *= 1 - 0.75 * inn - 0.12 * np.exp(-(np.clip(d, 0, 1) / 0.003)); C.h[i[m]] -= 0.0007 * np.exp(-(np.clip(d, 0, 1) / 0.0020) ** 2) + 0.002 * inn
    rng = np.random.default_rng(14 if matt else 24); scr = np.zeros(len(i), np.float32)
    for _ in range(150 if matt else 90):
        c = rng.normal(0, 1, 2) * (0.080, 0.090) + (0, 0.02); a = rng.normal(1.45, 0.35); L = 0.004 + 0.028 * rng.random() ** 2.2; e = np.array([math.cos(a), math.sin(a)]) * L / 2; m = np.where((np.abs(q - c) < L).all(1))[0]
        if len(m): d, sa, _ = poly_dist(q[m], np.array([c - e, c + e])); scr[m] = np.maximum(scr[m], np.exp(-(d / rng.uniform(0.00018, 0.0004)) ** 2) * np.sin(np.pi * np.clip(sa / L, 0.03, 0.97)) ** 0.7 * rng.uniform(0.25, 0.9) * (0.4 + 0.6 * (n1[i[m]] > -0.25)))
    C.h[i] -= 0.00007 * scr; C.rough[i] += 0.20 * scr; C.col[i] = C.col[i] * (1 - 0.40 * scr[:, None]) + 0.40 * scr[:, None] * np.array([0.72, 0.70, 0.66]); C.alpha[i] *= 1 - 0.40 * scr; dust = np.exp(-edge / 0.014) * (0.55 + 0.45 * n2[i]) * 0.35 + 0.14 * ss(0.1, 0.8, n3[i]); C.rough[i] += 0.22 * dust; C.col[i] *= (1 - 0.15 * dust)[:, None]; C.ao[i] *= 1 - 0.40 * np.exp(-edge / 0.0028)
    C.col = np.clip(C.col, 0, 1); return real(name, q_base=90, q_normal=88, q_orm=82, orm_size=512)


# ------------------------------------------------------------------------------------------------ hair
def lock(kit, path, nrm, width, lod, rng, W, taper=(1.0, 0.95, 0.70), curl=0.0):
    """One card of hair along a path (n, 3) with normals."""
    s = np.linspace(0, 1, len(path)); t = np.gradient(path, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); side = np.cross(t, nrm); side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9); wd = width * np.interp(s, [0, 0.6, 1], taper) / 2; cols = 2; u = np.linspace(-1, 1, cols); G = path[:, None] + side[:, None] * (wd[:, None] * u)[..., None] - nrm[:, None] * (0.10 * width * u ** 2)[None, :, None]; N = nrm[:, None] + side[:, None] * (0.6 * u)[None, :, None]; N = N / np.linalg.norm(N, axis=2, keepdims=True); r = Hd.lock_rect(int(rng.integers(Hd.HAIR_N))); r = (r[2], r[3], r[0], r[1]) if rng.random() < 0.5 else (r[0], r[3], r[2], r[1]); G, N = np.swapaxes(G, 0, 1), np.swapaxes(N, 0, 1); p = kit.grid("lock", G, r, W, n=N)
    if (R.face_normals(p["v"], p["f"]) * p["n"][p["f"][:, 0]]).sum() < 0:
        for q in ("f", "uv", "st"): p[q] = p[q][:, ::-1]


def beard(kit, P, H, lod, seed=5):
    """Full beard: a shell grown out of the lower face, covered with locks; moustache over the upper lip."""
    rng = np.random.default_rng(seed); v0, e = P.v0, H.eye[2]; hs = H.sx / 0.0756; x, y, z = np.abs(v0[:, 0]), v0[:, 1], v0[:, 2]; hd = P.group("head") + P.group("neck_01") > 0.5; f = P.f; uv = H.uv; mh = Sk.mouth_half(P); yf = H.y0
    line = np.interp((y - yf) / hs, [-0.01, 0.012, 0.035, 0.060, 0.090], [e - 0.050 * hs, e - 0.056 * hs, e - 0.046 * hs, e - 0.020 * hs, e + 0.004 * hs]); m = smoothstep(0.006, -0.010, z - line) * smoothstep(e - 0.170 * hs, e - 0.140 * hs, z + 0.45 * (y - H.chin[1])) * smoothstep(H.ear_lo[1] + 0.012, H.ear_lo[1] - 0.010, y)
    face = uv[:, 0] > 0.60; k = x / mh; nose = z > e - 0.058 * hs; lipu = 0.9090 - 0.0146 * np.clip(1 - np.clip(k, 0, 1) ** 2.6, 0, 1) ** 0.8; lipl = 0.9090 + 0.0128 * np.clip(1 - np.clip(k, 0, 1) ** 2.2, 0, 1) ** 0.72; lip = face & (k < 1.02) & (uv[:, 0] > lipu - 0.0010) & (uv[:, 0] < lipl + 0.0012) & (np.abs(uv[:, 1] - 0.483) < 0.05); mu = face * smoothstep(1.55, 1.20, k) * smoothstep(0.036, 0.024, lipu - uv[:, 0]) * (uv[:, 0] < 0.9090) * (np.abs(uv[:, 1] - 0.483) < 0.05); m = np.maximum(m, mu) * hd; m[lip] = 0; m[(y < yf + 0.010) & (z > e - 0.050 * hs)] = 0; m = R.smooth(m, P.e, 1, 0.5); m[lip] = 0
    chin = np.exp(-(x / 0.050) ** 2) * smoothstep(e - 0.080 * hs, e - 0.118 * hs, z) * smoothstep(yf + 0.075, yf + 0.030, y); th = m * (0.0085 + 0.0035 * smoothstep(e - 0.05 * hs, e - 0.10 * hs, z) + 0.020 * chin + 0.002 * mu); th = np.maximum(R.smooth(th, P.e, 3, 0.5), 0) * (m > 0.02) - 0.0012 * (m <= 0.10); n = R.smooth(R.vertex_normals(v0, f), P.e, 4, 0.5); n /= np.linalg.norm(n, axis=1, keepdims=True); d = n + np.array([0, -0.25, -0.75]) * (chin * 0.9)[:, None]; d /= np.linalg.norm(d, axis=1, keepdims=True); g = v0 + d * th[:, None]
    fk = f[(m[f] > 0.03).any(1) & hd[f].all(1) & ~lip[f].any(1)]; v, F, used = R.compact(g, fk); v = R.smooth(v, R.edges_of(F), 1, 0.4); T = R.tri_of(F); nn = R.vertex_normals(v, F); c0 = np.array([0, yf + 0.095, 0]); a = np.arctan2(v[:, 0], -(v[:, 1] - c0[1])); w = z[used] * 1.0 + 0.55 * np.clip(v[:, 1] - yf - 0.02, 0, 1) * smoothstep(e - 0.10 * hs, e - 0.13 * hs, z[used]); w = (w - w.min()) / (w.max() - w.min()); r = Hd.HAIR_CAP; q = np.stack([r[0] + (0.5 + a / 3.4) * (r[2] - r[0]), r[1] + 0.02 + np.clip(w, 0, 1) * (r[3] - r[1] - 0.04)], 1); hw = {"head": 1.0}; B = dict(v=v, f=T, uv=q[T], W=kit.weights(hw, len(v)), n=nn)
    if lod:
        import rider_build as Bd
        B = Bd.decimate(B, 420 if lod == 1 else 120, kit.bones)
    kit.add("beard", B["v"], B["f"], B["uv"], B["W"], n=B["n"])
    if lod == 2: return
    # locks grow from the shell, down and a little outwards, longest at the chin
    mt = m[used]; A = np.linalg.norm(R.face_normals(v, T), axis=1) * (mt[T].mean(1) > 0.35); pick = rng.choice(len(T), size=[230, 90][lod], p=A / A.sum()); bc = rng.dirichlet((1, 1, 1), len(pick)); S = R.Surface(v, T)
    for t, b in zip(pick, bc):
        p = b @ v[T[t]]; nm = unit(b @ nn[T[t]]); u = used[T[t]]; ch = float(b @ chin[u]); ms = float(b @ mu[u]); sg = np.sign(p[0]) or 1; down = np.array([sg * (0.15 + 1.5 * ms) + rng.normal(0, 0.22), -0.10 - 0.25 * ch, -1.0]); L = (0.018 + 0.026 * ch + 0.004 * rng.random()) * (0.62 if ms > 0.4 else 1.0) * rng.uniform(0.8, 1.25); k = 4 if lod == 0 else 3; path = [p + nm * -0.001]; cn = nm
        for j in range(1, k):
            dr = unit(down - cn * (down @ cn) * 0.9 + cn * 0.10 + np.array([rng.normal(0, 0.15), 0, 0])); q = path[-1] + dr * L / (k - 1); c, sn, sd = S.signed(q[None])
            if sd[0] < 0.0018: q = c[0] + sn[0] * 0.0022
            path.append(q); cn = unit(cn * 0.6 + sn[0] * 0.4)
        lock(kit, np.array(path), np.repeat(nm[None], k, 0) + np.linspace(0, 0.25, k)[:, None] * np.array([0, 0, -1.0]), (0.0125 if lod == 0 else 0.023) * rng.uniform(0.8, 1.2), lod, rng, hw)


def twists(kit, H, lod, seed=3):
    """Short two-strand twists that come out under the helmet all round."""
    S = Hd.Shell(H); sc = Hd.Scalp(H); rng = np.random.default_rng(seed); e = H.eye[2]; rim = lambda th: float(np.interp((math.pi / 2 - th + math.pi) % (2 * math.pi) - math.pi, S.th, S.zrim(S.th))); rows, sides = [(9, 6), (5, 4), (3, 3)][lod]; angles = [(a, 0) for a in range(-104, 105, 11)] + [(a, 1) for a in np.arange(-88, 89, 14.0)] + [(s * a, 2) for a in (142, 153, 165) for s in (1, -1)]
    for a0, row in angles[:: (1, 1, 2)[lod]]:
        a = math.radians(a0 + rng.normal(0, 2.0)); z0 = rim(a) + (0.012 if row != 1 else 0.004); L = rng.uniform(0.050, 0.068) if row == 0 else (rng.uniform(0.036, 0.050) if row == 1 else rng.uniform(0.020, 0.030)); p, n = sc.at(a, z0); n = unit(n * (1, 1, 0.2)); sw = np.array([math.cos(a), -math.sin(a), 0]) * rng.normal(0, 0.010); s = np.linspace(0, 1, rows); lift = {0: 0.0105, 1: 0.0050, 2: 0.0040}[row]; mid = p + n * (lift + (0.013 if row < 2 else 0.004) * s ** 1.4)[:, None] + np.array([0, 0, -1.0]) * (L * s)[:, None] + sw * (s ** 2)[:, None]
        T = np.gradient(mid, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u = np.cross(T, [0.3, 0.2, 0.9]) if abs(T[0] @ np.array([0.3, 0.2, 0.9])) < 0.95 else np.cross(T, [1.0, 0, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(T, u); r = 0.0056 * np.interp(s, [0, 0.15, 0.85, 1], [0.9, 1.0, 0.92, 0.45]) * rng.uniform(0.9, 1.15) * (1.0, 1.1, 1.5)[lod]; ph = s * L / 0.0135 * math.pi + rng.uniform(0, 6); b = np.linspace(0, 2 * math.pi, sides, endpoint=False); rad = r[:, None] * (1 - 0.26 * np.cos(2 * (b[None] - ph[:, None]))) if lod == 0 else np.repeat(r[:, None], sides, 1)
        ring = mid[:, None] + u[:, None] * (np.cos(b)[None] * rad)[..., None] + w[:, None] * (np.sin(b)[None] * rad)[..., None]; N = ring - mid[:, None]; N /= np.linalg.norm(N, axis=2, keepdims=True); x0 = rng.uniform(0.02, 0.80); kit.grid("twist", np.swapaxes(ring, 0, 1), (x0, 0.70, x0 + 0.16, 0.985), {"head": 1.0}, wrap=True, n=np.swapaxes(N, 0, 1)); q = kit.pieces[-1]
        if (R.face_normals(q["v"], q["f"]) * q["n"][q["f"][:, 0]]).sum() < 0:
            for k in ("f", "uv", "st"): q[k] = q[k][:, ::-1]
        c = len(q["v"]); q["v"] = np.vstack([q["v"], mid[-1] + T[-1] * 0.0025]); q["n"] = np.vstack([q["n"], T[-1]]); q["W"] = np.vstack([q["W"], q["W"][:1]]); q["ref"] = q["v"]; last = np.arange(sides) * rows + rows - 1; F = np.stack([last, np.roll(last, -1), np.full(sides, c)], 1); F = F if (R.face_normals(q["v"], F) @ T[-1]).sum() > 0 else F[:, ::-1]; uvf = np.tile(np.array([[x0, 0.70], [x0 + 0.02, 0.70], [x0 + 0.01, 0.695]]), (sides, 1, 1)); q["f"] = np.vstack([q["f"], F]); q["uv"] = np.vstack([q["uv"], uvf]); q["st"] = np.vstack([q["st"], uvf])
