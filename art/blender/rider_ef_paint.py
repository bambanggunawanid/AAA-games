"""Textures of the leathers and the flight overall.  Every texel knows its point on the A-pose body and the coordinates of rider_ef_suit.Frame
there, so panels, seams, zips, pockets and numbers are drawn in metres on the garment and run across all chart borders."""
from __future__ import annotations
import math
import numpy as np
import rider_lib as R, rider_tex as X, rider_skin as Sk
from rider_lib import log
from rider_ef_suit import ss, rows, unit
from rider_ef_head import text_mask, number_mask


class Cloth:
    """One sheet (shirt or trousers) in progress; h in metres, colours sRGB 0..1."""

    def __init__(self, S, part, L, size, ao):
        import rider_ef as Ef
        self.S, self.size, self.part = S, size, part; m = (S.tch < 6) if part == "shirt" else (S.tch >= 6); tt = np.where(m)[0]; T, Ts = S.T[tt], S.Ts[tt]; uv = S.uv[Ts] - np.array([0.0 if part == "shirt" else 2.0, 0]); self.ras = X.Raster(uv, size, grow=1.5); self.mask = self.ras.mask; self.T = T
        P = S.p[T]; a3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum(); d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum(); self.texel = math.sqrt(a3 / a2) / size
        self.p = self.at(S.p); self.c = {k: v.astype(np.float32) for k, v in S.F.coords(self.p).items()}; self.p = self.p.astype(np.float32); self.arm, self.leg, self.ao = self.at(S.arm), self.at(S.leg), np.clip(self.at(ao), 0, 1); n = self.at(S.n); self.n = rows(n); lap = R.smooth(S.x, S.e, 2, 1.0) - S.x; self.convex = self.at(R.smooth(-(lap * S.n).sum(1), S.e, 1, 0.6)) / 0.0012; k = len(self.p); self.h = np.zeros(k, np.float32); self.col = np.full((k, 3), 0.9, np.float32); self.alpha = np.ones(k, np.float32); self.rough = np.full(k, 0.6, np.float32); self.metal = np.zeros(k, np.float32); self.cav = np.ones(k, np.float32); self.seamd = np.full(k, 1.0, np.float32)
        o = Ef.Rd._plain("t", L, S.names); fr = X.tangent_frame(o); lo = X.Raster(fr["uv"], size, grow=2.0); nm = np.zeros((size, size, 3), np.float32); nm[..., 2] = 1; both = lo.mask & self.mask; ni = self.ras.image(self.n); t = X.to_tangent(lo, fr, ni[lo.mask]); im = np.zeros((size, size, 3), np.float32); im[lo.mask] = t; nm[both] = im[both]; self.nm = nm; log(part, "texel", round(self.texel * 1000, 2), "mm", k, "texels")

    def at(self, a):
        return self.ras.flat(np.asarray(a)[self.T]).astype(np.float32)

    def noise(self, mm, seed, octaves=1):
        k = 0.001 / self.texel; mm = (mm, mm) if np.isscalar(mm) else mm; return X.smooth_noise((self.size, self.size), tuple(max(q * k, 1.0) for q in mm), seed, octaves)[self.mask]

    def lay(self, c, m, h=0.0, tint=0.0, rough=None):
        """Colour c where m (0..1); tint = how much of the player's colour stays."""
        self.col = self.col * (1 - m[:, None]) + np.asarray(c, float) * m[:, None]; self.alpha = self.alpha * (1 - m) + tint * m; self.h += h * m
        if rough is not None: self.rough = self.rough * (1 - m) + rough * m

    def seam(self, d, where=1.0, groove=0.0009, ridge=0.0007, stitch=(0.0030,), thread=(0.80, 0.76, 0.66), run=None, amount=0.75, width=0.0010):
        """Joined edge along d = 0 (metres, positive on the piece that lies on top), rows of thread on that piece."""
        w = where * np.ones(len(d)); g = np.exp(-(d / width) ** 2) * w; self.h -= groove * g; self.cav *= 1 - 0.55 * g; self.seamd = np.minimum(self.seamd, np.where(w > 0.5, np.abs(d), 1.0)); self.h += ridge * w * ss(0.0, 0.0014, d) * ss(0.012, 0.007, d); run = self.p[:, 2] * 0.8 + self.c["phi"] * 0.09 if run is None else run
        for o in stitch:
            on = ss(0.55, 0.15, np.abs((run / 0.0036) % 1 - 0.5) * 2 - 0.25); t = np.exp(-((d - o) / 0.00062) ** 2) * on * w; self.h += 0.00030 * t - 0.00022 * np.exp(-((d - o) / 0.0014) ** 2) * w; k = amount * t; self.col = self.col * (1 - k[:, None]) + np.array(thread) * k[:, None]; self.alpha *= 1 - k

    def put(self, mask, u, v, colour, where=1.0, h=0.0001, tint=0.0, rough=None):
        """Picture (h, w) laid over u, v in -0.5..0.5 (v up)."""
        m = X.sample_image(mask, (u + 0.5) * mask.shape[1] - 0.5, (0.5 - v) * mask.shape[0] - 0.5) * (np.abs(u) < 0.5) * (np.abs(v) < 0.5) * where; self.lay(colour if not callable(colour) else colour(u, v), m, h, tint, rough); return m

    def zip(self, d, run, where, teeth=(0.62, 0.60, 0.56), half=0.0032, flap=0.0095):
        """Metal zip along d = 0 with tape and two rows of stitching."""
        w = where; tape = ss(flap + 0.0005, flap - 0.0005, np.abs(d)) * w; self.lay([0.10, 0.10, 0.105], ss(0.0055, 0.0048, np.abs(d)) * w, 0, 0, 0.8); self.h += 0.0010 * ss(0.0045, 0.0060, np.abs(d)) * tape; th = ss(half, half - 0.0008, np.abs(d)) * w; pat = ss(-0.25, 0.25, np.sin(run * 2 * np.pi / 0.0034 + np.pi * (d > 0))); self.lay(teeth, th * (0.35 + 0.65 * pat), 0.0007, 0, 0.35); self.metal = np.maximum(self.metal * (1 - tape), 0.9 * th * pat); self.cav *= 1 - 0.5 * np.exp(-((np.abs(d) - 0.0052) / 0.0012) ** 2) * w; self.seam(flap - np.abs(d), where=(np.abs(d) < 0.03) * w, groove=0.0006, ridge=0.0004, stitch=(0.0026,))

    def save(self, name, orm=512, detail=1.0):
        im = self.ras.image; n = X.add_height(self.nm, im(self.h), self.texel, self.mask, detail); ao = np.clip(self.ao, 0, 1) * (0.5 + 0.5 * self.cav); return X.save_maps(name, im(np.clip(self.col, 0, 1), 0.8), n, im(np.clip(self.rough, 0.05, 1), 0.7), im(np.clip(self.metal, 0, 1)), im(ao, 1), self.mask, im(np.clip(self.alpha, 0, 1), 1), q_base=86, q_normal=82, q_orm=78, orm_size=orm)


box = lambda u, v, hw, hh, r=0.0: r - np.hypot(np.maximum(np.abs(u) - hw + r, 0), np.maximum(np.abs(v) - hh + r, 0)) - np.minimum(np.maximum(np.abs(u) - hw + r, np.abs(v) - hh + r), 0) * 1.0          # positive inside
fill = lambda d, s=0.0004: ss(-s, s, d)
ORANGE, CREAM, NAVY, BLACK = np.array([0.86, 0.32, 0.095]), np.array([0.90, 0.86, 0.765]), np.array([0.125, 0.165, 0.305]), np.array([0.105, 0.105, 0.112])


def occlusion(S, blockers=(), rays=36):
    solids = [(S.x, S.T)] + list(blockers); a = Sk.occlusion(S.x, S.n, solids, rays=rays, reach=0.075, power=0.5, bias=0.0022); return R.smooth(a, S.e, 2, 0.5)


def metric(S, a): return S.metric(a)


# ------------------------------------------------------------------------------------------------ Vance
def leathers(C):
    S, c, p, F = C.S, C.c, C.p, C.S.F; ax, x, z, s = c["ax"], c["x"], c["z"], c["s"]; front = np.cos(c["phi"]) > 0; arm_d, leg_d = C.at(S.metric(S.arm - 0.5)), C.at(S.metric(S.leg - 0.42)); onarm, onleg = arm_d > 0, (z < F.H[2] - 0.02) & ~(arm_d > 0); trunk = ~onarm & ~onleg; up = C.part == "shirt"; zn, zw = F.neck[2], F.waist
    n1, n2, n3 = C.noise(1.3, 1), C.noise(9, 2, 2), C.noise(55, 3, 3); big = X.noise3(p, 0.11, 5, 3); fine = X.noise3(p, 0.020, 6, 3); pebble = X.noise3(p, 0.0021, 7, 2)
    C.h += 0.000085 * pebble + 0.00004 * n1; C.col[:] = (0.88 + 0.035 * big + 0.02 * fine)[:, None]; C.rough[:] = 0.47 + 0.05 * n2 + 0.04 * big; run_l = np.where(onarm, c["arm"], np.where(onleg, c["leg"], z)); rt = np.where(onarm, c["armr"], np.where(onleg, c["legr"], 0.145)); aa, al = np.arctan2(c["armo"], c["bend"]), np.arctan2(c["out"], c["shin"]); La, Ll = np.linalg.norm(F.w - F.E), np.linalg.norm(F.F - F.K); Lu, Lt = np.linalg.norm(F.A - F.E), np.linalg.norm(F.H - F.K)
    side = np.abs(np.abs(c["phi"]) - math.pi / 2) * 0.145                            # metres from the side line of the trunk
    # colour blocks -------------------------------------------------------------------------------------------------
    def panel(d, col, where, h=0.0004, st=(0.0030, 0.0062), run=None, tint=0.0, thread=(0.80, 0.76, 0.66)):
        m = fill(d) * where; C.lay(col * (0.96 + 0.04 * big + 0.03 * fine)[:, None] if np.ndim(col) else col, m, h, tint); C.seam(d, where * (d < 0.02), stitch=st, run=run, thread=thread)
    if up:
        vee = z - (zn - 0.185 + 0.42 * ax); band = trunk & front
        panel(0.029 - np.abs(vee + 0.000), CREAM, band * 1.0, run=x); panel(0.0095 - np.abs(vee + 0.0435), ORANGE, band * 1.0, st=(), run=x)
        bz = z - (zn - 0.112 + 0.10 * ax); bb = trunk & ~front; panel(0.022 - np.abs(bz), CREAM, bb * 1.0 * (ax > 0.082), run=x); panel(0.0075 - np.abs(bz + 0.0335), ORANGE, bb * 1.0 * (ax > 0.082), st=(), run=x)
        t = c["arm"] + Lu; outer = c["bend"] < 0.45; panel(np.minimum(0.040 - np.abs(t - 0.115 + 0.03 * c["bend"]), (0.45 - c["bend"]) * c["armr"]), CREAM, onarm * 1.0, run=aa * 0.05); panel(0.0085 - np.abs(t - 0.170 + 0.03 * c["bend"]), ORANGE, onarm * outer * 1.0, st=(), run=aa * 0.05)      # sleeve bands
        fo = c["arm"] - 0.075; panel(np.minimum(0.0165 - np.abs(c["armo"] * c["armr"] * 0.8 + 0.004), np.minimum(fo, La - 0.055 - c["arm"])), ORANGE, onarm * (c["bend"] < 0.5) * 1.0, run=c["arm"])
        C.seam(arm_d, where=((np.abs(arm_d) < 0.03) & (z > F.A[2] - 0.20)) * 1.0, stitch=(0.0032, 0.0066), run=z)
    else:
        q = c["leg"]; ow = 0.030 + 0.010 * np.sin(np.clip((q + Lt) / (Lt + Ll), 0, 1) * math.pi); off = (al - math.pi / 2) * c["legr"]; long_ = onleg * 1.0
        panel(ow - np.abs(off), CREAM, long_ * (q < -0.095), run=q); panel(0.0085 - np.abs(off - 0.010 * np.sin(q * 9)), ORANGE, long_ * (q < -0.115), st=(), run=q); panel(np.minimum(0.027 - np.abs(off), np.minimum(q - 0.13, Ll - 0.115 - q)), ORANGE, long_, run=q)
        hipz = z - (F.H[2] + 0.045 - 0.25 * (ax - 0.10)); panel(np.where(front, 0.0125 - np.abs(hipz), -0.01), ORANGE, (~onleg) * front * (ax > 0.045) * 1.0, st=(), run=x)
    # stretch panels: ribbed, dark --------------------------------------------------------------------------------
    def stretch(d, where, along, pitch=0.0105):
        m = fill(d) * where; rib = np.abs(np.sin(along * math.pi / pitch + 0.15 * n2)) ** 0.7; C.lay(BLACK * (0.75 + 0.45 * rib)[:, None], m, 0, 0, 0.78); C.h += m * (0.0021 * rib - 0.0014); C.cav *= 1 - m * 0.45 * (1 - rib); C.seam(-d, where * (d > -0.02), stitch=(0.0030,))
    if up:
        stretch(np.minimum((c["bend"] - 0.52) * c["armr"], np.minimum(c["arm"] + Lu * 0.62, La * 0.70 - c["arm"])), onarm * 1.0, c["arm"] * 1.0, 0.0090); stretch(np.minimum(0.022 - np.abs(c["arm"] + 0.062), (0.25 - c["bend"]) * c["armr"]), onarm * 1.0, c["arm"], 0.0088)
        stretch(np.minimum(0.030 - side + 0.05 * (z - zw - 0.1), np.minimum(z - zw - 0.012, F.A[2] - 0.115 - z)), trunk * 1.0, z, 0.0100); stretch(np.minimum(0.030 - np.abs(z - zw - 0.045), 0.092 - ax), trunk * ~front * 1.0, z, 0.0100)
    else:
        stretch(np.minimum((-0.45 - c["shin"]) * c["legr"], np.minimum(c["leg"] + 0.10, 0.13 - c["leg"])), onleg * 1.0, c["leg"], 0.0100); stretch(np.minimum(0.030 - np.abs(c["leg"] + 0.118), (c["shin"] + 0.10) * c["legr"]), onleg * 1.0, c["leg"], 0.0100)
        cr = np.minimum(0.050 - np.abs(z - F.H[2] + 0.085) * 0.9, (-0.35 - c["out"]) * c["legr"] + 0.01); stretch(cr, (z < F.H[2] - 0.03) * 1.0, z, 0.0100)
        knee = np.minimum(0.088 - np.abs(c["leg"] + 0.000) * 1.0, (c["shin"] - 0.02) * c["legr"] + 0.012); C.seam(knee, onleg * 1.0, stitch=(0.0030, 0.0062), run=c["leg"] + al * 0.05); C.h += 0.0010 * fill(knee, 0.0015) * onleg
        seat = np.minimum(F.H[2] + 0.075 - z, np.minimum(z - (F.H[2] - 0.115), 0.150 - ax)); C.seam(seat, (np.cos(c["phi"]) < -0.05) * (c["shin"] < 0.1) * 1.0, stitch=(0.0030, 0.0062), run=x + z); C.seam(x, (~front) * (z > F.H[2] - 0.06) * 1.0, stitch=(0.0032,), run=z); C.seam(x, front * (z > F.H[2] - 0.05) * (z < F.H[2] + 0.055) * 1.0, stitch=(0.0032,), run=z)
    ins = -(al + math.pi / 2) * c["legr"]; C.seam(np.abs(np.where(onleg, ins, 1.0)), onleg * (np.abs(ins) < 0.02) * 1.0, stitch=(0.0032,), run=c["leg"])
    # waist, collar, zips ---------------------------------------------------------------------------------------
    wz = z - (zw - 0.010 * np.cos(c["phi"])); C.seam(wz if up else -wz + 0.0, trunk * (np.abs(wz) < 0.03) * 1.0, stitch=(0.0032, 0.0066), run=x + c["y"])
    if up:
        cp = (p - (F.neck + (0, 0.030, 0.036))) @ unit([0, -0.42, 1.0]); col = (ax < 0.10) & (z > zn - 0.05); band = fill(cp + 0.030) * col; C.lay(BLACK * 0.95, band, -0.0002, 0, 0.85); C.seam(-(cp + 0.030), col * 1.0, stitch=(0.0030, 0.0062), run=x + c["y"]); C.zip(x, z, front * trunk * (z > zw - 0.02) * ss(-0.012, -0.016, cp)); tab = box(x + 0.012, cp + 0.017, 0.024, 0.010, 0.004); C.lay(ORANGE, fill(tab) * front * col, 0.0014, 0, 0.6); C.seam(tab, front * col * 1.0, groove=0.0004, ridge=0, stitch=(0.0026,), run=x + z)
    else:
        C.zip(x, z, front * (z > F.H[2] + 0.055)); az = (al + 2.2) * c["legr"]; C.zip(az, c["leg"], onleg * (c["leg"] > Ll - 0.17), half=0.0026, flap=0.0080)
    # perforation on the chest and the thighs: air
    P2 = np.stack([x, z], 1) / 0.0072 if up else np.stack([al * 0.075, c["leg"]], 1) / 0.0072; rw = np.floor(P2[:, 1]); dx = (P2[:, 0] + 0.5 * (rw % 2)) % 1 - 0.5; dy = P2[:, 1] % 1 - 0.5; dot = ss(0.155, 0.095, np.hypot(dx, dy)); reg = (trunk & front & (z < zn - 0.255) & (z > zw + 0.03) & (ax > 0.022) & (side > 0.050)) if up else (onleg & (c["shin"] > 0.45) & (c["leg"] < -0.17) & (c["leg"] > -Lt + 0.10)); reg = reg * ss(0.4, 0.8, C.alpha); C.h -= 0.0004 * dot * reg; C.col *= (1 - 0.72 * dot * reg)[:, None]
    # number and words ------------------------------------------------------------------------------------------
    num = number_mask("12", 420, 330)
    if up:
        hump = np.minimum(0.079 - ax, np.minimum(zn - 0.058 - z, z - (F.s3[2] + 0.040))); C.seam(-hump, trunk * ~front * (hump < 0.02) * 1.0, stitch=(0.0032, 0.0064), run=x + z); u, v = -x, z - (zn - 0.225); plate = box(u - 0.16 * v, v, 0.073, 0.062, 0.012); m = fill(plate) * trunk * ~front; C.lay(CREAM, m, 0.0005); C.seam(plate, trunk * ~front * 1.0, stitch=(0.0032,), run=x + z); C.put(num, u / 0.122, v / 0.098, NAVY, trunk * ~front * 1.0, 0.0005, 0, 0.55)
        wd = text_mask("DUSKLINE", 640, 86, italic=0.18, track=0.10)[0]; sl = 0.42 * ax; C.put(wd, x / 0.205, (vee + 0.0) / 0.0265, NAVY, trunk * front * 1.0, 0.0004); C.put(text_mask("VANCE", 420, 80, italic=0.15, track=0.12)[0], -x / 0.120, (z - zw - 0.104) / 0.022, CREAM, trunk * ~front * 1.0, 0.0004)
        rgb, cov = X.emblem(384, seed=4); u, v = (aa - math.pi) , 0; ue = np.angle(np.exp(1j * (aa - math.pi))) * c["armr"] * 1.0 / 0.070; ve = -(c["arm"] + Lu - 0.112) / 0.070; C.put(cov, np.where(s > 0, -ue, ue), ve, lambda u, v: X.sample_image(rgb, np.clip(u + 0.5, 0, 1) * 383, np.clip(0.5 - v, 0, 1) * 383), onarm * (c["bend"] < 0.2) * 1.0, 0.0002)
    else:
        u = np.angle(np.exp(1j * (al - 0.62))) * c["legr"] * s; v = -(c["leg"] + Lt - 0.185); C.put(num, -u / 0.098, v / 0.078, CREAM, onleg * (x < 0) * 1.0, 0.0004); wd = text_mask("DUSKLINE", 560, 74, italic=0.0, track=0.10)[0]; C.put(wd, (c["leg"] - 0.215) / 0.150 * 1.0, np.where(x > 0, -1, 1) * off / 0.0200, CREAM, onleg * 1.0, 0.0003)
    # life: rubbed crests, dark folds, scrapes on the points that touch the road ------------------------------------
    crest = np.tanh(np.clip(C.convex, 0, 9) * 0.9); val = np.tanh(np.clip(-C.convex, 0, 9) * 0.9); C.col *= (1 + 0.05 * crest - 0.13 * val)[:, None]; C.rough += -0.07 * crest + 0.10 * val; C.col *= (0.84 + 0.16 * C.ao)[:, None]; g = lambda q, r: np.exp(-(((p * np.stack([s, 0 * s + 1, 0 * s + 1], 1)) - q) ** 2).sum(1) / r ** 2)
    hot = g(F.E - F.inner * 0.04, 0.06) + g(F.K + np.array([0.02, -0.05, -0.05]), 0.08) + 0.8 * g(F.A + np.array([0.05, 0, 0.0]), 0.06) + 0.8 * g(F.H + np.array([0.08, 0.03, 0.0]), 0.07); st = X.noise3(p * (1.0, 1.0, 0.16) if not up else p * (0.35, 1.0, 1.0), 0.0038, 21, 3); scr = np.clip(hot, 0, 1) * ss(0.24, 0.70, st + 0.25 * fine); C.col = C.col * (1 - 0.38 * scr[:, None]) + 0.38 * scr[:, None] * np.array([0.72, 0.68, 0.62]); C.alpha *= 1 - 0.38 * scr; C.rough += 0.28 * scr; C.h -= 0.00014 * scr
    dust = ss(Ll - 0.22, Ll, c["leg"]) * onleg * ss(-0.3, 0.7, big + 0.5 * fine) * 0.35; C.col = C.col * (1 - dust[:, None]) + dust[:, None] * np.array([0.70, 0.62, 0.50]); C.alpha *= 1 - 0.4 * dust; C.rough += 0.2 * dust; C.col *= (1 - 0.30 * np.exp(-(C.seamd / 0.0011) ** 2))[:, None]


# ------------------------------------------------------------------------------------------------ Nova
def relief(S):
    """Pockets, rolled sleeves and knee patches stand out of the cloth of the overall: moved in the mesh, so that the light finds them."""
    c, F = S.c, S.F; d = np.zeros(len(S.x)); Lf = np.linalg.norm(F.w - F.E); end = Lf - 0.150; roll = (S.arm > 0.5) * ss(0.045, 0.038, end - c["arm"]); al = np.arctan2(c["out"], c["shin"]); leg = S.leg > 0.35; d += 0.0052 * roll
    d += 0.0042 * ss(-0.004, 0.006, thigh_pocket(c, al)) * leg + 0.0026 * ss(-0.004, 0.006, shin_pocket(c, al)) * leg; S.x = S.x + S.n * d[:, None]; S.refresh(); return S


thigh_pocket = lambda c, al: box((al - 1.12) * 0.088, c["leg"] + 0.190, 0.068, 0.078, 0.010)
shin_pocket = lambda c, al: box((al - 0.75) * 0.064, c["leg"] - 0.135, 0.044, 0.058, 0.008)


def overall(C):
    S, c, p, F = C.S, C.c, C.p, C.S.F; ax, x, z, s = c["ax"], c["x"], c["z"], c["s"]; front = np.cos(c["phi"]) > 0; arm_d = C.at(S.metric(S.arm - 0.5)); onarm = arm_d > 0; onleg = (z < F.H[2] - 0.02) & ~onarm; trunk = ~onarm & ~onleg; up = C.part == "shirt"; zn, zw = F.neck[2], F.waist; al = np.arctan2(c["out"], c["shin"]); aa = np.arctan2(c["armo"], c["bend"]); Lf, Lu, Ll, Lt = (np.linalg.norm(q) for q in (F.w - F.E, F.A - F.E, F.F - F.K, F.H - F.K))
    th = (0.92, 0.80, 0.62); n1, n2, n3 = C.noise(1.2, 1), C.noise(8, 2, 2), C.noise(60, 3, 3); big = X.noise3(p, 0.10, 5, 3); fine = X.noise3(p, 0.018, 6, 3); warp = C.noise((26, 0.9), 11); weft = C.noise((0.9, 18), 12); yy, xx = C.ras.y * C.texel, C.ras.x * C.texel; tw = np.sin(2 * np.pi * (xx * 0.8 + yy * 0.6) / 0.0030)
    C.h += 0.00006 * tw + 0.00004 * warp + 0.00016 * X.noise3(p, 0.013, 8, 2); C.col[:] = (0.875 + 0.03 * big + 0.022 * fine + 0.018 * tw + 0.018 * warp)[:, None]; C.rough[:] = 0.86 + 0.03 * warp
    crest = np.tanh(np.clip(C.convex, 0, 9) * 0.7); val = np.tanh(np.clip(-C.convex, 0, 9) * 0.7); C.col = np.clip(C.col * (1 + 0.05 * crest - 0.11 * val)[:, None], 0, 1); C.alpha *= 1 - 0.08 * crest
    crk = (1 - np.abs(np.clip(X.noise3(p * (1, 1, 0.6), 0.030, 44, 2) * 1.6, -1, 1))) ** 4 * ss(-0.1, 0.6, X.noise3(p, 0.09, 45, 2)); C.h += 0.0009 * crk
    def pocket(d, where, run, flap=None, zipd=None, zrun=None):
        C.h += 0.0016 * fill(d, 0.0008) * where; C.cav *= 1 - 0.5 * np.exp(-((d + 0.0012) / 0.0018) ** 2) * where; C.seam(d, where * (d > -0.004), groove=0.0004, ridge=0.0, stitch=(0.0028, 0.0085), thread=th, run=run)
        if flap is not None: C.h += 0.0020 * fill(flap, 0.0008) * where; C.cav *= 1 - 0.55 * np.exp(-((flap + 0.0015) / 0.0022) ** 2) * where * (d > 0); C.seam(flap, where * (flap > -0.004), groove=0.0004, ridge=0, stitch=(0.0028, 0.0080), thread=th, run=run)
        if zipd is not None: C.zip(zipd, zrun, where * (d > 0.007), half=0.0026, flap=0.0075)
    def snap(u, v, where): d = np.hypot(u, v); on = ss(0.0066, 0.0058, d) * where; C.lay([0.46, 0.44, 0.40], on, 0.0013, 0, 0.38); C.metal = np.maximum(C.metal * (1 - on), 0.85 * on); C.h -= 0.0006 * np.exp(-((d - 0.0036) / 0.0008) ** 2) * where
    # construction seams
    if up:
        C.seam(arm_d, where=((np.abs(arm_d) < 0.03) & (z > F.A[2] - 0.19)) * 1.0, stitch=(0.0030, 0.0082), thread=th, run=z); sd = (np.abs(c["phi"]) - math.pi / 2) * 0.14; C.seam(sd, trunk * (np.abs(sd) < 0.03) * 1.0, stitch=(0.0030,), thread=th, run=z); yk = z - (zn - 0.105); C.seam(yk, trunk * ~front * 1.0, stitch=(0.0030, 0.0082), thread=th, run=x); us = np.angle(np.exp(1j * (aa - 0.0))) * c["armr"]; C.seam(us, onarm * (np.abs(us) < 0.02) * 1.0, stitch=(0.0030,), thread=th, run=c["arm"])
        for o in (0.088,): act = np.abs(x) - o; C.h -= 0.0016 * np.exp(-(act / 0.0022) ** 2) * trunk * ~front * (z < zn - 0.108) * ss(zw + 0.05, zw + 0.12, z); C.cav *= 1 - 0.45 * np.exp(-(act / 0.003) ** 2) * trunk * ~front * (z < zn - 0.108) * (z > zw + 0.08)         # action pleats
        cp = (p - (F.neck + (0, 0.030, 0.030))) @ unit([0, -0.55, 1.0]); col = (ax < 0.12) & (z > zn - 0.09) & trunk; C.h += 0.0010 * fill(cp + 0.034) * col; C.seam(cp + 0.034, col * 1.0, stitch=(0.0030, 0.0070), thread=th, run=x + c["y"]); C.seam(-(cp + 0.0015), col * 1.0, groove=0, ridge=0, stitch=(0.0030,), thread=th, run=x + c["y"])
        C.zip(x, z, trunk * front * ss(-0.004, -0.008, cp), half=0.0036, flap=0.0125)
        for sg in (1, -1):                                         # slanted chest pockets
            u, v = x * sg - 0.106, z - (zn - 0.178); q = (u * 0.94 + v * 0.34, v * 0.94 - u * 0.34); pocket(box(u, v + 0.022, 0.036, 0.052, 0.007), trunk * front * 1.0, x + z, zipd=q[1] - 0.012, zrun=q[0])
        wd = text_mask("NOVA", 300, 90, track=0.16)[0]; u, v = x + 0.110, z - (zn - 0.112); tape = box(u, v, 0.034, 0.0105, 0.002); C.lay(NAVY * 1.05, fill(tape) * trunk * front, 0.0009, 0, 0.8); C.seam(tape, trunk * front * 1.0, groove=0.0004, ridge=0, stitch=(0.0020,), thread=(0.88, 0.70, 0.38), run=x); C.put(wd, u / 0.050, v / 0.0122, [0.92, 0.80, 0.52], trunk * front * 1.0, 0.0005)
        patch(C, x - 0.110, z - (zn - 0.112), 0.0240, trunk * front, "wing"); ue = np.angle(np.exp(1j * (aa - math.pi - 0.25))) * c["armr"] * np.where(s > 0, -1, 1); ve = -(c["arm"] + Lu - 0.108); patch(C, ue, ve, 0.0385, onarm & (x > 0), "sun"); patch(C, ue, ve, 0.0330, onarm & (x < 0), "jet")
        _, cov = X.emblem(512, seed=6); C.put(cov, -x / 0.140, (z - (zn - 0.182)) / 0.140, [0.93, 0.89, 0.80], trunk * ~front * (0.66 + 0.34 * ss(-0.4, 0.2, n2 + n1 * 0.5)), 0.0001, 0.0, 0.7)
        end = Lf - 0.150; e = end - c["arm"]; cuff = onarm * fill(0.041 - e, 0.0012); C.col = C.col * (1 - 0.0 * cuff[:, None]) + 0.055 * cuff[:, None] * np.array([1.0, 1.0, 1.0]); C.alpha *= 1 - 0.16 * cuff; C.h += 0.0012 * cuff
        for o in (0.0415, 0.020): C.h -= 0.0010 * np.exp(-((e - o) / 0.0013) ** 2) * onarm; C.cav *= 1 - 0.6 * np.exp(-((e - o - 0.001) / 0.0022) ** 2) * onarm
        C.seam(e - 0.0065, onarm * (e < 0.02) * 1.0, groove=0.0003, ridge=0, stitch=(0.0,), thread=th, run=aa * 0.05)
        pen = box(np.angle(np.exp(1j * (aa - math.pi + 0.35))) * c["armr"] * np.where(s > 0, -1, 1), c["arm"] + 0.105, 0.019, 0.044, 0.004); pocket(pen, onarm * (x > 0) * 1.0, c["arm"])
    else:
        q = c["leg"]; out = (al - math.pi / 2) * c["legr"]; C.seam(out, onleg * (np.abs(out) < 0.03) * 1.0, stitch=(0.0030, 0.0082), thread=th, run=q); ins = (al + math.pi / 2) * c["legr"]; C.seam(ins, onleg * (np.abs(ins) < 0.03) * 1.0, stitch=(0.0030, 0.0082), thread=th, run=q); C.seam(x, (z > F.H[2] - 0.075) * ~front * 1.0, stitch=(0.0030, 0.0082), thread=th, run=z); C.zip(x, z, front * (z > F.H[2] - 0.055), half=0.0036, flap=0.0125); d = thigh_pocket(c, al); u, v = (al - 1.12) * 0.088, q + 0.190; flap = box(u, v + 0.058, 0.071, 0.024, 0.006); pocket(d, onleg * 1.0, u + q, flap=flap)
        for o in (-0.045, 0.045): snap(u - o, v + 0.048, onleg * 1.0)
        d = shin_pocket(c, al); u, v = (al - 0.75) * 0.064, q - 0.135; pocket(d, onleg * 1.0, u + q, zipd=v + 0.040, zrun=u); kn = np.minimum(0.084 - np.abs(q + 0.005), 0.066 - np.abs(np.arctan2(c["out"], c["shin"])) * c["legr"]); C.h += 0.0009 * fill(kn, 0.0008) * onleg; C.seam(kn, onleg * 1.0, groove=0.0005, ridge=0, stitch=(0.0028, 0.0085), thread=th, run=q + al * 0.06)
        for k in range(3): C.seam(0.026 * (k - 1) - q - 0.005, onleg * (kn > 0.006) * (np.abs(q + 0.005 - 0.026 * (k - 1)) < 0.004) * 1.0, groove=0.0005, ridge=0, stitch=(0.0,), thread=th, run=al * 0.06)
        hip = z - (F.H[2] + 0.052) + 0.85 * (ax - 0.115); pk = trunk * front * (ax > 0.070) * (z < zw - 0.03) * (z > F.H[2] - 0.02); C.seam(hip, pk * 1.0, stitch=(0.0030, 0.0082), thread=th, run=x + z, groove=0.0013); stencil = text_mask("NO STEP", 420, 80, "Bold", track=0.18)[0]; C.put(stencil, np.where(x > 0, 1, -1) * ((al - 1.12) * 0.088) / 0.078, -(q + 0.150) / 0.0150, [0.93, 0.89, 0.80], onleg * (x < 0) * (0.65 + 0.35 * ss(-0.3, 0.3, n2)), 0.0001, 0, 0.7)
        knee = np.exp(-((q + 0.005) / 0.055) ** 2) * ss(0.2, 0.9, c["shin"]) * onleg; rub = knee * ss(-0.4, 0.5, fine + 0.4 * n1); C.col = np.clip(C.col * (1 + 0.05 * rub)[:, None], 0, 1); C.alpha *= 1 - 0.10 * rub; e = Ll - 0.112 - q; C.seam(e - 0.014, onleg * (e < 0.03) * 1.0, groove=0.0006, ridge=0, stitch=(0.0, 0.003), thread=th, run=al * 0.05)
        stain = ss(0.35, 0.75, X.noise3(p, 0.040, 91, 3)) * onleg * 0.55 * ss(-0.35, 0.05, q); C.col *= 1 - stain[:, None] * np.array([0.34, 0.36, 0.38]); dust = ss(Ll - 0.30, Ll - 0.10, q) * onleg * ss(-0.3, 0.7, big + 0.5 * fine) * 0.35; C.col = C.col * (1 - dust[:, None]) + dust[:, None] * np.array([0.80, 0.72, 0.60]); C.alpha *= 1 - 0.4 * dust
    grime = ss(0.40, 0.85, X.noise3(p, 0.055, 95, 3)) * 0.35; C.col *= 1 - grime[:, None] * np.array([0.22, 0.25, 0.28]); C.col *= (0.82 + 0.18 * C.ao)[:, None]; C.col *= (1 - 0.24 * np.exp(-(C.seamd / 0.0012) ** 2))[:, None]


def patch(C, u, v, r, where, kind):
    """Round embroidered badge with a merrowed edge: our half sun, a wing, a jet."""
    w = where * 1.0; d = np.hypot(u, v); a = np.arctan2(v, u); m = ss(r + 0.0003, r - 0.0003, d) * w
    if m.max() < 0.5: return
    x, y = u / r, v / r; sat = 0.5 + 0.5 * np.sin((u + v) * 2 * np.pi / 0.0016); base = {"sun": NAVY * 1.0, "wing": np.array([0.90, 0.86, 0.76]), "jet": np.array([0.24, 0.42, 0.44])}[kind]; C.lay(base * (0.95 + 0.08 * sat)[:, None], m, 0.0010, 0, 0.75); f = lambda q, s=0.02: ss(-s, s, q); g = lambda col, q: C.lay(np.array(col) * (0.94 + 0.10 * sat)[:, None], f(q) * m, 0.0003, 0, 0.7)
    if kind == "sun":
        g([0.93, 0.45, 0.13], np.minimum(0.56 - np.hypot(x, y - 0.02), y - 0.02))
        for k in range(3): g(NAVY * 1.0, np.minimum(0.030 - np.abs(y - 0.10 - 0.15 * k), 0.56 - np.abs(x)))
        g([0.92, 0.86, 0.72], np.minimum(np.minimum(-0.02 - y, y + 0.66), -y * 0.55 + 0.05 - np.abs(x - 0.10 * np.sin(y * 5)))); g(NAVY * 1.0, np.minimum(0.030 - np.abs(x - 0.10 * np.sin(y * 5)), np.sin(y * 26)) * (y < -0.05) - (y >= -0.05))
    elif kind == "wing":
        for sg in (1, -1): g(NAVY * 1.0, np.minimum(np.minimum(0.17 - 0.20 * np.abs(x) - np.abs(y - 0.20 * np.abs(x) + 0.02), 0.78 - np.abs(x)), x * sg - 0.12)); 
        g([0.88, 0.34, 0.10], 0.23 - np.hypot(x, y)); g([0.93, 0.89, 0.80], np.minimum(0.13 - np.hypot(x, y), y))
    else:
        t = (x + y) / math.sqrt(2), (x - y) / math.sqrt(2); g([0.93, 0.89, 0.80], np.minimum(0.15 * np.clip(1.0 - (t[0] + 0.55) / 1.25, 0, 1) + 0.03 - np.abs(t[1]), np.minimum(0.62 - t[0], t[0] + 0.48))); g([0.93, 0.89, 0.80], np.minimum(0.44 - 0.75 * (t[0] + 0.40) - np.abs(t[1]), np.minimum(t[0] + 0.40, 0.10 - t[0] + 0.0)))
        for o in (-0.13, 0.13): g([0.93, 0.45, 0.13], np.minimum(0.055 * np.clip((t[0] + 0.80) / 0.3, 0, 1) - np.abs(t[1] - o), -0.50 - t[0]))
    rim = ss(0.0021, 0.0015, np.abs(d - r + 0.0018)) * w; C.lay(({"sun": np.array([0.92, 0.45, 0.13]), "wing": np.array([0.86, 0.33, 0.10]), "jet": np.array([0.93, 0.89, 0.80])}[kind]) * (0.85 + 0.18 * np.sign(np.sin(a * r * 2 * np.pi / 0.0018)))[:, None], rim, 0.0007, 0, 0.75); C.cav *= 1 - 0.4 * np.exp(-((d - r - 0.0008) / 0.0010) ** 2) * w
