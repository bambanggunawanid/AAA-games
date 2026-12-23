"""Dresses a posed body: garments, shoes, hair, hats, glasses and props as detailed meshes (stage `make` of fans.py)."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
import rider_lib as R
import fans_kit as K
from fans_kit import ss, unit, mesh, merge, take, clip, grid, box, lathe, frame, marching, capsule_d, tube_d, smin, ellipsoid_d, transform
from rider_skin import ray_hidden, spread_rings
from rider_lib import log


class Piece(dict):
    """name, kind (how it is painted), m (detailed mesh), tris (budget at LOD0), dens (texture density), low (own light mesh) or None"""


def polar(v, c, bins=72):
    """Largest radius per direction."""
    d = v[:, :2] - c; b = ((np.arctan2(d[:, 1], d[:, 0]) + math.pi) / (2 * math.pi) * bins).astype(int) % bins; r = np.zeros(bins); np.maximum.at(r, b, np.linalg.norm(d, axis=1)); i = np.where(r > 0)[0]; return np.interp(np.arange(bins), i, r[i], period=bins)


class Maker:
    def __init__(self, B: K.Body):
        self.B, self.spec = B, B.spec; self.k = B.spec["height"] / 1.75; self.full, self.W, self.inner = B.full(1); self.pieces = []; r = B.rig; self.S, self.E, self.Wr = (r.head(f"{q}_l") for q in ("upperarm", "lowerarm", "hand")); self.neck = r.head("neck_01"); n = r.names
        g = lambda *ks: self.W[:, [i for i, q in enumerate(n) if any(q.startswith(k) for k in ks)]].sum(1)
        self.armw = g("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb"); self.legw = g("thigh", "calf", "foot", "ball"); self.headw = g("head"); self.handw = g("hand", "index", "middle", "ring", "pinky", "thumb"); self.uparm = g("upperarm")
        p = self.full["p0"]; mid = (np.abs(p[:, 0]) < 0.006) & (self.legw > 0.2) & (p[:, 2] > 0.3 * B.spec["height"]); self.crotch = p[mid, 2].min() if mid.any() else 0.46 * B.spec["height"]; self.waist = r.head("spine_01")[2] + 0.055 * self.k; self.skin_solid = (B.v[:B.nb], R.tri_of(B.f[~B.inner]))
        self.rng = np.random.default_rng(B.spec["seed"]); self.C0 = np.array([0, B.H.cy, B.H.eye[2]]); self.hs = B.hs

    def add(self, name, kind, m, tris, dens=1.0, low=None, **kw): self.pieces.append(Piece(name=name, kind=kind, m=m, tris=tris, dens=dens, low=low, **kw)); return m

    # ------------------------------------------------------------------ garments cut from the body
    def along(self, p):
        """Metres from the shoulder along the arm, mirrored."""
        q = p * np.where(p[:, :1] < 0, -1, 1) ** np.array([1, 0, 0]); a, b, c = self.S, self.E, self.Wr; L = np.linalg.norm(b - a); t1 = (q - a) @ unit(b - a); t2 = (q - b) @ unit(c - b); return np.where(t1 < L, t1, L + np.maximum(t2, 0) * 1.0 + np.minimum(t2, 0) * 0), L

    def top(self, sleeve, hem, neck="crew", ease=0.020, sleeve_ease=0.018, cuff=0.0, slack=1.0, frames=26, grow=0.02, solids=(), wind=(0.6, 0.4, 0), extend=0.0, armhole=False, sim=True, tight_hem=False, bend=0.5):
        """T-shirt, tank top, hoodie or blouse. sleeve: length along the arm; hem: height of the lower edge in the A-pose."""
        k = self.k; p = self.full["p0"]; t, L = self.along(p); A = self.armw; far = np.full(len(p), 1.0); nk = self.neck; inn = np.zeros(len(p), bool); inn[self.full["f"][self.inner].ravel()] = True
        s = np.minimum(p[:, 2] - hem, np.where(A > 0.5, sleeve - t, far)) if not armhole else p[:, 2] - hem
        rx, df, db = (np.array(q) * k for q in dict(crew=(0.080, 0.052, 0.012), hood=(0.088, 0.060, 0.012), scoop=(0.100, 0.120, 0.075), collar=(0.076, 0.030, 0.006))[neck]); x = np.abs(p[:, 0]); at = (np.abs(x - rx) < 0.008) & (self.headw < 0.3) & (A < 0.5); zc = p[at, 2].max() - 0.004; fr = ss(0.03, -0.03, p[:, 1] - nk[1]); drop = (db + (df - db) * fr) * np.sqrt(np.clip(1 - (x / rx) ** 2.4, 0, 1))
        s = np.minimum(s, np.maximum(x - rx, zc - drop - p[:, 2])); s = np.where((self.headw > 0.5) | inn, np.minimum(s, -0.002), s)
        if neck == "collar": zv = self.S[2] - 0.115 * k; s = np.minimum(s, np.where(fr > 0.6, np.maximum(x - 0.36 * np.clip(p[:, 2] - zv, 0, 1), zv - p[:, 2]), far))
        if armhole: s = np.minimum(s, 0.128 * k + np.minimum(0.10 * k * np.clip((self.S[2] - 0.010 * k - p[:, 2]) / (0.125 * k), 0, 2) ** 2, 0.098 * k) - x)
        m = dict(self.full); m["ed"] = np.clip(s, 0, 0.2); m["leg"] = None; m.pop("leg"); m = K.biggest(clip(m, s)); S = R.Surface(*self.skin_solid); t2, _ = self.along(m["p0"]); arm = np.maximum(m["wr"], m["wl"]); on = np.clip(arm * 3, 0, 1)
        e = ease + (sleeve_ease - ease) * on
        if cuff: near = ss(cuff + 0.03, cuff - 0.005, sleeve - t2) * (t2 > L); e = e + (0.004 - e) * near
        if tight_hem: near = ss(0.075, 0.035, m["p0"][:, 2] - hem) * (1 - on); e = e + (0.008 - e) * near
        tight = ss(0.09, 0.02, self.S[2] + 0.03 - m["p0"][:, 2]) * (1 - on); v = K.inflate(m, e * (1 - 0.65 * tight), 5, S, 0.005)
        zc = self.B.at("spine_03")[2] + 0.04 * k
        if not armhole:
            vh = K.hang(v, zc, arm < 0.02, slack)
            if tight_hem: near = (ss(0.13, 0.03, m["p0"][:, 2] - hem) * (1 - on))[:, None]; vh = vh * (1 - near) + v * near
            v = vh
        m["v"] = v
        if extend:                                                       # a long shirt goes on below the hips as a free tube
            loops = [q for q in R.boundary_loops(m["f"])]; L0 = max(loops, key=lambda q: -m["p0"][q, 2].mean()); a = m["v"][L0]; out = a - a.mean(0); out[:, 2] = 0; out /= np.linalg.norm(out, axis=1, keepdims=True); n = int(extend / 0.014); a = a * [1, 1, 0] + [0, 0, a[:, 2].mean()] ; a = 0.6 * a + 0.2 * (np.roll(a, 1, 0) + np.roll(a, -1, 0)); m["v"][L0] = a
            G = np.stack([a + (0, 0, -extend * i / n) + out * 0.10 * extend * i / n for i in range(n + 1)]); c = a[:, :2].mean(0); leg = np.vstack([self.skin_solid[0]] + [s_[0] for s_ in solids])
            for i in range(1, n + 1):                                    # clear of hips and thighs from the start
                w = leg[(np.abs(leg[:, 2] - G[i, 0, 2]) < 0.012) & (np.linalg.norm(leg[:, :2] - c, axis=1) < 0.30)]; d_ = G[i, :, :2] - c; r_ = np.linalg.norm(d_, axis=1); pr = polar(w, c) + 0.016; pr = np.maximum(pr, 0.5 * (np.roll(pr, 2) + np.roll(pr, -2))); need = np.interp(np.arctan2(d_[:, 1], d_[:, 0]), (np.arange(72) + .5) / 72 * 2 * math.pi - math.pi, pr, period=2 * math.pi); r2 = np.maximum(r_, need); r2 = np.maximum(r2, np.linalg.norm(G[i - 1, :, :2] - c, axis=1) * 0.995); G[i, :, :2] = c + d_ * (r2 / r_)[:, None]
            q = m["p0"][L0]; P = np.stack([q + (0, 0, -extend * i / n) for i in range(n + 1)]); g = grid(G, True, uvbox=(2.0, 0.0, 2.75, 0.18), p0=P); g["ed"] = np.repeat(extend * (1 - np.arange(n + 1) / n), len(L0)); f0 = g["f"][0]; 
            if np.cross(g["v"][f0[1]] - g["v"][f0[0]], g["v"][f0[2]] - g["v"][f0[0]]) @ out[f0[0] % len(L0)] < 0: g["f"] = g["f"][:, ::-1]; g["uv"] = g["uv"][:, ::-1]
            m = K.weld(merge([m, g]))
        if sim:
            pin = ss(self.S[2] - 0.075 * k, self.S[2] - 0.030 * k, m["p0"][:, 2]) if armhole else None
            if tight_hem: pin = ss(0.05, 0.03, m["p0"][:, 2] - hem) * (np.maximum(m["wr"], m["wl"]) < 0.02) * 1.0; pin = np.maximum(pin, (cuff > 0) * ss(cuff, cuff - 0.01, sleeve - self.along(m["p0"])[0]) * (np.maximum(m["wr"], m["wl"]) > 0.6))
            m["v"] = K.drape(m, [self.skin_solid, *solids], frames, pin, bend=bend, wind=tuple(8 * np.array(wind)), grow=grow)
        for q in ([self.skin_solid] + list(solids)): m["v"] = K.push_out(m["v"], R.Surface(*q), 0.003)
        m["v"] = R.smooth(m["v"], R.edges_of(m["f"]), 2, 0.5, taubin=True); return m

    def legs(self, hem, ease=0.014, hem_ease=0.02, rise=0.0, frames=24, grow=0.02, solids=(), sim=True, belt=0.004):
        """Shorts and trousers: from the waist to the height `hem`."""
        p = self.full["p0"]; zt = self.waist - 0.035 * self.k + rise; inn = np.zeros(len(p), bool); inn[self.full["f"][self.inner].ravel()] = True; s = np.minimum(np.where(self.armw > 0.3, -1, zt - p[:, 2]), p[:, 2] - hem); s = np.where(inn, -1, s); m = dict(self.full); m["ed"] = np.clip(s, 0, 0.2); m = K.biggest(clip(m, s), 0.3); q = m["p0"]
        e = ease + (hem_ease - ease) * ss(self.crotch + 0.04, hem, q[:, 2]); e = e + (belt - e) * ss(zt - 0.10, zt - 0.02, q[:, 2]); S = R.Surface(*self.skin_solid); m["v"] = K.inflate(m, e, 7, S, 0.004); crease = np.exp(-(q[:, 0] / 0.030) ** 2) * ss(self.crotch - 0.03, self.crotch + 0.02, q[:, 2]) * ss(zt, zt - 0.03, q[:, 2]); m["v"] = K.push_out(R.smooth(m["v"], R.edges_of(m["f"]), 40, 0.5, crease), S, 0.003)
        if sim: m["v"] = K.drape(m, [self.skin_solid, *solids], frames, ss(zt - 0.055, zt - 0.025, q[:, 2]), grow=grow, wind=(3, 2, 0))
        for w in ([self.skin_solid] + list(solids)): m["v"] = K.push_out(m["v"], R.Surface(*w), 0.003)
        m["v"] = R.smooth(m["v"], R.edges_of(m["f"]), 2, 0.5, taubin=True); return m

    def skirt(self, zw, length, flare, pleats, amp, frames=40, wind=(10, 6, 0), over=0.008):
        """A tube from the waist, wide at the hem, that falls into folds."""
        v = self.B.v[:self.B.nb]; tor = self.B.wsum("spine", "pelvis", "thigh", "calf")[:self.B.nb] > 0.6; q = v[tor & (np.abs(v[:, 2] - zw) < 0.02)]; c = 0.5 * (q[:, :2].min(0) + q[:, :2].max(0)); n = 132; rows = int(length / 0.017); th = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / 2; b = (th % (2 * math.pi)); r0 = None; G = []; P = []
        for i in range(rows + 1):
            z = zw - length * i / rows; w = v[tor & (np.abs(v[:, 2] - z) < 0.025)]; r = polar(w, c); r = np.interp(((th + math.pi) % (2 * math.pi)) / (2 * math.pi) * 72 - .5, np.arange(72), r, period=72); kk = np.hanning(17)[1:-1]; r = np.convolve(np.r_[r[-7:], r, r[:7]], kk / kk.sum(), "valid") + over
            if r0 is None: r0 = r; rw = float(r.mean()) + 0.45 * flare * length
            t = i / rows; fall = np.maximum(r, r0 + flare * (zw - z)); r0 = np.maximum(fall - flare * (zw - z), r0); w = ss(0.02, 0.35, t); rr = fall * (1 + amp * w * (np.sin(pleats * th + 0.8 * np.sin(3 * th)) * 0.7 + 0.3 * np.sin(1.7 * pleats * th + 1.0)))
            G.append(np.stack([c[0] + rr * np.cos(th), c[1] + rr * np.sin(th), np.full(n, z)], 1)); P.append(np.stack([np.cumsum(np.r_[0, np.full(n - 1, rw * 2 * math.pi / n)]), np.full(n, 1.0), np.full(n, -length * t)], 1))
        m = grid(np.array(G), True, flip=True, p0=np.array(P)); m["ed"] = np.repeat(length * (1 - np.arange(rows + 1) / rows), n); fc = m["f"][0]; nn = np.cross(m["v"][fc[1]] - m["v"][fc[0]], m["v"][fc[2]] - m["v"][fc[0]])
        if nn[:2] @ (m["v"][fc[0], :2] - c) < 0: m["f"] = m["f"][:, ::-1]; m["uv"] = m["uv"][:, ::-1]
        pin = np.repeat((np.arange(rows + 1) < 2) * 1.0, n); m["v"] = K.drape(m, [self.skin_solid], frames, pin, wind=wind, bend=0.25, mass=0.2, grow=0.0); m["v"] = K.push_out(m["v"], R.Surface(*self.skin_solid), 0.004); m["v"] = R.smooth(m["v"], R.edges_of(m["f"]), 2, 0.5, taubin=True); return m

    def collar(self, m, width=0.042, stand=0.022):
        """A folded shirt collar along the neck edge of a finished shirt."""
        loops = R.boundary_loops(m["f"]); hz = self.B.at("neck_01")[2]; L = min(loops, key=lambda q: abs(m["v"][q].mean(0)[2] - hz) + abs(m["v"][q].mean(0)[0])); a = m["v"][L]; c = a.mean(0); th = np.arctan2(a[:, 0] - c[0], a[:, 1] - c[1]); o = np.argsort(th); a = a[o]; th = th[o]; t = np.linspace(-2.62, 2.62, 60)
        q = np.stack([np.interp(t, th, a[:, j], period=2 * math.pi) for j in range(3)], 1); e = np.stack([np.arange(59), np.arange(1, 60)], 1); q = R.smooth(q, e, 6, 0.5); out = q - c; out[:, 2] = 0; out /= np.linalg.norm(out, axis=1, keepdims=True); fr = ss(1.5, 2.6, np.abs(t))[:, None]; up = np.array([0, 0, 1.0])
        w = width * self.k * (1 + 0.45 * fr); st = stand * self.k * (1 - 0.75 * fr); G = np.stack([q - out * 0.003 - up * 0.004, q + up * st + out * 0.001, q + up * (st + 0.002) + out * 0.007, q + out * (0.012 + 0.45 * w) + up * (st - 0.62 * w), q + out * (0.014 + 0.80 * w) + up * (st - 0.95 * w)]); g = grid(G, False, uvbox=(0, 0, 1, 0.2)); n = R.vertex_normals(g["v"], g["f"]); j = 60 * 3 + 30
        if n[j] @ out[30] < 0: g["f"] = g["f"][:, ::-1]; g["uv"] = g["uv"][:, ::-1]
        back = dict(g); back["f"] = g["f"][:, ::-1]; back["uv"] = g["uv"][:, ::-1]; back["v"] = g["v"] - R.vertex_normals(g["v"], g["f"]) / np.maximum(np.linalg.norm(R.vertex_normals(g["v"], g["f"]), axis=1, keepdims=True), 1e-9) * 0.0025; g["v"][:] = K.push_out(g["v"], R.Surface(m["v"], m["f"]), 0.004); return g, merge([g, back])

    # ------------------------------------------------------------------ shoes
    def shoe(self, s, kind, h=0.0045):
        B = self.B; w = B.wsum(f"foot_{s}", f"ball_{s}", f"calf_{s}"); w = w[:B.nb]; k = self.k; a = B.at(f"foot_{s}"); keep = (w > 0.5) & (np.linalg.norm(B.v[:B.nb, :2] - a[:2], axis=1) < 0.26) & (B.v[:B.nb, 2] < 0.24); f = R.tri_of(B.f); f = f[keep[f].all(1)]; v, f, _ = R.compact(B.v[:B.nb], f); S = R.Surface(v, f); low = v[v[:, 2] < B.spec.get("sole", .024) + 0.030]
        yaw = B.spec["pose"].get("yaw_" + s, 0); M = np.eye(4); M[:3, :3] = R.rot("z", yaw); M[:3, 3] = (a[0], a[1], 0); Mi = np.linalg.inv(M); foot = cKDTree(low[:, :2]); lo = v.min(0) - 0.03; hi = v.max(0) + 0.03; lo[2] = -0.006; zt = 0.088 * k + 0.020; hi[2] = zt + 0.02
        def field(P):
            d2, _ = foot.query(P[:, :2]); q = P @ Mi[:3, :3].T + Mi[:3, 3]; c, n, d = S.signed(P); toe = ss(-0.05, -0.13, q[:, 1]); up = d - (0.0085 + 0.004 * toe); up = np.maximum(up, P[:, 2] - (zt + 0.012 * ss(0.0, 0.05, q[:, 1]) - 0.018 * ss(0.0, -0.06, q[:, 1]))); up = np.maximum(up, 0.006 - P[:, 2])
            th = 0.026 + 0.006 * ss(0.0, 0.06, q[:, 1]); sole = np.maximum(d2 - 0.0125, np.abs(P[:, 2] - th / 2) - th / 2); return smin(up, sole, 0.004) if kind == "sneaker" else sole * 1.0 + 0.0035
        m = marching(field, lo, hi, h, 0.8); m["p0"] = m["v"] @ Mi[:3, :3].T + Mi[:3, 3]; m["p0"][:, 0] *= 1 if s == "l" else -1; return m

    # ------------------------------------------------------------------ head: coordinates in units of an adult head round the eye line
    def rel(self, p): return (p - self.C0) / self.hs

    def head_out(self, m, kind=None): m["p0"] = self.rel(m["v"]); return transform(m, self.B.Gh)

    LINE = ([-0.12, -0.095, -0.075, -0.058, -0.042, -0.030, -0.012, 0.004, 0.022, 0.040, 0.065, 0.12], [0.074, 0.070, 0.062, 0.046, 0.016, -0.012, -0.006, 0.010, -0.010, -0.045, -0.082, -0.094])

    def hair(self, style):
        B, hs = self.B, self.hs; v, f = B.v0[:B.nb], R.tri_of(B.f[~B.inner]); H = B.H; ear = (np.abs(v[:, 0]) > H.ear_lo[0] + 0.004 * hs) & (v[:, 1] > H.ear_lo[1] - 0.002) & (v[:, 1] < H.ear_hi[1] + 0.004) & (v[:, 2] > H.ear_lo[2]) & (v[:, 2] < H.ear_hi[2] + 0.002); hd = (B.wsum("head", "neck")[:B.nb] > 0.5) & ~ear; f = f[hd[f].all(1)]; vv, ff, _ = R.compact(v, f); S = R.Surface(vv, ff); seed = B.spec["seed"]; N = lambda q, sc, sd, o=2: K.X.noise3(q, sc, seed * 7 + sd, o)
        lines = np.array(self.LINE[1])
        T = dict(short=(0.017, 0.007, 0.004, 0), mop=(0.026, 0.018, 0.010, 0.022), fringe=(0.024, 0.011, 0.008, 0.028), bun=(0.016, 0.012, 0.004, -0.004), pony=(0.012, 0.009, 0.003, 0), grey=(0.012, 0.007, 0.003, -0.004), bald=(0.006, 0.006, 0.002, 0), afro=(0.052, 0.048, 0.010, 0.004))[style]; a, b, no, fr = T
        def field(P):
            q = self.rel(P); c, n, d = S.signed(P); d = d / hs; side = ss(0.075, 0.035, q[:, 2]); t = a + (b - a) * side; dirn = np.arctan2(q[:, 0], q[:, 1]); cl = np.sin(dirn * 21 + 3 * N(q, 0.05, 1)) * 0.5 + N(q * (1, 1, 0.5), 0.016, 2)
            no_ = no
            if self.spec["hat"] in ("cap", "bucket", "flatcap"): t = np.where(q[:, 2] > 0.030, np.minimum(t, 0.007), t); no_ = no * ss(0.040, 0.020, q[:, 2])
            t = t + no_ * 0.55 * cl; line = np.interp(q[:, 1], self.LINE[0], lines) - fr * ss(-0.045, -0.075, q[:, 1]) * (0.75 + 0.35 * np.sin(q[:, 0] * 90 + seed))
            if style in ("afro",): t = t * ss(-0.118, -0.070, q[:, 1]) + 0.012; line = line - 0.004
            t = t * np.sqrt(np.clip((q[:, 2] - line) / dict(afro=0.050, mop=0.012, fringe=0.012).get(style, 0.020), 0, 1)); edge = line - q[:, 2] + 0.003 * N(q, 0.012, 3); D = np.maximum(d - t, edge * 0.75); D = smin(D, D + 0.0, 0.001) if False else D;
            if style == "bald": D = np.maximum(D, q[:, 2] - 0.045)
            if style == "bun": D = smin(D, ellipsoid_d(q, (0, 0.098, 0.066), (0.036, 0.032, 0.034)) + 0.004 * np.sin(q[:, 2] * 260 + q[:, 0] * 160) * 0.6, 0.010)
            if style == "pony":
                p = np.array([(0, .078, .060), (0.002, .112, .066), (0.010, .138, .030), (0.026, .142, -.030), (0.046, .132, -.090), (0.060, .118, -.140), (0.066, .110, -.172)]); D = smin(D, tube_d(q, p, [.014, .017, .024, .027, .023, .015, .004]) + 0.0035 * np.sin(np.arctan2(q[:, 0] - .03, q[:, 1] - .13) * 9 + q[:, 2] * 60), 0.006)
            return D * hs
        lo = self.C0 + np.array([-0.15, -0.16, -0.20 if style == "pony" else -0.13]) * hs; hi = self.C0 + np.array([0.15, 0.20, 0.21 if style == "afro" else 0.175]) * hs; return self.head_out(self.shell(marching(field, lo, hi, 0.0042 * hs, 0.9), S, 0.30 if style == "bald" else 0.06))

    def shell(self, m, S, least=0.3):
        """Only what lies outside the skull (or just under the skin) is worth triangles."""
        d = S.signed(m["v"])[2]; return K.biggest(take(m, np.where((d > -0.004 * self.hs)[m["f"]].any(1))[0]), least)

    def beard(self):
        B, hs = self.B, self.hs; v, f = B.v0[:B.nb], R.tri_of(B.f[~B.inner]); S = R.Surface(v, f); N = lambda q, sc, sd: K.X.noise3(q, sc, sd, 2)
        def field(P):
            q = self.rel(P); c, n, d = S.signed(P); d /= hs; x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]; line = np.interp(x, [0, 0.022, 0.030, 0.045, 0.060, 0.075, 0.09], [-0.054, -0.056, -0.062, -0.050, -0.022, 0.0, 0.004]); lips = 1 - np.sqrt((x / 0.026) ** 2 + ((z + 0.074) / 0.0125) ** 2)
            t = (0.0095 + 0.010 * ss(-0.075, -0.105, z) * ss(0.05, 0.02, x)) * (1 + 0.3 * N(q, 0.010, 5)); D = np.maximum.reduce([d - t, (z - line) * 0.8, lips * 0.012, y + 0.018 + 0.2 * (z + 0.05), -0.128 - z]); return D * hs
        lo = self.C0 + np.array([-0.10, -0.15, -0.14]) * hs; hi = self.C0 + np.array([0.10, 0.02, 0.02]) * hs; return self.head_out(self.shell(marching(field, lo, hi, 0.0036 * hs, 1.2), S))

    def mustache(self):
        hs = self.hs; S = R.Surface(self.B.v0[:self.B.nb], R.tri_of(self.B.f[~self.B.inner]))
        def field(P): q = self.rel(P); c, n, d = S.signed(P); x = np.abs(q[:, 0]); z = q[:, 2] - (-0.0565 - 0.20 * x - 5 * x * x); return np.maximum.reduce([d / hs - 0.0085 * ss(0.040, 0.020, x) - 0.001, np.abs(z) - 0.0065 * ss(0.044, 0.018, x) - 0.001, x - 0.038, q[:, 1] + 0.05]) * hs
        lo = self.C0 + np.array([-0.05, -0.15, -0.09]) * hs; hi = self.C0 + np.array([0.05, -0.05, -0.03]) * hs; return self.head_out(self.shell(marching(field, lo, hi, 0.0022 * hs, 1.2), S))

    def ring(self, th, e, z, kx=1.0): H, hs = self.B.H, self.hs; return np.stack([(H.sx + e * hs) * kx * np.sin(th), H.cy - (H.sy + e * hs) * np.cos(th), H.eye[2] + np.broadcast_to(z, th.shape) * hs], -1)         # angle 0 = forehead

    def hat(self, style, n):
        """Hats as lattices round the skull; n points round the head."""
        hs = self.hs; top = (self.B.H.top - self.B.H.eye[2]) / hs; th = np.linspace(-math.pi, math.pi, n, endpoint=False); fine = n > 30; ms = []; tilt = lambda a: 0.012 * np.cos(a); hair = 0.014
        def dome(z0, h, e, rows, flat=2.3, lift=0.0):
            G = []
            for t in np.linspace(0, 1, rows): a = t * math.pi / 2; k = max(math.cos(a), 1e-3) ** (2 / flat); q = self.ring(th, e, 0); c = np.array([0, self.B.H.cy, 0]); q[:, :2] = c[:2] + (q[:, :2] - c[:2]) * k; q[:, 2] = self.B.H.eye[2] + hs * (z0 + tilt(th) * (1 - t) + lift * t + (h - z0) * math.sin(a) ** (2 / flat)); G.append(q)
            return np.array(G)
        def brim(a0, a1, m, length, z, drop, e, rows):
            a = np.linspace(a0, a1, m); G = []
            for t in np.linspace(0, 1, rows): u = a / max(abs(a0), 1e-6); w = np.sqrt(np.clip(1 - np.abs(u) ** 2.6, 0, 1)); q = self.ring(a, e, z + tilt(a)); d = np.array([0, -1.0, 0]) * 1.0; out = q + d * (length * hs * t * w)[:, None]; out[:, 2] -= hs * (drop * t * w + 0.030 * np.abs(u) ** 2 * t * (0.3 + 0.7 * w)); G.append(out)
            return np.array(G)
        both = lambda G, thick: merge([grid(G, False, True, (0.0, 0.55, 0.45, 0.95)), grid(G - (0, 0, thick * hs), False, False, (0.5, 0.55, 0.95, 0.95))])
        r = 9 if fine else 4; bn = 25 if fine else 7; br = 6 if fine else 3
        if style == "cap": ms = [grid(dome(0.040, top + 0.022, hair, r + 1), True, False, (0, 0, 1, .5)), both(brim(-1.05, 1.05, bn, 0.074, 0.041, 0.018, hair - 0.001, br), 0.003)]
        elif style == "visor": q = np.array([self.ring(th, e, z + tilt(th)) for e, z in ((0.0145, 0.036), (0.0165, 0.050), (0.0145, 0.068))]); ms = [grid(q, True, False, (0, 0, 1, .2)), both(brim(-1.05, 1.05, bn, 0.076, 0.038, 0.020, 0.014, br), 0.003)]
        elif style == "bucket":
            G = [self.ring(th, e, z + tilt(th) + 0.006 * np.sin(th * 3 + 1) * w) for e, z, w in ((0.072, -0.004, 1.0), (0.040, 0.018, 0.5), (0.016, 0.040, 0))]; D = dome(0.042, top + 0.020, 0.015, r, 4.2); ms = [grid(np.concatenate([np.array(G), D]), True, False, (0, 0, 1, .8)), grid(np.array(G[:2] + [G[2]]) - (0, 0, 0.003 * hs), True, True, (0, .82, 1, 1))]
        elif style == "flatcap":
            G = dome(0.032, top + 0.013, 0.016, r + 1, 2.5); c = np.array([0, self.B.H.cy, 0]); w = np.sin(np.linspace(0, 1, r + 1) * math.pi)[:, None]; G[..., 1] += -0.020 * hs * np.linspace(0, 1, r + 1)[:, None] * 1.0; G[..., :2] = c[:2] + (G[..., :2] - c[:2]) * (1 + 0.07 * w[..., None]); G[..., 2] += -0.020 * hs * np.clip(np.cos(th), 0, 1) * np.linspace(0, 1, r + 1)[:, None] * (1 - 0.3 * w); ms = [grid(G, True, False, (0, 0, 1, .5)), both(brim(-0.95, 0.95, bn, 0.040, 0.030, 0.014, 0.015, br), 0.004)]
        m = merge(ms); c = self.C0 + (0, 0, 0.05 * hs); g = grid(np.zeros((2, 2, 3)))
        for x in ms:                                                       # outward winding of the closed parts
            pass
        return self.head_out(m)

    def glasses(self, style, fine):
        H, hs = self.B.H, self.hs; n = 20 if fine else 8; a = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / n; ms = []; y0 = H.eye[1] - 0.0205 * hs; rx, rz, fw = dict(sun=(.0290, .0200, .0030), round=(.0235, .0225, .0026), black=(.0265, .0195, .0036))[style]; pw = dict(sun=2.7, round=2.0, black=3.2)[style]; ex = H.eye[0] * 1.02
        def pt(s, x, z, off=0.0): return np.stack([s * (ex + x * hs), y0 + 0.9 * np.maximum(ex + x * hs - ex, 0) ** 2 / (0.05 * hs) + 0.16 * np.maximum(x, 0) * hs - off * hs + 0 * z, H.eye[2] + (z - 0.003) * hs], -1)
        S = lambda t: np.sign(t) * np.abs(t) ** (2 / pw)
        for s in (1, -1):
            ring = lambda k, off: pt(s, S(np.cos(a)) * (rx + k), S(np.sin(a)) * (rz + k), off); ms.append(grid(np.stack([ring(fw, 0.0), ring(fw * .6, 0.003), ring(0, 0.0022)]), True, s > 0, (0, 0, 1, .15)))
            if style == "sun": c = ring(0, 0.0018); ms.append(grid(np.stack([c, np.repeat(c.mean(0)[None] - (0, 0.002 * hs, 0), n, 0)]), True, s > 0, (0, .2, 1, .6)))
            p = pt(s, np.array(rx + fw * .5), np.array(0.007), 0.001); e = np.array([s * (H.ear_hi[0] * 0.5 + H.ear_lo[0] * 0.5 + 0.002), H.ear_lo[1] + 0.008, H.eye[2] + 0.010 * hs]); mid = 0.5 * (p + e); mid[0] = s * max(abs(p[0]), abs(e[0])) ; L = np.stack([p, mid, e]); w = np.array([0, 0, 0.0030 * hs]); ms.append(grid(np.stack([L - w, L + w]), False, s < 0, (0, .7, .4, .8)))
        b = np.stack([pt(1, np.full(3, -(ex / hs)) + np.array([-1, 0, 1]) * (ex / hs - rx) , np.array([.004, .007, .004]), 0.002)]); b = b[0]; b[:, 0] = np.array([-1, 0, 1]) * (ex - rx * hs); b[:, 1] = y0 - 0.002 * hs; w = np.array([0, 0, 0.0022 * hs]); ms.append(grid(np.stack([b - w, b + w]), False, False, (.5, .7, .6, .8))); m = K.weld(merge(ms)) if False else merge(ms); return self.head_out(m)

    def earrings(self):
        H, hs = self.B.H, self.hs; ms = []
        for s in (1, -1):
            a = np.linspace(0, 2 * math.pi, 12, endpoint=False); o = np.array([s * (H.ear_lo[0] + 0.012 * hs), (H.ear_lo[1] + 0.012), H.ear_lo[2] - 0.012 * hs]); G = np.stack([o + np.stack([0 * a + s * w, r * np.cos(a), r * np.sin(a)], 1) * hs for r, w in ((0.016, 0), (0.0145, 0.002), (0.0130, 0))]); ms.append(grid(G, True, s < 0, (0, 0, 1, .15)))
        return self.head_out(merge(ms))

    # ------------------------------------------------------------------ soft loops
    def scarf(self, tails=True):
        k = self.k; n = self.B.at("neck_01"); c = n + np.array([0, -0.004, 0.030]) * k; a = np.linspace(0, 2 * math.pi, 26); S = R.Surface(*self.solid_all()); L1 = c + np.stack([0.078 * k * np.sin(a), 0.082 * k * np.cos(a) - 0.010 * k, (0.012 * np.cos(a) - 0.010) * k], 1); L2 = c + np.stack([0.086 * k * np.sin(a + 0.3), 0.090 * k * np.cos(a + .3) - 0.016 * k, (0.028 * np.cos(a) - 0.034) * k], 1); L1, L2 = (K.push_out(q, S, 0.017 * k, 2) for q in (L1, L2)); T = []
        for x, ln, w in ((0.030, 0.34, 1.0), (-0.028, 0.24, -1.0)):
            p = np.stack([np.full(12, x * k) + 0.018 * k * w * np.sin(np.linspace(0, 2, 12)), np.full(12, c[1] - 0.30), np.linspace(c[2] - 0.035 * k, c[2] - ln * k, 12)], 1); q = S.v; from mathutils.bvhtree import BVHTree; bvh = getattr(self, "_bvh", None) or BVHTree.FromPolygons(S.v.tolist(), S.t.tolist(), all_triangles=True); self._bvh = bvh
            for i in range(12): h = bvh.ray_cast(p[i].tolist(), (0, 1, 0)); p[i, 1] = (h[0][1] if h[0] is not None else c[1] - 0.08) - 0.011
            p[:, 1] = np.minimum.accumulate(p[::-1, 1])[::-1] * 0.3 + p[:, 1] * 0.7; T.append(p)
        def field(P):
            f1 = tube_d(P, L1, 0.021 * k); f2 = tube_d(P, L2, 0.019 * k); D = smin(f1, f2, 0.006)
            if tails:
                for p in T: D = smin(D, tube_d(P, p, np.linspace(0.032, 0.044, 12) * k, ((0, 1, 0), 0.20)), 0.008)
            return D + 0.0016 * np.sin(P[:, 0] * 420 + P[:, 2] * 40 + 3 * K.X.noise3(P, 0.06, 3, 2)) + 0.0022 * K.X.noise3(P, 0.035, 4, 2)
        A = np.vstack([L1, L2] + (T if tails else [])); m = K.biggest(marching(field, A.min(0) - 0.05, A.max(0) + 0.05, 0.0065, 0.8)); return m

    def hood(self):
        k = self.k; n = self.B.at("neck_01"); c = n + np.array([0, 0.006, 0.020]) * k; a = np.linspace(-math.pi, math.pi, 37); bk = 0.5 + 0.5 * np.cos(a); S = R.Surface(*self.solid_all()); p = c + np.stack([(0.082 + 0.030 * bk) * np.sin(a) * k, (0.074 + 0.030 * bk) * np.cos(a) * k - 0.012 * k * (1 - bk), (0.020 * bk - 0.046 * (1 - bk)) * k], 1); p = K.push_out(p, S, 0.012, 2); r = (0.010 + 0.027 * bk ** 1.4) * k; low = p + np.stack([0 * a, 0.030 * bk, -0.060 * bk], 1) * k
        def field(P): D = tube_d(P, p, r); D = smin(D, tube_d(P, low, r * 1.05, ((0, 0.6, 0.35), 0.8)), 0.03 * k); hollow = tube_d(P, p * 0.55 + (c + (0, 0.004, 0.034)) * 0.45, r * 0.8); D = np.maximum(D, -hollow); return D + 0.003 * np.sin(np.arctan2(P[:, 0] - c[0], P[:, 1] - c[1]) * 11) * ss(c[1], c[1] + 0.05, P[:, 1])
        return K.biggest(marching(field, p.min(0) - 0.09, p.max(0) + 0.09, 0.006, 0.9))

    def solid_all(self):
        s = [self.skin_solid] + [(p["m"]["v"], p["m"]["f"]) for p in self.pieces if p["kind"] in ("shirt", "bodice")]; o = np.cumsum([0] + [len(a) for a, _ in s]); return np.vstack([a for a, _ in s]), np.vstack([b + q for (_, b), q in zip(s, o)])

    # ------------------------------------------------------------------ things in the hand
    def prop(self, what):
        B, k = self.B, self.k; g, d, pn, th = B.hand("r"); one = lambda m: dict(m, wr=np.ones(len(m["v"])), wl=np.zeros(len(m["v"])))
        def rod(a, b, r, n, box_): t = unit(b - a); M = frame(a, y=(0, 1, 0.01), z=t); L = np.linalg.norm(b - a); m = lathe([(r * .2, L), (r, L - r * .5), (r, 0), (r * .2, -r * .3)], n, M); m["uv"] = m["uv"] * [box_[2] - box_[0], box_[3] - box_[1]] + box_[:2]; m["p0"] = m["p0"] * [1, 1, 1]; return m
        if what == "sign":                                              # corrugated cardboard, a little bent, on a lath
            up = unit(th * 0.75 + np.array([0, 0.05, 1.0]) * 0.9); a, b = g - up * 0.16, g + up * 0.80; stick = lambda n: rod(a, b, 0.0095, n, (0, 0, .1, 1)); W_, H_ = 0.66, 0.46; o = g + up * 0.60; x = unit(np.array([1.0, 0.05, 0.02])); f = unit(np.cross(x, up)); f = f if f[1] < 0 else -f; x = np.cross(up, f)
            def board(nx, nz):
                u, w = np.meshgrid(np.linspace(-.5, .5, nx), np.linspace(-.5, .5, nz)); c = lambda off: o + (u * W_)[..., None] * x + (w * H_)[..., None] * up + ((0.016 + 0.030 * (u * u * 4) * (0.6 + 0.4 * w) + 0.012 * np.clip(w + u - .55, 0, 1) * 4) * 1.0 - off)[..., None] * f
                q = np.stack([u * W_, 0 * u, w * H_], -1); fr = grid(c(0.0), False, False, (0, 0, 1, 1), q); bk = grid(c(0.006), False, True, (0, 0, 1, 1), q + (0, 1, 0)); ms = [fr, bk]
                rim = lambda P: np.concatenate([P[0], P[1:, -1], P[-1, ::-1][1:], P[1:-1, 0][::-1]]); G = np.stack([rim(c(0.0)), rim(c(0.006))]); r = grid(G, True, True, (0, 0, 1, .01), np.stack([rim(q) + (0, 2, 0)] * 2)); ms.append(r); return ms
            hi, lo = board(25, 19), board(5, 3); fix = lambda ms: [self.outward(m, o) if i == 2 else self.facing(m, f if i == 0 else -f) for i, m in enumerate(ms)]
            hi, lo = fix(hi), fix(lo); self.add("sign", "sign", one(merge(hi)), 0, 1.5, one(merge(lo))); self.add("stick", "wood", one(stick(10)), 0, 0.6, one(stick(4)), far=False)
        if what == "flag":
            up = unit(th * 0.8 + np.array([0.0, 0, 0.8])); a, b = g - up * 0.09, g + up * 0.52; self.add("stick", "wood", one(rod(a, b, 0.0055, 8, (0, 0, .1, 1))), 0, 0.6, one(rod(a, b, 0.0065, 3, (0, 0, .1, 1))), far=False); x = unit(np.array([-0.92, 0.35, -0.10]))
            def cloth(nx, nz):
                u, w = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz)); n = unit(np.cross(up, x)); P = b - up * 0.012 + (u * 0.40)[..., None] * x - ((1 - w) * 0.26 + 0.05 * u * u)[..., None] * up + (u ** 0.7 * (0.030 * np.sin(u * 7.5 + w * 1.2) + 0.012 * np.sin(u * 15 + 2 + w * 3)))[..., None] * n; q = np.stack([u * .40, 0 * u, w * .26], -1)
                return merge([self.facing(grid(P, False, False, (0, 0, 1, 1), q), n), self.facing(grid(P - n * 0.0008, False, True, (0, 0, 1, 1), q + (0, 1, 0)), -n)])
            self.add("flag", "flag", one(cloth(41, 25)), 0, 1.2, one(cloth(7, 3)))
        if what == "phone":
            x = unit(np.cross(d, pn)); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, pn, d; M[:3, 3] = g + d * 0.062 - pn * 0.012; m = box((-0.037, -0.0045, -0.078), (0.037, 0.0045, 0.078), M); self.add("phone", "phone", one(m), 0, 1.6, one(m))
        if what == "bell":                                              # sheet-metal cow bell on a strap
            up = unit(np.array([0, 0, 1.0]) + 0.15 * th); o = g - up * 0.030; M = frame(o, x=(1, 0, 0.05), z=up)
            def bell(n): return lathe([(0.001, 0.0), (0.024, -0.002), (0.030, -0.010), (0.036, -0.050), (0.048, -0.110), (0.052, -0.116), (0.046, -0.114), (0.032, -0.040), (0.001, -0.020)] if n > 12 else [(0.001, 0.0), (0.030, -0.008), (0.050, -0.116), (0.001, -0.040)], n, M, 1.18, 0.78, True)
            self.add("bell", "bell", one(self.outward(bell(28), o - up * 0.05)), 0, 1.5, one(self.outward(bell(7), o - up * 0.05))); a = np.linspace(0, 2 * math.pi, 20, endpoint=False)
            ring = lambda n: (lambda a: grid(np.stack([o + up * 0.030 + (np.cos(a) * 0.040 * r)[:, None] * M[:3, 0] + (np.sin(a) * 0.036 * r)[:, None] * up + M[:3, 1] * w for w, r in ((-0.011, 1), (0.011, 1))]), True, False, (0, 0, 1, .2)))(np.linspace(0, 2 * math.pi, n, endpoint=False)); self.add("strap", "leather", one(self.outward(ring(20), o + up * 0.03)), 0, 0.8, one(self.outward(ring(7), o + up * 0.03)), far=False)
        if what == "foam":                                              # big foam hand with one finger up
            x = unit(np.cross(d, pn)); f = pn; w = B.at("hand_r"); o = w + d * 0.115; s = 1.0; up = d
            def field(P):
                q = np.stack([(P - o) @ x, (P - o) @ f, (P - o) @ up], 1); rb = lambda c, h, r: np.linalg.norm(np.maximum(np.abs(q - c) - (np.array(h) - r), 0), axis=1) + np.minimum(np.max(np.abs(q - c) - (np.array(h) - r), axis=1), 0) - r
                palm = rb((0, 0, 0.010), (0.082, 0.040, 0.095), 0.032); sg = 1 if x[0] * 1 > 0 else -1; idx = rb((0.046 * sg, 0, 0.185), (0.027, 0.034, 0.135), 0.024); D = smin(palm, idx, 0.012)
                for i in range(3): D = smin(D, rb((-0.052 * sg + 0.036 * i * sg * 1.0 - 0.006 * sg, 0.012, 0.090), (0.0185, 0.042, 0.036), 0.016), 0.004) if i < 3 else D
                a = math.radians(38) * sg; qq = q - (0.082 * sg, 0.008, 0.004); r = np.stack([qq[:, 0] * math.cos(a) - qq[:, 2] * math.sin(a), qq[:, 1], qq[:, 0] * math.sin(a) + qq[:, 2] * math.cos(a)], 1); D = smin(D, np.linalg.norm(np.maximum(np.abs(r - (0, 0, 0.035)) - (0.012, 0.018, 0.040), 0), axis=1) - 0.014, 0.010); cuff = rb((0, 0, -0.115), (0.064, 0.042, 0.050), 0.020); return smin(D, cuff, 0.02)
            m = K.biggest(marching(field, o - 0.36, o + 0.36, 0.0062, 0.8)); m["p0"] = np.stack([(m["v"] - o) @ x, (m["v"] - o) @ f, (m["v"] - o) @ up], 1); self.add("foam", "foam", one(m), 210, 1.0)

    def facing(self, m, n):
        f = m["f"]; a = np.cross(m["v"][f[:, 1]] - m["v"][f[:, 0]], m["v"][f[:, 2]] - m["v"][f[:, 0]]).sum(0)
        if a @ n < 0: m = dict(m, f=f[:, ::-1], uv=m["uv"][:, ::-1])
        return m

    def outward(self, m, c):
        f = m["f"]; a = np.cross(m["v"][f[:, 1]] - m["v"][f[:, 0]], m["v"][f[:, 2]] - m["v"][f[:, 0]])
        if np.einsum("ij,ij->", a, m["v"][f].mean(1) - c) < 0: m = dict(m, f=f[:, ::-1], uv=m["uv"][:, ::-1])
        return m

    # ------------------------------------------------------------------ the whole person
    def dress(self):
        sp, k, B = self.spec, self.k, self.B; hip = self.crotch; low = []; h0 = B.spec["height"]
        shoes = {s: self.shoe(s, sp["shoes"]) for s in "lr"}; sh = [(m["v"], m["f"]) for m in shoes.values()]
        bt = sp["bottom"]
        if bt == "shorts": m = self.legs(0.300 * h0 if sp["shirt"] != "hawaii" else 0.285 * h0, 0.012, 0.030, frames=22); self.add("pants", "shorts", K.hems(m, 0.003, 0.03), 330)
        elif bt == "skirt": m = self.skirt(self.B.at("spine_01")[2] + 0.02, 0.60 * k, 0.16, 9, 0.05, 30); self.add("skirt", "skirt", K.hems(m, 0.003, 0.02, lambda v: v[:, 2].mean() < 0.7 * k), 460)
        elif bt in ("jeans", "denim", "trousers"): e = dict(jeans=(0.007, 0.012), denim=(0.005, 0.010), trousers=(0.013, 0.022))[bt]; m = self.legs(0.052 * k if bt != "denim" else 0.105 * k, *e, solids=sh, frames=22, grow=0.035); self.add("pants", bt, K.hems(m, 0.003, 0.02), 400)
        if bt: p = self.pieces[-1]["m"]; low = [(p["v"], p["f"])]
        st = sp["shirt"]; S, L = self.S, np.linalg.norm(self.E - self.S); La = L + np.linalg.norm(self.Wr - self.E)
        if st == "tee": m = self.top(0.62 * L, hip + 0.045 * k, "crew", 0.022, 0.024, solids=low)
        elif st == "hoodie": m = self.top(La - 0.012, hip + 0.055 * k, "hood", 0.030, 0.026, 0.045 * k, solids=low, tight_hem=True, grow=0.05, bend=1.5)
        elif st == "blouse": m = self.top(0.80 * La, hip + 0.075 * k, "scoop" if 0 else "crew", 0.020, 0.024, 0.0, solids=low, grow=0.03)
        elif st == "hawaii": m = self.top(0.72 * L, hip + 0.035 * k, "collar", 0.026, 0.034, solids=low, slack=1.03, grow=0.02)
        elif st == "kurta": m = self.top(La - 0.030, hip + 0.050 * k, "crew", 0.022, 0.024, 0.0, solids=low, extend=0.20 * k, grow=0.03)
        elif st == "tank": m = self.top(0.3 * L, hip + 0.060 * k, "scoop", 0.009, 0.01, solids=low, armhole=True, frames=16, grow=0.03)
        elif st == "dress": m = self.top(0.3 * L, self.waist - 0.05 * k, "scoop", 0.006, 0.01, armhole=True, sim=False)
        self.add("shirt", "bodice" if st == "dress" else "shirt", K.hems(m, 0.003, 0.018), dict(dress=230, tank=300, kurta=560, hoodie=520, blouse=500).get(st, 440))
        if st == "dress": zw = self.B.at("spine_01")[2] + 0.050 * k; m = self.skirt(zw, 0.62 * k, 0.42, 11, 0.08, 44, (16, 9, 0), over=0.011); self.add("skirt", "dress_skirt", K.hems(m, 0.002, 0.02, lambda v: v[:, 2].mean() < 0.75 * k), 440)
        if st in ("hawaii",): fr, m = self.collar(m); self.add("collar", "collar", m, 40)
        if st == "hoodie": self.add("hood", "hood", self.hood(), 130)
        if sp.get("scarf"): self.add("scarf", "scarf", self.scarf(), 150)
        foam = sp["prop"] == "foam"; self.skin(foam)
        for s in "lr": m = shoes[s]; m["wr"][:] = m["wl"][:] = 0; self.add("shoe_" + s, sp["shoes"], m, 95 if sp["shoes"] == "sneaker" else 40, 1.0)
        self.add("hair", "hair", self.hair(sp["hair"]), dict(short=110, grey=90, bald=90, pony=250, bun=220, mop=250, fringe=230, afro=230)[sp["hair"]], 1.1)
        if sp.get("fullbeard"): self.add("beard", "beard", self.beard(), 110, 1.3)
        if sp.get("mustache"): self.add("mustache", "beard", self.mustache(), 40, 1.3, far=False)
        if sp["hat"]: self.add("hat", "hat", self.hat(sp["hat"], 56), 0, 0.9, self.hat(sp["hat"], 14))
        if sp.get("glasses"): self.add("glasses", "glasses", self.glasses(sp["glasses"], True), 0, 1.6, self.glasses(sp["glasses"], False), far=sp["glasses"] == "sun")
        if sp.get("earrings"): m = self.earrings(); self.add("earrings", "gold", m, 0, 0.8, m, far=False)
        if sp["prop"]: self.prop(sp["prop"])
        return self.pieces

    def skin(self, foam):
        """Skin that shows, with a margin that runs on under the clothes; eyes, teeth and the mouth for the texture only."""
        B = self.B; m = self.full; cl = [(p["m"]["v"], p["m"]["f"]) for p in self.pieces] ; n = R.vertex_normals(m["v"], m["f"]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        hid = ray_hidden(m["v"] - n * 0.002, n, cl, 0.12) & (self.headw < 0.7); e = R.edges_of(m["f"]); keep = np.ones(len(n), bool)
        if self.spec["shoes"] == "sneaker":
            feet = B.wsum("foot", "ball")[:B.nb]; keep &= ~((self.W[:, [i for i, q in enumerate(B.rig.names) if q.startswith(("foot", "ball"))]].sum(1) > 0.5) & (m["v"][:, 2] < 0.075 * self.k + 0.01))
        if foam: keep &= ~((self.handw > 0.6) & (m["p0"][:, 0] < 0))
        vis = ~hid & keep; big = spread_rings(vis, e, 0.05, m["v"]); inn = np.zeros(len(n), bool); inn[m["f"][self.inner].ravel()] = True
        # crumbs of skin that only a gap between folds lets through
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        ev = e[vis[e].all(1)]; lab = connected_components(sp.csr_matrix((np.ones(len(ev)), (ev[:, 0], ev[:, 1])), shape=(len(n),) * 2), directed=False)[1]; size = np.bincount(lab); vis &= size[lab] > 350; big = spread_rings(vis, e, 0.05, m["v"]); p = m["p0"]; bare = self.spec["shirt"] in ("tank", "dress"); throat = keep & (np.abs(p[:, 0]) < (0.120 if bare else 0.085) * self.k) & (p[:, 2] > self.S[2] - (0.170 if bare else 0.085) * self.k) & (self.armw < 0.2); q = keep & (big < 0.026) | throat; f = m["f"]; out = dict(m); out["v"] = m["v"] - n * (0.006 * (~vis))[:, None]
        ids = np.arange(len(n)); fs = q[f].all(1) & ~self.inner; o = take(out, fs); used = np.unique(f[fs]); extra = dict(headw=self.headw[used], handw=self.handw[used], n_under=(~vis)[used] * 1.0); mouth = take(m, self.inner); self.add("skin", "skin", o, 760 + (90 if self.spec["shoes"] == "sandal" else 0), 1.0, **extra); self.add("inner", "inner", mouth, 0, bake_only=True)
        for g in B.groups:
            x = B.extra(g); x["p0"] = self.rel(x["p0"]) if "eye" in g else x["p0"]; kind = "eye" if "eye" in g else "teeth" if "teeth" in g else "tongue"
            if kind == "eye":                                            # a finer ball
                c = B.v0[np.unique(B.groups[g])]; o_ = 0.5 * (c.min(0) + c.max(0)); r = 0.5 * (c.max(0) - c.min(0)).max(); x = lathe([(r * math.sin(a), r * math.cos(a)) for a in np.linspace(0.02, math.pi - .02, 18)], 28, frame(o_, y=(0, 0, 1), z=(0, -1, 0))); x = self.outward(x, o_); x["p0"] = np.concatenate([(x["v"] - o_) / r], 0); x = transform(x, B.Gh)
            self.add(g, kind, x, 0, bake_only=True)
