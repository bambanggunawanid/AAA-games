"""Everything on the head: helmet with vents, straps and dial, wrap sunglasses, hair.  Built round the A-pose head and rigid to
the bone `head`; rider.py moves it into the rest pose."""
from __future__ import annotations
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay, cKDTree
import rider_lib as R
from rider_lib import log, Surface
from rider_cloth import inside_polygon, _dense, resample
from rider_gear import Kit, Canvas, ribbon, periodic, rows_of


class Head:
    """Landmarks and measures of the bare A-pose head."""

    def __init__(self, z):
        v, f, ft, vt = z["v0"], z["f"], z["ft"], z["vt"]; names = list(z["names"]); hw = z["W"][:, names.index("head")]; uv = np.zeros((len(v), 2)); uv[f.ravel()] = vt[ft.ravel()]; self.v, self.f, self.uv = v, f, uv
        near = lambda c, r: v[np.linalg.norm(uv - np.array(c), axis=1) < r]; a, b = near((.839, .518), .022), near((.839, .448), .022); self.eye = np.array([(a[:, 0].mean() - b[:, 0].mean()) / 2, (a[:, 1].mean() + b[:, 1].mean()) / 2, (a[:, 2].mean() + b[:, 2].mean()) / 2])
        e = np.vstack([near((.846, .625), .030), near((.846, .340), .030) * (-1, 1, 1)]); self.ear_lo, self.ear_hi = e.min(0), e.max(0); m = hw > 0.5; h = v[m]; self.top = h[:, 2].max(); zc = self.eye[2] + 0.038; ed = R.edges_of(f)
        p, q = v[ed[:, 0]], v[ed[:, 1]]; k = ((p[:, 2] - zc) * (q[:, 2] - zc) < 0) & m[ed[:, 0]]; s = p[k] + (q[k] - p[k]) * ((zc - p[k, 2]) / (q[k, 2] - p[k, 2]))[:, None]; self.sx = (s[:, 0].max() - s[:, 0].min()) / 2; self.y0, self.y1 = s[:, 1].min(), s[:, 1].max(); self.cy = (self.y0 + self.y1) / 2; self.sy = (self.y1 - self.y0) / 2; self.mask = hw
        c = v[(np.abs(v[:, 0]) < 0.012) & (hw > 0.3) & (v[:, 1] < self.cy - 0.03)]; self.chin = c[np.argmin(c[:, 2] + 0.35 * np.abs(c[:, 1] - (self.y0 + 0.030)))]; self.skin = Surface(v, f)


# ------------------------------------------------------------------------------------------------ helmet
VENTS = [(0.0500, -0.104, 0.040, 0.0165, 6), (0.0535, -0.046, 0.046, 0.0180, 2), (0.0535, 0.018, 0.046, 0.0180, -2), (0.0505, 0.081, 0.044, 0.0180, -6), (0.0455, 0.141, 0.034, 0.0165, -10),
         (0.1130, -0.050, 0.042, 0.0160, 10), (0.1140, 0.022, 0.042, 0.0160, -8)]          # x, y on the flattened shell, length, width, turn; mirrored


class Shell:
    """Superellipsoid dome over the skull with a map to a flat disc that keeps lengths along the meridians."""

    def __init__(self, H: Head, fit=0.0265):
        self.H = H; self.c = np.array([0, H.cy + 0.001, H.eye[2] + 0.030]); self.a, self.b, self.h = H.sx + fit + 0.001, H.sy + fit - 0.001, H.top - self.c[2] + fit
        th = np.linspace(-math.pi, math.pi, 361); ph = np.linspace(0, math.radians(135), 241); T, F = np.meshgrid(th, ph, indexing="ij"); self.th, self.ph = th, ph; self.P = self.point(T, F); d = np.linalg.norm(np.diff(self.P, axis=1), axis=2); self.arc = np.concatenate([np.zeros((361, 1)), np.cumsum(d, 1)], 1)
        n = np.cross(np.gradient(self.P, axis=1), np.gradient(self.P, axis=0)); n[:, 0] = (0, 0, 1); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12); s = np.sign((n * (self.P - self.c)).sum(2, keepdims=True)); self.N = n * np.where(s == 0, 1, s); self.N[0] = self.N[-1] = (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))(self.N[1] + self.N[-2])
        e = H.eye[2]; deg = [-90, -50, -18, 8, 34, 60, 90]; zr = [e + 0.0445, e + 0.036, e + 0.0225, e + 0.0195, e + 0.0125, e - 0.006, e - 0.0165]; D = np.r_[deg, [180 - x for x in deg[-2:0:-1]]]; Z = np.r_[zr, zr[-2:0:-1]]; f = periodic((D + 90) / 360, Z); self.zrim = lambda t: f(((np.degrees(t) + 90) / 360) % 1.0)
        zt = self.zrim(th); self.arim = np.array([np.interp(-zt[i], -self.P[i, :, 2], self.arc[i]) for i in range(361)])

    def point(self, t, f, off=0.0):
        a, b, h = self.a + off, self.b + off, self.h + off; dx, dy, dz = np.sin(f) * np.cos(t), np.sin(f) * np.sin(t), np.cos(f); low = 0.190 + off; b = b * np.where(dy > 0, 1.0 + 0.030 * np.clip(-dz * 1.6 + 0.25, 0, 1), 1.0)
        k = ((np.abs(dx / a) ** 2.22 + np.abs(dy / b) ** 2.22) ** (2.25 / 2.22) + np.abs(dz / np.where(dz >= 0, h, low)) ** 2.25) ** (-1 / 2.25); return self.c + np.stack([k * dx, k * dy, k * dz], -1)

    def at(self, X, Y, depth=0.0):
        """Disc coordinates -> position and normal; depth goes inwards along the normal."""
        X, Y = np.asarray(X, float), np.asarray(Y, float); t = np.arctan2(Y, X); r = np.hypot(X, Y); g = (t + math.pi) / (2 * math.pi) * 360; i = np.clip(np.floor(g).astype(int), 0, 359); w = g - i; P, N = 0, 0
        for k, ww in ((i, 1 - w), (i + 1, w)):
            q = np.empty(len(r)); 
            for u in np.unique(k):
                m = k == u; q[m] = np.interp(r[m], self.arc[u], np.arange(241))
            j = np.clip(np.floor(q).astype(int), 0, 239); f = (q - j)[:, None]; P = P + ww[:, None] * (self.P[k, j] * (1 - f) + self.P[k, j + 1] * f); N = N + ww[:, None] * (self.N[k, j] * (1 - f) + self.N[k, j + 1] * f)
        N = N / np.linalg.norm(N, axis=1, keepdims=True); return P - N * np.asarray(depth).reshape(-1, 1) if np.ndim(depth) else P - N * depth, N

    def rim(self, t):
        """Rim position, outward normal and direction towards the top for angles t."""
        r = np.interp(t, self.th, self.arim); X, Y = r * np.cos(t), r * np.sin(t); p, n = self.at(X, Y); q, _ = self.at(X * (1 - 0.01 / r), Y * (1 - 0.01 / r)); u = q - p; return p, n, u / np.linalg.norm(u, axis=1, keepdims=True)


def capsule(x, y, length, width, turn, n=18):
    """Rounded slot outline, counter-clockwise."""
    k = n // 2; r = width / 2; h = max(length / 2 - r, 0); a = np.linspace(0, math.pi, k); p = np.vstack([np.stack([r * np.cos(a), h + r * np.sin(a)], 1), np.stack([-r * np.cos(a), -h - r * np.sin(a)], 1)]); t = math.radians(turn); return p @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + (x, y)


def flat_mesh(outline, holes, h, seed=0, margin=0.60):
    """Triangles of a flat region with holes; the outlines keep their points and come first, in order."""
    loops = [outline] + list(holes); B = np.vstack(loops); lo, hi = outline.min(0), outline.max(0); dy = h * math.sqrt(3) / 2; rows = []
    for k, y in enumerate(np.arange(lo[1], hi[1], dy)):
        xs = np.arange(lo[0] + (h / 2 if k % 2 else 0), hi[0], h); rows.append(np.stack([xs, np.full(len(xs), y)], 1))
    Q = np.vstack(rows) + np.random.default_rng(seed).normal(0, h * 0.03, (sum(map(len, rows)), 2)); keep = inside_polygon(Q, outline)
    for q in holes:
        keep &= ~inside_polygon(Q, q)
    Q = Q[keep]; d, _ = cKDTree(np.vstack([_dense(q) for q in loops])).query(Q); P = np.vstack([B, Q[d > margin * h]]); T = Delaunay(P).simplices; c = P[T].mean(1); ok = inside_polygon(c, outline)
    for q in holes:
        ok &= ~inside_polygon(c, q)
    T = T[ok]; a = (P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1]) - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0]); T = T[np.abs(a) > 1e-11]; a = a[np.abs(a) > 1e-11]; T[a < 0] = T[a < 0][:, ::-1]; return P, T


HR = dict(rim=(0.008, 0.006, 0.992, 0.050), strap=(0.800, 0.075, 0.862, 0.930), foam=(0.885, 0.700, 0.990, 0.930), buckle=(0.885, 0.500, 0.990, 0.680), dial=(0.885, 0.360, 0.990, 0.480), liner=(0.885, 0.075, 0.990, 0.340)); HS = 0.455; HO = (0.395, 0.462)
disc_uv = lambda P: np.stack([P[:, 0] / HS + HO[0], P[:, 1] / HS + HO[1]], 1)


def taut(H: Head, a, b, via=(), n=24, gap=0.0024, it=260, skin=None):
    """A strap pulled tight between two points over the skin: smoothing plus projection."""
    pts = np.array([a, *via, b], float); p = resample(pts, n); S = skin or H.skin
    for _ in range(it):
        q = p.copy(); q[1:-1] = 0.5 * p[1:-1] + 0.25 * (p[:-2] + p[2:]); c, nn, d = S.signed(q[1:-1]); push = np.clip(gap - d, 0, None); q[1:-1] += nn * push[:, None]; p = q
    c, nn, d = S.signed(p); nn = R.smooth(nn, np.stack([np.arange(n), np.arange(1, n + 1)], 1), 6, 0.6); return p, nn / np.linalg.norm(nn, axis=1, keepdims=True)


def box_shape(o, ex, ey, ez, w, l, h, r=0.32, n=16):
    """Rounded low box: rings of a superellipse, returned as a (n, 4, 3) grid plus the top centre."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False); s = lambda t: np.sign(t) * np.abs(t) ** r; c = np.stack([s(np.cos(a)), s(np.sin(a))], 1); ring = lambda k, z: o + c[:, :1] * ex * w / 2 * k + c[:, 1:] * ey * l / 2 * k + ez * z; return np.stack([ring(1.0, -0.001), ring(1.0, h * 0.60), ring(0.90, h * 0.94), ring(0.80, h)], 1)


def build_helmet(kit: Kit, H: Head, lod=0, paint=False):
    """lod 0..2. paint=True gives the un-cut shell so that the texture also covers the vents (coarser LODs keep them painted)."""
    S = Shell(H); hd = "head"; nr = [64, 34, 18][lod]; t = np.linspace(-math.pi, math.pi, nr, endpoint=False); r = np.interp(t, S.th, S.arim); out = np.stack([r * np.cos(t), r * np.sin(t)], 1); cut = lod == 0 and not paint
    holes = [capsule(s * x, y, l, w, s * a, 18) for x, y, l, w, a in VENTS for s in (1, -1)] if cut else []
    P, T = flat_mesh(out, holes, [0.0125, 0.024, 0.045][lod] if not paint else 0.0125); v, n = S.at(P[:, 0], P[:, 1]); kit.add("shell", v, T, disc_uv(P)[T], hd, P[T], n)
    for i, h in enumerate(holes):
        c = h.mean(0); k = len(h); d = c - h; ln = np.linalg.norm(d, axis=1, keepdims=True); d /= ln; p0, n0 = S.at(*h.T); p1, n1 = S.at(*(h + d * 0.0011).T, 0.0013); p2, n2 = S.at(*(h + d * 0.0016).T, 0.016); inw = S.at(*(h + d * 0.003).T)[0] - p0; inw /= np.linalg.norm(inw, axis=1, keepdims=True); G = np.stack([p0, p1, p2], 1); nn = np.stack([n0, n1 * 0.55 + inw, inw], 1); nn /= np.linalg.norm(nn, axis=2, keepdims=True)
        kit.grid("wall", G, HR["foam"], hd, wrap=True, flip=False, sv=[0.62, 0.70, 1.0], n=nn); o = p2.mean(0); m = n2.mean(0); ex = p2[0] - o; ex /= np.linalg.norm(ex); kit.fan("foam", p2, o - m * 0.001, (HR["foam"][0], HR["foam"][1], HR["foam"][2], HR["foam"][1] + 0.13), hd, plane=(o, ex, np.cross(m, ex), 0.05), n=np.repeat(m[None], k + 1, 0))
    p, no, up = S.rim(t); sec = [(0.0004, 0.0085), (0.0017, 0.0066), (0.0019, -0.0008), (0.0002, -0.0030), (-0.0038, -0.0016), (-0.0060, 0.0060)] if lod == 0 else [(0.0010, 0.0080), (0.0018, -0.0010), (-0.0050, -0.0010)]; kit.grid("rim", np.stack([p + no * a + up * b for a, b in sec], 1), HR["rim"], hd, wrap=True, flip=True)
    c, sn, d = H.skin.signed(p - no * 0.020 + up * 0.034); inner = np.where((d > -0.004)[:, None], c - sn * 0.004, p - no * 0.020 + up * 0.034); L = np.stack([p - no * 0.0058 + up * 0.0040, p - no * 0.0125 + up * 0.0010, p - no * 0.0165 + up * 0.0090, inner], 1) if lod == 0 else np.stack([p - no * 0.005, inner], 1); kit.grid("liner", L, HR["liner"], hd, wrap=True, flip=True)
    # straps: front and rear leg on each side, meeting under the ear, then round the chin
    zj = H.ear_lo[2] - 0.016; width = 0.0165; seg = [16, 8, 4][lod]
    def strap(a, b, via=(), n=seg, w=width, wt=None, u0=0.0, u1=1.0):
        q, nn = taut(H, a, b, via, n=48); k = np.linspace(0, 48, n + 1).round().astype(int); G = ribbon(q[k], nn[k], w, 0.0016) if lod == 0 else ribbon(q[k], nn[k], w); W = {"head": 1.0} if wt is None else wt(G.reshape(-1, 3)); m = G.shape[1]
        kit.grid("strap", G, HR["strap"], W, flip=False, su=np.linspace(u0, u1, n + 1), sv=[0, 0.08, 0.92, 1] if m == 4 else None, swap=True); return q, nn
    chin = np.array([0, H.chin[1] + 0.024, H.chin[2] - 0.004]); J = []
    for s in (1, -1):
        j = np.array([s * (H.sx - 0.002), (H.ear_lo[1] + H.ear_hi[1]) / 2 - 0.010, zj]); c, nn, d = H.skin.signed(j[None]); j = c[0] + nn[0] * 0.0030; J.append((j, nn[0]))
        for ang, u0 in ((-26, 0.0), (40, 0.26)):
            th = math.radians(ang if s > 0 else 180 - ang); p, no, up = S.rim(np.array([th])); a = p[0] - no[0] * 0.0085 + up[0] * 0.010; strap(a, j, (np.array([s * (H.ear_hi[0] - 0.004), (H.ear_lo[1] - 0.010) if ang < 0 else (H.ear_hi[1] + 0.012), H.eye[2] - 0.010]),), u0=u0, u1=u0 + 0.24)
    q, nn = strap(J[0][0], J[1][0], (chin + (0.045, 0.020, 0.018), chin, chin + (-0.045, 0.020, 0.018)), n=[26, 12, 6][lod], u0=0.52, u1=1.0)
    if lod < 2:
        for (o, nn_), s in zip(J, (1, -1)):                                             # the Y divider
            ey = np.array([0, 0.25, 1.0]); ey -= nn_ * (ey @ nn_); ey /= np.linalg.norm(ey); ex = np.cross(ey, nn_); G = box_shape(o + nn_ * 0.001, ex, ey, nn_, 0.021, 0.024, 0.0042, 0.45, 12 if lod == 0 else 6); G = G if lod == 0 else G[:, [0, 2]]; kit.grid("buckle", G, (HR["buckle"][0], HR["buckle"][1], HR["buckle"][2], HR["buckle"][1] + 0.05), hd, wrap=True); kit.fan("buckle_top", G[:, -1], G[:, -1].mean(0), (HR["buckle"][0], HR["buckle"][1] + 0.055, HR["buckle"][2], HR["buckle"][3]), hd, plane=(o, ey, ex, 0.05))
        i = 9; o, m = q[i], nn[i]; ey = q[i + 1] - q[i - 1]; ey -= m * (ey @ m); ey /= np.linalg.norm(ey); ex = np.cross(ey, m); G = box_shape(o, ex, ey, m, 0.0215, 0.044, 0.0082, 0.40, 16 if lod == 0 else 8); G = G if lod == 0 else G[:, [0, 2]]
        kit.grid("buckle", G, (HR["buckle"][0], HR["buckle"][1], HR["buckle"][2], HR["buckle"][1] + 0.05), hd, wrap=True); kit.fan("buckle_top", G[:, -1], G[:, -1].mean(0), (HR["buckle"][0], HR["buckle"][1] + 0.055, HR["buckle"][2], HR["buckle"][3]), hd, plane=(o, ey, ex, 0.05))
    # size dial on the cradle under the back of the shell
    if lod < 2:
        tt = np.radians(np.linspace(52, 128, 9 if lod == 0 else 5)); p, no, up = S.rim(tt); k = np.sin((np.degrees(tt) - 52) / 76 * math.pi); band = p - no * (0.0125 + 0.006 * k[:, None]) - up * (0.018 * k[:, None] ** 0.7 - 0.008); kit.grid("cradle", ribbon(band, no, 0.014, 0.0022) if lod == 0 else ribbon(band, no, 0.014), HR["strap"], hd, swap=True, su=np.linspace(0.02, 0.2, len(tt)))
        i = len(tt) // 2; o, m = band[i], no[i]; ex = np.array([1.0, 0, 0]); ey = np.cross(m, ex); a = np.linspace(0, 2 * math.pi, 20 if lod == 0 else 9, endpoint=False); ring = lambda r, z: o + r * (np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ey) + m * z; G = np.stack([ring(0.0150, 0.0), ring(0.0150, 0.0065), ring(0.0132, 0.0088)], 1); kit.grid("dial", G, (HR["dial"][0], HR["dial"][1], HR["dial"][2], HR["dial"][1] + 0.028), hd, wrap=True); kit.fan("dial_top", G[:, -1], o + m * 0.0084, (HR["dial"][0], HR["dial"][1] + 0.032, HR["dial"][2], HR["dial"][3]), hd, plane=(o, ex, ey, 0.030))


def paint_helmet(C: Canvas, name, S: Shell):
    """Satin shell with the orange road stripe, decals, scratches, rubber rim, webbing."""
    X = C.X; ss = X.smoothstep; from PIL import Image, ImageDraw
    n1, n2, n3 = C.noise(1.6, 1), C.noise(9, 2, 3), C.noise(70, 3, 3); i = C.sel("shell"); x, y = C.st[i, 0], C.st[i, 1]; g = np.arctan2(y, x); edge = np.interp(g, S.th, S.arim) - np.hypot(x, y)
    C.col[i] = (0.93 + 0.012 * n3[i])[:, None]; C.rough[i] = 0.40 + 0.05 * n3[i] + 0.03 * n2[i]; C.h[i] += 0.000022 * C.noise(5.5, 9, 2)[i]                          # fine orange peel
    half = 0.0240 - 0.030 * np.clip(y / 0.21, 0, 1) ** 1.3 * 0.25 + 0.004 * np.clip(-y / 0.17, 0, 1); ax = np.abs(x); aa = 0.00045
    def paint(m, c, r=None, hgt=0.00005):
        m = np.clip(m, 0, 1); C.col[i] = C.col[i] * (1 - m[:, None]) + m[:, None] * np.asarray(c, float); C.alpha[i] *= 1 - m; C.h[i] += hgt * m
        if r is not None: C.rough[i] = C.rough[i] * (1 - m) + r * m
    paint(ss(aa, -aa, ax - half), (0.835, 0.262, 0.100), 0.36); paint(ss(aa, -aa, np.abs(ax - half - 0.0032) - 0.0013), (0.93, 0.88, 0.76), 0.36)                                  # stripe and cream pinstripe
    dash = ss(aa, -aa, ax - 0.0014) * ((y / 0.034 + 0.2) % 1 < 0.55); paint(dash * (edge > 0.012), (0.93, 0.88, 0.76), 0.36)                                                            # centre line of the road
    n = 700; im = Image.new("L", (n, n // 5), 0); d = ImageDraw.Draw(im); X.spaced_text(d, (n / 2, n // 10), "DUSKLINE", X.font(int(n * 0.135), "Black"), 255, n * 0.018); txt = np.asarray(im, np.float32) / 255
    _, cov = X.emblem(360, seed=5); cov = cov[: int(360 * 0.70)]
    for s in (1, -1):                                                                                 # word on the flanks, sun on the back
        cx, cy, a = s * 0.147, -0.012, math.radians(-90 * s); u, w = (x - cx) * math.cos(a) + (y - cy) * math.sin(a), -(x - cx) * math.sin(a) + (y - cy) * math.cos(a); L = 0.074; q = X.sample_image(txt, (u / L + 0.5) * n, (0.1 - w / L) * n); paint(q * (np.abs(u) < L / 2), (0.93, 0.88, 0.76), 0.42)
    # vents: painted for the coarse levels, a soft pressed lip round them on the shell
    from rider_cut import poly_dist
    for vx, vy, l, w, t in VENTS:
        for s in (1, -1):
            o = capsule(s * vx, vy, l, w, s * t, 48); q = np.stack([x, y], 1); m = np.where((np.abs(x - s * vx) < l) & (np.abs(y - vy) < l))[0]; d, _, z = poly_dist(q[m].astype(np.float64), np.vstack([o, o[:1]])); d = d * -z; inn = ss(0.0006, -0.0002, d); k = np.zeros(len(i)); k[m] = inn; paint(k, (0.045, 0.045, 0.048), 0.9, 0.0); C.ao[i[m]] *= 1 - 0.75 * inn - 0.10 * np.exp(-(np.clip(d, 0, 1) / 0.003)); C.h[i[m]] -= 0.0008 * np.exp(-(np.clip(d, 0, 1) / 0.0022) ** 2); C.h[i[m]] -= 0.002 * inn
    # use: hairline scratches, chips at the crown and the back, dust above the rim
    rng = np.random.default_rng(4); scr = np.zeros(len(i), np.float32); q = np.stack([x, y], 1).astype(np.float64)
    for _ in range(74):
        c = rng.normal(0, 1, 2) * (0.075, 0.085) + (0, 0.03); a = rng.uniform(0, math.pi) if rng.random() < 0.4 else rng.normal(1.45, 0.35); L = rng.uniform(0.004, 0.034) * (0.5 + rng.random()); e = np.array([math.cos(a), math.sin(a)]) * L / 2; bend = rng.normal(0, 0.0012); mid = c + np.array([-e[1], e[0]]) / L * 2 * bend * 4; m = np.where((np.abs(q - c) < L).all(1))[0]
        if len(m):
            d, sa, _ = poly_dist(q[m], np.array([c - e, mid, c + e])); scr[m] = np.maximum(scr[m], np.exp(-(d / rng.uniform(0.00022, 0.00045)) ** 2) * rng.uniform(0.35, 1.0) * (0.4 + 0.6 * (n1[i[m]] > -0.25)))
    C.h[i] -= 0.00006 * scr; C.rough[i] += 0.26 * scr; C.col[i] = C.col[i] * (1 - 0.34 * scr[:, None]) + 0.34 * scr[:, None] * np.array([0.80, 0.78, 0.74]); C.alpha[i] *= 1 - 0.34 * scr
    dust = np.exp(-edge / 0.016) * (0.55 + 0.45 * n2[i]) * 0.35 + 0.10 * ss(0.1, 0.8, n3[i]); C.rough[i] += 0.30 * dust; C.col[i] *= (1 - 0.16 * dust)[:, None]; C.ao[i] *= 1 - 0.40 * np.exp(-edge / 0.0028)
    dark = lambda nm, c, r, a=1.0: (C.sel(nm), np.array(c), r, a)
    for k, c, r, a in (dark("rim", (0.105, 0.100, 0.098), 0.66), dark("liner", (0.120, 0.118, 0.120), 0.94, 0.42), dark("foam", (0.075, 0.074, 0.076), 0.95, 0.30), dark("wall", (0.105, 0.103, 0.104), 0.85, 0.55), dark("cradle", (0.10, 0.10, 0.105), 0.55), dark("dial", (0.13, 0.13, 0.135), 0.5), dark("buckle", (0.10, 0.10, 0.105), 0.45), dark("buckle_top", (0.105, 0.105, 0.11), 0.45)):
        C.col[k] = c * (1 + 0.10 * n2[k])[:, None]; C.rough[k] = r + 0.05 * n2[k]; C.ao[k] = a; C.alpha[k] = 0
    k = C.sel("wall"); v = (C.st[k, 1] - 0.62) / 0.38; C.ao[k] = 1.0 - 0.75 * ss(0.05, 0.9, v); k = C.sel("rim"); C.h[k] += 0.00012 * np.sin(C.st[k, 0] * 330 * 2 * np.pi) * (np.abs(C.st[k, 1] - 0.35) < 0.18)
    k = C.sel("dial"); C.h[k] += 0.0007 * np.sign(np.sin(C.st[k, 0] * 30 * 2 * np.pi)); k = C.sel("dial_top"); q = C.st[k] - 0.5; r = np.hypot(q[:, 0], q[:, 1]); C.col[k] = np.array([0.12, 0.12, 0.125]); C.alpha[k] = 0; m = np.clip(ss(0.24, 0.22, r) * ss(0.14, 0.16, r) * (np.abs((np.degrees(np.arctan2(q[:, 1], q[:, 0])) + 90) % 360 - 180) < 140), 0, 1); C.col[k] = C.col[k] * (1 - m[:, None]) + m[:, None] * np.array([0.80, 0.26, 0.10]); C.h[k] += 0.0004 * ss(0.40, 0.36, r)
    k = C.sel("buckle_top"); q = C.st[k] - 0.5; C.h[k] += 0.0008 * (np.abs(q[:, 0]) < 0.022) - 0.0006 * np.exp(-((np.abs(q[:, 1]) - 0.13) / 0.012) ** 2) * (np.abs(q[:, 0]) < 0.3); m = ss(0.055, 0.045, np.hypot(q[:, 0] - 0.18, q[:, 1])); C.col[k] = C.col[k] * (1 - m[:, None]) + m[:, None] * np.array([0.80, 0.26, 0.10])
    k = C.sel("strap"); s, w = C.st[k, 0], C.st[k, 1]; wv = np.sin(s * 2 * np.pi * 330 + np.abs((w * 9) % 1 - 0.5) * 2 * np.pi); C.col[k] = np.array([0.125, 0.122, 0.125]) * (0.92 + 0.13 * wv + 0.10 * n2[k])[:, None]; C.h[k] += 0.00016 * wv; C.rough[k] = 0.82; C.alpha[k] = 0; m = np.exp(-((np.abs(w - 0.5) - 0.40) / 0.025) ** 2); C.col[k] = C.col[k] * (1 - 0.5 * m[:, None]) + 0.5 * m[:, None] * np.array([0.42, 0.40, 0.38])
    return C.save(name, q_base=90, q_normal=88, q_orm=84)


# ------------------------------------------------------------------------------------------------ sunglasses
def build_glasses(kit: Kit, H: Head, lod=0):
    """Wrap shield with a brow bar and flat temples. st of the lens: across, up."""
    e = H.eye; n = [30, 14, 6][lod]; a = np.radians(np.linspace(-66, 66, n + 1)); bridge = H.skin.signed(np.array([[0, H.y0 - 0.01, e[2] - 0.003]]))[0][0][1]; R1 = e[0] + 0.0425; y0 = bridge - 0.0105
    x = R1 * np.sin(a) / math.sin(math.radians(66)) * 1.0; yb = y0 + (1 - np.cos(a)) * 0.0785 + 0.004 * (np.abs(x) / R1) ** 4; ax = np.abs(x); k = ax / R1
    top = e[2] + 0.0205 - 0.0035 * k ** 2 - 0.0012 * np.exp(-(ax / 0.010) ** 2); nose = np.exp(-(ax / 0.0125) ** 2); bot = e[2] - 0.0245 + 0.0195 * nose + 0.0165 * np.clip((k - 0.62) / 0.38, 0, 1) ** 1.8
    nv = [6, 4, 2][lod]; v = np.linspace(0, 1, nv); tilt = 0.0060; G = np.stack([np.stack([x, yb + tilt * (1 - s) - 0.0022 * math.sin(math.pi * s), bot + (top - bot) * s], 1) for s in v], 1)
    c, sn, d = H.skin.signed(G.reshape(-1, 3)); push = np.clip(0.0030 - d, 0, 0.012); G = G + (np.array([0, -1.0, 0]) * R.smooth(push, R.edges_of(np.stack([np.arange(len(push) - 1), np.arange(1, len(push))], 1)), 1, 0.3)[:, None]).reshape(G.shape)
    kit.grid("lens", G, (0.010, 0.560, 0.990, 0.985), "head", flip=False); N = R.vertex_normals(G.reshape(-1, 3), kit.pieces[-1]["f"]).reshape(G.shape)
    if lod < 2:
        kit.grid("lens_back", G - N * 0.0020, (0.010, 0.430, 0.990, 0.545), "head", flip=True)
        rim = np.stack([G[:, 0], G[:, 0] - N[:, 0] * 0.0020], 1); kit.grid("edge", rim, (0.010, 0.400, 0.990, 0.425), "head", flip=True)
    # brow bar: a soft tube along the top edge that runs into the temples
    p, nn = G[:, -1], N[:, -1]; up = np.array([0, 0, 1.0]); sec = [(0.0018, -0.0038), (0.0030, 0.0002), (0.0010, 0.0032), (-0.0034, 0.0026), (-0.0040, -0.0030)] if lod == 0 else [(0.0024, -0.0034), (0.0008, 0.0032), (-0.0040, -0.0010)]; kit.grid("frame", np.stack([p + nn * u + up * w for u, w in sec], 1), (0.010, 0.250, 0.990, 0.385), "head", flip=False)
    ear = np.array([H.ear_hi[0] * 0.90, (H.ear_lo[1] + H.ear_hi[1]) / 2 + 0.004, H.ear_hi[2] - 0.004])
    for s in (1, -1):
        i = -1 if s > 0 else 0; a0 = p[i] + nn[i] * -0.0004 - up * 0.0012; m = np.array([s * (H.sx + 0.0060), H.ear_lo[1] - 0.030, e[2] + 0.0145]); b = ear * (s, 1, 1); tail = b + (-s * 0.004, 0.026, -0.018); path = np.array([a0 + (0, -0.001, 0), a0 + (s * 0.0030, 0.012, 0.0005), m, b, tail]); path = CubicSpline([0, 0.14, 0.52, 0.82, 1], path)(np.linspace(0, 1, [13, 7, 4][lod])); q = np.linspace(0, 1, len(path)); hh = np.interp(q, [0, 0.15, 0.7, 1], [0.0105, 0.0100, 0.0062, 0.0050]) / 2; tt = np.interp(q, [0, 0.2, 1], [0.0044, 0.0034, 0.0028]) / 2; side = np.array([s, 0, 0.0])
        c, sn, d = H.skin.signed(path); path = path + sn * np.clip(0.0030 - d, 0, 0.01)[:, None]; sec = [(-1, -1), (1, -0.72), (1, 0.72), (-1, 1)]; B = np.stack([path + side * tt[:, None] * u + up * hh[:, None] * w for u, w in sec], 1); kit.grid("temple", B, (0.010, 0.130 if s > 0 else 0.010, 0.990, 0.240 if s > 0 else 0.120), "head", wrap=False, flip=s < 0)
        if lod == 0:
            o = np.array([s * 0.0085, bridge - 0.0030, e[2] - 0.0045]); a2 = np.linspace(0, 2 * math.pi, 8, endpoint=False); nx = np.array([s * 0.80, -0.60, 0.0]); ex = np.cross(up, nx); kit.fan("pad", o + 0.0032 * np.cos(a2)[:, None] * ex + 0.0068 * np.sin(a2)[:, None] * up, o + nx * 0.0016, (0.45, 0.255, 0.50, 0.30), "head", flip=s > 0, plane=(o, ex, up, 0.02))


def paint_glasses(C: Canvas, name):
    X = C.X; ss = X.smoothstep; n2, n3 = C.noise(8, 2, 2), C.noise(60, 3, 3); i = C.sel("lens"); u, v = C.st[i, 0], C.st[i, 1]; t = np.clip(v + 0.05 * np.sin(u * 5), 0, 1)
    stops = np.array([[0.34, 0.115, 0.085], [0.62, 0.230, 0.095], [0.80, 0.420, 0.130], [0.52, 0.330, 0.310]]); C.col[i] = np.stack([np.interp(t, [0, 0.38, 0.72, 1], stops[:, k]) for k in range(3)], 1); C.metal[i] = 1.0; C.rough[i] = 0.055 + 0.05 * ss(0.2, 0.9, n3[i]) + 0.02 * n2[i]; e = np.minimum(np.minimum(v * 0.045, (1 - v) * 0.045), np.minimum(u, 1 - u) * 0.16); C.col[i] *= (0.45 + 0.55 * ss(0, 0.0022, e))[:, None]
    k = C.sel("lens_back", "edge"); C.col[k] = np.array([0.055, 0.050, 0.050]); C.rough[k] = 0.25; C.ao[k] = 0.6
    k = C.sel("frame", "temple", "pad"); C.col[k] = np.array([0.075, 0.070, 0.068]) * (1 + 0.15 * n2[k])[:, None]; C.rough[k] = 0.42 + 0.06 * n3[k]
    k = C.sel("temple"); u, v = C.st[k, 0], C.st[k, 1]; m = ss(0.006, 0.0, np.abs(v - 0.5) - 0.035) * (u > 0.16) * (u < 0.34); C.col[k] = C.col[k] * (1 - m[:, None]) + m[:, None] * np.array([0.80, 0.27, 0.11]); C.h[k] += 0.0002 * m
    return C.save(name, tint=False, q_base=88, q_normal=85, q_orm=84)
