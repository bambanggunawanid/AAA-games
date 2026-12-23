"""Head gear of Vance and Nova: the aero full face helmet with its visor and tail, the open pilot helmet with raised goggles, boom
microphone and chin strap, and Nova's copper hair.  Everything is built round the bare A-pose head and follows the bone `head`."""
from __future__ import annotations
import math
import numpy as np
import rider_lib as R, rider_head as Hd, rider_cd_head as Ch
from rider_gear import Kit, Canvas, ribbon
from rider_ef_suit import ss, rows, unit

ip = lambda a, x, y: np.interp(np.degrees(np.abs((np.asarray(a) + math.pi) % (2 * math.pi) - math.pi)), x, y)                 # even function of the azimuth, 0 = front


class Dome:
    """Shell over the head as a function of azimuth a (0 front, positive to the left ear) and polar angle f from the crown."""

    def __init__(self, H, kind):
        e = H.eye[2]; self.H, self.kind, aero = H, kind, kind == "aero"; self.c = np.array([0, H.cy + 0.002, e + 0.030]); self.a = H.sx + (0.0335 if aero else 0.0315); self.front = self.c[1] - H.y0 + (0.032 if aero else 0.027); self.back = H.y1 - self.c[1] + (0.030 if aero else 0.028); self.h = H.top - self.c[2] + (0.032 if aero else 0.029); self.low = 0.255 if aero else 0.215
        self.zrim = (lambda a: ip(a, [0, 25, 55, 90, 130, 180], [e - 0.158, e - 0.156, e - 0.140, e - 0.116, e - 0.088, e - 0.073])) if aero else (lambda a: ip(a, [0, 30, 50, 62, 71, 80, 92, 110, 140, 180], [e + 0.052, e + 0.049, e + 0.038, e + 0.017, e - 0.022, e - 0.058, e - 0.070, e - 0.067, e - 0.074, e - 0.080]))
        na, nf = 360, 200; self.A = np.linspace(-math.pi, math.pi, na + 1); fm = np.radians(np.linspace(0, 152, nf + 1)); A, Fg = np.meshgrid(self.A, fm, indexing="ij"); self.P = self.raw(A, Fg); n = np.cross(np.gradient(self.P, axis=1), np.gradient(self.P, axis=0)); n[:, 0] = (0, 0, 1); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12); s = np.sign((n * (self.P - self.c)).sum(2, keepdims=True)); self.N = n * np.where(s == 0, 1, s); self.N[0] = self.N[-1] = rows(self.N[1] + self.N[-2])
        d = np.linalg.norm(np.diff(self.P, axis=1), axis=2); self.arc = np.concatenate([np.zeros((na + 1, 1)), np.cumsum(d, 1)], 1); zr = self.zrim(self.A); self.arim = np.array([np.interp(-zr[i], -self._down(i), self.arc[i]) for i in range(na + 1)]); self.reach = float(self.arim.max())

    def _down(self, i):
        return np.minimum.accumulate(self.P[i, :, 2] - 1e-7 * np.arange(self.P.shape[1]))

    def raw(self, a, f):
        dx, dy, dz = np.sin(f) * np.sin(a), -np.sin(f) * np.cos(a), np.cos(f); aero = self.kind == "aero"; b = np.where(dy < 0, self.front, self.back); p = 2.30 if aero else 2.22
        k = ((np.abs(dx / self.a) ** p + np.abs(dy / b) ** p) ** (2.3 / p) + np.abs(dz / np.where(dz >= 0, self.h, self.low)) ** 2.3) ** (-1 / 2.3); q = np.stack([k * dx, k * dy, k * dz], -1); x, y, z = q[..., 0], q[..., 1], q[..., 2]
        if aero:
            u = np.clip(y / self.back, 0, 1.05); w = ss(-0.080, 0.025, z); t = u ** 1.9 * w; y2 = y + 0.084 * t; x2 = x * (1 - 0.50 * u ** 2.2 * w); z2 = z * (1 - 0.42 * u ** 2 * w * (z > 0)) + 0.004 * t                         # the tail
            chin = np.clip(-y / self.front, 0, 1) * ss(-0.055, -0.115, z); y2 = y2 - 0.010 * chin + 0.028 * ss(-0.135, -0.185, z) * np.clip(-y / self.front, 0, 1); x2 = x2 * (1 - 0.13 * chin); ridge = np.exp(-(x / 0.020) ** 2) * ss(0.0, 0.06, z); z2 = z2 + 0.0035 * ridge; x, y, z = x2, y2, z2
        else:
            ear = np.exp(-(((y + self.c[1]) - (self.H.ear_lo[1] + self.H.ear_hi[1]) / 2) / 0.040) ** 2 - ((z + self.c[2] - (self.H.ear_lo[2] + self.H.ear_hi[2]) / 2 + 0.004) / 0.043) ** 2); x = x * (1 + 0.115 * ss(0.12, 0.75, ear)); z = z + 0.0030 * np.exp(-(x / 0.024) ** 2) * ss(0.02, 0.07, z)
        return self.c + np.stack([x, y, z], -1)

    def _pick(self, a, col):
        g = ((np.asarray(a, float) + math.pi) % (2 * math.pi)) / (2 * math.pi) * 360; i = np.clip(np.floor(g).astype(int), 0, 359); w = (g - i)[:, None]; j = np.clip(np.floor(col).astype(int), 0, self.P.shape[1] - 2); f = (col - j)[:, None]; m = lambda G: (1 - w) * ((1 - f) * G[i, j] + f * G[i, j + 1]) + w * ((1 - f) * G[i + 1, j] + f * G[i + 1, j + 1]); return m(self.P), rows(m(self.N))

    def at_arc(self, a, r):
        a, r = np.atleast_1d(a).astype(float), np.atleast_1d(r).astype(float); g = ((a + math.pi) % (2 * math.pi)) / (2 * math.pi) * 360; i = np.round(g).astype(int); col = np.array([np.interp(q, self.arc[k], np.arange(self.arc.shape[1])) for q, k in zip(r, i)]); return self._pick(a, col)

    def at_z(self, a, z):
        """Shell point at an azimuth and height."""
        a, z = (np.broadcast_to(q, np.broadcast(np.atleast_1d(a), np.atleast_1d(z)).shape).astype(float) for q in (a, z)); g = ((a + math.pi) % (2 * math.pi)) / (2 * math.pi) * 360; i = np.round(g).astype(int); col = np.array([np.interp(-q, -self._down(k), np.arange(self.P.shape[1])) for q, k in zip(z, i)]); return self._pick(a, col)

    def arc_z(self, a, z):
        g = ((np.asarray(a) + math.pi) % (2 * math.pi)) / (2 * math.pi) * 360; return np.array([np.interp(-q, -self._down(k), self.arc[k]) for q, k in zip(np.broadcast_to(z, np.shape(a)), np.round(g).astype(int))])

    def inside(self, p, gap=0.0015):
        a = np.arctan2(p[:, 0], -(p[:, 1] - self.c[1])); q, _ = self.at_z(a, np.clip(p[:, 2], self.c[2] - 0.16, self.c[2] + self.h * 0.995)); r = lambda s: np.hypot(s[:, 0], s[:, 1] - self.c[1]); return (p[:, 2] > self.zrim(a) + 0.004) & (r(p) < r(q) - gap)

    def solid(self, n=64, m=20):
        """Closed-enough shell for hiding skin; includes the visor."""
        A = np.linspace(-math.pi, math.pi, n + 1); s = np.linspace(0, 1, m); r = np.interp(A, self.A, self.arim); V = np.stack([self.at_arc(A, r * t)[0] for t in s], 1); from rider_gear import grid_faces; return V.reshape(-1, 3), R.tri_of(grid_faces(n + 1, m))


def fix(p, out):
    """Turns a piece so that its faces look along `out` (per vertex)."""
    if (R.face_normals(p["v"], p["f"]) * out[p["f"][:, 0]]).sum() < 0:
        for k in ("f", "uv", "st"): p[k] = p[k][:, ::-1]
    if (p["n"] * out).sum() < 0: p["n"] = -p["n"]
    return p


RH = dict(disc=(0.004, 0.236, 0.764, 0.996), trim=(0.004, 0.196, 0.996, 0.230), liner=(0.004, 0.140, 0.996, 0.190), strap=(0.770, 0.250, 0.830, 0.990), pod=(0.840, 0.800, 0.996, 0.990), boom=(0.840, 0.700, 0.996, 0.790), buckle=(0.840, 0.560, 0.996, 0.690), spoil=(0.840, 0.250, 0.996, 0.550))
port = lambda D: ((lambda a: ip(a, [0, 40, 70, 88], [D.H.eye[2] + 0.050, D.H.eye[2] + 0.047, D.H.eye[2] + 0.033, D.H.eye[2] + 0.010])), (lambda a: ip(a, [0, 40, 70, 88], [D.H.eye[2] - 0.056, D.H.eye[2] - 0.052, D.H.eye[2] - 0.030, D.H.eye[2] - 0.008])))
PORT = math.radians(88)


def ring_rim(D, n, off, up):
    """Rim of the shell moved outwards by off and upwards along the shell by up."""
    A = np.linspace(-math.pi, math.pi, n, endpoint=False); r = np.interp(A, D.A, D.arim); p, nn = D.at_arc(A, r - up); return A, p + nn * off, nn


def build_helmet(kit, D, lod, paint=False):
    aero = D.kind == "aero"; nu = [66, 34, 18][lod]; nv = [17, 9, 5][lod]; A = np.linspace(-math.pi, math.pi, nu + 1); s = np.linspace(0, 1, nv) ** 0.92; rr = np.interp(A, D.A, D.arim); G = np.zeros((nu, nv, 3)); N = np.zeros_like(G); st = np.zeros((nu + 1, nv, 2))
    for j, t in enumerate(s):
        p, n = D.at_arc(A, rr * t); G[:, j], N[:, j] = p[:-1], n[:-1]; st[:, j] = np.stack([rr * t * np.sin(A), rr * t * np.cos(A)], 1)
    c = RH["disc"]; k = (c[2] - c[0]) / (2 * D.reach * 1.002); p = kit.grid("shell", G, c, "head", wrap=True, n=N); a, b = np.meshgrid(np.arange(nu), np.arange(nv - 1), indexing="ij"); a, b = a.ravel(), b.ravel(); iu, iv = np.stack([a, a + 1, a + 1, a], 1), np.stack([b, b, b + 1, b + 1], 1); iu = np.vstack([iu[:, [0, 1, 2]], iu[:, [0, 2, 3]]]); iv = np.vstack([iv[:, [0, 1, 2]], iv[:, [0, 2, 3]]]); q = st[iu, iv]; p["st"] = q; p["uv"] = np.array([(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]) + q * k
    if aero:                                                     # nothing under the visor
        top, bot = port(D); v = p["v"]; az = np.arctan2(v[:, 0], -(v[:, 1] - D.c[1])); m = (np.abs(az) < PORT - 0.10) & (v[:, 2] < top(az) - 0.007) & (v[:, 2] > bot(az) + 0.007); keep = ~m[p["f"]].all(1) if not paint else np.ones(len(p["f"]), bool); [p.__setitem__(x, p[x][keep]) for x in ("f", "uv", "st")]
    fix(p, N.reshape(-1, 3))
    n = [72, 36, 18][lod]; Az, r0, nn = ring_rim(D, n, 0, 0); r1 = ring_rim(D, n, 0.0022, 0.010)[1]; dn = rows(r0 - r1 + nn * 0.0022); ax = np.array([0, 0, 1.0]); inn = -nn
    rings = [r1 - nn * 0.0030, r1, r0 + nn * 0.0026 + dn * 0.0006, r0 + dn * 0.0030, r0 + inn * 0.0060 + dn * 0.0010] if lod == 0 else ([r1, r0 + nn * 0.002 + dn * 0.0025, r0 + inn * 0.0060] if lod == 1 else [r1, r0 + inn * 0.004]); T = np.stack(rings, 1); mid = (r0 + inn * 0.0025)[:, None] - 0; fix(kit.grid("trim", T, RH["trim"], "head", wrap=True), (T - mid).reshape(-1, 3))
    cen = np.array([0, D.c[1] - 0.004, 0]) * (1, 1, 0); hor = rows((cen - r0) * (1, 1, 0)); neck = hor * 0.028 if aero else hor * 0.004; deep = [r0 + inn * 0.0055, r0 + inn * 0.010 - dn * 0.010 + neck * 0.4, r0 + inn * 0.012 - dn * 0.034 + neck]; L = np.stack(deep, 1); fix(kit.grid("liner", L, RH["liner"], "head", wrap=True), np.repeat(hor - 0.4 * ax, 3, 0))
    if aero:
        for sd in (1, -1):                                         # visor pivots
            if lod == 2: break
            o, nn = D.at_z(np.array([sd * math.radians(86)]), np.array([D.H.eye[2] + 0.001])); _disc(kit, o[0], nn[0], 0.0170, 0.0052, [20, 10][lod], lod)
        return kit
    # ear cups, boom microphone on the left, chin strap with its buckle, snaps for the goggle strap
    e = D.H.eye
    for sd in (1, -1):
        zc = (D.H.ear_lo[2] + D.H.ear_hi[2]) / 2 - 0.004; yc = (D.H.ear_lo[1] + D.H.ear_hi[1]) / 2 + 0.004; o, nn = D.at_z(np.array([math.atan2(sd * D.a, -(yc - D.c[1]))]), np.array([zc])); _disc(kit, o[0] - nn[0] * 0.001, unit(nn[0] * (1, 0.35, 0.25)), 0.0285, 0.0080, [28, 14, 8][lod], lod)
        if sd > 0 and lod < 2:
            m0 = o[0] + nn[0] * 0.007 + (0, -0.018, -0.006); mouth = np.array([0.020, D.H.y0 - 0.020, e[2] - 0.078]); c1, c2 = m0 + (0.006, -0.055, -0.030), mouth + (0.045, 0.020, -0.012); t = np.linspace(0, 1, [12, 6][lod])[:, None]; path = (1 - t) ** 3 * m0 + 3 * t * (1 - t) ** 2 * c1 + 3 * t * t * (1 - t) * c2 + t ** 3 * mouth; _tube(kit, path, 0.0021, [6, 4][lod], (0.840, 0.700, 0.940, 0.790)); d = rows((path[-1] - path[-2])[None])[0]; pod = path[-1] + d * np.linspace(-0.004, 0.020, 6)[:, None]; _tube(kit, pod, np.array([0.003, 0.0068, 0.0085, 0.0085, 0.0068, 0.002]), [8, 5][lod], (0.944, 0.700, 0.996, 0.790))
    if lod < 2:
        ch = D.H.chin; a0 = lambda sd: D.at_z(np.array([sd * math.radians(82)]), np.array([D.zrim(math.radians(82)) + 0.010]))[0][0] * (0.93, 1, 1); under = np.array([0, ch[1] + 0.026, ch[2] - 0.004]); path, nr = Hd.taut(D.H, a0(1), a0(-1), via=(np.array([0.052, ch[1] + 0.034, ch[2] + 0.030]), under, np.array([-0.052, ch[1] + 0.034, ch[2] + 0.030])), n=[30, 14][lod]); G = ribbon(path, nr, 0.0165, 0.0014 if lod == 0 else 0); x0, y0, x1, y1 = RH["strap"]; kit.grid("strap", G, RH["strap"], "head", swap=True); fix(kit.pieces[-1], np.repeat(nr, G.shape[1], 0))
        i = int(len(path) * 0.24); t = unit(path[i + 1] - path[i - 1]); nn = unit(nr[i] - t * (nr[i] @ t)); B = Hd.box_shape(path[i] + nn * 0.001, t, np.cross(nn, t), nn, 0.030, 0.021, 0.0065, n=16 if lod == 0 else 8); fix(kit.grid("buckle", B, RH["buckle"], "head", wrap=True), (B - path[i]).reshape(-1, 3)); q = B[:, -1]; kit.fan("buckle", q, q.mean(0), RH["buckle"], "head", plane=(q.mean(0), t, np.cross(nn, t), 0.034)); fix(kit.pieces[-1], np.repeat(nn[None], len(q) + 1, 0))
    return kit


def _disc(kit, o, n, rad, h, k, lod):
    ex = unit(np.cross([0, 0, 1.0], n)); ey = np.cross(n, ex); a = np.linspace(0, 2 * math.pi, k, endpoint=False); ring = lambda s, z: o + rad * s * (np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ey) + n * z; prof = [(1.0, -0.008), (1.0, h * 0.55), (0.93, h * 0.92), (0.80, h), (0.72, h * 0.80)] if lod == 0 else [(1.0, -0.008), (0.95, h * 0.8), (0.72, h)]; G = np.stack([ring(s, z) for s, z in prof], 1); c = RH["pod"]; p = kit.grid("pod", G, c, "head", wrap=True); pl = np.stack([(p["v"] - o) @ ex, (p["v"] - o) @ ey], 1) / (rad * 2.3) + 0.5; q = pl[p["f"]] ; lens = np.array([(1.0 + 0.12 * (j == 0)) for j in range(len(prof))]); q = 0.5 + (q - 0.5) * lens[(p["f"] % len(prof))][..., None]; p["st"] = q; p["uv"] = np.array(c[:2]) + q * (np.array(c[2:]) - c[:2]); fix(p, (G - o + n * 0.01).reshape(-1, 3)); z = prof[-1][1]; kit.fan("pod", G[:, -1], o + n * z, c, "head", plane=(o, ex, ey, rad * 2.3)); fix(kit.pieces[-1], np.repeat(n[None], k + 1, 0))


def _tube(kit, path, rad, k, rect, name="boom", W="head"):
    t = rows(np.gradient(path, axis=0)); u = rows(np.cross(t, np.array([0.12, 0.2, 1.0]))); w = np.cross(t, u); a = np.linspace(0, 2 * math.pi, k, endpoint=False); rad = np.broadcast_to(rad, (len(path),)); N = u[None] * np.cos(a)[:, None, None] + w[None] * np.sin(a)[:, None, None]; G = path[None] + N * rad[None, :, None]; p = kit.grid(name, G, rect, W, wrap=True, n=N); return fix(p, N.reshape(-1, 3))


# ------------------------------------------------------------------------------------------------ visor, goggles (material glasses)
RG = dict(visor=(0.006, 0.300, 0.994, 0.994), disc=(0.006, 0.300, 0.994, 0.994), band=(0.006, 0.150, 0.994, 0.280), loop=(0.006, 0.010, 0.300, 0.140))


def build_glasses(kit, D, lod):
    if D.kind == "aero":
        top, bot = port(D); n = [40, 18, 9][lod]; m = [9, 5, 3][lod]; A = np.linspace(-PORT, PORT, n); v = np.linspace(0, 1, m); G = []; N = []; edge = 0.0020
        for j, t in enumerate(v): p, nn = D.at_z(A, bot(A) + (top(A) - bot(A)) * t); G.append(p + nn * 0.0030); N.append(nn)
        if lod < 2:
            p, nn = D.at_z(A, bot(A) - 0.0012); q, nq = D.at_z(A, top(A) + 0.0012); G = [p - nn * 0.001] + G + [q - nq * 0.001]; N = [N[0]] + N + [N[-1]]; v = np.r_[-0.03, v, 1.03]
        G, N = np.stack(G, 1), np.stack(N, 1); fix(kit.grid("visor", G, RG["visor"], "head", sv=(v + 0.03) / 1.06, n=N), N.reshape(-1, 3)); return kit
    e = D.H.eye[2]; n = [44, 22, 12][lod]; t = np.linspace(0, 2 * math.pi, n, endpoint=False); z0 = e + 0.096; hw, hh = 0.0850, 0.0345; ex = 2 / 2.9; cx, cy = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** ex, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** ex
    def ring(s, off):
        x = cx * s * hw; notch = 0.020 * np.exp(-(x / 0.019) ** 2) * (cy < 0) * s ** 2; z = z0 + cy * s * hh * (1 - 0.16 * (np.abs(x) / hw) ** 2) + notch - 0.006 * (np.abs(x) / hw) ** 2; a = x / 0.112; p, nn = D.at_z(a, z); return p + nn * off, nn
    prof = [(1.06, -0.001), (1.05, 0.009), (1.0, 0.0185), (0.94, 0.0215), (0.875, 0.0205), (0.860, 0.0165), (0.60, 0.0195), (0.30, 0.0208), (0.02, 0.0210)] if lod == 0 else ([(1.05, 0.0), (1.0, 0.0185), (0.875, 0.0205), (0.860, 0.0165), (0.45, 0.0205), (0.02, 0.0210)] if lod == 1 else [(1.05, 0.0), (0.96, 0.0205), (0.02, 0.021)])
    Q = [ring(s, o) for s, o in prof]; G, N = np.stack([q[0] for q in Q], 1), np.stack([q[1] for q in Q], 1); g = kit.grid("goggle", G, RG["disc"], "head", wrap=True); st = np.stack([np.stack([cx * s, cy * s * 0.52], 1) for s, _ in prof], 1).reshape(-1, 2) / 2.16 + 0.5; g["st"] = st[g["f"]]; c = np.array(RG["disc"]); g["uv"] = c[:2] + g["st"] * (c[2:] - c[:2]); fix(g, N.reshape(-1, 3))
    A = np.radians(np.linspace(43, 317, [40, 20, 10][lod])); zz = np.interp(np.degrees(A), [43, 75, 110, 180, 250, 285, 317], np.array([0.090, 0.082, 0.062, 0.034, 0.062, 0.082, 0.090]) + e); w = np.interp(np.degrees(A), [43, 60, 90, 270, 300, 317], [0.030, 0.034, 0.034, 0.034, 0.034, 0.030]) / 2; R_ = []
    for off, dz in ((-0.0005, -1.0), (0.0026, -0.92), (0.0030, 0.0), (0.0026, 0.92), (-0.0005, 1.0)) if lod == 0 else ((0.0005, -1.0), (0.0030, 0.0), (0.0005, 1.0)): p, nn = D.at_z(A, zz + dz * w); R_.append((p + nn * off, nn))
    fix(kit.grid("band", np.stack([a for a, _ in R_], 1), RG["band"], "head"), np.stack([b for _, b in R_], 1).reshape(-1, 3)); return kit


def paint_glasses(C, name, kind):
    X = C.X; n1, n2, n3 = C.noise(2, 1), C.noise(8, 2, 2), C.noise(60, 3, 3)
    def grade(t, stops): return np.stack([np.interp(t, np.linspace(0, 1, len(stops)), np.array(stops)[:, k]) for k in range(3)], 1)
    if kind == "aero":
        i = C.sel("visor"); u, v = C.st[i, 0], (C.st[i, 1] * 1.06 - 0.03); C.col[i] = grade(np.clip(v + 0.05 * np.sin(u * 6.5), 0, 1), [[0.46, 0.15, 0.09], [0.40, 0.17, 0.16], [0.17, 0.13, 0.24], [0.08, 0.10, 0.20]]); C.metal[i] = 0.92; C.rough[i] = 0.075 + 0.05 * ss(0.2, 0.9, n3[i]) + 0.015 * n2[i]; e = np.minimum(np.minimum(v, 1 - v) * 0.10, np.minimum(u, 1 - u) * 0.34); rub = ss(0.0032, 0.0024, e); C.col[i] = C.col[i] * (1 - rub[:, None]) + rub[:, None] * np.array([0.05, 0.05, 0.052]); C.metal[i] *= 1 - rub; C.rough[i] = C.rough[i] * (1 - rub) + 0.6 * rub; C.h[i] -= 0.0006 * np.exp(-((e - 0.0034) / 0.0008) ** 2)
        bug = ss(0.72, 0.9, n1[i]) * ss(0.2, 0.7, n2[i]); C.rough[i] += 0.25 * bug
        im, _ = text_mask("DUSKLINE", 400, 60); a = (u - 0.5) * 0.34 / 0.066; b = (v - 0.93) * 0.10 / 0.0099; m = X.sample_image(im, (a + 0.5) * 400, (0.5 - b) * 60) * (np.abs(a) < 0.5) * (np.abs(b) < 0.5) * 0.85; C.col[i] = C.col[i] * (1 - m[:, None]) + m[:, None] * np.array([0.93, 0.89, 0.80]); C.metal[i] *= 1 - m; C.rough[i] = C.rough[i] * (1 - m) + 0.4 * m
    else:
        i = C.sel("goggle"); q = (C.st[i] - 0.5) * 2.16; ex = 2.9; r = (np.abs(q[:, 0]) ** ex + np.abs(q[:, 1] / 0.52) ** ex) ** (1 / ex); lens = ss(0.872, 0.862, r); y = q[:, 1] / 0.52; L = grade(np.clip(0.5 + 0.5 * y + 0.06 * np.sin(q[:, 0] * 5), 0, 1), [[0.72, 0.42, 0.14], [0.80, 0.34, 0.12], [0.55, 0.20, 0.20], [0.24, 0.20, 0.34]]); fr = np.array([0.115, 0.108, 0.104]) * (1 + 0.10 * n1[i] + 0.10 * n3[i])[:, None]; pipe = ss(0.022, 0.012, np.abs(r - 0.965)); fr = fr * (1 - 0.0 * pipe[:, None]); C.col[i] = fr * (1 - lens[:, None]) + L * lens[:, None]; C.metal[i] = lens; C.rough[i] = 0.62 * (1 - lens) + lens * (0.06 + 0.06 * ss(0.2, 0.9, n3[i])); C.h[i] -= 0.0010 * np.exp(-((r - 0.868) / 0.010) ** 2); C.ao[i] = 1 - 0.55 * np.exp(-((r - 0.868) / 0.02) ** 2) - 0.45 * ss(1.02, 1.07, r)
        ang = np.arctan2(y, q[:, 0]); vent = ss(0.55, 0.8, np.sin(ang * 34)) * ss(0.985, 1.0, r) * ss(1.05, 1.03, r) * (np.abs(y) > 0.75); C.col[i] *= (1 - 0.7 * vent)[:, None]; C.h[i] -= 0.0008 * vent; scr = ss(0.78, 0.95, n1[i]) * lens; C.rough[i] += 0.18 * scr
        i = C.sel("band"); u, v = C.st[i, 0], C.st[i, 1]; web = np.sin(u * 2 * np.pi * 180) * np.sin(v * 2 * np.pi * 14 + (np.floor(u * 360) % 2) * np.pi); C.col[i] = np.array([0.125, 0.122, 0.120]) * (1 + 0.12 * web + 0.10 * n2[i])[:, None]; C.h[i] += 0.00012 * web; C.rough[i] = 0.82; m = ss(0.030, 0.015, np.abs(np.abs(v - 0.5) - 0.24)); C.col[i] = C.col[i] * (1 - m[:, None]) + m[:, None] * np.array([0.86, 0.36, 0.12]) * (1 + 0.08 * web)[:, None]; C.ao[i] = 0.55 + 0.45 * ss(0, 0.10, np.minimum(v, 1 - v))
    C.col = np.clip(C.col, 0, 1); return C.save(name, tint=False, q_base=88, q_normal=85, q_orm=82)


def text_mask(text, w, h, weight="Black", family="InterDisplay", italic=0.0, track=0.06):
    """White word on black, filled to the height, float 0..1."""
    from PIL import Image, ImageDraw
    import rider_tex as X
    k = 3; f = X.font(int(h * k * 1.12), weight, family); im = Image.new("L", (w * k, h * k), 0); d = ImageDraw.Draw(im); wd = sum(f.getlength(c) for c in text); tr = track * h * k; X.spaced_text(d, (w * k / 2, h * k / 2), text, f, 255, min(tr, (w * k * 0.98 - wd) / max(len(text) - 1, 1)))
    if italic: im = im.transform(im.size, Image.AFFINE, (1, italic, -italic * h * k / 2, 0, 1, 0), Image.BICUBIC)
    return np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255, None


def number_mask(text, w, h, italic=0.18, thick=0.2):
    """Racing number: heavy, slanted, filling the box."""
    from PIL import Image, ImageDraw
    import rider_tex as X
    k = 3; f = X.font(int(h * k * 1.36), "Black"); im = Image.new("L", (w * k, h * k), 0); d = ImageDraw.Draw(im); X.spaced_text(d, (w * k / 2, h * k / 2), text, f, 255, -0.02 * h * k); im = im.transform(im.size, Image.AFFINE, (1, italic, -italic * h * k / 2, 0, 1, 0), Image.BICUBIC); return np.asarray(im.resize((w, h), Image.BOX), np.float32) / 255


def paint_helmet(C, name, D):
    X = C.X; aero = D.kind == "aero"; i = C.sel("shell"); p = C.pos; q = p[i]; a = np.arctan2(q[:, 0], -(q[:, 1] - D.c[1])); z = q[:, 2] - D.H.eye[2]; ax = np.abs(q[:, 0]); y = q[:, 1] - D.c[1]; edge = np.interp(a, D.A, D.arim) - np.hypot(C.st[i, 0], C.st[i, 1]); n1, n2, n3 = C.noise(1.6, 1), C.noise(9, 2, 3), C.noise(70, 3, 3); org, navy, cream, blk = np.array([0.86, 0.33, 0.10]), np.array([0.105, 0.145, 0.285]), np.array([0.93, 0.90, 0.83]), np.array([0.045, 0.045, 0.048])
    C.col[i] = (0.955 + 0.012 * n3[i])[:, None]; C.rough[i] = 0.20 + 0.04 * n3[i] + 0.02 * n2[i]; C.h[i] = 0.000025 * C.noise(5.5, 9, 2)[i]; al = np.ones(len(i))
    def lay(c, m, hgt=0.00008, r=0.24):
        nonlocal al
        C.col[i] = C.col[i] * (1 - m[:, None]) + np.asarray(c, float) * m[:, None]; al = al * (1 - m); C.h[i] += hgt * m; C.rough[i] = C.rough[i] * (1 - m) + r * m
    band = lambda d, w, s=0.0004: ss(w + s, w - s, np.abs(d))
    def dark(m, d=0.0022): lay(blk, m, 0, 0.85); C.h[i] -= d * m; C.ao[i] *= 1 - 0.6 * m
    if aero:
        top, bot = port(D); inp = (np.abs(a) < PORT) * ss(-0.0005, 0.0005, np.minimum(top(a) - q[:, 2], q[:, 2] - bot(a))); dist = np.where(np.abs(a) < PORT, np.maximum(q[:, 2] - top(a), bot(a) - q[:, 2]), 1.0)
        sw = ax - (0.030 + 0.20 * np.clip(y + 0.02, 0, 1) * 0.55 + 0.012 * ss(0.0, 0.1, y)); lay(navy, ss(-0.0005, 0.0005, 0.0125 - np.abs(sw - 0.006)) * (z > 0.045)); lay(org, band(sw + 0.0125, 0.0030) * (z > 0.045))                                         # twin lines over the crown
        side = z + 0.012 - 0.20 * (y - 0.01) - 0.35 * np.clip(y - 0.05, 0, 1); lay(org, ss(-0.0005, 0.0005, 0.0170 - np.abs(side + 0.052)) * ss(-0.080, -0.079, y)); lay(navy, band(side + 0.0785, 0.0050) * ss(-0.080, -0.079, y)); lay(navy, ss(0.0005, -0.0005, z + 0.104 + 0.18 * np.clip(-y - 0.02, 0, 1)) * (y < 0.03))
        num = number_mask("12", 256, 200)
        for sd in (1, -1): u, v = (y - 0.075) * sd / 0.068, (z - 0.012 - 0.0) / 0.053; lay(navy, X.sample_image(num, (u + 0.5) * 256, (0.5 - v) * 200) * (np.abs(u) < 0.5) * (np.abs(v) < 0.5) * (q[:, 0] * sd > 0.02))
        for sd in (1, -1):                                         # chin vents, brow vents, exhausts under the tail
            d = np.maximum(np.abs((q[:, 0] * sd - 0.034) + 0.30 * (z + 0.095)) - 0.019 + 0.0, np.abs(z + 0.095) - 0.0070); dark(ss(0.0006, -0.0006, d) * (y < -0.05)); C.h[i] += 0.0009 * np.exp(-((d - 0.0018) / 0.0014) ** 2) * (y < -0.05); d = np.maximum(np.abs(q[:, 0] * sd - 0.040) - 0.013, np.abs(z - 0.072 + 0.06 * (q[:, 0] * sd - 0.04)) - 0.0034); dark(ss(0.0006, -0.0006, d) * (y < 0)); C.h[i] += 0.0008 * np.exp(-((d - 0.0016) / 0.0012) ** 2) * (y < 0)
        d = np.maximum(ax - 0.022, np.abs(z + 0.018) - 0.0045); dark(ss(0.0006, -0.0006, d) * (y > 0.08))
        for d in (np.abs(dist - 0.0016),): g = np.exp(-(d / 0.0009) ** 2); C.h[i] -= 0.0008 * g; C.ao[i] *= 1 - 0.5 * g
        C.col[i] *= (1 - 0.8 * inp)[:, None]; al = np.where(inp > 0.5, 0, al)
    else:
        lay(org, ss(-0.0005, 0.0005, 0.0165 - ax) * (z > 0.0)); lay(cream * 1.02, ss(-0.0004, 0.0004, 0.0030 - np.abs(ax - 0.0110)) * (z > 0)); lay(navy, band(ax - 0.0215, 0.0022) * (z > 0.0))
        for sd in (1, -1):                                         # our half sun above each ear cup, NOVA behind
            rgb, cov = X.emblem(256, seed=5); u, v = (y - 0.045) * sd / 0.056, (z - 0.038) / 0.056; m = X.sample_image(cov, (u + 0.5) * 256, (0.5 - v) * 256) * (np.abs(u) < 0.5) * (np.abs(v) < 0.5) * (q[:, 0] * sd > 0.03); lay(X.sample_image(rgb, np.clip(u + 0.5, 0, 1) * 255, np.clip(0.5 - v, 0, 1) * 255), m)
        nm = text_mask("NOVA", 300, 70)[0]; u, v = q[:, 0] / -0.082, (z + 0.030) / 0.0195; lay(navy, X.sample_image(nm, (0.5 + u) * 300, (0.5 - v) * 70) * (np.abs(u) < 0.5) * (np.abs(v) < 0.5) * (y > 0.04))
        g = np.exp(-((edge - 0.0165) / 0.0007) ** 2); C.h[i] -= 0.0005 * g; C.ao[i] *= 1 - 0.4 * g
        for k in range(18):                                        # rivets along the rim
            a0 = -math.pi + (k + 0.5) * 2 * math.pi / 18; r0 = np.interp(a0, D.A, D.arim) - 0.0225; c0 = np.array([math.sin(a0), math.cos(a0)]) * r0; d = np.hypot(C.st[i, 0] - c0[0], C.st[i, 1] - c0[1]); on = ss(0.0030, 0.0026, d); lay([0.62, 0.62, 0.61], on, 0.0007, 0.35); C.metal[i] = np.maximum(C.metal[i], on * 0.9)
    # chips, scratches, road dust
    from rider_cut import poly_dist
    s2 = C.st[i].astype(np.float64); rng = np.random.default_rng(31 if aero else 47); scr = np.zeros(len(i), np.float32)
    for _ in range(70 if aero else 150):
        t, r = rng.uniform(-math.pi, math.pi), rng.uniform(0.04, 0.30); c0 = np.array([math.sin(t), math.cos(t)]) * r; b = rng.uniform(0, math.pi); L = 0.004 + 0.022 * rng.random() ** 2.4; e = np.array([math.cos(b), math.sin(b)]) * L / 2; m = np.where((np.abs(s2 - c0) < L).all(1))[0]
        if len(m): d, sa, _ = poly_dist(s2[m], np.array([c0 - e, c0 + e])); scr[m] = np.maximum(scr[m], np.exp(-(d / rng.uniform(0.00025, 0.0005)) ** 2) * np.sin(np.pi * np.clip(sa / L, 0.03, 0.97)) * rng.uniform(0.2, 0.8))
    chip = ss(0.66, 0.74, n1[i] * 0.5 + n2[i] * 0.6) * ss(0.05, 0.005, edge) * (0.7 if not aero else 0.4); C.rough[i] += 0.25 * scr + 0.3 * chip; C.col[i] = C.col[i] * (1 - 0.35 * scr[:, None]) + 0.35 * scr[:, None] * np.array([0.62, 0.60, 0.57]); C.col[i] = C.col[i] * (1 - chip[:, None]) + chip[:, None] * np.array([0.40, 0.38, 0.36]); C.h[i] -= 0.00012 * chip + 0.00005 * scr; al = al * (1 - chip); dust = 0.30 * np.exp(-edge / 0.02) * (0.5 + 0.5 * n2[i]) + 0.10 * ss(0.1, 0.8, n3[i]); C.rough[i] += 0.22 * dust; C.col[i] *= 1 - dust[:, None] * np.array([0.14, 0.18, 0.24]); C.alpha[i] = al; C.ao[i] *= 1 - 0.35 * np.exp(-edge / 0.012 * 1.0) * 0.6
    j = C.sel("trim"); C.col[j] = np.array([0.075, 0.073, 0.072]) * (1 + 0.15 * n2[j])[:, None]; C.rough[j] = 0.62; C.alpha[j] = 0; j = C.sel("liner"); C.col[j] = np.array([0.070, 0.070, 0.076]) * (1 + 0.25 * n1[j])[:, None]; C.rough[j] = 0.95; C.ao[j] = 0.75 - 0.5 * C.st[j, 1]; C.alpha[j] = 0; C.h[j] += 0.0002 * n1[j]
    j = C.sel("pod"); s = (C.st[j] - 0.5) * 2.3; r = np.hypot(s[:, 0], s[:, 1]); C.col[j] = (np.array([0.16, 0.165, 0.18]) if not aero else np.array([0.10, 0.10, 0.105])) * (1 + 0.10 * n3[j])[:, None]; C.rough[j] = 0.45; C.alpha[j] = 0; C.ao[j] = 1 - 0.5 * np.exp(-((r - 0.73) / 0.03) ** 2) - 0.4 * ss(0.98, 1.02, r)
    if aero: bolt = ss(0.30, 0.28, r); C.col[j] = C.col[j] * (1 - bolt[:, None]) + bolt[:, None] * np.array([0.60, 0.60, 0.60]); C.metal[j] = bolt; slot = ss(0.05, 0.03, np.abs(s[:, 0])) * bolt; C.col[j] *= (1 - 0.7 * slot)[:, None]; m = ss(0.03, 0.01, np.abs(r - 0.52)); C.col[j] = C.col[j] * (1 - m[:, None]) + m[:, None] * org
    else: m = ss(0.70, 0.66, r); C.col[j] = C.col[j] * (1 - m[:, None]) + m[:, None] * org * 0.95 * (1 + 0.05 * n2[j])[:, None]; star = ss(0.02, 0.0, np.abs(r - 0.42)); C.col[j] = C.col[j] * (1 - star[:, None]) + star[:, None] * cream; tri = (s[:, 1] < 0.24 - 1.9 * np.abs(s[:, 0])) & (s[:, 1] > -0.20); C.col[j[tri]] = cream; C.h[j] += 0.0004 * m
    j = C.sel("boom"); C.col[j] = np.array([0.085, 0.083, 0.082]) * (1 + 0.2 * n1[j])[:, None]; C.rough[j] = 0.7; C.alpha[j] = 0; j = C.sel("strap"); u, v = C.st[j, 0], C.st[j, 1]; web = np.sin(u * 2 * np.pi * 120) * np.sin(v * 2 * np.pi * 8 + (np.floor(u * 240) % 2) * np.pi); C.col[j] = np.array([0.135, 0.130, 0.125]) * (1 + 0.14 * web + 0.1 * n2[j])[:, None]; C.h[j] += 0.00014 * web; C.rough[j] = 0.8; C.alpha[j] = 0
    j = C.sel("buckle"); C.col[j] = np.array([0.10, 0.10, 0.105]); C.rough[j] = 0.4; C.alpha[j] = 0; C.col = np.clip(C.col, 0, 1); C.metal = np.clip(C.metal, 0, 1); return C.save(name, q_base=90, q_normal=88, q_orm=82, orm_size=512)


# ------------------------------------------------------------------------------------------------ hair
def cull(kit, D):
    """Hair that the helmet hides is left out."""
    for p in kit.pieces:
        m = D.inside(p["v"])[p["f"]].all(1); p["f"], p["uv"], p["st"] = p["f"][~m], p["uv"][~m], p["st"][~m]
    kit.pieces = [p for p in kit.pieces if len(p["f"])]


def build_hair(kit, H, D, lod, nova):
    Hd.build_hair(kit, H, lod, style="short"); cull(kit, D)
    if not nova: return kit
    sc = Hd.Scalp(H); e = H.eye[2]; rng = np.random.default_rng(23); ix = lambda *q: [kit.bones.index(k) for k in q]
    # the tail: gathered in the nape below the rim, a full bundle that ends in a loose brush
    p0, n0 = sc.at(0.0, e - 0.092); t = np.linspace(0, 1, 40); L = 0.175; mid = p0 + np.stack([0.006 * np.sin(t * 5), 0.006 + 0.040 * (1 - np.exp(-t * 7)) + 0.004 * t, 0.010 * np.exp(-t * 9) - L * t], 1); rad = np.interp(t, [0, 0.05, 0.11, 0.30, 0.65, 1], [0.010, 0.0085, 0.0100, 0.0185, 0.0165, 0.0055]); tg = rows(np.gradient(mid, axis=0)); X_ = np.tile([1.0, 0, 0], (40, 1)); Y_ = rows(np.cross(tg, X_))
    def bend(P): s = np.clip((p0[2] - np.asarray(P).reshape(-1, 3)[:, 2]) / L, 0, 1); W = np.zeros((len(s), len(kit.bones))); h, n, s3 = ix("head", "neck_01", "spine_03"); W[:, h] = 1 - 0.75 * ss(0.05, 0.9, s); W[:, n] = 0.45 * ss(0.05, 0.9, s); W[:, s3] = 0.30 * ss(0.05, 0.9, s); return W
    k = [14, 8, 5][lod]; q = np.linspace(0, 39, [16, 8, 5][lod]).astype(int); a = np.linspace(0, 2 * math.pi, k, endpoint=False); N = X_[None, q] * np.cos(a)[:, None, None] + Y_[None, q] * np.sin(a)[:, None, None] * 0.8; G = mid[None, q] + N * (rad[q] * 0.90)[None, :, None]; N = rows(N.reshape(-1, 3)).reshape(N.shape); fix(kit.grid("tail", G, (0.02, 0.985, 0.60, 0.665), bend(G), wrap=True, n=N), N.reshape(-1, 3))
    for j in range([26, 12, 5][lod]):
        ang = rng.uniform(0, 2 * math.pi) if j > 8 else j * 2 * math.pi / 9; f0 = rng.uniform(0.02, 0.30); f1 = min(f0 + rng.uniform(0.55, 0.80), 1.12); s = np.linspace(f0, f1, [8, 5, 3][lod]); m = np.stack([np.interp(s, t, mid[:, c]) for c in range(3)], 1); m[:, 2] -= np.clip(s - 1, 0, 1) * L; r = np.interp(s, t, rad) * rng.uniform(0.98, 1.22) + 0.010 * np.clip(s - 0.6, 0, 1) * rng.uniform(0, 1.6); an = ang + rng.normal(0, 0.35) * (s - f0); d = np.stack([np.cos(an), np.sin(an) * 0.85, 0 * s], 1); d = rows(d @ np.array([[1.0, 0, 0], [0, 1.0, 0.05], [0, 0, 1]])); path = m + d * r[:, None]; Ch.lock(kit, path, d, [0.017, 0.026, 0.040][lod] * rng.uniform(0.8, 1.15), lod, rng, bend(np.repeat(path[None], 2, 0)))
    if lod < 2:
        i = 3; o = mid[i]; an = np.linspace(0, 2 * math.pi, [16, 9][lod] + 1); path = o + X_[i] * (np.cos(an) * rad[i] * 1.12)[:, None] + Y_[i] * (np.sin(an) * rad[i] * 1.0)[:, None]; _tube(kit, path, 0.0032, 5, (0.62, 0.97, 0.98, 0.985), "tie")
        # strands that have come loose round the face
        for a0, a1, ln, wd in ((14, 30, 0.040, 0.013), (24, 44, 0.050, 0.014), (36, 56, 0.056, 0.014), (47, 63, 0.062, 0.013), (-20, -36, 0.036, 0.012), (-33, -53, 0.050, 0.014), (-46, -64, 0.060, 0.013), (58, 70, 0.075, 0.011), (-57, -71, 0.078, 0.011)):
            s = np.linspace(0, 1, [7, 4][lod]); a = np.radians(a0 + (a1 - a0) * s ** 0.8); z = D.zrim(np.radians(a0)) + 0.008 - ln * s ** 1.25; c = np.stack([np.sin(a) * 0.16, D.c[1] - np.cos(a) * 0.18, z], 1); cp, nn, d = H.skin.signed(c)
            for _ in range(2): cp = cp + (np.array([0, 0, 1.0]) * (z - cp[:, 2])[:, None]); cp, nn, d = H.skin.signed(cp + nn * 0.004)
            path = cp + nn * (0.0045 + 0.006 * np.sin(np.pi * s) + 0.002 * s)[:, None]; Ch.lock(kit, path, nn, wd * [1, 1.5][lod], lod, rng, "head")
    return kit
