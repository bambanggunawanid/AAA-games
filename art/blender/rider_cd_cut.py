"""From drape to mesh and texture for the clothes of Otto and Pip: sewn-on pockets, lining of the hood, cords, prints, fabrics."""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import rider_lib as R, rider_cut as Ct, rider_tex as X, rider_cd_wear as Cw
from rider_lib import log
from rider_cloth import polyline_length, resample, bezier
from rider_wear import smoothstep
from rider_cut import _noise, _line

ss = X.smoothstep


# ------------------------------------------------------------------------------------------------ pieces sewn onto the cloth
def patches(D, lod):
    """List of dicts: name, size (metres in the atlas), grid of panel coordinates and offsets from the cloth."""
    I = D.info; out = []; n = lambda a, b, c: (a, b, c)[lod]
    def box(name, at, w, h, nu, nv, edge, bulge, tilt=0.0, shape=None, open_=()):
        """at(a, b) -> (panel, uv) for metres a across and b down from the top middle; a box with a stitched rim."""
        s = np.r_[-1, np.linspace(-1, 1, nu), 1]; t = np.r_[0, np.linspace(0, 1, nv), 1]; S, T = np.meshgrid(s, t, indexing="ij"); rim = np.zeros_like(S, bool); rim[[0, -1]] = True; rim[:, [0, -1]] = True; W = w / 2 if shape is None else shape(T); a, b = S * W, T * h
        off = np.where(rim, -0.0012, edge + bulge * np.clip(1 - np.abs(S) ** 3, 0, 1) * np.clip(np.sin(np.pi * np.clip(0.12 + 0.80 * T, 0, 1)), 0, 1) + tilt * T); out.append(dict(name=name, w=w + 0.006, h=h + 0.006, S=S, T=T, a=a, b=b, off=off, at=at, rim=rim))
    if D.part == "jeans":
        fo, bo = I["front"][0], I["back"][0]; big = D.who == "rider_c"
        for s in "lr":
            sg = 1.0 if s == "l" else -1.0
            def at(a, y, s=s, sg=sg):                                     # a > 0 on the front, measured from the outseam
                f = a > 0; return np.where(f, D.G.names.index(f"front_{s}"), D.G.names.index(f"back_{s}")), lambda front: (np.stack([sg * (np.interp(y, fo[:, 1], fo[:, 0]) + a), y], -1) if front else np.stack([-sg * (np.interp(y, bo[:, 1], bo[:, 0]) - a), y], -1))
            if big:
                top = -0.030; box(f"cargo_{s}", lambda a, b, at=at: at(a - 0.018, top - b), 0.168, 0.185, n(9, 6, 4), n(9, 6, 4), 0.0095, 0.0085); box(f"flap_{s}", lambda a, b, at=at: at(a - 0.018, top + 0.010 - b), 0.180, 0.070, n(9, 6, 4), n(4, 3, 3), 0.0155, 0.0040, tilt=0.0045)
    elif I["kind"] == "hoodie":
        L = I["length"]; y0 = -L + Cw.RIB_HEM + 0.010; hh = 0.205; ip = D.G.names.index("front"); at = lambda a, b: (np.full(np.shape(a), ip), lambda front: np.stack([a, y0 + hh - b], -1)); half = lambda T: np.interp(T, [0, 0.30, 0.74, 1.0], [0.100, 0.118, 0.182, 0.182]); box("pouch", at, 0.364, hh, n(13, 8, 5), n(9, 6, 4), 0.0030, 0.0085, shape=half)
        if lod < 2:
            for sg in (1, -1):
                k = n(13, 7, 0); q = np.linspace(0, 1, k); px = sg * (0.030 + 0.012 * q + 0.010 * np.sin(q * 5.0 + (sg > 0))); py = -I["front"] - 0.012 - q * (0.205 if sg > 0 else 0.188); out.append(dict(name=f"cord_{'l' if sg > 0 else 'r'}", w=0.022, h=0.200, cord=(px, py, ip)))
    return out


def fit_atlas(D):
    """Panels and patches on shelves of a square sheet, as small as they fit."""
    items = {}
    for p in D.pattern.panels: o = D.pattern.outline(p) * (D.out[p], 1); items[p] = (o.min(0), o.max(0), D.out[p])
    for q in patches(D, 0): items[q["name"]] = (np.zeros(2), np.array([q["w"], q["h"]]), 1)
    order = sorted(items, key=lambda p: -(items[p][1] - items[p][0])[1]); gap = 0.008
    for size in np.arange(0.8, 2.0, 0.01):
        shelves = []; ok = True; place = {}
        for p in order:
            lo, hi, sg = items[p]; w, h = hi - lo; k = next((s for s in shelves if s[1] + w + gap <= size), None)
            if k is None:
                y = shelves[-1][0] - shelves[-1][2] - gap if shelves else size - gap; k = [y, gap, h]; shelves.append(k)
                if y - h < 0 or w + 2 * gap > size: ok = False; break
            place[p] = (sg, k[1] - lo[0], k[0] - hi[1]); k[1] += w + gap
        if ok: log(D.who, D.part, "atlas", round(float(size), 2), "m"); return Ct.Atlas(float(size), place)


def garment(D, at, h, lips, lod, adapt=0.45):
    """Ct.garment_lod plus pockets, cords and lining. Adds per triangle: pid (0 cloth, k-th patch) and st per corner."""
    L = Ct.garment_lod(D, at, h, adapt, lips=lips); no = L["outer"]; V, N, W, F, UV, PU, PN, wd, dk = [L["v"]], [L["n"]], [L["W"]], [L["f"][:no]], [L["uv"][:no]], [L["pu"][:no]], [L["pan"][:no]], [L["wind"]], [L["dark"]]; PID = [np.zeros(no, int)]; ST = [np.zeros((no, 3, 2))]; off = len(L["v"]); names = []; gmask = _Loose(D)
    for ip, q in enumerate(patches(D, lod)):
        names.append(q["name"])
        if "cord" in q:
            px, py, pan = q["cord"]; k = len(px); uv = np.stack([px, py], 1); loc = D.G.locate(uv, np.full(k, pan)); x = D.get(D.x, loc); n = D.get(D.ns, loc); n /= np.linalg.norm(n, axis=1, keepdims=True); x = ndi.gaussian_filter1d(x, 1.0, axis=0, mode="nearest"); t = np.gradient(x, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); sd = np.cross(t, n); r = np.r_[np.full(k - 1, 0.0027), 0.0034]; c = x + n * (r + 0.0008)[:, None]; m = 5 if lod == 0 else 3; a = np.arange(m) / m * 2 * math.pi; P = c[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * n[:, None] + np.sin(a)[None, :, None] * sd[:, None]); nn = P - c[:, None]; i, j = np.meshgrid(np.arange(k - 1), np.arange(m), indexing="ij"); i, j = i.ravel(), j.ravel(); j2 = (j + 1) % m; id_ = lambda i, j: i * m + j
            f = np.vstack([np.stack([id_(i, j), id_(i + 1, j), id_(i + 1, j2)], 1), np.stack([id_(i, j), id_(i + 1, j2), id_(i, j2)], 1)]); st = np.vstack([np.stack([np.stack([j / m, i / (k - 1)], 1), np.stack([j / m, (i + 1) / (k - 1)], 1), np.stack([(j + 1) / m, (i + 1) / (k - 1)], 1)], 1), np.stack([np.stack([j / m, i / (k - 1)], 1), np.stack([(j + 1) / m, (i + 1) / (k - 1)], 1), np.stack([(j + 1) / m, i / (k - 1)], 1)], 1)]); v = P.reshape(-1, 3); nn = nn.reshape(-1, 3); w = np.repeat(D.get(D.W, loc), m, 0); fl = (R.face_normals(v, f) * nn[f[:, 0]]).sum() < 0; f, st = (f[:, ::-1], st[:, ::-1]) if fl else (f, st); pu = np.repeat(uv, m, 0)[f]; pn = np.full(len(f), pan); loc_uv = np.stack([st[..., 0] * q["w"] * 0.94, (1 - st[..., 1]) * q["h"]], -1); win = np.repeat(gmask(uv, np.full(k, pan)), m); drk = np.ones(len(v))
        else:
            pan, uvf = q["at"](q["a"], q["b"]); front = np.array([D.G.names[i].startswith("front") for i in pan.ravel()]).reshape(pan.shape); u1, u0 = uvf(True), uvf(False); uv = np.where(front[..., None], u1, u0); sh = pan.shape; loc = D.G.locate(uv.reshape(-1, 2), pan.ravel()); x = D.get(D.x, loc).reshape(sh + (3,)); n = D.get(D.ns, loc).reshape(sh + (3,)); sg = (1.0, 0.7, 0.4)[lod]; xs, n = [ndi.gaussian_filter(q_, (sg, sg, 0), mode="nearest") for q_ in (x, n)]; n /= np.linalg.norm(n, axis=2, keepdims=True); lift = np.clip(((x - xs) * n).sum(2, keepdims=True), 0, 0.01); inner = xs + n * lift; P = np.where(q["rim"][..., None], x, inner) + n * q["off"][..., None]
            nu, nv = sh; i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij"); i, j = i.ravel(), j.ravel(); id_ = lambda i, j: i * nv + j; quad = np.stack([id_(i, j), id_(i + 1, j), id_(i + 1, j + 1), id_(i, j + 1)], 1); f = np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]); v = P.reshape(-1, 3); nn = R.vertex_normals(v, f); fl = (nn * n.reshape(-1, 3)).sum() < 0; f = f[:, ::-1] if fl else f; nn = -nn if fl else nn; w = D.get(D.W, loc); fr = front.ravel()[f].mean(1) > 0.5; pu = np.where(fr[:, None, None], u1.reshape(-1, 2)[f], u0.reshape(-1, 2)[f]); pf = np.array([D.G.names[a] for a in range(len(D.G.names))]); base = pan.ravel()[f]; pn = np.where(fr, base.max(1), base.max(1)); pn = np.array([next((b for b in row if D.G.names[b].startswith("front") == g), row[0]) for row, g in zip(base, fr)]); stv = np.stack([(q["a"] / q["w"] + 0.5).ravel(), q["T"].ravel()], 1)
            slip = np.where(q["rim"], 0.0022, 0.0).ravel(); st = stv[f]; ex = np.stack([(q["a"] + np.sign(q["S"]) * q["rim"] * (np.abs(q["S"]) > 0.99) * 0.0026).ravel() + q["w"] / 2, q["h"] - 0.003 - (q["b"] + np.where(q["rim"] & (q["T"] > 0.99), 0.0026, 0) - np.where(q["rim"] & (q["T"] < 0.01), 0.0026, 0)).ravel()], 1); loc_uv = ex[f]; win = gmask(uv.reshape(-1, 2), pan.ravel()); drk = np.where(q["rim"].ravel(), 0.55, 1.0)
        V.append(v); N.append(nn); W.append(w); F.append(f + off); off += len(v); UV.append(at.uv(q["name"], loc_uv)); PU.append(pu); PN.append(pn); wd.append(win); dk.append(drk); PID.append(np.full(len(f), ip + 1)); ST.append(st)
    rimv = np.zeros(0, int); outer = sum(len(f) for f in F); F.append(L["f"][no:]); UV.append(L["uv"][no:]); PU.append(L["pu"][no:]); PN.append(L["pan"][no:]); PID.append(np.zeros(len(L["f"]) - no, int)); ST.append(np.zeros((len(L["f"]) - no, 3, 2)))
    if D.info["kind"] == "hoodie":                                       # lining of the hood
        g = L["g"]; hp = [D.G.names.index(p) for p in ("hood_l", "hood_r")]; m = np.isin(L["pan"][:no], hp); f = L["f"][:no][m]; uq = np.unique(f); mp = -np.ones(len(L["v"]), int); mp[uq] = np.arange(len(uq)); d = g.weld(D.info["hood_x"] - np.abs(g.uv[:, 0]))[uq]; v = L["v"][uq] - L["n"][uq] * 0.0040; rimv = off + np.where(d < 0.010)[0]; V.append(v); N.append(-L["n"][uq]); W.append(L["W"][uq]); wd.append(L["wind"][uq]); dk.append(np.interp(d, [0, 0.02, 0.10], [0.95, 0.80, 0.55])); ff = [mp[f][:, ::-1] + off]; uu = [L["uv"][:no][m][:, ::-1]]; pp = [L["pu"][:no][m][:, ::-1]]; nn = [L["pan"][:no][m]]
        for h in ("hood_l", "hood_r"):                                    # the turned edge between cloth and lining
            i = g.eidx[(h, "open")]; a, b = g.sv[i], mp[g.sv[i]] + off; u = at.uv(h, g.uv[i]); q = np.vstack([np.stack([a[:-1], a[1:], b[1:]], 1), np.stack([a[:-1], b[1:], b[:-1]], 1)]); uq2 = np.vstack([np.stack([u[:-1], u[1:], u[1:]], 1), np.stack([u[:-1], u[1:], u[:-1]], 1)]) + np.array([[[0, 0], [0, 0], [1e-5, 1e-5]]]); al = np.vstack(V); c = al[q].mean(1); k = g.sv[i]; out = np.gradient(L["v"][k], axis=0); inn = L["v"][np.unique(f)].mean(0); fl = (R.face_normals(al, q) * (c - al[np.setdiff1d(np.unique(L["f"][:no][m]), k)][np.argmin(np.linalg.norm(al[np.setdiff1d(np.unique(L["f"][:no][m]), k)][None, :, :] - c[:, None, :], axis=2), 1)])).sum(1) < 0; q[fl] = q[fl][:, ::-1]; uq2[fl] = uq2[fl][:, ::-1]; ff.append(q); uu.append(uq2); pp.append(np.repeat(g.uv[i][:1][None], len(q), 0).repeat(3, 1)); nn.append(np.full(len(q), g.names.index(h)))
        F += ff; UV += uu; PU += pp; PN += nn; PID += [np.zeros(len(q), int) for q in ff]; ST += [np.zeros((len(q), 3, 2)) for q in ff]
    return dict(v=np.vstack(V), n=np.vstack(N), W=np.vstack(W), f=np.vstack(F), uv=np.vstack(UV), wind=np.concatenate(wd), dark=np.concatenate(dk), pu=np.vstack(PU), pan=np.concatenate(PN), outer=outer, g=L["g"], pid=np.concatenate(PID), st=np.vstack(ST), patches=names, rimv=rimv)


class _Loose:
    """Wind mask at loose points of the pattern."""
    def __init__(self, D): self.D = D
    def __call__(self, uv, pan):
        self.uv, self.pan, self.names, self.ns = uv, pan, self.D.G.names, len(uv); self.weld = lambda a: np.asarray(a); return Cw.wind_mask(self.D, self)


class Sheet(Ct.Sheet):
    """Texture in progress; texels of patches answer to their patch only, not to the panel below."""

    def __init__(self, D, atlas, lod0, obj, size):
        super().__init__(D, atlas, lod0, obj, size); no = lod0["outer"]; self.pid = lod0["pid"][:no][self.ras.t]; self.st = self.ras.flat(lod0["st"][:no]); on = self.pid > 0; self.home = self.pan.copy(); self.pan = np.where(on, -1, self.pan); n = self.ras.flat(self.fr["N"]); n /= np.linalg.norm(n, axis=1, keepdims=True); self.nw[on] = n[on]; self.patch = {q["name"]: (k + 1, q) for k, q in enumerate(patches(D, 0))}; self.cloth = ~on

    def on(self, name):
        """Texels of a patch with metres across from the middle and down from the top."""
        k, q = self.patch[name]; i = np.where(self.pid == k)[0]; return i, (self.st[i, 0] - 0.5) * q["w"], self.st[i, 1] * (q["h"] - 0.006), q

    def sew(self, i, d, s, pitch=0.0034, width=0.0007, height=0.0004, sink=0.0003):
        """Stitches on arbitrary texels: d distance to the row, s along it."""
        a = np.sqrt(np.clip(1 - (d / width) ** 2, 0, 1)) * np.clip((0.37 - np.abs((s / pitch) % 1 - 0.5)) / 0.1, 0, 1); self.h[i] += height * a - sink * np.exp(-(d / (width * 2.3)) ** 2); self.thread[i] = np.maximum(self.thread[i], np.clip(1.35 * a, 0, 1))


# ------------------------------------------------------------------------------------------------ prints
def _wear(cov, seed, amount=1.0):
    n = cov.shape[0]; rng = np.random.default_rng(seed); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); from scipy.spatial import cKDTree
    pts = rng.uniform(0, 1, (3600, 2)) * n; wob = [X.smooth_noise((n, n), n / 60, seed + k) * n * 0.006 for k in (3, 4)]; m = cov > 0.02; dd, _ = cKDTree(pts).query(np.stack([(yy + wob[0])[m], (xx + wob[1])[m]], 1), k=2); cr = np.full((n, n), 9.0, np.float32); cr[m] = (dd[:, 1] - dd[:, 0]) / n; thin = ss(-0.10, 0.75, X.smooth_noise((n, n), n / 7, seed + 11, 3)); crack = (1 - ss(0.0006, 0.0022, cr)) * (0.10 + 0.72 * thin); pin = ss(0.60, 0.80, X.smooth_noise((n, n), 2.4, seed + 21)) * (0.15 + 0.50 * thin); return np.clip(cov * np.clip(1 - amount * (0.80 * crack + pin), 0, 1), 0, 1)


def print_sun(n=1200):
    """Otto's shirt: a huge noon sun with blunt rays over a mountain road, lettered HEAVY SUNDAY."""
    k = 2; N = n * k; yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); x, y = (xx + .5) / N - .5, .5 - (yy + .5) / N - 0.085; aa = 1.2 / N; st = lambda d: np.clip(d / aa + .5, 0, 1); r, a = np.hypot(x, y), np.arctan2(x, y); cov = st(0.205 - r) * (1 - st(0.0065 - np.abs(r - 0.186))); K = 18; u = (a / (2 * math.pi) * K + 0.5) % 1 - 0.5; idx = np.round(a / (2 * math.pi) * K).astype(int) % 2; wdt = (0.36 - 0.55 * (r - 0.22)) * (idx * 0.18 + 0.82); ray = st((wdt - np.abs(u) * 1.0) * r * 2 * math.pi / K) * st(r - 0.223) * st((0.355 + 0.045 * idx) - r); cov = np.maximum(cov, ray)
    ridge = -0.075 + 0.060 * np.exp(-((x + 0.10) / 0.055) ** 2) + 0.038 * np.exp(-((x - 0.085) / 0.045) ** 2) + 0.010 * np.sin(x * 60); land = st(ridge - y) * st(0.186 - r); cov = cov * (1 - land); hl = st(0.0042 - np.abs(ridge - y)) * st(0.186 - r); cov = np.maximum(cov, hl); d = np.clip(ridge - 0.012 - y, 0, 1); cx = 0.035 * np.sin(d * 34) * np.exp(-d * 5); hw = 0.006 + d * 0.42; road = st(hw - np.abs(x - cx)) * st(ridge - 0.012 - y) * st(0.172 - r); dash = st(hw * 0.10 - np.abs(x - cx)) * (np.floor(np.log(d + 0.02) * 4.2) % 2 == 0); cov = np.maximum(cov, road * (1 - dash))
    im = Image.new("L", (N, N), 0); dr = ImageDraw.Draw(im); X.spaced_text(dr, (N / 2, int(N * 0.905)), "HEAVY SUNDAY", X.font(int(N * 0.116), "Black"), 255, N * 0.0035); X.spaced_text(dr, (N / 2, int(N * 0.978)), "GRAVITY WORKS ON EVERYONE", X.font(int(N * 0.033), "Bold"), 255, N * 0.0055); cov = np.maximum(cov * (y > -0.33), np.asarray(im, np.float32) / 255); t = np.clip((0.42 - y) / 0.95, 0, 1); stops = np.array([[250, 206, 96], [246, 178, 62], [236, 140, 48], [230, 214, 178]], np.float32) / 255; rgb = np.stack([np.interp(t, [0, .35, .72, .80], stops[:, c]) for c in range(3)], -1); f = lambda q: q.reshape((n, k, n, k) + q.shape[2:]).mean((1, 3)); return f(rgb), _wear(f(cov), 17)


def print_pip(n=1200):
    """Pip's hoodie: PIP in fat letters; a low sun sits in the first P, the road runs through the I."""
    k = 2; N = n * k; im = Image.new("L", (N, N), 0); d = ImageDraw.Draw(im); f = X.font(int(N * 0.60), "Black"); X.spaced_text(d, (N / 2, int(N * 0.44)), "PIP", f, 255, -N * 0.012); L = np.asarray(im, np.float32) / 255; ys, xs = np.where(L > 0.5); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); s = 0.97 * N / (x1 - x0); im = im.crop((x0, y0, x1 + 1, y1 + 1)).resize((int((x1 - x0) * s), int((y1 - y0) * s)), Image.LANCZOS); W, H = im.size; top = int(N * 0.17); A = Image.new("L", (N, N), 0); A.paste(im, ((N - W) // 2, top)); L = np.asarray(A, np.float32) / 255
    fat = ndi.grey_dilation(L[::4, ::4], footprint=np.hypot(*np.mgrid[-9:10, -9:10]) <= 9.2); out = np.asarray(Image.fromarray((fat * 255).astype(np.uint8)).resize((N, N), Image.BILINEAR), np.float32) / 255; gap = ndi.grey_dilation(L[::4, ::4], footprint=np.hypot(*np.mgrid[-4:5, -4:5]) <= 4.2); gap = np.asarray(Image.fromarray((gap * 255).astype(np.uint8)).resize((N, N), Image.BILINEAR), np.float32) / 255; line = np.clip(out - gap, 0, 1); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); x, y = xx / N - 0.5, yy / N; mid = L[int(top + H * 0.9)]; cols = np.where(mid > 0.5)[0] / N - 0.5; iw = cols[(cols > -0.12) & (cols < 0.12)]; cx = iw.mean() if len(iw) else 0.0; v = (y - top / N) / (H / N); hw = 0.004 + 0.018 * v; dash = (np.abs(x - cx) < hw) * (np.floor(v ** 0.7 * 9) % 2 == 0) * (v > 0.03) * (v < 0.97)
    for q in (0.38, 0.52, 0.65, 0.77, 0.88): L = L * (1 - (np.abs(v - q) < 0.006 + 0.016 * (q - 0.3)) * (np.abs(x - cx) > iw.max() - cx + 0.01 if len(iw) else 1))
    L = L * (1 - dash); cov = np.maximum(L, line); im = Image.new("L", (N, N), 0); d = ImageDraw.Draw(im); yb = top + H + int(N * 0.095); X.spaced_text(d, (N / 2, yb), "EIGHT WHEELS NO FEAR", X.font(int(N * 0.056), "Black"), 255, N * 0.010); cov = np.maximum(cov, np.asarray(im, np.float32) / 255); r = np.hypot(x, y - top / N + 0.028); a = np.arctan2(x, -(y - top / N + 0.028)); u = (a / math.pi * 7) % 1 - 0.5; sun = ((r < 0.052) | ((r > 0.064) & (r < 0.094) & (np.abs(u) < 0.22))) & (y < top / N - 0.030); cov = np.maximum(cov, sun); t = np.clip(v, 0, 1); stops = np.array([[232, 74, 58], [206, 48, 62], [120, 40, 84]], np.float32) / 255; rgb = np.stack([np.interp(t, [0, .5, 1], stops[:, c]) for c in range(3)], -1); rgb = np.where((line > L)[..., None], np.array([0.17, 0.20, 0.33]), rgb); rgb = np.where((v > 1.02)[..., None], np.array([0.17, 0.20, 0.33]), rgb); f = lambda q: q.reshape((n, k, n, k) + q.shape[2:]).mean((1, 3)); return f(rgb.astype(np.float32)), _wear(f(cov.astype(np.float32)), 27, 0.7)


def put(P, col, alpha, rough, art, panel, sx, x0, ytop, width, tone):
    rgb, cov = art; n = cov.shape[0]; m = np.where(P.sel(panel))[0]; x, y = P.p[m, 0], P.p[m, 1]; u, t = (x * sx - x0) / width * n - 0.5, (ytop - y) / width * n - 0.5; k = (u > -1) & (u < n) & (t > -1) & (t < n); m, u, t = m[k], u[k], t[k]; so = n / width * P.texel * 0.42; cv = np.clip(X.sample_image(ndi.gaussian_filter(cov, so), u, t) * tone[m], 0, 1); ink = X.sample_image(rgb, u, t) * (0.96 + 0.05 * tone[m])[:, None]; col[m] = col[m] * (1 - cv[:, None]) + ink * cv[:, None]; alpha[m] = 1 - cv; rough[m] = rough[m] * (1 - cv) + 0.62 * cv; P.h[m] += 0.00010 * cv


# ------------------------------------------------------------------------------------------------ fabrics
def _jersey(P, wale=0.00185, amp=1.0):
    x, y = P.p[:, 0], P.p[:, 1]; w = np.sin(2 * np.pi * x / wale + 0.7 * _noise(P, (30, 6), 1)); c = np.sin(2 * np.pi * (y / (wale * 1.3) + 0.25 * np.sign(w))); slub = _noise(P, (1.1, 9), 2) * 0.6 + _noise(P, (0.9, 0.9), 3) * 0.55; P.h += amp * (0.000036 * w * (0.75 + 0.25 * c) + 0.000030 * slub) + 0.00016 * _noise(P, 26, 4, 2); return w, slub


def _creases(P, D, k=1.0):
    """Wash creases and broad folds, as on the other shirts."""
    x, y = P.p[:, 0], P.p[:, 1]; fan = np.arctan2(x, -y + 0.35); wx = (x + 0.018 * _noise(P, 95, 41, 2)) * np.cos(fan * 0.6) - y * np.sin(fan * 0.6) * 0.35; cr = np.zeros(len(x))
    for cell, sd, am in ((0.052, 42, 1.0), (0.027, 43, 0.45)): q = X.noise3(np.stack([wx / cell, y / (cell * 3.4), P.home * 7.3], 1), 1.0, sd, 2, 0.45); cr += am * (1 - np.abs(np.clip(q * 1.35, -1, 1))) ** 3.2
    P.h += (k * 0.00075 * cr * (0.35 + 0.65 * ss(-0.25, 0.55, _noise(P, 120, 44, 2))) * P.cloth).astype(P.h.dtype); side = np.abs(x) / D.info["chest"]; torso = P.sel("front", "back"); hang = X.noise3(np.stack([(x + 0.02 * _noise(P, 130, 53, 2)) / 0.070, y / 0.30, P.home * 3.3 + 9], 1), 1.0, 54, 2, 0.4); rd = (1 - np.abs(np.clip(hang * 1.5, -1, 1))) ** 2; P.h += np.where(torso, k * 0.0034 * rd * smoothstep(-0.34, -0.52, y) * (1 - 0.7 * smoothstep(0.80, 0.45, side)), 0).astype(P.h.dtype)


def _save(D, P, part, col, rough, ao, alpha, metal=None, orm=1024):
    col = np.clip(col, 0, 1); return X.save_maps(f"{D.who}_{part}", P.image(col, 0.85), P.normal_map(), P.image(rough, 0.9), P.image(np.zeros(len(rough)) if metal is None else metal), P.image(np.clip(ao, 0, 1) * (0.55 + 0.45 * P.cav), 1), P.mask, P.image(alpha, 1), q_base=88, q_normal=86, q_orm=80, orm_size=orm)


def paint_tank(D, P, occ):
    F = D.info; x, y = P.p[:, 0], P.p[:, 1]; L = F["length"]; ao = D.get(occ, P.loc); e = D.pattern.edge; rib = P.sel("rib"); w, slub = _jersey(P); P.h[rib] += 0.00026 * (np.abs(np.sin(np.pi * x[rib] / 0.0033)) ** 0.7 - 0.6); _creases(P, D); fray = np.zeros(len(x))
    for p in ("front", "back"):
        for q in "pn":
            P.seam(p, e[(p, f"side_{q}")], pucker=0.00016); P.seam(p, e[(p, f"shoulder_{q}")], pucker=0.0001); P.stitch(p, e[(p, f"shoulder_{q}")], offset=0.005); m, d, s, z = P.along(p, e[(p, f"hole_{q}")], 0.020); P.h[m] += 0.0009 * np.exp(-((d - 0.0022) / 0.0020) ** 2) * (0.7 + 0.5 * _noise(P, 7, 61, 2)[m]) - 0.0005 * np.exp(-((d - 0.0060) / 0.0018) ** 2); fray[m] = np.maximum(fray[m], np.exp(-(d / 0.0030) ** 2) * (0.75 + 0.35 * _noise(P, 3, 62)[m]) + 0.25 * np.exp(-(d / 0.011) ** 2))
        P.seam(p, e[(p, "neck")], groove=0.0009, ridge=0.0007, pucker=0.00012); P.stitch(p, e[(p, "neck")], offset=0.0040, pitch=0.0026)
        for d_ in (0.0200, 0.0262): P.stitch(p, _line((-F["chest"], -L + d_), (F["chest"], -L + d_)), pitch=0.0032)
        m, d, s, z = P.along(p, _line((-F["chest"], -L + 0.0231), (F["chest"], -L + 0.0231)), 0.030); P.h[m] += 0.00022 * np.exp(-(d / 0.013) ** 2) * (np.sin(s * 2 * np.pi / 0.0235 + 2.1 * np.sin(s * 37)) + 0.5 * np.sin(s * 2 * np.pi / 0.0128)); P.h[m] += 0.0006 * (y[m] < -L + 0.0214)
    P.seam("rib", e[("rib", "front")], groove=0.0006); P.seam("rib", e[("rib", "back")], groove=0.0006); big = X.noise3(P.pos, 0.16, 5, 3); mid = X.noise3(P.pos, 0.035, 6, 2); crest = np.clip(D.get(D.convex, P.loc) * 5, -1, 1)
    fade = 0.05 * ss(-0.35, 0.02, y) + 0.05 * np.clip(crest, 0, 1) + 0.03 * big; v = 0.86 + fade + 0.012 * mid + 0.014 * slub + 0.012 * w; col = np.repeat(v[:, None], 3, 1).astype(np.float32); alpha = 1 - 0.20 * np.clip(fade * 5, 0, 1); edgew = np.zeros(len(x))
    for p in ("front", "back"): edgew = np.maximum(edgew, P.sel(p) * np.exp(-((y + L) / 0.006) ** 2) * 0.6)
    fr = np.clip(fray + edgew, 0, 1); col = col * (1 - 0.6 * fr[:, None]) + 0.6 * fr[:, None] * np.array([0.93, 0.80, 0.70]); alpha *= 1 - 0.55 * fr; dust = smoothstep(-0.52, -0.72, y) * (0.55 + 0.45 * ss(-0.3, 0.7, big)) * 0.30; col *= 1 - dust[:, None] * np.array([0.05, 0.12, 0.20]); sweat = np.exp(-(((y + 0.16) / 0.13) ** 2 + (x / 0.05) ** 2)) * P.sel("back") * 0.4 + rib * 0.4; col *= 1 - sweat[:, None] * np.array([0.07, 0.08, 0.10]); col *= (0.88 + 0.12 * np.clip(ao, 0, 1) ** 0.8)[:, None]; col *= (1 - 0.14 * np.exp(-(P.seamd / 0.0013) ** 2))[:, None]; col = col * (1 - 0.5 * P.thread[:, None]) + 0.5 * P.thread[:, None] * 0.96; rough = 0.91 + 0.03 * slub; tone = 0.965 + 0.06 * w - 0.10 * np.clip(-crest, 0, 1); put(P, col, alpha, rough, print_sun(), "back", -1, -0.205, -0.080, 0.410, tone)
    m = np.where(P.sel("front"))[0]; a, b = x[m] + 0.17, y[m] + 0.215; k = (np.abs(a) < 0.050) & (np.abs(b) < 0.0125); im = Image.new("L", (800, 200), 0); X.spaced_text(ImageDraw.Draw(im), (400, 100), "BIG OTTO", X.font(150, "Black"), 255, 4); q = m[k]; cv = X.sample_image(np.asarray(im, np.float32) / 255, (a[k] / 0.100 + 0.5) * 800, (0.5 - b[k] / 0.025) * 200) * (0.9 + 0.1 * slub[q]); col[q] = col[q] * (1 - cv[:, None]) + cv[:, None] * np.array([0.94, 0.74, 0.34]); alpha[q] *= 1 - cv
    return _save(D, P, "shirt", col, rough, ao, alpha)


def paint_hoodie(D, P, occ):
    F = D.info; x, y = P.p[:, 0], P.p[:, 1]; L, S = F["length"], F["sleeve"]; ao = D.get(occ, P.loc); e = D.pattern.edge; w, slub = _jersey(P, 0.0015, 0.8); body, slv, hood = P.sel("front", "back"), P.sel("sleeve_l", "sleeve_r"), P.sel("hood_l", "hood_r"); ribh = body & (y < -L + Cw.RIB_HEM); ribc = slv & (y < -S + Cw.RIB_CUFF); r = ribh | ribc; P.h[r] += (0.00075 * (np.abs(np.sin(np.pi * x / 0.0046)) ** 0.7 - 0.6))[r]; _creases(P, D, 1.15); crest = np.clip(D.get(D.convex, P.loc) * 5, -1, 1)
    for p in ("front", "back"):
        for q in "pn": P.seam(p, e[(p, f"side_{q}")], pucker=0.0002, bulge=0.009); P.seam(p, e[(p, f"shoulder_{q}")], pucker=0.00012); P.seam(p, e[(p, f"hole_{q}")], pucker=0.0002, ridge=0.0012, bulge=0.009); P.stitch(p, e[(p, f"hole_{q}")], offset=0.0070); P.seam(p, e[(p, f"neck_{q}")], groove=0.0012, ridge=0.0010, pucker=0.00014); P.stitch(p, e[(p, f"neck_{q}")], offset=0.0045)
        c = _line((-F["chest"], -L + Cw.RIB_HEM), (F["chest"], -L + Cw.RIB_HEM)); P.seam(p, c, groove=0.0013, width=0.0016, ridge=0.0010, bulge=0.008, side=0, pucker=0.0005); m, d, s, z = P.along(p, c, 0.05); g = (y[m] > -L + Cw.RIB_HEM) * np.exp(-(d / 0.022) ** 2); P.h[m] += 0.0011 * g * np.sin(s * 2 * np.pi / 0.019 + 2.2 * np.sin(s * 41))
    for p in ("sleeve_l", "sleeve_r"):
        for q in ("cap_p", "cap_n", "under_p", "under_n"): P.seam(p, e[(p, q)], pucker=0.00018)
        c = _line((-0.2, -S + Cw.RIB_CUFF), (0.2, -S + Cw.RIB_CUFF)); P.seam(p, c, groove=0.0013, width=0.0016, ridge=0.0010, bulge=0.007, pucker=0.0005); m, d, s, z = P.along(p, c, 0.05); g = (y[m] > -S + Cw.RIB_CUFF) * np.exp(-(d / 0.020) ** 2); P.h[m] += 0.0011 * g * np.sin(s * 2 * np.pi / 0.016 + 2.0 * np.sin(s * 47))
    for p in ("hood_l", "hood_r"):
        P.seam(p, e[(p, "spine")], groove=0.0012, ridge=0.0014, bulge=0.010, pucker=0.0002); P.stitch(p, e[(p, "spine")], offset=0.0060); P.seam(p, e[(p, "neck_b")], groove=0.0012); P.seam(p, e[(p, "neck_f")], groove=0.0012); c = e[(p, "open")]
        for o in (0.0235, 0.0265): P.stitch(p, c, offset=o)
        m, d, s, z = P.along(p, c, 0.03); P.h[m] += 0.0012 * np.sin(np.pi * np.clip(d / 0.023, 0, 1)) ** 0.5
    big = X.noise3(P.pos, 0.16, 5, 3); mid = X.noise3(P.pos, 0.035, 6, 2); pill = ss(0.55, 0.85, _noise(P, 2.0, 71, 2)); v = 0.915 + 0.018 * big + 0.012 * mid + 0.012 * slub + 0.010 * w + 0.03 * np.clip(crest, 0, 1) + 0.02 * pill; P.h += 0.00012 * pill; col = np.repeat(v[:, None], 3, 1).astype(np.float32); alpha = np.ones(len(x), np.float32); rough = 0.93 + 0.02 * slub; col[r] *= (0.94 + 0.05 * np.abs(np.sin(np.pi * x / 0.0046)))[r][:, None]
    # the pouch: slanted openings with a bound edge, bar tacks, stitched all round
    i, a, b, q = P.on("pouch"); hh = q["h"] - 0.006; half = np.interp(b / hh, [0, 0.30, 0.74, 1.0], [0.100, 0.118, 0.182, 0.182]); sd = half - np.abs(a); slope = (b / hh > 0.10) & (b / hh < 0.76); dd = np.where(slope, sd * 0.86, sd)
    for o in (0.0035, 0.0100): P.sew(i, np.where(slope, dd - o - 0.010 * 0, dd - o), b)
    for o in (0.0035, 0.0100): P.sew(i, b - o, a); P.sew(i, (hh - b) - o, a)
    P.h[i] += 0.0007 * np.where(slope, np.exp(-((dd - 0.006) / 0.006) ** 2), 0); P.cav[i] *= 1 - 0.45 * np.exp(-(np.minimum(np.minimum(b, hh - b), dd) / 0.0016) ** 2); hand = np.where(slope, np.exp(-(dd / 0.030) ** 2), 0) * (0.5 + 0.5 * ss(-0.3, 0.5, mid[i])); col[i] *= 1 - hand[:, None] * np.array([0.05, 0.075, 0.12])
    m = np.where(P.sel("front"))[0]; y0 = -L + Cw.RIB_HEM + 0.010; t = (y0 + 0.205 - y[m]) / 0.205; hw = np.interp(t, [0, 0.30, 0.74, 1.0], [0.100, 0.118, 0.182, 0.182]); g = (t > -0.03) & (t < 1.03); d = np.abs(x[m]) - hw; sh = g * np.exp(-(np.clip(d, 0, 1) / 0.004) ** 2) * (d > -0.02); P.cav[m] *= 1 - 0.5 * sh; col[m] *= (1 - 0.12 * sh)[:, None]
    for sg in (1, -1):                                                 # eyelets of the cord
        d = np.hypot(x[m] - sg * 0.030, y[m] + F["front"] + 0.012); ring = np.exp(-((d - 0.0045) / 0.0011) ** 2); hole = ss(0.0036, 0.0030, d); P.h[m] += 0.0009 * ring; col[m] = col[m] * (1 - ring[:, None]) + ring[:, None] * np.array([0.62, 0.60, 0.56]); col[m] *= (1 - 0.8 * hole)[:, None]; alpha[m] *= 1 - np.maximum(ring, hole); rough[m] = rough[m] * (1 - ring) + 0.35 * ring
    for nm in ("cord_l", "cord_r"):
        i, a, b, q = P.on(nm); u, t = P.st[i, 0], P.st[i, 1]; br = np.sin((t * 46 + u * 2) * 2 * np.pi) * np.sin((t * 46 - u * 2) * 2 * np.pi); tip = ss(0.90, 0.905, t); col[i] = np.array([0.93, 0.90, 0.83]) * (0.92 + 0.08 * br)[:, None] * (1 - tip[:, None]) + tip[:, None] * np.array([0.17, 0.20, 0.30]); alpha[i] = 0; P.h[i] = 0.0003 * br * (1 - tip); rough[i] = 0.85 * (1 - tip) + 0.4 * tip
    dust = (ribh * 0.5 + ribc * 0.9 + 0.35 * body * smoothstep(-L + 0.22, -L + 0.08, y)) * (0.5 + 0.5 * ss(-0.3, 0.7, big)); col *= 1 - dust[:, None] * np.array([0.05, 0.07, 0.10]); col *= (0.88 + 0.12 * np.clip(ao, 0, 1) ** 0.8)[:, None]; col *= (1 - 0.13 * np.exp(-(P.seamd / 0.0014) ** 2))[:, None]; col = col * (1 - 0.6 * P.thread[:, None]) + 0.6 * P.thread[:, None] * np.array([0.97, 0.93, 0.86]); alpha *= 1 - 0.35 * P.thread; put(P, col, alpha, rough, print_pip(), "back", -1, -0.180, -0.215, 0.360, 0.97 + 0.05 * w - 0.08 * np.clip(-crest, 0, 1)); return _save(D, P, "shirt", col, rough, ao, alpha)


def paint_shorts(D, P, occ, cargo):
    """Cotton twill: cargo shorts with bellows pockets, or wide street shorts with a stripe down the side."""
    F = D.info; x, y = P.p[:, 0], P.p[:, 1]; ins = F["ins"]; ao = D.get(occ, P.loc); crest = np.clip(D.get(D.convex, P.loc) * 5, -1, 1); front = P.sel("front_l", "front_r"); side = np.where(P.sel("front_l", "back_r"), 1.0, -1.0); xs = x * side; warp = _noise(P, (38, 0.8), 1); weft = _noise(P, (0.8, 14), 3); tw = np.sin(2 * np.pi * (xs * 0.88 + y * 0.475) / 0.0021 + 0.5 * _noise(P, (90, 2.2), 2)); grain = _noise(P, 0.7, 4); P.h += 0.000050 * tw + 0.000035 * warp + 0.000018 * weft + 0.00020 * _noise(P, 30, 5, 2)
    cr = X.noise3(P.pos * (1, 1, 1.5), 0.036, 81, 3); P.h += (0.0007 * (1 - np.abs(np.clip(cr * 1.6, -1, 1))) ** 3 * P.cloth).astype(P.h.dtype); ladder = np.zeros(len(x)); ell = lambda cx, cy, rx, ry: np.exp(-(((xs - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
    for p in P.names:
        fp = p.startswith("front"); mir = np.array([1.0 if p in ("front_l", "back_r") else -1.0, 1.0]); O, I, Rr, Ww = [c * mir for c in (F["front"] if fp else F["back"])]
        for c, g in ((O, 0.0011), (I, 0.0010), (Rr, 0.0010)): P.seam(p, c, groove=g, width=0.0014, ridge=0.0011, bulge=0.010, pucker=0.00028)
        for c, w0 in ((O, 0.5), (I, 0.4), (Rr, 0.4)): m, d, s, z = P.along(p, c, 0.020); ladder[m] = np.maximum(ladder[m], w0 * np.exp(-((d - 0.006) / 0.0055) ** 2) * (0.55 + 0.45 * np.sin(s * 2 * np.pi / 0.0115 + 2.2 * np.sin(s * 61))))
        for o in (0.0024, 0.0088): P.stitch(p, Rr, pitch=0.0034, width=0.0007, height=0.0004, offset=o); P.stitch(p, O, pitch=0.0034, width=0.0007, height=0.0004, offset=o)
        hy = -ins + 0.030; hem = _line((-0.4, hy), (0.4, hy)); P.stitch(p, hem, pitch=0.0034, width=0.0007, height=0.0004); P.stitch(p, hem + (0, -0.006), pitch=0.0034, width=0.0007, height=0.0004); m = np.where(P.sel(p) & (y < hy + 0.02))[0]; band = 1 - smoothstep(hy - 0.001, hy + 0.001, y[m]); rope = np.sin((x[m] + (y[m] + ins) * 0.8) * 2 * np.pi / 0.021 + 1.4 * np.sin(x[m] * 55)); P.h[m] += band * (0.0010 + 0.00045 * rope); ladder[m] = np.maximum(ladder[m], band * (0.10 + 0.32 * np.clip(rope, 0, 1))); m2 = m[(y[m] + ins) < 0.0024]; ladder[m2] = 0.8; wb = Ww - np.array([0, 0.042]); P.seam(p, wb, groove=0.0009, ridge=0.0014, bulge=0.05); P.stitch(p, wb, offset=0.0024, pitch=0.0034)
        if fp:                                                       # slanted hip pocket
            a, b = Ww[-1] * 0.45 + Ww[len(Ww) // 2] * 0.55 - (0, 0.042), O[np.argmin(np.abs(O[:, 1] - 0.045))]; c = np.array([a, (a + b) / 2 + (mir[0] * 0.006, 0), b]); P.seam(p, c, groove=0.0013, ridge=0.0014, bulge=0.012); [P.stitch(p, c, pitch=0.0034, width=0.0007, height=0.0004, offset=o) for o in (0.0026, 0.0090)]; m, d, s, z = P.along(p, c, 0.012); ladder[m] = np.maximum(ladder[m], 0.6 * np.exp(-(d / 0.0028) ** 2))
        elif cargo or True:                                          # welted back pocket
            c = np.array([O[-1] * 0.72 + Rr[-1] * 0.28 - (0, 0.105), O[-1] * 0.24 + Rr[-1] * 0.76 - (0, 0.100)]); P.seam(p, c, groove=0.0015, ridge=0.0012, bulge=0.011); P.stitch(p, c, pitch=0.0034, width=0.0007, height=0.0004, offset=0.012)
    big = X.noise3(P.pos, 0.09, 7, 4); fine = X.noise3(P.pos, 0.018, 8, 3); wear = 0.30 + 0.08 * big + 0.05 * fine + 0.16 * np.clip(crest, 0, 1) - 0.05 * np.clip(-crest, 0, 1) + front * 0.16 * ell(0, -0.12, 0.08, 0.11) + ~front * P.cloth * 0.22 * ell(0, 0.08, 0.09, 0.08) + 0.45 * ladder; metal = np.zeros(len(x), np.float32); rivet = []
    if cargo:
        for s in "lr":
            i, a, b, q = P.on(f"cargo_{s}"); hh = q["h"] - 0.006; hw = 0.084; e_ = np.minimum(np.minimum(hw - np.abs(a), b), hh - b)
            for o in (0.0030, 0.0095): P.sew(i, e_ - o, np.where(hw - np.abs(a) < np.minimum(b, hh - b), b, a))
            pl = np.exp(-((np.abs(np.abs(a) - 0.015) - 0.0) / 0.0016) ** 2); P.h[i] += 0.0012 * (np.abs(a) < 0.015) - 0.0006 * pl; P.cav[i] *= 1 - 0.40 * pl; wear[i] += 0.16 * np.exp(-(e_ / 0.0030) ** 2) + 0.05 * ss(0.01, 0.05, e_) + 0.12 * np.exp(-((np.abs(a) - 0.0145) / 0.002) ** 2); P.cav[i] *= 1 - 0.4 * np.exp(-((b - 0.062) / 0.006) ** 2)
            i, a, b, q = P.on(f"flap_{s}"); hh = q["h"] - 0.006; hw = 0.090; e_ = np.minimum(np.minimum(hw - np.abs(a), b), hh - b)
            for o in (0.0030, 0.0095): P.sew(i, e_ - o, np.where(hw - np.abs(a) < np.minimum(b, hh - b), b, a))
            wear[i] += 0.20 * np.exp(-(e_ / 0.0030) ** 2); P.h[i] += 0.0004 * _noise(P, 18, 91, 2)[i]
            for c in (-0.052, 0.052): d = np.hypot(a - c, b - 0.046); rivet.append((i, d))
    else:                                                            # two stripes along the outseam
        for p in P.names:
            mir = np.array([1.0 if p in ("front_l", "back_r") else -1.0, 1.0]); O = (F["front"] if p.startswith("front") else F["back"])[0] * mir; m, d, s, z = P.along(p, O, 0.05)
            if p.startswith("front"): k = np.maximum(ss(0.0160, 0.0166, d) * ss(0.0240, 0.0234, d), ss(0.0290, 0.0296, d) * ss(0.0330, 0.0324, d)); rivet.append((m, k, "stripe"))
    wear = np.clip(wear, 0, 1); v = np.clip((0.63 if cargo else 0.60) + 0.36 * wear + (0.030 * warp + 0.026 * tw + 0.018 * grain + 0.016 * weft) * (0.75 + 0.6 * wear), 0.2, 1.0); alpha = np.clip(1.0 - 0.28 * ss(0.30, 0.95, wear), 0, 1); col = np.repeat(v[:, None], 3, 1).astype(np.float32); rough = 0.88 + 0.03 * warp
    for r in rivet:
        if len(r) == 3: m, k, _ = r; k = k * (0.88 + 0.12 * tw[m]); col[m] = col[m] * (1 - k[:, None]) + k[:, None] * np.array([0.93, 0.90, 0.82]); alpha[m] *= 1 - k; continue
        i, d = r; on = 1 - ss(0.0066, 0.0074, d); P.h[i] += 0.0014 * on * (1 - 0.5 * np.exp(-((d - 0.0045) / 0.0010) ** 2)) - 0.0005 * np.exp(-((d - 0.0085) / 0.0010) ** 2); col[i] = col[i] * (1 - on[:, None]) + on[:, None] * np.array([0.46, 0.42, 0.36]); alpha[i] *= 1 - on; metal[i] = 0.9 * on; rough[i] = rough[i] * (1 - on) + 0.42 * on
    dust = (smoothstep(-ins + 0.12, -ins, y) * 0.45 + ~front * P.cloth * 0.35 * ell(0, 0.06, 0.08, 0.09)) * ss(-0.4, 0.8, big + 0.5 * fine); col = col * (1 - dust[:, None] * 0.28) + dust[:, None] * 0.28 * np.array([0.80, 0.70, 0.56]); alpha *= 1 - 0.30 * dust; col *= (0.87 + 0.13 * np.clip(ao, 0, 1))[:, None]; col *= (1 - 0.22 * np.exp(-(P.seamd / 0.0012) ** 2))[:, None]; th = P.thread[:, None] * 0.9; tc = np.array([0.60, 0.56, 0.44] if cargo else [0.90, 0.84, 0.70]) * (0.92 + 0.10 * grain)[:, None]; col = col * (1 - th) + tc * th; alpha *= 1 - P.thread * 0.8; return _save(D, P, "pants", col, rough, ao, alpha, metal, orm=512)
