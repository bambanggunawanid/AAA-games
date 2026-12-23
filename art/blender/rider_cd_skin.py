"""Bare arms, legs and fingers of Otto and Pip, and what is worn directly on the skin: fingerless gloves, wrist guards, knee pads,
long socks.  All of it is cut from the MakeHuman body in the A-pose and painted by position."""
from __future__ import annotations
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import rider_lib as R, rider_skin as Sk
from rider_lib import log, Surface
from rider_gear import Kit, Canvas, ribbon
from rider_skin import GR, FINGERS, _face_out, spread_rings, split_quads, uv_islands, ray_hidden

unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)
smoothstep = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
MID_U = 0.3805                                                       # mirror line of MakeHuman's body layout


# ------------------------------------------------------------------------------------------------ pieces cut from the body
class Shell:
    """Part of the body between planes, moved outwards by `thick` metres: straight edges, even thickness, body weights.
    planes: (origin, outward normal, vertex mask or None)."""

    def __init__(self, P, region, planes, thick, soft=4, wsoft=2, tuck=0.018):
        self.tuck = tuck
        v0, f = P.v0, P.f; out = np.zeros(len(v0), bool); v = v0.copy(); deep = np.full(len(v0), 1e9)
        for o, n, m in planes:
            s = (v0 - o) @ n; m = np.ones(len(v0), bool) if m is None else m; k = m & (s > 0); v[k] -= np.outer(s[k], n); out |= k; deep = np.where(m, np.minimum(deep, -s), deep)
        fk = np.where(region[f].all(1) & (~out[f]).any(1))[0]; self.P = P; self.inside = region & (deep > 0); self.deep = np.where(region, deep, -1.0); self.faces = fk
        g, F, used = R.compact(v, f[fk]); W = R.smooth(P.W[used].astype(float), R.edges_of(F), wsoft, 0.5); e = R.edges_of(F); rim = np.zeros(len(g), bool); loops = R.boundary_loops(F)
        for l in loops: rim[l] = True
        full = Surface(v0, f); n = R.smooth(R.vertex_normals(g, F), e, 3, 0.5); n /= np.linalg.norm(n, axis=1, keepdims=True); th = np.broadcast_to(thick(P.v0[used]) if callable(thick) else thick, (len(g),)); base = g.copy(); pid = np.full(len(g), -1); on = np.full(len(g), 1e9)
        for i, (o, nn, m) in enumerate(planes):
            d = np.abs((g - o) @ nn) + np.where(True if m is None else m[used], 0, 9); k = rim & (d < on); pid[k] = i; on[k] = d[k]
        g = g + n * th[:, None]
        for _ in range(soft):
            g = R.smooth(g, e, 2, 0.5, mask=np.where(rim, 0.35, 1.0)); c, nn, d = full.signed(g); g += nn * np.clip(th * 0.85 - d, 0, None)[:, None]
            for i, (o, nn_, m) in enumerate(planes): k = pid == i; g[k] -= np.outer((g[k] - o) @ nn_, nn_)
        self.v, self.f, self.used, self.W, self.planes, self.ft = g, F, used, W, planes, P.ft[fk]; self.loops = [(l, int(np.bincount(pid[l][pid[l] >= 0], minlength=1).argmax())) for l in loops if len(l) > 5]; self.surface = Surface(g, F)

    def hem(self, kit, name, rect, lod, depth=0.014, thick=0.003):
        """Rolled edge round every opening."""
        if lod > 1: return
        for l, i in self.loops:
            ax = self.planes[i][1]; L = self.v[l]; inn = L.mean(0) - L; inn -= np.outer(inn @ ax, ax); inn /= np.maximum(np.linalg.norm(inn, axis=1, keepdims=True), 1e-9); ring = [L, L + ax * thick * 0.45 + inn * thick * 0.35, L + inn * thick, L + inn * thick * 1.5 - ax * depth]; nr = [-inn, -inn * 0.2 + ax, inn * 0.9 + ax * 0.5, inn]
            if lod: ring, nr = [ring[0], ring[2], ring[3]], [nr[0], nr[1], nr[3]]
            G, N = np.stack(ring, 1), np.stack(nr, 1); W = np.repeat(self.W[l], G.shape[1], 0); p = kit.grid(name, G, rect, W, wrap=True, n=N / np.linalg.norm(N, axis=2, keepdims=True))
            if (R.face_normals(p["v"], p["f"]) * p["n"][p["f"][:, 0]]).sum() < 0:
                for q in ("f", "uv", "st"): p[q] = p[q][:, ::-1]

    def part(self, uv_tri, budget, names):
        """Triangles with uv (per corner), thinned out to `budget`."""
        T = np.concatenate([self.f[:, [0, 1, 2]], self.f[:, [0, 2, 3]]]); part = dict(v=self.v, f=T, uv=uv_tri, W=self.W, n=R.vertex_normals(self.v, self.f))
        if budget and len(T) > budget:
            import rider_build as B
            part = B.decimate(part, budget, names)
        return part


def fit(uv, rect):
    lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0); s = min((rect[2] - rect[0]) / (hi[0] - lo[0]), (rect[3] - rect[1]) / (hi[1] - lo[1])); return np.array(rect[:2]) + (uv - lo) * s


def around(v, T, o, ax, ex, z0, z1, rect):
    """Cylinder unwrap of triangles: angle about the axis along x, height between z0 and z1 along y. ex is where the seam is not."""
    ey = np.cross(ax, ex); q = v - o; a = np.arctan2(q @ ey, q @ ex) / (2 * math.pi) + 0.5; h = np.clip((q @ ax - z0) / (z1 - z0), 0, 1); ta = a[T]; ta = np.where(ta - ta.min(1, keepdims=True) > 0.5, ta - 1, ta); st = np.stack([ta, h[T]], -1); return st, np.stack([rect[0] + (rect[2] - rect[0]) * (0.08 + 0.84 * np.clip(ta, -0.095, 1.09)), rect[1] + (rect[3] - rect[1]) * h[T]], -1)


# ------------------------------------------------------------------------------------------------ gloves without fingers, wrist guards
SC = 0.740                                                           # the hand takes this part of the glove atlas, pads and plates the rest
XR = dict(pad=(0.004, 0.760, 0.740, 0.992), cap=(0.752, 0.752, 0.996, 0.996), cap_side=(0.752, 0.700, 0.996, 0.742), palm_plate=(0.752, 0.420, 0.996, 0.690), back_plate=(0.752, 0.140, 0.996, 0.410), plate_side=(0.752, 0.100, 0.996, 0.132), strap2=(0.752, 0.040, 0.996, 0.090))
sc = lambda r: tuple(c * SC for c in r)


def hand_frame(P):
    w, m1, i1, k1 = (P.head0(f"{n}_l") for n in ("hand", "middle_01", "index_01", "pinky_01")); el = P.head0("lowerarm_l"); ax = unit(el - w); lon = unit(m1 - w); lat = i1 - k1; lat = unit(lat - lon * (lat @ lon)); back = np.cross(lon, lat); back = back if back @ np.array([1.0, 0, 0.3]) > 0 else -back; return dict(w=w, ax=ax, lon=lon, lat=lat, back=back, m1=m1, i1=i1, k1=k1, hub=w + (m1 - w) * 0.56 + lat * -0.004)


def hand_shell(P, guard):
    fr = hand_frame(P); w, ax = fr["w"], fr["ax"]; hand = P.group(*(f"{k}_0{i}_l" for k in FINGERS for i in (1, 2, 3)), "hand_l"); fore = P.W[:, P.ix["lowerarm_l"]]; region = ((hand > 0.5) | (fore + hand > 0.8)) & (P.v0[:, 0] > 0); cuff = 0.052 if guard else 0.036
    region &= (P.v0 - w) @ ax < cuff + 0.05; planes = [(w + ax * cuff, ax, hand < 0.35)]; top = np.stack([P.group(*(f"{k}_0{i}_l" for i in ((1, 2, 3) if k != "thumb" else (2, 3)))) for k in FINGERS], 1); own = top.argmax(1); is_f = top.max(1) > 0.35
    for j, k in enumerate(FINGERS):
        a, b = P.head0(f"{k}_0{2 if k == 'thumb' else 1}_l"), P.head0(f"{k}_0{3 if k == 'thumb' else 2}_l"); d = unit(b - a)
        if not guard or k == "thumb": planes.append((a + (b - a) * ((0.55 if k == "thumb" else 0.72) if not guard else 0.12), d, is_f & (own == j)))
    if guard: planes.append(((fr["i1"] + fr["m1"] + fr["k1"]) / 3 + fr["lon"] * 0.004, fr["lon"], ~((top[:, 4] > 0.35) & (own == 4)) & (hand > 0.5)))
    t = lambda p: 0.0024 + 0.0012 * smoothstep(0.0, 0.03, (p - w) @ ax) + (0.0008 if guard else 0); return Shell(P, region, planes, t), fr, cuff


def build_hands(P, lod, budget, guard=False):
    """Left glove or guard; Sk.pair_of_gloves mirrors it. Piece names are those Sk.paint_gloves knows."""
    S, fr, cuff = hand_shell(P, guard); w, ax, lat, lon, back = (fr[k] for k in ("w", "ax", "lat", "lon", "back")); kit = Kit(P.names); T = np.concatenate([S.f[:, [0, 1, 2]], S.f[:, [0, 2, 3]]]); TU = np.concatenate([S.ft[:, [0, 1, 2]], S.ft[:, [0, 2, 3]]]); uv = P.vt[TU]; hu = uv.mean(1)[:, 0] > 0.30; far = uv[hu].reshape(-1, 2); q = np.zeros_like(uv)
    q[hu] = fit(uv[hu], sc(GR["hand"])); g = S.v; c0 = sc(GR["cuff"])
    if (~hu).any(): q[~hu] = around(g, T[~hu], w, ax, back, 0.0, cuff + 0.002, c0)[1]
    part = S.part(q, budget, P.names); kit.add("hand", part["v"], part["f"], part["uv"], part["W"], st=part["uv"], n=part["n"], ref=part["v"]); S.hem(kit, "binding", sc((0.006, 0.935, 0.780, 0.965)), lod, depth=0.010, thick=0.0026); gl = S.surface
    near = lambda p: S.W[cKDTree(S.v).query(p.reshape(-1, 3))[1]]
    def band(off, width, a0, a1, lift, rect, name="strap"):
        nu = 34 if lod == 0 else 16; a = np.linspace(a0, a1, nu); base = w + ax * off; rays = np.cos(a)[:, None] * back + np.sin(a)[:, None] * lat; pts = base + rays * 0.05
        for _ in range(3): c, nn, d = gl.signed(pts); pts = c - ax * ((c - base) @ ax)[:, None]; pts = base + rays * ((pts - base) * rays).sum(1, keepdims=True)
        rad = np.linalg.norm(pts - base, axis=1); rad = np.convolve(np.pad(rad, 2, mode="edge"), np.ones(5) / 5, "valid"); path = base + rays * (rad + lift + 0.0019 * np.clip((a - (a1 - 0.8)) / 0.12, 0, 1))[:, None]; G = ribbon(path, rays, width, 0.0015); G = G if lod == 0 else G[:, 1:3]; kit.grid(name, G, rect, near(np.repeat(path[:, None], G.shape[1], 1)), sv=[0, 0.06, 0.94, 1] if lod == 0 else None); kit.pieces[-1]["f"] = _face_out(kit.pieces[-1], base, ax)
    def plate(centre, nrm, half_w, half_l, h, rect, bones, bow=0.0, n=(9, 7)):
        """Moulded splint: a grid laid on the glove, domed, with a step at its edge."""
        nx, ny = n if lod == 0 else (5, 4); nrm = unit(nrm); ey = unit(lon - nrm * (lon @ nrm)); ex = np.cross(ey, nrm); u, v = np.meshgrid(np.r_[-1, np.linspace(-1, 1, nx), 1], np.r_[-1, np.linspace(-1, 1, ny), 1], indexing="ij"); tuck = np.zeros_like(u, bool); tuck[[0, -1]] = True; tuck[:, [0, -1]] = True
        r = 0.86; cu = u * np.sqrt(1 - 0.16 * v ** 4); cv = v * np.sqrt(1 - 0.16 * u ** 4); p = centre + ex * (cu * half_w)[..., None] + ey * (cv * half_l)[..., None] + nrm * 0.045; c, nn, d = gl.signed(p.reshape(-1, 3)); hgt = ((c - centre) @ nrm).reshape(u.shape); hgt = ndi.gaussian_filter(hgt, 1.2 if lod == 0 else 0.6, mode="nearest"); edge = np.maximum(np.abs(u), np.abs(v)); lift = np.where(tuck, -0.004, h * (0.62 + 0.38 * (1 - edge ** 4)))
        G = p - nrm * 0.045 + nrm * (hgt + lift + bow * np.clip(-v, 0, 1) ** 2)[..., None]; kit.grid("plate" if rect == XR["palm_plate"] else "plate_back", G, rect, bones if isinstance(bones, str) else near(c), su=np.linspace(0, 1, u.shape[0]), sv=np.linspace(0, 1, u.shape[1])); q = kit.pieces[-1]
        if (R.face_normals(q["v"], q["f"]) @ nrm).sum() < 0:
            for k in ("f", "uv", "st"): q[k] = q[k][:, ::-1]
            q["n"] = R.vertex_normals(q["v"], q["f"])
    if guard:
        if lod < 2:
            plate(fr["hub"] * 0.62 + w * 0.38 - back * 0.004, -back, 0.024, 0.046, 0.0062, XR["palm_plate"], "hand_l", bow=0.004); plate(w + lon * 0.012 + back * 0.004, back, 0.021, 0.052, 0.0050, XR["back_plate"], None, n=(7, 9))
            band(0.034, 0.020, -0.62, 2 * math.pi + 0.10, 0.0052, sc(GR["strap"])); band(-0.030, 0.018, -0.62, 2 * math.pi + 0.10, 0.0052, XR["strap2"], "strap2")
        return kit, fr
    if lod < 2: band(0.0135, 0.026, -0.62, 2 * math.pi + 0.10, 0.0014, sc(GR["strap"]))
    pal = -back; c, nn, d = gl.signed((fr["hub"] + pal * 0.03)[None]); c = c[0]; ex = unit(lon - pal * (lon @ pal)); ey = np.cross(pal, ex); a = np.linspace(0, 2 * math.pi, [28, 14, 8][lod], endpoint=False); ring = lambda k, z: c + 0.0345 * k * (np.cos(a)[:, None] * ex * 1.12 + np.sin(a)[:, None] * ey) + pal * z
    rows = [ring(1.0, -0.0040), ring(1.0, 0.0078), ring(0.94, 0.0100), ring(0.86, 0.0107)] if lod == 0 else [ring(1.0, -0.003), ring(0.93, 0.0107)]; kit.grid("palm_side", np.stack(rows, 1), sc(GR["palm_side"]), "hand_l", wrap=True); kit.pieces[-1]["f"] = _face_out(kit.pieces[-1], c, pal); kit.fan("palm", rows[-1], c + pal * 0.0107, sc(GR["palm"]), "hand_l", plane=(c, ex, ey, 0.0345 * 2.1)); p = kit.pieces[-1]
    if (R.face_normals(p["v"], p["f"]) @ pal).sum() < 0:
        for k in ("f", "uv", "st"): p[k] = p[k][:, ::-1]
    p["n"] = np.repeat(pal[None], len(p["v"]), 0); return kit, fr


# ------------------------------------------------------------------------------------------------ knee pads, socks
def leg_frame(P):
    a, k, h = (P.head0(f"{n}_l") for n in ("foot", "calf", "thigh")); return a, k, h, unit(k - a), unit(h - k)


def build_pads(P, kit, lod):
    """Left knee pad: a knitted sleeve with a foam cushion and a hard cap, appended to a glove kit."""
    a, k, h, up_c, up_t = leg_frame(P); reg = P.group("thigh_l", "calf_l") > 0.6; up = unit(up_c + up_t); lo, hi = k - up_c * 0.118, k + up_t * 0.034; S = Shell(P, reg, [(lo, -up_c, None), (hi, up_t, None)], 0.0042, wsoft=6, tuck=0.034); T = np.concatenate([S.f[:, [0, 1, 2]], S.f[:, [0, 2, 3]]]); fw = np.array([0, -1.0, 0]); fw = unit(fw - up * (fw @ up))
    st, uv = around(S.v, T, k, up, fw, -0.124, 0.046, XR["pad"]); part = S.part(uv, [560, 200, 90][lod], P.names); kit.add("pad", part["v"], part["f"], part["uv"], part["W"], st=(part["uv"] - XR["pad"][:2]) / (np.array(XR["pad"][2:]) - XR["pad"][:2]), n=part["n"], ref=part["v"]); S.hem(kit, "binding", sc((0.006, 0.935, 0.780, 0.965)), lod, depth=0.012)
    sd = np.cross(up, fw); n = [26, 14, 8][lod]; t = np.linspace(0, 2 * math.pi, n, endpoint=False); e = 2 / 3.1; cx, cy = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e; prof = [(1.0, 0.000), (1.0, 0.0085), (0.93, 0.0125), (0.845, 0.0130), (0.835, 0.0195), (0.77, 0.0235), (0.52, 0.0300), (0.26, 0.0325)] if lod == 0 else ([(1.0, 0.0), (0.98, 0.010), (0.84, 0.0180), (0.45, 0.030)] if lod == 1 else [(1.0, 0.0), (0.80, 0.022)]); o = k - up * 0.038; hw, hh = 0.057, 0.073
    rows = []; ref = []
    for r, lift in prof:
        p = o + sd * (cx * r * hw * (1 - 0.10 * (cy < 0) * np.abs(cy)))[:, None] + up * (cy * r * hh)[:, None]; c, nn, d = S.surface.signed(p + fw * 0.09); z = (c - o) @ fw; z = np.convolve(np.r_[z[-2:], z, z[:2]], np.ones(5) / 5, "valid"); flat = ((S.surface.signed((o + fw * 0.09)[None])[0][0] - o) @ fw); z = z * (1 - 0.35 * (1 - r)) + flat * 0.35 * (1 - r); q = o + (p - o) + fw * (z + lift)[:, None]; rows.append(q); ref.append(np.stack([(cx * r + 1) / 2, (cy * r + 1) / 2], 1))
    wt = np.zeros(len(P.names)); wt[P.ix["thigh_l"]] = 0.40; wt[P.ix["calf_l"]] = 0.60; cen = rows[-1].mean(0) + fw * 0.0012; V = np.vstack(rows + [cen[None]]); Q = np.vstack(ref + [[[0.5, 0.5]]]); m = len(rows); F = []
    for j in range(m - 1):
        for i in range(n): a_, b_, c_, d_ = j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i; F += [(a_, b_, c_), (a_, c_, d_)]
    F += [((m - 1) * n + i, (m - 1) * n + (i + 1) % n, m * n) for i in range(n)]; F = np.array(F); F = F if (R.face_normals(V, F) @ fw).sum() > 0 else F[:, ::-1]; Q = 0.5 + (Q - 0.5) * 0.97; rc = np.array(XR["cap"]); kit.add("cap", V, F, rc[:2] + Q[F] * (rc[2:] - rc[:2]), np.tile(wt, (len(V), 1)), st=Q[F], ref=V); return S


def build_sock(P, kit, side, rect, budget, top, thick=0.0026, lod=0):
    """Long sock over ankle and calf; `top` metres above the ankle joint along the shin."""
    a, k, h, up, _ = leg_frame(P); f = np.array([1.0 if side == "l" else -1.0, 1, 1]); a, k, up = a * f, k * f, up * f; reg = (P.group(f"calf_{side}", f"foot_{side}") > 0.7) & (P.group(f"ball_{side}") < 0.2); S = Shell(P, reg, [(a - np.array([0, 0, 0.022]), unit([0, -0.45, -1.0]), None), (a + up * top, up, None)], thick, soft=3, tuck=0.080); T = np.concatenate([S.f[:, [0, 1, 2]], S.f[:, [0, 2, 3]]]); fw = np.array([0, -1.0, 0]); fw = unit(fw - up * (fw @ up)); L = float(np.linalg.norm(k - a)); st, uv = around(S.v, T, a, up, fw, -0.045, top + 0.002, rect)
    if side == "r": uv[..., 0] = rect[0] + rect[2] - uv[..., 0]
    part = S.part(uv, budget, P.names); kit.add("longsock", part["v"], part["f"], part["uv"], part["W"], st=(part["uv"] - rect[:2]) / (np.array(rect[2:]) - rect[:2]), n=part["n"], ref=part["v"] * f); S.hem(kit, "sockrim", (rect[0], rect[3] + 0.001, rect[2], rect[3] + 0.0065), max(lod, 1), depth=0.010, thick=0.0022); return S


# ------------------------------------------------------------------------------------------------ skin
BOX = dict(head=(0.006, 0.250, 0.424, 0.994), arm=(0.434, 0.664, 0.994, 0.994), throat=(0.434, 0.405, 0.700, 0.654), hand=(0.710, 0.405, 0.994, 0.654), leg=(0.006, 0.006, 0.300, 0.240), eye=(0.310, 0.130, 0.420, 0.240), teeth=(0.310, 0.006, 0.530, 0.116), mouth=(0.540, 0.006, 0.640, 0.106))


def helpers(name):
    """Vertices and faces of a helper group of MakeHuman's base mesh (eyeballs, teeth)."""
    f, g = [], ""
    with open(R.mp_file("3dobjs/base.obj")) as fh:
        for line in fh:
            if line.startswith("g "): g = line.split()[1]
            elif line.startswith("f ") and g == name: f.append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
    return np.array(f)


def build_skin(P, H, solids, helmet, covers, hand_budget=900, teeth=False):
    """covers: Shell objects whose inner side hides the skin. Left and right share their texels (mirrored uv)."""
    f, ft, vt = P.f, P.ft, P.vt; U = vt[ft].mean(1); isl = uv_islands(ft, len(vt)); n = R.vertex_normals(P.v, f); c = lambda u, v: isl[np.argmin(((U - (u, v)) ** 2).sum(1))]; drop = np.isin(isl, [c(.042, .59), c(.12, .59)] + ([] if teeth else [c(.84, .08)])); inner = isl == c(.84, .08)
    arm = P.group("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb"); leg = P.group("thigh", "calf"); foot = P.group("foot", "ball"); core = P.group("pelvis", "spine_01", "spine_02"); long_, short_ = ray_hidden(P.v, n, solids, 0.16), ray_hidden(P.v, n, solids, 0.040); cloth = np.where((arm > 0.5) | (P.group("calf") > 0.5), short_, long_) | (core > 0.5) | (foot > 0.3) | ((P.group("thigh") > 0.5) & (len(covers) > 2)); cap = ray_hidden(P.v, n, [helmet], 0.10)
    if teeth: cap &= P.v0[:, 2] > H.eye[2] + 0.02
    under = np.zeros(len(P.v)); hide = np.zeros(len(P.v), bool)
    for S in covers:
        for mir in (False, True):
            d = S.deep; d = d if not mir else _mirror_field(P, d); hide |= d > S.tuck; under = np.maximum(under, np.clip((d + 0.001) / 0.006, 0, 1))
    for s in "lr":                                                    # the forearm between cuff and guard is always there
        w = P.head0(f"hand_{s}"); t = (P.v0 - w) @ unit(P.head0(f"lowerarm_{s}") - w); cloth &= ~((P.W[:, P.ix[f"lowerarm_{s}"]] > 0.5) & (t > 0.030) & (t < 0.105))
        if teeth: cloth |= (P.group(f"upperarm_{s}", f"lowerarm_{s}") > 0.5) & (t > 0.115)          # under long sleeves
    vis = ~cloth & ~cap & ~hide; used = np.zeros(len(P.v), bool); used[f[~drop].ravel()] = True; vis &= used
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    ev = P.e[vis[P.e].all(1)]; lab = connected_components(sp.csr_matrix((np.ones(len(ev)), (ev[:, 0], ev[:, 1])), shape=(len(P.v),) * 2), directed=False)[1]; vis &= np.bincount(lab)[lab] > 25
    d = spread_rings(vis, P.e, 0.12, P.v); is_cap = cap & ~cloth; lim = np.where(is_cap, 0.030, np.where(arm > 0.4, 0.080, np.where(P.group("thigh") > 0.5, 0.050, np.where(leg > 0.5, 0.110, 0.070)))); keep = (d < lim) & ~hide & (foot < 0.6); keep |= (P.group("head") > 0.5) & inner_mask(P, f, inner) if teeth else False; ff = np.where(~drop & keep[f].all(1))[0]; under = np.maximum(under, np.where(vis | (under > 0), 0, np.clip(d / 0.028, 0, 1))); under[~np.isfinite(under)] = 1; under = R.smooth(under, P.e, 1, 0.5)
    v = P.v - n * (0.0040 * np.minimum(under, 1) * np.where(is_cap, 0.0, 1.0))[:, None]; kit = Kit(P.names); W = R.limit_influences(P.W, 4); headi = isl == c(.88, .45); handi = np.isin(isl, [c(.46, .12), c(.67, .12)]); x = P.v0[f][:, :, 0].mean(1); am = arm[f].mean(1) > 0.35; lm = leg[f].mean(1) > 0.4; m = lambda q: ff[q[ff]]
    sets = [("head", m(headi), 0), ("throat", m(~headi & ~handi & ~am & ~lm & ~inner), 0)] + [(f"{k}_{s}", m(q & ~headi & ~inner & ((x > 0) == (s == "l"))), 0 if s == "l" else 1) for s in "lr" for k, q in (("arm", am & ~handi), ("hand", handi), ("leg", lm))] + ([("mouth", m(inner), 0)] if teeth else []); ref_box = {}
    for name, q, mir in sets:
        key = name.split("_")[0]
        if not len(q): log("  no", name); continue
        tri, tuv = split_quads(v, f[q], ft[q]); uv = vt[tuv].copy()
        if mir: uv[..., 0] = (MID_U * 2 if key != "hand" else 2 * 0.5620) - uv[..., 0]
        if key not in ref_box: lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0); b = np.array(BOX[key]); ref_box[key] = (lo, ((b[2:] - b[:2]) / (hi - lo)).min(), b)
        lo, s, b = ref_box[key]; uq = np.unique(tri); mp = -np.ones(len(v), int); mp[uq] = np.arange(len(uq)); part = dict(v=v[uq], f=mp[tri], uv=b[:2] + (uv - lo) * s, W=W[uq], n=n[uq], under=under[uq]); ref = P.v0[uq]; st = vt[tuv]
        cap_ = {"hand": hand_budget, "mouth": 220, "throat": 700, "head": 5000}.get(key, 10 ** 9)
        if len(tri) > cap_:
            import rider_build as B
            full = part; part = B.decimate(part, cap_, P.names); near = cKDTree(full["v"]).query(part["v"])[1]; ref = ref[near]; st = (part["uv"] - b[:2]) / s + lo
        log(f"  {name}: {len(part['f'])} triangles, scale {s:.2f}"); p = kit.add(name, part["v"], part["f"], part["uv"], part["W"], st=st, n=part["n"], ref=ref); p["under"] = part["under"]
    if teeth:                                                        # the lining of the mouth stands back behind the teeth
        lips = np.zeros(len(P.v), bool); lips[f[headi].ravel()] = True; q = next(p for p in kit.pieces if p["name"] == "mouth"); near = cKDTree(P.v0[lips]).query(q["ref"])[0]; q["v"] = q["v"] + P.G[P.ix["head"]][:3, :3] @ np.array([0, 1.0, 0]) * (0.016 * smoothstep(0.0005, 0.006, near))[:, None]
    # eyeballs from the helper mesh: centre and size only
    T = P.G[P.ix["head"]]; mv = lambda q: q @ T[:3, :3].T + T[:3, 3]; b = np.array(BOX["eye"]); xt = P.z["extra"]; kit.eyes = []
    for s, nm in ((1, "helper-l-eye"), (-1, "helper-r-eye")):
        q = xt[np.unique(helpers(nm)) - 13380]; o = (q.max(0) + q.min(0)) / 2; r = float((q.max(0) - q.min(0)).max() / 2); kit.eyes.append((o, r)); nr = 16; a = np.linspace(0, 2 * np.pi, nr, endpoint=False); th = [1.30, 1.0, 0.72, 0.46, 0.24]; rows = [o + r * (1 + 0.035 * np.exp(-(t / 0.42) ** 2)) * np.stack([np.sin(t) * np.cos(a), -np.full(nr, np.cos(t)), np.sin(t) * np.sin(a)], 1) for t in th]; V = np.vstack(rows + [(o + (0, -r * 1.035, 0))[None]]); F = []
        for j in range(len(th) - 1):
            for i in range(nr): A, B_, C_, D = j * nr + i, j * nr + (i + 1) % nr, (j + 1) * nr + (i + 1) % nr, (j + 1) * nr + i; F += [(A, B_, C_), (A, C_, D)]
        F += [((len(th) - 1) * nr + i, (len(th) - 1) * nr + (i + 1) % nr, len(V) - 1) for i in range(nr)]; F = np.array(F); F = F if (R.face_normals(V, F)[:, 1]).sum() < 0 else F[:, ::-1]; st = 0.5 + (V - o)[:, [0, 2]] * (s, 1) / (2.04 * r); p = kit.add("eye", mv(V), F, b[:2] + st[F] * (b[2:] - b[:2]), "head", st=st[F], ref=V)
    if teeth:
        b = np.array(BOX["teeth"])
        for nm, up in (("helper-upper-teeth", 1), ("helper-lower-teeth", 0)):
            q = helpers(nm); uq, inv = np.unique(q, return_inverse=True); V = xt[uq - 13380]; F = R.tri_of(inv.reshape(q.shape)); lo, hi = V.min(0), V.max(0); xc = V[:, 0] * 0; ang = np.arctan2(V[:, 0], -(V[:, 1] - hi[1] - 0.004)); st = np.stack([0.5 + ang / 2.6, (V[:, 2] - lo[2]) / (hi[2] - lo[2])], 1); uv = b[:2] + np.stack([st[..., 0], (st[..., 1] + up) / 2], -1)[F] * (b[2:] - b[:2]); kit.add("teeth", mv(V), F, uv, "head", st=np.stack([st[F][..., 0], (st[F][..., 1] * 0.98 + up)], -1), ref=V)
    for p in kit.pieces: p.setdefault("under", np.zeros(len(p["v"])))
    part = kit.merged("skin"); part["under"] = np.concatenate([p["under"] for p in kit.pieces]); return kit, part


def inner_mask(P, f, inner):
    m = np.zeros(len(P.v), bool); m[f[inner].ravel()] = True; return m


def _mirror_field(P, a):
    if not hasattr(P, "_mir"): P._mir = cKDTree(P.v0).query(P.v0 * (-1, 1, 1))[1]
    return np.asarray(a)[P._mir]


def paint_skin(part, kit, obj, who, P, H, brow, beard, fem, hairy, palm_light, size=1024):
    """Sk.paint_skin for face and arms; then legs, hands, eyes and teeth."""
    left = np.isin(part["pid"], [i for i, p in enumerate(kit.pieces) if not p["name"].endswith("_r")]); eyes = [i for i, p in enumerate(kit.pieces) if p["name"] == "eye"]; left &= part["pid"] != eyes[-1]
    C = Canvas(kit, part, obj, size, keep=left); real = C.save; C.save = lambda *a, **k: None; Sk.paint_skin(C, f"{who}_skin", P, H, part, beard=beard, fem=fem); X = C.X; ss = X.smoothstep; hair = np.clip((1 - C.alpha) / 0.92, 0, 1); hc = np.array([0.200, 0.150, 0.120]); i = C.sel("head"); C.col[i] += hair[i][:, None] * (np.asarray(brow, float) - hc); C.alpha[C.sel("head", "throat")] = 1; C.h[i] *= 1.7; C.rough[i] += 0.045 + 0.03 * X.noise3(C.pos[i], 0.010, 251, 3)          # brows are painted relative to the skin tint
    p = C.pos; mid = X.noise3(p, 0.014, 2, 3); big = X.noise3(p, 0.055, 1, 3); mul = lambda i, m, c: C.col.__setitem__(i, C.col[i] * (1 - m[:, None] * np.array(c)))
    i = C.sel("leg_l")
    if len(i):
        a, k, h, up, _ = leg_frame(P); q = p[i] - k; z = q @ up; front = ss(0.0, 0.03, -q[:, 1]); po = X.noise3(p[i], 0.0017, 201, 2, 0.6); C.h[i] -= 0.00005 * ss(0.05, 0.65, po); C.h[i] += 0.00016 * X.noise3(p[i], 0.011, 203, 3); knee = np.exp(-((z + 0.005) / 0.045) ** 2) * front; mul(i, 0.8 * knee + 0.25 * np.clip(big[i], 0, 1), (0.02, 0.14, 0.15)); C.h[i] += 0.0006 * knee * X.noise3(p[i] * (1, 1, 2.2), 0.012, 205, 2)
        shin = np.exp(-((q[:, 0] - 0.0) / 0.018) ** 2) * front * ss(-0.02, -0.08, z); C.h[i] += 0.0012 * shin; hv = np.tile(-up, (len(i), 1)) + np.stack([0.5 * np.sign(q[:, 0] + 1e-9), 0 * z, 0 * z], 1); fh = np.maximum(Sk.strokes(X, p[i], hv, 0.016, 0.0016, 207, 0.10, 0.45), 0.8 * Sk.strokes(X, p[i], hv * (-0.4, 1, 1), 0.014, 0.0015, 211, 0.15, 0.45)) * ss(0.05, -0.04, z) * 0.34 * hairy; mul(i, fh, (0.20, 0.34, 0.42)); C.h[i] += 0.00005 * fh
        rng = np.random.default_rng(31)                                 # old scrapes on shin and knee
        for _ in range(7): o = i[rng.integers(len(i))]; d = np.linalg.norm((p[i] - p[o]) * (1, 1, 0.45), axis=1); m = ss(0.0085, 0.002, d) * (0.5 + 0.5 * ss(-0.2, 0.5, X.noise3(p[i], 0.0030, 220 + _, 2))) * rng.uniform(0.2, 0.5) * front; mul(i, m, (0.06, 0.24, 0.22)); C.h[i] += 0.00018 * m
    i = C.sel("hand_l")
    if len(i):
        fr = hand_frame(P); n0 = C.kit.pieces[[q["name"] for q in kit.pieces].index("hand_l")]; rn = R.vertex_normals(n0["ref"], n0["f"]); off = part["f"][np.where(part["pid"] == [q["name"] for q in kit.pieces].index("hand_l"))[0][0]].min() if False else None
        t = C.ras.t[i]; tri = C.T[t]; start = sum(len(q["v"]) for q in kit.pieces[: [q["name"] for q in kit.pieces].index("hand_l")]); nb = np.einsum("nk,nk->n", C.ras.b[i], (rn @ fr["back"])[part["f"][tri] - start]); palm = ss(0.15, -0.30, nb); C.h[i] += 0.00012 * X.noise3(p[i], 0.0050, 231, 2); red = 0.35 * palm + 0.10 * big[i]
        for k in FINGERS:
            tip = P.head0(f"{k}_03_l"); d3 = unit(tip - P.head0(f"{k}_02_l")); m3 = np.where(P.group(f"{k}_03_l") > 0.6)[0]; reach = ((P.v0[m3] - tip) @ d3).max(); near = np.linalg.norm(p[i] - (tip + d3 * reach * 0.5), axis=1) < 0.021; s = (p[i] - tip) @ d3
            nd = -Sk._pad_dir(P, k); nd = unit(nd - d3 * (nd @ d3)); sd = np.cross(d3, nd); u, w, o = s / reach, ((p[i] - tip) @ sd) / 0.0062, (p[i] - tip) @ nd; nail = near * ss(0.40, 0.46, u) * ss(1.02, 0.95, u) * ss(1.0, 0.82, np.abs(w)) * (o > 0.001); rim = near * (o > 0) * np.exp(-((np.abs(w) - 1.0) / 0.10) ** 2) * ss(0.38, 0.45, u); C.col[i] = C.col[i] * (1 - 0.55 * nail[:, None]) + 0.55 * nail[:, None] * np.array([0.98, 0.90, 0.87]); C.alpha[i] *= 1 - 0.30 * nail; C.rough[i] -= 0.20 * nail; C.h[i] += 0.00025 * nail; mul(i, 0.5 * rim, (0.15, 0.25, 0.25)); red = red + 0.45 * near * ss(0.55, 0.95, u) * (1 - nail)
            for j in (2, 3):
                o = P.head0(f"{k}_0{j}_l"); dd = unit(o - P.head0(f"{k}_0{j - 1}_l")); r = p[i] - o; s = r @ dd; nr_ = np.linalg.norm(r, axis=1) < 0.015
                for o2 in (-0.0026, 0.0, 0.0026): g = nr_ * np.exp(-((s - o2 + 0.0008 * mid[i]) / 0.0006) ** 2); C.h[i] -= 0.00028 * g; mul(i, 0.35 * g, (0.18, 0.28, 0.28))
                red = red + 0.30 * nr_ * (1 - palm)
        mul(i, np.clip(red, 0, 1.1), (0.01, 0.11, 0.12)); C.alpha[i] *= 1 - palm_light * palm
        if palm_light: C.col[i] = C.col[i] * (1 - 0.35 * palm_light * palm[:, None]) + 0.35 * palm_light * palm[:, None] * np.array([0.80, 0.62, 0.52]); C.col[i] *= (1 - 0.18 * (1 - C.alpha[i]) * palm_light)[:, None]
    i = C.sel("eye"); q = (C.st[i] - 0.5) * 2.04; r = np.hypot(q[:, 0], q[:, 1]); a = np.arctan2(q[:, 1], q[:, 0]); ri, rp = 0.475, 0.185; iris = ss(ri + 0.022, ri - 0.022, r); pup = ss(rp + 0.02, rp - 0.02, r); fib = 0.72 + 0.28 * np.sin(a * 37 + 3 * np.sin(a * 5)) * ss(rp, ri * 0.8, r); base = np.array([0.32, 0.42, 0.46] if hairy else [0.27, 0.165, 0.095]); ic = base * fib[:, None] * (0.75 + 0.7 * ss(0.44, 0.24, r) * (1 - pup))[:, None] * (1 - 0.70 * ss(ri - 0.11, ri + 0.01, r))[:, None]
    white = np.array([0.88, 0.845, 0.81]) * (1 - 0.28 * ss(0.55, 1.0, r))[:, None]; vein = ss(0.62, 0.95, r) * ss(0.45, 0.75, X.noise3(np.c_[a * 3.2, r * 0.7, 0 * r], 0.35, 241, 3)); white = white * (1 - vein[:, None] * np.array([0.02, 0.16, 0.17])); col = white * (1 - iris[:, None]) + ic * iris[:, None]; col = col * (1 - pup[:, None]) + 0.028 * pup[:, None]; lid = 1 - 0.62 * ss(0.16, 0.62, q[:, 1] + 0.10) - 0.15 * ss(0.3, 0.8, -q[:, 1]); C.col[i] = col * lid[:, None]; C.alpha[i] = 0; C.rough[i] = 0.09; C.metal[i] = 0; C.h[i] = 0; C.ao[i] = 0.75 * lid + 0.2
    i = C.sel("teeth")
    if len(i): u, v = C.st[i, 0], C.st[i, 1]; up = v >= 1; vv = np.where(up, v - 1, 1 - v); k = np.abs(((u - 0.5) * 13.0) % 1 - 0.5) * 2; gap = ss(0.80, 0.97, k); C.col[i] = np.array([0.93, 0.895, 0.83]) * (1 - 0.55 * gap)[:, None] * (0.80 + 0.20 * ss(0.62, 0.2, np.abs(u - 0.5) * 2))[:, None]; gum = ss(0.60, 0.70, vv + 0.10 * k ** 2); C.col[i] = C.col[i] * (1 - gum[:, None]) + gum[:, None] * np.array([0.55, 0.25, 0.23]); C.alpha[i] = 0; C.rough[i] = 0.18; C.h[i] = -0.0004 * gap; C.ao[i] = 0.85
    i = C.sel("mouth")
    if len(i): C.col[i] = np.array([0.24, 0.085, 0.075]); C.alpha[i] = 0; C.rough[i] = 0.35; C.ao[i] = 0.25
    C.col = np.clip(C.col, 0, 1); return real(f"{who}_skin", q_base=90, q_normal=88, q_orm=82, orm_size=512)
