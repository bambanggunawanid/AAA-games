"""gull.glb : a western gull in a glide, 1.2 m across the wings.

    tools/heavy.sh /opt/blenv/bin/python art/blender/gull.py tex           # 1024 atlas, every flight feather drawn on its own
    tools/heavy.sh /opt/blenv/bin/python art/blender/gull.py build         # GLB and .blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/gull.py shot <view> [...]

Frame: glTF, origin in the middle of the body between the shoulders, bill towards +Z, up +Y.
Materials: gull_body (standard) and gull_wing (foliage: ORM.B = translucency, so that wings and tail glow against the sun).
COLOR_0: R = flap weight, linear in span (0 at the shoulder, 1 at the tip), G = 0, B = occlusion, A = 1.
LOD0 has separate primaries, secondaries and tail feathers; LOD1 is a smooth wing with the same picture baked onto it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import *            # the shared texture and mesh toolkit

OUTG = os.path.join(WORK, "gull"); os.makedirs(OUTG, exist_ok=True)
N = 1024
SLATE, BLACKF, WHITE, UNDER, UNDERD = rgb(90, 96, 104), rgb(46, 45, 46), rgb(233, 230, 222), rgb(150, 150, 151), rgb(98, 97, 98)
BILL, RED, PINK = rgb(222, 172, 62), rgb(188, 58, 40), rgb(206, 158, 146)
R_ = dict(body=(0, 0, 1024, 330), cov=(0, 334, 640, 166), ucov=(0, 504, 640, 166), far=(644, 334, 380, 166), ufar=(644, 504, 380, 166), bill=(0, 942, 240, 80), foot=(244, 942, 160, 80), dark=(408, 942, 80, 80))
FEATHERS = ["P10", "P9", "P8", "P7", "P6", "P5", "Pi", "S0", "S1", "S2", "T0", "T1", "uP10", "uP9", "uP7", "uPi", "uS", "uT"]
for _i, _n in enumerate(FEATHERS):
    R_[_n] = ((_i % 3) * 342, 674 + (_i // 3) * 44, 340, 42)


def reg(name, inset=1.0):
    x, y, w, h = R_[name]; return (x + inset) / N, 1 - (y + h - inset) / N, (x + w - inset) / N, 1 - (y + inset) / N


# =====================================================================================================================
#  textures
# =====================================================================================================================
RACHIS = 0.37                                             # the shaft lies nearer to the leading vane


def feather(name, h, w, seed):
    """One flight feather, quill at the left, tip at the right, leading vane at the top.  -> height px, colour, rough, translucency"""
    r = rng(seed); yy, xx = np.mgrid[0:h, 0:w].astype(F32); u = (xx + 0.5) / w; dy = (yy + 0.5) - h * RACHIS; ad = np.abs(dy); under = name[0] == "u"; k = name.lstrip("u")
    lean = np.where(dy < 0, 1.9, 1.35); ph = xx - ad * lean                                     # barbs run out and towards the tip
    fine = gn(h, w, w / 5.0, 2, seed + 1, warp=None) * 0.5; barb = np.sin(ph * 1.12 + 2.0 * fine); broad = np.interp(ph.ravel() % w, np.arange(w), blurw(r.normal(size=(1, w)).astype(F32), 2.2)[0] * 3).reshape(h, w)
    band = lambda a, b, s=0.012, slant=0.0: sstep(a - s, a + s, u - slant * ad / h) * sstep(b + s, b - s, u - slant * ad / h); c = np.empty((h, w, 3), F32); tr = np.full((h, w), 0.42, F32)
    ink = lambda c, col, m: mixc(c, col, np.clip(m, 0, 1))
    if k.startswith("T"):
        c[:] = WHITE; tr[:] = 0.62
    elif not under:
        c[:] = SLATE
        dark = {"P10": 0.10, "P9": 0.18, "P8": 0.34, "P7": 0.46, "P6": 0.60, "P5": 0.76}.get(k)
        if dark is not None:
            edge = u + np.where(dy < 0, 0.10, -0.03) + 0.02 * broad; bd = sstep(dark - 0.06, dark + 0.05, edge); c = ink(c, BLACKF, bd); tr -= 0.27 * bd
        wt = {"P10": 0.985, "P9": 0.975, "P8": 0.962, "P7": 0.950, "P6": 0.935, "P5": 0.915, "Pi": 0.880}.get(k, 0.815 + 0.012 * (seed % 3)); m = sstep(wt - 0.012, wt + 0.012, u + 0.012 * broad + 0.03 * (ad / h - 0.3)); c = ink(c, WHITE, m); tr += 0.22 * m * (1 if k[0] != "P" else 0.6)
        if k == "P10":
            m = band(0.800, 0.905, 0.008, -0.05); c = ink(c, WHITE, m); tr += 0.30 * m
    else:
        c[:] = {"P10": UNDERD, "P9": UNDERD, "P7": lerp(UNDERD, UNDER, 0.45), "Pi": UNDER, "S": UNDER}[k]; d = {"P10": 0.30, "P9": 0.36, "P7": 0.55}.get(k)
        if d is not None:
            m = sstep(d - 0.1, d + 0.12, u + 0.02 * broad); c = ink(c, rgb(76, 75, 75), m * 0.85); tr -= 0.22 * m
        wt = {"P10": 0.985, "P9": 0.975, "P7": 0.955, "Pi": 0.88, "S": 0.815}[k]; m = sstep(wt - 0.012, wt + 0.012, u + 0.012 * broad); c = ink(c, WHITE, m); tr += 0.2 * m
        if k == "P10":
            c = ink(c, WHITE, band(0.800, 0.905, 0.008, -0.05) * 0.95)
        c = ink(c, WHITE, sstep(0.45, 0.1, u) * 0.4)
    lum = c.mean(-1)
    c = c * (1 + 0.030 * barb + 0.055 * broad)[..., None]; z = 0.09 * barb + 0.16 * broad
    for _ in range(int(r.integers(2, 5))):                              # vanes part where the barbules let go
        x0, up_, ln = (0.35 + 0.55 * r.random()) * w, r.random() < 0.45, 0.45 + 0.5 * r.random(); side = (dy < 0) if up_ else (dy > 0); d = np.abs(ph - x0) * 0.6; g = np.exp(-(d / (0.5 + 1.5 * ad / h)) ** 2) * side * sstep((1 - ln) * h * 0.4, h * 0.45, ad); c = mixc(c, c * 0.45, g * 0.8); z -= 0.8 * g
    sh = np.exp(-(dy / 1.1) ** 2) * sstep(1.0, 0.86, u); c = mixc(c, np.where(lum[..., None] > 0.5, rgb(168, 160, 146), rgb(38, 36, 36)) if not under else np.full(3, 0.62, F32), sh * 0.8); z += (1.0 if under else 0.6) * np.exp(-(dy / 1.9) ** 2) * sstep(1.0, 0.8, u); tr *= 1 - 0.5 * sh
    z -= 0.0005 * dy * dy * (1 if not under else -0.4)                                          # each vane curls down from its shaft
    c = mixc(c, c * 0.80, np.exp(-((yy + 0.5) / 2.0) ** 2) * 0.6 + np.exp(-((h - yy - 0.5) / 2.0) ** 2) * 0.35); fr = sstep(0.988, 1.0, u) * 0.4; c = mixc(c, c * 0.8, fr)
    return z.astype(F32), np.clip(c, 0, 1), (0.52 + 0.03 * broad + 0.10 * (lum > 0.6)).astype(F32), np.clip(tr, 0.05, 0.85)


def scales(h, w, cell, seed, tilt=1.0):
    """Contour feathers laid like roof tiles, tips towards u = 0.  cell(x, y) = feather size in pixels.
    -> height px, edge mask (1 at the rim of a feather), id noise, shadow under a rim"""
    r = rng(seed); Z = np.zeros((h, w), F32); E = np.zeros((h, w), F32); I = np.zeros((h, w), F32); S = np.zeros((h, w), F32); x, row = -8.0, 0
    while x < w + 12:                                                   # tail first, every next row lies on top
        sz = cell(min(max(x, 0), w - 1), h / 2); y = (row % 2) * sz * 0.5 - sz
        while y < h + sz:
            s = cell(min(max(x, 0), w - 1), min(max(y, 0), h - 1)); cx, cy = x + r.normal(0, 0.12) * s, y + r.normal(0, 0.10) * s; L_, B = s * (1.75 + 0.3 * r.random()), s * (0.66 + 0.10 * r.random()); ang = r.normal(0, 0.10); x0, x1, y0, y1 = int(max(0, cx - s)), int(min(w, cx + L_ + 1)), int(max(0, cy - B - 2)), int(min(h, cy + B + 3))
            if x1 > x0 and y1 > y0:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32); dx, dy = xx - cx, yy - cy; a, b = dx * math.cos(ang) + dy * math.sin(ang), -dx * math.sin(ang) + dy * math.cos(ang); q = np.where(a < s * 0.55, ((a - s * 0.55) / (s * 0.75)) ** 2 + (b / B) ** 2, (b / B) ** 2); m = q < 1; e = sstep(0.62, 1.0, q); v = r.random(); barb = np.sin((a * 0.8 + np.abs(b) * -0.9) * 1.9)
                sl = (slice(y0, y1), slice(x0, x1)); hh = tilt * (1.5 - 1.5 * np.clip(a / L_, 0, 1) - 1.1 * q) + 0.10 * barb; Z[sl] = np.where(m, hh, Z[sl]); E[sl] = np.where(m, e, E[sl]); I[sl] = np.where(m, v, I[sl]); S[sl] = np.where(m, 0, np.maximum(S[sl] * 0.9, np.exp(-((np.sqrt(q) - 1) * s / 1.6) ** 2)))
            y += s * 0.92
        x += sz * 0.62; row += 1
    return Z, E, I, S


def atlas():
    Z = np.zeros((N, N), F32); C = np.zeros((N, N, 3), F32); C[:] = 0.5; R = np.full((N, N), 0.6, F32); T = np.zeros((N, N), F32)

    def put(name, z, c, r, t):
        x, y, w, h = R_[name]; sl = (slice(y, y + h), slice(x, x + w)); Z[sl] = z; C[sl] = np.clip(c, 0, 1); R[sl] = r; T[sl] = t
    for i, n in enumerate(FEATHERS):
        x, y, w, h = R_[n]; put(n, *feather(n, h, w, 500 + 7 * i))
    # ---- body, both flanks alike: u from the rump to the face, v from the spine to the keel
    x, y, w, h = R_["body"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); u, v = xx / w, yy / h; cell = lambda px, py: float(np.interp(px / w, (0, 0.12, 0.35, 0.62, 0.78, 0.90, 1.0), (16, 24, 27, 22, 13, 7, 5.5))) * (1.15 if py / h < 0.4 else 1.0)
    z, e, ids, sh = scales(h, w, cell, 601, 0.8); n1 = fbm(h, w, 9, 4, 603, 5, 0.6); down = gn(h, w, 70, 60, 604) * 0.5; c = np.empty((h, w, 3), F32); c[:] = WHITE; c = mixc(c, rgb(206, 201, 192), sstep(0.25, 1.0, v) * 0.25 + sstep(-0.1, 0.9, n1) * 0.18)
    lim = np.interp(u, (0, 0.14, 0.22, 0.32, 0.55, 0.66, 0.73), (-0.2, 0.02, 0.24, 0.40, 0.46, 0.28, -0.2)) + 0.030 * (ids - 0.5) + 0.02 * n1; mant = sstep(0.016, -0.016, v - lim); c = mixc(c, SLATE * (0.94 + 0.14 * ids[..., None]), mant); c = mixc(c, lerp(SLATE, WHITE, 0.40), mant * e ** 3 * 0.55); c = mixc(c, WHITE, np.exp(-((v - lim - 0.01) / 0.022) ** 2) * sstep(0.2, 0.3, u) * sstep(0.62, 0.5, u) * 0.5)
    c = mixc(c, c * 0.72, np.clip(sh, 0, 1) * np.where(mant > 0.5, 0.42, 0.13)); c *= (1 + (0.02 + 0.03 * mant) * (ids - 0.5) + 0.018 * down)[..., None]; z = z * (0.30 + 0.45 * mant) + 0.16 * down
    zb = SPINE[0, 0] + u * (SPINE[-1, 0] - SPINE[0, 0]); d = np.hypot(zb - EYE[0], (v - EYE[1]) * np.pi * 0.033); dx, dy = zb - EYE[0], (EYE[1] - v) * np.pi * 0.033; mm = 1e-3      # all in metres on the head
    smudge = np.exp(-(np.hypot(dx / 1.7, dy - 1 * mm) / (8.5 * mm)) ** 2); c = mixc(c, rgb(150, 144, 138), smudge * 0.42); c = mixc(c, rgb(214, 150, 52), sstep(6.3, 5.8, d / mm)); c = mixc(c, rgb(44, 36, 30), sstep(5.2, 4.9, d / mm)); c = mixc(c, rgb(168, 146, 92), sstep(4.7, 4.3, d / mm) * (0.75 + 0.25 * sstep(2.5, 4.5, d / mm))); c = mixc(c, rgb(31, 30, 30), sstep(2.9, 2.5, d / mm)); c = mixc(c, rgb(228, 226, 220), sstep(1.0, 0.5, np.hypot(dx - 1.3 * mm, dy - 1.6 * mm) / mm))
    lore = np.exp(-(np.hypot((zb - 0.222) / 0.012, (v - 0.46) / 0.10)) ** 2); c = mixc(c, rgb(196, 190, 180), lore * 0.35)
    z = z * (1 - sstep(7.5, 5.5, d / mm)) + 5.0 * np.sqrt(np.clip(1 - (d / (6.0 * mm)) ** 2, 0, 1)); put("body", z, c, np.where(d < 5 * mm, 0.13, 0.66 + 0.05 * n1), 0.0)
    # ---- wing coverts above (slate, pale rims, rows) and below (white)
    for name, sd, top in (("cov", 611, True), ("ucov", 617, False)):
        x, y, w, h = R_[name]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); v = yy / h; cellr = lambda px, py: float(np.interp(py / h, (0, 0.18, 0.45, 0.75, 1.0), (22, 19, 14, 9, 6)))
        z, e, ids, sh = (q.T[:, ::1] for q in scales(w, h, lambda px, py: cellr(py, px), sd, 1.0)); z, e, ids, sh = (np.ascontiguousarray(q) for q in (z, e, ids, sh)); n1 = fbm(h, w, 7, 2, sd + 2, 5, 0.6)
        c = np.empty((h, w, 3), F32)
        if top:
            c[:] = SLATE; c = c * (0.95 + 0.13 * ids[..., None] + 0.05 * n1[..., None]); c = mixc(c, lerp(SLATE, WHITE, 0.42), e ** 3 * 0.42); c = mixc(c, WHITE, sstep(0.975, 0.995, v) * 0.5 * sstep(0.80, 0.70, xx / w)); t = 0.0
        else:
            c[:] = WHITE; c = c * (0.965 + 0.05 * ids[..., None] + 0.02 * n1[..., None]); c = mixc(c, rgb(190, 187, 180), sstep(0.35, 0.0, v) * 0.35); z = z * 0.45; t = 0.0
        c = mixc(c, c * 0.66, np.clip(sh, 0, 1) * (0.45 if top else 0.16)); put(name, z * (0.42 if top else 1), c, 0.64 + 0.05 * n1, t)
    # ---- bill: yellow, red spot, gape; feet; dark filler
    x, y, w, h = R_["bill"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); u, v = xx / w, yy / h; n1 = fbm(h, w, 6, 3, 621, 4, 0.6); c = np.empty((h, w, 3), F32); c[:] = BILL; c = mixc(c, rgb(234, 200, 118), sstep(0.7, 1.0, u) * 0.6); c = mixc(c, rgb(206, 140, 62), sstep(0.25, 0.0, u) * 0.6)
    c = mixc(c, RED, sstep(1.0, 0.7, np.hypot((u - 0.70) / 0.12, (v - 0.80) / 0.17))); gape = np.exp(-((v - 0.56 + 0.05 * np.sin(u * 3)) / 0.022) ** 2) * sstep(0.97, 0.85, u); c = mixc(c, rgb(84, 58, 40), gape * 0.9); nos = sstep(1.0, 0.6, np.hypot((u - 0.42) / 0.075, (v - 0.36) / 0.055)); c = mixc(c, rgb(70, 50, 38), nos); put("bill", 0.8 * n1 - 2.5 * gape - 3 * nos, c * (1 + 0.05 * n1[..., None]), 0.34 + 0.06 * n1, 0.0)
    x, y, w, h = R_["foot"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 8, 4, 625, 4, 0.6); f1, _, _ = worley(h, w, 30, 15, 627); c = np.empty((h, w, 3), F32); c[:] = PINK; c = mixc(c, rgb(170, 118, 110), sstep(0.25, 0.6, f1) * 0.5); put("foot", 1.5 * (1 - f1), c * (1 + 0.06 * n1[..., None]), 0.55, 0.0)
    x, y, w, h = R_["dark"]; put("dark", 0, np.broadcast_to(BLACKF, (h, w, 3)), 0.6, 0.0)
    return Z, C, R, T


# =====================================================================================================================
#  the bird
# =====================================================================================================================
SPAN = 0.600
EYE = (0.2055, 0.385)                                    # z in metres, v from crown to throat
LE = np.array([(0.030, 0.082, 0.020), (0.075, 0.096, 0.036), (0.130, 0.118, 0.056), (0.190, 0.142, 0.076), (0.240, 0.157, 0.089), (0.280, 0.156, 0.093), (0.330, 0.138, 0.093), (0.390, 0.101, 0.088), (0.450, 0.055, 0.080), (0.510, 0.002, 0.070), (0.560, -0.048, 0.061), (0.600, -0.094, 0.054)])      # x, z, y
TE = np.array([(0.030, -0.076), (0.075, -0.070), (0.130, -0.056), (0.190, -0.038), (0.240, -0.026), (0.280, -0.021), (0.330, -0.024), (0.390, -0.034), (0.450, -0.048), (0.510, -0.068), (0.560, -0.086), (0.600, -0.100)])


def smooth_curve(k, v):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(k, v, extrapolate=True)


zle, yle, zte = smooth_curve(LE[:, 0], LE[:, 1]), smooth_curve(LE[:, 0], LE[:, 2]), smooth_curve(TE[:, 0], TE[:, 1])


def wing_y(x, z):
    """Height of the wing sheet: camber, a little incidence, hand feathers that bend up at the tip."""
    ch = np.maximum(zle(x) - zte(x), 0.05); c = np.clip((zle(x) - z) / ch, -0.05, 1.4); wash = np.interp(x, (0.03, 0.28, 0.60), (0.085, 0.055, -0.03))
    return yle(x) + ch * (0.075 * 4 * c * (1 - np.minimum(c, 1.0)) * np.interp(x, (0.03, 0.3, 0.6), (1.15, 0.9, 0.5)) - wash * c)


def both(mb, V, F, U, mat):
    """Left wing as given (+x), right wing mirrored."""
    V = np.asarray(V, float); mb.next(); mb.add(V, F, U, mat); mb.next(); M = V * (-1, 1, 1); mb.add(M, [list(f)[::-1] for f in F], U if isinstance(U, np.ndarray) else [list(t)[::-1] for t in U], mat)


PROFILE = ((0.0, 0.10, 0.30, 0.55, 0.78, 0.90, 0.965, 1.0), (0.50, 0.70, 0.92, 1.0, 0.97, 0.80, 0.50, 0.08))


def flight_feather(mb, base, tip, w, top, bot, ts, bow=0.0, flat=1.0, half=False, lift=0.0, pointy=1.0):
    """Blade of three columns (leading rim, shaft, trailing rim), one skin above and one below.  base, tip: (x, z) in plan."""
    b, t = np.asarray(base, float), np.asarray(tip, float); d = t - b; L_ = np.linalg.norm(d); d /= L_; lead = np.array([d[1], -d[0]]) * (-1); lead = lead if lead @ np.array([0.5, 1.0]) > 0 else -lead
    f = np.interp(ts, *PROFILE) ** pointy; P = []
    for s, ww in zip(ts, f):
        c = b + d * L_ * s + lead * bow * 4 * s * (1 - s); P.append([(c + lead * w * RACHIS * ww, 0.0006 * flat), (c, 0.0004), (c - lead * w * (1 - RACHIS) * ww, -0.0004 * flat)])
    n = len(ts); V = np.array([(q[0], 0, q[1]) for r in P for q, _ in r]); dy = np.array([h for r in P for _, h in r]); V[:, 1] = wing_y(V[:, 0], V[:, 2]) + dy + lift
    F = [[i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3] for i in range(n - 1) for j in range(2)]
    if newell(V[F[0]])[1] < 0:
        F = [q[::-1] for q in F]
    F = cut(F)
    for name, off, G in ((top, 0.0008, F), (bot, -0.0008, [q[::-1] for q in F])):
        u0, v0, u1, v1 = reg(name, 1.5); vv = [RACHIS * (1 - ww) for ww in f]; U = np.array([(u0 + (u1 - u0) * s, v1 - (v1 - v0) * q) for s, ww in zip(ts, f) for q in (RACHIS - RACHIS * ww, RACHIS, RACHIS + (1 - RACHIS) * ww)]); Q = V.copy(); Q[:, 1] += off
        if half:                                                       # tail: feathers are placed one by one, no mirror
            mb.next(); mb.add(Q, G, U, WING)
        else:
            both(mb, Q, G, U, WING)


BODY, WING = 0, 1
#         z, half width, half height, centre y : rump to face
SPINE = np.array([(-0.226, 0.0130, 0.0026, 0.0135), (-0.200, 0.0185, 0.0085, 0.0110), (-0.170, 0.0265, 0.0185, 0.0070), (-0.135, 0.036, 0.030, 0.002), (-0.095, 0.046, 0.041, -0.003), (-0.050, 0.055, 0.050, -0.006), (0.000, 0.060, 0.055, -0.007), (0.045, 0.059, 0.055, -0.006), (0.085, 0.051, 0.049, -0.002), (0.118, 0.0415, 0.0405, 0.006),
                  (0.145, 0.0350, 0.0350, 0.0135), (0.168, 0.0328, 0.0340, 0.0195), (0.190, 0.0322, 0.0342, 0.0225), (0.209, 0.0290, 0.0310, 0.0225), (0.225, 0.0222, 0.0246, 0.0205), (0.236, 0.0146, 0.0172, 0.0176), (0.246, 0.0078, 0.0092, 0.0142)])


def body(mb, lod):
    S = SPINE if lod == 0 else SPINE[[1, 3, 5, 7, 9, 11, 13, 16]]; n = 14 if lod == 0 else 8; an = np.arange(n) / n * 2 * np.pi; u0, v0, u1, v1 = reg("body", 2); rings = []
    for z, a, b, y in S:
        flat = np.where(np.cos(an) > 0, 0.92, 1.05); rings.append(np.stack([a * np.sin(an), y + b * np.cos(an) * flat, np.full(n, z)], 1))
    za, zb = S[0, 0], S[-1, 0]; mb.next(); loft(mb, rings, lambda i, j: (u0 + (u1 - u0) * (S[i, 0] - za) / (zb - za), v1 - (v1 - v0) * (1 - abs(2 * j / n - 1))), BODY, True, True, False, cap_uv=lambda q: (u0 + 0.004, v1 - 0.05))
    # bill: culmen hooks over, gonys angle below
    m = 8 if lod == 0 else 4; an = np.arange(m) / m * 2 * np.pi; u0, v0, u1, v1 = reg("bill", 2); B = [(0.230, 0.0112, 0.0118, 0.0150), (0.248, 0.0080, 0.0098, 0.0136), (0.264, 0.0064, 0.0090, 0.0120), (0.276, 0.0052, 0.0094, 0.0098), (0.286, 0.0036, 0.0066, 0.0074), (0.293, 0.0012, 0.0020, 0.0034)]; B = B if lod == 0 else [B[0], B[3], B[5]]
    mb.next(); loft(mb, [np.stack([a * np.sin(an), y + b * np.cos(an), np.full(m, z)], 1) for z, a, b, y in B], lambda i, j: (u0 + (u1 - u0) * (B[i][0] - 0.230) / 0.063, v1 - (v1 - v0) * (1 - abs(2 * j / m - 1))), BODY, True, False, True, cap_uv=lambda q: (u1 - 0.004, (v0 + v1) / 2))
    # feet folded back under the tail
    if lod == 0:
        u0, v0, u1, v1 = reg("foot", 2); m = 5; an = np.arange(m) / m * 2 * np.pi + 0.3
        for sx in (-1, 1):
            pts = [(-0.070, 0.0052, 0.0050, -0.046), (-0.110, 0.0038, 0.0038, -0.0415), (-0.150, 0.0036, 0.0036, -0.0285), (-0.166, 0.0055, 0.0042, -0.0225), (-0.188, 0.0128, 0.0022, -0.0140), (-0.206, 0.0118, 0.0016, -0.0085), (-0.220, 0.0030, 0.0010, -0.0055)]
            mb.next(); loft(mb, [np.stack([sx * 0.0165 + a * np.cos(an), y + b * np.sin(an), np.full(m, z)], 1) for z, a, b, y in pts], lambda i, j: (u0 + (u1 - u0) * i / 6, v0 + (v1 - v0) * (1 - abs(2 * j / m - 1))), BODY, True, True, True, cap_uv=lambda q: ((u0 + u1) / 2, (v0 + v1) / 2))


def smooth_feathers(o, keep=0.22):
    """Flight feathers are shaded as one wing: every corner takes the normal of the wing sheet (tail: of the fan) and only a little of
    its own.  Otherwise a sun near the horizon turns the slight tilt of each feather into zebra stripes."""
    me = o.data; nl = len(me.loops); vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi); n = np.empty(nl * 3, F32); me.corner_normals.foreach_get("vector", n); n = n.reshape(-1, 3).astype(float); lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt); mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi); fn = np.empty(len(me.polygons) * 3, F32); me.polygons.foreach_get("normal", fn); up = np.sign(np.repeat(fn.reshape(-1, 3)[:, 2], lt)); wing = np.repeat(mi, lt) == WING
    v = verts_of(o)[vi].astype(float); x, z = np.abs(v[:, 0]), -v[:, 1]; e = 0.004; X = np.maximum(x, 0.03); dx, dz = (wing_y(X + e, z) - wing_y(X - e, z)) / (2 * e), (wing_y(X, z + e) - wing_y(X, z - e)) / (2 * e); tail_ = (z < -0.13) & (x < 0.12); dx, dz = np.where(tail_, -0.15 * x / 0.06, np.clip(dx, -0.6, 0.6)), np.where(tail_, -0.03, np.clip(dz, -0.5, 0.5))
    N = np.stack([-dx * np.sign(v[:, 0]), dz, np.ones(nl)], 1); N = N / np.linalg.norm(N, axis=1, keepdims=True) * up[:, None]; q = np.where(wing[:, None], N * (1 - keep) + n * keep, n); q /= np.linalg.norm(q, axis=1, keepdims=True); me.normals_split_custom_set(q.tolist())


def coverts(mb, lod):
    """The fleshed part of the wing with its small feathers: round leading edge, thin at the back where the quills come out."""
    xs = np.array([0.024, 0.055, 0.090, 0.130, 0.175, 0.220, 0.262, 0.300, 0.340, 0.385, 0.430, 0.468]); back = lambda x: np.interp(x, (0.024, 0.12, 0.26, 0.32, 0.40, 0.468), (0.62, 0.60, 0.56, 0.46, 0.30, 0.06)); thick = lambda x: np.interp(x, (0.024, 0.055, 0.10, 0.25, 0.34, 0.468), (0.0330, 0.0260, 0.0170, 0.0105, 0.0062, 0.0016))
    ct = np.array([1.0, 0.72, 0.42, 0.18, 0.05, 0.0]); cb = np.array([0.0, 0.05, 0.20, 0.45, 0.74, 1.0]); prof = lambda c: np.sqrt(np.clip(c, 0, 1)) * (1 - c) ** 0.9 * 1.9
    for name, cc, sgn, share in (("cov", ct, 1, 0.62), ("ucov", cb, -1, 0.38)):
        V, U = [], []; u0, v0, u1, v1 = reg(name, 2)
        for x in xs:
            zl, zt = float(zle(x)), float(zte(x)); ch = (zl - zt) * back(x); z = zl - cc * ch; y = wing_y(np.full(len(cc), x), z) + sgn * thick(x) * share * prof(cc) + sgn * 0.0016 * (cc > 0.9)
            for q, zz, yy in zip(cc, z, y):
                V.append((x, yy, zz)); U.append((u0 + (u1 - u0) * (x - xs[0]) / (xs[-1] - xs[0]), v0 + (v1 - v0) * (q if True else 0) * 1.0))
        m = len(cc); F = [[i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j] for i in range(len(xs) - 1) for j in range(m - 1)]; V = np.array(V)
        if newell(V[F[m]])[1] * sgn < 0:
            F = [f[::-1] for f in F]
        # rows of the print run from the trailing rim (v = 0 row = large feathers) to the leading edge
        U = np.array(U); U[:, 1] = v1 - (v1 - v0) * (1 - (U[:, 1] - v0) / (v1 - v0)); both(mb, V, F, U, BODY)


def wing_feathers(mb):
    T5 = np.array([0.24, 0.60, 0.84, 0.955, 1.0]); T6 = np.array([0.12, 0.44, 0.70, 0.87, 0.965, 1.0]); r = rng(77)
    tips = [(0.311, -0.0240), (0.339, -0.0270), (0.369, -0.0315), (0.401, -0.0375), (0.434, -0.0450), (0.467, -0.0545), (0.501, -0.0665), (0.535, -0.0790), (0.569, -0.0910), (0.600, -0.1020)]; tops = ["Pi", "Pi", "Pi", "Pi", "P5", "P6", "P7", "P8", "P9", "P10"]; bots = ["uPi", "uPi", "uPi", "uPi", "uP7", "uP7", "uP7", "uP9", "uP9", "uP10"]
    for i in range(10):                                                 # primaries, inner to outer
        f = i / 9; b = (0.272 + 0.158 * f ** 1.05, 0.090 - 0.012 * f - 0.018 * f * f); w = 0.0385 - 0.0085 * f; flight_feather(mb, b, tips[i], w, tops[i], bots[i], T6, 0.004 + 0.002 * f, 1.0, pointy=1.0 + 0.5 * f)
    n = 17
    for i in range(n):                                                  # secondaries, longer and broader next to the body
        f = i / (n - 1); x = 0.052 + (0.292 - 0.052) * f; zt = float(zte(x)); j = r.normal(0, 0.0012); inner = max(0, 1 - f * 5); b = (x + 0.004 + 0.012 * inner, zt + 0.098 + 0.010 * f); flight_feather(mb, b, (x - 0.006 * (1 - f) + 0.010 * f, zt + j - 0.012 * inner), 0.0275 + 0.008 * inner, f"S{r.integers(0, 3)}", "uS", T5, 0.002, pointy=0.75)


def tail(mb):
    r = rng(78); T = np.array([0.0, 0.50, 0.86, 0.965, 1.0])
    for i in range(12):
        k = i - 5.5; a = k * 0.062; root = np.array([k * 0.0026, -0.158]); L_ = 0.152 - 0.0010 * k * k; tip = root + L_ * np.array([math.sin(a), -math.cos(a)]); d = tip - root; dl = d / np.linalg.norm(d); side = np.array([dl[1], -dl[0]]); side = side if side[0] * (k if k else 1) > 0 else -side; w = 0.0265; f = np.interp(T, *PROFILE) ** 0.6; V, U, B = [], [], []
        for s, ww in zip(T, f):
            c = root + d * s; y = 0.0085 + 0.004 * s - 0.0022 * abs(k) * s * 0.5 + 0.0012 * (6 - abs(k))
            for q, h in ((RACHIS * ww, -0.0004), (0, 0.0006), (-(1 - RACHIS) * ww, 0.0004)):
                p = c + side * w * q; V.append((p[0], y + h, p[1])); U.append((s, RACHIS - q))
        F = [[m * 3 + j, m * 3 + j + 1, m * 3 + j + 4, m * 3 + j + 3] for m in range(len(T) - 1) for j in range(2)]; V = np.array(V); U = np.array(U); F = F if newell(V[F[0]])[1] > 0 else [q[::-1] for q in F]
        F = cut(F)
        for name, off, G in ((f"T{i % 2}", 0.0008, F), ("uT", -0.0008, [q[::-1] for q in F])):
            u0, v0, u1, v1 = reg(name, 1.5); mb.next(); mb.add(V + (0, off, 0), G, np.stack([u0 + (u1 - u0) * U[:, 0], v1 - (v1 - v0) * U[:, 1]], 1), WING)


FARX, FARZ = (0.024, 0.604), (-0.112, 0.164)                # plan of the wing that the far picture covers


def far_wing(mb):
    """LOD1: one cambered sheet a side, printed with the picture of the whole wing."""
    xs = np.array([0.030, 0.110, 0.190, 0.265, 0.340, 0.420, 0.500, 0.560, 0.602]); cs = np.array([0.0, 0.10, 0.45, 1.0]); V, U = [], []
    for x in xs:
        zl, zt = float(zle(x)) + 0.001, float(zte(x)) - 0.004
        for c in cs:
            z = zl + (zt - zl) * c; V.append((x, float(wing_y(np.array([x]), np.array([z]))[0]), z)); U.append(((x - FARX[0]) / (FARX[1] - FARX[0]), (z - FARZ[0]) / (FARZ[1] - FARZ[0])))
    m = len(cs); F = [[i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j] for i in range(len(xs) - 1) for j in range(m - 1)]; V, U = np.array(V), np.array(U); F = F if newell(V[F[0]])[1] > 0 else [f[::-1] for f in F]
    F = cut(F)
    for name, off, G in (("far", 0.003, F), ("ufar", -0.003, [f[::-1] for f in F])):
        u0, v0, u1, v1 = reg(name, 1.0); th = off * np.where(np.tile(cs, len(xs)) < 0.5, 1.0, 0.25); both(mb, V + np.stack([th * 0, th, th * 0], 1), G, np.stack([u0 + (u1 - u0) * U[:, 0], v0 + (v1 - v0) * U[:, 1]], 1), WING)
    P = np.array([(-0.018, 0.012, -0.150), (0.018, 0.012, -0.150), (0.058, 0.012, -0.292), (0.0, 0.016, -0.306), (-0.058, 0.012, -0.292)]); u0, v0, u1, v1 = reg("T0", 3); uv = [(u0, v0), (u0, v1), (u1 - 0.02, v1), (u1 - 0.015, (v0 + v1) / 2), (u1 - 0.02, v0)]
    f = [0, 1, 2, 3, 4]; f = f if newell(P)[1] > 0 else f[::-1]
    for off, g in ((0.0006, f), (-0.0006, f[::-1])):
        mb.next(); mb.add(P + (0, off, 0), [g], [[uv[i] for i in g]], WING)


@nb.njit(cache=True)
def _raster(P, U, img, W_, H_, up):
    """Plan view of a triangle soup: P (n,3,3) = pixel x, pixel y, height; U (n,3,2) in pixels of img.  up: +1 from above, -1 from below"""
    out = np.zeros((H_, W_, 3), np.float32); dep = np.full((H_, W_), -1e9); hit = np.zeros((H_, W_), np.bool_)
    for k in range(len(P)):
        ax, ay, bx, by, cx, cy = P[k, 0, 0], P[k, 0, 1], P[k, 1, 0], P[k, 1, 1], P[k, 2, 0], P[k, 2, 1]; d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-9:
            continue
        for y in range(max(0, int(min(ay, by, cy))), min(H_, int(max(ay, by, cy)) + 2)):
            for x in range(max(0, int(min(ax, bx, cx))), min(W_, int(max(ax, bx, cx)) + 2)):
                qx, qy = x + 0.5, y + 0.5; w1 = ((qx - ax) * (cy - ay) - (cx - ax) * (qy - ay)) / d; w2 = ((bx - ax) * (qy - ay) - (qx - ax) * (by - ay)) / d; w0 = 1 - w1 - w2
                if w0 < -0.001 or w1 < -0.001 or w2 < -0.001:
                    continue
                z = (w0 * P[k, 0, 2] + w1 * P[k, 1, 2] + w2 * P[k, 2, 2]) * up
                if z > dep[y, x]:
                    u = w0 * U[k, 0, 0] + w1 * U[k, 1, 0] + w2 * U[k, 2, 0]; v = w0 * U[k, 0, 1] + w1 * U[k, 1, 1] + w2 * U[k, 2, 1]; dep[y, x] = z; hit[y, x] = True; out[y, x] = img[min(max(int(v), 0), img.shape[0] - 1), min(max(int(u), 0), img.shape[1] - 1)]
    return out, hit


def bake_far(C):
    """Photographs the finished LOD0 wing from above and from below into the atlas."""
    mb = MB(); coverts(mb, 0); wing_feathers(mb); V = mb.verts(); T, U = [], []
    for f, t in zip(mb.f, mb.uv):
        for i in range(1, len(f) - 1):
            g = [f[0], f[i], f[i + 1]]
            if V[g, 0].min() > 0:
                T.append(V[g]); U.append([t[0], t[i], t[i + 1]])
    T, U = np.array(T), np.array(U); k = 3; nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 1]
    for name, up in (("far", 1), ("ufar", -1)):
        x, y, w, h = R_[name]; sel = nn * up > 0; q = T[sel]; P = np.stack([(q[..., 0] - FARX[0]) / (FARX[1] - FARX[0]) * w * k, (1 - (q[..., 2] - FARZ[0]) / (FARZ[1] - FARZ[0])) * h * k, q[..., 1]], -1); UU = np.stack([U[sel][..., 0] * N, (1 - U[sel][..., 1]) * N], -1)
        img, hit = _raster(P.astype(float), UU.astype(float), C.astype(F32), w * k, h * k, float(up)); a = hit.reshape(h, k, w, k).mean((1, 3)); c = (img * hit[..., None]).reshape(h, k, w, k, 3).sum((1, 3)) / np.maximum(hit.reshape(h, k, w, k).sum((1, 3)), 1)[..., None]
        c = dilate_rgb((np.clip(c, 0, 1) * 255).astype(np.uint8), a > 0.35).astype(F32) / 255 if True else c; C[y:y + h, x:x + w] = c
    return C


def stage_tex():
    t = time.time(); z, c, r, tr = atlas(); c = bake_far(c); n = normals(z); a = cavity(z)
    for q in ("far", "ufar"):
        x, y, w, h = R_[q]; n[y:y + h, x:x + w] = (0, 0, 1); a[y:y + h, x:x + w] = 1; r[y:y + h, x:x + w] = 0.6; tr[y:y + h, x:x + w] = 0.35
    save_img(f"{OUTG}/gull_a.webp", np.clip(c, 0.12, 0.94), 90); save_normal(f"{OUTG}/gull_n.jpg", n, 74)
    orm = np.stack([a, np.clip(r, 0.12, 1), tr], -1).reshape(N // 2, 2, N // 2, 2, 3).mean((1, 3)); save_img(f"{OUTG}/gull_o.jpg", orm, 78)
    log(f"gull atlas {time.time() - t:.1f}s", {f: os.path.getsize(f"{OUTG}/{f}") // 1024 for f in sorted(os.listdir(OUTG)) if f.startswith("gull_")})


def stage_build():
    reset(); f = (f"{OUTG}/gull_a.webp", f"{OUTG}/gull_n.jpg", f"{OUTG}/gull_o.jpg"); mats = [material("gull_body", *f), material("gull_wing", *f, shader="foliage")]; objs = []
    for lod in (0, 1):
        mb = MB(); body(mb, lod)
        if lod == 0:
            coverts(mb, 0); wing_feathers(mb); tail(mb)
        else:
            far_wing(mb)
        o = mb.to_object(f"gull_LOD{lod}", mats, crease=60); smooth_feathers(o); v = verts_of(o); w = np.clip((np.abs(v[:, 0]) - 0.050) / (SPAN - 0.050), 0, 1); ao = np.clip(0.25 + 0.85 * vertex_ao(o, 32, 0.35), 0, 1); set_colors_from_vertex(o.data, np.stack([w, w * 0, ao, w * 0 + 1], 1)); objs.append(o); log(o.name, tris(o), "tris", len(o.data.vertices), "verts")
    export_glb("gull.glb", objs); save_blend("gull.blend")


GULL_VIEWS = {  # camera, target, lens
    "above": ((0.75, 0.95, -1.15), (0, 0.03, 0.0), 50), "below": ((0.55, -0.85, 0.95), (0, 0.03, 0.02), 50), "front": ((0.35, 0.10, 1.55), (0, 0.04, 0), 50), "side": ((1.25, 0.12, 0.55), (0, 0.02, 0.0), 55), "head": ((0.26, 0.10, 0.46), (0, 0.012, 0.19), 60), "tip": ((0.62, 0.42, -0.42), (0.42, 0.06, 0.02), 50), "plan": ((0, 2.0, -0.001), (0, 0, -0.02), 60)}


def stage_shot(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "800x450").split("x")))):
    lod = os.environ.get("LODN", "0")
    for v in views:
        reset(); load_glb(os.path.join(MODELS, "gull.glb"), lambda n: n == f"gull_LOD{lod}"); ignore_vertex_colour(); light(sun_az=float(os.environ.get("SUN", "-48")), ground=False)
        m = next((m for m in bpy.data.materials if m.name.startswith("gull_wing")), None)
        if m is not None:                                               # thin feathers: some light comes through, as the engine's foliage model does
            nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); o = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); t = nt.nodes.new("ShaderNodeBsdfTranslucent"); mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = 0.35; nt.links.new(base_texture(nt).outputs["Color"], t.inputs["Color"]); nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(t.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs["Surface"])
            for l in list(b.inputs["Metallic"].links):
                nt.links.remove(l)
            b.inputs["Metallic"].default_value = 0
        c, l, f = GULL_VIEWS[v]; shot(f"{WORK}/gull_{v}{'_lod' + lod if lod != '0' else ''}{'_wb' if engine != 'CYCLES' else ''}{os.environ.get('TAG', '')}.png", c, l, f, res, engine=engine)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("tex", "all"):
        stage_tex()
    if cmd in ("build", "all"):
        stage_build()
    if cmd in ("shot", "shape"):
        stage_shot(sys.argv[2:] or list(GULL_VIEWS), "CYCLES" if cmd == "shot" else "BLENDER_WORKBENCH")
