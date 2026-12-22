"""Duskline road furniture: public/assets/models/props.glb

    export DK_WORK=... DK_LOCKS=...
    tools/heavy.sh /opt/blenv/bin/python art/blender/props.py mesh [name ...]   # workbench shape sheets
    tools/heavy.sh /opt/blenv/bin/python art/blender/props.py ao                # occlusion for both atlases
    tools/heavy.sh /opt/blenv/bin/python art/blender/props.py paint a|b         # atlas A (signs, paint, plastics) / B (wood, steel, straw, stone)
    tools/heavy.sh /opt/blenv/bin/python art/blender/props.py export            # props.glb + props.blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/props.py look <group>      # golden-hour previews

Two shared 2048 atlases.  Every distinct surface is a "master" with its own island; props are assembled from (possibly
mirrored) copies, so left and right signs, posts, insulators and bolts cost no extra texture.  "Derived" pieces are built
with the same metre coordinates as a master and borrow its texels (upper half of the pole, sign backs, far detail levels).
Blender frame: Z up, front = -Y (glTF +Z).  The guard rail runs along Y, everything else spreads along X.
"""
from __future__ import annotations
import os, sys, math, time, itertools
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board as B
from board import *            # noqa: F401,F403   the hard-surface kit
from mathutils.geometry import delaunay_2d_cdt

SIZE = 2048
IN = 0.0254

# surface recipes; the first list lives in atlas A, the second in atlas B ----------------------------------------------
PART_A = """FACE_TURN FACE_HAIRPIN FACE_WINDING FACE_GRADE FACE_SPEED FACE_CHEV PLQ_15 PLQ_20 PLQ_8 PLQ_NEXT ALU_BACK ALU_RIM STICKER
CONE_BODY CONE_BASE DELIN MAIL_BODY MAIL_DOOR MAIL_FLAG CAN CAN_IN BAGPL XF_CAN XF_LID XF_FIT PORC_GREY SIGN_FACE CABLE BUFFER OBJMARK""".split()
PART_B = """POLE_W ARM_W TIMBER BLOCK_W FENCE_W RAIL_F RAIL_B IPOST TUBE BOLT_G BRACE STEP TPOST WIRE CONDUIT TAG PORC_BROWN HAY_SIDE HAY_TOP HAY_BLADE
TWINE ROCK_S RREF""".split()
P_ = {n: 100 + i for i, n in enumerate(PART_A + PART_B)}
globals().update(P_)
IN_A = {P_[n] for n in PART_A}


# =====================================================================================================================
#  builders
# =====================================================================================================================
def planar(o, ang=0.0, back=False):
    """UV in metres = (x, z) of the mesh seen from the front, or (-x, z) seen from the back, turned by `ang` degrees"""
    vi, ls, lt, co = B._loops(o.data); p = co[vi].astype(np.float64); u = -p[:, 0] if back else p[:, 0]; v = p[:, 2]; a = math.radians(ang)
    set_uv(o, np.stack([u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)], 1)); return o


def patch(name, w, h, part, back=False):
    """flat swatch that thin tubes, straws and rims borrow their texels from"""
    s = -1 if back else 1
    o = obj_from(name, [(-s * w / 2, 0, -h / 2), (s * w / 2, 0, -h / 2), (s * w / 2, 0, h / 2), (-s * w / 2, 0, h / 2)], [(0, 1, 2, 3)], part)
    return planar(o, 0, back)


PATCH = {"p_rim": (0.03, 0.03, "ALU_RIM"), "p_cable": (0.04, 0.16, "CABLE"), "p_wire": (0.03, 0.20, "WIRE"), "p_twine": (0.03, 0.20, "TWINE"), "p_step": (0.055, 0.16, "STEP"),
         "p_blade": (0.12, 0.12, "HAY_BLADE"), "p_conduit": (0.06, 0.60, "CONDUIT"), "p_tpost": (0.10, 0.75, "TPOST")}


def sheet(name, outline, part, thick=0.0025, inner=3, warp=None):
    """flat sheet of metal in the XZ plane, front = -Y at y = 0, pushed towards the viewer by warp(x, z).  Returns front, back, rim"""
    out = np.asarray(outline, float); n = len(out); lo, hi = out.min(0), out.max(0); pts = [Vector(p) for p in out]
    if inner:
        for x, z in itertools.product(np.linspace(lo[0], hi[0], inner + 2)[1:-1], np.linspace(lo[1], hi[1], inner + 2)[1:-1]):
            if _poly_sd(out, x, z) < -0.07 * (hi - lo).max(): pts.append(Vector((x, z)))
    v2, _, tr, *_ = delaunay_2d_cdt(pts, [(i, (i + 1) % n) for i in range(n)], [], 1, 1e-6); v2 = [(v.x, v.y) for v in v2]
    w = warp or (lambda x, z: 0.0); V = [(x, -w(x, z), z) for x, z in v2]; F = []
    for t in tr:
        a, b, c = (np.array(v2[i]) for i in t[:3]); F.append(tuple(t) if (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0] > 0 else tuple(reversed(t)))
    f = obj_from(name, V, F, part); Vb = [(x, y + thick, z) for x, y, z in V]; b = obj_from(name + "_b", Vb, [tuple(reversed(t)) for t in F], ALU_BACK)
    r = obj_from(name + "_r", [V[i] for i in range(n)] + [Vb[i] for i in range(n)], [((i + 1) % n, i, n + i, n + (i + 1) % n) for i in range(n)], ALU_RIM, smooth=False,
                 uvs=[c for i in range(n) for c in ((0.012, -0.012), (-0.012, -0.012), (-0.012, 0.012), (0.012, 0.012))])
    return f, b, r


def _poly_sd(P, x, z):
    d = 1e9; c = False; n = len(P); j = n - 1
    for i in range(n):
        a, b = P[i], P[j]; e = b - a; t = np.clip(((x - a[0]) * e[0] + (z - a[1]) * e[1]) / (e @ e + 1e-18), 0, 1)
        d = min(d, math.hypot(x - a[0] - t * e[0], z - a[1] - t * e[1]))
        if (a[1] > z) != (b[1] > z) and x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]: c = not c
        j = i
    return -d if c else d


def rrect_xz(w, h, r, seg=4, mids=1):
    """rounded rectangle outline with extra points on the straight sides so it can bend"""
    p = rounded_rect(w, h, r, seg); out = []
    for i in range(len(p)):
        a, b = np.array(p[i]), np.array(p[(i + 1) % len(p)]); out.append(tuple(a)); L = np.linalg.norm(b - a)
        if L > r * 1.2:
            for k in range(1, mids + 1): out.append(tuple(a + (b - a) * k / (mids + 1)))
    return out


def rot45(pts):
    c = math.sqrt(0.5); return [(c * (x - z), c * (x + z)) for x, z in pts]


def bend(ax=0.0, corner=None, amt=0.0, r=0.2, tw=0.0):
    """positive = towards the viewer; stays zero along the post"""
    def w(x, z):
        v = ax * x * x + tw * x * z
        if corner is not None:
            d = max(0.0, 1 - math.hypot(x - corner[0], z - corner[1]) / r); v += amt * d * d * (3 - 2 * d)
        return v
    return w


DIA = 30 * IN; HC = DIA * math.sqrt(0.5) - 0.048 * (math.sqrt(2) - 1)                 # diamond side, half diagonal after rounding
SIGN = {   # outline, warp, unwrap angle
    "turn": (rot45(rrect_xz(DIA, DIA, 0.048, 4, 3)), bend(0.050, (0.49, 0.0), 0.024, 0.26), -45), "hairpin": (rot45(rrect_xz(DIA, DIA, 0.048, 4, 3)), bend(-0.040, (-0.47, 0.0), 0.030, 0.24), -45),
    "winding": (rot45(rrect_xz(DIA, DIA, 0.048, 4, 3)), bend(0.055, (-0.48, 0.0), 0.036, 0.30), -45), "grade": (rot45(rrect_xz(DIA, DIA, 0.048, 4, 3)), bend(0.030, (0.0, -0.49), 0.012, 0.20), -45),
    "speed": (rrect_xz(24 * IN, 30 * IN, 0.038, 4, 3), bend(-0.05, (0.29, -0.37), 0.022, 0.22), 0), "chev": (rrect_xz(18 * IN, 24 * IN, 0.038, 4, 2), bend(0.07, (-0.21, 0.29), 0.018, 0.20), 0),
    "plq_15": (rrect_xz(18 * IN, 18 * IN, 0.030, 3, 1), bend(0.05), 0), "plq_20": (rrect_xz(18 * IN, 18 * IN, 0.030, 3, 1), bend(-0.06), 0),
    "plq_8": (rrect_xz(24 * IN, 12 * IN, 0.030, 3, 1), bend(0.04), 0), "plq_next": (rrect_xz(24 * IN, 18 * IN, 0.030, 3, 1), bend(0.05, (0.28, 0.2), 0.012, 0.15), 0)}
SIGN_PART = {"turn": "FACE_TURN", "hairpin": "FACE_HAIRPIN", "winding": "FACE_WINDING", "grade": "FACE_GRADE", "speed": "FACE_SPEED", "chev": "FACE_CHEV", "plq_15": "PLQ_15", "plq_20": "PLQ_20", "plq_8": "PLQ_8", "plq_next": "PLQ_NEXT"}
STICKERS = [(0.090, 0.090, 0.0449), (0.150, 0.050, 0.006), (0.110, 0.075, 0.008), (0.130, 0.045, 0.022), (0.075, 0.100, 0.006), (0.120, 0.040, 0.004)]
POST_W = 2 * IN


def tube_post(name, z0, z1, side=POST_W, segs=1, cap=True, corner=True):
    """square perforated steel tube, corners eased.  UV: u = the four faces side by side, v = height"""
    r = 0.0045; s = side / 2; ring = []
    if corner:
        for cx, cy, a0 in ((s - r, -s + r, -90), (s - r, s - r, 0), (-s + r, s - r, 90), (-s + r, -s + r, 180)):
            for a in (0, 90):
                t = math.radians(a0 + a); ring.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        ring = ring[-1:] + ring[:-1]                                   # front face first
    else:
        ring = [(-s, -s), (s, -s), (s, s), (-s, s)]
    n = len(ring); acc = [0.0]
    for i in range(n): acc.append(acc[-1] + math.dist(ring[i], ring[(i + 1) % n]))
    k_ = POST_W * 4 * 0.965 / acc[-1]; acc = [a * k_ for a in acc]      # all posts share one strip
    zs = np.linspace(z0, z1, segs + 1); V = [(x, y, z) for z in zs for x, y in ring]; F, U = [], []
    for k in range(segs):
        for i in range(n):
            j = (i + 1) % n; F.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i)); U += [(acc[i], zs[k]), (acc[i + 1], zs[k]), (acc[i + 1], zs[k + 1]), (acc[i], zs[k + 1])]
    if cap:
        F.append(tuple(segs * n + i for i in range(n))); U += [(0.03 + 0.012 * math.cos(6.283 * i / n), z1 - 0.02 + 0.006 * math.sin(6.283 * i / n)) for i in range(n)]
    return obj_from(name, V, F, TUBE, uvs=U)


def bolt_head(name="bolt", segs=8, r=0.0100, h=0.0075, washer=0.018):
    """button-head bolt on a washer, axis -Y, sits on y = 0"""
    return xf(lathe_uv(name, [(washer, 0.0), (washer * 0.95, 0.0024), (r, 0.0030), (r * 0.80, h), (0, h + 0.0012)], segs, "Z", part=BOLT_G), R("X", 90))


def hex_nut(name="nut", r=0.0115, h=0.010):
    a = lathe_uv(name, [(r, 0), (r, h * 0.85), (r * 0.8, h)], 6, "Z", part=BOLT_G); b = lathe_uv("stud", [(r * 0.62, h * 0.9), (r * 0.58, h + 0.010), (0, h + 0.011)], 6, "Z", part=BOLT_G)
    return xf(merge([a, b], name), R("X", -90))


def tube(name, pts, r, segs, key, taper=(False, False), radii=None):
    """round tube along a polyline, unwrapped onto a swatch"""
    pts = [Vector(p) for p in pts]; rad = list(radii) if radii is not None else [r] * len(pts)
    if taper[0]: pts, rad = [pts[0]] + pts, [rad[0] * 0.12] + rad
    if taper[1]: pts, rad = pts + [pts[-1]], rad + [rad[-1] * 0.12]
    n = len(pts); tg = []
    for i in range(n):
        d = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]; tg.append(d.normalized())
    u = tg[0].orthogonal().normalized(); V = []; acc = [0.0]
    for i in range(n):
        if i: u = tg[i - 1].rotation_difference(tg[i]) @ u; acc.append(acc[-1] + max((pts[i] - pts[i - 1]).length, 0.2 * r))
        w = tg[i].cross(u); V += [pts[i] + (u * math.cos(2 * math.pi * k / segs) + w * math.sin(2 * math.pi * k / segs)) * rad[i] for k in range(segs)]
    W, H, part = PATCH[key]; F, U = [], []; W *= 0.94; H *= 0.94
    for i in range(n - 1):
        for k in range(segs):
            k2 = (k + 1) % segs; F.append((i * segs + k, i * segs + k2, (i + 1) * segs + k2, (i + 1) * segs + k))
            U += [((a / segs - 0.5) * W, (acc[b] / acc[-1] - 0.5) * H) for a, b in ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))]
    return obj_from(name, V, F, P_[part], uvs=U)


def displace(o, fn):
    """fn(co (n,3), normals) -> new co"""
    co = verts_of(o).astype(np.float64); o.data.update(); set_verts(o, fn(co, normals_of(o).astype(np.float64))); return o


# ---------------------------------------------------------------- guard rail
RAIL_H = 0.600                                                    # height of the beam centre
RAIL_X = 0.0405                                                   # back of the valley
_half = [(0, 0), (19, 0), (29, 4), (36, 13), (62, 66), (69, 76), (79, 81), (115, 81), (125, 77), (132, 67), (149, 26), (156, 17)]
WB = [(-z * MM, d * MM) for z, d in reversed(_half[1:])] + [(z * MM, d * MM) for z, d in _half]    # bottom -> top: (z, depth towards traffic)
_low = [(0, 0), (26, 2), (66, 72), (80, 81), (114, 81), (130, 72), (156, 17)]
WB_LOW = [(-z * MM, d * MM) for z, d in reversed(_low[1:])] + [(z * MM, d * MM) for z, d in _low]


def _acc(prof):
    a = [0.0]
    for i in range(1, len(prof)): a.append(a[-1] + math.dist(prof[i], prof[i - 1]))
    return a


def _rail_dent(y, z):
    """gentle knocks that die out at both ends so segments still meet"""
    e = np.sin(np.pi * np.clip((y + 2) / 4, 0, 1)) ** 2
    d = 0.016 * np.exp(-((y - 0.35) / 0.33) ** 2 - ((z - 0.095) / 0.06) ** 2) + 0.011 * np.exp(-((y + 0.95) / 0.22) ** 2 - ((z + 0.10) / 0.05) ** 2)
    return (d + 0.005 * np.sin(y * 3.7 + 1.0) * np.exp(-(z / 0.2) ** 2) + 0.003 * np.sin(y * 9.1)) * e


def rail_skin(name, side, prof=WB, y0=2.0, y1=-2.0, rows=10):
    """one side of the beam.  UV: u = developed profile, v = distance along the road; the back folds at mid length"""
    ys = np.linspace(y0, y1, rows + 1); m = len(prof); acc = np.array(_acc(prof)) * (_acc(WB)[-1] / _acc(prof)[-1]); V, F, U = [], [], []; back = side == "back"
    for y in ys:
        for z, d in prof: V.append((RAIL_X - d + float(_rail_dent(y, z)) + (0.0028 if back else 0.0), y, RAIL_H + z))
    vv = [2.0 - y for y in ys]
    if back: vv = [v if v <= 2.0 + 1e-6 else 4.0 - v for v in vv]
    for i in range(rows):
        for j in range(m - 1):
            q = (i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1); uq = [(acc[j], vv[i]), (acc[j], vv[i + 1]), (acc[j + 1], vv[i + 1]), (acc[j + 1], vv[i])]
            if back: q, uq = q[::-1], uq[::-1]
            F.append(q); U += uq
    o = obj_from(name, V, F, RAIL_B if back else RAIL_F, uvs=U)
    if (o.data.polygons[m // 2].normal.x > 0) != back: raise RuntimeError("rail winding")
    return o


def rail_lap(lap=0.30, prof=WB):
    """tail that slips behind the next segment (both sides) and the cut edge of this segment's front end"""
    m = len(prof); acc = _acc(prof); V, F, U, P = [], [], [], []
    for y, off in ((-2.0, 0.0010), (-2.0 - lap, 0.0052)):
        for z, d in prof: V.append((RAIL_X - d * 0.985 + off, y, RAIL_H + z * 0.992))
    for j in range(m - 1):
        q = (j, m + j, m + j + 1, j + 1); u = [(acc[j], 2.0), (acc[j], 2.0 - lap), (acc[j + 1], 2.0 - lap), (acc[j + 1], 2.0)]
        F += [q, q[::-1]]; U += [(a, 1.99 + b) for a, b in u] + u[::-1]; P += [RAIL_F, RAIL_B]
    b0 = len(V)
    for t in (0.0, 0.0028):
        for z, d in prof: V.append((RAIL_X - d + t, 2.0, RAIL_H + z))
    for j in range(m - 1):
        F.append((b0 + j + 1, b0 + j, b0 + m + j, b0 + m + j + 1)); U += [(acc[j + 1], 0.004), (acc[j], 0.004), (acc[j], 0.012), (acc[j + 1], 0.012)]; P.append(RAIL_F)
    return obj_from("rail_lap", V, F, np.array(P, np.int32), uvs=U, smooth=False)


def ipost(z0=-0.28, z1=0.725, low=False):
    """W150 x 13.5 post: web across the road, flanges along it.  u = way round the section, v = height"""
    hx, hy, tf, tw = 0.075, 0.050, 0.0058, 0.0046
    sec = [(-hx, -hy), (-hx, hy), (-hx + tf, hy), (-hx + tf, tw / 2), (hx - tf, tw / 2), (hx - tf, hy), (hx, hy), (hx, -hy), (hx - tf, -hy), (hx - tf, -tw / 2), (-hx + tf, -tw / 2), (-hx + tf, -hy)]
    n = len(sec); acc = _acc(sec + sec[:1]); V = [(x, y, z) for z in (z0, z1) for x, y in sec]; F, U = [], []
    for i in range(n):
        j = (i + 1) % n; F.append((j, i, n + i, n + j)); U += [(acc[i + 1], z0), (acc[i], z0), (acc[i], z1), (acc[i + 1], z1)]
    if not low:
        for c in ((0, 11, 2, 1), (3, 10, 9, 4), (5, 8, 7, 6)):
            F.append(tuple(n + i for i in c)); U += [(acc[2] * 0.2 + 0.02 * (k in (1, 2)), z1 - 0.02 + 0.008 * (k > 1)) for k in range(4)]
    o = obj_from("ipost", V, F, IPOST, uvs=U, smooth=False)
    if o.data.polygons[0].normal.x > 0: o.data.flip_normals()
    return o


def ragged_box(name, size, loc, part, bev, seed=4, amp=0.0012):
    b = box(name, size, (0, 0, 0), part, bev, 1); co = verts_of(b).astype(float); co += amp * np.stack([nz(co, 9, 2, seed + i) for i in range(3)], 1) * 2.2; set_verts(b, co); return xf(b, T(*loc))


# ---------------------------------------------------------------- utility pole: vertical-ish log, leans 0.8 degrees away so that the arm and every insulator stand in the plane y = 0
def pole_r(z):
    return 0.150 - 0.0060 * np.asarray(z, float) + 0.020 * np.exp(-np.maximum(np.asarray(z, float), 0) / 0.35)


def pole_axis(z):
    z = np.maximum(np.asarray(z, float), 0); return 0.034 * np.sin(np.pi * z / 8.85) ** 2, 0.128 * (z / 8.85) ** 1.25


def on_pole(z, deg, extra=0.0):
    """point on the log at height z; 0 = front (-Y), 90 = +X"""
    x, y = pole_axis(z); a = math.radians(deg); r = float(pole_r(z)) + extra; return Vector((float(x) + r * math.sin(a), float(y) - r * math.cos(a), z))


POLE_FOLD = 4.45; POLE_U = 0.94


def pole_trunk(name, zs, segs=16):
    V, F, U = [], [], []; vv = lambda z: z + 0.35 if z <= POLE_FOLD + 1e-6 else 2 * POLE_FOLD - z + 0.35
    ang = [2 * math.pi * k / segs for k in range(segs)]
    jag = 1 + 0.030 * nz(np.array([[math.cos(a) * 1.3, math.sin(a) * 1.3, z * 0.35] for z in zs for a in ang]), 1.0, 2, 5).reshape(len(zs), segs)
    for i, z in enumerate(zs):
        ax, ay = pole_axis(z)
        for k, a in enumerate(ang): V.append((float(ax) + float(pole_r(z)) * jag[i, k] * math.sin(a), float(ay) + float(pole_r(z)) * jag[i, k] * math.cos(a), z))
    for i in range(len(zs) - 1):
        for k in range(segs):
            k2 = (k + 1) % segs; F.append((i * segs + k, (i + 1) * segs + k, (i + 1) * segs + k2, i * segs + k2))
            U += [(POLE_U * k / segs, vv(zs[i])), (POLE_U * k / segs, vv(zs[i + 1])), (POLE_U * (k + 1) / segs, vv(zs[i + 1])), (POLE_U * (k + 1) / segs, vv(zs[i]))]
    o = obj_from(name, V, F, POLE_W, uvs=U); c = o.data.polygons[2]; ax, ay = pole_axis(c.center.z)
    if c.normal.dot(c.center - Vector((float(ax), float(ay), c.center.z))) < 0: o.data.flip_normals()
    return o


def pole_cap(segs=16):
    z = 9.24; ax, ay = map(float, pole_axis(z)); r = float(pole_r(z)) * 1.004; V = [(ax + r * math.sin(2 * math.pi * k / segs), ay + r * math.cos(2 * math.pi * k / segs), z) for k in range(segs)] + [(ax, ay, z + 0.024)]
    o = obj_from("pole_cap", V, [((k + 1) % segs, k, segs) for k in range(segs)], ARM_W)
    if o.data.polygons[0].normal.z < 0: o.data.flip_normals()
    set_uv(o, verts_of(o)[B._loops(o.data)[0]][:, :2] - (ax, ay)); return o


def insulator(segs=14, part=None, prof=None):
    """pin-type porcelain, 0.16 tall, top at z = 0"""
    prof = prof or [(0.018, -0.118), (0.052, -0.125), (0.066, -0.160), (0.0735, -0.158), (0.076, -0.146), (0.064, -0.112), (0.044, -0.098), (0.046, -0.088), (0.056, -0.080), (0.055, -0.069), (0.040, -0.052),
                    (0.031, -0.046), (0.028, -0.034), (0.031, -0.023), (0.036, -0.014), (0.029, -0.003), (0.0, 0.0)]
    return lathe_uv("insulator", prof, segs, "Z", part=part or PORC_BROWN)


def brace(x1, z0, z1, y):
    """flat steel strap from the pole (x=0, z0) to the arm (x1, z1)"""
    a, b = Vector((0.0, y, z0)), Vector((x1, y, z1)); d = (b - a).normalized(); n = Vector((0, 1, 0)).cross(d).normalized() * 0.018; t = 0.004
    V = [a - n - d * 0.03, a + n - d * 0.03, b + n + d * 0.03, b - n + d * 0.03]; V = V + [v + Vector((0, t, 0)) for v in V]
    o = obj_from("brace", V, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], BRACE, smooth=False); return fix_normals(o)


def transformer():
    """25 kVA pole-top can: axis at the origin, bottom at z = 0, hanger towards +Y at y = 0.278"""
    d = {}
    d["xf_can"] = lathe_uv("xf_can", [(0.0, 0.0), (0.205, 0.0), (0.222, 0.012), (0.222, 0.080), (0.2265, 0.086), (0.2265, 0.094), (0.222, 0.100), (0.222, 0.700), (0.232, 0.706), (0.232, 0.728), (0.222, 0.734)], 24, "Z", part=XF_CAN)
    d["xf_lid"] = lathe_uv("xf_lid", [(0.236, 0.734), (0.238, 0.752), (0.226, 0.770), (0.120, 0.800), (0.0, 0.806)], 24, "Z", part=XF_LID)
    f = [box("h1", (0.150, 0.062, 0.050), (0, 0.247, 0.600), XF_FIT, 0.004), box("h2", (0.150, 0.062, 0.050), (0, 0.247, 0.170), XF_FIT, 0.004)]
    for sx in (-1, 1): f.append(box("lug", (0.020, 0.052, 0.075), (sx * 0.236, 0, 0.640), XF_FIT, 0.004))
    d["xf_fit"] = smart_metric_uv(finish_normals(merge(f, "xf_fit"), 40), 50)
    d["xf_lv"] = xf(lathe_uv("xf_lv", [(0.030, 0), (0.030, 0.020), (0.018, 0.026), (0.018, 0.058), (0, 0.058)], 10, "Z", part=XF_FIT), R("X", 90))
    d["xf_bush"] = lathe_uv("xf_bush", [(0.030, 0.0), (0.046, 0.012), (0.034, 0.030), (0.045, 0.046), (0.032, 0.066), (0.043, 0.082), (0.030, 0.102), (0.039, 0.118), (0.025, 0.140), (0.018, 0.168), (0, 0.170)], 14, "Z", part=PORC_GREY)
    # fuse cut-out: porcelain bracket with the drop-out tube in front
    a = lathe_uv("fc_a", [(0.0, 0), (0.030, 0.0), (0.045, 0.020), (0.026, 0.040), (0.043, 0.062), (0.026, 0.085), (0.026, 0.125), (0.043, 0.148), (0.026, 0.170), (0.040, 0.190), (0.028, 0.210), (0.0, 0.212)], 12, "Z", part=PORC_GREY)
    t = xf(lathe_uv("fc_t", [(0, 0), (0.013, 0), (0.013, 0.250), (0, 0.250)], 8, "Z", part=XF_FIT), T(0, -0.085, -0.020) @ R("X", -6))
    bs = [smart_metric_uv(finish_normals(box(n_, s_, l_, XF_FIT, 0.002), 40), 50) for n_, s_, l_ in (("b1", (0.024, 0.100, 0.018), (0, -0.045, 0.205)), ("b2", (0.024, 0.090, 0.018), (0, -0.040, -0.006)), ("b3", (0.040, 0.060, 0.030), (0, 0.035, 0.105)))]
    d["fuse"] = merge([a, t] + bs, "fuse"); return d


# ---------------------------------------------------------------- small roadside things
def cone_mesh():
    body = lathe_uv("cone_body", [(0.150, 0.030), (0.147, 0.044), (0.134, 0.050), (0.110, 0.211), (0.086, 0.372), (0.0405, 0.676), (0.0370, 0.690), (0.0300, 0.6915), (0.0270, 0.640)], 22, "Z", part=CONE_BODY)
    def dent(co, n):
        a = np.arctan2(co[:, 1], co[:, 0]); z = co[:, 2]
        k = 0.016 * np.exp(-((z - 0.33) / 0.12) ** 2) * np.clip(np.cos(a - 2.2), 0, 1) ** 3 + 0.007 * np.exp(-((z - 0.60) / 0.07) ** 2) * np.clip(np.cos(a + 0.6), 0, 1) ** 2
        r = np.hypot(co[:, 0], co[:, 1]); co = co.copy(); co[:, :2] *= ((r - k) / np.maximum(r, 1e-6))[:, None]; co[:, 0] += 0.014 * np.clip(z / 0.7, 0, 1) ** 2; return co
    displace(body, dent)
    out = rrect_xz(0.375, 0.375, 0.035, 3, 1); n = len(out); P = np.array(out); A = np.arctan2(P[:, 1], P[:, 0]); lift = lambda x, y: 0.006 * max(0.0, (x + y) / 0.35 - 0.55)
    rows = [(P, 0.0), (P, 0.022), (P * 0.965, 0.030), (np.stack([0.152 * np.cos(A), 0.152 * np.sin(A)], 1), 0.034)]
    V = [(x, y, z + lift(x, y)) for q, z in rows for x, y in q]; F = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(3) for i in range(n)]
    base = obj_from("cone_base", V, F, CONE_BASE)
    if base.data.polygons[-1].normal.z < 0: base.data.flip_normals()
    finish_normals(base, 40, False); smart_metric_uv(base, 50); return body, base


def delineator_mesh():
    """flexible fibreglass marker: a shallow channel that leans a little, clipped corners at the top"""
    w = 0.050; zs = [-0.10, 0.0, 0.25, 0.55, 0.85, 1.05, 1.20, 1.235]; xs = [-1, -0.5, 0, 0.5, 1]; out = []; n = len(zs)
    for side, t in (("f", 0.0), ("b", 0.0045)):
        V, F, U = [], [], []
        for z in zs:
            ww = w * (0.72 if z > 1.22 else 1.0); k = (max(z, 0) / 1.2) ** 2
            for x in xs: V.append((x * ww + 0.012 * k, -0.010 * (1 - x * x) + t + 0.030 * k, z))
        for i in range(n - 1):
            for j in range(4):
                q = (i * 5 + j, i * 5 + j + 1, (i + 1) * 5 + j + 1, (i + 1) * 5 + j); uv = [(xs[k % 5] * w * (0.72 if V[k][2] > 1.22 else 1), V[k][2]) for k in q]
                if side == "b": q, uv = q[::-1], [(0.30 - a, b) for a, b in uv[::-1]]
                F.append(q); U += uv
        out.append(obj_from("delin_" + side, V, F, DELIN, uvs=U))
    Vf = verts_of(out[0]); Vb = verts_of(out[1]); loop = [i * 5 + 4 for i in range(n)] + [(n - 1) * 5 + j for j in (3, 2, 1, 0)] + [i * 5 for i in range(n - 2, -1, -1)]; m = len(loop)
    rim = obj_from("delin_rim", [tuple(Vf[i]) for i in loop] + [tuple(Vb[i]) for i in loop], [(i, m + i, m + i + 1, i + 1) for i in range(m - 1)], DELIN, smooth=False,
                   uvs=[c for i in range(m - 1) for c in ((-0.046, 0.02 + 0.07 * i), (-0.0415, 0.02 + 0.07 * i), (-0.0415, 0.08 + 0.07 * i), (-0.046, 0.08 + 0.07 * i))])
    if rim.data.polygons[2].normal.x < 0: rim.data.flip_normals()
    return merge(out[:2], "delin"), rim


def mailbox_mesh():
    """rural box: tunnel body along Y, door towards the road (-Y), flag on +X.  Floor of the box at z = 0"""
    W2, H0, L2 = 0.083, 0.115, 0.240
    pr = [(W2, 0.0), (W2, H0 * 0.5), (W2, H0)] + [(W2 * math.cos(a), H0 + W2 * math.sin(a) * 1.10) for a in np.linspace(0, math.pi, 11)[1:-1]] + [(-W2, H0), (-W2, H0 * 0.5), (-W2, 0.0)]
    rows = [(-L2, 1.0), (-L2 + 0.012, 1.022), (-L2 + 0.024, 1.0), (-0.12, 1.0), (0.0, 1.0), (0.12, 1.0), (L2 - 0.012, 1.0), (L2, 0.985)]; V, F, U = [], [], []; m = len(pr); acc = _acc(pr)
    for y, s_ in rows: V += [(x * s_, y, (z - 0.09) * s_ + 0.09) for x, z in pr]
    for i in range(len(rows) - 1):
        for j in range(m - 1): F.append((i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j)); U += [(rows[a][0], acc[b]) for a, b in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))]
    body = obj_from("mail_body", V, F, MAIL_BODY, uvs=U)
    if body.data.polygons[m // 2].normal.z < 0: body.data.flip_normals()
    def knock(co, n):
        k = 0.012 * np.exp(-((co[:, 1] - 0.05) / 0.07) ** 2 - ((co[:, 0] + 0.06) / 0.05) ** 2 - ((co[:, 2] - 0.17) / 0.05) ** 2) + 0.006 * np.exp(-((co[:, 1] + 0.12) / 0.06) ** 2 - ((co[:, 0] - 0.08) / 0.05) ** 2 - ((co[:, 2] - 0.09) / 0.05) ** 2); return co - n * k[:, None]
    displace(body, knock); finish_normals(body, 50, False); parts = [body]
    for y, s_, nm, sg in ((-L2 - 0.004, 1.028, "mail_door", 1), (L2 - 0.002, 0.985, "mail_rear", -1)):
        q = [(x * s_, y, (z - 0.09) * s_ + 0.09) for x, z in pr]; o = obj_from(nm, q + [(0, y - 0.005 * sg, 0.10)], [(i, (i + 1) % m, m) for i in range(m)], MAIL_DOOR if sg > 0 else MAIL_BODY)
        if o.data.polygons[4].normal.y * sg > 0: o.data.flip_normals()
        parts.append(planar(o, 0, sg < 0))
        if sg > 0:
            q2 = [(x, y + 0.016, z) for x, y, z in q]; r = obj_from("mail_lip", q + q2, [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], MAIL_DOOR, uvs=[c for i in range(m - 1) for c in ((acc[i], 0.5), (acc[i + 1], 0.5), (acc[i + 1], 0.516), (acc[i], 0.516))])
            if r.data.polygons[m // 2].normal.z < 0: r.data.flip_normals()
            parts.append(r)
    ex = [box("mail_latch", (0.030, 0.014, 0.016), (0, -L2 - 0.010, H0 + W2 * 1.1 + 0.004), MAIL_DOOR, 0.003), box("mail_pull", (0.046, 0.012, 0.012), (0, -L2 - 0.013, 0.125), MAIL_DOOR, 0.002)]
    parts.append(smart_metric_uv(finish_normals(merge(ex, "mail_ex"), 40), 50)); box_ = merge(parts, "mail_box")
    fl = merge([box("flag_arm", (0.004, 0.018, 0.165), (0.090, -0.110, 0.165), MAIL_FLAG), box("flag", (0.004, 0.100, 0.055), (0.090, -0.066, 0.232), MAIL_FLAG), xf(lathe("flag_piv", [(0.012, 0), (0.012, 0.010), (0, 0.012)], 8, "X", part=MAIL_FLAG), T(0.084, -0.110, 0.092))], "mail_flag")
    smart_metric_uv(finish_normals(fl, 40, False), 50); return box_, fl


def can_mesh():
    """55-gallon drum, rolled hoops, knocked about; liner folded over the rim"""
    r = 0.292; prof = [(0.272, 0.004), (0.283, 0.000), (0.297, 0.004), (0.297, 0.016), (r, 0.022), (r, 0.268), (0.3045, 0.284), (0.3045, 0.294), (r, 0.310), (r, 0.572), (0.3045, 0.588), (0.3045, 0.598), (r, 0.614), (r, 0.850), (0.299, 0.858), (0.301, 0.868), (0.297, 0.877)]
    body = lathe_uv("can_body", prof, 30, "Z", part=CAN); rng = np.random.default_rng(2)
    dn = [(rng.uniform(0, 6.28), rng.uniform(0.08, 0.80), rng.uniform(0.06, 0.13), rng.uniform(0.010, 0.032)) for _ in range(9)]
    def dent(co, n):
        a = np.arctan2(co[:, 1], co[:, 0]); z = co[:, 2]; r_ = np.hypot(co[:, 0], co[:, 1]); k = 0.0035 * np.sin(3 * a + 1.0) * np.clip(z / 0.88, 0, 1)
        for a0, z0, s_, d_ in dn: k = k + d_ * np.exp(-((np.angle(np.exp(1j * (a - a0))) * 0.29) ** 2 + (z - z0) ** 2) / s_ ** 2)
        co = co.copy(); co[:, :2] *= ((r_ - k) / np.maximum(r_, 1e-6))[:, None]; return co
    displace(body, dent)
    bag = lathe_uv("can_bag", [(0.3075, 0.742), (0.3085, 0.790), (0.3075, 0.862), (0.301, 0.885), (0.288, 0.887), (0.279, 0.872), (0.272, 0.760), (0.262, 0.640), (0.20, 0.560), (0.0, 0.545)], 36, "Z", part=BAGPL)
    def wr(co, n):
        a = np.arctan2(co[:, 1], co[:, 0]); z = co[:, 2]; r_ = np.hypot(co[:, 0], co[:, 1]); k = nz(np.stack([np.cos(a) * 3.2, np.sin(a) * 3.2, z * 2.0], 1), 1.0, 3, 5); co = co.copy()
        skirt = np.clip((0.862 - z) / 0.10, 0, 1) * (r_ > 0.295); co[:, :2] *= (1 + 0.028 * np.clip(k + 0.35, 0, 1) * skirt + 0.010 * skirt + np.where((r_ < 0.285) & (r_ > 0.05), 0.10 * k, 0))[:, None]
        co[:, 2] += skirt * (0.075 * nz(np.stack([np.cos(a) * 1.4, np.sin(a) * 1.4, a * 0], 1), 1.0, 2, 9)) + np.where(r_ < 0.24, 0.05 * k, 0); return co
    displace(bag, wr); return body, bag


# ---------------------------------------------------------------- timber, wire, straw, stone
def fence_post(segs=10, zs=(-0.35, 0.0, 0.35, 0.75, 1.10, 1.30, 1.322)):
    """split post, 1.32 m out of the ground.  u = way round, v = height"""
    V, F, U = [], [], []; W = 0.40
    for i, z in enumerate(zs):
        r = (0.066 - 0.007 * z) * (0.88 if z > 1.31 else 1)
        for k in range(segs):
            a = 2 * math.pi * k / segs; q = r * (1 + 0.11 * math.sin(3 * a + 0.8) * math.cos(a * 2) + 0.05 * math.sin(5 * a + z * 1.3)); top = 0.022 * math.cos(a + 0.8) if z > 1.2 else 0; V.append((q * math.cos(a) + 0.018 * z, q * math.sin(a) - 0.010 * z, z + top))
    for i in range(len(zs) - 1):
        for k in range(segs):
            k2 = (k + 1) % segs; F.append((i * segs + k, i * segs + k2, (i + 1) * segs + k2, (i + 1) * segs + k)); U += [(W * a / segs, zs[b]) for a, b in ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))]
    n = (len(zs) - 1) * segs; F.append(tuple(n + k for k in range(segs))); U += [(0.50 + 0.06 * math.cos(2 * math.pi * k / segs), 0.06 * math.sin(2 * math.pi * k / segs)) for k in range(segs)]
    return obj_from("fence_post", V, F, FENCE_W, uvs=U)


FENCE_WIRES = [0.32, 0.57, 0.83, 1.09]; FENCE_SAG = (0.020, 0.034, 0.016, 0.028)


def fence_wires(low=False):
    """four sagging strands on the front of the posts, barbs every 16 cm"""
    objs = []; rng = np.random.default_rng(3)
    for k, z in enumerate(FENCE_WIRES):
        n = 2 if low else 6; at = lambda t: (-1.5 + 3 * t, -0.064 + 0.004 * math.sin(3 * t + k), z - 4 * FENCE_SAG[k] * t * (1 - t)); pts = [at(i / n) for i in range(n + 1)]
        if low:                                                        # flat ribbons, front and back
            V = [(x, y, zz + s_ * 0.0032) for x, y, zz in pts for s_ in (-1, 1)]; F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)]; F += [f[::-1] for f in F]
            objs.append(obj_from("wire_low", V, F, WIRE, uvs=[(0.01 * (v % 2) - 0.005, 0.08 * ((v // 2) / n) - 0.04) for f in F for v in f], smooth=False)); continue
        objs.append(tube("wire", pts, 0.0021, 3, "p_wire")); V, F = [], []
        for i in range(18):
            t = (i + 0.5 + rng.uniform(-0.12, 0.12)) / 18; x, y, zz = at(t); a = rng.uniform(0, math.pi)
            for da in (0, math.pi / 2):
                c, s_ = math.cos(a + da) * 0.0135, math.sin(a + da) * 0.0135; b = len(V)
                V += [(x - 0.004, y - c, zz - s_), (x + 0.0032, y, zz + 0.0008), (x + 0.004, y + c, zz + s_), (x - 0.0032, y, zz - 0.0008)]; F += [(b, b + 1, b + 2, b + 3), (b + 3, b + 2, b + 1, b)]
        objs.append(obj_from("barbs", V, F, WIRE, uvs=[c for f in F for c in ((-0.01, -0.05), (0.01, -0.05), (0.01, 0.05), (-0.01, 0.05))], smooth=False))
    return merge(objs, "fence_wire")


def t_post():
    """steel T section that hides inside the timber post of the next panel"""
    sec = [(-0.018, 0.017), (-0.018, -0.017), (-0.0145, -0.017), (-0.0145, -0.002), (0.018, -0.002), (0.018, 0.002), (-0.0145, 0.002), (-0.0145, 0.017)]; n = len(sec); acc = _acc(sec + sec[:1]); z0, z1 = -0.3, 1.20; H = 0.70
    V = [(x, y, z) for z in (z0, z1) for x, y in sec]; F, U = [], []
    for i in range(n):
        j = (i + 1) % n; F.append((j, i, n + i, n + j)); U += [(acc[i + 1] / acc[-1] * 0.094 - 0.047, -H / 2), (acc[i] / acc[-1] * 0.094 - 0.047, -H / 2), (acc[i] / acc[-1] * 0.094 - 0.047, H / 2), (acc[i + 1] / acc[-1] * 0.094 - 0.047, H / 2)]
    o = obj_from("t_post", V, F, TPOST, uvs=U, smooth=False)
    if o.data.polygons[0].normal.x > 0: o.data.flip_normals()
    return o


def hay_mesh():
    """two-string bale lying flat: 1.04 (x) x 0.47 (y) x 0.40 (z)"""
    L, W, H = 1.04, 0.47, 0.40; nx, ny, nzz = 14, 7, 6; bm = bmesh.new()
    def face(fn, a, b):
        g = [[bm.verts.new(fn(i / a, j / b)) for j in range(b + 1)] for i in range(a + 1)]
        for i in range(a):
            for j in range(b): bm.faces.new((g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1]))
    face(lambda u, v: ((u - .5) * L, (v - .5) * W, H), nx, ny); face(lambda u, v: ((.5 - u) * L, (v - .5) * W, 0), 3, 2)
    face(lambda u, v: ((u - .5) * L, -.5 * W, v * H), nx, nzz); face(lambda u, v: ((.5 - u) * L, .5 * W, v * H), nx, nzz)
    face(lambda u, v: (.5 * L, (u - .5) * W, v * H), ny, nzz); face(lambda u, v: (-.5 * L, (.5 - u) * W, v * H), ny, nzz)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); o = bm_obj("hay", bm, HAY_SIDE); smart_metric_uv(o, 40)
    def shape(co, n):
        c = co - (0, 0, H / 2); h = np.array([L, W, H]) / 2; q = c / h; rr = 0.055
        d = np.maximum(np.abs(c) - (h - rr), 0); ln = np.linalg.norm(d, axis=1); k = np.where(ln > 1e-9, np.minimum(rr / np.maximum(ln, 1e-9), 1), 1); c = np.sign(c) * (np.minimum(np.abs(c), h - rr) + d * k[:, None])
        c[:, 2] += np.where(co[:, 2] > H * 0.99, 0.020 * (1 - q[:, 0] ** 2) * (1 - 0.6 * np.abs(q[:, 1])), 0); c[:, 1] *= 1 + 0.035 * (1 - q[:, 0] ** 2) * (1 - q[:, 2] ** 2)
        g = np.exp(-((np.abs(co[:, 1]) - 0.125) / 0.030) ** 2); tw = g * ((np.abs(q[:, 2]) > 0.8) | (np.abs(q[:, 0]) > 0.9)); c -= np.sign(c) * (0.013 * np.clip(tw, 0, 1))[:, None] * np.array([1, 0, 1])
        c += n * (0.018 * nz(c, 7, 3, 3) + 0.011 * nz(c, 24, 2, 4))[:, None]; c[:, 2] = np.where(co[:, 2] < 0.001, 0.0, c[:, 2] + H / 2); return c
    displace(o, shape); set_part(o, np.array([HAY_TOP if abs(f.normal.z) > 0.7 else HAY_SIDE for f in o.data.polygons], np.int32)); return o


def hay_twine():
    objs = []
    for y in (-0.125, 0.125):
        pts = [(-0.522, 0.020), (-0.516, 0.200), (-0.512, 0.355), (-0.470, 0.398), (-0.22, 0.410), (0.02, 0.414), (0.25, 0.409), (0.470, 0.397), (0.512, 0.355), (0.517, 0.200), (0.524, 0.020)]
        objs.append(tube("twine", [(x, y + 0.004 * math.sin(x * 9), z) for x, z in pts], 0.0040, 4, "p_twine"))
    return merge(objs, "hay_twine")


def hay_blades(o, n=230, seed=6, wide=1.0, two=True):
    """loose stems on the surface and along the edges: bent strips, both windings"""
    rng = np.random.default_rng(seed); me = o.data; me.calc_loop_triangles(); co = verts_of(o); t = np.array([tuple(x.vertices) for x in me.loop_triangles]); nr_ = np.array([tuple(x.normal) for x in me.loop_triangles])
    c = co[t].mean(1); area = np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1); q = np.abs((c - (0, 0, 0.2)) / (0.52, 0.235, 0.20)); edge = np.sort(q, 1)[:, 1]
    w = area * (0.15 + 3.0 * np.clip((edge - 0.72) / 0.28, 0, 1)) * (c[:, 2] > 0.015); w /= w.sum(); V, F, U = [], [], []
    for i in rng.choice(len(t), n, p=w):
        a, b = rng.random(2); a, b = (a, b) if a + b < 1 else (1 - a, 1 - b); p = co[t[i, 0]] * (1 - a - b) + co[t[i, 1]] * a + co[t[i, 2]] * b; nn = nr_[i]
        d = rng.normal(size=3); d -= nn * (d @ nn); d /= np.linalg.norm(d); d = d + nn * rng.uniform(0.05, 0.65); d /= np.linalg.norm(d); L = rng.uniform(0.045, 0.14); s_ = np.cross(d, nn); s_ /= np.linalg.norm(s_) + 1e-9; w_ = rng.uniform(0.0016, 0.0032) * wide
        a0 = p - nn * 0.004; mid = a0 + d * L * 0.55; end = mid + (d - nn * rng.uniform(0, 0.8) + (0, 0, -0.25)) * L * 0.40; b0 = len(V); V += [a0 - s_ * w_, a0 + s_ * w_, mid + s_ * w_, mid - s_ * w_, end]
        u0 = rng.uniform(-0.054, 0.046); u = [(u0, -0.054), (u0 + 0.008, -0.054), (u0 + 0.008, 0.01), (u0, 0.01), (u0 + 0.004, 0.054)]
        F += [(b0, b0 + 1, b0 + 2, b0 + 3), (b0 + 3, b0 + 2, b0 + 4), (b0 + 3, b0 + 2, b0 + 1, b0), (b0 + 4, b0 + 2, b0 + 3)]; U += [u[0], u[1], u[2], u[3], u[3], u[2], u[4], u[3], u[2], u[1], u[0], u[4], u[2], u[3]]
    return obj_from("hay_blades", V, F, HAY_BLADE, uvs=np.array(U), smooth=False)


def boulder(seed=21, size=(1.0, 0.78, 0.66), tris_=600):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1.0); hi = bpy.context.object; hi.name = "boulder_hi"; rng = np.random.default_rng(seed); n = verts_of(hi).astype(float); q = n.copy()
    for _ in range(16):
        d = rng.normal(size=3); d[2] = abs(d[2]) * 0.8; d /= np.linalg.norm(d); h = rng.uniform(0.60, 0.90); q -= np.maximum(q @ d - h, 0)[:, None] * d * 0.92
    q += n * (0.10 * nz(q, 1.3, 4, seed) + 0.035 * nz(q, 5, 4, seed + 1) - 0.06 * np.clip(0.4 - nr(q, 1.6, 3, seed + 2), 0, 1))[:, None]; set_verts(hi, q * np.array(size) * 0.5); hi.data.shade_smooth()
    lo = dk.lod(hi, "boulder", tris_ / tris(hi)); bpy.data.objects.remove(hi, do_unlink=True); bpy.context.view_layer.update(); set_part(lo, ROCK_S); smart_metric_uv(lo, 62); return lo


PLANKS = [0.285, 0.265, 0.250]; PLANK_Z = 0.60; PLANK_L = 2.10; SIGN_BOLT = 0.925


def park_planks():
    """three planks, bottom to top, between two posts"""
    out = []; z = PLANK_Z
    for i, h in enumerate(PLANKS):
        b = box(f"plank_{i}", (PLANK_L - 0.02 * (i == 1), 0.062, h - 0.008), (0, 0, 0), SIGN_FACE, 0.008, 1); co = verts_of(b).astype(float) + (0.006 * (i - 1), 0, z + h / 2)
        # a few cuts along the length so the plank can bow
        me = b.data; bm = bmesh.new(); set_verts(b, co); bm.from_mesh(me)
        for x in (-0.7, -0.35, 0.0, 0.35, 0.7): bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(x, 0, 0), plane_no=(1, 0, 0))
        bm.to_mesh(me); bm.free(); co = verts_of(b).astype(float); co[:, 1] += 0.007 * np.sin(co[:, 0] * 1.9 + co[:, 2] * 3); co[:, 2] += 0.004 * np.sin(co[:, 0] * 2.1 + 1); set_verts(b, co); out.append(b); z += h
    return out


def end_terminal(low=False):
    """energy-absorbing end: feeder chute over the rail, neck and impact plate.  z = 0 of the prop is the end of the last segment, it runs to glTF +Z (-Y).
    Symmetric front to back, so turned by 180 degrees it also closes the other end of a run"""
    zc = RAIL_H; py = -0.62; P = []
    if low:
        P = [box("chute", (0.176, 0.71, 0.345), (0, -0.205, zc), BUFFER), loft("neck", [[(x * 0.072, -0.555, zc + z * 0.165) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(x * 0.150, py + 0.012, zc + z * 0.225) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]], BUFFER, cap=(False, False)),
             box("plate", (0.380, 0.080, 0.520), (0, py + 0.0405, zc), BUFFER), box("sleeve", (0.172, 0.172, 0.15), (0, -0.20, 0.0), BUFFER), box("strut", (0.060, 0.64, 0.060), (0, 0.22, 0.050), BUFFER)]
        return merge(P, "end_steel_l")
    P.append(box("chute", (0.150, 0.70, 0.345), (0, -0.21, zc), BUFFER, 0.006, 1))
    P.append(loft("neck", [[(x * 0.072, -0.545, zc + z * 0.165) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(x * 0.150, py + 0.012, zc + z * 0.225) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]], BUFFER, cap=(False, False)))
    P.append(box("plate", (0.380, 0.010, 0.520), (0, py + 0.006, zc), BUFFER, 0.0))
    for sx in (-1, 1): P.append(box("ret", (0.008, 0.080, 0.500), (sx * 0.186, py + 0.045, zc), BUFFER, 0.0))
    P += [box("guide", (0.028, 0.60, 0.036), (sx * 0.088, -0.20, zc + sz * 0.150), BUFFER, 0.003) for sx in (-1, 1) for sz in (-1, 1)]
    P += [box("rib", (0.176, 0.030, 0.360), (0, y, zc), BUFFER, 0.003) for y in (0.120, -0.300)]
    P += [box("sleeve", (0.172, 0.172, 0.30), (0, -0.20, -0.075), BUFFER, 0.004), box("strut", (0.060, 0.64, 0.060), (0, 0.22, 0.050), BUFFER, 0.004)]
    steel = smart_metric_uv(finish_normals(merge(P, "end_steel"), 40), 50)
    f = obj_from("end_plate", [(x * 0.188, py, zc + z * 0.258) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 1, 2, 3)], OBJMARK); planar(f)
    post = smart_metric_uv(finish_normals(ragged_box("end_post", (0.140, 0.140, 0.70), (0, -0.20, 0.10), BLOCK_W, 0.008, 7), 40), 50)
    return steel, f, post


# =====================================================================================================================
#  masters -> atlases -> geometry library -> placements
# =====================================================================================================================
DENS = {   # relative texel density; the packer finds the common scale
    "face_turn": 1.0, "face_hairpin": 1.0, "face_winding": 1.0, "face_grade": 1.0, "face_speed": 1.0, "face_chev": 0.95, "face_plq_15": 0.9, "face_plq_20": 0.9, "face_plq_8": 0.9, "face_plq_next": 0.9, "back": 0.55,
    "p_rim": 0.6, "p_cable": 0.6, "cone_body": 0.80, "cone_base": 0.55, "delin": 0.85, "delin_rim": 0.6, "mail_box": 0.90, "mail_flag": 0.8, "can_body": 0.62, "can_bag": 0.42, "xf_can": 0.52, "xf_lid": 0.45, "xf_fit": 0.5,
    "xf_lv": 0.5, "xf_bush": 0.8, "fuse": 0.7, "plank_0": 0.78, "plank_1": 0.78, "plank_2": 0.78, "end_steel": 0.42, "end_plate": 0.8,
    # ---- B
    "trunk": 0.76, "pole_cap": 0.6, "arm": 0.72, "insul": 1.0, "brace": 0.6, "tag": 1.5, "rail_front": 1.0, "rail_back": 0.82, "ipost": 0.72, "block": 0.75, "bolt": 1.7, "nut": 1.1, "rref": 1.2, "tube": 1.12,
    "mail_post": 0.78, "mail_shelf": 0.75, "mail_strut": 0.7, "sign_post": 0.66, "end_post": 0.62, "fence_post": 0.95, "p_tpost": 0.6, "p_wire": 0.8, "p_step": 0.8, "p_conduit": 0.7, "hay": 0.90, "p_blade": 1.7, "p_twine": 0.8, "boulder": 0.62}
for _i in range(6): DENS[f"sticker_{_i}"] = 1.5
UPPER = [POLE_FOLD, 5.6, 6.7, 7.7, 8.5, 9.24]; LOWER = [-0.35, 0.0, 0.22, 0.75, 1.5, 2.4, 3.4, POLE_FOLD]


def masters():
    M = {}
    for k, (o, w, ang) in SIGN.items():
        f, b, r = sheet("face_" + k, o, P_[SIGN_PART[k]], 0.0025, 1 if k.startswith("plq") else (4 if ang else 3), w); purge([b, r]); M["face_" + k] = planar(f, ang)
    M["back"] = patch("back", 0.80, 0.80, ALU_BACK, back=True)
    for i, (w, h, rd) in enumerate(STICKERS):
        f, b, r = sheet(f"sticker_{i}", rrect_xz(w, h, rd, 4 if rd > 0.02 else 2, 0), STICKER, inner=0); purge([b, r]); M[f"sticker_{i}"] = planar(f)
    for k, (w, h, part) in PATCH.items(): M[k] = patch(k, w, h, P_[part])
    M["cone_body"], M["cone_base"] = cone_mesh(); M["delin"], M["delin_rim"] = delineator_mesh(); M["mail_box"], M["mail_flag"] = mailbox_mesh(); M["can_body"], M["can_bag"] = can_mesh(); M.update(transformer())
    for i, b in enumerate(park_planks()): M[f"plank_{i}"] = smart_metric_uv(finish_normals(b, 40), 50)
    M["end_steel"], M["end_plate"], M["end_post"] = end_terminal()
    M["trunk"] = pole_trunk("trunk", LOWER); M["pole_cap"] = pole_cap(); arm = box("arm", (2.40, 0.092, 0.115), (0, 0, 0), ARM_W, 0.006, 1); M["arm"] = smart_metric_uv(finish_normals(arm, 40), 50); M["insul"] = insulator()
    M["brace"] = smart_metric_uv(brace(0.55, 8.20, 8.80, -0.052), 50); M["tag"] = planar(obj_from("tag", [(-0.030, 0, -0.045), (0.030, 0, -0.045), (0.030, 0, 0.045), (-0.030, 0, 0.045)], [(0, 1, 2, 3)], TAG))
    M["rail_front"] = rail_skin("rail_front", "front"); M["rail_back"] = rail_skin("rail_back", "back", y0=2.0, y1=0.0, rows=5); M["ipost"] = ipost(); M["block"] = smart_metric_uv(finish_normals(ragged_box("block", (0.200, 0.150, 0.360), (0, 0, 0), BLOCK_W, 0.006, 4), 40), 50)
    M["bolt"] = bolt_head(); M["nut"] = hex_nut(); M["rref"] = smart_metric_uv(finish_normals(box("rref", (0.014, 0.080, 0.060), (0, 0, 0), RREF, 0.002), 40), 50); M["tube"] = tube_post("tube", -0.35, 2.70, segs=2)
    for k, s_, l_, sd in (("mail_post", (0.089, 0.089, 1.32), (0, 0.045, 0.36), 11), ("mail_shelf", (0.140, 0.420, 0.024), (0, 0.0, 1.032), 12), ("sign_post", (0.200, 0.200, 1.95), (0, 0, 0.675), 13)):
        M[k] = smart_metric_uv(finish_normals(ragged_box(k, s_, l_, TIMBER, 0.012 if k == "sign_post" else 0.005, sd), 40), 50)
    c = verts_of(M["sign_post"]).astype(float); t = c[:, 2] > 1.4; c[t, 2] += np.where(c[t, 1] > 0, -0.050, 0.0); set_verts(M["sign_post"], c)
    M["mail_strut"] = smart_metric_uv(finish_normals(xf(box("mail_strut", (0.045, 0.300, 0.045), (0, 0, 0), TIMBER, 0.003), T(0, -0.090, 0.905) @ R("X", -45)), 40), 50)
    M["fence_post"] = fence_post(); M["hay"] = hay_mesh(); M["boulder"] = boulder()
    for k, o in M.items():
        _nm(o, k)
        if k not in ("arm", "block", "rref", "mail_post", "mail_shelf", "sign_post", "mail_strut", "end_post", "end_steel", "plank_0", "plank_1", "plank_2", "ipost", "brace", "tag", "xf_fit", "fuse", "mail_box", "boulder", "hay"): finish_normals(o, 38, False)
    finish_normals(M["boulder"], 55, False); finish_normals(M["hay"], 80, False)
    return M


def _nm(o, k):
    o.name = "m_" + k; o.data.name = "m_" + k


def atlas_of(o):
    return "a" if int(get_part(o)[0]) in IN_A else "b"


class Kit:
    """packed masters plus everything derived from them"""

    def __init__(self):
        t = time.time(); self.M = M = masters(); uv0 = {k: get_uv(o).astype(np.float64).copy() for k, o in M.items()}
        for at in "ab":
            ks = [k for k in M if atlas_of(M[k]) == at]; big = ("rail_front", "trunk", "tube", "rail_back"); ks.sort(key=lambda k: k not in big)
            pack([M[k] for k in ks], (3, 3, SIZE - 3, SIZE - 3), (SIZE, SIZE), margin=4, weights=[DENS[k] for k in ks], log_name="props " + at)
        self.A = {}
        for k, o in M.items():
            u = np.concatenate([uv0[k], np.ones((len(uv0[k]), 1))], 1); a, *_ = np.linalg.lstsq(u, get_uv(o).astype(np.float64), rcond=None); self.A[k] = a
        self.G = G = dict(M); self._derive(G)
        log(f"kit ready {time.time() - t:.0f}s")

    def use(self, o, key):
        """metre UVs -> the texels of master `key` (single-island masters)"""
        u = get_uv(o).astype(np.float64); set_uv(o, np.concatenate([u, np.ones((len(u), 1))], 1) @ self.A[key]); return o

    def low(self, o, key, angle=40):
        """nearest texels of a many-island master"""
        finish_normals(o, angle, False); return transfer_uv(o, self.M[key])

    def low_box(self, key, size=None, loc=None):
        co = verts_of(self.M[key]); lo, hi = co.min(0), co.max(0); return self.low(box("lb", hi - lo if size is None else size, (lo + hi) / 2 if loc is None else loc, int(get_part(self.M[key])[0])), key)

    def _derive(self, G):
        u, M = self.use, self.M
        for k, (o, w, ang) in SIGN.items():
            f, b, r = sheet("s_" + k, o, P_[SIGN_PART[k]], 0.0025, 1 if k.startswith("plq") else (4 if ang else 3), w); purge([f]); G["back_" + k] = u(planar(b, -ang, True), "back"); G["rim_" + k] = u(r, "p_rim")
            # far level: corners cut, one bend line
            n = 1; wd = max(p[0] for p in o); hg = max(p[1] for p in o)
            c = rot45(rrect_xz(DIA, DIA, 0.048, 1, 0)) if ang else rrect_xz(2 * wd, 2 * hg, 0.032, 1, 0)
            f, b, r = sheet("l_" + k, c, P_[SIGN_PART[k]], 0.0025, 0, lambda x, z, w=w: max(0.0, w(x, z))); purge([r]); G["face_" + k + "_l"] = finish_normals(u(planar(f, ang), "face_" + k), 40, False); G["back_" + k + "_l"] = finish_normals(u(planar(b, -ang, True), "back"), 40, False)
        for k, z1 in (("tall", 2.66), ("mid", 2.50), ("spd", 2.27), ("short", 1.80)):
            G["post_" + k] = finish_normals(u(tube_post("post_" + k, -0.35, z1), "tube"), 38, False); G["post_" + k + "_l"] = finish_normals(u(tube_post("post_" + k + "_l", -0.05, z1, corner=False), "tube"), 38, False)
        G["post_foot"] = finish_normals(u(tube_post("post_foot", -0.20, 0.095, side=2.30 * IN), "tube"), 38, False)
        # pole
        G["trunk_up"] = u(finish_normals(pole_trunk("trunk_up", UPPER), 38, False), "trunk"); G["trunk_l"] = u(finish_normals(pole_trunk("trunk_l", [-0.3, 0.3, 2.2, POLE_FOLD], 8), 60, False), "trunk"); G["trunk_up_l"] = u(finish_normals(pole_trunk("trunk_up_l", [POLE_FOLD, 6.9, 9.24], 8), 60, False), "trunk")
        G["pole_cap_l"] = u(pole_cap(8), "pole_cap"); G["arm_l"] = self.low_box("arm"); G["insul_l"] = self.low(insulator(8, prof=[(0.018, -0.118), (0.072, -0.158), (0.074, -0.140), (0.044, -0.095), (0.056, -0.074), (0.030, -0.040), (0.035, -0.012), (0, 0)]), "insul", 50)
        G["pin"] = u(tube("pin", [(0, 0, -0.200), (0, 0, -0.100)], 0.0095, 6, "p_step"), "p_step"); G["washer"] = u(tube("washer", [(0, 0, -0.195), (0, 0, -0.188)], 0.026, 8, "p_step", (False, True)), "p_step")
        G["ridge"] = u(tube("ridge", [(0, 0.004, 8.99), (0, 0.004, 9.25), (0, 0, 9.33), (0, 0, 9.45)], 0.013, 6, "p_step"), "p_step")
        G["step"] = u(tube("step", [(-0.02, 0, 0), (0.128, 0, 0.002), (0.146, 0, 0.008), (0.150, 0, 0.032)], 0.0085, 5, "p_step", (False, True)), "p_step")
        zc = [-0.25, 0.6, 1.4, 2.4, 3.6, 5.0, 6.4, 7.6, 8.55]; pts = [on_pole(z, 128 + 5 * math.sin(z * 1.3), 0.006) for z in zc]; G["conduit"] = u(tube("conduit", pts, 0.019, 6, "p_conduit"), "p_conduit")
        # transformer and its wiring, in pole space
        X = self.XF = T(0, float(on_pole(7.2, 0).y) - 0.270, 6.85); c = lambda *p: tuple(X @ Vector(p)); q = lambda p: tuple(p)
        hv = [c(-0.10, 0, 0.975), c(-0.13, 0.005, 1.10), c(-0.25, 0.03, 1.42), (-0.43, -0.13, 8.44), (-0.45, -0.155, 8.545)]; top = [(-0.45, -0.140, 8.765), (-0.50, -0.150, 8.92), (-0.66, -0.12, 9.03), (-0.86, -0.045, 9.100), (-0.945, -0.012, 9.106)]
        cab = [tube("cab", hv, 0.0065, 5, "p_cable"), tube("cab", top, 0.0055, 5, "p_cable")]
        for i, sx in enumerate((-1, 0, 1)):
            p0 = c(sx * 0.090, -0.265, 0.560); d = on_pole(6.42, 60 + 14 * sx, 0.02); cab.append(tube("cab", [p0, (p0[0], p0[1] - 0.030, p0[2] - 0.06), (p0[0] + 0.05 + 0.05 * i, p0[1] - 0.01, p0[2] - 0.42), (0.24 + 0.012 * i, p0[1] + 0.13, 6.78 - 0.05 * i), (0.20 + 0.01 * i, d.y - 0.02, 6.46), (d.x, d.y, 6.42), q(on_pole(5.9, 62 + 9 * sx, 0.010))], 0.0075, 5, "p_cable"))
        G["cables"] = u(finish_normals(merge(cab, "cables"), 80, False), "p_cable")
        cab = [tube("cab", [hv[0], hv[2], hv[4]], 0.0085, 3, "p_cable"), tube("cab", [top[0], top[2], top[4]], 0.0080, 3, "p_cable"), tube("cab", [c(0, -0.265, 0.56), c(0.1, -0.29, 0.12), (0.18, 0.02, 6.45)], 0.013, 3, "p_cable")]; G["cables_l"] = u(finish_normals(merge(cab, "cables_l"), 80, False), "p_cable")
        G["xf_can_l"] = self.low(lathe_uv("l", [(0.0, 0.0), (0.216, 0.0), (0.223, 0.100), (0.223, 0.700), (0.232, 0.730)], 12, "Z", part=XF_CAN), "xf_can", 50); G["xf_lid_l"] = self.low(lathe_uv("l", [(0.236, 0.734), (0.232, 0.765), (0.0, 0.806)], 12, "Z", part=XF_LID), "xf_lid", 50)
        G["xf_bush_l"] = self.low(lathe_uv("l", [(0.038, 0.0), (0.038, 0.090), (0.018, 0.168), (0, 0.170)], 6, "Z", part=PORC_GREY), "xf_bush", 60); G["fuse_l"] = self.low(lathe_uv("l", [(0.034, 0.0), (0.036, 0.212), (0, 0.212)], 6, "Z", part=PORC_GREY), "fuse", 60)
        # guard rail
        G["rail_back2"] = u(finish_normals(rail_skin("rail_back2", "back", y0=0.0, y1=-2.0, rows=5), 38, False), "rail_back"); G["rail_front_l"] = u(finish_normals(rail_skin("rail_front_l", "front", WB_LOW, rows=2), 45, False), "rail_front"); G["rail_back_l"] = u(finish_normals(rail_skin("rail_back_l", "back", WB_LOW, rows=2), 45, False), "rail_back")
        lap = rail_lap(); pt = get_part(lap); uv = get_uv(lap).astype(np.float64); sel = np.repeat(pt == RAIL_B, 4); v = np.concatenate([uv, np.ones((len(uv), 1))], 1); G["rail_lap"] = set_uv(lap, np.where(sel[:, None], v @ self.A["rail_back"], v @ self.A["rail_front"])) or lap
        G["ipost_l"] = u(ipost(-0.05, low=True), "ipost"); G["block_l"] = self.low_box("block")
        # the rest
        up = rrect_xz(0.375, 0.375, 0.035, 1, 0); G["cone_l"] = merge([self.low(lathe_uv("l", [(0.150, 0.030), (0.134, 0.050), (0.0405, 0.676), (0.030, 0.6915), (0.0, 0.66)], 11, "Z", part=CONE_BODY), "cone_body", 60), self.low_box("cone_base")], "cone_l")
        G["wires"] = u(fence_wires(), "p_wire"); G["wires_l"] = u(fence_wires(True), "p_wire"); G["t_post"] = u(t_post(), "p_tpost"); G["fence_post_l"] = u(finish_normals(fence_post(6, (-0.05, 0.6, 1.322)), 60, False), "fence_post")
        G["hay_blades"] = u(hay_blades(M["hay"]), "p_blade"); G["twine"] = u(finish_normals(hay_twine(), 80, False), "p_twine"); G["hay_l"] = finish_normals(dk.lod(M["hay"], "hay_l", 0.34), 80, False); G["hay_blades_l"] = u(hay_blades(G["hay_l"], 60, 9, 2.0), "p_blade")
        G["boulder_l"] = finish_normals(dk.lod(M["boulder"], "boulder_l", 0.25), 60, False)
        for i in range(3): G[f"plank_{i}_l"] = self.low_box(f"plank_{i}")
        for k in ("sign_post", "mail_post", "mail_shelf", "mail_strut"): G[k + "_l"] = finish_normals(dk.lod(M[k], k + "_l", 0.30), 40, False) if k == "mail_strut" else self.low_box(k)
        G["end_steel_l"] = self.low(end_terminal(True), "end_steel"); G["end_post_l"] = self.low_box("end_post")
        # mailbox and drum: light lathes and tunnels with borrowed texels
        W2, H0, L2 = 0.083, 0.115, 0.244; pr = [(W2, 0.0), (W2, H0)] + [(W2 * math.cos(a), H0 + W2 * 1.1 * math.sin(a)) for a in (math.pi / 4, math.pi / 2, 3 * math.pi / 4)] + [(-W2, H0), (-W2, 0.0)]; m = len(pr)
        t = obj_from("mail_l", [(x, y, z) for y in (-L2, L2) for x, z in pr], [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)] + [tuple(range(m))[::-1], tuple(range(m, 2 * m))], np.array([MAIL_BODY] * (m - 1) + [MAIL_DOOR, MAIL_BODY], np.int32)); fix_normals(t)
        if t.data.polygons[2].normal.z < 0: t.data.flip_normals()
        G["mail_box_l"] = self.low(t, "mail_box"); G["mail_flag_l"] = self.low(merge([box("a", (0.004, 0.018, 0.165), (0.090, -0.110, 0.165), MAIL_FLAG), box("b", (0.004, 0.100, 0.055), (0.090, -0.066, 0.232), MAIL_FLAG)], "fl"), "mail_flag")
        G["can_body_l"] = self.low(lathe_uv("l", [(0.297, 0.0), (0.292, 0.27), (0.3045, 0.289), (0.292, 0.31), (0.292, 0.572), (0.3045, 0.593), (0.292, 0.614), (0.299, 0.877)], 14, "Z", part=CAN), "can_body", 50); G["can_bag_l"] = finish_normals(dk.lod(M["can_bag"], "can_bag_l", 0.30), 60, False)
        for k, o in list(G.items()):
            if k not in M: _nm(o, k); o.name = "g_" + k


# =====================================================================================================================
#  placements: prop -> [(piece, matrix)].  Suffix _LOD1 = far level
# =====================================================================================================================
def sign_list(face, plq=None, flip=False, lean=(1.0, 0.7), post="tall", stickers=(), low=False):
    zp, hp = 0.0, 0.0
    if plq: hp = {"plq_15": 0.457, "plq_20": 0.457, "plq_8": 0.305, "plq_next": 0.457}[plq]; zp = 1.22 + hp / 2
    zc = {"speed": 1.95, "chev": 1.53}.get(face, 1.24 + hp + HC); out = []; dy = 0.003 + POST_W / 2; m = S(-1, 1, 1) if flip else Matrix.Identity(4); e = "_l" if low else ""
    out += [("face_" + face + e, T(0, 0, zc) @ m), ("back_" + face + e, T(0, 0, zc) @ m), ("post_" + post + e, T(0, dy, 0))]
    if plq: out += [("face_" + plq + e, T(0, 0, zp)), ("back_" + plq + e, T(0, 0, zp))]
    if not low:
        out += [("rim_" + face, T(0, 0, zc) @ m), ("post_foot", T(0, dy, 0))]; dz = {"speed": 0.27, "chev": 0.20}.get(face, 0.29); hs = [zc - dz, zc + dz]
        if plq: out.append(("rim_" + plq, T(0, 0, zp))); d2 = 0.085 if plq == "plq_8" else 0.15; hs += [zp - d2, zp + d2]
        for i, z in enumerate(hs): out += [("bolt", T(0, 0, z) @ R("Y", 40 * i)), ("nut", T(0, dy + POST_W / 2, z) @ R("Y", 25 * i))]
        for i, x, z, a, side in stickers: out.append((f"sticker_{i}", (T(x, -0.0012 - max(0.0, SIGN[face][1](x if not flip else -x, z)), zc + z) if side == "f" else T(x, 0.0040, zc + z) @ R("Z", 180)) @ R("Y", a)))
    L = R("Y", lean[0]) @ R("X", lean[1]); return [(k, L @ q) for k, q in out]


INS_ARM_Z = 9.10


def pole_list(low=False, xf_=False, X=None):
    e = "_l" if low else ""; az = 8.85; o = [("trunk" + e, T()), ("trunk_up" + e, T()), ("pole_cap" + e, T()), ("arm" + e, T(0, 0, az))]
    for x, y, z in ((-0.95, 0, INS_ARM_Z), (0, 0, 9.55), (0.95, 0, INS_ARM_Z)): o.append(("insul" + e, T(x, y, z) @ R("Z", 50 * x)))
    o += [("brace", T()), ("brace", T(0, -0.0065, 0) @ S(-1, 1, 1))]
    if not low:
        for x in (-0.95, 0.95): o += [("pin", T(x, 0, INS_ARM_Z)), ("washer", T(x, 0, INS_ARM_Z))]
        o += [("ridge", T()), ("conduit", T()), ("bolt", T(0, -0.046, az)), ("bolt", T(0, float(on_pole(8.22, 0).y) - 0.022, 8.215) @ R("Y", 20)), ("bolt", T(0.54, -0.056, 8.795)), ("bolt", T(-0.54, -0.056, 8.795))]
        for i in range(11):
            z = 2.95 + 0.46 * i; a = 78 if i % 2 else -74; o.append(("step", T(*on_pole(z, a)) @ R("Z", a - 90)))
        o.append(("tag", T(*on_pole(1.72, 8, 0.004)) @ R("Z", 8) @ R("Y", 4)))
    else: o.append(("ridge", T()))
    if xf_:
        if low: o += [("xf_can_l", X), ("xf_lid_l", X), ("xf_bush_l", X @ T(-0.10, 0, 0.800)), ("fuse_l", T(-0.45, -0.075, 8.555) @ R("X", 14)), ("cables_l", T())]
        else: o += [("xf_can", X @ R("Z", 200)), ("xf_lid", X), ("xf_fit", X), ("xf_bush", X @ T(-0.10, 0, 0.800)), ("fuse", T(-0.45, -0.075, 8.555) @ R("X", 14)), ("cables", T())] + [("xf_lv", X @ T(sx * 0.090, -0.212, 0.560)) for sx in (-1, 0, 1)]
    return o


def rail_list(low=False):
    """posts at +-1 m so that the 2 m rhythm runs on; the splice sits at the start of every segment"""
    e = "_l" if low else ""; o = [("rail_front" + e, T()), ("rail_back" + e, T())]
    for i, y in enumerate((1.0, -1.0)): o += [("ipost" + e, T(0.318, y, 0)), ("block" + e, T(0.1435, y, RAIL_H - 0.005) @ R("Z", 180 * i) @ R("X", 180 * i))]
    if not low:
        o += [("rail_back2", T()), ("rail_lap", T())]; face = R("Z", -90)                                       # bolt axis -Y -> -X
        for y in (1.0, -1.0): o.append(("bolt", T(RAIL_X + float(_rail_dent(y, 0)), y, RAIL_H) @ face @ S(1.25, 1.25, 1.25)))
        for y in (1.945, 1.735):
            for z in (-0.142, -0.050, 0.050, 0.142):
                d = np.interp(z, [p[0] for p in WB], [p[1] for p in WB]); s_ = 1 if z > 0 else -1; o.append(("bolt", T(RAIL_X - d - 0.0005, y, RAIL_H + z) @ R("Y", (1 if abs(z) > 0.1 else -1) * s_ * 62) @ face @ S(0.78, 0.78, 0.78)))
        o.append(("rref", T(RAIL_X - 0.010, 1.075, RAIL_H) @ R("Z", -14)))
    return o


def placements(kit):
    P = {}; X = kit.XF; I = Matrix.Identity(4)
    for low in (False, True):
        s = "_LOD1" if low else "_LOD0"; e = "_l" if low else ""
        P["pole" + s] = pole_list(low); P["pole_transformer" + s] = pole_list(low, True, X)
        P["sign_turn_l" + s] = sign_list("turn", "plq_20", False, (1.0, 0.7), stickers=[(3, 0.20, -0.17, 40, "f"), (1, -0.12, 0.16, -8, "b"), (0, 0.13, -0.02, 15, "b")], low=low)
        P["sign_turn_r" + s] = sign_list("turn", "plq_20", True, (-1.2, 0.4), stickers=[(4, 0.13, 0.12, 6, "b")], low=low)
        P["sign_hairpin_l" + s] = sign_list("hairpin", "plq_15", False, (-0.8, 1.1), stickers=[(0, 0.10, -0.335, -12, "f"), (2, -0.13, 0.0, 4, "b")], low=low)
        P["sign_hairpin_r" + s] = sign_list("hairpin", "plq_15", True, (1.4, 0.5), stickers=[(5, 0.21, -0.20, 44, "f"), (3, 0.14, 0.10, -20, "b")], low=low)
        P["sign_winding" + s] = sign_list("winding", "plq_next", False, (2.2, -0.9), low=low)
        P["sign_grade" + s] = sign_list("grade", "plq_8", False, (-0.6, 0.9), post="mid", stickers=[(2, -0.175, -0.215, -42, "f"), (1, 0.12, 0.05, 7, "b")], low=low)
        P["sign_speed" + s] = sign_list("speed", None, False, (0.7, 0.8), post="spd", stickers=[(0, 0.215, -0.295, 18, "f"), (4, -0.15, 0.10, -5, "b"), (5, 0.12, -0.12, 9, "b")], low=low)
        P["chevron" + s] = sign_list("chev", None, False, (0.9, 0.6), post="short", stickers=[(1, 0.0, -0.10, 88, "b")] if not low else (), low=low); P["chevron_l" + s] = sign_list("chev", None, True, (-1.1, 0.3), post="short", low=low)
        P["guardrail" + s] = rail_list(low); P["guardrail_end" + s] = [("end_steel" + e, I), ("end_plate", I), ("end_post" + e, I)] + ([] if low else [("bolt", T(RAIL_X - 0.115, 0.055, RAIL_H + z) @ R("Z", -90)) for z in (-0.06, 0.06)])
        P["fence" + s] = [("fence_post" + e, T(-1.5, 0, 0)), ("t_post", T(1.5, 0.004, 0) @ R("Z", 90)), ("wires" + e, I)]
        P["cone" + s] = [("cone_l", I)] if low else [("cone_body", I), ("cone_base", I)]
        P["haybale" + s] = [("hay" + e, I), ("hay_blades" + e, I)] + ([] if low else [("twine", I)])
        Z = T(0, 0, 1.045); P["mailbox" + s] = [("mail_box" + e, Z), ("mail_flag" + e, Z), ("mail_post" + e, I), ("mail_shelf" + e, I), ("mail_strut" + e, I)]
        P["trash_can" + s] = [("can_body" + e, I), ("can_bag" + e, I)]
        bs = [(T(-0.98, -0.10, 0.10) @ R("Z", 25), 1.0), (T(-0.30, -0.22, 0.04) @ R("Z", 140) @ R("X", 12), 0.58), (T(0.72, -0.16, 0.10) @ R("Z", 200) @ R("Y", 8), 0.86), (T(1.22, 0.10, 0.03) @ R("Z", 80), 0.52)]
        P["boulder_sign" + s] = [(f"plank_{i}" + e, I) for i in range(3)] + [("sign_post" + e, T(sx * 0.86, 0.131, 0) @ R("Z", 0 if sx > 0 else 180) @ S(1, 1 if sx > 0 else -1, 1)) for sx in (-1, 1)] + [("boulder" + e, m @ S(k, k, k)) for m, k in bs]
        if not low:
            P["boulder_sign_LOD0"] += [("bolt", T(sx * SIGN_BOLT, -0.033 + 0.007 * math.sin(sx * SIGN_BOLT * 1.9 + z * 3), z) @ S(1.3, 1.3, 1.3)) for sx in (-1, 1) for z in (0.74, 1.02, 1.28)]
    P["delineator_LOD0"] = [("delin", I), ("delin_rim", I)]
    return P


def assemble(kit, items, name):
    objs = []
    for k, m in items: objs.append(xf(duplicate(kit.G[k]), m))
    o = merge(objs, name); o.hide_render = False; return o


# =====================================================================================================================
#  shape sheets
# =====================================================================================================================
def part_colors(o):
    """workbench: one colour per surface recipe"""
    pt = get_part(o); o.data.materials.clear(); rng = np.random.default_rng(5); pal = {}
    for i, p in enumerate(np.unique(pt)):
        m = bpy.data.materials.get(f"pc_{p}")
        if m is None:
            m = bpy.data.materials.new(f"pc_{p}"); r = np.random.default_rng(int(p) * 7 + 1); m.diffuse_color = (*(0.25 + 0.65 * r.random(3)), 1)
        o.data.materials.append(m); pal[p] = i
    o.data.polygons.foreach_set("material_index", np.array([pal[p] for p in pt], np.int32)); return o


SHOTS = {   # name -> target, distance, views (azimuth, elevation)
    "pole": ((0, 0, 4.7), 15, ((20, 4), (200, 4))), "pole_transformer": ((0, 0, 8.1), 4.6, ((25, -8), (215, 5))), "guardrail": ((0, 0, 0.42), 4.6, ((-60, 10), (110, 14))), "guardrail_end": ((0.0, -0.2, 0.42), 2.4, ((-55, 14), (60, 14))),
    "fence": ((0, 0, 0.6), 4.8, ((20, 10), (160, 12))), "boulder_sign": ((0, 0, 0.65), 4.6, ((-18, 8), (165, 12))), "mailbox": ((0, 0, 0.72), 2.6, ((-35, 10), (150, 12))), "trash_can": ((0, 0, 0.45), 1.9, ((20, 16), (200, 30))), "haybale": ((0, 0, 0.2), 1.9, ((25, 18), (215, 14))),
    "cone": ((0, 0, 0.35), 1.6, ((30, 14), (200, 14))), "delineator": ((0, 0, 0.62), 2.3, ((20, 6), (200, 6)))}


def stage_mesh(names):
    reset(); kit = Kit(); P = placements(kit); tot = {0: 0, 1: 0}; ims = []
    s = bpy.context.scene; s.render.engine = "BLENDER_WORKBENCH"; sh = s.display.shading; sh.light = "STUDIO"; sh.show_cavity = True; sh.color_type = "MATERIAL"; s.render.resolution_x, s.render.resolution_y = 420, 420; s.render.film_transparent = False
    for o in bpy.data.objects: o.hide_render = True
    for n, items in P.items():
        o = assemble(kit, items, n); t = tris(o); tot[int(n[-1])] += t; print(f"  {n:24s} {t:6d}", flush=True)
        base = n[:-5]
        if names and base not in names: purge([o]); continue
        part_colors(o); tg, dist, vw = SHOTS.get(base, ((0, 0, 1.75 if not base.startswith("chev") else 1.3), 2.9 if not base.startswith("chev") else 2.6, ((18, 2), (200, 4))))
        for az, el in vw:
            dk.camera_to(tg, dist, az, el, 50); p = os.path.join(W_, f"_m_{len(ims)}.png"); s.render.filepath = p; bpy.ops.render.render(write_still=True); im = Image.open(p).convert("RGB").copy(); os.remove(p); ims.append((n, im))
        purge([o])
    print("total", tot, flush=True); cols = 6; per = 24
    for k in range(0, len(ims), per):
        q = ims[k:k + per]; sheet_ = Image.new("RGB", (cols * 420, math.ceil(len(q) / cols) * 420))
        for i, (n, im) in enumerate(q): sheet_.paste(im, ((i % cols) * 420, (i // cols) * 420))
        sheet_.resize((sheet_.width * 2 // 3, sheet_.height * 2 // 3), Image.LANCZOS).save(os.path.join(W_, f"props_mesh_{k // per}.png"))


# =====================================================================================================================
#  occlusion
# =====================================================================================================================
NO_AO = {"tube", "back", "sticker_0", "sticker_1", "sticker_2", "sticker_3", "sticker_4", "sticker_5"} | set(PATCH)


def stage_ao():
    """every master is baked where it is first used, with the rest of its prop and the ground around it"""
    reset(); kit = Kit(); P = placements(kit); t = time.time(); seen = set(); tg = {"a": [], "b": []}; occ = []
    plain = B._plain()
    for i, (n, items) in enumerate((k, v) for k, v in P.items() if k.endswith("LOD0")):
        for k, m in items:
            o = xf(duplicate(kit.G[k]), T(14.0 * i, 0, 0) @ m); set_material(o, plain)
            if k in kit.M and k not in seen and k not in NO_AO and k != "boulder": seen.add(k); tg[atlas_of(o)].append(o)
            else: occ.append(o)
    o = xf(duplicate(kit.G["boulder"]), T(0, 60, 5)); set_material(o, plain); tg["b"].append(o); seen.add("boulder")
    rest = [k for k in kit.M if k not in seen]; log("without occlusion:", " ".join(rest))
    for k in rest: o = xf(duplicate(kit.M[k]), T(0, 90 + 3 * rest.index(k), 5)); set_material(o, plain); tg[atlas_of(o)].append(o)
    for o in kit.G.values(): o.hide_render = True
    bpy.ops.mesh.primitive_plane_add(size=1000, location=(150, 0, 0)); g = bpy.context.object; set_material(g, plain)
    low = {k: merge(v, "ao_" + k) for k, v in tg.items()}
    for o in list(low.values()) + occ: o.hide_render = False
    out = {}
    for k, o in low.items():
        out[k + "_wide"] = bake_ao(o, 1024, 32, 0.45).astype(np.float16); out[k + "_fine"] = bake_ao(o, 1024, 16, 0.035).astype(np.float16)
    np.savez_compressed(os.path.join(W_, "props_ao.npz"), **out); save_img(os.path.join(W_, "props_ao.png"), np.concatenate([out[k] for k in ("a_wide", "a_fine", "b_wide", "b_fine")], 1)[::2, ::2].astype(np.float32)); log(f"AO stage {time.time() - t:.0f}s")


# =====================================================================================================================
#  paint
# =====================================================================================================================
def P3(*c):
    return np.stack([np.asarray(v, np.float32) for v in c], 1)


def across(p, n):
    """in-plane coordinate that runs round a vertical body"""
    return np.where(np.abs(n[:, 0]) > np.abs(n[:, 1]), p[:, 1], p[:, 0])


class Skin:
    """colour, roughness, metal and height of every covered texel; recipes write into it through a mask"""

    def __init__(self, at):
        self.kit = Kit(); self.keys = [k for k in self.kit.M if atlas_of(self.kit.M[k]) == at]; objs = [self.kit.M[k] for k in self.keys]
        self.tx = tx = Texels(objs, SIZE); n = tx.n_tex; ao = np.load(os.path.join(W_, "props_ao.npz")); self.wide = tx.take(ao[at + "_wide"].astype(np.float32)); self.fine = tx.take(ao[at + "_fine"].astype(np.float32))
        self.col = np.zeros((n, 3), np.float32); self.rough = np.full(n, 0.7, np.float32); self.metal = np.zeros(n, np.float32); self.h = np.zeros(n, np.float32); self.occ = np.ones(n, np.float32)
        if at == "b":
            for a_ in (self.wide, self.fine): b_ = self.m("brace"); a_[b_] = np.maximum(a_[b_], 0.72)
        self.cx, self.cc = edge_dist(tx, objs, 32, 0.003, 0.03); self.at = at; self.rng = np.random.default_rng(5); self.white = self.rng.random(n).astype(np.float32)

    def m(self, *keys):
        """mask of whole masters"""
        return np.isin(self.tx.obj, [self.keys.index(k) for k in keys])

    def part(self, *names):
        return np.isin(self.tx.part, [P_[n] for n in names])

    def put(self, k, c, r, m=0.0, h=0.0):
        self.col[k] = c; self.rough[k] = r; self.metal[k] = m; self.h[k] = h

    def write(self, name, q=(86, 86, 84), tint=None):
        """tint: mask of the surfaces that take the hue of the instance (kept in the alpha of the base colour)"""
        tx = self.tx; occ = np.clip(self.wide * self.occ * (0.55 + 0.45 * np.clip(self.fine * 1.1, 0, 1)), 0.06, 1); w = lambda f: os.path.join(W_, f"{name}_{f}")
        base = np.clip(self.col, 30 / 255, 240 / 255); base = base if tint is None else np.concatenate([base, tint.astype(np.float32)[:, None]], 1)
        save_img(w("base.webp"), tx.img(base), q[0]); save_normal(w("normal.jpg"), tx.normal(self.h), q[1])
        save_img(w("orm.jpg"), tx.img(np.stack([occ, np.clip(self.rough, 0.08, 1), np.clip(self.metal, 0, 1)], 1)), q[2])
        for f in ("base.webp", "normal.jpg", "orm.jpg"): log(name, f, f"{os.path.getsize(w(f)) / 1024:.0f} KB")


# ---------------------------------------------------------------- materials shared by both atlases
def rust(p, c, r, m, h, a, seed=0):
    """a = 0..1 cover"""
    a = np.clip(a, 0, 1); t = nz(p, 180, 4, 900 + seed); rc = mix(mix(C(126, 74, 42), C(84, 48, 32), sst(-0.35, 0.35, t)), C(158, 104, 62), 0.6 * sst(0.25, 0.6, nz(p, 520, 3, 901 + seed)))
    return mix(c, rc, a), mix(r, 0.90, a), m * (1 - a), h + a * 0.00012 * (t + 0.3)


def galv(p, seed=0, spangle=90.0, age=0.5):
    """weathered zinc: crystals with crisp borders, fine chalk bloom, specks of white rust, tide marks.  Metalness stays even, or it looks airbrushed"""
    f1, f2, cid = nw(p, spangle, seed); sp = cid - 0.5; g1, g2, gid = nw(p + 0.31, spangle * 2.3, seed + 7); sp = 0.65 * sp + 0.35 * (gid - 0.5); bl = nz(p, 9, 6, seed + 1, gain=0.62); chalk = sst(-0.05, 0.40, bl + 0.35 * (age - 0.5) + 0.30 * nz(p, 170, 3, seed + 8)); speck = sst(0.34, 0.44, nz(p, 210, 3, seed + 9) + 0.25 * bl)
    c = C(150, 152, 152)[None] * (1 + 0.17 * sp + 0.045 * nz(p, 15, 4, seed + 2) + 0.06 * nz(p, 420, 3, seed + 3))[:, None]; c = mix(c, C(166, 165, 160), 0.38 * chalk); c = mix(c, C(182, 180, 172), 0.55 * speck)
    gr = sst(0.12, 0.30, nz(p, 24, 6, seed + 4, gain=0.60)); c = mix(c, C(116, 111, 104), 0.34 * gr)
    return c, 0.43 + 0.13 * sp + 0.12 * chalk + 0.12 * speck + 0.05 * nz(p, 60, 3, seed + 5), np.clip(0.78 - 0.14 * chalk - 0.30 * speck, 0, 1), 0.000035 * sp + 0.00004 * nz(p, 300, 3, seed + 6) + 0.00003 * speck


def edge_rust(q, e, seed, w=0.0035, f=34.0):
    """rust creeping in from cut edges: comes and goes, never a drawn outline"""
    on = sst(-0.05, 0.35, nz(q, 7, 4, seed)); return on * (1 - sst(0.0003, 1.0, e / (w * (0.35 + 1.6 * np.clip(0.5 + nz(q, f, 4, seed + 1), 0, 1.4)))))


def dirt(p, c, r, m, a, seed=0, tone=(122, 102, 80)):
    a = np.clip(a, 0, 1); d = C(*tone)[None] * (1 + 0.14 * nz(p, 80, 4, 950 + seed) + 0.08 * nz(p, 600, 2, 951 + seed))[:, None]
    return mix(c, d, a), mix(r, 0.92, a), m * (1 - a)


def wood(p, n, ax, seed=0, ring=0.014, pith=(0.035, 0.02), grey=0.65, checks=0.6, brown=(120, 92, 66), silver=(150, 138, 122), knots=0.0, fs=0.55, cw=1.5):
    """sawn or round timber seen after twenty summers: rings, fibres, drying checks, end grain"""
    ax = np.asarray(ax, np.float32); ax = ax / np.linalg.norm(ax); e1 = np.cross(ax, (0.31, 0.95, 0.05)); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); s = p @ ax; a = p @ e1; b = p @ e2
    end = sst(0.75, 0.92, np.abs(n @ ax)); wob = nz(P3(a * 5, b * 5, s * 0.9), 1.0, 3, seed); wob2 = nz(P3(a * 5, b * 5, s * 0.9 + 9), 1.0, 3, seed + 1)
    if knots:
        f1, f2, cid = nw(P3(a * 5, b * 5, s * 2.1), 1.0, seed + 40); kd = np.clip(1 - f1 / 0.30, 0, 1) * (cid < knots); wob = wob + 1.6 * kd ** 2
    else: kd = np.zeros(len(p), np.float32)
    rad = np.hypot(a - pith[0] + 0.020 * wob, b - pith[1] + 0.020 * wob2); rr = rad / ring + 0.35 * nz(P3(a * 30, b * 30, s * 2), 1.0, 2, seed + 2); lat = sst(0.35, 0.95, 0.5 + 0.5 * np.cos(2 * np.pi * rr))
    fib = nz(P3(a * 330 * fs, b * 330 * fs, s * 6.5 * fs), 1.0, 3, seed + 3, gain=0.6); fine = nz(P3(a * 700 * fs, b * 700 * fs, s * 20 * fs), 1.0, 2, seed + 4); big = nz(P3(a * 9, b * 9, s * 1.7), 1.0, 4, seed + 5)
    c = mix(C(*brown), C(*silver), np.clip(grey + 0.45 * big, 0, 1)); c = c * (1 + 0.30 * fib + 0.12 * fine - 0.13 * lat)[:, None]; c = mix(c, C(92, 76, 60), 0.30 * sst(0.1, 0.6, nz(P3(a * 40, b * 40, s * 1.1), 1.0, 3, seed + 6)))
    # drying checks: zero lines of a noise stretched along the grain, a wide family and a hairline family
    q1 = nz(P3(a * 21, b * 21, s * 1.05), 1.0, 3, seed + 7); q2 = nz(P3(a * 62, b * 62, s * 3.2), 1.0, 3, seed + 8); o1 = sst(0.00, 0.35, nz(P3(a * 8, b * 8, s * 1.3), 1.0, 3, seed + 9)); o2 = sst(-0.15, 0.3, nz(P3(a * 12, b * 12, s * 2.0), 1.0, 3, seed + 10))
    k1 = (1 - sst(0.010 * cw, 0.046 * cw, np.abs(q1))) * o1 * checks * 1.4; k2 = (1 - sst(0.012 * cw, 0.060 * cw, np.abs(q2))) * o2 * checks; k = np.clip(np.maximum(k1, 0.80 * k2), 0, 1)
    # end grain: rings and star cracks
    th = np.arctan2(b - pith[1], a - pith[0]); star = (1 - sst(0.0, 0.10, np.abs(nz(P3(np.cos(th) * 4.5, np.sin(th) * 4.5, rad * 5), 1.0, 2, seed + 11)))) * sst(0.0, 0.02, rad)
    ce = mix(C(116, 98, 78), C(84, 70, 56), lat) * (1 + 0.14 * nz(p, 420, 3, seed + 12))[:, None]; c = mix(c, ce, end); k = mix(k, star * 0.85, end)
    c = mix(c, C(64, 46, 34), 0.75 * sst(0.25, 0.8, kd) * (1 - end)); c = mix(c, C(44, 36, 30), np.clip(k, 0, 1) * 0.92)
    h = (0.00030 * lat + 0.00026 * fib + 0.00008 * fine) * (1 - end) - 0.0030 * k ** 1.5 + 0.0003 * kd; return c, 0.86 - 0.05 * lat + 0.05 * fib, h, k


# ---------------------------------------------------------------- atlas B: timber, steel, straw, stone, porcelain
def paint_b():
    t0 = time.time(); K = Skin("b"); tx = K.tx; p, n = tx.p, tx.n; up = np.clip(n[:, 2], 0, 1)

    # ---- the pole
    k = K.m("trunk"); q, nn = p[k], n[k]; z = q[:, 2]; c, r, h, ck = wood(q, nn, (0, 0.012, 1), 10, ring=0.020, pith=(0.0, 0.05), grey=0.62, checks=1.15, brown=(98, 78, 60), silver=(144, 133, 118), fs=0.42, cw=2.1)
    th = np.arctan2(q[:, 0] - pole_axis(z)[0], q[:, 1] - pole_axis(z)[1]); R0 = 0.15; s_ = th * R0
    tar = np.clip(0.75 * sst(1.7, 0.1, z + 0.5 * nz(P3(np.cos(th) * 3, np.sin(th) * 3, z * 0.7), 1.0, 4, 31)) + 0.55 * sst(0.10, 0.55, nz(P3(np.cos(th) * 5, np.sin(th) * 5, z * 0.35), 1.0, 4, 32)), 0, 0.92)
    c = mix(c, C(62, 48, 38) * (1 + 0.15 * nz(q, 60, 4, 33))[:, None], 0.74 * tar); r = mix(r, 0.62, 0.5 * tar)
    drip = sst(0.33, 0.45, nz(P3(np.cos(th) * 15, np.sin(th) * 15, z * 0.5), 1.0, 3, 34)) * sst(-0.1, 0.4, nz(P3(np.cos(th) * 2, np.sin(th) * 2, z * 0.6), 1.0, 3, 35)); c = mix(c, C(38, 33, 30), 0.70 * drip); r = mix(r, 0.42, 0.8 * drip); h = h + 0.0005 * drip
    # climbing-iron gouges, staples and nails of forty years of notices
    rng = np.random.default_rng(3); go = np.zeros(len(q), np.float32); rim = np.zeros(len(q), np.float32); chip = np.zeros(len(q), np.float32); nail = np.zeros(len(q), np.float32); stain = np.zeros(len(q), np.float32); paper = np.zeros(len(q), np.float32)
    dth = lambda t0: np.angle(np.exp(1j * (th - t0))).astype(np.float32) * R0
    for i in range(30):
        z0 = 0.30 + 0.140 * i + rng.normal(0, 0.05); t0_ = (1.45 if i % 2 else -1.45) + rng.normal(0, 0.22); dx = dth(t0_); dz = (z - z0) + 0.25 * dx; L = rng.uniform(0.018, 0.042); W = rng.uniform(0.004, 0.009)
        d = (dx / W) ** 2 + (np.where(dz > 0, dz / L, dz / (L * 0.45))) ** 2; e = np.exp(-d * 0.9); go = np.maximum(go, e); chip = np.maximum(chip, sst(0.25, 0.6, e))
    for i in range(150):
        z0 = rng.normal(1.62, 0.26); t0_ = rng.normal(0 + math.pi, 0.55) if rng.random() < 0.8 else rng.uniform(-3, 3); dx = dth(t0_); dz = z - z0; a = rng.uniform(0, math.pi); u, v = dx * math.cos(a) + dz * math.sin(a), -dx * math.sin(a) + dz * math.cos(a)
        nail = np.maximum(nail, sst(0.0011, 0.0002, np.maximum(np.abs(u) - 0.0055, np.abs(v) - 0.0006))); stain = np.maximum(stain, 0.55 * np.exp(-(dx / 0.0045) ** 2) * sst(0.002, -0.004, dz) * sst(-0.085, 0.0, dz))
    for i in range(4):
        z0 = rng.normal(1.62, 0.20); t0_ = rng.normal(math.pi, 0.4); dx = dth(t0_); dz = z - z0; a = rng.normal(0, 0.12); u, v = dx + a * dz, dz - a * dx; w_, h_ = rng.uniform(0.012, 0.034), rng.uniform(0.010, 0.026)
        paper = np.maximum(paper, sst(0.002, -0.001, np.maximum(np.abs(u) - w_, np.abs(v) - h_) + 0.030 * nz(P3(dx, dz, dx * 0 + i), 55, 4, 36)))
    c = mix(c, C(158, 134, 104) * (1 + 0.25 * nz(q, 120, 3, 37))[:, None], 0.60 * chip * sst(-0.35, 0.25, nz(q, 14, 3, 39))); h = h - 0.0030 * go; c = mix(c, C(172, 160, 138) * (1 + 0.14 * nz(q, 90, 4, 38))[:, None], 0.72 * paper); h = h + 0.0003 * paper
    c = mix(c, C(96, 58, 38), stain); c = mix(c, C(82, 58, 46), nail); h = h + 0.0004 * nail; lc = np.zeros(len(q), np.float32); lip = lc.copy()
    for i in range(22):
        z0, L, a0 = rng.uniform(-0.3, 4.4), rng.uniform(0.35, 1.7), rng.uniform(-math.pi, math.pi); t = np.clip((z - z0) / L, -1, 1); w = rng.uniform(0.0022, 0.0052) * np.sqrt(np.maximum(1 - t * t, 0)) * (1 + 0.5 * nz(P3(z * 7, z * 0 + i, z * 0), 1.0, 2, 41)); a0 = a0 + 0.10 * nz(P3(z * 0.8, z * 0 + i, z * 0), 1.0, 2, 42) + 0.035 * nz(P3(z * 6, z * 0 + i, z * 0), 1.0, 2, 43)
        d = np.abs(np.angle(np.exp(1j * (th - a0)))).astype(np.float32) * R0; on = np.abs(t) < 0.999; lc = np.maximum(lc, on * sst(w + 0.0014, np.maximum(w - 0.0008, 0), d)); lip = np.maximum(lip, on * np.exp(-((d - w - 0.003) / 0.0025) ** 2))
    c = mix(c, C(168, 156, 138), 0.30 * lip * (1 - lc)); c = mix(c, C(38, 31, 26), 0.94 * lc); h = h - 0.0045 * lc; K.occ[k] = 1 - 0.55 * lc; K.put(k, c, r, 0.35 * nail, h)

    # ---- sawn timber
    for key, ax, sd, kw in (("arm", (1, 0, 0), 60, dict(grey=0.60, checks=0.8, pith=(0.01, 0.09), ring=0.016)), ("pole_cap", (0, 0, 1), 70, dict(pith=(0.0, 0.0), ring=0.012, grey=0.4)), ("block", (0, 0, 1), 80, dict(grey=0.40, brown=(112, 96, 68), silver=(146, 138, 120), pith=(0.12, 0.05), checks=0.75, knots=0.25)),
                            ("mail_post", (0, 0, 1), 90, dict(grey=0.70, pith=(0.05, 0.06), ring=0.010, checks=0.7, knots=0.3)), ("mail_shelf", (0, 1, 0), 100, dict(grey=0.75, pith=(0.02, 0.12), ring=0.010)), ("mail_strut", (0, 0.707, -0.707), 110, dict(grey=0.66, ring=0.009)),
                            ("sign_post", (0, 0, 1), 120, dict(grey=0.42, pith=(0.02, 0.015), ring=0.013, checks=1.0, brown=(112, 78, 54), silver=(142, 124, 104), knots=0.25)), ("end_post", (0, 0, 1), 130, dict(grey=0.45, pith=(0.05, 0.02), checks=0.9, brown=(90, 76, 56), silver=(134, 125, 109)))):
        k = K.m(key); q, nn = p[k], n[k]; c, r, h, ck = wood(q, nn, ax, sd, **kw); e = K.cx[k]; w = (1 - sst(0.001, 0.007, e * (1 + 0.8 * nz(q, 45, 3, sd + 1)))) * 0.75; c = mix(c, C(168, 152, 130), 0.55 * w); h -= 0.0009 * w * (0.6 + nz(q, 90, 3, sd + 2))
        top = up[k] * (1 - 0.5 * ck); c = mix(c, C(158, 148, 134), 0.30 * top); g = np.clip(0.8 - K.fine[k], 0, 1); c, r, _ = dirt(q, c, r, 0 * r, 0.75 * g, sd)
        if key in ("mail_post", "sign_post", "end_post"): c, r, _ = dirt(q, c, r, 0 * r, 0.80 * sst(0.34, 0.02, q[:, 2] + 0.10 * nz(q, 14, 4, sd + 3)), sd)
        if key == "block":                                                               # rust weeping from the through bolt, tyre dust below
            c, r, _, h = rust(q, c, r, 0 * r, h, 0.65 * np.exp(-(q[:, 1] / 0.020) ** 2) * sst(0.02, -0.02, q[:, 2]) * sst(-0.20, 0.05, q[:, 2]) * (0.6 + 0.8 * nz(q, 60, 3, 81)), 1)
        if key == "arm":
            for x0 in (-0.95, 0.95, 0.0, -0.54, 0.54): c = mix(c, C(82, 60, 46), 0.55 * np.exp(-((q[:, 0] - x0) / 0.022) ** 2) * sst(-0.6, 0.4, nz(P3(q[:, 0] * 60, q[:, 1] * 6, q[:, 2] * 6), 1.0, 3, 61)))
        K.put(k, c, r, 0.0, h)
    k = K.m("fence_post"); q, nn = p[k], n[k]; c, r, h, ck = wood(q, nn, (0.018, -0.01, 1), 140, ring=0.011, pith=(0.0, 0.03), grey=0.80, checks=1.25, silver=(156, 146, 130), brown=(116, 96, 74)); z = q[:, 2]
    c, r, _ = dirt(q, c, r, 0 * r, 0.8 * sst(0.26, 0.0, z + 0.08 * nz(q, 16, 4, 141)), 14); lich = sst(0.20, 0.42, nz(q, 26, 5, 142) + 0.10 * sst(0.7, 1.3, z)) * sst(-0.2, 0.3, nz(q, 6, 3, 143)); c = mix(c, C(168, 160, 120) * (1 + 0.2 * nz(q, 300, 3, 144))[:, None], 0.62 * lich); h += 0.0005 * lich
    for w_ in FENCE_WIRES:
        d = np.hypot((q[:, 0] - 0.018 * z) / 1.0, z - w_ + 0.004); f = nn[:, 1] < -0.3; c, r, _, h = rust(q, c, r, 0 * r, h, f * (sst(0.010, 0.004, d) + 0.6 * np.exp(-((q[:, 0] - 0.018 * z) / 0.007) ** 2) * sst(0.0, -0.01, z - w_) * sst(-0.13, 0.0, z - w_)), 2)
    K.put(k, c, r, 0.0, h)

    # ---- the beam.  Every segment is one rolled sheet: scraped on both crests, splashed below, weeping at the bolts
    for key, front in (("rail_front", True), ("rail_back", False)):
        k = K.m(key); q = p[k]; v = 2.0 - q[:, 1]; z = q[:, 2] - RAIL_H; c, r, m, h = galv(q, 200 if front else 220, 70.0, 0.62); sd = 201 if front else 221
        def per(sx, sz, oc, seed):                                                       # same value at v = 0 and v = 4
            w = sst(3.3, 4.0, v); f = lambda vv: nz(P3(vv * sx, z * sz, z * 0 + 3), 1.0, oc, seed); return f(v) * (1 - w) + f(v - 4.0) * w
        run = sst(0.12, 0.34, per(34, 1.3, 5, sd + 1)) * (0.4 + 0.6 * sst(-0.2, 0.3, per(5, 8, 3, sd + 15))); c = mix(c, C(108, 101, 92), 0.46 * run); r = mix(r, 0.72, 0.4 * run)                                    # rain marks
        h = h + 0.0011 * per(3.1, 7, 3, sd + 16) + 0.00035 * per(11, 22, 3, sd + 17)                                                               # rolled, bolted, leaned on
        ledge = sst(-0.9, -0.2, -np.abs(z + 0.02) / 0.10) * 0 + np.exp(-((z - 0.018) / 0.030) ** 2) + np.exp(-((z + 0.150) / 0.012) ** 2) + 0.6 * np.exp(-((z + 0.030) / 0.020) ** 2); c, r, m = dirt(q, c, r, m, np.clip(0.42 * ledge * (0.7 + 1.1 * per(7, 40, 4, sd + 2)), 0, 0.8), 20)
        if front:
            crest = np.maximum(np.exp(-((z - 0.097) / 0.026) ** 2), np.exp(-((z + 0.097) / 0.026) ** 2)); lines = nz(P3(v * 1.1, z * 420, z * 0), 1.0, 3, sd + 3); zone = sst(-0.12, 0.25, per(1.0, 6, 4, sd + 4)); scr = crest * zone * sst(0.00, 0.22, lines); deep = crest * zone * sst(0.30, 0.40, lines)
            c = mix(c, C(196, 196, 192), 0.78 * scr); r = mix(r, 0.30, 0.85 * scr); m = mix(m, 1.0, 0.8 * scr); h -= 0.00010 * scr + 0.00035 * deep
            rub = crest * sst(0.06, 0.26, per(1.5, 9, 4, sd + 5)) * sst(-0.10, 0.18, nz(P3(v * 2.4, z * 260, z * 0 + 7), 1.0, 3, sd + 6)); c = mix(c, C(44, 42, 41), 0.78 * rub); r = mix(r, 0.74, rub); m = m * (1 - 0.85 * rub)
            rg = np.random.default_rng(77)
            for i in range(26):                                                          # stones and bumpers
                v0, z0, rr = rg.uniform(0.1, 3.9), rg.choice([-1, 1]) * 0.097 + rg.normal(0, 0.03), rg.uniform(0.006, 0.030); d = np.hypot((v - v0) / (1.6 if rr > 0.015 else 1.0), z - z0); h = h - 0.10 * rr * np.exp(-(d / rr) ** 2); c = mix(c, C(190, 188, 180), 0.35 * np.exp(-((d - rr) / (0.35 * rr)) ** 2) * sst(0.0, 0.3, lines + 0.2))
            for (v0, L, z0, tone) in ((0.95, 0.52, 0.112, (196, 190, 178)), (2.35, 0.38, 0.090, (146, 44, 36)), (2.9, 0.30, -0.092, (72, 92, 116)), (3.3, 0.24, 0.104, (196, 190, 178))):     # other people's paint
                a = np.exp(-((v - v0) / L) ** 4) * np.exp(-((z - z0 - 0.010 * np.sin(v * 3)) / 0.011) ** 2) * sst(0.05, 0.4, nz(P3(v * 3, z * 420, z * 0 + 11), 1.0, 3, sd + 7)); c = mix(c, C(*tone), 0.85 * a); m *= 1 - a; r = mix(r, 0.6, a)
            spl = sst(-0.02, -0.16, z + 0.05 * per(9, 30, 4, sd + 8)); mud = np.clip(0.40 * spl + 0.55 * spl * sst(0.18, 0.34, nz(P3(v, z, z * 0), 95, 3, sd + 9)), 0, 0.85); c, r, m = dirt(q, c, r, m, mud, 21, (128, 108, 84))
            rst = np.clip(sst(0.30, 0.52, per(6, 18, 5, sd + 10)) * 0.55 + sst(0.24, 0.42, nz(P3(v * 3, z * 120, z * 0 + 5), 1.0, 4, sd + 11)) * zone * crest * 0.7, 0, 1)
        else: rst = 0.65 * sst(0.26, 0.55, nz(P3(v, z, z * 0), 7, 5, sd + 10))
        for v0 in (1.0, 3.0): d = np.hypot(v - v0, z); a = 1.1 * np.exp(-(d / 0.028) ** 2) + 0.75 * np.exp(-((v - v0) / 0.014) ** 2) * sst(0.0, -0.02, z) * sst(-0.17, -0.02, z); rst = np.maximum(rst, a * (0.7 + 0.8 * nz(q, 70, 3, sd + 12)))
        for v0 in (0.055, 0.265):
            for z0 in (-0.142, -0.050, 0.050, 0.142): a = 0.9 * np.exp(-(np.hypot(v - v0, z - z0) / 0.017) ** 2) + 0.55 * np.exp(-((v - v0) / 0.009) ** 2) * sst(0.0, -0.01, z - z0) * sst(-0.075, 0.0, z - z0); rst = np.maximum(rst, a * (0.65 + 0.8 * nz(q, 90, 3, sd + 13)))
        edge = np.minimum(np.abs(np.abs(z) - 0.158), np.minimum(v, 4.0 - v if front else 9.0)); rst = np.maximum(rst, 0.95 * edge_rust(q, edge, sd + 14, 0.006)); c, r, m, h = rust(q, c, r, m, h, 0.92 * rst, 3)
        K.put(k, c, r, m, h)

    # ---- posts, bolts, straps
    k = K.m("ipost"); q = p[k]; z = q[:, 2]; c, r, m, h = galv(q, 240, 60.0, 0.7); c, r, m, h = rust(q, c, r, m, h, np.clip(0.75 * sst(0.24, 0.46, nz(P3(q[:, 0] * 9, q[:, 1] * 9, z * 3), 1.0, 6, 241)) + 0.95 * edge_rust(q, K.cx[k], 242, 0.005) + 0.4 * sst(0.10, 0.0, z), 0, 0.92), 4)
    c, r, m = dirt(q, c, r, m, 0.85 * sst(0.30, 0.02, z + 0.09 * nz(q, 13, 4, 243)), 22); K.put(k, c, r, m, h)
    k = K.part("BOLT_G"); q = p[k]; c, r, m, h = galv(q, 250, 160.0, 0.55); w = 1 - sst(0.0003, 0.0018, K.cx[k]); c = mix(c, C(184, 182, 176), 0.6 * w); r = mix(r, 0.36, w); c, r, m, h = rust(q, c, r, m, h, np.clip(0.75 * sst(0.0, 0.35, nz(q, 190, 4, 251)) + 1.0 * np.clip(0.75 - K.fine[k], 0, 1), 0, 0.95), 5); K.put(k, c, r, m, h)
    for key, sd in (("brace", 260), ("p_step", 270)):
        k = K.m(key); q = p[k]; c, r, m, h = galv(q, sd, 110.0, 0.6); c, r, m, h = rust(q, c, r, m, h, np.clip(0.85 * sst(0.05, 0.42, nz(q, 38, 5, sd + 1)) + 0.8 * edge_rust(q, K.cx[k], sd + 2, 0.004), 0, 0.95), 6); K.put(k, c, r, m, h)

    # ---- perforated sign post: 11 mm holes every inch on all four sides
    k = K.m("tube"); q, nn = p[k], n[k]; z = q[:, 2]; s = across(q, nn); c, r, m, h = galv(q, 280, 120.0, 0.6); zz = (np.mod(z / IN, 1.0) - 0.5) * IN; d = np.hypot(s, zz) - 0.0056
    c, r, m, h = rust(q, c, r, m, h, np.clip(0.55 * sst(0.22, 0.55, nz(P3(q[:, 0] * 14, q[:, 1] * 14, z * 3), 1.0, 5, 281)) + 0.50 * np.exp(-(np.maximum(d, 0) / 0.0016) ** 2) * sst(-0.25, 0.35, nz(q, 60, 3, 282)) + 0.35 * np.exp(-(s / 0.004) ** 2) * sst(0.0, 0.5, nz(P3(s, z * 0.4, z * 0), 60, 3, 283)), 0, 0.9), 7)
    c, r, m = dirt(q, c, r, m, 0.85 * sst(0.34, 0.02, z + 0.10 * nz(q, 13, 4, 284)), 23); hole = sst(0.0008, -0.0008, d) * (np.abs(nn[:, 2]) < 0.5); c = mix(c, C(32, 30, 29), hole); r = mix(r, 0.95, hole); m *= 1 - hole; h -= 0.0016 * sst(0.0010, -0.0012, d); K.occ[k] = 1 - 0.7 * hole; K.put(k, c, r, m, h)
    k = K.m("p_tpost"); q = p[k]; z = q[:, 2]; c = C(66, 82, 62)[None] * (1 + 0.12 * nz(q, 40, 4, 290))[:, None]; tip = sst(0.268, 0.272, z); c = mix(c, C(204, 198, 184), tip); r = np.full(len(q), 0.62, np.float32); c, r, m, h = rust(q, c, r, 0 * r, 0 * r, np.clip(sst(0.02, 0.30, nz(P3(q[:, 0] * 40, z * 9, z * 0), 1.0, 5, 291)) + sst(-0.18, -0.30, z), 0, 0.95), 8); K.put(k, c, r, m, h)
    k = K.m("p_wire"); q = p[k]; c, r, m, h = galv(q, 295, 200.0, 0.5); c, r, m, h = rust(q, c, r, m, h, 0.85 * sst(-0.25, 0.2, nz(q, 60, 4, 296)), 9); K.put(k, c, r, m, h - 0.0002 * np.cos(q[:, 0] * 2 * np.pi / 0.03 * 2 + q[:, 2] * 700))
    k = K.m("p_conduit"); q = p[k]; c = C(118, 112, 102)[None] * (1 + 0.10 * nz(P3(q[:, 0] * 200, q[:, 2] * 5, q[:, 0] * 0), 1.0, 4, 300) + 0.08 * nz(q, 12, 4, 301))[:, None]; cl = np.exp(-((np.mod(q[:, 2] / 0.075, 1.0) - 0.5) / 0.06) ** 2); c = mix(c, C(84, 74, 66), 0.6 * cl); K.put(k, c, 0.70 + 0.1 * nz(q, 30, 3, 302), 0.0, 0.0006 * cl)
    k = K.m("p_twine"); q = p[k]; tw = np.cos(q[:, 0] * 2 * np.pi / 0.03 * 3 + q[:, 2] * 520); c = mix(C(214, 112, 52), C(168, 78, 38), sst(-0.3, 0.8, -tw)) * (1 + 0.12 * nz(q, 200, 3, 310))[:, None]; K.put(k, c, 0.72, 0.0, 0.0005 * tw)
    # number plate of the pole
    k = K.m("tag"); q = p[k]; cv = Canvas(0.060, 0.090, 3000, "center"); a = np.maximum(text(cv, "4460", 0, -0.026, 0.0165, 0.20, weight=0.17), text(cv, "17", 0, 0.004, 0.024, 0.20, weight=0.17)); a = np.maximum(a, np.maximum(cv.cov(cv.circle(0, -0.038, 0.0022)), cv.cov(cv.circle(0, 0.038, 0.0022)))); a = lookup(cv, a, q[:, 0], -q[:, 2])
    c, r, m, h = galv(q, 320, 300.0, 0.4); c = mix(c, C(52, 48, 45), 0.85 * a); r = mix(r, 0.7, a); m *= 1 - a; c, r, m, h = rust(q, c, r, m, h, 0.6 * sst(0.1, 0.5, nz(q, 90, 4, 321)), 10); K.put(k, c, r, m, h - 0.0004 * a)

    # ---- porcelain, amber reflector
    k = K.part("PORC_BROWN"); q = p[k]; c = mix(C(88, 50, 34), C(58, 34, 26), sst(-0.4, 0.5, nz(q, 26, 4, 330))) * (1 + 0.05 * nz(q, 240, 2, 331))[:, None]; c = mix(c, C(120, 72, 46), 0.5 * (1 - sst(0.0006, 0.004, K.cx[k]))); du = np.clip(0.55 * up[k] * (0.7 + nz(q, 50, 4, 332)) + 0.8 * np.clip(0.7 - K.fine[k], 0, 1), 0, 0.8); c, r, m = dirt(q, c, np.full(len(q), 0.13, np.float32), 0 * du, du, 24, (140, 124, 102)); K.put(k, c, r, 0.0, 0.00003 * nz(q, 120, 3, 333))
    k = K.part("RREF"); q, nn = p[k], n[k]; fr = np.abs(nn[:, 0]) > 0.8; g = np.maximum(np.abs(np.mod(q[:, 1] / 0.005, 1) - 0.5), np.abs(np.mod(q[:, 2] / 0.005, 1) - 0.5)) * 2; c = mix(C(150, 152, 152), mix(C(232, 142, 34), C(196, 96, 24), sst(0.6, 1.0, g)), fr.astype(np.float32)); c, r, m = dirt(q, c, np.where(fr, 0.28, 0.5), np.where(fr, 0.0, 0.6), 0.30 + 0.35 * nz(q, 70, 4, 340), 25); K.put(k, c, r, m, 0.0002 * g * fr)

    # ---- straw
    def stems(q, a, b, seed, turn=1.0, f=(9, 260)):
        """crossing families of stems in the plane (a, b); returns brightness and height"""
        out_h = np.zeros(len(a), np.float32); out_c = np.zeros(len(a), np.float32)
        for i, (deg, w) in enumerate(((4, 1.0), (-17, 0.95), (26, 0.9), (-41, 0.75), (63, 0.6), (-8, 1.0))):
            t = math.radians(deg * turn); u, v = a * math.cos(t) + b * math.sin(t), -a * math.sin(t) + b * math.cos(t); v = v + 0.004 * nz(P3(u * 5, v * 9, u * 0 + i), 1.0, 2, seed + i); l_ = nz(P3(u * f[0], v * f[1], u * 0 + 5 * i), 1.0, 2, seed + 10 + i); st_ = sst(0.02, 0.42, l_) * w * (0.55 + 0.75 * nz(P3(u * 6, v * 24, u * 0 + 7 * i), 1.0, 2, seed + 20 + i) + 0.3)
            up_ = st_ > out_h; out_c = np.where(up_, nz(P3(u * 4, v * f[1] * 0.5, u * 0 + 3 * i), 1.0, 2, seed + 30 + i), out_c); out_h = np.maximum(out_h, st_)
        return out_c, np.clip(out_h, 0, 1.2)
    k = K.m("hay"); q, nn = p[k], n[k]; ax_ = np.argmax(np.abs(nn), 1); a = np.where(ax_ == 0, q[:, 1], q[:, 0]); b = np.where(ax_ == 2, q[:, 1], q[:, 2]); sc, sh = stems(q, a, b, 400)
    flake = np.where(ax_ == 0, 0.0, np.exp(-((np.mod(q[:, 0] / 0.098 + 0.20 * nz(q, 5, 4, 441), 1.0) - 0.5) / 0.050) ** 2) * (0.25 + 0.75 * sst(-0.25, 0.25, nz(q, 7, 3, 446)))); f1, f2, cid = nw(P3(a, b, a * 0 + 1), 210, 442); ends = (ax_ == 1) * sst(0.0, 0.4, nz(q, 12, 4, 443)); tube_ = sst(0.42, 0.34, f1) - 1.1 * sst(0.20, 0.12, f1)
    c = mix(mix(C(196, 164, 104), C(222, 196, 142), sst(-0.1, 0.6, sc)), C(156, 122, 74), sst(0.0, -0.5, sc)); c = mix(c, C(112, 84, 50), 0.75 * sst(0.42, 0.05, sh)); c = mix(c, mix(C(92, 68, 42), C(212, 184, 128), np.clip(tube_, 0, 1)), 0.75 * ends); c = mix(c, C(98, 74, 46), 0.65 * flake)
    c = mix(c, C(176, 158, 124), 0.30 * up[k]); c = mix(c, C(126, 110, 74), 0.35 * sst(0.1, 0.6, nz(q, 5, 4, 444))); c, r, _ = dirt(q, c, 0.86 + 0.06 * sc, 0 * sc, 0.6 * sst(0.07, 0.0, q[:, 2] + 0.03 * nz(q, 20, 3, 445)), 26); K.put(k, c, r, 0.0, 0.0034 * sh * (1 - 0.8 * ends) + 0.0028 * np.clip(tube_, -0.6, 1) * ends - 0.0070 * flake); K.occ[k] = np.clip(0.55 + 0.6 * sh - 0.3 * flake, 0.35, 1)
    k = K.m("p_blade"); q = p[k]; x = q[:, 0] / 0.008; i = np.floor(x); f = x - i; g = np.sin(i * 12.9898) * 43758.5; g = g - np.floor(g); c = mix(C(206, 176, 116), C(228, 204, 152), g) * (1 + 0.10 * nz(P3(q[:, 0] * 900, q[:, 2] * 12, x * 0), 1.0, 3, 450))[:, None]; c = mix(c, C(150, 112, 66), 0.45 * sst(0.75, 0.95, np.sin(q[:, 2] * 60 + i * 2.1))); K.put(k, c, 0.72, 0.0, 0.0011 * np.sin(np.pi * f))

    # ---- sandstone boulder
    k = K.m("boulder"); q, nn = p[k], n[k]; warp = 0.030 * nz(q, 2.6, 3, 459); st = q @ np.array([0.18, 0.10, 0.97], np.float32) + warp; o_ = st * 0
    bed = nz(P3(q[:, 0] * 1.2, q[:, 1] * 1.2, st * 17), 1.0, 5, 460, gain=0.6); thin = nz(P3(q[:, 0] * 2, q[:, 1] * 2, st * 62), 1.0, 3, 458); g1 = nz(q, 8, 6, 461, gain=0.58); g2 = nz(q, 150, 4, 462); rg_ = nr(q, 6.5, 5, 472); side = 1 - np.abs(nn[:, 2]) ** 2
    seam = (1 - sst(0.0, 0.045, np.abs(nz(P3(q[:, 0] * 1.0, q[:, 1] * 1.0, st * 7.5), 1.0, 3, 463)))) * side * sst(-0.25, 0.2, nz(q, 3.0, 3, 464)); f1, f2, cid = nw(P3(q[:, 0], q[:, 1], st * 1.5) + 0.010 * nz(q, 22, 3, 473)[:, None], 24.0, 465); hole = sst(0.36, 0.16, f1) * (cid > 0.35) * sst(0.02, 0.35, nz(q, 3.2, 3, 474) + 0.15) * side
    c = mix(C(186, 156, 118), C(138, 108, 76), sst(-0.35, 0.35, bed + 0.35 * g1)) * (1 + 0.16 * g2 + 0.10 * thin * side + 0.10 * nz(q, 700, 2, 466))[:, None]; c = mix(c, C(148, 96, 58), 0.55 * sst(0.10, 0.45, nz(P3(q[:, 0] * 3, q[:, 1] * 3, st * 9), 1.0, 5, 467)) * side); c = mix(c, C(196, 176, 146), 0.35 * sst(0.1, 0.5, nz(q, 5.5, 5, 475)))
    dark = np.clip(0.80 * seam + 0.85 * hole + 0.55 * sst(0.05, -0.45, g1 + 0.4 * rg_) + 0.9 * np.clip(0.85 - K.fine[k], 0, 1), 0, 0.92); c = mix(c, C(92, 70, 50), dark)
    f1, f2, cid = nw(q + 0.03 * nz(q, 26, 4, 468)[:, None], 8.0, 469); li = sst(0.40, 0.30, f1 + 0.16 * nz(q, 60, 4, 470)) * (cid > 0.55) * sst(0.0, 0.5, nn[:, 2] + 0.5 * g1); c = mix(c, mix(C(150, 146, 112), C(120, 118, 96), sst(0.3, 0.0, f1)) * (1 + 0.22 * nz(q, 230, 3, 471))[:, None], 0.62 * li); c = mix(c, C(168, 150, 122), 0.30 * up[k] * (1 - li)); w = 1 - sst(0.002, 0.014, K.cx[k] * (1 + nz(q, 30, 3, 476))); c = mix(c, C(198, 174, 138), 0.32 * w)
    K.put(k, c, 0.90 + 0.05 * g2, 0.0, 0.0065 * g1 + 0.0040 * bed * side + 0.0012 * thin * side + 0.0035 * rg_ + 0.0008 * g2 - 0.0060 * seam - 0.0085 * hole + 0.0005 * li); K.occ[k] = np.clip(1 - 0.45 * seam - 0.55 * hole, 0.3, 1)
    K.write("props_b", tint=K.part("POLE_W", "ARM_W", "TIMBER", "BLOCK_W", "FENCE_W", "HAY_SIDE", "HAY_TOP", "HAY_BLADE", "ROCK_S")); log(f"paint B {time.time() - t0:.0f}s")


def lookup(cv, im, x, y):
    """sample a canvas (origin in the middle, y down, metres)"""
    return map_coordinates(np.asarray(im, np.float32), [(np.asarray(y) + cv.h / 2) * cv.ppu - 0.5, (np.asarray(x) + cv.w / 2) * cv.ppu - 0.5], order=1, mode="nearest").astype(np.float32)


# ---------------------------------------------------------------- sign artwork: every function returns black coverage on a canvas in metres, y down
def _dia(cv):
    a, b, r = (cv.X + cv.Y) * math.sqrt(0.5), (cv.Y - cv.X) * math.sqrt(0.5), 0.048; qx, qy = np.abs(a) - (DIA / 2 - r), np.abs(b) - (DIA / 2 - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def _rim(cv, d, m, b):
    return np.minimum(cv.cov(d + m), 1 - cv.cov(d + m + b))


def _mx(*a):
    o = a[0]
    for q in a[1:]: o = np.maximum(o, q)
    return o


def _pts(*a):
    return np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in a])


def art_turn(cv):                                                      # one hard corner to the left
    return _mx(_rim(cv, _dia(cv), 0.0127, 0.0200), cv.stroke(_pts((0.112, 0.235), (0.112, -0.012), arc(0.042, -0.012, 0.070, 0, -90, 12), (-0.080, -0.082)), 0.088, caps="butt"), cv.poly([(-0.250, -0.082), (-0.066, -0.208), (-0.066, 0.044)]))


def art_hairpin(cv):                                                   # up, round and back down
    return _mx(_rim(cv, _dia(cv), 0.0127, 0.0200), cv.stroke(_pts((0.128, 0.235), (0.128, -0.070), arc(0.016, -0.070, 0.112, 0, -180, 30), (-0.096, 0.045)), 0.080, caps="butt"), cv.poly([(-0.096, 0.215), (-0.214, 0.036), (0.022, 0.036)]))


def art_winding(cv):                                                   # first to the left
    from scipy.interpolate import CubicSpline
    y = [0.270, 0.235, 0.125, 0.010, -0.090, -0.145]; f = CubicSpline(y[::-1], [0.0, 0.004, 0.062, -0.058, 0.040, 0.052], bc_type="natural"); t = np.linspace(0.270, -0.145, 60)
    return _mx(_rim(cv, _dia(cv), 0.0127, 0.0200), cv.stroke(np.stack([f(t), t], 1), 0.066, caps="butt"), cv.poly([(0.0, -0.300), (-0.098, -0.130), (0.098, -0.130)]))


def art_grade(cv):                                                     # lorry on a wedge, downhill to the right
    a = math.atan2(0.150, 0.50); ca, sa = math.cos(a), math.sin(a); L = lambda P: [(-0.005 + s * ca + t * sa, 0.0935 + s * sa - t * ca) for s, t in P]
    w = cv.poly([(-0.262, 0.0165), (0.262, 0.1735), (0.262, 0.186), (-0.262, 0.186)]); body = _mx(cv.poly(L([(-0.215, 0.056), (0.028, 0.056), (0.028, 0.196), (-0.215, 0.196)])), cv.poly(L([(-0.215, 0.036), (0.150, 0.036), (0.150, 0.060), (-0.215, 0.060)])), cv.poly(L([(0.040, 0.050), (0.150, 0.050), (0.150, 0.100), (0.128, 0.106), (0.104, 0.166), (0.040, 0.166)])))
    body = np.minimum(body, 1 - cv.poly(L([(0.058, 0.108), (0.110, 0.108), (0.093, 0.150), (0.058, 0.150)])))
    for s in (-0.165, -0.098, 0.100):
        x, y = L([(s, 0.030)])[0]; body = np.minimum(body, 1 - cv.cov(cv.circle(x, y, 0.0355))); body = np.maximum(body, cv.cov(cv.circle(x, y, 0.0275)))
    return _mx(_rim(cv, _dia(cv), 0.0127, 0.0200), np.where(w > 0, np.maximum(w, 0), body))


def art_speed(cv):
    d = cv.rrect(0, 0, 24 * IN, 30 * IN, 0.038); return _mx(_rim(cv, d, 0.0100, 0.0160), text(cv, "SPEED", 0, -0.305, 0.104, 0.17, weight=0.165, sx=0.98), text(cv, "LIMIT", 0, -0.163, 0.104, 0.17, weight=0.165, sx=0.98), text(cv, "35", 0, -0.012, 0.290, 0.16, weight=0.170, sx=1.02))


def art_chev(cv):
    return cv.poly([(-0.182, -0.272), (0.004, -0.272), (0.186, 0.0), (0.004, 0.272), (-0.182, 0.272), (0.000, 0.0)])


def _plq(w, h, *rows):
    def f(cv):
        o = _rim(cv, cv.rrect(0, 0, w * IN, h * IN, 0.030), 0.0095, 0.0130)
        for t, y, hh, sx, wt in rows: o = np.maximum(o, text(cv, t, 0, y, hh, 0.17, weight=wt, sx=sx))
        return o
    return f


FACES = {   # artwork, sheeting colour, faded colour, seed, fade, bolts, how clean
    "turn": (art_turn, (214, 162, 44), (222, 184, 102), 500, 0.34, (-0.29, 0.29)), "hairpin": (art_hairpin, (216, 160, 40), (220, 180, 94), 520, 0.22, (-0.29, 0.29)), "winding": (art_winding, (208, 154, 46), (222, 190, 122), 540, 0.62, (-0.29, 0.29)), "grade": (art_grade, (214, 164, 46), (224, 188, 110), 560, 0.42, (-0.29, 0.29)),
    "speed": (art_speed, (214, 209, 196), (206, 192, 164), 580, 0.35, (-0.27, 0.27)), "chev": (art_chev, (216, 162, 40), (222, 184, 98), 600, 0.26, (-0.20, 0.20)),
    "plq_15": (_plq(18, 18, ("15", -0.168, 0.205, 1.05, 0.175), ("MPH", 0.082, 0.082, 1.0, 0.175)), (214, 160, 42), (220, 182, 98), 620, 0.30, (-0.15, 0.15)), "plq_20": (_plq(18, 18, ("20", -0.168, 0.205, 1.0, 0.175), ("MPH", 0.082, 0.082, 1.0, 0.175)), (214, 162, 44), (222, 186, 104), 640, 0.40, (-0.15, 0.15)),
    "plq_8": (_plq(24, 12, ("8% GRADE", -0.053, 0.106, 0.76, 0.170)), (212, 160, 46), (222, 188, 112), 660, 0.45, (-0.085, 0.085)), "plq_next": (_plq(24, 18, ("NEXT 2", -0.150, 0.124, 0.90, 0.170), ("MILES", 0.030, 0.124, 0.95, 0.170)), (208, 156, 48), (222, 190, 120), 680, 0.58, (-0.15, 0.15))}


def _seg_d(x, z, a, b):
    ex, ez = b[0] - a[0], b[1] - a[1]; t = np.clip(((x - a[0]) * ex + (z - a[1]) * ez) / (ex * ex + ez * ez + 1e-12), 0, 1); return np.hypot(x - a[0] - t * ex, z - a[1] - t * ez), t


def paint_face(K, key):
    art, base, pale, sd, fade, bolts = FACES[key]; k = K.m("face_" + key); q = K.tx.p[k]; x, z = q[:, 0], q[:, 2]; ol = np.array(SIGN[key][0]); W, H = np.ptp(ol[:, 0]) + 0.02, np.ptp(ol[:, 1]) + 0.02; e = K.cx[k]; rng = np.random.default_rng(sd); o_ = x * 0
    cv = Canvas(W, H, 1500, "center"); ink = lookup(cv, art(cv), x, -z)
    f1, f2, cid = nw(P3(x, z, o_ + sd), 105.0, sd); cell = sst(0.03, 0.20, f2 - f1); fd = np.clip(fade + 0.38 * nz(q, 2.4, 4, sd + 1) + 0.34 * z / H, 0, 1)
    c = mix(C(*base), C(*pale), fd) * (1 + 0.05 * nz(q, 14, 4, sd + 2) + 0.03 * nz(q, 260, 2, sd + 3))[:, None]; c = c * (0.955 + 0.045 * cell)[:, None]
    # screen print: black that went grey-brown, rubbed through in places
    rub = 0.42 * sst(0.10, 0.50, nz(q, 9, 5, sd + 4)) + 0.55 * sst(0.34, 0.52, nz(q, 60, 3, sd + 5)); c = mix(c, mix(C(36, 34, 33), C(74, 68, 60), np.clip(fd * 0.75 + 0.2 * nz(q, 30, 4, sd + 6), 0, 1)), ink * (1 - 0.40 * np.clip(rub, 0, 1)))
    r = 0.33 + 0.24 * fd + 0.05 * nz(q, 26, 3, sd + 7) + 0.06 * ink; m = np.zeros(len(q), np.float32); h = 0.0010 * nz(q, 3.6, 3, sd + 8) + 0.000025 * cell + 0.00005 * nz(q, 45, 3, sd + 9)
    # rain marks run straight down, stronger under the bolts and along the upper edges
    s1 = nz(P3(x * 46, z * 1.2, o_ + 3), 1.0, 4, sd + 10); st_ = sst(0.05, 0.55, s1) * (0.30 + 0.70 * sst(-0.35, 0.45, nz(q, 4.5, 3, sd + 11))); c = mix(c, C(122, 104, 80), 0.36 * st_); r = mix(r, 0.75, 0.55 * st_)
    gr = np.zeros(len(q), np.float32)
    for zb in bolts:
        d = np.hypot(x, z - zb); gr = np.maximum(gr, 0.75 * np.exp(-(d / 0.018) ** 2) + 0.60 * np.exp(-((x - 0.004 * np.sin(z * 30)) / 0.0085) ** 2) * sst(0.0, -0.012, z - zb) * np.exp(np.minimum(z - zb, 0) / 0.10)); h = h - 0.0016 * np.exp(-(d / 0.030) ** 2)
    c, r, m, h = rust(q, c, r, m, h, gr * (0.65 + 0.8 * nz(q, 80, 3, sd + 12)), sd)
    # scratches from branches and gravel
    for i in range(20):
        a = np.array([rng.uniform(-W / 2, W / 2), rng.uniform(-H / 2, H / 2)]); t = rng.normal(0.35, 0.5); L = rng.uniform(0.04, 0.26) * W; b = a + L * np.array([math.cos(t), math.sin(t)]); d, tt = _seg_d(x, z + 0.008 * np.sin(x * 21 + i), a, b); w = rng.uniform(0.0006, 0.0014); s_ = np.exp(-(d / w) ** 2) * (0.35 + 0.65 * sst(-0.2, 0.3, nz(q, 40, 2, sd + 20 + i))) * sst(0, 0.1, tt) * sst(1.0, 0.8, tt)
        c = mix(c, C(196, 188, 170) if i % 3 else C(110, 98, 82), 0.42 * s_); r = mix(r, 0.7, 0.5 * s_); h = h - 0.00010 * s_
    # sheeting lifts at the edges and shows bare aluminium
    fl = sst(0.30, 0.40, nz(q, 26, 5, sd + 13) + 0.42 * np.exp(-e / 0.007)); fl = fl * sst(0.028, 0.012, e); c = mix(c, C(150, 152, 151) * (1 + 0.08 * nz(q, 120, 3, sd + 14))[:, None], fl); m = mix(m, 0.75, fl); r = mix(r, 0.48, fl); h = h - 0.00025 * fl
    c, r, m = dirt(q, c, r, m, 0.50 * sst(0.35, -0.55, z / H + 0.25 * nz(q, 7, 4, sd + 15)) * sst(-0.05, 0.45, nz(q, 38, 4, sd + 16)) + 0.35 * np.exp(-e / 0.0035), sd)
    if key == "winding":                                                                 # somebody's shotgun, years ago
        P = [(0.105 + rng.normal(0, 0.115), -0.035 + rng.normal(0, 0.110), rng.uniform(0.0034, 0.0048), 0) for _ in range(44)] + [(0.02 + rng.normal(0, 0.10), 0.05 + rng.normal(0, 0.10), rng.uniform(0.0052, 0.0064), 1) for _ in range(7)]
        for px, pz, rr, hole in P:
            d = np.hypot(x - px, z - pz); ragged = d * (1 + 0.35 * nz(q, 170, 2, sd + 17)); chip = sst(rr * 2.3, rr * 1.7, ragged); c = mix(c, C(134, 133, 129), 0.92 * chip); m = mix(m, 0.75, chip); r = mix(r, 0.52, chip)
            tail = 0.55 * np.exp(-((x - px) / (rr * 0.8)) ** 2) * sst(0.0, -rr, z - pz) * np.exp(np.minimum(z - pz, 0) / 0.045); c = mix(c, C(96, 78, 60), tail)
            h = h - (0.0042 if hole else 0.0024) * np.exp(-(d / (rr * 1.25)) ** 2) + 0.0008 * np.exp(-((d - rr * 1.9) / (rr * 0.6)) ** 2); core = sst(rr * 1.05, rr * 0.75, d); c = mix(c, C(32, 30, 29) if hole else C(96, 92, 86), core * (0.96 if hole else 0.55)); m = m * (1 - core * (1.0 if hole else 0.3)); r = mix(r, 0.92 if hole else 0.6, core)
    K.put(k, c, r, m, h)


def sticker_art(i, cv):
    """own designs, flat colours"""
    w, h, rd = STICKERS[i]; f = lambda col: np.broadcast_to(C(*col), cv.X.shape + (3,)).copy(); ov = lambda im, col, a: mix(im, C(*col), a); X, Y = cv.X, cv.Y
    if i == 0:                                                         # half sun on a road
        im = f((38, 46, 66)); d = cv.circle(0, 0.004, 0.026); im = ov(im, (226, 104, 48), np.minimum(cv.cov(d), cv.cov(Y - 0.004)))
        for y in (-0.004, -0.011): im = ov(im, (38, 46, 66), np.minimum(cv.cov(np.abs(Y - y) - 0.0009), cv.cov(d)))
        im = ov(im, (232, 214, 176), np.minimum(cv.cov(np.abs(X) - 0.0030 - 0.35 * (Y - 0.007)), np.minimum(cv.cov(0.007 - Y), cv.cov(cv.circle(0, 0, 0.0385))))); return ov(im, (232, 214, 176), cv.cov(np.abs(cv.circle(0, 0, 0.0395)) - 0.0012))
    if i == 1: im = f((214, 74, 36)); return ov(im, (240, 226, 196), _mx(text(cv, "RIDE TILL DARK", 0, -0.0085, 0.017, 0.17, weight=0.18, sx=0.72), cv.cov(np.abs(cv.rrect(0, 0, w - 0.007, h - 0.007, 0.004)) - 0.0007)))
    if i == 2:                                                         # stripes and a bend
        im = f((234, 216, 178))
        for y0, y1, col in ((0.004, 0.012, (226, 156, 60)), (0.012, 0.020, (212, 92, 46)), (0.020, 0.028, (140, 58, 58)), (0.028, 0.05, (52, 56, 78))): im = ov(im, col, np.minimum(cv.cov(y0 - Y), cv.cov(Y - y1)))
        im = ov(im, (44, 42, 44), text(cv, "DUSKLINE", 0, -0.024, 0.0165, 0.16, weight=0.19, sx=0.88)); return ov(im, (234, 216, 178), cv.stroke(np.stack([0.012 * np.sin(np.linspace(0, 5.5, 30)), np.linspace(0.006, 0.040, 30)], 1), 0.0035))
    if i == 3: im = f((46, 108, 112)); return ov(im, (238, 230, 208), _mx(text(cv, "LOW TIDE", 0, -0.0080, 0.016, 0.17, weight=0.18, sx=0.92), cv.cov(np.abs(cv.rrect(0, 0, w - 0.006, h - 0.006, 0.0185)) - 0.0008)))
    if i == 4:                                                         # name tag with a marker scrawl
        im = f((232, 228, 216)); im = ov(im, (52, 62, 128), np.maximum(cv.cov(Y + 0.030), cv.cov(0.044 - Y))); t = np.linspace(0, 1, 90); s_ = np.stack([-0.028 + 0.054 * t + 0.006 * np.sin(t * 31), 0.006 + 0.013 * np.sin(t * 23) * (1 - 0.5 * t)], 1); im = ov(im, (40, 38, 40), cv.stroke(s_, 0.0024)); return ov(im, (232, 228, 216), text(cv, "HELLO", 0, -0.0445, 0.0095, 0.17, weight=0.18))
    im = f((42, 40, 42)); return ov(im, (226, 170, 46), _mx(text(cv, "8% IS FLAT", 0, -0.0075, 0.015, 0.17, weight=0.18, sx=0.76), cv.cov(np.abs(cv.rrect(0, 0, w - 0.005, h - 0.005, 0.003)) - 0.0006)))


def coat(q, e, seed, t=0.30, f=20.0, w=0.006):
    """where paint has come off: (gone, raised rim), wear gathers on edges"""
    n_ = nz(q, f, 5, seed) + 0.60 * np.exp(-e / w); return sst(t, t + 0.03, n_), sst(t - 0.10, t - 0.01, n_) * (1 - sst(t, t + 0.03, n_))


def paint_a():
    t0 = time.time(); K = Skin("a"); tx = K.tx; p, n = tx.p, tx.n; up = np.clip(n[:, 2], 0, 1)
    for key in FACES: paint_face(K, key)
    # ---- back of the sheets: mill finish along the edge, chalk and drips that stay direction-free (diamonds read this turned by 45 degrees)
    k = K.m("back"); q = p[k]; x, z = q[:, 0], q[:, 2]; o_ = x * 0; ln = nz(P3(x * 1.5, z * 260, o_), 1.0, 3, 700); bl = nz(q, 5, 5, 701); c = C(152, 155, 155)[None] * (1 + 0.05 * ln + 0.10 * bl)[:, None]; ch = sst(0.05, 0.45, nz(q, 16, 5, 702)); c = mix(c, C(174, 173, 166), 0.45 * ch); c = mix(c, C(118, 108, 94), 0.45 * sst(0.10, 0.50, nz(q, 9, 5, 703)))
    r = 0.44 + 0.06 * ln + 0.16 * ch; m = 0.80 - 0.40 * ch; h = 0.0008 * nz(q, 4, 3, 704) + 0.00001 * ln; cv = Canvas(0.080, 0.052, 1500, "center"); u_, v_ = x - 0.17, z + 0.15                                                    # maker's decal: nobody can read it any more
    d1 = np.maximum(np.abs(u_) - 0.036, np.abs(v_) - 0.022); dec = sst(0.0008, -0.0008, d1 + 0.004 * nz(q, 120, 3, 705)); ln_ = sst(0.35, 0.2, np.abs(np.mod(v_ / 0.0085, 1) - 0.5)) * (nz(P3(x * 130, np.floor(v_ / 0.0085), o_), 1.0, 1, 706) > -0.12) * (np.abs(u_) < 0.030) * (np.abs(v_) < 0.017); c = mix(c, mix(C(206, 200, 184), C(92, 84, 78), 0.8 * ln_), 0.92 * dec); m = m * (1 - dec); r = mix(r, 0.6, dec); K.put(k, c, r, m, h)
    k = K.part("ALU_RIM"); q = p[k]; K.put(k, C(156, 158, 157)[None] * (1 + 0.10 * nz(q, 300, 3, 710))[:, None], 0.42, 0.85, 0.00004 * nz(q, 400, 2, 711))
    k = K.part("CABLE"); q = p[k]; K.put(k, C(52, 50, 49)[None] * (1 + 0.16 * nz(q, 90, 4, 712))[:, None], 0.62, 0.0, 0.00005 * nz(q, 200, 3, 713))
    # ---- stickers
    for i in range(6):
        k = K.m(f"sticker_{i}"); q = p[k]; w, h_, rd = STICKERS[i]; cv = Canvas(w + 0.004, h_ + 0.004, 5000, "center"); im = sticker_art(i, cv); c = np.stack([lookup(cv, im[..., j], q[:, 0], -q[:, 2]) for j in range(3)], 1); g = c.mean(1, keepdims=True); c = mix(c, 0.35 * g + 0.65 * c, 0.8); c = mix(c, C(214, 204, 184), 0.22 + 0.12 * nz(q, 30, 3, 720 + i))
        wr = nz(q, 70, 4, 730 + i); tear = sst(0.20, 0.26, nz(q, 26, 4, 740 + i) + 0.35 * np.exp(-K.cx[k] / 0.004)); c = mix(c, C(196, 188, 172) * (1 + 0.10 * wr)[:, None], 0.9 * tear); r = np.full(len(q), 0.42, np.float32) + 0.1 * wr + 0.35 * tear; c, r, m = dirt(q, c, r, 0 * r, 0.30 * sst(0.0, 0.5, wr) + 0.35 * np.exp(-K.cx[k] / 0.0015), 740 + i); K.put(k, c, r, 0.0, 0.00012 * wr - 0.00015 * tear)
    # ---- cone
    k = K.m("cone_body"); q = p[k]; z = q[:, 2]; th = np.arctan2(q[:, 1], q[:, 0]); sun = 0.5 + 0.5 * np.cos(th - 0.6); c = mix(C(222, 84, 28), C(230, 128, 74), np.clip(0.15 + 0.45 * sun + 0.35 * nz(q, 5, 4, 750), 0, 1)) * (1 + 0.04 * nz(q, 90, 3, 751))[:, None]; r = 0.46 + 0.14 * sun + 0.05 * nz(q, 40, 3, 752); h = 0.0006 * nz(q, 9, 3, 753)
    for a, b in ((0.452, 0.600), (0.300, 0.402)):
        zz = z + 0.003 * np.sin(th + a * 9); bd = sst(a - 0.0010, a + 0.0010, zz) * sst(b + 0.0010, b - 0.0010, zz); f1, f2, cid = nw(q, 150.0, 754); w = mix(C(216, 213, 204), C(196, 186, 164), np.clip(0.4 + 0.8 * nz(q, 12, 4, 755), 0, 1)) * (0.94 + 0.06 * sst(0.03, 0.2, f2 - f1))[:, None]; gone = sst(0.30, 0.38, nz(q, 24, 5, 756) + 0.25 * np.exp(-np.minimum(np.abs(zz - a), np.abs(zz - b)) / 0.006)); bd = bd * (1 - gone); c = mix(c, w, bd); r = mix(r, 0.36, bd); h = h + 0.00035 * bd
    sc = sst(0.16, 0.42, nz(P3(th * 2.2 + z * 6, z * 46 - th * 3, z * 0), 1.0, 4, 757)) * sst(0.60, 0.05, z) * sst(-0.15, 0.3, nz(q, 5, 3, 758)); c = mix(c, C(48, 45, 43), 0.62 * sc); r = mix(r, 0.72, sc); c, r, m = dirt(q, c, r, 0 * r, np.clip(0.75 * sst(0.20, 0.03, z + 0.05 * nz(q, 16, 4, 759)) + 0.30 * sst(0.05, 0.5, nz(q, 26, 5, 760)) + 0.8 * sst(0.690, 0.660, z) * (n[k][:, 2] < -0.2), 0, 0.85), 761, (112, 96, 78)); K.put(k, c, r, 0.0, h)
    k = K.m("cone_base"); q = p[k]; g = nz(q, 60, 4, 765); c = C(50, 47, 45)[None] * (1 + 0.16 * g)[:, None]; w = 1 - sst(0.001, 0.010, K.cx[k]); c = mix(c, C(96, 88, 78), 0.5 * w); c, r, m = dirt(q, c, np.full(len(q), 0.80, np.float32), 0 * g, np.clip(0.42 * up[k] + 0.35 * nz(q, 14, 4, 766) + 0.6 * np.clip(0.9 - K.fine[k], 0, 1), 0, 0.85), 767, (128, 108, 84)); K.put(k, c, r, 0.0, 0.0004 * g + 0.0003 * nz(q, 260, 3, 768))
    # ---- flexible delineator
    k = K.part("DELIN"); q, nn = p[k], n[k]; z = q[:, 2]; x = q[:, 0] - 0.012 * (np.maximum(z, 0) / 1.2) ** 2; front = nn[:, 1] < 0; c = mix(C(214, 211, 202), C(198, 186, 160), np.clip(0.35 + 0.7 * nz(q, 6, 4, 770), 0, 1)) * (1 + 0.03 * nz(P3(x * 300, z * 8, x * 0), 1.0, 3, 771))[:, None]; r = 0.50 + 0.08 * nz(q, 30, 3, 772); h = 0.00005 * nz(P3(x * 300, z * 8, x * 0), 1.0, 3, 771)
    d = np.maximum(np.abs(x) - 0.037, np.abs(z - 1.085) - 0.100); rf = sst(0.0008, -0.0008, d) * front; g = np.maximum(np.abs(np.mod(x / 0.009, 1) - 0.5), np.abs(np.mod((z + (np.floor(x / 0.009) % 2) * 0.0045) / 0.009, 1) - 0.5)) * 2; c = mix(c, mix(C(236, 160, 44), C(206, 120, 30), sst(0.55, 1.0, g)), rf); r = mix(r, 0.27, rf); h = h + rf * (0.0008 - 0.00025 * g); c = mix(c, C(92, 84, 76), 0.8 * sst(0.0018, 0.0002, np.abs(d)) * front)
    sc = sst(0.10, 0.40, nz(P3(x * 26, z * 5 + x * 30, x * 0), 1.0, 4, 773)) * sst(0.95, 0.30, z) * sst(0.05, 0.16, z); c = mix(c, C(58, 54, 52), 0.72 * sc); r = mix(r, 0.75, sc); c, r, m = dirt(q, c, r, 0 * r, np.clip(0.9 * sst(0.24, 0.0, z + 0.07 * nz(q, 14, 4, 774)) + 0.25 * sst(0.0, 0.5, nz(P3(x * 60, z * 2, x * 0), 1.0, 4, 775)), 0, 0.9), 776); K.put(k, c, r, 0.0, h)
    # ---- mailbox: teal paint over zinc, chipped at every edge
    zc_, zr, zm, zh = galv(p, 780, 140.0, 0.6)
    for nm in ("MAIL_BODY", "MAIL_DOOR"):
        k = K.part(nm); q, nn = p[k], n[k]; e = np.minimum(K.cx[k], K.cc[k] + 0.004); gone, rim = coat(q, e, 781, 0.31, 21.0, 0.0045); fd = np.clip(0.30 + 0.45 * up[k] + 0.5 * nz(q, 7, 4, 782), 0, 1); c = mix(C(70, 108, 106), C(134, 152, 142), fd) * (1 + 0.05 * nz(q, 120, 3, 783))[:, None]; r = 0.42 + 0.28 * fd; h = 0.00006 * nz(q, 160, 3, 784)
        if nm == "MAIL_BODY":                                          # stick-on house number on both flanks
            s_ = np.sign(q[:, 0]); cv = Canvas(0.24, 0.10, 2500, "center"); a = lookup(cv, text(cv, "2817", 0, -0.027, 0.054, 0.22, weight=0.19), s_ * (q[:, 1] - 0.045), -(q[:, 2] - 0.066)) * (np.abs(nn[:, 0]) > 0.7) * (np.abs(q[:, 1] - 0.045) < 0.115) * (np.abs(q[:, 2] - 0.066) < 0.045); a = a * (1 - 0.7 * sst(0.2, 0.4, nz(q, 45, 4, 785))); c = mix(c, C(224, 214, 190), a); r = mix(r, 0.4, a); h = h + 0.0002 * a
        c = mix(c, mix(zc_[k], C(150, 150, 146), 0.4), gone); r = mix(r, zr[k], gone); m = zm[k] * gone; h = h - 0.00035 * gone + 0.00012 * rim; c = mix(c, C(196, 194, 178), 0.35 * rim); c, r, m, h = rust(q, c, r, m, h, np.clip(0.9 * gone * sst(-0.10, 0.30, nz(q, 60, 4, 786)) + 0.45 * sst(0.22, 0.5, nz(P3(q[:, 0] * 30, q[:, 1] * 30, q[:, 2] * 3), 1.0, 4, 787)) * sst(0.03, 0.0, q[:, 2] - 0.03), 0, 1), 11)
        c, r, m = dirt(q, c, r, m, np.clip(0.30 * up[k] * (0.6 + nz(q, 20, 4, 788)) + 0.8 * np.clip(0.75 - K.fine[k], 0, 1), 0, 0.7), 789, (142, 124, 100)); K.put(k, c, r, m, h)
    k = K.m("mail_flag"); q = p[k]; gone, rim = coat(q, K.cx[k], 791, 0.36, 40.0, 0.002); c = mix(C(192, 46, 30), C(206, 98, 76), np.clip(0.35 + 0.8 * nz(q, 14, 4, 792), 0, 1)); c = mix(c, zc_[k], gone); K.put(k, c, mix(0.46, zr[k], gone), zm[k] * gone, -0.0002 * gone)
    # ---- drum: park green over steel, rust on hoops and rims, stencil
    k = K.m("can_body"); q, nn = p[k], n[k]; z = q[:, 2]; th = np.arctan2(q[:, 0], -q[:, 1]); s_ = th * 0.292; hoop = np.exp(-((z - 0.289) / 0.012) ** 2) + np.exp(-((z - 0.593) / 0.012) ** 2) + sst(0.030, 0.004, z) + sst(0.848, 0.866, z); fd = np.clip(0.35 + 0.55 * nz(q, 3.5, 4, 800) + 0.2 * z, 0, 1); c = mix(C(50, 74, 56), C(104, 118, 92), fd) * (1 + 0.05 * nz(q, 90, 3, 801))[:, None]; r = 0.44 + 0.26 * fd; h = 0.00010 * nz(q, 60, 3, 802)
    cv = Canvas(0.56, 0.26, 1600, "center"); a = _mx(text(cv, "COUNTY", 0, -0.105, 0.088, 0.22, weight=0.17, sx=0.88), text(cv, "PARK", 0, 0.018, 0.088, 0.24, weight=0.17, sx=0.98)); br = np.abs(np.mod(cv.X / 0.0367 + 0.5, 1.0) - 0.5) * 0.0367; a = np.minimum(a, 1 - cv.cov(np.maximum(br - 0.0022, np.minimum(np.abs(cv.Y + 0.061), np.abs(cv.Y - 0.062)) - 0.052)) * 0.9); st_ = lookup(cv, a, s_, -(z - 0.441)) * (np.abs(s_) < 0.27) * (np.abs(z - 0.441) < 0.125); st_ = st_ * (1 - 0.75 * sst(0.0, 0.35, nz(q, 34, 5, 803))); c = mix(c, C(214, 206, 184), 0.92 * st_); r = mix(r, 0.62, st_)
    n_ = nz(q, 13, 6, 804) + 0.34 * np.clip(hoop, 0, 1); gone = sst(0.32, 0.36, n_); rim = sst(0.22, 0.31, n_) * (1 - gone); run_ = sst(0.10, 0.50, nz(P3(np.cos(th) * 12, np.sin(th) * 12, z * 1.1), 1.0, 4, 805)) * (np.exp(-np.maximum(0.284 - z, 0) / 0.09) * (z < 0.284) + np.exp(-np.maximum(0.588 - z, 0) / 0.09) * (z < 0.588) * (z > 0.30) + 0.8 * sst(0.70, 0.86, z)); c, r, m, h = rust(q, c, r, 0 * r, h, np.clip(gone + 0.55 * rim + 0.62 * run_, 0, 1), 12); h = h - 0.0004 * gone + 0.0002 * rim; bare = sst(0.42, 0.52, n_) * np.clip(hoop, 0, 1); c = mix(c, C(140, 134, 126), 0.55 * bare); m = 0.7 * bare; r = mix(r, 0.45, bare)
    c, r, m = dirt(q, c, r, m, np.clip(0.85 * sst(0.20, 0.0, z + 0.07 * nz(q, 12, 4, 806)) + 0.25 * sst(0.0, 0.5, nz(q, 9, 4, 807)), 0, 0.88), 808, (132, 112, 86)); K.put(k, c, r, m, h)
    k = K.m("can_bag"); q, nn = p[k], n[k]; th = np.arctan2(q[:, 1], q[:, 0]); cr = nr(P3(np.cos(th) * 2.4, np.sin(th) * 2.4, q[:, 2] * 5), 2.2, 5, 810); f = nz(P3(np.cos(th) * 9, np.sin(th) * 9, q[:, 2] * 5), 1.0, 4, 811); c = C(44, 44, 46)[None] * (1 + 0.20 * f)[:, None]; fold = nz(P3(np.cos(th) * 16, np.sin(th) * 16, q[:, 2] * 1.6), 1.0, 3, 814); c, r, m = dirt(q, c, 0.40 + 0.10 * f, 0 * f, np.clip(0.30 * up[k] + 0.22 * nz(q, 14, 4, 812), 0, 0.5), 813, (128, 112, 90)); K.put(k, c, r, 0.0, 0.0022 * cr + 0.0014 * f + 0.0020 * fold)
    # ---- transformer
    for key in ("xf_can", "xf_lid"):
        k = K.m(key); q, nn = p[k], n[k]; z = q[:, 2]; th = np.arctan2(q[:, 0], -q[:, 1]); s_ = th * 0.222; fd = np.clip(0.45 + 0.5 * nz(q, 4, 4, 820), 0, 1); c = mix(C(128, 134, 136), C(166, 168, 164), fd) * (1 + 0.04 * nz(q, 100, 3, 821))[:, None]; r = 0.40 + 0.22 * fd; h = 0.0004 * nz(q, 10, 3, 822)
        if key == "xf_can":
            cv = Canvas(0.30, 0.22, 1600, "center"); a = _mx(text(cv, "25", 0, -0.085, 0.105, 0.2, weight=0.17), text(cv, "7200", 0, 0.045, 0.030, 0.22, weight=0.17)); a = lookup(cv, a, s_ - 0.02, -(z - 0.33)) * (np.abs(s_ - 0.02) < 0.145) * (np.abs(z - 0.33) < 0.105); c = mix(c, C(44, 46, 48), a * (1 - 0.5 * sst(0.1, 0.4, nz(q, 40, 4, 823))))
            d1 = np.maximum(np.abs(s_ + 0.20) - 0.030, np.abs(z - 0.42) - 0.042); pl = sst(0.0008, -0.0008, d1); c = mix(c, C(168, 168, 162) * (1 + 0.1 * nz(P3(s_ * 60, z * 300, z * 0), 1.0, 2, 824))[:, None], pl); r = mix(r, 0.42, pl); h = h + 0.0006 * pl
        e = K.cx[k]; gone, rim = coat(q, e, 825, 0.33, 17.0, 0.006); run_ = sst(0.06, 0.45, nz(P3(np.cos(th) * 13, np.sin(th) * 13, z * 1.0), 1.0, 4, 826)) * (sst(0.35, 0.72, z) + 0.8 * sst(0.16, 0.02, z)); c, r, m, h = rust(q, c, r, 0 * r, h, np.clip(gone + 0.4 * rim + 0.60 * run_, 0, 1), 13); wh = sst(0.38, 0.5, nz(P3(np.cos(th) * 10, np.sin(th) * 10, z * 0.8 + 5), 1.0, 3, 827)) * (z > 0.25); c = mix(c, C(214, 210, 200), 0.62 * wh)
        c, r, m = dirt(q, c, r, m, 0.40 * up[k] * (0.6 + nz(q, 14, 4, 828)) + 0.8 * np.clip(0.7 - K.fine[k], 0, 1), 829); K.put(k, c, r, m, h)
    k = K.part("XF_FIT"); q = p[k]; c, r, m, h = galv(q, 830, 150.0, 0.6); c, r, m, h = rust(q, c, r, m, h, np.clip(0.8 * sst(0.0, 0.40, nz(q, 60, 4, 831)), 0, 0.9), 14); K.put(k, c, r, m, h)
    k = K.part("PORC_GREY"); q = p[k]; c = C(158, 166, 166)[None] * (1 + 0.05 * nz(q, 30, 4, 835))[:, None]; c, r, m = dirt(q, c, np.full(len(q), 0.14, np.float32), 0 * q[:, 0], np.clip(0.45 * up[k] + 0.9 * np.clip(0.75 - K.fine[k], 0, 1) + 0.25 * nz(q, 40, 4, 836), 0, 0.8), 837, (138, 122, 102)); K.put(k, c, r, 0.0, 0.0)
    # ---- end of the guard rail: zinc boxes and the striped plate
    k = K.part("BUFFER"); q = p[k]; e = np.minimum(K.cx[k], 0.03); c, r, m, h = galv(q, 840, 60.0, 0.65); c, r, m, h = rust(q, c, r, m, h, np.clip(0.95 * edge_rust(q, e, 841, 0.008, 26.0) + 0.75 * sst(0.26, 0.42, nz(P3(q[:, 0] * 11, q[:, 1] * 11, q[:, 2] * 5), 1.0, 6, 842)) + 0.75 * np.clip(0.8 - K.fine[k], 0, 1) * sst(-0.3, 0.3, nz(q, 9, 4, 845)), 0, 0.92), 15)
    run = sst(0.12, 0.34, nz(P3(q[:, 0] * 34, q[:, 1] * 34, q[:, 2] * 1.4), 1.0, 5, 846)) * (np.abs(n[k][:, 2]) < 0.5); c = mix(c, C(106, 99, 90), 0.45 * run); h = h + 0.0010 * nz(q, 5, 3, 847); c, r, m = dirt(q, c, r, m, np.clip(0.60 * sst(0.17, 0.0, q[:, 2] + 0.10 * nz(q, 16, 5, 843)) + 0.32 * up[k], 0, 0.85), 844); K.put(k, c, r, m, h)
    k = K.part("OBJMARK"); q = p[k]; x, z = q[:, 0], q[:, 2] - RAIL_H; e = K.cx[k]; st_ = np.mod((z - x) * math.sqrt(0.5) / 0.1016 / 1.0, 1.0); ink = sst(0.0, 0.012, st_) * sst(0.512, 0.500, st_); f1, f2, cid = nw(q, 105.0, 850); fd = np.clip(0.4 + 0.6 * nz(q, 5, 4, 851), 0, 1); c = mix(C(214, 160, 42), C(222, 184, 100), fd) * (0.955 + 0.045 * sst(0.03, 0.2, f2 - f1))[:, None]; c = mix(c, C(46, 43, 41), 0.94 * ink); r = 0.36 + 0.2 * fd; h = 0.0014 * nz(q, 7, 3, 852)
    gone, rim = coat(q, e, 853, 0.36, 15.0, 0.010); zc2, zr2, zm2, zh2 = galv(q, 854, 60.0, 0.6); c = mix(c, zc2, gone); r = mix(r, zr2, gone); m = zm2 * gone; h = h - 0.0003 * gone; rubm = sst(0.12, 0.42, nz(P3(x * 5, z * 60, x * 0), 1.0, 4, 855)) * np.exp(-((z + 0.05) / 0.10) ** 2); c = mix(c, C(52, 49, 47), 0.6 * rubm); c, r, m, h = rust(q, c, r, m, h, 0.8 * gone * sst(-0.1, 0.3, nz(q, 50, 4, 856)), 16); c, r, m = dirt(q, c, r, m, 0.5 * sst(0.05, -0.25, z + 0.08 * nz(q, 12, 4, 857)), 858); K.put(k, c, r, m, h)
    # ---- park sign: stained planks, routed letters filled with cream paint
    cv = Canvas(2.16, 0.86, 1100, "center"); fit = lambda t, y, hh, x0, x1, wt, tr=0.15: text(cv, t, (x0 + x1) / 2, y, hh, tr, weight=wt, sx=min(1.12, (x1 - x0) / text_width(t, hh, tr))); cy = lambda z_: 1.0 - z_
    a = _mx(fit("LAST LIGHT COVE", cy(1.345), 0.140, -0.33, 0.86, 0.165), fit("COUNTY PARK", cy(1.072), 0.104, -0.33, 0.50, 0.160), fit("BEACH ACCESS 2 MI", cy(0.787), 0.088, -0.33, 0.56, 0.165), cv.stroke([(0.63, cy(0.743)), (0.75, cy(0.743))], 0.018), cv.poly([(0.85, cy(0.743)), (0.74, cy(0.743) - 0.046), (0.74, cy(0.743) + 0.046)]))
    ex, ey = -0.615, cy(0.955); d = cv.circle(ex, ey, 0.155); sun = np.minimum(cv.cov(d), cv.cov(cv.Y - ey))
    for i in range(3): sun = np.minimum(sun, 1 - cv.cov(np.abs(cv.Y - (ey - 0.026 - 0.036 * i)) - 0.0065 + 0.0015 * i))
    a = _mx(a, sun); rays = [cv.stroke([(ex + 0.183 * math.cos(t), ey - 0.183 * math.sin(t)), (ex + 0.230 * math.cos(t), ey - 0.230 * math.sin(t))], 0.014) for t in np.radians(np.linspace(12, 168, 9))]; a = _mx(a, *rays)
    for i in range(3): xs = np.linspace(ex - 0.215 + 0.03 * i, ex + 0.215 - 0.03 * i, 50); a = np.maximum(a, cv.stroke(np.stack([xs, ey + 0.045 + 0.045 * i + 0.010 * np.sin((xs - ex) * 34 + i * 1.6)], 1), 0.013))
    a = np.maximum(a, np.minimum(cv.cov(np.abs(cv.rrect(0, 0, 2.02, 0.735, 0.03)) - 0.005), 1.0))
    k = K.part("SIGN_FACE"); q, nn = p[k], n[k]; z = q[:, 2]; pl = np.zeros(len(q), np.float32)
    for i in range(3): pl[K.m(f"plank_{i}")[k]] = i
    off = P3(0 * z, 0.31 * pl, 0.17 * pl); c, r, h, ck = wood(q + off, nn, (1, 0, 0), 860, ring=0.012, pith=(0.05, 0.10), grey=0.38, checks=0.70, brown=(98, 64, 42), silver=(140, 116, 92), knots=0.22); front = nn[:, 1] < -0.6; ink = lookup(cv, a, q[:, 0], 1.0 - z) * front; inn = lookup(cv, gaussian_filter(a, 5), q[:, 0], 1.0 - z)
    e = K.cx[k]; w = (1 - sst(0.001, 0.010, e * (1 + 0.8 * nz(q, 40, 3, 861)))); c = mix(c, C(166, 142, 114), 0.55 * w * (1 - ink)); c = mix(c, C(152, 136, 116), 0.40 * up[k]); wear = np.clip(0.9 * ck + 0.55 * sst(0.10, 0.42, nz(P3(q[:, 0] * 3, q[:, 1] * 3, z * 26), 1.0, 5, 862)), 0, 1); c = mix(c, mix(C(228, 214, 182), C(196, 176, 140), np.clip(0.4 + nz(q, 20, 4, 863), 0, 1)), ink * (1 - 0.72 * wear)); r = mix(r, 0.62, ink); h = h * (1 - 0.5 * ink) - 0.0070 * ink; K.occ[k] = 1 - 0.45 * ink * (1 - inn)
    for zb in (0.74, 1.02, 1.28):
        for xb in (-SIGN_BOLT, SIGN_BOLT): d = np.hypot(q[:, 0] - xb, z - zb); c, r, _, h = rust(q, c, r, 0 * r, h, front * (0.8 * np.exp(-(d / 0.024) ** 2) + 0.5 * np.exp(-((q[:, 0] - xb) / 0.010) ** 2) * sst(0, -0.02, z - zb) * np.exp(np.minimum(z - zb, 0) / 0.07)), 17)
    c, r, _ = dirt(q, c, r, 0 * r, 0.7 * np.clip(0.75 - K.fine[k], 0, 1), 864); K.put(k, c, r, 0.0, h)
    K.write("props_a"); log(f"paint A {time.time() - t0:.0f}s")


# =====================================================================================================================
#  previews in the light of the game
# =====================================================================================================================
def prop_materials():
    w = lambda f: os.path.join(W_, f); out = [material(nm, w(f"props_{a}_base.webp"), w(f"props_{a}_normal.jpg"), w(f"props_{a}_orm.jpg"), shader="standard", tint=a == "b") for nm, a in (("props_signs", "a"), ("props_wood_steel", "b"))]
    for m in out:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE": n.image.alpha_mode = "CHANNEL_PACKED"                # alpha is a mask here, not a cut-out
    return out


def dress(o, mats):
    pt = get_part(o); ina = np.isin(pt, list(IN_A)); o.data.materials.clear(); use = [m for m, on in zip(mats, (ina.any(), (~ina).any())) if on]
    for m in use: o.data.materials.append(m)
    o.data.polygons.foreach_set("material_index", np.where(ina | (len(use) == 1), 0, 1).astype(np.int32)); return o


SETS = {   # group -> [(prop, x, y, turn)], shots
    "signs": ([("sign_turn_l", -2.4, 0, 0), ("sign_hairpin_l", -1.2, 0, 0), ("sign_winding", 0, 0, 0), ("sign_grade", 1.2, 0, 0), ("sign_speed", 2.3, 0, 0), ("chevron", 3.2, 0, 0)], [dict(loc=(-1.2, -4.6, 1.3), tgt=(-1.25, 0, 1.55), lens=48), dict(loc=(1.9, -4.6, 1.3), tgt=(1.95, 0, 1.55), lens=48)]),
    "backs": ([("sign_turn_l", -2.4, 0, 0), ("sign_hairpin_l", -1.2, 0, 0), ("sign_winding", 0, 0, 0), ("sign_grade", 1.2, 0, 0), ("sign_speed", 2.3, 0, 0), ("chevron", 3.2, 0, 0)], [dict(loc=(-1.2, 4.6, 1.3), tgt=(-1.25, 0, 1.55), lens=48), dict(loc=(1.9, 4.6, 1.3), tgt=(1.95, 0, 1.55), lens=48)]),
    "signclose": ([("sign_winding", 0, 0, 0), ("sign_hairpin_l", 1.3, 0, 0)], [dict(loc=(0.55, -1.7, 1.5), tgt=(0.03, 0, 2.05), lens=50), dict(loc=(0.75, -1.3, 1.25), tgt=(1.32, 0, 1.72), lens=50)]),
    "rail": ([("guardrail", 0, 4, 0), ("guardrail", 0, 0, 0), ("guardrail", 0, -4, 0), ("guardrail_end", 0, -6, 0)], [dict(loc=(-2.4, 4.0, 1.3), tgt=(0.1, -1.5, 0.45), lens=40), dict(loc=(-1.7, -7.6, 1.1), tgt=(0.1, -5.6, 0.5), lens=45), dict(loc=(-0.9, 1.0, 0.9), tgt=(0.05, 1.95, 0.60), lens=45), dict(loc=(1.9, 2.6, 1.2), tgt=(0.1, 0.6, 0.45), lens=45)]),
    "pole": ([("pole_transformer", 0, 0, 0), ("pole", 5, 2, 0)], [dict(loc=(2.2, -6.0, 1.4), tgt=(1.2, 0, 4.9), lens=24), dict(loc=(1.8, -5.2, 5.6), tgt=(0.0, 0, 8.2), lens=50), dict(loc=(0.9, -1.6, 1.4), tgt=(0.0, 0, 1.45), lens=45), dict(loc=(-1.6, -3.0, 7.4), tgt=(-0.1, 0, 7.6), lens=60)]),
    "road": ([("cone", -1.0, 0, 20), ("delineator", -0.3, 0.2, 0), ("mailbox", 0.5, 0.3, 0), ("trash_can", 1.5, 0.3, 0)], [dict(loc=(0.2, -4.2, 1.2), tgt=(0.25, 0, 0.62), lens=50), dict(loc=(-0.2, -2.2, 0.8), tgt=(-0.65, 0, 0.45), lens=45), dict(loc=(-0.35, -1.6, 1.55), tgt=(0.5, 0.2, 1.12), lens=55), dict(loc=(2.2, -1.9, 1.25), tgt=(1.5, 0.3, 0.5), lens=45)]),
    "farm": ([("haybale", -1.2, 0, 15), ("fence", 1.5, 1.0, 0), ("fence", 4.5, 1.0, 0)], [dict(loc=(0.8, -4.2, 1.2), tgt=(0.7, 0.4, 0.45), lens=42), dict(loc=(-1.0, -1.9, 0.85), tgt=(-1.2, 0, 0.22), lens=45), dict(loc=(0.6, -1.0, 1.3), tgt=(0.1, 1.0, 0.75), lens=45), dict(loc=(2.0, 4.6, 1.2), tgt=(1.0, 0.4, 0.5), lens=42)]),
    "park": ([("boulder_sign", 0, 0, 0)], [dict(loc=(0.7, -4.4, 1.3), tgt=(0.0, 0, 0.72), lens=50), dict(loc=(-1.0, -1.9, 1.15), tgt=(-0.35, 0, 1.0), lens=45), dict(loc=(-2.2, -1.9, 0.8), tgt=(-1.0, 0, 0.35), lens=50), dict(loc=(1.6, 3.6, 1.3), tgt=(0.0, 0, 0.7), lens=50)])}


def stage_look(group="signs", sun=30, tag=""):
    reset(); kit = Kit(); P = placements(kit); mats = prop_materials(); items, shots = SETS[group]
    for i, (nm, x, y, a) in enumerate(items):
        o = dress(assemble(kit, P[nm + "_LOD0"], f"{nm}_{i}"), mats); o.matrix_world = T(x, y, 0) @ R("Z", a)
    for o in kit.G.values(): o.hide_render = True
    golden_hour(ground=group not in ("signs", "backs", "signclose", "rail"), sun_azimuth=float(sun), sun_elevation=11.5)
    if group in ("signs", "backs", "signclose", "rail"): asphalt_ground()
    shoot(os.path.join(W_, f"look_{group}{tag}.png"), shots, (620, 460), 2, 14)


# =====================================================================================================================
#  export
# =====================================================================================================================
def stage_export():
    reset(); kit = Kit(); P = placements(kit); mats = prop_materials(); X = []; tot = [0, 0]
    for n, items in P.items():
        o = dress(assemble(kit, items, n), mats); triangulate(o); at = o.data.attributes.get("part"); o.data.attributes.remove(at); o.data.name = n; X.append(o); tot[int(n[-1])] += tris(o)
    purge(list(kit.G.values())); bpy.context.view_layer.update()
    for o in X: log(f"{o.name:24s} {tris(o):6d} tris {len(o.data.vertices):6d} verts")
    log("LOD0", tot[0], "LOD1", tot[1]); dk.export_glb("props.glb", X)
    # the editable file: near level in front, far level behind it
    names = sorted({o.name[:-5] for o in X}); w = {n: max(1.2, max(o.dimensions.x for o in X if o.name.startswith(n + "_LOD"))) for n in names}; x = 0.0
    for n in names:
        x += w[n] / 2 + 0.4
        for o in X:
            if o.name[:-5] == n: o.location = (x, 0 if o.name.endswith("0") else 6.0, 0)
        x += w[n] / 2 + 0.4
    dk.save_blend("props.blend")


def main(argv):
    what = argv[0] if argv else "mesh"
    if what == "mesh": stage_mesh(argv[1:])
    if what == "ao": stage_ao()
    if what == "paint": (paint_a if argv[1] == "a" else paint_b)()
    if what == "look": stage_look(*argv[1:])
    if what == "export": stage_export()


if __name__ == "__main__":
    main(sys.argv[1:])
