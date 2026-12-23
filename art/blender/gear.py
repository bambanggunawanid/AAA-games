"""Duskline gear: public/assets/models/gear.glb  (wheel shoes, jet board, launcher, rocket, drone, crates, head lamp)

    export DK_WORK=... DK_LOCKS=...
    H="tools/heavy.sh /opt/blenv/bin/python art/blender/gear.py"
    $H mesh             # build every part, pack both atlases, remember the UVs
    $H shape [asset..]  # workbench sheet of the assembled pieces
    $H ao a ; $H ao b   # occlusion
    $H paint a ; $H paint b ; $H glow
    $H export           # gear.glb + gear.blend
    $H look <sheet>     # Cycles golden-hour sheets: skate board launcher drone crates small far final

Every distinct piece is a "master" with its own island in atlas A (what a rider wears) or B (what he carries and picks up);
the assets are lists of placed, possibly mirrored copies.  Far levels are built again with fewer segments and borrow the texels.
Numbers below are written as (x, f, z): x = rider's left, f = forward, z = up, metres.  V() turns that into Blender's -Y forward.
"""
from __future__ import annotations
import os, sys, math, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board as B
import props as PR
from board import *            # noqa: F401,F403   the hard-surface kit
from props import P3, rust, galv, dirt, wood
from scipy.interpolate import CubicSpline

SIZE = int(os.environ.get("GEAR_SIZE", 2048))                   # smaller only to try things out
NAMES = """URETH USIDE CORE_ BEAR_ ALU ALU_C STEEL_ BOLT_ PLATE CUPP FOAM WEB PLAST PADS RUB HOSE BRASS HEAT SCORCH PODP LIPS FAN SPIN TANKP GRIP_ PLY_ UNDER
TBASE TBUSH TNYL TCUP THANG LAMPB REFL TUBEP FLARE BORE STAPE HTAPE WGRIP SIGHTM BOXP RBODY RNOSE RFIN RNOZ CARBON SHELL BATT MOTOR COPPER GUNM CORDP ROTORB ROTORH
CWOOD CWFR CIRON CAPW DCASE DEDGE DCORN CAPD EPANEL EFRAME ETUBE CAPE WTREAD WSIDE WCORE""".split()
Q_ = {n: 300 + i for i, n in enumerate(NAMES)}
globals().update(Q_)
G_RKT, G_DRN, G_NRG, G_WARM, G_RED, G_LENS = range(500, 506)      # light sources: cells of the glow texture
LOW = False                                                       # far level: builders drop to fewer segments


def V(x, f, z): return Vector((x, -f, z))
def Tr(x, f, z): return T(x, -f, z)
def sg(n, lo=None):
    """segments: n for the near level, about 45 % for the far one"""
    return n if not LOW else max(3, int(round(n * 0.45))) if lo is None else lo


def aim(at, d, side=(1, 0, 0)):
    """matrix: local Z -> direction d (x, f, z), local X as close to `side` as it can, origin at `at`"""
    z = V(*d).normalized(); x = V(*side); x = x - z * x.dot(z)
    x = x.normalized() if x.length > 1e-6 else z.orthogonal().normalized(); y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4(); m.translation = V(*at); return m


# =====================================================================================================================
#  builders
# =====================================================================================================================
def lat(name, prof, segs=16, at=(0, 0, 0), d=(0, 1, 0), part=0, parts=None, phase=0.0, mm=True, low=None):
    """turned part, profile (r, h) in mm along direction d"""
    if LOW and low is not None: prof, parts = low
    o = lathe_uv(name, prof, sg(segs), "Z", part=part, parts=parts, phase=phase, scale=MM if mm else 1.0)
    return xf(o, aim(at, d))


def bx(name, size, at=(0, 0, 0), part=0, bev=0.0, M=None, segs=1):
    o = box(name, (size[0], size[1], size[2]), (0, 0, 0), part, 0 if LOW else bev, segs)
    if M is not None: xf(o, M)
    return smart_metric_uv(xf(o, Tr(*at)), 50)


def slab(name, poly, thick, plane="xf", at=0.0, part=0, bev=0.0, side_part=None):
    """flat plate: poly in the named plane, extruded +-thick/2 about `at` on the third axis"""
    n = len(poly); a, b = at - thick / 2, at + thick / 2
    f3 = {"xf": lambda p, h: V(p[0], p[1], h), "fz": lambda p, h: V(h, p[0], p[1]), "xz": lambda p, h: V(p[0], h, p[1])}[plane]
    vs = [f3(p, a) for p in poly] + [f3(p, b) for p in poly]
    F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    o = obj_from(name, vs, F, np.array([part] * 2 + [part if side_part is None else side_part] * n, np.int32)); fix_normals(o)
    if bev and not LOW: bevel(o, bev)
    return smart_metric_uv(o, 50)


def spline(pts, n, closed=False):
    P = np.array(pts, float)
    if closed: P = np.concatenate([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n + 1 if closed else n); q = CubicSpline(s, P, bc_type="periodic" if closed else "natural")(t)
    return q[:-1] if closed else q


def circ(r, segs, ph=0.0): return [(r * math.cos(2 * math.pi * (k + ph) / segs), r * math.sin(2 * math.pi * (k + ph) / segs)) for k in range(segs)]
def rect(w, t): return [(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (-w / 2, t / 2)]


def sweep(name, pts, prof, part=0, side=None, closed=False, caps=True, scale=None):
    """profile (s, n) carried along points (x, f, z); s lies along `side` (x, f, z) when given.  UVs: one strip in metres"""
    P = [V(*p) for p in pts]; n = len(P); k = len(prof); tg = []
    for i in range(n):
        a = P[(i - 1) % n] if closed or i else P[0]; b = P[(i + 1) % n] if closed or i < n - 1 else P[-1]; tg.append((b - a).normalized())
    vs = []; u = tg[0].orthogonal().normalized()
    for i in range(n):
        if side is not None:
            w = V(*side); s = (w - tg[i] * w.dot(tg[i])).normalized()
        else:
            if i: u = tg[i - 1].rotation_difference(tg[i]) @ u
            s = u
        m = s.cross(tg[i]); c = 1.0 if scale is None else scale[i]
        vs += [P[i] + s * (a * c) + m * (b * c) for a, b in prof]
    per = np.concatenate([[0], np.cumsum([math.dist(prof[j], prof[(j + 1) % k]) for j in range(k)])])
    L = [0.0]
    for i in range(1, n + (1 if closed else 0)): L.append(L[-1] + (P[i % n] - P[i - 1]).length)
    F, U = [], []
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for j in range(k):
            j2 = (j + 1) % k; F.append((i * k + j, i * k + j2, i2 * k + j2, i2 * k + j))
            U += [(per[j], L[i]), (per[j + 1], L[i]), (per[j + 1], L[i + 1]), (per[j], L[i + 1])]
    if caps and not closed:
        F.append(tuple(range(k - 1, -1, -1))); U += [(prof[j][0] + 5, prof[j][1]) for j in range(k - 1, -1, -1)]
        F.append(tuple((n - 1) * k + j for j in range(k))); U += [(prof[j][0] + 6, prof[j][1]) for j in range(k)]
    o = obj_from(name, vs, F, part, uvs=U)
    bm = bmesh.new(); bm.from_mesh(o.data); vol = bm.calc_volume(signed=True); bm.free()
    if vol < 0: o.data.flip_normals()
    return o


def pipe(name, pts, r, part, segs=8, n=None, closed=False, caps=True, scale=None):
    """bent tube through the points"""
    if n: pts = spline(pts, sg(n, max(3, n // 2)) if LOW else n, closed)
    return sweep(name, pts, circ(r, 4 if LOW else segs), part, closed=closed, caps=caps, scale=scale)


def shell(name, rings, part, closed=True, cap=True):
    """loft through rings of (x, f, z) points with smart UVs"""
    o = loft(name, [[V(*p) for p in r] for r in rings], part, closed_ring=closed, cap=(cap, cap)); return smart_metric_uv(o, 58)


def J(name, *objs): return merge(list(objs), name)


def wingnut(part, s=1.0):
    """stud end, hub and two bent wings; axis +Z, seat at 0"""
    L = [lathe_uv("h", [(7.5, 0), (7.5, 1.2), (5.2, 1.3), (4.4, 7.0), (2.6, 7.2), (2.4, 11), (0, 11.4)], sg(10, 5), "Z", part=part, scale=MM * s)]
    for sx in (1, -1):
        w = [(3.0, 1.6), (7.0, 3.6), (12.0, 9.5), (12.6, 13.2), (10.2, 14.2), (7.0, 11.0), (3.4, 6.8)]
        q = prism("w", [(sx * a * MM * s, b * MM * s) for a, b in (w if sx > 0 else w[::-1])], 2.4 * MM * s, part); xf(q, T(0, -1.2 * MM * s, 0)); smart_metric_uv(q); L.append(q)
    return J("wing", *L)


def hexbolt(r, h, part, seg=6):
    return lathe_uv("hex", [(r, 0), (r, h * 0.8), (r * 0.82, h), (0, h)], seg, "Z", part=part, scale=MM)


# ---------------------------------------------------------------- glowing pieces: no atlas, their UVs point into the glow texture (4 x 2 cells)
CELL = {G_RKT: (0, 0), G_DRN: (1, 0), G_NRG: (2, 0), G_WARM: (3, 0), G_RED: (0, 1), G_LENS: (1, 1)}


def glow_uv(o, cell, fn):
    """fn: (x, f, z) -> (-0.5..0.5, -0.5..0.5)"""
    me = o.data; co = verts_of(o); vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi); cx, cy = CELL[cell]
    q = np.clip(np.array([fn(c[0], -c[1], c[2]) for c in co]), -0.47, 0.47)
    uv = np.stack([(cx + 0.5 + q[:, 0]) / 4, 1 - (cy + 0.5 - q[:, 1]) / 2], 1); set_uv(o, uv[vi]); return set_part(o, cell)


def dot(name, r, h, cell, at, d, segs=10):
    o = lathe_uv(name, [(r, 0), (r * 0.94, h * 0.55), (r * 0.55, h * 0.92), (0, h)] if not LOW else [(r, 0), (0, h)], sg(segs, 5), "Z"); xf(o, aim(at, d)); return glow_uv(o, cell, lambda x, f, z: (0, 0))


# =====================================================================================================================
#  WHEEL SHOES (left one; the right one is its mirror)
# =====================================================================================================================
SK_AX = (-0.058, 0.021, 0.100, 0.179)                              # axles, forward
SK_AZ = -0.095 + 0.038
SUP = np.radians(np.arange(0, 181, 15))                            # how far the shoes of the riders reach in these directions from (0.006, 0.020), mm
SHOE = {0.114: [52, 50, 50, 55, 60, 63, 66, 68, 66, 60, 52, 50, 51], 0.166: [47, 46, 45, 44, 44, 43, 42, 44, 46, 46, 45, 45, 46]}


def strap_path(f0, gap, n, a0=-24, a1=204, lean=0.0):
    """tight line round the shoe: support lines -> radius"""
    h = np.array(SHOE[f0]) * MM + gap; out = []
    for a in np.radians(np.linspace(a0, a1, n)):
        if 0 <= a <= math.pi:
            c = np.cos(a - SUP); ok = c > 0.5; r = float((h[ok] / c[ok]).min())
        else: r = float((h[0] if a < 0 else h[-1]) / max(0.55, abs(math.cos(a))))
        z = 0.020 + r * math.sin(a); out.append((0.006 + r * math.cos(a), f0 - lean * max(z, 0), z))
    q = np.array(out); k = np.ones(5) / 5
    for i in range(3): q[2:-2, i] = np.convolve(q[:, i], k, "valid")
    q[:, 0] = np.where(np.arange(n) < n / 2, np.maximum(q[:, 0], np.minimum(q[:, 0], 9)), q[:, 0]); return q


def on_path(P, t):
    """frame on a strap: position, tangent, outward normal at fraction t"""
    i = t * (len(P) - 1); a = int(i); p = P[a] + (P[min(a + 1, len(P) - 1)] - P[a]) * (i - a); d = P[min(a + 2, len(P) - 1)] - P[max(a - 1, 0)]; d /= np.linalg.norm(d)
    n = np.cross(d, (0, 1, 0)); n = n if n @ (p - (0.006, p[1], 0.02)) > 0 else -n; return p, d, n / np.linalg.norm(n)


def skate_masters(G):
    G["sk_wheel"] = lat("sk_wheel", [(5, -5), (11.5, -5.4), (23.5, -7.2), (24.5, -10.2), (30.5, -11.8), (35.6, -7.6), (38.0, 0), (35.6, 7.6), (30.5, 11.8), (24.5, 10.2), (23.5, 7.2), (11.5, 5.4), (5, 5)],
                        20, d=(1, 0, 0), parts=[BEAR_, CORE_, CORE_, USIDE, USIDE, URETH, URETH, USIDE, USIDE, CORE_, CORE_, BEAR_],
                        low=([(0, -7), (24, -9), (31, -11.5), (38, 0), (31, 11.5), (24, 9), (0, 7)], [CORE_, USIDE, URETH, URETH, USIDE, CORE_]))
    # side plate cut from 3 mm sheet: four lobes with arches between them
    P = []
    for i, f in enumerate(SK_AX):
        for a in np.linspace(205, 335, 3 if LOW else 6): P.append((f + 0.0125 * math.cos(math.radians(a)), SK_AZ + 0.0125 * math.sin(math.radians(a))))
        if i < 3:
            m = f + 0.0395; P += [(m - 0.017, -0.0440), (m, -0.0380), (m + 0.017, -0.0440)] if not LOW else [(m, -0.038)]
    P += [(0.1905, -0.034), (0.178, -0.0085), (0.160, -0.0055), (-0.050, -0.0055), (-0.064, -0.012), (-0.0705, -0.038)]
    G["sk_side"] = slab("sk_side", P, 0.003, "fz", 0.0165, ALU, 0.0006)
    out = [(-.083, .012, -.004), (-.074, .031, -.022), (-.050, .043, -.034), (0, .046, -.037), (.040, .047, -.037), (.085, .055, -.044), (.120, .059, -.047), (.165, .054, -.043), (.192, .041, -.030), (.206, .022, -.012)]
    G["sk_plate"] = slab("sk_plate", [(a, f) for f, a, b in out] + [(b, f) for f, a, b in out[::-1]], 0.0036, "xf", -0.0030, PLATE, 0.0007)
    G["sk_block"] = J("sk_block", bx("b", (.0300, .028, .017), (0, 0, -.0135), ALU, .001), *([] if LOW else [bx("a", (.020, .040, .003), (s * .0275, 0, -.0064), ALU, .0007) for s in (1, -1)]))
    G["sk_axle"] = J("sk_axle", hexbolt(6.0, 4.2, BOLT_)) if LOW else J("sk_axle", lathe_uv("w", [(8.4, 0), (8.4, 1.2), (6.2, 1.2)], 12, "Z", part=STEEL_, scale=MM), xf(hexbolt(6.0, 4.0, BOLT_), T(0, 0, .0012)))
    # heel cup: bent sheet round the back of the shoe, low at the sides
    R_ = []; n = 9 if LOW else 19
    path = spline([(.0530, .012, 0), (.0515, -.030, 0), (.0415, -.066, 0), (.006, -.0905, 0), (-.0295, -.066, 0), (-.0395, -.030, 0), (-.0410, .012, 0)], n)
    for i, (x, f, _) in enumerate(path):
        s = abs(2 * i / (n - 1) - 1); d = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]; m = np.array([-d[1], d[0]]) / math.hypot(d[0], d[1]); m = -m if m @ (np.array([x, f]) - (.006, 0.0)) < 0 else m
        z1 = .034 + .033 * (1 - s ** 2.2) ** 1.0 - .010 * max(0, s - .85) / .15; b = .0022
        rr = [(0, -.0030), (b, -.0030), (b + .0018, z1 * .5), (b, z1), (0, z1), (.0018, z1 * .5)]
        R_.append([(x + m[0] * o, f + m[1] * o, z) for o, z in rr])
    G["sk_cup"] = shell("sk_cup", R_, CUPP)
    if not LOW:
        q = [R_[i][4] for i in range(2, n - 2)]
        G["sk_foam"] = sweep("sk_foam", [(x * .985 + .0001, f + .001, z + .0012) for x, f, z in q], [(a * 1.0, b) for a, b in circ(.0052, 7)], FOAM, side=(0, 0, 1))
        G["sk_spine"] = J("sk_spine", pipe("p", [(.006, -.056, -.020), (.006, -.082, -.0190), (.006, -.0985, -.006), (.006, -.1010, .020), (.006, -.0985, .052)], .0046, STEEL_, 8, 13),
                          *[xf(hexbolt(4.6, 3.0, BOLT_), aim((.006 + s * .013, -.0920, .030), (s * .25, -1, 0))) for s in (1, -1)],
                          bx("t", (.034, .0022, .016), (.006, -.0955, .030), STEEL_, .0005))
        G["sk_bail"] = pipe("sk_bail", [(.0535, .150, -.004), (.0520, .182, .008), (.0360, .213, .017), (.0060, .2265, .020), (-.0240, .213, .017), (-.0405, .182, .008), (-.0420, .150, -.004)], .0033, STEEL_, 6, 17)
    arm = [(-.058, -.066), (-.122, -.050), (-.127, -.040), (-.121, -.033), (-.058, -.047), (-.050, -.0565)]
    G["sk_brake"] = J("sk_brake", bx("r", (.0290, .025, .036), (0, -.1165, -.0600), RUB, .0035), *([] if LOW else [slab("a", arm, .0025, "fz", s * .0206, STEEL_) for s in (1, -1)] + [xf(hexbolt(5, 3.4, BOLT_), aim((s * .0215, -.118, -.042), (s, 0, 0))) for s in (1, -1)]))
    for k, f0, n, w, lean in (("1", .114, 25, .024, .10), ("2", .166, 21, .020, .12)):
        P = strap_path(f0, .0032, n, lean=lean); q = P[::2] if LOW else P
        G["sk_strap" + k] = sweep("sk_strap" + k, q, rect(w, .0020), WEB, side=(0, 1, lean * .3))
        if not LOW:
            Pp = strap_path(f0, .0052, 41, lean=lean); G["sk_pad" + k] = sweep("sk_pad" + k, Pp[15:28:1], [(-w * .72, -.0008), (w * .72, -.0008), (w * .66, .0013), (w * .3, .0019), (-w * .3, .0019), (-w * .66, .0013)], PADS, side=(0, 1, lean * .3))
    if not LOW:                                                                           # ratchet buckle, local: X along the strap, Y across, Z off the shoe
        ld = [(-.020, .0055), (-.006, .0078), (.012, .0070), (.021, .0100), (.0205, .0118), (.011, .0098), (-.006, .0105), (-.0205, .0078)]
        q = [bx("b", (.036, .029, .0036), (0, 0, .0022), PLAST, .0010)] + [bx("e", (.024, .0024, .0085), (-.001, s * .0133, .0050), STEEL_, .0006) for s in (1, -1)]
        q += [slab("l", ld, .0215, "xz", 0, PADS, .0008), lat("pin", [(1.7, -15.4), (1.7, 15.4)], 6, (-.004, 0, .0062), (0, 1, 0), STEEL_), bx("t", (.030, .0190, .0018), (.024, 0, .0020), WEB)]
        G["sk_buckle"] = J("sk_buckle", *q)


def buckle_at(f0, t, lean, gap=.0040):
    P = strap_path(f0, gap, 41, lean=lean); p, d, n = on_path(P, t); x = V(*(-d)).normalized(); z = V(*n).normalized(); y = z.cross(x); m = Matrix((x, y, z)).transposed().to_4x4(); m.translation = V(*p); return m


def skate_items():
    I = [("sk_wheel", Tr(0, f, SK_AZ)) for f in SK_AX] + [("sk_side", T()), ("sk_side", S(-1, 1, 1)), ("sk_plate", T()), ("sk_block", Tr(0, -.0185, 0)), ("sk_block", Tr(0, .1395, 0)), ("sk_cup", T()), ("sk_brake", T()), ("sk_strap1", T()), ("sk_strap2", T())]
    if LOW: return I
    I += [("sk_axle", aim((s * .018, f, SK_AZ), (s, 0, 0))) for s in (1, -1) for f in SK_AX] + [("sk_foam", T()), ("sk_spine", T()), ("sk_bail", T()), ("sk_pad1", T()), ("sk_pad2", T())]
    return I + [("sk_buckle", buckle_at(.114, .235, .10)), ("sk_buckle", buckle_at(.166, .250, .12) @ S(.92, .86, 1))]


# =====================================================================================================================
#  JET BOARD
# =====================================================================================================================
POD_X = .075; POD_M = (-.550, .140); POD_S = .17                    # nozzle mouth (f, z) and how fast the pod climbs towards its nose
POD_L = .170


def pod_at(h):
    """point on the pod axis, h metres from the nose"""
    c = math.hypot(1, POD_S); d = (POD_L - h) / c; return (POD_X, POD_M[0] + d, POD_M[1] + POD_S * d)


REPART = {B.GRIP: "GRIP_", B.PLY: "PLY_", B.PAINT: "UNDER", B.BASE: "TBASE", B.BUSH: "TBUSH", B.CUP: "TCUP", B.NYLON: "TNYL", B.RUBBER: "RUB", B.WASH: "STEEL_", B.STEEL: "STEEL_", B.BOLT: "BOLT_", B.BOLT2: "BOLT_",
          B.HANGER: "THANG", B.TREAD: "WTREAD", B.SIDE_O: "WSIDE", B.SIDE_I: "WSIDE", B.CORE: "WCORE", B.BEAR: "WCORE"}


def adopt(o):
    p = get_part(o); q = p.copy()
    for a, b in REPART.items(): q[p == a] = Q_[b]
    return set_part(o, q)


def jet_masters(G, high=None):
    G["jb_deck"] = adopt(B.deck_mesh(ns=16, nt=4, name="jb_deck", profile="low") if LOW else B.deck_mesh(ns=32, nt=10, name="jb_deck"))
    if not LOW:
        G["jb_base"] = adopt(smart_metric_uv(B.base_plate(), 50)); G["jb_static"] = adopt(merge(B.truck_static(), "jb_static"))
        bar, side, pin = B.hanger(); smart_metric_uv(bar, 50); G["jb_bar"] = adopt(bar); purge(side + [pin])
        G["jb_bolt"] = adopt(B.deck_bolt()); G["jb_nut"] = adopt(B.deck_nut())
    else:
        for k, n in (("jb_base", 60), ("jb_static", 90), ("jb_bar", 130)): G[k] = dk.lod(high[k], k + "_low", n / tris(high[k])); G[k]["keep_uv"] = 1
    G["jb_wheel"] = adopt(B.wheel(14 if LOW else 24, "jb_wheel", low=True))
    # the pod, nose -> mouth
    L = POD_L * 1000
    prof = [(0, 9), (6, 11.5), (9.5, 17), (9.5, 23), (24.0, 23), (25.4, 6), (27.6, .4), (30.2, .6), (31.6, 4), (31.0, 13), (31.2, 38), (33.0, 38.6), (33.0, 47.4), (31.2, 48), (31.2, 92), (32.8, 92.6), (32.8, 99), (30.6, 99.6), (29.8, 128), (26.6, 146),
            (25.0, L - 1.5), (25.6, L), (23.6, L), (21.5, L - 16), (18.5, L - 34), (7.0, L - 34), (4.0, L - 20), (0, L - 14)]
    pt = [SPIN, SPIN, SPIN, FAN, BORE, LIPS, LIPS, LIPS, LIPS, PODP, STEEL_, STEEL_, STEEL_, PODP, STEEL_, STEEL_, STEEL_, HEAT, HEAT, HEAT, HEAT, HEAT, FLARE, FLARE, FLARE, HEAT, HEAT]
    lp = ([(0, 20), (24, 22), (27.6, .4), (31.4, 6), (31.2, 97), (29.8, 128), (25.3, L), (18.5, L - 34), (0, L - 34)], [FAN, BORE, LIPS, PODP, HEAT, HEAT, FLARE, FLARE])
    a, b = pod_at(0), pod_at(POD_L); G["jb_pod"] = lat("jb_pod", prof, 20, a, np.subtract(b, a), parts=pt, low=lp)
    # carrier plate that got too hot, on top of the deck
    G["jb_plate"] = slab("jb_plate", [(.112, -.386), (.126, -.398), (.126, -.438), (.114, -.449), (.046, -.449), (.036, -.482), (-.036, -.482), (-.046, -.449), (-.114, -.449), (-.126, -.438), (-.126, -.398), (-.112, -.386)], .0028, "xf", .1279, SCORCH, .0006)
    tz = .1300 + .0312; prof = [(0, 0), (12, 1.6), (22, 7), (28.4, 17), (29.8, 27), (29.8, 33), (31.0, 33.4), (31.0, 41.6), (29.8, 42), (29.8, 83), (31.0, 83.4), (31.0, 91.6), (29.8, 92), (28.4, 104), (22, 114), (12, 119.4), (0, 121)]
    pt = [TANKP] * 6 + [STEEL_] * 2 + [TANKP] * 3 + [STEEL_] * 2 + [TANKP] * 4; pt = pt[:len(prof) - 1]
    pt = [TANKP] * 6 + [STEEL_] + [STEEL_, TANKP, STEEL_] + [STEEL_] + [TANKP] * 5
    G["jb_tank"] = lat("jb_tank", prof, 18, (0, -.388, tz), (0, -1, 0), parts=pt, low=([(0, 0), (22, 7), (29.8, 24), (29.8, 97), (22, 114), (0, 121)], [TANKP] * 5))
    if not LOW:
        # valve on the tank, two hoses with ferrules over to the pods
        hs = [(.012, -.428, .2065), (.026, -.424, .2130), (.050, -.434, .2175), (.068, -.452, .2090), (.0745, -.4590, .1960)]
        G["jb_valve"] = J("jb_valve", lat("s", [(6.4, 0), (6.4, 3), (4.0, 4), (4.0, 12), (6.0, 12.6), (6.0, 20), (3.2, 21), (2.2, 25)], 8, (0, -.428, .1890), (0, 0, 1), BRASS),
                          lat("x", [(0, -13.5), (3.8, -13), (3.8, 13), (0, 13.5)], 7, (0, -.428, .2055), (1, 0, 0), BRASS),
                          lat("k", [(0, 0), (4, .2), (10.5, 1.0), (11.5, 2.6), (10.5, 4.2), (4, 5), (0, 5.4)], 12, (0, -.428, .2130), (0, 0, 1), PADS))
        G["jb_hose"] = J("jb_hose", pipe("h", hs, .0040, HOSE, 7, 14), lat("f", [(5.4, 0), (5.4, 11), (4.2, 12)], 8, (.013, -.4275, .2070), (.9, .15, .35), BRASS), lat("g", [(7.0, 0), (7.0, 6), (5.6, 7), (5.4, 17), (4.2, 18)], 8, (.0757, -.4600, .1840), (-.05, .06, 1), BRASS))
    # sheet saddle over each pod
    p0 = pod_at(.112); c = np.array([p0[0], p0[2]]); arcp = [(c[0] + .0338 * math.cos(math.radians(a)), c[1] + .0338 * math.sin(math.radians(a))) for a in np.linspace(-16, 196, 6 if LOW else 13)]
    zf = .1302; pts = [(c[0] + .0480, zf), (c[0] + .0360, zf)] + arcp + [(c[0] - .0360, zf), (c[0] - .0480, zf)]
    G["jb_saddle"] = sweep("jb_saddle", [(x, -.4365 + .000 * z, z) for x, z in pts], rect(.016, .0018), ALU_C, side=(0, 1, 0))
    G["jb_bumper"] = pipe("jb_bumper", [(.118, -.392, .1235), (.1215, -.420, .1215), (.1215, -.470, .1130), (.108, -.527, .1010), (.060, -.553, .0960), (0, -.557, .0955), (-.060, -.553, .0960), (-.108, -.527, .1010), (-.1215, -.470, .1130), (-.1215, -.420, .1215), (-.118, -.392, .1235)], .0055, STEEL_, 7, 27)
    G["a_wing"] = wingnut(STEEL_, .72)


def truck_places(low):
    I = []
    for front in (True, False):
        X = B.truck_xf(front); I += [("jb_base", X), ("jb_static", X)]
        if low: I += [("jb_bar", X)]
        else:
            for i, (x, u) in enumerate(B.BOLTS):
                p = X @ Vector((x * MM, -u * MM, 0)); I.append(("jb_bolt", T(p.x, p.y, float(B.deck_top(p.x, -p.y))) @ R("Z", 37 * i))); I.append(("jb_nut", T(p.x, p.y, B.BASE_Z - 7 * MM) @ R("Z", 23 * i)))
    if low: I += [("jb_wheel", T(x * B.WHEEL_X, y * B.MOUNT_F, B.AXLE_Z) @ R("Z", 0 if x > 0 else 180)) for x in (1, -1) for y in (1, -1)]
    return I


def jet_items():
    mx = S(-1, 1, 1); I = [("jb_deck", T())] + truck_places(LOW) + [("jb_pod", T()), ("jb_pod", mx), ("jb_plate", T()), ("jb_tank", T()), ("jb_saddle", T()), ("jb_saddle", mx), ("jb_bumper", T())]
    if LOW: return I
    I += [("jb_valve", T()), ("jb_hose", T()), ("jb_hose", mx)]
    return I + [("a_wing", Tr(s * (POD_X + d), -.4365, .1311) @ R("Z", a)) for s, d, a in ((1, .0425, 20), (1, -.0425, 75), (-1, .0425, -35), (-1, -.0425, 110))]


# =====================================================================================================================
#  HEAD LAMP
# =====================================================================================================================
def sup(a, b, f, n, p=2.8, dz=0.0):
    t = np.linspace(0, 2 * math.pi, n + 1)[:-1]; c, s = np.cos(t), np.sin(t); return [(a * math.copysign(abs(u) ** (2 / p), u), f, dz + b * math.copysign(abs(v) ** (2 / p), v)) for u, v in zip(c, s)]


def lamp_masters(G):
    n = 12 if LOW else 20; st = [(.0195, .0155, .0060), (.0232, .0182, .0085), (.0240, .0190, .0290), (.0250, .0200, .0300), (.0250, .0200, .0370), (.0238, .0188, .0395), (.0215, .0166, .0395), (.0200, .0152, .0350)]
    pt = [LAMPB, LAMPB, LAMPB, RUB, RUB, RUB, REFL]
    if LOW: st, pt = [(.0190, .0150, .0002), st[2], st[5], st[7]], [LAMPB, LAMPB, REFL]
    o = loft("h", [[V(*p) for p in sup(a, b, f, n)] for a, b, f in st], cap=(True, False), parts=pt); smart_metric_uv(o, 58); L = [o]
    if not LOW:
        L += [slab("pad", rounded_rect(.036, .030, .007, 3), .0062, "xz", .0031, RUB), sweep("clip", [(0, .0072, .0120), (0, .0072, .0190), (0, .0052, .0222), (0, .0015, .0232), (0, -.0030, .0225), (0, -.0045, .0180)], rect(.017, .0013), STEEL_, side=(1, 0, 0)),
              lat("sw", [(5.2, 0), (5.0, 2.4), (3.6, 3.2), (0, 3.4)], 8, (.004, .0185, .0186), (0, 0, 1), RUB), lat("s1", [(4.4, 0), (4.4, 2.2), (3.4, 3), (0, 3)], 8, (.0232, .016, 0), (1, 0, 0), BOLT_), lat("s2", [(4.4, 0), (4.4, 2.2), (3.4, 3), (0, 3)], 8, (-.0232, .016, 0), (-1, 0, 0), BOLT_)]
        for a in range(4): L.append(bx("fin", (.030 - .002 * abs(a - 1.5), .0016, .0030), (0, .0135 + .0042 * a, -.0200), LAMPB))
    G["hl_body"] = J("hl_body", *L)
    st = sup(.0204, .0156, .0352, n); o = obj_from("hl_lens", [V(*p) for p in st] + [V(0, .0372, 0)], [((i + 1) % n, i, n) for i in range(n)], G_LENS)
    if o.data.polygons[0].normal.y > 0: o.data.flip_normals()
    G["hl_lens"] = glow_uv(o, G_LENS, lambda x, f, z: (x / .0216, z / .0166 * .5 * 1.0) if False else (x / .0436, z / .0336))


# =====================================================================================================================
#  LAUNCHER
# =====================================================================================================================
LZ = .085                                                           # barrel axis over the grip


def launcher_masters(G):
    prof = [(58.5, 1), (64.8, 0), (66.4, 3), (66.2, 9), (63.8, 13), (57.5, 48), (51.5, 82), (49.2, 104), (52.4, 104.6), (52.4, 121), (49.0, 121.6), (49.0, 872), (53.2, 872.8), (53.8, 878), (53.8, 926), (53.0, 931), (50.4, 931.6), (50.4, 945), (48.8, 950), (45.6, 950), (44.6, 944)]
    pt = [FLARE, HEAT, HEAT, HEAT, HEAT, HEAT, HEAT, STEEL_, STEEL_, STEEL_, TUBEP, STEEL_, STEEL_, STEEL_, STEEL_, STEEL_, HEAT, HEAT, HEAT, BORE]
    lp = ([(58.5, 1), (66.0, 0), (57.5, 48), (49.0, 110), (49.0, 872), (53.6, 876), (53.6, 929), (49.5, 950), (44.6, 948)], [FLARE, HEAT, HEAT, TUBEP, STEEL_, STEEL_, HEAT, HEAT])
    G["la_tube"] = lat("la_tube", prof, 24, (0, -.50, LZ), (0, 1, 0), parts=pt, low=lp)
    G["la_bore"] = lat("la_bore", [(44.6, 944), (44.6, 100), (47.0, 78), (58.5, 1)], 24, (0, -.50, LZ), (0, 1, 0), parts=[BORE, BORE, FLARE], low=([(44.6, 944), (47, 78), (58.5, 1)], [BORE, FLARE]))
    # shoulder pad: pipe insulation, thick below, held by two wraps of tape
    n = 10 if LOW else 20; R_ = []; sp = [(-.345, .0525, 0), (-.340, .0600, .008), (-.332, .0625, .011), (-.250, .0615, .0115), (-.170, .0628, .011), (-.161, .0600, .008), (-.156, .0525, 0)]
    for f, r, dz in (sp if not LOW else [sp[1], sp[5]]): R_.append([(r * math.cos(a), f, LZ - dz + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]])
    G["la_pad"] = shell("la_pad", R_, FOAM)
    if not LOW:
        R_ = [[(r * math.cos(a), f, LZ - .0112 + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]] for f, r in ((-.019, .0600), (-.019, .0636), (.019, .0632), (.019, .0600))]; G["la_wrap"] = shell("la_wrap", R_, STAPE, cap=False)
    G["la_rail"] = bx("la_rail", (.020, .410, .020), (0, .150, .0235), ALU, .0018)
    # pistol grip: tape over wood, finger swell
    g = [(.0165, .0170), (.0190, .000), (.0150, -.018), (.0165, -.040), (.0110, -.066), (.0135, -.088), (-.0290, -.092), (-.0300, -.080), (-.0230, -.050), (-.0200, -.020), (-.0230, .0040), (-.0235, .0170)]
    rows = []
    for t in ((-1, .72), (-.72, .95), (0, 1.0), (.72, .95), (1, .72)) if not LOW else ((-1, .85), (1, .85)):
        c = (-.004, -.037); rows.append([(t[0] * .0150, c[0] + (f - c[0]) * t[1], c[1] + (z - c[1]) * (1 - (1 - t[1]) * .45)) for f, z in (g if not LOW else g[::2])])
    G["la_grip"] = shell("la_grip", rows, HTAPE)
    if not LOW:
        G["la_trig"] = J("la_trig", slab("t", [(.021, .015), (.031, .015), (.033, .000), (.0385, -.012), (.034, -.0135), (.027, -.002)], .0065, "fz", 0, PADS, .0008),
                         sweep("g", spline([(0, .070, .0135), (0, .072, -.006), (0, .062, -.024), (0, .040, -.0310), (0, .015, -.0300)], 13), rect(.0100, .0022), STEEL_, side=(1, 0, 0)))
    G["la_front"] = lat("la_front", [(15.5, 0), (15.5, 9), (13.2, 9.6), (13.6, 16), (17.4, 30), (18.6, 52), (17.0, 74), (15.4, 86), (16.2, 94), (13.5, 100.5), (0, 102)], 14, (0, .300, .0150), (0, 0, -1), parts=[STEEL_, STEEL_] + [WGRIP] * 8, low=([(15, 0), (18.6, 52), (16, 94), (0, 102)], [WGRIP] * 3))
    # pipe clamp with ears and bolt, closes on the rail
    L = [lat("r", [(49.2, -9), (51.6, -9), (51.6, 9), (49.2, 9)], 22, (0, 0, LZ), (0, 1, 0), STEEL_)]
    if not LOW:
        L += [bx("e", (.0026, .0180, .032), (s * .0118, 0, .0245), STEEL_, .0005) for s in (1, -1)] + [xf(hexbolt(6, 4, BOLT_), aim((.0131, 0, .0225), (1, 0, 0)))]
    G["la_clamp"] = J("la_clamp", *L)
    # ring sight and rear notch on a little rail, up on the side of the head
    if not LOW:
        c = (.0560, .1500, LZ + .0660); ring = [(c[0] + .0195 * math.cos(a), c[1], c[2] + .0195 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 23)[:-1]]
        L = [sweep("ring", ring, circ(.0021, 5), SIGHTM, side=(0, 1, 0), closed=True), bx("h", (.0370, .0011, .0011), c, SIGHTM), bx("v", (.0011, .0011, .0370), c, SIGHTM), pipe("post", [(c[0], c[1], c[2] - .019), (c[0] - .001, c[1], c[2] - .030), (.0445, c[1], LZ + .034)], .0032, SIGHTM, 6, 5)]
        L += [sweep("rail", [(.0480, -.045, LZ + .0335), (.0480, .172, LZ + .0335)], rect(.012, .0045), ALU, side=(1, 0, 1)), pipe("p2", [(.0445, -.030, LZ + .034), (c[0], -.030, LZ + .046)], .0032, SIGHTM, 6), slab("notch", [(c[0] - .0095, LZ + .044), (c[0] + .0095, LZ + .044), (c[0] + .0095, LZ + .073), (c[0] + .0030, LZ + .073), (c[0], LZ + .0655), (c[0] - .0030, LZ + .073), (c[0] - .0095, LZ + .073)], .0020, "xz", -.030, SIGHTM)]
        G["la_sight"] = J("la_sight", *L); G["la_bead"] = dot("la_bead", .0024, .0024, G_RED, (c[0], c[1] - .0004, c[2]), (0, -1, 0), 8)
        # firing box with switch and cable
        G["la_box"] = J("la_box", bx("b", (.026, .078, .044), (-.0590, .235, LZ + .004), BOXP, .003), bx("l", (.0040, .070, .037), (-.0725, .235, LZ + .004), ALU, .0008), lat("t", [(5, 0), (5, 2.5), (2.2, 3), (1.6, 11), (2.6, 14), (0, 15)], 8, (-.0742, .252, LZ + .010), (-1, .25, .25), STEEL_),
                        pipe("w", [(-.058, .197, LZ - .004), (-.060, .170, LZ - .014), (-.050, .120, .038), (-.026, .080, .028), (-.0095, .052, .0235)], .0024, RUB, 6, 15), *[xf(hexbolt(2.6, 1.6, BOLT_), aim((-.0742, .235 + a * .030, LZ + .004 + b * .0145), (-1, 0, 0))) for a in (1, -1) for b in (1, -1)])
        G["la_led"] = dot("la_led", .0036, .0034, G_RED, (-.0744, .222, LZ + .012), (-1, 0, 0), 8)
        G["la_hoop"] = pipe("la_hoop", [(.0, .4160, LZ + .0530), (.0, .4180, LZ + .0700), (.0, .402, LZ + .0770), (.0, .380, LZ + .0770), (.0, .3640, LZ + .0700), (.0, .3620, LZ + .0480)], .0034, STEEL_, 6, 13)
    G["b_wing"] = wingnut(STEEL_, .95)


def launcher_items():
    I = [("la_tube", T()), ("la_bore", T()), ("la_pad", T()), ("la_rail", T()), ("la_grip", T()), ("la_front", T()), ("la_clamp", Tr(0, -.030, 0)), ("la_clamp", Tr(0, .335, 0))]
    if LOW: return I
    I += [("la_wrap", Tr(0, -.312, 0)), ("la_wrap", Tr(0, -.187, 0) @ R("Y", 0)), ("la_clamp", Tr(0, .245, 0)), ("la_trig", T()), ("la_sight", T()), ("la_bead", T()), ("la_box", T()), ("la_led", T()), ("la_hoop", T())]
    return I + [("b_wing", aim((-.0131, f, .0225), (-1, 0, 0), s)) for f, s in ((-.030, (0, 1, .4)), (.245, (0, 1, -.7)), (.335, (0, .3, 1)))]


# =====================================================================================================================
#  ROCKET
# =====================================================================================================================
def rocket_masters(G):
    prof = [(0, 30), (9, 31), (15.5, 18), (21.5, 0), (24.0, .4), (24.2, 5), (19.5, 21), (19.5, 30), (31, 33), (38.2, 44), (39.4, 52), (39.4, 176), (40.6, 176.6), (40.6, 187), (39.4, 187.6), (39.4, 330), (38.4, 356), (35.0, 385), (28.5, 414), (19.0, 438), (9.0, 454.6), (0, 460)]
    pt = [BORE, BORE, RNOZ, RNOZ, RNOZ, RNOZ, RNOZ, RNOZ, RBODY, RBODY, RBODY, STEEL_, STEEL_, STEEL_, RBODY] + [RNOSE] * 6
    lp = ([(0, 26), (22, 0), (24, 4), (20, 26), (39.4, 48), (39.4, 330), (35, 385), (19, 438), (0, 460)], [BORE, RNOZ, RNOZ, RNOZ, RBODY, RNOSE, RNOSE, RNOSE])
    G["ro_body"] = lat("ro_body", prof, 20, (0, -.23, 0), (0, 1, 0), parts=pt, low=lp)
    G["ro_fin"] = J("ro_fin", slab("f", [(-.200, .034), (-.107, .034), (-.128, .050), (-.166, .0690), (-.205, .0690), (-.210, .060)], .0022, "fz", 0, RFIN, .0006), *([] if LOW else [lat("p", [(2.4, 0), (2.4, 66)], 6, (.0022, -.186, .0405), (0, 1, 0), STEEL_), bx("t", (.010, .050, .0016), (0, -.153, .0397), STEEL_)]))


def rocket_items(): return [("ro_body", T())] + [("ro_fin", R("Y", 45 + 90 * i)) for i in range(4)]


# =====================================================================================================================
#  DRONE
# =====================================================================================================================
DM = .1620                                                          # motor centres at (+-DM, +-DM)
DZ = .0360                                                          # rotor plane


def drone_masters(G):
    out = [(.026, .118), (.046, .100), (.050, .040), (.050, -.050), (.044, -.108), (.026, -.124)]; pl = out + [(-x, f) for x, f in out[::-1]]
    G["dr_plate"] = slab("dr_plate", pl, .0030, "xf", -.0120, CARBON, .0006)
    if not LOW: G["dr_plate2"] = slab("dr_plate2", [(x * .92, f * .94) for x, f in pl], .0030, "xf", .0120, CARBON, .0006); G["dr_post"] = lat("dr_post", [(3.4, -10.6), (3.4, 10.6)], 6, d=(0, 0, 1), part=ALU)
    # vacuum formed canopy, nose down
    R_ = []; m = 8 if LOW else 14
    for f, w, h in ((.122, .010, .012), (.110, .026, .024), (.082, .038, .036), (.040, .043, .045), (.000, .043, .046), (-.026, .040, .041), (-.044, .034, .030)) if not LOW else ((.120, .016, .014), (.070, .040, .038), (.000, .043, .046), (-.044, .034, .030)):
        R_.append([(w * math.copysign(abs(math.cos(a)) ** .75, math.cos(a)), f, .0125 + h * math.sin(a) ** .8 if a not in (0,) else .0125) for a in np.linspace(0, math.pi, m)])
    G["dr_shell"] = shell("dr_shell", R_, SHELL)
    G["dr_batt"] = J("dr_batt", bx("b", (.056, .068, .030), (0, -.078, .0290), BATT, .0040), *([] if LOW else [sweep("s", [(x, -.086, z) for x, z in ((.0320, .012), (.0300, .040), (.0260, .0462), (-.0260, .0462), (-.0300, .040), (-.0320, .012))], rect(.018, .0018), WEB, side=(0, 1, 0)),
                  *[pipe("w", [(s * .010, -.111, .030), (s * .012, -.124, .034), (s * .016, -.127, .020), (s * .020, -.112, .0030)], .0021, RUB if s > 0 else PADS, 5, 8) for s in (1, -1)]]))
    # arm: square tube from the hub to the motor, the front left one
    a, b = np.array((.030, .040 + .0)), np.array((DM, DM)); d = b - a; L = np.linalg.norm(d); d /= L; e = a + d * (L + .012)
    q = [sweep("arm", [(a[0], a[1], 0), (e[0], e[1], 0)], [(-.0070, -.0070), (.0070, -.0070), (.0070, .0070), (-.0070, .0070)] if LOW else [(x * .001, z * .001) for x, z in ((-7, -5.6), (-5.6, -7), (5.6, -7), (7, -5.6), (7, 5.6), (5.6, 7), (-5.6, 7), (-7, 5.6))], ALU, side=(0, 0, 1))]
    q.append(lat("m", [(0, -11), (13, -10.4), (13.6, -7.4), (13.6, 6.8), (15.4, 7.2), (15.4, 11.0), (13.4, 11.2), (13.4, 15.6), (15.8, 15.8), (16.0, 26.5), (14.2, 28.6), (3.4, 29.4), (2.8, 31.0)], 16, (DM, DM, 0), (0, 0, 1), parts=[MOTOR, MOTOR, ALU, ALU, MOTOR, MOTOR, COPPER, MOTOR, MOTOR, MOTOR, MOTOR, STEEL_], low=([(14, -10), (15, 28), (0, 29)], [MOTOR, MOTOR])))
    if not LOW: q += [bx("esc", (.018, .034, .006), (0, 0, 0), RUB, .001, M=T(0, 0, .0100) @ T(*V(*(a + d * L * .52), 0)) @ R("Z", 45 - 90 + 4)), pipe("w", [(a[0] + d[0] * .03, a[1] + d[1] * .03, .0095), (a[0] + d[0] * .055, a[1] + d[1] * .055, .0115)], .0024, PADS, 5), *[sweep("tie", [(a[0] + d[0] * (L * t) + (-d[1]) * u, a[1] + d[1] * (L * t) + d[0] * u, z) for u, z in ((-.0076, -.0076), (.0076, -.0076), (.0076, .0076), (-.0076, .0076))], rect(.0030, .0010), RUB, side=(d[0], d[1], 0), closed=True) for t in (.36, .68)]]
    G["dr_arm"] = J("dr_arm", *q)
    # bent guard hoop on two struts
    ng = 12 if LOW else 26; ring = [(DM + .1120 * math.cos(a), DM + .1120 * math.sin(a), DZ - .010) for a in np.linspace(0, 2 * math.pi, ng + 1)[:-1]]
    q = [sweep("g", ring, circ(.0034, 3 if LOW else 5), CORDP, side=(0, 0, 1), closed=True)]
    if not LOW:
        for a in (-15, 45 + 60, 225): q.append(pipe("st", [(DM + .012 * math.cos(math.radians(a)), DM + .012 * math.sin(math.radians(a)), .008), (DM + .060 * math.cos(math.radians(a)), DM + .060 * math.sin(math.radians(a)), .012), (DM + .111 * math.cos(math.radians(a)), DM + .111 * math.sin(math.radians(a)), DZ - .010)], .0024, CORDP, 5, 5))
    G["dr_guard"] = J("dr_guard", *q)
    # landing legs
    G["dr_leg"] = pipe("dr_leg", [(.040, .052, -.012), (.066, .056, -.050), (.080, .058, -.092), (.084, .040, -.102), (.084, -.060, -.102), (.080, -.078, -.092), (.066, -.074, -.050), (.040, -.070, -.012)], .0038, CORDP, 6, 23)
    # camera ball in the nose
    G["dr_eye"] = lat("dr_eye", [(0, -20), (13, -17), (18, -9), (18.6, 0), (16.0, 8.6), (16.0, 14), (13.4, 14), (12.6, 9)], 14, (0, .114, .006), (0, 1, -.18), parts=[GUNM, GUNM, GUNM, GUNM, SIGHTM, SIGHTM, SIGHTM], low=([(16, -12), (18, 2), (14, 13), (12, 9)], [GUNM] * 3))
    G["dr_iris"] = dot("dr_iris", .0128, .0050, G_WARM, tuple(np.array((0, .114, .006)) + np.array((0, 1, -.18)) / 1.016 * .0092), (0, 1, -.18), 12)
    # cannon: drum, barrel, yoke
    q = [lat("d", [(0, -36), (18, -35), (21.5, -31), (21.5, 24), (19.5, 28), (9.4, 29), (9.4, 62), (12.4, 62.6), (12.4, 72), (8.6, 73), (8.6, 124), (12.6, 124.6), (13.2, 128), (13.2, 150), (12.0, 153), (7.2, 153), (6.8, 135), (0, 135)], 16, (0, .020, -.0560), (0, 1, 0), parts=[GUNM, GUNM, GUNM, GUNM, GUNM, STEEL_, GUNM, GUNM, GUNM, STEEL_, GUNM, PADS, PADS, PADS, PADS, BORE, BORE], low=([(0, -36), (21.5, -32), (21.5, 26), (9, 29), (9, 124), (13, 128), (13, 152), (0, 150)], [GUNM, GUNM, GUNM, STEEL_, PADS, PADS, BORE]))]
    if not LOW: q += [sweep("y", [(s * .0245, .012, z) if i else (s * .0170, .012, z) for i, z in enumerate((-.0140, -.0150, -.0560, -.0660))] if False else [(.0265, .012, -.0660), (.0265, .012, -.0190), (.0205, .012, -.0148), (-.0205, .012, -.0148), (-.0265, .012, -.0190), (-.0265, .012, -.0660)], rect(.0170, .0026), ALU, side=(0, 1, 0))] + [xf(hexbolt(5.4, 3.6, BOLT_), aim((s * .0277, .012, -.0560), (s, 0, 0))) for s in (1, -1)] + [lat("sp", [(4, 0), (4, 6)], 6, (s * .0212, .012, -.0560), (s, 0, 0), STEEL_) for s in (1, -1)]
    G["dr_gun"] = J("dr_gun", *q)
    if not LOW:
        G["dr_ant"] = J("dr_ant", pipe("a", [(-.030, -.112, .012), (-.034, -.122, .055), (-.040, -.136, .098)], .0016, RUB, 5, 5), lat("t", [(0, -1), (3.4, 0), (3.4, 13), (0, 14)], 7, (-.0398, -.1355, .096), (-.12, -.3, 1), PADS))
    G["dr_lf"] = dot("dr_lf", .0050, .0045, G_WARM, (DM + .0105, DM + .0105, 0), (1, 1, 0), 8); G["dr_lr"] = dot("dr_lr", .0050, .0045, G_RED, (DM + .0105, DM + .0105, 0), (1, 1, 0), 8)
    # the rotor, hub at the origin
    rows = []; T_ = [(.007, .0085, 26, .0022), (.020, .0150, 24, .0020), (.045, .0170, 17, .0017), (.075, .0140, 12, .0013), (.096, .0095, 9, .0010), (.1015, .0045, 8, .0008)]; T_ = T_ if not LOW else [T_[0], T_[2], T_[5]]
    for x, c, tw, th in T_:
        t = math.radians(tw); q = [(-c * .55, 0), (-c * .1, th), (c * .45, .0002), (-c * .1, -th * .6)]; rows.append([(x, a * math.cos(t) + b * math.sin(t), -a * math.sin(t) + b * math.cos(t)) for a, b in q])
    bl = shell("b", rows, ROTORB); b2 = xf(duplicate(bl, "b2"), R("Z", 180)); b2["twin"] = 1
    G["rt_blade"] = bl; purge([b2])
    G["rt_hub"] = lat("rt_hub", [(0, -4.4), (8.0, -4.2), (8.6, -3), (8.6, 3), (6.0, 4.2), (4.4, 5), (4.4, 8.4), (0, 10.4)], 12, d=(0, 0, 1), parts=[ROTORH] * 4 + [STEEL_] * 3, low=([(8.6, -4), (8.6, 3), (0, 9)], [ROTORH] * 2))


def drone_items():
    m4 = [T(), S(-1, 1, 1), S(1, -1, 1), S(-1, -1, 1)]; I = [("dr_plate", T()), ("dr_shell", T()), ("dr_batt", T()), ("dr_eye", T()), ("dr_iris", T()), ("dr_gun", T()), ("dr_leg", T()), ("dr_leg", m4[1])] + [("dr_arm", m) for m in m4] + [("dr_guard", m) for m in m4]
    I += [("dr_lf", m4[0]), ("dr_lf", m4[1]), ("dr_lr", m4[2]), ("dr_lr", m4[3])]
    return I if LOW else I + [("dr_plate2", T()), ("dr_ant", T())] + [("dr_post", Tr(x, f, 0)) for x in (.038, -.038) for f in (.088, .010, -.102)]


# =====================================================================================================================
#  CRATES: one side built facing the front, turned four times
# =====================================================================================================================
CH = .375


def emblem(kind):
    if kind == "rkt":                                                # stubby rocket climbing to the upper right, two flame strokes
        half = [(0, .205), (.030, .180), (.052, .140), (.062, .090), (.062, -.020), (.118, -.085), (.118, -.140), (.062, -.112), (.040, -.112), (.040, -.135), (0, -.135)]
        P = [half + [(-x, z) for x, z in half[1:-1][::-1]], [(-.034, -.150), (.034, -.150), (0, -.225)]]
        P = [[(a * 1.12, b * 1.12) for a, b in q] for q in P]; P = [[(a * math.cos(-.62) - b * math.sin(-.62) , a * math.sin(-.62) + b * math.cos(-.62)) for a, b in q] for q in P]; return P, G_RKT
    if kind == "drn":                                                # four discs on a cross, body in the middle
        P = []; n = 8 if LOW else 14
        for sx in (1, -1):
            for sz in (1, -1): P.append([(sx * .128 + .072 * math.cos(a), sz * .118 + .072 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]])
        w = .021; c, s = .7071 * w, .078; b = [(.052, .070), (.030, .088), (-.030, .088), (-.052, .070), (-.052, -.070), (-.030, -.088), (.030, -.088), (.052, -.070)]
        return P + [b, [(-.062, .022), (-.062, -.0), (-.075, .010)][:0] or b][:1] + [], G_DRN
    return [[(.92 * x, .92 * z + .022) for x, z in ((.075, .235), (-.150, -.045), (-.030, -.045), (-.075, -.235), (.150, .050), (.030, .050))]], G_NRG


def poly_glow(name, poly, y0, y1, cell, sc=.5):
    """raised lit shape: front face with its rim, no back"""
    a = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1])); poly = poly if a > 0 else poly[::-1]; n = len(poly)
    vs = [V(x, y1, z) for x, z in poly] + ([] if LOW else [V(x, y0, z) for x, z in poly]); F = [tuple(range(n))] + ([] if LOW else [(j, i, n + i, n + j) for i, j in ((i, (i + 1) % n) for i in range(n))])
    o = obj_from(name, vs, F, cell, smooth=False)
    if o.data.polygons[0].normal.y > 0: o.data.flip_normals()
    return glow_uv(o, cell, lambda x, f, z: (x / sc, z / sc))


def ring_glow(name, h, w, r, y, cell, sc=.8):
    """square light tube, half round, w wide, h = half size to the middle of the strip"""
    P = rounded_rect(2 * h, 2 * h, r, 1 if LOW else 3); n = len(P); prof = [(-w / 2, 0), (w / 2, 0)] if LOW else [(-w / 2, 0), (-w * .32, w * .30), (w * .32, w * .30), (w / 2, 0)]; k = len(prof); vs = []
    for i, (x, z) in enumerate(P):
        a, b = P[i - 1], P[(i + 1) % n]; t = np.array([b[0] - a[0], b[1] - a[1]]); t = t / np.linalg.norm(t); m = (t[1], -t[0]); j = 1.0
        vs += [V(x + m[0] * s, y + d, z + m[1] * s) for s, d in prof]
    F = [(i * k + j, i * k + j + 1, ((i + 1) % n) * k + j + 1, ((i + 1) % n) * k + j) for i in range(n) for j in range(k - 1)]
    o = obj_from(name, vs, F, cell)
    if sum(p.normal.y for p in o.data.polygons) > 0: o.data.flip_normals()
    return glow_uv(o, cell, lambda x, f, z: (.34 + .05 * math.sin(20 * x) , .34 + .05 * math.sin(17 * z)))


def frame_side(part, w, t, bev, h=CH, over=0.0):
    """four bars round a side, mitred so that neighbours meet"""
    L = []
    for a in range(4):
        q = [(-h, h), (h, h), (h - w, h - w), (-h + w, h - w)]; vs = [V(x, h, z) for x, z in q] + [V(-h + t, h - t, h - t), V(h - t, h - t, h - t), V(h - w, h - t, h - w), V(-h + w, h - t, h - w)]
        o = obj_from("bar", vs, [(3, 2, 1, 0), (7, 6, 2, 3)], part); xf(o, R("Y", 90 * a)); L.append(o)
    o = J("fr", *L)
    if o.data.polygons[0].normal.y > 0: o.data.flip_normals()
    return smart_metric_uv(o, 40)


def panel(part, h, f):
    o = obj_from("pn", [V(-h, f, -h), V(h, f, -h), V(h, f, h), V(-h, f, h)], [(0, 1, 2, 3)], part)
    if o.data.polygons[0].normal.y > 0: o.data.flip_normals()
    return smart_metric_uv(o, 40)


def crate_masters(G):
    for k, pp, fp, cp, kind in (("cw", CWOOD, CWFR, CAPW, "rkt"), ("cd", DCASE, DEDGE, CAPD, "drn"), ("ce", EPANEL, EFRAME, CAPE, "nrg")):
        w = {"cw": .078, "cd": .046, "ce": .052}[k]; rec = {"cw": .030, "cd": .022, "ce": .040}[k]
        L = [panel(pp, CH - w, CH - rec), frame_side(fp, w, rec, 0)]
        P, cell = emblem(kind); g = [poly_glow("em", p, CH - rec, CH - rec + .012, cell) for p in P]; g.append(ring_glow("rg", CH - w - .020, .026, .030, CH - rec + .0005, cell))
        if kind == "drn":
            for sx in (1, -1):                                        # the arms of the little drone
                g.append(poly_glow("ar", [(sx * .040, .052), (sx * .090, .086), (sx * .080, .100), (sx * .030, .068)], CH - rec, CH - rec + .010, cell)); g.append(poly_glow("ar", [(sx * .040, -.052), (sx * .090, -.086), (sx * .080, -.100), (sx * .030, -.068)], CH - rec, CH - rec + .010, cell))
        G[k + "_glow"] = J(k + "_glow", *g)
        if not LOW and k == "cw":
            for sx in (1, -1):
                for sz in (1, -1):                                    # corner irons with bolts
                    a = [(0, 0), (-.125, 0), (-.125, -.026), (-.052, -.034), (-.034, -.052), (-.026, -.125), (0, -.125)]; o = slab("ir", [(sx * (CH + .0015 + x), sz * (CH + .0015 + z)) for x, z in a], .0040, "xz", CH + .0006, CIRON, .0006); L.append(o)
                    for x, z in ((-.018, -.018), (-.106, -.014), (-.014, -.106)): L.append(xf(hexbolt(7.5, 4.5, CIRON), aim((sx * (CH + x), CH + .0025, sz * (CH + z)), (0, 1, 0))))
        if not LOW and k == "cd":
            for s in (1, -1): L += [bx("lt", (.052, .010, .040), (s * .185, CH + .002, CH - .024), STEEL_, .003), bx("lb", (.030, .014, .012), (s * .185, CH + .004, CH - .038), STEEL_, .002)]
            hd = [(-.055, CH - .004, CH - .024), (-.052, CH + .016, CH - .024), (.052, CH + .016, CH - .024), (.055, CH - .004, CH - .024)]; L.append(pipe("hn", hd, .0055, RUB, 6))
        if not LOW and k == "ce":
            for s in (1, -1):
                for i in range(3): L.append(bx("rb", (.0065, .0070, .160), (s * (.205 + .026 * i), CH - rec + .003, 0), EFRAME, .0015))
        G[k + "_side"] = J(k + "_side", *L)
        cap = [panel(cp, CH - w, CH - rec), frame_side(fp, w, rec, 0)] if k != "cd" else [panel(cp, CH - w, CH - rec), frame_side(fp, w, rec, 0)]
        o = J(k + "_cap", *cap); G[k + "_cap"] = xf(o, R("X", -90))    # front -> top
    if not LOW: G["cd_ball"] = J("cd_ball", lathe_uv("b", [(27, -20), (31, -6), (29, 8), (20, 20), (0, 27)], 12, "Z", part=DCORN, scale=MM))
    G["ce_post"] = J("ce_post", sweep("p", [(0, 0, -CH - .004), (0, 0, CH + .004)], circ(.0190, 4 if LOW else 10), ETUBE, side=(1, 0, 0)), *([] if LOW else [lat("c", [(23, 0), (24, 2), (24, 22), (21, 25), (0, 25.4)], 10, (0, 0, s * (CH - .014)), (0, 0, s), RUB) for s in (1, -1)]))


def crate_items(k):
    I = [(k + s, R("Z", 90 * i)) for i in range(4) for s in ("_side", "_glow")] + [(k + "_cap", T()), (k + "_cap", R("X", 180))]
    if k == "cd" and not LOW: I += [("cd_ball", aim((sx * (CH - .012), sf * (CH - .012), sz * (CH - .012)), (sx, sf, sz))) for sx in (1, -1) for sf in (1, -1) for sz in (1, -1)]
    if k == "ce": I += [("ce_post", Tr(sx * (CH - .008), sf * (CH - .008), 0)) for sx in (1, -1) for sf in (1, -1)]
    return I


# =====================================================================================================================
#  assembly
# =====================================================================================================================
ASSETS = {"skate_l": skate_items, "jetboard": jet_items, "headlamp": lambda: [("hl_body", T()), ("hl_lens", T())], "launcher": launcher_items, "rocket": rocket_items, "drone": drone_items,
          "drone_rotor": lambda: [("rt_hub", T()), ("rt_blade", T()), ("rt_blade", R("Z", 180))], "crate_rocket": lambda: crate_items("cw"), "crate_drone": lambda: crate_items("cd"), "crate_energy": lambda: crate_items("ce")}
EMPTIES = {"jet_l": (POD_X, *POD_M), "jet_r": (-POD_X, *POD_M), "muzzle": (0, .450, LZ), **{f"rotor_{i}": (x * DM, f * DM, DZ) for i, (x, f) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1)))}}
A_KEYS = ("sk_", "jb_", "hl_", "a_")


def is_glow(k, G): return int(get_part(G[k])[0]) >= 500
def in_a(k): return k.startswith(A_KEYS)


WEIGHT = {"jb_deck": .56, "jb_base": .40, "jb_static": .40, "jb_bar": .30, "jb_wheel": .34, "jb_nut": .5, "jb_bolt": 1.0, "sk_plate": .42, "sk_wheel": 1.35, "sk_side": 1.15, "sk_cup": 1.15, "hl_body": 2.3, "sk_buckle": 1.25, "sk_axle": 1.0, "jb_plate": .8, "jb_tank": 1.25, "jb_pod": 1.1,
          "cw_side": .50, "cw_cap": .30, "cd_side": .50, "cd_cap": .30, "ce_side": .50, "ce_cap": .30, "ce_post": .45, "cd_ball": .6, "la_tube": .92, "la_bore": .16, "la_pad": .75, "la_wrap": .8, "ro_body": 1.35, "ro_fin": 1.3, "dr_guard": .55, "dr_leg": .7, "dr_shell": 1.35, "dr_batt": 1.1, "rt_blade": 1.0}


def masters(low=False, high=None):
    global LOW
    LOW = low; G = {}; t = time.time()
    skate_masters(G); jet_masters(G, high); lamp_masters(G); launcher_masters(G); rocket_masters(G); drone_masters(G); crate_masters(G)
    for k, o in G.items():
        _ren(o, k + ("_lo" if low else ""))
        if not is_glow(k, G) and not o.get("keep_uv"): finish_normals(o, 38, not low and not k.startswith(("cw", "cd_s", "cd_c", "ce_s", "ce_c")))
        o.hide_render = True
    LOW = False; log(f"masters low={low} {len(G)} pieces {time.time() - t:.1f}s"); return G


def _ren(o, n): o.name = n; o.data.name = n; return o


def kit():
    """near masters with their packed UVs"""
    G = masters(); z = np.load(os.path.join(W_, "gear_uv.npz"))
    for k, o in G.items():
        if not is_glow(k, G): set_uv(o, z[k])
    return G


def carry_uv(low, high):
    """texels of the near piece for a coarser one: every face takes the island under it, each corner goes through the plane of the nearest triangle, looked up a
    little inside the face so that corners on a seam stay on their own side"""
    from mathutils.bvhtree import BVHTree
    me = high.data; me.calc_loop_triangles(); co = verts_of(high).astype(float); uv = get_uv(high).astype(float)
    tv = np.array([tuple(t.vertices) for t in me.loop_triangles]); tl = np.array([tuple(t.loops) for t in me.loop_triangles]); tp = np.array([t.polygon_index for t in me.loop_triangles])
    isl = uv_islands(high)[tp]; hp = get_part(high)[tp]; nr_ = np.cross(co[tv[:, 1]] - co[tv[:, 0]], co[tv[:, 2]] - co[tv[:, 0]]); nr_ /= np.linalg.norm(nr_, axis=1, keepdims=True) + 1e-20
    lp = get_part(low); lco = verts_of(low).astype(float); out = np.zeros((len(low.data.loops), 2)); trees = {}

    def tree(key, sel):
        if key not in trees: idx = np.nonzero(sel)[0]; trees[key] = (BVHTree.FromPolygons([tuple(c) for c in co], [tuple(int(i) for i in tv[k]) for k in idx]), idx)
        return trees[key]
    for f in low.data.polygons:
        c = np.array(f.center); n = np.array(f.normal); s = hp == lp[f.index]; s = s if s.any() else np.ones(len(hp), bool); s2 = s & (nr_ @ n > .3); q = tuple(np.round(n * 2).astype(int)); s2 = s2 if s2.any() else s
        bv, idx = tree((int(lp[f.index]), q), s2); i = int(isl[idx[bv.find_nearest(Vector(c))[2]]]); s3 = (isl == i) & (nr_ @ n > .1); s3 = s3 if s3.any() else isl == i; bv, idx = tree(("i", i, q), s3)
        for li, vi in zip(f.loop_indices, f.vertices):
            t = idx[bv.find_nearest(Vector(lco[vi] * .93 + c * .07))[2]]; a, b, d = co[tv[t]]; e1, e2, r = b - a, d - a, lco[vi] - a; m = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
            w = np.linalg.solve(m + np.eye(2) * 1e-14, np.array([r @ e1, r @ e2])); w = np.clip(w, -4, 5); u = uv[tl[t]]; out[li] = u[0] + w[0] * (u[1] - u[0]) + w[1] * (u[2] - u[0])
    # never leave the island
    set_uv(low, np.clip(out, 0, 1)); return low


def low_kit(G):
    H = masters(True, G)
    for k, o in H.items():
        if not is_glow(k, H) and not o.get("keep_uv"): carry_uv(o, G[k])
    return H


def assemble(G, name, low=False, M=None):
    global LOW
    LOW = low; items = ASSETS["skate_l" if name.startswith("skate") else name](); LOW = False; mx = S(-1, 1, 1) if name == "skate_r" else T(); L = []
    for k, m in items: o = xf(duplicate(G[k]), (M or T()) @ mx @ m); o.hide_render = False; L.append(o)
    return L


def stage_mesh():
    reset(); G = masters(); out = {}
    for at in "ab":
        ks = [k for k in G if not is_glow(k, G) and in_a(k) == (at == "a")]
        pack([G[k] for k in ks], (2, 2, SIZE - 2, SIZE - 2), (SIZE, SIZE), margin=3, weights=[WEIGHT.get(k, 1.0) for k in ks], log_name="atlas " + at)
        for k in ks: out[k] = get_uv(G[k])
    np.savez_compressed(os.path.join(W_, "gear_uv.npz"), **out)
    for low in (False, True):
        H = G if not low else masters(True, G)
        for n in ASSETS: L = assemble(H, n, low); log(f"{'LOD1' if low else 'LOD0'} {n:14s} {sum(tris(o) for o in L):6d} tris"); purge(L)


# =====================================================================================================================
#  sheets
# =====================================================================================================================
POS = {"skate_l": (0, 0, .095), "jetboard": (0, 0, 0), "launcher": (0, 0, .6), "rocket": (0, 0, .2), "drone": (0, 0, .4), "drone_rotor": (0, 0, .1), "headlamp": (0, 0, .1), "crate_rocket": (0, 0, .5), "crate_drone": (0, 0, .5), "crate_energy": (0, 0, .5)}


def stage_shape(names, low=False):
    reset(); G = masters(); G = masters(True, G) if low else G; s = bpy.context.scene; ims = []
    s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.cavity_type = "BOTH"; s.display.shading.color_type = "RANDOM"
    for n in names or ASSETS:
        L = assemble(G, n, low); c = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in L]); mid = (c.min(0) + c.max(0)) / 2; r = np.linalg.norm(c.max(0) - c.min(0))
        views = ((35, 18), (145, 24)) if len(names) != 1 else ((40, 15), (145, 25), (90, 3), (215, 40), (0, 5), (300, -20))
        p = os.path.join(W_, "_t.png"); sh = [dict(loc=mid + r * 1.75 * np.array((math.sin(math.radians(a)) * math.cos(math.radians(e)), -math.cos(math.radians(a)) * math.cos(math.radians(e)), math.sin(math.radians(e)))), tgt=mid, lens=62) for a, e in views]
        shoot(p, sh, (330, 260) if len(names) != 1 else (490, 380), 2, engine="BLENDER_WORKBENCH"); ims.append(Image.open(p).copy()); purge(L)
    cols = 1 if len(ims) == 1 else 2 if len(ims) < 7 else 2; w, h = ims[0].size; sheet = Image.new("RGB", (cols * w, math.ceil(len(ims) / cols) * h))
    for i, im in enumerate(ims): sheet.paste(im, (i % cols * w, i // cols * h))
    if sheet.size[0] > 1000: sheet = sheet.resize((1000, int(sheet.size[1] * 1000 / sheet.size[0])))
    f = os.path.join(W_, "shape_" + ("low_" if low else "") + ("_".join(names) or "all")[:40] + ".png"); sheet.save(f); log("sheet", f)


# =====================================================================================================================
#  occlusion
# =====================================================================================================================
def stage_ao(at):
    reset(); G = kit(); plain = B._plain(); tg, occ, seen = [], [], set(); t = time.time()
    for i, n in enumerate(ASSETS):
        for k, m in ASSETS[n]():
            if is_glow(k, G): continue
            o = xf(duplicate(G[k]), T(4.0 * i, 0, 0) @ m); set_material(o, plain); o.hide_render = False
            if in_a(k) == (at == "a") and k not in seen: seen.add(k); tg.append(o)
            else: occ.append(o)
    for k in G:
        if in_a(k) == (at == "a") and k not in seen and not is_glow(k, G): o = xf(duplicate(G[k]), T(4.0 * len(seen), 40, 0)); set_material(o, plain); o.hide_render = False; seen.add(k); tg.append(o)
    low = merge(tg, "ao_low"); out = dict(wide=bake_ao(low, 1024, 36, .22).astype(np.float16), fine=bake_ao(low, 1024, 24, .016).astype(np.float16))
    np.savez_compressed(os.path.join(W_, f"gear_ao_{at}.npz"), **out); log(f"AO {at} {time.time() - t:.0f}s")


# =====================================================================================================================
#  paint
# =====================================================================================================================
CREAM, ORANGE, TEAL, YELLOW, RED, INK = C(222, 209, 178), C(222, 88, 30), C(36, 98, 102), C(226, 168, 44), C(178, 44, 26), C(38, 37, 38)


class Skin:
    def __init__(self, at):
        self.G = kit(); self.keys = [k for k in self.G if not is_glow(k, self.G) and in_a(k) == (at == "a")]; objs = [self.G[k] for k in self.keys]
        self.tx = tx = Texels(objs, SIZE); n = tx.n_tex; ao = np.load(os.path.join(W_, f"gear_ao_{at}.npz")); self.wide = tx.take(ao["wide"].astype(np.float32)); self.fine = tx.take(ao["fine"].astype(np.float32))
        self.col = np.full((n, 3), .5, np.float32); self.rough = np.full(n, .6, np.float32); self.metal = np.zeros(n, np.float32); self.h = np.zeros(n, np.float32); self.occ = np.ones(n, np.float32); self.tint = np.zeros(n, np.float32)
        self.ec, self.ei = edge_dist(tx, objs, 30, .002, .02); self.p = tx.p; self.f = -tx.p[:, 1]; self.pn = tx.p + tx.obj[:, None] * np.array([1.7, .9, 2.3], np.float32)
        self.uv = np.stack([tx.xx * tx.mu, tx.yy * tx.mv], 1)          # metres along the two axes of the sheet, for weaves and wraps

    def m(self, *ks): return np.isin(self.tx.obj, [self.keys.index(k) for k in ks if k in self.keys])
    def pt(self, *ids): return np.isin(self.tx.part, ids)

    def grime(self, k, a=.5, seed=0, tone=(84, 71, 56)):
        q = self.pn[k]; cav = np.clip(1.2 - self.fine[k] * 1.2, 0, 1) + .4 * np.clip(.8 - self.wide[k], 0, 1); up = np.clip(self.tx.n[k][:, 2], 0, 1)
        g = np.clip(cav * (1.1 + .9 * nz(q, 70, 4, 40 + seed)) * a * 1.25 + a * .42 * sst(.0, .6, nz(q, 26, 5, 41 + seed)) * (.45 + .55 * up), 0, .9)
        self.col[k] = mix(self.col[k], C(*tone)[None] * (1 + .15 * nz(q, 300, 3, 42 + seed))[:, None], g); self.rough[k] = mix(self.rough[k], .9, g); self.metal[k] *= 1 - .85 * g

    def scratch(self, k, a=.3, to=None, seed=0, dens=.42):
        q = self.pn[k]; s = np.zeros(len(q), np.float32)
        for i, d in enumerate(((1, .35, .2), (.3, 1, -.4), (-.5, .7, .9))):
            d = np.array(d) / np.linalg.norm(d); e1 = np.cross(d, (.2, .3, 1)); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
            s = np.maximum(s, sst(dens, dens + .08, nz(np.stack([q @ d * 22, q @ e1 * 900, q @ e2 * 900], 1), 1.0, 2, 60 + seed + i)) * sst(-.1, .3, nz(q, 30, 2, 66 + seed + i)))
        self.col[k] = mix(self.col[k], C(196, 192, 184) if to is None else to, a * s); self.rough[k] += .10 * s * a; self.h[k] -= .00002 * s

    def bare(self, k, base, r=.38, brush=(300, 300, 300), seed=0, dirty=.45, rst=0.0, metal=.95):
        q = self.pn[k]; t = nz(np.stack([q[:, 0] * brush[0], q[:, 1] * brush[1], q[:, 2] * brush[2]], 1), 1.0, 2, 10 + seed); big = nz(q, 24, 4, 11 + seed)
        self.col[k] = C(*base)[None] * (1 + .06 * t + .07 * big)[:, None]; self.rough[k] = r + .06 * t + .09 * big; self.metal[k] = metal; self.h[k] = .000010 * t
        e = 1 - sst(.0002, .0011, self.ec[k]); self.col[k] *= (1 + .12 * e)[:, None]; self.rough[k] -= .07 * e; self.scratch(k, .30, seed=seed)
        if rst:
            a = rst * np.clip(sst(.02, .40, nz(q, 55, 5, 12 + seed) + .35 * np.clip(.9 - self.fine[k], 0, 1)), 0, 1); self.col[k], self.rough[k], self.metal[k], self.h[k] = rust(q, self.col[k], self.rough[k], self.metal[k], self.h[k], a, seed)
        self.grime(k, dirty, seed)

    def enamel(self, k, base, r=.36, chip=.5, seed=0, under=(150, 149, 146), dirty=.45, prime=(118, 62, 44), um=.9, scr=.35):
        """brush or can paint on metal: chips from the edges with a primer rim, scratches, dulled patches"""
        q = self.pn[k]; base = np.asarray(base, np.float32); base = np.tile(base, (int(k.sum()), 1)) if base.ndim == 1 else base; n1 = nz(q, 38, 5, 20 + seed); n2 = nz(q, 240, 4, 21 + seed)
        self.col[k] = base * (1 + .05 * n1 + .025 * n2)[:, None]; self.rough[k] = r + .10 * sst(-.1, .5, n1) + .04 * n2; self.metal[k] = 0; self.h[k] = .000014 * nz(q, 520, 2, 22 + seed)
        self.scratch(k, scr, mix(base, C(236, 230, 218), .55), seed)
        v = chip * (1.25 * np.exp(-self.ec[k] / .0016) * sst(-.30, .25, n1) + .22) + .55 * n2 + .42 * nz(q, 75, 4, 23 + seed); a = sst(.60, .645, v); b = sst(.535, .575, v)
        self.col[k] = mix(self.col[k], C(*prime), b); um_ = C(*under)[None] * (1 + .10 * n2)[:, None]; self.col[k] = mix(self.col[k], um_, a); self.rough[k] = mix(self.rough[k], .42, a); self.metal[k] = um * a; self.h[k] -= .00007 * a + .00003 * b
        self.grime(k, dirty, seed)

    def soft(self, k, base, r=.7, bump=.00003, f=500, seed=0, dirty=.5, var=.08):
        q = self.pn[k]; n = nz(q, f, 3, 30 + seed); b = nz(q, 30, 4, 31 + seed); base = np.asarray(base, np.float32); base = base[None] if base.ndim == 1 else base
        self.col[k] = base * (1 + var * b + .06 * n)[:, None]; self.rough[k] = r + .05 * n + .05 * b; self.metal[k] = 0; self.h[k] = bump * n; e = 1 - sst(.0002, .0016, self.ec[k]); self.col[k] = mix(self.col[k], self.col[k] * 1.25 + .03, .6 * e); self.grime(k, dirty, seed)

    def heat(self, k, t, seed=0, soot=.5):
        """steel that glowed: t = 0 at the hot end, 1 where it stayed clean"""
        q = self.pn[k]; t = t + .10 * nz(q, 26, 4, 70 + seed) + .03 * nz(q, 150, 3, 71 + seed)
        ks = [(-.2, (78, 70, 66)), (.10, (104, 92, 88)), (.26, (92, 104, 132)), (.40, (104, 88, 136)), (.52, (150, 104, 98)), (.66, (186, 146, 92)), (.84, (182, 172, 148)), (1.0, (168, 166, 162))]; x = [a for a, _ in ks]
        self.bare(k, (170, 168, 164), .34, seed=seed, dirty=.2); g = self.col[k].mean(1) / (168 / 255); c = np.stack([np.interp(t, x, [b[i] / 255 for _, b in ks]) for i in range(3)], 1); self.col[k] = c * g[:, None]
        s = soot * sst(.35, -.12, t) if False else soot * (1 - sst(-.12, .35, t)) * (.7 + .6 * nz(q, 60, 4, 72 + seed)); s = np.clip(s, 0, .95); self.col[k] = mix(self.col[k], C(40, 36, 34), s); self.rough[k] = mix(self.rough[k], .86, s); self.metal[k] *= 1 - .8 * s

    def dark(self, k, s, r=.9):
        """soot over whatever is there"""
        s = np.clip(s, 0, .96); self.col[k] = mix(self.col[k], C(38, 34, 32), s); self.rough[k] = mix(self.rough[k], r, s); self.metal[k] *= 1 - s

    def web(self, k, base, stripe=None, seed=0):
        """woven strap: twill ribs along and across the sheet, a coloured line down the middle"""
        u = self.uv[k]; w = np.sin(u[:, 0] * 2 * math.pi / .0017) * np.sin(u[:, 1] * 2 * math.pi / .0017 + np.where(np.sin(u[:, 0] * math.pi / .0017) > 0, 0, math.pi)); self.soft(k, base, .82, 0, 900, seed, .5)
        self.col[k] *= (1 + .16 * w)[:, None]; self.h[k] = .00012 * w; fr = 1 - sst(.0004, .0016, self.ec[k]); self.col[k] = mix(self.col[k], C(120, 112, 100), .35 * fr * sst(-.1, .3, nz(self.pn[k], 300, 3, 34 + seed)))

    def save(self, name, tint, q=(84, 84, 80), orm_size=1024):
        tx = self.tx; occ = np.clip(self.wide * self.occ * (.55 + .45 * np.clip(self.fine * 1.1, 0, 1)), .08, 1); w = lambda f: os.path.join(W_, f"{name}_{f}"); base = np.clip(self.col, 32 / 255, 238 / 255)
        if tint: base = np.concatenate([base, self.tint[:, None]], 1)
        save_img(w("base.webp"), tx.img(base), q[0]); nm = tx.normal(self.h); save_normal(w("normal.jpg"), nm, q[1]); o = tx.img(np.stack([occ, np.clip(self.rough, .10, 1), np.clip(self.metal, 0, 1)], 1)); orm_size = min(orm_size, SIZE); s = SIZE // orm_size
        save_img(w("orm.jpg"), o.reshape(orm_size, s, orm_size, s, 3).mean((1, 3)), q[2])
        for f in ("base.webp", "normal.jpg", "orm.jpg"): log(name, f, f"{os.path.getsize(w(f)) / 1024:.0f} KB")


def draw(w, h, fn, ppu=2400):
    """picture in metres round its middle, y down -> sampler(u right, v down)"""
    cv = Canvas(w, h, ppu, "center"); im = fn(cv)
    return lambda u, v: map_coordinates(im, [(np.asarray(v) + h / 2) * ppu - .5, (np.asarray(u) + w / 2) * ppu - .5], order=1, mode="constant")


def brushed(S, k, a, seed=0, amt=.35):
    """hand painted: thin where the brush ran dry"""
    return a * (1 - amt * sst(.10, .45, nz(S.pn[k] * (1, .35, 1), 220, 4, 80 + seed)))


def soft_band(x, a, b, w=.0006): return sst(a - w, a + w, x) * (1 - sst(b - w, b + w, x))


def paint_a():
    S = Skin("a"); p, f, n, tx = S.p, S.f, S.tx.n, S.tx; MMs = MM
    # ---- urethane: light, takes the wheel colour of the rider
    for a, b in (((URETH, USIDE), (CORE_, BEAR_)), ((WTREAD, WSIDE), (WCORE,))):
        k = S.pt(*a); q = S.pn[k]; tr = np.isin(tx.part[k], (URETH, WTREAD)); lay = TintLayers(np.array([.925, .912, .895], np.float32), int(k.sum())); lay.shade(1 + .05 * nz(q, 90, 4, 1)); d = np.where(tr, .30 + .45 * sst(-.2, .5, nz(q, 120, 4, 2)), .06 + .22 * sst(0, .5, nz(q, 80, 4, 3)))
        lay.over(C(98, 82, 70), np.clip(d, 0, .7)); S.col[k], S.tint[k] = lay.result(); S.rough[k] = np.where(tr, .66, .36) + .2 * d; S.h[k] = np.where(tr, -.00006 * sst(.25, .4, nz(q, 500, 3, 4)), 0)
        k = S.pt(*b); S.soft(k, C(46, 45, 46), .5, seed=3)
    k = S.pt(BEAR_); S.bare(k, (176, 174, 168), .3, seed=4)
    q = p[S.m("sk_wheel")] / MM; k = S.m("sk_wheel"); r = np.hypot(q[:, 1], q[:, 2]); th = np.arctan2(q[:, 2], q[:, 1]); win = sst(.15, .4, np.cos(th * 5)) * sst(12.8, 13.4, r) * (1 - sst(21.4, 22.2, r)); S.col[k] = mix(S.col[k], C(32, 31, 31), .85 * win); S.h[k] -= .0009 * win; S.occ[k] *= 1 - .5 * win
    # ---- skate frame
    k = S.pt(ALU, ALU_C); S.bare(k, (182, 183, 184), .34, (60, 6, 900), 5, .5)
    k = S.m("sk_side") & (np.abs(n[:, 0]) > .7); q = np.stack([f[k], p[k][:, 2]], 1); ho = np.zeros(len(q), np.float32); rim = ho.copy()
    for c, r in [((m + d, z), r) for m in (-.0185, .0605, .1395) for d, z, r in ((0, -.0235, .0062), (-.0155, -.0215, .0032), (.0155, -.0215, .0032))]:
        dd = np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]); ho = np.maximum(ho, 1 - sst(r - .0004, r + .0002, dd)); rim = np.maximum(rim, np.exp(-((dd - r - .0004) / .0005) ** 2))
    S.col[k] = mix(S.col[k], C(34, 32, 31), ho); S.metal[k] *= 1 - ho; S.rough[k] = mix(S.rough[k], .9, ho); S.h[k] += -.0009 * ho + .0001 * rim; S.occ[k] *= 1 - .6 * ho; S.col[k] = mix(S.col[k], C(214, 212, 208), .4 * rim)
    S.bare(S.pt(STEEL_), (150, 148, 144), .40, seed=6, dirty=.5, rst=.42); S.bare(S.pt(BOLT_), (128, 126, 122), .38, seed=7, dirty=.6, rst=.3); S.bare(S.pt(BRASS), (186, 146, 74), .34, seed=8, dirty=.5)
    S.soft(S.pt(PLATE), C(58, 57, 58), .85, .00008, 700, 8); S.soft(S.pt(RUB), C(48, 47, 47), .84, .00003, 600, 9, .55); S.soft(S.pt(PLAST), C(46, 46, 49), .52, .00001, 400, 10, .4); S.soft(S.pt(PADS), ORANGE, .46, .00001, 400, 11, .35, .05)
    k = S.pt(FOAM); q = S.pn[k]; F1, F2, _ = nw(q, 420, 3); S.soft(k, C(74, 72, 72), .95, 0, 300, 12, .4); crumb = sst(.20, .42, nz(q, 90, 4, 5)); S.col[k] = mix(S.col[k], C(150, 128, 92), .55 * crumb); S.h[k] = -.00030 * sst(.5, .15, F1) if False else -.00026 * (1 - sst(.12, .5, F1)) - .0005 * crumb
    # heel cup: petrol enamel, cream lip, a little half sun at the back
    k = S.m("sk_cup"); q = p[k]; x, z = q[:, 0] - .006, q[:, 2]; b = np.tile(TEAL, (len(q), 1)); s = np.abs(q[:, 0] - .006); top = np.interp(-q[:, 1], [-.0905, -.066, -.030, .012], [.067, .0655, .058, .026]); b = mix(b, CREAM, brushed(S, k, soft_band(top - z, .0055, .0105, .0004), 1))
    back = sst(-.070, -.078, -q[:, 1]) if False else 1 - sst(-.079, -.072, -q[:, 1]); d = np.hypot(x, z - .0235); sun = (1 - sst(.0138, .0143, d)) * sst(.0232, .0237, z) * (1 - .9 * soft_band(z, .0268, .0278, .0002)) * (1 - .9 * soft_band(z, .0306, .0312, .0002)); rays = soft_band(z, .0195, .0212, .0003) * (np.abs(x) < .0145)
    b = mix(b, C(232, 104, 34), brushed(S, k, np.maximum(sun, 0) * back, 2, .25)); b = mix(b, CREAM, rays * back); S.enamel(k, b, .34, .62, 13)
    S.web(S.pt(WEB), C(50, 49, 52), seed=14)
    for kk, w in (("sk_strap1", .024), ("sk_strap2", .020)):
        k = S.m(kk); d = np.abs(f[k] - np.where(True, float(kk[-1] == "1") * .114 + float(kk[-1] == "2") * .166, 0) + (.10 if kk[-1] == "1" else .12) * np.maximum(p[k][:, 2], 0)); st = np.maximum(soft_band(d, .0034, .0052, .0003), 0); S.col[k] = mix(S.col[k], ORANGE * .9, .85 * st)
    for kk, c0 in (("sk_pad1", .114), ("sk_pad2", .166)):                                      # moulded ribs on the strap pads
        k = S.m(kk); a = np.arctan2(p[k][:, 2] - .02, p[k][:, 0] - .006); g = np.cos(a * 46); S.h[k] += .00025 * sst(-.2, .6, g); S.col[k] *= (1 - .16 * (1 - sst(-.5, .2, g)))[:, None]
    # ---- jet board: trucks
    S.bare(S.pt(THANG), (176, 177, 179), .36, (20, 900, 900), 20, .55); k = S.pt(TBASE); S.enamel(k, C(50, 50, 53), .44, .6, 21, prime=(90, 88, 86)); S.soft(S.pt(TBUSH), C(206, 142, 60), .42, seed=22); S.soft(S.pt(TCUP), C(176, 44, 30), .5, seed=23); S.soft(S.pt(TNYL), C(206, 203, 190), .55, seed=24)
    k = S.pt(PLY_); q = p[k]; u = np.clip((B.deck_top(q[:, 0], -q[:, 1]) - q[:, 2]) / B.THICK, 0, .999) * 9; ly = np.floor(u).astype(int); wd = np.where((ly % 2)[:, None] == 0, C(196, 160, 110)[None], C(150, 108, 70)[None]); wd = np.where((ly == 4)[:, None], C(196, 78, 36)[None], wd); gl = np.abs(u - np.round(u)) < .10
    S.soft(k, wd * (1 + .12 * nz(q * (1, .12, 1), 500, 3, 25))[:, None], .6, .00002, 500, 25, .4); S.col[k] = mix(S.col[k], C(70, 50, 36), .6 * gl); S.dark(k, .85 * (1 - sst(-.47, -.38, f[k] + .02 * nz(q, 40, 3, 26))))
    # grip: black grit, two hand masked stripes, foot wear, a tail that caught fire more than once
    k = S.pt(GRIP_); q = p[k]; x, ff = q[:, 0], f[k]; wn = S.tx.blur(np.random.default_rng(5).random(tx.n_tex).astype(np.float32), .6)[k]; gr = (wn - .5) / .12; c = np.full((len(q), 3), .165, np.float32) * (1 + .20 * np.clip(gr, -2, 3))[:, None]
    wob = .0012 * nz(q, 14, 3, 27); st = np.maximum(soft_band(x + wob, .018, .034, .0010), soft_band(x + wob, .042, .047, .0010)) * soft_band(ff, -.30, .425, .001); cv = draw(.13, .13, lambda c_: text(c_, "93", 0, -.045, .09, track=.18, weight=.20), 1200); num = cv(-(x + .045), -(ff - .20))
    c = mix(c, C(206, 84, 34), st * (.62 + .16 * np.clip(gr, -2, 2))); c = mix(c, CREAM * .92, num * (.62 + .16 * np.clip(gr, -2, 2))); wear = np.zeros(len(q), np.float32)
    for cx, cf, dg, s0 in ((.004, .292, 38, 31), (-.004, -.300, 14, 47)):
        fm, _, _ = B._foot_mask(x, ff, cx, cf, dg); wear = np.maximum(wear, fm * sst(-.5, .5, nz(q, 26, 4, s0)))
    dust = .30 * sst(0, .6, nz(q, 13, 5, 28)); c = mix(c, C(126, 114, 98), dust); c = mix(c, C(88, 80, 72), .5 * wear); S.col[k] = c; S.rough[k] = .92 - .25 * wear - .04 * np.clip(gr, -2, 2); S.h[k] = .00008 * np.clip(gr, -2, 2.5) * (1 - .7 * wear)
    S.dark(k, 1.0 * (1 - sst(-.445, -.375, ff + .05 * nz(q, 22, 5, 29))), .95)
    ash = (1 - sst(-.46, -.40, ff)) * sst(.10, .35, nz(q, 60, 5, 30)); S.col[k] = mix(S.col[k], C(150, 142, 134), .5 * ash)
    # underside: petrol paint, sun over the road, long scrapes
    k = S.pt(UNDER); q = p[k]; x, ff = q[:, 0], f[k]; b = np.tile(TEAL * 1.05, (len(q), 1)); d = np.hypot(x, ff - .02); sun = (1 - sst(.084, .0855, d)) * sst(.0, .001, ff - .02)
    for i in range(4): sun *= 1 - soft_band(ff - .02, .012 + .019 * i, .0165 + .0185 * i, .0004)
    b = mix(b, mix(C(238, 142, 44), C(206, 58, 26), sst(.09, .0, ff - .02) if False else 1 - sst(0, .085, ff - .02)), sun); w = .006 + .30 * np.clip(.012 - ff, 0, .3) ** 1.0; road = (np.abs(x) < np.minimum(w, .085)) & (ff < .012) & (ff > -.20); b = mix(b, C(44, 42, 44), road.astype(np.float32)); dash = (np.abs(x) < .002 + .012 * np.clip(-ff, 0, .2)) & road & (np.sin(1 / np.maximum(.03, .05 - ff) * 9) > 0); b = mix(b, YELLOW, dash.astype(np.float32))
    tt = draw(.22, .07, lambda c_: text(c_, "JET NO.2", 0, -.015, .030, track=.18, weight=.19), 1800); b = mix(b, CREAM, tt(x, -(ff - .175)) if False else tt(-x * -1, -(ff - .165))); S.enamel(k, b, .40, .42, 31, under=(188, 150, 104), prime=(206, 190, 160), um=0)
    sc = sst(.30, .42, nz(np.stack([x * 420, ff * 7, x * 0], 1), 1.0, 3, 33)) * sst(-.1, .3, nz(q, 9, 3, 34)); S.col[k] = mix(S.col[k], C(186, 150, 106), .8 * sc); S.rough[k] = mix(S.rough[k], .7, sc); S.dark(k, .9 * (1 - sst(-.46, -.36, ff + .05 * nz(q, 24, 4, 35))))
    # ---- pods, tank, plate
    ax = lambda k: POD_L - (f[k] - POD_M[0]) * math.hypot(1, POD_S)                                 # metres from the nose, good enough for bands
    k = S.pt(PODP); h_ = ax(k); b = np.tile(CREAM, (int(k.sum()), 1)); b = mix(b, ORANGE, brushed(S, k, soft_band(h_, .052, .080, .0005), 3, .25)); b = mix(b, INK, soft_band(h_, .0825, .0850, .0003)); S.enamel(k, b, .34, .50, 36); S.dark(k, .75 * sst(.078, .098, h_ + .02 * nz(p[k], 60, 4, 37)))
    S.bare(S.pt(LIPS), (196, 197, 198), .24, seed=38, dirty=.35); k = S.pt(FAN); q = p[k]; c = np.array(pod_at(.023)); a = np.arctan2(q[:, 2] - c[2], q[:, 0] - c[0]); r = np.hypot(q[:, 2] - c[2], q[:, 0] - c[0]); S.bare(k, (120, 120, 122), .4, seed=39); bl = np.mod(a * 9 / (2 * math.pi) + r * 14, 1); S.col[k] *= (.35 + .95 * bl)[:, None]; S.h[k] = .0022 * bl; S.occ[k] *= .75
    S.enamel(S.pt(SPIN), ORANGE, .36, .4, 40); S.soft(S.pt(BORE), C(44, 42, 42), .8, seed=41)
    k = S.pt(HEAT); S.heat(k, (f[k] - POD_M[0]) / .075, 42, .55); k = S.pt(FLARE); S.soft(k, C(58, 48, 44), .85, .00005, 300, 43); q = p[k]; S.col[k] = mix(S.col[k], C(132, 84, 60), .4 * sst(0, .4, nz(q, 90, 4, 44)))
    k = S.pt(TANKP); q = p[k]; ff = f[k]; b = np.tile(C(186, 48, 28), (len(q), 1)); a = np.arctan2(q[:, 0], q[:, 2] - .1612); u = a * .0298; g = -.388 - ff; b = mix(b, CREAM, brushed(S, k, soft_band(g, .0445, .0785, .0004), 4, .25)); tt = draw(.13, .034, lambda c_: np.maximum(text(c_, "FIZZ" if False else "HOT", -.032, -.0085, .017, track=.2, weight=.21), text(c_, "HOT", .032, -.0085, .017, track=.2, weight=.21)), 5000)
    b = mix(b, C(40, 38, 38), brushed(S, k, tt(-u, g - .0615), 5, .3)); hz = soft_band(g, .096, .108, .0004); b = mix(b, np.where((np.sin((u + g) * 2 * math.pi / .014) > 0)[:, None], YELLOW[None], INK[None]), hz); S.enamel(k, b, .30, .45, 45); S.dark(k, .8 * sst(.100, .125, g + .015 * nz(q, 60, 4, 46)))
    k = S.pt(HOSE); u = S.uv[k]; w = np.sin((u[:, 0] + u[:, 1]) * 2 * math.pi / .0016) * np.sin((u[:, 0] - u[:, 1]) * 2 * math.pi / .0016); S.soft(k, C(128, 126, 122), .5, 0, 400, 47, .5); S.col[k] *= (1 + .28 * w)[:, None]; S.metal[k] = .5; S.h[k] = .00013 * w
    k = S.pt(SCORCH); q = p[k]; S.heat(k, .15 + 1.0 * np.clip((f[k] + .480) / .085, 0, 1) - .55 * np.exp(-((np.abs(q[:, 0]) - POD_X) / .024) ** 2), 48, .6)
    k = S.m("jb_bumper"); S.dark(k, .8 * (1 - sst(-.555, -.49, f[k] + .02 * nz(p[k], 40, 3, 49)))); k = S.m("jb_saddle"); S.dark(k, .25 + .35 * sst(-.1, .4, nz(p[k], 60, 4, 50)))
    k = S.m("sk_brake") & S.pt(RUB); S.col[k] = mix(S.col[k], C(92, 86, 80), .6 * (1 - sst(-.078, -.066, p[k][:, 2] + .004 * nz(p[k], 200, 3, 51))))
    # ---- head lamp
    k = S.pt(LAMPB); S.enamel(k, C(60, 62, 64), .42, .22, 52, prime=(96, 94, 92), dirty=.35); S.bare(S.pt(REFL), (214, 213, 208), .18, seed=53, dirty=.1)
    S.save("gear_a", True)


def paint_b():
    S = Skin("b"); p, f, n, tx = S.p, S.f, S.tx.n, S.tx
    S.bare(S.pt(ALU, ALU_C), (180, 181, 183), .34, (500, 8, 500), 5, .45); S.bare(S.pt(STEEL_), (150, 148, 144), .38, seed=6, dirty=.45, rst=.32); S.bare(S.pt(BOLT_), (130, 128, 124), .38, seed=7, dirty=.6, rst=.3)
    S.soft(S.pt(RUB), C(46, 45, 46), .8, .00003, 600, 9, .45); S.soft(S.pt(PADS), ORANGE, .46, .00001, 400, 11, .3, .05); S.web(S.pt(WEB), C(50, 49, 52), seed=14)
    # ---- launcher barrel: petrol enamel by brush, bands, a greeting on one side and a score on the other
    k = S.pt(TUBEP); q = p[k]; ff = f[k]; a = np.arctan2(q[:, 2] - LZ, q[:, 0]); r = .049; b = np.tile(TEAL, (len(q), 1)); wob = .0012 * nz(q, 24, 3, 1)
    b = mix(b, CREAM, brushed(S, k, soft_band(ff + wob, .270, .3150, .0006), 1, .25)); b = mix(b, ORANGE, brushed(S, k, soft_band(ff + wob, .2780, .3070, .0006), 2, .25)); b = mix(b, C(214, 160, 48), brushed(S, k, soft_band(ff + wob, -.145, -.100, .0006), 3, .3)); b = mix(b, INK, soft_band(ff + wob, -.145, -.100, .0006) * (np.sin((a * r + ff) * 2 * math.pi / .030) > 0))
    hi = draw(.34, .06, lambda c_: text(c_, "HELLO UP THERE", 0, -.0110, .0220, track=.22, weight=.17, sx=.92), 3000); w = nz(q, 34, 2, 4) * .0009; b = mix(b, CREAM, brushed(S, k, hi(-(ff - .108) + w, -(a - .02) * r + w) * (np.abs(a) < 1.2), 4, .4))
    a2 = np.where(a < 0, a + 2 * math.pi, a) - math.pi                                                        # right side: angle from -X, positive downwards
    def score(c_):
        s = text(c_, "07", -.075, -.024, .046, track=.2, weight=.19)
        for i, (x, l) in enumerate(((.000, .030), (.011, .027), (.021, .031), (.032, .028))): s = np.maximum(s, c_.stroke([(x, -l / 2), (x + .002, l / 2)], .0036))
        s = np.maximum(s, c_.stroke([(-.008, .009), (.042, -.010)], .0036)); return np.maximum(s, np.maximum(c_.stroke([(.058, -.014), (.059, .015)], .0036), c_.stroke([(.069, -.013), (.071, .013)], .0036)))
    sc = draw(.26, .07, score, 3000); b = mix(b, CREAM, brushed(S, k, sc(ff - .098 + w, a2 * r + w) * (np.abs(a2) < 1.0), 5, .4)); S.enamel(k, b, .36, .50, 1, dirty=.4); S.dark(k, .75 * (1 - sst(-.41, -.35, ff + .03 * nz(q, 30, 4, 6))))
    k = S.pt(HEAT); ff = f[k]; S.heat(k, np.where(ff < 0, (ff + .50) / .105, (.452 - ff) / .030 * .5 + .35), 2, .5); k = S.pt(FLARE, BORE); S.soft(k, C(50, 45, 43), .82, .00004, 300, 3); k = S.pt(FLARE); S.col[k] = mix(S.col[k], C(140, 92, 66), .45 * sst(-.05, .4, nz(p[k], 60, 4, 7)))
    k = S.m("la_tube") & S.pt(STEEL_) & (f > .3); S.enamel(k, mix(ORANGE, C(200, 70, 26), .3), .38, .65, 4)
    # weld beads beside the collars: ripples and a blue halo
    k = S.m("la_tube"); d = np.minimum(np.abs(f[k] - .3700), np.minimum(np.abs(f[k] + .3970), np.abs(f[k] + .3775))); a = np.arctan2(p[k][:, 2] - LZ, p[k][:, 0]); bd = 1 - sst(.0022, .0036, d); rp = np.cos(a * 70 + 2 * np.cos((d / .0036) * 1.5)); S.col[k] = mix(S.col[k], C(120, 116, 112) * (1 + .12 * rp)[:, None], bd); S.metal[k] = mix(S.metal[k], .85, bd); S.rough[k] = mix(S.rough[k], .45, bd); S.h[k] += bd * (.0007 + .0002 * rp); hal = np.exp(-((d - .0055) / .0025) ** 2) * (1 - bd); S.col[k] = mix(S.col[k], C(72, 66, 84), .45 * hal)
    # foam, tapes
    k = S.pt(FOAM); q = S.pn[k]; F1, _, _ = nw(q, 260, 3); S.soft(k, C(82, 80, 80), .95, 0, 260, 12, .4); wr = nz(q * (1, .4, 1), 60, 4, 8); cr = sst(.24, .42, nz(q, 42, 5, 5)); S.col[k] = mix(S.col[k], C(166, 146, 104), .6 * cr); S.h[k] = -.00040 * (1 - sst(.12, .5, F1)) + .0007 * wr - .0009 * cr
    k = S.pt(STAPE); q = S.pn[k]; u = p[k][:, 1]; S.soft(k, C(158, 160, 162), .42, 0, 300, 15, .4); wr = nr(q * (1, 3, 1), 70, 3, 9); cl = np.sin(u * 2 * math.pi / .0016); S.h[k] = .00022 * wr + .00001 * cl; S.metal[k] = .35; S.col[k] *= (1 + .10 * wr)[:, None]
    k = S.pt(HTAPE); q = p[k]; s = q[:, 2] + .30 * np.where(np.abs(q[:, 0]) > .0, q[:, 1], 0) * np.sign(q[:, 0] + 1e-6); t_ = np.mod(s / .0135, 1); u = S.uv[k]; wv = np.sin(u[:, 0] * 2 * math.pi / .0011) * np.sin(u[:, 1] * 2 * math.pi / .0011); S.soft(k, C(54, 53, 55), .86, 0, 500, 16, .5); S.h[k] = .0006 * t_ ** 1.5 + .00004 * wv; S.col[k] *= (.72 + .40 * sst(0, .2, t_) + .06 * wv)[:, None]
    S.col[k] = mix(S.col[k], C(120, 108, 92), .30 * sst(0, .5, nz(q, 60, 4, 17)) * sst(.0, .008, np.abs(q[:, 0])))
    k = S.pt(WGRIP); c, r_, hh, _ = wood(p[k], n[k], (0, 0, 1), 3, grey=.05, checks=.25, brown=(158, 98, 52), silver=(180, 130, 84)); S.col[k] = c; S.rough[k] = .42 + .2 * sst(-.1, .5, nz(p[k], 40, 4, 18)); S.h[k] = hh * .5; S.grime(k, .5, 18)
    S.enamel(S.pt(SIGHTM), C(52, 52, 54), .5, .7, 19, prime=(80, 78, 76)); k = S.pt(BOXP); S.enamel(k, YELLOW, .4, .6, 20)
    k = S.m("la_box") & S.pt(ALU) & (n[:, 0] < -.8); fire = draw(.07, .04, lambda c_: np.maximum(text(c_, "ARM", -.018, -.0045 - .0085, .0075, track=.2, weight=.18), text(c_, "SAFE", .012, .0065, .0055, track=.2, weight=.18)), 9000); S.col[k] = mix(S.col[k], C(40, 38, 38), .9 * fire(f[k] - .235, -(p[k][:, 2] - LZ - .004)))
    # ---- rocket: pipe body with a grin
    k = S.pt(RBODY); q = p[k]; ff = f[k]; b = np.tile(CREAM, (len(q), 1)); a = np.arctan2(q[:, 2], q[:, 0]); b = mix(b, TEAL, brushed(S, k, soft_band(ff, -.036, .002, .0005), 6, .2)); b = mix(b, TEAL, brushed(S, k, soft_band(ff, .010, .015, .0005), 7, .2)); hi = draw(.12, .06, lambda c_: text(c_, "HI!" if "!" in GLYPH else "HI", 0, -.014, .028, track=.22, weight=.19), 3000)
    for sd in (1, -1): b = mix(b, ORANGE, brushed(S, k, hi(-sd * (ff - .052), -(q[:, 2]) * 1.0) * (q[:, 0] * sd > .012), 8, .3))
    S.enamel(k, b, .34, .45, 21, dirty=.35)
    k = S.pt(RNOSE); q = p[k]; ff = f[k]; b = np.tile(ORANGE, (len(q), 1)); lo = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 2])); m_ = .182 - .064 * (lo / 118) ** 1.7; op = .0150 * np.sqrt(np.clip(1 - lo / 118, 0, 1)) + .0008; dm = ff - m_; mouth = (np.abs(dm) < op) & (lo < 118); b = np.where(mouth[:, None], C(84, 20, 22)[None], b)
    zz = np.abs(np.mod(lo / 17, 1) - .5) * 2; tooth = mouth & (np.abs(dm) > op * (.10 + .75 * zz)); b = np.where(tooth[:, None], C(236, 230, 214)[None], b); lip = (np.abs(np.abs(dm) - op) < .0011) & (lo < 119); b = np.where(lip[:, None], INK[None], b)
    hi_ = np.degrees(np.arctan2(np.abs(q[:, 0]), q[:, 2])); ey = np.hypot((hi_ - 40) * .0006, ff - .140); b = np.where((ey < .0135)[:, None], C(238, 232, 218)[None], b); b = np.where((np.abs(ey - .0135) < .0009)[:, None], INK[None], b); pu = np.hypot((hi_ - 42) * .0006, ff - .1445); b = np.where((pu < .0055)[:, None], INK[None], b); br = (np.abs(ff - .1225 - .0006 * (hi_ - 40) * .35) < .0021) & (np.abs(hi_ - 38) < 24); b = np.where(br[:, None], INK[None], b); S.enamel(k, b, .32, .40, 22, dirty=.25, scr=.2)
    k = S.pt(RFIN); q = p[k]; S.enamel(k, mix(np.tile(TEAL, (len(q), 1)), CREAM, sst(.0600, .0606, q[:, 2])), .36, .6, 23); k = S.pt(RNOZ); S.bare(k, (184, 116, 76), .32, seed=24, dirty=.4); S.dark(k, .6 * (1 - sst(-.231, -.205, f[k])))
    # ---- drone
    k = S.pt(CARBON); u = p[k][:, 0] / .0021; v = p[k][:, 1] / .0021; tw = np.mod(np.floor(u) + np.floor(v), 4) < 2; fib = np.where(tw, np.sin(u * 40), np.sin(v * 40)); S.soft(k, np.where(tw[:, None], C(62, 63, 66)[None], C(44, 44, 47)[None]), .34, 0, 300, 25, .25); S.rough[k] += .10 * tw; S.col[k] *= (1 + .05 * fib)[:, None]
    k = S.pt(SHELL); q = p[k]; ff = f[k]; b = np.tile(C(226, 96, 34), (len(q), 1)); x = np.abs(q[:, 0] + .0004 * nz(q, 60, 2, 26)); b = mix(b, CREAM, soft_band(x, .0050, .0150, .0005) * (ff < .200)); b = mix(b, INK, np.exp(-((ff + .032) / .0016) ** 8) * .9); no = draw(.05, .05, lambda c_: text(c_, "7", 0, -.013, .026, track=.2, weight=.20), 4000)
    for sd in (1, -1): b = mix(b, CREAM, no(-sd * (ff - .018), -(q[:, 2] - .034)) * (q[:, 0] * sd > .015))
    vent = soft_band(ff, .052, .078, .0004) * (np.abs(np.mod(ff / .0065, 1) - .5) < .22) * soft_band(q[:, 2], .024, .036, .0004); S.enamel(k, b, .28, .30, 27, under=(214, 206, 190), prime=(230, 180, 150), um=0, dirty=.3); S.col[k] = mix(S.col[k], C(34, 32, 32), vent); S.h[k] -= .0008 * vent
    k = S.pt(BATT); q = p[k]; u = np.abs(q[:, 0]); lab = soft_band(f[k], -.110, -.048, .0005) * soft_band(q[:, 2], .0185, .0395, .0004) * (np.abs(n[k][:, 0]) > .7); S.soft(k, C(44, 46, 52), .38, .00006, 160, 28, .3); S.col[k] = mix(S.col[k], YELLOW, .92 * lab); l6 = draw(.07, .03, lambda c_: text(c_, "22 V", 0, -.007, .014, track=.2, weight=.19), 4000); side = np.sign(q[:, 0]); S.col[k] = mix(S.col[k], INK, lab * l6(-side * (f[k] + .077), -(q[:, 2] - .029)))
    S.bare(S.pt(MOTOR), (62, 62, 66), .36, (900, 900, 900), 29, .3, metal=.7); k = S.pt(COPPER); a = np.arctan2(p[k][:, 1] + DM, p[k][:, 0] - DM); S.bare(k, (196, 106, 58), .36, seed=30, dirty=.3); w = np.cos(a * 12); S.col[k] *= (.30 + .75 * sst(-.5, .3, w))[:, None]; S.h[k] = .0009 * sst(-.5, .3, w)
    S.bare(S.pt(GUNM), (86, 87, 92), .38, (80, 80, 80), 31, .4, metal=.85); k = S.m("dr_gun"); q = p[k]; a = np.arctan2(q[:, 2] + .056, q[:, 0]); fl = (np.cos(a * 6) > .55) & (np.hypot(q[:, 0], q[:, 2] + .056) > .0205) & (f[k] > -.004) & (f[k] < .040); S.h[k] -= .0012 * fl; S.col[k] = mix(S.col[k], C(36, 35, 36), .8 * fl)
    q2 = (np.hypot(np.mod(a + math.pi / 6, math.pi / 3) - math.pi / 6, 0) * .0155); hol = (f[k] > .044) & (np.hypot(q2, np.hypot(q[:, 0], q[:, 2] + .056) - .0155) < .0040) & (n[k][:, 1] < -.6); S.col[k] = mix(S.col[k], C(30, 29, 30), .9 * hol)
    S.soft(S.pt(CORDP), C(56, 56, 58), .42, .00001, 300, 32, .35); k = S.m("dr_guard"); q = p[k]; a = np.degrees(np.arctan2(f[k] - DM, q[:, 0] - DM)); tp = np.minimum.reduce([np.abs((a - c + 180) % 360 - 180) for c in (45, 20, 70)]) < 6; S.col[k] = mix(S.col[k], ORANGE, .95 * tp)
    k = S.pt(ROTORB); q = p[k]; S.soft(k, C(56, 57, 60), .40, .00001, 300, 33, .2); S.col[k] = mix(S.col[k], C(232, 98, 34), sst(.0855, .0865, q[:, 0])); S.col[k] = mix(S.col[k], C(170, 160, 146), .35 * np.exp(-S.ec[k] / .0006)); S.enamel(S.pt(ROTORH), ORANGE, .36, .4, 34, dirty=.3)
    # ---- crates
    def planks(k, u, v, seed, wide=.105):
        i = np.floor(v / wide + 50.35); g = np.abs(np.mod(v / wide + 50.35, 1) - .5) * 2; return i, sst(.955, .985, g)
    def holes(k, u, v, pts, r):
        d = np.min([np.hypot(u - a, v - b) for a, b in pts], 0); return 1 - sst(r * .85, r, d), np.exp(-((d - r * 1.25) / (r * .35)) ** 2)
    def crate_words(txt, h, w=.56): return draw(w, .08, lambda c_: text(c_, txt, 0, -h / 2, h, track=.24, weight=.17), 1500)
    k = S.pt(CWOOD); q = p[k]; x, z = q[:, 0], q[:, 2]; i, gap = planks(k, x, z, 0); off = q + np.stack([i * 3.1, i * 1.7, i * .37], 1).astype(np.float32); c, r_, hh, kk = wood(off, n[k], (1, 0, 0), 40, grey=.5, checks=.5, brown=(120, 92, 66)); pc = mix(C(52, 50, 52), C(60, 56, 56), nz(q, 20, 4, 41) * .5 + .5); thin = np.clip(sst(.14, .5, nz(q * (.12, 1, 1), 120, 4, 42)) + .8 * kk, 0, 1); S.col[k] = mix(pc, c * .85, .75 * thin); S.rough[k] = r_ - .12 * (1 - thin); S.h[k] = hh * 1.3; tt = crate_words("ROCKETS", .026)
    S.col[k] = mix(S.col[k], CREAM, .85 * tt(x, -(z + .232)) * (1 - .7 * thin)); S.col[k] = mix(S.col[k], C(32, 29, 27), gap); S.h[k] -= .003 * gap; S.occ[k] *= 1 - .5 * gap; S.grime(k, .4, 41)
    k = S.pt(CAPW); q = p[k]; i, gap = planks(k, q[:, 0], q[:, 1], 0); off = q + np.stack([i * 2.1, i * .33, i * 1.37], 1).astype(np.float32); c, r_, hh, kk = wood(off, n[k], (1, 0, 0), 44, grey=.6, checks=.6); S.col[k] = mix(c, C(32, 29, 27), gap); S.rough[k] = r_; S.h[k] = hh * 1.3 - .003 * gap; S.grime(k, .4, 45)
    k = S.pt(CWFR); q = p[k]; vert = np.abs(q[:, 0]) > np.maximum(np.abs(q[:, 2]), np.where(S.m("cw_cap")[k], np.abs(q[:, 1]), 0)); cap = S.m("cw_cap")[k]; sd = (np.sign(q[:, 0]) * vert + 2 * np.sign(np.where(cap, q[:, 1], q[:, 2])) * ~vert) * 1.3; off = q + sd[:, None] * np.array([.7, .5, .9]); ax1, r1, h1, k1 = wood(off, n[k], (1, 0, 0), 46, grey=.35, checks=.7, brown=(150, 112, 74), silver=(172, 150, 122)); ax2, r2, h2, k2 = wood(off, n[k], (0, 1, 0) if False else (0, 0, 1), 47, grey=.35, checks=.7, brown=(150, 112, 74), silver=(172, 150, 122)); ax3, r3, h3, _ = wood(off, n[k], (0, 1, 0), 48, grey=.35, checks=.7, brown=(150, 112, 74), silver=(172, 150, 122))
    vv = vert[:, None]; S.col[k] = np.where(vv, np.where(cap[:, None], ax3, ax2), ax1); S.rough[k] = np.where(vert, np.where(cap, r3, r2), r1); S.h[k] = np.where(vert, np.where(cap, h3, h2), h1); mt = 1 - sst(.0008, .0022, np.abs(np.abs(q[:, 0]) - np.abs(np.where(cap, q[:, 1], q[:, 2])))); S.col[k] = mix(S.col[k], C(50, 38, 30), .8 * mt); S.h[k] -= .0012 * mt
    oa = .55 * sst(.0, .35, nz(q, 9, 3, 49)) * soft_band(np.maximum(np.abs(q[:, 0]), np.abs(np.where(cap, q[:, 1], q[:, 2]))), .318, .358, .002) if False else 0 * mt; S.col[k] = mix(S.col[k], ORANGE, oa); S.grime(k, .5, 47); S.enamel(S.pt(CIRON), C(58, 57, 58), .5, .8, 50, dirty=.4, prime=(120, 70, 44))
    k = S.pt(DCASE, CAPD); q = p[k]; u = q[:, 0]; v = np.where(S.m("cd_cap")[k], q[:, 1], q[:, 2]); F1, _, _ = nw(S.pn[k], 340, 5); S.soft(k, C(50, 55, 62), .55, 0, 300, 51, .35); S.h[k] = .00016 * F1; pts = [(s * .312, t) for s in (1, -1) for t in np.linspace(-.27, .27, 6)] + [(t, s * .312) for s in (1, -1) for t in np.linspace(-.27, .27, 6)]; ho, rm = holes(k, u, v, pts, .0065); S.col[k] = mix(S.col[k], C(176, 176, 174), ho); S.metal[k] = mix(S.metal[k], .9, ho); S.h[k] += .0016 * ho; S.scratch(k, .5, C(150, 150, 150), 52, .38); tt = crate_words("HELPER INSIDE", .024); S.col[k] = mix(S.col[k], CREAM, .85 * tt(u, -(v + .232)) * S.pt(DCASE)[k])
    S.bare(S.pt(DEDGE), (176, 178, 180), .33, (30, 30, 30), 53, .4); k = S.pt(DEDGE); q = p[k]; v = np.where(S.m("cd_cap")[k], q[:, 1], q[:, 2]); g = np.abs(np.maximum(np.abs(q[:, 0]), np.abs(v)) - .3560); S.h[k] -= .0012 * (1 - sst(.001, .002, g)); S.col[k] *= (1 - .45 * (1 - sst(.001, .002, g)))[:, None]; mt = 1 - sst(.0006, .0016, np.abs(np.abs(q[:, 0]) - np.abs(v))); S.col[k] = mix(S.col[k], C(48, 46, 44), .8 * mt); S.bare(S.pt(DCORN), (188, 189, 190), .28, seed=54, dirty=.4)
    k = S.pt(EPANEL); q = p[k]; u, v = q[:, 0], q[:, 2]; hz = np.maximum(np.abs(u), np.abs(v)); S.enamel(k, C(56, 57, 60), .48, .35, 55, prime=(96, 92, 88)); tt = crate_words("FULL OF SUN", .024); S.col[k] = mix(S.col[k], CREAM, .85 * tt(u, -(v + .232))); ho, rm = holes(k, u, v, [(s * .275, t * .275) for s in (1, -1) for t in (1, -1)], .0085); S.col[k] = mix(S.col[k], C(150, 146, 138), ho); S.metal[k] = mix(S.metal[k], .85, ho); S.h[k] += .002 * ho
    k = S.pt(EFRAME); q = p[k]; v = np.where(S.m("ce_cap")[k], q[:, 1], q[:, 2]); u = q[:, 0]; b = np.tile(C(224, 164, 40), (len(q), 1)); bar = np.maximum(np.abs(u), np.abs(v)) > .33; hz = bar & (np.minimum(np.abs(u), np.abs(v)) < .115); b = np.where((hz & (np.sin((u + v) * 2 * math.pi / .052) > 0))[:, None], INK[None], b); S.enamel(k, b, .40, .75, 56, dirty=.45); mt = np.abs(np.abs(u) - np.abs(v)) * bar + 9 * ~bar; bd = 1 - sst(.0025, .0050, mt); rp = np.cos(np.abs(u) * 2 * math.pi / .0045); S.col[k] = mix(S.col[k], C(126, 118, 110) * (1 + .12 * rp)[:, None], .9 * bd); S.metal[k] = mix(S.metal[k], .8, bd); S.h[k] += bd * (.0010 + .0004 * rp)
    S.bare(S.pt(ETUBE), (140, 138, 134), .42, seed=57, dirty=.5, rst=.5)
    k = S.pt(CAPE); q = p[k]; u, v = q[:, 0], q[:, 1]; S.bare(k, (142, 142, 142), .42, seed=58, dirty=.6, rst=.35); cu, cv_ = np.mod(u / .036, 1) - .5, np.mod(v / .036, 1) - .5; od = np.mod(np.floor(u / .036) + np.floor(v / .036), 2) > 0; aa = np.where(od, .7854, -.7854); d1 = cu * np.cos(aa) + cv_ * np.sin(aa); d2 = -cu * np.sin(aa) + cv_ * np.cos(aa); tr = 1 - sst(.8, 1.05, (d1 / .40) ** 2 + (d2 / .13) ** 2); S.h[k] += .0016 * tr; S.col[k] *= (1 + .16 * tr)[:, None]; S.rough[k] -= .08 * tr
    S.save("gear_b", False)


def stage_glow():
    """512 x 256, eight cells: the colours of everything that shines"""
    im = np.zeros((256, 512, 3)); y, x = np.mgrid[0:128, 0:128]; u, v = (x + .5) / 128 - .5, (y + .5) / 128 - .5; r = np.hypot(u, v)
    def put(cell, inner, outer, fall=.40, extra=None):
        c = mix(C(*inner), C(*outer), np.clip(r / fall, 0, 1) ** 1.3); c = c if extra is None else np.clip(c * extra[..., None], 0, 1); a, b = CELL[cell]; im[b * 128:b * 128 + 128, a * 128:a * 128 + 128] = c
    led = 1 - .10 * (np.cos(u * 2 * math.pi * 7) * np.cos(v * 2 * math.pi * 7) * .5 + .5)                 # the lamps behind the plexiglass show a little
    put(G_RKT, (255, 150, 58), (255, 100, 20), extra=led); put(G_DRN, (120, 236, 255), (44, 196, 246), extra=led); put(G_NRG, (255, 232, 110), (255, 196, 34), extra=led); put(G_WARM, (255, 240, 208), (255, 214, 150)); put(G_RED, (255, 92, 50), (255, 48, 26))
    th = np.arctan2(v, u); fac = 1 - .16 * (np.cos(th * 12) * .5 + .5) * sst(.12, .2, r) - .10 * (np.cos(r * 2 * math.pi * 9) * .5 + .5) * sst(.10, .16, r); put(G_LENS, (255, 253, 244), (255, 224, 168), .5, fac)
    save_img(os.path.join(W_, "gear_glow.webp"), im, 90); log("glow", os.path.getsize(os.path.join(W_, "gear_glow.webp")) // 1024, "KB")


# =====================================================================================================================
#  export, look
# =====================================================================================================================
def mats(preview=False):
    w = lambda f: os.path.join(W_, f); g = w("gear_glow.webp")
    M = {"a": material("gear_worn", w("gear_a_base.webp"), w("gear_a_normal.jpg"), w("gear_a_orm.jpg"), tint=True), "b": material("gear_kit", w("gear_b_base.webp"), w("gear_b_normal.jpg"), w("gear_b_orm.jpg")),
         "g": material("gear_glow", g, shader="glow", rough=1.0, extra={"dk_glow": 4.5}), "l": material("headlamp_lens", g, shader="glow", rough=1.0, extra={"dk_glow": 10.0})}
    if preview:
        B.preview_tint(M["a"], B.WHEEL_TINT)
        for k, e in (("g", 3.0), ("l", 6.0)):
            nt = M[k].node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); t = next(n for n in nt.nodes if n.type == "TEX_IMAGE"); nt.links.new(t.outputs[0], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = e; b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    return M


def dress(o, k, G, M):
    o.data.materials.clear(); o.data.materials.append(M["l"] if k == "hl_lens" else M["g"] if is_glow(k, G) else M["a" if in_a(k) else "b"]); o.data.polygons.foreach_set("material_index", np.zeros(len(o.data.polygons), np.int32)); return o


def build(G, name, M, low=False, X=None):
    for k in G:
        if not G[k].get("dressed"): dress(G[k], k, G, M); G[k]["dressed"] = 1
    o = merge(assemble(G, name, low, X), f"{name}_LOD{int(low)}"); o.hide_render = False; return o


def stage_export():
    reset(); G = kit(); H = low_kit(G); M = mats(); X = []
    for n in ["skate_l", "skate_r"] + [k for k in ASSETS if k != "skate_l"]:
        for low in (False, True):
            o = build(H if low else G, n, M, low); B.triangulate(o); [o.pop(q) for q in list(o.keys()) if q in ("dressed", "edge_len", "edge_w", "keep_uv", "twin")]; at = o.data.attributes.get("part"); o.data.attributes.remove(at); c = verts_of(o); log(f"{o.name:18s} {tris(o):6d} tris  x {c[:, 0].min():.3f}..{c[:, 0].max():.3f}  y {c[:, 2].min():.3f}..{c[:, 2].max():.3f}  z {-c[:, 1].max():.3f}..{-c[:, 1].min():.3f}"); X.append(o)
            if n == "jetboard" and low: o["dk_whole_board"] = 1
    for n, q in EMPTIES.items(): e = bpy.data.objects.new(n, None); link(e); e.empty_display_size = .03; e.location = V(*q); X.append(e)
    purge(list(G.values()) + list(H.values())); bpy.context.view_layer.update(); dk.export_glb("gear.glb", X)
    for i, o in enumerate(x for x in X if x.type == "MESH"): o.location = ((i // 2) * 1.1, (i % 2) * 1.2, 0)
    dk.save_blend("gear.blend")


def orb(mid, d, az, el, lens=55, **k):
    a, e = math.radians(az), math.radians(el); m = Vector(mid); return dict(loc=m + d * Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))), tgt=m, lens=lens, **k)


def shoe_ghost(M_, right=False):
    """left foot of rider_a, standing on the skate (preview only)"""
    have = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=os.path.join(dk.MODELS, "rider_a.glb")); new = [o for o in bpy.data.objects if o not in have]; o = next(x for x in new if x.name.startswith("rider_a_LOD0")); rig = next(x for x in new if x.type == "ARMATURE"); hl = rig.matrix_world @ rig.data.bones["foot_l"].head_local
    me = o.data.copy(); me.transform(o.matrix_world); keep = {i for i, m in enumerate(me.materials) if m and ("shoe" in m.name or "pant" in m.name)}; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in keep or f.calc_center_median().x < 0 or f.calc_center_median().z > .32], context="FACES"); bm.to_mesh(me); bm.free(); me.transform(M_ @ T(-hl.x, -hl.y, 0)); purge(new); return link(bpy.data.objects.new("ghost", me))  # noqa


def stage_look(what, samples=16):
    reset(); w = what.replace("_low", ""); ghost = shoe_ghost(Tr(.75, 0, .095)) if w == "skate" else None                # imports first: the importer and our materials share a node group
    if w == "board":
        bpy.ops.import_scene.gltf(filepath=os.path.join(dk.MODELS, "board.glb")); purge([o for o in bpy.data.objects if o.name.startswith("deck") or o.type == "EMPTY" or what.endswith("low")])
    G = kit(); M = mats(True); s = bpy.context.scene; dk.golden_hour(ground=False, sun_azimuth=62, sun_elevation=14); B.asphalt_ground(0.0); f = os.path.join(W_, f"look_{what}.png"); R_ = (490, 380); eng = "CYCLES"
    low = what.endswith("_low"); K = low_kit(G) if low else G; b = lambda n, X=None: build(K, n, M, low, X)
    if w == "skate": b("skate_l", Tr(0, 0, .095)); b("skate_l", Tr(.75, 0, .095)); shots = [orb((0, -.05, .09), .62, 40, 12), orb((0, -.05, .09), .62, 150, 16), orb((.75, -.05, .13), .75, 160, 14), orb((.75, -.05, .13), .75, 62, 10)]
    elif w == "board":
        b("jetboard")
        shots = [orb((0, 0, .08), 1.55, 150, 22), orb((0, .43, .14), .55, 158, 24), orb((0, .44, .13), .52, 60, 16), orb((0, -.05, .1), 1.5, 25, 60)]
    elif w == "launcher": b("launcher", Tr(0, 0, .45)); b("rocket", T(-.30, .10, .30) @ R("Z", 0)); b("rocket", T(-.30, -.55, .30) @ R("Y", 90)); shots = [orb((0, -.02, .53), 1.55, 62, 8), orb((0, -.02, .53), 1.5, -70, 12), orb((.02, -.10, .51), .62, 105, 10), orb((-.30, -.2, .30), .95, -52, 14)]
    elif w == "drone":
        b("drone", Tr(0, 0, .5))
        for i in range(4): b("drone_rotor", Tr(*[a + c for a, c in zip(EMPTIES[f"rotor_{i}"], (0, 0, .5))]) @ R("Z", 40 * i + 15))
        shots = [orb((0, 0, .5), 1.05, 32, 14), orb((0, 0, .5), 1.0, 150, 28), orb((0, -.03, .48), .52, 28, -4), orb((0, 0, .49), 1.0, 90, 4)]
    elif w == "crates":
        for i, n in enumerate(("crate_rocket", "crate_drone", "crate_energy")): b(n, T((i - 1) * 1.15, 0, .62) @ R("Z", (-14, 24, -30)[i]))
        shots = [orb((0, 0, .6), 5.0, 25, 10, 60), orb((-1.15, 0, .62), 2.1, 20, 16), orb((0, 0, .62), 2.1, 20, 16), orb((1.15, 0, .62), 2.1, 10, 20)]
    elif w == "small": b("headlamp", T(0, 0, .08)); shots = [orb((0, -.02, .08), .19, 35, 14), orb((0, -.02, .08), .19, 150, 24)]
    elif w == "final":
        b("launcher", Tr(0, 0, .45)); b("headlamp", Tr(.6, 0, .4)); b("jetboard", T(1.6, 0, 0)); b("skate_r", Tr(-.8, 0, .095))
        shots = [orb((.02, .04, .53), .85, 100, 14), orb((0, .04, .53), .85, -80, 6), orb((1.6, .45, .15), .42, 178, 50), orb((-.8, -.05, .09), .62, 150, 30), orb((.6, -.02, .4), .19, 40, 14), orb((.6, -.02, .4), .19, 150, 24)]
    elif w == "far":
        K = low_kit(G); low = True
        for i, n in enumerate(("skate_l", "jetboard", "launcher", "rocket", "drone")): build(K, n, M, True, T((i - 2) * .55, 0, .3))
        for i, n in enumerate(("crate_rocket", "crate_drone", "crate_energy")): build(K, n, M, True, T((i - 1) * 1.2, 2.2, .7) @ R("Z", 20))
        shots = [orb((0, .3, .4), 3.6, 25, 14, 50), orb((0, .3, .4), 3.6, 150, 24, 50), orb((-.7, 0, .33), 1.4, 40, 14), orb((.7, 0, .33), 1.4, 130, 14)]
    for o in list(G.values()) + (list(K.values()) if K is not G else []): o.hide_render = True
    shoot(f, shots, R_, 2, samples=samples); log("sheet", f)


def main(a):
    if "+" in a:                                                          # several stages in one go: paint b + export
        i = a.index("+"); main(a[:i]); return main(a[i + 1:])
    st = a[0]
    if st == "mesh": stage_mesh()
    elif st == "shape": stage_shape([n for n in a[1:] if n != "low"], "low" in a)
    elif st == "ao": stage_ao(a[1])
    elif st == "paint": (paint_a if a[1] == "a" else paint_b)()
    elif st == "glow": stage_glow()
    elif st == "export": stage_export()
    elif st == "look": stage_look(a[1])
    else: raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
