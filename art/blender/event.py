"""event.glb : what the race brings with it.  Balloons, the tow plane with its banner, barriers, flags, bleachers, podium, tent, speakers, bunting.

    tools/heavy.sh /opt/blenv/bin/python art/blender/event.py ao       # occlusion of both atlases into $DK_WORK/show
    tools/heavy.sh /opt/blenv/bin/python art/blender/event.py tex      # paints both atlases
    tools/heavy.sh /opt/blenv/bin/python art/blender/event.py build    # GLB and .blend
    ... event.py shape:<model+model>[:lod] | view:<name>               # Workbench / Cycles contact sheets

Two atlases: `event_cloth` (cloth shader, two-sided, tint mask in alpha: envelopes, flags, pennants, tent) and `event_kit` (standard, all
the rest).  The banner uses the picture of the cloth atlas with a standard material.  COLOR_0 on cloth: R = G = flutter weight, B = 1.
Frame: glTF, x left, y up, front +Z.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from show_kit import *
from arch import emblem, word, CREAM, INK, ORANGE, RED, YELLOW

TEAL, NAVY, PAPER = rgb(58, 138, 136), rgb(44, 66, 92), rgb(234, 226, 206)
WOOD, GALV, GREY, LEATHER, TAN = rgb(150, 128, 98), rgb(156, 158, 158), rgb(70, 70, 72), rgb(106, 66, 42), rgb(176, 136, 86)
CLOTH_SIZE, KIT_SIZE = (2048, 2048), (2048, 1024)
TWO = [np.eye(3), turn_y(np.pi)]; SIDES = [np.eye(3), MIRROR]


def stocks(k):
    k.sheet = "kit"
    for n, kind, L, W, d in (("galv", "galv", 3.0, .16, .8), ("galv2", "galv", 1.2, .10, .8), ("black", "black", 1.6, .20, .7), ("leather", "leather", 1.6, .24, 1.0), ("rope", "rope", 1.0, .05, 1.2), ("plank", "plank", 4.0, .30, 1.0), ("wood", "plank", 1.6, .16, 1.0), ("white", "white", 3.2, .14, .7), ("steel", "steel", 1.2, .20, .9), ("orange", "orange", .8, .16, .8), ("redpaint", "redpaint", 1.6, .16, .8)): k.stock("s." + n, kind, L, W, d)


# =====================================================================================================================  balloon
ENV = curve([(1.42, 4.62), (2.75, 6.05), (5.05, 8.7), (7.25, 11.6), (8.30, 14.3), (8.0, 17.0), (6.45, 19.55), (3.9, 21.3), (1.5, 21.92), (.02, 22.0)], 121); ENV_L = float(perimeter(ENV, False)[-1]); GORES = 24


def balloon(k, which, lod):
    seg, rows = ((3, 22), (1, 11))[lod]; nu = GORES // 2 * seg; v = np.linspace(0, 1, rows + 1); r, y = (np.interp(v * 120, np.arange(121), ENV[:, i]) for i in (0, 1)); u = np.arange(nu + 1) / nu; a = u * np.pi; bul = 1 + .040 * np.abs(np.sin(a * GORES / 2)) if seg > 1 else 1 + 0 * a
    P = np.stack([r[:, None] * bul * np.sin(a), y[:, None] + 0 * a, r[:, None] * bul * np.cos(a)], -1); k.sheet = "cloth"; k.grid(P, "env_" + which, "env_" + which, U=u, V=v, st=np.stack([np.broadcast_to(u * 26.7, P.shape[:2]), np.broadcast_to(v[:, None] * ENV_L, P.shape[:2])], -1), copies=TWO, one=True)
    n = (12, 4)[lod]; k.lathe([(1.18, 3.72), (1.24, 4.1), (1.43, 4.64)][:: 1 if lod == 0 else 2], n, "skirt", "skirt", a0=0, a1=np.pi, copies=TWO, one=True, dens=1.6, V=[0, .4, 1] if lod == 0 else [0, 1]); k.sheet = "kit"
    # basket: rounded box of willow, leather rim, suede foot
    def ring_(w, d, m, y, rc=.20):
        q = []
        for cx, cz, a0 in ((w - rc, d - rc, 0), (-(w - rc), d - rc, 1), (-(w - rc), -(d - rc), 2), (w - rc, -(d - rc), 3)): q += [(cx + rc * math.cos(a0 * np.pi / 2 + t), y, cz + rc * math.sin(a0 * np.pi / 2 + t)) for t in np.linspace(0, np.pi / 2, m)]
        return np.array(q + q[:1])
    m = (5, 2)[lod]; half = lambda q: q[: 2 * m + 1]; ys = ((-.10, 0), (.50, .5), (1.08, 1)) if lod == 0 else ((-.10, 0), (1.08, 1))
    out = np.stack([half(ring_(.72 + .08 * f, .56 + .08 * f, m, y)) for y, f in ys]); k.grid(out, "basket.out", "wicker", out=(0, .5, 0, 1), copies=TWO, one=True, U=per(half(ring_(.8, .64, m, 0))), V=[f for _, f in ys], dens=3.2, seam=1)
    k.grid(np.stack([half(ring_(.75, .59, m, 1.08)), half(ring_(.67, .51, m, .02))]), "basket.in", "wicker", copies=TWO, one=True, U=per(half(ring_(.75, .59, m, 0))), dens=1.6, inside=1, out=None) if lod == 0 else k.grid(np.stack([half(ring_(.75, .59, m, 1.08)), half(ring_(.67, .51, m, .02))]), "basket.in", "wicker", copies=TWO, one=True, U=per(half(ring_(.75, .59, m, 0))))
    k.box((0, -.01, 0), (1.30, .05, .98), "basket.floor", "plank", sides="Yy", dens=1.4); k.tube(ring_(.775, .615, m, 1.10)[:-1], .045, (7, 4)[lod], "s.leather", closed=True)
    if lod == 0:
        k.tube(ring_(.725, .565, m, -.08)[:-1], .035, 5, "s.leather", closed=True)
        for x in (-.38, 0, .38): k.box((x, -.14, 0), (.07, .06, 1.1), "s.wood", mode="one")
        for x, z in ((.52, .36), (-.52, .36), (.52, -.36), (-.52, -.36)): k.lathe([(.02, .0), (.135, .03), (.14, .10), (.14, .72), (.115, .80), (.04, .84), (.04, .90)], 10, "tank", "tank", copies=[(np.eye(3), (x, .02, z))], dens=2.2)
        for x in (-.79, .79): k.tube(curve([(x, .62, -.16), (x * 1.06, .55, -.08), (x * 1.06, .55, .08), (x, .62, .16)], 6), .014, 4, "s.rope")
        k.box((.0, .88, .625), (.34, .22, .10), "s.leather", mode="one", bev=.02)
    for sx in (-1, 1):
        for sz in (-1, 1):
            k.tube(curve([(sx * .72, .98 if lod else 1.0, sz * .56), (sx * .66, 1.7, sz * .50), (sx * .52, 2.34, sz * .40)], (5, 2)[lod]), .032, (6, 3)[lod], "s.leather")
            for j in range((5, 1)[lod]): a = math.atan2(sx * .72, sz * .56) + (j - (2 if lod == 0 else 0)) * .29; k.tube([(sx * .53, 2.36, sz * .41), (1.42 * math.sin(a), 4.63, 1.42 * math.cos(a))], (.011, .018)[lod], 3, "s.rope")
    f = [(.53, 2.36, .41), (-.53, 2.36, .41), (-.53, 2.36, -.41), (.53, 2.36, -.41)]; k.tube(f, .026, (6, 3)[lod], "s.steel", closed=True)
    if lod == 0:
        for z in (-.13, .13): k.tube([(-.53, 2.36, z), (.53, 2.36, z)], .018, 5, "s.steel")
        for x in (-.21, .21):
            k.lathe([(.05, 2.24), (.10, 2.28), (.115, 2.36), (.115, 2.70), (.135, 2.86)], 12, "can", "can", copies=[(np.eye(3), (x, 0, 0))], dens=2.4); k.lathe([(.125, 2.86), (.105, 2.72), (.095, 2.45)], 12, "can.in", "black", a0=0, a1=TAU, copies=[(np.eye(3), (x, 0, 0))], dens=1.0)
            t = np.linspace(0, 3 * TAU, 28); k.tube(np.stack([x + .098 * np.cos(t), 2.46 + .32 * t / t[-1], .098 * np.sin(t)], 1), .011, 4, "s.steel")
            k.tube(curve([(x, 2.26, 0), (x * 1.6, 2.1, .16), (x * 2.35, 1.5, .47), (x * 2.5, .92, .38)], 9), .014, 4, "s.black")
        k.box((0, 2.30, .16), (.22, .06, .05), "s.redpaint", mode="one")
    else: k.lathe([(.10, 2.28), (.12, 2.80)], 6, "can", "can", copies=[(np.eye(3), (x, 0, 0)) for x in (-.21, .21)], V=[.2, 1])


def per(P): s = perimeter(np.asarray(P), False); return s / s[-1]


# =====================================================================================================================  plane
#        z     bottom   top     width  exponent
FUS = np.array([(2.42, -.36, .34, .36, 2.4), (2.30, -.47, .42, .47, 2.6), (2.00, -.54, .47, .53, 2.8), (1.45, -.58, .50, .55, 3.0), (1.12, -.60, .54, .56, 3.2), (.70, -.60, .86, .56, 3.6), (.20, -.59, .90, .56, 3.8), (-.50, -.56, .86, .54, 3.6), (-1.05, -.50, .66, .48, 3.0), (-1.80, -.40, .49, .38, 2.6), (-2.70, -.26, .38, .26, 2.3), (-3.55, -.12, .30, .15, 2.1), (-4.25, .02, .24, .05, 2.0)])
WY = .90


def fus_half(z, n):
    q = [np.interp(-z, -FUS[:, 0], FUS[:, i]) for i in range(1, 5)]; a = np.linspace(-np.pi / 2, np.pi / 2, n)[:, None]; e = 2 / q[3]; c, s = np.cos(a), np.sin(a); x = q[2] * np.abs(c) ** e; y = (q[0] + q[1]) / 2 + (q[1] - q[0]) / 2 * np.sign(s) * np.abs(s) ** e; return np.stack([x, y, z + 0 * a], -1)


def foil(n, thick):
    """Upper and lower half of a wing section, both from the leading edge back: (chord fraction, height / chord)."""
    c = (1 - np.cos(np.linspace(0, np.pi, n))) / 2; t = 5 * thick * (.2969 * np.sqrt(c) - .126 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4); cam = .035 * 4 * c * (1 - c); return c, cam + t, cam - t * .75


def wing(k, key, kind, half, chord, le, y0, dihedral, thick, lod, tip=.30, dens=1.0, vertical=False):
    n = (8, 4)[lod]; s = np.r_[np.linspace(0, 1 - tip / half, (7, 2)[lod]), 1 - tip / half * (1 - np.sin(np.linspace(0, np.pi / 2, (5, 3)[lod]))[1:])]; c, up, lo = foil(n, thick); rows = {0: [], 1: []}
    for q in s:
        e = np.clip((q - (1 - tip / half)) / (tip / half), 0, 1); f = math.sqrt(max(0, 1 - e * e)) * .96 + .04 if e > 0 else 1.0; ch = np.interp(q, [0, 1], chord); z0 = np.interp(q, [0, 1], le); w = ch * (.42 + .58 * f); z0 = z0 - (ch - w) * .35
        for j, h in ((0, up), (1, lo)): yy = h * ch * f; rows[j].append(np.stack([0 * c + half * q, y0 + half * q * dihedral + yy, z0 - c * w], -1))
    for j, nm in ((0, ".up"), (1, ".lo")):
        P = np.array(rows[j]); P = P if not vertical else np.stack([P[..., 1] - y0, P[..., 0] + y0, P[..., 2]], -1); kk = dict(copies=SIDES if not vertical else [np.eye(3)], V=s, U=np.linspace(0, 1, n)); o = ((0, 1, 0), (0, -1, 0))[j] if not vertical else ((1, 0, 0), (-1, 0, 0))[j]; k.grid(P, key + (nm if not vertical else ""), kind, out=o, dens=dens, side=nm[1:], **kk)


def plane(k, lod):
    k.sheet = "kit"; z = FUS[:, 0] if lod else np.unique(np.r_[FUS[:, 0], np.linspace(2.0, -4.0, 9), .96, .84])[::-1]; z = z if lod == 0 else FUS[[0, 1, 3, 4, 5, 7, 8, 10, 12], 0]; n = (13, 6)[lod]; vv = (2.42 - z) / (2.42 + 4.25); P = fus_half(z, n)
    Z0 = np.linspace(2.42, -4.25, 40); st = lambda P: np.stack([-P[..., 2], P[..., 1] * 1.0 + np.sign(P[..., 1]) * 0 ], -1)
    g = np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 13), arcs) for arcs in fus_arcs(z)], 1); k.grid(P, "fus", "fus", U=vv, V=np.linspace(0, 1, n), st=np.stack([np.broadcast_to(2.42 - z, g.shape), g], -1), out=(1, 0, 0), copies=SIDES, one=True, dens=1.0)
    k.grid(np.stack([P[:, 0] * (0, 1, 1) + (0, 0, 0), P[:, 0] * (.55, 1, 1) + (0, 0, .03), P[:, 0]], 1), "nose", "nose", out=(0, 0, 1), copies=SIDES, one=True, flat=True, dens=1.0)
    wing(k, "wing", "wing", 4.75, (1.52, 1.18), (.92, .80), WY - .03, .022, .13, lod); wing(k, "stab", "stab", 1.55, (.92, .62), (-3.42, -3.66), .16, .0, .07, lod, .22)
    wing(k, "tailfin", "tailfin", 1.22, (1.10, .56), (-3.20, -3.82), .20, .0, .07, lod, .22, vertical=True)
    if lod == 0: k.grid([[(.035, .30, -2.3), (.035, .30, -3.3)], [(.004, .42, -2.55), (.012, .52, -3.3)]], "fillet", "tailfin", out=(1, 0, 0), side="up", copies=SIDES)
    s = (6, 3)[lod]
    for a, b, r in (((.52, -.46, .42), (2.55, .88, .52), .034), ((.52, -.46, .20), (2.55, .90, -.22), .028)): k.tube([a, b], r, s, "s.redpaint", copies=SIDES)
    k.tube([(.42, -.46, 1.12), (.92, -1.08, 1.02)], (.05, .04), s, "s.redpaint", copies=SIDES); k.tube([(.44, -.50, .42), (.92, -1.10, .98)], .028, s, "s.redpaint", copies=SIDES)
    w = (14, 7)[lod]; pr = [(.06, -.075), (.15, -.09), (.235, -.085), (.275, -.045), (.275, .045), (.235, .085), (.15, .09), (.06, .075)]; pr = pr if lod == 0 else [pr[0], pr[2], pr[5], pr[7]]; k.lathe(pr, w, "tyre", "tyre", V=per(pr), copies=[(m @ turn_z(-np.pi / 2), m @ A3(1.03, -1.12, 1.0)) for m in SIDES], dens=1.0, seam=1)
    if lod == 0:
        k.tube([(.95, -1.12, 1.0), (1.14, -1.12, 1.0)], .055, 7, "s.steel", caps=True, copies=SIDES); k.tube([(0, -.05, -3.95), (0, -.28, -4.22)], .02, 5, "s.steel"); k.lathe([(.02, -.035), (.09, -.035), (.10, 0), (.09, .035), (.02, .035)], 9, "tyre2", "tyre", copies=[(turn_z(-np.pi / 2), (.0, -.31, -4.24))], seam=1)
        for y, zz in ((.10, 1.72), (.10, 1.98)): k.lathe([(.02, .10), (.10, .07), (.12, .0)][::-1], 8, "cyl", "black", copies=[(m @ turn_z(-np.pi / 2), m @ A3(.52, y, zz)) for m in SIDES], dens=.6)
        k.tube(curve([(.36, -.42, 1.9), (.44, -.62, 1.75), (.42, -.70, 1.45)], 6), .045, 7, "s.steel", caps=True, copies=SIDES); k.tube([(0, .88, .1), (0, 1.32, -.05)], .010, 4, "s.black"); k.box((0, .90, -.62), (.03, .14, .26), "s.white", mode="one"); k.tube([(2.9, .92, .6), (2.9, .84, .72), (2.9, .84, .98)], .012, 4, "s.steel"); k.tube([(0, .02, -4.2), (0, -.02, -4.38), (0, -.06, -4.35)], .014, 4, "s.steel")
        for x in (-4.72, 4.72): k.box((x, 1.02, .42), (.09, .05, .12), "s.white", mode="one")


def fus_arcs(z):
    out = []
    for q in np.atleast_1d(z): p = fus_half(np.array([q]), 13)[:, 0]; s = perimeter(p, False); out.append(s - s[-1] / 2)
    return out


def propeller(k, lod):
    k.sheet = "kit"; n = (14, 7)[lod]; pr = [(.235, 0), (.225, .08), (.17, .20), (.09, .285), (.001, .315)]; pr = pr if lod == 0 else pr[::2]; k.lathe(pr, n, "spinner", "spinner", V=per(pr), copies=[turn_x(np.pi / 2)], dens=1.4)
    q = np.linspace(0, 1, (9, 4)[lod]); r = .16 + .79 * q; c = np.interp(q, [0, .15, .5, .85, 1], [.07, .13, .17, .13, .05]); tw = np.interp(q, [0, 1], [.95, .32]); d = np.stack([np.cos(tw), 0 * tw, np.sin(tw)], 1); nn = np.stack([-np.sin(tw), 0 * tw, np.cos(tw)], 1); C = np.stack([0 * r, r, .08 + 0 * r], 1); t = np.interp(q, [0, 1], [.028, .008])
    f = np.array([-1, -.4, .4, 1.0]); h = np.array([0, 1, .7, 0]); F = np.stack([C + d * (c * x)[:, None] + nn * (t * y)[:, None] for x, y in zip(f, h)], 1); B_ = np.stack([C + d * (c * x)[:, None] - nn * (t * y * .35)[:, None] for x, y in zip(f, h)], 1); two = [np.eye(3), turn_z(np.pi)]
    k.grid(F, "blade.f", "prop", out=(0, 0, 1), copies=two, dens=1.6); k.grid(B_, "blade.b", "prop", out=(0, 0, -1), copies=two, dens=.8)


def banner(k, lod):
    n, m = ((56, 4), (18, 1))[lod]; z = -np.linspace(0, 14, n + 1); y = np.linspace(-.85, .85, m + 1); k.sheet = "cloth"; w = np.clip(-z / 14, 0, 1)
    for sx in (1, -1): P = np.stack(np.broadcast_arrays(sx * .004, y[:, None], z), -1); k.grid(P, "banner", "banner", out=(sx, 0, 0), dens=3.9, tag=np.broadcast_to(w, P.shape[:2]), U=np.linspace(0, 1, n + 1)); fix(k, sx, n, m)
    for r in k.now: r["mat"] = "banner"
    k.sheet = "kit"; k.tube([(0, -.92, .0), (0, .92, .0)], .022, (7, 4)[lod], "s.white", caps=lod == 0)
    if lod == 0:
        for y1 in (-.86, .86): k.tube([(0, y1, 0), (0, 0, 1.5)], .008, 3, "s.rope")


def fix(k, sx, n, m):
    """The print starts at the front edge on the +x side and at the tail on the other, so both read from left to right."""
    r = k.now[-1]; c = k.charts["banner"]; v = r["v"]; s = -v[:, 2] if sx > 0 else 14 + v[:, 2]; t = v[:, 1] + .85; r["st"] = np.stack([s, t], 1) + c.lo


# =====================================================================================================================  beside the road
def barrier(k, lod):
    k.sheet = "kit"; two = [np.eye(3), turn_y(np.pi)]
    wave = lambda x, y: .036 + .010 * np.sin(x * 4.1 + .6) * (1.02 - y) + .006 * np.sin(x * 9 + 2)
    if lod < 2:
        nx, ys = ((10, 2)[lod], ([.16, .55, .98, 1.085, 1.105], [.16, 1.05, 1.10])[lod]); x = np.linspace(-1.05, 1.05, nx + 1); zz = np.array([None] * len(ys)); P = np.stack([np.stack([x, 0 * x + y, wave(x, y) if y < 1.06 else 0 * x + (.030 if y < 1.1 else .0)], -1) for y in ys]); v = (np.array(ys) - .16) / .945
        k.grid(P, "cover", "cover", V=v, out=(0, 0, 1), dens=2.6, st=np.stack([P[..., 0] + 1.05, np.broadcast_to(v[:, None] * .97, P.shape[:2])], -1)); b = [i for i, y in enumerate(ys) if y > .5 or i == 0]; B_ = P[b] * (1, 1, 1); B_[..., 2] = np.where(B_[..., 1] < 1.06, B_[..., 2] - .012, np.where(B_[..., 1] < 1.1, -.030, 0)); k.grid(B_[:, :: 1 if lod else 2], "cover.b", "coverback", V=v[b], out=(0, 0, -1), dens=.8)
        r = .10; o = [(-1.08 + r, .13), (1.08 - r, .13), (1.05, .17), (1.08, .13 + r), (1.08, 1.075 - r), (1.05, 1.045), (1.08 - r, 1.075), (-1.08 + r, 1.075), (-1.05, 1.045), (-1.08, 1.075 - r), (-1.08, .13 + r), (-1.05, .17)] if lod == 0 else [(-1.08, .13), (1.08, .13), (1.08, 1.07), (-1.08, 1.07)]; k.tube([(a, b, 0) for a, b in o], .021, (7, 4)[lod], "s.galv", closed=True)
        for sx in (-1, 1): k.tube([(sx * .80, .13, 0), (sx * .80, .05, .05), (sx * .80, .02, .24), (sx * .80, .02, .28)] if lod == 0 else [(sx * .80, .10, 0), (sx * .80, .02, .27)], .019, (5, 3)[lod], "s.galv", copies=two if sx > 0 else two, caps=lod == 0)
        if lod == 0:
            for x in np.linspace(-.945, .945, 13): k.tube([(x, .13, 0), (x, 1.07, 0)], .008, 3, "s.galv2", off=0)
            for y in (.32, .85): k.box((1.10, y, 0), (.02, .10, .05), "s.galv", mode="one")
    else:
        P = np.array([[(-1.08, .10, .02), (1.08, .10, .02)], [(-1.08, 1.09, .02), (1.08, 1.09, .02)]]); k.grid(P, "cover", "cover", out=(0, 0, 1)); k.grid(P - (0, 0, .04), "cover.b", "coverback", out=(0, 0, -1))
        for x in (-.8, .8): k.box((x, .05, 0), (.03, .10, .5), "s.galv", mode="one", sides="xX")


FLAG = curve([(0, .62), (0, 1.6), (.01, 2.6), (.06, 3.3), (.20, 3.72), (.45, 3.93), (.70, 3.96)], 61)


def flag(k, which, lod):
    n, m = ((18, 4), (6, 2), (3, 1))[lod]; k.sheet = "cloth"; q = np.linspace(0, 1, n + 1); L = np.interp(q * 60, np.arange(61), FLAG[:, 0]); Y = np.interp(q * 60, np.arange(61), FLAG[:, 1]); f = np.linspace(0, 1, m + 1)
    o = curve([(.70, .50), (.77, 1.2), (.80, 2.3), (.80, 3.1), (.785, 3.5), (.745, 3.80), (.70, 3.955)], 61); X_ = L[:, None] + (np.interp(q * 60, np.arange(61), o[:, 0]) - L)[:, None] * f; Yy = Y[:, None] + (np.interp(q * 60, np.arange(61), o[:, 1]) - Y)[:, None] * f; Z = .035 * np.sin(f * 3.2 + Y[:, None] * 1.3) * f; P = np.stack([X_, Yy, Z], -1); w = np.broadcast_to(f ** 1.3, P.shape[:2]) * np.interp(q, [0, .2, 1], [1, .9, .55])[:, None]
    k.grid(P, "flag_" + which, "flag_" + which, U=f, V=q, st=np.stack([X_, Yy], -1), out=(0, 0, 1), dens=7.0, tag=w); k.sheet = "kit"; pole = np.vstack([[(0, .03, 0), (0, .62, 0)], np.stack([FLAG[:, 0], FLAG[:, 1], 0 * FLAG[:, 0]], 1)[(slice(6, 61, 6), slice(20, 61, 20), slice(30, 61, 30))[lod]]]); k.tube(pole, np.interp(np.arange(len(pole)) / (len(pole) - 1), [0, 1], [.020, .007]), (6, 3, 3)[lod], "s.white")
    if lod < 2:
        for a in (.4, .4 + np.pi / 2): k.box((0, .012, 0), (.62, .022, .05), "s.galv", mode="one", rot=turn_y(a), sides="xXYzZ")
    if lod == 0: t = np.linspace(0, TAU, 13)[:-1]; k.tube(np.stack([.24 * np.cos(t), 0 * t + .065, .24 * np.sin(t)], 1), .062, 6, "s.black", closed=True); k.tube([(0, 0, 0), (0, .42, 0)], .028, 7, "s.galv", caps=True)


def bunting(k, lod):
    n = 26; k.sheet = "kit"; x = np.linspace(-5, 5, n * (2, 1, 1)[lod] // (1, 1, 3)[lod] + 1); hang = lambda x: 2.93 - .42 * (1 - (x / 5) ** 2); k.tube(np.stack([x, hang(x), 0 * x], 1), (.007, .010, .014)[lod], 3, "s.rope")
    for sx in (-1, 1):
        k.tube([(sx * 5, 0, 0), (sx * 5, 1.5, 0), (sx * 5, 3.0, 0)][:: (1, 2, 2)[lod]], (.030, .026, .024) if lod == 0 else (.03, .024), (8, 4, 3)[lod], "s.white", caps=lod == 0)
        if lod == 0:
            k.box((sx * 5, .015, 0), (.10, .03, .60), "s.galv", mode="one", bev=.006); k.box((sx * 5, .015, 0), (.10, .034, .10), "s.galv", mode="one"); k.box((sx * 5, .07, .20), (.16, .10, .22), "s.black", mode="one", bev=.03); k.box((sx * 5, .07, -.20), (.16, .10, .22), "s.black", mode="one", bev=.03); k.lathe([(.034, 2.98), (.045, 3.01), (.03, 3.045), (.001, 3.05)], 8, "knob", "orange", copies=[(np.eye(3), (sx * 5, 0, 0))])
    k.sheet = "cloth"; g = np.random.default_rng(5)
    for i in range(n):
        x0 = -5 + 10 * (i + .5) / n; w = .145; y = [hang(x0 - w), hang(x0 + w)]; c = i % 5; a = g.uniform(-.25, .25); d = .40; tip = (x0 + g.uniform(-.01, .01), min(y) - d + .02, d * a)
        L, R_ = A3(x0 - w, y[0] - .004, 0), A3(x0 + w, y[1] - .004, 0); T = A3(*tip); e = .022 if lod == 0 else .010; rows = [.0, .5, 1] if lod == 0 else [0, 1.0]
        P = np.stack([np.stack([T + (L - T) * r + (-e * (1 - r), 0, .02 * math.sin(r * 3.1)), T + (R_ - T) * r + (e * (1 - r), 0, .02 * math.sin(r * 3.1))]) for r in rows]); st = np.stack([np.stack([[.145 - .145 * r - e * (1 - r), r * d], [.145 + .145 * r + e * (1 - r), r * d]]) for r in rows]); k.grid(P, f"pen{c}", f"pen{c}", V=rows, st=st, out=(0, 0, 1), dens=6.5, tag=np.array([[1 - r] * 2 for r in rows]) * .9)


def bleachers(k, lod):
    k.sheet = "kit"; fy = lambda r: .35 + .38 * r; fz = lambda r: -.20 - .75 * r
    for r in range(5):
        y, z = fy(r), fz(r)
        if lod == 0:
            for j in range(3): k.box((-2, y - .02, z - .122 - .25 * j), (3.985, .04, .238), "s.plank", mode="one", copies=[None, (np.eye(3), (4.0, 0, 0))])
            if r: k.box((0, y - .165, z - .012), (7.96, .20, .024), "riser", "riser", mode="one", dens=.8, sides="xXyYzZ")
        elif lod == 1:
            k.box((-2, y - .02, z - .375), (4, .04, .75), "s.plank", mode="one", sides="XxYy" if r == 0 else "XxYy", copies=[None, (np.eye(3), (4.0, 0, 0))])
            if r: k.box((0, y - .165, z - .012), (7.96, .22, .02), "riser", "riser", mode="one", sides="zZ")
            else: k.box((0, y - .03, z), (7.96, .05, .02), "s.galv", mode="one", sides="Z")
        else: k.box((0, y - .10, z - .375), (8, .20, .75), "s.plank", mode="one", sides="xXYZ" + (""))
    k.box((0, .165, -.215), (7.9, .31, .02), "fascia", "fascia", sides="Zz", side_dens={"z": .25}, dens=1.3)
    xs = (-3.93, -1.97, 0, 1.97, 3.93) if lod == 0 else (-3.93, 0, 3.93) if lod == 1 else (-3.93, 3.93); T_ = lambda a, b, r=.024, n=(6, 3, 3)[lod]: k.tube([a, b], r, n, "s.galv", off=(abs(a[0]) * .13) % .4)
    for x in xs:
        for r in range(5) if lod == 0 else (1, 4): T_((x, .02, fz(r) - .72), (x, fy(r) - .04, fz(r) - .72))
        T_((x, .06, -.28), (x, .06, -3.92)); T_((x, fy(0) - .06, -.30), (x, fy(4) - .06, -3.85), .03)
        if lod == 0: T_((x, .06, -.95), (x, .30, -.25)); T_((x, .08, -2.42), (x, 1.80, -3.9), .018); T_((x, .08, -3.9), (x, fy(2) - .05, -2.42), .018); T_((x, .02, -.25), (x, .31, -.25)); [k.box((x, .012, z), (.16, .024, .16), "s.galv", mode="one", sides="xXYzZ") for z in (-.92, -2.42, -3.92)]
    if lod == 0:
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)): x0, x1 = xs[a], xs[b]; T_((x0, .1, -3.93), (x1, 1.75, -3.93), .018); T_((x1, .1, -3.93), (x0, 1.75, -3.93), .018)
    # rails at the back and both ends, 1.1 m above the floor beside them
    top = 2.97; b = -3.93; T_((-3.97, top, b), (3.97, top, b)); T_((-3.97, 2.42, b), (3.97, 2.42, b), .018)
    for x in (np.linspace(-3.97, 3.97, 5) if lod == 0 else (-3.97, 3.97)): T_((x, fy(4) - .1, b), (x, top, b))
    for sx in (-1, 1):
        x = sx * 3.97; T_((x, 1.45, -.28), (x, top, -3.2)); T_((x, top, -3.2), (x, top, b)); T_((x, .30, -.28), (x, 1.45, -.28))
        if lod < 2: T_((x, .92, -.28), (x, 2.42, -3.2), .018); T_((x, fy(4), -3.2), (x, top, -3.2))
        if lod == 0:
            for r in (1, 2, 3): T_((x, fy(r) - .1, fz(r) - .1), (x, 1.45 + (top - 1.45) * (fz(r) - .1 + .28) / -2.92, fz(r) - .1), .018)


def podium(k, lod):
    k.sheet = "kit"; b = (.014, 0)[min(lod, 1)]
    for key, x, h in (("p1", 0, .90), ("p2", -1.055, .60), ("p3", 1.055, .40)):
        k.box((x, h / 2 + .01, 0), (1.05, h - .02, 1.16), key, "podium", bev=b, sides="xXYZz", mode="each", dens=1.5, side_dens=dict(Z=1.25, z=.5, x=.7, X=.7, Y=.8), num=key[1])
        if lod == 0: k.box((x, h - .012, .575), (1.05, .024, .03), "s.galv", mode="one", sides="xXYyZ")


def tent(k, lod):
    four = [turn_y(i * np.pi / 2) for i in range(4)]; nu, nv = ((10, 6), (4, 2), (1, 1))[lod]; k.sheet = "cloth"; u, v = np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1); U, V = np.meshgrid(u, v); hw = 1.50 * (1 - V) + .03 * V; sag = -.10 * np.sin(np.pi * V) * (1 - .55 * U ** 2) - .05 * (1 - V) * (1 - U ** 2) * (V < .01) * 0; Y = 2.18 + (3.06 - 2.18) * V ** 1.08 + sag; bow = -.05 * (1 - U ** 2) * (1 - V); P = np.stack([U * hw, Y, hw + bow], -1)
    k.grid(P, "roof", "roof", out=(0, 1, .5), copies=four, dens=4.6, tag=.10 * np.sin(np.pi * V)); W = 2 if lod == 0 else 1; vv = np.linspace(0, 1, W + 1); U2, V2 = np.meshgrid(u, vv); k.grid(np.stack([U2 * 1.5, 1.90 + .28 * V2, 1.505 - .05 * (1 - U2 ** 2) + .02 * (1 - V2) * np.sin(U2 * 7)], -1), "valance", "valance", out=(0, 0, 1), copies=four, dens=4.6, tag=.7 * (1 - V2)); k.sheet = "kit"
    for x in (-1.44, 1.44):
        for z in (-1.44, 1.44):
            k.box((x, 1.09, z), (.045, 2.14, .045), "s.white", mode="one", sides="xXzZ"); 
            if lod == 0: k.box((x, .55, z), (.056, 1.1, .056), "s.white", mode="one", sides="xXYzZ"); k.box((x, .008, z), (.15, .016, .15), "s.galv", mode="one", sides="xXYzZ"); k.box((x * .985, .16, z * .985), (.17, .28, .17), "s.black", mode="one", bev=.03, sides="xXYzZ"); k.box((x, 1.14, z), (.075, .07, .075), "s.black", mode="one")
    if lod == 0:
        for m in four:
            k0 = k.M; k.M = m
            for i in range(4): a = -1.44 + .72 * i; p, q = ((2.08, 1.86), (1.86, 2.08))[i % 2]; k.tube([(a, p, 1.44), (a + .72, q, 1.44)], .012, 4, "s.galv2"); k.tube([(a, q, 1.44), (a + .72, p, 1.44)], .012, 4, "s.galv2")
            k.M = k0
        k.tube([(0, 2.0, 0), (0, 3.02, 0)], .022, 6, "s.white"); k.tube([(-1.44, 1.97, 0), (1.44, 1.97, 0)], .012, 4, "s.galv2"); k.lathe([(.06, 3.0), (.07, 3.05), (.001, 3.10)], 8, "knob", "orange")
    if lod < 2:
        k.box((0, .37, -.95), (1.7, .74, .62), "table", "tablecloth", bev=(.012, 0)[lod], sides="xXYZ", dens=1.0, side_dens=dict(Y=.6, X=.7))
        if lod == 0: k.box((-.55, .82, -1.0), (.34, .16, .26), "s.orange", mode="one", bev=.02); k.box((.42, .80, -.95), (.44, .12, .30), "s.wood", mode="one", bev=.004); k.box((1.12, .15, -.75), (.34, .30, .42), "s.wood", mode="one", bev=.004); k.lathe([(.035, .74), (.035, .92), (.014, .96), (.014, 1.0)], 7, "bottle", "orange", copies=[(np.eye(3), (x, 0, z)) for x, z in ((-.1, -.98), (.02, -.88), (-.02, -1.06))])


def speakers(k, lod):
    k.sheet = "kit"; b = (.012, 0, 0)[lod]; bx = lambda c, s, key, **q: k.box(c, s, key, "cab", bev=b, dens=1.5, side_dens=dict(Y=.5, y=.3, X=.6, z=.4), sides=q.pop("sides", "xXYzZ"), **q)
    k.box((0, .045, 0), (1.38, .09, .96), "s.plank", mode="one", sides="xXYzZ")
    for y in (.09, .665): bx((0, y + .285, -.02), (1.24, .565, .86), "sub", what="sub")
    for x in (-.315, .315): bx((x, 1.245 + .29, .02), (.61, .58, .62), "mid", what="mid"); bx((x, 1.835 + .27, .06), (.61, .53, .56), "top", what="top") if lod else k.box((x, 2.105, .06), (.60, .53, .56), "top", "cab", bev=b, dens=1.5, side_dens=dict(Y=.5, y=.3, X=.6, z=.4), rot=turn_x(.10) @ turn_y(.10 * np.sign(x)), what="top")
    if lod == 0:
        for x in (-.60, .60):
            for y in (.12, .64, .69, 1.21): k.box((x, y, .395), (.055, .055, .055), "s.galv", mode="one", bev=.012)
            for y in (.37, .945): k.box((x * 1.035, y, 0), (.03, .10, .22), "s.black", mode="one", bev=.01)
        for x in (-.44, .44): k.box((x, 1.24, -.02), (.045, .004, .87), "s.orange", mode="one"); k.box((x, .66, .4135), (.045, 1.16, .004), "s.orange", mode="one", sides="xXZ")
        k.tube(curve([(.2, .35, -.45), (.34, .10, -.47), (.55, .02, -.44), (.68, .015, -.2), (.66, .015, .3), (.5, .015, .47)], 12), .012, 4, "s.black"); k.tube(curve([(-.3, 2.0, -.24), (-.36, 1.5, -.44), (-.2, .9, -.47), (-.1, .4, -.45)], 9), .010, 4, "s.black")


def model():
    k = Kit(); stocks(k); L = lambda f, name, lods, crease=42, ground=True, **q: [(k.obj(f"{name}_LOD{i}", crease, ground), f(k, *q.get("a", ()), i)) for i in range(lods)]
    for w in "abcd": L(balloon, "balloon_" + w, 2, 48, False, a=(w,))
    L(plane, "plane", 2, 38, False); L(propeller, "propeller", 2, 50, False); L(banner, "banner", 2, 60, False); L(barrier, "barrier", 3); L(flag, "flag_a", 3, 60, a=("a",)); L(flag, "flag_b", 3, 60, a=("b",)); L(bunting, "bunting", 3, 60); L(bleachers, "bleachers", 3, 40); L(podium, "podium", 2); L(tent, "tent", 3, 50); L(speakers, "speakers", 2, 40)
    k.pack("cloth", CLOTH_SIZE, pad=3); k.pack("kit", KIT_SIZE, pad=3); return k


from event_paint import PAINT                                                                              # the paints of both atlases


def stage_ao():
    reset(); golden_hour(ground=False); k = model(); full = [n for n in k.models if n.endswith("LOD0")]
    for s in ("kit", "cloth"): np.save(cache_(f"event_ao_{s}.npy"), k.bake_ao(s, [n for n in full if any(r["fresh"] and r["key"] and k.charts[r["key"]].sheet == s for r in k.models[n])], 1024, dist=1.6 if s == "kit" else 1.0, samples=20, strength=.95 if s == "kit" else .5))


def stage_tex(which="cloth+kit"):
    reset(); k = model()
    for s in which.split("+"):
        a = np.load(cache_(f"event_ao_{s}.npy"))
        for c in k.charts.values():                                                                         # bare strips are shared by everything: no occlusion of their own
            if c.sheet == s and (c.key.startswith("s.") or c.key.startswith("env") or c.key == "riser"): x, y, w, h = c.rect; a[y:y + h, x:x + w] = 1
        g = k.paint(s, PAINT, 11, a); g["col"] = mixc(g["col"], INK, (.30 if s == "kit" else .1) * sstep(.7, .2, g["ao"])); k.save("event_" + s, g, True, q=(88, 85, 80) if s == "kit" else (88, 80, 74))


def mats(tex=True):
    f = lambda s: [cache_(f"event_{s}_{e}") for e in ("a.webp", "n.jpg", "o.jpg")] if tex else (None,) * 3
    return dict(cloth=material("event_cloth", *f("cloth"), shader="cloth", tint=True, two_sided=True), kit=material("event_kit", *f("kit"), tint=True), banner=material("event_banner", *f("cloth")))


def assemble(tex=True, only=None):
    reset(); k = model(); m = mats(tex); o = []
    for n in k.models:
        if only and n.rsplit("_LOD", 1)[0] not in only: continue
        q = k.build(n, m, colour=any(r["mat"] in ("cloth", "banner") for r in k.models[n])); v = verts_of(q); log(f"{q.name:16s} {tris(q):5d} tris  x {v[:, 0].min():.2f} {v[:, 0].max():.2f}  y {v[:, 2].min():.2f} {v[:, 2].max():.2f}  z {-v[:, 1].max():.2f} {-v[:, 1].min():.2f}"); o.append(q)
    return o


def stage_build():
    o = assemble(); o += [empty("burner", (0, 2.9, 0)), empty("prop", (0, -.01, 2.43)), empty("tow", (0, -.06, -4.36))]; export_glb("event.glb", o); save_blend("event.blend")


SHOW = {"far": ([("balloon_a", (0, 0, 0)), ("balloon_b", (-18, 0, 0)), ("balloon_d", (-36, 0, 0)), ("plane", (-10, 24, 0)), ("banner", (-26, 24, 0))], (-18, 13, 80), (-18, 14, 0), 48),
        "balloons": ([("balloon_a", (0, 0, 0)), ("balloon_b", (-20, 0, 0)), ("balloon_c", (-40, 0, 0)), ("balloon_d", (-60, 0, 0))], (-30, 5, 84), (-30, 11.2, 0), 46),
        "basket": ([("balloon_c", (0, 0, 0))], (2.4, 2.3, 4.0), (0, 1.5, 0), 36), "sunny": ([("balloon_c", (0, 0, 0))], (42, 6, 12), (0, 11.4, 0), 46), "under": ([("balloon_d", (0, 0, 0))], (5, -9, 11), (0, 7.0, 0), 26), "plane": ([("plane", (0, 0, 0)), ("propeller", (0, -.01, 2.43))], (-6.5, 2.0, 8.2), (0, .1, 0), 44), "plane2": ([("plane", (0, 0, 0)), ("propeller", (0, -.01, 2.43))], (7, -2.4, -7.5), (0, .1, -.4), 40),
        "banner": ([("banner", (0, 0, 0))], (-13, 1, -7), (0, 0, -7), 34), "road": ([("barrier", (-2.24, 0, 0)), ("barrier", (0, 0, 0)), ("barrier", (2.24, 0, 0)), ("flag_a", (-1.4, 0, -.9)), ("flag_b", (1.6, 0, -.9)), ("tent", (-3.6, 0, -4.2)), ("speakers", (3.2, 0, -2.6))], (1.2, 1.5, 6.6), (0, 1.5, 0), 28),
        "stand": ([("bleachers", (0, 0, 0)), ("podium", (3.0, 0, 3.2)), ("bunting", (0, 0, 1.2))], (-4.4, 1.7, 9.0), (-.2, 1.3, 0), 28), "tent": ([("tent", (0, 0, 0))], (2.4, 1.5, 4.8), (0, 1.6, 0), 28), "stack": ([("speakers", (0, 0, 0)), ("podium", (-2.8, 0, 0))], (.6, 1.5, 4.8), (-1.2, 1.0, 0), 30), "back": ([("barrier", (0, 0, 0)), ("flag_a", (1.7, 0, 0)), ("bleachers", (-4, 0, 5))], (1.6, 1.6, -3.4), (0, .9, 0), 28)}


def stage_view(names, lod="0", az="-40", engine="CYCLES", out="event", raw=False):
    if not raw:
        bpy.ops.wm.open_mainfile(filepath=os.path.join(BLEND, "event.blend"))
        for i in bpy.data.images: i.alpha_mode = "CHANNEL_PACKED"                                                     # alpha is the tint mask, not a hole
    else: assemble(False); [setattr(m, "diffuse_color", (.6, .6, .6, 1)) for m in bpy.data.materials]
    bpy.context.scene.render.threads_mode = "FIXED"; bpy.context.scene.render.threads = THREADS; src = {o.name: o for o in bpy.data.objects}; light(sun_az=float(az)); bpy.ops.mesh.primitive_plane_add(size=300); gr = bpy.context.object; set_material(gr, material("g", color=(.33, .25, .15), rough=.95)); s = []
    for o in src.values(): o.hide_render = True
    for n in names.split("+"):
        t = []; items, cam, look, lens = SHOW[n]; gr.hide_render = n in ("balloons", "plane", "plane2", "banner", "basket", "under", "far")
        for a, p in items: o = src.get(f"{a}_LOD{lod}") or src[f"{a}_LOD1"]; d = o.copy(); link(d); d.hide_render = False; d.location = (p[0], -p[2], p[1]); t.append(d)
        f = cache_(f"_e_{n}.png"); shot(f, cam, look, lens, res=(640, 460), samples=16, engine=engine); s.append(f); [bpy.data.objects.remove(d) for d in t]
    contact(s, cache_(f"{out}.png"), 2 if len(s) > 1 else 1)


def stage_shape(names, lod="0"): stage_view(names, lod, engine="BLENDER_WORKBENCH", out="event_shape", raw=True)


if __name__ == "__main__":
    for st in sys.argv[1].split(","): a = st.split(":"); globals()["stage_" + a[0]](*a[1:])
