"""street.glb : what stands along the road and in the bay.

    H="tools/heavy.sh /opt/blenv/bin/python art/blender/street.py"
    $H tex                                    # texture sheets (street_tex.py), about a minute
    $H mesh [name ...]                        # one cached .blend per asset with LOD0..2 and baked occlusion
    $H build                                  # street.glb and street.blend
    $H sheet out.png name[:azimuth,elevation[:lod[:zoom[:x,y,z]]]] ...   # NIGHT=1, WB=1 (Workbench), SUN=azimuth, RES=500x375

Built in the glTF frame (x right as you look at the front, y up, front +Z) with the blocks of places_kit.py.  `B.LOD` 0..2 says how much
a block may spend.  Lamps are written as empties `<asset>_light<k>` with the property dk_lamp = [x, y, z, dx, dy, dz, cone, reach, power,
colour, kind] (dress.json format); `windpump_hub` and `turbine_hub` mark where the rotors sit.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import street_tex as ST
import places_kit as PK
from places_kit import *
import places as PL
from street_tex import TRIM, KS, G, GS, DIR

def install():
    """The blocks of places_kit look their pictures up in these tables; street_tex.py needs the old ones before."""
    for d, n in ((WOOD_ROWS, TRIM), (HARD_ROWS, {}), (K, KS), (P, G)):
        d.clear(); d.update(n)
    PK.reg = reg; PK.OUT = PL.OUT = DIR


def reg(name, i=2):
    if name in KS:
        x, y, w, h = KS[name]; return KIT, ((x + i) / 2048, 1 - (y + h - i) / 2048, (x + w - i) / 2048, 1 - (y + i) / 2048)
    x, y, w, h = G[name]; return NIGHT, ((x + i) / GS, 1 - (y + h - i) / GS, (x + w - i) / GS, 1 - (y + i) / GS)



def flat(c, r, n, name, y=None, mat=None):
    """Level disc."""
    m, (x0, y0, x1, y1) = reg(name, 4); n = lod(n, max(5, n * 5 // 8), max(4, n // 3)); an = -np.arange(n) / n * 2 * np.pi; c = V3(*c); poly([c + V3(math.cos(a) * r, 0, math.sin(a) * r) for a in an], [((x0 + x1) / 2 + (x1 - x0) / 2 * math.cos(a), (y0 + y1) / 2 + (y1 - y0) / 2 * math.sin(a)) for a in an], m if mat is None else mat)


def rod(a, b, r, name, n=6, caps=False):
    tube([a, b], r, n, name, caps=caps)


ICO = None


def ball(c, r, name, low=True):
    """Fruit: an icosahedron, turned at random, without the faces nobody sees."""
    global ICO
    if ICO is None:
        g = (1 + 5 ** 0.5) / 2; v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]); ICO = v / np.linalg.norm(v[0]), [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v, F = ICO; q, _ = np.linalg.qr(B.R.normal(size=(3, 3))); q = q * np.sign(np.linalg.det(q)); v = v @ q.T; m, (x0, y0, x1, y1) = reg(name, 6); uv = [(x0 + (x1 - x0) * (0.5 + 0.48 * a[0]), y0 + (y1 - y0) * (0.5 + 0.48 * a[1])) for a in v]; F = [f for f in F if v[list(f)].mean(0)[1] > -0.35] if low else F; B.mb.next(); B.mb.add(V3(*c) + v * r, F, [[uv[i] for i in f] for f in F], m)


# ----------------------------------------------------------------------------------------------------------- stone
def stone(c, a, b, n, w, h, bulge, back, name="rock", pic=None):
    """One stone in the face of a wall: a ragged outline sunk into the joint and a swelling face."""
    R = B.R; m, hs, fv = strip(name); u, v = R.random(), 0.02 + R.random() * max(0.001, hs - h - 0.04); c = np.asarray(c, float); T = lambda p, q: (u + (p + w / 2) / REP, fv(v + q + h / 2))
    if B.LOD == 0:
        k = min(w, h) * 0.26; P0 = [(-w / 2 + k * R.uniform(.5, 1.3), -h / 2), (w / 2 - k * R.uniform(.5, 1.3), -h / 2), (w / 2, -h / 2 + k * R.uniform(.5, 1.3)), (w / 2, h / 2 - k * R.uniform(.5, 1.3)), (w / 2 - k * R.uniform(.5, 1.3), h / 2), (-w / 2 + k * R.uniform(.5, 1.3), h / 2), (-w / 2, h / 2 - k * R.uniform(.5, 1.3)), (-w / 2, -h / 2 + k * R.uniform(.5, 1.3))]; s = 1 - 2 * min(0.032, h * 0.2) / np.array([w, h]); tl = R.normal(0, 0.05, 2); P1 = [(p * s[0] + R.normal(0, 0.004), q * s[1] + R.normal(0, 0.004)) for p, q in P0]
        V = [c + a * p + b * q - n * back for p, q in P0] + [c + a * p + b * q + n * (bulge + tl[0] * p + tl[1] * q + R.normal(0, 0.004)) for p, q in P1]; F = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)] + [list(range(8, 16))]; uv = [T(*p) for p in P0 + P1]
    else:
        P0 = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]; V = [c + a * p + b * q - n * back * 0.6 for p, q in P0] + [c + n * (bulge + 0.02)]; F = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]; uv = [T(*p) for p in P0] + [T(0, 0)]
        if pic:                                                                                   # far away: the same stones with the picture taken of them
            m, (x0, y0, x1, y1) = reg("wallpic"); uv = [(x0 + (x1 - x0) * (pic[0] + p) / 3.0, y0 + (y1 - y0) * (pic[1] + q - PIC[0]) / (PIC[1] - PIC[0])) for p, q in P0 + [(0, 0)]]
    B.mb.next(); B.mb.add(np.array(V), F, [[uv[i] for i in f] for f in F], m)


def boulder(c, size, yaw=0.0, name="rock", n=8, k=4):
    """Rounded, uneven block lying along x before it is turned."""
    R = B.R; sx, sy, sz = np.asarray(size, float) / 2; n = lod(n, 5, 4); st = [(-1, .55), (-.62, .97), (.55, 1.0), (1, .5)] if B.LOD == 0 else [(-.95, .78), (.95, .78)]; m, hs, fv = strip(name); u = R.random(); an = (np.arange(n) + 0.5) / n * 2 * np.pi; j = 1 + R.normal(0, 0.09, (len(st), n)) * (B.LOD == 0); q = 0.62; sq = lambda t: np.sign(t) * np.abs(t) ** q
    rings = [np.stack([np.full(n, x * sx) + R.normal(0, .03 * sx, n) * (B.LOD == 0), sq(np.sin(an)) * sy * r * j[i], sq(np.cos(an)) * sz * r * j[i]], 1) for i, (x, r) in enumerate(st)]; co, s = math.cos(yaw), math.sin(yaw); M = np.array([[co, 0, s], [0, 1, 0], [-s, 0, co]]); C = V3(*c); per = 2 * (sy + sz) * 1.6; B.mb.next(); f0 = R.random() * max(0, hs - min(hs, per / 2) - .01)
    loft(B.mb, [r @ M.T + C for r in rings], lambda i, jj: (u + st[i][0] * sx / REP, fv(f0 + min(hs - .01, per / 2) * (1 - abs(2 * jj / n - 1)))), m, True, True, True, cap_uv=lambda p: (u + (p @ V3(.3, .2, 1)) / REP, fv(0.1 + 0.3 * abs(float(p[1] - c[1])))))


PIC = (-.35, .93)                                                                                # heights the picture of the wall covers


def cuts(L, lo, hi, R=None):
    n = max(1, int(round(L / ((lo + hi) / 2)))); w = (R or B.R).uniform(lo, hi, n); return np.concatenate([[0], np.cumsum(w)]) / w.sum() * L


def masonry(w, y0, y1, courses, lo, hi, d0, d1, proud=0.03, seed=3):
    """Rough courses of stones on a wall plane; d0, d1 = how far the face leans out at the foot and the head.  Every level gets the same stones."""
    R = rng(seed); e = cuts(y1 - y0, *courses, R)
    for ya, yb in zip(e[:-1], e[1:]):
        s = cuts(w.L, lo, hi, R)
        for a, b in zip(s[:-1], s[1:]):
            y = (ya + yb) / 2; d = lerp(d0, d1, y / (y1 - y0)); n = unit(w.n + UP * (d0 - d1) / (y1 - y0)); stone(w.p((a + b) / 2, y0 + y, d), w.a, np.cross(n, w.a), n, b - a - 0.004, yb - ya - 0.002, proud * B.R.uniform(.6, 1.4), 0.03, pic=((a + b) / 2, y0 + y))


def wall_face(w, y0, y1, d=0.0, u=0.0):
    f = lambda y: (y - PIC[0]) / (PIC[1] - PIC[0]); quad(w.p(0, y0, d), w.p(w.L, y0, d), w.p(w.L, y1, d), w.p(0, y1, d), "wallpic", part=(u, f(y0), u + w.L / 3.0, f(y1)))


def stone_wall():
    L = 1.5; W = walls(-L, L, -0.17, 0.17)
    if B.LOD == 2:
        for w in walls(-L, L, -.215, .215):
            wall_face(w, -.35, .915)
        slabq([(-L, .915, .215), (L, .915, .215), (L, .915, -.215), (-L, .915, -.215)], "rock"); return
    [wall_face(w, -.35, .80, .01) for w in W]
    for w in (W[0], W[2]):
        wall_face(w, -.35, .0, .055); masonry(w, -.03, .785, (.11, .20), .16, .40, .062, .02)
    R = rng(9); s = cuts(2 * L, .20, .42, R)
    for a, b in zip(s[:-1], s[1:]):
        h = R.uniform(.12, .165); boulder((-L + (a + b) / 2, .775 + h / 2, R.normal(0, .012)), (b - a + .012, h, R.uniform(.40, .47)))


def stone_wall_end():
    if B.LOD == 2:
        [wall_face(w, -.35, .90, 0, .05 + .2 * i) for i, w in enumerate(walls(-.33, .33, -.29, .29))]; block((-.36, .88, -.32), (.36, 1.0, .32), "rock", "xXzZY"); return
    if B.LOD == 1:
        for i, w in enumerate(walls(-.325, .325, -.285, .285)):
            wall_face(w, -.35, .885, 0, .05 + .2 * i)
        boulder((0, .935, 0), (.78, .125, .68), 0.02, n=12); return
    for i, w in enumerate(walls(-.27, .27, -.23, .23)):
        wall_face(w, -.35, .90, 0, .05 + .2 * i); wall_face(w, -.35, .02, .04, .05 + .2 * i)
    e = cuts(.93, .13, .19) - .04
    for i, (y, t) in enumerate(zip(e[:-1], e[1:])):                                               # long and short stones take turns at the corners
        h = t - y + .012; m = (y + t) / 2; l = B.R.uniform(.36, .44, 2); o = .035 * (1 - m)
        for sg in (1, -1):
            if i % 2:
                boulder((sg * (.30 + o - l[0] / 2), m, sg * (.17 + o)), (l[0], h, .22)); boulder((-sg * (.30 + o - (.60 - l[0]) / 2), m, sg * (.18 + o)), (.62 - l[0], h * .97, .20))
            else:
                boulder((sg * (.20 + o), m, -sg * (.26 + o - l[1] / 2)), (l[1], h, .22), math.pi / 2); boulder((sg * (.21 + o), m, sg * (.26 + o - (.52 - l[1]) / 2)), (.54 - l[1], h * .97, .20), math.pi / 2); boulder((-sg * .01, m, sg * (.185 + o)), (.22, h * .95, .17))
    boulder((0, .935, 0), (.78, .125, .68), 0.02, n=12)


# ----------------------------------------------------------------------------------------------------------- lamps
def lamp_post():
    turn((0, -.5, 0), (0, .06, 0), [(0, .24), (.965, .24), (1, .215)], 12, "sand" if B.LOD == 2 else "conc", cap1=True)
    if B.LOD < 2:
        turn((0, .05, 0), (0, .92, 0), [(0, .155), (.05, .155), (.07, .125), (.70, .105), (.74, .125), (.79, .125), (.84, .088), (1, .078)], 10, "sg")
    pole((0, lod(.8, .8, 0), 0), (0, 6.02, 0), .078, .047, 8, "sg", cap=False)
    arm = [(0, 5.98, 0), (0, 6.22, .06), (0, 6.36, .24), (0, 6.42, .60), (0, 6.42, 1.35), (0, 6.38, 1.62), (0, 6.30, 1.70)]; arm = arm if B.LOD == 0 else [arm[i] for i in ((0, 2, 4, 6) if B.LOD == 1 else (0, 2, 6))]; tube(arm, .031, 7, "sg")
    if B.LOD < 2:
        tube([(0, 5.30, .05), (0, 5.62, .32), (0, 6.05, .72), (0, 6.40, .98)], .013, 5, "sg"); turn((0, 5.22, 0), (0, 5.38, 0), [(0, .072), (.1, .078), (.9, .078), (1, .072)], 8, "iron")
    if B.LOD == 0:
        turn((0, 5.93, 0), (0, 6.06, 0), [(0, .062), (.3, .066), (.7, .066), (1, .03)], 8, "iron", cap1=True)
        block((-.045, 1.05, .055), (.045, 1.32, .078), "galv"); quad((-.05, 1.72, .079), (.05, 1.72, .079), (.05, 1.84, .078), (-.05, 1.84, .078), "num0"); [turn((x, .06, z), (x, .115, z), [(0, .022), (1, .018)], 6, "galv", cap1=True) for x in (-.13, .13) for z in (-.13, .13)]
        tube([(0, 6.42, 1.05), (0, 6.50, 1.05)], .028, 6, "black", caps=True)                              # light cell
    turn((0, 6.33, 1.72), (0, 6.14, 1.72), [(0, .038), (.30, .055), (.42, .10), (.60, .13), (.70, .24), (.86, .275), (1, .285)] if B.LOD == 0 else [(0, .05), (.5, .12), (1, .285)], 14, "green")
    if B.LOD < 2:
        turn((0, 6.145, 1.72), (0, 6.24, 1.72), [(0, .283), (.25, .24), (.7, .12), (1, .05)], 14, "ivory")
    turn((0, 6.21, 1.72), (0, 6.045, 1.72), [(0, .07), (.35, .105), (.75, .085), (1, .03)] if B.LOD == 0 else [(0, .09), (1, .06)], 9, "g_globe", cap1=True)
    light((0, 6.05, 1.72), 0, 1.0, 24, 0xFFC98A, 68)


def lantern():
    bar((0, -.25, 0), (0, .60, 0), .105, .105, "b1", Z_, ends=B.LOD == 0)
    if B.LOD == 0:
        block((-.075, .585, -.075), (.075, .62, .075), "b3"); turn((0, .62, 0), (0, .66, 0), [(0, .05), (1, .075)], 8, "iron")
    if B.LOD < 2:
        block((-.095, .655, -.095), (.095, .675, .095), "black")
        for x in (-.08, .08):
            for z in (-.08, .08):
                bar((x, .67, z), (x * .92, .90, z * .92), .014, .014, "black", Z_, ends=False)
        for y in lod((.745,), ()):
            for w in walls(-.08, .08, -.08, .08):
                bar(w.p(0, y), w.p(w.L, y), .010, .010, "black", w.n, ends=False)
    quads = walls(-.066, .066, -.066, .066)
    for w in quads:
        quad(w.p(0, .675 if B.LOD < 2 else .62), w.p(w.L, .675 if B.LOD < 2 else .62), w.p(w.L, .895), w.p(0, .895), "g_pane")
    turn((0, .895, 0), (0, .985, 0), [(0, .150), (.10, .150), (.65, .055), (1, .045)] if B.LOD == 0 else [(0, .15), (1, .04)], 4 if B.LOD else 4, "black", cap0=B.LOD == 0, cap1=True, phase=math.pi / 4)
    if B.LOD == 0:
        turn((0, .98, 0), (0, 1.01, 0), [(0, .052), (.5, .062), (1, .02)], 8, "black", cap1=True); an = np.arange(9) / 8 * math.pi; tube([(.055 * math.cos(a), 1.0 + .06 * math.sin(a), 0) for a in an], .006, 4, "black")
    light((0, .80, 0), 1, .3, 6, 0xFFB45E)


def string_lights():
    for x, dx in ((-4, -.05), (4, .06)):
        pole((x, -.4, 0), (x + dx, 3.0, .01 * x), .058, .046, 8, "pole")
        if B.LOD == 0:
            turn((x + dx * .93, 2.80, 0), (x + dx * .93, 2.86, 0), [(0, .056), (1, .056)], 8, "rope"); tube([(x + dx * .9, 2.86, .05), (x + dx * .9, 2.90, .09), (x + dx * .9, 2.84, .10)], .007, 4, "galv"); tube([(x + dx * .9, 2.80, .055), (x, 1.6, .062), (x, .9, .06)], .008, 4, "rope")
    f = lambda t: V3(-4.03 + 8.07 * t, 2.88 - .52 * 4 * t * (1 - t) + .03 * math.sin(9 * t), .03 + .02 * math.sin(5 * t)); n = lod(16, 6, 3); tube([f(i / n) for i in range(n + 1)], lod(.0085, .010, .014), lod(4, 3), "black")
    for i in range(lod(15, 15, 5)):
        t = (i + .5) / lod(15, 15, 5); p = f(t); r = .044
        if B.LOD == 0:
            q = p + V3(B.R.normal(0, .006), 0, B.R.normal(0, .006)); turn(p + UP * .004, q - UP * .055, [(0, .013), (.4, .019), (1, .019)], 5, "black"); turn(q - UP * .05, q - UP * .155, [(0, .017), (.35, .036), (.65, r), (.88, .032), (1, .010)], 6, "g_warm", cap1=True)
        elif B.LOD == 1:
            turn(p - UP * .03, p - UP * .15, [(0, .015), (.6, .046), (1, .012)], 5, "g_warm")
        else:
            turn(p + UP * .02, p - UP * .14, [(0, .075), (1, .06)], 4, "g_warm") if False else quad(p + V3(-.09, -.12, .01), p + V3(.09, -.12, .01), p + V3(.09, -.02, .01), p + V3(-.09, -.02, .01), "g_warm"); quad(p + V3(.09, -.12, .0), p + V3(-.09, -.12, .0), p + V3(-.09, -.02, .0), p + V3(.09, -.02, .0), "g_warm")
    for x in (-2, 2):
        light((x, 2.4, .05), 2, .35, 8, 0xFFCF94)


# ----------------------------------------------------------------------------------------------------------- signs
def panel_face(pic, y0, y1, z=.10):
    n = lod(7, 1); w = Wall((-4, z), X_, 8.0)
    for i in range(n):                                                                         # sheets that do not lie quite flat
        a, b = 8.0 * i / n, 8.0 * (i + 1) / n; j = (lambda: B.R.normal(0, .006)) if B.LOD == 0 else (lambda: 0.0); q = V3(0, 0, 0); quad(w.p(a, y0, j()), w.p(b, y0, j()), w.p(b, y1, j()), w.p(a, y1, j()), pic, part=(i / n, 0, (i + 1) / n, 1))


def spot(x, y, z, aim=1, name="green"):
    """Flood lamp on an arm in front of a board, looking back at it."""
    k = mark(); d = unit(V3(0, -.55, -1)) if aim > 0 else unit(V3(0, .8, -1)); p = V3(x, y, z); turn(p - d * .10, p + d * .10, [(0, .04), (.25, .085), (1, .165), (1, .15)], 9, name); a, b = ring_frame(d); e = p + d * .085; r = .148; n = lod(9, 5, 4); m, (x0, y0, x1, y1) = reg("g_lens", 2); an = np.arange(n) / n * 2 * np.pi; V = [e + (a * math.cos(t) + b * math.sin(t)) * r for t in an]; uv = [((x0 + x1) / 2 + (x1 - x0) / 2 * math.cos(t), (y0 + y1) / 2 + (y1 - y0) / 2 * math.sin(t)) for t in an]
    f = newell(np.array(V)) @ d < 0; poly(V[::-1] if f else V, uv[::-1] if f else uv, m)


def billboard(kind):
    y0, y1 = 1.85, 5.35; steel = kind == "a"; legs = (-2.9, 0, 2.9) if steel else (-3.3, -1.1, 1.1, 3.3)
    panel_face("bill_a" if steel else "bill_b", y0 + .10, y1 - .10); w = Wall((4, -.02), -X_, 8.0)
    if B.LOD < 2:
        skin(Wall((4.0, .03), -X_, 8.0), y0, y1, "bare", step=9) if B.LOD == 0 else quad(w.p(0, y0, -.05), w.p(8, y0, -.05), w.p(8, y1, -.05), w.p(0, y1, -.05), "ply")
        tr = "tg" if steel else "tw1"; e = .20 if steel else .24
        for a, b, u in (((-4.06, y0, .10), (4.06, y0, .10), Z_), ((-4.06, y1, .10), (4.06, y1, .10), Z_), ((-4.06 + e / 2, y0 + e / 2, .10), (-4.06 + e / 2, y1 - e / 2, .10), Z_), ((4.06 - e / 2, y0 + e / 2, .10), (4.06 - e / 2, y1 - e / 2, .10), Z_)):
            bar(a, b, e, .12, tr, u)
    else:
        w2 = Wall((4.05, .06), -X_, 8.1); quad(w2.p(0, y0 - .08), w2.p(8.1, y0 - .08), w2.p(8.1, y1 + .08), w2.p(0, y1 + .08), "ply")
        for a, b in (((-4.05, y0, .12), (4.05, y0, .12)), ((-4.05, y1, .12), (4.05, y1, .12))):
            bar(a, b, .2, .03, "tg" if steel else "tw1", Z_, ends=False, back=False, sides=False)
    for x in legs:
        if steel:
            z = -.16                                                                              # I-beams
            if B.LOD == 0:
                bar((x, -.6, z + .085), (x, y1 - .1, z + .085), .17, .014, "sg", Z_); bar((x, -.6, z - .085), (x, y1 - .1, z - .085), .17, .014, "sg", Z_); bar((x, -.6, z), (x, y1 - .1, z), .16, .012, "sg", X_, ends=False); block((x - .24, -.4, z - .24), (x + .24, .07, z + .24), "conc", "xXzZY")
            else:
                bar((x, -.6, z), (x, y1 - .1, z), .17, .18, "sg", Z_, ends=False, sides=B.LOD < 2)
        else:
            pole((x, -.6, -.12), (x, y1 - .15, -.12), .105, .09, 8, "pole")
            if B.LOD < 2:
                bar((x, -.3, -1.25), (x, 3.3, -.18), .13, .09, "b3", X_)
    if B.LOD < 2:
        for y in lod((2.25, 3.05, 3.85, 4.75), (2.4, 4.6)) if steel else lod((2.3, 3.6, 4.9), (2.4, 4.8)):
            bar((-3.95, y, .0 if B.LOD else -.045), (3.95, y, .0 if B.LOD else -.045), .13, .05, "sg" if steel else "b2", Z_, ends=False)
    if steel:                                                                                     # walkway with lamps below the picture
        yb = y0 - .28
        for x in lod((-3.6, -2.4, -1.2, 0, 1.2, 2.4, 3.6), (-3.6, 0, 3.6), ()):
            bar((x, yb - .04, -.16), (x, yb - .04, .92), .05, .06, "sg", UP)
        [bar((x, yb - .62, -.10), (x, yb - .07, .72), .05, .05, "sg", X_, ends=False) for x in legs] if B.LOD == 0 else None; bar((-3.9, yb - .11, -.04), (3.9, yb - .11, -.04), .09, .06, "sg", Z_) if B.LOD < 2 else None
        for z in lod((.32, .56, .80), (.55,)) if B.LOD < 2 else ():
            bar((-3.95, yb + .01, z), (3.95, yb + .01, z), lod(.21, .62), .035, "b2" if z != .56 else "b0", UP)
        if B.LOD == 0:
            tube([(-3.95, yb + .55, .92), (3.95, yb + .55, .92)], .012, 4, "galv"); [bar((x, yb, .92), (x, yb + .56, .92), .03, .03, "sg", Z_) for x in (-3.9, -1.95, 0, 1.95, 3.9)]
        for x in (-2.6, 0, 2.6):
            spot(x, yb + .30, .84, -1); tube([(x, yb, .84), (x, yb + .25, .87)], .018, 5, "black") if B.LOD == 0 else None
    else:                                                                                         # lattice skirt and lamps on top
        if B.LOD == 0:
            for i in range(20):
                x = -3.9 + i * .39; [bar((x + (.0 if s > 0 else .62), .28, .05 + .02 * (s > 0)), (x + (.62 if s > 0 else .0), 1.68, .05 + .02 * (s > 0)), .05, .012, "tw1", Z_, ends=False) for s in (1, -1) if x + .62 < 4.0]
        if B.LOD < 2:
            [bar((-4, y, .10), (4.0, y, .10), .10, .05, "tw1", Z_) for y in (.26, 1.70)]
        for x in (-2.6, 0, 2.6):
            tube([(x, y1, .1), (x, y1 + .42, .25), (x, y1 + .52, .7), (x, y1 + .42, 1.08)], .019, 5, "black") if B.LOD < 2 else None; spot(x, y1 + .32, 1.14, 1, "teal")
    light((-2.0, 5.55 if not steel else 1.95, 1.25), 5, .7, 11, 0xFFF0D8, 62, (0, -.62, -.78) if not steel else (0, .70, -.71)); light((2.0, 5.55 if not steel else 1.95, 1.25), 5, .7, 11, 0xFFF0D8, 62, (0, -.62, -.78) if not steel else (0, .70, -.71))


def road_work():
    legs = (-.72, .72)
    for x in legs:
        bar((x, 0, .24), (x, 1.10, .02), .055, .035, "galv" if B.LOD == 2 else "sy", X_, ends=B.LOD == 0); bar((x, 0, -.24), (x, 1.10, -.02), .055, .035, "galv" if B.LOD == 2 else "sy", X_, ends=B.LOD == 0)
        if B.LOD == 0:
            bar((x, .30, .18), (x, .30, -.18), .04, .02, "galv", X_, ends=False)
    for y, h, d in ((.93, .22, .065), (.58, .22, .135)):
        for sg in (1, -1):
            z = sg * (d + .012); a, b = (-1, 1) if sg > 0 else (1, -1); t = unit(V3(0, sg * .2, sg)); up = unit(np.cross(t, V3(sg, 0, 0))); o = V3(0, y, z); quad(o + V3(a, 0, 0) - up * h / 2, o + V3(b, 0, 0) - up * h / 2, o + V3(b, 0, 0) + up * h / 2, o + V3(a, 0, 0) + up * h / 2, "rw_beam", flip=sg < 0)
            if B.LOD < 2:
                o2 = o - t * .022; [bar(o2 + V3(-1, 0, 0) + up * k * h / 2, o2 + V3(1, 0, 0) + up * k * h / 2, .034, .008, "hiviz", up * k, back=False, ends=False, sides=False) for k in (1, -1)]; quad(o2 + V3(b, 0, 0) - up * h / 2, o2 + V3(a, 0, 0) - up * h / 2, o2 + V3(a, 0, 0) + up * h / 2, o2 + V3(b, 0, 0) + up * h / 2, "sand"); [quad(*(o - t * q + V3(e, 0, 0) + up * r * h / 2 for q, r in ((.011 + s * .011, -1), (.011 - s * .011, -1), (.011 - s * .011, 1), (.011 + s * .011, 1))), "sand") for e, s in ((1, sg), (-1, -sg)) if B.LOD == 0]
    if B.LOD < 2:                                                                                 # plate, lamp, sandbags
        t = unit(V3(0, .19, 1)); up = np.cross(t, X_); o = V3(0, .52, .185); quad(o - X_ * .29 - up * .215, o + X_ * .29 - up * .215, o + X_ * .29 + up * .215, o - X_ * .29 + up * .215, "rw_sign"); quad(o + X_ * .29 - up * .215 - t * .006, o - X_ * .29 - up * .215 - t * .006, o - X_ * .29 + up * .215 - t * .006, o + X_ * .29 + up * .215 - t * .006, "galv")
        for x, z in ((-.74, .16), (.71, -.15)):
            boulder((x, .06, z), (.46, .13, .25), .25 * x, "rope", 10)
    if B.LOD == 0:
        block((-.075, 1.07, -.05), (.075, 1.13, .05), "yellow")
    c = V3(0, 1.21 if B.LOD < 2 else 1.18, 0); turn(c - Z_ * .035, c + Z_ * .035, [(0, .085), (.15, .092), (.85, .092), (1, .085)] if B.LOD == 0 else [(0, .092), (1, .092)], 10, "yellow")
    for sg in (1, -1):
        turn(c + Z_ * sg * .033, c + Z_ * sg * .062, [(0, .078), (.6, .066), (1, .03)] if B.LOD == 0 else [(0, .08), (1, .05)], 9, "g_amber", LAMP, cap1=True)
    light(c, 1, .3, 5, 0xFFA020)


# ----------------------------------------------------------------------------------------------------------- by the road
def bus_stop():
    X, Zb, Zf = 1.55, -.72, .72; H0, H1 = 2.12, 2.42
    block((-1.62, -.3, -.88), (1.62, .07, .88), "conc", "xXzZY")
    for x in (-X, X):
        for z, h in ((Zb, H0), (Zf, H1)):
            bar((x, .05, z), (x, h, z), .11, .11, "tg", Z_, ends=False)
    w = Wall((-X, Zb + .02), X_, 2 * X); kw = dict(step=9)
    skin(w, .20, 2.02, "bare", **kw); skin(Wall((X, Zb - .02), -X_, 2 * X), .20, 2.02, "bare", **kw)
    for sg in (-1, 1):
        a, b = (Wall((sg * X + sg * .02, Zf), -Z_, 1.44), Wall((sg * X - sg * .02, Zb), Z_, 1.44)) if sg > 0 else (Wall((sg * X + sg * .02, Zb), Z_, 1.44), Wall((sg * X - sg * .02, Zf), -Z_, 1.44))
        for q in (a, b):
            skin(q, .20, 1.32, "bare", **kw)
        if B.LOD < 2:
            bar((sg * X, 1.35, Zb), (sg * X, 1.35, Zf), .10, .05, "tg", UP, ends=False); bar((sg * X, .20, Zb), (sg * X, .20, Zf), .07, .07, "tg", UP, ends=False)
    if B.LOD < 2:
        for y in (.20, 2.06):
            bar((-X, y, Zb), (X, y, Zb), .09, .09, "tg", Z_, ends=False)
        bar((-X - .1, H1 + .02, Zf), (X + .1, H1 + .02, Zf), .14, .07, "tg", Z_)
    p = (H1 - H0) / (Zf - Zb); run = Zf - Zb + .52; o = V3(-1.78, H1 + p * .30 + .05, Zf + .26); sl = math.hypot(1, p)
    lo = V3(1.78, H0 - .22 * p + .05, Zb - .26); slope(lo, -X_, (Z_ + UP * p) / sl, 3.56, run * sl, "corr", .02, "bare")
    if B.LOD < 2:
        for x in lod((-1.5, -.5, .5, 1.5), ()):
            bar((x, H0 - .2 * p + .02, Zb - .22), (x, H1 + .2 * p + .02, Zf + .22), .09, .05, "b1", X_)
        for z in lod((-.18, -.32, -.46), (-.32,)):
            bar((-1.40, .50, z), (1.40, .50, z), lod(.125, .42), .04, "b0", UP)
        for x in lod((-1.2, 0, 1.2), ()):
            bar((x, .06, -.2), (x, .48, -.2), .07, .07, "tg", Z_, ends=False); bar((x, .46, -.62), (x, .46, -.12), .06, .05, "tg", UP)
    q = w.p; quad(q(.35, 1.02, .022), q(1.33, 1.02, .022), q(1.33, 1.86, .022), q(.35, 1.86, .022), "bus_post")
    if B.LOD < 2:
        quad(q(2.12, 1.05, .035), q(2.66, 1.05, .035), q(2.66, 1.82, .035), q(2.12, 1.82, .035), "bus_time")
        if B.LOD == 0:
            for a, b in (((2.10, 1.03), (2.68, 1.03)), ((2.10, 1.84), (2.68, 1.84)), ((2.10, 1.03), (2.10, 1.84)), ((2.68, 1.03), (2.68, 1.84))):
                bar(q(*a, .03), q(*b, .03), .035, .03, "black", Z_)
            bin_((1.28, .07, .42), .17, .55, "green"); bar((-.3, 2.27, .1), (.3, 2.27, .1), .12, .05, "ivory", UP)
        quad((.28, 2.24, .16), (-.28, 2.24, .16), (-.28, 2.24, .04), (.28, 2.24, .04), "g_white"); quad((-.28, 2.24, .04), (-.28, 2.24, .16), (.28, 2.24, .16), (.28, 2.24, .04), "g_white") if False else None
    pole((1.48, -.3, .80), (1.48, 2.78, .80), .03, .03, 7, "galv") if B.LOD < 2 else None; z = .84
    quad((1.21, 2.62, z), (1.75, 2.62, z), (1.75, 3.22, z), (1.21, 3.22, z), "bus_flag"); quad((1.75, 2.62, z - .012), (1.21, 2.62, z - .012), (1.21, 3.22, z - .012), (1.75, 3.22, z - .012), "bus_flag"); pole((1.48, 2.7, .815), (1.48, 3.2, .815), .02, .02, 5, "galv") if B.LOD == 0 else None
    light((0, 2.15, .10), 0, .5, 8, 0xFFE3BC, 75)


def fruit_stand():
    R = B.R
    for x in (-1.42, 1.42):
        for z, h in ((-.92, 2.30), (.92, 1.98)):
            bar((x, -.3, z), (x, h, z), .085, .085, "tw1", Z_, ends=False)
    # sloping table with a boarded front
    zf, zb, yf, yb = .74, -.42, .62, .98
    w = Wall((-1.36, zf), X_, 2.72); skin(w, .10, yf, "tg" if False else "bare", step=9)
    for sg in (-1, 1):
        a = Wall((sg * 1.36, zf), -Z_, zf - zb) if sg > 0 else Wall((sg * 1.36, zb), Z_, zf - zb); skin(a, .10, yb, "bare", lines=[(yf, (yb - yf) / (zf - zb))] if sg > 0 else [(yb, -(yb - yf) / (zf - zb))], step=9)
    skin(Wall((1.36, zb), -X_, 2.72), .10, yb, "bare", step=9) if B.LOD < 2 else None; slabq([(-1.38, yf, zf + .02), (1.38, yf, zf + .02), (1.38, yb, zb), (-1.38, yb, zb)], "bare")
    if B.LOD < 2:
        bar((-1.42, yf + .03, zf + .03), (1.42, yf + .03, zf + .03), .12, .035, "tw1", Z_); bar((-1.38, .12, zf + .015), (1.38, .12, zf + .015), .10, .03, "tw1", Z_)
    a = unit(V3(0, yb - yf, zb - zf)); n = np.cross(X_, a); kinds = ("orange", "orange", "lemon", "avo", "orange", "lemon", "orange", "avo"); hp = dict(orange="heap_o", lemon="heap_l", avo="heap_a"); cw, cd, ch = .62, .54, .17
    if B.LOD == 2:
        for i in range(4):
            x = -1.32 + .66 * i; o = V3(x, yf, zf) + n * .16 + a * .04; quad(o, o + X_ * .64, o + X_ * .64 + a * 1.1, o + a * 1.1, hp[kinds[i]], part=(0, 0, 1, 1))
    else:
        for i, k in enumerate(kinds):
            x0 = -1.34 + .68 * (i % 4) + R.normal(0, .008); o = V3(x0, yf, zf) + n * .012 + a * (.05 + .58 * (i // 4)); c = lambda u, v, h: o + X_ * u * cw + a * v * cd + n * h
            for p, q, u in ((c(0, 0, ch / 2), c(1, 0, ch / 2), -a), (c(0, 0, ch / 2), c(0, 1, ch / 2), -X_), (c(1, 0, ch / 2), c(1, 1, ch / 2), X_), (c(0, 1, ch / 2 + .02), c(1, 1, ch / 2 + .02), a)):
                if (u == -a).all():
                    quad(c(0, -.012, 0), c(1, -.012, 0), c(1, -.012, ch), c(0, -.012, ch), "crate")
                    if B.LOD == 0:
                        bar(c(0, 0, ch - .006), c(1, 0, ch - .006), .02, .012, "varnish", n)
                else:
                    bar(p, q, ch, .014, "varnish" if B.LOD else "b0", u, ends=False, back=B.LOD == 0)
            quad(c(.02, .02, ch * .62), c(.98, .02, ch * .62), c(.98, .98, ch * .74), c(.02, .98, ch * .74), hp[k])
            if B.LOD == 0:
                r = dict(orange=.047, lemon=.038, avo=.044)[k]; nx, ny = int(cw / (2.15 * r)), int(cd / (2.15 * r))
                for iy in range(ny):
                    for ix in range(nx - iy % 2):
                        if R.random() < .86:
                            ball(c((ix + .5 + .5 * (iy % 2)) / nx, (iy + .5) / ny, ch * (.74 + .22 * R.random())) + X_ * R.normal(0, .004), r * R.uniform(.92, 1.06), k)
    # awning: striped cloth with a hanging edge
    p0, p1 = V3(0, 2.36, -1.0), V3(0, 1.99, 1.08); nz = lod(3, 1); nx = lod(4, 1)
    S_ = lambda u, v: p0 + (p1 - p0) * v + X_ * (3.04 * (u - .5)) - UP * (.055 * math.sin(math.pi * v) + (.03 * math.sin(math.pi * u * 4) ** 2 * v if B.LOD == 0 else 0))
    for i in range(nx):
        for j in range(nz):
            q = [S_(i / nx, (j + 1) / nz), S_((i + 1) / nx, (j + 1) / nz), S_((i + 1) / nx, j / nz), S_(i / nx, j / nz)]; pt = (0, 1 - (j + 1) / nz, 1, 1 - j / nz); pt = (0, .1, 1, 1) if False else pt; quad(*q, "awn", part=pt); quad(q[1] - UP * .012, q[0] - UP * .012, q[3] - UP * .012, q[2] - UP * .012, "awn", part=pt, flip=True)
    m = lod(12, 4, 0)
    for i in range(m):
        u0, u1 = i / m, (i + 1) / m; e0, e1 = S_(u0, 1), S_(u1, 1); d = .20 if B.LOD else .16; part = ((i % (m // nx)) / (m / nx), .1, (i % (m // nx) + 1) / (m / nx), .3); v = [e0 - UP * d, e1 - UP * d, e1, e0]; quad(*v, "awn", part=part); quad(v[1] - Z_ * .01, v[0] - Z_ * .01, v[3] - Z_ * .01, v[2] - Z_ * .01, "awn", part=part, flip=True)
        if B.LOD == 0:
            mm, (x0, y0_, x1, y1_) = reg("awn"); t0, t1 = x0 + (x1 - x0) * part[0], x0 + (x1 - x0) * part[2]; vv = y0_ + (y1_ - y0_) * .1; tr = [v[0], (v[0] + v[1]) / 2 - UP * .06, v[1]]; poly(tr, [(t0, vv), ((t0 + t1) / 2, vv), (t1, vv)], mm); poly([q - Z_ * .01 for q in tr[::-1]], [(t1, vv), ((t0 + t1) / 2, vv), (t0, vv)], mm)
    if B.LOD < 2:
        bar((-1.5, 2.32, -.96), (1.5, 2.32, -.96), .07, .05, "tw1", Z_); bar((-1.5, 1.955, .95), (1.5, 1.955, .95), .07, .05, "tw1", Z_)
    for z, s in ((.0, 1),):                                                                       # name board on the roof
        quad((-1.15, 2.30, .62), (1.15, 2.30, .62), (1.15, 2.86, .56), (-1.15, 2.86, .56), "fr_sign"); quad((1.15, 2.30, .60), (-1.15, 2.30, .60), (-1.15, 2.86, .54), (1.15, 2.86, .54), "ply", part=(0, 0, .8, .6))
        if B.LOD < 2:
            for x in (-.95, .95):
                bar((x, 2.10, .58), (x, 2.84, .555), .06, .035, "b1", Z_); bar((x, 2.26, -.2), (x, 2.70, .54), .05, .03, "b1", X_, ends=False)
    if B.LOD < 2:
        for x, pic, wd in ((-.72, "fr_p0", .56), (.70, "fr_p1", .60)):
            quad((x - wd / 2, .16, zf + .035), (x + wd / 2, .16, zf + .035), (x + wd / 2, .53, zf + .035), (x - wd / 2, .53, zf + .035), pic)
    if B.LOD == 0:                                                                                # scale, sacks, stool, bulbs
        c = V3(1.05, 0, .30); tube([(1.05, 2.1, .30), (1.05, 1.72, .30)], .005, 3, "iron"); turn((1.05, 1.60, .26), (1.05, 1.60, .34), [(0, .10), (1, .10)], 12, "ivory", cap0=True, cap1=True); [tube([(1.05, 1.5, .30), (1.05 + .15 * s, 1.30, .30 + .0)], .004, 3, "iron") for s in (-1, 1)]; turn((1.05, 1.235, .30), (1.05, 1.31, .30), [(0, .06), (.6, .14), (1, .165)], 10, "galv", cap0=True); turn((1.05, 1.305, .30), (1.05, 1.25, .30), [(0, .16), (1, .05)], 10, "galv")
        tube([(1.05, 1.50, .30), (1.05, 1.52, .30)], .03, 5, "iron"); crate((-1.28, 0, -.95), (.5, .28, .36), "b0", "orange"); crate((-.72, 0, -.92), (.5, .28, .36), "b2"); turn((.55, 0, -.72), (.55, .5, -.72), [(0, .17), (.9, .13), (.92, .17), (1, .17)], 8, "teal", cap1=True)
        turn((-1.05, 1.0, -.30), (-1.05, 1.26, -.30), [(0, .11), (.5, .12), (.85, .08), (1, .10)], 8, "paper")
        for i in range(9):
            q = V3(-1.35 + 2.7 * i / 8, 1.865 - .05 * (i % 2), .99); turn(q, q - UP * .075, [(0, .013), (.55, .030), (1, .008)], 6, "g_warm", cap1=True)
        tube([(-1.45 + 2.9 * i / 16, 1.885 - .045 * abs(math.sin(math.pi * i / 2)), .99) for i in range(17)], .005, 3, "black")
    elif B.LOD == 1:
        for i in range(5):
            q = V3(-1.35 + 2.7 * i / 4, 1.84, .99); turn(q, q - UP * .08, [(0, .02), (1, .03)], 4, "g_warm", cap1=True)
    light((0, 1.78, .9), 2, .4, 7, 0xFFC27A)


def gatepost(x, h=1.32, r=.105):
    pole((x, -.4, 0), (x, h, 0), r, r * .93, 10, "pole"); turn((x, h - .004, 0), (x, h + .05, 0), [(0, r * .93), (1, r * .3)], 10, "pole", cap1=True) if B.LOD == 0 else None


def wood_gate():
    gatepost(-1.96, 1.42); gatepost(1.96, 1.34); a, b = -1.80, 1.74; sg = -.035
    y = lambda x, h: h + sg * (x - a) / (b - a)
    for i, h in enumerate((.22, .42, .62, .84, 1.10)):
        bar((a, y(a, h), .0), (b, y(b, h), .0), lod(.105, .11, .12), .028, f"b{i % 4}", Z_, ends=B.LOD == 0)
    if B.LOD < 2:
        for x in (a + .04, b - .04):
            bar((x, y(x, .12), .03), (x, y(x, 1.20), .03), .11, .045, "b1", Z_); bar((x, y(x, .12), -.03), (x, y(x, 1.20), -.03), .11, .03, "b1", Z_) if B.LOD == 0 else None
        bar((a + .06, .18, .032), (b - .1, y(b, 1.12), .032), .10, .028, "b0", Z_, ends=False); bar((0, y(0, .14), -.03), (0, y(0, 1.17), -.03), .09, .028, "b2", Z_)
    else:
        bar((a, .18, .02), (b, 1.08, .02), .10, .02, "b0", Z_, ends=False, sides=False)
    if B.LOD == 0:
        for h in (.42, 1.10):                                                                     # strap hinges, chain, bolts
            bar((a - .10, h, .055), (a + .62, y(a + .6, h), .055), .045, .008, "iron", Z_); turn((a - .10, h - .05, .055), (a - .10, h + .05, .055), [(0, .018), (1, .018)], 6, "iron", cap1=True)
            [turn((x, y(x, h), .058), (x, y(x, h), .068), [(0, .013), (1, .009)], 6, "iron", cap1=True) for x in (a + .1, a + .33, a + .56)]
        an = np.arange(12) / 12 * 6.283; tube([(1.86 + .13 * math.cos(t), .92 + .02 * math.sin(3 * t), .13 * math.sin(t)) for t in an], .009, 4, "galv", closed=True); tube([(1.73, .92, .05), (1.72, .70, .06), (1.75, .66, .06)], .008, 4, "galv")
    if B.LOD < 2:
        block((-.36, .665, .048), (.36, .835, .054), "gate", "Z"); block((-.36, .665, .046), (.36, .835, .054), "sand", "xXyY") if B.LOD == 0 else None


def picket_fence():
    R = B.R
    for x in (-.75, .75):
        bar((x, -.3, -.045), (x, 1.0, -.045), .09, .09, "tw1", Z_, ends=B.LOD == 0)
        if B.LOD == 0:
            turn((x, .998, -.045), (x, 1.06, -.045), [(0, .075), (.3, .075), (1, .012)], 4, "tw0", cap0=True, cap1=True, phase=math.pi / 4)
    for y in (.27, .73):
        bar((-1.5, y, .0), (1.5, y, .0), .085, .035, "tw1", Z_, ends=False, sides=B.LOD < 2)
    n = lod(20, 20, 10)
    for i in range(n):
        x = -1.5 + 3 * (i + .5) / n; w = lod(.085, .088, .15); h = .955 + (R.normal(0, .007) if B.LOD < 2 else 0); t = R.normal(0, .010) if B.LOD == 0 else 0
        if B.LOD == 0 and i in (6, 15):
            h, t = (h, .045) if i == 6 else (.62, -.02)
        z = .029; p = V3(x, .055, z)
        if B.LOD == 0:
            q = p + V3(t, h - .115, 0) if h > .7 else p + V3(t, h, 0); bar(p, q, w, .019, "tw0", Z_, ends=h < .7)
            if h > .7:                                                                            # pointed head
                m, hs, fv = strip("tw0"); u = R.random(); e = X_ * w / 2; f = Z_ * .0095; tip = q + UP * .06; V = [q - e, q + e, tip]; uv = [(u, fv(0)), (u, fv(w)), (u + .008, fv(w / 2))]
                poly([v + f for v in V], uv, m); poly([v - f for v in V[::-1]], uv[::-1], m); poly([q + e + f, q + e - f, tip - f, tip + f], [(u, fv(.02)), (u, fv(.04)), (u + .01, fv(.04)), (u + .01, fv(.02))], m); poly([q - e - f, q - e + f, tip + f, tip - f], [(u, fv(.02)), (u, fv(.04)), (u + .01, fv(.04)), (u + .01, fv(.02))], m)
        elif B.LOD == 1:
            q = V3(x, h - .05, z); bar(p, q, w, .018, "tw0", Z_, ends=False); m, hs, fv = strip("tw0"); u = R.random(); V = [q - X_ * w / 2, q + X_ * w / 2, q + UP * .06]; [poly([v + Z_ * .009 * s for v in V[::s]], [(u, fv(0)), (u, fv(w)), (u + .01, fv(w / 2))][::s], m) for s in (1, -1)]
        else:
            bar((x, .06, .0), (x, .93, .0), w, .04, "tw0", Z_, ends=False, sides=False)


def letterbox(c, pic, yaw=0.0, s=1.0, flag=0, open_=False):
    """Rural mailbox: a tunnel of sheet steel with a door and a flag, door to +Z."""
    k = mark(); w, h, L_ = .105, .135, .25; n = lod(7, 4, 3); an = np.linspace(0, math.pi, n + 1); prof = [(w, 0)] + [(w * math.cos(t), h + w * math.sin(t)) for t in an] + [(-w, 0)]; m, (x0, y0, x1, y1) = reg(pic, 6); per = perimeter(np.array(prof), False)
    ring = lambda z: np.array([(x, y, z) for x, y in prof]); B.mb.next(); ue = x0 + (x1 - x0) * .16
    loft(B.mb, [ring(-L_), ring(L_)], lambda i, j: (x0 + (ue - x0) * per[j % len(prof)] / per[-1], y0 + (y1 - y0) * (.02 + .9 * i)), m, False, face=(1, 0, 0))
    for z, sg in ((L_ + .004, 1), (-L_, -1)):
        V = [(x, y, z) for x, y in prof]; uv = [(x0 + (x1 - x0) * (.5 + x / w * .46 * sg), y0 + (y1 - y0) * (.03 + .94 * y / (h + w))) for x, y in prof]; V, uv = (V, uv) if sg > 0 else (V[::-1], uv[::-1]); poly(V, uv, m)
    poly([(-w, 0, L_), (-w, 0, -L_), (w, 0, -L_), (w, 0, L_)], [(x0, y0), (x0, y1), (ue, y1), (ue, y0)], m) if B.LOD < 2 else None
    if B.LOD == 0:
        tube([(x * 1.045, y * 1.02 - .002, L_ - .012) for x, y in prof], .006, 4, "galv"); tube([(-.022, h + .055, L_ + .006), (-.022, h + .055, L_ + .03), (.022, h + .055, L_ + .03), (.022, h + .055, L_ + .006)], .004, 4, "chrome"); bar((w + .006, h - .02, .05), (w + .006, h + (.17 if flag else -.02), .05 if flag else -.10), .018, .004, "red", X_); q = (h + .15, .05) if flag else (h - .02, -.10); bar((w + .006, q[0], q[1] - .045), (w + .006, q[0], q[1] + .045), .05, .004, "red", X_)
    moved(k, c, yaw, s=s)


def mail_row():
    for x in (-.62, .60):
        bar((x, -.4, 0), (x + .01, .98, 0), .10, .10, "b3", Z_, ends=False)
        if B.LOD == 0:
            bar((x, .62, .0), (x + (.26 if x < 0 else -.26), .92, 0), .07, .045, "b2", Z_, ends=False)
    bar((-.80, .985, 0), (.80, .97, 0), .20, .05, "b0", UP); bar((-.78, .93, 0), (.78, .918, 0), .09, .07, "b2", UP) if B.LOD < 2 else None
    for i, x in enumerate((-.66, -.34, -.02, .31, .64)):
        letterbox((x, 1.012 - .006 * i * .5, .01 + B.R.normal(0, .012)), f"num{i}", B.R.normal(0, .07) if B.LOD < 2 else 0, (1.0, .92, 1.08, .95, 1.0)[i], flag=i in (1, 4))


def telescope():
    """Coin viewer: you look through the back, out along +Z."""
    turn((0, -.1, 0), (0, .10, 0), [(0, .24), (.80, .24), (.82, .20), (1, .19)], 14, "iron", cap1=True); turn((0, .10, 0), (0, 1.02, 0), [(0, .13), (.05, .125), (.12, .075), (.88, .062), (.93, .085), (1, .085)] if B.LOD < 2 else [(0, .09), (1, .06)], 12, "teal")
    bar((0, .9, 0), (0, 1.26, 0), .10, .08, "teal", Z_, ends=False) if B.LOD == 2 else None
    if B.LOD < 2:
        for x in (-.115, .115):                                                                   # yoke
            bar((x, 1.02, 0), (x, 1.30, 0), .07, .022, "teal", X_)
        bar((-.125, 1.03, 0), (.125, 1.03, 0), .09, .03, "teal", UP)
    k = mark(); n = lod(12, 8)
    for x in (-.052, .052):
        turn((x, 1.28, -.20), (x, 1.28, .27), [(0, .030), (.05, .034), (.10, .034), (.12, .055), (.30, .062), (.72, .066), (.76, .074), (.98, .078), (1, .078), (1, .066), (.97, .064)] if B.LOD == 0 else [(0, .035), (.14, .06), (1, .076)], n, "galv" if False else "ivory"); q = -np.arange(n) / n * 6.283
        m, (x0, y0, x1, y1) = reg("lens"); [poly([V3(x, 1.28, z) + V3(math.cos(t) * r * s, math.sin(t) * r, 0) for t in np.arange(lod(12, 6, 4)) / lod(12, 6, 4) * 6.283], [((x0 + x1) / 2 + .4 * (x1 - x0) * math.cos(t), (y0 + y1) / 2 + .4 * (y1 - y0) * math.sin(t)) for t in np.arange(lod(12, 6, 4)) / lod(12, 6, 4) * 6.283], m) for z, r, s in ((.262, .066, 1), (-.199, .029, -1))]
        if B.LOD == 0:
            turn((x, 1.28, -.235), (x, 1.28, -.198), [(0, .042), (.4, .036), (1, .030)], 10, "rubber")
    bar((0, 1.28, -.10), (0, 1.28, .16), .20, .105, "teal", UP)
    if B.LOD < 2:
        block((-.055, 1.335, -.11), (.055, 1.44, .02), "teal"); quad((.045, 1.345, -.112), (-.045, 1.345, -.112), (-.045, 1.43, -.112), (.045, 1.43, -.112), "tele"); bar((-.022, 1.39, .04), (.022, 1.39, .04), .02, .03, "brass", Z_) if B.LOD == 0 else None
        for x in (-.15, .15):
            rod((0, 1.24, -.12), (x * 1.2, 1.22, -.24), .010, "chrome", 5, True) if B.LOD == 0 else None
    moved(k, (0, 1.28 - 1.28 * math.cos(.06), -1.28 * math.sin(.06)), M=np.array([[1, 0, 0], [0, math.cos(.06), -math.sin(.06)], [0, math.sin(.06), math.cos(.06)]]))
    if B.LOD == 0:
        turn((-.0, .50, .0), (0, .545, 0), [(0, .083), (.2, .09), (.8, .09), (1, .083)], 12, "brass"); quad((.06, .72, -.082), (-.06, .72, -.082), (-.06, .84, -.076), (.06, .84, -.076), "tele"); [turn((.165 * math.cos(t), .10, .165 * math.sin(t)), (.165 * math.cos(t), .118, .165 * math.sin(t)), [(0, .014), (1, .010)], 6, "galv", cap1=True) for t in (.8, 2.4, 3.9, 5.5)]
        block((-.32, 0, -.62), (.32, .16, -.30), "b0", "xXzZ"); bar((-.33, .175, -.54), (.33, .175, -.54), .145, .035, "b1", UP); bar((-.33, .175, -.385), (.33, .175, -.385), .145, .035, "b0", UP)
    elif B.LOD == 1:
        block((-.33, 0, -.62), (.33, .19, -.30), "b0", "xXzZY")


# ----------------------------------------------------------------------------------------------------------- tall things
def lattice(corners, ys, half, leg, brace, legw, brw, girts=True, lean=None, both=True):
    """Tower of straight legs; half(y) = distance of the legs from the axis."""
    P_ = lambda i, y: V3(corners[i][0] * half(y), y, corners[i][1] * half(y)); n = len(corners)
    for i in range(n):
        for a, b in zip(ys[:-1], ys[1:]):
            nm = leg(a) if callable(leg) else leg; rod(P_(i, a), P_(i, b), legw, nm, lod(5, 3, 3))
    for i in range(n):
        j = (i + 1) % n; o = unit(P_(i, 0) + P_(j, 0))
        for k, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
            nm = brace(a) if callable(brace) else brace; kw = dict(ends=False, sides=False)
            bar(P_(i, a), P_(j, b), brw, .008, nm, o, **kw)
            if both:
                bar(P_(j, a) + o * .01, P_(i, b) + o * .01, brw, .008, nm, o, **kw)
            if girts and k:
                bar(P_(i, a), P_(j, a), brw * 1.1, .008, nm, o, **kw)


SQ = [(1, 1), (-1, 1), (-1, -1), (1, -1)]


def windpump():
    half = lambda y: np.interp(y, [-.4, 7.9], [1.02, .17]); lattice(SQ, lod([-.4, 1.6, 3.2, 4.6, 5.8, 6.9, 7.75], [-.4, 2.6, 5.2, 7.75], [-.4, 7.75]), half, "galv", "galv", lod(.034, .038, .06), lod(.045, .055, .07), both=B.LOD < 2)
    turn((0, 7.72, 0), (0, 8.12, 0), [(0, .19), (.12, .19), (.14, .07), (1, .06)], 8, "galv") if B.LOD < 2 else pole((0, 7.7, 0), (0, 8.3, 0), .09, .09, 4, "galv", cap=False)
    if B.LOD < 2:                                                                                 # platform, ladder, pump rod
        yp = 6.75; h = half(yp) + .24; [bar((-h, yp, z), (h, yp, z), lod(.13, .3), .03, "b2", UP) for z in lod((-h + .07, -h + .21, h - .21, h - .07), (-h + .15, h - .15))]; [bar((x, yp + .002, -h), (x, yp + .002, h), .13, .03, "b0", UP) for x in lod((-h + .07, h - .07), ())]
        rod((0, -.2, 0), (0, 7.7, 0), .014, "galv", 4); turn((0, -.3, 0), (0, .95, 0), [(0, .07), (.8, .07), (.82, .10), (1, .10)], 8, "iron", cap1=True); tube([(0, .62, 0), (0, .62, .55), (0, .48, .66)], .032, 6, "iron")
    if B.LOD == 0:
        for sx in (-.15, .15):
            rod((sx + 0, .3, -half(.3) - .03), (sx * .5, 6.7, -half(6.7) - .03), .012, "galv", 4)
        for i in range(17):
            y = .55 + i * .36; q = np.interp(y, [.3, 6.7], [.15, .075]); rod((-q, y, -half(y) - .03), (q, y, -half(y) - .03), .009, "galv", 3)
    block((-.12, 8.12, -.20), (.12, 8.46, .22), "galv") if B.LOD == 2 else turn((0, 8.10, 0), (0, 8.55, 0), [(0, .12), (.1, .16), (.7, .16), (.9, .10), (1, .03)], 9, "galv"); rod((0, 8.40, -.05), (0, 8.40, .44), .045, "iron", 7)
    # tail with the name of the ranch
    bar((0, 8.36, -.1), (0, 8.52, -1.35), .045, .03, "galv", X_) if B.LOD < 2 else None; bar((0, 8.20, -.1), (0, 8.06, -1.30), .035, .02, "galv", X_, ends=False) if B.LOD == 0 else None
    for sg in (1, -1):
        V = [(.008 * sg, 8.02, -1.15), (.008 * sg, 7.92, -2.25), (.008 * sg, 8.76, -2.35), (.008 * sg, 8.60, -1.10)]; quad(*(V if sg > 0 else [V[1], V[0], V[3], V[2]]), "vane")
    if B.LOD == 0:
        tube([(0, 8.0, -1.14), (0, 7.90, -2.27), (0, 8.78, -2.37), (0, 8.62, -1.09)], .012, 4, "galv", closed=True)


def windpump_rotor():
    n = 16; R0, R1 = .34, 1.18
    turn((0, 0, -.06), (0, 0, .07), [(0, .06), (.2, .095), (.8, .095), (1, .04)], 9, "iron", cap1=True)
    for r in lod((.52, 1.02), (.52, 1.02), ()):
        m = lod(24, 12); tube([(r * math.cos(t), r * math.sin(t), -.035) for t in np.arange(m) / m * 6.283], .009, lod(4, 3), "galv", closed=True)
    for i in range(lod(6, 6, 3)):
        t = (i + .5) / lod(6, 6, 3) * 6.283; bar((0, 0, .02), (1.02 * math.cos(t), 1.02 * math.sin(t), -.035), .022, .010, "iron", Z_, ends=False) if B.LOD < 2 else None
    n = lod(18, 18, 9)
    for i in range(n):
        t = i / n * 6.283; e = V3(math.cos(t), math.sin(t), 0); s = V3(-math.sin(t), math.cos(t), 0); m, hs, fv = strip("galv"); u = B.R.random(); w0, w1 = lod((.10, .27), (.10, .27), (.2, .54)); tw = .55; c = s * math.cos(tw) + Z_ * math.sin(tw); nn = np.cross(e, c); V = []
        k = lod(3, 2, 2)
        for r, w in ((R0, w0), (R1, w1)):
            for j in range(k):
                q = j / (k - 1) - .5; V.append(e * r + c * w * q + nn * (-.045 * w / w1 * 4 * (.25 - q * q)))
        F = [[j, j + 1, k + j + 1, k + j] for j in range(k - 1)]; uv = [(u + (0 if v < k else (R1 - R0) / REP), fv(.005 + .11 * (v % k) / (k - 1))) for v in range(2 * k)]
        for sg in (1, -1):
            B.mb.next(); G_ = [f[::sg] for f in F]; B.mb.add(np.array(V) + nn * .002 * sg * (1 if newell(np.array([V[q] for q in F[0]])) @ nn > 0 else -1), G_, [[uv[q] for q in f] for f in G_], m)


def radio_mast():
    H = 40.0; half = lambda y: np.interp(y, [-.5, 40], [1.02, .24]); an = np.array([90, 210, 330]) * math.pi / 180; tri = [(math.cos(a), math.sin(a)) for a in an]; band = lambda y: "sr" if int(max(y, 0) // 5.72) % 2 == 0 else "sw"; n = lod(27, 14, 7); ys = [-.5] + [H * (i / n) ** .96 for i in range(1, n + 1)]
    lattice(tri, ys, half, band, band, lod(.045, .05, .075), lod(.05, .06, .11), both=B.LOD < 2, girts=B.LOD < 2)
    if B.LOD < 2:
        for x, z in tri:
            block((x * 1.03 - .28, -.5, z * 1.03 - .28), (x * 1.03 + .28, .12, z * 1.03 + .28), "conc", "xXzZY")
    if B.LOD == 0:                                                                               # ladder up the middle, cables
        for x in (-.16, .16):
            rod((x, .3, -.05), (x, 39.5, -.05), .016, "galv", 3)
        [bar((-.16, y, -.05), (.16, y, -.05), .03, .012, "galv", UP, ends=False, sides=False) for y in np.arange(.6, 39.5, .9)]; tube([(.22, .2, .1), (.2, 20, .09), (.12, 39, .06)], .035, 4, "black"); block((-1.9, -.4, -1.55), (-1.0, 1.75, -.85), "green", "xXzZY")
    pole((0, 39.6, 0), (0, 42.0, 0), .035, .02, 6, "sw")
    # dishes, sector antennas, whips
    for y, a, r in lod(((14.2, .5, .62), (23.6, 2.5, .50), (24.6, -.9, .42), (31.0, .9, .38)), ((14.2, .5, .62), (23.6, 2.5, .5)), ((14.2, .5, .62),)):
        d = V3(math.sin(a), 0, math.cos(a)); p = d * (half(y) + .22) + UP * y; turn(p, p + d * .34, [(0, r * .25), (.35, r * .8), (.55, r), (1, r), (1, r * .97)] if B.LOD == 0 else [(0, r * .5), (.5, r), (1, r)], 14, "ivory"); q = p + d * .33; b = np.cross(UP, d); t = np.arange(lod(14, 8, 4)) / lod(14, 8, 4) * 6.283; m, (x0, y0, x1, y1) = reg("ivory", 8); poly([q + (b * math.cos(v) + UP * math.sin(v)) * r * .97 for v in t], [((x0 + x1) / 2 + .45 * (x1 - x0) * math.cos(v), (y0 + y1) / 2 + .45 * (y1 - y0) * math.sin(v)) for v in t], m)
        rod(p - d * .3, p + d * .05, .05, "galv", 5)
    for y in lod((36.6, 38.4), (37.5,), ()):
        for i in range(3):
            a = an[i] + .5; d = V3(math.cos(a), 0, math.sin(a)); p = d * (half(y) + .32) + UP * y; bar(p - UP * .75, p + UP * .75, .24, .10, "ivory", d); bar(p - d * .5, p, .05, .05, "galv", UP, ends=False) if B.LOD == 0 else None
    for y, z in lod(((41.6, .6), (30.2, -.7), (19.4, .7)), ((41.6, .6),), ()):
        rod((.3, y - 1.6, z * .4), (.45, y + .8, z * .6), .018, "ivory", 4)
    for y in (42.02, 27.6):
        for i in range(1 if y > 40 else 3):
            p = V3(0, y, 0) if y > 40 else V3(tri[i][0], 0, tri[i][1]) * (half(y) + .10) + UP * y; turn(p, p + UP * .34, [(0, .09), (.15, .14), (.7, .14), (1, .05)] if B.LOD < 2 else [(0, .16), (1, .12)], 7, "g_red", cap1=True)
            if B.LOD == 0:
                turn(p - UP * .08, p, [(0, .10), (1, .13)], 7, "iron", cap0=True)
    light((0, 42.2, 0), 1, .8, 10, 0xFF3020); light((0, 27.8, 0), 1, .4, 8, 0xFF3020)


def smooth_tower(p0, rs, name, n, u=0.0):
    """Round steel tower: rs = [(y, radius)], one strip of paint laid over the whole circumference."""
    n = lod(n, n // 2, 6); m, hs, fv = strip(name); an = np.arange(n) / n * 6.283; c = np.stack([np.cos(an), 0 * an, np.sin(an)], 1); B.mb.next(); loft(B.mb, [V3(*p0) + c * r + UP * y for y, r in rs], lambda i, j: (u + rs[i][0] / REP / 3, fv(.004 + (hs - .008) * (1 - abs(2 * j / n - 1)))), m, True)


HUB_Y, HUB_Z = 80.0, 4.1


def turbine():
    ys = lod([-1, .0, 20, 40, 60, 78.2], [-1, 40, 78.2], [-1, 78.2]); smooth_tower((0, 0, 0), [(y, np.interp(y, [0, 78], [2.05, 1.25])) for y in ys], "sw", 28)
    if B.LOD < 2:
        turn((0, -1, 0), (0, .28, 0), [(0, 3.0), (.9, 3.0), (1, 2.7)], 18, "conc", cap1=True); [turn((0, y, 0), (0, y + .18, 0), [(0, r), (0, r + .07), (1, r + .07), (1, r)], 24, "sw") for y, r in ((.30, 2.05), (26.0, 1.78), (52.0, 1.52))] if B.LOD == 0 else None
        w = Wall((-.5, 2.03), X_, 1.0); quad(w.p(.05, 1.2, .045), w.p(.95, 1.2, .045), w.p(.95, 3.3, .02), w.p(.05, 3.3, .02), "galv")
    if B.LOD == 0:
        for i in range(5):
            bar((-.6, 1.05 - .22 * i, 2.45 + .27 * i), (.6, 1.05 - .22 * i, 2.45 + .27 * i), .28, .04, "galv", UP)
        [rod((x, 1.05, 2.3), (x, 2.0, 2.3), .025, "galv", 4) for x in (-.6, .6)]; [tube([(x, 2.0, 2.3), (x, .95, 3.6), (x, 0, 3.6)], .025, 4, "galv") for x in (-.6, .6)]
    # nacelle: a rounded box, nose to the wind (+Z)
    st = [(-6.2, .72, -.12), (-5.9, .92, 0), (-2, 1.0, 0), (1.6, 1.0, 0), (2.7, .80, 0), (2.9, .70, 0)] if B.LOD == 0 else [(-6.2, .85, 0), (1.8, 1.0, 0), (2.9, .72, 0)] if B.LOD == 1 else [(-6.0, .9, 0), (2.8, .9, 0)]; k = lod(16, 8, 4); an = np.arange(k) / k * 6.283 + math.pi / 4; q = lambda t: np.sign(t) * np.abs(t) ** .55; m, hs, fv = strip("sw"); B.mb.next()
    loft(B.mb, [np.stack([q(np.cos(an)) * 1.75 * s, HUB_Y - .05 + dy + q(np.sin(an)) * 1.8 * s, np.full(k, z)], 1) for z, s, dy in st], lambda i, j: (.1 + st[i][0] / REP / 3, fv(.004 + .14 * (1 - abs(2 * j / k - 1)))), m, True, True, True, cap_uv=lambda p: (.3 + p[0] / REP / 3, fv(.07 + .03 * (p[1] - HUB_Y))))
    if B.LOD < 2:
        smooth_tower((0, 0, 0), [(77.9, 1.28), (78.1, 1.42), (78.5, 1.42)], "sw", 24)
    if B.LOD == 0:
        for x in (-.7, .7):
            rod((x, 81.7, -4.6), (x, 82.9, -4.6), .03, "galv", 4); block((x - .14, 82.9, -4.74), (x + .14, 82.96, -4.46), "galv")
        block((-.9, 81.6, -3.2), (.9, 82.05, -1.2), "sw", "xXzZY")
    for x in (-.7, .7):
        turn((x, 81.65 if B.LOD else 82.0, -5.3), (x, 82.45, -5.3), [(0, .20), (.7, .20), (1, .10)], 8, "g_red", cap1=True)
    light((0, 82.6, -5.3), 1, 1.0, 14, 0xFF3020)


def turbine_rotor():
    """Three blades of 36 m, seen from the front they turn clockwise."""
    turn((0, 0, -1.15), (0, 0, 1.75), [(0, 1.30), (.12, 1.45), (.45, 1.45), (.75, 1.12), (.92, .62), (1, .15)] if B.LOD < 2 else [(0, 1.4), (.5, 1.4), (1, .2)], 20, "ivory", cap0=True, cap1=True)
    m, hs, fv = strip("sw"); R_ = [1.2, 2.2, 4.0, 7.0, 10, 15, 21, 27, 32, 35, 36.4] if B.LOD == 0 else [1.2, 6.0, 12, 24, 36.4] if B.LOD == 1 else [1.2, 8, 36.4]
    ch = lambda r: np.interp(r, [1.2, 2.2, 7, 10, 20, 32, 35, 36.4], [1.5, 1.55, 3.0, 2.8, 1.95, 1.05, .75, .22]); th = lambda r: np.interp(r, [1.2, 2.2, 7, 15, 36], [1.0, .95, .34, .24, .16]); tw = lambda r: math.radians(np.interp(r, [1.2, 7, 15, 36], [20, 15, 7, 0])); k = lod(12, 6, 4); an = np.arange(k) / k * 6.283
    for b in range(3):
        a = b / 3 * 6.283 + math.pi / 2; e = V3(math.cos(a), math.sin(a), 0); s = V3(math.sin(a), -math.cos(a), 0); rings = []
        for r in R_:
            c, t, w = ch(r), th(r), tw(r); q = np.clip((r - 2) / 5, 0, 1); x = np.cos(an) * .5; y = np.sin(an) * .5 * t * lerp(1.0, (.55 + .9 * (np.cos(an) * .5 + .5) ** .7) * .75, q); x = x + .5 - lerp(.5, .70, q); d = s * math.cos(w) + Z_ * math.sin(w) * 1.0; f = np.cross(e, d); f = f if f[2] > 0 else -f; rings.append(e * r + Z_ * (.0010 * r * r) + (x * c)[:, None] * d + (y * c)[:, None] * f)
        B.mb.next(); loft(B.mb, rings, lambda i, j: (.13 * b + R_[i] / REP / 3, fv(.004 + .14 * (1 - abs(2 * j / k - 1)))), m, True, False, True, cap_uv=lambda p: (.5, fv(.05)))
        if B.LOD < 2:
            turn(e * .9, e * 1.55, [(0, .86), (1, .86)], 12, "galv")


# ----------------------------------------------------------------------------------------------------------- fire
def campfire():
    R = B.R; flat((0, .025, 0), .47, 12, "ash")
    n = 11
    for i in range(n):
        a = i / n * 6.283 + R.normal(0, .06); r = .50 + R.normal(0, .015); s = R.uniform(.8, 1.2)
        if B.LOD == 2:
            if i % 2 == 0:
                turn((r * math.cos(a), -.05, r * math.sin(a)), (r * math.cos(a), .15, r * math.sin(a)), [(0, .15), (1, .08)], 3, "rock")
            continue
        boulder((r * math.cos(a), .07 * s, r * math.sin(a)), (.27 * s, .19 * s, .19 * s), -a + math.pi / 2 + R.normal(0, .15))
    for i in range(lod(7, 5, 3)):                                                                # logs leaning together, burnt at the top
        a = i / lod(7, 5, 3) * 6.283 + .3 + R.normal(0, .12); d = V3(math.cos(a), 0, math.sin(a)); p, q = d * .34 + UP * .05, -d * .055 + UP * (.40 + .05 * R.random()); mid = lerp(p, q, .45); r = .040 + .012 * R.random(); tube([p, mid], r, 7, "varnish" if B.LOD == 0 else "char", caps=B.LOD == 0); tube([mid, q], [r * 1.01, r * .8], 7, "char", caps=B.LOD == 0)
    m = lod(9, 6, 4); an = -np.arange(m) / m * 6.283; mm, (x0, y0, x1, y1) = reg("ember"); poly([(.25 * math.cos(t) * (1 + .12 * math.sin(3 * t)), .055, .25 * math.sin(t)) for t in an], [((x0 + x1) / 2 + .5 * (x1 - x0) * math.cos(t), (y0 + y1) / 2 + .5 * (y1 - y0) * math.sin(t)) for t in an], LAMP)
    for i, (x, z, h, r) in enumerate(((.0, .02, .66, .105), (.11, .05, .44, .070), (-.10, .06, .50, .078), (.03, -.11, .40, .070), (-.06, -.08, .34, .055), (.13, -.06, .27, .050))[:lod(6, 4, 2)]):   # tongues of flame
        f0 = R.random() * 6; k = lod(7, 5, 3); st = np.array(lod((0, .16, .34, .52, .70, .86), (0, .3, .66), (0, .35))); pr = np.interp(st, [0, .16, .34, .52, .70, .86, 1], [.62, 1, .95, .68, .40, .20, 0]); sw = lambda t: V3(.055 * math.sin(5 * t + f0) * t, 0, .055 * math.cos(4 * t + f0) * t) * (h / .5); u0 = R.random() * .4; mm, (x0, y0, x1, y1) = reg("flame"); f = lambda t, j: (x0 + (x1 - x0) * (u0 + .55 * abs(2 * j / k - 1)), y0 + (y1 - y0) * t); tip = V3(x, .06 + h, z) + sw(1.0); ring = lambda t, q: V3(x, .06 + h * t, z) + sw(t) + np.stack([np.cos(np.arange(k) / k * 6.283 + 1.2 * t) * q, 0 * np.arange(k), np.sin(np.arange(k) / k * 6.283 + 1.2 * t) * q], 1) * r
        rings = [ring(t, q) for t, q in zip(st, pr)]; B.mb.next(); loft(B.mb, rings, lambda i_, j: f(st[i_], j), LAMP, True); V = np.concatenate([rings[-1], [tip]]); F = [[(j + 1) % k, j, k] for j in range(k)]; F = F if newell(V[F[0]]) @ (V[F[0][0]] - rings[-1].mean(0)) > 0 else [q[::-1] for q in F]; B.mb.add(V, F, [[f(1.0, 0) if v == k else f(st[-1], v) for v in q] for q in F], LAMP)
    light((0, .55, 0), 3, 1.0, 14, 0xFF8A3A)


# ----------------------------------------------------------------------------------------------------------- boats
class Hull:
    """Round-bilged hull, bow to +Z, waterline at y = 0."""

    def __init__(self, L, beam, fore, aft, mid, keel, transom=.72, rake=.55, full=.5):
        self.__dict__.update(L=L, b=beam / 2, fore=fore, aft=aft, mid=mid, k=keel, tr=transom, rake=rake, full=full)

    def half(self, t):
        return self.b * (lerp(self.tr, 1, math.sin(min(t / .45, 1) * math.pi / 2)) if t < .45 else max(.012, (1 - ((t - .45) / .55) ** 2.3) ** .85))

    def top(self, t):
        return self.mid + (self.fore - self.mid) * max(0, (t - .38) / .62) ** 1.8 + (self.aft - self.mid) * max(0, (.38 - t) / .38) ** 1.8

    def low(self, t):
        return -self.k * (1 - max(0, (t - .55) / .45) ** 3 * .75 - max(0, (.35 - t) / .35) ** 2 * .75)

    def z(self, t, y):
        return self.L * (t - .5) + self.rake * (y / self.fore - .5) * max(0, (t - .55) / .45) ** 2.0 - .10 * (y / self.fore) * max(0, (.1 - t) / .1)

    def at(self, t, y, sg=1, out=0.0):
        yt, yl = self.top(t), self.low(t); q = np.clip((yt - y) / (yt - yl), 0, 1); p = self.full + .75 * max(0, (t - .5) / .5) ** 1.5; return V3(sg * (self.half(t) * (1 - q ** 2.4) ** p + out), y, self.z(t, y))

    def skin(self, top, low, ts, nu=4, nl=2, wl=.07):
        for sg in (1, -1):
            for name, rows, face in ((top, lambda t: np.linspace(wl, self.top(t), nu + 1), (sg, 0, -.05)), (low, lambda t: np.linspace(self.low(t), wl, nl + 1), (sg, -.6, 0))):
                m, hs, fv = strip(name); g = [[self.at(t, y, sg) for y in rows(t)] for t in ts]; n = len(g[0]); B.mb.next(); B0 = .37 if sg > 0 else .1; loft(B.mb, g, lambda i, j: (B0 + self.L * ts[i] / REP, fv(.004 + (hs - .008) * j / (n - 1))), m, False, face=face)
        a = [self.at(0, y, 1) for y in np.linspace(self.top(0), wl, nu)]; b = [self.at(0, y, -1) for y in np.linspace(self.top(0), wl, nu)]; m, hs, fv = strip(top); V = a + b[::-1]; poly(V[::-1], [(.5 + v[0] / REP, fv(.004 + (hs - .008) * (v[1] - wl) / (self.top(0) - wl))) for v in V][::-1], m)
        a = [self.at(0, y, 1) for y in np.linspace(wl, self.low(0), 3)]; b = [self.at(0, y, -1) for y in np.linspace(wl, self.low(0), 3)]; m, hs, fv = strip(low); V = a + b[::-1]; poly(V[::-1], [(.5 + v[0] / REP, fv(.05)) for v in V][::-1], m)

    def deck(self, ts, drop, name="deck", inset=0.0):
        m, (x0, y0, x1, y1) = reg(name, 4); kx = (x1 - x0) / 3.6; ln = 1.8
        for a, b in zip(ts[:-1], ts[1:]):
            p = [self.at(t, self.top(t) - drop, 1) - X_ * min(inset, self.half(t) * .9) for t in (a, b)]; q = [v * V3(-1, 1, 1) for v in p]; u = lambda v: ((x0 + x1) / 2 + v[0] * kx, y0 + (y1 - y0) * ((v[2] - q[0][2]) / ln) * .98); poly([q[0], p[0], p[1], q[1]], [u(q[0]), u(p[0]), u(p[1]), u(q[1])], m)

    def inner(self, ts, drop, name, th=.05):
        """Inside of the bulwark and the rail on top of it."""
        m, hs, fv = strip(name)
        for sg in (1, -1):
            g = [[self.at(t, self.top(t) - q, sg, -min(th, self.half(t) * .8)) for q in (drop, 0)] for t in ts]; B.mb.next(); loft(B.mb, g, lambda i, j: (self.L * ts[i] / REP, fv(.004 + (hs - .008) * j)), m, False, face=(-sg, 0, 0))

    def line(self, ts, y, out=0.0, sg=1):
        return [self.at(t, y(t), sg, out) for t in ts]


def decal(h, t0, t1, d, hh, pic, sg):
    """Painted name that follows the side of a hull, d below the rail, readable from outside."""
    n = lod(4, 2)
    for i in range(n):
        e, g = i / n, (i + 1) / n; f = lambda q: t1 + (t0 - t1) * q if sg > 0 else t0 + (t1 - t0) * q; c = [(f(e), d), (f(g), d), (f(g), d - hh), (f(e), d - hh)]; quad(*[h.at(t, h.top(t) - v, sg, lod(.014, .03)) for t, v in c], pic, part=(e, 0, g, 1))


def cabin(x0, x1, z0, z1, y0, h, name, top, taper=.9, front=.25, glass=(), ov=.0, pic="pane", back=.0):
    """Deck house: four leaning walls with panes and a roof that is a little larger."""
    lo = [V3(x0, y0, z1), V3(x1, y0, z1), V3(x1, y0, z0), V3(x0, y0, z0)]; c = (x0 + x1) / 2; hi = [V3(c + (p[0] - c) * taper, y0 + h, p[2] + (-front if i < 2 else back)) for i, p in enumerate(lo)]; m, hs, fv = strip(name)
    for i in range(4):
        a, b, d, e = lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]; n = np.linalg.norm(b - a); u = B.R.random(); poly([a, b, d, e], [(u, fv(.01)), (u + n / REP, fv(.01)), (u + n / REP, fv(hs - .01)), (u, fv(hs - .01))], m); nn = unit(np.cross(b - a, e - a))
        for s0, s1, v0, v1 in (glass[i] if i < len(glass) else ()):
            q = lambda s, v: lerp(lerp(a, b, s), lerp(e, d, s), v) + nn * .012; quad(q(s0, v0), q(s1, v0), q(s1, v1), q(s0, v1), pic)
            if B.LOD == 0:
                for s, t in (((s0, v0), (s1, v0)), ((s0, v1), (s1, v1)), ((s0, v0), (s0, v1)), ((s1, v0), (s1, v1))):
                    bar(q(*s), q(*t), .035, .02, "varnish" if pic == "pane" else "chrome", nn, back=False, ends=False)
    t = [p + V3(math.copysign(ov, p[0] - c), 0, ov if i < 2 else -ov) for i, p in enumerate(hi)]; m, (a0, b0, a1, b1) = reg(top, 6); [poly([t[0] + UP * q, t[1] + UP * q, t[2] + UP * q, t[3] + UP * q][::s], [(a0, b0), (a1, b0), (a1, b1), (a0, b1)], m) for q, s in ((.05, 1), (0, -1))]
    for i in range(4):
        poly([t[i], t[(i + 1) % 4], t[(i + 1) % 4] + UP * .05, t[i] + UP * .05], [(a0, b0), (a1, b0), (a1, b0 + .003), (a0, b0 + .003)], m)
    return y0 + h + .05


def sail(luff0, luff1, leech0, leech1, name, camber=.10, side=1, roach=0.0, nx=5, ny=9, belly=0.0):
    """Cloth between two edges (each a line from foot to head), full of wind towards side * +X.  Returns the surface (u, v) -> point."""
    a0, a1, b0, b1 = (V3(*q) for q in (luff0, luff1, leech0, leech1)); nx, ny = lod(nx, 3, 2), lod(ny, 4, 2)

    def f(u, v):
        p, q = lerp(a0, a1, v), lerp(b0, b1, v); c = q - p; q = q + unit(c) * roach * math.sin(math.pi * v) * (np.linalg.norm(c) > .02); c = q - p; return p + c * u + X_ * side * camber * np.linalg.norm(c) * 4 * (u ** .8) * (1 - u) * (.55 + .45 * math.sin(math.pi * min(1, v + .15))) - UP * belly * 4 * u * (1 - u) * (1 - v)
    m, hs, fv = strip(name)
    for sg in (1, -1):
        for j in range(ny):
            u0 = .13 * j; B.mb.next(); V = [f(i / nx, (j + q) / ny) for q in (0, 1) for i in range(nx + 1)]; ln = np.linalg.norm(V[nx] - V[0]) / REP; F = [[i, i + 1, nx + 2 + i, nx + 1 + i][::sg] for i in range(nx)]; uv = [(u0 + ln * (v % (nx + 1)) / nx, fv(.003 + (hs - .006) * (v // (nx + 1)))) for v in range(2 * nx + 2)]; B.mb.add(np.array(V), F, [[uv[q] for q in g] for g in F], m)
    return f


def on_sail(f, u0, u1, v0, v1, pic):
    for sg in (1, -1):
        n = 3
        for i in range(n):
            a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n; q = [f(a, v0), f(b, v0), f(b, v1), f(a, v1)]; nn = unit(np.cross(q[1] - q[0], q[3] - q[0])) * sg * .018; q = [p + nn for p in q]; e, g = i / n, (i + 1) / n; q = q if sg > 0 else [q[1], q[0], q[3], q[2]]; quad(*q, pic, part=(e, 0, g, 1) if sg > 0 else (1 - g, 0, 1 - e, 1))


def rig_wire(*p, r=.007, name="chrome"):
    if B.LOD < 2:
        tube(list(p), r * lod(1, 1.5), 3, name)


def sail_a():
    h = Hull(9.0, 2.75, 1.18, .92, .84, .62, .62, .95); ts = lod(np.linspace(0, 1, 13), np.linspace(0, 1, 7), np.array([0, .4, .75, 1])); h.skin("hullw", "hullr", ts, lod(3, 2, 1), lod(2, 1, 1)); h.deck(ts, .0, "deck", .02)
    if B.LOD < 2:
        for sg in (1, -1):
            tube(h.line(ts, lambda t: h.top(t) + .02, .0, sg), .03, 5, "varnish"); tube(h.line(ts, lambda t: h.top(t) - .16, .004, sg), .018, 4, "navy") if B.LOD == 0 else None
    y = cabin(-.72, .72, -.75, 2.0, .80, .50, "sw", "ivory", .84, .42, lod(*[((), ((.08, .30, .38, .78), (.40, .62, .38, .78), (.70, .90, .40, .78)), (), ((.10, .30, .40, .78), (.38, .60, .38, .78), (.70, .92, .38, .78)))] * 2, ()), .02, "pane")
    if B.LOD < 2:                                                                                 # cockpit: a dark well with coamings, tiller, winches
        quad((-.52, .93, -.90), (.52, .93, -.90), (.52, .90, -3.0), (-.52, .90, -3.0), "dark"); [bar((sg * .58, 1.0, -.80), (sg * .52, .98, -3.1), .20, .05, "varnish", X_) for sg in (1, -1)]; bar((-.55, .98, -3.08), (.55, .98, -3.08), .18, .05, "varnish", Z_); rod((0, 1.0, -3.9), (.12, 1.18, -2.5), .022, "varnish", 5, True)
    if B.LOD == 0:
        [turn((sg * .72, .92, -1.9), (sg * .72, 1.08, -1.9), [(0, .075), (.3, .05), (.8, .06), (1, .07)], 8, "chrome", cap1=True) for sg in (1, -1)]; block((-.32, 1.33, 1.1), (.32, 1.39, 1.6), "varnish")
        for sg in (1, -1):                                                                        # pulpit, stanchions, life lines
            P0 = [h.at(t, h.top(t), sg, -.06) for t in (.06, .25, .45, .65, .84)]; [rod(p, p + UP * .58, .011, "chrome", 4) for p in P0]; rig_wire(*[p + UP * .56 for p in P0], r=.005)
        a, b = (h.at(.86, h.top(.86), s, -.05) for s in (1, -1)); c = h.at(.99, h.top(.99), 1); tube([a + UP * .58, c + V3(.10, .62, .0), c + V3(-.10, .62, 0), b + UP * .58], .013, 5, "chrome"); rod(c, c + V3(0.06, .62, 0), .012, "chrome", 4)
        turn((-.50, .95, -3.65), (-.50, .95, -3.52), [(0, .20), (1, .20)], 10, "orange", cap0=True, cap1=True)
    zm = .55; mast = V3(0, 1.25, zm); pole(mast, (0, 11.95, zm - .12), .062, .045, 7, "sw"); rod((0, 1.98, zm - .05), (.62, 1.90, zm - 3.75), .048, "sw", 6, True); f = sail((.03, 2.08, zm - .10), (.03, 11.6, zm - .20), (.60, 1.98, zm - 3.65), (.05, 11.75, zm - .36), "sail", .11, 1, .42); on_sail(f, .12, .62, .56, .72, "emblem") if B.LOD < 2 else None
    bow = h.at(.985, h.top(.985), 1) * V3(0, 1, 1) + UP * .06; hd = V3(0, 10.4, zm + .03); f = sail(lerp(bow, hd, .02), lerp(bow, hd, .97), (1.02, 1.35, zm - .62), lerp(bow, hd, .97) + V3(.01, 0, -.03), "sail", .13, 1, -.05, 5, 9); q = V3(.7, 7.0, zm)
    rig_wire(bow, hd); rig_wire((0, 11.9, zm - .12), h.at(.0, h.top(0), 1) * V3(0, 1, 1))
    for sg in (1, -1):
        s = h.at(.53, h.top(.53), sg, -.05); t = V3(sg * .58, 6.7, zm - .10); rig_wire(s, t, (0, 11.4, zm - .1)); rod((0, 6.75, zm - .06), t, .018, "sw", 4) if B.LOD < 2 else None
    for sg in (1, -1):
        z = -3.7; c = h.at(.02, .62, 1); w = .74; quad(*[V3(x, yy, -4.62 - .04 * (yy / 1.0)) for x, yy in ((w * .8, .40), (-w * .8, .40), (-w * .8, .72), (w * .8, .72))], "name_b") if sg > 0 and B.LOD < 2 else None
    turn((0, 11.95, zm - .12), (0, 12.10, zm - .12), [(0, .04), (.4, .06), (1, .03)] if B.LOD < 2 else [(0, .1), (1, .08)], 6, "g_white", cap1=True); quad((-.13, 1.02, -.772), (.13, 1.02, -.772), (.13, 1.24, -.772), (-.13, 1.24, -.772), "g_warm") if False else None
    if B.LOD < 2:
        for x, n in ((.09, "g_red"), (-.09, "g_green")):
            p = V3(x, h.top(.99) + .16, h.at(.97, 1.1)[2]); turn(p, p + UP * .10, [(0, .035), (1, .03)], 5, n, cap1=True)
    light((0, 3.0, -2.0), 1, .3, 6, 0xFFC888)


def sail_b():
    """Older wooden lugger with tanned sails."""
    h = Hull(7.0, 2.35, 1.12, .92, .74, .55, .60, .35, .46); ts = lod(np.linspace(0, 1, 11), np.linspace(0, 1, 6), np.array([0, .4, .75, 1])); h.skin("hullb", "hullr", ts, lod(3, 2, 1), lod(2, 1, 1)); h.deck(ts, .16 if B.LOD < 2 else 0, "deck", .0)
    if B.LOD < 2:
        h.inner(ts, .16, "tw1", .04)
        for sg in (1, -1):
            tube(h.line(ts, lambda t: h.top(t) + .012, -.01, sg), .038, 5, "varnish")
        quad((-.62, .60, 1.0), (.62, .60, 1.0), (.62, .60, -2.3), (-.62, .60, -2.3), "dark"); [bar((-.95, .66, z), (.95, .66, z), .24, .04, "b0", UP) for z in (.6, -.7, -1.9)]; rod((0, .98, -3.45), (.1, 1.05, -2.2), .024, "varnish", 5, True)
    cabin(-.52, .52, 1.15, 2.15, .66, .38, "tw0", "teal", .86, .15, (), .02) if B.LOD < 2 else None
    zm = .75; pole((0, .5, zm), (0, 6.6, zm - .05), .075, .055, 7, "pole"); gaff0, gaff1 = V3(.05, 5.0, zm + .55), V3(.42, 8.7, zm - 1.55); rod(gaff0, gaff1, .040, "varnish", 6, True); rod((0, 1.42, zm + .30), (.62, 1.36, zm - 3.15), .040, "varnish", 6, True)
    f = sail((.05, 1.50, zm + .34), gaff0 - UP * .06, (.60, 1.42, zm - 3.05), gaff1 - UP * .08 + Z_ * .04, "sailt", .10, 1, .10, 5, 7); fd = V3(0, 1.28, 3.42); hd = V3(0, 6.35, zm); sail(lerp(fd, hd, .02), lerp(fd, hd, .94), (.80, 1.25, zm - .15), lerp(fd, hd, .94) + V3(.01, 0, -.03), "sailt", .13, 1, -.04, 4, 6)
    rig_wire(fd, hd, name="rope"); [rig_wire(h.at(.55, h.top(.55), s, -.03), hd, name="rope") for s in (1, -1)]; rig_wire((.62, 1.36, zm - 3.0), (.1, .9, -2.9), name="rope")
    if B.LOD == 0:
        [tube([lerp(f(.02, (j + .5) / 5), f(.9, (j + .5) / 5), q) + X_ * .02 for q in (0, .5, 1)][:0] or [f(q, .22) + X_ * .02 for q in (0, .25, .5, .75, 1)], .008, 3, "rope") for j in range(1)]; [turn(h.at(t, .5, s, .09) - UP * .16, h.at(t, .5, s, .09) + UP * .16, [(0, .03), (.2, .085), (.8, .085), (1, .03)], 7, "ivory") for t, s in ((.35, 1), (.6, -1))]; crate((-.4, .60, -1.7), (.5, .26, .4), "b0"); tube([(.3 + .16 * math.cos(q * 1.1), .63 + .006 * q, -.2 + .16 * math.sin(q * 1.1)) for q in range(20)], .015, 4, "rope")
    turn((0, 6.6, zm - .05), (0, 6.76, zm - .05), [(0, .05), (.5, .065), (1, .03)] if B.LOD < 2 else [(0, .1), (1, .08)], 6, "g_warm", cap1=True)


def fishing_boat():
    h = Hull(10.0, 3.55, 2.05, 1.12, 1.02, .75, .80, 1.0, .40); ts = lod(np.linspace(0, 1, 13), np.linspace(0, 1, 7), np.array([0, .4, .75, 1])); h.skin("hullb", "hullr", ts, lod(4, 2, 1), lod(2, 1, 1), .10); dr = .42; h.deck(ts, dr if B.LOD < 2 else .1, "deck")
    if B.LOD < 2:
        h.inner(ts, dr, "tw1", .06)
        for sg in (1, -1):
            tube(h.line(ts, lambda t: h.top(t) + .01, -.02, sg), .055, 6, "tb" if B.LOD else "varnish"); tube(h.line(ts, lambda t: h.top(t) - .26, .015, sg), .04, 5, "hullw")
    # wheelhouse forward, short cabin before it
    y0 = .72; g = lod(*[(((.06, .32, .55, .88), (.37, .63, .55, .88), (.68, .94, .55, .88)), ((.10, .42, .56, .88), (.54, .90, .56, .88)), ((.10, .34, .56, .86),), ((.10, .46, .56, .88), (.58, .90, .56, .88)))] * 2, (((.06, .94, .55, .88),), ((.1, .9, .56, .88),), (), ((.1, .9, .56, .88),)))
    yr = cabin(-1.02, 1.02, .30, 2.15, y0, 2.02, "hullw", "teal", .92, .22, g, .12)
    if B.LOD < 2:
        cabin(-.80, .80, 2.10, 3.30, y0 + .35, .62, "hullw", "teal", .85, .35, (), .03); quad((.52, y0 + .05, .287), (-.12, y0 + .05, .287), (-.12, y0 + 1.75, .287), (.52, y0 + 1.75, .287), "hullr" if False else "varnish")
    pole((0, y0 + .2, .1), (0, 5.05, .05), .085, .055, 7, "varnish" if False else "tw0"); rod((0, 2.95, .0), (0, 4.35, -3.6), .045, "tw0", 6, True)
    rig_wire((0, 5.0, .05), (0, 4.35, -3.55), r=.009, name="iron"); rig_wire((0, 5.0, .05), h.at(.98, h.top(.98)) * V3(0, 1, 1), r=.010, name="iron"); [rig_wire((0, 4.7, .05), h.at(.42, h.top(.42), s, -.05), r=.009, name="iron") for s in (1, -1)]; rig_wire((0, 4.30, -3.5), (.1, 2.4, -3.5), r=.008, name="rope")
    # working deck: net drum, traps, floats, tyres as fenders
    yd = h.top(.2) - dr; c = V3(0, yd + .78, -3.05); turn(c - X_ * .85, c + X_ * .85, [(0, .56), (.05, .56), (.06, .40), (.94, .40), (.95, .56), (1, .56)] if B.LOD < 2 else [(0, .5), (1, .5)], 14, "net", cap0=True, cap1=True)
    if B.LOD < 2:
        [bar((s * .93, yd, -3.05), (s * .93, yd + .85, -3.05), .12, .08, "sr", X_) for s in (1, -1)]
        for i in range(lod(6, 2)):
            if B.LOD == 0:
                x, z, y = ((-1.0, -.95, 0), (-.25, -1.0, 0), (.5, -.92, 0), (-.95, -.98, 1), (-.22, -.94, 1), (-.98, -1.55, 0))[i]; block((x, yd + .36 * y + .01, z - .5), (x + .68, yd + .35 * (y + 1), z), "trap")
            else:
                block((-1.0, yd, -1.5), (.45, yd + .70, -.95), "trap") if i == 0 else None
    if B.LOD == 0:
        [ball((x, yd + .80 + .02 * i, z), .12, n) if False else ball((x, yy, z), .13, n, False) for i, (x, yy, z, n) in enumerate(((.85, yd + .14, -1.5, "orange"), (1.02, yd + .14, -1.78, "orange"), (.72, yd + .13, -1.80, "ivory"), (.9, yd + .32, -1.66, "orange")))]
        for t, sg in ((.28, 1), (.52, 1), (.28, -1), (.52, -1)):
            p = h.at(t, h.top(t) - .50, sg, .10); k = mark(); tyre((0, 0, 0), X_, .27, .15); moved(k, p); rig_wire(p + UP * .25 - X_ * sg * .02, h.at(t, h.top(t), sg, .0), r=.009, name="rope")
        ring = np.arange(14) / 14 * 6.283; k = mark(); tube([(.29 * math.cos(q), .29 * math.sin(q), 0) for q in ring], .055, 7, "hiviz", closed=True); moved(k, (-1.07, y0 + 1.0, 1.0), math.pi / 2)
        rod((-.62, yr, 1.5), (-.62, yr + 1.35, 1.4), .010, "ivory", 4); turn((.35, yr, 1.3), (.35, yr + .42, 1.3), [(0, .05), (.55, .05), (.6, .24), (1, .22)], 12, "ivory", cap1=True); tube([h.at(.86, h.top(.86), 1, -.06), h.at(.86, h.top(.86), 1, -.06) + UP * .5, h.at(.985, h.top(.985), 1) + V3(.05, .52, 0), h.at(.985, h.top(.985), -1) + V3(-.05, .52, 0), h.at(.86, h.top(.86), -1, -.06) + UP * .5, h.at(.86, h.top(.86), -1, -.06)], .02, 5, "galv"); turn((.62, yr - .2, .55), (.62, yr + .75, .5), [(0, .07), (.85, .07), (1, .085)], 7, "iron")
    if B.LOD < 2:
        for sg in (1, -1):                                                                        # name and number on the bow
            decal(h, .80, .955, .62, .27, "name_a", sg); decal(h, .60, .74, .62, .25, "name_c", sg)
    p = V3(0, 5.05, .05); turn(p, p + UP * .18, [(0, .05), (.4, .085), (1, .04)] if B.LOD < 2 else [(0, .13), (1, .1)], 7, "g_white", cap1=True); q = V3(0, 3.55, -.16)
    if B.LOD < 2:
        turn(q + UP * .06, q - UP * .14, [(0, .05), (.6, .15), (1, .17)], 8, "iron"); turn(q - UP * .08, q - UP * .16, [(0, .10), (.6, .12), (1, .05)], 7, "g_globe", cap1=True)
    for x, n in ((1.02, "g_red"), (-1.02, "g_green")):
        p = V3(x, yr - .28, 1.75); turn(p, p + UP * .16, [(0, .06), (1, .05)], 6, n, cap1=True) if B.LOD < 2 else None
    light((0, 3.45, -.5), 1, .6, 12, 0xFFE9C8); light((0, 5.2, .05), 1, .25, 6, 0xFFF0DC)


def buoy():
    turn((0, -.75, 0), (0, .42, 0), [(0, .35), (.30, .60), (.66, .62), (.90, .60), (1, .44)] if B.LOD < 2 else [(0, .4), (.64, .62), (1, .5)], 16, "buoy7" if False else "red", cap1=True)
    if B.LOD < 2:
        turn((0, -.14, 0), (0, .10, 0), [(0, .625), (.5, .635), (1, .628)], 16, "leaf"); turn((0, .02, 0), (0, .12, 0), [(0, .63), (0, .70), (1, .70), (1, .63)], 16, "rubber")
    half = lambda y: np.interp(y, [.4, 1.55], [.40, .15]); lattice(SQ, lod([.40, .98, 1.55], [.40, 1.55], [.40, 1.55]), half, "sr", "sr", lod(.026, .03, .05), lod(.04, .05, .09), both=False)
    for i, a in enumerate((0, 2.094, 4.189) if B.LOD < 2 else (0, 3.1416)):                       # number boards
        d = V3(math.sin(a), 0, math.cos(a)); s = np.cross(UP, d); o = d * .30 + UP * .66; t = d * .19 + UP * 1.36; quad(o - s * .21, o + s * .21, t + s * .17, t - s * .17, "buoy7"); quad(o + s * .21 - d * .01, o - s * .21 - d * .01, t - s * .17 - d * .01, t + s * .17 - d * .01, "red")
    turn((0, 1.53, 0), (0, 1.60, 0), [(0, .23), (1, .23)], 10, "sr", cap0=B.LOD == 0, cap1=True); turn((0, 1.60, 0), (0, 1.72, 0), [(0, .07), (1, .085)], 8, "iron") if B.LOD < 2 else None; turn((0, 1.72 if B.LOD < 2 else 1.6, 0), (0, 1.95, 0), [(0, .075), (.25, .10), (.75, .10), (1, .05)] if B.LOD < 2 else [(0, .11), (1, .1)], 9, "g_red", cap1=True)
    if B.LOD == 0:
        for a in (.785, 2.356, 3.927, 5.498):
            d = V3(math.sin(a), 0, math.cos(a)); tube([d * .52 + UP * .40, d * .56 + UP * .52, d * .46 + UP * .56, d * .42 + UP * .42], .018, 5, "galv"); rod(d * .19 + UP * 1.6, d * .13 + UP * 1.98, .010, "iron", 4)
        tube([(.13 * math.cos(q), 1.98, .13 * math.sin(q)) for q in np.arange(8) / 8 * 6.283], .010, 4, "iron", closed=True); k = mark(); turn((0, .80, 0), (0, 1.02, 0), [(0, .17), (.15, .15), (.6, .11), (.9, .06), (1, .02)], 10, "brass", cap1=True); [quad(*(V3(c * (.20 + .0 * q), y, s * .20) + V3(-s, 0, c) * e for e, y in ((-.08, 1.12), (.08, 1.12), (.08, 1.42), (-.08, 1.42))), "solar") for q, (c, s) in enumerate(()) ]
    light((0, 1.85, 0), 1, .4, 6, 0xFF4030)


BUILD = {f.__name__: f for f in (lamp_post, lantern, string_lights, bus_stop, fruit_stand, stone_wall, stone_wall_end, wood_gate, picket_fence, mail_row, road_work, telescope, windpump, windpump_rotor, radio_mast, turbine, turbine_rotor, campfire, sail_a, sail_b, fishing_boat, buoy)}
BUILD["billboard_a"] = lambda: billboard("a"); BUILD["billboard_b"] = lambda: billboard("b")
CREASE = dict(stone_wall=75, stone_wall_end=75, campfire=65); FAR = ("sail_a", "sail_b", "turbine", "turbine_rotor", "radio_mast")
HUBS = dict(windpump_hub=(0, 8.40, .50), turbine_hub=(0, HUB_Y, HUB_Z))


# =====================================================================================================================
def materials():
    f = lambda n: f"{DIR}/{n}"; ex = {"dk_ao": 1}; t = material("street_trim", f("trim_a.webp"), f("trim_n.jpg"), f("trim_o.jpg"), extra=ex); g = f("glow_a.webp")
    return [t, t, material("street_kit", f("kit_a.webp"), orm=f("kit_o.jpg"), extra=ex), t, material("street_night", g, shader="glow", rough=0.5, extra={"dk_night": 1, "dk_glow": 7.0}), material("street_lamp", g, shader="glow", rough=0.9, extra={"dk_glow": 6.0})]


def make(name, level, mats):
    B.LOD, B.mb, B.R, B.lights = level, MB(), rng(sum(map(ord, name)) * 7 + 5), []; BUILD[name](); o = B.mb.to_object(f"{name}_LOD{level}", mats, crease=CREASE.get(name, 50)); o["lights"] = json.dumps(B.lights); return o


def stage_wall():
    """Looks straight at the finest stone wall and keeps what it sees as the picture `wallpic` of the far levels."""
    from mathutils.bvhtree import BVHTree
    reset(); o = make("stone_wall", 0, materials()); me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); vi, li, mi = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32); me.loop_triangles.foreach_get("vertices", vi); me.loop_triangles.foreach_get("loops", li); me.loop_triangles.foreach_get("material_index", mi); uv = np.empty(len(me.loops) * 2, F32); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)[li].reshape(-1, 3, 2); V = verts_of(o).astype(float); T = vi.reshape(-1, 3); cast = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True).ray_cast
    x0, y0, w, h = KS["wallpic"]; W2, H2 = w * 2, h * 2; I = np.full((H2, W2), -1); Q = np.zeros((H2, W2, 3)); d = Vector((0, 1, 0))
    for j in range(H2):
        y = PIC[1] + (PIC[0] - PIC[1]) * (j + .5) / H2; y = min(abs(y) if y < 0 else y, .925)
        for i in range(W2):
            p, _, k, _ = cast(Vector((-1.5 + 3.0 * (i + .5) / W2, -2, y)), d)
            if k is not None:
                I[j, i] = k; Q[j, i] = p
    A, Bv, C = (V[T[I]][..., k, :] for k in range(3)); e0, e1, e2 = Bv - A, C - A, Q - A; dt = lambda a, b: (a * b).sum(-1); d00, d01, d11, d20, d21 = dt(e0, e0), dt(e0, e1), dt(e1, e1), dt(e2, e0), dt(e2, e1); de = d00 * d11 - d01 ** 2 + 1e-15; v = (d11 * d20 - d01 * d21) / de; q = (d00 * d21 - d01 * d20) / de; U = uv[I]; t = U[..., 0, :] * (1 - v - q)[..., None] + U[..., 1, :] * v[..., None] + U[..., 2, :] * q[..., None]
    tr = np.asarray(Image.open(f"{DIR}/trim_a.webp").convert("RGB"), F32) / 255; c = tr[np.clip(((1 - t[..., 1]) * S).astype(int), 0, S - 1), np.mod((t[..., 0] * S).astype(int), S)]; dep = Q[..., 1]; near = ndi.minimum_filter(dep, 31); near = ndi.gaussian_filter(near, 8); g = np.exp(-np.clip(dep - near - .012, 0, None) / .035)
    c = np.where((mi[I] == 0)[..., None], c, rgb(74, 63, 50)) * (.40 + .60 * g)[..., None]; c = c.reshape(h, 2, w, 2, 3).mean((1, 3)); K_ = np.load(f"{DIR}/kit_c.npy"); K_[y0:y0 + h, x0:x0 + w] = c; save_img(f"{DIR}/kit_a.webp", np.clip(K_, 0.10, 0.94), 86); log("wall picture taken")


def stage_mesh(names, ao=True):
    for n in names or list(BUILD):
        reset(); mats = materials(); objs = []; t = time.time(); num = []
        for level in range(3):
            o = make(n, level, mats); objs.append(o); num.append(tris(o))
            if ao:
                occlusion(o, 24, 1.2 if n not in ("fishing_boat", "sail_a", "sail_b", "bus_stop", "billboard_a", "billboard_b") else 2.0)
        v = verts_of(objs[0]); lo, hi = v.min(0), v.max(0); log(f"{n:15s} {num[0]:5d} {num[1]:5d} {num[2]:4d}  {num[1] / num[0]:.0%} {num[2] / num[0]:.1%}  x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[2]:.2f}..{hi[2]:.2f}  z {-hi[1]:.2f}..{-lo[1]:.2f}  {time.time() - t:.0f}s"); [PL.drop_unused(o) for o in objs]; bpy.data.libraries.write(f"{DIR}/{n}.blend", set(objs), fake_user=True)


def stage_build():
    reset(); mats = {m.name: m for m in materials()}; objs = []
    for n in BUILD:
        with bpy.data.libraries.load(f"{DIR}/{n}.blend") as (src, dst):
            dst.objects = sorted(src.objects)
        for o in dst.objects:
            link(o)
            for i, m in enumerate(o.data.materials):
                o.data.materials[i] = mats[m.name.split(".")[0]]
            if o.name.endswith("LOD0"):
                for k, q in enumerate(json.loads(o["lights"])):
                    e = bpy.data.objects.new(f"{n}_light{k}", None); link(e); e.location = (q[0], -q[2], q[1]); e.empty_display_size = 0.2; e["dk_lamp"] = json.dumps(q); objs.append(e)
            del o["lights"]; objs.append(o)
    for n, p in HUBS.items():
        e = link(bpy.data.objects.new(n, None)); e.location = (p[0], -p[2], p[1]); objs.append(e)
    PL.shrink(export_glb("street.glb", objs)); save_blend("street.blend")
    for e in objs:
        if e.type == "EMPTY":
            print(e.name, e.get("dk_lamp", tuple(round(q, 2) for q in (e.location[0], e.location[2], -e.location[1]))))


def stage_sheet(path, views):
    night, wb = os.environ.get("NIGHT"), os.environ.get("WB"); res = tuple(map(int, os.environ.get("RES", "500x375").split("x"))); shots = []
    for v in views:
        n, *r = v.split(":"); r += [""] * (4 - len(r)); az, el = map(float, (r[0] or "28,8").split(",")); level = int(r[1] or 0); zoom = float(r[2] or 1); aim = [float(q) for q in r[3].split(",")] if r[3] else None; reset(); objs = []
        for i, m in enumerate(n.split("+")):
            with bpy.data.libraries.load(f"{DIR}/{m}.blend") as (src, dst):
                dst.objects = [f"{m}_LOD{level}"]
            o = link(dst.objects[0]); objs.append(o); h = HUBS.get(m.replace("_rotor", "_hub")) if m.endswith("rotor") and len(n.split("+")) > 1 else None
            if h:
                o.location = (h[0], -h[2], h[1])
        bpy.context.view_layer.update(); q = np.concatenate([verts_of(o) + np.array(o.location) for o in objs]); q = q[q[:, 2] > -.2]; c = (q.min(0) + q.max(0)) / 2; rad = np.linalg.norm(q.max(0) - q.min(0)) / 2; PL.preview_materials(night); boat = objs[0].name.startswith(("sail", "fish", "buoy")); golden_hour(ground=True, sun_azimuth=float(os.environ.get("SUN", "-50")), sun_elevation=12)
        if boat:
            set_material(bpy.data.objects["dk_ground"], material("dk_sea", color=(0.03, 0.07, 0.09), rough=0.12))
        s = bpy.context.scene
        if night:
            bpy.data.objects["dk_sun"].data.energy = 0.10; bpy.data.objects["dk_sun"].data.color = (0.5, 0.65, 1.0); next(k for k in s.world.node_tree.nodes if k.type == "BACKGROUND").inputs[1].default_value = 0.03
            for o in objs:
                for k in json.loads(o["lights"]):
                    l = bpy.data.lights.new("l", "SPOT" if k[6] < 170 else "POINT"); l.energy = (400 if k[6] < 170 else 60) * k[8]; l.color = [((k[9] >> b) & 255) / 255 for b in (16, 8, 0)]; l.shadow_soft_size = 0.08; e = link(bpy.data.objects.new("l", l)); e.location = (k[0], -k[2], k[1])
                    if k[6] < 170:
                        l.spot_size = math.radians(min(178, 2 * k[6])); e.rotation_euler = Vector((k[3], -k[5], k[4])).to_track_quat("-Z", "Y").to_euler()
        camera_to(Vector((aim[0], -aim[2], aim[1])) if aim else Vector(c), rad * 3.0 / zoom, az, el, 50); s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.image_settings.file_format = "PNG"; p = f"{DIR}/_v{len(shots)}.png"; s.render.filepath = p; s.view_settings.exposure = 0.6 if night else 0.0
        if wb:
            s.render.engine = "BLENDER_WORKBENCH"; s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.color_type = "TEXTURE"; s.display.shading.show_shadows = True; s.display.shading.show_backface_culling = True
        else:
            s.cycles.samples = 16; s.cycles.use_denoising = True; s.cycles.max_bounces = 4; s.cycles.use_adaptive_sampling = True
        t0 = time.time(); bpy.ops.render.render(write_still=True); log(v, f"{time.time() - t0:.0f}s"); shots.append(Image.open(p).convert("RGB"))
    cols = max(1, 1000 // res[0]); sheet = Image.new("RGB", (cols * res[0], math.ceil(len(shots) / cols) * res[1])); [sheet.paste(im, (i % cols * res[0], i // cols * res[1])) for i, im in enumerate(shots)]; sheet.save(path); log("wrote", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("tex", "all"):
        ST.stage_tex()
    install()
    if cmd in ("tex", "all"):
        stage_wall()
    if cmd in ("mesh", "raw", "all"):
        stage_mesh(sys.argv[2:], cmd != "raw")
    if cmd in ("build", "all"):
        stage_build()
    if cmd == "sheet":
        stage_sheet(sys.argv[2], sys.argv[3:])
