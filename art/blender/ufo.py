"""ufo.glb : the mothership of the aliens, 26 m across, and its turning ring.

    tools/heavy.sh /opt/blenv/bin/python art/blender/ufo.py tex        # atlas with baked occlusion into $DK_WORK/show
    tools/heavy.sh /opt/blenv/bin/python art/blender/ufo.py build      # GLB and .blend
    ... ufo.py shape | view                                            # Workbench / Cycles contact sheets

Made like the hoverboards of hover.py: dark ceramic blades with violet light lines and split tips that glow cyan, emitters with three bent
spokes.  Six blades reach over the ring like claws.  Hull and blades repeat in half sectors of 30 degrees (mirrored), the ring in twelfths.
Frame: glTF, origin in the middle of the underside (lower rim of the emitter), nose +Z.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from show_kit import *

SIZE = 1024
HUE = dict(violet=(.25, .9375), cyan=(.25, .8125), white=(.25, .6875))                       # centres of the light bands in the glow picture
SECT = [turn_y(i * TAU / 6) @ m for i in range(6) for m in (np.eye(3), MIRROR)]
SIX = [turn_y(i * TAU / 6) for i in range(6)]; TWELVE = [turn_y(i * TAU / 12) for i in range(12)]
R_RING = 11.92


# =====================================================================================================================  shape
CLAW = curve([(4.7, 5.62), (6.6, 5.62), (8.8, 5.25), (10.6, 4.72), (12.0, 3.86), (12.78, 2.75), (12.90, 1.45)], 61)       # (radius, height) of the top of a blade
def claw_at(q):
    t = np.gradient(CLAW, axis=0); t = unit(t); s = np.asarray(q) * 60; f = lambda a, k: np.interp(s, np.arange(61), a[:, k]); return np.stack([f(CLAW, 0), f(CLAW, 1)], -1), unit(np.stack([-f(t, 1), f(t, 0)], -1))
def claw_w(q): return np.interp(q, [0, .12, .35, .62, .80, .93, 1.0], [.62, .98, 1.32, 1.52, 1.46, 1.22, .92])
def claw_slot(q): return np.interp(q, [0, .62, .70, .84, 1.0], [0, 0, .12, .30, .52])
def claw_t(q): return np.interp(q, [0, .3, .7, 1.0], [.62, .74, .56, .22])
def claw_p(q, x, h): c, n = claw_at(q); return np.stack(np.broadcast_arrays(x, c[..., 1] + n[..., 1] * h, c[..., 0] + n[..., 0] * h), -1)


def claw(k, lod):
    q = np.linspace(0, 1, (19, 8)[lod]); fr = (np.array([0, .5, .90, 1.0]), np.array([0, .9, 1.0]))[lod]; dr = np.interp(fr, [0, .9, 1], [0, -.03, -.13]); w, s, th = claw_w(q)[:, None], claw_slot(q)[:, None], claw_t(q)[:, None]; Q = q[:, None] * np.ones(len(fr)); xs = s + (w - s) * fr; lip = np.where((fr == 0) & (s > 0), -.05, 0.0); kw = dict(copies=SECT, V=q)
    k.grid(claw_p(Q, xs, dr + lip), "claw.top", "blade", U=fr, out=(0, 1, .3), one=True, **kw)
    e = np.array([0, 1.0]); Q2 = q[:, None] * np.ones(2); k.grid(claw_p(Q2, np.hstack([w, w - .10]), np.hstack([-.13 + 0 * w, -th * .72])), "claw.side", "side", out=(1, 0, 0), **kw)
    k.grid(claw_p(Q, np.stack([s[:, 0], s[:, 0] + (w - s)[:, 0] * .45, w[:, 0] - .10][:len(fr) if lod else 3], 1) if lod == 0 else np.stack([s[:, 0], s[:, 0] + (w - s)[:, 0] * .45, w[:, 0] - .10], 1), np.stack([-th[:, 0], -th[:, 0], -th[:, 0] * .72], 1)) if lod else claw_p(q[:, None] * np.ones(3), np.stack([s[:, 0], s[:, 0] + (w - s)[:, 0] * .45, w[:, 0] - .10], 1), np.stack([-th[:, 0], -th[:, 0], -th[:, 0] * .72], 1)), "claw.low", "under", U=[0, .5, 1], out=(0, -1, -.3), dens=.6, **kw)
    m = q >= .60 if lod == 0 else q >= .55; qs = q[m]; k.grid(claw_p(qs[:, None] * np.ones(2), np.repeat(claw_slot(qs)[:, None], 2, 1), np.stack([0 * qs - .05, -claw_t(qs)], 1)), "claw.slot", "side", out=(-1, 0, 0), dens=.6, copies=SECT, V=np.linspace(0, 1, len(qs)))
    a, b = claw_slot(1.0), claw_w(1.0); k.grid(claw_p(np.ones((2, 2)), np.array([[a, b - .10], [a, b]]), np.array([[-.2, -.2 * .72], [-.05, -.13]])), "claw.tip", "side", out=(0, -1, .1), copies=SECT)
    # light lines, laid 2 cm above the surface: violet inside both edges, cyan in the split
    ql = np.linspace(.05, .955, (22, 8)[lod]); x = claw_w(ql) - .24; W = .055 * (1, 1.25)[lod]; strip(k, claw_p(ql[:, None] * np.ones(2), np.stack([x - W, x + W], 1), np.full((len(ql), 2), .012)), "violet", (0, 1, .3), SECT)
    ql = np.linspace(.66, .985, (9, 4)[lod]); x = claw_slot(ql) + .015; strip(k, claw_p(ql[:, None] * np.ones(2), np.stack([x + .10, x - .01], 1), np.stack([0 * ql + .014, 0 * ql - .06], 1)), "cyan", (0, 1, .3), SECT)
    if lod == 0:                                                                                                                  # bolted plates and a chevron pad on each blade
        for i, (qa, qb, x0, x1) in enumerate(((.10, .22, .0, .52), (.47, .57, .0, .78))):
            qq = np.linspace(qa, qb, 4); k.grid(claw_p(qq[:, None] * np.ones(3), np.array([x0, x1 * .9, x1]) * np.ones((4, 1)), np.array([.07, .07, -.01]) * np.ones((4, 1))), f"claw.pad{i}", ("plate", "pad")[i], out=(0, 1, .3), copies=SECT, one=True)
            for e, sg in ((qa, -1), (qb, 1)): k.grid(claw_p(np.array([[e, e], [e, e]]), np.array([[x0, x1], [x0, x1 * .9]]), np.array([[-.02, -.02], [.07, .07]])), "claw.edge", "side", out=(0, .2, sg), copies=SECT)


def strip(k, P, hue, out, copies=(None,)):
    n = len(P); c = HUE[hue]; uv = np.stack([np.broadcast_to(np.linspace(.03, .47, n)[:, None], (n, 2)), np.broadcast_to([c[1] - .055, c[1] + .055], (n, 2))], -1); k.grid(P, None, uv=uv, out=out, copies=copies)


LOWER = [(3.02, .16), (3.22, .02), (3.55, .0), (3.72, .16), (3.80, .60), (4.12, .62), (4.22, .47), (5.3, .60), (6.58, .84), (6.66, 1.20)]
LOWER2 = [(6.66, 1.20), (7.40, 1.32), (7.48, .98), (8.6, 1.22), (9.35, 1.50), (9.74, 1.76), (9.80, 2.02), (9.50, 2.14)]
CHANNEL = [(9.50, 2.14), (9.34, 2.26), (9.34, 3.14), (9.50, 3.26)]
UPPER = [(9.50, 3.26), (9.82, 3.32), (9.88, 3.58), (9.62, 3.86), (8.7, 4.26), (7.42, 4.66), (7.34, 4.36), (6.74, 4.46)]
UPPER2 = [(6.74, 4.46), (6.66, 4.94), (5.6, 5.20), (4.5, 5.40), (4.36, 5.66), (3.4, 5.78), (.6, 5.9)]
def on(prof, r): p = np.array(prof); i = np.argsort(p[:, 0], kind="stable"); return float(np.interp(r, p[i, 0], p[i, 1]))


def hull(k, lod):
    n = (6, 3)[lod]; kw = dict(a0=0, a1=TAU / 12, copies=SECT, one=True)
    def lat(prof, key, kind, keep, **q):
        p = np.array(prof); v = perimeter(p, False); v /= v[-1]; i = np.array(keep if lod else range(len(p))); k.lathe(p[i], n, key, kind, V=v[i], **kw, **q)
    lat(LOWER, "low.in", "belly", (0, 2, 3, 6, 8, 9)); lat(LOWER2, "low.out", "belly", (0, 1, 2, 4, 5, 6, 7)); lat(CHANNEL, "channel", "trench", (0, 1, 2, 3), dens=.5); lat(UPPER, "up.out", "plate", (0, 1, 2, 3, 5, 6, 7)); lat(UPPER2, "up.in", "plate", (0, 1, 3, 4, 6))
    k.stock("st.pipe", "pipe", 4.0, .9, .8); k.stock("st.steel", "steel", 3.0, .8, .8); k.stock("st.dark", "dark", 3.0, 1.0, .8)
    pol = lambda r, y, a: A3(r * math.sin(a), y, r * math.cos(a)); arc = lambda r, y, m, a0=0.0, a1=TAU / 12: np.array([pol(r, y, a) for a in np.linspace(a0, a1, m)]); mid = [turn_y(TAU / 12) @ t for t in SIX]
    for r, y, rr, key in ((7.14, 4.52, .13, "st.pipe"), (6.90, 4.55, .09, "st.steel"), (7.18, 1.14, .13, "st.pipe"), (6.90, 1.10, .10, "st.steel"))[:: 1 if lod == 0 else 2]: k.tube(arc(r, y, (4, 3)[lod]), rr, (6, 4)[lod], key, copies=SECT, one=True, off=.3)
    if lod == 0:
        for a in (.10, .30):                                                                                                     # clamps over the pipes
            for r, y, s in ((7.02, 4.55, 1), (7.04, 1.12, -1)): k.box((0, 0, 0), (.16, .34, .52), "st.dark", mode="one", copies=[(m @ turn_y(a), m @ pol(r, y, a)) for m in SECT])
    slope = lambda p, r: math.atan2(on(p, r + .3) - on(p, r - .3), .6)
    # between two blades above: a cooling block with fins, two tanks, a light
    y = on(UPPER[3:6], 8.75); s = slope(UPPER[3:6], 8.75); M = turn_x(-s); f = lambda x, h, z: (A3(0, y, 8.75) + M @ A3(x, h, z)); at = [(m @ M, m @ A3(0, y, 8.75)) for m in mid]
    k.box((0, .16, 0), (1.6, .46, 1.3), "vent", "vent", bev=.07, sides="xXYzZ", copies=at, taper=lambda q: q * (1 - .12 * (q[1] > 0), 1, 1 - .16 * (q[1] > 0)))
    if lod == 0:
        for x in (-1.32, 1.32): k.tube([M @ A3(x, .12, -.62) , M @ A3(x, .12, -.5), M @ A3(x, .12, .5), M @ A3(x, .12, .62)], [.10, .21, .21, .10], 8, "st.steel", caps=True, copies=[(m, m @ A3(0, y, 8.75)) for m in mid]); k.box((x, .10, 0), (.50, .30, .14), "st.dark", mode="one", bev=.03, copies=at)
        for x in (-.55, .55): k.box((x, .22, 1.06), (.34, .34, .34), "st.dark", mode="one", bev=.05, copies=at)
        y2 = on(UPPER2[1:4], 5.9); s2 = slope(UPPER2[1:4], 5.9); M2 = turn_x(-s2); a2 = [(m @ M2, m @ A3(0, y2, 5.9)) for m in mid]; k.box((0, .08, 0), (1.5, .24, .7), "hatch", "hatch", bev=.05, sides="xXYzZ", copies=a2); k.tube([(-.9, .0, -.45), (-.9, .16, -.3), (-.9, .16, .3), (-.9, .0, .45)], .06, 5, "st.pipe", copies=a2 + [(m @ MIRROR, t) for m, t in a2])
    if lod == 0: k.box((0, 0, 0), (.9, .34, .9), "st.dark", mode="one", bev=.06, copies=[(m, m @ A3(0, 2.72, 9.72)) for m in SECT[::2]] + [(m, m @ A3(0, 2.72, 9.72)) for m in mid]); k.box((0, 0, 0), (.34, .20, .5), "st.steel", mode="one", copies=[(m, m @ A3(0, 2.72, 10.3)) for m in SIX + mid])
    # rim: violet line between the blades, cyan marks in the upper trench
    a0 = .13; rim = lambda r0, y0, r1, y1, m, a0=a0, a1=TAU / 12: np.stack([arc(r0, y0, m, a0, a1), arc(r1, y1, m, a0, a1)], 1)
    strip(k, rim(9.855 + .02 * lod, 3.38, 9.875 + .02 * lod, 3.51, (6, 4)[lod], (.135, 0)[lod]), "violet", (0, 0, 1), SECT); strip(k, rim(9.775 + .02 * lod, 1.84, 9.795 + .02 * lod, 1.95, (7, 4)[lod], 0), "violet", (0, 0, 1), SECT)
    if lod == 0: strip(k, rim(6.72, 4.64, 6.705, 4.72, 3, .34), "cyan", (0, 0, 1), SECT)
    # below: light lines and copper pipes that feed the emitter, a small emitter under every blade
    a = TAU / 12; low = lambda r: on(LOWER[6:9], r); rr = np.linspace(4.4, 6.45, (4, 2)[lod]); strip(k, np.stack([np.stack([0 * rr - .06, [low(r) - .012 for r in rr], rr], -1), np.stack([0 * rr + .06, [low(r) - .012 for r in rr], rr], -1)], 1), "violet", (0, -1, 0), [turn_y(TAU / 6 * i) for i in range(6)])
    if lod == 0:
        for x, e, key in ((.62, .10, "st.pipe"), (.92, .07, "st.steel")): k.tube(curve([(x, 1.16, 6.95), (x, .74, 6.62), (x * .98, low(5.6) - e * .6, 5.6), (x * .8, low(4.6) - e * .6, 4.6), (x * .7, .56, 4.0), (x * .66, .30, 3.72)], 8), e, 6, key, copies=[m @ t for m in mid for t in (np.eye(3), MIRROR)])
        for z in (4.9, 5.9): k.box((.77, low(z) - .05, z), (.62, .18, .14), "st.dark", mode="one", copies=[m @ t for m in mid for t in (np.eye(3), MIRROR)])
    r = 8.45; s = slope(LOWER2[2:5], r); M = turn_x(-s); emitter(k, .92, "pod", (14, 8)[lod], lod, [(m @ M, m @ A3(0, on(LOWER2[2:5], r) + .02, r)) for m in SIX], sink=.10)
    if lod == 0: k.box((0, -.09, 0), (.5, .22, 1.1), "st.dark", mode="one", bev=.05, copies=[(m @ turn_y(sg * .33) @ turn_x(-s), m @ turn_y(sg * .33) @ A3(0, on(LOWER2[2:5], 8.6), 8.6)) for m in SIX for sg in (-1, 1)])
    # the great emitter in the middle
    disc(k, 3.06, .74, (36, 14)[lod], (.75, .25), .245)
    a = np.linspace(0, TAU, (37, 13)[lod]); inner(k, 3.02, .16, .76, (36, 12)[lod])
    spokes(k, 3.03, .16, .46, "em", lod, [None], hub=.62)


def inner(k, r, y0, y1, n, key="em.wall", copies=(None,), dens=.5):
    """Wall of a round well seen from inside."""
    a = np.linspace(0, -TAU, n + 1); k.grid(np.stack([np.stack([r * np.sin(a), 0 * a + y, r * np.cos(a)], -1) for y in (y0, y1)]), key, "trench", dens=dens, copies=copies)


def disc(k, r, y, n, c, ruv, copies=(None,)):
    """Round light that looks down; c, ruv: its place in the glow picture."""
    a = np.arange(n) / n * TAU; V = np.vstack([[0, y, 0], np.stack([r * np.sin(a), 0 * a + y, r * np.cos(a)], 1)]); F = [[0, 1 + (i + 1) % n, 1 + i] for i in range(n)]; F = F if np.cross(V[F[0][1]] - V[0], V[F[0][2]] - V[0])[1] < 0 else [f[::-1] for f in F]; uv = np.vstack([[c[0], c[1]], np.stack([c[0] + ruv * np.sin(a), c[1] + ruv * np.cos(a)], 1)]); k0, t0 = k.M, k.t
    for cp in copies:
        if cp is not None: k.M, k.t = k0 @ cp[0], k0 @ cp[1] + t0
        k.next(); k.emit(V, F, uv, None)
    k.M, k.t = k0, t0


def spokes(k, r, y0, y1, key, lod, copies, hub):
    """Three bent spokes and a hub, the mark of the makers."""
    n = (7, 3)[lod]; t = np.linspace(0, 1, n); cps = [((np.eye(3) if c is None else c[0]) @ turn_y(i * TAU / 3 + .5), np.zeros(3) if c is None else c[1]) for c in copies for i in range(3)]
    rad = hub * .7 + (r - hub * .7) * t; ang = .85 * (1 - t) ** 1.6 * -1; w = np.interp(t, [0, .5, 1], [.20, .13, .26]) * r / 3 * 1.25; c = np.stack([rad * np.sin(ang), rad * np.cos(ang)], 1); d = unit(np.gradient(c, axis=0)); nn = np.stack([d[:, 1], -d[:, 0]], 1); L, R = c - nn * w[:, None], c + nn * w[:, None]; yy = lambda q, y: np.stack([q[:, 0], np.full(n, y), q[:, 1]], 1); b = w[:, None] * .35
    rows = np.stack([yy(L, y1), yy(L, y0 + .06 * r / 3), yy(L + nn * b, y0), yy(R - nn * b, y0), yy(R, y0 + .06 * r / 3), yy(R, y1)]); k.grid(rows, key + ".spoke", "steel2", out=(0, -1, 0), copies=cps, V=[0, .3, .4, .6, .7, 1])
    m = (16, 8)[lod]; k.lathe([(.001, y0 - .10 * r / 3), (hub * .55, y0 - .08 * r / 3), (hub * .92, y0 + .02), (hub, y0 + .10 * r / 3), (hub, y1)], m, key + ".hub", "steel2", copies=[None if c is None else c for c in copies])


def emitter(k, r, key, n, lod, copies, sink):
    prof = [(r * .80, .02), (r * .86, -.12 * r), (r * 1.0, -.14 * r), (r * 1.10, -.05 * r), (r * 1.14, sink)]; k.lathe(prof, n, key + ".rim", "steel2", copies=copies); disc(k, r * .82, .0, n, (.75, .25), .245, copies)
    if lod == 0: spokes(k, r * .82, -.10 * r, .02, key, lod, copies, hub=r * .20)


# --------------------------------------------------------------------------------------------------------------------- bridge
TZ_ = np.array([4.15, 3.75, 3.0, 1.9, .6, -.9, -2.3, -3.3, -3.9]); TH_ = np.array([.05, .50, 1.02, 1.55, 1.86, 1.80, 1.46, .95, .35]); TW_ = np.array([.12, .78, 1.40, 1.88, 2.10, 1.98, 1.62, 1.16, .55])
def tower_p(z, f):
    """Half section at z: f 0 foot .. 1 ridge.  Straight walls below, a window band that leans in, a flat roof."""
    h, w = np.interp(z, TZ_[::-1], TH_[::-1]), np.interp(z, TZ_[::-1], TW_[::-1]); x = np.interp(f, [0, .34, .42, .58, .66, .86, 1], [1.10, 1.0, .93, .76, .74, .38, 0]); y = np.interp(f, [0, .34, .42, .58, .66, .86, 1], [-.12, .40, .46, .74, .82, .97, 1.0]); return np.stack(np.broadcast_arrays(w * x, 5.62 + h * y, z), -1)


def tower(k, lod):
    z = np.linspace(4.15, -3.9, (15, 8)[lod]); f = np.array([0, .34, .42, .58, .66, .86, 1.0] if lod == 0 else [0, .38, .62, 1.0]); two = [np.eye(3), MIRROR]
    k.grid(tower_p(z[None] * np.ones((len(f), 1)), f[:, None] * np.ones(len(z))), "tower", "plate", V=f, out=(1, .5, 0), copies=two, one=True, dens=1.1)
    z = np.linspace(3.55, -1.9, 12) if lod == 0 else np.linspace(4.15, -3.9, 8)[1:6]; P = np.stack([tower_p(z, .425 + 0 * z), tower_p(z, .575 + 0 * z)] if lod == 0 else [lerp(tower_p(z, .38 + 0 * z), tower_p(z, .62 + 0 * z), q) for q in (.15, .85)]); P[..., 0] += .012; P[..., 1] += .012; u = np.linspace(.0, 2.0, len(z)) * .5; uv = np.stack([np.stack([u * .5, 0 * u + .515], -1), np.stack([u * .5, 0 * u + .605], -1)]); k.grid(P, None, uv=uv, out=(1, .5, 0), copies=two)
    # two swept fins with a light in the rear edge
    q = np.linspace(0, 1, (7, 3)[lod]); y = 6.55 + 2.35 * q; z0, z1 = -.9 - 2.9 * q ** 1.15, -3.0 - 1.95 * q ** .8; x = 1.15 + .85 * q ** 1.3; t = .15 * (1 - .55 * q); out = np.stack([np.stack([x + s * t * a, y, z0 + (z1 - z0) * e], -1) for e, a, s in ((0, .15, 1), (.18, 1, 1), (.80, 1, 1), (1, .3, 1))], 1); inn = np.stack([np.stack([x - t * a, y, z0 + (z1 - z0) * e], -1) for e, a in ((0, .15), (.18, 1), (.80, 1), (1, .3))], 1)
    k.grid(out, "fin", "blade2", out=(1, 0, 0), copies=two); k.grid(inn, "fin", "blade2", out=(-1, 0, 0), copies=two)
    k.grid(np.stack([out[-1], inn[-1]]), "fin.top", "side", out=(0, 1, 0), copies=two, dens=.6); strip(k, np.stack([out[:, 3] + (-.0, 0, -.02), inn[:, 3] + (0, 0, -.02)], 1), "cyan", (0, 0, -1), two)
    k.grid(np.stack([out[:, 3], inn[:, 3]], 1), "fin.back", "side", out=(0, 0, -1), copies=two, dens=.6); k.grid(np.stack([out[:, 0], inn[:, 0]], 1), "fin.front", "side", out=(0, .1, 1), copies=two, dens=.6)
    if lod == 0:
        for x, zz, h in ((0, -1.6, 1.5), (.35, -2.0, .9), (-.42, -1.7, .7)): k.tube([(x, 7.2, zz), (x, 7.2 + h * .6, zz), (x, 7.2 + h, zz)], [.045, .03, .012], 4, "st.steel")
        k.lathe([(.62, 7.30), (.62, 7.52), (.48, 7.62), (.001, 7.68)], 12, "dome", "plate", copies=[(np.eye(3), (0, 0, .2))]); k.box((0, 7.14, 1.7), (.7, .16, 1.1), "st.dark", mode="one", bev=.04)


# --------------------------------------------------------------------------------------------------------------------- ring
RING = [(10.62, 2.44), (11.35, 2.20), (11.86, 2.30), (11.95, 2.38), (R_RING - .06, 2.46), (R_RING - .06, 2.99), (11.95, 3.07), (11.84, 3.15), (11.3, 3.20), (10.62, 3.02), (10.62, 2.44)]


def ring(k, lod):
    p = np.array(RING); v = perimeter(p, False); v /= v[-1]; i = np.arange(len(p)) if lod == 0 else np.array([0, 1, 3, 6, 8, 9, 10]); n = (6, 3)[lod]; a1 = TAU / 12
    for key, kind, j in (("ring.low", "belly", [0, 1, 2, 3]), ("ring.face", "trench", [3, 4, 5, 6]), ("ring.up", "plate", [6, 7, 8, 9]), ("ring.in", "trench", [9, 10])):
        jj = j if lod == 0 else [q for q in j if q not in (2, 4, 5, 7)]; pp = p[jj]; vv = perimeter(p[j], False); vv = vv[[j.index(q) for q in jj]] / vv[-1]
        k.lathe(pp, n, key, kind, a0=0, a1=a1, V=vv, copies=TWELVE, one=True, dens=.5 if key == "ring.in" else 1.0, crisp=1)
    step = a1 / 6; r = R_RING - .045; hw = .40; yl, yh = 2.52, 2.93; g = np.random.default_rng(4)
    if lod == 0:
        for m, T_ in enumerate(TWELVE):
            for j in range(6):
                if j == 5: continue                                                                                              # every sixth field is a closed port
                c = T_ @ turn_y((j + .5) * step); rr = r * math.cos(step / 2) + .012; w = int(g.integers(0, 4)); u0, u1 = w * .125 + .006, (w + 1) * .125 - .006; P = np.array([[(-hw, yl, rr), (hw, yl, rr)], [(-hw, yh, rr), (hw, yh, rr)]]) @ c.T; k.grid(P, None, uv=[[(u0, .385), (u1, .385)], [(u0, .49), (u1, .49)]], out=c @ A3(0, 0, 1))
        k.box((0, 0, 0), (.13, .74, .20), "st.dark", mode="one", sides="xXYyZ", copies=[(T_ @ turn_y(j * step), T_ @ turn_y(j * step) @ A3(0, 2.725, 11.93)) for T_ in TWELVE for j in range(6)])
        k.box((0, 0, 0), (.80, .46, .14), "port", "hatch", bev=.04, sides="xXYyZ", copies=[(T_ @ turn_y(5.5 * step), T_ @ turn_y(5.5 * step) @ A3(0, 2.725, 11.86)) for T_ in TWELVE]); k.box((0, 0, 0), (.5, .16, .9), "st.dark", mode="one", bev=.04, sides="xXYzZ", copies=[(T_ @ turn_y(5.5 * step), T_ @ turn_y(5.5 * step) @ A3(0, 3.20, 11.2)) for T_ in TWELVE])
        rr = 11.10; strip(k, np.stack([[(r_ * math.sin(a), 3.198 + .0, r_ * math.cos(a)) for r_ in (rr, rr + .09)] for a in np.linspace(.04, a1 - .04, 6)]) + (0, .006, 0), "cyan", (0, 1, 0), TWELVE[::2])
    else:
        a = np.linspace(0, TAU, 37); P = np.stack([np.stack([(R_RING + .035) * np.sin(a), 0 * a + y, (R_RING + .035) * np.cos(a)], -1) for y in (yl, yh)])
        for i in range(0, 36): u = (i % 2) * .25; k.grid(P[:, i:i + 2], None, uv=[[(u, .385), (u + .25, .385)], [(u, .49), (u + .25, .49)]], out=P[0, i] * (1, 0, 1))


def model():
    k = Kit()
    for lod in (0, 1):
        k.obj(f"ufo_LOD{lod}", 40); hull(k, lod); claw(k, lod); tower(k, lod); k.obj(f"ufo_ring_LOD{lod}", 40); ring(k, lod)
    return k


# =====================================================================================================================  paint
CER, CER2, EDGE, INLAY, BONE = rgb(68, 71, 90), rgb(96, 96, 118), rgb(140, 134, 168), rgb(136, 126, 168), rgb(150, 146, 158)
STEEL, COPPER, SOOT, DUST = rgb(104, 104, 108), rgb(146, 98, 66), rgb(38, 37, 41), rgb(126, 110, 92)


def ceramic(x, base=CER, seed=0, dirt=1.0):
    n1, n2, n3 = x.noise(1.1, 1 + seed), x.noise(.22, 2 + seed), x.noise(.05, 3 + seed, 2); x.fill(base, .36); x.col *= (1 + .08 * n1 + .03 * n2)[..., None]; x.r += .07 * n1 + .05 * n2 + .03 * n3; x.h += .0011 * n1 + .0004 * n3
    d = sstep(.15, .9, n1 * .6 + x.noise(.5, 5 + seed, 4, sy=2.6) * .8) * np.clip(x.n[..., 1] * 1.2 + .25, 0, 1); x.mix(DUST, .20 * dirt * d); x.r += .20 * d * dirt


def wear(x, k=1.0, w=.05): q = sstep(w, 0, x.e + .5 * w * x.noise(.12, 77, 3)); x.mix(EDGE, .75 * k * q); x.r -= .06 * q; return q


def scars(x, k=1.0):
    q = sstep(.52, .62, x.noise(.05, 41, 2, sx=9)) + sstep(.56, .66, x.noise(.05, 43, 2, sy=9)); x.mix(EDGE, .22 * k * q); pit = sstep(.70, .78, x.noise(.09, 47, 2)); x.mix(SOOT, .4 * k * pit); x.h -= .004 * pit * k; x.r += .15 * pit


def plating(x, big, small, seed, base=CER, vary=.13, coords=None, details=1.0):
    """Hull plates in three sizes: big shells, plates inside them, and here and there a grille, a row of rivets, a port or a mark."""
    d, I, a, b, ha, hb = panels(x, big, big * .8, seed, big * .35, coords=coords); t = pick(I, seed + 1, -1, 1); x.col *= (1 + vary * t)[..., None]; x.r += .06 * pick(I, seed + 2, -1, 1); light = pick(I, seed + 3) > .80; x.mix(CER2 * 1.12, .75 * light); g = x.groove(d, .028, .022); x.mix(SOOT, .75 * g); near = sstep(.10, .03, d) * (1 - g); x.mix(EDGE, .28 * near * sstep(-.1, .6, x.noise(.25, 60))); x.h += .008 * sstep(.03, .07, d) * pick(I, seed + 5)
    d2, J, a2, b2, ha2, hb2 = panels(x, small, small * .7, seed + 9, small * .4, .8, coords=coords); J = J + 1; on_ = (pick(I, seed + 4) > .30); x.col *= (1 + .07 * on_ * pick(J, seed + 6, -1, 1))[..., None]; g2 = x.groove(np.where(on_, d2, 9), .011, .009); x.mix(SOOT, .6 * g2)
    kind = pick(J, seed + 7); ins = d2 - .07; inside = (ins > 0) & (d > .10); m = (kind < .13 * details) & inside; pit = .085; lo = np.where(ha2 > hb2, a2, b2); wv = np.abs((lo / pit) % 1 - .5); sl = sstep(.20, .30, wv) * m; x.h -= .035 * sl; x.mix(SOOT, .85 * sl); x.r += .2 * sl                                                               # cooling slots
    m = (kind > .13) & (kind < .24 * details + .02) & inside & (np.minimum(ha2, hb2) > .16); rr = np.minimum(ha2, hb2) * .55; q = np.hypot(a2, b2) - rr; k = m * sstep(.02, .0, np.abs(q) - .012); x.h -= .02 * k; x.mix(SOOT, .7 * k); k = m * sstep(.02, -.02, np.abs(np.hypot(a2, b2) - rr * .55) - .02); x.h += .012 * k; x.mix(STEEL, .5 * k); x.m += .5 * k                          # round ports
    m = (kind > .26) & (kind < .52) & on_; k = np.maximum(x.dots(a2, np.abs(b2) - hb2 + .055, .14, .016, .006), 0) * (m & (np.abs(a2) < ha2 - .04)); x.mix(EDGE, .5 * k)
    m = (kind > .90) & inside; k = m * (np.abs(((a2 + b2) / .12) % 1 - .5) < .25) * (np.abs(b2) < hb2 * .5) * (np.abs(a2) < ha2 * .8); x.mix(INLAY, .55 * k)                                                                                                # hatched marks
    m = (kind > .82) & (kind < .90) & inside; k = m * sstep(.018, .008, np.abs(np.abs(b2) - .03 - .5 * np.maximum(0, .12 - np.abs(a2))) ) * (np.abs(a2) < .20); x.mix(BONE, .8 * k)                                                                           # the makers' sign
    st = x.noise(.16, 71, 3, sy=11) * sstep(-.3, .5, x.noise(1.3, 72)); x.mix(SOOT, .20 * sstep(.2, .8, st)); return d, I


def p_blade(x):
    """Upper side of a blade: one smooth shell with a few slanted joints, a metal inlay, the paler rim outside the light line."""
    ceramic(x); w = claw_w(x.v); X_ = x.p[..., 0]; q = x.v; L = q * 11.6; lam = np.sin((X_ * .35 + L) * TAU / .13 + 4 * x.noise(1.0, 9, 2)); x.col *= (1 + .045 * lam)[..., None]; rim = w - X_
    for c in (2.05, 3.9, 6.2, 8.3, 9.9): g = x.groove(L - c - .30 * X_, .020, .02) * (rim > .34); x.mix(SOOT, .8 * g)
    x.mix(rgb(40, 40, 52), .8 * sstep(.115, .09, np.abs(rim - .24))); x.h -= .02 * sstep(.10, .085, np.abs(rim - .24)); out = sstep(.13, .10, rim); x.mix(CER2, .8 * out); inl = sstep(.016, .008, np.abs(X_ - w * .52)) * (q > .22) * (q < .62); x.mix(INLAY, .8 * inl); x.m += .7 * inl; g = x.groove(rim - .37, .010, .008) * (q > .04); x.mix(SOOT, .5 * g)
    pi = np.floor(L * .9 + .27 * X_); x.col *= (1 + .10 * np.sin(pi * 12.9))[..., None]; k = x.dots(L, rim - .43, .30, .017, .006); x.mix(EDGE, .5 * k); ch = sstep(.03, .02, np.abs(((L + .8 * X_) / .24) % 1 - .5) * .24 - .035) * (np.abs(L - 9.1) < .55) * (X_ > claw_slot(q) + .16) * (rim > .46); x.mix(BONE, .55 * ch * sstep(-.5, .3, x.noise(.2, 90)))
    burn = sstep(.86, 1.0, q + .05 * x.noise(.4, 91)); x.mix(rgb(96, 74, 104), .45 * burn); x.r -= .08 * burn; wear(x, .9, .045); scars(x)


def p_blade2(x): ceramic(x, seed=4); plating(x, 1.4, .6, 91, details=.6); wear(x, 1, .06); scars(x, .7)
def p_side(x): ceramic(x, CER * .85, 7); g = x.groove(x.t % 1.3 - .65 if x.T > 2 else x.s % 1.3 - .65, .014, .012); x.mix(SOOT, .7 * g); wear(x, 1.0, .05)
def p_under(x): ceramic(x, rgb(70, 70, 82), 8, 0); plating(x, 1.6, .55, 21, details=1.2); wear(x, .7, .05)
def polar(x, s0=9.0): r = np.hypot(x.p[..., 0], x.p[..., 2]); return np.arctan2(x.p[..., 0], x.p[..., 2]) * s0, x.t
def p_plate(x): ceramic(x, seed=11); sd = 200 + len(x.c.key) * 7; plating(x, 1.9, .62, sd); wear(x, .6, .05); scars(x)
def p_belly(x):
    ceramic(x, rgb(76, 76, 88), 14, .0); sd = 300 + len(x.c.key) * 7; plating(x, 1.7, .55, sd, details=1.35); r = np.hypot(x.p[..., 0], x.p[..., 2]); heat = np.exp(-((r - 3.6) / 1.3) ** 2); x.mix(rgb(122, 92, 88), .40 * heat * sstep(-.6, .5, x.noise(.5, 95))); x.r += .10 * sstep(.2, .8, x.noise(.6, 96)); wear(x, .6, .05); scars(x, .6)
def p_trench(x):
    x.fill(rgb(58, 57, 64), .55, .35); d, I, *_ = panels(x, .5, .35, 61, .12); x.col *= (1 + .22 * pick(I, 5, -1, 1))[..., None]; x.h += .05 * pick(I, 6) * sstep(.0, .015, d); g = x.groove(d, .012, .02); x.mix(SOOT, .8 * g); x.mix(STEEL, .5 * (pick(I, 7) > .8) * sstep(.02, .05, d)); wear(x, .5, .03)
def metal(x, base, rough, mt): n1, n2 = x.noise(.5, 1), x.noise(.03, 2, 2, sx=14); x.fill(base, rough, mt); x.col *= (1 + .10 * n1 + .06 * n2)[..., None]; x.r += .08 * n1 + .05 * n2; st = sstep(.1, .8, x.noise(.25, 4, 4)); x.mix(SOOT, .45 * st); x.m -= .4 * st * mt; x.r += .15 * st
def p_pipe(x): metal(x, COPPER, .38, .85); g = x.groove(x.s % .5 - .25, .012, .008); x.mix(SOOT, .7 * g); b = np.abs(x.s % 1.0 - .5) < .06; x.h += .012 * b; x.mix(STEEL, .8 * b)
def p_steel(x): metal(x, STEEL, .42, .8); g = x.groove(x.s % .75 - .375, .012, .008); x.mix(SOOT, .7 * g)
def p_dark(x): metal(x, rgb(62, 62, 70), .5, .4); d, I, *_ = panels(x, .7, .5, 31, .2); g = x.groove(d, .010, .010); x.mix(SOOT, .6 * g); x.mix(EDGE, .3 * sstep(.05, .015, d) * (1 - g))
def p_steel2(x): metal(x, rgb(80, 78, 92), .40, .65); g = x.groove(x.t - x.T * .5, .012, .012) * (x.S > 1.5); wear(x, .8, .04)
def p_vent(x):
    p_dark(x)
    if x.kw["side"] in "Yzx" or x.kw["side"] == "Z" or x.kw["side"] == "X": m = sstep(.10, .13, x.e) ; w = np.abs((x.s / .105) % 1 - .5); sl = sstep(.16, .26, w) * m; x.h -= .05 * sl; x.mix(SOOT, .9 * sl); x.mix(EDGE, .4 * sstep(.10, .02, w) * m)
    wear(x, .9, .05)
def p_hatch(x): ceramic(x, CER2, 21); d = x.e; g = x.groove(d - .09, .012, .012); x.mix(SOOT, .8 * g); k = x.dots(x.s, np.abs(x.t - x.T / 2) - x.T / 2 + .05, .16, .015, .005); c = np.abs(x.s - x.S / 2) + np.abs(x.t - x.T / 2) * .8; b = sstep(.02, .0, np.abs(c - .15) - .02); x.mix(BONE, .8 * b); wear(x, 1, .04)
def p_pad(x):
    x.fill(rgb(47, 46, 50), .88); L, X_ = x.v * 1.16, x.p[..., 0]; q = np.abs(((L + .45 * X_) / .155) % 1 - .5) * .155; k = sstep(.055, .035, q) * sstep(.03, .06, x.e); x.h += .022 * k; x.mix(rgb(84, 82, 88), .5 * k * sstep(-.4, .6, x.noise(.15, 3))); x.mix(DUST, .25 * sstep(0, .8, x.noise(.4, 4))); wear(x, .5, .03)


PAINT = {n[2:]: f for n, f in list(globals().items()) if n.startswith("p_")}


def glow_picture():
    """256 px: light bands (violet, cyan, white) and four rooms behind windows on the left, the bridge's window band, the emitter at the lower right."""
    n = 512; y, x = np.mgrid[0:n, 0:n] + .5; v = 1 - y / n; u = x / n; im = np.zeros((n, n, 3))
    for hue, c in (("violet", (.42, .13, 1.0)), ("cyan", (.08, .85, 1.0)), ("white", (.8, .85, 1.0))):
        t = np.abs(v - HUE[hue][1]) / .0625; m = (t < 1) & (u < .5); hot = np.clip(1 - t * 1.5, 0, 1)[..., None]; im[m] = (np.array(c) * (.55 + .45 * np.clip(1.3 - t, 0, 1))[..., None] + (1 - np.array(c)) * hot * .30)[m]
    m = (v > .5) & (v < .62) & (u < .5); q = u * 2; w = np.abs((q * 9) % 1 - .5); g = np.clip((v - .5) / .12, 0, 1); im[m] = ((np.array([.10, .62, .78]) * (.18 + .5 * g)[..., None]) * (w < .44)[..., None] + .02)[m]
    r = np.random.default_rng(3)
    for i in range(4):                                                                                        # rooms: a lamp line under the ceiling, a wall with panels, somebody at the window
        a = (u - i * .125) / .125; b = (v - .375) / .125; m = (a >= 0) & (a < 1) & (b >= 0) & (b < 1); c = np.array([(.62, .42, 1.0), (.25, .80, 1.0), (.72, .52, 1.0), (.42, .36, .9)][i]); z = (.16 + .30 * b)[..., None] * c * (1 - .25 * ((a * (3 + i)) % 1 < .08))[..., None]; z = z + np.exp(-((b - .84) / .05) ** 2)[..., None] * np.array([.8, .9, 1.0]) * .8 * ((a * 3) % 1 < .85)[..., None]
        for _ in range((1, 2, 0, 1)[i]): cx = r.uniform(.2, .8); s = r.uniform(.8, 1.1); body = (np.abs(a - cx) < .10 * s * (1 - .3 * np.clip(b / .4, 0, 1))) & (b < .36 * s); head = ((a - cx) / (.085 * s)) ** 2 + ((b - .50 * s) / (.15 * s)) ** 2 < 1; z = np.where((body | head)[..., None], z * .10, z)
        z = z * np.where((a < .045) | (a > .955), .04, 1)[..., None]; im[m] = z[m] * .50
    cx, cy = .75 * n, .75 * n; dx, dy = x - cx, y - cy; rr = np.hypot(dx, dy) / (.245 * n); th = np.arctan2(dy, dx); sw = .5 + .5 * np.sin(th * 9 + rr * 11); sw2 = .5 + .5 * np.sin(th * 23 - rr * 17); e = np.array([.40, .13, 1.0]) * np.clip(.30 + .55 * rr ** 1.4 + .30 * sw * rr + .12 * sw2, .12, 1)[..., None]; e += np.array([.25, .55, .35]) * np.exp(-((rr - .86) / .07) ** 2)[..., None] + np.array([.35, .6, .3]) * np.exp(-(rr / .24) ** 2)[..., None]; q = (u > .5) & (v < .5); im[q] = e[q]; im = im.reshape(256, 2, 256, 2, 3).mean((1, 3)); return save_img(cache_("ufo_glow.webp"), np.clip(im, 0, 1), 90)


def stage_tex(ao="1"):
    reset(); k = model(); k.pack("kit", SIZE, pad=3); f = cache_(f"ufo_ao_{SIZE}.npy")
    if ao == "1": golden_hour(ground=False); np.save(f, k.bake_ao("kit", ["ufo_LOD0", "ufo_ring_LOD0"], min(1024, SIZE), dist=2.2, samples=24))
    g = k.paint("kit", PAINT, 5, np.load(f)); g["col"] = mixc(g["col"], SOOT, .35 * sstep(.75, .25, g["ao"])); k.save("ufo", g); glow_picture()


def assemble(tex=True):
    reset(); k = model(); k.pack("kit", SIZE, pad=3); p = [cache_("ufo_" + e) for e in ("a.webp", "n.jpg", "o.jpg")]; m = {"kit": material("ufo_hull", *(p if tex else (None,) * 3)), "glow": glow_material("ufo_glow", cache_("ufo_glow.webp") if tex or os.path.exists(cache_("ufo_glow.webp")) else glow_picture(), 7)}; o = [k.build(n, m) for n in k.models]
    for q in o: v = verts_of(q); log(q.name, tris(q), "tris", v.min(0).round(2), v.max(0).round(2))
    return o


def stage_build(): o = assemble(); export_glb("ufo.glb", o); save_blend("ufo.blend")


VIEWS = {"side": ((26, 9, 30), (0, 3.2, 0), 40), "low": ((16, -11, 20), (0, 2.6, 0), 34), "ride": ((3, -17, 30), (0, 2.5, 0), 30), "top": ((-14, 22, 26), (0, 3, 0), 38), "near": ((9, 7.5, 15.5), (3, 3.8, 8), 40), "sun": ((-20, 5.5, 23), (0, 3.4, 0), 40), "belly": ((7, -7, 9), (0, 1, 2), 28)}


def stage_shape(lod="0"):
    o = assemble(False); s = []
    for q in o: q.hide_render = not q.name.endswith("LOD" + lod); [setattr(m, "diffuse_color", (.45, .46, .55, 1) if m.name == "ufo_hull" else (.6, .3, 1, 1)) for m in q.data.materials]
    bpy.context.scene.display.shading.show_shadows = True
    for n in ("side", "low", "top", "near"): wb(cache_(f"_u_{n}.png"), *VIEWS[n], (500, 380)); s.append(cache_(f"_u_{n}.png"))
    contact(s, cache_("ufo_shape.png"), 2)


def wb(path, cam, look, lens, res):
    d = bpy.context.scene.display.shading; shot(path, cam, look, lens, res, engine="BLENDER_WORKBENCH")


def stage_view(names="side+low+top+near", lod="0", az="-50"):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(BLEND, "ufo.blend")); light(sun_az=float(az)); s = []; lit(4); bpy.context.scene.render.threads_mode = "FIXED"; bpy.context.scene.render.threads = THREADS
    for q in bpy.data.objects:
        if "_LOD" in q.name: q.hide_render = not q.name.endswith("LOD" + lod)
    for n in names.split("+"): f = cache_(f"_u_{n}.png"); shot(f, *VIEWS[n], res=(640, 460), samples=16); s.append(f)
    contact(s, cache_(f"ufo_view{lod}.png"), 2)


if __name__ == "__main__":
    for st in sys.argv[1].split(","): a = st.split(":"); globals()["stage_" + a[0]](*a[1:])
