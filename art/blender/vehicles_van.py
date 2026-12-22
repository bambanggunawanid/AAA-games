"""1970s rear engine camper van: one-box body, round lamps in moulded nacelles, spare wheel on the nose, pop-top, curtains."""
from vehicles_tex import *

AX_F, AX_R = -1.28, 1.12
HUB, WR = .322, .327
G2 = .0052
BELT = 1.105                                      # pressed line round the whole body, border of the two colours
GUT = 1.762                                       # rain gutter
LX, LZ, LR = .605, .800, .100                     # headlamp
SPZ = .846                                        # centre of the spare wheel on the nose
SEAM = -.800                                      # hidden joint of nose and flank below the driver's door

yfr = Spl((.20, -2.150), (.45, -2.232), (.75, -2.262), (1.02, -2.240), (1.20, -2.182), (1.45, -2.052), (1.70, -1.895), (1.92, -1.700))      # front face, y over z
yre = Spl((.20, 2.140), (.50, 2.195), (.90, 2.208), (1.20, 2.180), (1.50, 2.108), (1.75, 2.015), (1.92, 1.930))                             # rear face
wv = Spl((-2.2, .800), (-1.6, .838), (-.6, .858), (.6, .862), (1.5, .852), (2.2, .826))                                                    # half width over y
xz = Spl((.20, -.036), (.45, -.008), (.72, .000), (1.0, -.007), (1.12, -.016), (1.40, -.056), (1.72, -.116), (1.95, -.180))                 # section over z
zrf = Spl((-1.9, 1.862), (-1.3, 1.915), (-.3, 1.940), (1.0, 1.936), (2.1, 1.872))                                                          # roof over y
ARCH_F = superarc((AX_F, HUB), .378, .372, 2.12, -40, 220, 140)
ARCH_R = superarc((AX_R, HUB), .378, .352, 2.12, -40, 220, 140)


def _arch_d(y, z):
    a = (np.abs((y - AX_F) / .378) ** 2.12 + np.abs((z - HUB) / .372) ** 2.12) ** (1 / 2.12); b = (np.abs((y - AX_R) / .378) ** 2.12 + np.abs((z - HUB) / .352) ** 2.12) ** (1 / 2.12)
    return np.minimum((a - 1) * .375, (b - 1) * .364)


def _body(p, lip=True, lamp=True):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; st = .0095 * sstep(BELT + .009, BELT - .009, z)
    s = x - (wv(y) + xz(z) + st)
    if lip:
        s = s - .0070 * (1 - sstep(.012, .034, _arch_d(y, z)))
    f = (yfr(z) - st + .235 * (x / .8) ** 2.2 - y) * .93; r = y - (yre(z) + st - .070 * (x / .8) ** 2); t = z - (zrf(y) - .085 * (x / .7) ** 2)
    a = rmax(s, f, .16); a = rmax(a, r, .10); a = rmax(a, t, .13); a = rmax(a, .262 - z, .03)
    if lamp:
        n = rmax(np.hypot(x - LX, z - LZ) - .128, (-2.196 - .10 * (z - LZ)) - y, .022); a = np.where(y < -1.8, rmin(a, n, .055), a)
    return a


BODY, BODY0 = Field(_body), Field(lambda p: _body(p, False))
SIDE, TOP, FACE = View((1, 0, 0)), View((0, 0, 1)), View((.60, -1, 0), (1, 0, 0))              # level views: flow lines follow the pressed line
QUART, REAR = View((1, .62, 0)), View((0, 1, 0), (-1, 0, 0))

# ------------------------------------------------------------------------------------------------ cut lines, side view (y, z)
_a = arcpts((AX_F, HUB), (.424, .418), 146, 14.0, 40)
DOOR = rpoly(np.vstack([[(-.700, .395)], [(-.700, 1.95), (-1.30, 1.95), (-1.735, 1.180), (-1.755, .840)], _a, [(-.862, .395)]]), [.035, 0, 0, .10, .05] + [0] * 40 + [.02])
W_D = rpoly([(-1.612, 1.172), (-.792, 1.172), (-.792, 1.668), (-1.348, 1.668)], [.040, .055, .055, .060])
W_2 = rpoly([(-.598, 1.172), (.424, 1.172), (.424, 1.668), (-.598, 1.668)], .060)
W_3 = rpoly([(.560, 1.172), (1.622, 1.172), (1.574, 1.668), (.560, 1.668)], [.06, .075, .075, .06])
# front (x, z) and rear (x, z)
WS = rpoly([(-.724, 1.176), (.724, 1.176), (.655, 1.668), (-.655, 1.668)], [.10, .10, .11, .11]); WS = np.stack([WS[:, 0], WS[:, 1] - .016 * (WS[:, 0] / .7) ** 2], 1)
RW = rpoly([(-.545, 1.205), (.545, 1.205), (.520, 1.628), (-.520, 1.628)], .080)
TAIL = rpoly([(.672, .790), (.776, .790), (.776, 1.020), (.672, 1.020)], .034)
LAMP = arcpts((LX, LZ), LR, 0, 360, 73)[:-1]
RX = .640                                         # half width of the tail door


def close(A):
    return dense(np.vstack([A, [(A[-1, 0], -.3), (A[0, 0], -.3)]]), .01)


def side(L):
    return BODY.on("+x", L)


def ring(z, a0, a1, n=240):
    """Horizontal cut; 90 degrees is straight ahead, 0 sideways, -90 backwards."""
    return BODY.polar((0, 0, z), X, -Y, a0, a1, n)


def crease(ok, a0=93, a1=-93):
    """Thin closed loop that brackets the pressed line, used as support edges.  ok: which points of the ring belong to it."""
    lo, hi = ring(BELT - .0105, a0, a1, 900), ring(BELT + .0105, a0, a1, 900); return np.vstack([lo[ok(lo)], hi[ok(hi)][::-1]])


def ccw_from(P, d):
    c = P.mean(0); a = np.cross(P - c, np.roll(P, -1, 0) - c).sum(0); return P if a @ np.asarray(d, float) > 0 else P[::-1]


def body_paint(car):
    q = car.q; gr = 0 if q.roll else G2; kw = dict(q=q, grow=gr, Fg=BODY0, dbg="body"); af, ar = side(close(ARCH_F)), side(close(ARCH_R)); rg = (.0130, .0230, .0350) if q.lod == 0 else ()
    rf, rr = [side(offset2(close(ARCH_F), d)) for d in rg], [side(offset2(close(ARCH_R), d)) for d in rg]; din, dout = side(offset2(DOOR, -G2)), side(offset2(DOOR, G2)); gut = ring(GUT, 90, -90, 700); out = {}
    g = gut[(gut[:, 1] > -1.95) & (gut[:, 1] < -.5)]; ys = np.linspace(-.5, -1.95, 30); lo = side(np.stack([ys, np.full(30, .300)], 1)); under = dense(np.vstack([g, side(np.stack([np.full(12, -.5), np.linspace(1.70, .33, 12)], 1)), lo, side(np.stack([np.full(12, -1.95), np.linspace(.33, 1.60, 12)], 1))]), .02)
    out["door"] = panel(BODY, SIDE, [din, under], cut=[side(W_D)], guides=[crease(lambda p: (p[:, 1] > -1.93) & (p[:, 1] < -.5))] if q.lod == 0 else [], bare_k=(1,), bare_c=(0,), **kw)
    # nose: from the centre line to the door edge in one piece
    cl = BODY.polar((0, -1.5, 1.0), -Y, Z, -62, 82, 260); cl = cl[(cl[:, 2] > .305) & (cl[:, 2] < GUT)]; g = gut[gut[:, 1] < SEAM]; dn = side(np.stack([np.full(40, SEAM), np.linspace(1.75, .31, 40)], 1)); b = ring(.300, 0, 90, 700); b = b[b[:, 1] < SEAM]
    f = lambda L: BODY.on("-y", L); rings = [f(arcpts((LX, LZ), r, 0, 360, 73)[:-1]) for r in {0: (.108, .118, .1262, .1325, .143, .162, .190), 1: (.112, .1275, .150, .190), 2: (.128,)}[q.lod]]; nose = dense(np.vstack([cl, g, dn, b]), .02)
    out["nose"] = panel(BODY, FACE, [nose], cut=[af, dout, f(WS), f(LAMP)], guides=rf + rings + ([crease(lambda p: p[:, 1] < -.6)] if q.lod == 0 else []), fit=False, fine_c=(0, 3), bare_c=(2, 3), open_at=lambda m: (m[:, 0] < 1e-3) | (m[:, 2] < .305) | (m[:, 2] > GUT - .004) | (np.abs(m[:, 1] - SEAM) < .002), **kw)
    # flank with the rear corner
    b = ring(.300, 0, -90, 500); b = b[(b[:, 1] < 2.6) & (b[:, 0] > RX + G2)]; b = np.vstack([side(np.stack([np.linspace(SEAM, b[0, 1] - .02, 40), np.full(40, .300)], 1)), b]); zz = np.linspace(.31, 1.75, 60); up = BODY.on("+y", np.stack([np.full(60, RX + G2), zz], 1))
    g = gut[(gut[:, 1] > SEAM) & (gut[:, 0] > RX + G2)][::-1]; g = g[(g[:, 1] > 0) | (g[:, 0] > .3)]; dn = side(np.stack([np.full(40, SEAM), np.linspace(1.755, .31, 40)], 1))
    out["flank"] = panel(BODY, QUART, [dense(np.vstack([b, up, g, dn]), .02)], cut=[ar, dout, side(W_2), side(W_3), BODY.on("+y", TAIL)], guides=rr + ([crease(lambda p: (p[:, 1] > -.95) & ((p[:, 0] > .52) | (p[:, 1] < 1)))] if q.lod == 0 else []), fit=False, fine_c=(0,), bare_c=(2, 3, 4), open_at=lambda m: (m[:, 2] < .305) | (m[:, 2] > GUT - .004) | (np.abs(m[:, 1] - SEAM) < .002), **kw)
    for k, (z, w) in out.items():
        car.add(z[0], "paint", "paint", k); car.add(w, "trim", "gap", sw("gap"))
    # tail door, engine lid, lower rear panel
    e = lambda z0, z1, r: BODY.on("+y", rpoly([(-RX + G2, z0), (RX - G2, z0), (RX - G2, z1), (-RX + G2, z1)], r))
    gr_ = ring(GUT, -45, -135, 500); gr_ = gr_[np.abs(gr_[:, 0]) < RX - G2]; zz = np.linspace(1.080, 1.755, 40); r_ = BODY.on("+y", np.stack([np.full(40, RX - G2), zz], 1)); xs = np.linspace(-RX + G2, RX - G2, 40); lowr = BODY.on("+y", np.stack([xs, np.full(40, 1.080)], 1)); gr_ = gr_ if gr_[0, 0] > 0 else gr_[::-1]
    hatch = dense(np.vstack([lowr[1:-1], r_, gr_, (r_ * (-1, 1, 1))[::-1]]), .02)
    for nm, L, c in (("hatch", hatch, [BODY.on("+y", RW)]), ("lid", e(.600, 1.080 - 2 * G2, .02), []), ("rearlow", e(.300, .600 - 2 * G2, .004), [])):
        z, w = panel(BODY, REAR, [L], cut=c, guides=[crease(lambda p: (p[:, 1] > 1) & (np.abs(p[:, 0]) < .70), -40, -140)] if q.lod == 0 and nm == "hatch" else [], bare_c="all", open_at=lambda m: (m[:, 2] < .305) | (m[:, 2] > GUT - .004), **kw); car.add(z[0], "paint", "paint", nm, False, dens=.7); car.add(w, "trim", "gap", sw("gap"), False)
    # roof inside the gutter
    z, w = panel(BODY, TOP, [dense(np.vstack([gut, (gut * (-1, 1, 1))[::-1][1:-1]]), .02)], fit=False, bare_k="all", ang=q.ang * 1.3, **kw); car.add(z[0], "paint", "paint", "roof", False, dens=.42)


def pop_top(car):
    """Fibreglass lid of the lifting roof.  Profiles run from the skirt over the rounded edge to the middle."""
    q = car.q; c = np.array([0, .22, 1.95]); hw = .565

    def f(p):
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; m = (y - .22) / 1.2; top = z - (2.052 - .030 * (x / .5) ** 2 - .022 * m ** 2)
        a = rmax(x - (hw - .012 * m ** 2) + .16 * (z - 1.92), np.abs(y - .22) - 1.2 + .30 * hinge(z - 1.90, .01) * (y < .22) + .10 * (z - 1.90), .11); return rmax(a, top, .035)
    F = Field(f); L = F.polar(c, X, Y, 0, 360, 900, 2.0)[:-1]; pk = pick(L, {0: .32, 1: .7, 2: 2}[q.lod], {0: 13, 1: 32, 2: 80}[q.lod], True, q.sag); th = np.unwrap(np.arctan2(pk[:, 1] - c[1], pk[:, 0]))
    th = np.radians([25, 155, 205, 335]) if q.lod == 2 else th; m = len(th); R = np.hypot(*np.array([np.interp(np.degrees(th) % 360, np.linspace(0, 360, 900)[:-1], L[:, k] - c[k]) for k in (0, 1)])); u = np.linspace(0, 1, 170) ** 1.5
    low = np.arctan2(1.845 - c[2], R); el = low[:, None] + (math.pi / 2 - 1e-4 - low[:, None]) * u[None]; d = np.stack([np.cos(el) * np.cos(th)[:, None], np.cos(el) * np.sin(th)[:, None], np.sin(el)], -1).reshape(-1, 3); o = c + d * 2.0
    D = (o - F.cast(o, -d, 1.98, 260)[:, None] * d).reshape(m, -1, 3); N = F.normal(D.reshape(-1, 3)).reshape(D.shape); tilt = np.maximum.accumulate(np.degrees(np.arcsin(np.clip(N[..., 2], -1, 1))), 1); P = []
    want = {0: (0, 16, 38, 60, 80), 1: (0, 25, 70), 2: (0, 50)}[q.lod]
    for i in range(m):
        k = [0] + [min(int(np.searchsorted(tilt[i], w)), D.shape[1] - 1) for w in want[1:]]; e = D[i, k[-1]]; mid = [e * (1 - t) + c * t for t in ((.45,) if q.lod == 0 else ())]
        P.append(np.vstack([D[i, k], F.on("+z", np.array([p[:2] for p in mid] + [[1e-4 * math.cos(th[i]), c[1] + 1e-4 * math.sin(th[i])]]))]))
    P = np.array(P); N = F.normal(P.reshape(-1, 3)).reshape(P.shape); s = np.concatenate([np.linalg.norm(np.diff(P, axis=1), axis=2)[:, ::-1].cumsum(1)[:, ::-1], np.zeros((m, 1))], 1); g = surf(P, closed_i=True, N=N); s = np.vstack([s, s[:1]]); t = np.append(th, th[0] + 2 * math.pi)
    g.uv = np.stack([s * np.cos(t)[:, None], s * np.sin(t)[:, None]], -1).reshape(-1, 2); car.add(g, "paint", "paint", "pop", False, dens=.42)


def glass(car):
    q = car.q; kw = dict(q=q, roll=0, skirt=0, off=-.009, fit=False)
    for k, L in (("gl_d", W_D), ("gl_2", W_2), ("gl_3", W_3)):
        car.add(panel(BODY, SIDE, [side(offset2(L, .004))], **kw)[0][0], "glass", "glass", k)
    car.add(panel(BODY, View((0, -1, .3), (1, 0, 0)), [BODY.on("-y", offset2(WS, .004))], **kw)[0][0], "glass", "glass", "gl_ws", False)
    car.add(panel(BODY, REAR, [BODY.on("+y", offset2(RW, .004))], **kw)[0][0], "glass", "glass", "gl_rw", False)


def bumper(car, front):
    q = car.q; sg = -1 if front else 1; zc = .466 if front else .480; a = ring(zc, 90 * -sg, 0, 600); a = a[(a[:, 1] * sg > (1.93 if front else 1.80))]; n = BODY0.normal(a); h = a + n * (.070 if front else .062); h[:, 2] = zc
    h = h[::1] if h[0, 0] < h[-1, 0] else h[::-1]; h = np.vstack([[(0, h[0, 1], zc)], h[h[:, 0] > .02]]); full = np.vstack([(h[1:] * (-1, 1, 1))[::-1], h]); full = full if front else full[::-1]; P = pick(full, {0: .34, 1: .8, 2: 2}[q.lod], {0: 13, 1: 28, 2: 50}[q.lod]); t = frames(P, Z)[0]; N = np.cross(t, Z); N = N * np.sign((N * (P - (0, sg * 1.2, zc))).sum(1))[:, None]
    pr = {0: [(-.070, -.055), (-.074, -.012), (-.062, .000), (-.020, .008), (.024, .008), (.060, .000), (.072, -.014), (.068, -.055)], 1: [(-.072, -.04), (-.060, .002), (.060, .002), (.070, -.04)], 2: [(-.070, 0), (.070, 0)]}[q.lod]
    car.add(sweep(P, N, pr, angle=48, cap=q.lod < 2), "trim", "cream", "bumper_" + ("f" if front else "r"), False, dens=.6)
    if q.lod < 2:
        car.add(sweep(P + N * .008, N, [(-.020, -.001), (-.016, .012), (.016, .012), (.020, -.001)] if q.lod == 0 else [(-.018, 0), (0, .010), (.018, 0)], angle=50), "trim", "rubber", "bstrip", False, dens=.25)
    if q.lod == 0:
        for x in (.41, -.41):
            i = np.argmin(np.abs(P[:, 0] - x)); y = np.interp(x, np.sort(full[:, 0]), full[np.argsort(full[:, 0]), 1]); car.add(rbox((.052, .056, .205), .014, faces="xXyYzZ").move((x, y + sg * .012, zc + .012)), "trim", "rubber", sw("rubber"), False)
        y = full[np.argmin(np.abs(full[:, 0])), 1]
        plate(car, face_frame((0, y - .024, .455), -Y) if front else face_frame((0, float(BODY.on("+y", np.array([[0, .720]]))[0, 1]) + .006, .720), nrm(np.array([0, 1, .02]))), "plate")


def spare(car):
    """Covered spare wheel on the nose."""
    q = car.q; c = np.array([0, -2.262, SPZ]); n = {0: 44, 1: 18, 2: 10}[q.lod]; pr = {0: [(-.02, .285), (.105, .296), (.140, .288), (.158, .266), (.164, .20), (.168, .10), (.169, 0)], 1: [(-.02, .285), (.12, .295), (.160, .262), (.169, 0)], 2: [(0, .288), (.13, .290), (.165, 0)]}[q.lod]
    g = lathe(pr, n, "y", 70).xf(rot("Z", 180)); g.uv = np.stack([g.v[:, 0], g.v[:, 2]], 1) * (1 + 1.0 * np.clip(-(g.v[:, 1] + .150), -.0, 1))[:, None]; r = np.hypot(g.v[:, 0], g.v[:, 2]); k = np.where(r > .25, (.262 + np.clip(.158 + g.v[:, 1], 0, 1) * 1.0) / np.maximum(r, 1e-6), 1); g.uv = np.stack([g.v[:, 0] * k, g.v[:, 2] * k], 1)
    car.add(g.move(c), "trim", "spare", "spare", False, dens=1.0)
    if q.lod == 0:
        t = np.linspace(0, 2 * math.pi, 24, endpoint=False); car.add(tube(np.stack([np.cos(t) * .290, np.full(24, -.148), np.sin(t) * .290], 1) + c, .0055, 5, True), "trim", "cream", sw("cream"), False)


def fittings(car):
    q = car.q; f = lambda L: ccw_from(BODY.on("-y", L), -Y); b = lambda L: ccw_from(BODY.on("+y", L), Y)
    if q.lod == 2:
        o = arcpts((0, 0), LR, 0, 360, 9)[:-1]; car.add(lens(o, .004, 1).xf(face_frame((LX, -2.200, LZ), -Y)), "trim", "reflector", sw("reflector")); car.add(panel(BODY, REAR, [b(TAIL)], q=q, off=.001, fit=False)[0][0], "trim", "lens_red", sw("lens_red")); return
    # gutter all round and the bright strip on the pressed line, broken at the door gaps
    g = ring(GUT, 90, -90, 700); G = np.vstack([g, (g * (-1, 1, 1))[::-1][1:-1]]); strip(car, BODY, G, [(-.012, -.004), (-.013, .012), (-.004, .017), (.010, .010), (.010, -.004)] if q.lod == 0 else [(-.012, -.002), (-.004, .017), (.010, -.002)], "cream", closed=True, mirror=False, lmax=.45)
    s = ring(BELT, 90, -90, 900); d0, d1 = -1.7445, -.700; e = .005; xg = RX; pr = [(-.009, 0), (-.006, .006), (.006, .006), (.009, 0)] if q.lod == 0 else dome(.018, .007)
    for m in ((s[:, 1] < d0 - e) & (s[:, 0] > .001), (s[:, 1] > d0 + e) & (s[:, 1] < d1 - e), (s[:, 1] > d1 + e) & ((s[:, 0] > xg + e) | (s[:, 1] < 1.5)), (s[:, 1] > 1.5) & (s[:, 0] < xg - e)):
        for r in runs(s, m, False):
            strip(car, BODY, r[::-1], pr, "chrome", lmax=.45)
    for L in (W_D, W_2, W_3):
        window_trim(car, BODY, side(L), glass_depth=.009, w=.013, rub=.012)
    for z in np.linspace(1.172, 1.668, 7)[1:-1]:
        y1 = np.interp(z, (1.172, 1.668), (1.622, 1.574)); P = side(np.stack([np.linspace(.560, y1, 3), np.full(3, z)], 1)); car.add(sweep(P, BODY.normal(P), [(-.0075, -.010), (-.006, -.001), (.004, .003), (.0075, -.010)] if q.lod == 0 else [(-.007, -.003), (.007, -.001)], angle=60, cap=False), "trim", "chrome", sw("chrome"))
    window_trim(car, BODY, f(WS), surf="rubber", mirror=False, glass_depth=.009, w=.022, h=.008, rub=.016); window_trim(car, BODY, b(RW), surf="rubber", mirror=False, glass_depth=.009, w=.018, h=.007, rub=.014)
    if q.lod == 0:                                    # bright insert in the screen rubber, divider of the vent window
        strip(car, BODY, offset2_on(WS, .012, "-y"), dome(.005, .0105), "chrome", closed=True, mirror=False); P = side(np.stack([np.full(8, -1.372), np.linspace(1.172, 1.640, 8)], 1)); car.add(sweep(P, BODY.normal(P), [(-.010, -.010), (-.008, .003), (.008, .003), (.010, -.010)], angle=60), "trim", "chrome", sw("chrome"))
    # round lamps
    n = np.array([0, -1, .02]); headlamp(car, face_frame((LX, -2.1985, LZ), n), arcpts((0, 0), LR - .004, 0, 360, 25 if q.lod == 0 else 21)[:-1], "round", depth=.075, rim=.014, rimh=.016, bulge=.026)
    o = rrect(.150, .046, .021, 3); P = BODY.on("-y", np.array([[LX - .01, LZ + .198]]))[0]; N = BODY.normal(P[None])[0]; M = face_frame(P, nrm(N * (1, 1, .4)))       # turn lamps above them
    car.add(rim_ring(o, .006, .006).xf(M), "trim", "chrome", sw("chrome")); car.add(lens(o, .014, 2 if q.lod == 0 else 1).xf(M), "trim", "lens_amber", "lens_turn", dens=1.6)
    # tail lamps
    strip(car, BODY, b(TAIL), [(-.008, -.001), (-.006, .008), (.002, .006), (.003, -.006)] if q.lod == 0 else [(-.008, 0), (.002, .007)], "chrome", closed=True, angle=50); car.add(panel(BODY, REAR, [b(TAIL)], q=q, off=.004, roll=0, fit=False)[0][0], "trim", "lens_tail", "lens_tail", dens=1.4)
    # handles, hinges, mirrors, wipers
    door_handle(car, BODY, -.815, 1.040, w=.125)
    if q.lod == 0:
        for z in (.905, 1.052):
            P = side(np.array([[-1.735, z]])); car.add(rbox((.020, .036, .050), .006, faces="xXyYzZ").move(P[0]), "paint", "paint", "hinge", dens=.6)
        P = BODY.on("+y", np.array([[0, 1.135]])); car.add(rbox((.16, .026, .030), .008, faces="xXYzZ").move(P[0] + (0, .008, 0)), "trim", "chrome", sw("chrome"), False)
        # cooling slots of the engine on the rear pillar
        for i in range(9):
            y = 1.745 + i * .024; P = side(np.stack([np.full(5, y), np.linspace(1.25, 1.52, 5)], 1)); k = BODY.normal(P); car.add(sweep(P, k, [(-.008, .001), (-.002, .009), (.007, .003), (.0075, -.001)], angle=50), "paint", "paint", "slats", dens=.5)
    base = side(np.array([[-1.655, 1.130]]))[0]; c = np.array([1.045, -1.700, 1.335]); T = [base, base + (.060, -.02, .015), c + (-.045, -.012, -.105), c + (-.030, -.016, .0)]
    car.add(tube(T, .0065, 6 if q.lod == 0 else 4, cap=False), "trim", "chrome", sw("chrome")); shell_mirror(car, tuple(c), (.120, .190, .034), stalk=None, mat="chrome", name="mirror", yaw=8)
    wiper(car, BODY, (.42, 1.196), (.17, 1.262), (1, .14), .40, lift=.014); wiper(car, BODY, (-.16, 1.190), (-.41, 1.262), (1, .06), .40, lift=.014)


def offset2_on(L, d, axis):
    return ccw_from(BODY.on(axis, offset2(L, d)), -Y if axis == "-y" else Y)


def extras(car):
    """Rolled awning over the driver's side, ladder at the back, exhaust, mud flaps."""
    q = car.q
    if q.lod == 2:
        return
    x, z = .800, 1.822; P = np.stack([np.full(5 if q.lod == 0 else 2, x), np.linspace(-.62, 1.52, 5 if q.lod == 0 else 2), np.full(5 if q.lod == 0 else 2, z)], 1); car.add(tube(P, .047, 10 if q.lod == 0 else 6), "trim", "awning", "awning", False, dens=.7)
    if q.lod == 0:
        for y in (-.40, .45, 1.30):
            a = np.radians(np.linspace(-70, 200, 9)); car.add(sweep(np.stack([x + np.cos(a) * .050, np.full(9, y), z + np.sin(a) * .050], 1), np.stack([np.cos(a), 0 * a, np.sin(a)], 1), [(-.014, 0), (.014, 0)], angle=60, cap=False), "trim", "strap", sw("strap"), False); car.add(rbox((.09, .030, .012), .003, faces="xXyYzZ", seg=0).move((x - .045, y, z - .050)), "trim", "blackmetal", sw("blackmetal"), False)
        for sx in (-.605, -.365):                           # ladder on the tail door
            pt = [(.66, .05), (1.10, .075), (1.66, .06), (1.93, .02), (2.00, -.10)]; T = [(sx, float(yre(min(z_, 1.90))) + o, z_) for z_, o in pt]; car.add(tube(T, .011, 6), "trim", "chrome", sw("chrome"), False)
        for z_ in (.80, 1.05, 1.30, 1.55, 1.80):
            y = float(yre(z_)) + np.interp(z_, [p[0] for p in pt], [p[1] for p in pt]); car.add(tube([(-.605, y, z_), (-.365, y, z_)], .009, 5, cap=False), "trim", "chrome", sw("chrome"), False)
        car.add(tube([(.36, 1.75, .30), (.38, 2.10, .292), (.385, 2.30, .275)], .024, 9, cap=False), "trim", "exhaust", sw("exhaust"), False); car.add(lathe([(-.05, .0205), (0, .0205), (0, .024)], 9, "y").move((.385, 2.30, .275)), "trim", "gap", sw("gap"), False)
    for y in (AX_F + .372, AX_R + .372):
        car.add(rbox((.21, .010, .22), .003, faces="xXyYz", seg=0).move((.735, y, .275)), "trim", "rubber", sw("rubber"))


def curtain(car, L, open_=(.32, .36), name="curtain"):
    """Two gathered halves on a rail behind a side window."""
    q = car.q; y0, y1, z0, z1 = L[:, 0].min() - .03, L[:, 0].max() + .03, L[:, 1].min() - .03, L[:, 1].max() + .02; w = y1 - y0
    for a, b, k in ((y0, y0 + w * open_[0], 1), (y1 - w * open_[1], y1, -1)):
        n = {0: 26, 1: 7}[q.lod]; t = np.linspace(0, 1, n); G = []
        for h in ((0, .30, .62, 1.0) if q.lod == 0 else (0, .4, 1.0)):
            pinch = 1 - .42 * math.exp(-((h - .32) / .20) ** 2); y = (a + (b - a) * t * pinch) if k > 0 else (b - (b - a) * (1 - t) * pinch); z = z0 + (z1 - z0) * h; x = np.array([float(wv(v) + xz(z)) for v in y]) - .060 + (.014 * np.sin(t * 2 * math.pi * (n - 1) / 4) if q.lod == 0 else 0); G.append(np.stack([x, y, np.full(n, z)], 1))
        car.add(surf(np.stack(G, 1)), "trim", "curtain", name + ("a" if k > 0 else "b"), dens=.7)


def cabin(car):
    q = car.q
    if q.lod == 2:
        return
    A = lambda g, sf, ch, mir=True, d=.35: car.add(g, "trim", sf, ch, mir, dens=d); lo = LOD1; ys = np.linspace(-1.70, 2.02, 8 if q.lod == 0 else 4)
    A(surf(np.array([[(float(wv(y) + xz(z)) - .048, y, z) for z in (.715, 1.120, 1.150)] for y in ys]), flip=True), "vinyl", "cards")
    gut = ring(GUT - .01, 90, -90, 500); g = gut[(gut[:, 1] < 1.98)]; ys2 = np.linspace(1.98, -1.90, 60); low = side(np.stack([np.clip(ys2, -1.86, 1.98), np.full(60, 1.135)], 1)); up = dense(np.vstack([g[g[:, 1] > -1.86], low]), .02)
    A(panel(BODY, SIDE, [up], cut=[side(offset2(L, .012)) for L in (W_D, W_2, W_3)], q=lo, off=-.040, roll=0, fit=False, ang=60, l1=.9, l2=.5)[0][0].flip(), "headliner", "pillars")
    A(panel(BODY, TOP, [dense(np.vstack([gut, (gut * (-1, 1, 1))[::-1][1:-1]]), .02)], q=lo, off=-.045, roll=0, fit=False, ang=55, l1=.9, l2=.6)[0][0].flip(), "headliner", "lining", False)
    car.add(surf(np.array([[(x, y, .55) for x in (-.485, .485)] for y in (-2.05, 2.10)]), flip=True), "trim", "carpet", sw("carpet"), False)
    xs = np.linspace(-.74, .74, 9 if q.lod == 0 else 4); D = np.array([[(x, y + .16 * (x / .74) ** 2, z) for y, z in ((-2.12, 1.150), (-1.92, 1.165), (-1.800, 1.140), (-1.785, 1.105), (-1.82, .98), (-1.86, .60))] for x in xs]); A(surf(D), "dash_van", "dash", False, .55)
    hub = (.400, -1.435, 1.040); steering_wheel(car, hub, 50, .205, .0115)
    for x in (.400, -.400):
        seat(car, x, -.90, .50, .605, .56, 12, True, "seat_f", .46)
    driver(car, (.400, -.80, .815), hub, 50, .205, 1250, 9)
    # kitchen unit, bench and a small cupboard, only their upper parts show
    A(rbox((.44, 1.00, .62), .012, faces="xXyYZ", seg=0).move((.52, .28, .86)), "wood_in", "unit", False, .45); A(rbox((1.40, .16, .54), .05, faces="xXyYZ", seg=1 if q.lod == 0 else 0).move((0, 1.42, 1.02)), "cloth_van", "bench", False, .45)
    if q.lod == 0:
        car.add(lathe([(0, .055), (.075, .058), (.080, .050), (.075, .012), (.082, 0)], 12, "z", 50).move((.50, .05, 1.17)), "trim", "chrome", sw("chrome"), False)             # kettle on the hob
    for L in (W_2, W_3):
        curtain(car, L)


def underside(car):
    q = car.q; n = {0: 14, 1: 7, 2: 4}[q.lod]; P = np.array([[(x, y, z) for x in (-.78, .78)] for y, z in ((-2.10, .30), (-1.6, .270), (1.5, .270), (2.10, .30))]); car.add(surf(P), "trim", "under", sw("under"), False)
    for y0, A in ((AX_F, ARCH_F), (AX_R, ARCH_R)):
        a = pick(offset2(close(A), .0015)[: len(A)], .3, 180 / n); a = a[a[:, 1] > .24]; g = surf(np.array([[(x, p[0], p[1]) for x in (float(wv(y0) + xz(p[1])) + .004, .50)] for p in a])); g = g.flip() if (g.n * (np.array([.7, y0, HUB]) - g.v)).sum() < 0 else g; car.add(g, "trim", "under", sw("under"))
        c = np.vstack([[(.50, p[0], p[1]) for p in a], [(.50, y0, .24)]]); m = len(a); f = np.array([[i, i + 1, m] for i in range(m - 1)]); e = np.cross(c[f[0, 1]] - c[f[0, 0]], c[f[0, 2]] - c[f[0, 0]])[0]; car.add(Geo(c, np.repeat(X[None], m + 1, 0), c[:, 1:], f if e > 0 else f[:, ::-1]), "trim", "under", sw("under"))


def wheel(q=LOD0):
    """Painted steel wheel with a small bright cap."""
    c = Car(q); i, t, o = tyre(WR, .186, .183, .128, 40)
    c.add(i, "trim", "rubber", sw("rubber"), False); c.add(fold(t, 2 * math.pi * WR / 8), "trim", "tread", "tread", False, dens=.9); c.add(fold(o, 2 * math.pi * WR / 2), "trim", "sidewall", "sidewall", False, dens=.9)
    g = lathe([(.066, .184), (.076, .190), (.080, .186), (.074, .176), (.052, .168), (.044, .155), (.050, .128), (.060, .106), (.060, .094)], 40, angle=45); g.uv = g.v[:, 1:] + .2; c.add(g, "trim", "steelwheel", "steelwheel", False, dens=1.5)
    c.add(lathe([(.058, .098), (.066, .100), (.082, .090), (.094, .066), (.100, .036), (.102, 0)], 24, angle=50), "trim", "chrome", sw("chrome"), False); c.add(lathe([(-.05, 0), (-.056, .14), (-.070, .186)], 14, angle=80), "trim", "blackmetal", sw("blackmetal"), False); return c


def build(q):
    car = Car(q); body_paint(car); pop_top(car); glass(car); spare(car); fittings(car); bumper(car, True); bumper(car, False); extras(car); cabin(car); underside(car); return car


def wheels_at():
    return dict(wheel_fl=(.706, AX_F, HUB), wheel_fr=(-.706, AX_F, HUB), wheel_rl=(.706, AX_R, HUB), wheel_rr=(-.706, AX_R, HUB))


# ------------------------------------------------------------------------------------------------ surfaces of its own
CREAM = (228, 219, 197)


def two_tone(c):
    """Cream above the pressed line, instance colour below."""
    return sstep(BELT - .0015, BELT + .0015, c.z), lin(*CREAM)[None]


def p_cream(c):
    if c.sw:
        return flat(CREAM, .30, 0, .12)(c)
    m, g = c.tri("cloud", 2.0), c.tri("grit", 2.0); B = np.repeat(lin(*CREAM)[None], c.n, 0) * (.94 + .08 * m)[:, None]; u, v = c.uv[:, 0], c.uv[:, 1]; k, _ = dots(u, v, .070, 81, .0012, .0050, .45); halo, _ = dots(u, v, .070, 81, .004, .013, .45, 1.6, .8)
    B = lerp(B, np.repeat(RUST[None], c.n, 0), np.clip(k + halo * .30, 0, 1)); b, bc, chip = nose(c, 1.4); B = lerp(B, np.repeat(lin(96, 82, 70)[None], c.n, 0), chip); B = lerp(B, bc, b); d = grime(c); return dict(base=lerp(B, np.repeat(DUST[None], c.n, 0), d), rough=.30 + .5 * d + .3 * k, metal=c.full(0.0))


def p_spare(c):
    """Vinyl wheel cover with a sun over the sea in retro stripes."""
    x, z = c.x, c.z - SPZ; r = np.hypot(x, z); front = c.N[:, 1] < -.55; m, g = c.uvn("cloud", 2.5), c.uvn("grit", 2.5); B = np.repeat(lin(224, 212, 184)[None], c.n, 0); h0 = -.052; q = np.hypot(x, z - h0)
    for a, b, rgb in ((.000, .078, (238, 184, 70)), (.084, .110, (228, 132, 50)), (.116, .140, (206, 84, 42)), (.146, .168, (128, 54, 44)), (.174, .194, (74, 48, 52))):
        B = lerp(B, np.repeat(lin(*rgb)[None], c.n, 0), cov(a - q, .0010) * cov(q - b, .0010) * (z > h0) * front)
    for i, (rgb, w) in enumerate((((58, 98, 104), .0115), ((78, 128, 128), .0095), ((58, 98, 104), .0075))):
        zc = h0 - .020 - i * .024 + .0045 * np.sin(x * 46 + i * 1.3); B = lerp(B, np.repeat(lin(*rgb)[None], c.n, 0), cov(np.abs(z - zc) - w * .8, .0010) * cov(np.abs(x) - np.sqrt(np.maximum(.194 ** 2 - (z - h0) ** 2, 0)), .001) * front)
    t = text(x, z, "DUSKLINE", 0, -.176, .034, .66, .22, .10); B = lerp(B, np.repeat(lin(74, 48, 52)[None], c.n, 0), cov(t, .0009) * front); seam = cov(np.abs(r - .262) - .0022, .0010); a = np.arctan2(z, x); st = (np.abs(((a * 60) % 1) - .5) < .3) * cov(np.abs(r - .256) - .0009, .0007); B = lerp(B, B * .62, np.clip(seam + st, 0, 1))
    wr = np.sin(a * 23 + 5 * m) * .5 + np.sin(a * 41 + 7 * g) * .35; d = np.clip(.08 + .22 * m * g + .16 * sstep(.05, -.28, z) + .35 * (~front) * m, 0, .7); b, bc, _ = nose(c); B = lerp(lerp(B * (.92 + .12 * m)[:, None], np.repeat(DUST[None], c.n, 0), d), bc, b)
    return dict(base=B, rough=.52 + .25 * d, metal=c.full(0.0), h=.0024 * wr * sstep(.16, .27, r) + .0016 * seam)


def p_awning(c):
    s = (((c.y + .03) / .150) % 1) < .5; m, g = c.uvn("cloud", 2), c.uvn("grit", 3); v = c.uv[:, 1]; f = np.abs(((v / .037) % 1) * 2 - 1); B = lerp(np.repeat(lin(222, 208, 176)[None], c.n, 0), np.repeat(lin(196, 98, 52)[None], c.n, 0), s * 1.0) * (.84 + .2 * m)[:, None]; B = lerp(B, np.repeat(lin(214, 196, 166)[None], c.n, 0), np.clip(c.N[:, 2], 0, 1) * .28)
    return dict(base=lerp(B, np.repeat(DUST[None], c.n, 0), .10 + .22 * m * g), rough=c.full(.88), metal=c.full(0.0), h=.0025 * f + .0012 * g)


def p_curtain(c):
    u, v = c.uv[:, 0], c.uv[:, 1]; k = .088; row = np.floor(v / k); q = np.hypot((u / k + .5 * (row % 2)) % 1 - .5, (v / k) % 1 - .5) * k; B = np.repeat(lin(222, 200, 154)[None], c.n, 0)
    for a, b, rgb in ((.024, .034, (204, 104, 46)), (.012, .019, (128, 72, 44)), (0, .008, (226, 164, 62))):
        B = lerp(B, np.repeat(lin(*rgb)[None], c.n, 0), cov(a - q, .0012) * cov(q - b, .0012))
    m = c.uvn("cloud", 3); return dict(base=B * (.82 + .22 * m)[:, None], rough=c.full(.9), metal=c.full(0.0))


def p_wood_in(c):
    col, v = wood(c, np.where(np.abs(c.N[:, 1]) > .7, c.x, c.y), c.z, (96, 62, 36), (170, 122, 74)); g = np.maximum(cov(np.abs(((c.y + .22) / .33) % 1 * .33 - .165) - .1615, .001) * 0, cov(np.abs(c.z - 1.02) - .002, .001)); return dict(base=col * (1 - .6 * g)[:, None], rough=.38 + .1 * (1 - v), metal=c.full(0.0))


NAME = "van"
CFG = NS(arch=[(AX_F, HUB, .39), (AX_R, HUB, .37)], y0=-2.27, y1=2.20, dust_top=.88, wake=.38, two=two_tone, wiper=[(.42, 1.196, .05, .45), (-.16, 1.190, .05, .45)], ws_scale=1.19, y_front_glass=-.70, a_rear=.40, z_band=1.575)
TINTS = [(0x9f, 0xb4, 0xae), (0xd3, 0xa2, 0x4a), (0xe6, 0xdf, 0xcc), (0xc9, 0xc4, 0xb6)]
PAINTERS = dict(cream=p_cream, spare=p_spare, awning=p_awning, curtain=p_curtain, wood_in=p_wood_in, cloth_van=cloth_paint((158, 118, 68), (112, 76, 48)), cloth=cloth_paint((158, 118, 68), (112, 76, 48)), dash_van=flat((74, 66, 58), .45, 0, .08), steelwheel=p_steel((222, 214, 192), 10, .144, .012), headliner=flat((196, 184, 160), .85), vinyl=flat((150, 118, 82), .6),
                sidewall=tyre_paint(None), driver=driver_paint((206, 116, 66), (232, 196, 126), (220, 172, 138), (150, 112, 70), (112, 122, 134), True), lens_tail=lens_paint((206, 30, 24), (66, 14, 14), (.822, .020)))
COL = dict(paint=dict(c=(.35, .46, .42), r=.16, coat=.6), gap=(.008, .008, .008), glass=dict(c=(.02, .025, .03), r=.03, a=.45), chrome=dict(c=(.75, .75, .73), r=.12, m=1), cream=(.77, .71, .56), rubber=(.018, .018, .018), plastic=(.025, .025, .026), blackmetal=(.02, .02, .02), reflector=dict(c=(.7, .7, .7), r=.1, m=1), lens_clear=dict(c=(.9, .92, .95), r=.03, a=.18), lens_amber=(.8, .25, .02), lens_tail=(.45, .01, .01), lens_red=(.4, .01, .01), plate=(.8, .8, .75), spare=(.75, .66, .47), awning=(.6, .25, .1), curtain=(.7, .4, .1), under=(.015, .014, .013), vinyl=(.3, .18, .08), cloth=(.3, .18, .06), cloth_van=(.3, .18, .06), wood_in=(.25, .13, .05), driver=(.35, .3, .25), steelwheel=(.7, .65, .5), strap=(.03, .04, .1), handlecup=(.2, .2, .2))
VIEWS = dict(all=[((0, 0, .95), 8.2, 90, 3, 50), ((0, 0, .95), 7.2, 35, 5, 50), ((0, 0, .95), 7.2, 145, 8, 50), ((0, -.3, .95), 6.6, 0, 4, 55)],
             zoom=[((.45, -2.1, .85), 2.4, 28, 8, 50), ((.75, 2.0, 1.0), 2.8, 140, 12, 50), ((.8, -1.0, 1.35), 2.4, 65, 6, 50), ((.8, -1.28, .55), 1.7, 70, 5, 50)])
