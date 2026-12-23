"""Late 1980s full size station wagon: long boxy body, slight wedge nose, wood grain sides, two surfboards on the roof."""
from vehicles_parts import *

AX_F, AX_R = -1.71, 1.21                          # axle positions
HUB = 0.338
G2 = 0.0050                                       # half gap + edge radius

# ------------------------------------------------------------------------------------------------ profile curves
zt = Spl((-2.64, .820), (-2.3, .856), (-1.7, .899), (-1.0, .934), (0, .948), (1.2, .955), (2.6, .962))          # fender top / belt, side view
wp = Spl((-2.64, .918), (-2.3, .946), (-1.7, .967), (-.9, .982), (.3, .990), (1.2, .986), (2.0, .972), (2.62, .942))    # plan
zr = Spl((-.5, 1.385), (-.1, 1.421), (.5, 1.449), (1.2, 1.455), (1.8, 1.443), (2.35, 1.412))                   # roof, side view
rise = Spl((-2.64, .020), (-1.8, .034), (-1.0, .042), (0, .04), (2.6, .02))                                     # hood crown
hood_x = lambda y: .800 + .028 * sstep(-2.6, -1.0, y)                                                           # hood side seam
hood_f = lambda x: -2.578 + .05 * (np.abs(x) / .8) ** 2                                                         # hood front seam
hood_r = lambda x: -1.050 + .085 * (np.abs(x) / .8) ** 2                                                        # hood rear edge
ARCH_F = superarc((AX_F, HUB), .412, .386, 2.3, -40, 220, 140)
ARCH_R = superarc((AX_R, HUB), .402, .366, 2.3, -40, 220, 140)


def _arch_d(y, z):
    """Distance outside the nearest wheel opening (approximate metres)."""
    a = (np.abs((y - AX_F) / .412) ** 2.3 + np.abs((z - HUB) / .386) ** 2.3) ** (1 / 2.3)
    b = (np.abs((y - AX_R) / .402) ** 2.3 + np.abs((z - HUB) / .366) ** 2.3) ** (1 / 2.3)
    return np.minimum((a - 1) * .398, (b - 1) * .384)


def Xs(y, z, lip=True):
    s = wp(y) - .16 * (z - .60) ** 2 - .46 * hinge(z - (zt(y) - .075), .006) - .30 * hinge(.335 - z, .014)
    return s + .0065 * (1 - sstep(.013, .034, _arch_d(y, z))) if lip else s


def _lower(p, lip=True):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    s = (x - Xs(y, z, lip)) * .98
    t = z - (zt(y) + rise(y) * (1 - (x / .9) ** 2) + .009 * sstep(.70, .58, x))
    f = (-2.655 + .055 * (x / .9) ** 2 + .10 * (z - .55)) - y
    r = y - (2.585 - .035 * (x / .9) ** 2 - .08 * (z - .55))
    a = rmax(s, f, .075); a = rmax(a, r, .065); a = rmax(a, t, .030)
    return rmax(a, .205 - z, .02)


def _green(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; t = z - .95
    s = (x - (wp(y) - .078 - .27 * t - .20 * t * t)) * .96
    w = ((-.965 + .10 * (x / .75) ** 2 + 1.45 * (z - .97) - .10 * (z - .97) ** 2) - y) * .568
    r = (y - (2.515 - .045 * (x / .75) ** 2 - .50 * (z - .97))) * .894
    tp = z - (zr(y) - .050 * (x / .72) ** 2)
    a = rmax(s, tp, .050); a = rmax(a, w, .05); a = rmax(a, r, .055)
    return rmax(a, .90 - z, .01)


BODY, GREEN = Field(_lower), Field(_green)
BODY0 = Field(lambda p: _lower(p, False))                  # without wheel arch lips: steers the mesh density
DIAG, TOP, FACE = View((1, 0, .55)), View((0, 0, 1)), View((.50, -1, .42), (1, 0, 0))
REAR, QUART, UP = View((0, 1, .35), (-1, 0, 0)), View((1, .85, .48)), View((1, 0, .30))

# ------------------------------------------------------------------------------------------------ cut lines
# side view (y, z)
FD = rpoly([(-.90, .285), (.24, .285), (.24, 1.45), (-.90, 1.45)], [.05, .035, .01, .01])
_a = arcpts((AX_R, HUB), .452, 186.7, 104.2, 40)
RD = rpoly(np.vstack([[(.24, .285)], _a, [(1.10, 1.45), (.24, 1.45)]]), [.035, .03] + [0] * 38 + [.06, .01, .01])
W_FD = rpoly([(-.752, .982), (.170, .982), (.170, 1.352), (-.238, 1.352)], [.035, .03, .03, .06])
W_RD = rpoly([(.312, .982), (1.030, .982), (1.030, 1.352), (.312, 1.352)], .03)
W_CG = rpoly([(1.172, .982), (2.365, .982), (2.190, 1.345), (1.172, 1.352)], [.03, .045, .05, .03])
WOOD = rpoly([(-2.415, .352), (2.462, .352), (2.462, .792), (-2.415, .776)], .022)
_d = rpoly([(-.871, .925), (-.258, 1.384), (2.247, 1.376), (2.457, .925)], [0, .11, .085, 0], step=.01)      # rain gutter: runs where the side starts to turn
DRIP = _d[:np.argmin(np.linalg.norm(_d - (2.457, .925), axis=1)) + 1]
UNDER_DRIP = dense(np.vstack([DRIP, [(2.457, .80), (-.871, .80)]]), .01)
ARCH_BAND = .040                                  # painted margin between wheel opening and wood panel
GWOOD = rpoly([(-.672, .585), (.672, .585), (.672, .800), (-.672, .800)], .022)


# front view (x, z)
def screen(x0, z0, x1, z1, r, top, low):
    """Rounded trapezoid whose upper and lower edges droop towards the pillars, as roof and cowl do."""
    p = rpoly([(-x0, z0), (x0, z0), (x1, z1), (-x1, z1)], r); h = (p[:, 1] - z0) / (z1 - z0); u = (p[:, 0] / .75) ** 2
    return np.stack([p[:, 0], p[:, 1] - u * (h * top + (1 - h) * low)], 1)


WSH = screen(.822, .990, .716, 1.366, .05, .050, .016)
GRILLE = rpoly([(-.462, .606), (.462, .606), (.462, .806), (-.462, .806)], .014)
HEADL = rpoly([(.492, .652), (.842, .652), (.842, .794), (.492, .794)], .014)
TURN = rpoly([(.492, .600), (.842, .600), (.842, .632), (.492, .632)], .008)
# rear view (x, z)
RGL = screen(.782, 1.004, .690, 1.366, .055, .046, .004)


def close(A):
    return dense(np.vstack([A, [(A[-1, 0], -.3), (A[0, 0], -.3)]]), .01)


def side(F, loop):
    return F.on("+x", loop)


def zring(z, a0, a1, n=50, c=(.45, -2.1), F=BODY):
    """Horizontal cut round the front (or rear) corner; 0 degrees looks sideways, 90 straight ahead."""
    sg = -1 if c[1] < 0 else 1
    return F.polar((c[0], c[1], z), X, sg * Y, a0, a1, n)


def tuck(y):
    """Half width of the hidden upper edge of the lower body, 1 cm inside the greenhouse."""
    return wp(y) - .078 - .012


def belt_loop(y0=-1.2, y1=2.75, V=DIAG):
    """Region of a chart that lies below the glass line (the top edge tucks in under the greenhouse)."""
    y = np.linspace(y0, y1, 90); P = BODY.on("+z", np.stack([tuck(y), np.clip(y, -2.5, 2.46)], 1)); P[:, 1] = y
    q = V.to2(P); d = (P @ V.d).mean(); q = np.vstack([q, [(q[-1, 0], -1.3), (q[0, 0], -1.3)]])
    return V.from2(dense(q, .02), d)


def upright(F, y, z0, x1, n=50, c=(.4, .55)):
    """Cut at constant y: up the side from height z0, over the shoulder and in to x1."""
    P = F.polar((c[0], y, c[1]), X, Z, math.degrees(math.atan2(z0 - c[1], .55)) - 6, 91, 160)
    P = P[(P[:, 2] >= z0) | (P[:, 0] < .8)]; P = P[P[:, 0] >= x1]
    return P


def corner_lamp():
    """Front corner lamp opening, wraps from the face to the fender side."""
    z0, z1 = .600, .794; a = zring(z0, 24, 62, 60); b = zring(z1, 24, 62, 60)
    f = lambda P: P[(P[:, 0] > .864) | (P[:, 1] > -2.52)]; g = lambda P: f(P)[(f(P)[:, 1] < -2.474)]
    a, b = g(a), g(b); m = lambda p, q: np.array([[*(p[:2] * (1 - t) + q[:2] * t), p[2] * (1 - t) + q[2] * t] for t in np.linspace(0, 1, 12)[1:-1]])
    return np.vstack([a, m(a[-1], b[-1]), b[::-1], m(b[0], a[0])])


def tail_lamp():
    """Rear corner lamp opening."""
    z0, z1 = .604, .900; a = zring(z0, 20, 74, 80, (.45, 2.1)); b = zring(z1, 20, 74, 80, (.45, 2.1))
    g = lambda P: P[(P[:, 0] > .752) & (P[:, 1] > 2.490)]
    a, b = g(a), g(b); t = np.linspace(0, 1, 14)[1:-1, None]
    return np.vstack([a, a[-1] * (1 - t) + b[-1] * t, b[::-1], b[0] * (1 - t) + a[0] * t])


# ------------------------------------------------------------------------------------------------ painted panels
def body_paint(car):
    q = car.q; gr = 0 if q.roll else G2; kw = dict(q=q, grow=gr, Fg=BODY0, dbg="body"); up = dict(q=q, grow=gr, dbg="green")
    arch_f, arch_r = side(BODY, close(ARCH_F)), side(BODY, close(ARCH_R))
    rg = (.0135, .0235, .0350) if q.lod == 0 else ()
    rings_f = [side(BODY, offset2(close(ARCH_F), d)) for d in rg]; rings_r = [side(BODY, offset2(close(ARCH_R), d)) for d in rg]
    wf, wr = side(BODY, offset2(close(ARCH_F), ARCH_BAND)), side(BODY, offset2(close(ARCH_R), ARCH_BAND))
    fd_in, fd_out, rd_in, rd_out = (side(BODY, offset2(l, d)) for l, d in ((FD, -G2), (FD, G2), (RD, -G2), (RD, G2)))
    belt = belt_loop(); wood = side(BODY, WOOD); out = {}; yy = np.linspace(-.95, 2.44, 120)
    low = np.vstack([side(BODY, np.stack([yy, np.full(120, .214)], 1)), zring(.214, 6, 84, 60, (.45, 2.1))]); top_ = BODY.on("+z", np.stack([tuck(yy), yy], 1))        # creases of the body side run between these two
    out["door_f"] = panel(BODY, DIAG, [fd_in, belt], zones=[wood], bare_k=(1,), **kw)
    out["door_r"] = panel(BODY, DIAG, [rd_in, belt], zones=[wood], bare_k=(1,), fit=(low, top_), **kw)
    # front fender, runs under the hood seam on top
    ys = np.linspace(-2.455 + G2, -.90 - G2, 70)
    bot = side(BODY, np.stack([ys, np.full(70, .214)], 1)); top = BODY.on("+z", np.stack([hood_x(ys) + G2, ys], 1))
    a = upright(BODY, ys[-1], .216, hood_x(ys[-1]) + G2 + .002); b = upright(BODY, ys[0], .216, hood_x(ys[0]) + G2 + .002)
    out["fender"] = panel(BODY, DIAG, [dense(np.vstack([bot, a, top[::-1], b[::-1]]), .02)], cut=[arch_f, fd_out], guides=rings_f, zones=[wood, wf], zone_ids=(1, 0), fine_c=(0,), fine_z=(1,), open_at=lambda m: m[:, 2] < .222, **kw)
    # rear quarter: side, rear corner and shoulder in one piece
    ys = np.linspace(.60, 2.47, 80); lowz = .214 + .085 * hinge((ys - 1.70) / .9, .06)
    bot = side(BODY, np.stack([ys, lowz], 1)); cr = zring(lowz[-1], 6, 84, 60, (.45, 2.1)); cr = cr[(cr[:, 1] > 2.475) & (cr[:, 0] > .722)]
    up_ = BODY.polar((.720 + G2, 2.2, .60), Y, Z, -30, 80, 200); up_ = up_[(up_[:, 2] > cr[-1, 2] + .008) & (up_[:, 1] > 2.462)]
    cx = np.array([(.760, 2.456), (.800, 2.440), (.832, 2.400), (tuck(2.34), 2.34)]); yt = np.linspace(2.30, .60, 70)
    tp = BODY.on("+z", np.vstack([cx, np.stack([tuck(yt), yt], 1)]))
    qloop = dense(np.vstack([bot, cr, up_, tp]), .02)
    out["quarter"] = panel(BODY, QUART, [qloop], cut=[arch_r, rd_out, tail_lamp()], guides=rings_r, zones=[wood, wr], zone_ids=(1, 0), fine_c=(0,), fine_z=(1,), fit=(low, top_),
                           open_at=lambda m: (m[:, 2] < .30) & (m[:, 0] > .8) | (m[:, 0] < .902) & (m[:, 2] > .93) & (m[:, 1] < 2.46), **kw)
    # rocker under the doors
    sl = rpoly([(-.90 + G2, .211), (.772, .211), (.772, .285 - G2), (-.90 + G2, .285 - G2)], .004)
    out["sill"] = panel(BODY, View((1, 0, -.30)), [side(BODY, sl)], q=q, grow=gr, open_at=lambda m: m[:, 2] < .22)
    for k, (z, w) in out.items():
        car.add(z[0], "paint", "paint", k)
        if len(z) > 1:
            car.add(z[1], "paint", "wood", k + "_wood", dens=1.15)
        car.add(w, "trim", "gap", sw("gap"))
    # hood, both halves in one go so dirt is not mirrored
    x = np.linspace(-1, 1, 60); hf = np.stack([x * (hood_x(-2.54) - G2), hood_f(x * .8) + G2], 1); hr = np.stack([x[::-1] * (hood_x(-1.0) - G2), hood_r(x * .8) - G2], 1)
    ys = np.linspace(hf[-1, 1], hr[0, 1], 40)[1:-1]
    hl = np.vstack([hf, np.stack([hood_x(ys) - G2, ys], 1), hr, np.stack([-hood_x(ys[::-1]) + G2, ys[::-1]], 1)])
    z, w = panel(BODY, TOP, [BODY.on("+z", rpoly(hl, [.012 if i in (0, 59, 98, 157) else 0 for i in range(len(hl))]))], **kw)
    car.add(z[0], "paint", "paint", "hood", False, dens=.75); car.add(w, "trim", "gap", sw("gap"), False)
    # front face, half and mirrored
    cl = BODY.polar((0, -2.3, .55), -Y, Z, -2, 90, 200); hy = hood_f(0) - G2; cl = cl[(cl[:, 2] > .550) & (cl[:, 1] < hy)]
    xs = np.linspace(0, hood_x(-2.54) + G2, 30); a = BODY.on("+z", np.stack([xs, hood_f(xs) - G2], 1))
    yy = np.linspace(a[-1, 1], -2.455 - G2, 10); b = BODY.on("+z", np.stack([np.full(10, xs[-1]), yy], 1))
    c = upright(BODY, yy[-1], .552, xs[-1] + .003)[::-1]; d = zring(.550, 2, 85, 90); d = d[(d[:, 1] < yy[-1]) & (d[:, 0] > .45)]
    e = BODY.on("-y", np.stack([np.linspace(.44, 0, 14), np.full(14, .550)], 1))
    face = dense(np.vstack([cl, a[1:], b[1:], c, d, e]), .015); f = lambda L: BODY.on("-y", offset2(L, .003))
    z, w = panel(BODY, FACE, [face], cut=[f(GRILLE), f(HEADL), f(TURN), corner_lamp()], fit=False, open_at=lambda m: (m[:, 0] < 1e-3) | (m[:, 2] < .553), **kw)
    car.add(z[0], "paint", "paint", "face"); car.add(w, "trim", "gap", sw("gap"))
    # tailgate
    tx = .72 - G2; sd = BODY.polar((tx, 2.2, .60), Y, Z, -20, 80, 200); sd = sd[(sd[:, 2] > .574) & (sd[:, 1] > 2.458)]
    lowc = arcpts((tx - .012, .574), .012, -90, 0, 6); xs = np.linspace(-tx + .012, tx - .012, 40); xt = np.linspace(tx, -tx, 40)[1:-1]
    tl = np.vstack([BODY.on("+y", np.vstack([np.stack([xs, np.full(40, .562)], 1), lowc])), sd, BODY.on("+z", np.stack([xt, np.full(38, sd[-1, 1])], 1)), (sd * (-1, 1, 1))[::-1], BODY.on("+y", lowc[::-1] * (-1, 1))])
    z, w = panel(BODY, REAR, [dense(tl, .015)], zones=[BODY.on("+y", GWOOD)], open_at=lambda m: (m[:, 2] < .565) | (m[:, 1] < 2.462), **kw)
    car.add(z[0], "paint", "paint", "gate", False); car.add(z[1], "paint", "wood", "gate_wood", False); car.add(w, "trim", "gap", sw("gap"), False)
    # roof shell with pillars: everything inside the drip rails
    dl = GREEN.on("+x", DRIP); n = 40; t = np.linspace(-1, 1, n)
    fr = GREEN.on("-y", np.stack([t * dl[0, 0], np.full(n, .925)], 1)); rr = GREEN.on("+y", np.stack([-t * dl[-1, 0], np.full(n, .925)], 1))
    rl = np.vstack([fr[1:-1], dl, rr[1:-1], (dl * (-1, 1, 1))[::-1]])
    z, w = panel(GREEN, TOP, [dense(rl, .015)], cut=[GREEN.on("-y", WSH), GREEN.on("+y", RGL)], fit=False, bare_k="all", bare_c="all", ang=q.ang * 1.2, **up)
    car.add(z[0], "paint", "paint", "roof", False, dens=.6); car.add(w, "trim", "gap", sw("gap"), False)
    # window frames
    ud = side(GREEN, UNDER_DRIP)
    for k, L, wn, cut in (("frame_f", FD, W_FD, ()), ("frame_r", RD, W_RD, ()), ("frame_q", None, W_CG, (RD,))):
        K = [ud] + ([side(GREEN, offset2(L, -G2))] if L is not None else [side(GREEN, rpoly([(1.0, .8), (2.6, .8), (2.6, 1.5), (1.0, 1.5)], 0))])
        if L is not None:
            K = K[::-1]
        z, w = panel(GREEN, UP, K, cut=[side(GREEN, wn)] + [side(GREEN, offset2(c, G2)) for c in cut], fit=False,
                     bare_k=(1,) if L is not None else "all", bare_c=(0,), ang=q.ang * 1.8, l1=.4, l2=.3, **up)
        car.add(z[0], "paint", "paint", k); car.add(w, "trim", "gap", sw("gap"))


def glass(car):
    q = car.q; kw = dict(q=q, roll=0, skirt=0, off=-.008, fit=False)
    for k, L in (("gl_f", W_FD), ("gl_r", W_RD), ("gl_q", W_CG)):
        car.add(panel(GREEN, UP, [side(GREEN, offset2(L, .004))], **kw)[0][0], "glass", "glass", k)
    car.add(panel(GREEN, View((0, -1, .8), (1, 0, 0)), [GREEN.on("-y", offset2(WSH, .004))], **kw)[0][0], "glass", "glass", "gl_ws", False)
    car.add(panel(GREEN, View((0, 1, .5), (-1, 0, 0)), [GREEN.on("+y", offset2(RGL, .004))], **kw)[0][0], "glass", "glass", "gl_rw", False)


# ------------------------------------------------------------------------------------------------ bright work
yf = lambda x, z: -2.655 + .055 * (np.asarray(x) / .9) ** 2 + .10 * (np.asarray(z) - .55)          # front face
yr = lambda x, z: 2.585 - .035 * (np.asarray(x) / .9) ** 2 - .08 * (np.asarray(z) - .55)           # rear face


def mouldings(car):
    q = car.q
    if q.lod == 2:
        return
    dl = GREEN.on("+x", DRIP); dl = dl[(BODY(dl) > .006) & ((dl[:, 1] < 1.5) | (dl[:, 2] > .984))]
    strip(car, GREEN, dl, [(-.010, -.004), (-.009, .009), (.004, .013), (.010, .006), (.010, -.004)] if q.lod == 0 else [(-.010, -.002), (0, .013), (.010, -.002)], "chrome", lmax=.45)
    # belt moulding: along the doors, round the rear corner and across the tailgate in one line
    zb = lambda y: BODY.on("+z", np.stack([wp(y) - .076, y], 1))[:, 2] + .008
    y = np.linspace(-.895, 2.30, 110); P = GREEN.on("+x", np.stack([y, zb(y)], 1)); c = GREEN.polar((.40, 2.02, .972), X, Y, 20, 90, 90); c = c[c[:, 1] > 2.31]
    r = GREEN.on("+y", np.stack([np.linspace(c[-1, 0] - .01, 0, 20), np.full(20, .972)], 1)); P = np.vstack([P, c, r])
    for _ in range(14):                                          # slide along the greenhouse until it sits 9 mm above the body
        P[:, 2] += np.clip((.009 - BODY(P)) * .8, -.006, .006); P = P - GREEN.normal(P) * GREEN(P)[:, None]
    strip(car, GREEN, P, [(-.010, .001), (-.007, .008), (.005, .009), (.009, .001)] if q.lod == 0 else dome(.018, .008), "chrome", lmax=.5)
    for L in (W_FD, W_RD, W_CG):
        window_trim(car, GREEN, side(GREEN, L))
    window_trim(car, GREEN, GREEN.on("-y", WSH), mirror=False, w=.013, rub=.014)
    window_trim(car, GREEN, GREEN.on("+y", RGL)[::-1] if False else ccw_from(GREEN.on("+y", RGL), Y), mirror=False, w=.012, rub=.012)
    # thin bright frame round the wood, broken at every door gap
    L = dense(WOOD, .006); y, z = L[:, 0], L[:, 1]; af, ar = close(ARCH_F), close(ARCH_R)
    of, or_ = ~inside(offset2(af, ARCH_BAND), L), ~inside(offset2(ar, ARCH_BAND), L); e = .0045
    rin, rout = inside(offset2(RD, -e), L), ~inside(offset2(RD, e), L); pr = dome(.013, .0045) if q.lod == 0 else dome(.014, .004)
    for m in ((y < -.90 - e) & of, (y > -.90 + e) & (y < .24 - e), rin, rout & (y > .6) & or_):
        for r in runs(L, m):
            strip(car, BODY, side(BODY, r), pr, "chrome", lmax=.6)
    for A in (af, ar):
        o = dense(offset2(A, ARCH_BAND), .006)
        for r in runs(o, o[:, 1] > .350):
            strip(car, BODY, side(BODY, r), pr, "chrome", lmax=.6, fine=.5)
    strip(car, BODY, ccw_from(BODY.on("+y", GWOOD), Y), pr, "chrome", closed=True, mirror=False)


def ccw_from(P, d):
    """Orient a closed 3D curve counter-clockwise as seen against direction d (from outside)."""
    c = P.mean(0); a = np.cross(P - c, np.roll(P, -1, 0) - c).sum(0)
    return P if a @ np.asarray(d, float) > 0 else P[::-1]


def bumper(car, front=True):
    q = car.q; sg = -1 if front else 1; zc = .455
    n = {0: 7, 1: 4, 2: 2}[q.lod]; X1, Y0, Y1, R = .978, 2.752, 2.31, .125
    bow = lambda x: Y0 - .045 * (x / .85) ** 2
    xs = np.linspace(0, X1 - R, {0: 5, 1: 3, 2: 2}[q.lod]); yc = bow(X1 - R) - R; a = np.radians(np.linspace(90, 0, n + 1))[1:]
    arc = np.stack([X1 - R + R * np.cos(a) ** .9, yc + R * np.sin(a) ** .9], 1); half = np.vstack([np.stack([xs, bow(xs)], 1), arc, [(X1 - .004, 2.45), (X1 - .016, Y1)]])
    full = np.vstack([(half[1:] * (-1, 1))[::-1], half]); P = np.column_stack([full[:, 0], sg * full[:, 1], np.full(len(full), zc)])
    if not front:
        P = P[::-1]
    t = frames(P, Z)[0]; N = np.cross(t, Z); N = N * np.sign((N * (P - np.array([0, sg * 1.5, zc]))).sum(1))[:, None]
    if q.lod == 0:
        pr = [(-.084, -.070), (-.089, -.016), (-.076, .000), (-.030, .009), (-.026, .005), (.020, .005), (.024, .009), (.066, .001), (.080, -.012), (.083, -.080)]
        car.add(sweep(P, N, pr, angle=48), "trim", "chrome", "bumper_" + ("f" if front else "r"), False, dens=.7)
        car.add(sweep(P + N * .0045, N, [(-.0255, 0), (-.021, .012), (.015, .012), (.0195, 0)], angle=50), "trim", "rubber", "bstrip", False, dens=.25)
        for x in (.36, -.36):
            y = sg * bow(x); car.add(rbox((.058, .060, .176), .012, faces="xXyYzZ").move((x, y + sg * .002, zc - .002)), "trim", "chrome", sw("chrome"), False)
            car.add(rbox((.036, .012, .120), .005, faces=("xXyzZ" if front else "xXYzZ")).move((x, y + sg * .034, zc - .002)), "trim", "rubber", sw("rubber"), False)
    else:
        pr = [(-.086, -.06), (-.080, .002), (.070, .004), (.082, -.07)] if q.lod == 1 else [(-.084, 0), (.080, 0)]
        car.add(sweep(P, N, pr, angle=48, cap=q.lod == 1), "trim", "chrome", "bumper_" + ("f" if front else "r"), False, dens=.7)
        if q.lod == 1:
            car.add(sweep(P + N * .004, N, [(-.0255, 0), (-.003, .009), (.0195, 0)], angle=90, cap=False), "trim", "rubber", "bstrip", False, dens=.25)


def front_end(car):
    q = car.q
    f = lambda L: ccw_from(BODY.on("-y", L), -Y)
    if q.lod == 2:
        for L, sf in ((GRILLE, "grille_far"), (HEADL, "reflector"), (TURN, "lens_amber")):
            z, w = panel(BODY, FACE if L is not GRILLE else View((0, -1, 0), (1, 0, 0)), [f(L)], q=q, off=.001, fit=False); car.add(z[0], "trim", sf, sw(sf), L is not GRILLE)
        car.add(panel(BODY, FACE, [corner_lamp()], q=q, off=.001, fit=False)[0][0], "trim", "lens_amber", sw("lens_amber")); return
    # grille: bright shell, dark box, horizontal bars that follow the bow of the nose
    strip(car, BODY, f(GRILLE), [(-.014, -.002), (-.012, .008), (-.002, .010), (.003, .004), (.003, -.030)] if q.lod == 0 else [(-.013, 0), (-.004, .010), (.003, -.02)], "chrome", closed=True, mirror=False, angle=40)
    xs = np.linspace(-.462, .462, 7 if q.lod == 0 else 4); zs = np.array([.600, .812]); back = np.array([[(x, yf(x, z) + .070, z) for z in zs] for x in xs])
    car.add(surf(back), "trim", "gap", sw("gap"), False)
    nb = 9 if q.lod == 0 else 5
    for z in np.linspace(.606, .806, nb + 2)[1:-1]:
        P = np.column_stack([xs, yf(xs, z) + .014, np.full(len(xs), z)]); h = .0042 if q.lod == 0 else .006
        car.add(sweep(P, -Y, [(-h, -.026), (-h, -.001), (0, .003), (h, -.001), (h, -.026)] if q.lod == 0 else [(-h, 0), (h, 0)], angle=60, cap=False), "trim", "chrome", sw("chrome"), False)
    for x in (-.308, -.154, 0, .154, .308):
        w = .005 if x else .009
        car.add(rbox((w * 2, .030, .198), .002, faces="xXy", seg=0).move((x, float(yf(x, .706)) + (.030 if x else .022), .706)), "trim", "chrome" if not x else "plastic", sw("chrome" if not x else "plastic"), False)
    # four rectangular sealed beams in bright bezels on a dark carrier
    P = f(HEADL); strip(car, BODY, P, [(-.010, -.002), (-.008, .006), (.002, .005), (.003, -.028)] if q.lod == 0 else [(-.010, 0), (.003, .006)], "chrome", closed=True, angle=40)
    xs = np.linspace(.488, .846, 3); car.add(surf(np.array([[(x, yf(x, z) + .024, z) for z in (.648, .798)] for x in xs])), "trim", "blackmetal", sw("blackmetal"))
    for i, x in enumerate((.5805, .7535)):
        p = np.array([x, yf(x, .723) + .010, .723]); n = nrm(np.array([.055 * 2 * x / .81 * .8, -1, .06])); headlamp(car, face_frame(p, n), rrect(.147, .112, .014, 3), "sealed", depth=.055)
    # park / turn lamps under them and the wrap-round corner lamps
    strip(car, BODY, f(TURN), [(-.007, -.001), (-.005, .004), (.002, .002)] if q.lod == 0 else [(-.007, 0), (.002, .003)], "chrome", closed=True)
    car.add(panel(BODY, FACE, [f(TURN)], q=q, off=-.004, roll=0, fit=False)[0][0], "trim", "lens_amber", "lens_turn", dens=1.6)
    cl = corner_lamp(); cl = ccw_from(cl, nrm(np.array([1, -1, .1])))
    strip(car, BODY, cl, [(-.007, -.001), (-.005, .004), (.002, .002)] if q.lod == 0 else [(-.007, 0), (.002, .003)], "chrome", closed=True)
    car.add(panel(BODY, FACE, [cl], q=q, off=-.003, roll=0, fit=False)[0][0], "trim", "lens_corner", "lens_corner", dens=1.6)
    # valance under the bumper, wraps round to the fender
    G = []
    for z, k in ((.212, .075), (.30, .030), (.545, .022)):
        a = zring(z, 9, 88, 9 if q.lod == 0 else 5); a = np.vstack([a, BODY.on("-y", np.array([[.30, z], [0, z]]))]); a[:, 1] = np.minimum(a[:, 1], -2.452); G.append(a - BODY.normal(a) * k * np.array([1, 1, 0]))
    G = np.stack(G, 1); G[0, :, 1] = -2.452; e = G[:1].copy(); e[0, :, 0] = np.maximum(Xs(np.full(3, -2.447), e[0, :, 2]) - .005, e[0, :, 0] + .002); G = np.concatenate([e, G]); car.add(surf(G, flip=True), "trim", "plastic", "valance_f", dens=.4)      # closed against the fender
    xs = np.linspace(-.93, .93, 9); V = np.array([[(x, yf(x, .54) + s + .06 * sstep(.8, .93, abs(x)), .541) for s in (-.075, .02)] for x in xs]); car.add(surf(V), "trim", "plastic", sw("plastic"), False)
    if q.lod == 0:
        n = nrm(np.array([0, -1, 0])); plate(car, face_frame((0, -2.752 - .0205, .466), n), "plate")


def rear_end(car):
    q = car.q; tl = ccw_from(tail_lamp(), nrm(np.array([1, 1, .1])))
    if q.lod == 2:
        car.add(panel(BODY, QUART, [tl], q=q, off=.001, fit=False)[0][0], "trim", "lens_red", sw("lens_red")); return
    strip(car, BODY, tl, [(-.009, -.001), (-.007, .006), (.002, .004), (.003, -.006)] if q.lod == 0 else [(-.009, 0), (.002, .005)], "chrome", closed=True, angle=50)
    car.add(panel(BODY, QUART, [tl], q=q, off=-.002, roll=0, fit=False)[0][0], "trim", "lens_tail", "lens_tail", dens=1.4)
    if q.lod == 0:
        p = BODY.on("+y", np.array([[0, .690]])); plate(car, face_frame(p[0] + Y * .004, BODY.normal(p)[0]), "plate")
        car.add(rbox((.36, .020, .026), .006, faces="xXYzZ").move((0, float(yr(0, .838)) + .010, .838)), "trim", "chrome", sw("chrome"), False)          # tailgate pull
        for sx in (-1, 1):
            car.add(rbox((.035, .018, .012), .003, faces="xXYzZ").move((sx * .10, float(yr(0, .782)) + .008, .782)), "trim", "chrome", sw("chrome"), False)
    xs = np.linspace(-.90, .90, 7); V = np.array([[(x, yr(x, z) - .06 - (.05 if z < .22 else 0) - .10 * sstep(.75, .9, abs(x)), z) for z in (.215, .30, .55)] for x in xs]); car.add(surf(V, flip=True), "trim", "plastic", "valance_r", False, dens=.4)
    xs = np.linspace(-.92, .92, 7); V = np.array([[(x, yr(x, .54) + s - .06 * sstep(.8, .92, abs(x)), .541) for s in (.075, -.02)] for x in xs]); car.add(surf(V, flip=True), "trim", "plastic", sw("plastic"), False)
    if q.lod == 0:
        car.add(tube([(-.50, 1.70, .235), (-.52, 2.35, .240), (-.53, 2.74, .232)], .026, 10, cap=False), "trim", "exhaust", sw("exhaust"), False)
        car.add(lathe([(-.05, .0225), (-.0, .0225), (.0, .026)], 10, "y").move((-.53, 2.74, .232)), "trim", "gap", sw("gap"), False)


def side_kit(car):
    q = car.q
    for y in (.115, .985):
        door_handle(car, BODY, y - .045, .8285)
    base = GREEN.on("+x", np.array([[-.70, .985]]))[0]
    shell_mirror(car, (1.045, -.665, 1.035), (.178, .114, .072), stalk=base, mat="chrome", name="mirror", yaw=6)
    wiper(car, GREEN, (.50, .978), (.24, 1.045), (1, .16), .47); wiper(car, GREEN, (-.13, .982), (-.42, 1.050), (1, .10), .47)
    if q.lod == 0:
        car.add(tube([(-.868, -1.23, .915), (-.866, -1.20, 1.10), (-.862, -1.13, 1.52), (-.858, -1.07, 1.80)], np.array([.0045, .0022, .0018, .0014]), 5), "trim", "chrome", sw("chrome"), False)
    # cowl with its air slots
    x = np.linspace(-.826, .826, 11 if q.lod == 0 else 5); C = np.array([[(a, hood_r(a) - .028 + b * .16, 0) for b in (0, .35, 1)] for a in x]); s = C.shape
    P = BODY.on("+z", C.reshape(-1, 3)[:, :2]); P[:, 2] -= np.tile([.016, .004, .001], s[0]) if q.lod == 0 else .008
    if q.lod < 2:
        car.add(surf(P.reshape(s)), "trim", "cowl", "cowl", False, dens=.8)


def rack_post(q, y, x, z0, z1):
    """Cast foot of the roof rack: wide sole on the roof, waist, small head under the rail."""
    n = 10 if q.lod == 0 else 6; h = z1 - z0; R = [(-.006, .068, .027), (.16 * h, .064, .025), (.52 * h, .040, .018), (h, .031, .0155)] if q.lod == 0 else [(-.006, .066, .026), (h, .034, .017)]
    P = np.array([[(x + b, y + a, z0 + k) for a, b in superarc((0, 0), ly, lx, 3.0, 0, 360, n + 1)[:-1]] for k, ly, lx in R]); g = surf(P, closed_j=True); return g if (g.n * (g.v - (x, y, z0 + h / 2)) * (1, 1, 0)).sum() > 0 else g.flip()


def roof_load(car):
    q = car.q; ztop = lambda x, y: float(GREEN.on("+z", np.array([[x, y]]))[0, 2]); zb = 1.512
    ys = np.linspace(.12, 2.12, {0: 6, 1: 3, 2: 2}[q.lod])
    for sx in (1,):
        P = np.array([(.575, y, zb - .012 - .010 * ((y - 1.1) / 1.0) ** 2) for y in ys]); pr = [(np.cos(a) * .013, np.sin(a) * .010) for a in np.radians(np.arange(0, 360, 60 if q.lod == 0 else 120))][::-1]
        car.add(sweep(P, Z, pr, prof_closed=True, angle=90, cap=q.lod == 0), "trim", "chrome", sw("chrome"))
        if q.lod < 2:
            for y in (.12, 1.12, 2.12):
                zz = ztop(.575, y); car.add(rack_post(q, y, .575, zz, zb - .014 - .010 * ((y - 1.1) / 1.0) ** 2), "trim", "plastic", sw("plastic"))
    bars = (.46, 1.74)
    if q.lod < 2:
        for y in bars:
            xs = np.linspace(-.575, .575, 5 if q.lod == 0 else 2); P = np.column_stack([xs, np.full(len(xs), y), zb + .004 - .006 * (xs / .575) ** 2])
            car.add(sweep(P, Z, [(-.022, -.004), (-.018, .006), (.018, .006), (.022, -.004), (.018, -.008), (-.018, -.008)][::1], prof_closed=True, angle=60, cap=False), "trim", "chrome", sw("chrome"), False)
        if q.lod == 0:
            for x in (.12, .27, .42):
                yy = np.linspace(.22, 2.05, 5); P = GREEN.on("+z", np.stack([np.full(5, x), yy], 1)); car.add(sweep(P, GREEN.normal(P), dome(.022, .005), angle=80), "trim", "chrome", sw("chrome"))
    zdeck = zb + .010
    A = place((.292, .985, zdeck + .040), rz=.9); B = place((-.300, 1.09, zdeck + .037), rz=-1.4)
    surfboard(car, "board_a", 2.82, .575, .078, .47, .40, .38, (.105, .050), A, fin_h=.235)
    surfboard(car, "board_b", 2.36, .535, .070, .50, .44, .52, (.095, .055), B, fin_h=.20)
    for y in bars:
        strap(car, y, [(-.600, zb - .004), (-.585, zb + .040), (-.545, zb + .074), (-.300, zb + .087), (-.04, zb + .086), (.05, zb + .092), (.292, zb + .093), (.555, zb + .076), (.590, zb + .040), (.602, zb - .004)])


def cabin(car):
    """Dark interior shell, seats, dashboard, driver and some luggage, all seen through tinted glass."""
    q = car.q
    if q.lod == 2:
        return
    lo = LOD1; A = lambda g, sf, ch, mir=True, d=.35: car.add(g, "trim", sf, ch, mir, dens=d)
    # shells: trim panels, headlining, inside of the pillars
    h0, h1 = AX_R - .445, AX_R + .445; ys = [-.78, -.2, .35, h0, h0 + .002, AX_R, h1 - .002, h1, 2.05, 2.42] if q.lod == 0 else [-.78, h0, h0 + .002, h1 - .002, h1, 2.42]
    S = np.array([[(float(wp(y)) - (w if h0 + .001 < y < h1 - .001 else k), y, z) for k, w, z in ((.105, .405, .26), (.107, .400, .725), (.108, .108, .740), (.090, .090, .945), (.070, .070, .962))] for y in ys]); A(surf(S, flip=True), "vinyl", "cards")       # steps in over the wheel housing
    ud = side(GREEN, UNDER_DRIP); W = [side(GREEN, offset2(L, .012)) for L in (W_FD, W_RD, W_CG)]
    A(panel(GREEN, UP, [ud], cut=W, q=lo if q.lod else LOD1, off=-.036, roll=0, fit=False, ang=90, l1=1.2, l2=.6)[0][0].flip(), "vinyl", "pillars")
    dl = GREEN.on("+x", DRIP); n = 40; t = np.linspace(-1, 1, n); fr = GREEN.on("-y", np.stack([t * dl[0, 0], np.full(n, .925)], 1)); rr = GREEN.on("+y", np.stack([-t * dl[-1, 0], np.full(n, .925)], 1))
    rl = dense(np.vstack([fr[1:-1], dl, rr[1:-1], (dl * (-1, 1, 1))[::-1]]), .015)
    A(panel(GREEN, TOP, [rl], cut=[GREEN.on("-y", offset2(WSH, .012)), GREEN.on("+y", offset2(RGL, .012))], q=lo, off=-.034, roll=0, fit=False, ang=50, l1=.7, l2=.5)[0][0].flip(), "headliner", "lining", False)
    for y0, y1, w in ((-1.0, h0, .88), (h0, h1, .58), (h1, 2.5, .88)):
        car.add(surf(np.array([[(x, y, .31) for x in (-w, w)] for y in (y0, y1)]), flip=True), "trim", "carpet", sw("carpet"), False)
    car.add(surf(np.array([[(x, 2.43 - .02 * (z - .3), z) for x in (-.80, .80)] for z in (.31, .965)]), flip=False), "trim", "vinyl", sw("vinyl"), False)
    # dashboard with a cowl over the instruments
    xs = np.linspace(-.84, .84, 13 if q.lod == 0 else 5); hump = lambda x: .034 * (sstep(.14, .22, x) - sstep(.54, .62, x))
    D = np.array([[(x, y, z + hump(x) * k) for y, z, k in ((-.93 + .10 * (x / .75) ** 2, .945, 0), (-.70, .955, .4), (-.535, .940, 1), (-.515, .915, 1), (-.545, .880, .4), (-.530, .72, 0), (-.60, .60, 0))] for x in xs]); A(surf(D), "dash", "dash", False, .55)
    hub = (.375, -.300, .845); steering_wheel(car, hub, 27)
    for x in (.375, -.375):
        seat(car, x, .02, .54, .33, .62, 15, True, "seat_f")
    seat(car, 0, .80, 1.17, .33, .56, 14, False, "seat_r")
    driver(car, (.375, .16, .545), hub, 27, target=1150)
    if q.lod == 0:                                                # luggage behind the back seat
        A(rbox((.56, .36, .36), .03, faces="xXyYZ").xf(place((.30, 1.95, .60), rz=8)), "cooler", "cooler", False, .5)
        A(rbox((.62, .34, .26), .09, faces="xXyYZ").xf(place((-.35, 1.85, .62), rz=-12)), "cloth", "duffel", False, .4)


def underside(car):
    q = car.q; n = {0: 16, 1: 7, 2: 4}[q.lod]
    P = np.array([[(x, y, .212 + (.03 if abs(y) > 2.3 else 0)) for x in (-.86, .86)] for y in (-2.50, -1.3, .8, 2.50)]); car.add(surf(P), "trim", "under", sw("under"), False)
    for y0, A in ((AX_F, ARCH_F), (AX_R, ARCH_R)):              # wheel housings
        a = pick(offset2(close(A), .0015)[: len(A)], .3, 180 / n); a = a[a[:, 1] > .2]
        S = np.array([[(x, p[0], p[1]) for x in (float(wp(y0)) + .001, .60)] for p in a]); g = surf(S)
        if (g.n * (np.array([.8, y0, HUB]) - g.v)).sum() < 0:
            g = g.flip()
        car.add(g, "trim", "under", sw("under"))
        c = np.vstack([[(.60, p[0], p[1]) for p in a], [(.60, y0, .21)]]); m = len(a); f = np.array([[i, i + 1, m] for i in range(m - 1)])
        g = Geo(c, np.repeat(X[None], m + 1, 0), c[:, 1:], f); e = np.cross(c[f[0, 1]] - c[f[0, 0]], c[f[0, 2]] - c[f[0, 0]])[0]
        g.f = g.f if e > 0 else g.f[:, ::-1]; car.add(g, "trim", "under", sw("under"))


def wheel(car_q=LOD0):
    """Left wheel, hub at the origin, outer face +x: white wall tyre and a full bright cover with vents."""
    c = Car(car_q); i, t, o = tyre(.343, .216, .192, .150, 40)
    c.add(i, "trim", "rubber", sw("rubber"), False); c.add(fold(t, 2 * math.pi * .343 / 8), "trim", "tread", "tread", False, dens=1.0); c.add(fold(o, 2 * math.pi * .343 / 2), "trim", "sidewall", "sidewall", False, dens=1.0)
    cover = [(.083, .1935), (.0905, .200), (.0965, .1955), (.092, .180), (.078, .160), (.074, .112), (.086, .093), (.090, .060), (.1035, .045), (.106, 0)]
    g = lathe(cover, 40, angle=42); g.uv = g.v[:, 1:] + .21; c.add(g, "trim", "hubcap", "hubcap", False, dens=1.7)
    c.add(lathe([(-.080, 0), (-.080, .15), (-.055, .19), (-.082, .194)][::1], 16, angle=80).flip() if False else lathe([(-.05, .0), (-.06, .15), (-.083, .196)], 16, angle=80), "trim", "blackmetal", sw("blackmetal"), False)
    return c


def build(q):
    car = Car(q)
    body_paint(car); glass(car); mouldings(car); bumper(car, True); bumper(car, False); front_end(car); rear_end(car); side_kit(car); roof_load(car); cabin(car); underside(car)
    return car


def wheels_at():
    return dict(wheel_fl=(.797, AX_F, HUB), wheel_fr=(-.797, AX_F, HUB), wheel_rl=(.797, AX_R, HUB), wheel_rr=(-.797, AX_R, HUB))


CH = dict(c=(.75, .75, .73), r=.12, m=1)
COL = dict(paint=dict(c=(.62, .56, .43), r=.16, coat=.6), wood=dict(c=(.2, .1, .045), r=.3), gap=(.008, .008, .008), glass=dict(c=(.02, .025, .03), r=.03, a=.55),
           chrome=CH, mirror=dict(c=(.8, .8, .8), r=.02, m=1), rubber=dict(c=(.018, .018, .018), r=.7), plastic=dict(c=(.025, .025, .026), r=.5), blackmetal=dict(c=(.02, .02, .02), r=.4), reflector=dict(c=(.7, .7, .7), r=.1, m=1),
           bulb=(.9, .9, .8), lens_clear=dict(c=(.9, .92, .95), r=.03, a=.18), lens_amber=dict(c=(.8, .25, .02), r=.05, a=.75), lens_corner=dict(c=(.8, .25, .02), r=.05, a=.75), lens_tail=dict(c=(.45, .01, .01), r=.05, a=.8), lens_red=(.4, .01, .01),
           plate=(.8, .8, .75), handlecup=(.03, .03, .03), exhaust=dict(c=(.2, .15, .1), r=.6, m=.6), cowl=(.02, .02, .02), board_a=dict(c=(.75, .68, .5), r=.2), board_b=dict(c=(.1, .35, .38), r=.2), fin=(.02, .02, .02), strap=(.03, .05, .12),
           vinyl=(.10, .055, .04), headliner=(.22, .18, .14), carpet=(.03, .02, .02), dash=(.05, .03, .025), cloth=(.12, .05, .04), driver=(.35, .3, .25), cooler=(.05, .15, .3), under=(.015, .014, .013), tread=(.02, .02, .02), sidewall=(.022, .022, .022), hubcap=dict(c=(.65, .65, .63), r=.2, m=1), grille_far=(.1, .1, .1))


NAME = "wagon"
CFG = NS(arch=[(AX_F, HUB, .41), (AX_R, HUB, .39)], y0=-2.66, y1=2.58, dust_top=.86, wake=.42, two=None, wiper=[(.50, .978, .06, .53), (-.13, .982, .06, .53)], ws_scale=1.76, y_front_glass=.24, z_band=1.285)
TINTS = [(0xc7, 0xa8, 0x78), (0xb9, 0x9a, 0x6c), (0xcd, 0xb4, 0x8c)]
VIEWS = dict(all=[((0, 0, .75), 8.8, 90, 3, 50), ((0, 0, .75), 7.6, 35, 5, 50), ((0, 0, .75), 7.6, 145, 8, 50), ((0, -.3, .75), 7, 0, 4, 60)],
             zoom=[((.55, -2.5, .62), 2.2, 32, 8, 50), ((.8, 2.4, .8), 2.4, 145, 12, 50), ((.8, -.3, 1.0), 2.6, 70, 10, 50), ((.9, -1.71, .4), 1.6, 70, 5, 50)],
             rear=[((.85, 2.45, .95), .9, 120, 20, 50), ((.8, 2.45, .95), .9, 160, 30, 50), ((.85, -.85, .95), .9, 60, 25, 50), ((.9, -2.45, .4), 1.0, 40, 8, 50)])

if __name__ == "__main__":
    import vehicles_make; vehicles_make.main("vehicles_wagon", sys.argv[1:])
