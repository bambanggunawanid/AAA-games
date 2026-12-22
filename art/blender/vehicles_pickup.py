"""Early 1990s compact pickup: single cab, flush lamps, black trim, tape stripes, a dirt bike and fruit crates in the bed."""
from vehicles_tex import *

AX_F, AX_R = -1.46, 1.33
HUB, WR = .335, .340
G2 = .0050
YC, YB, YE = .508, .524, 2.345                    # back of the cab, front and end of the bed
RAIL = 1.004                                      # top of the bed sides

zt = Spl((-2.34, .838), (-2.0, .886), (-1.45, .932), (-.85, .966), (-.2, .980), (.5, .984))
wp = Spl((-2.36, .786), (-2.0, .820), (-1.45, .838), (-.6, .846), (.5, .846), (1.4, .843), (2.37, .828))
zr = Spl((-.32, 1.532), (0, 1.566), (.30, 1.572), (.50, 1.560))
rise = Spl((-2.34, .018), (-1.6, .034), (-.9, .044), (.5, .02))
hood_x = lambda y: .700 + .030 * sstep(-2.3, -1.0, y)
hood_f = lambda x: -2.262 + .060 * (np.abs(x) / .7) ** 2
hood_r = lambda x: -.905 + .080 * (np.abs(x) / .7) ** 2
ARCH_F = superarc((AX_F, HUB), .398, .388, 2.35, -40, 220, 140)
ARCH_R = superarc((AX_R, HUB), .398, .378, 2.35, -40, 220, 140)


def _arch_d(y, z):
    a = (np.abs((y - AX_F) / .398) ** 2.35 + np.abs((z - HUB) / .388) ** 2.35) ** (1 / 2.35); b = (np.abs((y - AX_R) / .398) ** 2.35 + np.abs((z - HUB) / .378) ** 2.35) ** (1 / 2.35)
    return np.minimum((a - 1) * .392, (b - 1) * .387)


def Xs(y, z, lip=True):
    """Flank section: soft crease under the shoulder, flared arches."""
    top = np.where(y < .52, zt(np.minimum(y, .52)), RAIL + .02); s = wp(y) - .15 * (z - .64) ** 2 - .10 * hinge(z - .800, .008) - .42 * hinge(z - (top - .062), .007) - .28 * hinge(.345 - z, .014)
    return s + .0125 * (1 - sstep(.018, .072, _arch_d(y, z))) if lip else s


def _lower(p, lip=True):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; s = (x - Xs(y, z, lip)) * .98; t = z - (zt(y) + rise(y) * (1 - (x / .8) ** 2) + .008 * sstep(.62, .50, x)); f = ((-2.352 + .085 * (x / .8) ** 2 + .17 * np.maximum(z - .60, -.2)) - y) * .97; r = y - YC
    a = rmax(s, f, .062); a = rmax(a, r, .030); a = rmax(a, t, .032); return rmax(a, .235 - z, .02)


def _bed(p, lip=True):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; s = (x - Xs(y, z, lip)) * .98; a = rmax(s, YB - y, .003); a = rmax(a, y - (YE - .030 * (x / .8) ** 2 - .03 * (z - .6)), .045); a = rmax(a, z - RAIL, .016); return rmax(a, .30 - z, .02)


def _green(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; t = z - .955; s = (x - (wp(y) - .056 - .23 * t - .30 * t * t)) * .97; w = ((-.862 + .085 * (x / .7) ** 2 + 1.06 * (z - .975) - .06 * (z - .975) ** 2) - y) * .686; r = (y - (YC - .012 - .035 * (x / .7) ** 2 - .16 * (z - .96))) * .987; tp = z - (zr(y) - .042 * (x / .65) ** 2)
    a = rmax(s, tp, .052); a = rmax(a, w, .045); a = rmax(a, r, .050); return rmax(a, .92 - z, .01)


BODY, BED, GREEN = Field(_lower), Field(_bed), Field(_green)
BODY0, BED0 = Field(lambda p: _lower(p, False)), Field(lambda p: _bed(p, False))
DIAG, TOP, FACE, REAR, QUART, UP = View((1, 0, .55)), View((0, 0, 1)), View((.50, -1, .42), (1, 0, 0)), View((0, 1, .25), (-1, 0, 0)), View((1, .70, .30)), View((1, 0, .30))

ROOFV = View((0, .35, 1))                         # sees roof, screen pillars and the steep back of the cab equally well

# side view (y, z)
DOOR = rpoly([(-.845, .335), (.292, .335), (.292, 1.545), (-.845, 1.545)], [.050, .035, .01, .01])
W_D = rpoly([(-.655, 1.003), (.216, 1.003), (.216, 1.470), (-.198, 1.470)], [.035, .032, .032, .055])
_d = rpoly([(-.786, .930), (-.240, 1.508), (.362, 1.513), (.432, .930)], [0, .10, .060, 0], step=.01)         # rain gutter: runs where the side starts to turn
DRIP = _d[:np.argmin(np.linalg.norm(_d - (.432, .930), axis=1)) + 1]
UNDER_DRIP = dense(np.vstack([DRIP, [(.432, .80), (-.786, .80)]]), .01)


def screen(x0, z0, x1, z1, r, top, low):
    p = rpoly([(-x0, z0), (x0, z0), (x1, z1), (-x1, z1)], r); h = (p[:, 1] - z0) / (z1 - z0); u = (p[:, 0] / .68) ** 2; return np.stack([p[:, 0], p[:, 1] - u * (h * top + (1 - h) * low)], 1)


# front (x, z)
WSH = screen(.705, 1.003, .532, 1.492, .05, .040, .014)
GRILLE = rpoly([(-.392, .610), (.392, .610), (.392, .752), (-.392, .752)], .012)
HEADL = rpoly([(.412, .612), (.700, .612), (.700, .750), (.412, .750)], [.012, .018, .018, .012])
RGL = screen(.610, 1.040, .565, 1.440, .050, .040, .0)
GX = .640                                         # half width of the tailgate


def close(A):
    return dense(np.vstack([A, [(A[-1, 0], -.3), (A[0, 0], -.3)]]), .01)


def side(F, L):
    return F.on("+x", L)


def ccw_from(P, d):
    c = P.mean(0); a = np.cross(P - c, np.roll(P, -1, 0) - c).sum(0); return P if a @ np.asarray(d, float) > 0 else P[::-1]


def zring(F, z, a0, a1, n=50, c=(.40, -1.9)):
    sg = -1 if c[1] < 0 else 1; return F.polar((c[0], c[1], z), X, sg * Y, a0, a1, n)


def upright(F, y, z0, x1, c=(.40, .55)):
    P = F.polar((c[0], y, c[1]), X, Z, math.degrees(math.atan2(z0 - c[1], .45)) - 6, 91, 160); P = P[(P[:, 2] >= z0) | (P[:, 0] < .7)]; return P[P[:, 0] >= x1]


def tuck(y):
    return wp(y) - .056 - .010


def belt_loop(V=DIAG):
    y = np.linspace(-1.2, .90, 60); P = BODY.on("+z", np.stack([tuck(y), np.clip(y, -1.2, .44)], 1)); P[:, 1] = y; q = V.to2(P); q = np.vstack([q, [(q[-1, 0], -1.3), (q[0, 0], -1.3)]]); return V.from2(dense(q, .02), (P @ V.d).mean())


def corner_lamp():
    z0, z1 = .614, .748; a, b = zring(BODY, z0, 18, 66, 80), zring(BODY, z1, 18, 66, 80); g = lambda P: P[((P[:, 0] > .712) | (P[:, 1] > -2.20)) & (P[:, 1] < -2.105)]; a, b = g(a), g(b); t = np.linspace(0, 1, 12)[1:-1, None]; return np.vstack([a, a[-1] * (1 - t) + b[-1] * t, b[::-1], b[0] * (1 - t) + a[0] * t])


def tail_lamp():
    z0, z1 = .632, .902; c = (.40, 1.9); a, b = zring(BED, z0, 12, 78, 90, c), zring(BED, z1, 12, 78, 90, c); g = lambda P: P[(P[:, 0] > GX + .026) & (P[:, 1] > 2.262)]; a, b = g(a), g(b); t = np.linspace(0, 1, 14)[1:-1, None]; return np.vstack([a, a[-1] * (1 - t) + b[-1] * t, b[::-1], b[0] * (1 - t) + a[0] * t])


def body_paint(car):
    q = car.q; gr = 0 if q.roll else G2; kw = dict(q=q, grow=gr, dbg="body"); af, ar = side(BODY, close(ARCH_F)), side(BED, close(ARCH_R)); rg = (.0185, .036, .054, .0725) if q.lod == 0 else (); rf, rr = [side(BODY, offset2(close(ARCH_F), d)) for d in rg], [side(BED, offset2(close(ARCH_R), d)) for d in rg]
    din, dout = side(BODY, offset2(DOOR, -G2)), side(BODY, offset2(DOOR, G2)); belt = belt_loop(); out = {}; low = .250
    out["door"] = panel(BODY, DIAG, [din, belt], bare_k=(1,), Fg=BODY0, **kw)
    ys = np.linspace(-2.172 + G2, -.845 - G2, 60); bot = side(BODY, np.stack([ys, np.full(60, low)], 1)); top = BODY.on("+z", np.stack([hood_x(ys) + G2, ys], 1)); a, b = upright(BODY, ys[-1], low + .002, hood_x(ys[-1]) + G2 + .002), upright(BODY, ys[0], low + .002, hood_x(ys[0]) + G2 + .002)
    out["fender"] = panel(BODY, DIAG, [dense(np.vstack([bot, a, top[::-1], b[::-1]]), .02)], cut=[af, dout], guides=rf, fine_c=(0,), open_at=lambda m: m[:, 2] < low + .006, Fg=BODY0, **kw)
    # cab corner behind the door, runs in behind the bed
    c = (.40, .10); b = zring(BODY, low, 5, 70, 80, c); b = b[(b[:, 1] > .24) & (b[:, 0] > .70)]; b = np.vstack([side(BODY, np.array([[.23, low], [.236, low]])), b]); zz = np.linspace(low + .01, .955, 30); r = BODY.on("+y", np.stack([np.full(30, b[-1, 0]), zz], 1)); yt = np.linspace(.455, .23, 14); t = BODY.on("+z", np.stack([tuck(yt), yt], 1)); f = side(BODY, np.stack([np.full(30, .23), np.linspace(.95, low + .01, 30)], 1))
    out["corner"] = panel(BODY, QUART, [dense(np.vstack([b, r, t, f]), .02)], cut=[dout], fit=False, bare_k="all", **kw)
    sl = rpoly([(-.845 + G2, low - .002), (.236, low - .002), (.236, .335 - G2), (-.845 + G2, .335 - G2)], .004); out["sill"] = panel(BODY, View((1, 0, -.30)), [side(BODY, sl)], open_at=lambda m: m[:, 2] < low + .006, **kw)
    # bed side: flank, rear corner and rolled rail edge
    bz = .318; c = (.40, 1.9); b = zring(BED, bz, 2, 84, 90, c); b = b[(b[:, 1] > 2.0) & (b[:, 0] > GX + G2)]; b = np.vstack([side(BED, np.stack([np.linspace(YB + .008, b[0, 1] - .02, 40), np.full(40, bz)], 1)), b]); zz = np.linspace(bz + .01, RAIL - .012, 40); u = BED.on("+y", np.stack([np.full(40, GX + G2), zz], 1))
    yt = np.linspace(2.27, YB + .012, 60); t = BED.on("+z", np.stack([wp(yt) - .075, yt], 1)); k = BED.on("+z", np.array([[GX + G2, 2.300], [.69, 2.292]])); f = side(BED, np.stack([np.full(40, YB + .008), np.linspace(RAIL - .03, bz + .01, 40)], 1))
    out["bed"] = panel(BED, QUART, [dense(np.vstack([b, u, k, t, f]), .02)], cut=[ar, tail_lamp()], guides=rr, fit=False, fine_c=(0,), Fg=BED0, open_at=lambda m: (m[:, 2] < bz + .006) | (m[:, 2] > RAIL - .003), **kw)
    for k, (z, w) in out.items():
        car.add(z[0], "paint", "paint", k); car.add(w, "trim", "gap", sw("gap"))
    # hood
    x = np.linspace(-1, 1, 60); hf = np.stack([x * (hood_x(-2.22) - G2), hood_f(x * .7) + G2], 1); hr = np.stack([x[::-1] * (hood_x(-.9) - G2), hood_r(x * .7) - G2], 1); ys = np.linspace(hf[-1, 1], hr[0, 1], 40)[1:-1]; hl = np.vstack([hf, np.stack([hood_x(ys) - G2, ys], 1), hr, np.stack([-hood_x(ys[::-1]) + G2, ys[::-1]], 1)])
    z, w = panel(BODY, TOP, [BODY.on("+z", rpoly(hl, [.012 if i in (0, 59, 98, 157) else 0 for i in range(len(hl))]))], **kw); car.add(z[0], "paint", "paint", "hood", False, dens=.75); car.add(w, "trim", "gap", sw("gap"), False)
    # nose panel round grille and lamps
    cl = BODY.polar((0, -2.0, .55), -Y, Z, -2, 90, 200); cl = cl[(cl[:, 2] > .574) & (cl[:, 1] < hood_f(0) - G2)]; xs = np.linspace(0, hood_x(-2.22) + G2, 30); a = BODY.on("+z", np.stack([xs, hood_f(xs) - G2], 1)); yy = np.linspace(a[-1, 1], -2.172 - G2, 8); b = BODY.on("+z", np.stack([np.full(8, xs[-1]), yy], 1))
    c = upright(BODY, yy[-1], .576, xs[-1] + .003)[::-1]; d = zring(BODY, .574, 2, 85, 90); d = d[(d[:, 1] < yy[-1]) & (d[:, 0] > .40)]; e = BODY.on("-y", np.stack([np.linspace(.39, 0, 14), np.full(14, .574)], 1)); f = lambda L: BODY.on("-y", offset2(L, .003))
    z, w = panel(BODY, FACE, [dense(np.vstack([cl, a[1:], b[1:], c, d, e]), .015)], cut=[f(GRILLE), f(HEADL), corner_lamp()], fit=False, open_at=lambda m: (m[:, 0] < 1e-3) | (m[:, 2] < .577), **kw); car.add(z[0], "paint", "paint", "face"); car.add(w, "trim", "gap", sw("gap"))
    # tailgate with its rolled top
    tx = GX - G2; sd = BED.polar((tx, 2.0, .62), Y, Z, -20, 82, 200); sd = sd[(sd[:, 2] > .560) & (sd[:, 1] > 2.280)]; xs = np.linspace(-tx, tx, 40)
    tl = np.vstack([BED.on("+y", np.stack([xs, np.full(40, .550)], 1)), sd, BED.on("+z", np.stack([xs[::-1][1:-1], np.full(38, sd[-1, 1])], 1)), (sd * (-1, 1, 1))[::-1]])
    z, w = panel(BED, REAR, [dense(tl, .015)], open_at=lambda m: (m[:, 2] < .553) | (m[:, 1] < 2.284), **kw); car.add(z[0], "paint", "paint", "gate", False, dens=.85); car.add(w, "trim", "gap", sw("gap"), False)
    # roof with pillars, then the door frame and the panel behind it
    dl = GREEN.on("+x", DRIP); t = np.linspace(-1, 1, 40); fr = GREEN.on("-y", np.stack([t * dl[0, 0], np.full(40, .932)], 1)); rr_ = GREEN.on("+y", np.stack([-t * dl[-1, 0], np.full(40, .932)], 1))
    z, w = panel(GREEN, ROOFV, [dense(np.vstack([fr[1:-1], dl, rr_[1:-1], (dl * (-1, 1, 1))[::-1]]), .015)], cut=[GREEN.on("-y", WSH), GREEN.on("+y", RGL)], fit=False, bare_k="all", bare_c="all", ang=q.ang * 1.2, **kw); car.add(z[0], "paint", "paint", "roof", False, dens=.7)
    ud = side(GREEN, UNDER_DRIP); z, w = panel(GREEN, UP, [side(GREEN, offset2(DOOR, -G2)), ud], cut=[side(GREEN, W_D)], fit=False, bare_k=(1,), bare_c=(0,), ang=q.ang * 1.8, l1=.4, l2=.3, **kw); car.add(z[0], "paint", "paint", "frame_d"); car.add(w, "trim", "gap", sw("gap"))
    z, w = panel(GREEN, UP, [side(GREEN, rpoly([(.297, .8), (.60, .8), (.60, 1.7), (.297, 1.7)], 0)), ud], fit=False, bare_k=(1,), ang=q.ang * 1.8, l1=.4, l2=.3, **kw); car.add(z[0], "paint", "paint", "pillar"); car.add(w, "trim", "gap", sw("gap"))


def cab_back(car):
    q = car.q; xs = np.linspace(-.80, .80, {0: 11, 1: 5, 2: 3}[q.lod]); G = [BODY.on("+z", np.stack([xs, np.full(len(xs), y)], 1)) for y in (.425, .470, .492)]; w = np.column_stack([xs, np.full(len(xs), YC), np.full(len(xs), .935)]); G += [w, w * (1, 1, 0) + (0, 0, .28)]
    car.add(surf(np.stack(G, 1)), "paint", "paint", "cabback", False, dens=.35)


def glass(car):
    q = car.q; kw = dict(q=q, roll=0, skirt=0, off=-.008, fit=False); car.add(panel(GREEN, UP, [side(GREEN, offset2(W_D, .004))], **kw)[0][0], "glass", "glass", "gl_d")
    car.add(panel(GREEN, View((0, -1, .8), (1, 0, 0)), [GREEN.on("-y", offset2(WSH, .004))], **kw)[0][0], "glass", "glass", "gl_ws", False); car.add(panel(GREEN, View((0, 1, .2), (-1, 0, 0)), [GREEN.on("+y", offset2(RGL, .004))], **kw)[0][0], "glass", "glass", "gl_rw", False)


yf = lambda x, z: -2.352 + .085 * (np.asarray(x) / .8) ** 2 + .17 * (np.asarray(z) - .60)


def fittings(car):
    q = car.q; f = lambda L: ccw_from(BODY.on("-y", L), -Y); cl = ccw_from(corner_lamp(), nrm(np.array([1, -1, .1]))); tl = ccw_from(tail_lamp(), nrm(np.array([1, 1, .1])))
    if q.lod == 2:
        car.add(panel(BODY, View((0, -1, 0), (1, 0, 0)), [f(GRILLE)], q=q, off=.001, fit=False)[0][0], "trim", "grille_far", sw("grille_far"), False); car.add(panel(BODY, FACE, [f(HEADL)], q=q, off=.001, fit=False)[0][0], "trim", "reflector", sw("reflector")); car.add(panel(BODY, FACE, [cl], q=q, off=.001, fit=False)[0][0], "trim", "lens_amber", sw("lens_amber")); car.add(panel(BED, QUART, [tl], q=q, off=.001, fit=False)[0][0], "trim", "lens_red", sw("lens_red")); return
    dl = GREEN.on("+x", DRIP); dl = dl[(BODY(dl) > .006) & ((dl[:, 1] < .2) | (dl[:, 2] > 1.0))]; strip(car, GREEN, dl, [(-.008, -.003), (-.007, .006), (.004, .009), (.008, .003), (.008, -.003)] if q.lod == 0 else [(-.008, -.002), (0, .008), (.008, -.002)], "rubber", lmax=.4)
    y = np.linspace(-.838, .285, 60); P = GREEN.on("+x", np.stack([y, np.full(60, .985)], 1))          # belt weather strip
    for _ in range(14):
        P[:, 2] += np.clip((.007 - BODY(P)) * .8, -.006, .006); P = P - GREEN.normal(P) * GREEN(P)[:, None]
    strip(car, GREEN, P, [(-.009, .001), (-.006, .007), (.006, .007), (.009, .001)] if q.lod == 0 else dome(.018, .007), "rubber", lmax=.5)
    window_trim(car, GREEN, side(GREEN, W_D), surf="rubber", w=.008, h=.003); window_trim(car, GREEN, GREEN.on("-y", WSH), surf="rubber", mirror=False, w=.014, h=.005, rub=.014); window_trim(car, GREEN, ccw_from(GREEN.on("+y", RGL), Y), surf="rubber", mirror=False, w=.013, h=.005, rub=.012)
    # grille: black egg crate behind a slim bright frame
    strip(car, BODY, f(GRILLE), [(-.010, -.002), (-.008, .006), (-.001, .007), (.003, .002), (.003, -.028)] if q.lod == 0 else [(-.010, 0), (-.002, .007), (.003, -.02)], "blackmetal", closed=True, mirror=False, angle=40); xs = np.linspace(-.392, .392, 5 if q.lod == 0 else 3)
    car.add(surf(np.array([[(x, yf(x, z) + .055, z) for z in (.604, .758)] for x in xs])), "trim", "gap", sw("gap"), False); nb = 4 if q.lod == 0 else 2
    for z in np.linspace(.610, .752, nb + 2)[1:-1]:
        P = np.column_stack([xs, yf(xs, z) + .010, np.full(len(xs), z)]); h = .0065; car.add(sweep(P, -Y, [(-h, -.022), (-h, 0), (h, 0), (h, -.022)] if q.lod == 0 else [(-h, 0), (h, 0)], angle=50, cap=False), "trim", "plastic", sw("plastic"), False)
    if q.lod == 0:
        for x in np.linspace(-.392, .392, 10)[1:-1]:
            car.add(rbox((.007, .020, .140), .001, faces="xXy", seg=0).move((x, float(yf(x, .681)) + .024, .681)), "trim", "plastic", sw("plastic"), False)
        car.add(rbox((.110, .008, .034), .003, faces="xXyYzZ").move((0, float(yf(0, .681)) + .003, .681)), "trim", "chrome", sw("chrome"), False)
    # flush rectangular lamps, amber corner lenses, tall tail lamps
    P = f(HEADL); strip(car, BODY, P, [(-.006, -.001), (-.004, .003), (.002, .001), (.003, -.030)] if q.lod == 0 else [(-.006, 0), (.003, .003)], "blackmetal", closed=True, angle=40); x = .556; p = np.array([x, float(yf(x, .681)) + .006, .681]); n = nrm(np.array([.085 * 2 * x / .64 * .85, -1, .17])); headlamp(car, face_frame(p, n), rrect(.268, .126, .014, 3), "flush", depth=.062, rim=.004, rimh=.002, bulge=.012)
    car.add(panel(BODY, FACE, [cl], q=q, off=-.002, roll=0, fit=False)[0][0], "trim", "lens_corner", "lens_corner", dens=1.6); strip(car, BODY, cl, [(-.004, -.001), (0, .002), (.003, -.004)] if q.lod == 0 else [(-.004, 0), (.003, .002)], "blackmetal", closed=True)
    car.add(panel(BED, QUART, [tl], q=q, off=-.002, roll=0, fit=False)[0][0], "trim", "lens_tail", "lens_tail", dens=1.4); strip(car, BED, tl, [(-.006, -.001), (-.003, .004), (.003, -.004)] if q.lod == 0 else [(-.006, 0), (.003, .003)], "blackmetal", closed=True, angle=50)
    # rubbing strip along the flank, broken at the door and the bed gap
    y = np.linspace(-2.10, 2.25, 700); z = np.full(700, .612); L = np.stack([y, z], 1); of, or_ = ~inside(offset2(close(ARCH_F), .012), L), ~inside(offset2(close(ARCH_R), .012), L); e = .006; pr = [(-.016, 0), (-.013, .009), (.013, .009), (.016, 0)] if q.lod == 0 else dome(.032, .009)
    for m, F in (((y < -.845 - e) & of, BODY), ((y > -.845 + e) & (y < .292 - e), BODY), ((y > .292 + e) & (y < YC - .03), BODY), ((y > YB + .02) & or_, BED)):
        for r in runs(L, m, False):
            strip(car, F, side(F, r), pr, "rubber", lmax=.7)
    door_handle(car, BODY, .172, .8650, w=.120, surf="blackmetal"); base = GREEN.on("+x", np.array([[-.590, 1.010]]))[0]; shell_mirror(car, (.955, -.560, 1.075), (.172, .122, .078), stalk=base, mat="plastic", name="mirror", yaw=6)
    wiper(car, GREEN, (.44, .992), (.20, 1.062), (1, .15), .44); wiper(car, GREEN, (-.12, .994), (-.38, 1.062), (1, .08), .44)
    x = np.linspace(-.728, .728, 9 if q.lod == 0 else 5); C = np.array([[(a, hood_r(a) - .026 + b * .15) for b in (0, .35, 1)] for a in x]); s = C.shape; P = BODY.on("+z", C.reshape(-1, 2)); P[:, 2] -= np.tile([.015, .004, .001], s[0]) if q.lod == 0 else .007; car.add(surf(P.reshape(s[0], s[1], 3)), "trim", "cowl", "cowl", False, dens=.8)
    if q.lod == 0:
        car.add(tube([(.752, -1.02, .955), (.750, -1.00, 1.15), (.746, -.94, 1.50), (.742, -.89, 1.74)], np.array([.0045, .0022, .0018, .0014]), 5), "trim", "blackmetal", sw("blackmetal"), False)
        car.add(rbox((.20, .016, .038), .006, faces="xXYzZ").move((0, YE - .002, .900)), "trim", "blackmetal", sw("blackmetal"), False)


def bumpers(car):
    q = car.q; n = {0: 8, 1: 3, 2: 2}[q.lod]
    for front in (True, False):
        sg = -1 if front else 1; zc, X1, Y0, Y1, R = (.500, .846, 2.440, 2.02, .110) if front else (.455, .800, 2.420, 2.250, .060); bow = lambda x: Y0 - (.055 if front else .012) * (x / .74) ** 2; xs = np.linspace(0, X1 - R, {0: 5, 1: 3, 2: 2}[q.lod]); a = np.radians(np.linspace(90, 0, n + 1))[1:]; yc = bow(X1 - R) - R
        half_ = np.vstack([np.stack([xs, bow(xs)], 1), np.stack([X1 - R + R * np.cos(a) ** .9, yc + R * np.sin(a) ** .9], 1), [(X1 - .006, Y1)]]); full = np.vstack([(half_[1:] * (-1, 1))[::-1], half_]); P = np.column_stack([full[:, 0], sg * full[:, 1], np.full(len(full), zc)]); P = P if front else P[::-1]; t = frames(P, Z)[0]; N = np.cross(t, Z); N = N * np.sign((N * (P - (0, sg * 1.4, zc))).sum(1))[:, None]
        pr = {0: [(-.100, -.085), (-.104, -.030), (-.092, -.008), (-.034, .000), (-.028, -.006), (.012, -.006), (.018, .000), (.058, -.002), (.074, -.016), (.074, -.090)], 1: [(-.102, -.06), (-.090, -.004), (.060, -.002), (.074, -.07)], 2: [(-.100, 0), (.072, 0)]}[q.lod] if front else {0: [(-.070, -.10), (-.072, -.010), (-.062, .000), (.062, .000), (.074, -.012), (.074, -.150)], 1: [(-.070, -.06), (-.066, 0), (.070, 0), (.074, -.14)], 2: [(-.070, 0), (.070, 0)]}[q.lod]
        car.add(sweep(P, N, pr, angle=46, cap=q.lod < 2), "trim", "greybumper" if front else "chrome", "bumper_" + ("f" if front else "r"), False, dens=.7)
        if q.lod == 0 and front:
            for x in (.545, -.545):
                o = rrect(.150, .046, .008, 2); y = -bow(x) + .004; car.add(lens(o, .004, 1).xf(face_frame((x, y - .006, .494), nrm(np.array([.09 * np.sign(x), -1, 0])))), "trim", "lens_amber", "lens_turn", False, dens=1.2)
        if q.lod == 0:
            plate(car, face_frame((0, -Y0 - .010, .482), -Y) if front else face_frame((0, Y0 + .004, .452), Y), "plate")
            if not front:
                car.add(rbox((.62, .085, .006), .002, faces="xXyYZ", seg=0).move((0, 2.372, .532)), "trim", "rubber", sw("rubber"), False)
    if q.lod < 2:
        G = []
        for z, k in ((.245, .070), (.330, .030), (.560, .020)):
            a = zring(BODY, z, 9, 88, 8 if q.lod == 0 else 4); a = np.vstack([a, BODY.on("-y", np.array([[.28, z], [0, z]]))]); a[:, 1] = np.minimum(a[:, 1], -2.150); G.append(a - BODY.normal(a) * k * np.array([1, 1, 0]))
        G = np.stack(G, 1); G[0, :, 1] = -2.150; car.add(surf(G, flip=True), "trim", "plastic", "valance_f", dens=.4)


def bed_inside(car):
    q = car.q; fz, xi = .628, .742; y0, y1 = YB + .030, YE - .062
    A = lambda g, ch, mir=False, d=.55: car.add(g, "trim", "liner", ch, mir, dens=d)
    xs = np.linspace(-xi, xi, 2); A(surf(np.array([[(x, y, fz) for y in (y0, y1)] for x in xs])), "bed_floor")
    A(surf(np.array([[(xi - .004, y, z) for y in (y0, y1)] for z in (fz, RAIL - .004)])), "bed_wall", True); A(surf(np.array([[(x, y0, z) for x in xs] for z in (fz, RAIL - .004)]), flip=False), "bed_front"); A(surf(np.array([[(x, y1, z) for x in xs] for z in (fz, RAIL - .004)]), flip=True), "bed_back")
    P = np.array([[(x, y, RAIL + dz) for y in np.linspace(y0 - .02, y1 + .02, 2)] for x, dz in ((xi - .004, -.012), (xi + .004, .0015), (.775, .0015))])
    car.add(surf(P), "trim", "rubber", "rail", dens=.4)
    if q.lod == 2:
        return
    car.add(rbox((.17, .80, .21), .03, faces="xyYZ", seg=1 if q.lod == 0 else 0).move((xi - .075, AX_R, fz + .10)), "trim", "liner", "bed_box", dens=.45); car.add(surf(np.array([[(x, y0 - .021, z) for x in (-.80, .80)] for z in (.33, RAIL - .01)]), flip=True), "trim", "liner", "bed_back", False, dens=.4)
    if q.lod == 0:
        for y in (.72, 1.42, 2.12):                      # tie hooks
            car.add(tube([(xi + .005, y - .03, RAIL), (xi - .012, y - .03, RAIL - .030), (xi - .012, y + .03, RAIL - .030), (xi + .005, y + .03, RAIL)], .005, 5, cap=False), "trim", "chrome", sw("chrome"))


def bike(car, M):
    """Air-cooled single-cylinder dirt bike.  Local frame: front is -y, tyres on z = 0."""
    q = car.q; A = lambda g, sf, ch=None, d=1.0: car.add(g.xf(M), "trim", sf, ch or sw(sf), False, dens=d); L0 = q.lod == 0; s8 = 7 if L0 else 4
    if q.lod == 2:
        A(rbox((.20, 1.10, .34), .02, seg=0).move((0, .02, .72)), "bikered"); A(rbox((.05, 1.95, .55), .02, seg=0).move((0, 0, .33)), "rubber"); return
    for y, R, r in ((-.72, .345, .038), (.68, .325, .048)):
        a = np.linspace(0, 2 * math.pi, 28 if L0 else 14, endpoint=False); c = np.array([0, y, R]); T = np.stack([0 * a, np.cos(a), np.sin(a)], 1); A(tube(T * (R - r) + c, r, 7 if L0 else 4, True), "knobby", "knobby", .35); A(tube(T * (R - 2 * r - .004) + c, .011, 5 if L0 else 3, True), "chrome")
        A(lathe([(-.055, 0), (-.055, .030), (.055, .030), (.055, 0)], 8, "x", 40).move(c), "chrome")
        if L0:
            for i in range(9):
                t = i * math.pi / 9 + .1; d = np.array([0, math.cos(t), math.sin(t)]); w = np.array([0, -d[2], d[1]]) * .0016; e = d * (R - 2 * r); g = np.array([c - e - w, c + e - w, c + e + w, c - e + w]); A(Geo(np.vstack([g, g]), np.vstack([np.repeat(X[None], 4, 0), np.repeat(-X[None], 4, 0)]), np.vstack([g[:, 1:], g[:, 1:]]), [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]), "chrome")
    for sx in (1, -1):                                    # fork, swing arm, shocks
        A(tube([(sx * .085, -.72, .345), (sx * .085, -.565, .72)], .021, s8), "chrome"); A(tube([(sx * .085, -.572, .70), (sx * .085, -.455, .985)], .026, s8), "blackmetal"); A(tube([(sx * .070, .06, .42), (sx * .075, .68, .325)], .019, s8), "blackmetal")
        if L0:
            A(tube([(sx * .085, .46, .36), (sx * .085, .26, .74)], .023, 7), "chrome"); A(tube([(sx * .045, -.44, .93), (sx * .085, .02, .70), (sx * .07, .46, .80)], .013, 5, cap=False), "bikeframe")
    A(tube([(0, -.46, .92), (0, -.30, .42), (0, .02, .28), (0, .10, .42)], .017, s8), "bikeframe"); A(tube([(-.40, -.30, 1.115), (-.29, -.355, 1.105), (-.10, -.445, 1.040), (.10, -.445, 1.040), (.29, -.355, 1.105), (.40, -.30, 1.115)], .011, s8), "blackmetal")
    for sx in (1, -1):
        A(tube([(sx * .405, -.298, 1.116), (sx * .295, -.352, 1.106)], .017, s8), "rubber")
    A(rbox((.185, .30, .23), .045, seg=1 if L0 else 0).move((0, -.06, .425)), "alloy", "engine", .8); A(rbox((.165, .150, .185), .02, seg=1 if L0 else 0).xf(place((0, -.165, .625), rx=12)), "fins", "cyl", .9)
    tank = lambda p: smin([ell(p, (0, -.235, .905), (.115, .225, .098)), ell(p, (.085, -.335, .845), (.062, .125, .098)), ell(p, (-.085, -.335, .845), (.062, .125, .098))], .05); A(iso(tank, (-.18, -.50, .70), (.18, .03, 1.04), .017, 300 if L0 else 90), "bikered", "tank", .8)
    A(rbox((.175, .66, .085), .038, seg=1 if L0 else 0).xf(place((0, .235, .885), rx=2)), "vinylblack", "bseat", .5)
    for c, R, a0, a1, w in (((0, -.70, .345), .455, 62, 140, .112), ((0, .60, .40), .465, 40, 106, .130)):              # mudguards
        a = np.radians(np.linspace(a0, a1, 8 if L0 else 4)); P = np.stack([0 * a, c[1] + R * np.cos(a), c[2] + R * np.sin(a)], 1); N = np.stack([0 * a, np.cos(a), np.sin(a)], 1); pr = [(-w / 2, -.022), (-w * .32, .004), (w * .32, .004), (w / 2, -.022)]; g = sweep(P, N, pr, angle=70, cap=False); A(g, "bikered"); A(g.flip().move((0, 0, -.003)), "plastic")
    n = nrm(np.array([0, -1, .30])); o = rrect(.200, .215, .030, 2); f = Geo(np.column_stack([np.vstack([o, [[0, 0]]]), np.zeros(len(o) + 1)]), np.repeat(Z[None], len(o) + 1, 0), np.vstack([o, [[0, 0]]]) + (.1, .1075), [[i, (i + 1) % len(o), len(o)] for i in range(len(o))])
    A(f.xf(face_frame((0, -.560, .985), n)), "number", "number", 1.2); A(f.flip().xf(face_frame((0, -.557, .985), n)), "plastic")
    if L0:
        A(tube([(.05, -.24, .60), (.13, -.27, .52), (.135, -.05, .36), (.135, .18, .52), (.120, .40, .74), (.115, .72, .80)], np.array([.018, .020, .022, .026, .036, .032]), 8), "exhaust"); A(tube([(0, .05, .28), (.18, .06, .27)], .012, 5), "blackmetal")


def crate(car, c, size, rz, name, fruit=True):
    """Slatted fruit crate."""
    q = car.q; w, d, h = size; M = place(c, rz=rz); A = lambda g: car.add(g.xf(M), "trim", "crate", name, False, dens=.6)
    if q.lod == 2:
        car.add(rbox((w, d, h), .002, faces="xXyYZ", seg=0).move((0, 0, h / 2)).xf(M), "trim", "crate", name, False, dens=.6); return
    ns = 3; sh = h / ns
    for i in range(ns):
        z = (i + .5) * sh
        for sx in (1, -1):
            A(rbox((.010, d, sh * .80), .002, faces="xXYyZ", seg=0).move((sx * w / 2, 0, z)))
        for sy in (1, -1):
            A(rbox((w, .010, sh * .80), .002, faces="xXyYZ", seg=0).move((0, sy * d / 2, z)))
    car.add(surf(np.array([[(x, y, h * .62) for y in (-d / 2, d / 2)] for x in (-w / 2, w / 2)])).xf(M), "trim", "gap", sw("gap"), False)
    if fruit:
        rng = np.random.default_rng(int(abs(c[0] * 100)) + 3); r = .041
        for i in range(int(w / (2 * r))):
            for j in range(int(d / (2 * r))):
                if q.lod == 0 or (i + j) % 2 == 0:
                    x, y = (i + .5) * 2 * r - w / 2 + .010, (j + .5) * 2 * r - d / 2 + .012; e = ellipsoid((0, 0, 0), (r, r, r * .96), 6 if q.lod == 0 else 5, 4 if q.lod == 0 else 3); e = Geo(e.v, e.n, e.uv, e.f[e.v[e.f][:, :, 2].max(1) > -.3 * r]); car.add(e.move((x + rng.uniform(-.004, .004), y + rng.uniform(-.004, .004), h * .84 + rng.uniform(-.012, .016))).xf(M), "trim", "orange", sw("orange"), False)


def load(car):
    q = car.q; fz = .630; M = place((.200, 1.425, fz), ry=-5.0, rz=11.0); M[:3, :3] *= .83; bike(car, M); crate(car, (-.420, .870, fz), (.46, .36, .30), 4, "crate_a"); crate(car, (-.430, 1.290, fz), (.46, .36, .30), -6, "crate_b")
    crate(car, (-.415, .880, fz + .302), (.44, .34, .24), -9, "crate_c", False)
    if q.lod == 0:
        a, b = (M @ np.array([.20, -.40, 1.06, 1]))[:3], (M @ np.array([-.20, -.40, 1.06, 1]))[:3]; sx = .725
        for p, e in ((a, (sx, .72, RAIL - .03)), (b, (-sx, .72, RAIL - .03)), ((M @ np.array([.07, .42, .78, 1]))[:3], (sx, 2.12, RAIL - .03)), ((M @ np.array([-.07, .42, .78, 1]))[:3], (-sx, 2.12, RAIL - .03))):
            e = np.array(e); t = nrm(e - p); n = nrm(np.cross(t, np.cross(Z, t))); g = sweep([p, (p + e) / 2, e], n, [(-.014, 0), (.014, 0)], angle=90, cap=False); car.add(g, "trim", "strap", sw("strap"), False); car.add(g.flip(), "trim", "strap", sw("strap"), False)


def cabin(car):
    q = car.q
    if q.lod == 2:
        return
    A = lambda g, sf, ch, mir=True, d=.35: car.add(g, "trim", sf, ch, mir, dens=d); lo = LOD1; ys = np.linspace(-.72, .44, 5 if q.lod == 0 else 3)
    A(surf(np.array([[(float(wp(y)) - k, y, z) for k, z in ((.095, .30), (.100, .90), (.075, .965), (.058, .982))] for y in ys]), flip=True), "vinyl", "cards"); ud = side(GREEN, UNDER_DRIP); A(panel(GREEN, UP, [ud], cut=[side(GREEN, offset2(W_D, .012))], q=lo, off=-.034, roll=0, fit=False, ang=60, l1=.8, l2=.5)[0][0].flip(), "vinyl", "pillars")
    dl = GREEN.on("+x", DRIP); t = np.linspace(-1, 1, 40); fr = GREEN.on("-y", np.stack([t * dl[0, 0], np.full(40, .932)], 1)); rr = GREEN.on("+y", np.stack([-t * dl[-1, 0], np.full(40, .932)], 1))
    A(panel(GREEN, ROOFV, [dense(np.vstack([fr[1:-1], dl, rr[1:-1], (dl * (-1, 1, 1))[::-1]]), .015)], cut=[GREEN.on("-y", offset2(WSH, .012)), GREEN.on("+y", offset2(RGL, .012))], q=lo, off=-.034, roll=0, fit=False, ang=50, l1=.7, l2=.5)[0][0].flip(), "headliner", "lining", False)
    car.add(surf(np.array([[(x, y, .33) for x in (-.76, .76)] for y in (-.95, .47)]), flip=True), "trim", "carpet", sw("carpet"), False); car.add(surf(np.array([[(x, .458, z) for x in (-.74, .74)] for z in (.33, 1.02)])), "trim", "vinyl", sw("vinyl"), False)
    xs = np.linspace(-.72, .72, 11 if q.lod == 0 else 5); hump = lambda x: .032 * (sstep(.14, .22, x) - sstep(.50, .58, x)); D = np.array([[(x, y, z + hump(x) * k) for y, z, k in ((-.83 + .085 * (x / .7) ** 2, .965, 0), (-.63, .975, .4), (-.475, .958, 1), (-.455, .930, 1), (-.485, .895, .4), (-.470, .74, 0), (-.54, .60, 0))] for x in xs]); A(surf(D), "dash_grey", "dash", False, .55)
    hub = (.355, -.245, .885); steering_wheel(car, hub, 27, .185); seat(car, 0, .02, 1.28, .36, .60, 14, False, "seat_f")
    for x in (.355, -.355):
        A(rbox((.25, .085, .16), .035, faces="xXyYZz", seg=1 if q.lod == 0 else 0).xf(place((x, .405, 1.165), rx=-12)), "cloth", "rest", False, .45)
    driver(car, (.355, .155, .585), hub, 27, .185, 1200, 11)


def underside(car):
    q = car.q; n = {0: 14, 1: 7, 2: 4}[q.lod]; car.add(surf(np.array([[(x, y, z) for x in (-.74, .74)] for y, z in ((-2.20, .30), (-1.0, .265), (.50, .265), (2.28, .36))])), "trim", "under", sw("under"), False)
    for y0, A, F in ((AX_F, ARCH_F, BODY), (AX_R, ARCH_R, BED)):
        a = pick(offset2(close(A), .0015)[: len(A)], .3, 180 / n); a = a[a[:, 1] > .24]; g = surf(np.array([[(x, p[0], p[1]) for x in (float(Xs(p[0:1], p[1:2])[0]) - .010, .52)] for p in a])); g = g.flip() if (g.n * (np.array([.7, y0, HUB]) - g.v)).sum() < 0 else g; car.add(g, "trim", "under", sw("under"))
        c = np.vstack([[(.52, p[0], p[1]) for p in a], [(.52, y0, .24)]]); m = len(a); f = np.array([[i, i + 1, m] for i in range(m - 1)]); e = np.cross(c[f[0, 1]] - c[f[0, 0]], c[f[0, 2]] - c[f[0, 0]])[0]; car.add(Geo(c, np.repeat(X[None], m + 1, 0), c[:, 1:], f if e > 0 else f[:, ::-1]), "trim", "under", sw("under"))
    if q.lod == 0:
        car.add(tube([(.42, 1.30, .33), (.46, 1.86, .30), (.52, 2.24, .285), (.54, 2.41, .275)], .024, 9, cap=False), "trim", "exhaust", sw("exhaust"), False); car.add(lathe([(-.05, .0205), (0, .0205), (0, .024)], 9, "y").move((.54, 2.41, .275)), "trim", "gap", sw("gap"), False)


def wheel(q=LOD0):
    """Styled steel wheel: eight windows, black centre cap."""
    c = Car(q); i, t, o = tyre(WR, .210, .193, .150, 40)
    c.add(i, "trim", "rubber", sw("rubber"), False); c.add(fold(t, 2 * math.pi * WR / 8), "trim", "tread", "tread", False, dens=.9); c.add(fold(o, 2 * math.pi * WR / 2), "trim", "sidewall", "sidewall", False, dens=.9)
    g = lathe([(.080, .194), (.092, .201), (.097, .197), (.090, .184), (.056, .176), (.040, .162), (.052, .110), (.060, .086), (.072, .066), (.072, .046)], 40, angle=45); g.uv = g.v[:, 1:] + .21; c.add(g, "trim", "steelwheel", "steelwheel", False, dens=1.5)
    c.add(lathe([(.068, .048), (.092, .046), (.099, .038), (.101, 0)], 20, angle=50), "trim", "blackmetal", sw("blackmetal"), False); c.add(lathe([(-.05, 0), (-.058, .15), (-.074, .197)], 14, angle=80), "trim", "blackmetal", sw("blackmetal"), False); return c


def build(q):
    car = Car(q); body_paint(car); cab_back(car); glass(car); fittings(car); bumpers(car); bed_inside(car); load(car); cabin(car); underside(car); return car


def wheels_at():
    return dict(wheel_fl=(.712, AX_F, HUB), wheel_fr=(-.712, AX_F, HUB), wheel_rl=(.712, AX_R, HUB), wheel_rr=(-.712, AX_R, HUB))


# ------------------------------------------------------------------------------------------------ surfaces of its own
def stripes(c):
    """Sun-bleached tape stripes that sweep up along the flank: coverage and colour."""
    y, z = c.y, c.z; zc = .712 + .030 * sstep(-2.1, 1.0, y); m = np.zeros(c.n); col = np.repeat(lin(224, 150, 62)[None], c.n, 0); flank = (np.abs(c.N[:, 0]) > .75) & (z < .84); worn = c.tri("cloud", 5.0) > .20 + .10 * c.tri("grit", 3.0)
    for off_, w, rgb, y0 in ((.030, .0115, (232, 178, 84), -1.95), (.004, .0105, (216, 110, 48), -1.80), (-.020, .0080, (164, 58, 40), -1.65)):
        k = cov(np.abs(z - zc - off_) - w, .0010) * cov(y0 + .15 * (z - zc) / .05 - y, .004) * cov(y - 2.24, .003) * flank; m = np.maximum(m, k); col = np.where((k > .02)[:, None], lin(*rgb)[None], col)
    return m * worn * .96, col


def p_greybumper(c):
    r = flat((94, 93, 91), .50, 0, .10)(c)
    if not c.sw:
        b, bc, chip = nose(c); r["base"] = lerp(lerp(r["base"], np.repeat(lin(168, 164, 156)[None], c.n, 0), chip), bc, b); mid = cov(np.abs(c.z - .492) - .018, .002); r["base"] = lerp(r["base"], np.repeat(lin(44)[None], c.n, 0), mid * .85)
    return r


def p_liner(c):
    a = np.where(np.abs(c.N[:, 2]) > .6, c.x, c.y + c.x); s = np.abs(((a / .066) % 1) * 2 - 1); r = sstep(.38, .62, s); m, g = c.uvn("cloud", 1.5), c.uvn("grit", 2); d = np.clip(.10 + .50 * m * g + .22 * (1 - r) * m, 0, .8) * np.where(c.N[:, 2] > .6, 1, .55); scr = np.clip((c.noise("line", c.y * .4, c.x * 2.3) - .86) * 7, 0, 1) * (m > .5) * .4
    return dict(base=lerp(lerp(np.repeat(lin(46, 46, 47)[None], c.n, 0), np.repeat(lin(120, 118, 114)[None], c.n, 0), scr), np.repeat(DUST[None], c.n, 0), d), rough=.62 + .3 * d, metal=c.full(0.0), h=.006 * r)


def p_crate(c):
    al = np.where(np.abs(c.N[:, 0]) > .6, c.y, c.x); col, v = wood(c, al, c.z + 3.1 * h01(np.floor(c.z / .10), np.floor(al * 0), 9), (128, 96, 62), (204, 170, 124), .8); m = c.uvn("cloud", 4); ends = c.N[:, 2] > .6; col = np.where(ends[:, None], col * .85, col); st = c.uvn("blot", 2) > .82; col = lerp(col, col * .6, st * .5)
    return dict(base=col * (.9 + .15 * m)[:, None], rough=c.full(.82), metal=c.full(0.0))


def p_number(c):
    u, v = c.uv[:, 0], c.uv[:, 1]; k = cov(text(u, v, "7", .10, .110, .125, .62, .3, .11), .0012); m = c.uvn("cloud", 4); B = lerp(np.repeat(lin(236, 186, 62)[None], c.n, 0) * (.9 + .12 * m)[:, None], np.repeat(lin(34)[None], c.n, 0), k); return dict(base=lerp(B, np.repeat(DUST[None], c.n, 0), .12 + .3 * m * c.uvn("grit", 3)), rough=c.full(.42), metal=c.full(0.0))


def p_fins(c):
    s = np.abs(((c.z / .017) % 1) * 2 - 1); k = sstep(.35, .55, s); return dict(base=lerp(np.repeat(lin(48)[None], c.n, 0), np.repeat(lin(168, 166, 162)[None], c.n, 0), k), rough=c.full(.45), metal=.7 * k, h=.008 * k)


def p_knobby(c):
    u, v = c.uv[:, 0], c.uv[:, 1]; k = (np.abs(((u / .034) % 1) - .5) < .32) * (np.abs(((v / .024) % 1) - .5) < .34) * 1.0; m = c.uvn("grit", 2); return dict(base=lerp(np.repeat(lin(36)[None], c.n, 0), np.repeat(lin(62, 58, 54)[None], c.n, 0), k) * (.85 + .3 * m)[:, None], rough=c.full(.9), metal=c.full(0.0), h=.008 * ndi.uniform_filter1d(k, 1))


NAME = "pickup"
CFG = NS(arch=[(AX_F, HUB, .40), (AX_R, HUB, .39)], y0=-2.36, y1=2.34, dust_top=.92, wake=.45, two=None, decal=stripes, wiper=[(.44, .992, .06, .50), (-.12, .994, .06, .50)], ws_scale=1.45, y_front_glass=.35, z_band=1.415)
TINTS = [(0x55, 0x70, 0x8a), (0x8c, 0x3b, 0x2c), (0x6f, 0x7a, 0x55), (0xd6, 0xd0, 0xc0), (0x3f, 0x4a, 0x50)]
PAINTERS = dict(greybumper=p_greybumper, liner=p_liner, crate=p_crate, steelwheel=p_steel(), number=p_number, fins=p_fins, knobby=p_knobby, orange=flat((222, 126, 44), .48, 0, .02, .25), bikered=flat((196, 58, 38), .28, 0, .10), bikeframe=flat((46, 48, 52), .35, .2, .08), alloy=flat((150, 148, 144), .42, .8, .16), vinylblack=flat((44, 42, 42), .55, 0, .14),
                dash_grey=flat((62, 60, 60), .62, 0, .08), sidewall=tyre_paint(None), driver=driver_paint((86, 112, 122), (62, 84, 94), (176, 128, 96), (44, 36, 32), (96, 86, 70), True), cloth=cloth_paint((86, 88, 94), (62, 64, 70)), vinyl=flat((64, 62, 62), .62), headliner=flat((140, 138, 134), .9))
COL = dict(paint=dict(c=(.10, .17, .26), r=.16, coat=.6), gap=(.008, .008, .008), glass=dict(c=(.02, .025, .03), r=.03, a=.55), chrome=dict(c=(.75, .75, .73), r=.12, m=1), rubber=(.018, .018, .018), plastic=(.025, .025, .026), blackmetal=(.02, .02, .02), reflector=dict(c=(.7, .7, .7), r=.1, m=1), lens_clear=dict(c=(.9, .92, .95), r=.03, a=.18), lens_amber=(.8, .25, .02), lens_corner=(.8, .25, .02), lens_tail=(.45, .01, .01), lens_red=(.4, .01, .01), greybumper=(.12, .12, .12), plate=(.8, .8, .75), handlecup=(.03, .03, .03), cowl=(.02, .02, .02), liner=(.03, .03, .03), crate=(.5, .33, .16), orange=(.8, .25, .02), bikered=(.5, .04, .02), under=(.015, .014, .013), vinyl=(.06, .06, .06), cloth=(.1, .1, .12), driver=(.35, .3, .25), steelwheel=dict(c=(.5, .5, .5), r=.3, m=.6), knobby=(.03, .03, .03), number=(.8, .5, .05))
VIEWS = dict(all=[((0, 0, .8), 8.0, 90, 3, 50), ((0, 0, .8), 7.0, 35, 5, 50), ((0, 0, .8), 7.0, 145, 8, 50), ((0, -.3, .8), 6.4, 0, 4, 55)],
             zoom=[((.45, -2.2, .65), 2.0, 30, 8, 50), ((.6, 1.7, 1.0), 2.8, 135, 14, 50), ((.7, -.2, 1.15), 2.2, 65, 8, 50), ((.8, -1.46, .45), 1.6, 70, 5, 50)])
