"""Parts shared by the Duskline vehicles: mouldings, lamps, wheels, mirrors, handles, wipers, seats, driver, plates.

Every function adds pieces to a `Car` (see vehicles_lib).  Slots: paint | trim | glass.  `surf` names what a piece is made
of; vehicles_tex.py paints each surf procedurally.  Charts called "sw:<surf>" share one small swatch of the atlas.
"""
from vehicles_lib import *


def rrect(w, h, r, n=4, c=(0, 0)):
    """Rounded rectangle outline, counter-clockwise, few points: 4 * (n + 1)."""
    r = min(r, .499 * w, .499 * h); out = []
    for cx, cy, a0 in ((w / 2 - r, -h / 2 + r, -90), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180)):
        a = np.radians(np.linspace(a0, a0 + 90, n + 1)); out.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))
    return np.vstack(out) + np.asarray(c, float)


def sw(surf):
    return "sw:" + surf


# ------------------------------------------------------------------------------------------------ mouldings on a master surface
def strip(car, F, P, prof, surf="chrome", chart=None, closed=False, lmax=.30, mirror=True, off=0.0, cap=True, angle=60, scale_ends=False, fine=1.0):
    """Moulding that follows a dense curve lying on F."""
    q = car.q; k = {0: 1, 1: 2.2, 2: 5}[q.lod]
    path = pick(P, lmax * k, q.aloop * 1.15 * fine, closed); N = F.normal(path)
    sc = None
    if scale_ends and not closed and len(path) > 2:
        sc = np.ones(len(path)); sc[0] = sc[-1] = .45
    g = sweep(path + N * off, N, prof, closed, cap, angle, sc)
    car.add(g, "trim", surf, chart or sw(surf), mirror)


def dome(w, h, n=2):
    """Half-round profile, w wide and h high, drawn so that it faces outward."""
    if n == 2:
        return [(-w / 2, 0), (0, h), (w / 2, 0)]
    if n == 3:
        return [(-w / 2, 0), (-w / 4, h), (w / 4, h), (w / 2, 0)]
    a = np.linspace(180, 0, n + 1); return [(w / 2 * math.cos(math.radians(t)), h * math.sin(math.radians(t))) for t in a]


def window_trim(car, F, P, surf="chrome", mirror=True, glass_depth=.008, w=.010, h=.004, rub=.010):
    """Bright reveal moulding plus the black rubber that carries the glass.  P: dense closed curve, window on its left."""
    q = car.q
    if q.lod == 2:
        return
    pr = [(-w, -.001), (-w * .45, h), (0, h * .35)] if q.lod == 0 else [(-w, 0), (0, h * .3)]
    path = pick(P, .32 if q.lod == 0 else .9, 24 if q.lod == 0 else 46, True); N = F.normal(path)
    if surf:
        car.add(sweep(path, N, pr, True, angle=70), "trim", surf, sw(surf), mirror)
    car.add(sweep(path, N, [(0, h * .35 if surf else .001), (rub, -glass_depth)], True, angle=70), "trim", "rubber", sw("rubber"), mirror)


# ------------------------------------------------------------------------------------------------ lamps
def bowl(outline, depth, back=.45, rings=3, squash=1.0):
    """Reflector dish from a (n,2) outline: local x right, y up, z towards the viewer (0 at the rim)."""
    o = np.asarray(outline, float); c = o.mean(0); rr = []
    for i in range(rings + 1):
        t = i / rings; s = 1 - (1 - back) * t ** 1.6 if back < 1 else 1; z = -depth * math.sin(t * math.pi / 2) ** 1.0
        circ = nrm(o - c) * np.linalg.norm(o - c, axis=1).min(); m = t ** 2
        rr.append(np.column_stack([c + ((o - c) * (1 - m) + circ * m) * s, np.full(len(o), z)]))
    ctr = np.column_stack([np.repeat(c[None], len(o), 0), np.full(len(o), -depth * 1.0)])
    P = np.stack(rr + [ctr]); g = surf(P, closed_j=True); mid = np.array([*c, 0.0])
    if (g.n[len(o) // 2 * 0 + 0] @ (mid - g.v[0])) < 0:
        g = g.flip()
    g.uv = g.v[:, :2] - o.min(0)
    return g


def lens(outline, bulge, rings=2, sag=1.0):
    """Slightly domed cover glass for an outline."""
    o = np.asarray(outline, float); c = o.mean(0); rr = []
    for i in range(rings + 1):
        t = i / (rings + 0.0); rr.append(np.column_stack([c + (o - c) * max(1 - t, 1e-4), np.full(len(o), bulge * (1 - (1 - t) ** 2))]))
    P = np.stack(rr); r = np.linalg.norm(o - c, axis=1).mean()
    g = surf(P, closed_j=True); n = np.column_stack([2 * bulge / (r * r) * (g.v[:, :2] - c), np.ones(len(g.v))]); g.n = nrm(n)
    tn = np.cross(g.v[g.f[:, 1]] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]])[:, 2]
    if tn.sum() < 0:
        g.f = g.f[:, ::-1]
    g.uv = g.v[:, :2] - o.min(0)
    return g


def face_frame(p, n, up=Z):
    """Matrix whose local z is the outward direction n, local y is up: for lamps, plates, badges."""
    n = nrm(n); r = nrm(np.cross(up, n)); u = np.cross(n, r); M = np.eye(4); M[:3, 0] = r; M[:3, 1] = u; M[:3, 2] = n; M[:3, 3] = p
    return M


def rim_ring(outline, w, h, inner=.004):
    """Bright bezel around a lamp outline in the local lamp frame."""
    o = np.asarray(outline, float); P = np.column_stack([o, np.zeros(len(o))])
    return sweep(P, np.repeat(Z[None], len(o), 0), [(-w, -h * .6), (-w * .75, h * .7), (-w * .2, h), (inner, -h * .3)], True, angle=80)


def headlamp(car, M, outline, name, depth=.07, rim=.009, rimh=.007, bulge=.010, mirror=True, rings=3):
    q = car.q; o = np.asarray(outline, float)
    if q.lod == 2:
        g = lens(o[::3], .002, 1).xf(M); car.add(g, "trim", "reflector", sw("reflector"), mirror); return
    if q.lod == 1:
        o = o[::2]
    if q.lod == 0:
        car.add(rim_ring(o, rim, rimh).xf(M), "trim", "chrome", sw("chrome"), mirror)
        car.add(bowl(o, depth, .5, rings).xf(M), "trim", "reflector", "refl_" + name, mirror)
        b = ellipsoid((0, 0, 0), (.013, .013, .020), 8, 5); b = b.move((*o.mean(0), -depth * .62)).xf(M); car.add(b, "trim", "bulb", sw("bulb"), mirror)
    else:
        car.add(bowl(o, depth * .5, .7, 1).xf(M), "trim", "reflector", "refl_" + name, mirror)
    car.add(lens(o, bulge, 2 if q.lod == 0 else 1).xf(M), "glass", "lens_clear", "lens_" + name, mirror, dens=1.6)


# ------------------------------------------------------------------------------------------------ licence plate
def plate(car, M, chart="plate", w=.305, h=.153, frame=True, mirror=False):
    q = car.q; o = rrect(w, h, .012, 3 if q.lod == 0 else 1)
    f = Geo(np.column_stack([np.vstack([o, [[0, 0]]]), np.full(len(o) + 1, .0025)]), np.repeat(Z[None], len(o) + 1, 0),
            np.vstack([o, [[0, 0]]]) + (w / 2, h / 2), np.array([[i, (i + 1) % len(o), len(o)] for i in range(len(o))]))
    car.add(f.xf(M), "trim", "plate", chart, mirror, dens=1.5)
    if frame and q.lod == 0:
        car.add(sweep(np.column_stack([o, np.zeros(len(o))]), np.repeat(Z[None], len(o), 0), [(-.008, -.003), (-.006, .005), (.004, .0045), (.005, .0025)], True, angle=50).xf(M),
                "trim", "chrome", sw("chrome"), mirror)


# ------------------------------------------------------------------------------------------------ handles, mirrors, wipers
def door_handle(car, F, y, z, w=.135, kind="pull", surf="chrome"):
    """Pull handle on its recessed dish, with the key cylinder."""
    q = car.q
    if q.lod == 2:
        return
    P = F.on("+x", np.array([[y, z]])); n = F.normal(P)[0]; M = face_frame(P[0], n); p = P[0]
    if q.lod == 1:
        car.add(rbox((w, .024, .018), .006, seg=0, faces="XyYZ").move((0, 0, .008)).xf(M), "trim", surf, sw(surf)); return
    o = rrect(w * 1.02, .034, .012, 3); g = bowl(o, .013, .8, 2); car.add(g.move((0, 0, .0012)).xf(M), "trim", "handlecup", sw("handlecup"))
    car.add(sweep(np.column_stack([o, np.zeros(len(o))]), np.repeat(Z[None], len(o), 0), dome(.006, .0022), True, angle=70).move((0, 0, .0005)).xf(M), "trim", surf, sw(surf))
    x = np.linspace(-.5, .5, 7); bow = .014 + .008 * np.cos(x * math.pi)
    path = np.column_stack([x * w * .94, np.full(7, .004), bow])
    pr = [(.0085, -.0045), (.0095, .001), (.004, .005), (-.006, .0045), (-.0098, -.001), (-.0085, -.0045)][::-1]
    car.add(sweep(path, Z, pr, angle=60).xf(M), "trim", surf, sw(surf))
    k = lathe([(-.002, .0088), (.003, .0088), (.0045, .0072), (.0045, 0)], 10, "z", 50).move((w * .5 + .026, .002, 0)); car.add(k.xf(M), "trim", surf, sw(surf))


def shell_mirror(car, c, size=(.175, .112, .070), stalk=None, mat="chrome", glass_tilt=6, name="mirror", yaw=8, dens=1.0, slot="trim"):
    """Door mirror: soft box shell, open at the back with the glass set in.  c: centre of the glass plane (left side)."""
    q = car.q; w, h, d = size; n = {0: 3, 1: 1, 2: 0}[q.lod]
    if q.lod == 2:
        car.add(rbox((w, d, h), .01, seg=0, faces="XxZzy").move((0, -d / 2, 0)).move(c), slot, mat, name, dens=dens); return
    S = []
    prof = ((0.0, 1.0), (.35, 1.0), (.72, .90), (.93, .66), (1.0, .34)) if q.lod == 0 else ((0, 1.0), (.6, .95), (1.0, .55))
    for t, s in prof:
        o = rrect(w * s, h * s, .030 * (.6 + .4 * s) + (1 - s) * .012, n); S.append(np.column_stack([o[:, 0], np.full(len(o), -d * t), o[:, 1]]))
    S.append(np.column_stack([np.zeros(len(o)), np.full(len(o), -d * 1.01), np.zeros(len(o))]))
    g = surf(np.stack(S), closed_j=True); t = g.v[g.f].mean(1); fn = np.cross(g.v[g.f[:, 1]] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]])
    if (fn * (t - np.array([0, -d * .4, 0]))).sum() < 0:
        g = g.flip()
    M = place(c, rz=yaw, rx=0)
    car.add(g.xf(M), slot, mat, name, dens=dens)
    o = rrect(w - .004, h - .004, .028, n); gl = Geo(np.column_stack([np.vstack([o, [[0, 0]]])[:, 0], np.full(len(o) + 1, -.007), np.vstack([o, [[0, 0]]])[:, 1]]),
                                                   np.repeat(Y[None], len(o) + 1, 0), np.vstack([o, [[0, 0]]]), np.array([[(i + 1) % len(o), i, len(o)] for i in range(len(o))]))
    car.add(gl.xf(M), "trim", "mirror", sw("mirror"))
    if stalk is not None:
        a = np.array(c, float) + (-w * .30, -d * .45, -h * .30); b = np.asarray(stalk, float)
        t = np.linspace(0, 1, 5 if q.lod == 0 else 2)[:, None]; mid = a * (1 - t) + b * t
        car.add(sweep(mid, Y * -1, [(np.cos(x) * .026, np.sin(x) * .016) for x in np.linspace(0, 2 * math.pi, 9)[:-1][::-1]], prof_closed=True, angle=80, cap=False), slot, mat, sw(mat) if slot == "trim" else name + "_st", dens=dens)


def wiper(car, F, pivot, tip, blade_dir, blade=.46, axis="-y", mirror=False, lift=.010):
    """Arm and blade lying on the windscreen; pivot / tip in front view (x, z)."""
    q = car.q
    if q.lod == 2:
        return
    a, b = np.asarray(pivot, float), np.asarray(tip, float); t = np.linspace(0, 1, 6 if q.lod == 0 else 3)[:, None]
    P = F.on(axis, a * (1 - t) + b * t); N = F.normal(P); lift_ = lift + .010 * np.sin(np.linspace(0, math.pi, len(P)))
    w = np.linspace(1.15, .60, len(P))
    car.add(sweep(P + N * lift_[:, None], N, [(-.006, -.003), (-.005, .003), (.005, .003), (.006, -.003)], scale=w, angle=70), "trim", "blackmetal", sw("blackmetal"), mirror)
    d = nrm(np.asarray(blade_dir, float)); s = np.linspace(-.5, .5, 8 if q.lod == 0 else 4)[:, None] * blade; P = F.on(axis, b + d * s); N = F.normal(P)
    pr = [(-.0045, .001), (-.0045, .007), (0, .012), (.0045, .007), (.0045, .001)] if q.lod == 0 else [(-.005, 0), (0, .010), (.005, 0)]
    car.add(sweep(P, N, pr, angle=50), "trim", "rubber", sw("rubber"), mirror)
    if q.lod == 0:
        k = lathe([(-.004, .016), (.012, .015), (.018, .010), (.018, 0)], 10, "z", 50); p = F.on(axis, a[None]); car.add(k.xf(face_frame(p[0], F.normal(p)[0])), "trim", "blackmetal", sw("blackmetal"), mirror)


# ------------------------------------------------------------------------------------------------ wheels
def tyre(R=.343, W=.216, rim=.190, tread=.150, seg=40, bulge=1.0):
    """Tyre section with a soft shoulder and a bulging side wall, outer face +x.  Returns (inner+tread, outer wall)."""
    h = R - rim; w = W / 2; t = tread / 2; b = w - .026
    inner = [(-b, rim + .002), (-w * bulge, rim + h * .46), (-w * .93, rim + h * .76), (-t * 1.10, R - .0145), (-t * .93, R - .0045)]
    tr = [(-t * .93, R - .0045), (-t * .45, R - .001), (t * .45, R - .001), (t * .93, R - .0045)]
    out = [(t * .93, R - .0045), (t * 1.12, R - .0150), (w * .93, rim + h * .76), (w * bulge, rim + h * .50), (w * .985, rim + h * .24), (b + .006, rim + .010), (b, rim + .001)]
    return lathe(inner, max(seg // 2, 12), angle=80), lathe(tr, seg, angle=80, us=R), lathe(out, seg, angle=80, us=R)


def fold(g, period, axis=0):
    """Repeat a texture chart every `period` metres along u by splitting faces on the seams (vertices already sit on them)."""
    u = g.uv[g.f][:, :, axis]; k = np.floor(u.mean(1) / period + 1e-6); key = np.stack([g.f.ravel(), np.repeat(k, 3).astype(int)], 1)
    un, inv = np.unique(key, axis=0, return_inverse=True); uv = g.uv[un[:, 0]].copy(); uv[:, axis] -= un[:, 1] * period
    return Geo(g.v[un[:, 0]], g.n[un[:, 0]], uv, inv.reshape(-1, 3))


# ------------------------------------------------------------------------------------------------ interior
def soft_box(size, r, M, n=1):
    return rbox(size, r, seg=1).xf(M)


def seat(car, x, y, w=.52, z=.36, back=.66, tilt=14, head=True, name="seat", depth=.50):
    """Bucket / bench seat: cushion, backrest with bolsters, head restraint."""
    q = car.q; sg = 1 if q.lod == 0 else 0
    A = lambda g, surf="cloth": car.add(g, "trim", surf, name, False, dens=.45)
    A(rbox((w, depth, .16), .045, faces="xXYyZ", seg=sg).xf(place((x, y, z + .08), rx=4)))
    M = place((x, y + depth * .42, z + .12), rx=-tilt)
    A(rbox((w, .13, back), .05, seg=sg, faces="xXyYZ").move((0, 0, back / 2)).xf(M))
    if q.lod == 0:
        for sx in (-1, 1):
            A(rbox((.075, .10, back * .78), .035, faces="xXyZ").move((sx * (w / 2 - .045), -.055, back * .42)).xf(M))
    if head:
        A(rbox((min(w * .52, .27), .085, .17), .035, seg=sg, faces="xXyYZz").move((0, -.01, back + .115)).xf(M))
        if q.lod == 0:
            for sx in (-1, 1):
                car.add(tube([(sx * .06, 0, back - .02), (sx * .06, 0, back + .05)], .006, 5, cap=False).xf(M), "trim", "chrome", sw("chrome"), False)


def steering_wheel(car, c, tilt=28, R=.19, r=.013, spokes=((90 + 110), (90 - 110), 90 + 180), dish=.05):
    q = car.q
    if q.lod == 2:
        return
    n = 24 if q.lod == 0 else 12; a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    M = place(c, rx=90 - tilt); P = np.column_stack([np.cos(a) * R, np.sin(a) * R, np.zeros(n)])      # local z points at the driver
    car.add(tube(P, r, 6 if q.lod == 0 else 4, True).xf(M), "trim", "plastic", sw("plastic"), False)
    if q.lod == 0:
        for s in spokes:
            b = math.radians(s); d = np.array([math.cos(b), math.sin(b), 0])
            car.add(sweep([d * .03 + (0, 0, -dish), d * R * .6 + (0, 0, -dish * .6), d * R], Z, [(-.018, -.004), (-.016, .005), (.016, .005), (.018, -.004)], angle=70, cap=False).xf(M), "trim", "plastic", sw("plastic"), False)
        car.add(lathe([(-.055, .05), (-.02, .058), (-.008, .045), (-.004, 0)], 14, "z", 60).move((0, 0, -dish * .55)).xf(M), "trim", "plastic", sw("plastic"), False)
        car.add(tube([(0, 0, -.05), (0, -.01, -.34)], .028, 7, cap=False).xf(M), "trim", "plastic", sw("plastic"), False)


def skull_sdf(p, head, S=1.0):
    h = ell(p, head, (.076 * S, .094 * S, .112 * S)); jaw = ell(p, head + np.array([0, -.030, -.055]) * S, (.056 * S, .062 * S, .062 * S)); nose = ell(p, head + np.array([0, -.100, -.012]) * S, (.013, .018, .022))
    f = smin([h, jaw], .035); f = smin([f, nose], .012)
    ears = np.minimum(ell(p, head + np.array([.078, .008, -.012]) * S, (.011, .020, .032)), ell(p, head + np.array([-.078, .008, -.012]) * S, (.011, .020, .032)))
    return smin([f, ears], .008)


def hair_sdf(p, head, S=1.0):
    return np.maximum(ell(p, head + np.array([0, .016, .018]) * S, (.088 * S, .106 * S, .114 * S)), -(p[:, 2] - head[2] + (p[:, 1] - head[1]) * 1.1 + .015))


def driver(car, hip, wheel_c, wheel_tilt=28, wheel_r=.19, target=1250, lean=12, name="driver", cap=True, scale=1.0):
    """Seated driver, hands at ten and two.  hip: point between the hip joints; everything else is solved from it."""
    q = car.q
    if q.lod == 2:
        return
    H = np.asarray(hip, float); S = scale; Mw = place(wheel_c, rx=90 - wheel_tilt)
    grip = [(Mw[:3, :3] @ np.array([math.cos(a) * wheel_r, math.sin(a) * wheel_r, 0]) + Mw[:3, 3]) for a in (math.radians(35), math.radians(150))]
    up = rot("X", -lean) @ Z; chest = H + up * .36 * S; neck = H + up * .50 * S + (0, -.012, .012); head = neck + np.array([0, -.035, .165]) * S
    sho = [chest + np.array([s * .168 * S, .006, .070 * S]) for s in (1, -1)]
    elb = []
    for s, a, b in zip((1, -1), sho, grip):                                   # elbows hang down and out
        d = b - a; L = np.linalg.norm(d); l1, l2 = .285 * S, .265 * S; L = min(L, (l1 + l2) * .995); t = (l1 * l1 - l2 * l2 + L * L) / (2 * L); hgt = math.sqrt(max(l1 * l1 - t * t, 1e-6))
        n = nrm(np.array([s * .55, .15, -1.0]) - nrm(d) * (np.array([s * .55, .15, -1.0]) @ nrm(d))); elb.append(a + nrm(d) * t + n * hgt)
    knee = [H + np.array([s * .14, -.42, .10]) * S for s in (1, -1)]
    grid_lo, grid_hi = np.min(np.vstack([grip, elb, [H, head]]), 0) - .16, np.max(np.vstack([grip, elb, [H, head]]), 0) + .19
    grid_lo[2] = max(grid_lo[2], H[2] - .10)

    def body(p):
        t = smin([ell(p, H + up * .06, (.165, .125, .13)), ell(p, H + up * .20, (.145, .108, .17)), ell(p, chest - up * .01, (.160, .112, .14)),
                  capsule(p, sho[0], sho[1], .050, .050)], .05)
        t = smin([t, capsule(p, neck - up * .07, neck + (head - neck) * .55, .053, .047)], .030)
        for s, a, e, g in zip((1, -1), sho, elb, grip):
            t = smin([t, capsule(p, a, e, .052, .041)], .030)
            t = smin([t, capsule(p, e, g + nrm(e - g) * .05, .043, .029)], .02)
            t = smin([t, ell(p, g + np.array([0, .004, 0]), (.040, .040, .044))], .018)
        for s, k in zip((1, -1), knee):
            t = smin([t, capsule(p, H + np.array([s * .09, 0, 0]), k, .088, .066)], .04)
        return t

    fn = lambda p: smin([body(p), skull_sdf(p, head, S), hair_sdf(p, head, S)], .008)
    n = target if q.lod == 0 else target // 5
    g = iso(fn, grid_lo, grid_hi, .013 if q.lod == 0 else .02, n)
    g.uv = np.stack([(g.v[:, 0] - H[0]) * np.sign(g.n[:, 1] + 1e-9) + .35 * np.sign(g.n[:, 1] + 1e-9), g.v[:, 2] - grid_lo[2]], 1)
    # split front and back faces so that the two halves of the planar chart do not share vertices
    fr = np.cross(g.v[g.f[:, 1]] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]])[:, 1] < 0; parts = []
    for m, sg in ((fr, -1), (~fr, 1)):
        u, inv = np.unique(g.f[m], return_inverse=True); h = Geo(g.v[u], g.n[u], np.stack([(g.v[u, 0] - H[0]) * -sg + (0 if sg < 0 else .95), g.v[u, 2] - grid_lo[2]], 1), inv.reshape(-1, 3)); parts.append(h)
    car.add(Geo.cat(parts), "trim", "driver", name, False, dens=.55, info=dict(head=head, hip=H, chest=chest, scale=S, grip=np.array(grip), elbow=np.array(elb), sho=np.array(sho)))


# ------------------------------------------------------------------------------------------------ surfboards
def surfboard(car, name, length=2.80, width=.575, thick=.078, wide_at=.50, nose=.42, tail=.36, rocker=(.115, .055), M=None, fin="single", fin_h=.225):
    """Deck-down board: local +y is the tail, +z the bottom (fins up), nose at -y."""
    q = car.q; nl = {0: 18, 1: 9, 2: 5}[q.lod]; k = {0: 5, 1: 3, 2: 2}[q.lod]
    t = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, nl)); t = .35 * np.linspace(0, 1, nl) + .65 * t        # 0 nose .. 1 tail, denser at the tips
    # plan outline: two super-elliptic halves meeting at the wide point
    u = np.where(t < wide_at, (wide_at - t) / wide_at, (t - wide_at) / (1 - wide_at)); pw = np.where(t < wide_at, 1 / nose, 1 / tail)
    hw = width / 2 * np.maximum(1 - u ** pw, 0) ** np.where(t < wide_at, .62, .60)
    hw[0], hw[-1] = .012, .045 if tail < .5 else .02
    th = thick * np.maximum(np.sin(np.clip(t * .94 + .03, 0, 1) * math.pi), 0) ** .55
    y = (t - .5) * length; ro = rocker[0] * np.clip((.42 - t) / .42, 0, 1) ** 2.3 + rocker[1] * np.clip((t - .62) / .38, 0, 1) ** 2.2
    a = np.linspace(0, math.pi * 2, 4 * k, endpoint=False); ca, sa = np.cos(a), np.sin(a)
    px = np.sign(ca) * np.abs(ca) ** .55; pz = np.sign(sa) * np.abs(sa) ** .85
    P = np.stack([px[None] * hw[:, None], np.repeat(y[:, None], 4 * k, 1), pz[None] * th[:, None] / 2 - ro[:, None]], -1)
    g = surf(P, closed_j=True)
    if (g.n * (g.v - np.column_stack([np.zeros(len(g.v)), g.v[:, 1], np.interp(g.v[:, 1], y, -ro)]))).sum() < 0:
        g = g.flip()
    # planar charts: bottom (visible from above) and deck (visible from below)
    fn = np.cross(g.v[g.f[:, 1]] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]])[:, 2] > 0; M = np.eye(4) if M is None else M
    for m, nm in ((fn, "_b"), (~fn, "_d")):
        uq, inv = np.unique(g.f[m], return_inverse=True); h = Geo(g.v[uq], g.n[uq], g.v[uq][:, [1, 0]] + (length / 2, width / 2), inv.reshape(-1, 3))
        car.add(h.xf(M), "trim", name, name + nm, False, dens=.75, local=np.linalg.inv(M))
    for i, w in enumerate((-hw[0], hw[-1])):
        pass
    if fin and q.lod < 2:
        fy = length * .5 - .30; n = 7 if q.lod == 0 else 4; s = np.linspace(0, 1, n)
        F = []
        for v in s:                                             # swept back, tapering dorsal fin
            ch = .155 * (1 - v ** 1.7) + .018; yy = fy + .20 * v ** 1.5; tk = .0075 * (1 - v * .6)
            F.append([(0, yy - ch * .5, v * fin_h), (tk, yy - ch * .1, v * fin_h), (0, yy + ch * .5, v * fin_h), (-tk, yy - ch * .1, v * fin_h)])
        f = surf(np.array(F), closed_j=True)
        if (f.n * (f.v - np.array([0, fy + .05, .1])))[:, 0].sum() < 0:
            f = f.flip()
        zf = np.interp(fy, y, th / 2 - ro) - .006; car.add(f.move((0, 0, zf)).xf(M), "trim", "fin", sw("fin"), False)
        if fin == "thruster":
            pass


def strap(car, y, pts, w=.030, surf="strap"):
    """Webbing pulled over the load, path given in (x, z) at a constant y."""
    if car.q.lod == 2:
        return
    p = np.asarray(pts, float); P = np.column_stack([p[:, 0], np.full(len(p), y), p[:, 1]]); T = frames(P, Y)[0]; N = np.cross(T, Y); N = N * np.sign(N[:, 2:3].sum() + 1e-9)
    car.add(sweep(P, N, [(-w / 2, 0), (-w / 2, .0025), (w / 2, .0025), (w / 2, 0)], angle=60, cap=False), "trim", surf, sw(surf), False)
