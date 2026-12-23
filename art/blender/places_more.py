"""places.glb, second part: gas station and diner beside the road, lighthouse, water tower, greenhouse (see places.py)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places_kit import *


def outline(x0, x1, z0, z1, r, k):
    """Rounded rectangle as points (x, z), counter-clockwise seen from above starting at the front left corner."""
    p = []
    for cx, cz, a0 in ((x0 + r, z1 - r, 180), (x1 - r, z1 - r, 90), (x1 - r, z0 + r, 0), (x0 + r, z0 + r, -90)):
        for i in range(k + 1):
            a = math.radians(a0 - 90.0 * i / k); p.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return p


def band(o0, o1, y0, y1, name, mat=None, top=None):
    """Closed wall between two outlines of equal length, printed in rows of a strip or with a stretched region."""
    A = np.array([(x, 0, z) for x, z in o0], float); C = np.array([(x, 0, z) for x, z in o1], float); n = len(A); ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(A, -1, 0) - A, axis=1))])
    if name in K or name in P:
        m, (x0, v0, x1, v1) = reg(name, 5); m = m if mat is None else mat; B.mb.next(); loft(B.mb, [A + UP * y0, C + UP * y1], lambda i, j: (x0 + (x1 - x0) * abs((ln[j] / 1.6) % 2 - 1), v0 + (v1 - v0) * i), m, True); return
    m, hs, fv = strip(name); ht = max(y1 - y0, np.linalg.norm(A - C, axis=1).max()); k = max(1, int(round(ht / hs))) if B.LOD < 2 else 1
    for q in range(k):
        t0, t1 = q / k, (q + 1) / k; u = B.R.random(); B.mb.next(); loft(B.mb, [A + (C - A) * t + UP * (y0 + (y1 - y0) * t) for t in (t0, t1)], lambda i, j: (u + ln[j] / REP, fv(i * min(hs, ht / k))), m, True)


def cap_top(o, y, name):
    A = np.array([(x, y, z) for x, z in o], float); m, hs, fv = strip(name); V = A if newell(A)[1] > 0 else A[::-1]; poly(V, [(q[0] / REP, fv(hs * (0.5 + 0.45 * math.sin(q[2])))) for q in V], m)


# =====================================================================================================================
def gas_station():
    """Mirador Gas: white streamline office with two service bays, a canopy on two columns and two old pumps."""
    x0, x1, z0, z1, H_ = -6.6, 4.0, -5.7, -1.3, 3.75; ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; r = 0.0
    # apron and island
    block((-7.4, -0.6, -1.3), (6.0, 0.06, 5.7), "conc", "xXYZ"); footing(x0, x1, z0, z1, 0.3, "conc", -0.02)
    bays = [(6.0, 0.08, 2.75, 2.85), (9.05, 0.08, 2.75, 2.85)]; big = (1.55, 0.72, 2.5, 1.75, "shop"); dr = (3.55, 0.08, 0.95, 2.4); K0 = "stuc"
    skin(fr, 0.05, H_, K0, [hole(q) for q in bays] + [hole(big), hole(dr)], "stucd"); wl = [(1.3, 0.72, 2.2, 1.75, "shop"), (3.4, 1.5, 0.8, 0.8, "small1")]; skin(lf, 0.05, H_, K0, [hole(q) for q in wl], "stucd"); wr = [(1.4, 1.35, 1.7, 1.25, "small0"), (3.3, 1.35, 1.1, 1.25, "small1")]; skin(rt, 0.05, H_, K0, [hole(q) for q in wr], "stucd"); wb = [(2.0, 2.0, 1.5, 0.75, "small0"), (5.0, 2.0, 1.5, 0.75, "small1"), (9.6, 1.9, 0.6, 0.6, "small1")]; skin(bk, 0.05, H_, K0, [hole(q) for q in wb] + [hole((7.6, 0.08, 0.95, 2.1))], "stucd")
    window(fr, *big, trim="tg", mid=False, bars=1, cas=0.09); window(lf, *wl[0], trim="tg", mid=False, bars=1, cas=0.09); window(lf, *wl[1], trim="tg", mid=False, cas=0.09); [window(rt, *q, trim="tg", bars=2, cas=0.08) for q in wr]; [window(bk, *q, trim="tg", mid=False, bars=2, cas=0.08) for q in wb]; door(fr, *dr, "d_diner", trim="tg", cas=0.09); door(bk, 7.6, 0.08, 0.95, 2.1, "d_metal", trim="tg")
    # flat roof, parapet with stripes
    for w in ws:
        bar(w.p(-0.03, H_ + 0.02, -0.08), w.p(w.L + 0.03, H_ + 0.02, -0.08), 0.24, 0.07, "enam", UP)
        for y, h, c in ((H_ - 0.40, 0.16, "red"), (H_ - 0.62, 0.07, "teal")):
            m, (u0, v0, u1, v1) = reg(c, 6); a, b = w.p(-0.012, y, 0.012), w.p(w.L + 0.012, y, 0.012); n_ = lod(6, 2, 1)
            for i in range(n_):
                p, q = a + (b - a) * i / n_, a + (b - a) * (i + 1) / n_; poly([p, q, q + UP * h, p + UP * h], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], m)
    slabq([(x0, H_ - 0.22, z1), (x1, H_ - 0.22, z1), (x1, H_ - 0.22, z0), (x0, H_ - 0.22, z0)], "conc")
    for w in ws:
        skin(Wall((w.p(w.L, 0, -0.16)[0], w.p(w.L, 0, -0.16)[2]), -w.a, w.L), H_ - 0.24, H_ + 0.0, "conc") if B.LOD == 0 else None
    # bays: one open with everything in it, one closed
    s = bays[0][0]; recess(fr, s - 1.375, s + 1.375, 0.08, 2.93, 3.6, "stuc", "conc")
    if B.LOD == 0:
        for q in (-1.375, 1.375):
            bar(fr.p(s + q, 0.08, -0.05), fr.p(s + q, 2.95, -0.05), 0.12, 0.14, "tg", Z_, ends=False)
        bar(fr.p(s - 1.45, 2.97, -0.05), fr.p(s + 1.45, 2.97, -0.05), 0.12, 0.14, "tg", Z_); g = fr.p(s, 0, -3.55); quad(g + V3(-1.1, 0.95, 0), g + V3(0.5, 0.95, 0), g + V3(0.5, 1.85, 0), g + V3(-1.1, 1.85, 0), "goods"); block(g + V3(-1.3, 0.08, 0.0), g + V3(0.9, 0.92, 0.55), "varnish", "xXYZ")
        for i in range(4):                                                                                                                 # door rolled up under the ceiling
            quad(fr.p(s - 1.3, 2.86, -0.25 - 0.62 * i), fr.p(s - 1.3, 2.86, -0.87 - 0.62 * i), fr.p(s + 1.3, 2.86, -0.87 - 0.62 * i), fr.p(s + 1.3, 2.86, -0.25 - 0.62 * i), "white")
        bar(fr.p(s + 0.6, 2.70, -1.6), fr.p(s - 0.6, 2.70, -1.6), 0.16, 0.05, "g_box", -UP); tyre(fr.p(s + 1.0, 0.16, -2.4)); tyre(fr.p(s + 1.0, 0.34, -2.42)); tyre(fr.p(s + 0.98, 0.52, -2.38)); bin_(fr.p(s - 0.9, 0.08, -1.1), 0.28, 0.86, "red")
        for q in (-0.48, 0.48):
            bar(fr.p(s + q, 0.10, -0.7), fr.p(s + q, 0.10, -3.0), 0.26, 0.05, "grate", UP)
    light(fr.p(s, 2.6, -1.2), 1, 0.7, 8)
    door(fr, *bays[1], "d_garage", trim="tg", cas=0.10)
    if B.LOD < 2:
        letters("OFFICE", INTERB, 0.15, fr.p(3.55, 2.80, 0.012), X_, "teal", 0.012, mat=KIT, side="teal"); letters("SERVICE", INTERB, 0.24, fr.p(7.55, 3.12, 0.012), X_, "red", 0.02, mat=KIT, side="red")
    # canopy with rounded front
    cx0, cx1, cz1, cy = -5.0, 2.6, 4.6, 3.55; k = lod(6, 3, 1); o = outline(cx0, cx1, z1 - 0.3, cz1, 0.95, k); band(o, o, cy, cy + 0.42, "enam"); o2 = outline(cx0 + 0.02, cx1 - 0.02, z1 - 0.28, cz1 - 0.02, 0.93, k); cap_top(o2, cy + 0.40, "conc"); A = np.array([(x, cy, z) for x, z in o]); V = A if newell(A)[1] < 0 else A[::-1]; m, hs, fv = strip("tw0"); poly(V, [(q[0] / REP, fv(0.02 + 0.10 * abs(math.sin(q[2])))) for q in V], m)
    for y, h, c in ((cy + 0.06, 0.07, "red"), (cy + 0.38, 0.05, "red")):
        oo = outline(cx0 - 0.014, cx1 + 0.014, z1 - 0.314, cz1 + 0.014, 0.964, k); band(oo, oo, y, y + h, c)
    if B.LOD < 2:
        for x in (-3.4, -1.2, 1.0):
            for z in (0.9, 3.0):
                block((x - 0.55, cy - 0.055, z - 0.14), (x + 0.55, cy + 0.01, z + 0.14), "white", "xXzZ"); quad((x - 0.53, cy - 0.052, z - 0.12), (x + 0.53, cy - 0.052, z - 0.12), (x + 0.53, cy - 0.052, z + 0.12), (x - 0.53, cy - 0.052, z + 0.12), "g_box")
    else:
        quad((-4.0, cy - 0.02, 0.7), (1.6, cy - 0.02, 0.7), (1.6, cy - 0.02, 3.2), (-4.0, cy - 0.02, 3.2), "g_warm")
    for x in (-3.4, 1.0):
        light((x, cy - 0.1, 2.0), 0, 0.8, 11, 0xFFE2B0, 75)
    iz = 2.55; ix0, ix1 = -3.9, 1.5; oi = outline(ix0, ix1, iz - 0.52, iz + 0.52, 0.5, lod(5, 3, 1)); band(oi, oi, -0.6, 0.20, "conc"); cap_top(oi, 0.20, "conc")
    for x in (-3.35, 0.95):
        turn((x, 0.18, iz), (x, cy + 0.02, iz), [(0, 0.17), (0.05, 0.17), (0.06, 0.12), (0.93, 0.12), (1, 0.24)], 12, "white"); turn((x, 0.55, iz), (x, 0.75, iz), [(0, 0.124), (1, 0.124)], 12, "red") if B.LOD < 2 else None
    # letters standing on the canopy, front and ends
    letters("MIRADOR GAS", INTERI, 0.62, (-1.2, cy + 0.82, cz1 - 0.12), X_, "g_red", 0.09, side="cream", spacing=1.08)
    if B.LOD < 2:
        for y in (cy + 0.56, cy + 0.92):
            tube([(-4.4, y, cz1 - 0.17), (2.0, y, cz1 - 0.17)], 0.018, 5, "iron")
        for x in np.linspace(-4.2, 1.8, lod(7, 3)):
            tube([(x, cy + 0.38, cz1 - 0.19), (x, cy + 1.02, cz1 - 0.19)], 0.018, 4, "iron"); tube([(x, cy + 0.90, cz1 - 0.19), (x, cy + 0.40, cz1 - 0.80)], 0.013, 4, "iron")
    if B.LOD < 2:
        oo = outline(cx0 - 0.03, cx1 + 0.03, z1 - 0.33, cz1 + 0.03, 0.98, k); tube([(x, cy + 0.23, z) for x, z in oo[:2 * k + 2]], 0.018, 5, "g_red")
    # pumps
    for i, x in enumerate((-2.05, -0.35)):
        w_, d_, y0, hh = 0.31, 0.22, 0.20, 1.42; c = V3(x, y0, iz)
        block(c + V3(-w_ - 0.03, 0, -d_ - 0.03), c + V3(w_ + 0.03, 0.10, d_ + 0.03), "black", "xXYzZ")
        if B.LOD < 2:
            for zz, f in ((d_, 1), (-d_, -1)):
                quad(c + V3(-w_ * f, 0.1, zz), c + V3(w_ * f, 0.1, zz), c + V3(w_ * f, hh, zz), c + V3(-w_ * f, hh, zz), "pump")
            for sx in (-1, 1):
                q = [c + V3(sx * w_, 0.1, d_ * sx), c + V3(sx * w_, 0.1, -d_ * sx), c + V3(sx * w_, hh, -d_ * sx), c + V3(sx * w_, hh, d_ * sx)]; quad(*q, "red")
            n_ = lod(7, 3); an = [math.pi * j / n_ for j in range(n_ + 1)]; arc = np.array([(w_ * math.cos(a), hh + 0.14 * math.sin(a)) for a in an]); arc_ = lambda zz: np.array([c + V3(p, q, zz) for p, q in arc]); m, (u0, v0, u1, v1) = reg("red", 8); B.mb.next(); loft(B.mb, [arc_(-d_), arc_(d_)], lambda a, j: (u0 + (u1 - u0) * j / n_, v0 + (v1 - v0) * a), m, False, face=X_)
            for zz, f in ((d_, 1), (-d_, -1)):
                V = arc_(zz); V = V if newell(V)[2] * f > 0 else V[::-1]; poly(V, [(u0 + (u1 - u0) * (0.5 + float(q[0] - x)), v0 + (v1 - v0) * (float(q[1] - y0) - hh) * 3) for q in V], m)
            turn(c + UP * (hh + 0.12), c + UP * (hh + 0.24), [(0, 0.10), (1, 0.07)], 9, "chrome"); g = c + UP * (hh + 0.42); turn(g - Z_ * 0.085, g + Z_ * 0.085, [(0, 0.15), (0.12, 0.19), (0.5, 0.205), (0.88, 0.19), (1, 0.15)], 14, "g_milk", LAMP, cap0=True, cap1=True)
            letters("M", CALADEA, 0.17, g + Z_ * 0.087, X_, "red", 0.006, mat=KIT) if B.LOD == 0 else None
            # hose and nozzle
            s_ = -1 if i == 0 else 1; h0 = c + V3(s_ * (w_ + 0.01), 1.05, 0.02); hk = c + V3(s_ * (w_ + 0.09), 0.92, 0.10); block(c + V3(s_ * w_ - 0.03, 0.80, 0.0), c + V3(s_ * w_ + 0.06, 1.0, 0.14), "chrome") ; tube([h0 + UP * 0.22, h0 + UP * 0.30 + X_ * s_ * 0.10, c + V3(s_ * (w_ + 0.20), 0.80, 0.02), c + V3(s_ * (w_ + 0.17), 0.26, 0.05), c + V3(s_ * (w_ + 0.12), 0.24, 0.12), hk], 0.017, 5, "rubber"); tube([hk, hk + UP * 0.14, hk + V3(-s_ * 0.05, 0.26, 0.02)], [0.02, 0.022, 0.012], 5, "chrome")
        else:
            block(c + V3(-w_, 0.1, -d_), c + V3(w_, hh + 0.1, d_), "pump", "xXYzZ"); turn(c + V3(0, hh + 0.42, -0.08), c + V3(0, hh + 0.42, 0.08), [(0, 0.19), (1, 0.19)], 10, "g_milk", LAMP, cap0=True, cap1=True)
        light(c + UP * (hh + 0.45), 1, 0.25, 4)
    # air and water post, oil rack, bucket on the island
    if B.LOD < 2:
        c = V3(-1.2, 0.20, iz); block(c + V3(-0.22, 0, -0.16), c + V3(0.22, 0.05, 0.16), "galv"); [block(c + V3(-0.21, 0.22 * j, -0.15), c + V3(0.21, 0.22 * j + 0.02, 0.15), "galv") for j in (1, 2, 3)]; [bar(c + V3(a, 0, b), c + V3(a, 0.72, b), 0.025, 0.025, "red", Z_, ends=False) for a in (-0.2, 0.2) for b in (-0.14, 0.14)]
        for j in range(3):
            for i in range(lod(5, 0)):
                p = c + V3(-0.155 + 0.078 * i, 0.02 + 0.22 * j + (0.03 if j == 0 else 0), 0.06 * (-1) ** i); turn(p, p + UP * 0.15, [(0, 0.034), (1, 0.034)], 7, ("yellow", "teal", "cream")[(i + j) % 3], cap1=True)
        c = V3(4.9, 0.06, 0.6); turn(c, c + UP * 1.2, [(0, 0.12), (0.08, 0.12), (0.1, 0.06), (0.8, 0.06), (0.82, 0.14), (1, 0.14)], 9, "yellow", cap1=True); quad(c + V3(-0.09, 1.0, 0.142), c + V3(0.09, 1.0, 0.142), c + V3(0.09, 1.17, 0.142), c + V3(-0.09, 1.17, 0.142), "paper"); tube([c + V3(0.05, 0.75, 0.05), c + V3(0.24, 0.5, 0.1), c + V3(0.26, 0.12, 0.12), c + V3(0.10, 0.02, 0.26), c + V3(-0.25, 0.02, 0.3)], 0.012, 4, "rubber"); tube([c + V3(0.28 * math.cos(q) - 0.1, 0.02 + 0.012 * q, 0.36 + 0.24 * math.sin(q)) for q in np.arange(lod(14, 6)) * lod(0.8, 1.6)], 0.012, 4, "rubber")
    # ice chest, tyres, bench, crates, posters
    c = V3(-5.05, 0.06, z1 + 0.42); block(c + V3(-0.95, 0, -0.36), c + V3(0.95, 0.12, 0.36), "black", "xXzZ"); block(c + V3(-0.95, 0.12, -0.36), c + V3(0.95, 1.42, 0.36), "white", "xXYz"); quad(c + V3(-0.95, 0.12, 0.36), c + V3(0.95, 0.12, 0.36), c + V3(0.95, 1.42, 0.36), c + V3(-0.95, 1.42, 0.36), "ice")
    if B.LOD < 2:
        bench((lf.p(1.4, 0, 0.35)[0], 0.0, lf.p(1.4, 0, 0)[2]), -math.pi / 2, 1.5, "b2"); [tyre((x1 + 0.45, 0.10 + 0.185 * i, -2.0 + 0.02 * (i % 2))) for i in range(4)]; [tyre((x1 + 0.42, 0.10 + 0.185 * i, -2.75)) for i in range(2)]; tyre((x1 + 0.20, 0.33, -3.6), unit((1, 0.2, 0.0))); bin_((x1 + 0.4, 0, -4.5), 0.29, 0.88, "blue"); bin_((x1 + 1.05, 0, -4.35), 0.29, 0.88, "rust")
        for s, nm in ((4.27, "post0"),):
            quad(fr.p(s - 0.17, 1.35, 0.012), fr.p(s + 0.17, 1.35, 0.012), fr.p(s + 0.17, 1.88, 0.012), fr.p(s - 0.17, 1.88, 0.012), nm)
        gooseneck(fr, 9.05, 3.1, 0.55, "teal", 0.19, 0.6); gooseneck(rt, 2.35, 2.95, 0.5, "teal", 0.17, 0.4); meter(bk, 6.4, 1.3, H_ + 0.75); vent(1.8, H_ - 0.2, -4.4, 0.8, 0.09, "galv"); vent(-3.2, H_ - 0.2, -4.8, 0.55, 0.06); block((-1.6, H_ - 0.22, -4.9), (-0.5, H_ + 0.55, -4.0), "louvre")
        turn((x1 + 0.85, 0, -5.2), (x1 + 0.85, 1.15, -5.2), [(0, 0.2), (0.1, 0.26), (0.85, 0.26), (1, 0.12)], 11, "white", cap1=True); crate((x0 - 0.65, 0, -4.6), (0.5, 0.32, 0.4), fill="terra"); crate((x0 - 0.6, 0.32, -4.58), (0.45, 0.3, 0.36)); plant((x0 - 0.4, 0, -5.4), 0.7, 16, "leaf2", 0.5)
    # sign on a pole beside the road
    sx, sz = 6.9, 4.9; turn((sx, -0.6, sz), (sx, 6.75, sz), [(0, 0.10), (1, 0.075)], 9, "galv", cap1=True); block((sx - 0.45, -0.6, sz - 0.45), (sx + 0.45, 0.16, sz + 0.45), "conc", "xXYzZ"); y = 5.55; n = lod(20, 12, 8); a_ = np.arange(n) / n * 2 * np.pi + np.pi / n
    disc = lambda r, z: np.array([(sx + r * math.cos(q), y + r * math.sin(q), sz + z) for q in a_]); m, hs, fv = strip("enam"); B.mb.next(); loft(B.mb, [disc(1.05, -0.14), disc(1.05, 0.14)], lambda i, j: (0.3 + j * 6.6 / n / REP, fv(i * 0.28)), m, True)
    for sg in (1, -1):
        V = disc(1.05, 0.14 * sg)[::sg]; m, (u0, v0, u1, v1) = reg("teal", 6); poly(V, [(u0 + (u1 - u0) * (0.5 + (q[0] - sx) / 2.2), v0 + (v1 - v0) * (0.5 + (q[1] - y) / 2.2)) for q in V], m); V = disc(0.92, 0.146 * sg)[::sg]; m, (u0, v0, u1, v1) = reg("cream", 6); poly(V, [(u0 + (u1 - u0) * (0.5 + (q[0] - sx) / 2.2), v0 + (v1 - v0) * (0.5 + (q[1] - y) / 2.2)) for q in V], m)
        letters("MIRADOR", CALADEA, 0.26, (sx, y + 0.22, sz + 0.15 * sg), X_ * sg, "g_red", 0.03, side="red", width=1.55); letters("GAS", INTERB, 0.42, (sx, y - 0.30, sz + 0.15 * sg), X_ * sg, "g_red", 0.03, side="red")
        if B.LOD < 2:
            tube([V3(sx, y, sz + 0.17 * sg) + V3(math.cos(q), math.sin(q), 0) * 0.985 for q in np.arange(n) / n * 2 * np.pi], 0.016, 4, "g_cyan", closed=True)
        g = 0.05 * sg; q = [(sx - 0.5 * sg, 3.05, sz + g), (sx + 0.5 * sg, 3.05, sz + g), (sx + 0.5 * sg, 4.15, sz + g), (sx - 0.5 * sg, 4.15, sz + g)]; quad(*q, "price")
    if B.LOD < 2:
        for a, b in (((-0.52, 3.05), (0.52, 3.05)), ((-0.52, 4.15), (0.52, 4.15)), ((-0.5, 3.05), (-0.5, 4.15)), ((0.5, 3.05), (0.5, 4.15))):
            bar((sx + a[0], a[1], sz), (sx + b[0], b[1], sz), 0.13, 0.05, "iron", UP if a[1] == b[1] else X_)
        turn((sx, 6.75, sz), (sx, 6.95, sz), [(0, 0.03), (0.4, 0.09), (0.7, 0.09), (1, 0.01)], 8, "red")
        tube([(sx, 3.02, sz + 0.0), (sx, 2.9, sz)], 0.02, 4, "iron")
    light((sx, 5.4, sz + 1.0), 1, 0.5, 9, 0xFF7048)
    settle(0.006, None, 61)


def diner():
    """Pelican Diner: a steel dining car on a concrete foot with a stucco kitchen behind it and a neon sign on the roof."""
    x0, x1, z0, z1, F = -6.0, 6.0, -0.3, 2.55, 0.62; k = lod(5, 2, 1); r = 0.75; O = lambda e=0.0: outline(x0 - e, x1 + e, z0 - e, z1 + e, r + e, k); fr, rt, bk, lf = walls(x0, x1, z0, z1)
    band(O(-0.12), O(-0.12), -0.6, F - 0.02, "conc"); y0, y1, y2 = F, F + 0.82, F + 1.92
    for a, b, nm, e in ((y0, y0 + 0.10, "flute", 0.02), (y0 + 0.10, y0 + 0.24, "red", 0.0), (y0 + 0.24, y0 + 0.74, "flute", 0.0), (y0 + 0.74, y1, "red", 0.0)):
        band(O(e), O(e), a, b, nm)
    band(O(-0.03), O(-0.03), y1, y2, "enam"); band(O(), O(), y2, y2 + 0.16, "red"); band(O(0.02), O(0.02), y2 + 0.16, y2 + 0.42, "flute")
    # roof: a low barrel that also falls at the ends
    rows = [(0.10, y2 + 0.42), (0.10, y2 + 0.47), (-0.10, y2 + 0.60), (-0.42, y2 + 0.76), (-0.85, y2 + 0.87), (-1.25, y2 + 0.90)]; rows = rows if B.LOD == 0 else [rows[i] for i in (0, 1, 3, 5)] if B.LOD == 1 else [rows[i] for i in (0, 2, 5)]
    rr = lambda e: outline(x0 - e, x1 + e, z0 - e, z1 + e, max(0.12, r + e), k)
    for (e0, a), (e1, b) in zip(rows[:-1], rows[1:]):
        band(rr(e0), rr(e1), a, b, "enam" if a < y2 + 0.46 else "conc")
    cap_top(rr(rows[-1][0]), rows[-1][1], "conc")
    # windows between steel posts; the door hall takes the middle of the front
    g0, g1 = lod(0.004, 0.004, 0.02), lod(0.035, 0.02, 0.04); yb, yt = y1 + 0.07, y2 - 0.07; wins = []
    for w, ss, L_ in ((fr, (1.78, 3.86, 8.14, 10.22), 1.92), (rt, (1.42,), 1.25), (lf, (1.42,), 1.25)):
        for i, s in enumerate(ss):
            wins.append((w, s, L_, "din0" if i % 2 == 0 else "din1", (0, 0, 1, 1) if L_ > 1.5 else (0.1, 0, 0.75, 1)))
    for w, s, L_, pic, pt in wins:
        q = lambda g: (w.p(s - L_ / 2, yb, g), w.p(s + L_ / 2, yb, g), w.p(s + L_ / 2, yt, g), w.p(s - L_ / 2, yt, g)); quad(*q(g0), pic, NIGHT, part=pt); quad(*q(g1), pic, GLASS, part=pt)
        if B.LOD:                                                                                                                            # awnings far away: one sheet each
            quad(w.p(s - L_ / 2 - 0.05, yt - 0.20, 0.50), w.p(s + L_ / 2 + 0.05, yt - 0.20, 0.50), w.p(s + L_ / 2 + 0.05, yt + 0.10, 0.02), w.p(s - L_ / 2 - 0.05, yt + 0.10, 0.02), "stripe"); quad(w.p(s + L_ / 2 + 0.05, yt - 0.20, 0.49), w.p(s - L_ / 2 - 0.05, yt - 0.20, 0.49), w.p(s - L_ / 2 - 0.05, yt + 0.09, 0.01), w.p(s + L_ / 2 + 0.05, yt + 0.09, 0.01), "paper")
        if B.LOD < 2:
            for u in ((-1, 0, 1) if B.LOD == 0 and L_ > 1.5 else (-1, 1)):
                bar(w.p(s + u * L_ / 2, yb - 0.03, 0.03), w.p(s + u * L_ / 2, yt + 0.03, 0.03), 0.075 if u else 0.04, 0.06, "chrome", w.n, back=False, ends=False)
            bar(w.p(s - L_ / 2, yb - 0.01, 0.035), w.p(s + L_ / 2, yb - 0.01, 0.035), 0.07, 0.08, "chrome", w.n, back=False, ends=False); bar(w.p(s - L_ / 2, yt + 0.01, 0.03), w.p(s + L_ / 2, yt + 0.01, 0.03), 0.07, 0.06, "chrome", w.n, back=False, ends=False)
            if B.LOD == 0:                                                                                                                    # awning over every window
                t = [w.p(s - L_ / 2 - 0.05, yt + 0.10, 0.02), w.p(s + L_ / 2 + 0.05, yt + 0.10, 0.02), w.p(s + L_ / 2 + 0.05, yt - 0.10, 0.52), w.p(s - L_ / 2 - 0.05, yt - 0.10, 0.52)]
                quad(t[3], t[2], t[1], t[0], "stripe"); quad(t[2] - UP * 0.004, t[3] - UP * 0.004, t[0] - UP * 0.004, t[1] - UP * 0.004, "paper"); quad(t[3] - UP * 0.13, t[2] - UP * 0.13, t[2], t[3], "stripe"); quad(t[2] - UP * 0.13, t[3] - UP * 0.13, t[3], t[2], "paper")
                for u in (-1, 1):
                    tube([w.p(s + u * (L_ / 2 + 0.04), yt - 0.22, 0.51), w.p(s + u * (L_ / 2 + 0.04), yt - 0.24, 0.03)], 0.009, 4, "chrome")
    # door hall
    vx, vz = 1.05, 3.45; vo = lambda e=0.0: (-vx - e, vx + e, z1 - 0.06, vz + e); hw = walls(*vo()); block((-vx - 0.02, -0.6, z1), (vx + 0.02, F, vz + 0.02), "conc", "xXYZ")
    for w in hw[:2] + hw[3:]:
        if w is hw[0]:
            skin(w, F, y2 + 0.5, "enam", [hole((vx, F, 0.95, 2.1))]); door(w, vx, F, 0.95, 2.1, "d_diner", trim="galv", cas=0.08)
            for s in (0.29, 2 * vx - 0.29):
                quad(w.p(s - 0.16, F + 0.9, 0.012), w.p(s + 0.16, F + 0.9, 0.012), w.p(s + 0.16, F + 1.95, 0.012), w.p(s - 0.16, F + 1.95, 0.012), "din1", NIGHT, part=(0.2, 0, 0.36, 1)); quad(w.p(s - 0.16, F + 0.9, 0.03), w.p(s + 0.16, F + 0.9, 0.03), w.p(s + 0.16, F + 1.95, 0.03), w.p(s - 0.16, F + 1.95, 0.03), "din1", GLASS, part=(0.2, 0, 0.36, 1))
        else:
            skin(w, F, y2 + 0.5, "enam"); s = w.L / 2; q = lambda g: (w.p(s - 0.3, F + 0.9, g), w.p(s + 0.3, F + 0.9, g), w.p(s + 0.3, F + 1.95, g), w.p(s - 0.3, F + 1.95, g)); quad(*q(0.012), "shop", NIGHT, part=(0.1, 0, 0.4, 1)); quad(*q(0.03), "shop", GLASS, part=(0.1, 0, 0.4, 1))
        bar(w.p(0, F + 0.80, 0.015), w.p(w.L, F + 0.80, 0.015), 0.09, 0.03, "chrome", w.n, back=False, ends=False) if B.LOD < 2 else None
    if B.LOD < 2:
        for sx in (-1, 1):
            turn((sx * vx, F, vz), (sx * vx, y2 + 0.5, vz), [(0, 0.055), (1, 0.055)], 8, "chrome")
    block((-vx - 0.28, y2 + 0.48, z1 - 0.3), (vx + 0.28, y2 + 0.62, vz + 0.45), "red", "xXYyzZ"); block((-vx - 0.30, y2 + 0.515, z1 - 0.3), (vx + 0.30, y2 + 0.555, vz + 0.47), "chrome", "xXZ") if B.LOD < 2 else None
    # steps to both sides and to the front, steel rails
    steps((0, 0, vz + 0.02), Z_, 2.0, F, 3, "conc", 0.30)
    if B.LOD < 2:
        for sx in (-0.95, 0.95):
            tube([(sx, F, vz + 0.06), (sx, F + 0.88, vz + 0.06), (sx, 0.92, vz + 0.95), (sx, 0.0, vz + 0.95)], 0.021, 6, "chrome"); tube([(sx, F + 0.45, vz + 0.06), (sx, 0.50, vz + 0.95)], 0.016, 5, "chrome")
    # neon round the eaves, pink above and blue under it
    if B.LOD < 2:
        for e, y, c in ((0.055, y2 + 0.37, "g_pink"), (0.055, y2 + 0.24, "g_cyan")):
            tube([(x, y, z) for x, z in rr(e)], 0.016, 4, c, closed=True)
    else:
        band(rr(0.05), rr(0.05), y2 + 0.27, y2 + 0.33, "g_pink", NIGHT)
    # sign: panel on struts, raised letters, the pelican
    sy, sz = y2 + 1.02, 1.55; pw = 2.75; block((-pw, sy, sz - 0.12), (pw, sy + 1.22, sz + 0.12), "teal", "xXYyzZ"); block((-pw + 0.09, sy + 0.09, sz - 0.1), (pw - 0.09, sy + 1.13, sz + 0.135), "cream", "xXYyZ"); letters("PELICAN", CALADEA, 0.52, (0.42, sy + 0.80, sz + 0.14), X_, "g_red", 0.05, side="red", spacing=1.05); letters("DINER", INTERB, 0.21, (0.42, sy + 0.25, sz + 0.14), X_, "g_cyan", 0.04, side="teal", spacing=1.6)
    pc = V3(-pw + 0.05, sy + 0.72, sz + 0.02); n = lod(22, 12, 8); a_ = np.arange(n) / n * 2 * np.pi; disc = lambda R_, z: np.array([pc + V3(R_ * math.cos(q), R_ * math.sin(q), z) for q in a_]); m, (u0, v0, u1, v1) = reg("red", 6); B.mb.next(); loft(B.mb, [disc(0.80, -0.16), disc(0.80, 0.16)], lambda i, j: (u0 + (u1 - u0) * abs(2 * j / n - 1), v0 + (v1 - v0) * i), m, True)
    V = disc(0.80, 0.16); m, (u0, v0, u1, v1) = reg("badge", 4); f = lambda q, s=1: (u0 + (u1 - u0) * (0.5 + 0.485 * s * float(q[0] - pc[0]) / 0.80), v0 + (v1 - v0) * (0.5 + 0.47 * float(q[1] - pc[1]) / 0.80)); poly(V, [f(q) for q in V], m); V = disc(0.80, -0.16)[::-1]; poly(V, [f(q, -1) for q in V], m)
    if B.LOD < 2:
        tube([pc + V3(0.75 * math.cos(q), 0.75 * math.sin(q), 0.19) for q in a_], 0.018, 4, "g_amber", closed=True); L_ = PEL if B.LOD == 0 else PEL[::2]; tube([pc + V3(u * 0.62, -v * 0.62, 0.185) for u, v in L_], 0.013, 4, "g_white", closed=True)
        q = [(-pw + 0.95, sy + 0.435), (pw - 0.2, sy + 0.435)]; tube([(q[0][0], q[0][1], sz + 0.155), (q[1][0], q[1][1], sz + 0.155)], 0.012, 4, "g_amber")
        for x in (-2.4, -0.8, 0.8, 2.4):
            bar((x, y2 + 0.72, sz), (x, sy + 1.1, sz - 0.14), 0.06, 0.05, "iron", Z_, ends=False); tube([(x, sy + 0.95, sz - 0.14), (x, y2 + 0.72, sz - 1.25)], 0.022, 5, "iron")
        for y in (sy + 0.3, sy + 0.85):
            bar((-pw + 0.1, y, sz - 0.15), (pw - 0.1, y, sz - 0.15), 0.05, 0.05, "iron", UP, ends=False)
    light((0, sy + 0.6, sz + 1.2), 1, 0.7, 9, 0xFF6A58); light((-3.2, 2.0, z1 + 1.0), 1, 0.6, 7); light((3.2, 2.0, z1 + 1.0), 1, 0.6, 7); light((0, y2 + 0.3, vz + 0.2), 1, 0.5, 6)
    # kitchen
    kx0, kx1, kz0 = -4.3, 4.3, -3.75; kw = walls(kx0, kx1, kz0, z0 + 0.1); H_ = 3.15; footing(kx0, kx1, kz0, z0 + 0.1, 0.42, "conc", -0.02); wb = [(1.6, 1.75, 1.1, 0.8, "small0"), (6.6, 1.75, 1.1, 0.8, "small1")]; kd = (4.2, 0.45, 0.95, 2.05)
    skin(kw[1], 0.4, H_, "stuc", [hole((2.0, 1.6, 1.1, 0.9))], "stucd"); skin(kw[3], 0.4, H_, "stuc", [], "stucd"); skin(kw[2], 0.4, H_, "stuc", [hole(q) for q in wb] + [hole(kd)], "stucd"); [window(kw[2], *q, trim="tg", bars=1, mid=False) for q in wb]; window(kw[1], 2.0, 1.6, 1.1, 0.9, "small0", trim="tg", bars=1, mid=False); door(kw[2], *kd, "d_screen", trim="tg")
    for w in kw[1:]:
        bar(w.p(-0.03, H_ + 0.02, -0.07), w.p(w.L + 0.03, H_ + 0.02, -0.07), 0.22, 0.06, "galv", UP)
    slabq([(kx0, H_ - 0.12, z0 + 0.1), (kx1, H_ - 0.12, z0 + 0.1), (kx1, H_ - 0.12, kz0), (kx0, H_ - 0.12, kz0)], "conc"); steps((kw[2].p(kd[0], 0)[0], 0, kz0), -Z_, 1.4, 0.44, 1, "conc", 0.7)
    # roof kit: hood, fan, tank
    block((1.4, H_ - 0.12, -2.9), (2.5, H_ + 0.62, -2.0), "galv", "xXYzZ")
    if B.LOD < 2:
        turn((1.95, H_ + 0.6, -2.45), (1.95, H_ + 1.35, -2.45), [(0, 0.24), (0.55, 0.24), (0.56, 0.34), (0.8, 0.36), (1, 0.1)], 11, "galv", cap1=True); vent(-2.6, H_ - 0.1, -2.4, 0.8, 0.10); vent(-1.4, H_ - 0.1, -3.0, 0.5, 0.06); block((-0.9, H_ + 0.1, -2.6), (0.1, H_ + 0.7, -1.8), "louvre"); [bar((a, H_ - 0.12, b), (a, H_ + 0.12, b), 0.05, 0.05, "iron", Z_, ends=False) for a in (-0.8, 0.0) for b in (-2.5, -1.9)]; vent(4.2, y2 + 0.8, 1.0, 0.45, 0.09, "galv"); vent(-4.6, y2 + 0.8, 0.8, 0.35, 0.07, "galv")
        gooseneck(kw[2], kd[0], 2.75, 0.4, "teal", 0.14, 0.4); meter(kw[3], 1.0, 1.4, H_ + 0.9)
        # bins, crates, gas bottle, milk cans behind; paper stand, bench, bike, pots in front
        x_ = kw[2].p(kd[0], 0)[0]; bin_((x_ - 1.35, 0, kz0 - 0.45), 0.30, 0.8); bin_((x_ - 2.05, 0, kz0 - 0.42), 0.30, 0.8); bin_((x_ + 1.4, 0, kz0 - 0.4), 0.28, 0.72, "black"); crate((x_ + 2.0, 0, kz0 - 0.62), (0.55, 0.32, 0.42), fill="terra"); crate((x_ + 2.05, 0.32, kz0 - 0.6), (0.48, 0.3, 0.38)); crate((x_ + 2.65, 0, kz0 - 0.6), (0.5, 0.32, 0.4), "b2"); turn((kx1 + 0.45, 0, -2.9), (kx1 + 0.45, 1.25, -2.9), [(0, 0.22), (0.08, 0.27), (0.88, 0.27), (1, 0.1)], 11, "white", cap1=True); turn((kx1 + 0.45, 0, -2.2), (kx1 + 0.45, 1.25, -2.2), [(0, 0.22), (0.08, 0.27), (0.88, 0.27), (1, 0.1)], 11, "white", cap1=True)
        bench((-3.1, 0, z1 + 0.42), 0.0, 1.8, "b1"); bike((3.0, 0, z1 + 0.34), 0.05, -0.14, "teal"); c = V3(1.62, 0, vz - 0.25); block(c + V3(-0.2, 0.28, -0.16), c + V3(0.2, 1.05, 0.16), "red"); quad(c + V3(-0.17, 0.42, 0.163), c + V3(0.17, 0.42, 0.163), c + V3(0.17, 0.94, 0.163), c + V3(-0.17, 0.94, 0.163), "post1"); [bar(c + V3(a, 0, b), c + V3(a, 0.3, b), 0.03, 0.03, "iron", Z_, ends=False) for a in (-0.17, 0.17) for b in (-0.13, 0.13)]
        for x in (-1.55, 5.6, -5.5):
            pot((x, 0, z1 + 0.42 + (0.4 if abs(x) < 2 else 0)), 0.24, 0.36, "terra", "leaf", 0.6, 16, 5)
        c = V3(4.9, 0.0, z1 + 1.35); q = 0.36; quad(c + V3(-0.33, 0.02, 0.24), c + V3(0.33, 0.02, 0.24), c + V3(0.33, 0.98, 0.02), c + V3(-0.33, 0.98, 0.02), "menu"); quad(c + V3(0.33, 0.02, -0.24), c + V3(-0.33, 0.02, -0.24), c + V3(-0.33, 0.98, -0.02), c + V3(0.33, 0.98, -0.02), "menu"); [quad(c + V3(s * 0.33, 0.02, 0.24 * s), c + V3(s * 0.33, 0.02, -0.24 * s), c + V3(s * 0.33, 0.98, -0.02 * s), c + V3(s * 0.33, 0.98, 0.02 * s), "dark") for s in (-1, 1)]
    settle(0.006, None, 71)


def lighthouse():
    """White tower of 1925, 19 m to the tip: masonry shaft with a faded red band, iron gallery, lantern with a big lens."""
    n = lod(24, 14, 8); H1 = 13.6; rad = lambda y: 2.42 - 0.80 * (y / H1) ** 0.85; an = lambda k=n: np.arange(k) / k * 2 * np.pi + np.pi / 2; ring = lambda r, y, k=n: np.array([(r * math.cos(q), y, -r * math.sin(q)) for q in an(k)]); m, hs, fv = strip("lime")
    # plinth
    ms, h2, f2 = strip("stone")
    for i, (a, b) in enumerate(((-0.6, 0.0), (0.0, 0.55))):
        B.mb.next(); u = B.R.random(); loft(B.mb, [ring(2.86, a), ring(2.80, b)], lambda i, j: (u + j * 17.8 / n / REP, f2(i * (b - a))), ms, True)
    mc, hc, fc = strip("conc"); B.mb.next(); loft(B.mb, [ring(2.88, 0.50), ring(2.88, 0.66), ring(2.36, 0.74)], lambda i, j: (j * 18.0 / n / REP, fc((0, 0.16, 0.46)[i])), mc, True)
    rows = max(1, int(round((H1 - 0.7) / hs))) if B.LOD < 2 else 6; ys = np.linspace(0.7, H1, rows + 1) if B.LOD < 2 else np.array([0.7, 7.2, 10.1, H1]); rows = len(ys) - 1
    for i in range(rows):
        a, b = ys[i], ys[i + 1]; red = 7.2 < (a + b) / 2 < 10.1; B.mb.next(); u = round(B.R.random() * 34) / 34 + (0.5 / 34 if i % 2 else 0)
        if red:
            mk, (u0, v0, u1, v1) = reg("redlime", 3); loft(B.mb, [ring(rad(a), a), ring(rad(b), b)], lambda i, j: (u0 + (u1 - u0) * abs((j / n * 12 + (0.35 if i % 2 else 0)) % 2 - 1), v0 + (v1 - v0) * i), mk, True)
        else:
            loft(B.mb, [ring(rad(a), a), ring(rad(b), b)], lambda i, j: (u + j / n * (round(2 * math.pi * rad(a) / 0.2125 / 2) * 2 * 0.2125) / REP, fv(i * hs)), m, True)
    # windows climb round the tower
    for ang, y in ((90, 3.6), (0, 5.6), (-90, 8.6), (90, 11.2), (180, 7.0), (60, 12.4)):
        q = math.radians(ang); nn = V3(math.cos(q), 0, math.sin(q)); r0 = rad(y + 0.5) * math.cos(math.pi / n) - 0.02; a = np.cross(UP, nn); w = Wall((nn[0] * r0 - a[0] * 0.5, nn[2] * r0 - a[2] * 0.5), a, 1.0); lean = 0.0
        if B.LOD < 2:
            for s in (0.18, 0.82):
                bar(w.p(s, y - 0.06, 0.03), w.p(s, y + 1.0, 0.03), 0.12, 0.16, "conc", nn, ends=False)
            bar(w.p(0.10, y - 0.08, 0.06), w.p(0.90, y - 0.08, 0.06), 0.10, 0.26, "conc", nn); bar(w.p(0.08, y + 1.04, 0.05), w.p(0.92, y + 1.04, 0.05), 0.14, 0.24, "conc", nn)
        c = lambda g: (w.p(0.24, y, g), w.p(0.76, y, g), w.p(0.76, y + 0.97, g), w.p(0.24, y + 0.97, g)); quad(*c(0.045), "sash1", NIGHT); quad(*c(lod(0.065, 0.065, 0.09)), "sash1", GLASS)
        if B.LOD == 0:
            bar(w.p(0.24, y + 0.5, 0.07), w.p(0.76, y + 0.5, 0.07), 0.04, 0.03, "tw0", nn, back=False, ends=False); bar(w.p(0.5, y, 0.07), w.p(0.5, y + 0.97, 0.07), 0.03, 0.03, "tw0", nn, back=False, ends=False)
    # entry hall
    hx, hz0, hz1, HE = 0.95, 1.7, 3.35, 2.75; hw = walls(-hx, hx, hz0, hz1); footing(-hx, hx, hz0, hz1, 0.5, "stone", -0.03); pt = 0.7
    skin(hw[0], 0.45, HE + hx * pt, "lime", [hole((hx, 0.48, 0.95, 2.05))], lines=rakes(HE, hx, pt)); skin(hw[1], 0.45, HE, "lime"); skin(hw[3], 0.45, HE, "lime"); door(hw[0], hx, 0.48, 0.95, 2.05, "d_cabin", trim="tg", cas=0.14); gable((0, 2.2), Z_, hx, 2.3, HE, pt, "shake", 0.22, 0.12, "tg", "tw1", gutters=False); steps((0, 0, hz1), Z_, 1.7, 0.46, 2, "conc", 0.3); wall_lamp(hw[0], 0.22, 2.0, "black", 0.4); quad(hw[0].p(hx - 0.2, HE + 0.05, 0.012), hw[0].p(hx + 0.2, HE + 0.05, 0.012), hw[0].p(hx + 0.2, HE + 0.32, 0.012), hw[0].p(hx - 0.2, HE + 0.32, 0.012), "paper") if B.LOD < 2 else None
    if B.LOD < 2:
        letters("1925", CALADEA, 0.14, hw[0].p(hx, HE + 0.19, 0.014), X_, "black", 0.004, mat=KIT)
    # gallery: corbels, plate, railing
    g = H1; rt_ = rad(H1)
    B.mb.next(); loft(B.mb, [ring(rt_, g - 0.35), ring(rt_ + 0.14, g - 0.22), ring(rt_ + 0.14, g)], lambda i, j: (0.3 + j * 10.8 / n / REP, fc((0, 0.2, 0.42)[i])), mc, True)
    if B.LOD < 2:
        for q in np.arange(lod(12, 8)) / lod(12, 8) * 2 * np.pi:
            d = V3(math.cos(q), 0, math.sin(q)); s = np.cross(d, UP); bar(d * (rt_ - 0.02) + UP * (g - 0.75), d * 2.42 + UP * (g - 0.02), 0.09, 0.07, "iron", s, ends=False); bar(d * (rt_ - 0.02) + UP * (g - 0.02), d * 2.45 + UP * (g - 0.02), 0.09, 0.07, "iron", s)
    B.mb.next(); mi, hi, fi = strip("iron"); G = 2.55; loft(B.mb, [ring(1.3, g), ring(G, g), ring(G, g + 0.09), ring(1.0, g + 0.09)], lambda i, j: (j * 16.0 / n / REP, fi((0.02, 0.10, 0.05, 0.02)[i])), mi, True)
    N_ = lod(24, 14, 8); P0 = [V3(2.46 * math.cos(q), g + 0.09, 2.46 * math.sin(q)) for q in np.arange(N_) / N_ * 2 * np.pi]
    for i in range(N_):
        p, q = P0[i], P0[(i + 1) % N_]
        for y in lod((0.36, 0.70, 1.05), (0.55, 1.05), (1.05,)):
            tube([p + UP * y, q + UP * y], 0.017 if y < 1 else 0.026, 4, "iron")
        if B.LOD < 2 or i % 2 == 0:
            tube([p, p + UP * 1.05], 0.022, 4, "iron"); turn(p + UP * 1.05, p + UP * 1.15, [(0, 0.015), (0.5, 0.04), (1, 0.01)], 6, "iron") if B.LOD == 0 else None
    # lantern: murette, glass with bars, lens, roof
    k = lod(12, 8, 6); g += 0.09; L0, L1, R_ = g + 0.85, g + 2.75, 1.22; mk, (u0, v0, u1, v1) = reg("white", 6); lr = lambda r, y: np.array([(r * math.cos(q), y, -r * math.sin(q)) for q in np.arange(k) / k * 2 * np.pi]); B.mb.next(); loft(B.mb, [lr(R_ + 0.06, g), lr(R_ + 0.06, L0 - 0.08), lr(R_ + 0.12, L0 - 0.07), lr(R_ + 0.12, L0)], lambda i, j: (u0 + (u1 - u0) * abs((j / k * 6) % 2 - 1), v0 + (v1 - v0) * i / 3), mk, True); cap_ = lr(R_ + 0.12, L0); V = cap_ if newell(cap_)[1] > 0 else cap_[::-1]; poly(V, [(u0 + (u1 - u0) * (0.5 + 0.3 * q[0]), v0 + (v1 - v0) * (0.5 + 0.3 * q[2])) for q in V], mk)
    A, C = lr(R_, L0), lr(R_, L1)
    for i in range(k):
        j = (i + 1) % k; quad(A[i], A[j], C[j], C[i], "clear", GLASS)
        if B.LOD < 2:
            bar(A[i], C[i], 0.05, 0.05, "iron", V3(A[i][0], 0, A[i][2]), ends=False)
            for y in lod((0.33, 0.67), ()):
                bar(A[i] + UP * y * (L1 - L0), A[j] + UP * y * (L1 - L0), 0.03, 0.03, "iron", V3(A[i][0] + A[j][0], 0, A[i][2] + A[j][2]), ends=False, back=False)
    yc = (L0 + L1) / 2; turn((0, L0, 0), (0, yc - 0.62, 0), [(0, 0.34), (0.1, 0.34), (0.2, 0.2), (0.85, 0.2), (1, 0.5)], 12, "brass"); turn((0, yc - 0.60, 0), (0, yc + 0.60, 0), [(0, 0.30), (0.2, 0.42), (0.5, 0.47), (0.8, 0.42), (1, 0.30)], 14, "g_warm", LAMP, True, True)
    if B.LOD == 0:                                                                                                                              # prism rings round the light
        for i, y in enumerate((-0.58, -0.47, -0.36, 0.36, 0.47, 0.58)):
            r = 0.44 + 0.10 * (1 - abs(y) / 0.6); turn((0, yc + y - 0.035, 0), (0, yc + y + 0.035, 0), [(0, r), (0.5, r + 0.05), (1, r), (0.5, r - 0.02), (0, r)], 14, "lens")
        for q in np.arange(6) / 6 * 2 * np.pi:
            bar((0.56 * math.cos(q), yc - 0.64, 0.56 * math.sin(q)), (0.56 * math.cos(q), yc + 0.64, 0.56 * math.sin(q)), 0.035, 0.03, "brass", V3(math.cos(q), 0, math.sin(q)), ends=False)
        for q in np.arange(4) / 4 * 2 * np.pi + 0.4:
            d = V3(math.cos(q), 0, math.sin(q)) * 0.52 + UP * yc; turn(d, d + unit(V3(math.cos(q), 0, math.sin(q))) * 0.05, [(0, 0.24), (0.5, 0.19), (1, 0.06)], 10, "g_warm", LAMP, cap1=True)
    turn((0, L1 - 0.06, 0), (0, L1 + 1.35, 0), [(0, R_ + 0.02), (0.02, R_ + 0.22), (0.09, R_ + 0.22), (0.10, R_ + 0.06), (0.30, R_ * 0.93), (0.50, R_ * 0.70), (0.66, R_ * 0.40), (0.74, 0.17), (0.76, 0.17), (0.80, 0.24), (0.88, 0.26), (0.96, 0.16), (1.0, 0.03)] if B.LOD < 2 else [(0, R_ + 0.2), (0.1, R_ + 0.1), (0.5, R_ * 0.7), (0.8, 0.2), (1, 0.05)], 16, "red", cap0=False, around=2)
    turn((0, L1 - 0.05, 0), (0, L1 - 0.04, 0), [(0, R_ + 0.21), (1, 0.05)], 14, "dark"); tube([(0, L1 + 1.3, 0), (0, 19.0, 0)], [0.022, 0.006], 5, "iron")
    light((0, yc, 0), 4, 6.0, 400, 0xFFE0A8, 7, (0.0, -0.01, 1.0))
    if B.LOD < 2:                                                                                                                               # lightning cable, notice board, cans, a coil of rope, bench, flower bed
        q = math.radians(152); d = V3(math.cos(q), 0, math.sin(q)); tube([d * (rad(y) + 0.03) + UP * y for y in np.linspace(0.8, H1 - 0.4, 6)], 0.014, 4, "copper"); bench((2.2, 0, 2.95), -0.45, 1.5, "b1"); bin_((-1.45, 0, 3.0), 0.26, 0.66); [plant((x, 0, z), 0.5, 14, "leaf2", 0.6, 0.04, flowers=3) for x, z in ((1.35, 3.3), (2.9, 1.2), (-3.0, 0.6), (-2.2, 2.2))]; crate((-2.35, 0, 2.2), (0.5, 0.3, 0.4), "b2"); tube([(-2.75 + 0.2 * math.cos(q), 0.03 + 0.008 * q, 1.75 + 0.2 * math.sin(q)) for q in np.arange(lod(20, 8)) * lod(0.8, 1.7)], 0.02, 4, "rope")


def water_tower():
    """Redwood stave tank on six braced legs; a windmill would have filled it, now a pump does."""
    n = lod(28, 16, 8); T0, T1, R_ = 6.95, 9.95, 1.68; legs = 4; P_ = []
    for i in range(legs):
        q = math.pi / 4 + i * math.pi / 2; d = V3(math.cos(q), 0, math.sin(q)); P_.append((d * 2.08, d * 1.50)); block(d * 2.12 + V3(-0.26, -0.6, -0.26), d * 2.12 + V3(0.26, 0.16, 0.26), "conc", "xXYzZ"); bar(d * 2.11 + UP * 0.12, d * 1.50 + UP * (T0 - 0.35), 0.21, 0.21, "b3", d, ends=False)
    at = lambda i, y: P_[i % legs][0] + (P_[i % legs][1] - P_[i % legs][0]) * (y / (T0 - 0.35)) + UP * y; lv = (0.35, 2.55, 4.6, 6.45)
    for i in range(legs):
        d = unit(at(i, 0) + at(i + 1, 0))
        for y in lv[1:]:
            bar(at(i, y), at(i + 1, y), 0.17, 0.09, "b2", d, ends=B.LOD == 0)
        for a, b in zip(lv[:-1], lv[1:]):
            if B.LOD < 2:
                tube([at(i, a), at(i + 1, b)], 0.016, 4, "rust"); tube([at(i + 1, a), at(i, b)], 0.016, 4, "rust")
                c = (at(i, a) + at(i + 1, b) + at(i + 1, a) + at(i, b)) / 4; turn(c - d * 0.02, c + d * 0.02, [(0, 0.07), (1, 0.07)], 8, "rust", cap0=True, cap1=True) if B.LOD == 0 else None
            elif a < 1:
                bar(at(i, lv[0]), at(i + 1, lv[-1]), 0.05, 0.05, "rust", d, ends=False, back=False, sides=False); bar(at(i + 1, lv[0]), at(i, lv[-1]), 0.05, 0.05, "rust", d, ends=False, back=False, sides=False)
    # cap beams, joists, round floor
    for s in (-1, 1):
        bar((-1.95, T0 - 0.27, s * 1.06), (1.95, T0 - 0.27, s * 1.06), 0.20, 0.24, "b3", UP)
    for x in np.linspace(-1.75, 1.75, lod(9, 5, 3)):
        bar((x, T0 - 0.07, -math.sqrt(max(0.2, 2.2 ** 2 - x * x))), (x, T0 - 0.07, math.sqrt(max(0.2, 2.2 ** 2 - x * x))), 0.075 if B.LOD == 0 else 0.12, 0.16, "b1", UP)
    m, hs, fv = strip("bare"); rg = lambda r, y, k=n: np.array([(r * math.cos(q), y, -r * math.sin(q)) for q in np.arange(k) / k * 2 * np.pi])
    G = 2.25; mt, _, ft = strip("b0")
    for sg, y in ((1, T0 + 0.05), (-1, T0 + 0.01)):
        kq = lod(24, 12, 6)
        for i in range(kq):
            a, b = rg(G, y, kq)[i], rg(G, y, kq)[(i + 1) % kq]; V = [a, b, b * 0.45 + UP * y * 0.55, a * 0.45 + UP * y * 0.55][::sg]; u = B.R.random(); poly(V, [(u, fv(0.02)), (u, fv(0.62)), (u + 0.15, fv(0.42)), (u + 0.15, fv(0.2))][::sg], m)
    B.mb.next(); loft(B.mb, [rg(G, T0 + 0.01, lod(24, 12, 6)), rg(G, T0 + 0.05, lod(24, 12, 6))], lambda i, j: (j * 0.09, ft(0.05 + i * 0.04)), mt, True)
    # staves: grain upright, one board of the strip each
    for i in range(n):
        a0, a1 = i / n * 2 * np.pi, (i + 1) / n * 2 * np.pi; f = lambda q, r, y: V3(r * math.cos(q), y, -r * math.sin(q)); w_ = 2 * math.pi * R_ / n; k5 = max(1, int(round(w_ / 0.2))); o = (B.R.integers(0, 6 - k5)) * 0.2 if k5 < 5 else 0; u = B.R.random(); dn = 0.0 if B.LOD else B.R.normal(0, 0.012); B.mb.next(); wd = min(hs - 0.01, 0.2 * k5)
        B.mb.add(np.array([f(a0, R_, T0 + 0.05), f(a1, R_, T0 + 0.05), f(a1, R_ - 0.05, T1 + dn), f(a0, R_ - 0.05, T1 + dn)]), [[0, 1, 2, 3]], [[(u, fv(o)), (u, fv(o + wd)), (u + 3 / REP, fv(o + wd)), (u + 3 / REP, fv(o))]], m)
    for i, y in enumerate(lod((0.12, 0.36, 0.62, 0.92, 1.28, 1.70, 2.20, 2.72), (0.12, 0.6, 1.28, 2.2), (0.6, 2.0))):                             # hoops lie closer where the water presses
        r = R_ - 0.05 * y / 3 + 0.012; tube([(r * math.cos(q), T0 + 0.05 + y, -r * math.sin(q)) for q in np.arange(n) / n * 2 * np.pi], 0.014 if B.LOD < 2 else 0.03, 4 if B.LOD < 2 else 3, "rust", closed=True)
        if B.LOD == 0:
            q = 0.7 + i * 0.5; d = V3(math.cos(q), 0, -math.sin(q)); block(d * (r + 0.02) + UP * (T0 + 0.02 + y) - 0.03, d * (r + 0.02) + UP * (T0 + 0.08 + y) + 0.03, "rust")
    # conical roof of shakes with a hatch
    ms, h2, f2 = strip("shake"); kr = lod(16, 10, 6); Rr = R_ + 0.28; sl = math.hypot(Rr, 1.05)
    rows = lod(3, 3, 1)
    for i in range(rows):
        t0, t1 = i / rows, (i + 1) / rows; u = B.R.random(); B.mb.next(); a, b = rg(Rr * (1 - t0), T1 - 0.02 + 1.05 * t0, kr), rg(max(0.03, Rr * (1 - t1)), T1 - 0.02 + 1.05 * t1, kr); loft(B.mb, [a, b], lambda i_, j: (u + (j / kr) * 2 * math.pi * Rr * (1 - (t0 if i_ == 0 else t1) * 0.7) / REP, f2(i_ * min(h2, sl / rows))), ms, True)
    V = rg(Rr, T1 - 0.05, kr); V = V if newell(V)[1] < 0 else V[::-1]; poly(V, [(0.1 + q[0] / REP, fv(0.5 + q[2] * 0.2)) for q in V], m); turn((0, T1 + 0.95, 0), (0, T1 + 1.22, 0), [(0, 0.12), (0.3, 0.14), (0.4, 0.05), (0.7, 0.07), (1, 0.01)], 8, "rust")
    if B.LOD < 2:
        q = 0.9; c = V3(math.cos(q) * 1.1, T1 + 0.50, math.sin(q) * 1.1); k = mark(); block((-0.3, -0.04, -0.3), (0.3, 0.08, 0.3), "varnish"); a = math.atan2(1.05, Rr); d = V3(math.cos(q), 0, math.sin(q)); s = np.cross(UP, d); u_ = unit(d * math.sin(a) + UP * math.cos(a)); moved(k, M=np.stack([s, u_, np.cross(s, u_)], 1)); moved(k, c)
        # ladder with a cage, pipe, float gauge
        w = 0.22; za, zb = 2.72, 1.98
        for x in (-w, w):
            tube([(x, 0.0, za), (x, T0 + 0.1, 2.34), (x, T0 + 0.1, 2.34), (x, T1 + 0.05, zb)][:2] + [(x, T0 + 1.15, 2.30)], 0.022, 5, "iron"); tube([(x, T0 + 0.05, 1.76), (x, T1 + 0.25, 1.80)], 0.018, 4, "iron")
        for y in np.arange(0.35, T0 + 0.9, lod(0.31, 0.62)):
            z = za + (2.34 - za) * y / T0; tube([(-w, y, z), (w, y, z)], 0.012, 4, "iron")
        for y in np.arange(T0 + 0.4, T1 + 0.2, lod(0.31, 0.62)):
            tube([(-w, y, 1.77), (w, y, 1.77)], 0.010, 4, "iron")
        N_ = lod(18, 10); an = np.arange(N_ + 1) / N_ * (2 * np.pi - 0.5) + math.pi / 2 + 0.25; Pp = [V3(2.18 * math.cos(q), T0 + 0.05, 2.18 * math.sin(q)) for q in an]
        for y in (0.5, 0.95):
            tube([p + UP * y for p in Pp], 0.018, 4, "iron")
        for p in Pp:
            tube([p, p + UP * 0.95], 0.016, 4, "iron")
        tube([(0.0, -0.5, 0.0), (0.0, T0 - 0.1, 0.0)], 0.075, 8, "rust"); tube([(0.35, 0.0, -0.35), (0.35, T0 - 0.35, -0.35), (0.2, T0 - 0.05, -0.2)], 0.035, 6, "galv")
        d = V3(1, 0, 0) * (R_ + 0.05); bar(d + UP * (T0 + 0.4), d + UP * (T1 - 0.3), 0.16, 0.02, "white", X_, back=False); [bar(d + V3(0.012, y, -0.08), d + V3(0.012, y, 0.02), 0.012, 0.01, "black", X_, back=False, ends=False) for y in np.arange(T0 + 0.5, T1 - 0.35, 0.25)] if B.LOD == 0 else None
        # pump house and trough at the foot
        k = mark(); block((-0.5, -0.3, -0.35), (0.5, 0.95, 0.35), "bare"); quad((-0.32, 0.1, 0.352), (0.32, 0.1, 0.352), (0.32, 0.88, 0.352), (-0.32, 0.88, 0.352), "louvre"); lo = V3(-0.62, 0.92, 0.50); b = unit(V3(0, 0.35, -1)); slope(lo, X_, b, 1.24, 1.08, "corr", 0.03, "bare"); moved(k, (-0.75, 0, -0.55), 0.35)
        c = V3(1.0, 0, 0.55); turn(c, c + UP * 0.55, [(0, 0.50), (0.5, 0.52), (1, 0.52), (1, 0.49), (0.8, 0.48)], 16, "galv"); turn(c + UP * 0.44, c + UP * 0.45, [(0, 0.49), (1, 0.01)], 14, "lens"); tube([(0.0, 0.8, 0.0), (0.45, 0.8, 0.25), (0.62, 0.78, 0.34), (0.66, 0.62, 0.36)], 0.022, 6, "galv"); turn((0.3, 0.8, 0.16), (0.3, 0.98, 0.16), [(0, 0.012), (0.8, 0.012), (0.8, 0.07), (1, 0.07)], 8, "red", cap1=True)
        [plant(p, 0.55, 14, "leaf2", 0.5, 0.035) for p in ((1.75, 0, 0.9), (0.4, 0, 1.3), (-1.0, 0, 0.6), (1.2, 0, -1.4))]; bin_((-1.35, 0, 0.75), 0.17, 0.3)
    settle(0.02, None, 91)


def greenhouse():
    """Small nursery: brick foot, white-painted frame, dusty panes, benches full of plants, a string of bulbs."""
    x0, x1, z0, z1, BY, E, PT = -3.9, 3.9, -1.9, 1.9, 0.72, 2.02, 0.62; ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; half = (z1 - z0) / 2; top = E + half * PT; dw = 1.0; dc = half
    footing(x0, x1, z0, z1, 0.0, "conc", -0.02)
    for w in ws:
        skin(w, 0.0, BY, "brick", [hole((dc, 0.02, dw, 1.0))] if w is rt else ()); 
        if B.LOD < 2:
            skin(Wall((w.p(w.L, 0, -0.14)[0], w.p(w.L, 0, -0.14)[2]), -w.a, w.L), 0.0, BY, "brick", [hole((w.L - dc, 0.02, dw, 1.0))] if w is rt else ()) if B.LOD == 0 else None
        segs = ((0, dc - dw / 2), (dc + dw / 2, w.L)) if w is rt else ((0, w.L),)
        for a, b in segs:
            bar(w.p(a, BY + 0.02, -0.06), w.p(b, BY + 0.02, -0.06), 0.24, 0.06, "tw1", UP)
        bar(w.p(0, E, -0.03), w.p(w.L, E, -0.03), 0.10, 0.09, "tw0", w.n, ends=False)
    slabq([(x0, 0.03, z1), (x1, 0.03, z1), (x1, 0.03, z0), (x0, 0.03, z0)], "conc")

    def pane(a, b, c, d, n):
        """Both sides of a sheet of glass; a few are gone, a few were whitewashed against the sun."""
        r = B.R.random()
        if r < 0.03 and B.LOD == 0:
            return
        nm, m = "dusty", GLASS; quad(a, b, c, d, nm, m, part=(0, 0, 1, 1), flip=B.R.random() < 0.5)
        if B.LOD < 2:
            quad(b, a, d, c, nm, m)
    # long walls
    for w in (fr, bk):
        k = lod(11, 6, 1); sp = w.L / k
        for i in range(k):
            pane(w.p(i * sp, BY + 0.05, -0.03), w.p((i + 1) * sp, BY + 0.05, -0.03), w.p((i + 1) * sp, E - 0.04, -0.03), w.p(i * sp, E - 0.04, -0.03), w.n)
        for i in range(lod(12, 12, 5)):
            s = w.L * i / (lod(12, 12, 5) - 1); bar(w.p(s, BY, -0.03), w.p(s, E, -0.03), 0.05 if 0 < s < w.L - 0.01 else 0.10, 0.07 if B.LOD < 2 else 0.05, "tw1", w.n, ends=False)
    # gable walls
    for w in (rt, lf):
        ln = rakes(E, half, PT); dor = w is rt; cuts = [0, 0.7, dc - dw / 2, dc, dc + dw / 2, w.L - 0.7, w.L]; tp = lambda s: min(E + PT * s, E + PT * (w.L - s))
        if B.LOD == 2:
            cuts = [0, dc, w.L]
        for a, b in zip(cuts[:-1], cuts[1:]):
            lo = 2.06 if dor and dc - dw / 2 - 0.01 < (a + b) / 2 < dc + dw / 2 + 0.01 and B.LOD < 2 else BY + 0.05; pane(w.p(a, lo, -0.03), w.p(b, lo, -0.03), w.p(b, tp(b) - 0.02, -0.03), w.p(a, tp(a) - 0.02, -0.03), w.n)
        for s in cuts[1:-1] if B.LOD < 2 else (dc - 0.5, dc + 0.5):
            y0 = 0.02 if dor and abs(abs(s - dc) - dw / 2) < 0.01 else (2.06 if dor and abs(s - dc) < 0.01 else BY); bar(w.p(s, y0, -0.03), w.p(s, tp(s), -0.03), 0.055, 0.07, "tw1", w.n, ends=False)
        for s in (0.03, w.L - 0.03):
            bar(w.p(s, BY, -0.03), w.p(s, E, -0.03), 0.10, 0.09, "tw0", w.n, ends=False)
        for a, b in ((0, half), (w.L, half)):
            bar(w.p(a, E, 0.0), w.p(b, top, 0.0), 0.12, 0.07, "tw0", w.n, ends=False)
    # door stands ajar
    if B.LOD < 2:
        c0 = rt.p(dc - dw / 2 + 0.03, 0, -0.02); ang = 0.55; da = rt.a * math.cos(ang) + rt.n * math.sin(ang); w = Wall((c0[0], c0[2]), da, dw - 0.05)
        for p, q in (((0.04, 0.05), (0.04, 2.0)), ((w.L - 0.04, 0.05), (w.L - 0.04, 2.0)), ((0, 0.09), (w.L, 0.09)), ((0, 0.92), (w.L, 0.92)), ((0, 1.96), (w.L, 1.96))):
            bar(w.p(*p), w.p(*q), 0.085, 0.045, "tg", w.n)
        for f in (1, -1):
            c = [w.p(0.05, 0.96), w.p(w.L - 0.05, 0.96), w.p(w.L - 0.05, 1.92), w.p(0.05, 1.92)]; e = [w.p(0.05, 0.12), w.p(w.L - 0.05, 0.12), w.p(w.L - 0.05, 0.90), w.p(0.05, 0.90)]; c, e = (c, e) if f > 0 else ([c[1], c[0], c[3], c[2]], [e[1], e[0], e[3], e[2]]); quad(*c, "dusty", GLASS); quad(*e, "teal")
        bar(rt.p(dc - dw / 2, 2.05, -0.03), rt.p(dc + dw / 2, 2.05, -0.03), 0.08, 0.08, "tw0", rt.n)
    # glass roof
    sl = math.hypot(1, PT); ln_ = half * sl + 0.14
    for sg in (1, -1):
        out = Z_ * sg; a = np.cross(UP, out); b = (UP * PT - out) / sl; n = np.cross(a, b); lo = out * (half + 0.12) + UP * (E + 0.03 - 0.12 * PT) - a * (x1 + 0.06); la = 2 * (x1 + 0.06); k = lod(12, 6, 1); sp = la / k; op = 3 if sg > 0 else 8
        for i in range(k):
            for t0, t1 in lod(((0, 0.52), (0.50, 0.985)), ((0, 0.985),), ((0, 1.0),)):
                if B.LOD == 0 and i == op and t0 > 0.1:                                                                                     # one flap open for air
                    h = lo + a * i * sp + b * ln_ * 0.98 + n * 0.03; d = unit(-b * 0.86 + n * 0.5); q = [h + d * 0.95, h + a * sp + d * 0.95, h + a * sp, h]; pane(*q, n)
                    for u, v in ((q[0], q[3]), (q[1], q[2]), (q[0], q[1])):
                        bar(u, v, 0.045, 0.03, "tw1", n)
                    continue
                pane(lo + a * i * sp + b * ln_ * t0 + n * (0.01 if t0 else 0.018), lo + a * (i + 1) * sp + b * ln_ * t0 + n * (0.01 if t0 else 0.018), lo + a * (i + 1) * sp + b * ln_ * t1 + n * 0.004, lo + a * i * sp + b * ln_ * t1 + n * 0.004, n)
        for i in range(lod(13, 13, 4)):
            s = la * i / (lod(13, 13, 4) - 1); bar(lo + a * s + n * 0.0, lo + a * s + b * ln_, 0.045 if B.LOD < 2 else 0.07, 0.06, "tw1", n, ends=B.LOD == 0)
        bar(lo - n * 0.01, lo + a * la - n * 0.01, 0.09, 0.05, "tw0", out)
        g = lo + out * 0.06; gutter(g, g + a * la, out)
    bar((x0 - 0.1, top + 0.10, 0), (x1 + 0.1, top + 0.10, 0), 0.16, 0.05, "tw0", UP)
    if B.LOD < 2:
        for x in np.linspace(x0 + 0.6, x1 - 0.6, lod(11, 0)):
            turn((x, top + 0.12, 0), (x, top + 0.24, 0), [(0, 0.02), (0.6, 0.025), (1, 0.004)], 5, "white")
        for x in (-2.0, 0.0, 2.0):
            bar((x, E, z0 + 0.05), (x, E, z1 - 0.05), 0.05, 0.05, "galv", UP, ends=False)
    # benches and plants
    for z in (-1.32, 1.32):
        bar((x0 + 0.25, 0.80, z), (x1 - (0.25 if z < 0 else 0.35), 0.80, z), 0.85, 0.045, "b1", UP) if B.LOD == 2 else [bar((x0 + 0.25, 0.80, z + d), (x1 - 0.3, 0.80, z + d), 0.19, 0.035, "b1", UP) for d in (-0.31, -0.10, 0.10, 0.31)]
        if B.LOD < 2:
            for x in np.linspace(x0 + 0.5, x1 - 0.6, 4):
                for d in (-0.33, 0.33):
                    bar((x, 0.03, z + d), (x, 0.79, z + d), 0.06, 0.06, "b2", Z_, ends=False)
        k = lod(13, 7, 5)
        for i in range(k):
            x = x0 + 0.5 + (x1 - x0 - 1.15) * i / (k - 1) + 0.06 * B.R.normal(); q = V3(x, 0.82, z + 0.14 * (-1) ** i); kind = ("leaf", "leaf2", "leaf")[i % 3]
            if B.LOD == 2:
                turn(q, q + UP * 0.5, [(0, 0.12), (0.5, 0.26), (1, 0.05)], 6, kind); continue
            pot(q, 0.10 + 0.03 * (i % 3), 0.17, "terra", kind, 0.42 + 0.10 * (i % 3), 13, 4 if i % 2 else 0)
        if B.LOD == 0:
            for i in range(3):
                crate((x0 + 0.6 + i * 1.6 + (0.5 if z > 0 else 0), 0.03, z - 0.25), (0.55, 0.26, 0.42), "b2")
    if B.LOD < 2:
        for i, x in enumerate(np.linspace(x0 + 0.5, x1 - 0.5, lod(8, 4))):                                                                 # string of bulbs under the ridge
            y = top - 0.32 - 0.05 * (i % 2); turn((x, y + 0.07, 0), (x, y - 0.03, 0), [(0, 0.012), (0.3, 0.02), (0.65, 0.042), (1, 0.01)], 6, "g_warm")
        tube([(x, top - 0.24 - 0.05 * (i % 2), 0) for i, x in enumerate(np.linspace(x0 + 0.5, x1 - 0.5, lod(8, 4)))], 0.006, 3, "black")
    else:
        quad((x0 + 0.5, top - 0.35, 0.02), (x1 - 0.5, top - 0.35, 0.02), (x1 - 0.5, top - 0.25, 0.02), (x0 + 0.5, top - 0.25, 0.02), "g_warm")
    light((-1.8, 2.5, 0), 1, 0.4, 6); light((1.8, 2.5, 0), 1, 0.4, 6)
    # outside: barrel, cans, barrow, tomato canes
    if B.LOD < 2:
        turn((x0 - 0.35, 0, z1 - 0.1), (x0 - 0.35, 0.92, z1 - 0.1), [(0, 0.24), (0.25, 0.285), (0.5, 0.30), (0.75, 0.285), (1, 0.25), (1, 0.23), (0.9, 0.23)], 13, "varnish"); turn((x0 - 0.35, 0.82, z1 - 0.1), (x0 - 0.35, 0.83, z1 - 0.1), [(0, 0.23), (1, 0.01)], 10, "lens"); [turn((x0 - 0.35, y, z1 - 0.1), (x0 - 0.35, y + 0.04, z1 - 0.1), [(0, 0.292), (1, 0.292)], 13, "rust") for y in (0.24, 0.62)]
        for i in range(6):
            pot((x0 + 0.7 + i * 0.42 + 0.05 * B.R.normal(), 0, z1 + 0.32 + 0.06 * (i % 2)), 0.12 + 0.03 * (i % 3), 0.20, "terra", "leaf" if i % 2 else "leaf2", 0.36, 11, 5)
        k = mark(); quad((-0.35, 0.28, 0.45), (0.35, 0.28, 0.45), (0.42, 0.62, 0.55), (-0.42, 0.62, 0.55), "teal"); quad((0.35, 0.28, -0.35), (-0.35, 0.28, -0.35), (-0.42, 0.62, -0.55), (0.42, 0.62, -0.55), "teal"); [quad(*[V3(s * a, b, c * s) for a, b, c in ((0.35, 0.28, 0.45 if s > 0 else 0.35), (0.35, 0.28, -0.35 if s > 0 else -0.45), (0.42, 0.62, -0.55), (0.42, 0.62, 0.55))], "teal") for s in (1, -1)]; block((-0.38, 0.5, -0.5), (0.38, 0.56, 0.5), "soil", "Y"); tyre((0, 0.19, 0.72), X_, 0.19, 0.07); [tube([(s * 0.10, 0.19, 0.72), (s * 0.24, 0.27, 0.2), (s * 0.30, 0.55, -1.05)], 0.018, 5, "varnish") for s in (-1, 1)]; [tube([(s * 0.24, 0.28, -0.2), (s * 0.26, 0.0, -0.38)], 0.015, 4, "iron") for s in (-1, 1)]; plant((0.1, 0.55, 0.1), 0.35, 12, "leaf", 0.6, flowers=5); moved(k, (1.9, 0, z1 + 0.75), 1.1)
    settle(0.008, None, 101)
