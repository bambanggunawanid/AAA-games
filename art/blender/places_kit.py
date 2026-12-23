"""Building blocks of places.glb: walls with openings, windows, doors, roofs, porches, small household things.

Everything is built in the glTF frame (x to the right when you look at the front, y up, front +Z) with the mesh builder of
bridge.py.  `B.LOD` says how much a block may spend: 0 all of it, 1 openings flat on the wall and no small parts, 2 the bare
silhouette.  Strips of the two trim sheets are named by their row, atlas pictures by their region (places_tex.py).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places_tex import *

WOOD, HARD, KIT, GLASS, NIGHT, LAMP = range(6)
V3 = lambda *a: np.array(a, float)
X_, UP, Z_ = V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)


class B:
    LOD = 0; mb = None; R = None; lights = []


def lod(*v):
    """lod(a, b, c): the value for the level being built."""
    return v[min(B.LOD, len(v) - 1)]


def unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)


def strip(name):
    """-> material, height in metres, v(m above the strip's lower edge)"""
    m, (y, h) = (WOOD, WOOD_ROWS[name]) if name in WOOD_ROWS else (HARD, HARD_ROWS[name])
    return m, h / PPM, lambda q: 1 - (y + h - min(max(q * PPM, 0.6), h - 0.6)) / S


def reg(name, i=2):
    if name in K:
        x, y, w, h = K[name]; return KIT, ((x + i) / 2048, 1 - (y + h - i) / 1024, (x + w - i) / 2048, 1 - (y + i) / 1024)
    x, y, w, h = P[name]; return NIGHT, ((x + i) / PS, 1 - (y + h - i) / PS, (x + w - i) / PS, 1 - (y + i) / PS)


def poly(V, uv, mat):
    B.mb.next(); B.mb.add(np.array(V, float), [list(range(len(V)))], [uv], mat)


def quad(a, b, c, d, name, mat=None, flip=False, part=(0, 0, 1, 1)):
    """A picture on a flat rectangle, corners counter-clockwise from the lower left as you look at it."""
    m, (u0, v0, u1, v1) = reg(name); u0, u1 = u0 + (u1 - u0) * part[0], u0 + (u1 - u0) * part[2]; v0, v1 = v0 + (v1 - v0) * part[1], v0 + (v1 - v0) * part[3]
    if flip:
        u0, u1 = u1, u0
    poly([a, b, c, d], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], m if mat is None else mat)


def bar(p0, p1, w, t, name, up=UP, ends=True, back=True, sides=True, off=None):
    """Straight member from p0 to p1 along its centre line: w across, t thick, its broad side towards `up`."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L_ = np.linalg.norm(p1 - p0); a = (p1 - p0) / L_; n = np.asarray(up, float); n = unit(n - a * (n @ a)); s = np.cross(a, n) * w / 2; n = n * t / 2; V, F, T = [], [], []
    if name in K or name in P:
        mat, (x0, y0, x1, y1) = reg(name, 5); kl = min(1.0, max(L_, 0.05) / 0.7); kw = min(1.0, max(w, 0.03) / 0.7); U = lambda q: x0 + (x1 - x0) * kl * q / L_; Vv = lambda m: y0 + (y1 - y0) * kw * min(m / w, 1); e0, e1 = 0.0, 0.0
    else:
        mat, hs, fv = strip(name); u0 = B.R.random() if off is None else off; k = min(1.0, (hs - 0.004) / w); o = B.R.random() * max(0.0, hs - 0.004 - w * k) + 0.002; U = lambda q: u0 + q / REP; Vv = lambda m: fv(o + m * k)

    def f(pts, uv):
        b = len(V); V.extend(pts); F.append([b, b + 1, b + 2, b + 3]); T.append(uv)
    f([p0 + s + n, p1 + s + n, p1 - s + n, p0 - s + n], [(U(0), Vv(0)), (U(L_), Vv(0)), (U(L_), Vv(w)), (U(0), Vv(w))])
    if back:
        f([p0 - s - n, p1 - s - n, p1 + s - n, p0 + s - n], [(U(0), Vv(w)), (U(L_), Vv(w)), (U(L_), Vv(0)), (U(0), Vv(0))])
    if sides:
        f([p0 + s - n, p1 + s - n, p1 + s + n, p0 + s + n], [(U(0), Vv(min(t, w))), (U(L_), Vv(min(t, w))), (U(L_), Vv(0)), (U(0), Vv(0))]); f([p0 - s + n, p1 - s + n, p1 - s - n, p0 - s - n], [(U(0), Vv(w)), (U(L_), Vv(w)), (U(L_), Vv(max(w - t, 0))), (U(0), Vv(max(w - t, 0)))])
    if ends:
        q = min(w, t); cap = [(U(0), Vv(0)), (U(min(q, L_)), Vv(0)), (U(min(q, L_)), Vv(w)), (U(0), Vv(w))]
        f([p1 - n - s, p1 + n - s, p1 + n + s, p1 - n + s], cap); f([p0 - n + s, p0 + n + s, p0 + n - s, p0 - n - s], cap)
    B.mb.next(); B.mb.add(np.array(V), F, T, mat)


def block(lo, hi, name, faces="xXyYzZ", mat=None, whole=False):
    """Axis-aligned box.  A strip name is laid in metres (rows of the strip above each other), a region is stretched over every side."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); x0, y0, z0 = lo; x1, y1, z1 = hi
    sd = {"Z": ((x0, z1), X_, x1 - x0), "X": ((x1, z1), -Z_, z1 - z0), "z": ((x1, z0), -X_, x1 - x0), "x": ((x0, z0), Z_, z1 - z0)}
    for f in faces:
        if f in sd:
            w = Wall(*sd[f])
            if name in K or name in P:
                quad(w.p(0, y0), w.p(w.L, y0), w.p(w.L, y1), w.p(0, y1), name, mat)
            else:
                skin(w, y0, y1, name)
        else:
            y = y1 if f == "Y" else y0; c = [(x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0)]; c = c if f == "Y" else c[::-1]
            if name in K or name in P:
                quad(*c, name, mat)
            else:
                slabq(c, name)


def slabq(c, name):
    """Horizontal or sloping rectangle (corner order as for quad) covered with rows of a strip along its first side."""
    a, b, d = np.asarray(c[0], float), np.asarray(c[1], float), np.asarray(c[3], float); m, hs, fv = strip(name); la, lb = np.linalg.norm(b - a), np.linalg.norm(d - a); ea, eb = (b - a) / la, (d - a) / lb; k = max(1, int(math.ceil(lb / hs - 0.05))) if B.LOD < 2 else max(1, int(round(lb / hs / 2)))
    for i in range(k):
        q0, q1 = lb * i / k, lb * (i + 1) / k; u = B.R.random(); r = min(hs, lb / k); poly([a + eb * q0, b + eb * q0, b + eb * q1, a + eb * q1], [(u, fv(0)), (u + la / REP, fv(0)), (u + la / REP, fv(r)), (u, fv(r))], m)


class Wall:
    """Upright rectangle: starts at (x, z), runs along a, its face looks along a x up."""

    def __init__(self, xz, a, L):
        self.o = V3(xz[0], 0, xz[1]); self.a = np.asarray(a, float); self.L = L; self.n = np.cross(self.a, UP)

    def p(self, s, y, d=0.0):
        return self.o + self.a * s + UP * y + self.n * d


def walls(x0, x1, z0, z1):
    """front, right, back, left"""
    return Wall((x0, z1), X_, x1 - x0), Wall((x1, z1), -Z_, z1 - z0), Wall((x1, z0), -X_, x1 - x0), Wall((x0, z0), Z_, z1 - z0)


UPRIGHT = {"red", "bare", "brn", "corr"}


def clip(pts, c, m):
    """Keep the part of a polygon (s, y) below the line y = c + m s."""
    out = []; f = [c + m * s - y for s, y in pts]
    for i in range(len(pts)):
        j = (i + 1) % len(pts); p, q = pts[i], pts[j]
        if f[i] >= -1e-9:
            out.append(p)
        if (f[i] > 1e-9 and f[j] < -1e-9) or (f[i] < -1e-9 and f[j] > 1e-9):
            t = f[i] / (f[i] - f[j]); out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def skin(w, y0, top, name, holes=(), base=None, s0=0.0, s1=None, lines=(), d=0.0, upright=None, step=3.0, inward=False):
    """Covers a wall between y0 and top (and below the lines y = c + m s of a gable), leaving out holes (s0, s1, y0, y1)."""
    s1 = w.L if s1 is None else s1; upright = name in UPRIGHT if upright is None else upright; m, hs, fv = strip(name); R = B.R; holes = () if B.LOD else holes; ymax = min(top, max([top] if not lines else [max(min(c + k * s for c, k in lines) for s in np.linspace(s0, s1, 41))])); EPS = 1e-6
    ge = lambda v, lo, hi: [q for q in v if lo + 0.004 < q < hi - 0.004]
    if not upright:
        rows = [(y0, y0 + strip(base)[1], base)] if base else []; y = rows[-1][1] if rows else y0
        while y < ymax - 0.01:
            rows.append((y, y + hs, name)); y += hs
        sc = sorted({s0, s1, *ge([q for h in holes for q in h[:2]], s0, s1)})
        if B.LOD == 0:
            sc = sorted({q for a, b in zip(sc[:-1], sc[1:]) for q in np.linspace(a, b, int(math.ceil((b - a) / step)) + 1).round(5)})
        B.mb.next()
        for ya, yb, nm in rows:
            mm, h_, fn = strip(nm); u = R.random(); yc = sorted({ya, min(yb, ymax), *ge([q for h in holes for q in h[2:]], ya, min(yb, ymax))})
            for a, b in zip(yc[:-1], yc[1:]):
                run = None; cells = []
                for p, q in zip(sc[:-1], sc[1:]):
                    if not any(h[0] - EPS < (p + q) / 2 < h[1] + EPS and h[2] - EPS < (a + b) / 2 < h[3] + EPS for h in holes):
                        cells.append((p, q))
                for p, q in cells:
                    c = [(p, a), (q, a), (q, b), (p, b)]
                    for l in lines:
                        c = clip(c, *l)
                    if len(c) >= 3:
                        c = c[::-1] if inward else c; B.mb.add(np.array([w.p(s, y, d) for s, y in c]), [list(range(len(c)))], [[(u + s / REP, fn(y - ya)) for s, y in c]], mm)
    else:
        n = max(1, int(round((s1 - s0) / hs))); wd = (s1 - s0) / n; fixed = name == "red"
        for i in range(n):
            a, b = s0 + i * wd, s0 + (i + 1) * wd; sc = sorted({a, b, *ge([q for h in holes for q in h[:2]], a, b)}); yc = sorted({y0, ymax, *ge([q for h in holes for q in h[2:]], y0, ymax)}); u = 0.0 if fixed else R.random(); rev = R.random() < 0.5; B.mb.next()
            if B.LOD == 0 and not fixed:
                yc = sorted({q for a_, b_ in zip(yc[:-1], yc[1:]) for q in np.linspace(a_, b_, int(math.ceil((b_ - a_) / step)) + 1).round(5)})
            for p, q in zip(sc[:-1], sc[1:]):
                for ya, yb in zip(yc[:-1], yc[1:]):
                    if any(h[0] - EPS < (p + q) / 2 < h[1] + EPS and h[2] - EPS < (ya + yb) / 2 < h[3] + EPS for h in holes):
                        continue
                    c = [(p, ya), (q, ya), (q, yb), (p, yb)]
                    for l in lines:
                        c = clip(c, *l)
                    if len(c) >= 3:
                        c = c[::-1] if inward else c; g = lambda s: fv(((b - s) if rev else (s - a)) / wd * hs); B.mb.add(np.array([w.p(s, y, d) for s, y in c]), [list(range(len(c)))], [[(u + (y - y0) / REP, g(s)) for s, y in c]], m)


# --------------------------------------------------------------------------------------------------- openings
def hole(q):
    s, y, W, H = q[:4]; return (s - W / 2, s + W / 2, y, y + H)


def window(w, s, y, W, H, pane, trim="tw0", mid=True, bars=0, cas=0.11, shutters=None, sill=True, night=True, sides=(-1, 1)):
    """Glass a hand's width inside the wall, a sash, a casing and a sill.  s = middle, y = lower edge."""
    a, b, t = s - W / 2, s + W / 2, y + H; n = w.n
    if B.LOD == 0:
        for q, sg in ((a, -1), (b, 1)):
            bar(w.p(q + sg * (cas / 2 - 0.012), y - 0.02, -0.02), w.p(q + sg * (cas / 2 - 0.012), t + 0.02, -0.02), cas, 0.09, trim, n, back=False, ends=False)
        bar(w.p(a - cas - 0.015, t + cas / 2 - 0.01, -0.018), w.p(b + cas + 0.015, t + cas / 2 - 0.01, -0.018), cas + 0.02, 0.10, trim, n, back=False); bar(w.p(a - cas - 0.03, t + cas + 0.012, 0.03), w.p(b + cas + 0.03, t + cas + 0.012, 0.03), 0.09, 0.022, trim, UP)
        if sill:
            bar(w.p(a - cas - 0.02, y - 0.022, 0.012), w.p(b + cas + 0.02, y - 0.022, 0.012), 0.16, 0.045, trim, unit(UP + n * 0.15)); bar(w.p(a - cas, y - 0.085, 0.012), w.p(b + cas, y - 0.085, 0.012), 0.08, 0.024, trim, n, back=False)
        else:
            bar(w.p(a - 0.02, y - cas / 2 + 0.01, -0.02), w.p(b + 0.02, y - cas / 2 + 0.01, -0.02), cas, 0.09, trim, n, back=False)
        f = 0.045; g = -0.05
        for p, q in (((a + f / 2, y), (a + f / 2, t)), ((b - f / 2, y), (b - f / 2, t)), ((a + f, y + f / 2), (b - f, y + f / 2)), ((a + f, t - f / 2), (b - f, t - f / 2))):
            bar(w.p(*p, g), w.p(*q, g), f, 0.04, trim, n, back=False, ends=False)
        if mid:
            bar(w.p(a + f, y + H * 0.5, g + 0.008), w.p(b - f, y + H * 0.5, g + 0.008), 0.04, 0.035, trim, n, back=False, ends=False)
        for i in range(bars):
            q = a + W * (i + 1) / (bars + 1); bar(w.p(q, y + f, g), w.p(q, t - f, g), 0.022, 0.028, trim, n, back=False, ends=False)
        g0, g1 = -0.055, -0.11
    elif B.LOD == 1:
        for q, sg in ((a, -1), (b, 1)):
            bar(w.p(q + sg * cas / 2, y, 0.02), w.p(q + sg * cas / 2, t, 0.02), cas, 0.05, trim, n, back=False, ends=False)
        bar(w.p(a - cas, t + cas / 2, 0.02), w.p(b + cas, t + cas / 2, 0.02), cas, 0.06, trim, n, back=False); bar(w.p(a - cas, y - 0.04, 0.03), w.p(b + cas, y - 0.04, 0.03), 0.09, 0.09, trim, n, back=False)
        if mid:
            bar(w.p(a, y + H * 0.5, 0.022), w.p(b, y + H * 0.5, 0.022), 0.045, 0.01, trim, n, back=False, ends=False, sides=False)
        g0, g1 = 0.015, 0.005
    else:
        if shutters:
            x = cas + min(W * 0.5, 0.48); bar(w.p(a - x * (-1 in sides), y + H / 2, 0.012), w.p(b + x * (1 in sides), y + H / 2, 0.012), H, 0.01, shutters, n, back=False, ends=False, sides=False)
        m, hs, fv = strip(trim); u = B.R.random(); c = cas; poly([w.p(a - c, y - c, 0.02), w.p(b + c, y - c, 0.02), w.p(b + c, t + c, 0.02), w.p(a - c, t + c, 0.02)], [(u, fv(0)), (u + W / REP, fv(0)), (u + W / REP, fv(hs)), (u, fv(hs))], m); g0, g1 = 0.05, 0.03
    flip = int(s * 7.3 + y * 3.1) % 2 == 1; c = lambda g: (w.p(a, y, g), w.p(b, y, g), w.p(b, t, g), w.p(a, t, g))
    if night:
        quad(*c(g1), pane, NIGHT, flip)
    quad(*c(g0), pane, GLASS, flip)
    if shutters and B.LOD < 2:
        sw = min(W * 0.5, 0.48)
        for q, sg in ((a, -1), (b, 1)):
            if sg not in sides:
                continue
            x = q + sg * (cas + sw / 2 + 0.01); m0, m1 = w.p(x, y - 0.02, 0.028), w.p(x, t + 0.04, 0.028)
            if B.LOD:
                bar(m0, m1, sw, 0.03, shutters, n, back=False, ends=False); continue
            for k in (-1, 1):
                bar(w.p(x + k * (sw / 2 - 0.03), y - 0.02, 0.03), w.p(x + k * (sw / 2 - 0.03), t + 0.04, 0.03), 0.06, 0.035, shutters, n, back=False)
            for yy in (y + 0.02, y + H * 0.45, t):
                bar(w.p(x - sw / 2 + 0.06, yy, 0.03), w.p(x + sw / 2 - 0.06, yy, 0.03), 0.075, 0.03, shutters, n, back=False, ends=False)
            bar(w.p(x, y, 0.008), w.p(x, t + 0.02, 0.008), sw - 0.1, 0.01, shutters, n, back=False, ends=False, sides=False); nn = int(H / 0.13); tl = unit(n + UP * 0.9)
            for i in range(nn):
                yy = y + 0.06 + (H - 0.08) * (i + 0.5) / nn; bar(w.p(x - sw / 2 + 0.06, yy, 0.022), w.p(x + sw / 2 - 0.06, yy, 0.022), (H - 0.08) / nn * 1.30, 0.008, shutters, tl, back=False, ends=False, sides=False)


def door(w, s, y, W, H, pic, trim="tw0", cas=0.12, proud=0.0):
    a, b, t = s - W / 2, s + W / 2, y + H; g = lod(-0.07, 0.004, 0.02) + proud
    quad(w.p(a, y, g), w.p(b, y, g), w.p(b, t, g), w.p(a, t, g), pic)
    if B.LOD == 2:
        return
    e = B.LOD == 0
    for q, sg in ((a, -1), (b, 1)):
        bar(w.p(q + sg * (cas / 2 - 0.01), y, lod(-0.025, 0.02)), w.p(q + sg * (cas / 2 - 0.01), t + 0.01, lod(-0.025, 0.02)), cas, lod(0.11, 0.05), trim, w.n, back=False, ends=False)
    bar(w.p(a - cas - 0.02, t + cas / 2, lod(-0.02, 0.02)), w.p(b + cas + 0.02, t + cas / 2, lod(-0.02, 0.02)), cas, lod(0.12, 0.05), trim, w.n, back=False)
    if e:
        bar(w.p(a - cas - 0.04, t + cas + 0.012, 0.03), w.p(b + cas + 0.04, t + cas + 0.012, 0.03), 0.10, 0.024, trim, UP); bar(w.p(a - 0.05, y - 0.01, 0.0), w.p(b + 0.05, y - 0.01, 0.0), 0.20, 0.04, "b0", UP)


def recess(w, s0, s1, y0, y1, depth, side="bare", floor="conc", back=None, ceil=None):
    """What you see through an open gate: floor, side walls, ceiling and a back wall."""
    if B.LOD:
        quad(w.p(s0, y0, 0.01), w.p(s1, y0, 0.01), w.p(s1, y1, 0.01), w.p(s0, y1, 0.01), "dark"); return
    c = lambda s, d: (w.p(s, 0, d)[0], w.p(s, 0, d)[2]); L_ = s1 - s0
    skin(Wall(c(s0, -depth), w.a, L_), y0, y1, side); skin(Wall(c(s0, 0), -w.n, depth), y0, y1, side); skin(Wall(c(s1, -depth), w.n, depth), y0, y1, side)
    slabq([w.p(s0, y0, 0), w.p(s1, y0, 0), w.p(s1, y0, -depth), w.p(s0, y0, -depth)], floor); slabq([w.p(s0, y1, -depth), w.p(s1, y1, -depth), w.p(s1, y1, 0), w.p(s0, y1, 0)], ceil or side)


# --------------------------------------------------------------------------------------------------- roofs
def slope(o, a, b, la, lb, name, thick=0.06, soffit="bare", first=0.0):
    """One roof plane: o = its lower left corner as you look at it, a along the eave, b up the slope.  Top, underside."""
    o, a, b = np.asarray(o, float), unit(a), unit(b); n = np.cross(a, b); m, hs, fv = strip(name); R = B.R
    if name == "corr":
        k = max(1, int(round(la / hs))); wd = la / k; cut = np.linspace(0, lb, lod(int(math.ceil(lb / 3.0)), 1, 1) + 1)
        k = k if B.LOD < 2 else max(1, k // 2); wd = la / k
        for i in range(k):
            u = R.choice([0.0, 0.5]) + R.normal(0, 0.004); lift = 0.004 * (i % 2) + 0.004 * R.random() if B.LOD == 0 else 0; dn = R.normal(0, 0.012) if B.LOD == 0 else 0; e = o + a * (i * wd) + n * (thick + lift); g0, g1 = (0.0, hs) if R.random() < 0.5 else (hs, 0.0); B.mb.next()
            if B.LOD == 0:                                                                                  # the lowest foot of every sheet has real waves
                w_ = 0.35; nw = 21; t = np.linspace(0, 1, nw); amp = 0.012 * np.where(np.arange(nw) % 2, 1, -1); lo_ = e + a * (wd * 1.0 * t)[:, None] + b * dn + n * (amp + 0.006)[:, None]; hi_ = e + a * (wd * t)[:, None] + b * w_
                for sg in (1, -1):
                    V = np.concatenate([lo_, hi_]) if sg > 0 else np.concatenate([lo_ - n * 0.004, hi_ - n * 0.004]); F = [[j, j + 1, nw + j + 1, nw + j][::sg] for j in range(nw - 1)]; f = lambda j: (u + (dn if j < nw else w_) / REP, fv(g0 + (g1 - g0) * t[j % nw])); B.mb.add(V, F, [[f(j) for j in q] for q in F], m)
            for q0, q1 in zip(cut[:-1], cut[1:]):
                q0 = 0.35 if B.LOD == 0 and q0 == 0 else q0; r0 = q0; B.mb.add(np.array([e + b * r0, e + a * (wd + 0.01) + b * r0, e + a * (wd + 0.01) + b * q1, e + b * q1]), [[0, 1, 2, 3]], [[(u + r0 / REP, fv(g0)), (u + r0 / REP, fv(g1)), (u + q1 / REP, fv(g1)), (u + q1 / REP, fv(g0))]], m)
    else:
        k = max(1, int(math.ceil(lb / hs - 0.12))); sc = np.linspace(0, la, lod(int(math.ceil(la / 3.0)), 1, 1) + 1)
        for i in range(k):
            q0, q1 = i * hs, min(lb, (i + 1) * hs); q1 = lb if i == k - 1 else q1; u = R.random(); B.mb.next()
            for s0, s1 in zip(sc[:-1], sc[1:]):
                e = o + n * thick; B.mb.add(np.array([e + a * s0 + b * q0, e + a * s1 + b * q0, e + a * s1 + b * q1, e + a * s0 + b * q1]), [[0, 1, 2, 3]], [[(u + s0 / REP, fv(0)), (u + s1 / REP, fv(0)), (u + s1 / REP, fv(q1 - q0)), (u + s0 / REP, fv(q1 - q0))]], m)
        if name in ("shake", "comp") and B.LOD == 0 and lb > 1.0:                                          # single shingles that have lifted or slipped
            tk = 0.016 if name == "shake" else 0.007
            for _ in range(int(la * lb * (3.2 if name == "shake" else 1.0))):
                j = R.integers(0, max(1, int(lb / 0.14) - 1)); wd = 0.10 + 0.13 * R.random() if name == "shake" else 0.29; q0 = j * 0.14 - 0.022 * R.random(); s0 = R.random() * (la - wd); e = o + n * (thick + 0.002) + a * s0 + b * q0; tl = R.normal(0, 0.012); u = R.random(); x = e + a * wd; f = n * (tk + 0.008 * R.random()); q = b * 0.15 - n * 0.003; B.mb.next()
                V = np.array([e + f - b * 0.0, x + f + b * tl, x + q, e + q, e - n * 0.004, x - n * 0.004 + b * tl]); r_ = R.integers(0, 6) * 0.14; B.mb.add(V, [[0, 1, 2, 3], [4, 5, 1, 0]], [[(u, fv(r_ + 0.012)), (u + wd / REP, fv(r_ + 0.012)), (u + wd / REP, fv(r_ + 0.135)), (u, fv(r_ + 0.135))], [(u, fv(r_ + 0.004)), (u + wd / REP, fv(r_ + 0.004)), (u + wd / REP, fv(r_ + 0.012)), (u, fv(r_ + 0.012))]], m)
    if soffit:
        c = [o + b * lb, o + a * la + b * lb, o + a * la, o]
        if B.LOD < 2:
            m, hs, fv = strip(soffit); cut = np.linspace(0, la, lod(int(math.ceil(la / 3.0)), 1) + 1); u = R.random(); B.mb.next()
            ov = 1.1 if B.LOD == 0 and lb > 1.6 else lb                                         # only the overhang can be seen from below
            for s0, s1 in zip(cut[:-1], cut[1:]):
                B.mb.add(np.array([o + a * s0 + b * ov, o + a * s1 + b * ov, o + a * s1, o + a * s0]), [[0, 1, 2, 3]], [[(u + s0 / REP, fv(hs)), (u + s1 / REP, fv(hs)), (u + s1 / REP, fv(0)), (u + s0 / REP, fv(0))]], m)
        else:
            poly(c, [(0.1, strip(soffit)[2](0.02)), (0.3, strip(soffit)[2](0.02)), (0.3, strip(soffit)[2](0.1)), (0.1, strip(soffit)[2](0.1))], strip(soffit)[0])


def gable(c, ridge, half, L, eave, pitch, name, ov=0.45, og=0.35, trim="tw0", soffit="tw1", thick=0.07, gutters=True, tails=False, cap="galv", down=(0, 1), sides=(-1, 1)):
    """Two slopes.  c = middle (x, z), ridge = unit vector along the ridge, half = half the width between the walls, L = length
    between the gable walls, eave = height where roof underside meets the wall plane."""
    c = V3(c[0], 0, c[1]); sl = math.hypot(1, pitch); run = half + ov; top = eave + half * pitch
    for sg in sides:
        out = np.cross(ridge, UP) * sg; a = np.cross(UP, out); b = (UP * pitch - out) / sl; n = np.cross(a, b); la = L + 2 * og; lo = c + out * run + UP * (eave - ov * pitch) - a * la / 2; slope(lo, a, b, la, run * sl, name, thick, soffit)
        bar(lo + n * 0.01 + out * 0.012, lo + a * la + n * 0.01 + out * 0.012, 0.17, 0.025, trim, out, back=False, ends=False) if B.LOD < 2 else None                                                        # fascia
        for s, k in ((0, -1), (la, 1)):                                                                                                                              # barge boards
            p = lo + a * (s - k * 0.012) + n * (thick - 0.085); e = p + b * (run * sl - lod(0.0, 0, 0))
            bar(p, e, 0.18, 0.03, trim, a * k, ends=B.LOD == 0, back=B.LOD == 0, sides=B.LOD < 2)
        if tails and B.LOD == 0:
            for s in np.arange(0.4, la - 0.2, 0.62):
                bar(lo + a * s - n * 0.06 + b * 0.02, lo + a * s - n * 0.06 + b * (ov * sl + 0.05), 0.10, 0.045, soffit, a, back=True, ends=False)
        if gutters and B.LOD < 2:
            g = lo + out * 0.075 + UP * 0.02; gutter(g - a * 0.02, g + a * (la + 0.02), out)
            if B.LOD == 0:
                for q in down:
                    s = og + 0.06 if q == 0 else la - og - 0.06; downpipe(g + a * s, out, g + a * s - out * (ov + 0.02), eave)
    if cap and B.LOD < 2:
        p = c + UP * (top + thick * sl + 0.004); r = ridge * (L / 2 + og)
        if name in ("shake", "comp") and B.LOD == 0:                                                       # ridge shingles, lapped one over the other
            m, hs, fv = strip(name); k = int(2 * (L / 2 + og) / 0.17); st = 2 * (L / 2 + og) / k
            for i in range(k):
                for sg in sides:
                    out = np.cross(ridge, UP) * sg; nn = unit(UP + out * pitch); e = unit(out - UP * pitch); q0 = p - r + ridge * st * i; q1 = q0 + ridge * (st + 0.05); w_ = 0.15 + 0.012 * B.R.normal(); lf_ = 0.026 + 0.006 * B.R.random(); u = B.R.random(); r_ = B.R.integers(0, 6) * 0.14 + 0.008; V = [q0 + nn * 0.004, q1 + nn * lf_, q1 + nn * lf_ + e * w_, q0 + nn * 0.004 + e * w_]; uv = [(u, fv(r_)), (u, fv(r_ + 0.12)), (u + w_ / REP, fv(r_ + 0.12)), (u + w_ / REP, fv(r_))]
                    fl = np.dot(newell(np.array(V)), nn) < 0; poly(V[::-1] if fl else V, uv[::-1] if fl else uv, m); W2 = [V[1], V[1] - nn * 0.03, V[2] - nn * 0.03, V[2]]; fl = np.dot(newell(np.array(W2)), ridge) < 0; uv = [(u, fv(r_)), (u, fv(r_ + 0.01)), (u + w_ / REP, fv(r_ + 0.01)), (u + w_ / REP, fv(r_))]; poly(W2[::-1] if fl else W2, uv[::-1] if fl else uv, m); E2 = [V[2], V[2] - nn * 0.028, V[3] - nn * 0.01, V[3]]; fl = np.dot(newell(np.array(E2)), e) < 0; poly(E2[::-1] if fl else E2, uv[::-1] if fl else uv, m)
            return top
        for sg in sides:
            out = np.cross(ridge, UP) * sg; n = unit(UP + out * pitch); e = unit(out - UP * pitch); bar(p - r + e * 0.075 + n * 0.008, p + r + e * 0.075 + n * 0.008, 0.16, 0.012, cap, n, back=False, ends=False)
    return top


def rakes(eave, half, pitch):
    """Lines that cut a gable wall of width 2 half."""
    return [(eave, pitch), (eave + 2 * half * pitch, -pitch)]


def gutter(p0, p1, out):
    bar(p0, p1, 0.11, 0.085, "galv", out, ends=True, back=False)
    if B.LOD == 0:
        a = unit(p1 - p0); d = lambda k: UP * 0.048 + out * k; bar(p0 + d(0.045), p1 + d(0.045), 0.014, 0.012, "galv", UP, ends=False)


def downpipe(g, out, wall, y, foot=0.18):
    """From the gutter back to the wall and down it."""
    p = wall + out * 0.07; tube([g - UP * 0.03, g - UP * 0.13, V3(p[0], y - 0.32, p[2]), V3(p[0], foot + 0.10, p[2]), V3(p[0], foot, p[2]) + out * 0.14], 0.036, 6, "galv")


# --------------------------------------------------------------------------------------------------- round things
def ring_frame(t):
    t = unit(t); a = V3(0, 1, 0) if abs(t[1]) < 0.85 else V3(1, 0, 0); a = unit(a - t * (a @ t)); return a, np.cross(t, a)


def sheet_uv(name):
    if name in WOOD_ROWS or name in HARD_ROWS:
        m, hs, fv = strip(name); o = B.R.random(); return m, lambda u, v, lu, lv: (o + u * lu / REP, fv(0.004 + v * min(hs - 0.008, max(lv, 0.02))))
    m, (x0, y0, x1, y1) = reg(name, 4); return m, lambda u, v, lu, lv: (x0 + (x1 - x0) * u, y0 + (y1 - y0) * v)


def tube(pts, r, n, name, mat=None, caps=False, closed=False):
    """Pipe through points; the picture runs along it."""
    pts = np.asarray(pts, float); n = max(3, n - 2 * B.LOD) if n > 4 else lod(n, 3, 3); m, f = sheet_uv(name); m = m if mat is None else mat
    if closed:
        pts = np.vstack([pts, pts[:1]])
    d = np.diff(pts, axis=0); ln = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))]); rad = np.broadcast_to(np.asarray(r, float), (len(pts),)); an = np.arange(n) / n * 2 * np.pi; rings = []; a, _ = ring_frame(d[0])
    for i in range(len(pts)):
        t = d[0] if i == 0 else d[-1] if i == len(pts) - 1 else unit(d[i - 1]) + unit(d[i])
        if closed and i in (0, len(pts) - 1):
            t = unit(d[0]) + unit(d[-1])
        t = unit(t); a = unit(a - t * (a @ t)); b = np.cross(t, a); rings.append(pts[i] + rad[i] * (np.cos(an)[:, None] * a + np.sin(an)[:, None] * b))
    L_ = max(ln[-1], 1e-6); per = 2 * math.pi * rad.max(); B.mb.next(); loft(B.mb, rings, lambda i, j: f(ln[i] / L_, 1 - abs(2 * j / n - 1), L_, per / 2), m, True, caps, caps, cap_uv=lambda q: f(0.02, 0.5, 0.1, 0.1))


def turn(p0, p1, prof, n, name, mat=None, cap0=False, cap1=False, phase=0.0, around=1):
    """Turned part, prof = [(0..1 along the axis, radius)].  around: how often the picture repeats round it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); n = lod(n, max(4, n * 5 // 8), max(4, n // 3)); m, f = sheet_uv(name); m = m if mat is None else mat; a, b = ring_frame(p1 - p0); an = np.arange(n) / n * 2 * np.pi + phase; c = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b; rm = max(r for _, r in prof); st = name in WOOD_ROWS or name in HARD_ROWS; ln = np.linalg.norm(p1 - p0); B.mb.next()
    w = (lambda j: j / n) if st else (lambda j: 1 - abs(2 * ((j / n * around) % 1.0001) - 1)); loft(B.mb, [p0 + (p1 - p0) * q + c * r for q, r in prof], lambda i, j: f(w(j), prof[i][0], 2 * math.pi * rm, ln), m, True, cap0, cap1, cap_uv=lambda q: f(0.02 + 0.3 * abs(float((q - p0) @ a)) / rm, 0.5 + 0.4 * float((q - p0) @ b) / rm, 0.3, 0.2))


def pole(p0, p1, r0, r1=None, n=8, name="pole", cap=True):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); r1 = r0 if r1 is None else r1; n = lod(n, max(5, n * 5 // 8), 4); m, hs, fv = strip(name); a, b = ring_frame(p1 - p0); an = np.arange(n) / n * 2 * np.pi; c = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b; L_ = np.linalg.norm(p1 - p0); u = B.R.random(); B.mb.next()
    loft(B.mb, [p0 + c * r0, p1 + c * r1], lambda i, j: (u + i * L_ / REP, fv(0.004 + min(hs - 0.008, math.pi * r0) * (1 - abs(2 * j / n - 1)))), m, True, False, cap, cap_uv=lambda q: (u + 0.02 * float((q - p1) @ a) / r1, fv(0.05 + 0.04 * float((q - p1) @ b) / r1)))


def moved(k, t=(0, 0, 0), yaw=0.0, M=None, s=1.0):
    """Turns and shifts what was added since part list index k = len(B.mb.v)."""
    if M is None:
        c, q = math.cos(yaw), math.sin(yaw); M = np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]])
    for i in range(k, len(B.mb.v)):
        B.mb.v[i] = B.mb.v[i] * s @ np.asarray(M).T + np.asarray(t, float)


def mark():
    return len(B.mb.v)


# --------------------------------------------------------------------------------------------------- porches, steps, railings
def footing(x0, x1, z0, z1, y, name="conc", inset=0.03, low=-0.6):
    for w in walls(x0 + inset, x1 - inset, z0 + inset, z1 - inset):
        skin(w, low, y, name)


def deck(x0, x1, z0, z1, y, along="x", name="bare", skirt="tw1", t=0.035):
    c = [(x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0)] if along == "x" else [(x1, y, z1), (x1, y, z0), (x0, y, z0), (x0, y, z1)]; slabq(c, name)
    if B.LOD < 2 or skirt:
        for w in walls(x0, x1, z0, z1):
            bar(w.p(0, y - 0.09, 0), w.p(w.L, y - 0.09, 0), 0.18, 0.03, skirt, w.n, back=False, ends=False, sides=B.LOD == 0)


def steps(c, out, width, y, n, name="conc", run=0.29, low=-0.6, noses=False):
    """Solid steps from height y down to the ground; c = middle of the upper edge."""
    c, out = np.asarray(c, float), np.asarray(out, float); a = np.cross(UP, out); h = y / (n + 1) if n else y
    for i in range(n):
        t = y - (i + 1) * h; p0, p1 = c + out * (run * i), c + out * (run * (i + 1)); o = p1 - a * width / 2; w = Wall((o[0], o[2]), a, width); skin(w, low if i == n - 1 else t - h - 0.02, t, name); slabq([w.p(0, t), w.p(width, t), w.p(width, t, -run), w.p(0, t, -run)], name)
        for k, sd in ((0, -1), (1, 1)):
            q = (p0 if sd < 0 else p1) + a * sd * width / 2; skin(Wall((q[0], q[2]), out if sd < 0 else -out, run), low, t, name)


def wood_steps(c, out, width, y, n, strip_="b1", run=0.28, paint="tw1"):
    c, out = np.asarray(c, float), np.asarray(out, float); a = np.cross(UP, out); h = y / (n + 1)
    for i in range(n):
        t = y - (i + 1) * h; p = c + out * (run * (i + 0.5)) + UP * (t - 0.02)
        if B.LOD < 2:
            for k in ((-0.07, 0.07) if B.LOD == 0 else (0,)):
                bar(p + out * k - a * (width / 2 + 0.03), p + out * k + a * (width / 2 + 0.03), lod(0.135, 0.28), 0.04, strip_, UP)
            if B.LOD == 0:
                bar(p - out * (run / 2 - 0.01) - a * width / 2 - UP * (h / 2), p - out * (run / 2 - 0.01) + a * width / 2 - UP * (h / 2), h - 0.03, 0.02, paint, out, ends=False)
    d0, d1 = c + UP * (y - h - 0.12), c + out * (run * n + run * 0.2) + UP * (-0.16)
    for k in (-1, 1):
        bar(d0 + a * k * (width / 2 - 0.02), d1 + a * k * (width / 2 - 0.02), 0.26, 0.045, paint, a); q = c + out * (run * n - 0.05) + a * k * (width / 2 - 0.02); bar(q - UP * 0.6, q + UP * 0.05, 0.10, 0.10, "b2", out) if B.LOD < 2 else None
    if B.LOD == 2:
        slabq([d1 - a * width / 2 + UP * 0.1, d1 + a * width / 2 + UP * 0.1, d0 + a * width / 2 + UP * 0.1, d0 - a * width / 2 + UP * 0.1], "bare")


def rail(p0, p1, h=0.9, name="tw0", gap=0.13, foot=0.08, sq=0.035, slope_=0.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); a = unit(p1 - p0); L_ = np.linalg.norm(p1 - p0); side = np.cross(a, UP)
    bar(p0 + UP * h, p1 + UP * h, 0.09, 0.045, name, UP, ends=False)
    if B.LOD < 2:
        bar(p0 + UP * foot, p1 + UP * foot, 0.06, 0.045, name, UP, ends=False); n = max(1, int(L_ / (gap * lod(1, 2.4))))
        for i in range(n):
            q = p0 + (p1 - p0) * (i + 0.5) / n; bar(q + UP * foot, q + UP * h, sq * lod(1, 1.5), sq * lod(1, 1.5), name, side, ends=False)


def porch_post(x, z, y0, y1, name="tw0", w=0.12, brackets=()):
    bar((x, y0, z), (x, y1, z), w, w, name, Z_, ends=False)
    if B.LOD == 0:
        for yy, t in ((y0 + 0.10, 0.2), (y1 - 0.06, 0.12), (y0 + 0.98, 0.05)):
            block((x - w / 2 - 0.02, yy - t / 2, z - w / 2 - 0.02), (x + w / 2 + 0.02, yy + t / 2, z + w / 2 + 0.02), name)
        for d in brackets:
            d = np.asarray(d, float); p = V3(x, y1 - 0.44, z) + d * w / 2; q = V3(x, y1 - 0.03, z) + d * 0.46; m = (p + q) / 2 + unit(d - UP) * 0.07; sd = np.cross(d, UP); bar(p, m, 0.05, 0.045, name, sd); bar(m, q, 0.05, 0.045, name, sd)


def chimney(x, z, y0, y1, wx, wz, name="brick", pot=True, cap="conc"):
    footing(x - wx / 2, x + wx / 2, z - wz / 2, z + wz / 2, y1 - lod(0.24, 0.24, 0.0), name, 0.0, y0)
    if B.LOD < 2:
        for i, e in enumerate((0.03, 0.06)):
            block((x - wx / 2 - e, y1 - 0.24 + 0.08 * i, z - wz / 2 - e), (x + wx / 2 + e, y1 - 0.16 + 0.08 * i, z + wz / 2 + e), name)
    e = lod(0.04, 0.04, 0.0); block((x - wx / 2 - e, y1 - 0.08, z - wz / 2 - e), (x + wx / 2 + e, y1, z + wz / 2 + e), cap, "xXyYzZ" if B.LOD < 2 else "Y")
    if pot and B.LOD < 2:
        for k in ((-1, 1) if wx > 0.7 else (0,)):
            turn((x + k * wx * 0.22, y1 - 0.01, z), (x + k * wx * 0.22, y1 + 0.34, z), [(0, 0.11), (0.12, 0.12), (0.8, 0.095), (0.82, 0.125), (1, 0.125), (1, 0.085), (0.6, 0.08)], 8, "terra")


# --------------------------------------------------------------------------------------------------- lights and signs
def light(p, kind=1, power=0.5, reach=8.0, col=0xFFB868, cone=180, d=(0, -1, 0)):
    if B.LOD == 0:
        B.lights.append((*[round(float(q), 2) for q in p], *d, cone, reach, power, col, kind))


def gooseneck(w, s, y, arm=0.5, name="teal", r=0.17, power=0.5):
    """Barn lamp on a bent pipe, bulb under a shade."""
    q = w.p(s, y, arm)
    if B.LOD == 0:
        tube([w.p(s, y, 0), w.p(s, y + 0.10, 0.06), w.p(s, y + 0.17, arm * 0.45), w.p(s, y + 0.14, arm * 0.85), w.p(s, y + 0.03, arm)], 0.013, 5, "black"); turn(w.p(s, y, 0), w.p(s, y, 0.02), [(0, 0.06), (1, 0.05)], 8, "black", cap1=True)
    if B.LOD < 2:
        turn(q + UP * 0.05, q - UP * 0.10, [(0, 0.03), (0.35, 0.05), (0.7, r * 0.75), (1, r), (1, r - 0.006), (0.7, r * 0.7), (0.4, 0.04)], 10, name); turn(q, q - UP * 0.12, [(0, 0.02), (0.55, 0.045), (1, 0.012)], 6, "g_warm", cap1=True)
    light(q - UP * 0.1, 1, power, 9, cone=70)


def wall_lamp(w, s, y, name="black", power=0.35):
    """Small lantern beside a door."""
    p = w.p(s, y, 0.11)
    if B.LOD == 0:
        bar(w.p(s, y + 0.02, 0.01), w.p(s, y + 0.20, 0.01), 0.09, 0.02, name, w.n, back=False); tube([w.p(s, y + 0.16, 0), w.p(s, y + 0.22, 0.06), w.p(s, y + 0.17, 0.11)], 0.009, 4, name); turn(p + UP * 0.17, p + UP * 0.11, [(0, 0.01), (1, 0.085)], 6, name); turn(p - UP * 0.075, p - UP * 0.10, [(0, 0.06), (1, 0.03)], 6, name, cap0=True)
    if B.LOD < 2:
        turn(p + UP * 0.11, p - UP * 0.08, [(0, 0.062), (1, 0.05)], 6, "g_globe")
    light(p, 1, power, 6)


_font = {}


def letters(text, font, h, at, a, name="g_red", depth=0.05, up=UP, mat=NIGHT, side=None, spacing=1.0, width=None):
    """Raised letters: h = height of a capital, at = middle of the line on the wall, a = reading direction."""
    a, up = unit(a), unit(up); n = np.cross(a, up)
    if B.LOD == 2:                                                                                          # far away: a bright mark for every letter
        k = len(text); w = width or 0.80 * h * k * spacing
        for i, ch in enumerate(text):
            if ch != " ":
                c = np.asarray(at, float) + a * w * ((i + 0.5) / k - 0.5) + n * max(depth, 0.03); e, f = a * w / k * 0.33, up * h * 0.46; quad(c - e - f, c + e - f, c + e + f, c - e + f, name, mat)
        return
    key = (text, font, B.LOD, spacing)
    if key not in _font:
        cu = bpy.data.curves.new("t", "FONT"); cu.body = text; cu.font = bpy.data.fonts.load(font, check_existing=True); cu.size = 1.0; cu.space_character = spacing; cu.resolution_u = 2; cu.align_x = "CENTER"; cu.fill_mode = "FRONT"; o = link(bpy.data.objects.new("t", cu)); dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); me.calc_loop_triangles()
        v = np.array([q.co[:2] for q in me.vertices]).reshape(-1, 2); t = np.array([q.vertices[:] for q in me.loop_triangles]).reshape(-1, 3); y = v[:, 1]; v = np.stack([v[:, 0] - (v[:, 0].min() + v[:, 0].max()) / 2, v[:, 1] - y.min()], 1); v /= y.max() - y.min(); q, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); t = inv.ravel()[t]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        e1, e2 = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]; fl = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0; t[fl] = t[fl][:, ::-1]; ed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); st = {tuple(x) for x in ed.tolist()}; rim = [x for x in ed.tolist() if (x[1], x[0]) not in st]; _font[key] = (q, t, rim); bpy.data.objects.remove(o)
    v, t, rim = _font[key]; k = 1.0 if width is None else min(1.0, width / (np.ptp(v[:, 0]) * h)); at = np.asarray(at, float); P0 = at + np.outer(v[:, 0] * h * k, a) + np.outer((v[:, 1] - 0.5) * h, up); m, (x0, y0, x1, y1) = reg(name, 8); m = m if mat is None else mat; f = lambda q: (x0 + (x1 - x0) * (0.5 + 0.4 * q[0] / max(1e-6, np.abs(v[:, 0]).max())), y0 + (y1 - y0) * (0.1 + 0.8 * q[1]))
    uv = [f(q) for q in v]; B.mb.next(); B.mb.add(P0 + n * depth, t.tolist(), [[uv[i] for i in q] for q in t], m)
    if B.LOD == 0 and depth > 0.01:
        ms, (x0, y0, x1, y1) = reg(side or "dark", 8); c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; B.mb.next(); B.mb.add(np.concatenate([P0, P0 + n * depth]), [[i, j, j + len(v), i + len(v)] for i, j in rim], [c] * len(rim), ms)


# --------------------------------------------------------------------------------------------------- things people leave about
def plant(c, h, n, name="leaf", spread=0.5, w=0.05, droop=0.35, flowers=0):
    """Tuft of bent leaves, both sides."""
    if B.LOD == 2:
        return
    n = lod(n, max(3, n // 4)); R = B.R; w = w * lod(1, 1.8); c = np.asarray(c, float); m, (x0, y0, x1, y1) = reg(name, 6)
    for i in range(n):
        f = R.random() * 6.283; d = V3(math.cos(f), 0, math.sin(f)); r = spread * h * (0.35 + 0.75 * R.random()); L_ = h * (0.65 + 0.4 * R.random()); s = np.cross(d, UP) * w / 2 * (0.7 + 0.6 * R.random()); p = [c + d * 0.02, c + d * r * 0.55 + UP * L_ * 0.72, c + d * r + UP * (L_ * (1 - droop * R.random()))]; V = [p[0] - s * 0.5, p[0] + s * 0.5, p[1] - s, p[1] + s, p[2]]; u = R.random() * 0.7; uv = [(x0 + (x1 - x0) * (u + q), y0 + (y1 - y0) * t) for q, t in ((0, 0.05), (0.25, 0.05), (0, 0.6), (0.25, 0.6), (0.12, 0.98))]; F = [[0, 1, 3, 2], [2, 3, 4]]
        B.mb.next(); B.mb.add(np.array(V), F, [[uv[k] for k in q] for q in F], m); B.mb.next(); B.mb.add(np.array(V), [q[::-1] for q in F], [[uv[k] for k in q[::-1]] for q in F], m)
        if i < flowers and B.LOD == 0:
            turn(p[2] - UP * 0.01, p[2] + UP * 0.025, [(0, 0.008), (1, 0.03)], 5, "bloom", cap1=True)


def bush(c, r, n, name="leaf", bloom=0.0, squash=0.8, leaf=0.12):
    """Leafy, lumpy ball: bent leaf cards round a dark core of three overlapping lumps."""
    R = B.R; c = np.asarray(c, float); lumps = [(c + V3(0.55 * r * math.cos(q), (0.10 if i else 0.30) * r, 0.55 * r * math.sin(q)), r * (0.62 + 0.12 * R.random())) for i, q in enumerate(R.random() * 6.28 + np.arange(3) * 2.1)]
    for p, q in lumps:
        if B.LOD == 2:
            turn(V3(c[0], -0.3, c[2]), c + UP * r * 0.75, [(0, r * 0.8), (0.55, r), (1, r * 0.35)], 8, "leafd"); return
        turn(V3(p[0], -0.25, p[2]), p + UP * q * squash * 0.85, [(0, q * 0.5), (0.45, q * 0.74), (0.74, q * 0.56), (0.93, q * 0.12)], lod(8, 6, 7), "leafd")
    n = lod(n * 4, n // 2); leaf *= lod(1.15, 2.0)
    for i in range(n):
        p0, q = lumps[i % 3]; d = R.normal(size=3); d[1] = abs(d[1]) * 1.1 - 0.35; d = unit(d); p = p0 * V3(1, 0.85, 1) + d * V3(q, q * squash * 1.12, q) * (0.66 + 0.46 * R.random()); a = unit(np.cross(d, R.normal(size=3))); b = unit(np.cross(a, d) * (0.6 + 0.4 * R.random()) + d * (0.2 + 0.7 * R.random())); e = leaf * (0.6 + 0.8 * R.random()); nm = "bloom" if R.random() < bloom else (name if R.random() < 0.65 else "leaf2"); v = [p - b * e * 0.3, p + a * e * 0.26, p + b * e * 0.7, p - a * e * 0.26]
        t = R.random() * 0.7; v = v if newell(np.array(v)) @ d > 0 else v[::-1]; quad(*v, nm, part=(t, 0.1, t + 0.28, 0.6))


def pot(c, r=0.15, h=0.26, name="terra", kind="leaf", tall=0.4, n=12, flowers=4):
    c = np.asarray(c, float)
    if B.LOD < 2:
        turn(c, c + UP * h, [(0, r * 0.68), (0.82, r * 0.95), (0.82, r * 1.08), (1, r * 1.08), (1, r * 0.92), (0.88, r * 0.9)], 9, name); turn(c + UP * h * 0.86, c + UP * h * 0.9, [(0, r * 0.9), (1, r * 0.1)], 8, "soil")
    plant(c + UP * h * 0.88, tall, n, kind, 0.55, 0.05, flowers=flowers)


def chair(c, yaw, name="teal", rock=False):
    """Slatted garden chair with a tall back."""
    if B.LOD == 2:
        return
    k = mark()
    for sx in (-1, 1):
        x = sx * 0.29; bar((x, 0.0, 0.32), (x, 0.52, 0.30), 0.09, 0.03, name, X_); bar((x, 0.0, -0.42), (x, 0.40, 0.26), 0.11, 0.03, name, X_, ends=False); bar((x * 1.12, 0.54, -0.34), (x * 1.12, 0.55, 0.42), 0.12, 0.025, name, UP)
    n = lod(5, 1)
    for i in range(n):
        z = 0.28 - 0.48 * (i + 0.5) / n; bar((-0.29, 0.38 - 0.12 * (0.28 - z), z), (0.29, 0.38 - 0.12 * (0.28 - z), z), lod(0.085, 0.46), 0.02, name, UP, ends=B.LOD == 0)
        q = -0.24 + 0.48 * (i + 0.5) / n; top = 1.0 - 0.10 * (q / 0.24) ** 2; bar((q, 0.30, -0.18), (q, top, -0.44), lod(0.088, 0.5), 0.02, name, Z_)
    if rock:
        for sx in (-1, 1):
            tube([(sx * 0.29, 0.10, -0.62), (sx * 0.29, 0.0, -0.25), (sx * 0.29, 0.0, 0.2), (sx * 0.29, 0.07, 0.52)], 0.02, 4, name)
        moved(k, (0, 0.04, 0))
    moved(k, c, yaw)


def bench(c, yaw, L=1.6, name="b1", leg="iron", back=True):
    if B.LOD == 2:
        return
    k = mark()
    for z in lod((-0.14, 0, 0.14), (0,)):
        bar((-L / 2, 0.44, z), (L / 2, 0.44, z), lod(0.125, 0.40), 0.035, name, UP)
    if back:
        for y in lod((0.62, 0.78), (0.70,)):
            bar((-L / 2, y, -0.22 - 0.06 * (y - 0.6)), (L / 2, y, -0.22 - 0.06 * (y - 0.6)), lod(0.12, 0.28), 0.03, name, Z_)
    for x in (-L / 2 + 0.2, L / 2 - 0.2):
        bar((x, 0, 0.16), (x, 0.42, 0.14), 0.05, 0.05, leg, Z_); bar((x, 0, -0.24), (x, 0.84 if back else 0.42, -0.20), 0.05, 0.05, leg, Z_)
    moved(k, c, yaw)


def bike(c, yaw, lean=0.0, name="blue"):
    if B.LOD == 2:
        return
    k = mark(); r = 0.33; n = lod(14, 8); hub = [(-0.52, r), (0.52, r)]; an = np.arange(n) / n * 2 * np.pi
    for hx, hy in hub:
        tube([(hx + r * math.cos(q), hy + r * math.sin(q), 0) for q in an], 0.017, 4, "rubber", closed=True)
        if B.LOD == 0:
            for q in np.arange(7) / 7 * 2 * np.pi:
                bar((hx, hy, 0.012), (hx + r * math.cos(q), hy + r * math.sin(q), 0), 0.005, 0.005, "chrome", Z_, ends=False, back=True)
            tube([(hx, hy, -0.05), (hx, hy, 0.05)], 0.02, 5, "chrome", caps=True)
    cr, st, hd = (-0.06, 0.30, 0), (-0.20, 0.72, 0), (0.36, 0.74, 0); e = lod(5, 3)
    for p, q in ((cr, st), (cr, (0.38, 0.62, 0)), (st, hd), ((-0.52, r, 0.03), st), ((-0.52, r, 0.03), cr), ((-0.52, r, -0.03), st), ((-0.52, r, -0.03), cr), ((0.40, 0.56, 0), (0.52, r, 0.0)), ((0.33, 0.86, 0), (0.41, 0.54, 0))):
        tube([p, q], 0.014, e, name)
    tube([(0.24, 0.98, -0.28), (0.36, 0.96, -0.16), (0.34, 0.88, 0), (0.36, 0.96, 0.16), (0.24, 0.98, 0.28)], 0.011, e, "chrome"); tube([st, (-0.23, 0.84, 0)], 0.012, e, "chrome"); block((-0.38, 0.84, -0.07), (-0.12, 0.89, 0.07), "varnish")
    if B.LOD == 0:
        for a, b in (((-0.86, 0.42), (-0.52, 0.70)), ((0.20, 0.60), (0.52, 0.70)), ((0.52, 0.70), (0.82, 0.50))):
            bar((a[0], a[1], 0), (b[0], b[1], 0), 0.05, 0.006, name, V3(0, 0.8, 0.0) + V3(0.3 if a[0] > 0.4 else -0.3, 0, 0), ends=False)
        turn((-0.06, 0.30, 0.03), (-0.06, 0.30, 0.04), [(0, 0.09), (1, 0.09)], 9, "chrome", cap1=True); turn((0.48, 0.70, 0), (0.56, 0.70, 0), [(0, 0.02), (1, 0.05)], 7, "chrome", cap1=True)
    q = math.sin(lean); p = math.cos(lean); moved(k, M=np.array([[1, 0, 0], [0, p, -q], [0, q, p]])); moved(k, c, yaw)


def bin_(c, r=0.27, h=0.68, name="galv"):
    c = np.asarray(c, float)
    if B.LOD < 2:
        turn(c, c + UP * h, [(0, r * 0.86), (0.3, r * 0.92), (0.33, r * 0.97), (0.36, r * 0.93), (0.95, r), (1, r)], 11, name); turn(c + UP * h, c + UP * (h + 0.09), [(0, r * 1.08), (0.35, r * 1.05), (1, r * 0.25)], 11, name, cap1=True)
        if B.LOD == 0:
            tube([c + UP * (h + 0.08) - X_ * 0.07, c + UP * (h + 0.13), c + UP * (h + 0.08) + X_ * 0.07], 0.01, 4, name)


def crate(lo, size, name="b0", fill=None):
    x, y, z = lo; w, h, d = size
    if B.LOD == 2:
        return
    if B.LOD:
        block(lo, (x + w, y + h, z + d), "varnish"); return
    n = 3
    for i in range(n):
        yy = y + h * (i + 0.5) / n
        for p, q, u in (((x, yy, z + d), (x + w, yy, z + d), Z_), ((x, yy, z), (x + w, yy, z), -Z_), ((x, yy, z), (x, yy, z + d), -X_), ((x + w, yy, z), (x + w, yy, z + d), X_)):
            bar(p, q, h / n * 0.86, 0.014, name, u)
    slabq([(x, y + 0.02, z + d), (x + w, y + 0.02, z + d), (x + w, y + 0.02, z), (x, y + 0.02, z)], name)
    if fill:
        for i in range(10):
            p = V3(x + w * (0.12 + 0.76 * B.R.random()), y + h * (0.75 + 0.2 * B.R.random()), z + d * (0.12 + 0.76 * B.R.random())); turn(p - UP * 0.045, p + UP * 0.045, [(0, 0.015), (0.3, 0.042), (0.7, 0.042), (1, 0.015)], 6, fill, cap1=True)


def tyre(c, axis=UP, r=0.33, w=0.18):
    c, axis = np.asarray(c, float), unit(axis); turn(c - axis * w / 2, c + axis * w / 2, [(0, r * 0.62), (0, r * 0.90), (0.25, r), (0.75, r), (1, r * 0.90), (1, r * 0.62), (0.5, r * 0.58), (0, r * 0.62)][lod(0, 1):] if B.LOD else [(0.08, r * 0.6), (0, r * 0.72), (0.06, r * 0.93), (0.25, r), (0.75, r), (0.94, r * 0.93), (1, r * 0.72), (0.92, r * 0.6), (0.08, r * 0.6)], 14, "rubber")


def logs(lo, L, rows, cols, r=0.07, along=X_):
    """Stack of split firewood, cut ends towards the viewer."""
    lo, along = np.asarray(lo, float), np.asarray(along, float); side = np.cross(UP, along)
    if B.LOD:
        o = lo + side * 0; c = [o, o + side * cols * 2 * r, o + side * cols * 2 * r + UP * rows * 1.75 * r, o + UP * rows * 1.75 * r]
        w = [c[0], c[1], c[1] + along * L, c[0] + along * L]; hi = lo + side * cols * 2 * r + along * L + UP * rows * 1.75 * r; a, b = np.minimum(lo, hi), np.maximum(lo, hi); block(a, b, "bare", "xXYzZ"); return
    for j in range(rows):
        for i in range(cols - j % 2):
            p = lo + side * ((2 * i + 1 + j % 2) * r) + UP * (r + j * 1.72 * r); q = r * (0.80 + 0.25 * B.R.random()); d = along * (0.03 * B.R.normal()); turn(p + d, p + d + along * L, [(0, q), (1, q)], 6, "varnish" if B.R.random() < 0.4 else "rust", cap0=False, phase=B.R.random()); m, (x0, y0, x1, y1) = reg("logend", 5); an = np.arange(6) / 6 * 6.283
            for e, sg in ((p + d - along * 0.002, -1), (p + d + along * (L + 0.002), 1)):
                a_, b_ = side, UP; V = [e + (a_ * math.cos(t) + b_ * math.sin(t)) * q for t in an]; uv = [(x0 + (x1 - x0) * (0.5 + 0.5 * math.cos(t)), y0 + (y1 - y0) * (0.5 + 0.5 * math.sin(t))) for t in an]; n = newell(np.array(V)) @ along * sg; poly(V if n > 0 else V[::-1], uv if n > 0 else uv[::-1], m)


def meter(w, s, y=1.3, mast=None):
    if B.LOD:
        return
    q = w.p(s, y, 0.0); a = w.a; x = [w.p(s - 0.13, y, 0.12), w.p(s + 0.13, y, 0.12), w.p(s + 0.13, y + 0.42, 0.12), w.p(s - 0.13, y + 0.42, 0.12)]; quad(*x, "meter"); bar(w.p(s, y, 0.055), w.p(s, y + 0.42, 0.055), 0.26, 0.12, "galv", w.n, back=False)
    if mast:
        tube([w.p(s, y + 0.42, 0.06), w.p(s, mast, 0.06), w.p(s, mast + 0.10, 0.10), w.p(s, mast + 0.06, 0.18)], 0.026, 6, "galv")
        for k in (-0.1, 0.0, 0.1):
            turn(w.p(s + k, mast - 0.25, 0.06), w.p(s + k, mast - 0.25, 0.16), [(0, 0.012), (0.4, 0.03), (0.6, 0.02), (0.8, 0.032), (1, 0.02)], 6, "white", cap1=True)
        tube([w.p(s, mast + 0.06, 0.18), w.p(s + 0.05, mast - 0.16, 0.30), w.p(s + 0.02, mast - 0.25, 0.17)], 0.007, 4, "black")
    tube([w.p(s, y, 0.05), w.p(s, 0.0, 0.05)], 0.018, 5, "galv")


def vent(x, y, z, h=0.45, r=0.05, name="galv", hat=True):
    if B.LOD < 2:
        turn((x, y - 0.15, z), (x, y + h, z), [(0, r), (1, r)], 7, name, cap1=not hat)
        if hat:
            turn((x, y + h - 0.02, z), (x, y + h + 0.10, z), [(0, r * 1.9), (0.5, r * 1.5), (1, 0.01)], 8, name)


def louvre(w, s, y, W, H, trim="tw0"):
    g = lod(0.02, 0.02, 0.02); quad(w.p(s - W / 2, y, g), w.p(s + W / 2, y, g), w.p(s + W / 2, y + H, g), w.p(s - W / 2, y + H, g), "louvre")
    if B.LOD == 0:
        for p, q in (((s - W / 2, y - 0.04), (s - W / 2, y + H + 0.04)), ((s + W / 2, y - 0.04), (s + W / 2, y + H + 0.04)), ((s - W / 2, y), (s + W / 2, y)), ((s - W / 2, y + H), (s + W / 2, y + H))):
            bar(w.p(*p, 0.025), w.p(*q, 0.025), 0.08, 0.04, trim, w.n, back=False)


def corner_boards(ws, y0, y1, name="tw0", w=0.12, tops=None):
    """Boards over the outer corners; ws = the four walls."""
    for i, a in enumerate(ws):
        t = y1 if tops is None else tops[i]
        for s, k in ((w / 2 - 0.02, 0), (a.L - w / 2 + 0.02, 1)):
            bar(a.p(s, y0, 0.012), a.p(s, t[k] if isinstance(t, tuple) else t, 0.012), w, 0.026, name, a.n, back=False, ends=False, sides=B.LOD == 0)


def belt(ws, y, name="tw0", w=0.16, t=0.04, d=0.015):
    for a in ws:
        bar(a.p(-d, y, d), a.p(a.L + d, y, d), w, t, name, a.n, back=False, ends=False, sides=B.LOD < 2)


# --------------------------------------------------------------------------------------------------- mesh, occlusion
def settle(amp=0.012, sag=None, seed=1, wave=5.0):
    """Nothing old is straight: a slow displacement of the whole building above its foundation."""
    for i, v in enumerate(B.mb.v):
        k = np.clip((v[:, 1] - 0.3) / 2.5, 0, 1)[:, None]; d = np.stack([perlin3(v / wave + 13.7 * q, seed + q) for q in range(3)], 1); v = v + d * k * amp
        if sag:
            v = v + sag(v)
        B.mb.v[i] = v


def occlusion(o, rays=24, dist=3.2, seed=5, skip=(GLASS, NIGHT, LAMP)):
    """COLOR_0 = (0, 0, sky visibility, 1) per corner, kept on disk by a hash of the geometry.  The ground at y = 0 counts,
    glass does not.  Points are pulled a little into their face, so a long board is not dark because its ends touch a post."""
    import hashlib
    from mathutils.bvhtree import BVHTree
    v = verts_of(o); key = hashlib.md5(b"p3" + np.round(v, 4).tobytes() + bytes([rays])).hexdigest()[:12]; f = f"{OUT}/ao_{o.name}_{key}.npy"; me = o.data; nl = len(me.loops)
    if not os.path.exists(f):
        for q in os.listdir(OUT):
            if q.startswith(f"ao_{o.name}_"):
                os.remove(os.path.join(OUT, q))
        t0 = time.time(); V = v.astype(float); vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi); N = np.empty(nl * 3, F32); me.corner_normals.foreach_get("vector", N); N = N.reshape(-1, 3).astype(float); ls, lt, mi = (np.empty(len(me.polygons), np.int32) for _ in range(3)); me.polygons.foreach_get("loop_start", ls); me.polygons.foreach_get("loop_total", lt); me.polygons.foreach_get("material_index", mi)
        face = np.repeat(np.arange(len(ls)), lt); C = np.stack([np.bincount(face, V[vi][:, k]) for k in range(3)], 1) / lt[:, None]; off = C[face] - V[vi]; ky = np.concatenate([vi[:, None], np.round(N * 50).astype(np.int32)], 1); _, first, inv = np.unique(ky, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); cnt = np.bincount(inv)
        d = np.stack([np.bincount(inv, off[:, k]) for k in range(3)], 1) / cnt[:, None]; n = N[first]; d -= (d * n).sum(1)[:, None] * n; L_ = np.linalg.norm(d, axis=1); Q = V[vi[first]] + d * np.minimum(0.4, 0.09 / np.maximum(L_, 1e-6))[:, None] + n * 0.006; Q[:, 2] = np.maximum(Q[:, 2], 0.06)
        me.calc_loop_triangles(); T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); tm = np.empty(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get("material_index", tm); T = T.reshape(-1, 3)[~np.isin(tm, skip)]; g = len(V); W_ = np.concatenate([V, [(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)]]); T = np.concatenate([T, [[g, g + 1, g + 2], [g, g + 2, g + 3]]]); cast = BVHTree.FromPolygons(W_.tolist(), T.tolist(), all_triangles=True).ray_cast
        a = (np.arange(rays) + 0.5) / rays; ph = np.arange(rays) * 2.399963; loc = np.stack([np.sqrt(a) * np.cos(ph), np.sqrt(a) * np.sin(ph), np.sqrt(1 - a)], 1); t = np.where(np.abs(n[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]); t = np.cross(n, t); t /= np.linalg.norm(t, axis=1)[:, None]; b = np.cross(n, t); w = rng(seed).random(len(Q)) * 6.283; c, s_ = np.cos(w)[:, None], np.sin(w)[:, None]; t, b = t * c + b * s_, b * c - t * s_; val = np.empty(len(Q))
        for i in range(len(Q)):
            q = Vector(Q[i]); hit = back = 0
            for k in (loc[:, :1] * t[i] + loc[:, 1:2] * b[i] + loc[:, 2:] * n[i]).tolist():
                k = Vector(k); _, hn, _, ds = cast(q, k, dist)
                if ds is not None:
                    hit += 1 - (ds / dist) ** 1.2 * 0.95; back += k.dot(hn) > 0
            val[i] = -1.0 if back > rays * 0.6 else 1 - hit / rays
        A = val[inv]; ok = A >= 0; m = np.bincount(face, A * ok, len(ls)) / np.maximum(np.bincount(face, ok, len(ls)), 1); m = np.where(np.bincount(face, ok, len(ls)) > 0, m, 0.3); A = np.where(ok, A, m[face]); np.save(f, ((np.bincount(inv, A) / cnt)[inv]).astype(F32)); log(f"  occlusion {o.name} {len(Q)} points {time.time() - t0:.1f}s")
    a = np.clip(0.10 + 0.95 * np.load(f), 0, 1); at = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER"); at.data.foreach_set("color", np.stack([a * 0, a * 0, a, a * 0 + 1], 1).astype(F32).ravel()); me.color_attributes.active_color = at; me.color_attributes.render_color_index = me.color_attributes.find("Color")


def shed(w, s0, s1, yw, depth, pitch, name, ov=0.25, og=0.2, trim="tw0", soffit="tw1", thick=0.06, gut=True, tails=False):
    """Lean-to roof on wall w: underside meets the wall at height yw and falls outwards; depth = to the posts."""
    sl = math.hypot(1, pitch); run = depth + ov; b = (UP * pitch - w.n) / sl; lo = w.p(s0 - og, yw - run * pitch, run); la = s1 - s0 + 2 * og; n = np.cross(w.a, b); slope(lo, w.a, b, la, run * sl, name, thick, soffit)
    if B.LOD < 2:
        bar(lo + w.n * 0.012, lo + w.a * la + w.n * 0.012, 0.15, 0.025, trim, w.n, back=False, ends=False)
    for s, k in ((0, -1), (la, 1)):
        p = lo + w.a * (s - k * 0.012) + n * (thick - 0.08); bar(p, p + b * run * sl, 0.16, 0.03, trim, w.a * k, back=B.LOD == 0, ends=False, sides=B.LOD < 2)
    if tails and B.LOD == 0:
        for s in np.arange(0.3, la - 0.1, 0.6):
            bar(lo + w.a * s - n * 0.05 + b * 0.02, lo + w.a * s - n * 0.05 + b * (run * sl), 0.10, 0.045, soffit, w.a, ends=False)
    if gut and B.LOD < 2:
        g = lo + w.n * 0.07 + UP * 0.02; gutter(g, g + w.a * la, w.n)


