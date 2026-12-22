"""Car-body toolkit for the Duskline traffic (wagon, van, pickup).

How a car is built here, the way a surfacing department does it:

  1. a few large master surfaces (lower body, greenhouse) are written as smooth analytic fields from the side, front and
     plan profile curves.  Blends between them are super-elliptic, so curvature is continuous and highlights do not kink.
  2. every visible panel is a trimmed piece of a master surface (`panel`): a flow grid that bunches where the surface
     bends, cut by exact outline curves, edges rolled over into 5 mm gaps.
  3. every vertex stores the exact normal of the master surface.  Reflections run across door gaps without a wobble, and
     LOD1 / LOD2 are the same surfaces sampled more coarsely, so nothing swims when levels switch.

Blender axes: +x is the car's left (driver) side, -y is forward, +z is up.  Units are metres.
"""
from __future__ import annotations
import os, sys, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
from dk import *                                                     # noqa: F401,F403
from types import SimpleNamespace as NS
from mathutils.geometry import delaunay_2d_cdt
from scipy.interpolate import CubicSpline

X, Y, Z = np.eye(3)


# ------------------------------------------------------------------------------------------------ small maths
def nrm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def hinge(t, w):
    """0 for t << 0, t for t >> 0, smooth over about 3 w: the building block for soft creases."""
    return w * np.logaddexp(0.0, np.asarray(t, float) / w)


class Spl:
    """Natural cubic through (x, y) pairs, straight beyond the ends: a drafting spline."""
    def __init__(s, *pts):
        p = np.array(sorted(pts), float)
        s.x0, s.x1 = p[0, 0], p[-1, 0]
        s.c = CubicSpline(p[:, 0], p[:, 1], bc_type="natural")
        s.d0, s.d1 = float(s.c(s.x0, 1)), float(s.c(s.x1, 1))

    def __call__(s, x):
        x = np.asarray(x, float)
        xc = np.clip(x, s.x0, s.x1)
        return s.c(xc) + np.where(x < s.x0, (x - s.x0) * s.d0, 0) + np.where(x > s.x1, (x - s.x1) * s.d1, 0)


def rmax(a, b, r, p=2.6):
    """Intersection of two half spaces with a rounded edge of size r.  p > 2 keeps curvature continuous at the tangents."""
    r = np.asarray(r, float)
    u, v = np.maximum(a + r, 0), np.maximum(b + r, 0)
    return np.minimum(np.maximum(a, b), -r) + (u ** p + v ** p) ** (1 / p)


def rmin(a, b, r, p=2.6):
    """Union with a fillet of size r."""
    return -rmax(-a, -b, r, p)


# ------------------------------------------------------------------------------------------------ 2D curves
def dense(pts, step=0.004, closed=True):
    """Refine a polyline without moving its own points."""
    p = np.asarray(pts, float)
    q = np.vstack([p, p[:1]]) if closed else p
    out = []
    for a, b in zip(q[:-1], q[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(n) / n)[:, None])
    o = np.vstack(out)
    return o if closed else np.vstack([o, q[-1:]])


def ccw(p):
    p = np.asarray(p, float)
    a = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    return p if a > 0 else p[::-1].copy()


def rpoly(pts, rad=0.02, step=0.004, pw=2.0):
    """Closed polygon with rounded corners.  `rad` is one radius or one per corner; pw > 2 gives squarer, softer corners."""
    p = np.asarray(pts, float); n = len(p)
    r = np.broadcast_to(np.asarray(rad, float), (n,))
    out = []
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        u, v = nrm(a - b), nrm(c - b)
        cosang = float(np.clip(u @ v, -1, 1)); ang = math.acos(cosang)
        if r[i] < 1e-5 or ang > math.pi - 1e-3:
            out.append(b[None]); continue
        t = min(r[i] / math.tan(ang / 2), 0.499 * np.linalg.norm(a - b), 0.499 * np.linalg.norm(c - b))
        k = max(3, int(math.ceil((math.pi - ang) * r[i] / step)) + 1, int(math.ceil(math.degrees(math.pi - ang) / 6)) + 1)
        th = np.linspace(0, 1, k)
        if pw == 2.0:
            rr = t * math.tan(ang / 2); m = nrm(u + v) * (rr / math.sin(ang / 2)); ctr = b + m
            s0, s1 = b + u * t - ctr, b + v * t - ctr
            a0 = math.atan2(s0[1], s0[0]); d = (math.atan2(s1[1], s1[0]) - a0 + math.pi) % (2 * math.pi) - math.pi
            out.append(ctr + rr * np.stack([np.cos(a0 + d * th), np.sin(a0 + d * th)], 1))
        else:
            w0 = (1 - th ** pw) ** (1 / pw) if False else np.cos(th * math.pi / 2) ** (2 / pw)
            w1 = np.sin(th * math.pi / 2) ** (2 / pw)
            out.append(b + u * t * (1 - w1)[:, None] + v * t * (1 - w0)[:, None])
    return dense(np.vstack(out), step)


def arcpts(c, r, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    r = np.broadcast_to(np.asarray(r, float), (2,))
    return np.stack([c[0] + r[0] * np.cos(a), c[1] + r[1] * np.sin(a)], 1)


def superarc(c, ry, rz, p, a0=0, a1=360, n=96):
    """Super-ellipse arc: p = 2 is an ellipse, larger is squarer."""
    a = np.radians(np.linspace(a0, a1, n)); co, si = np.cos(a), np.sin(a)
    return np.stack([c[0] + ry * np.sign(co) * np.abs(co) ** (2 / p), c[1] + rz * np.sign(si) * np.abs(si) ** (2 / p)], 1)


def offset2(loop, d):
    """Grow (d > 0) or shrink a closed loop."""
    p = ccw(loop)
    a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    keep = (la > 1e-9) & (lb > 1e-9)
    p, a, b = p[keep], a[keep], b[keep]
    na, nb = nrm(np.stack([a[:, 1], -a[:, 0]], 1)), nrm(np.stack([b[:, 1], -b[:, 0]], 1))
    m = nrm(na + nb); c = np.maximum((m * na).sum(1), 0.35)
    return p + m * (d / c)[:, None]


def inside(poly, pts):
    out = np.zeros(len(pts), bool)
    x0, y0 = poly[:, 0], poly[:, 1]; x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    dy = y1 - y0; sl = (x1 - x0) / np.where(np.abs(dy) < 1e-15, 1e-15, dy)
    for i in range(0, len(pts), 4096):
        x, y = pts[i:i + 4096, 0:1], pts[i:i + 4096, 1:2]
        out[i:i + 4096] = (((y0 > y) != (y1 > y)) & (x < sl * (y - y0) + x0)).sum(1) & 1
    return out


def runs(loop, mask, closed=True):
    """Split a dense curve into the open pieces where mask is true."""
    loop = np.asarray(loop); mask = np.asarray(mask, bool); n = len(loop)
    if mask.all():
        return [loop]
    if closed:
        k = np.where(~mask)[0][0]; loop, mask = np.roll(loop, -k, 0), np.roll(mask, -k)
    out, cur = [], []
    for p, m in zip(loop, mask):
        if m:
            cur.append(p)
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return [r for r in out if len(r) > 3]


def path_len(p):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample(p, n):
    s = path_len(p); t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)


def pick(p, lmax=0.1, amax=14, closed=False, sag=None):
    """Choose vertices along a dense 3D or 2D polyline: long steps on straights, short ones in bends, corners kept.
    sag limits the chord error, which matters on long gentle curves such as the plan view of a van's nose."""
    p = np.asarray(p, float)
    q = np.vstack([p, p[:1]]) if closed else p
    d = np.diff(q, axis=0); ln = np.linalg.norm(d, axis=1)
    ok = np.concatenate([[True], ln > 1e-9]); q = q[ok]; d = np.diff(q, axis=0); ln = np.linalg.norm(d, axis=1); t = nrm(d)
    if closed:
        turn = np.degrees(np.arccos(np.clip((np.roll(t, 1, 0) * t).sum(1), -1, 1))); turn = np.append(turn, turn[0])
    else:
        turn = np.zeros(len(q)); turn[1:-1] = np.degrees(np.arccos(np.clip((t[:-1] * t[1:]).sum(1), -1, 1)))
    corner = np.where(turn > 25)[0].tolist()
    if closed and corner and corner[0] == 0 and corner[-1] == len(q) - 1:
        corner = corner[:-1]
    ends = [0, len(q) - 1]
    if closed and corner:                                      # start at a corner
        k = corner[0]; q = np.vstack([q[k:-1], q[:k], q[k:k + 1]]); return pick_open(q, lmax, amax, sag)[:-1]
    r = pick_open(q, lmax, amax, sag)
    return r[:-1] if closed else r


def pick_open(q, lmax, amax, sag=None):
    d = np.diff(q, axis=0); ln = np.linalg.norm(d, axis=1); t = nrm(d)
    turn = np.zeros(len(q)); turn[1:-1] = np.degrees(np.arccos(np.clip((t[:-1] * t[1:]).sum(1), -1, 1)))
    cor = np.where(turn > 25)[0]
    marks = np.unique(np.concatenate([[0, len(q) - 1], cor]))
    out = [q[0]]
    for a, b in zip(marks[:-1], marks[1:]):
        tb = np.where(np.arange(a, b) > a, turn[a:b], 0); cost = ln[a:b] / lmax + tb / amax
        if sag:
            tb = np.convolve(np.pad(tb, 4, mode="edge"), np.ones(9) / 9, "valid"); cost = np.maximum(cost, np.sqrt(ln[a:b] * np.radians(tb) / (8 * sag)))
        c = np.concatenate([[0], np.cumsum(cost)])
        n = max(1, int(math.ceil(c[-1] - 1e-6)))
        for k in range(1, n):
            v = c[-1] * k / n; i = np.searchsorted(c, v) - 1; i = max(0, min(i, b - a - 1))
            f = (v - c[i]) / max(c[i + 1] - c[i], 1e-12); out.append(q[a + i] * (1 - f) + q[a + i + 1] * f)
        out.append(q[b])
    return np.array(out)


# ------------------------------------------------------------------------------------------------ geometry container
class Geo:
    """Plain arrays: positions, normals, uv in metres, triangles."""
    def __init__(s, v, n, uv, f):
        s.v = np.asarray(v, float).reshape(-1, 3); s.n = np.asarray(n, float).reshape(-1, 3)
        s.uv = np.asarray(uv, float).reshape(-1, 2); s.f = np.asarray(f, np.int64).reshape(-1, 3)

    @staticmethod
    def cat(gs):
        gs = [g for g in gs if g is not None and len(g.f)]
        if not gs:
            return Geo(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int))
        o = np.cumsum([0] + [len(g.v) for g in gs])
        return Geo(np.vstack([g.v for g in gs]), np.vstack([g.n for g in gs]), np.vstack([g.uv for g in gs]),
                   np.vstack([g.f + k for g, k in zip(gs, o)]))

    def copy(s):
        return Geo(s.v.copy(), s.n.copy(), s.uv.copy(), s.f.copy())

    def mirror(s, axis=0):
        g = s.copy(); g.v[:, axis] *= -1; g.n[:, axis] *= -1; g.f = g.f[:, ::-1].copy()
        return g

    def flip(s):
        g = s.copy(); g.n *= -1; g.f = g.f[:, ::-1].copy()
        return g

    def move(s, t):
        g = s.copy(); g.v = g.v + np.asarray(t, float)
        return g

    def xf(s, M):
        """4x4 mathutils matrix or 3x3 array (rotation, no shear)."""
        M = np.array(M, float); R = M[:3, :3]; t = M[:3, 3] if M.shape[1] == 4 else 0
        g = s.copy(); g.v = g.v @ R.T + t; g.n = nrm(g.n @ np.linalg.inv(R))
        if np.linalg.det(R) < 0:
            g.f = g.f[:, ::-1].copy()
        return g

    def uvs(s, su=1.0, sv=1.0):
        g = s.copy(); g.uv = g.uv * (su, sv)
        return g

    def uv_swap(s):
        g = s.copy(); g.uv = g.uv[:, ::-1].copy()
        return g


def rot(ax, deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, ax if isinstance(ax, str) else Vector(ax)))


def place(loc=(0, 0, 0), rx=0, ry=0, rz=0):
    M = np.eye(4); M[:3, :3] = rot("Z", rz) @ rot("Y", ry) @ rot("X", rx); M[:3, 3] = loc
    return M


# ------------------------------------------------------------------------------------------------ master surfaces
class Field:
    """Implicit surface, negative inside.  fn takes (n,3) points."""
    def __init__(s, fn):
        s.fn = fn

    def __call__(s, p):
        return s.fn(np.asarray(p, float))

    def normal(s, p, e=1.5e-4):
        p = np.asarray(p, float); g = np.empty_like(p)
        for k in range(3):
            d = np.zeros(3); d[k] = e
            g[:, k] = s.fn(p + d) - s.fn(p - d)
        return nrm(g)

    def cast(s, o, d, tmax, steps=90, iters=26):
        """First entry into the solid along o + t d, 0 < t < tmax.  Misses give nan."""
        o = np.asarray(o, float); d = np.broadcast_to(np.asarray(d, float), o.shape); n = len(o)
        T = np.full(n, np.nan)
        for i in range(0, n, 12000):
            oo, dd = o[i:i + 12000], d[i:i + 12000]; m = len(oo)
            ts = np.linspace(0, tmax, steps + 1)
            f = s.fn((oo[:, None] + ts[None, :, None] * dd[:, None]).reshape(-1, 3)).reshape(m, steps + 1)
            neg = f < 0; k = neg.argmax(1); ok = neg.any(1) & (k > 0)
            if not ok.any():
                continue
            oo, dd, k = oo[ok], dd[ok], k[ok]
            lo, hi = ts[k - 1], ts[k]
            for _ in range(iters):
                mid = 0.5 * (lo + hi); g = s.fn(oo + mid[:, None] * dd) < 0
                hi = np.where(g, mid, hi); lo = np.where(g, lo, mid)
            r = np.full(m, np.nan); r[ok] = 0.5 * (lo + hi); T[i:i + 12000] = r
        return T

    def on(s, axis, pts, far=4.0, span=8.0, steps=260):
        """Drop 2D points onto the surface along an axis: '+x' side view (y,z), '+z' top view (x,y), '-y' front (x,z), '+y' rear."""
        a = np.asarray(pts, float); n = len(a); o = np.zeros((n, 3)); d = np.zeros(3)
        k = "xyz".index(axis[1]); sg = 1 if axis[0] == "+" else -1
        rest = [i for i in range(3) if i != k]
        o[:, rest[0]] = a[:, 0]; o[:, rest[1]] = a[:, 1]; o[:, k] = sg * far; d[k] = -sg
        t = s.cast(o, d, span, steps)
        bad = np.isnan(t)
        if bad.all():
            raise ValueError("curve misses the surface")
        if bad.any():                                            # off the silhouette: borrow the depth of the nearest hit
            g = np.where(~bad)[0]; b = np.where(bad)[0]
            t[b] = t[g[((a[b, None] - a[None, g]) ** 2).sum(2).argmin(1)]]
        return o + t[:, None] * d

    def polar(s, c, u, w, a0, a1, n=40, r=3.0):
        """Curve where a plane through c (spanned by u, w) meets the surface, between two angles in degrees."""
        a = np.radians(np.linspace(a0, a1, n)); d = np.cos(a)[:, None] * np.asarray(u, float) + np.sin(a)[:, None] * np.asarray(w, float)
        o = np.asarray(c, float) + d * r; t = s.cast(o, -d, r - 0.02, 300)
        return o - t[:, None] * d

    def shifted(s, k):
        return Field(lambda p: s.fn(p) + k)


class View:
    """Orthographic chart: looks along -d, first axis follows `along`, second = d x first."""
    def __init__(s, d, along=(0, 1, 0)):
        s.d = nrm(np.asarray(d, float)); a = np.asarray(along, float); s.e1 = nrm(a - (a @ s.d) * s.d); s.e2 = np.cross(s.d, s.e1)

    def to2(s, p):
        return np.stack([p @ s.e1, p @ s.e2], 1)

    def from2(s, q, depth=0.0):
        q = np.asarray(q, float)
        return q[:, :1] * s.e1 + q[:, 1:2] * s.e2 + s.d * depth

    def lift(s, F, q, d0=-2.5, d1=2.5):
        """2D chart points -> surface."""
        o = s.from2(q, d1); t = F.cast(o, -s.d, d1 - d0, 200)
        return o - t[:, None] * s.d

    def line(s, F, a, b, n=40, **k):
        """Curve on F that is straight in this view, between two 3D points."""
        q = s.to2(np.array([a, b], float)); t = np.linspace(0, 1, n)[:, None]
        return s.lift(F, q[0] * (1 - t) + q[1] * t, **k)


# quality levels: l1 / l2 grid spacing along and across, ang = max normal change per cell, sag = allowed chord error (m),
# terr = allowed error of interpolated normals (degrees), lloop / aloop outline sampling
LOD0 = NS(lod=0, l1=0.34, l2=0.20, ang=20, terr=2.3, sag=.0022, lloop=0.18, aloop=15, tol=0.004, roll=0.0028, skirt=0.010, trim=1.0)
LOD1 = NS(lod=1, l1=0.55, l2=0.30, ang=30, terr=5.0, sag=.008, lloop=0.45, aloop=30, tol=0.012, roll=0.0, skirt=0.0, trim=0.5)
LOD2 = NS(lod=2, l1=1.3, l2=0.6, ang=60, terr=30.0, sag=.03, lloop=1.0, aloop=60, tol=0.04, roll=0.0, skirt=0.0, trim=0.25)


def _pick_loop(L, st, fl, q, lloop=None, lift=None, fine=1.0):
    """Final outline vertices: corners, crossings with the flow grid, then enough points to follow the bends (measured in 3D)."""
    sa, st = st, st[1:-1]
    nx = np.roll(L, -1, 0); ok = np.linalg.norm(nx - L, axis=1) > 1e-7; L = L[ok]; nx = np.roll(L, -1, 0); d = nx - L; ln = np.linalg.norm(d, axis=1); t = nrm(d)
    turn = np.degrees(np.arccos(np.clip((np.roll(t, 1, 0) * t).sum(1), -1, 1)))
    if lift is not None:
        P = lift(L); bad = np.isnan(P[:, 0]); bad |= np.roll(bad, -1) | np.roll(bad, 1)
        d3 = np.roll(P, -1, 0) - P; l3 = np.linalg.norm(d3, axis=1); t3 = nrm(np.nan_to_num(d3)); w = (np.roll(t3, 1, 0) * t3).sum(1)
        turn = np.where(bad, turn, np.degrees(np.arccos(np.clip(w, -1, 1)))); l3 = np.where(bad, ln, l3)
    else:
        l3 = ln
    s = np.concatenate([[0], np.cumsum(ln)]); tot = s[-1]
    ev = [(s[i], 0) for i in np.where(turn > 25)[0]]
    for c in st:
        g = L[:, 0] - c; h = nx[:, 0] - c; k = np.where((g <= 0) != (h <= 0))[0]
        ev += [(s[i] + ln[i] * g[i] / (g[i] - h[i]), 1) for i in k]
    for v in fl:
        w = np.interp(L[:, 0], sa, v); g = L[:, 1] - w; h = np.roll(g, -1)
        k = np.where((g <= 0) != (h <= 0))[0]
        ev += [(s[i] + ln[i] * g[i] / (g[i] - h[i]), 1) for i in k]
    ev.sort(key=lambda e: (e[1], e[0]))
    kept = []
    for e in ev:
        if all(min(abs(e[0] - o), tot - abs(e[0] - o)) > q.tol for o in kept):
            kept.append(e[0])
    kept = sorted(kept) or [0.0]
    lloop = lloop or q.lloop
    tn = np.where(np.roll(turn, -1) > 25, 0, np.roll(turn, -1)); tm = sum(np.roll(tn, k) for k in range(-4, 5)) / 9
    cost = np.concatenate([[0], np.cumsum(np.maximum(l3 / lloop + tn / (q.aloop * fine), np.sqrt(l3 * np.radians(tm) / (8 * .6 * q.sag))))])
    out = []
    for a, b in zip(kept, kept[1:] + [kept[0] + tot]):
        ca = np.interp(a, s, cost); cb = np.interp(b % tot if b > tot else b, s, cost) + (cost[-1] if b > tot else 0)
        m = max(1, int(math.ceil(cb - ca - 1e-6)))
        cs = (ca + (cb - ca) * np.arange(m) / m) % cost[-1]
        out += np.interp(cs, cost, s).tolist()
    if len(out) < 3:
        out = np.linspace(0, tot, 4)[:-1].tolist()
    sc = np.append(s, 0)[:len(s)]; Lc = np.vstack([L, L[:1]]); out = np.array(out)
    return np.stack([np.interp(out, sc, Lc[:, 0]), np.interp(out, sc, Lc[:, 1])], 1)


def panel(F, view, keep, cut=(), guides=(), zones=(), q=LOD0, fit=True, off=0.0, open_at=None, roll=None, skirt=None,
          l1=None, l2=None, ang=None, lloop=None, dbg=None, grow=0.0, Fg=None,
          bare_k=(), bare_c=(), zone_ids=None, fine_c=(), fine_z=()):
    """Trim master surface F to the area inside all `keep` loops and outside all `cut` loops (closed dense 3D polylines).

    guides : extra closed loops that must appear as edges (support loops round wheel arches)
    zones  : closed loops; triangles inside zone i come back as a separate Geo (own texture chart, e.g. the wood panels)
    zone_ids : zone number per zone loop, later loops win (lets an arch cut a piece out of the wood panel)
    fine_c / fine_z : cut and zone loops (wheel arches) that need a rounder outline
    fit    : flow lines follow the outline of the first keep loop instead of running at constant height, or a pair of
             3D curves (lower, upper) they are spread between: use body creases when a wheel arch eats into the outline
    open_at: fn(edge midpoints) -> mask of outline edges that must not be rolled (hidden under trim, symmetry plane)
    bare_k / bare_c : indices of keep / cut loops whose edges are hidden and stay plain, 'all' for every loop
    grow   : LOD helper, closes the panel gaps by growing outlines
    Fg     : simpler field that steers the grid density (e.g. the body without its wheel arch lips)
    returns (list of Geo per zone, zone 0 first; Geo of the dark gap walls or None)
    """
    l1 = (l1 or q.l1); l2 = (l2 or q.l2); ang = ang or q.ang
    roll = q.roll if roll is None else roll; skirt = q.skirt if skirt is None else skirt
    K = [ccw(view.to2(L)) for L in keep]; C = [ccw(view.to2(L)) for L in cut]
    G = [ccw(view.to2(L)) for L in guides]; Zn = [ccw(view.to2(L)) for L in zones]
    if grow:
        K = [offset2(k, grow) for k in K]; C = [offset2(c, -grow) for c in C]
    allp = np.vstack([np.asarray(L) for L in list(keep) + list(cut) + list(guides)]); dep = allp @ view.d
    d0, d1 = dep.min() - 0.12, dep.max() + 0.40                    # crowned panels rise well above their outline
    lo = np.max([k.min(0) for k in K], 0); hi = np.min([k.max(0) for k in K], 0)

    def lift(q2, F=F):
        o = q2[:, :1] * view.e1 + q2[:, 1:2] * view.e2 + view.d * d1
        t = F.cast(o, -view.d, d1 - d0 + 0.15, 140)
        return o - t[:, None] * view.d
    curves = [np.asarray(L, float) for L in list(keep) + list(cut) + list(guides) + list(zones)]
    ca = np.vstack(curves); cb = np.vstack([np.roll(L, -1, 0) for L in curves]); ca2, cb2 = view.to2(ca), view.to2(cb)

    def lift_fix(q2):
        """Like lift, but points on the silhouette, where the view ray just misses, come from the 3D outline curves."""
        P = lift(q2); m = np.where(np.isnan(P[:, 0]))[0]
        if len(m):
            ab = cb2 - ca2; t = np.clip(((q2[m][:, None] - ca2[None]) * ab[None]).sum(2) / np.maximum((ab ** 2).sum(1), 1e-15), 0, 1)
            j = np.argmin(np.linalg.norm(q2[m][:, None] - ca2[None] - t[..., None] * ab[None], axis=2), 1); t = t[np.arange(len(m)), j][:, None]
            R = ca[j] + (cb[j] - ca[j]) * t; d = q2[m] - view.to2(R); R = R + d[:, :1] * view.e1 + d[:, 1:2] * view.e2
            for _ in range(4):
                n = F.normal(R); sl = (F(R + 5e-4 * n) - F(R - 5e-4 * n)) / 1e-3; R = R - np.clip(F(R) / np.maximum(sl, .2), -.02, .02)[:, None] * n
            P[m] = R
        return P, m

    # flow grid: stations across the panel and flow lines along it, both bunched where the surface bends -------------
    S1, S = 90, 110
    ss = np.linspace(lo[0], hi[0], S1)
    if isinstance(fit, tuple):
        a, b = (np.interp(ss, *c[np.argsort(c[:, 0])].T) for c in (view.to2(np.asarray(L)) for L in fit))
    elif fit:
        a = np.empty(S1); b = np.empty(S1); k0 = K[0]; nx = np.roll(k0, -1, 0)
        for i, c in enumerate(np.clip(ss, lo[0] + 2e-3 * (hi[0] - lo[0]), hi[0] - 2e-3 * (hi[0] - lo[0]))):
            m = (k0[:, 0] <= c) != (nx[:, 0] <= c)
            y = k0[m, 1] + (nx[m, 1] - k0[m, 1]) * (c - k0[m, 0]) / (nx[m, 0] - k0[m, 0])
            a[i], b[i] = (y.min(), y.max()) if len(y) else (lo[1], hi[1])
        a, b = np.maximum(a, lo[1] - 0.05), np.minimum(b, hi[1] + 0.05)
    else:
        a, b = np.full(S1, lo[1]), np.full(S1, hi[1])
    vs = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, S)[None]
    Fd = Fg or F
    g2 = np.stack([np.repeat(ss, S), vs.ravel()], 1); P = lift(g2, Fd); mk = ~np.isnan(P[:, 0])
    N = Fd.normal(np.nan_to_num(P)); reg = mk.copy()
    for k in K:
        reg &= inside(k, g2)
    for k in C:
        reg &= ~inside(k, g2)
    P = P.reshape(S1, S, 3); N = N.reshape(S1, S, 3); bad = ~mk.reshape(S1, S); reg = reg.reshape(S1, S)
    dang = lambda A, B: np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(A - B, axis=2) / 2, 0, 1)))
    # stations
    w = reg[1:] & reg[:-1]; th = np.where(w, dang(N[1:], N[:-1]), 0); ds = np.where(w, np.linalg.norm(P[1:] - P[:-1], axis=2), 0)
    th = np.sort(th, 1)[:, ::-1]; cn = np.maximum(w.sum(1), 1); th = th[np.arange(S1 - 1), np.minimum((cn * 0.13).astype(int), S - 1)]
    d2 = np.where(w[1:] & w[:-1], np.abs(np.diff(np.where(w, dang(N[1:], N[:-1]), 0), axis=0)), 0); d2 = np.percentile(d2, 80, axis=1); d2 = np.maximum(np.append(d2, 0), np.append(0, d2))
    ds = np.maximum(ds.max(1), (hi[0] - lo[0]) / (S1 - 1)); den = np.maximum(np.maximum(ds / l1, th / ang), np.sqrt(ds * np.radians(th) / (8 * q.sag))) + np.sqrt(d2 / (8 * q.terr))
    cum1 = np.concatenate([[0], np.cumsum(den)]); M = max(2, int(math.ceil(cum1[-1] - 0.1)) + 1)
    st = np.interp(np.linspace(0, cum1[-1], M), cum1, ss)
    # flow lines
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2); dth = dang(N[:, 1:], N[:, :-1])
    segbad = bad[:, 1:] | bad[:, :-1]; seg[segbad] = (np.abs(b - a)[:, None] / (S - 1) * np.ones((1, S - 1)))[segbad]; dth[segbad] = 0
    # linear interpolation of normals errs with their second derivative, so transitions into a bend get extra lines
    d2 = np.abs(np.diff(dth, axis=1)); d2[segbad[:, 1:] | segbad[:, :-1]] = 0; d2 = np.maximum(np.pad(d2, ((0, 0), (0, 1))), np.pad(d2, ((0, 0), (1, 0))))
    g = np.maximum(np.maximum(seg / l2, dth / ang), np.sqrt(seg * np.radians(dth) / (8 * q.sag))) + np.sqrt(d2 / (8 * q.terr))
    # only cells inside the panel count; outside, the spacing of the nearest station carries on, so lines run straight on to the edge
    w = reg[:, 1:] & reg[:, :-1]; flat = np.abs(b - a)[:, None] / (S - 1) / l2; si = np.arange(S1)
    for j in range(S - 1):
        k = np.where(w[:, j])[0]; g[:, j] = g[k[np.abs(k[None] - si[:, None]).argmin(1)], j] if len(k) else flat[:, 0]
    cum = np.concatenate([np.zeros((S1, 1)), np.cumsum(g, 1)], 1)
    KK = max(2, int(math.ceil(np.percentile(cum[:, -1], 85) - 0.15)))
    fl = np.stack([np.interp(np.arange(1, KK) / KK * cum[i, -1], cum[i], vs[i]) for i in range(S1)], 1)      # (KK-1, S1)
    ker = np.array([1, 4, 6, 4, 1]) / 16.0
    pad = np.pad(fl, ((0, 0), (2, 2)), mode="reflect", reflect_type="odd"); fl = sum(k * pad[:, i:i + S1] for i, k in enumerate(ker))
    fl = np.stack([np.interp(st, ss, f) for f in fl]).reshape(KK - 1, M); a, b = np.interp(st, ss, a), np.interp(st, ss, b)
    sti = st[1:-1]                                                        # interior stations carry vertices
    ext = np.concatenate([a[None], fl, b[None]], 0)
    # outline vertices --------------------------------------------------------------------------------------------
    K2, C2, G2, Z2 = ([_pick_loop(L, st, fl, q, lloop, lambda x: lift_fix(x)[0], .58 if i in fine_ else 1.0) for i, L in enumerate(S_)]
                      for S_, fine_ in ((K, ()), (C, fine_c), (G, range(9) if fine_c else ()), (Zn, fine_z)))
    # grid vertices that lie inside and not too close to an outline ----------------------------------------------------
    pts, eds = [], []
    if len(sti):
        gx = np.repeat(sti[None], KK - 1, 0); gy = fl[:, 1:-1]
        gp = np.stack([gx.ravel(), gy.ravel()], 1)
        gap = np.minimum(np.diff(ext, axis=0)[1:], np.diff(ext, axis=0)[:-1])[:, 1:-1].ravel()
        ok = np.ones(len(gp), bool)
        for k in K2:
            ok &= inside(k, gp)
        for c in C2:
            ok &= ~inside(c, gp)
        s1 = 0.30 * l1; s2 = np.clip(0.36 * np.abs(gap), 0.0025, 0.05)
        for L in K2 + C2 + G2 + Z2:
            D = dense(L, 0.012)
            i = np.where(ok)[0]
            for j in range(0, len(i), 512):
                ii = i[j:j + 512]
                dd = ((gp[ii, None, 0] - D[None, :, 0]) / np.minimum(s1, 3.5 * s2[ii, None])) ** 2 + ((gp[ii, None, 1] - D[None, :, 1]) / s2[ii, None]) ** 2
                ok[ii[dd.min(1) < 1]] = False
        idx = np.full(len(gp), -1); idx[ok] = np.arange(ok.sum()); pts.append(gp[ok])
        I = idx.reshape(KK - 1, len(sti))
    else:
        I = np.zeros((KK - 1, 0), int)
    loops = K2 + C2 + G2 + Z2; base = sum(len(p) for p in pts); off0 = []
    for L in loops:
        i = np.arange(len(L)) + base; eds.append(np.stack([i, np.roll(i, -1)], 1)); pts.append(L); off0.append(base); base += len(L)
    V2 = np.vstack(pts); lines = []
    # every grid line runs on to the outline, so bends are held right up to the panel edge
    for k in range(KK - 1):
        ev = [(V2[i, 0], i) for i in I[k] if i >= 0]
        for L, o in zip(loops, off0):
            g = L[:, 1] - np.interp(L[:, 0], st, fl[k]); g[np.abs(g) < 1e-7] = 0; h = np.roll(g, -1)
            for i in np.where(g == 0)[0]:
                ev.append((L[i, 0], o + i))
            for i in np.where(g * h < 0)[0]:
                j = (i + 1) % len(L); m = i if abs(g[i]) < abs(h[i]) else j
                if min(abs(g[i]), abs(h[i])) < 2.5 * q.tol:
                    ev.append((L[m, 0], o + m))
        ev.sort(); lines += [(a_[1], b_[1]) for a_, b_ in zip(ev[:-1], ev[1:]) if a_[1] != b_[1]]
    for m_, c in enumerate(sti):
        ev = [(V2[i, 1], i) for i in I[:, m_] if i >= 0]
        for L, o in zip(loops, off0):
            g = L[:, 0] - c; g[np.abs(g) < 1e-7] = 0; h = np.roll(g, -1)
            for i in np.where(g == 0)[0]:
                ev.append((L[i, 1], o + i))
            for i in np.where(g * h < 0)[0]:
                j = (i + 1) % len(L); m = i if abs(g[i]) < abs(h[i]) else j
                if min(abs(g[i]), abs(h[i])) < 2.5 * q.tol:
                    ev.append((L[m, 1], o + m))
        ev.sort(); lines += [(a_[1], b_[1]) for a_, b_ in zip(ev[:-1], ev[1:]) if a_[1] != b_[1]]
    if lines:
        e = np.array(lines); pa, pb = V2[e[:, 0]], V2[e[:, 1]]; good = np.linalg.norm(pa - pb, axis=1) > 1e-5
        for t in (0.02, 0.25, 0.5, 0.75, 0.98):
            r = pa + (pb - pa) * t
            for k in K2:
                good &= inside(k, r)
            for c in C2:
                good &= ~inside(c, r)
        eds.append(e[good])
    E = np.vstack(eds)
    ov, oe, of, orig, _, _ = delaunay_2d_cdt([Vector(p) for p in V2], [tuple(map(int, e)) for e in E], [], 0, 1e-6, True)
    q2 = np.array([[p[0], p[1]] for p in ov], float)
    for i, o in enumerate(orig):
        if o:
            q2[i] = V2[o[0]]
    T = np.array([f for f in of if len(f) == 3], np.int64).reshape(-1, 3)
    c = q2[T].mean(1); ok = np.ones(len(T), bool)
    for k in K2:
        ok &= inside(k, c)
    for k in C2:
        ok &= ~inside(k, c)
    e1, e2 = q2[T[:, 1]] - q2[T[:, 0]], q2[T[:, 2]] - q2[T[:, 0]]; ar = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    ok &= np.abs(ar) > 1e-9
    T, ar, c = T[ok], ar[ok], c[ok]; T[ar < 0] = T[ar < 0][:, ::-1]
    used = np.unique(T); remap = np.full(len(q2), -1); remap[used] = np.arange(len(used)); T = remap[T]; q2 = q2[used]
    P, miss = lift_fix(q2); res = np.abs(F(P)); far = np.linalg.norm(view.to2(P) - q2, axis=1)
    if len(miss) and max(res[miss].max(), far[miss].max()) > .002:
        i = miss[np.argmax(np.maximum(res, far)[miss])]; log(f"panel {dbg or ''}: {len(miss)} silhouette points, worst {res[i] * 1000:.1f} mm off the surface, {far[i] * 1000:.1f} mm off the outline, at {np.round(P[i], 2).tolist()}")
    N = F.normal(P)
    zone = np.zeros(len(T), int)
    zone_ids = list(zone_ids) if zone_ids is not None else list(range(1, len(Z2) + 1))
    for i, z in zip(zone_ids, Z2):
        zone[inside(z, c)] = i
    # outline edges -----------------------------------------------------------------------------------------------
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); ht = np.tile(np.arange(len(T)), 3)
    key = he.min(1) * (len(q2) + 1) + he.max(1); u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bd = cnt[inv] == 1; be, bz = he[bd], zone[ht[bd]]
    m = np.ones(len(be), bool)
    if len(be):
        if open_at is not None:
            m &= ~open_at(0.5 * (P[be[:, 0]] + P[be[:, 1]]))
        mid = 0.5 * (q2[be[:, 0]] + q2[be[:, 1]])
        for S_, bare in ((K2, bare_k), (C2, bare_c)):
            for i, L in enumerate(S_):
                if bare == "all" or i in bare:
                    a_, b_ = L, np.roll(L, -1, 0); ab = b_ - a_; tt = np.clip(((mid[:, None] - a_[None]) * ab[None]).sum(2) / np.maximum((ab ** 2).sum(1), 1e-15), 0, 1)
                    m &= np.linalg.norm(a_[None] + tt[..., None] * ab[None] - mid[:, None], axis=2).min(1) > 2e-5
    be_r, bz_r = be[m], bz[m]
    P = P + N * off
    Tn = np.zeros_like(P); cnt = np.zeros(len(P))
    et = nrm(P[be_r[:, 1]] - P[be_r[:, 0]])
    for k in (0, 1):
        o = nrm(np.cross(et, N[be_r[:, k]])); np.add.at(Tn, be_r[:, k], o); np.add.at(cnt, be_r[:, k], 1)
    ln = np.linalg.norm(Tn, axis=1); mit = np.where(ln > 0, np.minimum(np.maximum(cnt, 1) / np.maximum(ln, 1e-9), 1.6), 1); Tn = nrm(Tn)
    zs, walls = [], []
    for z in range(max([0] + zone_ids) + 1):
        t = T[zone == z]
        if not len(t):
            zs.append(None); continue
        us = np.unique(t); rm = np.full(len(P), -1); rm[us] = np.arange(len(us))
        gm = [Geo(P[us], N[us], q2[us], rm[t])]
        e = be_r[bz_r == z]
        if roll > 0 and len(e):
            ue = np.unique(e); r2 = np.full(len(P), -1); r2[ue] = np.arange(len(ue)); m = len(ue)
            t2 = np.stack([Tn[ue] @ view.e1, Tn[ue] @ view.e2], 1); mt = mit[ue, None]
            v0, n0, u0 = P[ue], N[ue], q2[ue]; tt = Tn[ue]
            v2 = v0 + tt * (roll * mt) - n0 * roll; i, j = r2[e[:, 0]], r2[e[:, 1]]          # one bevel strip, the blended normals make it look round
            gm.append(Geo(np.vstack([v0, v2]), np.vstack([n0, tt]), np.vstack([u0, u0 + t2 * roll * 1.4]), np.vstack([np.stack([j, i, i + m], 1), np.stack([j, i + m, j + m], 1)])))
            if skirt > 0:
                v3 = v2 - n0 * skirt
                f = np.vstack([np.stack([j, i, i + m], 1), np.stack([j, i + m, j + m], 1)])
                walls.append(Geo(np.vstack([v2, v3]), np.vstack([tt, tt]), np.vstack([u0, u0 + t2 * skirt]), f))
        zs.append(Geo.cat(gm))
    if dbg == "info":
        log("panel tris", sum(len(z.f) for z in zs if z), "grid", M, KK)
    return zs, (Geo.cat(walls) if walls else None)


# ------------------------------------------------------------------------------------------------ sweeps, lathes, boxes
def _prof(prof, angle, closed=False):
    """Profile polyline -> vertices with normals (left of travel), split where it turns more than `angle`; also arc length."""
    p = np.asarray(prof, float); n = len(p)
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0); t = nrm(d); nn = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(d, axis=1))]); m = len(d)
    V, N, Sx, F = [], [], [], []
    start = {}; end = {}
    for i in range(n + (1 if closed else 0)):
        k = i % n; a = (i - 1) % m if (closed or i > 0) else None; b = i % m if (closed or i < n - 1) else None
        if closed and i == n:
            b = None
        if closed and i == 0:
            a_ = m - 1; turn = math.degrees(math.acos(np.clip(t[a_] @ t[0], -1, 1)))
            nv = nn[0] if turn > angle else nrm(nn[a_] + nn[0]); start[0] = len(V); V.append(p[0]); N.append(nv); Sx.append(s[0]); continue
        if closed and i == n:
            turn = math.degrees(math.acos(np.clip(t[m - 1] @ t[0], -1, 1)))
            nv = nn[m - 1] if turn > angle else nrm(nn[m - 1] + nn[0]); end[m - 1] = len(V); V.append(p[0]); N.append(nv); Sx.append(s[n]); continue
        if a is None:
            start[b] = len(V); V.append(p[k]); N.append(nn[b]); Sx.append(s[i])
        elif b is None:
            end[a] = len(V); V.append(p[k]); N.append(nn[a]); Sx.append(s[i])
        else:
            turn = math.degrees(math.acos(np.clip(t[a] @ t[b], -1, 1)))
            if turn > angle:
                end[a] = len(V); V.append(p[k]); N.append(nn[a]); Sx.append(s[i])
                start[b] = len(V); V.append(p[k]); N.append(nn[b]); Sx.append(s[i])
            else:
                end[a] = start[b] = len(V); V.append(p[k]); N.append(nrm(nn[a] + nn[b])); Sx.append(s[i])
    E = [(start[i], end[i]) for i in range(m)]
    return np.array(V), np.array(N), np.array(Sx), np.array(E)


def frames(P, N, closed=False):
    P = np.asarray(P, float)
    if closed:
        a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    else:
        d = np.diff(P, axis=0); a = np.vstack([d[:1], d]); b = np.vstack([d, d[-1:]])
    a, b = nrm(a), nrm(b); T = nrm(a + b); mit = 1 / np.maximum(np.sqrt(np.clip((1 + (a * b).sum(1)) / 2, 0, 1)), 0.5)
    N = np.broadcast_to(np.asarray(N, float), P.shape); N = nrm(N - (N * T).sum(1, keepdims=True) * T); B = np.cross(N, T)
    return T, N, B, mit


def sweep(P, N, prof, closed=False, cap=True, angle=35, scale=None, prof_closed=False, us=1.0):
    """Run a 2D profile (b along N x T, h along N) along a path.  Outward is left of the profile's direction of travel."""
    P = np.asarray(P, float); T, N, B, mit = frames(P, N, closed)
    V, Pn, S, E = _prof(prof, angle, prof_closed); m, k = len(P), len(V)
    sc = np.ones(m) if scale is None else np.asarray(scale, float)
    v = P[:, None] + B[:, None] * (V[None, :, 0] * (mit * sc)[:, None])[..., None] + N[:, None] * (V[None, :, 1] * sc[:, None])[..., None]
    n = nrm(B[:, None] * Pn[None, :, 0:1] + N[:, None] * Pn[None, :, 1:2])
    L = path_len(np.vstack([P, P[:1]]) if closed else P)
    if closed:                                                   # repeat the first ring so uv can run on
        v = np.concatenate([v, v[:1]]); n = np.concatenate([n, n[:1]]); m += 1
    uv = np.stack([np.repeat(L[:, None] * us, k, 1), np.repeat(S[None] * sc.mean(), m, 0)], -1)
    i = np.arange(m - 1)[:, None] * k; a, b = E[:, 0][None], E[:, 1][None]
    q0, q1, q2, q3 = (i + a).ravel(), (i + k + a).ravel(), (i + k + b).ravel(), (i + b).ravel()
    g = [Geo(v, n, uv, np.vstack([np.stack([q0, q1, q2], 1), np.stack([q0, q2, q3], 1)]))]
    if cap and not closed:
        for e, sg in ((0, -1), (m - 1, 1)):
            pr = np.asarray(prof, float); c = v[e][np.append(E[:, 0], E[-1, 1])] if not prof_closed else v[e][E[:, 0]]
            ctr = c.mean(0) if prof_closed else .5 * (c[0] + c[-1]); r = len(c); vv = np.vstack([c, ctr[None]]); nn = np.repeat(T[min(e, len(T) - 1)][None] * sg, r + 1, 0)
            ii = np.arange(r - (0 if prof_closed else 1)); jj = (ii + 1) % r
            tri = np.stack([ii, jj, np.full(len(ii), r)], 1) if sg < 0 else np.stack([jj, ii, np.full(len(ii), r)], 1)
            pu = np.vstack([pr[:r], pr[:r].mean(0)]) * sc[min(e, len(sc) - 1)] if len(pr) >= r else np.zeros((r + 1, 2))
            # orientation check against the wanted normal
            tn = np.cross(vv[tri[:, 1]] - vv[tri[:, 0]], vv[tri[:, 2]] - vv[tri[:, 0]]).sum(0)
            if tn @ nn[0] < 0:
                tri = tri[:, ::-1]
            g.append(Geo(vv, nn, pu + (uv[e, 0, 0], 0), tri))
    return Geo.cat(g)


def lathe(prof, seg=32, axis="x", angle=32, a0=0.0, a1=360.0, us=None):
    """Revolve (along axis, radius) pairs.  Outward is left of travel, e.g. radius shrinking = faces +axis."""
    V, Pn, S, E = _prof(prof, angle); k = len(V); th = np.radians(np.linspace(a0, a1, seg + 1)); c, s = np.cos(th), np.sin(th)
    al = np.repeat(V[None, :, 0], seg + 1, 0); r = V[None, :, 1]
    v = np.stack([al, r * c[:, None], r * s[:, None]], -1); n = np.stack([np.repeat(Pn[None, :, 0], seg + 1, 0), Pn[None, :, 1] * c[:, None], Pn[None, :, 1] * s[:, None]], -1)
    rm = us if us is not None else max(V[:, 1].max(), 1e-3)
    uv = np.stack([np.repeat((th * rm)[:, None], k, 1), np.repeat(S[None], seg + 1, 0)], -1)
    i = np.arange(seg)[:, None] * k; a, b = E[:, 0][None], E[:, 1][None]
    q0, q1, q2, q3 = (i + a).ravel(), (i + k + a).ravel(), (i + k + b).ravel(), (i + b).ravel()
    f = np.vstack([np.stack([q0, q1, q2], 1), np.stack([q0, q2, q3], 1)])
    g = Geo(v, n, uv, f)
    e1, e2 = g.v[f[:, 1]] - g.v[f[:, 0]], g.v[f[:, 2]] - g.v[f[:, 0]]
    g.f = f[np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-10]
    if axis == "y":
        g = g.xf(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float))
    elif axis == "z":
        g = g.xf(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float))
    return g


def disc_uv(g, axis=0, c=(0, 0)):
    """Flat projection along an axis, for caps and lamp faces."""
    k = [i for i in range(3) if i != axis]; h = g.copy(); h.uv = g.v[:, k] - np.asarray(c)
    return h


def surf(P, closed_i=False, closed_j=False, flip=False, N=None, us=1.0, vs=1.0):
    """Quad grid (m,k,3) -> Geo with smooth normals from the grid itself."""
    P = np.asarray(P, float); m, k = P.shape[:2]
    if N is None:
        di = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed_i else np.gradient(P, axis=0)
        dj = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if closed_j else np.gradient(P, axis=1)
        N = nrm(np.cross(di, dj)) * (-1 if flip else 1)
    L = np.concatenate([np.zeros((1, k)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)]).mean(1)
    W = np.concatenate([np.zeros((m, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1).max(0)
    if closed_i:
        P = np.concatenate([P, P[:1]]); N = np.concatenate([N, N[:1]]); L = np.append(L, L[-1] + np.linalg.norm(P[-1] - P[-2], axis=1).mean()); m += 1
    if closed_j:
        W = np.append(W, W[-1] + np.linalg.norm(P[:, 0] - P[:, -1], axis=1).mean()); P = np.concatenate([P, P[:, :1]], 1); N = np.concatenate([N, N[:, :1]], 1); k += 1
    uv = np.stack(np.meshgrid(L * us, W * vs, indexing="ij"), -1)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(k - 1), indexing="ij"); a = (i * k + j).ravel()
    f = np.vstack([np.stack([a, a + k, a + k + 1], 1), np.stack([a, a + k + 1, a + 1], 1)])
    if flip:
        f = f[:, ::-1]
    v = P.reshape(-1, 3); ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return Geo(v, N.reshape(-1, 3), uv, f[ar > 1e-11])


def rbox(size, r=0.01, c=(0, 0, 0), M=None, faces="xXyYzZ", seg=1):
    """Box with one-segment rounded edges and blended normals.  `faces` lists the sides to keep (capital = positive side)."""
    h = np.asarray(size, float) / 2; r = min(r, *(h * 0.98)); out = []
    off = 0.0
    for ch in faces:
        k = "xyz".index(ch.lower()); sg = 1 if ch.isupper() else -1; a, b = [(1, 2), (2, 0), (0, 1)][k]
        ga = np.array([-h[a], -h[a] + r, h[a] - r, h[a]]) if seg else np.array([-h[a], h[a]])
        gb = np.array([-h[b], -h[b] + r, h[b] - r, h[b]]) if seg else np.array([-h[b], h[b]])
        A, B = np.meshgrid(ga, gb, indexing="ij"); p = np.zeros(A.shape + (3,)); p[..., a] = A; p[..., b] = B; p[..., k] = sg * h[k]
        q = np.clip(p, -(h - r), h - r); n = nrm(p - q); v = q + n * r
        if not seg:
            n = np.zeros_like(p); n[..., k] = sg; v = p
        g = surf(v, flip=sg < 0, N=n)
        g.uv = np.stack([(A + h[a]).ravel() + off, (B + h[b]).ravel()], 1); off += 2 * h[a] + 0.006; out.append(g)
    g = Geo.cat(out)
    g = g.move(c) if M is None else g.xf(M).move(c)
    return g


def tube(P, r, seg=8, closed=False, cap=True, us=1.0):
    """Round bar along a 3D path with a rotation-minimising frame."""
    P = np.asarray(P, float); T = frames(P, Z if abs(nrm(P[1] - P[0])[2]) < 0.9 else X, closed)[0]
    ref = Z if abs(T[0][2]) < 0.9 else X; n = nrm(ref - (ref @ T[0]) * T[0]); Ns = [n]
    for i in range(1, len(P)):
        n = nrm(n - (n @ T[i]) * T[i]); Ns.append(n)
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)[::1]; rr = np.broadcast_to(np.asarray(r, float), (len(P),))
    pr = np.stack([np.cos(th), np.sin(th)], 1)[::-1]
    return sweep(P, np.array(Ns), pr, closed, cap, 90, rr, True, us)


def ellipsoid(c, r, nu=10, nv=8, M=None):
    a = np.linspace(0, 2 * math.pi, nu + 1); b = np.linspace(-math.pi / 2, math.pi / 2, nv + 1); r = np.asarray(r, float)
    d = np.stack([np.cos(a)[:, None] * np.cos(b)[None], np.sin(a)[:, None] * np.cos(b)[None], np.repeat(np.sin(b)[None], nu + 1, 0)], -1)
    g = surf(d * r, N=nrm(d / r)); g.uv = np.stack([np.repeat(a[:, None] * r[:2].mean(), nv + 1, 1), np.repeat((b[None] + 1.6) * r[2], nu + 1, 0)], -1).reshape(-1, 2)
    return g.move(c) if M is None else g.xf(M).move(c)


def iso(fn, lo, hi, res, target, sharp=None):
    """Mesh an SDF by marching cubes, thin it out, and put exact SDF normals back on."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); n = np.ceil((hi - lo) / res).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * res for i in range(3)], indexing="ij"), -1)
    d = np.concatenate([fn(c) for c in np.array_split(g.reshape(-1, 3), max(1, g.size // 900000))]).reshape(n)
    v, f, _, _ = marching_cubes(d, 0, spacing=(res,) * 3); v += lo
    F = Field(fn)
    o = mesh_from_arrays("iso_tmp", v, f)
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = min(1, target / len(f)); m.use_collapse_triangulate = True; apply_mods(o)
    v = verts_of(o).astype(float); o.data.calc_loop_triangles(); f = np.empty(len(o.data.loop_triangles) * 3, np.int32); o.data.loop_triangles.foreach_get("vertices", f)
    f = f.reshape(-1, 3); me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    N = F.normal(v); v = v - N * F(v)[:, None] * 0.8; N = F.normal(v)
    fn_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fn_ * N[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    return Geo(v, N, v[:, [1, 2]], f)


def capsule(p, a, b, ra, rb=None):
    """Distance to a tapered limb (n,3) -> (n,)"""
    a, b = np.asarray(a, float), np.asarray(b, float); rb = ra if rb is None else rb
    t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) - (ra + (rb - ra) * t)


def ell(p, c, r):
    """Approximate distance to an ellipsoid."""
    q = (p - np.asarray(c, float)) / np.asarray(r, float); l = np.linalg.norm(q, axis=1)
    return (l - 1) * np.min(r) if False else l * (l - 1) / np.maximum(np.linalg.norm(q / np.asarray(r, float), axis=1), 1e-9)


def smin(ds, k):
    d = ds[0]
    for e in ds[1:]:
        h = np.clip(0.5 + 0.5 * (e - d) / k, 0, 1); d = e * (1 - h) + d * h - k * h * (1 - h)
    return d


# ------------------------------------------------------------------------------------------------ parts list
class Car:
    """Collects the pieces of one LOD.  slot = material, surf = what it is made of (drives the texture painter),
    chart = name of its place in the atlas (shared by all LODs), dens = texel density factor."""
    def __init__(s, q):
        s.q = q; s.parts = []

    def add(s, geo, slot, surf, chart, mirror=True, dens=1.0, **kw):
        if geo is None or not len(geo.f):
            return
        s.parts.append(NS(geo=geo, slot=slot, surf=surf, chart=chart, mirror=mirror, dens=dens, **kw))

    def tris(s, by="slot"):
        d = {}
        for p in s.parts:
            k = getattr(p, by); d[k] = d.get(k, 0) + len(p.geo.f) * (2 if p.mirror else 1)
        return d


# ------------------------------------------------------------------------------------------------ debugging object
def to_object(name, geos, mats, idx):
    """geos: list of Geo, idx: material index per Geo."""
    g = Geo.cat(geos)
    me = bpy.data.meshes.new(name); me.from_pydata(g.v.tolist(), [], g.f.tolist())
    mi = np.concatenate([np.full(len(x.f), i, np.int32) for x, i in zip(geos, idx) if x is not None and len(x.f)])
    me.polygons.foreach_set("material_index", mi); me.shade_smooth()
    li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", g.uv[li].astype(np.float32).ravel())
    me.normals_split_custom_set_from_vertices(g.n.tolist())
    for m in mats:
        me.materials.append(m)
    return link(bpy.data.objects.new(name, me))


def scene_mats(surfs, col):
    out = []
    for s_ in surfs:
        c = col.get(s_, dict(c=(.5, .5, .5))); c = c if isinstance(c, dict) else dict(c=c)
        m = material(s_, color=c["c"], rough=c.get("r", .5), metal=c.get("m", 0)); m.diffuse_color = (*srgb(np.array(c["c"])), 1)
        if c.get("a"):
            b = [k for k in m.node_tree.nodes if k.type == "BSDF_PRINCIPLED"][0]; b.inputs["Alpha"].default_value = c["a"]
        if c.get("coat"):
            b = [k for k in m.node_tree.nodes if k.type == "BSDF_PRINCIPLED"][0]; b.inputs["Coat Weight"].default_value = c["coat"]
        out.append(m)
    return out


def car_object(car, name, col, only=None):
    """Untextured object for shape checks, one flat material per surf."""
    names = {}; geos = []; idx = []
    for p in car.parts:
        if only and p.surf not in only and p.chart not in only:
            continue
        i = names.setdefault(p.surf, len(names))
        for g in [p.geo] + ([p.geo.mirror()] if p.mirror else []):
            geos.append(g); idx.append(i)
    return to_object(name, geos, scene_mats(names, col), idx)


def shot(path, cams, res=(960, 540), cols=1, engine="wb", samples=16, wire=None):
    """cams: list of (target, distance, azimuth, elevation, lens).  engine: wb | cy | ee"""
    s = bpy.context.scene; t = time.time()
    if engine == "wb":
        s.render.engine = "BLENDER_WORKBENCH"; d = s.display.shading; d.light = "STUDIO"; d.color_type = "MATERIAL"; d.show_cavity = True
        d.cavity_type = "WORLD"; d.show_specular_highlight = True; d.show_backface_culling = True; s.view_settings.view_transform = "Standard"
        s.view_settings.look = "None"
    elif engine == "ee":
        s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = samples
    else:
        s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.max_bounces = 6; s.cycles.use_adaptive_sampling = True
        s.cycles.transparent_max_bounces = 12
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.image_settings.file_format = "PNG"
    ims = []
    for i, (tg, dist, az, el, lens) in enumerate(cams):
        camera_to(tg, dist, az, el, lens); p = os.path.join(WORK, f"_s_{os.getpid()}_{i}.png"); s.render.filepath = p
        bpy.ops.render.render(write_still=True); ims.append(Image.open(p).convert("RGB")); os.remove(p)
    rows = math.ceil(len(ims) / cols); sh = Image.new("RGB", (cols * res[0], rows * res[1]))
    for i, im in enumerate(ims):
        sh.paste(im, ((i % cols) * res[0], (i // cols) * res[1]))
    sh.save(path); log("shot", path, round(time.time() - t, 1), "s")
    return path


def wire_of(o, th=.0016):
    o2 = duplicate(o, "wire"); m = o2.modifiers.new("w", "WIREFRAME"); m.thickness = th; m.use_even_offset = False; apply_mods(o2)
    m = material("wire", color=(.02, .02, .02)); m.diffuse_color = (0, 0, 0, 1)
    return set_material(o2, m)


def zebra_world(k=14.0):
    """Striped light tunnel for judging highlight flow.  Stripes run along the car, as in a surfacing studio."""
    s = bpy.context.scene; w = s.world or bpy.data.worlds.new("World"); s.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear(); N = nt.nodes.new
    o, bg, tc, sep = N("ShaderNodeOutputWorld"), N("ShaderNodeBackground"), N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
    at, mu, si, gt = N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath")
    at.operation = "ARCTAN2"; mu.operation = "MULTIPLY"; si.operation = "SINE"; gt.operation = "GREATER_THAN"; mu.inputs[1].default_value = k; gt.inputs[1].default_value = 0.0
    L = nt.links.new; L(tc.outputs["Generated"], sep.inputs[0]); L(sep.outputs["Z"], at.inputs[0]); L(sep.outputs["X"], at.inputs[1])
    L(at.outputs[0], mu.inputs[0]); L(mu.outputs[0], si.inputs[0]); L(si.outputs[0], gt.inputs[0]); L(gt.outputs[0], bg.inputs[0]); L(bg.outputs[0], o.inputs[0])

