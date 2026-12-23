"""Mesh and atlas toolkit of ufo.py and event.py.

A model is a list of patches (grids, boxes, tubes, flat outlines) in the glTF frame (x left, y up, z front).  Every patch lies on a chart,
a piece of surface measured in metres with a paint name.  Charts are packed into an atlas, painted one by one in metres (Ctx), and
get their occlusion from a Cycles bake of the finished models.  Copies of a patch and all its detail levels share one chart.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import *                      # noise, MB, normals, cavity, light, shot
import rider_tex as X
from scipy.interpolate import RegularGridInterpolator

A3 = lambda *v: np.array(v, float)
TAU = 2 * np.pi


def unit(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def turn_y(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])          # +z towards +x for a > 0
def turn_x(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def turn_z(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


MIRROR = np.diag([-1.0, 1, 1])


def curve(pts, n):
    """Smooth line (Catmull-Rom) through the points, n samples evenly along its length."""
    p = np.asarray(pts, float); q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]; a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    o = np.vstack(out + [p[-1:]]); s = perimeter(o, False); return np.stack([np.interp(np.linspace(0, s[-1], n), s, o[:, k]) for k in range(o.shape[1])], 1)


def patch_normals(P):
    du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); return unit(np.cross(du, dv))


class Chart:
    def __init__(c, key, kind, sheet, st, P, N, tris, uv, dens, kw):
        c.key, c.kind, c.sheet, c.dens, c.kw = key, kind, sheet, dens, kw; c.st = np.asarray(st, float); c.P, c.N, c.tris, c.uv = P, N, np.asarray(tris), uv
        c.lo = c.st.min(0); c.size = c.st.max(0) - c.lo; c.lookup = None


class Kit:
    """k.obj(name) starts a model; patches go to the current one.  k.sheet is the atlas new charts belong to."""

    def __init__(k): k.charts, k.models, k.now, k.sheet, k.part = {}, {}, None, "kit", 0; k.M, k.t, k.tag, k.ground = np.eye(3), np.zeros(3), 0.0, set(); k.crease = {}

    def obj(k, name, crease=42, ground=False):
        k.now = k.models.setdefault(name, []); k.M, k.t, k.tag = np.eye(3), np.zeros(3), 0.0; k.crease[name] = crease
        if ground: k.ground.add(name)

    def next(k): k.part += 1

    def emit(k, V, F, st, key, mat=None, fresh=False, tag=None):
        """st: per vertex, metres on the chart (or finished uv when the chart is None).  tag: flutter weight per vertex."""
        V = np.asarray(V, float).reshape(-1, 3) @ np.asarray(k.M).T + k.t; F = [list(map(int, f)) for f in F]
        if np.linalg.det(k.M) < 0: F = [f[::-1] for f in F]
        k.now.append(dict(v=V, f=F, st=np.asarray(st, float).reshape(-1, 2), key=key, mat=mat or (k.charts[key].sheet if key else "glow"), part=k.part, fresh=fresh, tag=np.broadcast_to(k.tag if tag is None else tag, len(V)).astype(float)))

    def chart(k, key, kind, st, P, tris, uv=None, dens=1.0, N=None, **kw):
        if key in k.charts: return False
        P = np.asarray(P, float).reshape(-1, 3)
        if N is None:
            g = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]); N = np.zeros_like(P)
            for i in range(3): np.add.at(N, tris[:, i], g)
            N = unit(N)
        k.charts[key] = Chart(key, kind, k.sheet, st, P, N, tris, np.zeros((len(P), 2)) if uv is None else uv, dens, kw); return True

    def grid(k, P, key, kind="", U=None, V=None, st=None, out=None, dens=1.0, close=False, tag=None, uv=None, copies=(None,), flat=False, one=False, **kw):
        """P (rows, columns, 3): the surface looks along d/dcolumn x d/drow.  out: a direction or, with a 4th number, a point to look away from;
        the grid is turned round when it looks the wrong way.  U, V: parameters 0..1 of columns and rows for models that share the chart.
        st: own metres (rows, columns, 2).  flat: chart = projection on the plane of the patch.  uv: goes straight to the glow picture."""
        P = np.asarray(P, float); nv, nu = P.shape[:2]; U = np.linspace(0, 1, nu) if U is None else np.asarray(U, float); V = np.linspace(0, 1, nv) if V is None else np.asarray(V, float)
        if out is not None:
            n = np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]); c = (P[1:, 1:] + P[:-1, :-1]) / 2; o = np.asarray(out, float); d = (c - o[:3]) if len(o) == 4 else o
            if (n * d).sum() < 0:
                P, U = P[:, ::-1], U[::-1]; tag = None if tag is None else np.asarray(tag)[:, ::-1]; st = None if st is None else np.asarray(st)[:, ::-1] * (-1, 1); uv = None if uv is None else np.asarray(uv)[:, ::-1]
        i = np.arange(nv * nu).reshape(nv, nu); Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); fresh = False
        if uv is None and key not in k.charts:
            if st is None and flat:
                n = unit(patch_normals(P).reshape(-1, 3).sum(0)); a = P[0, -1] - P[0, 0]; a = a if np.linalg.norm(a) > 1e-6 else P[-1, -1] - P[-1, 0]; a = unit(a - n * (a @ n)); b = np.cross(n, a); st = np.stack([P @ a, P @ b], -1)
            elif st is None:
                s = np.concatenate([np.zeros((nv, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)], 1); s -= s[:, -1:] / 2; t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=-1).mean(1))]); st = np.stack([s, np.broadcast_to(t[:, None], s.shape)], -1)
            tr = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); uu, vv = np.meshgrid(U, V); fresh = k.chart(key, kind, np.asarray(st).reshape(-1, 2), P, tr, np.stack([uu, vv], -1).reshape(-1, 2), dens, patch_normals(P).reshape(-1, 3), **kw)
            c = k.charts[key]; o = 1 if U[-1] >= U[0] else -1; c.lookup = RegularGridInterpolator((V, U[::o]), np.asarray(st, float)[:, ::o], bounds_error=False, fill_value=None)
        if uv is None: uu, vv = np.meshgrid(U, V); q = k.charts[key].lookup(np.stack([vv, uu], -1).reshape(-1, 2))
        else: q = np.asarray(uv, float).reshape(-1, 2)
        k.next(); tg = None if tag is None else np.asarray(tag).ravel(); k0, t0 = k.M, k.t
        for m in copies:
            if m is not None: R, t = m if isinstance(m, tuple) else (m, np.zeros(3)); k.M, k.t = k0 @ R, k0 @ np.asarray(t, float) + t0
            if not one: k.next()
            k.emit(P, Q, q, key if uv is None else None, fresh=fresh, tag=tg); fresh = False
        k.M, k.t = k0, t0

    def stock(k, key, kind, L, W, dens=1.0, **kw):
        """Bare strip of material, L x W metres, for bars and tubes that need no chart of their own."""
        k.chart(key, kind, [(0, 0), (L, 0), (L, W), (0, W)], [(0, 0, 0), (L, 0, 0), (L, W, 0), (0, W, 0)], np.array([[0, 1, 2], [0, 2, 3]]), np.array([(0, 0), (1, 0), (1, 1), (0, 1.0)]), dens, **kw)

    def tube(k, pts, r, n, key, kind="", caps=False, off=0.0, closed=False, dens=1.0, copies=(None,), phase=0.0, one=False, **kw):
        """Round bar along a line; r may vary.  key names a stock strip, or a new chart is made."""
        p = np.asarray(pts, float); m = len(p); r = np.broadcast_to(r, m).astype(float); t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0); t = unit(t); a = A3(0.3, 0.1, 1.0) if abs(t[0, 2]) < .9 else A3(1.0, .2, 0); rings = []
        for i in range(m): a = unit(a - t[i] * (a @ t[i])); b = np.cross(t[i], a); an = np.arange(n + 1) / n * TAU + phase; rings.append(p[i] + r[i] * (np.cos(an)[:, None] * a - np.sin(an)[:, None] * b))
        if closed: rings.append(rings[0]); p = np.vstack([p, p[:1]]); t = np.vstack([t, t[:1]]); m += 1
        P = np.array(rings).transpose(1, 0, 2); s = perimeter(p, False)                                             # rows around, columns along
        if key not in k.charts or k.charts[key].lookup is not None: k.grid(P, key, kind, dens=dens, copies=copies, one=one, **kw); return
        L, W = k.charts[key].size; sc = min(1.0, (L - off) / max(s[-1], 1e-6)); st = np.stack(np.meshgrid(off + s * sc, np.linspace(0, 1, n + 1) * W), -1); i = np.arange((n + 1) * m).reshape(n + 1, m); Q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); k0, t0 = k.M, k.t
        for cp in copies:
            if cp is not None: R, tt = cp if isinstance(cp, tuple) else (cp, np.zeros(3)); k.M, k.t = k0 @ R, k0 @ np.asarray(tt, float) + t0
            k.next(); k.emit(P, Q, st, key)
            if caps:
                for e, sg in ((0, -1), (m - 1, 1)): cc = P[:n, e]; f = list(range(n)); f = f if newell(cc) @ (t[e] * sg) > 0 else f[::-1]; k.emit(cc, [f], np.stack([min(off, L - W) + W * (.5 + .4 * np.cos(np.arange(n) / n * TAU)), W * (.5 + .4 * np.sin(np.arange(n) / n * TAU))], 1), key)
        k.M, k.t = k0, t0

    def lathe(k, prof, n, key, kind="", a0=0.0, a1=TAU, up=True, **kw):
        """Profile [(radius, y)] turned about Y from angle a0 to a1 (0 = +z, growing to +x).  Looks outwards for a profile that runs upwards."""
        a = np.linspace(a0, a1, n + 1); q = np.asarray(prof, float); P = np.stack([q[:, :1] * np.sin(a), np.repeat(q[:, 1:2], n + 1, 1), q[:, :1] * np.cos(a)], -1); P = P if up else P[::-1]
        if not up and kw.get("V") is not None: kw["V"] = 1 - np.asarray(kw["V"])[::-1]
        k.grid(P, key, kind, **kw)

    def poly(k, pts, key, kind="", out=(0, 0, 1), holes=(), dens=1.0, st=None, **kw):
        """Flat outline with holes."""
        p = np.asarray(pts, float); n = unit(out); a = unit(np.cross((0, 1, 0), n)) if abs(n[1]) < .9 else A3(1, 0, 0); a = unit(a - n * (a @ n)); b = np.cross(n, a); o = p[0]; f = lambda q: np.stack([(np.asarray(q, float) - o) @ a, (np.asarray(q, float) - o) @ b], -1); V, T = tessellate(f(p), [f(h) for h in holes]); T = np.array(T); P = o + V[:, :1] * a + V[:, 1:] * b
        s = V if st is None else st(P); fresh = k.chart(key, kind, s, P, T, None, dens, **kw); k.next(); k.emit(P, T, s, key, fresh=fresh)

    def box(k, c, size, key, kind="", bev=0.0, sides="xXyYzZ", mode="pairs", dens=1.0, copies=(None,), rot=None, taper=None, **kw):
        """Chamfered box.  mode: 'pairs' opposite sides share a chart, 'each' six charts, 'one' all sides cut from one strip of material (or a stock)."""
        s = np.asarray(size, float) / 2; c = np.asarray(c, float); R = np.eye(3) if rot is None else np.asarray(rot); ax = {"X": ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "x": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), "Y": ((0, 1, 0), (1, 0, 0), (0, 0, -1)), "y": ((0, -1, 0), (1, 0, 0), (0, 0, 1)), "Z": ((0, 0, 1), (1, 0, 0), (0, 1, 0)), "z": ((0, 0, -1), (-1, 0, 0), (0, 1, 0))}
        V, F, T, K_ = [], [], [], []; cor = {}; k0, t0 = k.M, k.t; fr = []
        def warp(q): return c + R @ (q if taper is None else taper(q))
        for name in "XxYyZz":
            n, u, v = (np.array(q, float) for q in ax[name]); hu, hv, hn = abs(u @ s), abs(v @ s), abs(n @ s); f = {"pairs": name.upper() if name not in "yY" else name, "each": name, "one": ""}[mode]; kk = f"{key}.{f}" if f else key; P = [warp(n * hn + u * a * (hu - bev) + v * b * (hv - bev)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; on = name in sides
            if on and mode != "one": fr.append(k.chart(kk, kind, [(-hu, -hv), (hu, -hv), (hu, hv), (-hu, hv)], P, np.array([[0, 1, 2], [0, 2, 3]]), np.array([(0, 0), (1, 0), (1, 1), (0, 1.0)]), dens * kw.get("side_dens", {}).get(name, 1), side=name, **{a: b for a, b in kw.items() if a != "side_dens"}))
            elif on and kk not in k.charts: d = sorted(size); k.stock(kk, kind, d[2], d[1], dens, **kw); fr.append(True)
            else: fr.append(False)
            if on:
                ch = k.charts[kk]; swap = mode == "one" and hv > hu; q0 = np.array([(-hu + bev, -hv + bev), (hu - bev, -hv + bev), (hu - bev, hv - bev), (-hu + bev, hv - bev)])
                if mode == "one": q0 = (q0[:, ::-1] * (1, -1) if swap else q0); hs = np.array((hv, hu) if swap else (hu, hv)); q0 = (q0 + hs) * np.minimum(1, ch.size / np.maximum(2 * hs, 1e-9))
            else: q0 = np.zeros((4, 2))
            ids = []
            for j, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))): ids.append(len(V)); V.append(P[j]); cor.setdefault(tuple(np.sign(np.round(n * hn + u * a * hu + v * b * hv, 9)).astype(int)), {})[name] = (len(V) - 1, q0[j], kk)
            if on: F.append(ids); T.append(q0); K_.append((kk, fr[-1]))
        if bev > 0:
            sg = list(cor)
            for i in range(8):
                for j in range(i + 1, 8):
                    if sum(a != b for a, b in zip(sg[i], sg[j])) != 1: continue
                    a, b = [f for f in cor[sg[i]] if f in cor[sg[j]]]
                    if a not in sides: a, b = b, a
                    if a not in sides: continue
                    q = [cor[sg[i]][a], cor[sg[j]][a], cor[sg[j]][b], cor[sg[i]][b]]; e = q[1][1] - q[0][1]; o = unit(np.array([e[1], -e[0]])) * bev * .8; mid = np.mean([cor[z][a][1] for z in sg if a in cor[z]], 0); o = o if (q[0][1] - mid) @ o > 0 else -o; F.append([z[0] for z in q]); T.append(np.array([q[0][1], q[1][1], q[1][1] + o, q[0][1] + o])); K_.append((q[0][2], False))
                f = [z for n_, z in cor[sg[i]].items() if n_ in sides]
                if f: z = list(cor[sg[i]].values()); F.append([w[0] for w in z]); t = f[0][1]; T.append(np.array([t, t + (bev * .5, 0), t + (0, bev * .5)])); K_.append((f[0][2], False))
        V = np.array(V); ctr = V.mean(0)
        for cp in copies:
            if cp is not None: Rr, tt = cp if isinstance(cp, tuple) else (cp, np.zeros(3)); k.M, k.t = k0 @ Rr, k0 @ np.asarray(tt, float) + t0
            k.next()
            for f, t, (kk, new) in zip(F, T, K_):
                p = V[f]
                if newell(p) @ (p.mean(0) - ctr) < 0: f = f[::-1]; t = t[::-1]; p = V[f]
                k.emit(p, [list(range(len(f)))], t, kk, fresh=new and cp is copies[0])
        k.M, k.t = k0, t0

    # ------------------------------------------------------------------------------------------------ atlas
    def pack(k, sheet, size, pad=4, limit=None):
        """Finds the largest scale at which every chart of the sheet fits, tallest first on a skyline."""
        ch = [c for c in k.charts.values() if c.sheet == sheet]; dims = np.array([np.maximum(c.size, .004) * c.dens for c in ch]); turn = dims[:, 1] > dims[:, 0]; d = np.where(turn[:, None], dims[:, ::-1], dims); order = np.lexsort((-d[:, 0], -d[:, 1]))
        W, H = (size, size) if np.isscalar(size) else size
        def fit(sc):
            sky = [(0, 0, W)]; at = {}
            for i in order:
                w, h = int(math.ceil(d[i, 0] * sc)) + 2 * pad, int(math.ceil(d[i, 1] * sc)) + 2 * pad; best = None
                for j in range(len(sky)):
                    x = sky[j][0]
                    if x + w > W: break
                    y = 0; m = j
                    while m < len(sky) and sky[m][0] < x + w: y = max(y, sky[m][1]); m += 1
                    if y + h <= H and (best is None or (y, x) < best): best = (y, x)
                if best is None: return None
                y, x = best; at[i] = (x, y, w, h); new = []
                for a, b, c in sky:
                    if a < x: new.append((a, b, min(c, x - a)))
                    if a + c > x + w: e = max(a, x + w); new.append((e, b, a + c - e))
                sky = sorted(new + [(x, y + h, w)])
            return at
        lo, hi = 1.0, limit or 4000.0
        for _ in range(26):
            m = math.sqrt(lo * hi); r = fit(m)
            if r: lo, best = m, r
            else: hi = m
        for i, c in enumerate(ch): c.rect, c.rot, c.ppm, c.pad = best[i], bool(turn[i]), lo * c.dens, pad
        log(f"{sheet}: {len(ch)} charts, {lo:.0f} px/m, filled {sum(r[2] * r[3] for r in best.values()) / W / H:.0%}"); k.dim = getattr(k, "dim", {}); k.dim[sheet] = (W, H)

    def uv_of(k, key, st):
        c = k.charts[key]; q = (np.asarray(st) - c.lo) * c.ppm + c.pad; x, y, w, h = c.rect; W, H = k.dim[c.sheet]
        px, py = (x + w - q[:, 1], y + h - q[:, 0]) if c.rot else (x + q[:, 0], y + h - q[:, 1]); return np.stack([px / W, 1 - py / H], 1)

    def paint(k, sheet, paints, seed=1, base_ao=None):
        W, H = k.dim[sheet]; z = lambda *s, v=0.0: np.full((H, W) + s, v, F32); out = dict(col=z(3, v=.4), n=np.dstack([z(v=0), z(v=0), z(v=1)]), ao=z(v=1), r=z(v=.6), m=z(), a=z()); mask = np.zeros((H, W), bool)
        for i, c in enumerate(c for c in k.charts.values() if c.sheet == sheet):
            x = Ctx(c, seed * 1000 + i * 7); paints[c.kind](x); g = x.finish(); L = lambda q: np.rot90(q) if c.rot else q; gx, gy, w, h = c.rect; sl = (slice(gy, gy + h), slice(gx, gx + w)); hp = L(g["h"]) * c.ppm; mk = L(x.mask)
            out["col"][sl], out["n"][sl], out["r"][sl], out["m"][sl], out["a"][sl] = L(g["col"]), normal_from_height(hp, 1.0, wrap=False), L(g["r"]), L(g["m"]), L(g["a"]); out["ao"][sl] = L(g["ao"]) * cavity(hp); mask[sl] = mk
        if base_ao is not None: out["ao"] = np.clip(out["ao"] * base_ao, 0, 1)
        out["mask"] = mask; return out

    def save(k, name, g, alpha=False, q=(88, 86, 82)):
        base = g["col"] if not alpha else np.dstack([g["col"], g["a"]]); p = [cache_(f"{name}_{e}") for e in ("a.webp", "n.jpg", "o.jpg")]; save_img(p[0], base, q[0]); save_normal(p[1], g["n"], q[1]); save_img(p[2], np.dstack([g["ao"], g["r"], g["m"]]), q[2]); log(name, *(f"{os.path.getsize(x) / 1024:.0f} KB" for x in p)); return p

    # ------------------------------------------------------------------------------------------------ objects
    def build(k, name, mats, recs=None, colour=False):
        mb = MB(); slots = []; vs = []
        for r in recs if recs is not None else k.models[name]:
            uv = r["st"] if r["key"] is None else k.uv_of(r["key"], r["st"]); mb.part = r["part"]; m = r["mat"]
            if m not in slots: slots.append(m)
            tg = np.round(r["tag"] * 1000).astype(int); b = mb.n; mb.add(r["v"], r["f"], uv, slots.index(m)); mb.tag[-1] = tg.astype(np.int32)
        o = mb.to_object(name, [mats[s] for s in slots], crease=k.crease.get(name, 42))
        if colour: w = mb.tags() / 1000.0; set_colors_from_vertex(o.data, np.stack([w, w, w * 0 + 1, w * 0 + 1], 1))
        return o

    def bake_ao(k, sheet, names, size=1024, dist=2.5, samples=32, strength=1.0):
        """Occlusion of the first copy of every chart, with everything else of its model around it."""
        m = material("ao_tmp"); mats = {s: m for s in ("kit", "cloth", "glow", "banner", sheet)}; low = []
        for i, n in enumerate(names):
            new = [r for r in k.models[n] if r["fresh"] and r["key"] and k.charts[r["key"]].sheet == sheet]; rest = [r for r in k.models[n] if not (r["fresh"] and r["key"] and k.charts[r["key"]].sheet == sheet) and r["mat"] != "glow"]
            for g, tag in ((new, "new"), (rest, "rest")):
                if g:
                    k.crease[f"{n}~{tag}"] = 42; o = k.build(f"{n}~{tag}", mats, g); o.location = ((i % 6) * 90, (i // 6) * 90, 0)
                    if tag == "new": low.append(o)
            if n in k.ground: bpy.ops.mesh.primitive_plane_add(size=40, location=((i % 6) * 90, (i // 6) * 90, -.003))
        o = join(low, "ao_low"); s = bpy.context.scene; s.world.light_settings.distance = dist; a = bake(o, None, size, "AO", samples=samples, margin=6)[..., 0]; W, H = k.dim[sheet]
        a = ndi.gaussian_filter(a, .7); a = np.asarray(Image.fromarray(a).resize((W, H), Image.BICUBIC)); return np.clip(1 - (1 - a) * strength, .08, 1)


def cache_(n): d = os.path.join(WORK, "show"); os.makedirs(d, exist_ok=True); return os.path.join(d, n)


class Ctx:
    """One chart as a picture: fields are (H, W) arrays.  s, t metres from the lower left corner, u, v grid parameters, p position, n normal,
    e metres from the edge of the chart.  Paints change col (sRGB), r, m, h (metres), a (tint mask), ao."""

    def __init__(x, c, seed):
        W, H = (c.rect[3], c.rect[2]) if c.rot else (c.rect[2], c.rect[3]); x.c, x.kw, x.seed, x.ppm, x.W, x.H = c, c.kw, seed, c.ppm, W, H; q = (c.st - c.lo) * c.ppm + c.pad; uv = np.stack([q[:, 0] / W, q[:, 1] / H], 1)
        ras = X.Raster(uv[c.tris], (H, W), grow=.9); x.mask = ras.mask; _, (iy, ix) = ndi.distance_transform_edt(~x.mask, return_indices=True); f = lambda a: ras(np.asarray(a, np.float64)[c.tris])[iy, ix]
        x.p, x.n = f(c.P), f(c.N); g = f(c.uv); x.u, x.v = g[..., 0], g[..., 1]; yy, xx = np.mgrid[0:H, 0:W]; x.s, x.t = (xx + .5 - c.pad) / c.ppm, (H - yy - .5 - c.pad) / c.ppm; x.S, x.T = c.size; full = np.pad(x.mask, 1); x.e = (ndi.distance_transform_edt(full)[1:-1, 1:-1] / c.ppm).astype(F32)
        z = np.zeros((H, W), F32); x.col = np.full((H, W, 3), .5, F32); x.r, x.m, x.h, x.a, x.ao = z + .6, z.copy(), z.copy(), z.copy(), z + 1

    def noise(x, scale, seed=0, octaves=3, sx=1.0, sy=1.0, warp=None):
        """Noise with features of `scale` metres, stretched by sx, sy, about -1..1."""
        w, h = x.W / x.ppm / scale / sx, x.H / x.ppm / scale / sy; n = max(1, octaves); o = np.zeros((x.H, x.W), F32); a, tot = 1.0, 0.0
        for i in range(n):
            f = 2 ** i
            if x.ppm * scale * min(sx, sy) / f < 1.6 and i: break
            o += a * gn(x.H, x.W, max(1, w * f), max(1, h * f), x.seed + seed * 131 + i * 17); tot += a; a *= .5
        return o / tot * 1.4

    def mix(x, col, k): x.col[:] = mixc(x.col, np.asarray(col, F32), np.clip(k, 0, 1).astype(F32))

    def fill(x, col, rough, metal=0.0): x.col[:] = np.asarray(col, F32); x.r[:] = rough; x.m[:] = metal

    def groove(x, d, w, depth):
        """Cut of half width w along the line d = 0 (metres).  Returns its mask."""
        w = max(w, .75 / x.ppm); k = sstep(w, w * .35, np.abs(d)); x.h -= k * depth; return k

    def bump(x, d, w, height): k = sstep(w, -w, d); x.h += k * height; return k                         # plateau inside d < 0 with a soft edge w

    def dots(x, a, b, pitch, r, height):
        """Rivets every `pitch` metres along a, in the row b = 0."""
        r = max(r, 1.0 / x.ppm); q = np.hypot((a / pitch - np.round(a / pitch)) * pitch, b); k = sstep(r * 1.25, r * .4, q); x.h += k * height; return k

    def stamp(x, pic, cov, s0, t0, w, col=None, k=1.0, flip=False):
        """Lays a picture (cov = coverage 0..1, pic its colour) with its lower left corner at (s0, t0), w metres wide."""
        H, W = cov.shape; f = W / w; a = (x.s - s0) * f; b = H - (x.t - t0) * f; a = W - a if flip else a; sm = max(0.0, .35 * f / x.ppm); g = cov if sm < .6 else ndi.gaussian_filter(cov, sm); m = X.sample_image(np.pad(g, 2), a + 1.5, b + 1.5) * k; x.mix(pic if col is None and np.ndim(pic) == 1 else (np.asarray(col, F32) if col is not None else X.sample_image(np.asarray(pic, F32), a - .5, b - .5)), m); return m

    def finish(x): return dict(col=np.clip(x.col, .02, .96), r=np.clip(x.r, .05, 1), m=np.clip(x.m, 0, 1), h=x.h, a=np.clip(x.a, 0, 1), ao=np.clip(x.ao, .05, 1))


def panels(x, su, sv, seed, least, chance=1.0, coords=None):
    """Splits the chart into plates by random cuts.  Returns (distance to the nearest joint, plate number, plate centre distances a, b, half sizes)."""
    U, V = coords if coords is not None else (x.s, x.t); g = np.random.default_rng(seed); u0, u1, v0, v1 = float(U.min()), float(U.max()), float(V.min()), float(V.max()); d = np.full(U.shape, 9.0, F32); ID = np.zeros(U.shape, np.int32); A_ = np.zeros(U.shape, F32); B_, HA, HB = A_.copy(), A_.copy(), A_.copy(); n = [0]
    def rec(a0, a1, b0, b1, m):
        w, h = a1 - a0, b1 - b0; lw, lh = w / su, h / sv
        if (lw > 1 or lh > 1) and max(w, h) > least * 2 and (g.random() < chance or max(lw, lh) > 2):
            f = g.uniform(.34, .66)
            if lw > lh: c = a0 + w * f; k = U < c; rec(a0, c, b0, b1, m & k); rec(c, a1, b0, b1, m & ~k)
            else: c = b0 + h * f; k = V < c; rec(a0, a1, b0, c, m & k); rec(a0, a1, c, b1, m & ~k)
            return
        n[0] += 1; a, b = np.abs(U[m] - (a0 + a1) / 2), np.abs(V[m] - (b0 + b1) / 2); d[m] = np.minimum(w / 2 - a, h / 2 - b); ID[m] = n[0]; A_[m], B_[m] = U[m] - (a0 + a1) / 2, V[m] - (b0 + b1) / 2; HA[m], HB[m] = w / 2, h / 2
    rec(u0, u1, v0, v1, np.ones(U.shape, bool)); return d, ID, A_, B_, HA, HB


def pick(ID, seed, lo=0.0, hi=1.0): return np.random.default_rng(seed).uniform(lo, hi, ID.max() + 2).astype(F32)[ID]


def glow_material(name, path, strength):
    m = material(name, base=path, shader="glow", rough=1.0, extra={"dk_glow": float(strength)}); return m


def lit(strength=4.0):
    """Glow materials shine in previews."""
    for m in bpy.data.materials:
        if m.get("dk_shader") == "glow":
            b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); t = next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"); m.node_tree.links.new(t.outputs["Color"], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = strength


def contact(paths, out, cols, width=1000):
    im = [Image.open(p).convert("RGB") for p in paths]; w = width // cols; im = [i.resize((w, round(i.height * w / i.width)), Image.LANCZOS) for i in im]; rows = [im[i:i + cols] for i in range(0, len(im), cols)]; h = [max(i.height for i in r) for r in rows]; s = Image.new("RGB", (width, sum(h)))
    for j, r in enumerate(rows):
        for i, q in enumerate(r): s.paste(q, (i * w, sum(h[:j])))
    s.save(out); return out


def empty(name, p):
    e = bpy.data.objects.new(name, None); e.location = (p[0], -p[2], p[1]); e.empty_display_size = .2; return link(e)
