"""From the draped garment to game meshes: LODs resampled in pattern space, thick openings, weights, wind mask, fabric maps."""
from __future__ import annotations
import math
import numpy as np
import numba as nb
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import rider_lib as R
import rider_tex as X
from rider_lib import Surface, log
from rider_cloth import Garment, polyline_length, resample
from rider_wear import smoothstep, SHIRT_FIT, SHIRT_OUT, shirt_pattern, JEANS_FIT, jeans_pattern, Tape


# ------------------------------------------------------------------------------------------------ atlas: pattern metres -> uv
class Atlas:
    """Panels laid on a square sheet of `size` metres. sign -1 mirrors a panel that was drawn from the inside."""

    def __init__(self, size, place):
        self.size, self.place = size, place                                    # name -> (sign, ox, oy)

    def uv(self, name, xy):
        s, ox, oy = self.place[name]; return np.stack([(np.asarray(xy)[..., 0] * s + ox) / self.size, (np.asarray(xy)[..., 1] + oy) / self.size], -1)


def pack_rows(pattern, rows, sign, size, gap=0.009):
    """rows: lists of panel names, first row at the top."""
    place = {}; y = size - gap
    for row in rows:
        x = gap; h = 0
        for p in row:
            o = pattern.outline(p) * (sign[p], 1); lo, hi = o.min(0), o.max(0); place[p] = (sign[p], x - lo[0], y - hi[1]); x += hi[0] - lo[0] + gap; h = max(h, hi[1] - lo[1])
        assert x <= size + 1e-6, f"row {row} needs {x:.3f} m, sheet is {size}"
        y -= h + gap
    assert y >= -gap, f"sheet too low by {-y:.3f}"
    return Atlas(size, place)


# ------------------------------------------------------------------------------------------------ the draped original
LAP = dict(front=0.62, back=0.40, reach=0.26)                                        # share of thigh motion at the hem of the shirt, height over which it fades


class Draped:
    """High-resolution garment with smooth fields that can be sampled at any pattern coordinate."""

    def __init__(self, who, part):
        z = R.load_npz(f"{who}_body.npz"); g = R.load_npz(f"{who}_{part}.npz"); self.body = z; self.part = part; self.who = who; names = list(z["names"])
        if part == "shirt":
            self.pattern, self.info = shirt_pattern(SHIRT_FIT[who]); self.out = SHIRT_OUT
        else:
            self.pattern, self.info = jeans_pattern(Tape(z["v0"], z["f"], z["W"], names), JEANS_FIT[who]); self.out = {p: -1 for p in self.pattern.panels}
        G = Garment(self.pattern, float(g["h"]), g["uv"], g["tri"].copy(), g["pan"], g["sv"], None); self.G = G
        if part == "jeans":
            G.tri = G.tri[:, ::-1].copy()                                        # drawn from the inside
        G.T = G.sv[G.tri]; self.e = R.edges_of(G.T); x = g["x"]
        self.x = R.smooth(x, self.e, 2, 0.5, taubin=True); self.n = R.vertex_normals(self.x, G.T)
        if part == "jeans": self.x = self._ease_knees(z, names, G)
        lap = R.smooth(self.x, self.e, 1, 1.0) - self.x; self.convex = R.smooth(-(lap * self.n).sum(1) / G.h, self.e, 3, 0.6)          # > 0 on the crest of a fold
        soft = R.smooth(self.x, self.e, 5, 0.6); self.ns = R.smooth(R.vertex_normals(soft, G.T), self.e, 4, 0.6); self.ns /= np.linalg.norm(self.ns, axis=1, keepdims=True)
        # how strongly the cloth is folded: change of the normal over about 15 mm
        d = np.linalg.norm(self.n[self.e[:, 0]] - self.n[self.e[:, 1]], axis=1) / np.maximum(np.linalg.norm(self.x[self.e[:, 0]] - self.x[self.e[:, 1]], axis=1), 1e-4)
        k = np.zeros(G.ns); np.add.at(k, self.e[:, 0], d); np.add.at(k, self.e[:, 1], d); k /= np.maximum(np.bincount(self.e.ravel(), minlength=G.ns), 1); self.curv = R.smooth(k, self.e, 3, 0.6)
        self.uvw = G.weld(G.uv); self.surface = Surface(z["v"], z["f"]); self.W = self._weights(z, names)
        if part == "jeans": self._tuck_in()

    def _ease_knees(self, z, names, G):
        """The fold in the hollow of the knee, pressed deep in the ready stance, would turn into a ledge when the leg stretches."""
        t, b, _ = Surface(z["v"], z["f"]).query(self.x); w = Surface(z["v"], z["f"]).interp(z["W"].astype(float), t, b); ix = {n: i for i, n in enumerate(names)}
        k = sum(4 * w[:, ix[f"thigh_{s}"]] * w[:, ix[f"calf_{s}"]] for s in "lr"); k = np.clip(R.smooth(np.clip(k * 1.6, 0, 1), self.e, int((0.035 / G.h) ** 2 / 2), 0.7) * 1.5, 0, 0.85)[:, None]
        return self.x * (1 - k) + R.smooth(self.x, self.e, 70, 0.6) * k

    def _weights(self, z, names):
        """Skin weights that vary along the cloth. The shirt hangs from pelvis, spine, clavicles and upper arms, no forearm ever
        pulls at it, and its skirt takes a wide, smooth share of the thighs. What would still come through is taken away below (_tuck_in)."""
        W = z["W"].astype(float).copy(); ix = {n: i for i, n in enumerate(names)}; G = self.G; y = self.uvw[:, 1]
        def give(src, dst, part=1.0):
            for a in src:
                m = W[:, ix[a]] * part; W[:, ix[a]] = W[:, ix[a]] - m; W[:, ix[dst]] += m
        on = lambda *ps: np.isin(np.arange(G.ns), np.concatenate([G.sv[G.sel(p)] for p in ps]))
        for s in "lr":
            low = [n for n in names if n.endswith("_" + s) and n.split("_")[0] in ("lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")]
            give(low, f"upperarm_{s}")
            if self.part == "jeans": give([f"foot_{s}", f"ball_{s}"], f"calf_{s}", 0.94)          # trouser legs follow the shin, not the ankle
            else: give([f"thigh_{s}", f"calf_{s}", f"foot_{s}", f"ball_{s}"], "pelvis")
        if self.part == "shirt":
            give(["head"] + [n for n in names if n.startswith("hair_")], "neck_01"); give(["neck_01"], "spine_03", 0.7)
        t, b, _ = self.surface.query(self.x); w = self.surface.interp(W, t, b); it = lambda r: int(round((r / G.h) ** 2 / 2))
        if self.part == "jeans":
            for s, o in ("lr", "rl"):                                              # below the crotch the nearest skin may belong to the other leg
                k = on(f"front_{s}", f"back_{s}") * smoothstep(0.015, -0.045, y)
                for bone in ("thigh", "calf", "foot", "ball"):
                    m = w[:, ix[f"{bone}_{o}"]] * k; w[:, ix[f"{bone}_{o}"]] -= m; w[:, ix[f"{bone}_{s}"]] += m
            for s in "lr":
                k = 0.42 * on(f"front_{s}", f"back_{s}") * smoothstep(-(self.info["ins"] - 0.10), -self.info["ins"], y); m = w[:, ix[f"calf_{s}"]] * k; w[:, ix[f"calf_{s}"]] -= m; w[:, ix[f"foot_{s}"]] += m
            w = R.smooth(w, self.e, it(0.045), 0.7); return w / w.sum(1, keepdims=True)
        arms = [ix["upperarm_l"], ix["upperarm_r"]]; body = on("front", "back"); ah = self.info["armhole"]; L = self.info["length"]
        f = body * smoothstep(-ah + 0.02, -ah - 0.05, y); m = w[:, arms].sum(1) * f; w[:, arms] *= (1 - f)[:, None]; w[:, ix["spine_02"]] += m * 0.6; w[:, ix["spine_03"]] += m * 0.4
        for s, o in ("lr", "rl"):
            k = on(f"sleeve_{s}") * smoothstep(-0.035, -0.105, y); keep = ix[f"upperarm_{s}"]; q = np.ones(len(names), bool); q[keep] = False
            m = w[:, q].sum(1) * k; w[:, q] *= (1 - k)[:, None]; w[:, keep] += m; m = w[:, ix[f"upperarm_{o}"]] * on(f"sleeve_{s}"); w[:, ix[f"upperarm_{o}"]] -= m; w[:, keep] += m
        k = body * smoothstep(-(L - 0.17), -(L - 0.03), y); hem = np.zeros(len(names)); hem[ix["pelvis"]] = 0.88; hem[ix["spine_01"]] = 0.12
        w = w * (1 - k)[:, None] + hem * k[:, None]
        # the lap: a smooth, wide field that lets the skirt of the shirt ride up on the thighs, most in front, least behind
        x = self.uvw[:, 0] / self.info["chest"]; front, back = on("front"), on("back"); amount = LAP["front"] * front + LAP["back"] * (back & ~front); amount = R.smooth(amount, self.e, it(0.12), 0.7)
        lap = amount * smoothstep(-(L - LAP["reach"]), -L, y) * body; left = smoothstep(-0.36, 0.36, x); w *= (1 - lap)[:, None]
        w[:, ix["thigh_l"]] += lap * left; w[:, ix["thigh_r"]] += lap * (1 - left)
        w = R.smooth(w, self.e, it(0.050), 0.7); return w / w.sum(1, keepdims=True)

    def cover(self, p, panels, length):
        """How deep points lie under this garment: metres of cloth between them and the opening, negative below it. Also the skin weights there."""
        sf = Surface(self.x, self.G.T); t, b, d = sf.query(p); deep = sf.interp(self.uvw[:, 1] + length, t, b)
        on = np.isin(np.arange(self.G.ns), np.concatenate([self.G.sv[self.G.sel(q)] for q in panels])); ok = sf.interp(on.astype(float), t, b) > 0.5
        o = p - sf.interp(self.x, t, b); n = sf.interp(sf.n, t, b); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        past = np.linalg.norm(o - n * (o * n).sum(1, keepdims=True), axis=1)            # how far beside the cloth: only points beyond an edge have this
        h = np.where(deep < 0.02, deep - past, deep); return np.where(ok & (d < 0.14), h, np.where(deep < 0.02, np.minimum(h, -d * 0.7), -0.2)), sf.interp(self.W, t, b)

    def _tuck_in(self):
        """Trousers under the shirt: near its hem they move exactly like the shirt above them, so the thighs cannot come through, lie close to
        the skin, and are left out altogether further up, where nobody sees them. self.hide = metres of shirt below the point."""
        S = Draped(self.who, "shirt"); h, w = S.cover(self.x, ("front", "back"), S.info["length"]); it = lambda r: int(round((r / self.G.h) ** 2 / 2))
        self.hide = R.smooth(h, self.e, it(0.012), 0.6); k = R.smooth(smoothstep(-0.20, -0.02, self.hide), self.e, it(0.015), 0.7)[:, None]
        self.W = R.smooth(self.W * (1 - k) + w * k, self.e, it(0.020), 0.7); self.W /= self.W.sum(1, keepdims=True)
        c, n, sd = self.surface.signed(self.x); k = smoothstep(-0.005, 0.05, self.hide); want = np.minimum(sd, 0.0045); self.x = self.x + n * ((want - sd) * k)[:, None]

    def fit_shoes(self, v, W):
        """The same for shoes under the trouser hem: what is covered moves with the cloth and stays inside it."""
        h, w = self.cover(v, self.pattern.panels, self.info["ins"]); k = smoothstep(-0.022, 0.012, h)[:, None]
        c, n, sd = Surface(self.x, self.G.T).signed(v); q = smoothstep(0.0, 0.012, h); v = v + n * (np.minimum(-0.007 - sd, 0) * q)[:, None]; return v, W * (1 - k) + w * k

    def fit_neck(self, v, W, names):
        """Shirt only: throat and nape under the collar move with it and stay inside it."""
        t, b, d = Surface(self.x, self.G.T).query(v); at = lambda a: np.einsum("nk,nk...->n...", b, np.asarray(a)[self.G.T[t]]); n = at(self.n); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        o = v - at(self.x); past = np.linalg.norm(o - n * (o * n).sum(1, keepdims=True), axis=1); arm = W[:, [i for i, q in enumerate(names) if "arm" in q or "hand" in q or q[:-5] in ("thumb", "index", "middle", "ring", "pinky")]].sum(1)
        near = smoothstep(0.35, 0.1, arm) * smoothstep(-0.20, -0.12, v[:, 2] - self.x[:, 2].max()); k = (near * smoothstep(0.05, 0.004, past))[:, None]
        q = near * smoothstep(0.012, 0.0, past) * (d < 0.05); sd = (o * n).sum(1); return v + n * (np.minimum(-0.006 - sd, 0) * q)[:, None], W * (1 - k) + at(self.W) * k

    def at(self, uv, pan):
        return self.G.locate(uv, pan)

    def get(self, field, loc):
        """Welded-vertex field at located pattern points."""
        return self.G.sample_attr(np.asarray(field)[self.G.sv], *loc)


# ------------------------------------------------------------------------------------------------ game meshes
OPENINGS = {
    # name: list of (panel, edge), depth of the inner lip, thickness of the edge
    "shirt": {"hem": ([("front", "hem"), ("back", "hem")], 0.105, 0.0024), "cuff_l": ([("sleeve_l", "cuff")], 0.060, 0.0022), "cuff_r": ([("sleeve_r", "cuff")], 0.060, 0.0022), "collar": ([("rib", "top")], 0.034, 0.0032)},
    "jeans": {"hem_l": ([("front_l", "hem"), ("back_l", "hem")], 0.060, 0.0030), "hem_r": ([("front_r", "hem"), ("back_r", "hem")], 0.060, 0.0030)},
}


def garment_lod(D: Draped, atlas: Atlas, h, adapt=0.45, lips=2, seed=1, wind=True):
    """Vertices, triangles and per-corner uv of one LOD. lips = number of rows in the inner face (0: none)."""
    G = D.G; ref = np.median(D.curv)
    def density(p, q):
        loc = G.locate(q, np.full(len(q), G.names.index(p))); k = D.get(D.curv, loc); return np.clip((ref / np.maximum(k, 1e-3)) ** adapt, 0.62, 1.45)
    g = D.pattern.sample(h, density, seed=seed); loc = G.locate(g.uv, g.pan); x = g.weld(D.get(D.x, loc)); n = g.weld(D.get(D.ns, loc)); n /= np.linalg.norm(n, axis=1, keepdims=True); W = g.weld(D.get(D.W, loc))
    tri = g.tri.copy()
    for ip, p in enumerate(g.names):                                               # faces look outwards
        if D.out[p] < 0:
            m = g.pan[tri[:, 0]] == ip; tri[m] = tri[m][:, ::-1]
    V = [x]; N = [n]; WW = [W]; col = [wind_mask(D, g) if wind else np.zeros(g.ns)]; dark = [np.ones(g.ns)]; F = [g.sv[tri]]; pat_uv = np.zeros((len(g.uv), 2))
    for ip, p in enumerate(g.names):
        m = g.pan == ip; pat_uv[m] = atlas.uv(p, g.uv[m])
    UV = [pat_uv[tri]]; PU = [g.uv[tri]]; PN = [g.pan[tri[:, 0]]]; off = g.ns
    if lips:
        for name, (edges, depth, thick) in OPENINGS[D.part].items():
            loop_v, loop_uv, loop_pt, loop_pan = [], [], [], []
            for p, e in edges:
                i = g.eidx[(p, e)]; i = i if (len(loop_v) == 0) else i; loop_v.append(g.sv[i]); loop_pt.append(g.uv[i]); loop_pan.append(np.full(len(i), g.names.index(p)))
            rows = _lip(D, g, atlas, edges, loop_v, loop_pt, loop_pan, depth, thick, lips, off)
            v, nn, w, f, uv, pu, pn, dk_ = rows; V.append(v); N.append(nn); WW.append(w); F.append(f); UV.append(uv); PU.append(pu); PN.append(pn); col.append(np.zeros(len(v))); dark.append(dk_); off += len(v)
    if D.part == "jeans":                                                           # nothing under the shirt can come through it, coarse meshes need more room
        hide = g.weld(D.get(D.hide, loc)); V[0] = x - n * (smoothstep(-0.01, 0.03, hide) * max(h - 0.0154, 0) * 0.42)[:, None]; far = hide[F[0]].min(1) > (0.045 if lips else 0.035); F[0], UV[0], PU[0], PN[0] = F[0][~far], UV[0][~far], PU[0][~far], PN[0][~far]
    ninner = sum(len(f) for f in F[1:])
    return dict(v=np.vstack(V), n=np.vstack(N), W=np.vstack(WW), f=np.vstack(F), uv=np.vstack(UV), wind=np.concatenate(col), dark=np.concatenate(dark), pu=np.vstack(PU), pan=np.concatenate(PN), outer=len(F[0]), g=g, inner=ninner)


def _lip(D, g, atlas, edges, loop_v, loop_pt, loop_pan, depth, thick, nrow, off):
    """Rolled edge and inner face of one opening. The inside reuses the uv of the cloth in front of it."""
    fr = [0.0] + list(np.linspace(0.25, 1.0, nrow)); verts, nrms, wts, uvs, pus, dk_ = [], [], [], [], [], []; faces, fuv, fpu, fpn = [], [], [], []; base = off
    for (p, e), lv, pt, pn in zip(edges, loop_v, loop_pt, loop_pan):
        inward = _inside_direction(D.pattern, p, e, pt); k = len(lv); rows = []
        for j, f in enumerate(fr):
            q = pt + inward * (max(f * depth, 0.0016)); loc = D.G.locate(q, pn); x = D.get(D.x, loc); n = D.get(D.ns, loc); n /= np.linalg.norm(n, axis=1, keepdims=True); w = D.get(D.W, loc); t = thick * (1.0 if j == 0 else 1.6 + 1.6 * f)
            xi = x - n * t; nn = -n
            if j == len(fr) - 1:                                                   # last row closes the gap to the body so that nobody looks into an empty tube
                c, bn, sd = D.surface.signed(xi); xi = np.where((sd > 0.0)[:, None], c - bn * 0.004, xi)
            verts.append(xi); nrms.append(nn if j else nn * 0.4 + _down(D, x, loc, inward, pn, pt)); wts.append(w); rows.append(base + np.arange(k)); base += k; uvs.append(atlas.uv(p, q)); pus.append(q); dk_.append(np.full(k, [0.72, 0.42, 0.18, 0.08, 0.05][min(j, 4)]))
        ids = [lv] + rows; uvr = [atlas.uv(p, pt)] + uvs[-len(fr):]; pr = [pt] + pus[-len(fr):]; flip = D.out[p] > 0
        for a in range(len(ids) - 1):
            A, B, ua, ub, pa, pb = ids[a], ids[a + 1], uvr[a], uvr[a + 1], pr[a], pr[a + 1]
            i, j = np.arange(k - 1), np.arange(1, k)
            t1 = np.stack([A[i], A[j], B[j]], 1); t2 = np.stack([A[i], B[j], B[i]], 1); u1 = np.stack([ua[i], ua[j], ub[j]], 1); u2 = np.stack([ua[i], ub[j], ub[i]], 1); q1 = np.stack([pa[i], pa[j], pb[j]], 1); q2 = np.stack([pa[i], pb[j], pb[i]], 1)
            T, U, Q = np.vstack([t1, t2]), np.vstack([u1, u2]), np.vstack([q1, q2])
            if flip:                                                                # edges run counter-clockwise: the inner face turns the other way
                T, U, Q = T[:, ::-1], U[:, ::-1], Q[:, ::-1]
            faces.append(T); fuv.append(U); fpu.append(Q); fpn.append(np.full(len(T), pn[0]))
    v = np.vstack(verts); n = np.vstack(nrms); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return v, n, np.vstack(wts), np.vstack(faces), np.vstack(fuv), np.vstack(fpu), np.concatenate(fpn), np.concatenate(dk_)


def _down(D, x, loc, inward, pn, pt):
    """World direction pointing out of the opening, along the cloth."""
    l2 = D.G.locate(pt + inward * 0.02, pn); d = x - D.get(D.x, l2); return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _inside_direction(pattern, p, e, pt):
    """Unit vectors on the flat cloth from an edge into the panel."""
    t = np.gradient(pt, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); n = np.stack([-t[:, 1], t[:, 0]], 1)
    return n                                                                        # outlines run counter-clockwise, so the panel is to the left


def wind_mask(D: Draped, g):
    """How far the wind may move the shirt: nothing at collar and shoulders, all of it at the hem, the sleeve edge and the centre of the back."""
    if D.part != "shirt":
        return np.zeros(g.ns)
    r = np.zeros(len(g.uv)); L = D.info["length"]; ch = D.info["chest"]; S = D.info["sleeve"]
    for ip, p in enumerate(g.names):
        m = g.pan == ip; x, y = g.uv[m, 0], -g.uv[m, 1]
        if p == "back":
            mid = np.clip(1 - (np.abs(x) / ch) ** 2.2, 0, 1); r[m] = np.maximum(smoothstep(0.13, 0.46, y) * (0.62 + 0.38 * mid), smoothstep(L - 0.24, L - 0.01, y))
        elif p == "front":
            r[m] = np.maximum(0.45 * smoothstep(0.24, 0.50, y), smoothstep(L - 0.26, L - 0.01, y) * 0.92)
        elif p.startswith("sleeve"):
            r[m] = smoothstep(0.03, S - 0.01, y) * 0.95
    return g.weld(r)


# ------------------------------------------------------------------------------------------------ fabric maps
@nb.njit(cache=True, fastmath=True, parallel=True)
def poly_dist(P, C):
    """Distance to an open polyline, arc length of the closest point and side (+ left of the direction of travel)."""
    n = len(P); m = len(C) - 1; D = np.empty(n, np.float32); S = np.empty(n, np.float32); Z = np.empty(n, np.float32); L = np.zeros(m + 1)
    for i in range(m):
        L[i + 1] = L[i] + math.hypot(C[i + 1, 0] - C[i, 0], C[i + 1, 1] - C[i, 1])
    for q in nb.prange(n):
        best = 1e18; bs = 0.0; bz = 1.0
        for i in range(m):
            ax, ay = C[i, 0], C[i, 1]; ux, uy = C[i + 1, 0] - ax, C[i + 1, 1] - ay; l2 = ux * ux + uy * uy + 1e-18; px, py = P[q, 0] - ax, P[q, 1] - ay
            t = min(1.0, max(0.0, (px * ux + py * uy) / l2)); dx = px - t * ux; dy = py - t * uy; d = dx * dx + dy * dy
            if d < best:
                best = d; bs = L[i] + t * (L[i + 1] - L[i]); bz = 1.0 if ux * py - uy * px >= 0 else -1.0
        D[q] = math.sqrt(best); S[q] = bs; Z[q] = bz
    return D, S, Z


class Sheet:
    """One garment texture in progress: every covered texel knows its panel and its place on the flat cloth."""

    def __init__(self, D: Draped, atlas: Atlas, lod0, obj, size):
        self.D, self.atlas, self.size = D, atlas, size; fr = X.tangent_frame(obj); no = lod0["outer"]; fr = {k: v[:no] for k, v in fr.items()}; self.fr = fr
        self.ras = X.Raster(fr["uv"], size, grow=1.5); self.mask = self.ras.mask; self.pan = lod0["pan"][:no][self.ras.t]; self.p = self.ras.flat(lod0["pu"][:no]); self.names = D.G.names; self.texel = atlas.size / size
        self.loc = D.G.locate(self.p, self.pan); self.pos = D.get(D.x, self.loc); n = D.get(D.n, self.loc); self.nw = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.h = np.zeros(len(self.p), np.float32); self.cav = np.ones(len(self.p), np.float32); self.thread = np.zeros(len(self.p), np.float32); self.seamd = np.full(len(self.p), 1.0, np.float32)

    def sel(self, *p):
        return np.isin(self.pan, [self.names.index(q) for q in p])

    def along(self, panel, curve, reach):
        """Texels of a panel near a curve: indices, distance, arc length, side."""
        curve = np.asarray(curve, float); m = np.where(self.pan == self.names.index(panel))[0]; q = self.p[m]; lo, hi = curve.min(0) - reach, curve.max(0) + reach; m = m[((q > lo) & (q < hi)).all(1)]
        if not len(m):
            return m, np.zeros(0), np.zeros(0), np.zeros(0)
        d, s, z = poly_dist(self.p[m], resample(curve, max(8, int(polyline_length(curve) / 0.004)))); k = d < reach; return m[k], d[k], s[k], z[k]

    def seam(self, panel, curve, groove=0.0007, width=0.0011, ridge=0.0006, bulge=0.007, side=0, pucker=0.0):
        """Joined edge: a narrow valley, the seam allowance as a soft step beside it, small puckers."""
        m, d, s, z = self.along(panel, curve, 0.022); a = np.exp(-(d / width) ** 2); self.h[m] -= groove * a; self.cav[m] *= 1 - 0.45 * a; self.seamd[m] = np.minimum(self.seamd[m], d)
        k = (1.0 if side == 0 else (z * side > 0)); self.h[m] += ridge * k * smoothstep(0.0, 0.0016, d) * (1 - smoothstep(bulge * 0.72, bulge, d))
        if pucker:
            f = np.exp(-(d / 0.009) ** 2); w = np.sin(s * 2 * math.pi / 0.0105 + 2.2 * np.sin(s * 61)) * (0.6 + 0.4 * np.sin(s * 23 + 1)); self.h[m] += pucker * f * w

    def stitch(self, panel, curve, pitch=0.0030, width=0.00055, height=0.00028, offset=0.0, side=0, sink=0.00025, duty=0.74):
        """Row of thread along a curve, optionally offset to one side. Marks the thread for colouring."""
        m, d, s, z = self.along(panel, curve, offset + 0.004)
        if side:
            q = z * side > 0; m, d, s = m[q], d[q], s[q]
        e = np.abs(d - offset); f = (s / pitch) % 1.0; on = np.clip((duty / 2 - np.abs(f - 0.5)) / 0.10, 0, 1); a = np.sqrt(np.clip(1 - (e / width) ** 2, 0, 1)); t = a * on
        self.h[m] += height * t - sink * np.exp(-(e / (width * 2.4)) ** 2); self.thread[m] = np.maximum(self.thread[m], np.clip(1.35 * t, 0, 1)); self.cav[m] *= 1 - 0.30 * np.exp(-(e / (width * 1.7)) ** 2) * (1 - t)

    def image(self, a, fill=0.0):
        return self.ras.image(a, fill)

    def normal_map(self, detail=1.0):
        n = self.image(X.to_tangent(self.ras, self.fr, self.nw)); n[~self.mask] = (0, 0, 1); return X.add_height(n, self.image(self.h), self.texel, self.mask, detail)


def fold_occlusion(D: Draped, blockers=(), rays=48, reach=0.09, seed=2):
    """Short-range ambient occlusion of the draped cloth, per welded vertex, by ray casting against the cloth itself and `blockers`."""
    from mathutils.bvhtree import BVHTree
    vs, ts, off = [D.x], [D.G.T], len(D.x)
    for v, t in blockers:
        vs.append(v); ts.append(R.tri_of(t) + off); off += len(v)
    bvh = BVHTree.FromPolygons(np.vstack(vs).tolist(), np.vstack(ts).tolist(), all_triangles=True)
    from scipy.spatial.transform import Rotation as Rt
    k = np.arange(rays) + 0.5; r = np.sqrt(k / rays); a = k * math.pi * (3 - math.sqrt(5)); L = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)          # cosine-weighted
    keep = np.arange(0, D.G.ns); out = np.zeros(D.G.ns); n = D.n; t = np.cross(n, np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])); t /= np.linalg.norm(t, axis=1, keepdims=True); b = np.cross(n, t)
    rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, D.G.ns)
    for i in keep:
        c, s = math.cos(ph[i]), math.sin(ph[i]); d = (L[:, :1] * c - L[:, 1:2] * s) * t[i] + (L[:, :1] * s + L[:, 1:2] * c) * b[i] + L[:, 2:] * n[i]; o = (D.x[i] + n[i] * 0.0018); acc = 0.0
        for q in d:
            hit = bvh.ray_cast(o.tolist(), q.tolist(), reach)
            if hit[3] is not None:
                acc += (1 - hit[3] / reach) ** 0.5
        out[i] = 1 - acc / rays
    return R.smooth(out, D.e, 2, 0.5)


def _noise(P, cell, seed, octaves=1, gain=0.5):
    """Texture-space noise at the covered texels; cell in millimetres on the cloth, (along y, along x)."""
    cy, cx = (cell, cell) if np.isscalar(cell) else cell; k = 0.001 / P.texel; return X.smooth_noise((P.size, P.size), (max(cy * k, 1.0), max(cx * k, 1.0)), seed, octaves, gain)[P.mask]


def _line(*pts):
    return np.array(pts, float)


def paint_shirt(D: Draped, P: Sheet, occ):
    """Heavy jersey, ribbed collar, twin-needle hems, the print. Returns the map paths."""
    F = D.info; x, y = P.p[:, 0], P.p[:, 1]; L, S = F["length"], F["sleeve"]; rib = P.sel("rib"); body = ~rib; ao = D.get(occ, P.loc); fold = D.get(D.convex, P.loc)
    # jersey: wales run down the cloth, courses across; yarn thickness varies
    ph = 0.7 * _noise(P, (30, 6), 1); wale = 0.00185; w = np.sin(2 * np.pi * x / wale + ph); c = np.sin(2 * np.pi * (y / 0.0024 + 0.25 * np.sign(w))); slub = _noise(P, (1.1, 9), 2) * 0.6 + _noise(P, (0.9, 0.9), 3) * 0.55
    P.h[body] += (0.000036 * w * (0.75 + 0.25 * c) + 0.000030 * slub)[body]; P.h[rib] += (0.00024 * (np.abs(np.sin(np.pi * x / 0.0031)) ** 0.7 - 0.6) + 0.00002 * slub)[rib]
    soft = _noise(P, 26, 4, 2); P.h[body] += (0.00016 * soft)[body]                                       # washed cotton is never quite flat
    fan = np.arctan2(x, -y + 0.35); wx = (x + 0.018 * _noise(P, 95, 41, 2)) * np.cos(fan * 0.6) - y * np.sin(fan * 0.6) * 0.35; crease = np.zeros(len(x))
    for cell, sd, am in ((0.052, 42, 1.0), (0.027, 43, 0.45)):                                              # ridged noise, stretched along the hang of the cloth
        q = X.noise3(np.stack([wx / cell, y / (cell * 3.4), P.pan * 7.3], 1), 1.0, sd, 2, 0.45); crease += am * (1 - np.abs(np.clip(q * 1.35, -1, 1))) ** 3.2
    P.h[body] += (0.00075 * crease * (0.35 + 0.65 * X.smoothstep(-0.25, 0.55, _noise(P, 120, 44, 2))))[body]
    # broad folds: from the armholes down towards the hips and hanging above the hem, weak under the print
    side = np.abs(x) / F["chest"]; torso = P.sel("front") | P.sel("back"); dg = (np.abs(x) + 0.42 * (y + 0.05)) + 0.022 * _noise(P, 110, 51, 2); drag = X.noise3(np.stack([dg / 0.062, y / 0.34, P.pan * 5.1 + np.sign(x) * 1.7], 1), 1.0, 52, 2, 0.4)
    hang = X.noise3(np.stack([(x + 0.02 * _noise(P, 130, 53, 2)) / 0.070, y / 0.30, P.pan * 3.3 + 9], 1), 1.0, 54, 2, 0.4); rdg = lambda q: (1 - np.abs(np.clip(q * 1.5, -1, 1))) ** 2
    calm = 1 - 0.75 * smoothstep(0.80, 0.45, side) * smoothstep(-0.44, -0.38, y); big_folds = rdg(drag) * smoothstep(0.35, 0.8, side) * smoothstep(-0.10, -0.24, y) * smoothstep(-0.62, -0.40, y) + rdg(hang) * smoothstep(-0.34, -0.52, y) * 0.8
    P.h += np.where(torso, 0.0042 * big_folds * calm, 0.0020 * rdg(hang) * body).astype(P.h.dtype)
    e = D.pattern.edge
    for p in ("front", "back"):
        for q in ("p", "n"):
            P.seam(p, e[(p, f"side_{q}")], pucker=0.00016); P.seam(p, e[(p, f"shoulder_{q}")], pucker=0.00010); P.seam(p, e[(p, f"hole_{q}")], pucker=0.00016, ridge=0.0009)
            P.stitch(p, e[(p, f"hole_{q}")], offset=0.0055); P.stitch(p, e[(p, f"shoulder_{q}")], offset=0.0050)
        P.seam(p, e[(p, "neck")], groove=0.0009, ridge=0.0007, pucker=0.00012); P.stitch(p, e[(p, "neck")], offset=0.0040, pitch=0.0026)
        for d in (0.0200, 0.0262):
            P.stitch(p, _line((-F["chest"], -L + d), (F["chest"], -L + d)), pitch=0.0032)
        m, d, s, z = P.along(p, _line((-F["chest"], -L + 0.0231), (F["chest"], -L + 0.0231)), 0.030); P.h[m] += 0.00022 * np.exp(-(d / 0.013) ** 2) * (np.sin(s * 2 * np.pi / 0.0235 + 2.1 * np.sin(s * 37)) + 0.5 * np.sin(s * 2 * np.pi / 0.0128)); P.h[m] += 0.0006 * (y[m] < -L + 0.0214)
    for p in ("sleeve_l", "sleeve_r"):
        for q in ("cap_p", "cap_n"):
            P.seam(p, e[(p, q)], pucker=0.00016)
        for q in ("under_p", "under_n"):
            P.seam(p, e[(p, q)], pucker=0.00012)
        for d in (0.0195, 0.0255):
            P.stitch(p, _line((-0.24, -S + d), (0.24, -S + d)), pitch=0.0032)
        m, d, s, z = P.along(p, _line((-0.24, -S + 0.0225), (0.24, -S + 0.0225)), 0.028); P.h[m] += 0.00020 * np.exp(-(d / 0.012) ** 2) * np.sin(s * 2 * np.pi / 0.0215 + 1.9 * np.sin(s * 41)); P.h[m] += 0.0006 * (y[m] < -S + 0.0209)
    P.seam("rib", e[("rib", "front")], groove=0.0006); P.seam("rib", e[("rib", "back")], groove=0.0006)
    # colour: neutral, the tint supplies cream; a season of sun, sweat and road dust
    big = X.noise3(P.pos, 0.16, 5, 3); mid = X.noise3(P.pos, 0.035, 6, 2); v = 0.945 + 0.014 * big + 0.010 * mid + 0.012 * slub + 0.010 * w * body; col = np.repeat(v[:, None], 3, 1).astype(np.float32)
    dust = (smoothstep(-0.50, -0.69, y) * (P.sel("front") * 0.6 + P.sel("back")) * (0.55 + 0.45 * X.smoothstep(-0.3, 0.7, big))) * 0.45; col *= 1 - dust[:, None] * np.array([0.085, 0.125, 0.19])
    under = np.exp(-(((y + 0.30) / 0.085) ** 2)) * smoothstep(0.215, 0.29, np.abs(x)) * (P.sel("front") | P.sel("back")); col *= 1 - under[:, None] * np.array([0.04, 0.055, 0.09])
    neck = np.zeros(len(x)); neck[rib] = 1; m, d, s, z = P.along("back", e[("back", "neck")], 0.03); neck[m] = np.exp(-(d / 0.018) ** 2); col *= 1 - neck[:, None] * np.array([0.02, 0.032, 0.055])
    col *= (0.90 + 0.10 * np.clip(ao, 0, 1) ** 0.8)[:, None]; col *= (1 - 0.11 * np.exp(-(P.seamd / 0.0013) ** 2))[:, None]; col = col * (1 - 0.55 * P.thread[:, None]) + 0.55 * P.thread[:, None] * np.array([0.985, 0.975, 0.95])
    rough = 0.90 + 0.03 * slub - 0.04 * P.thread; alpha = np.ones(len(x), np.float32)
    # the print: large on the upper back, small on the chest
    def put(panel, sx, x0, ytop, width, seed):
        rgb, cov = X.emblem(1024 if width > 0.15 else 512, seed=seed); n = cov.shape[0]; m = np.where(P.sel(panel))[0]; u, t = (x[m] * sx - x0) / width * n - 0.5, (ytop - y[m]) / width * n - 0.5; k = (u > -1) & (u < n) & (t > -1) & (t < n); m, u, t = m[k], u[k], t[k]
        soften = n / width * P.texel * 0.42                                          # filter the artwork to the texel size first
        cv = X.sample_image(ndi.gaussian_filter(cov, soften), u, t); ink = X.sample_image(rgb, u, t) * (0.96 + 0.05 * slub[m] + 0.03 * mid[m])[:, None] * (0.93 + 0.07 * ao[m])[:, None]
        cv = np.clip(cv * (0.965 + 0.06 * w[m]), 0, 1); col[m] = col[m] * (1 - cv[:, None]) + ink * cv[:, None]; alpha[m] = 1 - cv; rough[m] = rough[m] * (1 - cv) + (0.60 + 0.05 * slub[m]) * cv; P.h[m] += 0.00010 * cv
    put("back", -1, -0.168, -0.070, 0.336, 7); put("front", 1, 0.075, -0.135, 0.078, 12)
    # woven tab on the hem
    m = np.where(P.sel("front"))[0]; a, b = x[m] - 0.205, y[m] + L - 0.012; k = (np.abs(a) < 0.0065) & (np.abs(b) < 0.013); q = m[k]; edge = np.minimum(0.0065 - np.abs(a[k]), 0.013 - np.abs(b[k])); col[q] = np.array([0.86, 0.33, 0.14]) * (0.95 + 0.05 * np.sin(y[q] * 2 * np.pi / 0.0016))[:, None]; alpha[q] = 0; P.h[q] += 0.0007 * X.smoothstep(0, 0.0012, edge); rough[q] = 0.7
    aom = np.clip(ao, 0, 1) * (0.55 + 0.45 * P.cav)
    return X.save_maps(f"{D.who}_shirt", P.image(col, 0.9), P.normal_map(), P.image(rough, 0.9), P.image(np.zeros(len(x))), P.image(aom, 1), P.mask, P.image(alpha, 1), q_base=90, q_normal=87, q_orm=80, orm_size=1024)


def paint_jeans(D: Draped, P: Sheet, occ):
    """Washed denim: neutral light base for the tint, wear where jeans wear, tobacco stitching, pockets, rivets."""
    F = D.info; x, y = P.p[:, 0], P.p[:, 1]; ins = F["ins"]; ao = D.get(occ, P.loc); crest = D.get(D.convex, P.loc); front = P.sel("front_l", "front_r"); back = ~front; e = D.pattern.edge
    side = np.where(P.sel("front_l", "back_r"), 1.0, -1.0); xs = x * side                                  # outseam at -, inseam at +
    fo, fi, fr, fw = F["front"]; bo, bi, br, bw = F["back"]
    # right-hand twill with uneven warp yarns
    warp = _noise(P, (38, 0.75), 1); warp2 = _noise(P, (90, 2.2), 2); weft = _noise(P, (0.75, 14), 3); tw = np.sin(2 * np.pi * (xs * 0.88 + y * 0.475) / 0.00195 + 0.5 * warp2); grain = _noise(P, 0.7, 4)
    P.h += 0.000050 * tw + 0.000040 * warp + 0.000018 * weft; P.h += 0.00018 * _noise(P, 30, 5, 2)
    # wear, 0 raw .. 1 white
    ell = lambda cx, cy, rx, ry, p=2.0: np.exp(-((np.abs(xs - cx) / rx) ** p + (np.abs(y - cy) / ry) ** p)); wear = np.full(len(x), 0.20)
    wear += front * (0.40 * ell(-0.004, -0.17, 0.062, 0.20) + 0.42 * ell(0.0, -0.43, 0.060, 0.095) + 0.14 * ell(0, -0.62, 0.05, 0.16)); wear += back * (0.44 * ell(-0.005, 0.085, 0.085, 0.085) + 0.20 * ell(-0.01, -0.12, 0.08, 0.13) + 0.13 * ell(0, -0.62, 0.06, 0.17))
    # whiskers: creases of the sitting hip, fanning from the crotch to the hip bone
    tip = fi[-1]; wk = np.zeros(len(x)); m = np.where(front & (y > -0.16) & (y < 0.16))[0]
    for k, (a, l0, l1, amp) in enumerate([(168, 0.035, 0.175, 1.0), (158, 0.03, 0.19, 0.9), (149, 0.035, 0.185, 0.7), (177, 0.04, 0.15, 0.7), (187, 0.035, 0.13, 0.5), (139, 0.05, 0.16, 0.4)]):
        t = math.radians(a); o = np.array([tip[0] - 0.012, 0.012 + 0.004 * k]); c = resample(np.array([o + np.array([math.cos(t + b), math.sin(t + b)]) * r for r, b in zip(np.linspace(l0, l1, 9), np.linspace(-0.10, 0.12, 9))]), 24); q = np.stack([xs[m], y[m]], 1)
        d, s, z = poly_dist(q, c); u = s / polyline_length(c); wk[m] += amp * (np.exp(-(d / 0.0042) ** 2) - 0.42 * np.exp(-((d - 0.0095) / 0.0050) ** 2)) * np.clip(np.sin(np.pi * np.clip(u, 0.02, 0.98)), 0, 1) ** 0.6 * (u > 0.001) * (u < 0.999)
    wear += 0.24 * wk; P.h += 0.00035 * wk
    # honeycombs behind the knee
    m = np.where(back & (y > -0.56) & (y < -0.29))[0]; hc = np.zeros(len(x)); q = y[m] + 0.42; bow = 0.018 * np.abs(xs[m] / 0.09) ** 1.5; z1 = np.sin((q + bow) * 2 * np.pi / 0.044 + 1.6 * np.sin(xs[m] * 38 + 1) + 0.8); hc[m] = (np.exp(-((1 - z1) / 0.16)) - 0.10) * np.exp(-((q) / 0.085) ** 2) * (1 - 0.6 * smoothstep(0.07, 0.11, np.abs(xs[m]))); hc *= np.clip(0.70 + 0.75 * _noise(P, 34, 6, 2)[:], 0.1, 1.4); wear += 0.20 * hc; P.h += 0.0003 * hc
    big = X.noise3(P.pos, 0.09, 7, 4); fine = X.noise3(P.pos, 0.018, 8, 3); wear += 0.075 * big + 0.045 * fine; wear += np.where(crest > 0, 0.20, 0.075) * np.tanh(crest * 5.0 / np.where(crest > 0, 0.20, 0.20))
    # construction
    def topstitch(p, c, offs, sd, pitch=0.0034):
        for o in offs:
            P.stitch(p, c, pitch=pitch, width=0.00070, height=0.00042, offset=o, side=sd, sink=0.00035)
    ladder = np.zeros(len(x))
    for p in P.names:
        fp = p.startswith("front"); mir = np.array([1.0 if p in ("front_l", "back_r") else -1.0, 1.0]); inn = 1 if p in ("front_l", "back_r") else -1
        O, I, Rr, Ww = [c * mir for c in ((fo, fi, fr, fw) if fp else (bo, bi, br, bw))]
        P.seam(p, O, groove=0.0011, width=0.0014, ridge=0.0010, bulge=0.012, pucker=0.00030); P.seam(p, I, groove=0.0010, width=0.0013, ridge=0.0013, bulge=0.010, pucker=0.00030); P.seam(p, Rr, groove=0.0010, ridge=0.0012, bulge=0.010, pucker=0.00022)
        for c, w0 in ((O, 0.5), (I, 0.55), (Rr, 0.4)):
            m, d, s, z = P.along(p, c, 0.020); ladder[m] = np.maximum(ladder[m], w0 * np.exp(-((d - 0.006) / 0.0055) ** 2) * (0.55 + 0.45 * np.sin(s * 2 * np.pi / 0.0115 + 2.2 * np.sin(s * 61))))
        topstitch(p, I, (0.0022, 0.0085), 0) if not fp else None; topstitch(p, Rr, (0.0024, 0.0088), 0)
        top = O[O[:, 1] > 0.055]; topstitch(p, top, (0.0026,), 0) if len(top) > 3 else None
        # hem: folded twice, chain stitched, twisted by the feed (roping)
        hem = _line((-0.16, -ins + 0.0125), (0.16, -ins + 0.0125)); topstitch(p, hem, (0.0,), 0); m = np.where(P.sel(p) & (y < -ins + 0.024))[0]; band = 1 - smoothstep(0.0118, 0.0135, y[m] + ins); rope = np.sin((x[m] + (y[m] + ins) * 0.9) * 2 * np.pi / 0.0165 + 1.4 * np.sin(x[m] * 55))
        P.h[m] += band * (0.0011 + 0.00055 * rope) + (1 - band) * 0.00022 * rope * np.exp(-((y[m] + ins - 0.013) / 0.007)); ladder[m] = np.maximum(ladder[m], band * (0.12 + 0.46 * np.clip(rope, 0, 1))); m2 = m[(y[m] + ins) < 0.0018]; ladder[m2] = 0.72
        # waistband
        wb = Ww - np.array([0, 0.040]); P.seam(p, wb, groove=0.0009, ridge=0.0014, bulge=0.05); topstitch(p, wb, (0.0022,), 0); topstitch(p, Ww, (0.0030,), 0)
        if fp:                                                                           # curved hip pocket
            a = Ww[len(Ww) // 2] * 0.45 + Ww[-1] * 0.55; b = O[np.argmin(np.abs(O[:, 1] - 0.095))]; c = np.array([[a[0], a[1] - 0.04]]) * (1 - np.linspace(0, 1, 20)[:, None]) ** 1.0 + b * np.linspace(0, 1, 20)[:, None]; c[:, 1] -= 0.030 * np.sin(np.linspace(0, np.pi, 20)) ** 0.8; c[:, 0] += mir[0] * 0.012 * np.sin(np.linspace(0, np.pi, 20)); P.seam(p, c, groove=0.0014, ridge=0.0014, bulge=0.012); topstitch(p, c, (0.0025, 0.0085), 0)
            for r in (c[0] + (mir[0] * 0.004, -0.004), c[-1] + (mir[0] * 0.010, 0.006)):
                rivets.append((p, r))
            if p == "front_l":
                k = Rr[Rr[:, 1] > 0.03]; f = k + np.array([-0.036, 0]); f = np.vstack([[k[0] + (-0.004, 0.004)], f[2:]]); topstitch(p, f, (0.0, 0.0062), 0)
        else:                                                                            # yoke and patch pocket
            ys, yc = O[-1] - (0, 0.075), Rr[-1] - (0, 0.045); ys[0] = np.interp(ys[1], O[:, 1], O[:, 0]); r = Rr[np.argsort(Rr[:, 1])]; yc[0] = np.interp(yc[1], r[:, 1], r[:, 0]); yk = np.array([ys, (ys + yc) / 2 - (0, 0.006), yc]); P.seam(p, yk, groove=0.0011, ridge=0.0012, bulge=0.010, pucker=0.0002); topstitch(p, yk, (0.0024, 0.0088), 0)
            c0 = (ys + yc) / 2 + np.array([-mir[0] * 0.004, -0.016]); tilt = math.atan2(yc[1] - ys[1], (yc[0] - ys[0])) if mir[0] > 0 else math.atan2(ys[1] - yc[1], ys[0] - yc[0]); ct, st_ = math.cos(tilt), math.sin(tilt); m = np.where(P.sel(p))[0]; q = P.p[m] - c0; u = q[:, 0] * ct + q[:, 1] * st_; v = -(-q[:, 0] * st_ + q[:, 1] * ct)
            half = 0.076 - 0.010 * np.clip(v / 0.12, 0, 1); bot = 0.150 - 0.022 * np.abs(u) / 0.066; inside = np.minimum(np.minimum(half - np.abs(u), v), bot - v); P.h[m] += 0.0013 * smoothstep(-0.0006, 0.0008, inside); P.cav[m] *= 1 - 0.40 * np.exp(-((inside + 0.0008) / 0.0014) ** 2)
            for o in (0.0024, 0.0088):
                k = np.abs(inside - o) < 0.003; mm = m[k]; ee = inside[k] - o; s = np.where(np.abs(half[k] - np.abs(u[k])) < bot[k] - v[k], v[k], u[k] * 1.03); on = np.clip((0.37 - np.abs((s / 0.0034) % 1 - 0.5)) / 0.1, 0, 1); a = np.sqrt(np.clip(1 - (ee / 0.0007) ** 2, 0, 1)) * on; P.h[mm] += 0.0004 * a - 0.0003 * np.exp(-(ee / 0.0016) ** 2); P.thread[mm] = np.maximum(P.thread[mm], np.clip(1.35 * a, 0, 1))
            pk = np.exp(-(inside / 0.0045) ** 2); ladder[m] = np.maximum(ladder[m], 0.75 * pk * (0.6 + 0.4 * np.sin((u + v) * 2 * np.pi / 0.012))); wear[m] += 0.10 * smoothstep(0.004, 0.02, inside)
            arc = 0.088 + 0.030 * (np.abs(u) / 0.066) ** 2                                # our own pocket stitch: a low sun over a line
            for g, r0 in ((np.abs(np.hypot(u, (v - 0.088)) - 0.030) + 9 * (v > 0.088), 0), (np.abs(v - 0.088) + 9 * (np.abs(u) > half - 0.009), 1), (np.abs(v - 0.0945) + 9 * (np.abs(u) > half - 0.009), 1)):
                k = g < 0.003; a = np.sqrt(np.clip(1 - (g[k] / 0.0007) ** 2, 0, 1)) * np.clip((0.37 - np.abs(((u[k] if r0 else np.arctan2(v[k] - 0.088, u[k]) * 0.030) / 0.0034) % 1 - 0.5)) / 0.1, 0, 1); mm = m[k]; P.h[mm] += 0.0004 * a - 0.0003 * np.exp(-(g[k] / 0.0016) ** 2); P.thread[mm] = np.maximum(P.thread[mm], np.clip(1.35 * a, 0, 1))
            for sg in (-1, 1):
                rivets.append((p, c0 + np.array([ct * sg * 0.071 + st_ * 0.005, st_ * sg * 0.071 - ct * 0.005])))
    wear = np.clip(wear + 0.50 * ladder, 0, 1); wear = np.where(P.seamd < 0.0016, wear * 0.45, wear)
    fleck = 0.036 * warp + 0.030 * tw + 0.022 * grain + 0.020 * weft; v = np.clip(0.585 + 0.40 * wear + fleck * (0.75 + 0.6 * wear), 0.2, 1.0); alpha = np.clip(1.0 - 0.34 * smoothstep(0.25, 0.95, wear + 0.13 * warp), 0, 1); col = np.repeat(v[:, None], 3, 1).astype(np.float32)
    dust = np.maximum(smoothstep(-ins + 0.16, -ins, y) * 0.5, 0.35 * front * ell(0, -0.43, 0.05, 0.06)) * smoothstep(-0.4, 0.8, big + 0.5 * fine); col = col * (1 - dust[:, None] * 0.30) + dust[:, None] * 0.30 * np.array([0.80, 0.70, 0.56]); alpha *= 1 - 0.35 * dust
    col *= (0.88 + 0.12 * np.clip(ao, 0, 1))[:, None]; col *= (1 - 0.22 * np.exp(-(P.seamd / 0.0012) ** 2))[:, None]
    th = P.thread[:, None] * 0.92; tc = np.array([0.735, 0.475, 0.235]) * (0.90 + 0.12 * grain)[:, None]; col = col * (1 - th) + tc * th; alpha *= 1 - P.thread * 0.96; rough = 0.87 + 0.03 * warp - 0.10 * P.thread; metal = np.zeros(len(x), np.float32)
    for p, r in rivets:
        m = np.where(P.sel(p))[0]; d = np.linalg.norm(P.p[m] - r, axis=1); k = d < 0.0062; m, d = m[k], d[k]; on = 1 - smoothstep(0.0044, 0.0050, d); col[m] = col[m] * (1 - on[:, None]) + on[:, None] * np.array([0.72, 0.47, 0.30]); alpha[m] *= 1 - on; metal[m] = on; rough[m] = rough[m] * (1 - on) + 0.36 * on; P.h[m] += 0.0012 * np.sqrt(np.clip(1 - (d / 0.0048) ** 2, 0, 1)) - 0.0004 * np.exp(-((d - 0.0054) / 0.0006) ** 2)
    rivets.clear(); aom = np.clip(ao, 0, 1) * (0.5 + 0.5 * P.cav)
    return X.save_maps(f"{D.who}_pants", P.image(col, 0.7), P.normal_map(), P.image(rough, 0.87), P.image(metal), P.image(aom, 1), P.mask, P.image(alpha, 1), q_base=88, q_normal=87, q_orm=80, orm_size=1024)


rivets = []
