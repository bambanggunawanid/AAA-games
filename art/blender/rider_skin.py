"""Skin that stays visible (face, neck, arms) and the slide gloves, both cut from the MakeHuman body.

Everything is painted by position on the A-pose body, so landmarks are the same for every person; meshes are delivered in the
rest pose of the rig."""
from __future__ import annotations
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import rider_lib as R
from rider_lib import log, Surface
from rider_gear import Kit, Canvas, ribbon
from rider_cloth import resample


class Person:
    """Body arrays, region weights and bone positions."""

    def __init__(self, who):
        z = R.load_npz(f"{who}_body.npz"); self.who, self.z = who, z; self.names = [str(n) for n in z["names"]]; self.ix = {n: i for i, n in enumerate(self.names)}; self.v0, self.v, self.f, self.ft, self.vt, self.W, self.G = (z[k] for k in ("v0", "v", "f", "ft", "vt", "W", "G"))
        self.rig0 = R.Rig(z["names"], z["parent"], z["M0"], z["length"]); self.rig = R.Rig(z["names"], z["parent"], z["M"], z["length"]); self.e = R.edges_of(self.f)

    def head0(self, b):
        return np.array(self.z["M0"][self.ix[b], :3, 3], float)

    def group(self, *keys):
        return self.W[:, [i for i, n in enumerate(self.names) if any(k in n for k in keys)]].sum(1)

    def rest(self, v, W):
        """A-pose positions to the rest pose."""
        return R.skin(v, W, self.G)

    def rest_n(self, n, W):
        T = np.tensordot(W, self.G, (1, 0))[:, :3, :3]; q = np.einsum("nij,nj->ni", T, n); return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)


def ray_hidden(p, n, solids, reach=0.25):
    """True where something solid lies in front of a point within reach along its normal."""
    from mathutils.bvhtree import BVHTree
    v = np.vstack([a for a, _ in solids]); off = np.cumsum([0] + [len(a) for a, _ in solids]); t = np.vstack([R.tri_of(b) + o for (_, b), o in zip(solids, off)]); bvh = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True)
    return np.array([bvh.ray_cast((q + m * 0.0004).tolist(), m.tolist(), reach)[0] is not None for q, m in zip(p, n)])


def occlusion(p, n, solids, rays=64, reach=0.35, power=0.6, bias=0.002, seed=1, short=0.0):
    """Ambient occlusion at points by cosine-weighted rays against triangle meshes: 1 open, 0 closed. With `short`, the part that a
    texture already holds (hits nearer than short) is divided out again."""
    from mathutils.bvhtree import BVHTree
    v = np.vstack([a for a, _ in solids]); off = np.cumsum([0] + [len(a) for a, _ in solids]); t = np.vstack([R.tri_of(b) + o for (_, b), o in zip(solids, off)]); bvh = BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True)
    k = np.arange(rays) + 0.5; r = np.sqrt(k / rays); a = k * math.pi * (3 - math.sqrt(5)); L = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1); out = np.zeros(len(p))
    h = np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]]); tx = np.cross(n, h); tx /= np.maximum(np.linalg.norm(tx, axis=1, keepdims=True), 1e-9); ty = np.cross(n, tx); ph = np.random.default_rng(seed).uniform(0, 6.28, len(p)); near = np.zeros(len(p))
    for i in range(len(p)):
        c, s = math.cos(ph[i]), math.sin(ph[i]); d = (L[:, :1] * c - L[:, 1:2] * s) * tx[i] + (L[:, :1] * s + L[:, 1:2] * c) * ty[i] + L[:, 2:] * n[i]; o = (p[i] + n[i] * bias).tolist(); acc = 0.0; ac2 = 0.0
        for q in d.tolist():
            hit = bvh.ray_cast(o, q, reach)
            if hit[3] is not None:
                acc += (1 - hit[3] / reach) ** power
                if hit[3] < short: ac2 += (1 - hit[3] / short) ** 0.5
        out[i] = 1 - acc / rays; near[i] = 1 - ac2 / rays
    return np.clip(out / np.maximum(near, 0.15), 0, 1) if short else out


# ------------------------------------------------------------------------------------------------ skin
def uv_islands(ft, nuv):
    """Island number of every face of a uv layout."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(ft); A = sp.csr_matrix((np.ones(ft.size), (np.repeat(np.arange(n), ft.shape[1]), ft.ravel())), shape=(n, nuv)); return connected_components(A @ A.T, directed=False)[1]


def spread_rings(mask, e, dist, v):
    """Distance along the mesh from the masked vertices, up to dist (metres), by Dijkstra."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    n = len(v); w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); A = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)); src = np.where(mask)[0]
    if not len(src):
        return np.full(n, np.inf)
    d = dijkstra(A, directed=False, indices=src, min_only=True, limit=dist); return d


def split_quads(v, f, ft):
    """Quads to triangles along the shorter diagonal; keeps the uv indices in step."""
    a = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=1) <= np.linalg.norm(v[f[:, 1]] - v[f[:, 3]], axis=1); pick = lambda q: np.concatenate([np.where(a[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]), np.where(a[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])]); return pick(f), pick(ft)


def build_skin(P: Person, H, solids, helmet, size=2048):
    """Faces that can be seen or lie just under the edge of the clothes. solids: clothes in the rest pose; helmet: shell in the rest
    pose. Returns a Kit with the pieces head, arms, throat, eyes and the per-vertex cover field."""
    f, ft, vt = P.f, P.ft, P.vt; U = vt[ft].mean(1); isl = uv_islands(ft, len(vt)); n = R.vertex_normals(P.v, f); c = lambda u, v: isl[np.argmin(((U - (u, v)) ** 2).sum(1))]
    drop = np.isin(isl, [c(.84, .08), c(.042, .59), c(.12, .59)]); hands = P.group("hand", "index", "middle", "ring_0", "pinky", "thumb"); legs = P.group("thigh", "calf", "foot", "ball", "pelvis", "spine_01")
    cloth = ray_hidden(P.v, n, solids); cap = ray_hidden(P.v, n, [helmet], 0.12); wrist = np.zeros(len(P.v), bool); under = np.zeros(len(P.v)); keep = np.ones(len(P.v), bool)
    for s in "lr":
        a, b = P.head0(f"lowerarm_{s}"), P.head0(f"hand_{s}"); ax = (a - b) / np.linalg.norm(a - b); t = (P.v0 - b) @ ax; m = P.group(f"lowerarm_{s}", f"hand_{s}") + P.group(*(f"{k}_0{i}_{s}" for k in ("index", "middle", "ring", "pinky", "thumb") for i in (1, 2, 3))) > 0.5; keep[m & (t < 0.012)] = False; under = np.maximum(under, np.where(m, np.clip((0.050 - t) / 0.02, 0, 1), 0)); wrist |= m & (t < 0.05)
    vis = ~cloth & ~cap & keep & (legs < 0.5) & (hands < 0.98); used = np.zeros(len(P.v), bool); used[f[~drop].ravel()] = True; vis &= used
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    ev = P.e[vis[P.e].all(1)]; lab = connected_components(sp.csr_matrix((np.ones(len(ev)), (ev[:, 0], ev[:, 1])), shape=(len(P.v),) * 2), directed=False)[1]; seeds = np.unique(lab[vis & ((P.group("lowerarm") > 0.8) | (P.group("head") > 0.8))]); size_ = np.bincount(lab); vis &= np.isin(lab, seeds) & (size_[lab] > 60)      # nothing inside the armpits
    d_cloth = spread_rings(vis, P.e, 0.12, P.v); is_cap = cap & ~cloth; lim = np.where(is_cap, 0.030, np.where(P.group("upperarm") > 0.4, 0.075, 0.045)); keep &= (d_cloth < lim) & (legs < 0.5)
    ff = np.where(~drop & keep[f].all(1))[0]; log("skin faces", len(ff), "quads"); under = np.maximum(under, np.where(vis, 0, np.clip(d_cloth / 0.028, 0, 1))); under[~np.isfinite(under)] = 1; under = R.smooth(under, P.e, 2, 0.5)
    v = P.v - n * (0.0042 * np.minimum(under, 1) * np.where(is_cap, 0.0, 1.0))[:, None]                          # sink below the cloth so that nothing pokes through
    kit = Kit(P.names); W = R.limit_influences(P.W, 4); body = c(.38, .56); headi = c(.88, .45); left = U[:, 0] < 0.38
    armw = (P.W[:, [P.ix["upperarm_l"], P.ix["lowerarm_l"], P.ix["hand_l"], P.ix["upperarm_r"], P.ix["lowerarm_r"], P.ix["hand_r"]]].sum(1) > 0.35)[f].all(1)
    sets = {"head": ff[isl[ff] == headi], "arm_l": ff[(isl[ff] != headi) & armw[ff] & (P.v0[f[ff]][:, :, 0].mean(1) > 0)], "arm_r": ff[(isl[ff] != headi) & armw[ff] & (P.v0[f[ff]][:, :, 0].mean(1) < 0)], "throat": ff[(isl[ff] != headi) & ~armw[ff]]}
    box = {"head": (0.508, 0.006, 0.994, 0.994), "arm_l": (0.006, 0.006, 0.500, 0.392), "arm_r": (0.006, 0.400, 0.500, 0.786), "throat": (0.006, 0.800, 0.400, 0.994)}
    for name, q in sets.items():
        tri, tuv = split_quads(v, f[q], ft[q]); uv = vt[tuv]; lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0); b = np.array(box[name]); s = ((b[2:] - b[:2]) / (hi - lo)).min(); used_v = np.unique(tri); m = -np.ones(len(v), int); m[used_v] = np.arange(len(used_v)); log(f"  {name}: {len(tri)} triangles, {(hi - lo).round(3)} uv, scale {s:.2f}")
        p = kit.add(name, v[used_v], m[tri], b[:2] + (uv - lo) * s, W[used_v], st=uv, n=n[used_v], ref=P.v0[used_v]); p["under"] = under[used_v]
    # simple eyes behind the glasses
    for s in (1, -1):
        k = 10; a = np.linspace(0, 2 * np.pi, k, endpoint=False); o = H.eye * (s, 1, 1) + (0, 0.0155, 0); r = 0.0126; rows = [o + r * np.stack([np.sin(t) * np.cos(a), -np.full(k, np.cos(t)), np.sin(t) * np.sin(a)], 1) for t in (1.35, 0.95, 0.50)]; G0 = np.stack(rows, 1); T = P.G[P.ix["head"]]; mv = lambda q: q @ T[:3, :3].T + T[:3, 3]
        kit.grid("eye", mv(G0), (0.410, 0.900, 0.500, 0.994), "head", wrap=True, flip=False, ref=G0); q = np.vstack([rows[2], o + (0, -r, 0)]); kit.fan("eye", mv(rows[2]), mv(o + np.array([0, -r, 0])), (0.410, 0.800, 0.500, 0.890), "head", plane=(mv(o), T[:3, :3] @ np.array([1.0, 0, 0]), T[:3, :3] @ np.array([0, 0, 1.0]), 0.030)); kit.pieces[-1]["ref"] = q
    for p in kit.pieces:
        p.setdefault("under", np.zeros(len(p["v"])))
    return kit


def limb_coords(P: Person, p, side, a, b, flip_x):
    """Along a limb (0 at a, 1 at b), angle round it (0 on the back-of-hand side, positive towards the thumb) and radius, for A-pose points."""
    q = p * (-1, 1, 1) if flip_x else p; A, B = P.head0(f"{a}_l"), P.head0(f"{b}_l"); ax = B - A; L = np.linalg.norm(ax); ax = ax / L; w, m, i, k = (P.head0(n) for n in ("hand_l", "middle_01_l", "index_01_l", "pinky_01_l")); back = np.cross(m - w, i - k); back = back if back @ np.array([1.0, 0, 0.3]) > 0 else -back
    e0 = back - ax * (back @ ax); e0 /= np.linalg.norm(e0); th = i - k; e1 = th - ax * (th @ ax) - e0 * (th @ e0); e1 /= np.linalg.norm(e1); d = q - A; t = d @ ax; r = d - t[:, None] * ax; return t / L, np.arctan2(r @ e1, r @ e0), np.linalg.norm(r, axis=1), L


def strokes(X, p, direction, length, width, seed, thr=0.35, sharp=0.25):
    """Fine hairs: noise stretched along a direction field (vectors per texel)."""
    d = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9); h = np.where(np.abs(d[:, 2:3]) < 0.8, [[0, 0, 1.0]], [[1.0, 0, 0]]); a = np.cross(d, h); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(d, a)
    q = np.stack([(p * d).sum(1) / length, (p * a).sum(1) / width, (p * b).sum(1) / width], 1); n = X.noise3(q, 1.0, seed, 2, 0.6); return X.smoothstep(thr, thr + sharp, n)


def paint_skin(C: Canvas, name, P: Person, H, part, occ=None, beard=1.0, fem=0.0):
    """Neutral light skin for the tint: pores, creases, redness, stubble, brows, forearm hair and veins."""
    X = C.X; ss = X.smoothstep; p = C.pos; nT = len(C.pid); red = np.zeros(nT, np.float32); mul = np.ones((nT, 3), np.float32); hair = np.zeros(nT, np.float32); und = C.ras.flat(part["under"][part["f"]][C.T])
    # true texel size per texel: the face island is much finer than the scalp
    Pt, Ut = part["ref"][C.T], C.fr["uv"]; a3 = np.linalg.norm(np.cross(Pt[:, 1] - Pt[:, 0], Pt[:, 2] - Pt[:, 0]), axis=1); d1, d2 = Ut[:, 1] - Ut[:, 0], Ut[:, 2] - Ut[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); dens = np.sqrt(a3 / np.maximum(a2, 1e-12)) / C.size; vi = part["f"][C.T]; acc = np.zeros(len(part["v"])); cnt = np.zeros(len(part["v"])); np.add.at(acc, vi.ravel(), np.repeat(dens, 3)); np.add.at(cnt, vi.ravel(), 1); C.texel = C.ras.flat((acc / np.maximum(cnt, 1))[vi]).astype(np.float32)
    big = X.noise3(p, 0.055, 1, 3); mid = X.noise3(p, 0.014, 2, 3); fine = X.noise3(p, 0.0042, 3, 2); eyes = C.sel("eye"); hd = C.sel("head", "throat"); arm = C.sel("arm_l", "arm_r")
    # pores and the fine diamond pattern of skin
    def pores(i, scale, amp, seed):
        n = X.noise3(p[i], scale, seed, 2, 0.6); C.h[i] -= amp * ss(0.05, 0.65, n); C.h[i] += amp * 0.45 * X.noise3(p[i], scale * 2.6, seed + 1, 2); return n
    q = p[hd]; x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]; e = H.eye; g = lambda c, r: np.exp(-(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)); nose = np.array([0, H.y0 - 0.019, e[2] - 0.043]); cheek = np.array([0.043, H.y0 + 0.022, e[2] - 0.036]); mouth = np.array([0, H.y0 - 0.008, e[2] - 0.0716]); front = ss(-0.055, -0.115, y)
    tz = np.clip(g(nose, (0.020, 0.03, 0.022)) + 0.7 * g(cheek, (0.022, 0.03, 0.018)) + 0.4 * g((0, H.y0, e[2] + 0.03), (0.04, 0.03, 0.02)), 0, 1); po = pores(hd, 0.00135, 0.000060, 11); C.h[hd] -= 0.000050 * tz * ss(0.2, 0.7, X.noise3(q, 0.0021, 13, 1)); C.h[hd] += 0.00010 * X.noise3(q, 0.0075, 14, 2)
    pa = pores(arm, 0.00150, 0.000050, 21); C.h[arm] += 0.00009 * X.noise3(p[arm], 0.0090, 22, 2)
    # face
    ear = ss(0.010, -0.002, np.maximum.reduce([H.ear_lo[0] + 0.002 - x, H.ear_lo[1] - 0.004 - y, y - H.ear_hi[1] - 0.004, H.ear_lo[2] - 0.003 - z, z - H.ear_hi[2] - 0.004])); nape = ss(-0.035, 0.0, y) * ss(H.eye[2] - 0.055, H.eye[2] - 0.10, z); throat = ss(e[2] - 0.13, e[2] - 0.17, z)
    red[hd] = 0.75 * g(nose, (0.017, 0.024, 0.017)) + 0.50 * g(cheek, (0.024, 0.030, 0.020)) + 0.70 * ear + 0.62 * nape * (0.7 + 0.3 * big[hd]) + 0.18 * throat + 0.20 * g((0, H.y0 + 0.012, e[2] - 0.108), (0.018, 0.02, 0.012))
    U = C.st[hd]; k = np.clip(x / mouth_half(P), 0, 1.2); isf = C.pid[hd] == 0; hu = np.where(k < 1, np.clip(1 - k ** 2.6, 0, 1) ** 0.80, 0); hl = np.where(k < 1, np.clip(1 - k ** 2.2, 0, 1) ** 0.72, 0); up = 0.9090 - 0.0146 * hu + 0.0016 * np.exp(-(x / 0.0038) ** 2) - 0.0008 * np.exp(-((x - 0.0075) / 0.005) ** 2); lo = 0.9090 + 0.0128 * hl; inn = np.minimum(U[:, 0] - up, lo - U[:, 0]) * (np.abs(U[:, 1] - .483) < .05); lip = isf * (k < 1.0) * ss(-0.0006, 0.0011, inn); mul[hd] *= 1 - lip[:, None] * (np.array([0.10, 0.285, 0.255]) + fem * np.array([0.05, 0.10, 0.07])); C.rough[hd] = 0.0
    crack = np.sin(q[:, 0] * 2 * np.pi / 0.0019 + 3.0 * X.noise3(q, 0.006, 31, 2)); C.h[hd] += lip * 0.00010 * crack - 0.00035 * isf * np.exp(-((U[:, 0] - 0.9068) / 0.0009) ** 2) * (k < 1.02) + 0.00022 * isf * (k < 1) * np.exp(-(np.minimum(np.abs(U[:, 0] - up), np.abs(U[:, 0] - lo)) / 0.0011) ** 2) * (np.abs(U[:, 1] - .483) < .05)
    # creases: smile lines, forehead, back of the neck, throat
    def crease(i, dist, w, depth, tone=0.05):
        a = np.exp(-(dist / w) ** 2); C.h[i] -= depth * a; mul[i] *= 1 - tone * a[:, None] * np.array([0.8, 1.0, 1.0])
    wob = lambda s, sd, a: a * X.noise3(q, s, sd, 2)
    nl = z - (e[2] - 0.052) + 1.25 * (x - 0.021) + 10 * np.clip(x - 0.034, 0, 1); crease(hd, np.where(front > 0.5, nl + wob(0.02, 41, 0.002), 9), 0.0034, 0.00045 * ss(0.012, 0.022, x), 0.035)
    for i, (dz, a) in enumerate(((0.052, 1.0), (0.063, 0.8), (0.074, 0.6))):
        crease(hd, np.where(front > 0.5, z - (e[2] + dz) - 0.0025 * np.cos(x * 70) + wob(0.03, 45 + i, 0.0025), 9), 0.0013, 0.00016 * a * ss(0.055, 0.035, x), 0.015)
    for i, (dz, a) in enumerate(((-0.098, 1.0), (-0.118, 0.85), (-0.140, 0.6))):
        crease(hd, np.where(y > -0.05, z - (e[2] + dz) + 0.020 * np.clip(x / 0.06, 0, 1.3) ** 2 * (1 if i < 2 else 0.4) + wob(0.025, 51 + i, 0.0030), 9), 0.0026, 0.00050 * a * ss(-0.05, -0.02, y) * ss(-0.35, 0.35, X.noise3(q, 0.026, 57 + i, 1)), 0.022 * a)
        crease(hd, np.where(y < -0.03, z - (e[2] + dz - 0.030) - 0.012 * np.clip(x / 0.06, 0, 1.3) ** 2 + wob(0.03, 61 + i, 0.0030), 9), 0.0022, 0.00030 * a, 0.015)
    # brows, and two days without a razor
    hs = H.sx / 0.0756; bx = (x / hs - 0.0125 - 0.002 * fem) / (0.0440 - 0.002 * fem); bz = e[2] + hs * (0.0165 + (0.0095 + 0.0018 * fem) * np.sin(np.clip(bx, 0, 1) * 2.25) - 0.0052 * np.clip(bx - 0.62, 0, 1) / 0.38); bw = (0.0056 - 0.0019 * fem) * (1 - 0.72 * np.clip(bx, 0, 1) ** 1.6); inb = ss(1.25, 0.55, np.abs(z - bz) / bw) * ss(-0.10, 0.06, bx) * ss(1.06, 0.92, bx) * (front > 0.3); sgn = np.sign(q[:, 0] + 1e-9); dirb = np.stack([sgn * (0.35 + 0.65 * np.clip(bx, 0, 1)), 0.25 * np.clip(bx, 0, 1), np.where(z < bz, 0.75, 0.10) * (1 - 0.7 * np.clip(bx, 0, 1))], 1); br = inb * np.maximum(strokes(X, q, dirb, 0.0065, 0.00042, 71, -0.35, 0.35), 0.35)
    jaw = np.interp(-y, [0.040, 0.075, 0.100, 0.130, 0.150, 0.175], [e[2] - 0.010, e[2] - 0.022, e[2] - 0.047, e[2] - 0.056, e[2] - 0.050, e[2] - 0.0475]); amount = beard; beard = ss(0.004, -0.010, z - jaw) * ss(e[2] - 0.170, e[2] - 0.140, z + 0.25 * (y + 0.09)) * ss(-0.045, -0.070, y) * (1 - lip) * (1 - ear); beard *= 1 - 0.75 * np.exp(-((x / 0.020) ** 2 + ((z - (e[2] - 0.0905)) / 0.0035) ** 2)); beard *= amount * (0.72 + 0.28 * big[hd])
    dots = ss(0.10, 0.42, X.noise3(q, 0.00095, 81, 1)); stub = np.clip(beard, 0, 1) * (0.34 + 0.66 * dots); mul[hd] *= 1 - stub[:, None] * np.array([0.300, 0.285, 0.250]); C.h[hd] += 0.00007 * stub * dots
    # short hair fading out under the helmet: painted roots so that no bald skin shows between the strands
    hl_ = np.where(y > -0.030, e[2] - 0.088 + 0.030 * np.clip((x - 0.035) / 0.03, 0, 1), np.where(y > -0.080, e[2] + 0.012, e[2] - 0.012 + np.clip((-y - 0.082) / 0.010, 0, 1) * 0.052)); root = ss(-0.010, 0.012, z - hl_ + wob(0.006, 91, 0.0035)) * (1 - ear) * ss(-0.128, -0.112, y + 0.4 * np.clip(z - e[2] - 0.05, 0, 1)); root = np.clip(root, 0, 1) * (0.55 + 0.45 * strokes(X, q, np.tile([0, 0.25, -1.0], (len(q), 1)), 0.006, 0.00055, 92, -0.3, 0.4))
    hair[hd] = np.maximum(br * 0.94, root * 0.86)
    # arms
    for nm, fl in (("arm_l", False), ("arm_r", True)):
        i = C.sel(nm); s = nm[-1]; t, th, r, L = limb_coords(P, p[i], s, "lowerarm", "hand", fl); low = t > 0; out = ss(1.9, 0.9, np.abs(th)); sd = 100 if fl else 0
        elbow = np.exp(-((t * L) / 0.030) ** 2) * ss(1.7, 0.9, np.abs(th + 0.35)); red[i] += 0.55 * elbow + 0.22 * ss(0.75, 1.05, t) + 0.10 * out * low; C.h[i] += 0.00012 * elbow * X.noise3(p[i] * (1, 1, 2.0), 0.0065, 121 + sd, 3); mul[i] *= 1 - 0.05 * elbow[:, None]
        axis = P.head0("hand_l") - P.head0("lowerarm_l"); axis = axis * (-1, 1, 1) if fl else axis; b0 = np.array([1.0, 0, 0.6]) * ((-1, 1, 1) if fl else (1, 1, 1)); hv = axis / np.linalg.norm(axis) + 0.55 * np.sign(th)[:, None] * b0 * 0.6; dens = out * ss(-0.10, 0.18, t) * ss(1.10, 0.95, t) * (0.70 + 0.30 * mid[i]); fh = np.maximum(strokes(X, p[i], hv, 0.0085, 0.00050, 131 + sd, 0.16, 0.30), 0.8 * strokes(X, p[i], hv + b0 * 0.35, 0.0075, 0.00046, 137 + sd, 0.22, 0.30)) * dens; mul[i] *= 1 - fh[:, None] * np.array([0.30, 0.36, 0.40]); C.h[i] += 0.00005 * fh
        # veins: branching lines in (along, round) space, over the inner forearm and towards the wrist
        a, b = t * L, th * np.maximum(r, 0.024); wv = 0.0030 * X.noise3(p[i], 0.028, 141 + sd, 2)
        for (a0, b0_, a1, b1, w, am) in ((0.01, 0.052, 0.250, 0.030, 0.0021, 1.0), (0.02, -0.050, 0.225, -0.018, 0.0019, 0.8), (0.10, 0.044, 0.200, -0.006, 0.0016, 0.7), (0.05, 0.083, 0.240, 0.062, 0.0018, 0.9), (0.13, 0.010, 0.262, 0.012, 0.0017, 0.8)):
            u = np.clip((a - a0) / (a1 - a0), 0, 1); c = b0_ + (b1 - b0_) * u + 0.0045 * np.sin(u * 7 + a0 * 40) + wv; dv = np.hypot(b - c, np.clip(a0 - a, 0, 1) + np.clip(a - a1, 0, 1)); m = np.exp(-(dv / w) ** 2) * am * np.sin(np.pi * np.clip(u * 0.9 + 0.08, 0, 1)) ** 0.5; C.h[i] += 0.00042 * m; mul[i] *= 1 - m[:, None] * np.array([0.060, 0.020, 0.012])
        tan = np.clip(und[i] * 0.8 + ss(-0.42, -0.62, t), 0, 1); mul[i] *= 1 + tan[:, None] * np.array([0.035, 0.050, 0.060]); red[i] *= 1 - 0.7 * tan
        for k in range(9):                                                                        # freckles, moles
            rg = np.random.default_rng(171 + k + sd); c = np.array([rg.uniform(-0.1, 0.9), rg.uniform(-1.2, 1.2)]); d = np.hypot((t - c[0]) * L, (th - c[1]) * np.maximum(r, 0.02)); m = ss(1.3, 0.7, d / rg.uniform(0.0006, 0.0013)); mul[i] *= 1 - m[:, None] * np.array([0.30, 0.40, 0.44])
    rng = np.random.default_rng(9)
    for k in range(4):
        c = np.array([rng.uniform(-0.055, 0.055), 0.03, e[2] - rng.uniform(0.09, 0.19)]); c = P_surface(H, c); d = np.linalg.norm(p[hd] - c, axis=1); m = ss(1.4, 0.6, d / rng.uniform(0.0006, 0.0012)); mul[hd] *= 1 - m[:, None] * np.array([0.22, 0.32, 0.36]) * rng.uniform(0.5, 1)
    red = np.clip(red + 0.10 * big + 0.07 * mid, -0.2, 1.1); base = np.array([0.965, 0.955, 0.945]) * (1 + 0.022 * big + 0.016 * mid + 0.012 * fine)[:, None]; col = base * mul * (1 - red[:, None] * np.array([0.020, 0.135, 0.150])); hc = np.array([0.200, 0.150, 0.120]); col = col * (1 - hair[:, None]) + hc * hair[:, None]; C.col = np.clip(col, 0, 1).astype(np.float32); C.alpha = (1 - 0.92 * hair).astype(np.float32)
    C.rough = (0.545 + 0.035 * mid + 0.05 * fine).astype(np.float32); C.rough[hd] += -0.10 * tz - 0.07 * nape - 0.13 * lip + 0.05 * stub + 0.18 * hair[hd] + 0.03 * po; C.rough[arm] += 0.02 * pa - 0.03; cav = 1 - 0.35 * lip * np.exp(-((U[:, 0] - 0.9068) / 0.0012) ** 2); C.ao[hd] = cav
    if occ is not None:
        C.ao *= C.ras.flat(occ[part["f"]][C.T]).astype(np.float32)
    # eyes
    q = p[eyes]; c = np.where(q[:, :1] > 0, 1.0, -1.0) * np.array([H.eye[0], 0, 0]) + np.array([0, H.eye[1], H.eye[2]]); r = np.hypot(q[:, 0] - c[:, 0], q[:, 2] - c[:, 2]); iris = ss(0.0062, 0.0056, r); pup = ss(0.0026, 0.0021, r); w = np.array([0.90, 0.87, 0.84]); fib = 0.75 + 0.25 * np.sin(np.arctan2(q[:, 2] - c[:, 2], q[:, 0] - c[:, 0]) * 46); C.col[eyes] = w * (1 - iris[:, None]) + iris[:, None] * np.array([0.26, 0.19, 0.13]) * fib[:, None] * (1 - pup[:, None]) * (1 - 0.6 * ss(0.0046, 0.0060, r))[:, None]; C.alpha[eyes] = 0; C.rough[eyes] = 0.14; C.h[eyes] = 0; C.ao[eyes] = 0.8
    return C.save(name, q_base=90, q_normal=88, q_orm=82, orm_size=1024)


def mouth_half(P: Person):
    """Half the width of the mouth: where the uv point of rider_a's lip corner lies on this face."""
    t = P.vt[P.ft]; q = np.array(LIP_CORNER)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        A, B, C_ = t[:, a], t[:, b], t[:, c]; d = (B[:, 0] - A[:, 0]) * (C_[:, 1] - A[:, 1]) - (C_[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1]); d = np.where(np.abs(d) < 1e-12, 1e-12, d); u = ((q[0] - A[:, 0]) * (C_[:, 1] - A[:, 1]) - (C_[:, 0] - A[:, 0]) * (q[1] - A[:, 1])) / d; w = ((B[:, 0] - A[:, 0]) * (q[1] - A[:, 1]) - (q[0] - A[:, 0]) * (B[:, 1] - A[:, 1])) / d; m = np.where((u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6))[0]
        if len(m):
            i = m[0]; return float(abs((P.v0[P.f[i, a]] * (1 - u[i] - w[i]) + P.v0[P.f[i, b]] * u[i] + P.v0[P.f[i, c]] * w[i])[0]))
    return 0.0258


LIP_CORNER = (0.9090, 0.5053)


def P_surface(H, c):
    return H.skin.signed(np.asarray(c, float)[None])[0][0]


# ------------------------------------------------------------------------------------------------ slide gloves
GR = dict(hand=(0.006, 0.006, 0.780, 0.780), strap=(0.006, 0.800, 0.780, 0.870), cuff=(0.006, 0.880, 0.780, 0.925), palm=(0.795, 0.560, 0.994, 0.759), palm_side=(0.795, 0.520, 0.994, 0.552), tip=(0.795, 0.390, 0.905, 0.500), tip_side=(0.795, 0.350, 0.905, 0.380), logo=(0.795, 0.780, 0.994, 0.880))
FINGERS = ("index", "middle", "ring", "pinky", "thumb")


def build_glove(P: Person, lod=0, budget=0):
    """Left glove in A-pose coordinates as a Kit; `mirror` makes the right one. Returns kit and the hand frame used for painting."""
    s = "l"; f, ft, vt, v0 = P.f, P.ft, P.vt, P.v0; w, m1, i1, k1 = (P.head0(f"{n}_l") for n in ("hand", "middle_01", "index_01", "pinky_01")); el = P.head0("lowerarm_l"); ax = (el - w) / np.linalg.norm(el - w); lon = (m1 - w) / np.linalg.norm(m1 - w); lat = i1 - k1; lat -= lon * (lat @ lon); lat /= np.linalg.norm(lat); back = np.cross(lon, lat); back = back if back @ np.array([1.0, 0, 0.3]) > 0 else -back
    hand = P.group(*(f"{k}_0{i}_l" for k in FINGERS for i in (1, 2, 3)), "hand_l"); fore = P.W[:, P.ix["lowerarm_l"]]; t = (v0 - w) @ ax; cuff = 0.043; ok = ((hand > 0.5) | ((fore + hand > 0.8) & (t < cuff + 0.008))) & (v0[:, 0] > 0); sel = np.where(ok[f].all(1) & (t[f].min(1) < cuff - 0.002))[0]
    v, F, used = R.compact(v0, f[sel]); W = P.W[used].astype(float); uvt = ft[sel]; e = R.edges_of(F); tt = t[used]; over = np.clip(tt - cuff, 0, None); v = v - ax * over[:, None]
    # leather over the hand: even thickness, no nails, no creases of the skin
    skin = Surface(v0, f); n = R.smooth(R.vertex_normals(v, F), e, 2, 0.5); n /= np.linalg.norm(n, axis=1, keepdims=True); fing = P.group(*(f"{k}_0{i}_l" for k in FINGERS for i in (2, 3)))[used]; th = 0.0022 - 0.0006 * np.clip(fing, 0, 1) + 0.0012 * np.clip((tt - 0.0) / 0.03, 0, 1); g = v + n * th[:, None]; rim = np.abs(tt - tt.max()) < 1e-9
    rim = np.zeros(len(v), bool); [rim.__setitem__(l, True) for l in R.boundary_loops(F)]
    for it in range(5):
        g = R.smooth(g, e, 2, 0.5, mask=np.where(rim, 0.3, 1.0)); c, nn, d = skin.signed(g); g += nn * np.clip(th * 0.85 - d, 0, None)[:, None]
    ta = (g - w) @ ax; g[rim] += ax * (cuff - ta[rim])[:, None]; kit = Kit(P.names); W = R.smooth(W, e, 2, 0.5); isl = uv_islands(uvt, len(vt)); T, TU = split_quads(g, F, uvt)
    uv = vt[TU]; cen = uv.mean(1); hu = cen[:, 0] > 0.30; lo, hi = uv[hu].reshape(-1, 2).min(0), uv[hu].reshape(-1, 2).max(0); r = GR["hand"]; sc = min((r[2] - r[0]) / (hi[0] - lo[0]), (r[3] - r[1]) / (hi[1] - lo[1])); q = np.where(hu[:, None, None], np.array(r[:2]) + (uv - lo) * sc, 0)
    if (~hu).any():                                                                    # the forearm part of the cuff has its own strip: round the arm, along the arm
        c0 = g[F[:, 0]].mean(0); a = np.arctan2((g - w) @ lat, (g - w) @ back) / (2 * math.pi) + 0.5; z = ((g - w) @ ax - 0.0) / cuff; ta = a[T[~hu]]; ta = np.where(ta - ta.min(1, keepdims=True) > 0.5, ta - 1, ta); rc = GR["cuff"]; q[~hu] = np.stack([rc[0] + (rc[2] - rc[0]) * np.clip(ta * 0.94 + 0.05, 0, 1), rc[1] + (rc[3] - rc[1]) * np.clip(z[T[~hu]], 0, 1)], -1)
    gl = Surface(g, F); part = dict(v=g, f=T, uv=q, W=W, n=R.vertex_normals(g, F))
    if budget:
        import rider_build as B
        part = B.decimate(part, budget, P.names)
    kit.add("hand", part["v"], part["f"], part["uv"], part["W"], st=part["uv"], n=part["n"], ref=part["v"])
    # rolled edge of the cuff
    loop = R.boundary_loops(F)[0]; L = g[loop]; cn = L.mean(0); inn = cn - L; inn /= np.linalg.norm(inn, axis=1, keepdims=True); ring = np.stack([L, L + ax * 0.0014 + inn * 0.0010, L + inn * 0.0030, L + inn * 0.0045 - ax * 0.018], 1); ring = ring if lod == 0 else ring[:, [0, 2, 3]]; nr = -inn[:, None] * np.array([1, 0.2, -0.9, -1])[None, :, None] + ax * np.array([0, 1, 0.5, 0])[None, :, None]; nr = nr if lod == 0 else nr[:, [0, 2, 3]]; WL = np.repeat(W[loop], ring.shape[1], 0); kit.grid("binding", ring, (0.006, 0.935, 0.780, 0.965), WL, wrap=True, flip=False, n=nr / np.linalg.norm(nr, axis=2, keepdims=True))
    # wrist strap with its overlapping end
    if lod < 2:
        nu = 34 if lod == 0 else 16; a = np.linspace(-0.62, 2 * math.pi + 0.10, nu); base = w + ax * 0.0135; rays = np.cos(a)[:, None] * back * 1.0 + np.sin(a)[:, None] * lat; pts = base + rays * 0.05
        for _ in range(3):
            c, nn, d = gl.signed(pts); pts = c; pts -= ax * ((pts - base) @ ax)[:, None]; dr = pts - base; pts = base + rays * (dr * rays).sum(1, keepdims=True)
        lift = 0.0014 + 0.0019 * np.clip((a - (2 * math.pi - 0.72)) / 0.12, 0, 1); rad = np.linalg.norm(pts - base, axis=1); rad = np.convolve(np.pad(rad, 2, mode="edge"), np.ones(5) / 5, "valid"); path = base + rays * (rad + lift)[:, None]; G = ribbon(path, rays, 0.026, 0.0013); hw = np.repeat(W[cKDTree(g).query(path)[1]], 4, 0); G = G if lod == 0 else G[:, 1:3]; hw = hw if lod == 0 else hw[: len(G) * 2]; hw = np.repeat(W[cKDTree(g).query(path)[1]], G.shape[1], 0); kit.grid("strap", G, GR["strap"], hw, sv=[0, 0.06, 0.94, 1] if G.shape[1] == 4 else None)
        kit.pieces[-1]["f"] = _face_out(kit.pieces[-1], base, ax)
    # pucks
    pal = -back; hub = w + (m1 - w) * 0.56 + lat * -0.004
    def puck(o, nrm, rad, h, n, name, rect, side_rect, W_, sq=1.0):
        c, nn, d = gl.signed((o + nrm * 0.03)[None]); nrm = nrm / np.linalg.norm(nrm); c = c[0]; ex = lon - nrm * (lon @ nrm); ex /= np.linalg.norm(ex); ey = np.cross(nrm, ex); a = np.linspace(0, 2 * math.pi, n, endpoint=False); ring = lambda k, z: c + rad * k * (np.cos(a)[:, None] * ex * sq + np.sin(a)[:, None] * ey) + nrm * z
        rows = [ring(1.0, -0.0040), ring(1.0, h * 0.72), ring(0.94, h * 0.93), ring(0.86, h)] if lod == 0 else [ring(1.0, -0.003), ring(0.93, h)]; G = np.stack(rows, 1); kit.grid(name + "_side", G, side_rect, W_, wrap=True); kit.pieces[-1]["f"] = _face_out(kit.pieces[-1], c, nrm); kit.fan(name, rows[-1], c + nrm * h, rect, W_, plane=(c, ex, ey, rad * 2.1)); p = kit.pieces[-1]; fl = (R.face_normals(p["v"], p["f"]) @ nrm).sum() < 0
        if fl:
            for k in ("f", "uv", "st"):
                p[k] = p[k][:, ::-1]
        p["n"] = np.repeat(nrm[None], len(p["v"]), 0)
    puck(hub, pal, 0.0335, 0.0105, [28, 14, 8][lod], "palm", GR["palm"], GR["palm_side"], "hand_l", 1.12)
    if lod < 2:
        for k in FINGERS:
            a = P.head0(f"{k}_03_l"); d0 = P.head0(f"{k}_03_l") - P.head0(f"{k}_02_l"); d0 /= np.linalg.norm(d0); o = a + d0 * (0.0085 if k != "thumb" else 0.0100); side = np.cross(d0, lat if k != "thumb" else back); side = side if side @ pal > 0 else -side
            if k == "thumb":                                                              # the thumb's pad looks across the palm
                side = _pad_dir(P, "thumb"); side -= d0 * (side @ d0)
            puck(o, side / np.linalg.norm(side), 0.0078 if k != "thumb" else 0.0092, 0.0042, [14, 7][lod], "tip", GR["tip"], GR["tip_side"], f"{k}_03_l", 1.25)
    return kit, dict(w=w, ax=ax, lon=lon, lat=lat, back=back, m1=m1, i1=i1, k1=k1, hub=hub)


def _pad_dir(P, finger):
    """Side of the last phalanx without the nail: nails sit where MakeHuman's mesh is densest."""
    m = np.where(P.group(f"{finger}_03_l") > 0.6)[0]; o = P.v0[m].mean(0); c = P.v0[P.f]; fm = np.isin(P.f, m).all(1); q = c[fm]; a = np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1); cen = q.mean(1); small = a < np.quantile(a, 0.35); d = cen[~small].mean(0) - cen[small].mean(0); return d / np.linalg.norm(d)


def _face_out(p, o, axis):
    """Winding so that the faces look away from the line through o along axis."""
    c = p["v"][p["f"]].mean(1) - o; c -= np.outer(c @ axis, axis); n = R.face_normals(p["v"], p["f"]); flip = (n * c).sum() < 0
    if flip:
        p["uv"] = p["uv"][:, ::-1]; p["st"] = p["st"][:, ::-1]; p["n"] = R.vertex_normals(p["v"], p["f"][:, ::-1]); return p["f"][:, ::-1]
    p["n"] = R.vertex_normals(p["v"], p["f"]); return p["f"]


def pair_of_gloves(P: Person, kit: Kit):
    """Both gloves in the rest pose as one part for rider_build.skinned: the right one is the mirrored left one and shares its texture."""
    a = kit.merged("gloves"); swap = [P.ix[n[:-2] + "_r"] if n.endswith("_l") else (P.ix[n[:-2] + "_l"] if n.endswith("_r") else i) for i, n in enumerate(P.names)]; WL = R.limit_influences(a["W"], 4); WR = WL[:, swap]
    L = P.rest(a["v"], WL); nl = P.rest_n(a["n"], WL); Rr = P.rest(a["v"] * (-1, 1, 1), WR); nr = P.rest_n(a["n"] * (-1, 1, 1), WR); k = len(L); b = dict(v=np.vstack([L, Rr]), n=np.vstack([nl, nr]), W=np.vstack([WL, WR]), f=np.vstack([a["f"], a["f"][:, ::-1] + k]), uv=np.vstack([a["uv"], a["uv"][:, ::-1]]), mat="gloves", st=np.vstack([a["st"], a["st"][:, ::-1]]), pid=np.r_[a["pid"], a["pid"]], ref=np.vstack([a["ref"], a["ref"][:, ::-1]])); return b


def paint_gloves(C: Canvas, name, P: Person, fr):
    """Leather palm, knit back with a knuckle guard, stitched sides, scraped pucks."""
    X = C.X; ss = X.smoothstep; p = C.pos; n2, n3 = X.noise3(p, 0.0045, 2, 2), X.noise3(p, 0.022, 3, 3); w, lon, lat, back, ax = fr["w"], fr["lon"], fr["lat"], fr["back"], fr["ax"]; i = C.sel("hand"); q = p[i] - w; a, b, c = q @ lon, q @ lat, q @ back; Lk = np.linalg.norm(fr["m1"] - w)
    piece = C.kit.pieces[0]; vn = R.smooth(R.vertex_normals(piece["v"], piece["f"]), R.edges_of(piece["f"]), 3, 0.6); vn /= np.linalg.norm(vn, axis=1, keepdims=True); t = C.ras.t[i]; pn = np.einsum("nk,nk->n", C.ras.b[i], (vn[piece["f"]] @ back)[C.T[t]]); palm = ss(0.10, -0.12, pn)
    # distance to the uv border of the hand island = the side seams of palm and fingers
    m = np.zeros((C.size, C.size), bool); yy, xx = C.ras.y[i], C.ras.x[i]; m[yy, xx] = True; ds = ndi.distance_transform_edt(m)[yy, xx] * C.texel[i]
    knit = np.sin(a * 2 * np.pi / 0.0021) * np.sin(b * 2 * np.pi / 0.0021 + (np.floor(a / 0.00105) % 2) * np.pi); cb = np.array([0.150, 0.150, 0.158]) * (1 + 0.10 * knit + 0.16 * n3[i] + 0.08 * n2[i])[:, None]; grain = X.noise3(p[i], 0.0011, 5, 2); cp = np.array([0.215, 0.190, 0.165]) * (1 + 0.10 * grain + 0.22 * n3[i])[:, None]
    col = cb * (1 - palm[:, None]) + cp * palm[:, None]; C.h[i] += (0.00010 * knit) * (1 - palm) + palm * (0.00006 * grain + 0.00012 * n2[i]); C.rough[i] = 0.88 * (1 - palm) + palm * (0.62 + 0.08 * n2[i])
    seam = np.exp(-(ds / 0.0009) ** 2); C.h[i] -= 0.0006 * seam; C.ao[i] *= 1 - 0.5 * seam; f = (a / 0.0030) % 1; st = np.sqrt(np.clip(1 - ((ds - 0.0026) / 0.00055) ** 2, 0, 1)) * np.clip((0.36 - np.abs(f - 0.5)) / 0.1, 0, 1); C.h[i] += 0.00030 * st; col = col * (1 - 0.75 * st[:, None]) + 0.75 * st[:, None] * np.array([0.42, 0.40, 0.38])
    # knuckle guard: moulded ribs across the back of the hand, orange pipe at its edge
    u, v = (a / Lk - 0.86) / 0.17, (b + 0.004) / 0.042; d = np.maximum(np.abs(u), np.abs(v)); rr = (np.abs(u) ** 5 + np.abs(v) ** 5) ** 0.2; g = ss(1.0, 0.93, rr) * (1 - palm); rib = 0.5 + 0.5 * np.cos((b + 0.004) * 2 * np.pi / 0.0205); C.h[i] += g * (0.0011 * (0.35 + 0.65 * rib ** 0.6) - 0.0008 * np.exp(-((np.abs((u * 1.6) % 1 - 0.5) - 0.0) / 0.10) ** 2)); col = col * (1 - g[:, None]) + g[:, None] * np.array([0.118, 0.118, 0.124]) * (0.8 + 0.35 * rib)[:, None]; C.rough[i] = C.rough[i] * (1 - g) + 0.66 * g; pipe = np.exp(-((rr - 1.02) / 0.035) ** 2) * (1 - palm); col = col * (1 - 0.9 * pipe[:, None]) + 0.9 * pipe[:, None] * np.array([0.78, 0.255, 0.105]); C.h[i] += 0.0005 * pipe; C.ao[i] *= 1 - 0.35 * np.exp(-((rr - 1.10) / 0.04) ** 2) * (1 - palm)
    # creases over the finger joints, folds in the palm, scuffs
    for k in FINGERS:
        for j in (2, 3):
            o = P.head0(f"{k}_0{j}_l"); dd = o - P.head0(f"{k}_0{j - 1}_l"); dd /= np.linalg.norm(dd); r = p[i] - o; s = r @ dd; near = np.linalg.norm(r, axis=1) < 0.016; C.h[i] -= near * 0.00055 * np.exp(-((np.abs(s) - 0.0022) / 0.0008) ** 2) * (0.6 + 0.4 * n2[i]); col *= (1 - 0.25 * near * np.exp(-((np.abs(s) - 0.0022) / 0.0008) ** 2))[:, None]
    fold = np.abs(np.sin((a + 0.35 * b + 0.004 * n3[i]) * 2 * np.pi / 0.021)) ; C.h[i] -= 0.00035 * palm * np.exp(-(fold / 0.10) ** 2); scuff = palm * ss(0.0, 0.7, n3[i] + 0.4 * n2[i]) * np.exp(-((np.linalg.norm(p[i] - fr["hub"], axis=1) - 0.045) / 0.022) ** 2) + 0.4 * palm * ss(0.3, 0.9, n3[i]); col = col * (1 - 0.45 * scuff[:, None]) + 0.45 * scuff[:, None] * np.array([0.46, 0.42, 0.38]); C.rough[i] += 0.15 * scuff
    nap = -a; cuffz = ss(0.002, 0.008, p[i] @ ax - w @ ax); col = col * (1 - cuffz[:, None]) + cuffz[:, None] * np.array([0.130, 0.130, 0.136]) * (1 + 0.06 * n2[i])[:, None]; C.h[i] += cuffz * 0.00025 * np.sin(np.arctan2(b, c) * 60); C.col[i] = np.clip(col, 0, 1)
    i = C.sel("binding"); C.col[i] = np.array([0.20, 0.195, 0.195]) * (1 + 0.12 * np.sin(C.st[i, 0] * 2 * np.pi * 95))[:, None]; C.h[i] += 0.0001 * np.sin(C.st[i, 0] * 2 * np.pi * 95); C.rough[i] = 0.8; C.ao[i] = np.interp(C.st[i, 1], [0, 0.45, 0.7, 1], [1, 0.9, 0.45, 0.1])
    i = C.sel("strap"); u, v = C.st[i, 0], C.st[i, 1]; web = np.sin(u * 2 * np.pi * 120) * np.sin(v * 2 * np.pi * 13 + (np.floor(u * 240) % 2) * np.pi); C.col[i] = np.array([0.128, 0.128, 0.134]) * (1 + 0.10 * web + 0.10 * n2[i])[:, None]; C.h[i] += 0.00012 * web; C.rough[i] = 0.72; tab = ss(0.885, 0.890, u); C.h[i] += 0.0006 * tab; e = np.minimum(np.minimum(v, 1 - v) * 0.026, np.abs(u - 0.893) * 0.20); st = np.sqrt(np.clip(1 - ((np.minimum(v, 1 - v) * 0.026 - 0.0028) / 0.0006) ** 2, 0, 1)) * np.clip((0.36 - np.abs((u * 0.20 / 0.0030) % 1 - 0.5)) / 0.1, 0, 1); C.h[i] += 0.0003 * st; C.col[i] = C.col[i] * (1 - 0.8 * st[:, None]) + 0.8 * st[:, None] * np.array([0.50, 0.47, 0.44])
    _, cov = X.emblem(256, seed=9); cov = cov[:150]; U, V = (u - 0.952) * 0.20 / 0.021, (v - 0.50) * 0.026 / 0.021; m = X.sample_image(ndi.gaussian_filter(cov, 1.0), (U + 0.5) * 256, (0.62 - V) * 256 - 20) * (np.abs(U) < 0.5); C.col[i] = C.col[i] * (1 - m[:, None]) + m[:, None] * np.array([0.80, 0.27, 0.11]); C.h[i] += 0.0002 * m
    # pucks: moulded plastic, faces ground by the road
    org = np.array([0.815, 0.250, 0.085])
    for nm, big in (("palm", 1), ("tip", 0)):
        i = C.sel(nm); s = C.st[i] - 0.5; r = np.hypot(s[:, 0], s[:, 1]) * 2.1; rad = 0.0335 if big else 0.0078; k = rad / 0.0335; q = C.st[i] * (0.0335 * 2.1 if big else 0.0078 * 2.1); g1 = X.noise3(np.c_[q[:, 0] * 9, q[:, 1] * 0.5, np.zeros(len(q))], 0.0032, 7, 3); g2 = X.noise3(np.c_[(q[:, 0] + 0.35 * q[:, 1]) * 8, (q[:, 1] - 0.35 * q[:, 0]) * 0.4, np.zeros(len(q)) + 0.5], 0.0030, 8, 2); scr = np.clip(0.55 * ss(0.0, 0.7, g1) + 0.45 * ss(0.1, 0.7, g2), 0, 1); dirt = ss(-0.3, 0.8, X.noise3(np.c_[q, np.zeros(len(q))], 0.011, 9, 3)); C.col[i] = (org * (1 - 0.35 * scr[:, None]) + 0.35 * scr[:, None] * np.array([0.90, 0.55, 0.38])) * (1 - 0.20 * dirt[:, None] * np.array([0.85, 0.9, 0.9])); C.rough[i] = 0.55 + 0.25 * scr; C.h[i] += -0.00016 * scr; C.ao[i] = 1
        i = C.sel(nm + "_side"); v = C.st[i, 1]; C.col[i] = org * (1 - 0.35 * ss(0.5, 0.0, v))[:, None]; C.rough[i] = 0.48; C.ao[i] = 0.45 + 0.55 * ss(0.15, 0.6, v)
    return C.save(name, tint=False, q_base=90, q_normal=87, q_orm=82)
