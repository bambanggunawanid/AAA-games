"""Shared helpers for the two riders: CC0 body data, skinning, meshes in numpy, UV-space rasteriser, cloth solver.

Everything numeric lives here and runs without a Blender scene; the stage scripts (rider.py) call it.
Units are metres, axes are Blender's (Z up, the person faces -Y, the person's left hand is at +X).
"""
from __future__ import annotations
import gzip, json, math, os, shutil, sys, time
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("DK_WORK", "/tmp"), "nbcache"))
import numpy as np
import numba as nb
from scipy.spatial import cKDTree
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MPFB = os.path.join(ROOT, "art", "third_party", "mpfb2")
WORK = os.environ.get("DK_WORK", os.path.join(ROOT, ".cache", "art", "rider"))
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print("[rider]", *a, flush=True)


class timer:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time()
    def __exit__(self, *a): log(f"{self.name}: {time.time() - self.t:.1f}s")


def cache(name):
    return os.path.join(WORK, name)


def save_npz(name, **kw):
    np.savez_compressed(cache(name), **kw)


def load_npz(name):
    z = np.load(cache(name), allow_pickle=True)
    return {k: (z[k].item() if z[k].shape == () and z[k].dtype == object else z[k]) for k in z.files}


# ------------------------------------------------------------------------------------------------ MakeHuman data
def mp_file(rel):
    """Path of a CC0 data file inside the repo. DK_MPFB_SRC lets an artist pull in another file from a full checkout."""
    p = os.path.join(MPFB, rel)
    if not os.path.exists(p):
        src = os.environ.get("DK_MPFB_SRC")
        s = os.path.join(src, rel) if src else None
        if s and os.path.exists(s):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copyfile(s, p)
        else:
            raise FileNotFoundError(p)
    return p


def to_blender(v):
    """MakeHuman decimetres, Y up, facing +Z  ->  metres, Z up, facing -Y."""
    v = np.asarray(v, float) * 0.1
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


def load_base():
    """Vertices (all 19158, raw decimetres), body quads, their UV indices and the UV table."""
    v, vt, f, ft, groups = [], [], [], [], []
    g = ""
    with open(mp_file("3dobjs/base.obj")) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                g = line.split()[1]
            elif line.startswith("f "):
                if g != "body":
                    continue
                p = [c.split("/") for c in line.split()[1:]]
                f.append([int(c[0]) - 1 for c in p]); ft.append([int(c[1]) - 1 for c in p])
    return np.array(v), np.array(f), np.array(ft), np.array(vt)


def load_target(rel):
    with gzip.open(mp_file("targets/" + rel + ".target.gz"), "rt") as fh:
        rows = [l.split() for l in fh if l.strip() and not l.startswith("#")]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 3))
    return np.array([int(r[0]) for r in rows]), np.array([[float(x) for x in r[1:4]] for r in rows])


def morph(base, spec):
    """base + sum of weight * target. Names are paths below targets/ without the extension."""
    v = base.copy()
    for name, w in spec.items():
        if abs(w) < 1e-6:
            continue
        i, d = load_target(name)
        v[i] += w * d
    return v


def macro(gender, age_old=0.0, muscle=0.5, weight=0.5, ideal=0.0, height=0.0, race=(1, 0, 0), cup=0.0, firm=0.5):
    """MakeHuman macro modifiers for people of 25 and older as a target dictionary.
    muscle, weight 0..1 (0.5 = average); ideal 0..1; height -1..1; race = caucasian, african, asian parts."""
    out = {}
    def add(k, w): out[k] = out.get(k, 0) + w
    race = np.array(race, float) / sum(race)
    ages = {"young": 1 - age_old, "old": age_old}
    ms = {"averagemuscle": 1 - 2 * abs(muscle - .5), ("maxmuscle" if muscle > .5 else "minmuscle"): 2 * abs(muscle - .5)}
    ws = {"averageweight": 1 - 2 * abs(weight - .5), ("maxweight" if weight > .5 else "minweight"): 2 * abs(weight - .5)}
    for a, wa in ages.items():
        if wa <= 0:
            continue
        for r, wr in zip(("caucasian", "african", "asian"), race):
            add(f"macrodetails/{r}-{gender}-{a}", wa * wr)
        for m, wm in ms.items():
            for w, ww in ws.items():
                k = wa * wm * ww
                if k <= 1e-6:
                    continue
                add(f"macrodetails/universal-{gender}-{a}-{m}-{w}", k)
                if ideal:
                    add(f"macrodetails/proportions/{gender}-{a}-{m}-{w}-idealproportions", k * ideal)
                if height:
                    add(f"macrodetails/height/{gender}-{a}-{m}-{w}-{'max' if height > 0 else 'min'}height", k * abs(height))
                if gender == "female" and cup:
                    c = "maxcup" if cup > 0 else "mincup"
                    add(f"breast/{gender}-{a}-{m}-{w}-{c}-averagefirmness", k * abs(cup))
    return out


def load_rig():
    with open(mp_file("rigs/standard/rig.game_engine.json")) as fh:
        return json.load(fh)


def load_weights():
    with open(mp_file("rigs/standard/weights.game_engine.json")) as fh:
        return json.load(fh)["weights"]


def joint_cubes():
    """Centre-of-joint helper cubes of the base mesh: {name: vertex indices}."""
    out, g = {}, ""
    with open(mp_file("3dobjs/base.obj")) as fh:
        for line in fh:
            if line.startswith("g "):
                g = line.split()[1]
            elif line.startswith("f ") and g.startswith("joint-"):
                out.setdefault(g, set()).update(int(c.split("/")[0]) - 1 for c in line.split()[1:])
    return {k: np.array(sorted(v)) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ rig and skinning
def rot(axis, deg):
    """Rotation matrix about a world axis ('x','y','z' or a vector)."""
    a = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(axis, axis) if isinstance(axis, str) else axis
    a = np.asarray(a, float); a = a / np.linalg.norm(a)
    t = math.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def rot_between(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    return rot(v, math.degrees(math.atan2(np.linalg.norm(v), c)))


class Rig:
    """Bones as 4x4 rest matrices in Blender's convention (Y runs from head to tail)."""

    def __init__(self, names, parent, M, length):
        self.names, self.parent, self.M, self.length = list(names), np.asarray(parent), np.asarray(M, float), np.asarray(length, float)
        self.idx = {n: i for i, n in enumerate(self.names)}

    @classmethod
    def from_mpfb(cls, v, cubes):
        """v: all base-mesh vertices, already in Blender space."""
        import bpy
        js = load_rig()
        order = []
        def walk(p):
            for k in js:
                if js[k]["parent"] == p:
                    order.append(k); walk(k)
        walk("")
        def pt(e):
            return v[cubes[e["cube_name"]]].mean(0) if e["strategy"] == "CUBE" else v[e["vertex_indices"]].mean(0)
        M, L, par = [], [], []
        for n in order:
            b = js[n]; h, t = pt(b["head"]), pt(b["tail"]); d = t - h; ln = np.linalg.norm(d)
            m = np.eye(4); m[:3, :3] = np.array(bpy.types.Bone.MatrixFromAxisRoll((d / ln).tolist(), b["roll"])); m[:3, 3] = h
            M.append(m); L.append(ln); par.append(order.index(b["parent"]) if b["parent"] else -1)
        return cls(order, par, M, L)

    def head(self, n): return self.M[self.idx[n], :3, 3].copy()
    def tail(self, n): i = self.idx[n]; return self.M[i, :3, 3] + self.M[i, :3, 1] * self.length[i]

    def fk(self, pose=None, move=None):
        """pose: {bone: 3x3 rotation in world axes, applied at the bone's rest head}; move: {bone: translation}.
        Returns the skinning matrices G (n,4,4): posed = G @ rest."""
        pose, move = pose or {}, move or {}
        G = np.zeros((len(self.names), 4, 4))
        for i, n in enumerate(self.names):
            h = self.M[i, :3, 3]; A = np.eye(4)
            if n in pose:
                A[:3, :3] = pose[n]; A[:3, 3] = h - pose[n] @ h
            if n in move:
                A[:3, 3] += move[n]
            G[i] = A if self.parent[i] < 0 else G[self.parent[i]] @ A
        return G

    def posed(self, G):
        M = np.einsum("nij,njk->nik", G, self.M)
        return Rig(self.names, self.parent, M, self.length)

    def match_rotations(self, other):
        """Skinning matrices that turn every bone of this rig to the rest rotation of `other` (own bone lengths are kept)."""
        G = np.zeros((len(self.names), 4, 4)); H = np.zeros((len(self.names), 3))
        for i, n in enumerate(self.names):
            p = self.parent[i]; Rn = other.M[other.idx[n], :3, :3] if n in other.idx and p >= 0 else self.M[i, :3, :3]          # the root stays put
            h0 = self.M[i, :3, 3]
            H[i] = h0 if p < 0 else (G[p] @ np.append(h0, 1))[:3]
            D = Rn @ self.M[i, :3, :3].T
            G[i] = np.eye(4); G[i, :3, :3] = D; G[i, :3, 3] = H[i] - D @ h0
        return G


def skin(v, W, G):
    """Linear blend skinning. W (nv, nb) dense, G (nb,4,4)."""
    T = np.tensordot(W, G, (1, 0))
    return np.einsum("nij,nj->ni", T[:, :3, :3], v) + T[:, :3, 3]


def unskin(v, W, G):
    T = np.tensordot(W, G, (1, 0))
    return np.linalg.solve(T[:, :3, :3], (v - T[:, :3, 3])[..., None])[..., 0]


def weights_matrix(names, nv, limit=None):
    w = load_weights(); W = np.zeros((nv, len(names)), np.float32)
    for j, n in enumerate(names):
        for i, x in w.get(n, []):
            if i < nv:
                W[i, j] = x
    if limit:
        W = limit_influences(W, limit)
    s = W.sum(1, keepdims=True)
    return W / np.maximum(s, 1e-9)


def limit_influences(W, k=4):
    W = W.copy()
    if W.shape[1] > k:
        cut = np.partition(W, -k, axis=1)[:, -k][:, None]
        W[W < cut] = 0
    W[W < 0.004] = 0
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


# ------------------------------------------------------------------------------------------------ mesh helpers
def tri_of(faces):
    """Triangulate quads (n,4) or pass triangles through."""
    f = np.asarray(faces)
    return f if f.shape[1] == 3 else np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


def face_normals(v, t):
    return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])


def vertex_normals(v, f):
    """Angle-free, area-weighted normals; quads count both halves."""
    t = tri_of(f); n = face_normals(v, t); out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def edges_of(f):
    f = np.asarray(f); k = f.shape[1]
    e = np.concatenate([f[:, [i, (i + 1) % k]] for i in range(k)])
    return np.unique(np.sort(e, 1), axis=0)


def adjacency(nv, e, w=None):
    w = np.ones(len(e)) if w is None else w
    return sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv))


def smooth(x, e, it=1, lam=0.5, mask=None, taubin=False):
    """Uniform Laplacian smoothing of any per-vertex array along edges e. mask 0..1 scales the effect."""
    x = np.asarray(x, float).copy(); nv = len(x)
    A = adjacency(nv, e); d = np.maximum(np.asarray(A.sum(1)).ravel(), 1); A = sp.diags(1 / d) @ A
    m = 1.0 if mask is None else np.asarray(mask, float).reshape([-1] + [1] * (x.ndim - 1))
    for i in range(it):
        x += lam * m * (A @ x - x)
        if taubin:
            x -= lam * 1.04 * m * (A @ x - x)
    return x


def boundary_loops(f):
    """Ordered vertex loops of the open edges, following the face winding."""
    f = np.asarray(f); k = f.shape[1]
    he = np.concatenate([f[:, [i, (i + 1) % k]] for i in range(k)])
    s = set(map(tuple, he.tolist())); nxt = {a: b for a, b in s if (b, a) not in s}
    loops = []
    while nxt:
        a, b = nxt.popitem(); loop = [a]
        while b != loop[0]:
            loop.append(b)
            if b not in nxt:
                break
            b = nxt.pop(b)
        loops.append(np.array(loop))
    return loops


def compact(v, f, *attrs):
    """Drop unused vertices. Returns v, f, kept indices, attrs..."""
    used = np.unique(f); m = -np.ones(len(v), int); m[used] = np.arange(len(used))
    return (v[used], m[f], used) + tuple(a[used] for a in attrs)


def subdiv(f, nv, smooth_boundary=True):
    """One Catmull-Clark step on quads as a sparse matrix: new_attr = S @ attr for positions, weights and colours alike.
    Vertex order of the result: old vertices, edge points, face points."""
    f = np.asarray(f); nf = len(f); he = np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2); fid = np.repeat(np.arange(nf), 4)
    e, inv, cnt = np.unique(np.sort(he, 1), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); ne = len(e)
    F = sp.csr_matrix((np.full(4 * nf, 0.25), (np.repeat(np.arange(nf), 4), f.ravel())), shape=(nf, nv))
    M = sp.csr_matrix((np.full(2 * ne, 0.5), (np.repeat(np.arange(ne), 2), e.ravel())), shape=(ne, nv))
    EF = sp.csr_matrix((np.ones(4 * nf), (inv, fid)), shape=(ne, nf)); b = cnt == 1
    E = sp.diags(np.where(b, 1.0, 0.5)) @ M + sp.diags(np.where(b, 0.0, 0.25)) @ EF @ F
    n = np.bincount(e.ravel(), minlength=nv).astype(float); VF = sp.csr_matrix((np.ones(4 * nf), (f.ravel(), np.repeat(np.arange(nf), 4))), shape=(nv, nf))
    VE = sp.csr_matrix((np.ones(2 * ne), (e.ravel(), np.repeat(np.arange(ne), 2))), shape=(nv, ne)); inn = np.ones(nv, bool); inn[e[b].ravel()] = False; used = n > 0
    k = np.where(inn & used, 1 / np.maximum(n, 1), 0); nfv = np.maximum(np.asarray(VF.sum(1)).ravel(), 1)
    V = sp.diags(k / nfv) @ VF @ F + sp.diags(2 * k / np.maximum(n, 1)) @ VE @ M + sp.diags(np.where(inn & used, (n - 3) * k, 0))
    BE = sp.csr_matrix((np.ones(2 * b.sum()), (e[b].ravel(), np.repeat(np.where(b)[0], 2))), shape=(nv, ne)); nb_ = np.asarray(BE.sum(1)).ravel()
    bd = (~inn) & (nb_ == 2) if smooth_boundary else np.zeros(nv, bool)
    V = V + sp.diags(np.where(bd, 0.5, 0)) + sp.diags(np.where(bd, 0.25, 0)) @ BE @ M + sp.diags(np.where(((~inn) & ~bd) | ~used, 1.0, 0))
    S = sp.vstack([V, E, F]).tocsr(); ei = nv + inv.reshape(nf, 4); fi = nv + ne + np.arange(nf)
    q = np.concatenate([np.stack([f[:, k], ei[:, k], fi, ei[:, (k + 3) % 4]], 1) for k in range(4)])
    return S, q


# ------------------------------------------------------------------------------------------------ closest point on a mesh
@nb.njit(cache=True, fastmath=True)
def _closest_tri(p, a, b, c):
    ab = b - a; ac = c - a; ap = p - a
    d1 = ab @ ap; d2 = ac @ ap
    if d1 <= 0 and d2 <= 0: return 1.0, 0.0, 0.0
    bp = p - b; d3 = ab @ bp; d4 = ac @ bp
    if d3 >= 0 and d4 <= d3: return 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3); return 1 - v, v, 0.0
    cp = p - c; d5 = ab @ cp; d6 = ac @ cp
    if d6 >= 0 and d5 <= d6: return 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6); return 1 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return 0.0, 1 - w, w
    dn = 1.0 / (va + vb + vc); v = vb * dn; w = vc * dn
    return 1 - v - w, v, w


@nb.njit(cache=True, fastmath=True, parallel=True)
def _closest_among(P, V, T, cand, off, bary, tri, dist):
    for i in nb.prange(len(P)):
        best = 1e30; bt = -1; b0 = b1 = b2 = 0.0
        for q in range(off.shape[1]):
            vi = off[i, q]
            for k in range(cand.shape[1]):
                t = cand[vi, k]
                if t < 0: break
                u, v, w = _closest_tri(P[i], V[T[t, 0]], V[T[t, 1]], V[T[t, 2]])
                c = u * V[T[t, 0]] + v * V[T[t, 1]] + w * V[T[t, 2]]
                d = ((P[i] - c) ** 2).sum()
                if d < best:
                    best = d; bt = t; b0 = u; b1 = v; b2 = w
        tri[i] = bt; dist[i] = math.sqrt(best); bary[i, 0] = b0; bary[i, 1] = b1; bary[i, 2] = b2


class Surface:
    """Closest-point queries on a triangle mesh: kd-tree over vertices, exact test on the triangles around the nearest few."""

    def __init__(self, v, f, k=6):
        self.v = np.ascontiguousarray(v, float); self.t = np.ascontiguousarray(tri_of(f), np.int64); self.k = k
        self.tree = cKDTree(self.v)
        nv = len(v); cnt = np.bincount(self.t.ravel(), minlength=nv); mx = cnt.max()
        cand = -np.ones((nv, mx), np.int64); o = np.argsort(self.t.ravel(), kind="stable"); vv = self.t.ravel()[o]; tt = np.repeat(np.arange(len(self.t)), 3)[o]
        start = np.r_[0, np.cumsum(cnt)[:-1]]; cand[vv, np.arange(len(vv)) - start[vv]] = tt
        self.cand = cand; self.n = vertex_normals(self.v, self.t)

    def query(self, p):
        p = np.ascontiguousarray(p, float)
        _, off = self.tree.query(p, k=self.k)
        off = off.reshape(len(p), -1).astype(np.int64)
        bary = np.zeros((len(p), 3)); tri = np.zeros(len(p), np.int64); dist = np.zeros(len(p))
        _closest_among(p, self.v, self.t, self.cand, off, bary, tri, dist)
        return tri, bary, dist

    def interp(self, attr, tri, bary):
        return np.einsum("nk,nk...->n...", bary, np.asarray(attr)[self.t[tri]])

    def signed(self, p):
        """Closest point, smooth normal there and signed distance (negative inside)."""
        tri, b, d = self.query(p); c = self.interp(self.v, tri, b); n = self.interp(self.n, tri, b)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        s = np.sign(((p - c) * n).sum(1)); return c, n, d * np.where(s == 0, 1, s)


