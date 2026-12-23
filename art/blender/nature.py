"""What fills the Duskline landscape between the trees: pampas grass, ice plant, ceanothus, manzanita, fern, reeds, weeds, fallen wood, litter -> nature.glb

    python art/blender/nature_cells.py              twigs, plumes, blades and bark -> $DK_WORK/cells_nature.pkl
    python art/blender/nature.py build [noblend]    all nodes with three levels each -> public/assets/models/nature.glb, art/blend/nature.blend
    python art/blender/nature.py look [names]       contact sheets in game light
    python art/blender/nature.py match [names]      cover and light of LOD1 and LOD2 against LOD0 where the engine switches

One 2048 atlas, two materials: `leaves` (foliage: every plant and the dead wood) and `rock`.  Blender axes in here: z up, front -Y.
LOD1 and LOD2 of a plant are widened until they cover as many pixels as LOD0 at the distance of the switch.
"""
import shrubs as SH
from shrubs import np, math, os, sys, time, pickle, TAU, norm, lerp, smoothstep, catmull, tube, fbm, sphere_dirs, lin, enc, shoot, along, perp
from shrubs import Atlas, Cards, outline, facing, pick_n, density_grid, coverage, to_object, slim, ATLAS, WORK, shell_sites, put_cards, stems, bounds, shade_ao, dome_normal
from trees import bake_view, vertex_normals
from trees_lib import ambient
import nature_cells as NC
from nature_cells import SIZES, U

BUDGET = (1500, 400, 40)
NEAR, SMALL = (100.0, 31.0), (155.0, 46.0)              # pixels per metre at the two switches: bushes at 9 and 30 m, low things at 6 and 20 m


class NatAtlas(Atlas):
    def __init__(s, C):
        n = ATLAS; s.rgb = np.zeros((n, n, 3), np.float32); s.a = np.zeros((n, n), np.float32); s.n = np.zeros((n, n, 3), np.float32); s.n[..., 2] = 1; s.orm = np.zeros((n, n, 3), np.float32); s.orm[..., 0] = 1; s.orm[..., 1] = 0.6; s.cells = {}; s.strip = {}; s.spot = NC.pack(SIZES)
        for nm in SIZES:
            x, y = (q * U for q in s.spot[nm]); w, h = (q * U for q in SIZES[nm]); s.strip[nm] = (x / n, (x + w) / n, 1 - (y + h) / n, 1 - y / n)
            if nm in C:
                s.put(x, y, C[nm])
                if "size" in C[nm]:
                    c = C[nm]; pad = (h - w) // 2; al = np.pad(c["a"], ((0, 0), (pad, pad))); s.cells[nm] = dict(u0=(x - pad) / n, v1=1 - y / n, du=h / n, size=c["size"], bx=c["bx"], alpha=al, **outline(al))

        s.strip["stem_dead"] = s.strip["stem"]

    def tex(s):
        import trees_view as V
        u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8); one = np.full(s.a.shape + (1,), 255, np.uint8); m = dict(base=np.concatenate([u8(s.rgb), u8(s.a)[..., None]], -1), normal=np.concatenate([u8(s.n * .5 + .5), one], -1), orm=np.concatenate([u8(s.orm), one], -1), alpha=True)
        TX, lev = V.pack_textures([m], False); return TX, np.concatenate([lev, lev]), np.array([True, True])


# ================================================================================================ parts: dicts of P, N, UV, T, H (0 root .. 1 tip), W (flutter), O (phase)
def part(P, N, UV, T, H=0.0, W=0.0, O=0.5, ao=1.0):
    n = len(P); f = lambda x: np.broadcast_to(np.asarray(x, float), (n,)).copy(); return dict(P=np.asarray(P, float), N=np.asarray(N, float), UV=np.asarray(UV, float), T=np.asarray(T, int), H=f(H), W=f(W), O=f(O), A=f(ao))


def join(parts):
    n = 0; out = {k: [] for k in ("P", "N", "UV", "H", "W", "O", "A", "T")}
    for p in parts:
        for k in out:
            out[k].append(p[k] + n if k == "T" else p[k])
        n += len(p["P"])
    return {k: np.concatenate(v) for k, v in out.items()}


def ntri(parts):
    return sum(len(p["T"]) for p in parts)


def arc(p, az, el, L, droop, rng, n=12, turn=0.15, power=1.6):
    """Centre line of a blade that leaves the crown at elevation el (degrees) and bows over by `droop` radians."""
    s = np.linspace(0, 1, n); e = math.radians(el) - droop * s ** power; a = az + turn * rng.normal() * s; d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1); return np.asarray(p, float) + np.r_[np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) / 2, axis=0)] * L / (n - 1)


def cut(P, seg):
    """The polyline P with only seg + 1 points, evenly spaced along it."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], seg + 1); return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def ribbon(P, W, want, rect, cols=2, cup=0.0, soft=0.45, twist=0.0, v=(0.0, 1.0), flutter=0.5, phase=0.5, flip=False, inset=0.03):
    """A strip of an atlas rectangle along P, facing `want` as far as it can."""
    n = len(P); s = np.linspace(0, 1, n); t = norm(np.gradient(P, axis=0)); b = np.cross(t, want); b = norm(b); up = np.cross(b, t); th = twist * s; b, up = b * np.cos(th)[:, None] + up * np.sin(th)[:, None], up * np.cos(th)[:, None] - b * np.sin(th)[:, None]
    w = np.broadcast_to(np.asarray(W, float), (n,)) / 2; x = np.linspace(-1, 1, cols); V = P[:, None] + b[:, None] * (x[None] * w[:, None])[..., None] + up[:, None] * (cup * w[:, None] * np.abs(x)[None])[..., None]; N = norm(up[:, None] * (1 - soft) - b[:, None] * (x * cup * 0.7)[None, :, None] + np.asarray(want, float) * soft)
    u0, u1, v0, v1 = rect; xx = (1 - x if flip else 1 + x) / 2; uu = u0 + (inset + (1 - 2 * inset) * xx) * (u1 - u0); vv = v0 + (v[0] + (v[1] - v[0]) * np.clip(s, 0.004, 0.996)) * (v1 - v0); UV = np.stack([np.tile(uu, n), np.repeat(vv, cols)], 1)
    i = np.arange(n - 1)[:, None] * cols + np.arange(cols - 1)[None]; q = np.stack([i, i + 1, i + cols + 1, i + cols], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); ss = np.repeat(s, cols); return part(V.reshape(-1, 3), N.reshape(-1, 3), UV, T, ss, flutter * ss ** 1.3, phase)


def cards(atlas, C, scale=1.0, want=None, soft=0.6, flutter=0.7):
    """Leaf cards -> part; normals lean toward want(P) -> outward direction."""
    if not C.rows:
        return []
    M = C.mesh(atlas, scale); F = M["F"]; W = want(M["P"]) if want else np.tile([0, 0, 1.0], (len(F), 1)); F = np.where((F * W).sum(1, keepdims=True) < 0, -F, F); return [part(M["P"], norm(F * (1 - soft) + W * soft), M["UV"], M["T"], M["H"], flutter * M["H"] ** 1.3, np.array([q[10] for q in C.rows])[M["own"]])]


def cone(atlas, base, axis, R, nm, h=0.25, seg=6, phase=0.5, lift=0.0):
    """A flower or leaf disc seen from any side: a shallow cup of triangles, or a single quad (seg = 0)."""
    ax = norm(axis); u = perp(ax); w = np.cross(ax, u); r = atlas.strip[nm]; c = np.array([(r[0] + r[1]) / 2, (r[2] + r[3]) / 2]); e = np.array([r[1] - r[0], r[3] - r[2]]) * 0.40; a = np.arange(seg or 4) / (seg or 4) * TAU + 0.4; ring = np.stack([np.cos(a), np.sin(a)], 1); k = 1.17 if seg else 1.18
    V = base + (ring[:, :1] * u + ring[:, 1:] * w) * R * k + ax * h * R; UV = c + ring * e * k * 0.98; N = norm(ax * 0.75 + (ring[:, :1] * u + ring[:, 1:] * w) * 0.25 + (0, 0, 0.3))
    if not seg:
        return part(V, N, UV, [[0, 1, 2], [0, 2, 3]], 1, 0.3, phase)
    V = np.vstack([V, base]); UV = np.vstack([UV, c]); N = np.vstack([N, norm(ax + (0, 0, 0.3))]); return part(V, N, UV, [[i, (i + 1) % seg, seg] for i in range(seg)], 1, 0.3, phase)


def stick(atlas, P, R, sides, nm, v=(0, 1), H=None, phase=0.5, cap=False, rnd=None, around=1.0):
    """A tube with the strip nm along it; v may run past 1, it is then folded back (mirrored) at whole numbers."""
    V, T, st = tube(P, R, sides, cap); Pc = np.repeat(P, sides + 1, 0); Pc = np.vstack([Pc, P[-1:] - (P[-1] - P[-2]) * 0.2]) if cap else Pc; r = atlas.strip[nm]; vv = v[0] + (v[1] - v[0]) * st[:, 0]; vv = 1 - np.abs((vv % 2.0) - 1); uu = st[:, 1] * around; uu = 1 - np.abs((uu % 2.0) - 1) if around > 1 else uu
    return part(V, norm(V - Pc), np.stack([r[0] + (0.02 + 0.96 * uu) * (r[1] - r[0]), r[2] + (0.006 + 0.988 * vv) * (r[3] - r[2])], 1), T, st[:, 0] if H is None else H, 0, phase)


def out_from(c, up=0.5, flat=1.0):
    return lambda P: norm((P - np.asarray(c, float)) * (1, 1, flat) + 1e-6 + np.array([0, 0, up]) * np.linalg.norm(P - np.asarray(c, float), axis=1, keepdims=True))


# ================================================================================================ plants.  Each returns a list of parts; k widens the lower levels
def pampas(A, lod, k=1.0):
    rng = np.random.default_rng(3); out = []; n = (118, 34, 0)[lod]; seg = (5, 3, 2)[lod]
    if lod == 2:
        return billboards(A, "v_pampas", 2.06, 2.62, 4, k)
    for i in range(n):
        u = (i + 0.5) / n; az = i * 2.39996 + rng.normal(0, 0.25); dry = u > 0.70; L = rng.uniform(1.45, 2.05) * (1 - 0.30 * dry); el = lerp(91, 62, u ** 0.9) + rng.normal(0, 5); p = np.array([math.cos(az), math.sin(az), 0]) * rng.uniform(0.04, 0.30) + (0, 0, -0.04)
        P = arc(p, az, el, L, rng.uniform(1.35, 2.35) * (0.85 + 0.35 * u), rng, 14, 0.25, 2.3); P[:, 2] = np.maximum(P[:, 2], 0.02 + 0.02 * rng.random()); r = np.linalg.norm(P[:, :2], axis=1); P[:, :2] *= (np.minimum(r, 0.98 + 0.06 * np.tanh(r - 0.98)) / np.maximum(r, 1e-6))[:, None]; o = np.array([math.cos(az), math.sin(az), 0.0])
        out.append(ribbon(cut(P, seg), rng.uniform(0.11, 0.165) * k * (1.0 if lod == 0 else 1.5), norm(o * 0.45 + (0, 0, 0.8) + rng.normal(size=3) * 0.55), A.strip["pam_b" if dry or rng.random() < 0.10 else "pam_a"], twist=rng.uniform(-0.5, 0.5), flutter=0.55, phase=rng.random(), flip=rng.random() < 0.5))
    m = (15, 12)[lod]; C = Cards()
    for i in range(m):
        az = i * 2.39996 + 1.0 + rng.normal(0, 0.3); lean = rng.uniform(0.18, 0.44) * (i + 1) / m + 0.02; H = rng.uniform(1.22, 1.90) * (1 - 0.35 * lean); p = np.array([math.cos(az), math.sin(az), 0]) * rng.uniform(0.05, 0.24); d = norm(np.array([math.cos(az) * math.sin(lean), math.sin(az) * math.sin(lean), math.cos(lean)])); q = p + d * H + np.array([math.cos(az), math.sin(az), 0]) * 0.03
        P = catmull(np.array([p, lerp(p, q, 0.55) - np.array([math.cos(az), math.sin(az), 0]) * 0.02, q]), 0.4); w = np.array([math.cos(az * 3), math.sin(az * 3), 0.2]); r = A.strip["cattail"]; r = (r[0], r[1], r[2], r[2] + 0.38 * (r[3] - r[2])); out.append(ribbon(cut(P, 2 if lod == 0 else 1), 0.011 * (1.6 if lod else 1), w, r, soft=0.7, flutter=0))
        if lod == 0:
            out.append(ribbon(cut(P, 2), 0.011, np.cross(d, w), r, soft=0.7, flutter=0))
        L = rng.uniform(0.58, 0.88) * (1.0 if lod == 0 else 1.05); a = norm(d + np.array([math.cos(az), math.sin(az), 0]) * rng.uniform(0.05, 0.30)); f = norm(np.cross(a, (math.sin(az * 2), math.cos(az * 2), 0.1))); ph = rng.random(); nm = f"plume_{1 + i % 2}"; s = L / 0.72 * (1 if lod == 0 else 1.15)
        for g in range(2):
            C.add(q - a * 0.03, a, f if g == 0 else norm(np.cross(a, f)), A.cells[nm]["size"] * s, nm, 0 if lod == 0 else 2, 0.25 if lod == 0 else 0.0, 0.10 if lod == 0 else 0.0, 0.0, 0, ph)
    out += cards(A, C, 1.0, out_from((0, 0, 1.0), 0.5), 0.86, 0.8); return out


def billboards(A, nm, w, h, n, k=1.0, up=0.55, z=-0.03):
    """Far level: the baked side view on n crossing planes."""
    out = []
    for i in range(n):
        a = i / n * math.pi + 0.3; b = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-b[1], b[0], 0]); x = np.array([-1, 1, 1, -1]) * w / 2 * k; zz = np.array([0, 0, 1, 1.0]); P = b * x[:, None] + np.array([0, 0, 1.0]) * (z + zz * h)[:, None]; r = A.strip[nm]; e = 2.0 / ATLAS; uu = np.where((x > 0) ^ (i % 2 == 1), r[1] - e, r[0] + e); vv = np.where(zz > 0, r[3] - e, r[2] + e)
        out.append(part(P, norm(np.sign(x)[:, None] * b * 0.30 + (0, 0, up) + 0 * f), np.stack([uu, vv], 1), [[0, 1, 2], [0, 2, 3]], zz, 0.15 * zz, i / n))
    return out


def fern(A, lod, k=1.0):
    rng = np.random.default_rng(12); out = []; n = (44, 32, 10)[lod]; seg = (6, 3, 2)[lod]
    for i in range(n):
        u = (i + 0.5) / n; az = i * 2.39996 + rng.normal(0, 0.15); L = lerp(0.46, 0.66, min(1, u * 1.6)) * rng.uniform(0.88, 1.08); el = lerp(86, 34, u ** 0.85) + rng.normal(0, 5); p = np.array([math.cos(az), math.sin(az), 0]) * 0.035 + (0, 0, 0.0); P = arc(p, az, el, L, rng.uniform(0.9, 1.5) * (1.15 - 0.4 * u), rng, 12, 0.2, 1.5); P[:, 2] = np.maximum(P[:, 2], 0.03)
        W = L * 0.50 * k; out.append(ribbon(cut(P, seg), W, norm(np.array([math.cos(az) * 0.3, math.sin(az) * 0.3, 1.0]) + rng.normal(size=3) * 0.15), A.strip[f"fern_{1 + i % 2}"], 3 if lod == 0 else 2, 0.22 if lod == 0 else 0, 0.45, rng.uniform(-0.3, 0.3), flutter=0.55, phase=rng.random(), flip=rng.random() < 0.5, inset=0.0))
    return out


def reeds(A, lod, k=1.0):
    rng = np.random.default_rng(14); out = []; n = (72, 34, 0)[lod]; seg = (5, 3, 2)[lod]
    if lod == 2:
        return billboards(A, "v_reeds", 1.24, 1.92, 4, k, 0.4)
    for i in range(n):
        az = rng.uniform(0, TAU); r = 0.34 * math.sqrt(rng.random()); p = np.array([math.cos(az) * r, math.sin(az) * r, -0.04]); a2 = az + rng.normal(0, 0.7); L = rng.uniform(1.05, 1.80) * (1 - 0.35 * (r / 0.34) ** 2); P = arc(p, a2, rng.uniform(76, 90), L, rng.uniform(0.15, 0.75) + (1.3 if rng.random() < 0.08 else 0), rng, 14, 0.2, 2.6)
        out.append(ribbon(cut(P, seg), rng.uniform(0.055, 0.080) * k * (1 if lod == 0 else 1.35), norm(np.array([math.cos(a2), math.sin(a2), 0.5]) + rng.normal(size=3) * 0.7), A.strip["reed"], twist=rng.uniform(-0.9, 0.9), flutter=0.45, phase=rng.random(), flip=rng.random() < 0.5))
    r = A.strip["cattail"]
    for i in range((11, 9)[lod]):
        az = i * 2.4; q = 0.26 * math.sqrt((i + 0.5) / 11); p = np.array([math.cos(az) * q, math.sin(az) * q, 0]); d = norm(np.array([math.cos(az) * 0.10, math.sin(az) * 0.10, 1]) + rng.normal(size=3) * 0.04); H = rng.uniform(1.40, 1.85); at = lambda z: p + d * z + np.array([math.cos(az), math.sin(az), 0]) * 0.05 * (z / 1.8) ** 2; hh = rng.uniform(0.15, 0.20); z0 = H - hh - 0.10; ph = rng.random()
        if lod:
            for g in range(2):
                P = np.array([at(z0 - 0.02), at(H - 0.08)]); w = np.array([math.cos(g * 1.57 + i), math.sin(g * 1.57 + i), 0.0]); out.append(ribbon(P, 0.032, w, r, soft=0.8, v=(0.42, 0.80), flutter=0))
            out.append(ribbon(np.array([p, at(z0)]), 0.013, np.array([1.0, 0.2, 0]), r, soft=0.8, v=(0, 0.35), flutter=0)); continue
        rows = np.array([(0, .0045, 0.0), (z0 * 0.5, .0042, 0.2), (z0, .0040, 0.41), (z0 + 0.004, .0125, 0.43), (z0 + hh * 0.5, .0140, 0.62), (z0 + hh - 0.004, .0115, 0.79), (z0 + hh, .0030, 0.81), (H, .0014, 1.0)]); P = np.array([at(z) for z in rows[:, 0]]); q = stick(A, P, rows[:, 1], 5, "cattail", phase=ph); q["UV"][:, 1] = r[2] + np.repeat(np.clip(rows[:, 2], 0.01, 0.99), 6) * (r[3] - r[2]); out.append(q)
    return out


def ground_mat(A, nm, c, R, az, grid, h, rng, seed, edge=-0.02, lift=0.0, rough=0.02, hh=None):
    """A leaf mat seen from above: a grid that domes in the middle and dips into the ground at its rim."""
    g = np.linspace(-1, 1, grid + 1); x, y = np.meshgrid(g, g); r2 = np.clip((x ** 2 + y ** 2), 0, 1.4); ca, sa = math.cos(az), math.sin(az); X, Y = c[0] + (x * ca - y * sa) * R, c[1] + (x * sa + y * ca) * R; Z = (hh(X, Y) if hh else edge + (h - edge) * np.clip(1 - r2, 0, 1) ** 0.7 + rough * np.sin(X * 9 + seed) * np.cos(Y * 8 + seed * 2) * (r2 < 0.9)) + lift; r = A.strip[nm]; e = 1.5 / ATLAS; V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(grid)[:, None] * (grid + 1) + np.arange(grid)[None]; q = np.stack([i, i + 1, i + grid + 2, i + grid + 1], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); return part(V, norm(vertex_normals(V, T) + (0, 0, 0.5)), np.stack([r[0] + e + (x + 1) / 2 * (r[1] - r[0] - 2 * e), r[2] + e + (y + 1) / 2 * (r[3] - r[2] - 2 * e)], -1).reshape(-1, 2), T, 0, 0, 0.5)


def iceplant(which):
    sd = dict(a=5, b=8)[which]; asp = dict(a=(1.0, 1.0), b=(1.0, 0.72))[which]; blob = np.random.default_rng(sd).uniform(-0.33, 0.33, (6, 2)) * (1, asp[1]); blob[0] = 0

    def hill(X, Y):
        z = 0 * X
        for i, (a, b) in enumerate(blob):
            z = np.maximum(z, 0.125 * np.clip(1 - ((X - a) ** 2 + (Y - b) ** 2) / (0.36 if i else 0.46) ** 2, 0, 1) ** 0.6)
        return z - 0.025

    def f(A, lod, k=1.0):
        rng = np.random.default_rng(sd); out = []; Z = lambda x, y: float(hill(np.float64(x), np.float64(y))); wide = lambda P: norm(P * (0.7, 0.7, 0) + (0, 0, 0.8))
        if lod == 2:
            out.append(ground_mat(A, f"v_ice_{which}", (0, 0), 0.76, 0, 3, 0, rng, 0, hh=lambda X, Y: hill(X * 0.9, Y * 0.9) + 0.01)); C = Cards()
            for i in range(10):
                a = i * 2.39996; r = 0.62 * math.sqrt((i + 0.5) / 10); x, y = math.cos(a) * r, math.sin(a) * r * asp[1]; C.add(np.array([x, y, Z(x, y) - 0.02]), np.array([0, 0, 1.0]), np.array([math.cos(a * 1.7), math.sin(a * 1.7), 0]), 0.235 * min(k, 1.25), "ice_2" if i % 5 == 0 else "ice_1", 2, 0, 0, 0, 0, i / 10)
            return out + cards(A, C, 1.0, wide, 0.75, 0.1)
        for i, (a, b) in enumerate(blob):
            out.append(ground_mat(A, "ice_m", (a, b), 0.47 if i else 0.56, rng.uniform(0, TAU), (5, 2)[lod], 0, rng, i, hh=hill, lift=0.008 * i - 0.004))
        n = (150, 105)[lod]; C = Cards(); pts = []
        while len(pts) < n:
            i = rng.integers(len(blob)); a = rng.uniform(0, TAU); r = 0.40 * math.sqrt(rng.uniform(0, 1)); x, y = blob[i] + (math.cos(a) * r, math.sin(a) * r)
            if abs(x) < 0.70 and abs(y) < 0.70:
                pts.append((x, y))
        for i, (x, y) in enumerate(pts):
            d = norm(np.array([x * 0.7, y * 0.7, 1.0]) + rng.normal(size=3) * 0.30); a = rng.uniform(0, TAU); L = A.cells["ice_1"]["size"] * rng.uniform(0.55, 0.95) * k; C.add(np.array([x, y, Z(x, y) - 0.045]), d, norm(np.cross(d, (math.cos(a), math.sin(a), 0))), L, "ice_1", 1 if lod == 0 else 2, 0, 0.2 if lod == 0 else 0, 0, 0, rng.random())
        out += cards(A, C, 1.0, wide, 0.55, 0.15)
        if lod == 0:                                    # real three-sided leaves where the eye rests: the rim and the tops
            for i in range(34):
                x, y = pts[(i * 5) % n]; a = rng.uniform(0, TAU); e = rng.uniform(0.35, 1.2); P = arc((x, y, Z(x, y) - 0.01), a, math.degrees(e), rng.uniform(0.07, 0.11), -0.7, rng, 6); q = stick(A, cut(P, 2), np.array([0.0068, 0.0082, 0.0008]), 3, "ice_f", (0, 1), phase=rng.random()); q["N"] = norm(q["N"] + (0, 0, 0.4)); out.append(q)
        m = dict(a=30, b=15)[which]
        for i in range(m):
            x, y = pts[(i * 7 + 3) % len(pts)]; t = norm(np.array([x * 0.5, y * 0.5, 1.0]) + rng.normal(size=3) * 0.35); out.append(cone(A, np.array([x, y, Z(x, y) + rng.uniform(0.035, 0.065)]), t, rng.uniform(0.036, 0.050) * (1 if lod == 0 else 1.1), f"flower_{1 + i % 2}", 0.30, 6 if lod == 0 else 0, rng.random()))
        return out
    return f


def weed_a(A, lod, k=1.0):
    """Curly dock: a rosette of wavy leaves and rust-red seed stalks, dry grass round the foot."""
    rng = np.random.default_rng(31); out = []; n = (17, 9, 3)[lod]
    for i in range(n):
        az = i * 2.39996 + rng.normal(0, 0.2); u = (i + 0.5) / n; L = rng.uniform(0.20, 0.30); P = arc((0.01 * math.cos(az), 0.01 * math.sin(az), 0), az, lerp(70, 18, u), L, rng.uniform(0.5, 1.2), rng, 10); P[:, 2] = np.maximum(P[:, 2], 0.012 + 0.015 * u)
        out.append(ribbon(cut(P, (4, 2, 1)[lod]), L * 0.44 * k, norm(np.array([math.cos(az) * 0.3, math.sin(az) * 0.3, 1.0]) + rng.normal(size=3) * 0.2), A.strip["dock_2" if i % 4 == 3 else "dock_1"], 3 if lod == 0 else 2, 0.25 if lod == 0 else 0, 0.4, rng.uniform(-0.3, 0.3), flutter=0.3, phase=rng.random(), inset=0))
    C = Cards()
    for i in range((6, 5, 4)[lod]):
        az = i * 2.39996 + 0.8; d = norm(np.array([math.cos(az) * 0.22, math.sin(az) * 0.22, 1]) + rng.normal(size=3) * 0.06); L = rng.uniform(0.46, 0.64); nm = f"spike_{1 + i % 2}"; f = norm(np.cross(d, (math.cos(i * 1.9), math.sin(i * 1.9), 0))); ph = rng.random(); p = np.array([math.cos(az), math.sin(az), 0]) * 0.02
        for g in range((2, 2, 1)[lod]):
            C.add(p, d, f if g == 0 else norm(np.cross(d, f)), L * k, nm, (0, 2, 2)[lod], 0, (0.08, 0, 0)[lod], 0, 0, ph)
        if lod == 0:
            for j in range(3):
                h = 0.10 + 0.09 * j; b = p + d * h; a2 = az + j * 2.2; P = arc(b, a2, 50, 0.13 - 0.02 * j, 1.3, rng, 8); out.append(ribbon(cut(P, 2), 0.045, np.array([0, 0, 1.0]), A.strip["dock_1"], 2, 0, 0.4, flutter=0.4, phase=ph, inset=0))
    return out + tufts(A, C, rng, (13, 9, 5)[lod], 0.20, lod, k)


def tufts(A, C, rng, n, R, lod, k, size=(0.26, 0.40)):
    """Dry grass cards round the foot, added to the cards of the weed itself."""
    for i in range(n):
        az = i * 2.39996 + 2; r = R * math.sqrt((i + 0.5) / n); d = norm(np.array([math.cos(az) * 0.25, math.sin(az) * 0.25, 1]) + rng.normal(size=3) * 0.12); a = rng.uniform(0, TAU); C.add(np.array([math.cos(az) * r, math.sin(az) * r, -0.015]), d, norm(np.cross(d, (math.cos(a), math.sin(a), 0))), rng.uniform(*size) * (k if lod else 1) * (1, 1.1, 1.35)[lod], "grass", (1, 2, 2)[lod], 0, (0.25, 0, 0)[lod], 0, 0, rng.random())
    return cards(A, C, 1.0, out_from((0, 0, -0.1), 0.6), 0.6, 0.6)


def weed_b(A, lod, k=1.0):
    """Sow thistle in flower."""
    rng = np.random.default_rng(37); out = []; n = (14, 7, 0)[lod]
    for i in range(n):
        az = i * 2.39996 + rng.normal(0, 0.2); u = (i + 0.5) / n; L = rng.uniform(0.17, 0.26); P = arc((0.01 * math.cos(az), 0.01 * math.sin(az), 0), az, lerp(60, 12, u), L, rng.uniform(0.4, 1.0), rng, 10); P[:, 2] = np.maximum(P[:, 2], 0.012 + 0.012 * u); out.append(ribbon(cut(P, (4, 2, 1)[lod]), L * 0.48 * k, norm(np.array([math.cos(az) * 0.3, math.sin(az) * 0.3, 1.0]) + rng.normal(size=3) * 0.2), A.strip["sow_l"], 3 if lod == 0 else 2, 0.25 if lod == 0 else 0, 0.4, flutter=0.3, phase=rng.random(), inset=0))
    C = Cards()
    for i in range((9, 7, 7)[lod]):
        az = i * 2.39996 + 0.3; r = 0.03 + 0.10 * (i / 9); d = norm(np.array([math.cos(az) * (0.10 + 0.05 * i), math.sin(az) * (0.10 + 0.05 * i), 1]) + rng.normal(size=3) * 0.08); f = norm(np.cross(d, (math.cos(i * 1.9), math.sin(i * 1.9), 0))); ph = rng.random(); L = rng.uniform(0.38, 0.62) * (1 - 0.02 * i)
        for g in range((2, 2, 1)[lod]):
            C.add(np.array([math.cos(az) * r, math.sin(az) * r, -0.01]), d, f if g == 0 else norm(np.cross(d, f)), L * k, "sow", (0, 2, 2)[lod], 0.3 if lod == 0 else 0, (0.12, 0, 0)[lod], 0, 0, ph)
    return out + tufts(A, C, rng, (18, 11, 6)[lod], 0.27, lod, k)


BUSH = dict(
    ceanothus=dict(seed=21, cells=("cea_1", "cea_2"), w=(0.55, 1), tufts=("cea_c",), turn=(1.0, 0.45, 0.20), size=(0.98, 1.38), over=(0.74, 1.05), stem=(0.016, 0.006), foot=0.10, back=0.85, low=0.10, wild=0.04, own=0.42, sway=0.45, detail=0.4, wood="stem",
        lobes=[(0.04, 0.04, 1.12, 0.40, 0.38, 0.38, 1.3), (0.44, 0.14, 0.86, 0.36, 0.36, 0.36, 1), (-0.42, 0.20, 0.94, 0.36, 0.36, 0.36, 1), (0.10, -0.46, 0.80, 0.38, 0.34, 0.34, 1), (-0.02, 0.52, 0.72, 0.38, 0.32, 0.33, 1), (-0.46, -0.32, 0.62, 0.34, 0.33, 0.32, 1), (0.58, -0.30, 0.46, 0.30, 0.30, 0.30, 0.9), (0.50, 0.50, 0.42, 0.28, 0.28, 0.27, 0.8), (-0.62, 0.42, 0.38, 0.26, 0.26, 0.26, 0.7), (0.14, -0.40, 0.40, 0.30, 0.28, 0.26, 0.6), (-0.10, 0.30, 0.42, 0.34, 0.32, 0.26, 0.5)]),
    manzanita=dict(seed=23, cells=("man_1", "man_2"), w=(1, 0.7), tufts=("man_c",), turn=(0.8, 0.70, 0.25), size=(0.92, 1.28), over=(0.70, 1.05), stem=(0.040, 0.012), foot=0.14, back=0.82, low=0.42, wild=0.04, own=0.44, sway=0.35, detail=1.0, wood="man_bark", twigs=1,
        lobes=[(0.08, 0.06, 1.42, 0.42, 0.40, 0.27, 1.2), (0.56, 0.12, 1.16, 0.36, 0.36, 0.25, 1), (-0.50, 0.22, 1.24, 0.38, 0.38, 0.25, 1), (0.16, -0.54, 1.04, 0.40, 0.36, 0.24, 1), (-0.06, 0.62, 0.98, 0.38, 0.33, 0.24, 1), (-0.54, -0.38, 0.90, 0.36, 0.34, 0.23, 1), (0.68, -0.40, 0.72, 0.28, 0.28, 0.20, 0.7)]))


def bush(name):
    sp = BUSH[name]; lob = np.array(sp["lobes"], float); top = (lob[:, 2] + lob[:, 5]).max(); c = (lob[:, :3] * lob[:, 6:]).sum(0) / lob[:, 6].sum(); R = dict(masses=lob[:, :6].tolist(), crown=((c[0], c[1], 0.45 * c[2]), (np.abs(lob[:, 0]).max() + 0.2, np.abs(lob[:, 1]).max() + 0.2, top)), up_shade=0.10)

    def f(A, lod, k=1.0):
        rng = np.random.default_rng(sp["seed"]); out = []; m = 0
        if lod == 2:
            return billboards(A, "v_" + name, 2.2, 1.8, 5, k, 0.75)
        if lod < 2:
            W = stems(sp, A, lob, np.random.default_rng(sp["seed"]), sp["detail"] if lod == 0 else 0.4); w = part(W["P"], W["N"], W["UV"], W["T"], 0)
            if name == "manzanita":                     # no dead sticks here, only the red limbs
                r = A.strip["stem"]; u = w["UV"][w["T"][:, 0], 0]; w["T"] = w["T"][(u < r[0]) | (u > r[1])]; used = np.unique(w["T"]); at = np.zeros(len(w["P"]), int); at[used] = np.arange(len(used)); w["T"] = at[w["T"]]
                w = {q: v if q == "T" else v[used] for q, v in w.items()}
            m = len(w["T"])
            if lod == 0 or name == "manzanita":
                out.append(w)
            else:
                m = 0
        n = ((1490 - m) // 4, (395 - m) // 2, 20)[lod]; sq = sp if lod == 0 else dict(sp, over=(sp["over"][0] * 0.92, sp["over"][1] * 0.95), back=sp["back"] * 0.92); P, N, _ = shell_sites(sq, lob, n, rng); C = put_cards(sq, A, P, N, sp["cells"] if lod < 1 else sp["cells"] + sp["tufts"] if lod == 1 else sp["tufts"], sp["w"] if lod < 1 else tuple(sp["w"]) + (0.8,) if lod == 1 else (1,), rng, sp["size"] if lod == 0 else (0.75, 1.05), None if lod == 0 else 2)
        M = C.mesh(A, k); D, _ = dome_normal(M["P"], R); F = np.where((M["F"] * D).sum(1, keepdims=True) < 0, -M["F"], M["F"]); own = sp["own"] * (1, 0.8, 0.5)[lod]; out.append(part(M["P"], norm(D * (1 - own) + F * own + rng.normal(size=(len(C.rows), 3))[M["own"]] * 0.16), M["UV"], M["T"], M["H"], 0.10 + 0.70 * M["H"] ** 1.3, np.array([q[10] for q in C.rows])[M["own"]])); return out
    return f


# ================================================================================================ dead wood
def bend(P, amp, seed, freq=1.2):
    s = np.linspace(0, 1, len(P)); r = np.random.default_rng(seed); q = P.copy()
    for k in range(1, 4):
        q[:, 1] += amp / k * math.sin(1) * np.sin(s * TAU * freq * k / 2 + r.uniform(0, TAU)); q[:, 2] += amp / k * 0.5 * np.sin(s * TAU * freq * k / 2 + r.uniform(0, TAU))
    return q


def lumpy(q, axis, amp, cell, seed, crease=0.0):
    """Push a tube in and out with noise that depends only on the place, so every level gets the same shape."""
    import dk
    d = dk.fbm3(q["P"] / cell, 4, seed=seed); q["P"] = q["P"] + q["N"] * (d * amp)[:, None]; return q


def reshade(q, flip=False):
    """Normals of a tube from its real surface, equal on both sides of the seam."""
    _, inv = np.unique(np.round(q["P"], 5), axis=0, return_inverse=True); inv = inv.ravel(); f = np.cross(q["P"][q["T"][:, 1]] - q["P"][q["T"][:, 0]], q["P"][q["T"][:, 2]] - q["P"][q["T"][:, 0]]); n = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(n, inv[q["T"][:, k]], f)
    n = norm(n)[inv]; s = np.sign((n * q["N"]).sum(1).mean()) or 1.0; q["T"] = q["T"][:, ::-1] if s < 0 else q["T"]; q["N"] = n * s; return q


def face(A, nm, ring, bulge, seed, rough=0.0, inner=True, zoom=0.47):
    """Closes the end of a trunk: a ring of points toward a middle that may be splintered."""
    c = ring.mean(0); n = len(ring); r = A.strip[nm]; m = np.array([(r[0] + r[1]) / 2, (r[2] + r[3]) / 2]); e = np.array([r[1] - r[0], r[3] - r[2]]) * zoom; a = np.arange(n) / n * TAU; uv = lambda k: m + np.stack([np.cos(a), np.sin(a)], 1) * e * k; rng = np.random.default_rng(seed); ax = np.asarray(bulge, float); V, UV, T = [ring], [uv(1.0)], []
    if inner:
        V.append(lerp(ring, c, 0.55) + ax * (0.6 + rough * rng.uniform(-1, 1, (n, 1)))); UV.append(uv(0.45)); T += [t for i in range(n) for t in ([i, (i + 1) % n, n + (i + 1) % n], [i, n + (i + 1) % n, n + i])]
    b = n if inner else 0; V.append((c + ax)[None]); UV.append(m[None]); T += [[b + i, b + (i + 1) % n, len(ring) * (2 if inner else 1)] for i in range(n)]; V = np.concatenate(V); T = np.array(T); q = part(V, np.tile(norm(ax if np.linalg.norm(ax) > 0 else (0, 0, 1)), (len(V), 1)), np.concatenate(UV), T); N = vertex_normals(V, T); s = np.sign((N * q["N"]).sum(1).mean()); q["N"] = N * s; q["T"] = T[:, ::-1] if s < 0 else T; return q


def ring_of(q, row, sides):
    return q["P"][row * (sides + 1):row * (sides + 1) + sides]


def log_a(A, lod, k=1.0):
    s_, g = ((17, 24), (9, 10), (5, 2))[lod]; x = np.linspace(-1.36, 1.30, g + 1); P = bend(np.stack([x, 0 * x, 0 * x + 0.20], 1), 0.05, 4); R = np.interp(x, [-1.4, -1.1, 0.2, 1.4], [0.275, 0.235, 0.205, 0.175]); q = reshade(lumpy(stick(A, P, R, s_, "bark", (0.02, 1.92)), 0, 0.055, 0.30, 5)); q["T"] = q["T"]; out = [q]
    out.append(face(A, "rings", ring_of(q, g, s_), (0.012, 0, 0), 3, 0.0, lod == 0)); out.append(face(A, "drift", ring_of(q, 0, s_), (-0.10 if lod < 2 else -0.05, 0, 0.02), 5, 0.55, lod == 0, 0.30))
    for (x0, az, el, L, r, sd) in ((0.45, 1.2, 50, 0.36, 0.055, 7), (-0.35, -1.9, 38, 0.24, 0.045, 9), (0.95, -0.9, 62, 0.13, 0.05, 11))[:(3, 2, 0)[lod]]:
        b = np.array([x0, 0, 0.21]); d = np.array([math.cos(az) * math.cos(math.radians(el)) * 0.4, math.sin(az) * math.cos(math.radians(el)), math.sin(math.radians(el))]); d = norm(d); n = (4, 2)[lod]; S = bend(np.linspace(b + d * 0.08, b + d * (0.17 + L), n + 1), 0.012, sd); w = (8, 4)[lod]; q = reshade(lumpy(stick(A, S, np.linspace(r * 1.5, r * 0.75, n + 1), w, "bark", (0, 0.35)), 0, 0.012, 0.09, sd)); out += [q, face(A, "drift", ring_of(q, n, w), d * 0.035, sd, 0.9, False, 0.12)]
    return out + (skirt(A, lod, 6, 0.24, 1.25, 33, k) if lod < 2 else [])


def skirt(A, lod, n, ry, rx, seed, k=1.0, ferns=2):
    """Grass and a small fern that have grown up against dead wood or a stone."""
    rng = np.random.default_rng(seed); C = Cards(); out = []
    for i in range(n * (2 if lod == 0 else 1)):
        a = rng.uniform(0, TAU); p = np.array([math.cos(a) * rx, math.sin(a) * ry, -0.02]) * (rng.uniform(0.85, 1.05), 1.0, 1); d = norm(np.array([math.cos(a) * 0.2, math.sin(a) * 0.35, 1]) + rng.normal(size=3) * 0.1); C.add(p, d, norm(np.array([0.3 * math.cos(a), math.sin(a), 0]) + rng.normal(size=3) * 0.4), rng.uniform(0.18, 0.34), "grass", 1 if lod == 0 else 2, 0, 0.2 if lod == 0 else 0, 0, 0, rng.random())
    for j in range(ferns if lod < 2 else 0):
        c = np.array([(-0.5, 0.62)[j] * rx, (1, -1)[j] * ry * 1.02, 0])
        for i in range((7, 4)[lod]):
            az = i * 2.39996 + j; L = rng.uniform(0.18, 0.30); P = arc(c, az, rng.uniform(35, 75), L, 1.0, rng, 8); out.append(ribbon(cut(P, (3, 2)[lod]), L * 0.48, norm(np.array([math.cos(az) * 0.3, math.sin(az) * 0.3, 1.0])), A.strip["fern_1"], flutter=0.4, phase=rng.random(), inset=0))
    return out + cards(A, C, 1.0, lambda P: norm(P * (0.3, 1, 0) + (0, 0, 0.35)), 0.6, 0.5)


def stump(A, lod, k=1.0):
    s_ = (26, 13, 7)[lod]; z = np.array(((-0.12, 0.0, 0.05, 0.11, 0.19, 0.30, 0.41, 0.47), (-0.10, 0.03, 0.14, 0.46), (-0.05, 0.12, 0.46))[lod]); a = np.arange(s_ + 1) / s_ * TAU; r0 = np.interp(z, [-0.15, 0.0, 0.10, 0.22, 0.47], [0.40, 0.335, 0.285, 0.262, 0.245]); root = np.interp(z, [-0.15, 0, 0.12, 0.3, 0.47], [0.30, 0.24, 0.12, 0.03, 0.0]); lobe = 0.5 + 0.5 * np.cos(a * 5 + 0.7 * np.sin(a) + 0.4); lobe = lobe ** 1.5 * (0.75 + 0.35 * np.sin(a * 2 + 1)); r = r0[:, None] * (1 - 0.10 * (root > 0.05)[:, None]) + root[:, None] * lobe[None] * 0.46
    V = np.stack([np.cos(a)[None] * r, np.sin(a)[None] * r, z[:, None] * np.ones((1, s_ + 1)) + (0.045 * np.sin(a + 0.6))[None] * smoothstep(0.30, 0.47, z)[:, None]], -1); m = len(z); i = np.arange(m - 1)[:, None] * (s_ + 1) + np.arange(s_)[None]; q4 = np.stack([i, i + 1, i + s_ + 2, i + s_ + 1], -1).reshape(-1, 4); st = A.strip["bark"]; u = np.tile(np.arange(s_ + 1) / s_, m); v = np.repeat((z + 0.12) / 1.4, s_ + 1)
    q = part(V.reshape(-1, 3), np.tile(np.stack([np.cos(a), np.sin(a), 0 * a], 1), (m, 1)), np.stack([st[0] + (0.01 + 0.98 * u) * (st[1] - st[0]), st[2] + (0.02 + v) * (st[3] - st[2])], 1), np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]])); q = reshade(lumpy(q, 0, 0.035, 0.16, 8)); top = ring_of(q, m - 1, s_); out = [q, face(A, "rings", top, (0, 0, 0.006), 4, 0.0, lod == 0, 0.46)]
    if lod < 2:
        out += skirt(A, lod, 7, 0.40, 0.40, 35, k)
    return out


def driftwood(A, lod, k=1.0):
    s_, g = ((11, 16), (6, 7), (4, 3))[lod]; P = catmull(np.array([(-0.92, 0.02, 0.17), (-0.55, -0.05, 0.13), (-0.1, 0.06, 0.09), (0.35, -0.02, 0.10), (0.72, 0.08, 0.17), (1.0, 0.05, 0.27)]), 0.02); R = lambda s: np.interp(s, [0, 0.08, 0.3, 0.7, 1], [0.135, 0.120, 0.095, 0.070, 0.022]); p = cut(P, g); q = reshade(lumpy(stick(A, p, R(np.linspace(0, 1, g + 1)), s_, "drift", (0, 2.0)), 0, 0.045, 0.16, 5)); out = [q]
    if lod < 2:
        out.append(face(A, "drift", ring_of(q, 0, s_), (-0.05, 0, 0.01), 5, 0.8, False, 0.2))
    arms = [((-0.86, 0.02, 0.18), (-0.98, 0.20, 0.30), (-0.94, 0.27, 0.40), 0.055), ((-0.88, 0.0, 0.16), (-1.0, -0.18, 0.12), (-0.98, -0.29, 0.03), 0.060), ((-0.86, 0.0, 0.2), (-0.97, -0.08, 0.32), (-0.90, -0.14, 0.40), 0.050), ((-0.88, 0.04, 0.14), (-0.99, 0.16, 0.08), (-0.99, 0.27, 0.0), 0.05), ((0.10, 0.05, 0.10), (0.28, 0.17, 0.17), (0.55, 0.26, 0.19), 0.048), ((0.45, 0.0, 0.11), (0.62, -0.13, 0.08), (0.88, -0.20, 0.09), 0.036), ((-0.35, -0.02, 0.12), (-0.28, -0.12, 0.22), (-0.10, -0.17, 0.27), 0.034)]
    for i, (a, b, c, r) in enumerate(arms[:(7, 5, 2)[lod]]):
        n = (5, 2, 1)[lod]; w = (7, 4, 3)[lod]; Q = cut(catmull(np.array([a, b, c], float), 0.02), n); q = reshade(lumpy(stick(A, Q, np.linspace(r, r * 0.22, n + 1), w, "drift", (0.13 * i, 0.13 * i + 0.4), cap=lod == 0, around=0.5), 0, 0.012, 0.08, 9 + i)); out.append(q)
    return out


def branch_litter(A, lod, k=1.0):
    rng = np.random.default_rng(51); out = []; C = Cards(); ends = []

    def limb(p, az, L, r, lv, z):
        n = (6, 3, 1)[lod] if lv == 2 else (3, 2, 1)[lod]; s = np.linspace(0, 1, n + 1); a = az + 0.30 * np.sin(s * 3 + p[0] * 9) * s; P = np.stack([p[0] + np.cos(a) * s * L, p[1] + np.sin(a) * s * L, z + r + 0.025 * np.sin(s * 5 + az) * (lv > 0) + 0.04 * s * (lv == 2)], 1); P[:, 2] = np.maximum(P[:, 2], r * 0.7); out.append(reshade(lumpy(stick(A, P, np.linspace(r, r * 0.45, n + 1), ((5, 3, 3), (4, 3, 3), (6, 4, 3))[lv][lod], "stem" if lv < 2 else "drift", (0.1, 0.1 + L * 0.8), cap=False, around=1), 0, 0.004, 0.05, 3))); ends.append((P, lv))
        if lv > 0 and lod < 2 or lv == 2:
            for j in range((4, 2, 1)[lod] if lv == 2 else (2, 1)[lod]):
                f = (j + 0.8) / 4.3 if lv == 2 else (j + 1) / 4; q = np.array([np.interp(f, s, P[:, c]) for c in range(3)]); limb(q, az + (1 if j % 2 else -1) * rng.uniform(0.45, 0.95), L * rng.uniform(0.28, 0.46), r * 0.55, lv - 1, max(q[2] - 0.01, 0))
    for p, az, L, r in (((-0.62, -0.16), 0.25, 1.10, 0.021), ((0.45, -0.50), 2.35, 0.85, 0.016), ((-0.30, 0.48), -0.55, 0.70, 0.013))[:(3, 3, 2)[lod]]:
        limb(np.array(p), az, L, r, 2, 0.0)
    out.append(ground_mat(A, "litter", (0.05, 0), 0.52, 0.7, (3, 1, 1)[lod], 0, rng, 0, hh=lambda X, Y: 0 * X + 0.008))
    m = (128, 70, 14)[lod]
    for i in range(m):
        x, y = rng.normal(size=2) * 0.30; x, y = np.clip((x, y), -0.66, 0.66); a = rng.uniform(0, TAU); z = rng.uniform(0.006, 0.02)
        if i % 3 and ends:
            P, lv = ends[rng.integers(len(ends))]; f = rng.uniform(0.3, 1); q = np.array([np.interp(f, np.linspace(0, 1, len(P)), P[:, c]) for c in range(3)]); x, y, z = q + (rng.normal(0, 0.02), rng.normal(0, 0.02), rng.uniform(0.0, 0.025))
        nm = ("lone_1", "lone_3", "lone_2")[rng.choice(3, p=(0.45, 0.4, 0.15))]; C.add(np.array([x, y, max(z, 0.006)]), norm(np.array([math.cos(a), math.sin(a), rng.uniform(-0.05, 0.35)])), norm(np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), 1.0])), A.cells[nm]["size"] * rng.uniform(0.8, 1.15) * k * (1, 1.2, 1.6)[lod], nm, 2, 0, 0, 0, 0, rng.random())
    return out + cards(A, C, 1.0, None, 0.55, 0.1)


def leaf_litter(A, lod, k=1.0):
    rng = np.random.default_rng(61); hh = lambda z: (lambda X, Y: z + 0.003 * np.sin(X * 11) * np.cos(Y * 9)); out = [ground_mat(A, "litter", (-0.06, 0.05), 0.60, 0.3, (3, 1, 1)[lod], 0, rng, 0, hh=hh(0.008)), ground_mat(A, "litter", (0.10, -0.10), 0.52, 2.1, (3, 1, 1)[lod], 0, rng, 0, hh=hh(0.014))][:(2, 2, 2)[lod]]; C = Cards()
    for i in range((190, 70, 14)[lod]):
        r = 0.30 * rng.normal(size=2); r = np.clip(r, -0.64, 0.64); a = rng.uniform(0, TAU); nm = ("lone_1", "lone_3", "lone_2")[rng.choice(3, p=(0.40, 0.35, 0.25))]; C.add(np.array([*r, rng.uniform(0.010, 0.020)]), norm(np.array([math.cos(a), math.sin(a), rng.uniform(-0.06, 0.30)])), norm(np.array([rng.normal(0, 0.28), rng.normal(0, 0.28), 1.0])), A.cells[nm]["size"] * rng.uniform(0.85, 1.2) * k * (1, 1.2, 1.35)[lod], nm, 1 if lod == 0 else 2, 0, rng.uniform(-0.35, 0.45) if lod == 0 else 0, 0, 0, rng.random())
    return out + cards(A, C, 1.0, None, 0.5, 0.12)


# ================================================================================================ the mossy rock: one unique map
def rock_shape(D):
    """Radius along unit directions: a split sandstone boulder with flat faces and soft edges."""
    import dk
    r = np.full(len(D), 9.0); pl = sphere_dirs(17) + np.random.default_rng(6).normal(size=(17, 3)) * 0.32; pl = norm(pl); off = np.random.default_rng(7).uniform(0.80, 1.06, 17)
    x = D @ pl.T; q = np.where(x > 0.08, off / np.maximum(x, 0.08), 9.0); r = -np.log(np.exp(-q * 14).sum(1)) / 14; P = D * r[:, None]; r = r + 0.085 * dk.fbm3(P * 1.7, 4, seed=3) + 0.055 * dk.ridged3(P * 2.6 + 5, 5, seed=5) + 0.022 * dk.fbm3(P * 7, 3, seed=6) - 0.03 - 0.05 * np.exp(-((P @ norm((0.5, 0.3, 1.0)) - 0.18 + 0.06 * dk.fbm3(P * 3, 3, seed=9)) / 0.035) ** 2); return r


def rock(A, C):
    import dk, bpy
    from scipy.spatial import cKDTree
    from trees_lib import raster_ortho
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1); hi = bpy.context.object; D = norm(dk.verts_of(hi)); V = D * rock_shape(D)[:, None] * (0.60, 0.49, 0.44); V[:, 2] += 0.17; dk.set_verts(hi, V); hi.data.update(); T = np.array([p.vertices[:] for p in hi.data.polygons]); NV = vertex_normals(V, T); tree = cKDTree(V)
    lo = dk.lod(hi, "rock_mossy_LOD0", 1490 / len(T)); dk.smart_uv(lo, 60, 0.012); r = A.strip["rock"]; e = 3 / ATLAS; n = SIZES["rock"][0] * U; objs = [lo, dk.lod(lo, "rock_mossy_LOD1", 0.265), dk.lod(lo, "rock_mossy_LOD2", 0.027)]; bpy.data.objects.remove(hi); bpy.context.view_layer.update()
    me = lo.data; me.calc_loop_triangles(); LT = np.array([t.loops[:] for t in me.loop_triangles]); LV = np.array([l.vertex_index for l in me.loops]); P = dk.verts_of(lo)[LV]; uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2); N0 = dk.normals_of(lo)[LV]
    tid, b1, b2, _, _ = raster_ortho(np.concatenate([uv, 0 * uv[:, :1]], 1).astype(np.float32), LT, n, n, 0.0, 1.0, n, n); 
    from scipy.ndimage import distance_transform_edt
    ix = distance_transform_edt(tid < 0, return_distances=False, return_indices=True); tid, b1, b2 = tid[ix[0], ix[1]], b1[ix[0], ix[1]], b2[ix[0], ix[1]]; f = LT[tid]; ip = lambda a: a[f[..., 0]] * (1 - b1 - b2)[..., None] + a[f[..., 1]] * b1[..., None] + a[f[..., 2]] * b2[..., None]; Q = ip(P).reshape(-1, 3); Nl = norm(ip(N0)).reshape(-1, 3)
    d, i = tree.query(Q, k=4); w = 1 / (d + 1e-4); Nh = norm((NV[i] * w[..., None]).sum(1)); fine = dk.fbm3(Q * 26, 4, seed=21); mid = dk.fbm3(Q * 6, 4, seed=22); big = dk.fbm3(Q * 2.2, 3, seed=23)
    grad = np.stack([dk.fbm3(Q * 26 + np.eye(3)[k] * 0.08, 4, seed=21) - fine for k in range(3)], 1) / 0.08; Nh = norm(Nh - 0.17 * (grad - (grad * Nh).sum(1, keepdims=True) * Nh))
    E1, E2 = P[LT[:, 1]] - P[LT[:, 0]], P[LT[:, 2]] - P[LT[:, 0]]; u1, u2 = uv[LT[:, 1]] - uv[LT[:, 0]], uv[LT[:, 2]] - uv[LT[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-12, 1e-12, det); tu = (E1 * u2[:, 1:] - E2 * u1[:, 1:]) / det[:, None]; tv = (E2 * u1[:, :1] - E1 * u2[:, :1]) / det[:, None]; t = tid.ravel(); tx = norm(tu[t] - Nl * (tu[t] * Nl).sum(1, keepdims=True)); bt = np.cross(Nl, tx); bt *= np.where((bt * tv[t]).sum(1, keepdims=True) < 0, -1, 1); nm = norm(np.stack([(Nh * tx).sum(1), (Nh * bt).sum(1), np.maximum((Nh * Nl).sum(1), 0.15)], 1))
    G = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], np.float32); ao = ambient(np.concatenate([V, G]).astype(np.float32), np.concatenate([T, len(V) + np.array([[0, 1, 2], [0, 2, 3]])]), (Q + Nl * 0.01).astype(np.float32), Nh.astype(np.float32), sphere_dirs(96).astype(np.float32), 512, 0.012, np.float32([0, 0, 0.1]), 1.2); lay = np.sin(Q[:, 2] * 34 + 3 * mid + 2 * Q[:, 0])
    c = lerp(lin(128, 108, 82), lin(182, 154, 116), np.clip(0.5 + 0.6 * mid + 0.35 * big + 0.08 * lay, 0, 1)[:, None]) * (1 + 0.22 * fine)[:, None]; c = lerp(c, lin(150, 104, 66), (0.35 * smoothstep(0.1, 0.5, big))[:, None]); lich = smoothstep(0.10, 0.24, dk.fbm3(Q * 9 + 3, 4, seed=31)) * smoothstep(-0.2, 0.4, Nh[:, 2] + 0.3 * mid); c = lerp(c, lin(172, 172, 140) * (1 + 0.3 * fine)[:, None], (0.70 * lich)[:, None])
    moss = smoothstep(0.25, 0.75, Nh[:, 2] * 0.75 + 0.35 * Nh[:, 1] + 0.95 * dk.fbm3(Q * 3.4 + 9, 5, seed=33) + 0.25 * (1 - ao)); tuft = dk.fbm3(Q * 60, 2, seed=35); c = lerp(c, lerp(lin(62, 72, 30), lin(122, 126, 54), np.clip(0.5 + 0.9 * tuft + 0.4 * mid, 0, 1)[:, None]), (0.92 * moss)[:, None]); c = lerp(c, lin(104, 82, 56), (0.6 * smoothstep(0.10, -0.03, Q[:, 2]))[:, None]); nm = norm(nm + np.stack([dk.fbm3(Q * 70 + 7, 2, seed=36) * 0.5, dk.fbm3(Q * 70 + 17, 2, seed=37) * 0.5, 0 * tuft], 1) * moss[:, None])
    sh = lambda a: a.reshape(n, n, *a.shape[1:]); C["rock"] = dict(rgb=enc(np.clip(sh(c), 0, 1)), a=np.ones((n, n), np.float32), n=sh(nm), ao=np.clip(0.12 + 0.95 * sh(ao), 0, 1), rough=np.clip(sh(0.84 + 0.1 * moss + 0.1 * fine), 0.4, 0.97), trans=np.zeros((n, n)))
    for o in objs:                                      # into the shared atlas
        L = o.data.uv_layers.active.data; q = np.empty(len(L) * 2); L.foreach_get("uv", q); q = q.reshape(-1, 2); q[:, 0] = r[0] + e + q[:, 0] * (r[1] - r[0] - 2 * e); q[:, 1] = r[2] + e + q[:, 1] * (r[3] - r[2] - 2 * e); L.foreach_set("uv", q.ravel()); dk.set_colors_from_vertex(o.data, np.ones((len(o.data.vertices), 4)))
    return objs


# ================================================================================================ build
MAKE = dict(pampas=pampas, iceplant_a=iceplant("a"), iceplant_b=iceplant("b"), ceanothus=bush("ceanothus"), manzanita=bush("manzanita"), fern=fern, reeds=reeds, weed_a=weed_a, weed_b=weed_b, log_a=log_a, stump=stump, driftwood=driftwood, branch_litter=branch_litter, leaf_litter=leaf_litter)
SWAY = dict(pampas=0.9, ceanothus=0.45, manzanita=0.30, fern=0.5, reeds=0.9, weed_a=0.6, weed_b=0.6); LOW = ("iceplant_a", "iceplant_b", "weed_a", "weed_b", "branch_litter", "leaf_litter"); WOOD = ("log_a", "stump", "driftwood", "branch_litter"); FLOOR = dict(leaf_litter=0.62, iceplant_a=0.40, iceplant_b=0.40, pampas=0.16)


def finish(name, M, grid, solid):
    """Occlusion, sway, phase -> COLOR_0."""
    top = 0.05 + M["P"][:, 2].max(); z = np.clip(M["P"][:, 2] / top, 0, 1)
    if solid is not None:
        V, T = solid; G = np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], np.float32); Q = M["P"] + M["N"] * 0.02; Q[:, 2] = np.maximum(Q[:, 2], 0.012); ao = 0.15 + 0.85 * ambient(np.concatenate([V, G]).astype(np.float32), np.concatenate([T, len(V) + np.array([[0, 1, 2], [0, 2, 3]])]), Q.astype(np.float32), M["N"].astype(np.float32), sphere_dirs(64).astype(np.float32), 384, 0.02, np.float32([0, 0, 0.2]), 1.7)
    else:
        f = FLOOR.get(name, 0.14); ao = shade_ao(M["P"] + M["N"] * 0.03, M["N"], grid, floor=f) if name != "leaf_litter" else np.ones(len(M["P"])); ao = np.maximum(ao, f)
    sw = SWAY.get(name, 0.0); M["C"] = np.stack([np.clip(M["W"] * (1 if sw or name.startswith("ice") else 0.4), 0, 1), np.clip(sw * z ** 1.4, 0, 1), np.clip(ao, 0, 1), M["O"]], 1); M["mat"] = np.zeros(len(M["T"]), int); return M


LIFT = dict(pampas=(1.15, 1.18, 1.25), reeds=(1.2, 1.2, 1.2), ceanothus=(1.30, 1.28, 1.45), manzanita=(1.10, 1.10, 1.10))      # makes up for light that crossing cards lose against a real crown


def view(M, tex, az, w, h, wpx, hpx, z0=-0.03, top=False, tone=(1, 1, 1)):
    """A baked far view in atlas texels (top = from above)."""
    M = dict(M); M["mat"] = np.ones(len(M["T"]), int)
    if top:
        P, N = M["P"], M["N"]; M["P"] = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1); M["N"] = np.stack([N[:, 0], -N[:, 2], N[:, 1]], 1)
    zero = (np.zeros((4, 4, 4), np.float32), np.array([-9.0, -9, -9]), 6.0, 0); g = 3; pxm = min((wpx - 2 * g) / w, (hpx - 2 * g) / h); W, H = int(w * pxm), int(h * pxm); c = bake_view(M, tex, az, W, H, pxm, -w / 2, z0 + h, zero, shade_ao=0.20); c["rgb"] = enc(np.clip(c["rgb"], 0, 1) ** 2.2 * np.array(tone)); out = {}
    for q, v in c.items():                              # centred on the foot of the plant, padded to the field
        f = np.zeros((hpx, wpx) + v.shape[2:], np.float32); f[hpx - g - H:hpx - g, (wpx - W) // 2:(wpx - W) // 2 + W] = v; out[q] = f
    out["n"][..., 2] = np.where(out["a"] > 0, out["n"][..., 2], 1); return out, (wpx / pxm, hpx / pxm, g / pxm)


def build(blend=True, only=None):
    import dk
    t0 = time.time(); C = pickle.load(open(f"{WORK}/cells_nature.pkl", "rb")); dk.reset(); A = NatAtlas(C); stone = rock(A, C) if not only or "rock_mossy" in only else []; A = NatAtlas(C); tex = A.tex(); G = {}; L0 = {}; dims = {}; print(f"atlas and rock {time.time() - t0:.0f}s", flush=True)
    for name in [q for q in MAKE if not only or q in only]:
        M = join(MAKE[name](A, 0)); solid = None; grid = None
        if name in WOOD:
            solid = (M["P"].copy(), M["T"].copy())
        else:
            grid = density_grid([(M, None)], A, cell=0.05 if name in LOW or name == "fern" else 0.08, k=0.5)
        G[name] = (grid, solid); L0[name] = finish(name, M, grid, solid)
    # far pictures
    for nm, src, az, w, h, top in (("v_pampas", "pampas", 0.4, 2.2, 2.62, False), ("v_reeds", "reeds", 0.4, 1.3, 1.95, False), ("v_ceanothus", "ceanothus", 0.4, 2.12, 1.68, False), ("v_manzanita", "manzanita", 0.4, 2.36, 1.86, False), ("v_ice_a", "iceplant_a", 0, 1.56, 1.56, True), ("v_ice_b", "iceplant_b", 0, 1.56, 1.56, True)):
        if src in L0:
            c, d = view(L0[src], tex, az, w, h, *(q * U for q in SIZES[nm]), z0=-w / 2 if top else -0.03, top=top, tone=LIFT.get(src, (1.2, 1.0, 1.35))); C[nm] = c; dims[nm] = d
            if top:                                     # a square cut: centre it in height as well
                C[nm] = c
    A = NatAtlas(C); tex = A.tex(); print("far views", {k: tuple(np.round(v, 2)) for k, v in dims.items()}, f"{time.time() - t0:.0f}s", flush=True); BILL.update(dims); obs = []
    A.finish(f"{WORK}/nature", 82, 84, 78); f = f"{WORK}/nature"; mat = [dk.material("leaves", f + "_b.webp", f + "_n.jpg", f + "_o.jpg", shader="foliage", cutout=True, two_sided=True)]; rk = dk.material("rock", f + "_b.webp", f + "_n.jpg", f + "_o.jpg", shader="rock")
    for name in L0:
        px = SMALL if name in LOW else NEAR; box = bounds(L0[name]); Ls = [L0[name]]; info = []
        for l in (1, 2):
            want = np.mean([q.mean() for q in coverage(L0[name], tex, box, px[l - 1])])

            def mk(k):
                M = join(MAKE[name](A, l, k)); M["mat"] = np.zeros(len(M["T"]), int); return M
            k = 1.0
            if name not in ("log_a", "stump", "driftwood", "leaf_litter", "branch_litter"):
                lo, hi = 0.5, 2.2
                for _ in range(6):
                    k = 0.5 * (lo + hi); c = np.mean([q.mean() for q in coverage(mk(k), tex, box, px[l - 1])]); lo, hi = (k, hi) if c < want else (lo, k)
                info.append(f"x {k:.2f} cover {c:.3f} of {want:.3f}")
            Ls.append(finish(name, mk(k), *G[name]))
        o = [to_object(f"{name}_LOD{i}", M, mat) for i, M in enumerate(Ls)]; obs += o; P = L0[name]["P"]; print(f"{name:14s} tris {[dk.tris(q) for q in o]}  x {P[:, 0].min():.2f}..{P[:, 0].max():.2f}  y {P[:, 1].min():.2f}..{P[:, 1].max():.2f}  z {P[:, 2].min():.2f}..{P[:, 2].max():.2f}  {info}  {time.time() - t0:.0f}s", flush=True)
    if not only or "rock_mossy" in only:
        for o in stone:
            dk.set_material(o, rk); obs.append(o)
        print("rock_mossy", [dk.tris(o) for o in stone])
    path = slim(dk.export_glb(f"{WORK}/part.glb" if only else "nature.glb", obs)); print(f"built {path}: {os.path.getsize(path) / 1e6:.2f} MB  {time.time() - t0:.0f}s", flush=True)
    if blend and not only:
        for i, o in enumerate(obs):
            hide = not o.name.endswith("LOD0"); o.hide_set(hide); o.hide_render = hide; o.location = ((i // 3 % 5) * 3.2, (i // 15) * 3.2, 0)
        dk.save_blend("nature.blend")


BILL = {}
_bill = billboards


def billboards(A, nm, w, h, n, k=1.0, up=0.55, z=-0.03):
    if nm in BILL:                                      # the exact size of the baked field
        w, h, g = BILL[nm]; z = -0.03 - g
    return _bill(A, nm, w, h, n, k, up, z)


# ================================================================================================ looking at them
DIST = dict(pampas=(5.6, 1.25), iceplant_a=(2.4, 0.05), iceplant_b=(2.4, 0.05), ceanothus=(4.0, 0.72), manzanita=(4.2, 0.80), fern=(2.0, 0.30), reeds=(4.0, 0.92), weed_a=(1.6, 0.26), weed_b=(1.6, 0.26), log_a=(3.8, 0.2), stump=(1.9, 0.2), driftwood=(2.7, 0.15), branch_litter=(2.2, 0.0), leaf_litter=(2.0, 0.0), rock_mossy=(2.1, 0.2))


def look(names, file=None, views=((0, 20, 60), (0, 200, 40), (0, 110, 190), (1, 20, 60), (2, 20, 60)), res=(330, 270), out=None):
    import trees_view as V, dk
    from PIL import Image
    f = file or os.path.join(dk.MODELS, "nature.glb"); sc = V.Scene(); ims, lab = [], []
    for nm in names:
        d, h = DIST[nm]
        for lod, az, sun in views:
            sc.clear(); sc.add(f, f"{nm}_LOD{lod}"); ims.append(sc.render(V.orbit(az, d, 1.15), (0, h, 0), res, 42, sun)); lab.append(f"{nm} LOD{lod} {az} sun {sun}")
    p = V.grid(ims, len(views), out or f"{WORK}/nature_look.png", lab); im = Image.open(p); im.resize((1000, im.height * 1000 // im.width), Image.LANCZOS).save(p); return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"; names = [a for a in sys.argv[2:] if a in DIST]
    if cmd == "build":
        build("noblend" not in sys.argv, names or None)
    if cmd == "look":
        n = names or list(DIST)
        if "near" in sys.argv:
            DIST.update({q: (d * 0.72, h) for q, (d, h) in DIST.items()}); look(n, None, ((0, 20, 60), (0, 200, 25), (2, 20, 60)), (480, 380), f"{WORK}/nature_near.png"); sys.exit()
        half = len(n) if len(n) < 9 else 8; f = f"{WORK}/part.glb" if "part" in sys.argv else None; look(n[:half], f)
        if n[half:]:
            look(n[half:], f, out=f"{WORK}/nature_look2.png")
    if cmd == "scene":                                  # a path traced corner of the land with everything in it: sun behind and ahead
        from trees import cycles
        rng = np.random.default_rng(8); spots = []; put = lambda n, x, y, k=1.0, r=None: spots.append((n + "_LOD0", x, y, rng.uniform(0, 360) if r is None else r, k))
        for n, x, y, k in (("pampas", 5.2, 3.5, 1), ("pampas", 6.6, 5.0, 0.85), ("pampas", 5.8, 8.5, 1.1), ("ceanothus", -5.4, 6.0, 1.05), ("manzanita", -5.6, 2.2, 1), ("ceanothus", 7.6, 0.8, 0.9), ("manzanita", -6.4, 10, 1.1), ("reeds", 4.5, -0.6, 0.8), ("fern", -4.4, -0.4, 1), ("fern", -4.9, 3.9, 0.9), ("rock_mossy", -4.0, 0.7, 1.0), ("log_a", -4.6, -2.0, 0.9), ("stump", 4.4, 1.0, 1), ("driftwood", 4.8, -3.0, 1), ("branch_litter", -3.1, -2.6, 1)):
            put(n, x, y, k)
        for i in range(26):
            sd = 1 if i % 2 else -1; y = -4.5 + i * 0.55; put(("weed_a", "weed_b", "leaf_litter", "iceplant_a", "iceplant_b", "leaf_litter", "branch_litter")[i % 7], sd * (2.9 if i % 7 in (2, 5) else rng.uniform(3.2, 4.2)), y, rng.uniform(0.8, 1.15))
        put("cow_a", -9.5, 14, 1, 60); put("cow_b", 9.5, 15, 1, 290); put("horse", -4.2, 17, 1, 200); put("deer", 4.6, 12.5, 1, 330); put("dog", 2.7, 0.4, 1, 20); put("pelican", 3.3, -2.0, 1, -40)
        for sun in (25, 200):
            cycles(("nature.glb", "animals.glb"), spots, f"{WORK}/scene_{sun}.png", views=((0, 1.5),), dist=9.5, aim=1.05, res=(1000, 520), samples=16, lens=26, sun=sun, cols=1, road=5.6)
        from PIL import Image
        ims = [Image.open(f"{WORK}/scene_{q}.png") for q in (25, 200)]; o = Image.new("RGB", (1000, 1040)); o.paste(ims[0], (0, 0)); o.paste(ims[1], (0, 520)); o.save(f"{WORK}/scene.png")
    if cmd == "match":
        import dk
        SH.DIST.update(DIST); names = names or [n for n in DIST]; keep = os.path.join; import trees_view as V; sc = V.Scene(); f = keep(dk.MODELS, "nature.glb")
        for nm in names:
            for l, px in ((1, (SMALL if nm in LOW else NEAR)[0]), (2, (SMALL if nm in LOW else NEAR)[1])):
                d = 1080 / (2 * px * math.tan(math.radians(30))); res = (400, 330) if l == 1 else (150, 130); fov = math.degrees(2 * math.atan(res[1] / 2 / (px * d))); row = []
                for off in (15, 90, 165):
                    r = []
                    for lod in (0, l):
                        sc.clear(); sc.add(f, f"{nm}_LOD{lod}"); a = []
                        for az in (30, 150, 270):
                            im = sc.render(V.orbit(az, d, 1.6), (0, DIST[nm][1], 0), res, fov, az + off, raw=True, ss=2, hills=False, sm=768); m = (sc.last >= 0).reshape(res[1], 2, res[0], 2).mean((1, 3)); a.append((m.sum(), (im * (m > 0.99)[..., None]).sum((0, 1)) / max((m > 0.99).sum(), 1)))
                        r.append((np.mean([q[0] for q in a]), np.mean([q[1] for q in a], 0)))
                    row.append(f"{r[1][0] / r[0][0]:.2f} / {np.round(r[1][1] / np.maximum(r[0][1], 1e-6), 2)}")
                print(f"  {nm} LOD{l} cover / light  front {row[0]}  side {row[1]}  back {row[2]}", flush=True)
