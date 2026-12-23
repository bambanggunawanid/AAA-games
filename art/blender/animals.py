"""Farm and coast animals of Duskline, calm poses, short coats -> animals.glb

    python art/blender/animals.py body [names]      implicit body -> dense mesh, LOD0..2 with UVs -> $DK_WORK/an_<name>.pkl
    python art/blender/animals.py paint [names]     coat, relief and occlusion for the shared atlas -> $DK_WORK/ap_<name>.pkl
    python art/blender/animals.py build             atlas, public/assets/models/animals.glb, art/blend/animals.blend
    python art/blender/animals.py shape|look [names]     Workbench-like clay views | game light views of the GLB

A body is a smooth union of elliptical chains: spine, neck, head, limbs, and muscles laid on top.  Points are given as (x, f, z): x to the
animal's left, f forward, z up; Blender's y is -f.  One 2048 atlas (cows and horse 960 each, the others 480, last levels 128), one material `coat`.
"""
import os, sys, math, time, pickle
import numpy as np
from numba import njit, prange
from trees_lib import norm, lerp, smoothstep, sphere_dirs, raster_ortho, ambient, vertex_normals, TAU
from trees_twigs import lin, enc
WORK = os.environ.get("DK_WORK", "/tmp"); ATLAS = 2048
PLACE = dict(cow_a=(0, 0, 960), cow_b=(960, 0, 960), horse=(0, 960, 960), deer=(960, 960, 480), seal=(1440, 960, 480), pelican=(960, 1440, 480), dog=(1440, 1440, 480))
SMALL = {n: (1920, 128 * i, 128) for i, n in enumerate(PLACE)}      # the last levels have their own little pictures
BUDGET = (3950, 1000, 200); X = np.array([1.0, 0, 0])


# ================================================================================================ implicit bodies
class Body:
    """Chains of points (x, f, z, a, b): a = half width along the side vector, b = half height across it.  With `axis` a thick, gently curved
    chain (a trunk, a neck) is cut in slices square to that direction, which keeps it free of creases."""

    def __init__(s, h, floor=True):
        s.seg, s.prim, s.h, s.turns, s.floor, s.eyes = [], [], h, [], floor, []

    def turn(s, pivot, yaw=0.0, pitch=0.0, roll=0.0):
        """Everything added until straight() is turned about pivot (degrees): yaw to the animal's left, pitch up."""
        y, p, r = map(math.radians, (yaw, pitch, roll)); Ry = np.array([[math.cos(y), math.sin(y), 0], [-math.sin(y), math.cos(y), 0], [0, 0, 1]]); Rp = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]]); Rr = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]]); s.turns = [(np.array(pivot, float), Ry @ Rp @ Rr)]

    def straight(s):
        s.turns = []

    def at(s, p):
        p = np.asarray(p, float)
        for c, R in s.turns:
            p = (p - c) @ R.T + c
        return p

    def chain(s, pts, k=0.05, side=X, op=1, step=None, mirror=False, axis=None):
        for m in ((1, -1) if mirror else (1,)):
            Q = np.array(pts, float); S = np.array(side, float); Q[:, 0] *= m; S = S * (m, 1, 1); Q[:, :3] = s.at(Q[:, :3])
            for c, R in s.turns:
                S = S @ R.T
            if len(Q) > 2:                              # smooth curve through the points, radii too
                n = step or (5 if axis is None else 10); t = np.arange((len(Q) - 1) * n + 1) / n; i = np.minimum(t.astype(int), len(Q) - 2); u = (t - i)[:, None]; E = np.vstack([2 * Q[0] - Q[1], Q, 2 * Q[-1] - Q[-2]]); p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
                C = 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3); C[:, 3:] = np.maximum(C[:, 3:], 0.6 * np.minimum(p1, p2)[:, 3:]); Q = C
            ax = (0, 0, 0) if axis is None else norm(s.at(np.array(axis, float) * (m, 1, 1)) - s.at(np.zeros(3))); b = len(s.seg); s.seg += [(*Q[j], *Q[j + 1], *S, *ax) for j in range(len(Q) - 1)]; r = Q[:, 3:].max(); s.prim.append((b, len(s.seg), k, op, *(Q[:, :3].min(0) - r), *(Q[:, :3].max(0) + r)))

    def blob(s, c, r, k=0.05, op=1, mirror=False, tilt=0.0):
        """An ellipsoid (radii along x, f, z), tilt = nose up in degrees."""
        a = math.radians(tilt); d = np.array([0, math.cos(a), math.sin(a)]); c = np.array(c, float); e = max(r[1] - min(r[0], r[2]), 1e-3) * d; s.chain([(*(c - e), r[0], r[2]), (*c, r[0], r[2]), (*(c + e), r[0], r[2])], k, X, op, 3, mirror)

    def eye(s, c, r, mirror=True):
        for m in (1, -1) if mirror else (1,):
            q = s.at(np.array(c, float) * (m, 1, 1)); s.eyes.append((*q, r)); b = len(s.seg); s.seg.append((*q, r, r, *(q + (0, 1e-4, 0)), r, r, 1.0, 0, 0, 0, 0, 0)); s.prim.append((b, b + 1, r * 0.25, 1, *(q - r), *(q + r)))

    def mesh(s):
        from skimage.measure import marching_cubes
        G, R = np.array(s.seg), np.array(s.prim); solid = R[R[:, 3] > 0]; lo = solid[:, 4:7].min(0) - 0.03; hi = solid[:, 7:].max(0) + 0.03; lo[2] = max(lo[2], -2 * s.h) if s.floor else lo[2]; n = np.ceil((hi - lo) / s.h).astype(int) + 2; F = grid_field(G, R, lo, s.h, n); 
        if s.floor:                                     # flat where it touches the ground
            z = lo[2] + np.arange(n[2]) * s.h; F = np.maximum(F, -z[None, None])
        V, T, _, _ = marching_cubes(F, 0.0, spacing=(s.h,) * 3); V = V + lo; V[:, 1] *= -1; N = vertex_normals(V, T); c = V.mean(0)
        if ((V - c) * N).sum(1).mean() < 0:
            T = T[:, ::-1]; N = -N
        return relax(*biggest(V, T))


def relax(V, T, n=8):
    """A few shrink-free smoothing steps take the stairs of the grid away."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(V),) * 2).tocsr(); W = W + W.T; W = diags(1 / np.asarray(W.sum(1)).ravel()) @ W; z = V[:, 2].copy()
    for i in range(n):
        for k in (0.5, -0.52):
            V = V + k * (W @ V - V)
    V[:, 2] = np.where(z < 0.004, z, V[:, 2]); return V, T


def biggest(V, T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, l = connected_components(coo_matrix((np.ones(len(T) * 2), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (len(V),) * 2), False); k = np.bincount(l).argmax()
    if n > 1:
        print("   loose bits dropped:", n - 1, np.sort(np.bincount(l))[-4:-1])
    m = l == k; i = np.cumsum(m) - 1; T = i[T[m[T[:, 0]]]]; return V[m], T


@njit(cache=True, fastmath=True)
def _dist(px, py, pz, G, R):
    D = 1e3
    for q in range(len(R)):
        k = R[q, 2]; gx = max(R[q, 4] - px, 0.0, px - R[q, 7]); gy = max(R[q, 5] - py, 0.0, py - R[q, 8]); gz = max(R[q, 6] - pz, 0.0, pz - R[q, 9]); far = math.sqrt(gx * gx + gy * gy + gz * gz)
        if far > k and far > 0.03 and D < 1e2:
            continue
        m = 1e3
        for j in range(int(R[q, 0]), int(R[q, 1])):
            g = G[j]; tx, ty, tz = g[5] - g[0], g[6] - g[1], g[7] - g[2]; L = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-9; ex, ey, ez = tx, ty, tz; cutm = g[13] * g[13] + g[14] * g[14] + g[15] * g[15] > 0.5
            if cutm:
                L = tx * g[13] + ty * g[14] + tz * g[15]; tx, ty, tz = g[13], g[14], g[15]
            else:
                tx /= L; ty /= L; tz /= L
            rx, ry, rz = px - g[0], py - g[1], pz - g[2]; t = (rx * tx + ry * ty + rz * tz) / L
            if cutm and ((t < 0 and j > int(R[q, 0])) or (t > 1 and j < int(R[q, 1]) - 1)):
                continue
            t = min(max(t, 0.0), 1.0); rx -= ex * t; ry -= ey * t; rz -= ez * t
            sx, sy, sz = g[10], g[11], g[12]; w = sx * tx + sy * ty + sz * tz; sx -= w * tx; sy -= w * ty; sz -= w * tz; w = 1 / (math.sqrt(sx * sx + sy * sy + sz * sz) + 1e-9); sx *= w; sy *= w; sz *= w; nx, ny, nz = ty * sz - tz * sy, tz * sx - tx * sz, tx * sy - ty * sx
            a = g[3] + (g[8] - g[3]) * t; b = g[4] + (g[9] - g[4]) * t; c = min(a, b); u = rx * sx + ry * sy + rz * sz; v = rx * nx + ry * ny + rz * nz; o = rx * tx + ry * ty + rz * tz
            k0 = math.sqrt((u / a) ** 2 + (v / b) ** 2 + (o / c) ** 2); k1 = math.sqrt((u / (a * a)) ** 2 + (v / (b * b)) ** 2 + (o / (c * c)) ** 2); d = k0 * (k0 - 1) / k1 if k1 > 1e-9 else -c
            m = min(m, d)
        if R[q, 3] > 0:
            h = max(k - abs(D - m), 0.0) / k; D = min(D, m) - h * h * k * 0.25
        else:
            h = max(k - abs(D + m), 0.0) / k; D = max(D, -m) + h * h * k * 0.25
    return D


@njit(cache=True, parallel=True, fastmath=True)
def grid_field(G, R, lo, h, n):
    F = np.empty((n[0], n[1], n[2]), np.float32); B = 6; nb0, nb1, nb2 = (n[0] + B - 1) // B, (n[1] + B - 1) // B, (n[2] + B - 1) // B; rad = B * h * 0.87
    for q in prange(nb0 * nb1 * nb2):
        i0 = q // (nb1 * nb2) * B; j0 = q // nb2 % nb1 * B; k0 = q % nb2 * B; c = (B - 1) / 2; d = _dist(lo[0] + (i0 + c) * h, lo[1] + (j0 + c) * h, lo[2] + (k0 + c) * h, G, R); full = abs(d) < rad * 2.2 + 0.02
        for i in range(i0, min(i0 + B, n[0])):
            for j in range(j0, min(j0 + B, n[1])):
                for k in range(k0, min(k0 + B, n[2])):
                    F[i, j, k] = _dist(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h, G, R) if full else d
    return F


# ================================================================================================ the animals
def leg(B, pts, dx=0.0, df=0.0, k=0.05, mirror=False):
    """Limb from the shoulder or thigh to the hoof; df swings the foot forward, the more the lower."""
    P = np.array(pts, float); z = P[:, 2]; w = np.clip(1 - (z - z.min()) / (z.max() - z.min()), 0, 1) ** 0.9; P[:, 1] += df * w; P[:, 0] += dx * w; B.chain(P, k, mirror=mirror)


def cow(graze):
    B = Body(0.0085); hw = 1.0
    B.chain([(0, -1.04, 1.13, .10, .13), (0, -.92, 1.09, .21, .235), (0, -.72, 1.06, .265, .295), (0, -.42, 1.005, .305, .360), (0, -.10, .985, .325, .385), (0, .18, 1.00, .295, .378), (0, .40, 1.03, .225, .335), (0, .55, 1.03, .15, .24)], 0.05, axis=(0, 1, 0))
    B.blob((.145, -.80, 1.00), (.125, .20, .27), .10, mirror=True, tilt=10); B.blob((.215, -.60, 1.235), (.034, .05, .036), .13, mirror=True); B.blob((.10, -1.02, 1.17), (.04, .05, .045), .08, mirror=True)
    B.blob((.155, .36, 1.05), (.095, .15, .28), .10, mirror=True, tilt=0); B.blob((0, .26, 1.325), (.045, .20, .035), .18); B.blob((0, .50, .74), (.095, .13, .14), .12)
    B.blob((0, -.58, .675), (.125, .15, .085), .06)
    for sx, sf in ((.05, -.52), (-.05, -.52), (.05, -.62), (-.05, -.62)):
        B.blob((sx, sf, .60), (.012, .012, .03), .015)
    F = [(.165, .38, .92, .085, .135), (.165, .36, .68, .068, .085), (.158, .372, .455, .049, .055), (.152, .365, .30, .0315, .037), (.150, .365, .145, .042, .047), (.150, .383, .100, .037, .041), (.150, .397, .066, .045, .053), (.150, .407, .008, .053, .068), (.150, .409, -.03, .054, .070)]
    H = [(.185, -.66, .92, .115, .19), (.180, -.79, .69, .073, .105), (.165, -.945, .515, .041, .064), (.160, -.935, .33, .034, .043), (.160, -.925, .155, .042, .048), (.160, -.905, .100, .037, .041), (.160, -.893, .066, .044, .051), (.160, -.883, .008, .051, .066), (.160, -.881, -.03, .052, .068)]
    f, h = ((.14, -.09), (.05, -.08)) if graze else ((.02, -.05), (-.06, .07)); m = lambda P: [(-p[0], *p[1:]) for p in P]; leg(B, F, 0, f[0]); leg(B, m(F), 0, f[1]); leg(B, H, 0, h[0]); leg(B, m(H), 0, h[1])
    for P, s_, q in ((F, 1, f[0]), (F, -1, f[1]), (H, 1, h[0]), (H, -1, h[1])):          # the split of the hoof, the dew claws
        e = P[-2]; B.chain([(s_ * e[0], e[1] + q + .075, .06, .004, .02), (s_ * e[0], e[1] + q + .062, -.01, .005, .02)], .012, op=-1); B.blob((s_ * e[0] + .018, e[1] + q - .072, .115), (.010, .012, .014), .012); B.blob((s_ * e[0] - .018, e[1] + q - .072, .115), (.010, .012, .014), .012)
    t = -.02 if graze else .05
    B.chain([(0, -1.03, 1.27, .035, .035), (0, -1.115, 1.22, .027, .027), (t * .3, -1.145, 1.00, .020, .020), (t, -1.14, .78, .015, .015), (t * 1.4, -1.125, .62, .016, .016), (t * 1.6, -1.115, .50, .034, .034), (t * 1.6, -1.112, .40, .016, .016)], .03)
    if graze:
        B.chain([(0, .40, 1.08, .165, .26), (0, .60, .955, .125, .20), (0, .77, .77, .098, .155), (0, .875, .60, .088, .125), (0, .905, .53, .086, .105)], .10, axis=(0, .72, -.70)); B.chain([(0, .47, .74, .030, .09), (0, .62, .68, .024, .075), (0, .745, .57, .018, .05)], .07); o, pit, yaw = (0, .905, .525), -38, 6
    else:
        B.chain([(0, .38, 1.12, .165, .27), (0, .56, 1.19, .125, .205), (0, .73, 1.29, .098, .155), (0, .84, 1.375, .088, .125), (0, .875, 1.41, .086, .105)], .10, axis=(0, .84, .54)); B.chain([(0, .50, .78, .030, .09), (0, .62, .95, .024, .08), (0, .745, 1.115, .018, .055)], .07); o, pit, yaw = (0, .875, 1.40), 0, 24
    B.turn(o, yaw, pit); O = np.array(o) - (0, .875, 1.40); q = lambda *p: tuple(np.array(p[:3]) + O) + tuple(p[3:])
    B.chain([q(0, .865, 1.435, .078, .070), q(0, .935, 1.392, .096, .112), q(0, 1.02, 1.30, .080, .100), q(0, 1.105, 1.205, .066, .076), q(0, 1.175, 1.135, .066, .062), q(0, 1.20, 1.110, .058, .050)], .05)
    B.blob(q(.062, .985, 1.285), (.028, .06, .075), .05, mirror=True, tilt=-45); B.blob(q(0, .862, 1.482), (.052, .035, .032), .05); B.blob(q(.078, .965, 1.412), (.022, .035, .018), .03, mirror=True, tilt=-45); B.blob(q(0, 1.165, 1.085), (.045, .035, .022), .03, tilt=-45)
    B.eye(q(.0905, .985, 1.378), .021); B.chain([q(.040, 1.232, 1.148, .010, .013), q(.052, 1.205, 1.165, .008, .010)], .012, op=-1, mirror=True); B.chain([q(-.05, 1.215, 1.078, .004, .004), q(0, 1.24, 1.082, .004, .004), q(.05, 1.215, 1.078, .004, .004)], .008, op=-1)
    B.chain([q(.080, .880, 1.440, .024, .016), q(.135, .858, 1.440, .052, .015), q(.200, .842, 1.425, .055, .011), q(.262, .835, 1.402, .020, .007)], .025, side=(0, .35, -.94), mirror=True); B.chain([q(.125, .885, 1.432, .018, .008), q(.20, .868, 1.420, .026, .007)], .012, side=(0, .35, -.94), op=-1, mirror=True)
    B.straight(); return B


def horse():
    B = Body(0.0085)
    B.chain([(0, -.93, 1.20, .08, .11), (0, -.82, 1.19, .185, .205), (0, -.62, 1.185, .245, .250), (0, -.35, 1.155, .250, .265), (0, -.05, 1.13, .255, .290), (0, .20, 1.14, .240, .310), (0, .40, 1.17, .185, .285), (0, .54, 1.16, .125, .205)], .05, axis=(0, 1, 0))
    B.blob((.13, -.72, 1.12), (.125, .19, .24), .10, mirror=True, tilt=12); B.blob((.135, .36, 1.12), (.085, .13, .26), .10, mirror=True, tilt=18); B.blob((0, .17, 1.415), (.034, .20, .036), .18); B.blob((.065, .56, 1.05), (.065, .07, .11), .07, mirror=True)
    F = [(.135, .38, 1.02, .078, .135), (.135, .355, .78, .060, .080), (.130, .372, .515, .043, .050), (.126, .365, .35, .0275, .034), (.125, .365, .185, .036, .042), (.125, .398, .112, .029, .033), (.125, .410, .072, .038, .044), (.125, .424, .006, .051, .063), (.125, .428, -.03, .053, .066)]
    H = [(.150, -.62, 1.04, .115, .20), (.150, -.74, .785, .068, .105), (.140, -.895, .575, .037, .062), (.136, -.875, .385, .030, .039), (.135, -.865, .195, .037, .044), (.135, -.832, .115, .029, .033), (.135, -.820, .072, .037, .043), (.135, -.806, .006, .049, .060), (.135, -.802, -.03, .051, .063)]
    m = lambda P: [(-p[0], *p[1:]) for p in P]; leg(B, F, 0, .03); leg(B, m(F), 0, -.05); leg(B, H, 0, -.07); leg(B, m(H), 0, .09)
    B.chain([(0, .38, 1.27, .125, .265), (0, .56, 1.42, .088, .195), (0, .72, 1.555, .070, .145), (0, .815, 1.645, .064, .110)], .10, axis=(0, .77, .64))
    o = (0, .80, 1.65); B.turn(o, -14, -12)
    B.chain([(0, .775, 1.700, .058, .058), (0, .850, 1.645, .076, .112), (0, .935, 1.555, .066, .102), (0, 1.03, 1.445, .050, .070), (0, 1.115, 1.350, .047, .055), (0, 1.150, 1.312, .042, .043)], .05); B.blob((.050, .875, 1.575), (.026, .07, .080), .05, mirror=True, tilt=-45); B.blob((.066, .885, 1.670), (.018, .035, .015), .03, mirror=True, tilt=-45); B.blob((0, 1.125, 1.285), (.032, .03, .02), .03, tilt=-45)
    B.eye((.0755, .905, 1.638), .0200); B.chain([(.030, 1.168, 1.345, .009, .015), (.040, 1.135, 1.365, .007, .010)], .012, op=-1, mirror=True); B.chain([(-.04, 1.140, 1.283, .003, .003), (0, 1.168, 1.284, .003, .003), (.04, 1.140, 1.283, .003, .003)], .007, op=-1)
    B.chain([(.040, .775, 1.735, .026, .020), (.052, .785, 1.795, .030, .018), (.055, .800, 1.850, .020, .010), (.052, .808, 1.885, .006, .005)], .02, mirror=True); B.chain([(.050, .806, 1.775, .013, .008), (.056, .812, 1.835, .011, .006)], .010, op=-1, mirror=True); B.chain([(0, .775, 1.765, .030, .022), (-.012, .87, 1.735, .034, .014), (-.016, .935, 1.665, .018, .009)], .02)
    B.straight()
    B.chain([(-.030, .22, 1.430, .014, .04), (-.066, .44, 1.500, .021, .10), (-.062, .635, 1.595, .021, .105), (-.046, .76, 1.675, .021, .080), (-.02, .79, 1.750, .020, .032)], .022); B.chain([(-.004, .20, 1.455, .014, .025), (-.006, .43, 1.560, .019, .032), (-.006, .615, 1.655, .019, .030), (-.004, .745, 1.735, .019, .030)], .025)
    B.chain([(0, -.93, 1.33, .040, .035), (0, -1.02, 1.29, .042, .040), (.015, -1.085, 1.10, .055, .055), (.03, -1.095, .82, .062, .065), (.04, -1.075, .58, .045, .050), (.045, -1.06, .44, .014, .016)], .035); return B


def deer():
    B = Body(0.0062); B.chain([(0, -.62, .83, .055, .075), (0, -.53, .815, .105, .130), (0, -.36, .795, .135, .155), (0, -.10, .770, .142, .165), (0, .12, .765, .140, .180), (0, .28, .780, .110, .165), (0, .37, .790, .070, .115)], .04, axis=(0, 1, 0))
    B.blob((.075, -.45, .77), (.070, .12, .15), .07, mirror=True, tilt=15); B.blob((.080, .24, .77), (.050, .08, .155), .07, mirror=True, tilt=15); B.blob((0, .16, .925), (.026, .09, .030), .07)
    F = [(.078, .27, .68, .046, .075), (.074, .262, .53, .032, .044), (.070, .268, .365, .0235, .027), (.068, .262, .23, .0165, .019), (.067, .260, .105, .0205, .023), (.067, .276, .058, .0160, .018), (.067, .284, .035, .0180, .023), (.067, .294, .003, .021, .033), (.067, .296, -.02, .022, .035)]
    H = [(.090, -.42, .71, .062, .115), (.086, -.50, .545, .038, .060), (.078, -.625, .40, .0215, .036), (.075, -.612, .25, .0185, .023), (.074, -.605, .11, .0210, .024), (.074, -.585, .058, .0160, .018), (.074, -.578, .035, .0180, .023), (.074, -.568, .003, .021, .032), (.074, -.566, -.02, .022, .034)]
    m = lambda P: [(-p[0], *p[1:]) for p in P]; leg(B, F, 0, .04, .035); leg(B, m(F), 0, -.03, .035); leg(B, H, 0, -.05, .035); leg(B, m(H), 0, .06, .035)
    B.chain([(0, .27, .865, .078, .140), (0, .385, .985, .054, .098), (0, .465, 1.115, .045, .070), (0, .500, 1.205, .043, .060)], .06, axis=(0, .55, .83)); o = (0, .500, 1.225); B.turn(o, 38, 4)
    B.chain([(0, .478, 1.262, .042, .044), (0, .540, 1.245, .050, .060), (0, .615, 1.205, .037, .046), (0, .690, 1.165, .0265, .031), (0, .728, 1.148, .0235, .0235)], .035); B.blob((.044, .558, 1.268), (.012, .022, .009), .02, mirror=True, tilt=-30); B.eye((.0480, .572, 1.250), .0135); B.chain([(.012, .748, 1.158, .004, .006), (.020, .738, 1.163, .003, .004)], .006, op=-1, mirror=True)
    B.chain([(.030, .478, 1.290, .017, .013), (.072, .462, 1.335, .036, .011), (.122, .452, 1.388, .036, .009), (.165, .447, 1.430, .010, .005)], .016, side=(-.72, .25, .64), mirror=True); B.chain([(.072, .476, 1.340, .018, .007), (.122, .464, 1.390, .017, .006)], .008, side=(-.72, .25, .64), op=-1, mirror=True)
    B.straight(); B.chain([(0, -.655, .875, .022, .020), (0, -.700, .820, .027, .020), (0, -.715, .745, .015, .012)], .02); return B


def seal():
    B = Body(0.0068); B.chain([(0, -.70, .095, .050, .045), (0, -.56, .125, .105, .095), (0, -.32, .185, .190, .175), (0, -.02, .225, .250, .225), (0, .24, .245, .235, .225), (0, .42, .300, .180, .205), (0, .55, .385, .138, .165), (0, .635, .455, .118, .135)], .06, axis=(0, 1, 0))
    B.blob((0, .10, .10), (.265, .30, .12), .14); B.turn((0, .62, .47), 22, 8); B.chain([(0, .635, .485, .105, .100), (0, .700, .515, .098, .092), (0, .765, .505, .066, .062), (0, .805, .490, .050, .040)], .05); B.blob((.024, .815, .488), (.027, .022, .021), .02, mirror=True); B.eye((.0700, .745, .545), .0170); B.chain([(.010, .838, .512, .004, .009), (.017, .826, .520, .003, .006)], .006, op=-1, mirror=True); B.straight()
    B.chain([(.185, .30, .150, .060, .040), (.270, .205, .075, .068, .024), (.335, .085, .026, .058, .016), (.360, -.01, .012, .032, .011)], .04, side=(.75, .65, 0), mirror=True)
    for sg in (1, -1):
        B.chain([(sg * .022, -.70, .095, .034, .028), (sg * .055, -.80, .105, .052, .018), (sg * .090, -.895, .125, .074, .012)], .03, side=(1, sg * .35, .25)); [B.chain([(sg * (.055 + .030 * j), -.84, .105, .003, .03), (sg * (.075 + .045 * j), -.93, .13, .005, .03)], .012, op=-1) for j in (-.6, .2, 1.0)]
    return B


LOW = .125                               # the pelican squats: its body is drawn this much lower than the numbers say


def pelican():
    B = Body(0.0042); d = LOW; P = lambda *Q: [(q[0], q[1], q[2] - d, *q[3:]) for q in Q]
    B.chain(P((0, -.27, .225, .045, .035), (0, -.17, .260, .090, .085), (0, -.02, .300, .125, .130), (0, .10, .345, .110, .130), (0, .165, .395, .070, .085)), .05, axis=(0, .95, .30)); B.chain(P((0, .150, .405, .062, .068), (0, .155, .490, .043, .046), (0, .105, .575, .034, .038), (0, .060, .660, .032, .035), (0, .072, .745, .034, .036), (0, .115, .795, .040, .040)), .04)
    B.chain(P((0, .115, .800, .041, .039), (0, .150, .795, .035, .032)), .03); B.chain(P((0, .160, .785, .027, .022), (0, .225, .715, .0215, .0145), (0, .300, .610, .0195, .0105), (0, .360, .520, .017, .009), (0, .372, .492, .010, .012)), .015); B.chain(P((0, .165, .765, .014, .030), (0, .212, .700, .015, .036), (0, .275, .618, .011, .026), (0, .338, .540, .007, .012)), .02); B.eye((.0335, .148, .812 - d), .0085)
    B.chain(P((.105, .105, .355, .026, .070), (.128, .00, .330, .030, .100), (.110, -.14, .275, .024, .085), (.060, -.28, .225, .016, .048), (.028, -.385, .195, .009, .022)), .018, side=(.93, 0, .36), mirror=True); B.chain(P((0, -.25, .215, .050, .014), (0, -.36, .190, .062, .010), (0, -.40, .180, .050, .007)), .02)
    B.chain([(.055, .005, .085, .030, .030), (.058, .02, .045, .013, .013), (.058, .025, .018, .012, .012)], .02, mirror=True)
    for a, l in ((-.45, .075), (0, .095), (.45, .080)):
        B.chain([(.060, .02, .012, .012, .009), (.060 + math.sin(a) * l, .02 + math.cos(a) * l, .006, .007, .007)], .008, mirror=True)
    B.chain([(.060, .035, .006, .014, .006), (.060, .095, .004, .040, .005)], .006, mirror=True); return B


def dog():
    B = Body(0.0042); B.chain([(0, -.325, .455, .040, .050), (0, -.27, .450, .068, .080), (0, -.15, .445, .072, .082), (0, 0, .430, .086, .105), (0, .12, .425, .088, .125), (0, .21, .445, .066, .105)], .03, axis=(0, 1, 0))
    B.blob((.050, -.235, .415), (.040, .075, .095), .04, mirror=True, tilt=15); B.blob((.055, .165, .430), (.036, .050, .100), .04, mirror=True, tilt=12)
    F = [(.056, .175, .36, .030, .045), (.055, .150, .27, .024, .030), (.053, .158, .175, .0175, .0195), (.052, .155, .10, .0150, .0165), (.052, .160, .045, .0165, .018), (.052, .172, .018, .0195, .027), (.052, .174, -.02, .0195, .028)]; H = [(.060, -.225, .37, .038, .070), (.058, -.265, .27, .025, .038), (.054, -.340, .185, .0155, .022), (.053, -.335, .11, .0150, .017), (.053, -.330, .045, .0165, .018), (.053, -.318, .018, .0190, .026), (.053, -.316, -.02, .0190, .027)]
    m = lambda P: [(-p[0], *p[1:]) for p in P]; leg(B, F, 0, .02, .025); leg(B, m(F), 0, -.025, .025); leg(B, H, 0, -.02, .025); leg(B, m(H), 0, .035, .025)
    B.chain([(0, .185, .475, .064, .088), (0, .235, .535, .052, .066), (0, .265, .590, .047, .054)], .04); B.turn((0, .27, .60), -18, 4); B.chain([(0, .255, .622, .048, .040), (0, .300, .620, .054, .048), (0, .345, .600, .040, .038), (0, .400, .583, .0265, .028), (0, .435, .580, .0225, .0215)], .025); B.blob((0, .452, .592), (.013, .010, .009), .008); B.eye((.0350, .345, .627), .0088); B.blob((.024, .345, .644), (.014, .016, .006), .012, mirror=True)
    B.chain([(-.026, .432, .569, .002, .003), (0, .460, .574, .002, .003), (.026, .432, .569, .002, .003)], .005, op=-1); B.chain([(.040, .285, .652, .020, .010), (.066, .292, .632, .030, .008), (.074, .300, .590, .026, .006), (.070, .306, .558, .010, .005)], .012, side=(0, .97, .1), mirror=True)
    B.straight(); B.chain([(0, -.335, .480, .020, .020), (0, -.390, .485, .017, .018), (.01, -.440, .525, .015, .017), (.018, -.455, .580, .012, .014), (.018, -.445, .620, .006, .007)], .02); return B


MAKE = dict(cow_a=lambda: cow(True), cow_b=lambda: cow(False), horse=horse, deer=deer, seal=seal, pelican=pelican, dog=dog)


def body(name):
    import dk, bpy
    t0 = time.time(); B = MAKE[name](); V, T = B.mesh(); N = vertex_normals(V, T); dk.reset(); hi = dk.mesh_from_arrays("hi", V, T); L = []
    lo2 = dk.lod(hi, "l2", BUDGET[2] / len(T)); lo = dk.lod(hi, "l0", BUDGET[0] / len(T)); bpy.data.objects.remove(hi); bpy.context.view_layer.update(); hi = lo; dk.smart_uv(lo2, 75, 0.02); E = np.array(B.eyes)
    dk.smart_uv(hi, 62, 0.008, 0.0); obs = [hi, dk.lod(hi, "l1", BUDGET[1] / dk.tris(hi)), lo2]
    for o in obs:
        me = o.data; me.calc_loop_triangles(); LV = np.array([l.vertex_index for l in me.loops]); uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); L.append(dict(P=dk.verts_of(o), T=LV[np.array([t.loops[:] for t in me.loop_triangles])], UV=uv.reshape(-1, 2)[np.array([t.loops[:] for t in me.loop_triangles])]))
    pickle.dump(dict(V=V, T=T, N=N, eyes=E * (1, -1, 1, 1), lods=L), open(f"{WORK}/an_{name}.pkl", "wb")); lo_, hi_ = V.min(0), V.max(0); print(f"{name}: high {len(T)}, lods {[len(l['T']) for l in L]}, x {lo_[0]:.2f}..{hi_[0]:.2f} y {lo_[1]:.2f}..{hi_[1]:.2f} z {lo_[2]:.2f}..{hi_[2]:.2f}  {time.time() - t0:.0f}s", flush=True)


# ================================================================================================ paint
def hair(Q, fl, fine, seed):
    """Streaks along the lie of the coat: fl = weight of hair that runs down (limbs, neck), the rest runs back."""
    import dk
    w = 0.012 * np.stack([dk.fbm3(Q * 7 + k * 9, 2, seed=seed + 3) for k in range(3)], 1); q = Q + w; a = dk.fbm3(q * np.array([fine, fine * 0.14, fine]), 3, gain=0.7, seed=seed) + 0.5 * dk.fbm3(q * np.array([fine, fine * 0.2, fine]) * 0.3, 2, seed=seed + 1); b = dk.fbm3(q * np.array([fine, fine, fine * 0.14]), 3, gain=0.7, seed=seed + 7) + 0.5 * dk.fbm3(q * np.array([fine, fine, fine * 0.2]) * 0.3, 2, seed=seed + 8); return a * (1 - fl) + b * fl


def coat(name, Q, N, eyes):
    """Colour (linear), roughness and relief of the skin at the points Q."""
    import dk
    x, f, z = Q[:, 0], -Q[:, 1], Q[:, 2]; big = dk.fbm3(Q * 2.4, 4, seed=3); mid = dk.fbm3(Q * 9, 4, seed=5); eye = np.min([np.linalg.norm(Q - e[:3], axis=1) / e[3] for e in eyes], 0); H = eyes[:, :3].mean(0); hf = -H[1]; one = lambda c: np.tile(np.asarray(c, float), (len(Q), 1)); mix = lambda a, b, t: lerp(a, np.asarray(b), np.clip(t, 0, 1)[:, None]); dh = np.linalg.norm(Q - H, axis=1); rough = np.full(len(Q), 0.72)
    if name.startswith("cow"):
        fl = np.clip(smoothstep(0.80, 0.62, z), 0, 1); s = hair(Q, fl, 95, 11); u = f + 0.10 * big
        if name == "cow_a":                             # red with a white face, white under the chest and socks
            c = mix(one(lin(92, 56, 38)), lin(130, 84, 56), 0.5 + 0.6 * big + 0.3 * mid); c = mix(c, lin(158, 116, 82), 0.45 * smoothstep(0.75, 1.0, N[:, 2])); white = np.maximum.reduce([smoothstep(0.30, 0.25, dh + 0.11 * mid + 0.07 * big + 0.02 * s), smoothstep(0.40, 0.34, z + 0.06 * mid + 0.04 * big), smoothstep(0.74, 0.66, z + 0.05 * big + 0.03 * mid) * smoothstep(0.02, 0.10, 0.20 - np.abs(x)) * (z > 0.5) * ((f < 0.24) | (f > 0.50)), smoothstep(0.66, 0.60, z) * (f < -1.04)])
        else:                                           # black and white
            p = dk.fbm3(Q * np.array([1.5, 2.1, 1.9]) + (3.3, 0, 1.7), 4, gain=0.42, seed=41); c = mix(one(lin(38, 33, 31)), lin(66, 52, 44), 0.35 + 0.6 * big + 0.3 * mid); c = mix(c, lin(92, 74, 60), 0.35 * smoothstep(0.75, 1.0, N[:, 2])); white = np.maximum.reduce([smoothstep(-0.02, 0.035, p - 0.03), smoothstep(0.42, 0.36, z + 0.05 * mid), smoothstep(0.64, 0.56, z + 0.04 * mid) * (f < -1.05), smoothstep(0.050, 0.030, np.abs(x - 0.10 * 0) + 0.02 * mid) * smoothstep(0.35, 0.25, dh) * 0])
        w = mix(one(lin(214, 204, 186)), lin(186, 168, 140), 0.45 + 0.6 * big + 0.4 * mid); c = c * (1 - white[:, None]) + w * white[:, None]; mud = smoothstep(0.62, 0.10, z + 0.10 * mid) * 0.45 + 0.25 * smoothstep(0.70, 0.55, z) * smoothstep(-0.3, -0.9, N[:, 2]); c = mix(c, lin(132, 104, 72), mud * (0.6 + 0.6 * np.clip(mid + 0.4, 0, 1)))
        low = H + (0, -0.215, -0.265) if name == "cow_b" else H; a = np.array([-H[0], 0, 0]); d = MUZ[name]; m = np.linalg.norm(Q - d, axis=1); pink = one(lin(196, 146, 124)) if name == "cow_a" else one(lin(62, 52, 50)); k = smoothstep(0.088, 0.060, m + 0.012 * mid); c = c * (1 - k[:, None]) + pink * k[:, None]; rough -= 0.30 * k
        ud = smoothstep(0.175, 0.12, np.linalg.norm((Q - (0, 0.58, 0.655)) * (1, 0.85, 1.1), axis=1)) * smoothstep(0.74, 0.70, z); c = mix(c, lin(206, 158, 136), ud); hoof = smoothstep(0.070, 0.060, z + 0.004 * mid); c = mix(c, mix(one(lin(66, 56, 48)), lin(104, 88, 70), 0.5 + mid), hoof); bump = 1.0 - 0.8 * np.maximum(hoof, k); c = c * (1 + 0.62 * s * bump + 0.20 * mid)[:, None]; rough = rough + 0.15 * s - 0.18 * hoof
    elif name == "horse":
        fl = np.clip(smoothstep(0.92, 0.75, z), 0, 1); s = hair(Q, fl, 120, 13); c = mix(one(lin(80, 50, 33)), lin(122, 80, 52), 0.5 + 0.6 * big + 0.25 * mid); c = mix(c, lin(150, 108, 74), 0.40 * smoothstep(0.7, 1.0, N[:, 2])); c = mix(c, lin(132, 96, 68), 0.45 * smoothstep(0.92, 0.80, z) * smoothstep(0.66, 0.78, z)); blk = one(lin(42, 34, 30)); leg_ = smoothstep(0.66, 0.50, z + 0.05 * mid) * (f > -1.02); c = mix(c, blk[0], leg_ * 0.92)
        mane = np.maximum(MANE(Q), (f < -0.955).astype(float) * smoothstep(-0.945, -0.965, f)); hs = dk.fbm3(Q * np.array([90, 30, 9]), 3, seed=17); c = c * (1 - mane[:, None]) + mix(blk, lin(86, 68, 54), 0.45 + 0.9 * hs) * mane[:, None]; m = np.linalg.norm(Q - MUZ[name], axis=1); k = smoothstep(0.115, 0.055, m + 0.02 * mid); c = mix(c, lin(58, 46, 42), k * 0.9); star = smoothstep(0.034, 0.022, np.linalg.norm((Q - STAR) * (1, 1, 0.62), axis=1) + 0.012 * mid); c = mix(c, lin(214, 206, 192), star)
        sock = smoothstep(0.27, 0.25, z + 0.02 * mid) * (x > 0) * (f < -0.6); c = mix(c, lin(206, 198, 184), sock); hoof = smoothstep(0.075, 0.066, z); c = mix(c, mix(one(lin(74, 64, 54)), lin(110, 96, 78), 0.5 + mid), hoof); c = mix(c, lin(136, 108, 76), 0.35 * smoothstep(0.35, 0.05, z + 0.06 * mid)); bump = (1 - 0.8 * np.maximum(hoof, k)) * (1 + 0.6 * mane); s = lerp(s, hs * 1.6, mane); c = c * (1 + 0.55 * s + 0.16 * mid)[:, None]; rough = 0.60 + 0.12 * mane + 0.12 * s + 0.1 * mid - 0.05 * hoof
    elif name == "deer":
        fl = np.clip(smoothstep(0.60, 0.48, z), 0, 1); s = hair(Q, fl, 150, 15); c = mix(one(lin(114, 92, 70)), lin(152, 124, 94), 0.5 + 0.5 * big + 0.4 * mid); c = mix(c, lin(96, 78, 62), 0.6 * smoothstep(0.55, 0.95, N[:, 2]) * (z > 0.8)); cream = one(lin(214, 200, 174))[0]; belly = smoothstep(-0.30, -0.80, N[:, 2]) * (z > 0.45) * (z < 0.85); c = mix(c, cream, belly * 0.8); rump = smoothstep(0.125, 0.085, np.linalg.norm((Q - (0, 0.665, 0.81)) * (1, 0.8, 0.8), axis=1) + 0.02 * mid) * (f < -0.55); c = mix(c, cream, rump); tip = smoothstep(0.775, 0.755, z) * (f < -0.67); c = mix(c, lin(48, 38, 32), tip); c = mix(c, lin(150, 116, 82), 0.5 * smoothstep(0.45, 0.2, z))
        m = np.linalg.norm(Q - MUZ[name], axis=1); c = mix(c, cream, 0.85 * smoothstep(0.072, 0.048, m) + 0.0 * m); c = mix(c, lin(40, 34, 32), smoothstep(0.026, 0.018, m)); c = mix(c, lin(92, 68, 48), 0.6 * smoothstep(0.045, 0.02, np.linalg.norm(Q - H - (0, 0.01, 0.045), axis=1))); throat = smoothstep(-0.25, -0.75, N[:, 2]) * (dh < 0.16); c = mix(c, cream, 0.75 * throat); inner = EAR(Q, N); c = mix(c, lin(206, 186, 160), inner); hoof = smoothstep(0.036, 0.030, z); c = mix(c, lin(46, 40, 36), hoof); bump = 1 - 0.8 * hoof; c = c * (1 + 0.70 * s + 0.20 * mid)[:, None]; rough = rough + 0.05 + 0.15 * s - 0.2 * hoof
    elif name == "seal":
        w = dk.worley3(Q * 17 + dk.fbm3(Q * 11, 2, seed=8)[:, None] * 0.5, seed=5)[0]; w2 = dk.worley3(Q * 34, seed=6)[0]; back = smoothstep(-0.35, 0.45, N[:, 2] + 0.35 * big); c = mix(one(lin(186, 174, 150)), lin(122, 114, 102), back * 0.85 + 0.2 * mid); spot = smoothstep(0.42, 0.26, w + 0.18 * mid) * (0.35 + 0.65 * back); c = mix(c, lin(62, 56, 52), 0.85 * spot); c = mix(c, lin(198, 190, 172), 0.5 * smoothstep(0.24, 0.12, w2) * back); s = hair(Q, 0 * x, 130, 19); c = c * (1 + 0.35 * s + 0.18 * mid)[:, None]; c = mix(c, lin(166, 138, 102), 0.55 * smoothstep(0.10, 0.0, z + 0.03 * mid)); rough = 0.46 + 0.2 * mid + 0.3 * smoothstep(0.12, 0.0, z); m = np.linalg.norm(Q - MUZ[name], axis=1); c = mix(c, lin(44, 40, 40), smoothstep(0.020, 0.012, m)); bump = 0.6 * np.ones(len(Q))
    elif name == "pelican":
        ground = z; z = z + LOW - .055
        c = mix(one(lin(112, 98, 84)), lin(150, 138, 120), 0.5 + 0.6 * mid + 0.5 * big); wing = smoothstep(0.055, 0.075, np.abs(x)) * (z > 0.08) * (z < 0.40) * (f < 0.13) + (f < -0.28); wing = np.clip(wing, 0, 1); u = -f * 1.0 + 0.30 * z; row = u / 0.034; col = (z + 0.25 * f) / 0.022 + 0.5 * (np.floor(row) % 2); fr, fc = row % 1.0, col % 1.0; edge = smoothstep(0.62, 0.95, fr + 0.9 * (fc - 0.5) ** 2 * 2); shaft = smoothstep(0.10, 0.03, np.abs(fc - 0.5)); feather = lerp(0.0, 1.0, edge); c = mix(c, lin(86, 74, 64), wing * 0.55); c = mix(c, lin(188, 178, 158), wing * 0.34 * feather); c = mix(c, lin(64, 54, 48), 0.6 * wing * shaft * smoothstep(-0.05, -0.25, f)); tipz = smoothstep(-0.22, -0.33, f); c = mix(c, lin(56, 48, 44), 0.75 * tipz)
        neck = (z > 0.375) * (f < 0.16); c = mix(c, lin(92, 80, 70), 0.7 * smoothstep(0.30, 0.22, z + 0.03 * mid) * (wing < 0.5)); c = mix(c, lin(108, 64, 42), smoothstep(0.37, 0.41, z) * (dh > 0.06) * (f < 0.165) * smoothstep(0.03, -0.01, f - 0.13)); front = smoothstep(0.004, 0.022, f - NECKF(z + .055)) * smoothstep(0.375, 0.47, z + 0.06 * mid) * (z < 0.70); c = mix(c, lin(222, 212, 190), front * 0.8); head = smoothstep(0.085, 0.060, np.linalg.norm(Q - H + (0, 0.015, 0.0), axis=1) + 0.01 * mid); c = mix(c, lin(228, 208, 152), head); bill = BILL(Q); c = c * (1 - bill[:, None]) + mix(one(lin(148, 134, 118)), lin(196, 132, 84), 0.4 + 1.2 * mid) * bill[:, None]; pouch = bill * smoothstep(0.0, -0.7, N[:, 2] - N[:, 1] * 0.0 + 0.35); c = mix(c, lin(96, 78, 66), 0.7 * pouch); foot = smoothstep(0.036, 0.028, ground); c = mix(c, lin(74, 68, 66), foot); s = hair(Q, neck.astype(float), 130, 23) + 1.2 * wing * (feather - 0.4); bump = 1 - 0.7 * np.maximum(bill, foot); c = c * (1 + (0.55 * hair(Q, neck.astype(float), 130, 23) + 0.15 * mid) * bump)[:, None]; rough = 0.74 - 0.28 * bill; far = eye > 1.0; c = np.where((far & (eye < 1.9))[:, None], lerp(c, np.array(lin(206, 156, 120)), 0.7), c)
    else:
        fl = np.clip(smoothstep(0.34, 0.26, z), 0, 1); s = hair(Q, fl, 230, 25); c = mix(one(lin(142, 106, 70)), lin(182, 146, 104), 0.5 + 0.6 * big + 0.4 * mid); c = mix(c, lin(118, 86, 58), 0.6 * smoothstep(0.5, 0.95, N[:, 2])); chest = smoothstep(0.105, 0.06, np.linalg.norm((Q - (0, -0.245, 0.415)) * (1, 0.7, 0.55), axis=1) + 0.015 * mid); c = mix(c, lin(224, 212, 190), chest); c = mix(c, lin(216, 196, 164), 0.6 * smoothstep(-0.3, -0.9, N[:, 2]) * (z > 0.2)); paw = smoothstep(0.075, 0.055, z + 0.015 * mid); c = mix(c, lin(218, 202, 176), paw * 0.8); m = np.linalg.norm(Q - MUZ[name], axis=1); c = mix(c, lin(120, 86, 58), 0.45 * smoothstep(0.070, 0.03, m)); c = mix(c, lin(36, 30, 30), smoothstep(0.0165, 0.0125, m)); rough = rough - 0.35 * smoothstep(0.018, 0.012, m); ear = smoothstep(0.048, 0.058, np.abs(((Q - H) @ SIDE[name]))) * (dh < 0.12); c = mix(c, lin(128, 84, 50), 0.75 * ear); bump = np.ones(len(Q)); c = c * (1 + 0.60 * s + 0.16 * mid)[:, None]
    rim = smoothstep(1.65, 1.15, eye) * (0 if name in ("seal", "pelican") else 1); c = mix(c, lin(40, 32, 28), 0.85 * rim); ball = eye < 1.07; c = np.where(ball[:, None], np.array(lin(30, 21, 17)), c); rough = np.where(ball, 0.16, rough); return np.clip(c, 0.004, 0.86), np.clip(rough, 0.12, 0.95), np.where(ball, 0, s * bump)


MUZ, SIDE, STAR = {}, {}, np.zeros(3)


def marks(name):
    """Places on the head that the coat needs, taken from the same turned frames as the body."""
    global STAR
    B = MAKE[name](); E = np.array(B.eyes); S = norm(E[0, :3] - E[1, :3]); SIDE[name] = S * (1, -1, 1); y = lambda p: np.array([p[0], -p[1], p[2]]); q = np.array(B.seg)
    def turned(o, yaw, pit, p, O=(0, 0, 0)):
        T = Body(1); T.turn(o, yaw, pit); return y(T.at(np.array(p, float) + O))
    if name == "cow_a":
        MUZ[name] = turned((0, .905, .525), 6, -38, (0, 1.205, 1.125), (0, .03, -.875))
    if name == "cow_b":
        MUZ[name] = turned((0, .875, 1.40), 24, 0, (0, 1.205, 1.125))
    if name == "horse":
        MUZ[name] = turned((0, .80, 1.65), -14, -12, (0, 1.15, 1.315)); STAR = turned((0, .80, 1.65), -14, -12, (0, .965, 1.655))
    if name == "deer":
        MUZ[name] = turned((0, .500, 1.225), 38, 4, (0, .748, 1.155))
    if name == "seal":
        MUZ[name] = turned((0, .62, .47), 22, 8, (0, .838, .512))
    if name == "dog":
        MUZ[name] = turned((0, .27, .60), -18, 4, (0, .458, .594))


def MANE(Q):
    """Mane and forelock of the horse: what stands proud of the crest on the right side."""
    x, f, z = Q[:, 0], -Q[:, 1], Q[:, 2]; P = np.array([(.20, 1.445), (.44, 1.525), (.63, 1.620), (.76, 1.700), (.80, 1.77)]); w = np.array([.045, .115, .125, .105, .05]); d = np.full(len(Q), 9.0)
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]; v = b - a; t = np.clip(((f - a[0]) * v[0] + (z - a[1]) * v[1]) / (v @ v), 0, 1); d = np.minimum(d, np.hypot(f - a[0] - t * v[0], z - a[1] - t * v[1]) / (w[i] + (w[i + 1] - w[i]) * t))
    m = smoothstep(1.12, 0.95, d) * smoothstep(0.030, 0.006, x + 0.010 * 0); T = Body(1); T.turn((0, .80, 1.65), 14, 0); q = T.at(np.stack([x, f, z], 1)); T.turn((0, .80, 1.65), 0, 12); q = T.at(q); fore = smoothstep(0.050, 0.036, np.abs(q[:, 0] + 0.008)) * smoothstep(-0.012, 0.004, (q[:, 1] - .80) * 0.62 + (q[:, 2] - 1.70) * 0.78) * (q[:, 2] > 1.655) * (q[:, 2] < 1.80); return np.maximum(m, fore)


def EAR(Q, N):
    """Pale inside of the deer's ears."""
    T = Body(1); T.turn((0, .5, 1.225), -38, 0); q = T.at(np.stack([Q[:, 0], -Q[:, 1], Q[:, 2]], 1)); n = N * (1, -1, 1) @ T.turns[0][1].T; return smoothstep(1.315, 1.335, q[:, 2]) * smoothstep(0.06, 0.08, np.abs(q[:, 0])) * smoothstep(0.1, 0.5, n[:, 1])


def NECKF(z):
    return np.interp(z, [.40, .49, .575, .66, .745, .80], [.165, .155, .105, .060, .072, .115])


def BILL(Q):
    f, z = -Q[:, 1], Q[:, 2] + LOW; P = np.array([(.168, .775), (.225, .705), (.30, .60), (.375, .49)]); d = np.full(len(Q), 9.0)
    for a, b in zip(P[:-1], P[1:]):
        v = b - a; t = np.clip(((f - a[0]) * v[0] + (z - a[1]) * v[1]) / (v @ v), 0, 1); d = np.minimum(d, np.hypot(f - a[0] - t * v[0], z - a[1] - t * v[1]))
    return smoothstep(0.062, 0.052, d) * smoothstep(0.158, 0.168, f + 0.25 * (z - .78))


def hollows(V, T, N):
    """How far a point stands above (+) or below (-) the smoothed body, about -1..1."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(V),) * 2).tocsr(); W = W + W.T; W = diags(1 / np.asarray(W.sum(1)).ravel()) @ W; S = V.copy()
    for _ in range(60):
        S = W @ S
    h = ((V - S) * N).sum(1); h = h - W @ h * 0; m = np.median(h); return np.clip((h - m) / (2.2 * np.percentile(np.abs(h - m), 80) + 1e-9), -1, 1)


def paint(name, lod=0):
    from scipy.spatial import cKDTree
    from scipy.ndimage import distance_transform_edt
    t0 = time.time(); marks(name); D = pickle.load(open(f"{WORK}/an_{name}.pkl", "rb")); V, T, NV = D["V"], D["T"], D["N"]; L = D["lods"][lod]; n = (SMALL if lod else PLACE)[name][2]; P, LT = L["P"], L["T"]; uv = L["UV"].reshape(-1, 2); C = np.arange(len(uv)).reshape(-1, 3); Pc = P[LT].reshape(-1, 3); Nl0 = vertex_normals(P, LT)[LT].reshape(-1, 3)
    tid, b1, b2, _, _ = raster_ortho(np.concatenate([uv, 0 * uv[:, :1]], 1).astype(np.float32), C, n, n, 0.0, 1.0, n, n); far, ix = distance_transform_edt(tid < 0, return_indices=True); use = far < (4 if lod else 9); tid, b1, b2 = tid[ix[0], ix[1]][use], b1[ix[0], ix[1]][use], b2[ix[0], ix[1]][use]; f = C[tid]; ip = lambda a: a[f[:, 0]] * (1 - b1 - b2)[:, None] + a[f[:, 1]] * b1[:, None] + a[f[:, 2]] * b2[:, None]; Q = ip(Pc).astype(float); Nl = norm(ip(Nl0))
    d, i = cKDTree(V).query(Q, k=4, workers=2); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); Nh = norm((NV[i] * w[..., None]).sum(1)); Q = (V[i] * w[..., None]).sum(1); c, rough, h = coat(name, Q, Nh, D["eyes"]); cv = hollows(V, T, NV)[i]; c = c * np.clip(1 + 0.55 * (cv * w).sum(1), 0.55, 1.25)[:, None]; print(f"   coat {time.time() - t0:.0f}s", flush=True)
    G = np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], np.float32); cen = np.float32([(V[:, k].min() + V[:, k].max()) / 2 for k in range(3)]); rad = float(np.linalg.norm(V.max(0) - V.min(0)) / 2 * 1.05); q = (np.arange(len(Q)) % 4 == 0); ao = ambient(np.concatenate([V, G]).astype(np.float32), np.concatenate([T, len(V) + np.array([[0, 1, 2], [0, 2, 3]])]).astype(np.int64), (Q + Nh * 0.006).astype(np.float32), Nh.astype(np.float32), sphere_dirs(80).astype(np.float32), 512, 0.012 * rad, cen, rad)
    E1, E2 = Pc[C[:, 1]] - Pc[C[:, 0]], Pc[C[:, 2]] - Pc[C[:, 0]]; u1, u2 = uv[C[:, 1]] - uv[C[:, 0]], uv[C[:, 2]] - uv[C[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-14, 1e-14, det); tu = (E1 * u2[:, 1:] - E2 * u1[:, 1:]) / det[:, None]; tv = (E2 * u1[:, :1] - E1 * u2[:, :1]) / det[:, None]; tx = norm(tu[tid] - Nl * (tu[tid] * Nl).sum(1, keepdims=True)); bt = np.cross(Nl, tx); bt *= np.where((bt * tv[tid]).sum(1, keepdims=True) < 0, -1, 1); nm = np.stack([(Nh * tx).sum(1), (Nh * bt).sum(1), np.maximum((Nh * Nl).sum(1), 0.2)], 1)
    full = lambda a, fill=0.0: (lambda F: (F.__setitem__(use, a), F)[1])(np.full((n, n) + a.shape[1:], fill, np.float32)); hh = full(h); gx = (np.roll(hh, -1, 1) - np.roll(hh, 1, 1)); gy = -(np.roll(hh, -1, 0) - np.roll(hh, 1, 0)); same = ~((far > 7) | ~use); nm = norm(nm - 0.55 * np.stack([np.clip(gx, -1, 1)[use], np.clip(gy, -1, 1)[use], 0 * h], 1) * same[use][:, None])
    pickle.dump(dict(rgb=full(enc(c), 0.4), a=use.astype(np.float32), n=full(nm), ao=full(np.clip(0.10 + 0.95 * ao, 0, 1), 1), rough=full(rough, 0.7), trans=np.zeros((n, n), np.float32)), open(f"{WORK}/ap{lod}_{name}.pkl", "wb")); print(f"{name} painted {time.time() - t0:.0f}s", flush=True)


# ================================================================================================ build and look
def build(names, blend=True, out="animals.glb"):
    import dk
    from trees import Atlas, slim
    class A(Atlas):
        def __init__(s):
            n = ATLAS; s.rgb = np.zeros((n, n, 3), np.float32) + 0.4; s.a = np.zeros((n, n), np.float32); s.n = np.zeros((n, n, 3), np.float32); s.n[..., 2] = 1; s.orm = np.zeros((n, n, 3), np.float32); s.orm[..., 0] = 1; s.orm[..., 1] = 0.7
    at = A(); at.orm[..., 2] = 0; dk.reset(); obs = []
    for nm in names:
        x, y, n = PLACE[nm]; at.put(x, y, pickle.load(open(f"{WORK}/ap0_{nm}.pkl", "rb"))); at.put(*SMALL[nm][:2], pickle.load(open(f"{WORK}/ap2_{nm}.pkl", "rb")))
    f = f"{WORK}/animals"; at.finish(f, 86, 88, 82)
    from PIL import Image
    Image.open(f + "_b.webp").convert("RGB").save(f + "_b.webp", quality=86, method=6); print("   base", os.path.getsize(f + "_b.webp") // 1024, "KB"); mat = dk.material("coat", f + "_b.webp", f + "_n.jpg", f + "_o.jpg", shader="standard", tint=True)
    for nm in names:
        D = pickle.load(open(f"{WORK}/an_{nm}.pkl", "rb"))
        for l, L in enumerate(D["lods"]):
            x, y, n = (SMALL if l == 2 else PLACE)[nm]; uv = L["UV"].reshape(-1, 2); uv = np.stack([(x + uv[:, 0] * n) / ATLAS, 1 - (y + (1 - uv[:, 1]) * n) / ATLAS], 1); o = dk.mesh_from_arrays(f"{nm}_LOD{l}", L["P"], L["T"], uv); dk.set_material(o, mat)
            if l:                                       # lower levels borrow the light of the dense body
                from scipy.spatial import cKDTree
                d, i = cKDTree(D["V"]).query(L["P"], k=12); o.data.normals_split_custom_set_from_vertices(norm(D["N"][i].mean(1)).tolist())
            obs.append(o)
        P = D["lods"][0]["P"]; print(f"{nm:8s} tris {[dk.tris(o) for o in obs[-3:]]}  glTF x {P[:, 0].min():.2f}..{P[:, 0].max():.2f}  y {P[:, 2].min():.2f}..{P[:, 2].max():.2f}  z {-P[:, 1].max():.2f}..{-P[:, 1].min():.2f}")
    path = slim(dk.export_glb(out, obs)); print(f"built {path} {os.path.getsize(path) / 1e6:.2f} MB")
    if blend:
        for i, o in enumerate(obs):
            h = not o.name.endswith("LOD0"); o.hide_set(h); o.hide_render = h; o.location = (i // 3 * 1.5, 0, 0)
        dk.save_blend("animals.blend")


SIZE = dict(cow_a=(3.5, .70), cow_b=(3.5, .80), horse=(3.9, .95), deer=(2.7, .72), seal=(2.0, .22), pelican=(1.45, .40), dog=(1.45, .33))


def shape(names, res=(330, 270)):
    """Clay views straight from the bodies: dense, then LOD0 and LOD2."""
    import trees_view as TV
    from PIL import Image, ImageDraw
    ims = []
    def clay(V, T, az, d, h):
        a = math.radians(az); e = math.radians(8); eye = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); z = eye; x = norm(np.cross([0, 0, 1.0], z)); y = np.cross(z, x); s = res[1] * 0.92 / (d * 0.68); Q = V - (0, 0, h); S = np.stack([Q @ x, Q @ y, Q @ z], 1); W, H = res[0] * 2, res[1] * 2; tid, b1, b2, _, _ = raster_ortho(S.astype(np.float32), T.astype(np.int64), W, H, -res[0] / s / 2, res[1] / s / 2, 2 * s, 2 * s); N = vertex_normals(V, T); f = T[tid]; n = norm(N[f[..., 0]] * (1 - b1 - b2)[..., None] + N[f[..., 1]] * b1[..., None] + N[f[..., 2]] * b2[..., None]); L = norm(x * 0.65 + y * 0.75 + z * 0.55); c = 0.16 + 0.70 * np.clip(n @ L, 0, 1) + 0.14 * np.clip(-(n @ x), 0, 1); c = np.where(tid >= 0, c, 0.42); return (np.clip(c.reshape(res[1], 2, res[0], 2).mean((1, 3)), 0, 1) * 255).astype(np.uint8)
    for nm in names:
        D = pickle.load(open(f"{WORK}/an_{nm}.pkl", "rb")); d, h = SIZE[nm]; row = [clay(D["V"], D["T"], a, d, h) for a in (90, 0, 35)] + [clay(D["lods"][0]["P"], D["lods"][0]["T"], 325, d, h), clay(D["lods"][2]["P"], D["lods"][2]["T"], 90, d, h)]; ims.append(np.concatenate(row, 1))
    im = Image.fromarray(np.concatenate(ims, 0)); im = im.resize((1000, im.height * 1000 // im.width), Image.LANCZOS); im.save(f"{WORK}/animals_shape.png"); print("shape", im.size)


def look(names, views=((0, 65, 40), (0, 20, 60), (0, 200, 40), (1, 65, 40), (2, 65, 40)), res=(330, 270), out="animals_look", zoom=1.0):
    import trees_view as TV, dk
    from PIL import Image
    f = os.path.join(dk.MODELS, "animals.glb"); sc = TV.Scene(); ims, lab = [], []
    for nm in names:
        d, h = SIZE[nm]
        for lod, az, sun in views:
            sc.clear(); sc.add(f, f"{nm}_LOD{lod}"); ims.append(sc.render(TV.orbit(az, d * zoom, h + 0.35), (0, h, 0), res, 40, sun)); lab.append(f"{nm} LOD{lod} {az} sun {sun}")
    p = TV.grid(ims, len(views), f"{WORK}/{out}.png", lab); im = Image.open(p); im.resize((1000, im.height * 1000 // im.width), Image.LANCZOS).save(p)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"; names = [a for a in sys.argv[2:] if a in MAKE] or list(MAKE)
    if cmd == "body":
        [body(n) for n in names]; shape(names)
    if cmd == "shape":
        shape(names)
    if cmd == "paint":
        [paint(n, l) for n in names for l in (0, 2)]
    if cmd == "build":
        build(names, "noblend" not in sys.argv)
    if cmd == "look":
        look(names)
    if cmd == "near":
        look(names, ((0, 60, 35), (0, 330, 300)), (500, 400), "animals_near", 0.85)
