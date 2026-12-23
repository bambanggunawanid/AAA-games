"""Everything that stands in the world: rails, signs, poles, rocks, trees, shrubs, the finish by the beach.

    python art/world/place.py        writes instances.json and the lists in world.json

Order matters: things with a fixed place first, then rock, trees, boulders, shrubs, each keeping clear of what is there already.
`e` is always the distance beyond the asphalt edge in metres, side +1 is the rider's right.
"""
from __future__ import annotations
import sys
import numpy as np
import numba as nb
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from common import *
import road as roadmod
from corridor import LOT, TURNOUTS, lot_frame, world_json, write_world, turnout

RAIL = 1.1                                   # guard rail face beyond the asphalt edge, the simulation counts on it
WIND = np.array([0.93, 0.37])                # where the sea wind blows to (x, z)


# ---------------------------------------------------------------- rotations as (x, y, z, w)
def turn(axis_, a):
    a = np.atleast_1d(np.asarray(a, float)); q = np.zeros((len(a), 4)); q[:, axis_] = np.sin(a / 2); q[:, 3] = np.cos(a / 2); return q


def mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.atleast_2d(a), -1, 0); bx, by, bz, bw = np.moveaxis(np.atleast_2d(b), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz], -1)


def lean_to(n, amount=1.0):
    """Rotation that takes "up" towards the normals n (k, 3)."""
    n = np.atleast_2d(n); v = np.stack([n[:, 2], np.zeros(len(n)), -n[:, 0]], -1); c = np.clip(n[:, 1], -1, 1); a = np.arccos(c) * amount
    l = np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]; return np.concatenate([v / l * np.sin(a / 2)[:, None], np.cos(a / 2)[:, None]], 1)


def rotate(q, v):
    q = np.atleast_2d(q); v = np.atleast_2d(v); u = q[:, :3]; t = 2 * np.cross(u, v); return v + q[:, 3:] * t + np.cross(u, t)


class Things:
    def __init__(self):
        self.rows = []; self.count = 0

    def add(self, name, x, y, z, q=None, scale=1.0, tint=0xFFFFFF, yaw=None):
        """Adds one or many; returns their ids."""
        x = np.atleast_1d(np.asarray(x, float)); n = len(x); f = lambda v: np.broadcast_to(np.asarray(v), (n,)).copy()
        if q is None: q = turn(1, f(0.0 if yaw is None else yaw).astype(float))
        name = np.broadcast_to(np.asarray(name, dtype=object), (n,)); ids = np.arange(self.count, self.count + n); self.count += n
        self.rows.append((name, np.stack([x, f(y).astype(float), f(z).astype(float)], -1), np.broadcast_to(q, (n, 4)).copy(), f(scale).astype(float), f(tint).astype(int), ids))
        return ids

    def pack(self):
        c = [np.concatenate(v) for v in zip(*self.rows)]; name, pos, q, sc, tint, ids = c; types = sorted(set(name))
        t = np.array([types.index(n) for n in name]); o = np.argsort(t, kind="stable")
        at = np.empty(len(ids), int); at[ids[o]] = np.arange(len(ids)); q = q / np.linalg.norm(q, axis=1, keepdims=True); q = np.where(q[:, 3:] < 0, -q, q)
        f = dict(types=types, count=len(t), pos=np.round(pos[o] * 100).astype(int).ravel().tolist(), quat=np.round(q[o] * 32767).astype(int).ravel().tolist(),
                scale=np.round(sc[o] * 1000).astype(int).tolist(), type=t[o].tolist(), tint=tint[o].tolist())
        return f, at


class Taken:
    """Discs that are occupied."""

    def __init__(self):
        self.p = np.zeros((0, 2)); self.r = np.zeros(0)

    def put(self, x, z, r):
        x = np.atleast_1d(np.asarray(x, float)); z = np.broadcast_to(np.asarray(z, float), x.shape); self.p = np.concatenate([self.p, np.stack([x, z], -1)])
        self.r = np.concatenate([self.r, np.broadcast_to(np.asarray(r, float), x.shape)])

    def free(self, x, z, r):
        x = np.atleast_1d(np.asarray(x, float))
        if not len(self.p) or not len(x): return np.ones(len(x), bool)
        q = np.stack([x, np.broadcast_to(np.asarray(z, float), x.shape)], -1); r = np.broadcast_to(np.asarray(r, float), x.shape); ok = np.ones(len(x), bool)
        if len(x) < 24: return (np.hypot(q[:, None, 0] - self.p[None, :, 0], q[:, None, 1] - self.p[None, :, 1]) >= self.r[None] + r[:, None]).all(1)
        for lo, hi in ((0, 1.2), (1.2, 4), (4, 99)):                                       # by size, so that big things do not make every search wide
            m = (self.r > lo - (lo == 0)) & (self.r <= hi)
            if not m.any(): continue
            t = cKDTree(self.p[m]); k = min(6, int(m.sum())); d, i = t.query(q, k=k); d = d.reshape(len(x), -1); i = i.reshape(len(x), -1)
            ok &= (d >= self.r[m][i] + r[:, None]).all(1)
        return ok


def spaced(x, z, r, rng):
    """Keeps a subset in which no two discs overlap (greedy, random order)."""
    n = len(x); order = rng.permutation(n); t = cKDTree(np.stack([x, z], -1)); near_ = t.query_ball_point(np.stack([x, z], -1), 2 * np.max(r) if n else 1)
    state = np.zeros(n, int)
    for i in order:
        if state[i]: continue
        state[i] = 1
        for j in near_[i]:
            if j != i and state[j] == 0 and (x[i] - x[j]) ** 2 + (z[i] - z[j]) ** 2 < (r[i] + r[j]) ** 2: state[j] = 2
    return state == 1


def hues(rng, n, light=(0.80, 1.0), warm=0.06, base=(1.0, 1.0, 1.0)):
    """Tints near white: brightness, and a little drift between warm and cool."""
    l = rng.uniform(*light, n); w = rng.normal(0, warm, n); c = np.stack([l * (1 + w), l, l * (1 - w)], -1) * np.array(base)
    c = np.clip(np.round(c * 255), 0, 255).astype(int); return c[:, 0] << 16 | c[:, 1] << 8 | c[:, 2]


# ---------------------------------------------------------------- the world as placement sees it
class World:
    def __init__(self):
        self.r = r = load_road(); self.g, self.raw = load_ground(r); c = load("cover"); self.c = {k: v.astype(float) for k, v in c.items()}
        self.box = models(); self.tree = cKDTree(np.stack([r.x, r.z], -1)); self.things = Things(); self.taken = Taken()
        self.y = self.g.y; self.sea = L_coast()

    def at(self, k, x, z):
        return sample(self.c[k], x, z)

    def beside(self, x, z):
        """s, d, e of the nearest pass."""
        r = self.r; d, i = self.tree.query(np.stack([np.atleast_1d(x), np.atleast_1d(z)], -1)); ux, uz = x - r.x[i], z - r.z[i]
        s = i + ux * r.tx[i] + uz * r.tz[i]; o = -ux * r.tz[i] + uz * r.tx[i]
        hw = np.where(o > 0, r.hwr[i], r.hwl[i]); out = np.abs(s - i) > 1.2; e = np.where(out, d, np.abs(o)) - hw; return np.clip(s, 0, r.n - 1), o, e

    def spot(self, s, side, e):
        """World x, z at `e` metres beyond the edge, and the yaw of the road there."""
        s = np.asarray(s, float); hw = np.where(np.asarray(side) > 0, np.interp(s, self.r.s, self.r.hwr), np.interp(s, self.r.s, self.r.hwl))
        x, y, z = self.r.point(s, np.asarray(side) * (hw + e)); return x, z, np.interp(s, self.r.s, self.r.yaw)

    def shoulder(self, s, side, e):
        """Height of the road mesh beyond the edge."""
        r = self.r; hw = np.where(np.asarray(side) > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl))
        return np.interp(s, r.s, r.y) - np.asarray(side) * (hw + e) * np.tan(np.interp(s, r.s, r.bank)) - np.clip(e, 0, 6) * FALL

    def put(self, name, x, z, yaw=0.0, scale=1.0, sink=0.0, align=0.0, tint=0xFFFFFF, room=None, roll=None, y=None):
        """Stands things on the ground: `align` 0 upright .. 1 square to the slope, `sink` metres into it."""
        x = np.atleast_1d(np.asarray(x, float)); z = np.broadcast_to(np.asarray(z, float), x.shape); q = turn(1, np.broadcast_to(yaw, x.shape))
        if roll is not None: q = mul(roll, q)
        if align: q = mul(lean_to(self.g.normal(x, z), align), q)
        ids = self.things.add(name, x, (self.y(x, z) if y is None else y) - sink, z, q, scale, tint)
        if room is not None: self.taken.put(x, z, room)
        return ids


def L_coast():
    from land import coast_raster
    return coast_raster(1024, HALF)[0].astype(float)


@nb.njit(parallel=True)
def viewshed(h, cell, half, vx, vy, vz, reach, rays):
    """How many of the viewpoints see each cell (ground plus a metre and a half)."""
    n = h.shape[0]; T = nb.get_num_threads(); acc = np.zeros((T, n, n), np.int32)
    for v in nb.prange(vx.size):
        me = nb.get_thread_id(); last = np.full((n, n), 0, np.uint8)
        for k in range(rays):
            a = 2 * math.pi * k / rays; dx = math.cos(a); dz = math.sin(a); best = -9.0; t = 6.0
            while t < reach:
                i = int((vx[v] + dx * t + half) / cell); j = int((vz[v] + dz * t + half) / cell)
                if i < 0 or j < 0 or i >= n or j >= n: break
                g = h[j, i]; q = (g - vy[v]) / t
                if (g + 1.5 - vy[v]) / t >= best and not last[j, i]: last[j, i] = 1; acc[me, j, i] += 1
                best = max(best, q); t += max(cell * 0.6, t * 0.012)
    return acc.sum(0)


def seen_from_road(w):
    h = w.g.raster(); m = 512; small = h.reshape(m, N // m, m, N // m).max((1, 3)); i = np.arange(4, w.r.n, 22)
    v = viewshed(small, 2 * HALF / m, HALF, w.r.x[i], w.r.y[i] + 2.2, w.r.z[i], 2600.0, 1400); return v.astype(float)


# ---------------------------------------------------------------- bends
def bends(r):
    """(first, last, apex, turn sign +1 right, smallest radius)"""
    k = gaussian_filter1d(r.kappa, 3); on = np.abs(k) > 1 / 170; out = []; i = 0
    while i < r.n:
        if not on[i]: i += 1; continue
        j = i
        while j < r.n - 1 and on[j + 1] and np.sign(k[j + 1]) == np.sign(k[i]): j += 1
        q = np.abs(k[i:j + 1])
        if j - i > 12: out.append((i, j, int(round((np.arange(i, j + 1) * q).sum() / q.sum())), int(np.sign(k[i])), 1 / q.max()))
        i = j + 1
    return out


# ================================================================ things with a fixed place
def fixed(w, rng):
    r, T = w.r, w.things; b = r.bridge; q = mul(turn(1, b["yaw"]), turn(0, -b["pitch"])); T.add("bridge", b["x"], b["y"], b["z"], q)
    for name, s in (("arch_start", r.data["start"]), ("arch_finish", r.data["finish"])):
        T.add(name, r.x[s], r.y[s] - 0.10, r.z[s], yaw=r.yaw[s] + np.pi)
        for d in (-6.2, 6.2): w.taken.put(r.x[s] + r.rx[s] * d, r.z[s] + r.rz[s] * d, 1.4)
    B = bends(r); log("bends", [(a[2], round(a[3] * a[4])) for a in B]); rails(w); signs(w, B, rng); lines = poles(w, rng); fences(w, rng); overlook(w, rng)
    finish(w, rng); small_props(w, B, rng); return lines, B


def rails(w):
    r = w.r; face = -w.box["guardrail"][0][0]
    for name, side in (("rail_l", -1), ("rail_r", 1)):
        for a, b in roadmod.flag_ranges()[name]:
            s = np.arange(a, b + 0.01, 0.25); e = np.full_like(s, RAIL + face)
            for end, sign in ((roadmod.DECK0, 1), (roadmod.DECK1, -1)):                              # closes up to the parapet of the bridge
                e = np.minimum(e, lerp(0.5 + face, RAIL + face, sstep(0, 9, (end - s) * sign))) if abs((b if sign > 0 else a) - end) < 4 else e
            x, z, _ = w.spot(s, side, e); y = w.shoulder(s, side, e)
            l = np.concatenate([[0], np.cumsum(np.hypot(np.hypot(np.diff(x), np.diff(z)), np.diff(y)))]); n = int(np.ceil(l[-1] / 3.99))
            q = np.linspace(0, l[-1], n + 1); P = np.stack([np.interp(q, l, v) for v in (x, y, z)], -1)
            A, C = (P[:-1], P[1:]) if side < 0 else (P[1:], P[:-1])                                   # the face looks to -X, so on the right the segment runs uphill
            d = C - A; yaw = np.arctan2(d[:, 0], d[:, 2]); pitch = np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])); m = (A + C) / 2
            w.things.add("guardrail", m[:, 0], m[:, 1], m[:, 2], mul(turn(1, yaw), turn(0, -pitch))); w.taken.put(m[:, 0], m[:, 2], 0.5)
            for i, out, near_deck in ((0, -1, abs(a - roadmod.DECK1) < 4), (n, 1, abs(b - roadmod.DECK0) < 4)):          # energy absorbing ends, not where the bridge takes over
                if near_deck: continue
                d = (P[1] - P[0] if i == 0 else P[-1] - P[-2]) * out
                w.things.add("guardrail_end", *P[i], mul(turn(1, np.arctan2(d[0], d[2])), turn(0, -np.arctan2(d[1], np.hypot(d[0], d[2])))))


def signs(w, B, rng):
    r = w.r
    def sign(name, s, side=1, e=1.85, toe=0.05):
        e += 0.35 if r.has("rail_r" if side > 0 else "rail_l")[int(s)] else 0                          # behind the rail where there is one
        x, z, yaw = w.spot(float(s), side, e); w.put(name, x, z, yaw + np.pi + side * toe + rng.normal(0, 0.02), sink=0.04, roll=turn(2, rng.normal(0, 0.012)), room=0.7)
    sign("sign_grade", 74); sign("sign_speed", 352)
    for a, b, c, t, R in B:
        side = "r" if t > 0 else "l"
        if R < 25: sign("sign_hairpin_" + side, c - 88)
    for s in (836, 2832, 3262): sign("sign_winding", s)
    for c in (526, 1977, 2804, 3867):                                                                 # single bends after a fast stretch
        a = next(b for b in B if abs(b[2] - c) < 12); sign("sign_turn_" + ("r" if a[3] > 0 else "l"), a[0] - 84 + 0.0)
    sign("sign_turn_r", 1410 - 90 + 6)
    n = 0
    for a, b, c, t, R in B:
        if R >= 48: continue
        # the outside of the bend is longer than its middle
        step = 12.5 if R > 25 else 9.0; side = -t; hw = np.interp(c, r.s, r.hwl if side < 0 else r.hwr); along = 1 + (hw + 2) / R
        s = np.arange(a + 4, b - 2, max(12.4, step) / along)
        for q in s:
            e = 1.95 + (0.35 if r.has("rail_r" if side > 0 else "rail_l")[int(q)] else 0); x, z, _ = w.spot(q, side, e)
            back = max(q - (17 if R < 25 else 30), 0); fx, _, fz = r.point(back, 1.0)
            w.put("chevron" if t > 0 else "chevron_l", x, z, np.arctan2(fx - x, fz - z) + rng.normal(0, 0.03), sink=0.04, roll=turn(2, rng.normal(0, 0.015)), room=0.7); n += 1
    log("chevrons", n)
    # reflector posts where nothing else marks the edge
    used = np.zeros(r.n, bool)
    for a, b, c, t, R in B: used[max(a - 6, 0):b + 6] |= R < 48
    for side in (-1, 1):
        railf = r.has("rail_r" if side > 0 else "rail_l"); s = 470.0 + (0 if side > 0 else 9)
        while s < 4270:
            k = abs(r.kappa[int(s)]); i = int(s)
            if not (used[i] or railf[i] or r.has("bridge")[i] or turnout(np.array([s]), side)[0] > 0.5):
                x, z, yaw = w.spot(s, side, 1.35 + rng.uniform(-0.1, 0.1))
                w.put("delineator", x, z, yaw + np.pi + rng.normal(0, 0.12), sink=0.03, roll=turn(0, rng.normal(0, 0.05)), room=0.35)
            s += 24 if k > 1 / 170 else 38


def string(w, guide, lanes=(0.0, 3.0, -3.0, 6.0), step=2.0):
    """Pole places along a guide curve: spans near 46 m, wires well above ground and road, poles on firm ground off the asphalt.  Cheapest chain by dynamic programming."""
    g = np.array(guide); l = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(g, axis=0).T))]); q = np.arange(0, l[-1], step)
    c = np.stack([np.interp(q, l, g[:, 0]), np.interp(q, l, g[:, 1])], -1); c = gaussian_filter1d(c, 3, axis=0, mode="nearest"); t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True); n = np.stack([-t[:, 1], t[:, 0]], -1)
    K = len(lanes); P = c[:, None] + n[:, None] * np.array(lanes)[None, :, None]; x, z = P[..., 0], P[..., 1]; y = w.y(x, z)
    e = w.beside(x.ravel(), z.ravel())[2].reshape(x.shape); m = w.at("slope", x, z)
    ok = (e > 3.0) & w.taken.free(x.ravel(), z.ravel(), 0.9).reshape(x.shape) & (sample(w.sea, x, z) > 8)
    own = np.abs(np.array(lanes))[None] * 0.05 + 3 * sstep(0.5, 1.0, m) + np.where(ok, 0, 1e6); best = np.full(x.shape, 1e9)
    back = np.zeros(x.shape + (2,), int); best[:3] = own[:3]; u = np.linspace(0.06, 0.94, 12); lo, hi = int(34 / step), int(58 / step)
    for i in range(lo, len(q)):
        j = np.arange(max(i - hi, 0), i - lo + 1); xa, za, ya = x[j][:, :, None], z[j][:, :, None], y[j][:, :, None]
        xb, zb, yb = x[i][None, None], z[i][None, None], y[i][None, None]; L = np.hypot(xb - xa, zb - za)
        f = lambda p, r: p[..., None] * (1 - u) + r[..., None] * u; X, Z = f(xa, xb), f(za, zb)
        wire = f(ya, yb) + 9.05 - (0.2 + L ** 2 * 0.00055)[..., None] * 4 * u * (1 - u); high = wire - w.y(X, Z); on = sample(w.g.edge, X, Z) < 1.5
        short = np.maximum(np.where(on, 7.0, 5.4) - high, 0).max(-1)
        cost = best[j][:, :, None] + ((L - 46) / 4.5) ** 2 + 30 * short ** 2 + np.where((L > 53) | (L < 37), 60, 0) + own[i][None, None]
        k = cost.reshape(-1, K).argmin(0); best[i] = cost.reshape(-1, K)[k, np.arange(K)]; back[i, :, 0] = j[k // K]; back[i, :, 1] = k % K
    tail = best[-10:]; i, k = np.unravel_index(tail.argmin(), tail.shape); i += len(q) - 10; out = []
    while True:
        out.append((float(x[i, k]), float(z[i, k])))
        if i < 3: break
        i, k = back[i, k]
    return np.array(out[::-1]), float(best[-10:].min())


def poles(w, rng):
    """The line starts at the overlook on the left, crosses in the first sweeper, runs above the cut and round the hairpins, crosses back and ends at the canyon.  A second one leads from the bridge to the beach."""
    def beside(side, pts):
        s = np.arange(pts[0][0], pts[-1][0], 4.0); x, z, _ = w.spot(s, side, np.interp(s, [p[0] for p in pts], [p[1] for p in pts])); return list(zip(x.tolist(), z.tolist()))

    p, t, n, _, _ = lot_frame(w.r); lines = []; every = []
    up = beside(-1, [(12, 9), (60, 3.6), (420, 3.6), (446, 5)]) + beside(1,
            [(496, 6), (640, 5.5), (820, 7), (915, 9), (945, 15), (1330, 15), (1365, 10), (1470, 9)]) + [(232, -1214), (196, -1247), (150, -1240),
            (104, -1226), (74, -1190)] + beside(1, [(1866, 6), (2000, 8), (2190, 6)]) + beside(-1, [(2246, 5), (2400, 10), (2484, 16)])
    down = beside(-1, [(2714, 14), (2960, 17), (3240, 17), (3300, 9), (3560, 11), (3800, 8), (4300, 9)]) + [tuple(p + t * u - n * v) for u,
            v in ((-62, 34), (-18, 33.5), (28, 33), (76, 27))]
    for guide in (up, down):
        Q, cost = string(w, guide); d = np.diff(Q, axis=0); L = np.linalg.norm(d, axis=1); u = d / L[:, None]
        mid = np.concatenate([u[:1], u[:-1] + u[1:], u[-1:]]); k = len(Q)
        names = np.array(["pole_transformer" if i in (1, k - 1) or i % 11 == 6 else "pole" for i in range(k)], dtype=object)
        ids = w.put(names, Q[:, 0], Q[:, 1], np.arctan2(mid[:, 0], mid[:, 1]), 1.0, 0.05, 0, hues(rng, k, (0.86, 1.0), 0.03), room=1.6,
                roll=mul(turn(0, rng.normal(0, 0.012, k)), turn(2, rng.normal(0, 0.012, k))))
        lines.append(ids.tolist()); every.append(Q); log(f"poles {k}, spans {L.min():.0f}..{L.max():.0f} m, cost {cost:.0f}")
    w.pole_xz = np.concatenate(every); return lines


def fences(w, rng):
    for s0, s1, side, e in ((1986, 2126, 1, 7.4), (2168, 2256, -1, 8.2)):
        q = np.arange(s0, s1, 0.5); ee = e + 0.9 * np.sin(q / 23) + 0.5 * np.sin(q / 9 + 2); x, z, _ = w.spot(q, side, ee)
        l = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); k = np.arange(0, l[-1], 2.94); px, pz = np.interp(k, l, x), np.interp(k, l, z)
        py = w.y(px, pz)
        # +X runs along the fence; a gap here and there
        dx, dy, dz = np.diff(px), np.diff(py), np.diff(pz); L = np.hypot(dx, dz); yaw = np.arctan2(-dz, dx); m = np.arange(len(L)); gone = (m % 17 == 11)
        q = mul(turn(1, yaw), turn(2, np.arctan2(dy, L))); keep = ~gone
        w.things.add("fence", (px[:-1] + dx / 2)[keep], (py[:-1] + dy / 2)[keep] - 0.06, (pz[:-1] + dz / 2)[keep], q[keep], 1.0, hues(rng, int(keep.sum()), (0.84, 1.0), 0.03))
        w.taken.put(px, pz, 0.9)


def overlook(w, rng):
    r = w.r; t = np.array([r.tx[0], r.tz[0]]); n = np.array([-t[1], t[0]]); o = np.array([r.x[0], r.z[0]]); at = lambda u, v: tuple(o + t * u + n * v); yaw = r.yaw[0]
    x, z = at(17, -16.5); w.put("wagon", x, z, yaw + 0.42, tint=0x9FB7B0, room=3.2)
    x, z = at(33, -18.5); w.put("bench", x, z, yaw - 1.25, room=1.4); x, z = at(37.5, -17.6); w.put("trash_can", x, z, 0.7, room=0.7)
    x, z = at(3, -19.5); w.put("picnic_table", x, z, yaw + 0.9, room=2.2); x, z = at(47, -9.2); w.put("boulder_sign", x, z, yaw + np.pi + 0.35, sink=0.05, room=1.8)
    for u, v in ((-12, -21), (-15, -14), (-15.5, -7), (-15.5, 0), (-13, 7)):                              # logs of rock that keep cars off the edge
        x, z = at(u, v); w.put("rock_b" if v < -10 else "rock_e", x, z, rng.uniform(0, 6.3), rng.uniform(0.8, 1.2), 0.22, 0.6, hues(rng, 1)[0], room=1.0)


def finish(w, rng):
    """The lot, the shack, the beach."""
    r = w.r; p, t, n, _, _ = lot_frame(r); at = lambda u, v: tuple(p + t * u + n * v); yaw = float(np.arctan2(t[0], t[1]))
    f = lambda name, u, v, turn_=0.0, **k: w.put(name, *at(u, v), yaw + turn_, **k)
    f("beach_shack", 38, -31, -np.pi / 2 - 0.30, room=5.5, sink=0.12); f("surf_rack", 28, -27.5, -np.pi / 2 - 0.1, room=2.0)
    f("van", 8, -23.5, np.pi / 2 + 0.05, tint=0xE8D7B4, room=3.4); f("wagon", 1.5, -23.2, np.pi / 2 - 0.04, tint=0xB5523A, room=3.4)
    f("pickup", -11.5, -23.6, -np.pi / 2 + 0.03, tint=0x7E9AA6, room=3.4)
    f("van", 22, 18.0, np.pi / 2 + 0.06, tint=0x8FB0A0, room=3.4); f("pickup", 34, 17.6, np.pi / 2 - 0.05, tint=0xD9C9A6, room=3.4)
    f("wagon", -22, 17.8, -np.pi / 2, tint=0xC98F3D, room=3.4)
    for u, v, a in ((52, -20, 0.4), (58, -9, -0.3), (47, -39, 1.1)): f("picnic_table", u, v, a, room=2.0)
    for u, v in ((63, 2), (62, 14)): f("bench", u, v, np.pi * 0 + 0.0, room=1.3)
    f("trash_can", 60, -3, 0.3, room=0.7); f("trash_can", 31, -22.6, 1.0, room=0.7); f("boulder_sign", -46, 19, np.pi - 0.35, sink=0.05, room=1.8)
    # the beach: tower north of the line of the road, pier to the south, both square to the water
    c = coast_points(); 
    def shore(z0, d):
        i = int(np.argmin(np.abs(c[:, 1] - z0))); a, b = c[max(i - 3, 0)], c[min(i + 3, len(c) - 1)]; e = (b - a) / np.hypot(*(b - a))
        sea = np.array([-abs(e[1]), e[0] * np.sign(e[1])]); q = c[i] - sea * d; return q, sea
    q, sea = shore(566, 41); w.put("lifeguard_tower", *q, np.arctan2(sea[0], sea[1]) + 0.12, sink=0.15, room=3.0)
    q, sea = shore(738, -4); w.things.add("pier", q[0], 0.0, q[1], yaw=np.arctan2(sea[0], sea[1])); w.pier = (q, sea)
    for z0, d, k in ((620, 30, 1), (640, 46, 2)):
        q, sea = shore(z0, d); w.put("surf_rack" if k == 1 else "picnic_table", *q, np.arctan2(sea[0], sea[1]) + 0.5 * k, sink=0.06, room=1.8)


def coast_points():
    from land import coastline
    c = coastline(6)[:, :2]; return c[np.abs(c[:, 1]) < HALF]


def small_props(w, B, rng):
    r = w.r
    for a, b, c, t, R in B:                                                                              # straw where a mistake would hurt
        if R > 25: continue
        for k, q in enumerate(np.arange(c + 5, b + 9, 1.75)):
            x, z, yaw = w.spot(q, -t, 3.7 + 0.12 * (k % 3)); 
            if w.taken.free(x, z, 0.35)[0]: w.put("haybale", x, z, yaw + np.pi / 2 + rng.normal(0, 0.10), 1.0, 0.02, 0.8, hues(rng, 1, (0.88, 1.0))[0], room=0.6)
        for q in np.arange(c + 6, b + 6, 3.4):
            x, z, yaw = w.spot(q, -t, 3.72); w.put("haybale", x, z, yaw + np.pi / 2 + rng.normal(0, 0.14), 0.98, -0.37, 0.8, hues(rng, 1, (0.88, 1.0))[0])
    for s in (40, 46, 52):
        for side in (-1, 1): x, z, _ = w.spot(s, side, 0.7); w.put("cone", x, z, rng.uniform(0, 6.3), sink=0.01, align=1, room=0.4)
    for i, s in enumerate(np.linspace(4222, 4284, 7)):
        for side in (-1, 1): x, z, _ = w.spot(s, side, 0.75); w.put("cone", x, z, rng.uniform(0, 6.3), sink=0.01, align=1, room=0.4)
    for k in range(3): x, z, yaw = w.spot(1346.0 - k * 0.55, -1, 2.0); w.put("mailbox", x, z, yaw + np.pi / 2 + rng.normal(0, 0.12), room=0.6)
    x, z, yaw = w.spot(3960.0, 1, 8.5); w.put("picnic_table", x, z, yaw + 0.7, room=2.0); x, z, yaw = w.spot(3943.0, 1, 7.6); w.put("trash_can", x, z, 0.4, room=0.7)
    x, z, yaw = w.spot(3098.0, 1, 9.5); w.put("bench", x, z, yaw - np.pi / 2, room=1.2); x, z, yaw = w.spot(2300.0, 1, 10.2)
    w.put("bench", x, z, yaw - np.pi / 2 + 0.2, room=1.2)
    x, z, yaw = w.spot(2292.0, 1, 7.2); w.put("pickup", x, z, yaw + 0.12, tint=0xA9553C, room=3.2); x, z, yaw = w.spot(770.0, -1, 7.0)
    w.put("van", x, z, yaw + 0.08, tint=0xC9B88E, room=3.2)


# ================================================================ rock
def cliffs(w, rng):
    """Rock faces along the cuts.  Every module is moved into the slope until its top disappears in the ground behind it."""
    r = w.r; fr = roadmod.flag_ranges(); n = 0; ends = []
    for name, side in (("cut_l", -1), ("cut_r", 1)):
        for a, b in fr[name]:
            s = a - 3.0; last = None
            while s < b + 3:
                kind = "cliff_" + "abcd"[int(rng.integers(0, 4))]
                if kind == last: kind = "cliff_" + "abcd"[("abcd".index(kind[-1]) + 1) % 4]
                last = kind; lo, hi = w.box[kind]; sc = rng.uniform(0.92, 1.32); taper = min(1.0, (min(s - a, b - s) + 9) / 16); sc *= 0.72 + 0.28 * max(taper, 0)
                for row in range(3):
                    if not wall(w, kind, s + rng.uniform(-0.6, 0.6), side, sc * (1 if row == 0 else rng.uniform(0.82, 1.05)), row, rng): break
                    n += 1; kind = "cliff_" + "abcd"[int(rng.integers(0, 4))]
                R = 1 / max(abs(np.interp(s, r.s, r.kappa)), 1e-4); out = 1 + side * -np.sign(np.interp(s, r.s, r.kappa)) * 11 / max(R, 12)
                s += (hi[0] - lo[0]) * sc * rng.uniform(0.62, 0.74) / max(out, 0.45)
            ends += [(a - 7, side), (b + 7, side), (a - 14, side), (b + 15, side)]
    log("cliff modules", n); return ends


def wall(w, kind, s, side, sc, row, rng):
    r = w.r; lo, hi = w.box[kind]; top = hi[1] * sc * 0.94; deep = -lo[2] * sc; e = np.arange(4.6, 26, 0.25)
    hw = float(np.interp(s, r.s, r.hwr if side > 0 else r.hwl)); x, z, yaw = w.spot(np.full_like(e, s), side, e); g = w.y(x, z)
    foot = float(np.interp(5.2, e, g)); base = foot + row * 4.1 * sc
    if row and g.max() < base + 2.2: return False
    want = base + top; sink = 0.35 + 0.10 * sc
    # first place where the ground behind the module is as high as its top
    ok = np.interp(e + deep * 0.85, e, g) >= want - sink - 0.15; first = 5.35 + hi[2] * sc + (0.0 if row == 0 else 1.2)
    if ok.any(): at = max(float(e[ok.argmax()]), first)
    else:
        k = int(np.argmax(g[: int((17 - 4.6) / 0.25)])); at = max(float(e[k]) - deep * 0.85, first); sink = max(sink, want - float(g[k]) + 0.15)
        if sink > top * 0.72 or (row and sink > top * 0.45): return False
    x, z, yaw = w.spot(float(s), side, at); 
    if row == 0:
        _, _, near_ = w.beside(np.array([x - side * r.rx[int(s)] * hi[2] * sc]), np.array([z - side * r.rz[int(s)] * hi[2] * sc]))
        if near_[0] < 2.6: return False
    face = float(yaw) + (-np.pi / 2 if side < 0 else np.pi / 2) * -1; face = float(np.arctan2(-side * np.interp(s, r.s, r.rx), -side * np.interp(s, r.s, r.rz)))
    grade = float(np.interp(s, r.s, r.grade)); q = mul(turn(1, face + rng.normal(0, 0.07)), turn(2, side * grade * -0.6 + rng.normal(0, 0.035)))
    w.things.add(kind, x, base - sink, z, q, sc, hues(rng, 1, (0.86, 1.0), 0.03)[0]); 
    if row == 0:
        for u in (-3, 0, 3): w.taken.put(x + r.tx[int(s)] * u * sc, z + r.tz[int(s)] * u * sc, 1.6 * sc)
    return True


def stones(w, x, z, size, rng, kinds="abcdef", sink=(0.18, 0.42), tilt=0.35, room=0.8, tint=(0.80, 1.0), mind=1.7, name="rock_"):
    """Boulders of about `size` metres, half buried and tilted; drops the ones that would come too near the road."""
    x, z = np.asarray(x, float), np.asarray(z, float); size = np.broadcast_to(np.asarray(size, float), x.shape); _, _, e = w.beside(x, z); half = size * 0.62
    ok = (e - half > mind) & w.taken.free(x, z, half * room)
    x, z, size, half = x[ok], z[ok], size[ok], half[ok]; ok = spaced(x, z, half * 0.6, rng) if len(x) else ok[:0]; x, z, size, half = x[ok], z[ok], size[ok], half[ok]; n = len(x)
    if not n: return 0
    k = np.array([name + kinds[i] for i in rng.integers(0, len(kinds), n)], dtype=object); high = np.array([w.box[v][1][1] for v in k])
    wide = np.array([max(w.box[v][1][0] - w.box[v][0][0], w.box[v][1][2] - w.box[v][0][2]) for v in k]); sc = size / wide
    roll = mul(turn(0, rng.normal(0, tilt, n)), turn(2, rng.normal(0, tilt, n)))
    w.put(k, x, z, rng.uniform(0, 2 * np.pi, n), sc, high * sc * rng.uniform(*sink, n) + 0.02, 0.7, hues(rng, n, tint, 0.035), roll=roll)
    w.taken.put(x, z, half * room); return n


def family(rng, x, z, big, count, spread=2.4):
    """Smaller stones around a big one."""
    a = rng.uniform(0, 2 * np.pi, count); d = big * rng.uniform(0.55, spread, count)
    return x + np.cos(a) * d, z + np.sin(a) * d, big * np.clip(rng.lognormal(-1.35, 0.5, count), 0.10, 0.6)


def outcrops(w, ends, seen, rng):
    """Bare rock beyond the ends of the cuts, on steep spurs, in the canyon and between the bends of the Esses."""
    n = 0; r = w.r
    def crag(x, z, size, sink=(0.22, 0.42), align=0.55, face=None):
        nonlocal n; x, z = float(x), float(z); _, _, e = w.beside(np.array([x]), np.array([z])); k = "outcrop_" + "ab"[int(rng.integers(0, 2))]
        lo, hi = w.box[k]; sc = size / (hi[0] - lo[0])
        if e[0] - size * 0.55 < 2.0 or not w.taken.free(x, z, size * 0.38)[0]: return
        nn = w.g.normal(np.array([x]), np.array([z]))[0]; down = np.arctan2(nn[0], nn[2]) if face is None else face
        w.put(k, x, z, down + rng.normal(0, 0.4), sc, hi[1] * sc * rng.uniform(*sink), align, hues(rng, 1, (0.84, 1.0), 0.03)[0], room=size * 0.42); n += 1
        fx, fz, fs = family(rng, x, z, size * 0.8, int(rng.integers(3, 8)), 1.5); stones(w, fx, fz, fs, rng)
    for s, side in ends:
        for k in range(2):
            x, z, _ = w.spot(s + rng.uniform(-4, 4), side, rng.uniform(6.2, 9.5) + k * 5); crag(x, z, rng.uniform(2.6, 4.6))
    for s0, s1, count in ((3330, 3800, 46), (900, 1345, 16), (2880, 3300, 12), (1400, 1500, 4)):                     # boulder fields beside the road
        s = rng.uniform(s0, s1, count); side = rng.choice([-1, 1], count); e = 3.6 + rng.exponential(6.5, count)
        for q, sd, o in zip(s, side, e):
            x, z, _ = w.spot(q, sd, o + 1.6); crag(x, z, rng.uniform(2.2, 4.8))
    m = 1024; p = w.c["rock"] * (w.c["ridge"] > 0.35) * (w.c["slope"] < 1.15) * (w.c["coast"] > 25) * (w.c["edge"] > 14); j, i = np.nonzero(p > 0.45)
    k = rng.permutation(len(j))[:900]; X = axis(m, HALF); vis = sample(seen, X[i[k]], X[j[k]])
    x, z = X[i[k]] + rng.uniform(-2, 2, len(k)), X[j[k]] + rng.uniform(-2, 2, len(k)); keep = (vis > 0.5) | (rng.random(len(k)) < 0.15)
    o = spaced(x[keep], z[keep], np.full(int(keep.sum()), 7.0), rng); near_ = np.zeros(len(x), bool); near_[np.flatnonzero(keep)[o]] = True
    for a, b in list(zip(x[near_], z[near_]))[:210]: crag(a, b, rng.uniform(3.0, 7.0), (0.25, 0.5))
    a = np.array([w.r.x[2600], w.r.z[2600]]); t = np.array([r.tx[2600], r.tz[2600]]); nrm = np.array([-t[1], t[0]])                            # canyon walls near the bridge
    for q in range(46):
        u, v = rng.uniform(-66, 66), rng.normal(0, 46); q_ = a + t * u + nrm * v; crag(*q_, rng.uniform(2.6, 6.0), (0.3, 0.55)) if abs(v) > 11 else None
    log("outcrops", n)


def boulders(w, seen, rng):
    r = w.r; before = w.things.count; T = 0
    # families along the road, thick in the Esses, thin elsewhere
    for s0, s1, count, size in ((3300, 3820, 150, 0.75), (900, 1350, 60, 0.6), (1350, 1900, 46, 0.55), (2700, 3300, 60, 0.6), (420, 900, 26, 0.5),
            (1900, 2450, 22, 0.5), (3820, 4260, 40, 0.55), (60, 420, 16, 0.45)):
        s = rng.uniform(s0, s1, count); side = rng.choice([-1, 1], count); e = 2.6 + rng.exponential(9, count); x, z, _ = w.spot(s, side, e)
        big = size * rng.lognormal(0.15, 0.42, count); T += stones(w, x, z, np.clip(big, 0.4, 2.6), rng)
        T += stones(w, *map(np.concatenate, zip(*[family(rng, a, b, c, int(rng.integers(2, 7))) for a, b, c in zip(x, z, big)])), rng)
    # rubble at the foot of the cuts
    fr = roadmod.flag_ranges()
    for name, side in (("cut_l", -1), ("cut_r", 1)):
        for a, b in fr[name]:
            n = int((b - a) * 2.0); s = rng.uniform(a - 8, b + 8, n); e = 3.1 + rng.gamma(2.0, 0.75, n); x, z, _ = w.spot(s, side, e)
            T += stones(w, x, z, np.clip(rng.lognormal(-1.25, 0.55, n), 0.12, 1.1), rng, room=0.5)
            n = int((b - a) / 2.1); s = rng.uniform(a - 6, b + 6, n); e = rng.uniform(1.0, 5.4, n); x, z, _ = w.spot(s, side, e)
            w.put("pebbles_a", x, z, rng.uniform(0, 6.3, n), rng.uniform(0.8, 1.6, n), 0.015, 1.0, hues(rng, n, (0.8, 1.0), 0.04)); T += n
    n = 620; s = rng.uniform(20, 4380, n); s = s[(s < roadmod.DECK0 - 4) | (s > roadmod.DECK1 + 4)]; n = len(s); side = rng.choice([-1, 1], n)
    e = rng.uniform(0.65, 2.6, n); x, z, _ = w.spot(s, side, e)
    w.put("pebbles_a", x, z, rng.uniform(0, 6.3, n), rng.uniform(0.6, 1.25, n), 0.02, 1.0, hues(rng, n, (0.78, 1.0), 0.04))
    # loose rock where the ground is rock: ridges, scars, sea cliffs, the shore
    m = 1024; X = axis(m, HALF); a = w.c["edge"]; vis = np.array(Image.fromarray(seen.astype(np.float32)).resize((m, m), Image.BILINEAR))
    shore = np.exp(-(np.abs(w.sea - 2) / 11) ** 2) * (w.c["sand"] < 0.35)
    p = np.clip(w.c["rock"] * 0.55 + w.c["dirt"] * 0.10 * (w.c["slope"] > 0.4) + shore * 0.8, 0, 1) * np.where(a < 330, 1, 0.0) * np.where(vis > 0.5, 1, 0.12) * (a > 5)
    p = np.maximum(p, shore * 0.5 * (vis > 0.5) * (a < 700))
    j, i = np.nonzero(rng.random((m, m)) < p * 0.36); x, z = X[i] + rng.uniform(-2, 2, len(i)), X[j] + rng.uniform(-2, 2, len(j))
    big = np.where(shore[j, i] > 0.3, 1.5, 1.0) * rng.lognormal(-0.1, 0.5, len(i)); T += stones(w, x, z, np.clip(big, 0.35, 3.4), rng)
    log(f"boulders and stones {w.things.count - before}")


# ================================================================ trees
OAKS, SEATREES = ["oak_a", "oak_b", "oak_c"], ["cypress_a", "cypress_b"]


def wind_yaw(rng, n, spread=0.35):
    """The wind-shaped models lean to their +X: turn that downwind."""
    return np.arctan2(-WIND[1], WIND[0]) + rng.normal(0, spread, n)


def oak(w, x, z, rng, scale=None, room=2.0, kinds=None):
    x = np.atleast_1d(x); n = len(x); k = np.array(rng.choice(kinds or OAKS, n), dtype=object)
    sc = rng.uniform(0.8, 1.2, n) if scale is None else np.broadcast_to(scale, (n,))
    lean = mul(turn(0, rng.normal(0, 0.035, n)), turn(2, rng.normal(0, 0.035, n)))
    return w.put(k, x, z, rng.uniform(0, 2 * np.pi, n), sc, 0.10 + 0.12 * sc, 0.10, hues(rng, n, (0.80, 1.0), 0.05, (1.0, 1.0, 0.97)), room=room, roll=lean)


def cypress(w, x, z, rng, scale=None, room=1.8):
    x = np.atleast_1d(x); n = len(x); k = np.array(rng.choice(SEATREES, n, p=[0.55, 0.45]), dtype=object)
    sc = rng.uniform(0.75, 1.2, n) if scale is None else np.broadcast_to(scale, (n,))
    return w.put(k, x, z, wind_yaw(rng, n), sc, 0.12 + 0.12 * sc, 0.08, hues(rng, n, (0.80, 1.0), 0.04), room=room)


def trees(w, seen, rng):
    r = w.r; before = w.things.count
    # ---- the avenue: groups of two or three whose crowns meet over the road, then a gap that lets the sun through.  On the left it starts late and
    # widens slowly: from the overlook the view to the hills and the sea stays open beside it
    for side, s, opening in ((-1, 86.0, 1.0), (1, 75.0, 0.0)):
        k = 0
        while s < 414:
            group = int(rng.choice([2, 3, 3, 4]))
            for _ in range(group):
                if s > 414: break
                x, z, _ = w.spot(s, side, 4.9 + rng.uniform(-0.6, 1.5)); 
                if w.taken.free(x, z, 1.2)[0]: oak(w, x, z, rng, rng.uniform(1.0, 1.28), 2.2)
                s += rng.uniform(8.6, 11.6)
            s += rng.uniform(9, 17); k += 1
        q = np.arange(60, 424, 9.0) + rng.uniform(-3, 3, 41)[: len(np.arange(60, 424, 9.0))]
        for lo, hi, p in ((12, 19, 0.85), (20, 31, 0.6), (32, 48, 0.42)):
            m = (rng.random(len(q)) < p) & (q > opening * (62 + 7.4 * lo))
            x, z, _ = w.spot(q[m] + rng.uniform(-3, 3, int(m.sum())), side, rng.uniform(lo, hi, int(m.sum())))
            f = w.taken.free(x, z, 2.5) & (w.beside(x, z)[2] > 8); oak(w, x[f], z[f], rng, rng.uniform(0.85, 1.25, int(f.sum())), 3.0)
    # ---- trees with a job in the picture: (s, side, e, scale)
    for s, side, e, sc in ((8, -1, 21.5, 1.35), (52, 1, 9.5, 1.15), (596, -1, 17, 1.3), (640, 1, 21, 1.1), (742, 1, 14, 1.2), (858, -1, 13, 1.25),
            (888, 1, 19, 1.0), (1062, -1, 9, 1.05), (1210, -1, 12, 1.2), (1345, 1, 17, 1.1), (1392, -1, 13, 1.25), (1558, 1, 14, 1.2), (1572, 1, 21, 1.05),
            (1690, -1, 12, 1.25), (1802, 1, 15, 1.15), (1790, 1, 22, 1.0), (1950, -1, 11, 1.2), (2050, -1, 26, 1.1), (2205, 1, 30, 1.25), (2352, -1, 16, 1.2),
            (2366, -1, 24, 1.0), (2448, -1, 20, 1.15), (3690, -1, 15, 1.1), (3705, -1, 24, 0.95)):
        x, z, _ = w.spot(float(s), side, float(e)); oak(w, x, z, rng, sc, 2.6)
    # ---- Cypress Point: dark, bent, against the light
    for s0, s1, side, e0, e1, n in ((2786, 2840, -1, 3.4, 9, 7), (2786, 2840, 1, 4.6, 11, 5), (3006, 3080, -1, 5.5, 13, 8), (3004, 3078, 1, 4.4, 12, 7),
            (2850, 2960, -1, 8, 26, 7), (2890, 2990, 1, 9, 26, 6), (3085, 3160, -1, 9, 26, 6), (3100, 3180, 1, 14, 34, 5), (3240, 3330, -1, 7, 24, 7),
            (3190, 3300, 1, 10, 30, 5), (3440, 3520, 1, 8, 40, 5), (3620, 3780, 1, 9, 40, 6), (3560, 3700, -1, 9, 30, 4), (3830, 4010, 1, 8, 45, 8),
            (4040, 4200, -1, 9, 40, 6), (4060, 4250, 1, 9, 40, 7)):
        s = np.sort(rng.uniform(s0, s1, n)); e = rng.uniform(e0, e1, n); x, z, _ = w.spot(s, side, e)
        f = w.taken.free(x, z, 1.4) & (w.beside(x, z)[2] > 3.2) & (sample(w.sea, x, z) > 5); f &= spaced(x, z, np.full(n, 2.1), rng)
        cypress(w, x[f], z[f], rng, rng.uniform(0.85, 1.3, int(f.sum())), 2.2)
    for x, z, sc in ((-1012, -312, 1.15), (-997, -304, 0.8), (-972, -318, 1.0), (-944, -300, 1.25), (-931, -309, 0.9), (-914, -322, 1.1), (-893, -300, 1.2),
            (-876, -345, 1.0), (-868, -330, 1.25), (-858, -418, 1.1), (-838, -455, 0.95), (-786, -540, 1.1), (-764, -560, 1.25)):
        if w.taken.free(x, z, 1.0)[0]: cypress(w, x, z, rng, sc, 2.0)
    # ---- the hills
    c = 8.5; n = int(2 * HALF / c); g = (np.arange(n) + 0.5) * c - HALF; X, Z = np.meshgrid(g, g); X = (X + rng.uniform(-0.42, 0.42, X.shape) * c).ravel()
    Z = (Z + rng.uniform(-0.42, 0.42, Z.shape) * c).ravel(); a = lambda k: w.at(k, X, Z)
    d = sample(w.sea, X, Z); e = a("edge"); m = a("slope"); vis = sample(seen, X, Z); big = fbm(X, Z, 170, 3, seed=300); mid = fbm(X, Z, 48, 3, seed=301)
    fit = 0.50 * a("shade") + 0.46 * a("gully") + 0.22 * sstep(0, 5, a("hollow")) + 0.22 * sstep(3.4, 4.6,
            a("flow")) + 0.62 * big + 0.42 * mid - 0.55 * sstep(0.85, 1.15, m) - 0.35 * a("ridge") - 0.75 * np.exp(-np.maximum(d, 0) / 130)
    grove = sstep(0.60, 0.86, fit) * 0.62; lone = 0.0075 * (m < 0.62) * (1 + 2.2 * a("ridge")) * sstep(120, 320, d)
    calm = np.ones(len(X)); sN, dN, eN = w.beside(X, Z)
    for s0, s1, side, k, wide in ((430, 900, 0, 0.35, 70), (900, 1350, 0, 0.55, 45), (1350, 1900, 0, 0.18, 60), (1900, 2470, 1, 0.02, 240),
            (1900, 2470, -1, 0.22, 60), (2470, 2720, 0, 0.6, 50), (2720, 3850, 1, 0.0, 200), (2720, 3850, -1, 0.15, 60), (3850, 4460, 0, 0.0, 170), (0, 66, -1, 0.0, 120)):
        q = (sN >= s0) & (sN < s1) & (eN < wide) & ((side == 0) | (np.sign(dN) == side)); calm[q] = np.minimum(calm[q], k)
    # the window of the overlook
    ox, _, oz = r.point(6.0, -4.0); far_ = np.hypot(X - ox, Z - oz); way = np.degrees(np.arctan2(Z - oz, ox - X))
    calm = np.where((way > 25) & (way < 72) & (far_ < 330), np.minimum(calm, 0.08), calm)
    p = (grove + lone) * calm * (d > 60) * (eN > 7) * (m < 1.2) * (a("sand") < 0.1) * (a("rock") < 0.5) * np.where(vis > 0.5, 1,
            0.35) * (np.maximum(np.abs(X), np.abs(Z)) < HALF - 14)
    f = rng.random(len(X)) < p; x, z = X[f], Z[f]; lonely = (lone[f] > grove[f])
    size = np.where(lonely, rng.uniform(0.95, 1.35, len(x)), np.clip(rng.normal(0.86, 0.17, len(x)), 0.5, 1.25))
    k = spaced(x, z, 3.1 * size, rng) & w.taken.free(x, z, 3.0); oak(w, x[k], z[k], rng, size[k], 2.4 * size[k])
    # ---- cypresses along the tops of the sea cliffs
    q = np.exp(-((d - 38) / 34) ** 2) * sstep(0.12, 0.45, fbm(X, Z, 210, 2, seed=302) + 0.35 * fbm(X, Z, 60, 2, seed=303)) * 0.30 + 0.004 * (d > 20) * (d < 320); y = w.y(X, Z)
    q = q * (y > 14) * (m < 0.85) * (eN > 13) * (d > 9) * np.where((sN > 1900) & (sN < 2470) & (eN < 260), 0.1, 1); f = rng.random(len(X)) < q
    x, z = X[f], Z[f]; size = rng.uniform(0.7, 1.2, len(x)); k = spaced(x, z, 2.6 * size, rng) & w.taken.free(x, z, 2.4); cypress(w, x[k], z[k], rng, size[k])
    log(f"trees {w.things.count - before}")


# ================================================================ shrubs
def shrubs(w, seen, rng):
    before = w.things.count
    for reach0, reach1, c, dens in ((0, 60, 1.8, 0.95), (60, 160, 2.9, 0.70), (160, 500, 5.0, 0.60)):
        n = int(2 * HALF / c); g = (np.arange(n) + 0.5) * c - HALF; near_ = np.zeros((n, n), bool); r = w.r; k = max(1, int(6 / c))
        i, j = ((r.x + HALF) / c).astype(int), ((r.z + HALF) / c).astype(int); near_[np.clip(j, 0, n - 1), np.clip(i, 0, n - 1)] = True
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~near_) * c; jj, ii = np.nonzero((dist >= reach0) & (dist < reach1)); x = g[ii] + rng.uniform(-0.48, 0.48, len(ii)) * c
        z = g[jj] + rng.uniform(-0.48, 0.48, len(jj)) * c; a = lambda q: w.at(q, x, z)
        s, dd, e = w.beside(x, z); vis = sample(seen, x, z); d = sample(w.sea, x, z); scrub = a("scrub")
        clump = sstep(-0.05, 0.42, fbm(x, z, 13, 3, seed=310) + 0.25 * fbm(x, z, 45, 2, seed=311))
        lone = 0.016 + 0.05 * a("gully") * (1 - a("sand")) + 0.05 * sstep(0.02, 0.4, clump) * (e < 30)
        p = (scrub ** 1.2 * (0.25 + 0.95 * clump) + lone) * dens * np.where(vis > 0.5, 1,
                0.10) * (1 - 0.95 * a("sand")) * (1 - 0.9 * sstep(0.45, 0.8, a("dirt"))) * (1 - 0.8 * a("rock")) * (d > 4) * (a("slope") < 1.35)
        mile = (s > 1930) & (s < 2450) & (e < 40); p = np.where(mile, p * 0.22, p); esses = (s > 3300) & (s < 3900) & (e < 40)
        p = np.where(esses, np.maximum(p, 0.13 * (0.3 + clump)), p); p *= sstep(1.9, 4.5, e)
        f = rng.random(len(x)) < p; x, z, s, e, d = x[f], z[f], s[f], e[f], d[f]; a = lambda q: w.at(q, x, z); n = len(x)
        # who grows where: coyote brush and sage by the sea, chamise on dry inland ridges, toyon in the gullies, dead ones anywhere
        sea = np.exp(-np.maximum(d, 0) / 420)
        W = np.stack([0.25 + 0.9 * sea, 0.35 + 0.8 * sea * a("shade"), (0.25 + 0.8 * a("ridge")) * (1 - sea), 0.06 + 0.55 * a("gully") * (1 - 0.6 * sea),
                np.full(n, 0.17), 0.012 + 0.05 * sea * (e < 40)], -1)
        W *= 0.35 + 1.3 * np.stack([sstep(-0.35, 0.35, fbm(x, z, 26, 2, seed=320 + i)) for i in range(6)], -1); u = rng.random(n) * W.sum(1)
        k = (np.cumsum(W, 1) < u[:, None]).sum(1)
        names = np.array(["shrub_sage", "shrub_coyote", "shrub_chamise", "shrub_toyon", "shrub_dry", "agave_a"], dtype=object)[k]
        size = np.clip(rng.lognormal(0.02, 0.26, n), 0.5, 1.7) * (1 + 0.25 * (reach0 > 100))
        wide = np.array([max(w.box[v][1][0], w.box[v][1][2], -w.box[v][0][0]) for v in names]) * size if n else np.zeros(0)
        size = np.where(e - wide < 0.9, size * np.clip((e - 0.9) / np.maximum(wide, 0.1), 0.35, 1), size); wide = np.minimum(wide, np.maximum(e - 0.9, 0.3))
        ok = w.taken.free(x, z, 0.35) & spaced(x, z, wide * 0.52, rng)
        w.put(names[ok], x[ok], z[ok], rng.uniform(0, 2 * np.pi, int(ok.sum())), size[ok], 0.05 + 0.05 * size[ok], 0.45, hues(rng, int(ok.sum()), (0.74, 1.0), 0.07))
        log(f"shrubs {reach0}..{reach1} m: {int(ok.sum())}")
    log(f"shrubs {w.things.count - before}")


# ================================================================ out at sea, and the lists for the engine
STACKS = [("seastack_a", -1092, -268, 1.0), ("seastack_c", -1124, -300, 1.0), ("seastack_b", -1066, -372, 0.95), ("seastack_c", -1008, -392, 0.8),
        ("seastack_b", -884, -872, 0.9), ("seastack_c", -856, -806, 0.8), ("seastack_a", -1188, -1085, 1.1), ("seastack_b", -1236, -1420, 1.0),
        ("seastack_c", -876, -30, 0.85), ("seastack_b", -908, 66, 0.8), ("seastack_a", -1466, 1196, 1.25), ("seastack_b", -1512, 1262, 1.1),
        ("seastack_c", -1424, 1130, 1.0), ("seastack_a", -1330, -1885, 1.2), ("seastack_b", -1512, 1840, 1.2), ("seastack_c", -1370, -1960, 1.0)]


def stacks(w, rng):
    for name, x, z, sc in STACKS: w.things.add(name, x, 0.0, z, yaw=rng.uniform(0, 6.3), scale=sc, tint=int(hues(rng, 1, (0.88, 1.0), 0.03)[0]))
    n = 260; c = coast_points(); i = rng.integers(0, len(c), n); a = rng.normal(0, 10, (n, 2)); x, z = c[i, 0] + a[:, 0] - 7, c[i, 1] + a[:, 1]
    d = sample(w.sea, x, z); s, _, e = w.beside(x, z); ok = (d < 1) & (d > -26) & (w.at("sand", x, z) < 0.2) & (e < 900)
    x, z = x[ok], z[ok]; k = np.array(["rock_" + "abcdef"[q] for q in rng.integers(0, 6, len(x))], dtype=object); sc = rng.uniform(2.2, 5.0, len(x))
    w.things.add(k, x, np.maximum(w.y(x, z), -1.6 - 0.1 * sc), z, mul(turn(0, rng.normal(0, 0.3, len(x))), turn(1, rng.uniform(0, 6.3, len(x)))), sc,
            hues(rng, len(x), (0.55, 0.75), 0.03))


def scenery(w, W, at, lines):
    """Lists in world.json: pole lines, gulls, shots, the lot, places with a name."""
    r = w.r; W["poles"] = [[int(at[i]) for i in l] for l in lines]
    W["gulls"] = [[-1092, 34, -276, 34], [-880, 46, -470, 40], [-862, 30, -900, 34], [-884, 26, 10, 28], [-1068, 17, 702, 30], [-1010, 12, 560, 24], [-1430, 60, 1190, 60]]
    p, t, n, y, _ = lot_frame(r)
    c = [p + t * u + n * v for u, v in ((4 - LOT["half_len"], -LOT["left"]), (4 + LOT["half_len"], -LOT["left"]), (4 + LOT["half_len"], LOT["right"]),
            (4 - LOT["half_len"], LOT["right"]))]
    m = sum(c) / 4
    W["parking"] = dict(x=round(float(m[0]), 2), y=round(float(w.y(m[0], m[1])), 2), z=round(float(m[1]), 2), yaw=round(float(np.arctan2(t[0], t[1])), 4),
            length=2 * LOT["half_len"], width=LOT["left"] + LOT["right"], corners=[[round(float(v), 2) for v in q] for q in c])
    named = [("Overlook", 20), ("Hairpin One", 1549), ("Hairpin Two", 1683), ("Hairpin Three", 1791), ("Canyon Bridge", 2600), ("Cypress Point", 3110),
            ("Finish", r.data["finish"])]
    W["landmarks"] = [dict(name=k, x=round(float(r.x[s]), 1), y=round(float(r.y[s]), 1), z=round(float(r.z[s]), 1), s=s) for k,
            s in named] + [dict(name="Pier", x=round(float(w.pier[0][0]), 1), y=3.3, z=round(float(w.pier[0][1]), 1), s=r.n - 1)]
    W["shots"] = shots(w)


def shots(w):
    """Camera places for the title film, see SHOTS."""
    r = w.r; out = []
    for name, s, (cs, side, e, up), aim in SHOTS:
        x, z, _ = w.spot(float(cs), side, float(e)); y = float(w.y(x, z)) + up
        if aim[0] == "way": a, t, l = np.radians(aim[1]), np.tan(np.radians(aim[2])), aim[3]; tx, ty, tz = x - np.cos(a) * l, y + t * l, z + np.sin(a) * l
        else: tx, ty, tz = r.point(float(aim[0]), float(aim[1])); ty = ty + aim[2]
        out.append(dict(name=name, x=round(float(x), 2), y=round(y, 2), z=round(float(z), 2), tx=round(float(tx), 2), ty=round(float(ty), 2), tz=round(float(tz), 2), s=s))
    return out


def keep_sights(w):
    """Nothing big may grow or lie in front of the title cameras."""
    for (_, _, (_, _, e, _), _), q in zip(SHOTS, shots(w)):
        d = np.array([q["tx"] - q["x"], q["tz"] - q["z"]]); L = float(np.hypot(*d)); t = np.arange(0, min(0.6 * L, 42), 3.0)
        w.taken.put(q["x"] + d[0] / L * t, q["z"] + d[1] / L * t, 4.2 + 0.18 * t if e > 5 else 1.0)


# name, road metre it watches, where it stands (s, side, e, height above the ground), where it looks: a place by the road (s, d, height above it)
# or a direction ("way", degrees south of west, degrees up, metres)
SHOTS = [
    ("The whole way down", 40, (22, -1, 13, 8.0), ("way", 30, -5.5, 900)),
    ("Oak tunnel", 270, (206, 1, 2.6, 0.7), (290, 0, 1.2)),
    ("Golden hills", 700, (750, -1, 10, 2.2), (682, 2, 1.0)),
    ("Through the cut", 1000, (1043, 1, 3.2, 1.0), (985, 0, 1.2)),
    ("Switchbacks from above", 1690, (1446, 1, 16, 7.0), (1690, 0, 0.0)),
    ("Tall grass", 2130, (2095, -1, 3.4, 0.6), (2156, 1, 1.2)),
    ("Bridge and canyon", 2600, (2606, -1, 118, 15.0), (2602, 0, -17.0)),
    ("Cypress Point", 3110, (3176, 1, 8, 4.6), (3086, 0, 0.8)),
    ("Between the boulders", 3530, (3566, -1, 3.0, 0.7), (3520, 0, 1.0)),
    ("To the beach", 4250, (4176, -1, 6, 3.4), (4330, 0, 1.6)),
]


def main():
    w = World(); rng = np.random.default_rng(20); log("loaded"); seen = seen_from_road(w); log(f"seen from the road: {(seen > 0).mean() * 100:.0f} % of the near world")
    lines, B = fixed(w, rng); ends = cliffs(w, rng); keep_sights(w); outcrops(w, ends, seen, rng); trees(w, seen, rng); boulders(w, seen, rng)
    shrubs(w, seen, rng); stacks(w, rng)
    f, at = w.things.pack()
    with open(os.path.join(OUT, "instances.json"), "w") as fo: json.dump(f, fo, separators=(",", ":"))
    W = world_json(); scenery(w, W, at, lines); write_world(W); c = np.bincount(f["type"])
    log(f"{f['count']} instances, {os.path.getsize(os.path.join(OUT, 'instances.json')) / 1e6:.2f} MB: " + ", ".join(f"{k} {v}" for k, v in zip(f["types"], c)))


if __name__ == "__main__":
    main()
