"""The people beside the road and what the race brings with it: barriers, flags, stands, tents, podium.

    python art/world/crowd.py            writes public/assets/world/crowd.json (docs/CHAPTER_TWO.md section 4) and checks it
    python art/world/crowd.py check      only checks the file that is there

Runs after place.py and keeps clear of everything in instances.json.  `s` road metres, side +1 the rider's right, `e` metres beyond the asphalt edge.
People stand in groups of friends: right behind a barrier or the guard rail, on a stand, or at least 4.5 m away from the asphalt.
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from common import *
import place
from place import Things, Taken, turn, mul, rotate, lean_to

nb.set_num_threads(1)                                                                                # thousands of tiny questions: threads would only get in the way
FILE = os.path.join(OUT, "crowd.json")
START, LINE = 30, 4290
FANS = ["fan_" + k for k in "abcdefgh"]
SHIRTS = [0x2F8C8A, 0xE8705A, 0xF2E6C9, 0x2E4468, 0xE0A93A, 0xD98A94, 0x7FB3A6, 0xF4F0E6]              # teal, coral, cream, navy, mustard, rose, sage, white
CLOTH = [0xE8705A, 0x2F8C8A, 0xE0A93A, 0xF2E6C9]                                                       # flags and tents
# sizes while the models are being built (event.glb, crowd.glb); models() knows better as soon as they are there
SIZE = {f: ((-0.42, 0, -0.28), (0.42, 1.95, 0.30)) for f in FANS} | dict(barrier=((-1.1, 0, -0.28), (1.1, 1.1, 0.28)), flag_a=((-0.12, 0, -0.12), (0.9, 4, 0.12)),
        flag_b=((-0.12, 0, -0.12), (0.9, 4, 0.12)), bunting=((-5.05, 0, -0.1), (5.05, 3, 0.1)), bleachers=((-4, 0, -4.0), (4, 3.0, 0.35)),
        podium=((-1.6, 0, -0.6), (1.6, 0.9, 0.6)), tent=((-1.5, 0, -1.5), (1.5, 3.1, 1.5)), speakers=((-0.7, 0, -0.5), (0.7, 2.4, 0.5)))
BODY = 0.30                                                                                            # half a person
ROWS, ROW_Y, ROW_DY, ROW_Z, ROW_DZ = 5, 0.35, 0.38, -0.20, 0.75                                        # the floors of a stand
STEEP = 28.0


def discs(lo, hi, x, z, yaw, scale=1.0):
    """A turned box as a few discs (n, 3): x, z, r."""
    lo, hi = np.asarray(lo) * scale, np.asarray(hi) * scale; hx, hz = max((hi[0] - lo[0]) / 2, 0.03), max((hi[2] - lo[2]) / 2, 0.03); cx, cz = (hi[0] + lo[0]) / 2, (hi[2] + lo[2]) / 2
    a, b = max(hx, hz), min(hx, hz); n = 1 if a < 1.35 * b else int(np.ceil(a / b)); m = 1
    if n == 1: r = a
    else: r = b * 1.12
    if n > 40: n = 40; r = max(b, a / 40) * 1.12
    u = (np.arange(n) * 2 + 1 - n) / n * a; lx, lz = (cx + u, np.full(n, cz)) if hx >= hz else (np.full(n, cx), cz + u); c, s_ = np.cos(yaw), np.sin(yaw)
    return np.stack([x + lx * c + lz * s_, z - lx * s_ + lz * c, np.full(n, r)], -1)


def corners(lo, hi, x, z, yaw, scale=1.0, n=3):
    u, v = np.meshgrid(np.linspace(lo[0], hi[0], n) * scale, np.linspace(lo[2], hi[2], n) * scale); u, v = u.ravel(), v.ravel(); c, s_ = np.cos(yaw), np.sin(yaw)
    return x + u * c + v * s_, z - u * s_ + v * c


class Land(place.World):
    """The finished world as place.py sees it, with everything in instances.json taken: `low` for what stands at a man's height, `high` with the crowns of trees."""

    def __init__(self):
        self.r = r = load_road(); self.g, _ = load_ground(r); self.y = self.g.y; self.tree = cKDTree(np.stack([r.x, r.z], -1)); have = models()
        self.box = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in SIZE.items()} | have; self.real = [k for k in SIZE if k in have]
        self.things = Things(); self.taken = self.low = Taken(); self.high = Taken(); self.mine = []; self.guards = []; self.groups = []
        with open(os.path.join(OUT, "world.json")) as f: self.shots = json.load(f)["shots"]
        with open(os.path.join(OUT, "instances.json")) as f: j = json.load(f)
        t = np.array(j["type"]); p = np.array(j["pos"], float).reshape(-1, 3) / 100; q = np.array(j["quat"], float).reshape(-1, 4) / 32767; sc = np.array(j["scale"]) / 1000
        near_ = self.tree.query(p[:, [0, 2]])[0] < 75; L, H = [], []
        for i in np.flatnonzero(near_):
            k = j["types"][t[i]]; f = rotate(q[i], [[0, 0, 1.0]])[0]; yaw = np.arctan2(f[0], f[2]); x, z = p[i, 0], p[i, 2]; lo, hi = self.box[k]
            if k == "bridge": continue
            if k.startswith("arch"): a = np.concatenate([discs((v - 0.85, 0, -1.23), (v + 0.85, 5, 1.23), x, z, yaw) for v in (-6.27, 6.27)]); L.append(a); H.append(a); continue
            if k.startswith(("oak", "cypress")):
                L.append([[x, z, 0.75 * sc[i]]]); H.append([[x, z, 0.62 * sc[i] * max(hi[0], hi[2], -lo[0], -lo[2])]]); continue
            if k.startswith("pole"): L.append([[x, z, 0.35]]); H.append([[x, z, 0.35]]); continue
            if k.startswith(("chevron", "sign")): L.append([[x, z, 0.45]]); H.append([[x, z, 0.45]]); continue
            if k == "pebbles_a": L.append([[x, z, 0.45 * sc[i]]]); continue
            a = discs(lo, hi, x, z, yaw, sc[i]); L.append(a); H.append(a)
        for T, a in ((self.low, np.concatenate(L)), (self.high, np.concatenate(H))): T.put(a[:, 0], a[:, 1], a[:, 2])

    def facing(self, s, side):
        """Yaw of a thing that looks square onto the road."""
        i = lambda a: np.interp(s, self.r.s, a); return np.arctan2(-side * i(self.r.rx), -side * i(self.r.rz))

    def steep(self, x, z):
        return np.degrees(np.arccos(np.clip(self.g.normal(x, z, 0.6)[..., 1], -1, 1)))

    def hides(self, x, z, top):
        """Would something of this height stand in the picture of a film camera within 25 m?"""
        x, z, top = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), z, top); bad = np.zeros(len(x), bool)
        for c in self.shots:
            d = np.array([c["tx"] - c["x"], c["tz"] - c["z"]]); l = np.hypot(*d); a = (x - c["x"]) * d[0] / l + (z - c["z"]) * d[1] / l; b = np.abs(-(x - c["x"]) * d[1] / l + (z - c["z"]) * d[0] / l)
            line = c["y"] + np.hypot(a, b) * np.tan(np.arctan2(c["ty"] - c["y"], l) - np.radians(6)); bad |= (np.hypot(a, b) < 26) & (a > -1) & (b < 0.85 * np.maximum(a, 0) + 1.5) & (top > line)
        return bad


class Event:
    def __init__(self, w, seed=77):
        self.w = w; self.rng = np.random.default_rng(seed); self.fans = []; self.lamps = []; self.count = {}

    # ------------------------------------------------------------ things
    def fits(self, name, x, z, yaw, scale, emin, slope, tall, over=False):
        w = self.w; lo, hi = w.box[name]; cx, cz = corners(lo, hi, x, z, yaw, scale); e = w.beside(cx, cz)[2]
        if over: cx, cz = corners((lo[0], 0, 0), (hi[0], 0, 0), x, z, yaw, scale, 2); e = w.beside(cx, cz)[2]
        if e.min() < emin or w.steep(cx, cz).max() > slope or w.hides(cx, cz, w.y(cx, cz) + hi[1] * scale).any(): return False
        d = np.stack([cx, cz, np.full(len(cx), 0.25)], -1) if over else discs(lo, hi, x, z, yaw, scale)
        if name == "bleachers" or name == "tent": d = np.stack([*corners(lo, hi, x, z, yaw, scale, 9), np.full(81, 0.25)], -1)
        return bool((w.high if tall else w.low).free(d[:, 0], d[:, 1], d[:, 2]).all() and w.low.free(d[:, 0], d[:, 1], d[:, 2]).all())

    def stand(self, name, s, side, e, turn_=0.0, scale=1.0, tint=0xFFFFFF, emin=2.6, slope=14, tall=True, ds=(0,), de=(0,), lay="x", over=False, yaw=None):
        """Puts a thing at the first place near (s, e) that is free.  `lay`: "x" follows the ground along its own X, "all" lies square on it, "" upright."""
        w = self.w; spots = sorted(((a, b) for a in ds for b in de), key=lambda q: abs(q[0]) + 2.5 * abs(q[1]))
        for a, b in spots:
            if over: x, _, z = w.r.point(float(s + a), 0.0); x, z = float(x), float(z)
            else: x, z, _ = w.spot(float(s + a), side, float(e + b)); x, z = float(x), float(z)
            ya = float(w.facing(s + a, side)) + turn_ if yaw is None else float(np.interp(s + a, w.r.s, w.r.yaw)) + yaw
            if not self.fits(name, x, z, ya, scale, emin, slope, tall, over): continue
            return self.set(name, x, z, ya, scale, tint, lay, over) + (s + a, e + b)
        log("no room for", name, s, side, e); return None

    def set(self, name, x, z, yaw, scale=1.0, tint=0xFFFFFF, lay="x", over=False, room=True):
        w = self.w; lo, hi = w.box[name]; q = turn(1, yaw); c, s_ = np.cos(yaw), np.sin(yaw)
        if lay == "x":
            a, b = lo[0] * scale, hi[0] * scale; ya, yb = float(w.y(x + a * c, z - a * s_)), float(w.y(x + b * c, z - b * s_)); q = mul(q, turn(2, np.arctan2(yb - ya, b - a))); y = ya + (yb - ya) * -a / (b - a)
            if name == "bleachers": bx, bz = corners(lo, hi, x, z, yaw, scale); k = rotate(q, np.stack([(bx - x) * c - (bz - z) * s_, np.zeros(9), (bx - x) * s_ + (bz - z) * c], -1))[:, 1]; y = float((w.y(bx, bz) - k).min()) + 0.03
        elif lay == "all": q = mul(lean_to(w.g.normal(np.array([x]), np.array([z]), 1.2), 1.0), q); y = float(w.y(x, z))
        else: y = float(w.y(x, z))
        if name != "bleachers": y -= 0.01
        w.things.add(name, x, y, z, q, scale, tint); self.count[name] = self.count.get(name, 0) + 1
        if not room: return x, y, z, q
        if over or name == "bunting": cx, cz = corners((lo[0], 0, 0), (hi[0], 0, 0), x, z, yaw, scale, 2); d = np.stack([cx, cz, np.full(4, 0.15)], -1)
        else: d = discs(lo, hi, x, z, yaw, scale)
        if name in ("bleachers", "tent"): d = np.stack([*corners(lo, hi, x, z, yaw, scale, 9), np.full(81, 0.45)], -1)
        for T in (w.low, w.high): T.put(d[:, 0], d[:, 1], d[:, 2])
        return x, y, z, q

    def barriers(self, s0, s1, side, e=None, gap=0.0, every=0):
        """A closed line of barriers with a gap for a path after `every` pieces, and wherever something else stands."""
        w = self.w; lo, hi = w.box["barrier"]; L = hi[0] - lo[0] + 0.03; e = 2.68 + hi[2] if e is None else e; q = np.arange(s0, s1, 0.25); x, z, _ = w.spot(q, side, e)
        l = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); at = 0.0; n = run = 0; later = []                                                                          # the line takes its room at the end, or every piece would be in the way of the next
        while at + L < l[-1]:
            a, b = (np.array([np.interp(v, l, x), np.interp(v, l, z)]) for v in (at, at + L)); m = (a + b) / 2; d = (b - a) * -side; yaw = float(np.arctan2(-d[1], d[0])); s = float(np.interp(at + L / 2, l, q))
            if every and run >= every: at += gap; run = 0; continue
            if self.fits("barrier", *m, yaw, 1.0, 2.6, 16, False):
                self.set("barrier", *m, yaw, room=False); later.append(discs(lo, hi, *m, yaw)); w.guards.append((s, side, e + hi[2], L / 2)); n += 1; run += 1; at += L
            else: at += 0.4; run = 0
        for d in later:
            for T in (w.low, w.high): T.put(d[:, 0], d[:, 1], d[:, 2])
        return n

    def flags(self, places, side, e=4.0, kinds=("flag_a", "flag_b"), **k):
        for i, s in enumerate(places): self.stand(kinds[i % len(kinds)], s, side, e, tint=CLOTH[i % len(CLOTH)], tall=True, slope=24, lay="", ds=(0, 0.6, -0.6, 1.2, -1.2, 1.8), de=(0, 0.4, 0.8), yaw=np.pi + 0.25 * side, emin=2.9, **k)

    def across(self, s):
        """Pennants over the road, on tall poles outside the barriers, with light bulbs along the string and a flood on each pole."""
        w = self.w; k = 1.55; a = self.stand("bunting", s, 1, 0, scale=k, over=True, emin=2.9, slope=14, ds=(0, 1, -1, 2, -2, 3, -3), yaw=np.pi)
        if a is None: return
        x, y, z, q = a[:4]; self.string(a, k, 5)
        for v in (-4.9, 4.9): p = rotate(q, [[v * k, 2.95 * k, 0.1]])[0]; g = np.array([-p[0], -5.2, -p[2]]); g /= np.linalg.norm(g); self.lamps.append((x + p[0], y + p[1], z + p[2], *g, 58, 24, 1.3, 0xFFE6C4, 5))

    def string(self, a, k, n):
        x, y, z, q = a[:4]
        for v in np.linspace(-0.8, 0.8, n): p = rotate(q, [[v * 5 * k, (2.35 + 0.5 * v * v) * k, 0.0]])[0]; self.lamps.append((x + p[0], y + p[1], z + p[2], 0, -1, 0, 180, 9, 0.16, 0xFFC27A, 2))

    def flood(self, a, scale=1.0, up=2.4, aim=0.55):
        """A lamp on top of a stack of speakers or a stand, looking where the thing looks and down."""
        x, y, z, q = a[:4]; p = rotate(q, [[0, up * scale, 0.1]])[0]; f = rotate(q, [[0, -aim, 1.0]])[0]; f /= np.linalg.norm(f)
        self.lamps.append((x + p[0], y + p[1], z + p[2], *f, 60, 26, 1.5, 0xFFE9CC, 5))

    # ------------------------------------------------------------ people
    def ok(self, x, z, head=1.9):
        """May somebody stand here?"""
        w = self.w; x, z = np.atleast_1d(x), np.atleast_1d(z); s, o, e = w.beside(x, z); side = np.where(o > 0, 1, -1); i = np.clip(s.astype(int), 0, w.r.n - 1)
        rail = np.where(side > 0, w.r.has("rail_r")[i], w.r.has("rail_l")[i]) & (e > 2.15); held = np.zeros(len(x), bool)
        if w.guards:
            G = np.array(w.guards); held = ((np.abs(s[:, None] - G[None, :, 0]) < G[None, :, 3] + 0.25) & (side[:, None] == G[None, :, 1]) & (e[:, None] - BODY > G[None, :, 2])).any(1)
        y = w.y(x, z); seam = np.max([np.abs(w.y(x + a, z + b) + w.y(x - a, z - b) - 2 * y) for a, b in ((0.1, 0), (0, 0.1))], 0) < 0.025      # where the road mesh meets the land there can be a small step
        good = seam & (rail | held | (e >= 4.55)) & (w.steep(x, z) < STEEP) & ~w.r.has("bridge")[i] & (np.abs(s - 2600) > 82) & w.low.free(x, z, BODY)
        return good & ~w.hides(x, z, y + head)

    def person(self, x, z, y=None, toward=None):
        """One fan, turned to the road and a little up it."""
        w, rng = self.w, self.rng; x, z = round(float(x), 2), round(float(z), 2); s, o, e = (float(v[0]) for v in w.beside(x, z)); up = rng.uniform(5, 13) + 0.25 * max(e, 0); tx, _, tz = w.r.point(max(s - up, 0.0), 0.0)
        yaw = np.arctan2(tx - x, tz - z) + rng.normal(0, 0.16)
        if s < 14 and y is None: yaw = float(w.facing(s, np.sign(o))) + rng.normal(0, 0.25)
        self.fans.append((float(x), float(w.y(x, z)) if y is None else float(y), float(z), float(yaw), s, float(np.sign(o)), e, y is not None))
        if y is None: w.low.put(x, z, 0.24)

    def friends(self, s, side, e, n, wide=None, tries=60):
        """A group of friends in a loose arc or two short rows.  Returns how many found a place."""
        w, rng = self.w, self.rng; wide = wide or 0.36 * n + 0.25; got = 0; far = float(w.facing(s, side)); cx, cz, _ = w.spot(float(s), side, float(e)); ax, az = np.cos(far), -np.sin(far); bx, bz = -np.sin(far), -np.cos(far)
        front = n if n <= 3 else int(np.ceil(n * rng.uniform(0.55, 0.8))); u = np.linspace(-1, 1, front) * (front - 1) * 0.36; P = [(a + rng.normal(0, 0.05), 0.10 * a * a / max(front, 1) + rng.uniform(-0.05, 0.16)) for a in u]
        P += [(rng.uniform(-0.5, 0.5) * front * 0.62, rng.uniform(0.75, 1.25)) for _ in range(n - front)]
        for a, b in P:
            for t in range(9):
                k = 0.13 * t; a_, b_ = a + rng.normal(0, 1) * k, b + abs(rng.normal(0, 1)) * k; x, z = float(cx + ax * a_ + bx * b_), float(cz + az * a_ + bz * b_)
                if self.ok(x, z)[0]: self.person(x, z); got += 1; break
        if got: w.groups.append((s, side, got))
        return got

    def line(self, s0, s1, side, e, n, behind=0.35, room=2.2):
        """People along a barrier: friends in twos to sixes with gaps between them, until there are n."""
        rng = self.rng; spots = []; s = s0 + rng.uniform(0, 1)
        while s < s1: k = int(rng.choice([2, 3, 3, 4, 4, 5, 6])); spots.append((s + k * 0.33, k)); s += k * 0.66 + rng.uniform(0.5, room)
        got = 0
        for i in rng.permutation(len(spots)):
            if got >= n: break
            got += self.friends(spots[i][0], side, e + rng.uniform(0, 0.12), min(spots[i][1], max(n - got, 2)))
        for _ in range(60):                                                                             # those who came later stand behind them
            if got >= n: break
            got += self.friends(rng.uniform(s0, s1), side, e + rng.uniform(1.0, 2.6), int(rng.integers(1, 5)))
        return got

    def bleachers(self, s, side, e, n, **k):
        a = self.stand("bleachers", s, side, e, slope=26, **k)
        if a is None: return 0
        rng = self.rng; x, y, z, q = a[:4]; free = np.ones((ROWS, 12), bool); got = 0
        for _ in range(200):
            if got >= n: break
            row = int(rng.choice(ROWS, p=[0.16, 0.2, 0.22, 0.22, 0.2])); m = int(rng.integers(2, 6)); i = int(rng.integers(0, 13 - m))
            if not free[row, i:i + m].all(): continue
            free[row, i:i + m] = False
            for c in range(i, i + m):
                p = rotate(q, [[(c - 5.5) * 0.625 + rng.normal(0, 0.035), ROW_Y + ROW_DY * row, ROW_Z - ROW_DZ * (row + 0.5) + rng.normal(0, 0.05)]])[0]; self.person(x + p[0], z + p[2], y + p[1]); got += 1
        self.w.groups.append((a[4], side, got)); return got

    # ------------------------------------------------------------ who is who
    def dress(self):
        """Kinds and shirts: the same face is as far away as possible, children (small models) stand in front."""
        w, rng = self.w, self.rng; F = np.array([f[:4] for f in self.fans]); high = np.array([w.box[f][1][1] for f in FANS]); small = high < 0.80 * np.median(high); n = len(F)
        P = F[:, [0, 2]]; t = cKDTree(P); kind = np.full(n, -1); shirt = np.full(n, -1); used = np.zeros(len(FANS)); e = np.array([f[6] for f in self.fans]); order = np.lexsort((np.round(F[:, 2]), np.round(F[:, 0])))
        for i in order:
            near_ = [j for j in t.query_ball_point(P[i], 6.0) if j != i]; d = {j: float(np.hypot(*(P[j] - P[i]))) for j in near_}; best = rng.uniform(0, 1.0, len(FANS)) - 0.10 * (used - used.mean()); col = rng.uniform(0, 1.2, len(SHIRTS))
            for j in near_:
                if kind[j] >= 0: best[kind[j]] -= 9 / (0.3 + d[j]) ** 2; col[shirt[j]] -= 3 / (0.3 + d[j]) ** 2
            behind = any(d[j] < 1.5 and e[j] < e[i] - 0.4 for j in near_); best = best - np.where(small, 40 if behind else 0.0, 0)
            kind[i] = best.argmax(); shirt[i] = col.argmax(); used[kind[i]] += 1
        c = np.array(SHIRTS)[shirt]; l = rng.uniform(0.86, 1.0, n); rgb = [np.clip((c >> k & 255) * l, 0, 255).astype(int) for k in (16, 8, 0)]
        w.things.add(np.array(FANS, dtype=object)[kind], F[:, 0], F[:, 1], F[:, 2], turn(1, F[:, 3]), rng.uniform(0.94, 1.06, n), rgb[0] << 16 | rgb[1] << 8 | rgb[2])

    def clusters(self):
        """Where cheering comes from."""
        F = np.array([[f[0], f[1], f[2], f[4]] for f in self.fans]); k = fcluster(linkage(F[:, :3], "average"), 24.0, "distance"); out = []
        for i in np.unique(k): m = F[k == i].mean(0); out.append(dict(s=round(float(m[3]), 1), x=round(float(m[0]), 2), y=round(float(m[1]) + 1.5, 2), z=round(float(m[2]), 2), n=int((k == i).sum())))
        return sorted(out, key=lambda c: c["s"])


# ================================================================ the places
def finish(v):
    rng = v.rng; near = tuple(np.arange(-4, 4.1, 0.5)); n = 0
    for s in (4206, 4236, 4264): v.across(s)
    for s, side, e in ((4299, -1, 4.0), (4299, 1, 4.0), (4279, -1, 4.6), (4252, 1, 4.6)):
        a = v.stand("speakers", s, side, e, 0.45, slope=12, lay="all", ds=near, de=(0, 0.4, 0.8, 1.2))
        if a: v.flood(a)
    stands = [(s, side, e, k) for s, side, e, k in ((4253, -1, 10.4, 17), (4273, -1, 10.4, 18), (4304, -1, 9.6, 17), (4262, 1, 5.6, 16), (4274, 1, 5.6, 18), (4307, 1, 5.6, 16))]
    for s, side, e, k in stands: n += v.bleachers(s, side, e, k, ds=tuple(np.arange(-7, 7.1, 0.5)), de=(0, 0.3, 0.6, 1.0, 1.5, 2.0, 2.6))
    for s, side, e in ((4318, 1, 6.6), (4322, 1, 6.6), (4243, 1, 6.6), (4316.5, -1, 11), (4242, -1, 11.4), (4238, -1, 11.4)): v.stand("tent", s, side, e, tint=CLOTH[int(rng.integers(0, 4))], slope=13, lay="all", ds=near, de=(0, 0.5, 1, 1.5, 2))
    for side in (-1, 1): v.barriers(4171, 4334, side, gap=1.7, every=11); v.flags(np.arange(4183 if side > 0 else 4204, 4333, 9.5) + side, side, 4.05)
    for s, side, e in ((4190, 1, 6.2), (4226, 1, 6.2), (4238, 1, 5.9), (4322, -1, 6.0), (4222, -1, 6.0), (4268, -1, 6.6)):
        a = v.stand("bunting", s, side, e, slope=22, ds=near, de=(0, 0.4, 0.8, -0.4), tint=0xFFFFFF)
        if a: v.string(a, 1.0, 3)
    n += v.line(4236, 4288, -1, 3.75, 17) + v.line(4236, 4288, 1, 3.75, 14) + v.line(4293, 4330, -1, 3.75, 10) + v.line(4293, 4330, 1, 3.75, 9) + v.line(4184, 4236, -1, 3.75, 9) + v.line(4184, 4236, 1, 3.75, 11)
    for s, e, k in ((4214, 9.2, 4), (4226, 10.6, 5), (4247, 7.4, 3), (4287, 9.8, 4), (4327, 9.4, 4)): n += v.friends(s, -1, e, k)
    log("finish", n); n = 0
    # the parking lot: podium on the left where the road ends, tents behind it, the way out of the race stays free
    v.stand("podium", 4386, -1, 10.5, 0.35, slope=6, lay="all", ds=near, de=(0, 1, 2)); a = v.stand("speakers", 4379.5, -1, 11.5, 0.3, slope=6, lay="all", ds=near, de=(0, 1)); v.flood(a) if a else None
    a = v.stand("speakers", 4392.5, -1, 11.5, 0.5, slope=6, lay="all", ds=near, de=(0, 1)); v.flood(a) if a else None
    for s, side, e in ((4371, -1, 13.5), (4375, -1, 13.5), (4372, 1, 11.5), (4376.5, 1, 11.5), (4402, 1, 11.5)): v.stand("tent", s, side, e, tint=CLOTH[int(rng.integers(0, 4))], slope=8, lay="all", ds=near, de=(0, 1, 2, 3))
    v.flags((4381, 4391), -1, 14); v.flags((4368, 4381, 4397), 1, 9.0)
    a = v.stand("bunting", 4386, -1, 14.6, slope=10, ds=near, de=(0, 0.5, 1)); v.string(a, 1.0, 3) if a else None
    for s, side, e, k in ((4381.5, -1, 8.2, 4), (4390.5, -1, 8.4, 5), (4386, -1, 6.8, 3), (4394.5, -1, 9.6, 3), (4377, -1, 8.6, 3), (4374, 1, 8.0, 4), (4401, 1, 8.2, 3)): n += v.friends(s, side, e, k)
    log("parking lot", n)


def start(v):
    near = tuple(np.arange(-3, 3.1, 0.5)); n = 0; v.across(58)
    for s, side in ((24.5, -1), (24.5, 1)):
        a = v.stand("speakers", s, side, 4.1, 0.0, slope=14, lay="all", ds=near, de=(0, 0.3, 0.6))
        if a: v.flood(a)
    for s, side, e in ((4, -1, 6.4), (8.5, -1, 6.4), (5, 1, 4.9), (58, -1, 6.6)): v.stand("tent", s, side, e, tint=CLOTH[int(s) % 4], slope=14, lay="all", ds=near, de=(0, 0.4, 0.8, 1.2))
    for side in (-1, 1): v.barriers(7, 64, side, gap=1.6, every=8); v.flags(np.arange(12, 62, 9.0) + side, side, 4.05)
    a = v.stand("bunting", 14, -1, 7.2, slope=10, ds=near, de=(0, 0.5)); v.string(a, 1.0, 3) if a else None
    n += v.line(9, 27, -1, 3.75, 11) + v.line(33, 63, -1, 3.75, 16) + v.line(9, 27, 1, 3.75, 9) + v.line(33, 63, 1, 3.75, 15)
    for s, e, k in ((14, 9.6, 3), (30, 12.0, 4)): n += v.friends(s, -1, e, k)
    log("start", n)


def hairpins(v):
    # outside of the bend, behind the bales where there are some: (first, last, side, barrier, people)
    for s0, s1, side, e, n in ((1538, 1577, 1, 4.95, 25), (1669, 1708, -1, 4.95, 25), (1776, 1813, 1, 4.95, 24), (3498, 3540, -1, None, 22)):
        b = v.barriers(s0, s1, side, e); f = (e or 2.96) + 0.75; m = (s0 + s1) / 2; v.flags((s0 + 4, m - 4, m + 5, s1 - 4), side, f + 0.35); 
        a = v.stand("bunting", m, side, f + 2.4, slope=20, ds=tuple(np.arange(-10, 10.1, 1)), de=(0, 0.5, 1, -0.5, -1, 1.5)); v.string(a, 1.0, 3) if a and side > 9 else None
        k = v.line(s0 + 1, s1 - 1, side, f, n, room=1.6); log(f"hairpin {s0}: barriers {b}, people {k}")


def bridge_and_point(v):
    v.barriers(2486, 2514, -1); v.barriers(2686, 2716, -1); v.flags((2489, 2512), -1, 4.0); v.flags((2688, 2712), -1, 4.0); v.flags((2492, 2508), 1, 3.2); v.flags((3078, 3090, 3102, 3114), 1, 3.0)
    n = v.line(2488, 2514, -1, 3.75, 7) + v.line(2488, 2514, 1, 2.45, 8); m = v.line(2686, 2714, -1, 3.75, 8) + v.line(2688, 2722, 1, 2.45, 7); k = v.line(3074, 3116, 1, 2.45, 17) + v.friends(3088, 1, 5.2, 4); log("bridge", n, m, "Cypress Point", k)
    v.stand("tent", 3104, 1, 6.0, tint=CLOTH[1], slope=12, lay="all", ds=tuple(np.arange(-8, 8.1, 0.5)), de=(0, 0.5, 1, 1.5, -0.5))


def sight(w, s, x, z):
    """Is somebody's chest at (x, z) in view from the road 45 m before?"""
    a = np.array([w.r.point(max(s - 45, 0.0), 0.0)]).reshape(3); a = a + [0, 1.5, 0]; b = np.array([x, float(w.y(x, z)) + 1.3, z]); t = np.linspace(0.04, 0.94, 30)[:, None]; p = a + (b - a) * t
    return bool((w.y(p[:, 0], p[:, 2]) < p[:, 1]).all())


def elsewhere(v):
    """Small groups so that somebody cheers about every two hundred metres."""
    w, rng = v.w, v.rng; total = 0; m = 0
    for s0, n in ((178, 3), (330, 3), (508, 4), (680, 3), (800, 6), (912, 3), (1040, 4), (1200, 4), (1370, 5), (1960, 4), (2130, 3), (2300, 6), (2850, 4), (2970, 3), (3260, 4), (3380, 4), (3660, 5), (3800, 3), (3950, 6), (4090, 4)):
        S, D, E = (q.ravel() for q in np.meshgrid(s0 + np.arange(-34, 35, 2.0), (-1, 1), np.arange(2.5, 9.6, 0.6), indexing="ij")); X, Z, _ = w.spot(S, D, E); F = w.facing(S, D); a = np.linspace(-1, 1, 5)[None] * 0.32 * n
        gx, gz = X[:, None] + np.cos(F)[:, None] * a, Z[:, None] - np.sin(F)[:, None] * a; good = v.ok(gx.ravel(), gz.ravel()).reshape(gx.shape).mean(1); st = w.steep(gx.ravel(), gz.ravel()).reshape(gx.shape).mean(1)
        score = good * 6 - np.abs(S - s0) / 14 - 0.35 * E - st / 9 - 0.8 * np.maximum(0, np.interp(S, w.r.s, w.r.kappa) * D * 60); score[good < 0.8] = -1e9; best = None
        for i in np.argsort(-score)[:40]:
            if score[i] > -1e8:
                k = score[i] + 2.5 * sight(w, S[i], float(X[i]), float(Z[i]))
                if best is None or k > best[0]: best = (k, float(S[i]), int(D[i]), float(E[i]))
        if best is None: log("nobody near", s0); continue
        _, s, side, e = best; k = v.friends(s, side, e, n); total += k; m += 1
        if n >= 5: v.flags((s + 0.33 * n + 1.0,), side, e + 0.3, kinds=("flag_a",) if m % 2 else ("flag_b",))
    log("groups elsewhere", m, "people", total)


# ================================================================ the check: reads the finished file again
def check():
    w = Land()
    with open(FILE) as f: j = json.load(f)
    T = np.array(j["types"], dtype=object)[np.array(j["type"], int)]; p = np.array(j["pos"], float).reshape(-1, 3) / 100; q = np.array(j["quat"], float).reshape(-1, 4) / 32767; sc = np.array(j["scale"]) / 1000
    f = rotate(q, np.tile([[0, 0, 1.0]], (len(T), 1))); yaw = np.arctan2(f[:, 0], f[:, 2]); fan = np.array([t.startswith("fan_") for t in T]); s, o, e = w.beside(p[:, 0], p[:, 2])
    log(f"{len(T)} things, {fan.sum()} fans, sizes read from models: {', '.join(w.real) or 'none'}; " + ", ".join(f"{k} {int((T == k).sum())}" for k in j["types"]))
    # stands first: who is on one, and is he on its floor
    on = np.zeros(len(T), bool); miss = []
    for i in np.flatnonzero(T == "bleachers"):
        inv = q[i] * [-1, -1, -1, 1]; l = rotate(np.tile(inv, (len(T), 1)), p - p[i]); a = fan & (np.abs(l[:, 0]) < 4) & (l[:, 2] < -0.2) & (l[:, 2] > -3.95) & (l[:, 1] > 0.2) & (l[:, 1] < 2.2); on |= a
        k = np.floor((-0.2 - l[a, 2]) / ROW_DZ); miss.append(np.abs(l[a, 1] - ROW_Y - ROW_DY * k))
    if miss: log(f"on stands {on.sum()}, feet off the floor by at most {np.concatenate(miss).max() * 100:.1f} cm")
    g = fan & ~on; d = p[g, 1] - w.y(p[g, 0], p[g, 2]); a = w.steep(p[g, 0], p[g, 2]); log(f"on the ground {g.sum()}: feet {d.min() * 100:.1f} .. {d.max() * 100:.1f} cm, steepest {a.max():.1f} degrees, over 25: {(a > 25).sum()}")
    lo, hi = w.box["barrier"]; i = np.flatnonzero(T == "barrier"); edge = np.array([w.beside(*corners(lo, hi, p[k, 0], p[k, 2], yaw[k]))[2].min() for k in i]); log(f"barriers {len(i)}: nearest corner to the asphalt {edge.min():.2f} m")
    a = p[i][:, None] + np.stack([rotate(q[i], np.tile([[v, 0, 0]], (len(i), 1))) for v in (lo[0], hi[0])], 1); d = np.linalg.norm(a[:, None, 0] - a[None, :, 1], axis=-1).min(1); log(f"barrier joints: closed (under 10 cm) {(d < 0.1).sum()}, open to 0.5 m {((d >= 0.1) & (d < 0.5)).sum()}, ends of a line or paths {(d >= 0.5).sum()}")
    side = np.sign(o); rail = np.where(side > 0, w.r.has("rail_r")[s.astype(int)], w.r.has("rail_l")[s.astype(int)])
    held = np.array([bool(((np.abs(s[i] - s[k]) < 1.6) & (side[i] == side[k]) & (e[i] < e[k] - 0.3)).any()) for k in range(len(T))]); bad = fan & (e < 4.5) & ~held & ~(rail & (e > 1.9))
    log(f"fans nearest to the asphalt {e[fan].min():.2f} m; nearer than 4.5 m without barrier or rail in front: {bad.sum()}; behind a rail {(fan & rail & (e < 4.5)).sum()}, behind barriers {(fan & held & (e < 4.5)).sum()}")
    for k in ("flag_a", "flag_b", "bleachers", "podium", "tent", "speakers", "bunting"):
        i = np.flatnonzero(T == k); lo, hi = w.box[k]; 
        if not len(i): continue
        E, G = [], []
        for m in i:
            b = corners((lo[0], 0, 0), (hi[0], 0, 0), p[m, 0], p[m, 2], yaw[m], sc[m], 2) if k == "bunting" else corners((0, 0, 0), (0, 0, 0), p[m, 0], p[m, 2], yaw[m]) if k[:4] == "flag" else corners(lo, hi, p[m, 0], p[m, 2], yaw[m], sc[m])
            E.append(w.beside(*b)[2].min()); c, s_ = np.cos(yaw[m]), np.sin(yaw[m]); inv = q[m] * [-1, -1, -1, 1]; x, z = b; v = rotate(q[m], np.stack([(x - p[m, 0]) * c - (z - p[m, 2]) * s_, 0 * x, (x - p[m, 0]) * s_ + (z - p[m, 2]) * c], -1)); G.append(p[m, 1] + v[:, 1] - w.y(p[m, 0] + v[:, 0], p[m, 2] + v[:, 2]))
        G = np.concatenate(G); log(f"{k} {len(i)}: edge {min(E):.2f} m, foot over ground {G.min():.2f} .. {G.max():.2f} m")
    # overlaps with the world and with each other
    x, z = p[:, 0], p[:, 2]; hit = fan & ~w.low.free(x, z, 0.28); log("fans in things of instances.json:", int(hit.sum()), "in a film picture:", int(w.hides(x[fan], z[fan], p[fan, 1] + 1.8).sum()))
    M = Taken()
    for i in np.flatnonzero(~fan):
        k = T[i]; lo, hi = w.box[k]
        if k == "bunting": b = corners((lo[0], 0, 0), (hi[0], 0, 0), x[i], z[i], yaw[i], sc[i], 2); M.put(b[0], b[1], 0.06)
        elif k[:4] == "flag": M.put(x[i], z[i], 0.06)
        elif k in ("bleachers", "tent"): b = corners(lo, hi, x[i], z[i], yaw[i], sc[i], 13); M.put(b[0], b[1], 0.12)
        else: b = discs(lo, hi, x[i], z[i], yaw[i], sc[i]); M.put(b[:, 0], b[:, 1], b[:, 2] * 0.9)
    log("fans in things of crowd.json:", int((g & ~M.free(x, z, 0.2)).sum()))
    t = cKDTree(p[fan]); dd, ii = t.query(p[fan], k=2); K = T[fan]; tint = np.array(j["tint"])[fan]; log(f"nearest neighbour {dd[:, 1].min():.2f} m (median {np.median(dd[:, 1]):.2f}), same face beside him {(K == K[ii[:, 1]]).sum()}")
    st = s[fan]; h = np.histogram(st, np.arange(0, 4501, 100))[0]; log("fans per 100 m: " + " ".join(map(str, h))); u = np.sort(st); u = np.concatenate([[0], u, [4459]]); gap = np.diff(u); k = np.argsort(-gap)[:5]
    log("longest stretches without anybody: " + ", ".join(f"{u[i]:.0f}-{u[i + 1]:.0f} ({gap[i]:.0f} m)" for i in k)); m = np.arange(30, 4290); ahead = np.array([((st > v - 5) & (st < v + 150)).any() for v in m]); log(f"share of the race with nobody within 150 m ahead: {(~ahead).mean() * 100:.1f} %")
    log("clusters", [(round(c["s"]), c["n"]) for c in j["clusters"]]); log("lamps", len(j["lamps"]), {k: sum(l[10] == k for l in j["lamps"]) for k in (2, 5)})


def main():
    w = Land(); v = Event(w); log("loaded; sizes from models:", ", ".join(w.real) or "none yet, nominal")
    finish(v); start(v); hairpins(v); bridge_and_point(v); elsewhere(v); v.dress(); f, _ = w.things.pack(); f["clusters"] = v.clusters(); f["lamps"] = [[round(float(a), 3) for a in l[:9]] + [int(l[9]), int(l[10])] for l in v.lamps]
    with open(FILE, "w") as fo: json.dump(f, fo, separators=(",", ":"))
    log(f"{len(v.fans)} fans, {f['count']} things, {os.path.getsize(FILE) / 1e3:.0f} kB", v.count)


if __name__ == "__main__":
    if "check" not in sys.argv: main()
    check()
