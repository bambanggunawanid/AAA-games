"""What people added to the coast: farms, houses, a gas station and a diner, walls, gates, groves, animals, boats, litter, and the lamps that burn at night.

    python art/world/dress.py            writes public/assets/world/dress.json (docs/CHAPTER_TWO.md section 9) and tells the numbers of check()
    python art/world/dress.py check      only measures the file that is there

Comes after place.py and changes nothing of it: whatever stands in instances.json (and in crowd.json, if that is there) is taken.  Everything is tested on
one raster of half a metre in which every thing leaves its footprint.  Model sizes come from the finished GLB files, or from SIZE while a file is missing.
`e` = metres beyond the asphalt edge of the nearest stretch of road, side +1 = the rider's right.  Caches go to $DK_DRESS (default $DK_WORK/dress).
"""
from __future__ import annotations
import glob, re, struct, sys
import numpy as np
import numba as nb
from common import *
import place
import road as roadmod
from place import Things, World, hues, lean_to, mul, rotate, spaced, turn, wind_yaw

CACHE = os.environ.get("DK_DRESS", os.path.join(WORK, "dress")); os.makedirs(CACHE, exist_ok=True)
CELL = 0.5; NC = int(2 * HALF / CELL)
SOLID, CROWN, BUILD, SHUT, LOW, FLAT, PATH, WIRE, BUSH = 1, 2, 4, 8, 16, 32, 64, 128, 256
# BUSH shrubs that were here before (also SOLID in every test but the one for closed houses, whose walls may hide one), SHUT nothing at all, LOW nothing taller than a metre (sight lines), FLAT mats and litter, PATH drives, WIRE below the lines
NEAR = 2.6                                   # nothing but weeds and flat litter closer to the asphalt than this

# nominal sizes from the contract, used until the model files exist
SIZE = dict(farmhouse=((-5.5, -0.6, -4.5), (5.5, 8, 4.5)), ranch_a=((-7, -0.6, -4), (7, 5, 4)), ranch_b=((-6, -0.6, -4), (6, 4.6, 4)), barn=((-7, -0.6, -5), (7, 8.5, 5)),
        cabin=((-3, -0.6, -2.5), (3, 4.4, 2.5)), gas_station=((-8, -0.6, -6), (8, 5, 6)), diner=((-7, -0.6, -4), (7, 5.5, 4)), lighthouse=((-3.5, -0.6, -3.5), (3.5, 19, 3.5)),
        water_tower=((-2, -0.6, -2), (2, 11, 2)), greenhouse=((-4, -0.6, -2), (4, 3, 2)),
        lamp_post=((-0.15, -0.4, -0.15), (0.15, 6.5, 2.0)), lantern=((-0.12, -0.2, -0.12), (0.12, 1, 0.12)), string_lights=((-4, -0.4, -0.1), (4, 3.2, 0.1)),
        billboard_a=((-4, -0.6, -0.5), (4, 5.5, 0.5)), billboard_b=((-4, -0.6, -0.5), (4, 5.5, 0.5)), bus_stop=((-1.6, -0.3, -0.9), (1.6, 2.5, 0.9)),
        fruit_stand=((-1.6, -0.3, -1.1), (1.6, 2.5, 1.1)), stone_wall=((-1.5, -0.35, -0.25), (1.5, 0.9, 0.25)), stone_wall_end=((-0.35, -0.35, -0.3), (0.35, 1.0, 0.3)),
        wood_gate=((-2, -0.3, -0.12), (2, 1.3, 0.12)), picket_fence=((-1.5, -0.3, -0.05), (1.5, 1.0, 0.05)), mail_row=((-0.8, -0.3, -0.25), (0.8, 1.3, 0.25)),
        road_work=((-1, 0, -0.25), (1, 1.2, 0.25)), telescope=((-0.3, -0.1, -0.4), (0.3, 1.5, 0.4)), windpump=((-1.1, -0.4, -1.1), (1.1, 9, 1.1)),
        windpump_rotor=((-1.2, -1.2, -0.2), (1.2, 1.2, 0.2)), radio_mast=((-0.8, -0.5, -0.8), (0.8, 42, 0.8)), turbine=((-2.2, -1, -2.2), (2.2, 80, 2.2)),
        turbine_rotor=((-38, -38, -1), (38, 38, 1)), campfire=((-0.6, -0.1, -0.6), (0.6, 0.5, 0.6)), sail_a=((-1.5, -0.8, -4.5), (1.5, 12, 4.5)),
        sail_b=((-1.3, -0.8, -3.5), (1.3, 9, 3.5)), fishing_boat=((-1.8, -0.8, -5), (1.8, 5, 5)), buoy=((-0.6, -0.8, -0.6), (0.6, 2, 0.6)),
        pampas=((-1, -0.05, -1), (1, 2.5, 1)), iceplant_a=((-0.75, -0.03, -0.75), (0.75, 0.15, 0.75)), iceplant_b=((-0.75, -0.03, -0.75), (0.75, 0.15, 0.75)),
        ceanothus=((-1, -0.05, -1), (1, 1.8, 1)), manzanita=((-1, -0.05, -1), (1, 1.8, 1)), fern=((-0.55, -0.03, -0.55), (0.55, 0.7, 0.55)),
        reeds=((-0.6, -0.05, -0.6), (0.6, 1.9, 0.6)), weed_a=((-0.25, -0.02, -0.25), (0.25, 0.45, 0.25)), weed_b=((-0.3, -0.02, -0.3), (0.3, 0.6, 0.3)),
        log_a=((-1.4, -0.1, -0.3), (1.4, 0.55, 0.3)), stump=((-0.4, -0.15, -0.4), (0.4, 0.5, 0.4)), driftwood=((-1, -0.05, -0.3), (1, 0.4, 0.3)),
        branch_litter=((-0.7, -0.02, -0.7), (0.7, 0.1, 0.7)), leaf_litter=((-0.7, -0.02, -0.7), (0.7, 0.05, 0.7)), rock_mossy=((-0.6, -0.25, -0.5), (0.6, 0.6, 0.5)),
        cow_a=((-0.4, 0, -1.2), (0.4, 1.4, 1.2)), cow_b=((-0.4, 0, -1.2), (0.4, 1.5, 1.2)), horse=((-0.35, 0, -1.2), (0.35, 1.8, 1.2)), deer=((-0.25, 0, -0.8), (0.25, 1.5, 0.8)),
        seal=((-0.4, 0, -0.9), (0.4, 0.8, 0.9)), pelican=((-0.3, 0, -0.4), (0.3, 0.9, 0.4)), dog=((-0.15, 0, -0.45), (0.15, 0.65, 0.45)))
HOUSES = ("farmhouse", "ranch_a", "ranch_b", "barn", "cabin", "gas_station", "diner", "lighthouse", "water_tower", "greenhouse")
ROUND = ("lighthouse", "water_tower"); TREES = ("oak", "cypress", "pine", "euca", "palm"); MATS = ("iceplant", "leaf_litter", "branch_litter", "pebbles")
WEEDS = ("weed_",); PLANTS = ("pampas", "ceanothus", "manzanita", "fern", "reeds", "rock_mossy", "log_", "stump", "driftwood", "shrub")
# what stands on the ground where the whole box would say too much: half sizes (x, z), or a radius
FOOT = dict(lamp_post=0.25, lantern=0.2, windpump=1.3, radio_mast=1.2, turbine=2.4, telescope=0.45, pole=0.35, pole_transformer=0.35, campfire=0.7)
TRUNK = dict(oak=0.7, cypress=0.55, pine=0.6, euca=0.65, palm=0.4)
# lamps while the models bring none: x, y, z, direction, cone, reach, power, colour, kind in the frame of the model
NOMINAL_LAMPS = dict(lamp_post=[(0, 6.2, 1.7, 0, -1, 0, 68, 24, 1.0, 0xFFC98A, 0)], lantern=[(0, 0.85, 0, 0, -1, 0, 180, 6, 0.3, 0xFFB45E, 1)],
        string_lights=[(-2, 2.7, 0, 0, -1, 0, 180, 8, 0.35, 0xFFCF94, 2), (2, 2.7, 0, 0, -1, 0, 180, 8, 0.35, 0xFFCF94, 2)], campfire=[(0, 0.6, 0, 0, -1, 0, 180, 14, 1.0, 0xFF8A3A, 3)],
        lighthouse=[(0, 17.2, 0, 0, 0, 1, 7, 400, 6.0, 0xFFE0A8, 4)], gas_station=[(0, 4.0, 2.5, 0, -1, 0, 75, 14, 0.9, 0xDDEBFF, 0), (-5, 5.2, 5, 0, -1, 0, 180, 10, 0.5, 0xFF7048, 1)],
        diner=[(0, 5.6, 4.3, 0, -1, 0, 180, 11, 0.7, 0xFF5C8A, 1), (-3.5, 2.0, 5.0, 0, -1, 0, 180, 8, 0.6, 0xFFC070, 1), (3.5, 2.0, 5.0, 0, -1, 0, 180, 8, 0.6, 0x7FE0FF, 1)],
        road_work=[(0, 1.2, 0, 0, -1, 0, 180, 5, 0.3, 0xFFA020, 1)], bus_stop=[(0, 2.3, 0.4, 0, -1, 0, 75, 8, 0.5, 0xCFE4FF, 0)], fruit_stand=[(0, 2.2, 0.8, 0, -1, 0, 180, 7, 0.4, 0xFFC27A, 2)],
        billboard_a=[(0, 5.8, 1.6, 0, -0.75, -0.66, 60, 13, 0.9, 0xFFF0D8, 5)], billboard_b=[(0, 5.8, 1.6, 0, -0.75, -0.66, 60, 13, 0.9, 0xFFF0D8, 5)],
        radio_mast=[(0, 42.2, 0, 0, -1, 0, 180, 8, 0.8, 0xFF3020, 1)], greenhouse=[(0, 2.0, 0, 0, -1, 0, 180, 9, 0.5, 0xE8D8FF, 1)], buoy=[(0, 2.1, 0, 0, -1, 0, 180, 6, 0.4, 0xFF4030, 1)],
        fishing_boat=[(0, 4.6, 0.5, 0, -1, 0, 180, 12, 0.6, 0xE8F2FF, 1)], sail_a=[(0, 3.0, -2.0, 0, -1, 0, 180, 6, 0.3, 0xFFC888, 1)], barn=[(0, 3.9, 5.4, 0, -1, 0, 75, 12, 0.6, 0xFFC27A, 1)])
for _n, _w, _z in (("farmhouse", 1.7, 5.0), ("ranch_a", 3.4, 4.5), ("ranch_b", 3.0, 4.5), ("cabin", 1.6, 3.0)):
    NOMINAL_LAMPS[_n] = [(0, 2.4, _z, 0, -1, 0, 180, 8, 0.6, 0xFFB868, 1), (_w, 1.6, _z, 0, -0.3, 0.95, 75, 7, 0.45, 0xFFB868, 1)]


def glb_nodes():
    """Names, places and properties of all nodes in the model files."""
    out = []
    for f in sorted(glob.glob(os.path.join(MODELS, "*.glb"))):
        with open(f, "rb") as fo:
            head = fo.read(20)
            if len(head) < 20: continue
            j = json.loads(fo.read(struct.unpack("<I", head[12:16])[0]))
        for nd in j.get("nodes", []): out.append((nd.get("name", ""), nd.get("translation", [0, 0, 0]), nd.get("extras") or {}, "mesh" in nd))
    return out


def ground_points(names):
    """Where the finished houses touch the ground: (x, z) of what they have below knee height, thinned to about a metre."""
    out = {}
    for f in sorted(glob.glob(os.path.join(MODELS, "*.glb"))):
        with open(f, "rb") as fo:
            b = fo.read(20); n = struct.unpack("<I", b[12:16])[0] if len(b) == 20 else 0; j = json.loads(fo.read(n) or b"{}"); at = 28 + n
            for nd in j.get("nodes", []):
                k = nd.get("name", "")[:-5]
                if nd.get("name", "") != k + "_LOD0" or k not in names or "mesh" not in nd: continue
                P = []
                for p in j["meshes"][nd["mesh"]]["primitives"]:
                    a = j["accessors"][p["attributes"]["POSITION"]]; v = j["bufferViews"][a["bufferView"]]; st = v.get("byteStride", 12); fo.seek(at + v.get("byteOffset", 0) + a.get("byteOffset", 0)); P.append(np.frombuffer(fo.read(a["count"] * st)[: (a["count"] - 1) * st + 12].ljust(a["count"] * st, b"\0"), np.uint8).reshape(-1, st)[:, :12].copy().view("<f4"))
                P = np.concatenate(P).astype(float); g = P[P[:, 1] < 0.25][:, [0, 2]]; _, i = np.unique(np.round(g / 1.1), axis=0, return_index=True); ends = [q for a in np.linspace(0, 2 * np.pi, 17)[:16] for q in [int(np.argmax(g @ [np.cos(a), np.sin(a)]))]]; out[k] = g[np.unique(np.concatenate([i, ends]))]
    return out


# ---------------------------------------------------------------- the raster of what is taken
@nb.njit(inline="always")
def _span(cx, cz, hx, hz, c, s, disc):
    if disc: return hx, hx
    return abs(hx * c) + abs(hz * s), abs(hx * s) + abs(hz * c)


@nb.njit(cache=True)
def _mark(occ, cx, cz, hx, hz, c, s, disc, bit):
    n = occ.shape[0]; ex, ez = _span(cx, cz, hx, hz, c, s, disc)
    for j in range(max(0, int((cz - ez + 2048.0) / 0.5) - 1), min(n - 1, int((cz + ez + 2048.0) / 0.5) + 1) + 1):
        for i in range(max(0, int((cx - ex + 2048.0) / 0.5) - 1), min(n - 1, int((cx + ex + 2048.0) / 0.5) + 1) + 1):
            x = (i + 0.5) * 0.5 - 2048.0 - cx; z = (j + 0.5) * 0.5 - 2048.0 - cz
            if disc:
                if x * x + z * z <= (hx + 0.36) ** 2: occ[j, i] |= bit
            elif abs(x * c - z * s) <= hx + 0.3 and abs(x * s + z * c) <= hz + 0.3: occ[j, i] |= bit


@nb.njit(cache=True)
def _hit(occ, cx, cz, hx, hz, c, s, disc, mask, bush=True):
    if bush and mask & 1: mask |= 256
    n = occ.shape[0]; ex, ez = _span(cx, cz, hx, hz, c, s, disc)
    for j in range(max(0, int((cz - ez + 2048.0) / 0.5) - 1), min(n - 1, int((cz + ez + 2048.0) / 0.5) + 1) + 1):
        for i in range(max(0, int((cx - ex + 2048.0) / 0.5) - 1), min(n - 1, int((cx + ex + 2048.0) / 0.5) + 1) + 1):
            if not occ[j, i] & mask: continue
            x = (i + 0.5) * 0.5 - 2048.0 - cx; z = (j + 0.5) * 0.5 - 2048.0 - cz
            if disc:
                if x * x + z * z <= (hx + 0.36) ** 2: return True
            elif abs(x * c - z * s) <= hx + 0.27 and abs(x * s + z * c) <= hz + 0.27: return True
    return False


@nb.njit(cache=True)
def _marks(occ, cx, cz, hx, hz, yaw, disc, bit):
    for k in range(cx.size): _mark(occ, cx[k], cz[k], hx[k], hz[k], math.cos(yaw[k]), math.sin(yaw[k]), disc[k], bit)


@nb.njit(cache=True)
def _take(occ, cx, cz, hx, hz, yaw, disc, mask, bit):
    """One after the other: keeps what fits and marks it at once."""
    ok = np.zeros(cx.size, np.bool_)
    for k in range(cx.size):
        c, s = math.cos(yaw[k]), math.sin(yaw[k])
        if _hit(occ, cx[k], cz[k], hx[k], hz[k], c, s, disc[k], mask): continue
        ok[k] = True
        if bit: _mark(occ, cx[k], cz[k], hx[k], hz[k], c, s, disc[k], bit)
    return ok


@nb.njit(parallel=True, cache=True)
def _sights(h, ex, ey, ez, fx, fz, px, py, pz, far, narrow):
    """For every target, from which stations it can be seen: ahead of the rider, over the land."""
    out = np.zeros((px.size, ex.size), np.bool_); n = h.shape[0]
    for k in nb.prange(px.size):
        for q in range(ex.size):
            dx = px[k] - ex[q]; dz = pz[k] - ez[q]; d = math.sqrt(dx * dx + dz * dz)
            if d > far[k] or d < 1.0 or (dx * fx[q] + dz * fz[q]) < narrow * d: continue
            t = 5.0; ok = True; up = (py[k] - ey[q]) / d
            while t < d - 5.0:
                i = int((ex[q] + dx / d * t + 2048.0) / 2.0); j = int((ez[q] + dz / d * t + 2048.0) / 2.0)
                if 0 <= i < n and 0 <= j < n and h[j, i] > ey[q] + up * t + 0.2: ok = False; break
                t += max(2.0, t * 0.02)
            out[k, q] = ok
    return out


# ================================================================ the scene
class Dress:
    def __init__(self):
        self.w = w = World(); self.r = r = w.r; self.box = {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in SIZE.items()}; nodes = glb_nodes()
        real = {re.sub(r"_LOD0$", "", n) for n, _, _, m in nodes if m and n.endswith("_LOD0")}; self.box.update({k: v for k, v in w.box.items() if k in real or k not in self.box})
        self.missing = sorted(k for k in SIZE if k not in real); self.nodes = nodes; w.box = self.box
        self.touch = ground_points(HOUSES)
        for k in HOUSES:                                                                    # houses take the ground they stand on, not that below their eaves
            lo, hi = (v.copy() for v in self.box[k])
            if k in self.touch: q = self.touch[k]; lo[0], lo[2] = q.min(0); hi[0], hi[2] = q.max(0); self.box[k] = (lo, hi)
            else:
                u, v = (a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 6))); g = np.maximum(np.hypot(u, v), 1) if k in ROUND else 1.0; self.touch[k] = np.stack([u / g * (hi[0] - lo[0]) / 2 + (hi[0] + lo[0]) / 2, v / g * (hi[2] - lo[2]) / 2 + (hi[2] + lo[2]) / 2], -1)
        self.occ = np.zeros((NC, NC), np.uint16); self.h = w.g.raster(); self.T = Things(); self.rows = []; self.lamps = []; self.log = {}
        self.h32 = self.h.astype(np.float32); s = np.arange(0.0, r.n - 1, 10.0); self.eyes = s; i = s.astype(int); x, y, z = r.point(s, 1.5)
        a = np.minimum(i + 14, r.n - 1); fx, fz = r.x[a] - r.x[np.maximum(i - 1, 0)], r.z[a] - r.z[np.maximum(i - 1, 0)]; l = np.hypot(fx, fz); self.eye = (x, y + 1.8, z, fx / l, fz / l)
        self.threads = nb.get_num_threads(); nb.set_num_threads(1)                               # thousands of small calls: starting threads for each would cost more than they do
        self.fit = {}; self.lamp_table(); self.taken(); self.guard()

    # ---- what is there already
    def feet(self, name, x, z, yaw, scale):
        """Footprint of things of one kind: centres, half sizes, disc or box."""
        n = len(x); lo, hi = self.box[name]; c, s = np.cos(yaw), np.sin(yaw); stem = name.split("_")[0]
        if name in FOOT or stem in TRUNK: k = FOOT[name] if name in FOOT else TRUNK[stem]; return x, z, k * scale, k * scale, np.ones(n, bool)
        mx, mz = (lo[0] + hi[0]) / 2 * scale, (lo[2] + hi[2]) / 2 * scale; hx, hz = (hi[0] - lo[0]) / 2 * scale, (hi[2] - lo[2]) / 2 * scale; cx, cz = x + mx * c + mz * s, z - mx * s + mz * c
        if stem in ("shrub", "agave", "rock", "outcrop", "seastack") or name.startswith(("pebbles", "weed") + PLANTS[:6]) or stem in ("cone", "delineator", "trash", "buoy", "stump", "fan"):
            k = 0.80 if stem in ("rock", "outcrop") else 0.72; return cx, cz, (hx + hz) / 2 * k * 1.05, (hx + hz) / 2 * k * 1.05, np.ones(n, bool)
        return cx, cz, hx, hz, np.zeros(n, bool)

    def crown(self, name, x, z, yaw, scale):
        lo, hi = self.box[name]; mx, mz = (lo[0] + hi[0]) / 2 * scale, (lo[2] + hi[2]) / 2 * scale; c, s = np.cos(yaw), np.sin(yaw)
        return x + mx * c + mz * s, z - mx * s + mz * c, ((hi[0] - lo[0]) + (hi[2] - lo[2])) / 4 * scale * 0.84

    def read(self, file):
        with open(os.path.join(OUT, file)) as f: I = json.load(f)
        n = I["count"]; P = np.array(I["pos"], float).reshape(n, 3) / 100; q = np.array(I["quat"], float).reshape(n, 4) / 32767; T = np.array(I["type"]); f = rotate(q, np.tile([1.0, 0, 0], (n, 1)))
        return I, P, np.arctan2(-f[:, 2], f[:, 0]), np.array(I["scale"], float) / 1000, T

    def taken(self):
        self.old = []; self.small = []; files = ["instances.json"] + (["crowd.json"] if os.path.exists(os.path.join(OUT, "crowd.json")) else []); self.crowd = len(files) > 1
        for file in files:
            I, P, yaw, sc, T = self.read(file)
            for t, name in enumerate(I["types"]):
                m = T == t
                if name.startswith(("balloon", "plane", "propeller", "banner")) or not m.any(): continue
                if name not in self.box: self.box[name] = (np.array((-0.4, 0, -0.4)), np.array((0.4, 1.8, 0.4))) if name.startswith("fan") else (np.array((-1.5, 0, -1.5)), np.array((1.5, 2.5, 1.5)))
                x, z, a, k = P[m, 0], P[m, 2], yaw[m], sc[m]; cx, cz, hx, hz, disc = self.feet(name, x, z, a, k)
                if name == "arch_start" or name == "arch_finish": hz = hz + 0.5
                if file == "crowd.json": hx, hz = hx + 0.35, hz + 0.35
                low = np.zeros(len(x), bool)
                if name.startswith(("shrub", "rock_")) and file == "instances.json": low = self.box[name][1][1] * k < (2.4 if name[0] == "s" else 0.8); self.small.append(np.stack([cx, cz, hx * 1.35, self.box[name][1][1] * k], -1)[low])
                hx, hz = np.broadcast_to(np.asarray(hx, float), cx.shape), np.broadcast_to(np.asarray(hz, float), cx.shape)
                for u, b in ((low, BUSH), (~low, FLAT if name.startswith("pebbles") else SOLID)): _marks(self.occ, cx[u], cz[u], hx[u].copy(), hz[u].copy(), a[u], disc[u], b)
                self.old.append((name, cx, cz, hx, hz, a, disc))
                if name.startswith(TREES): cx, cz, rad = self.crown(name, x, z, a, k); _marks(self.occ, cx, cz, rad, rad, a, np.ones(len(x), bool), CROWN)
        I, P, *_ = self.read("instances.json")
        with open(os.path.join(OUT, "world.json")) as f: self.info = json.load(f)
        from scipy.spatial import cKDTree
        self.bushes = np.concatenate(self.small); self.bush = cKDTree(self.bushes[:, :2])
        for line in self.info["poles"]:
            for a, b in zip(line[:-1], line[1:]): self.strip(P[a, 0], P[a, 2], P[b, 0], P[b, 2], 3.0, WIRE)

    def strip(self, x0, z0, x1, z1, half, bit):
        l = math.hypot(x1 - x0, z1 - z0); _mark(self.occ, (x0 + x1) / 2, (z0 + z1) / 2, l / 2, half, (x1 - x0) / max(l, 1e-6), -(z1 - z0) / max(l, 1e-6), False, bit)

    def disc(self, x, z, rad, bit): _mark(self.occ, float(x), float(z), float(rad), float(rad), 1.0, 0.0, True, bit)

    def guard(self):
        """Places that stay clear: film cameras, spectators (until crowd.json tells where they are), what a rider must see through a bend."""
        r, w = self.r, self.w
        for q in self.info["shots"]:
            d = np.array([q["tx"] - q["x"], q["tz"] - q["z"]]); d /= np.hypot(*d); n = np.array([-d[1], d[0]])
            for t in np.arange(0, 26, 1.0): self.strip(*(np.array([q["x"], q["z"]]) + d * t - n * (1.2 + 0.72 * t)), *(np.array([q["x"], q["z"]]) + d * t + n * (1.2 + 0.72 * t)), 0.7, SHUT)
            for t in np.arange(26, 62, 2.0): self.strip(*(np.array([q["x"], q["z"]]) + d * t - n * 0.45 * t), *(np.array([q["x"], q["z"]]) + d * t + n * 0.45 * t), 1.2, LOW)
        self.kept = [(0, 62), (2480, 2530), (2670, 2715), (3015, 3065), (4150, 4345)]
        if not self.crowd:
            for a, b in self.kept:
                for s in np.arange(a, b, 1.5):
                    for sd in (-1, 1): x, z, _ = w.spot(np.array([s]), sd, np.array([7.3])); self.disc(x[0], z[0], 4.7, SHUT)
            for a, b, c, t, R in sorted(place.bends(r), key=lambda v: v[4] if 1350 < v[2] < 1900 else 999)[:4]:
                for s in np.arange(max(a, c - 30), min(b, c + 30), 1.5): x, z, _ = w.spot(np.array([s]), -t, np.array([7.3])); self.disc(x[0], z[0], 4.7, SHUT)
        for s in range(0, r.n - 62, 2):
            for a in (30, 45, 60):
                x0, _, z0 = r.point(float(s), 0.0); x1, _, z1 = r.point(float(s + a), 0.0); self.strip(x0, z0, x1, z1, 2.6, LOW)

    # ---- lamps of the models
    def lamp_table(self):
        self.fitted = {k: list(v) for k, v in NOMINAL_LAMPS.items()}; own = {}
        names = sorted(SIZE, key=len, reverse=True)
        for n, t, ex, mesh in self.nodes:
            if mesh: continue
            k = next((m for m in names if n.startswith(m)), None)
            if not k: continue
            if "dk_lamp" in ex: v = ex["dk_lamp"]; own.setdefault(k, []).append(tuple(json.loads(v) if isinstance(v, str) else v))
            elif re.search(r"lamp|light|bulb", n[len(k):]) and k in NOMINAL_LAMPS: own.setdefault(k, []).append(tuple(t) + NOMINAL_LAMPS[k][0][3:])
        self.fitted.update(own); self.own_lamps = sorted(own); self.hub = {}
        for k, y in (("windpump", (0, 8.4, 0.5)), ("turbine", (0, 80, 3.2))):
            at = next((t for n, t, _, m in self.nodes if not m and n.startswith(k) and re.search("rotor|hub", n)), None); self.hub[k] = at or y

    def lamp(self, x, y, z, d=(0, -1, 0), cone=180, reach=8.0, power=0.5, rgb=0xFFB868, kind=1):
        self.lamps.append([round(float(x), 2), round(float(y), 2), round(float(z), 2), *[round(float(v), 3) for v in d], cone, reach, power, int(rgb), kind])

    def light_up(self, name, x, y, z, q, scale=1.0, most=9):
        for l in self.fitted.get(name, [])[:(3 if name in ("gas_station", "diner") else 2) if name in HOUSES else most]:
            p, d = rotate(q, np.array([l[:3]], float) * scale)[0], rotate(q, np.array([l[3:6]], float))[0]; self.lamp(x + p[0], y + p[1], z + p[2], d, *l[6:11])

    # ---- putting things down
    def add(self, name, x, y, z, q, scale=1.0, tint=0xFFFFFF, group=""):
        x = np.atleast_1d(np.asarray(x, float)); n = len(x); ids = self.T.add(name, x, y, z, q, scale, tint)
        self.rows += [(str(a), group) for a in np.broadcast_to(np.asarray(name, dtype=object), (n,))]; return ids

    def stand(self, name, x, z, yaw, scale=1.0, sink=0.03, align=0.0, tint=None, mask=SOLID | BUILD | SHUT, bit=SOLID, group="", margin=0.0, rng=None, near=None, tall=None, roll=None, even=None, light=True):
        """Many things of one kind on the ground, one after the other, as far as there is room.  Returns the mask of what found a place."""
        x = np.atleast_1d(np.asarray(x, float)); n = len(x); f = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy(); z, yaw, scale = f(z), f(yaw), f(scale)
        if not n: return np.zeros(0, bool)
        cx, cz, hx, hz, disc = self.feet(name, x, z, yaw, scale); hx, hz = f(hx) + margin, f(hz) + margin; lo, hi = self.box[name]
        near = (0.12 if name.startswith(MATS + WEEDS) else NEAR) if near is None else near; c, s = np.cos(yaw), np.sin(yaw); pts = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
        k = np.where(disc, 0.71, 1.0); o = lambda a, b: k if a and b else 1.0; e = np.min([self.w.beside(cx + a * hx * o(a, b) * c + b * hz * o(a, b) * s, cz - a * hx * o(a, b) * s + b * hz * o(a, b) * c)[2] for a, b in pts], 0); ok = e >= near
        if even:
            g = self.w.g.normal(x, z); g = g * align + np.array([0, 1.0, 0]) * (1 - align); y0 = self.w.y(x, z)
            for a, b in pts[1:]: X, Z = cx + a * hx * k * c + b * hz * k * s, cz - a * hx * k * s + b * hz * k * c; ok &= np.abs(self.w.y(X, Z) - y0 + ((X - x) * g[:, 0] + (Z - z) * g[:, 2]) / g[:, 1]) < even
        tall = (hi[1] * scale.max() > 1.0) if tall is None else tall; ok &= ~self.on_bridge(cx, cz)
        i = np.flatnonzero(ok); m = mask | (LOW if tall else 0); ok[i] = _take(self.occ, cx[i], cz[i], hx[i], hz[i], yaw[i], disc[i], m, bit); i = np.flatnonzero(ok)
        if len(i):
            q = turn(1, yaw[i])
            if roll is not None: q = mul(roll[i], q)
            if align: q = mul(lean_to(self.w.g.normal(x[i], z[i]), align), q)
            t = 0xFFFFFF if tint is None else np.broadcast_to(np.asarray(tint), (n,))[i]; y = self.w.y(x[i], z[i]) - np.broadcast_to(np.asarray(sink, float), (n,))[i]
            ids = self.add(name, x[i], y, z[i], q, scale[i], t, group)
            if name in self.fitted and light:
                for a, u in enumerate(i): self.light_up(name, x[u], y[a], z[u], q[a:a + 1], scale[u])
        return ok

    def on_bridge(self, x, z, more=2.0):
        b = self.r.bridge; t = np.array([np.sin(b["yaw"]), np.cos(b["yaw"])]); u = (x - b["x"]) * t[0] + (z - b["z"]) * t[1]; v = -(x - b["x"]) * t[1] + (z - b["z"]) * t[0]
        return (u > -more) & (u < 160 + more) & (np.abs(v) < 6 + more)

    def spots(self, s, side, e): return self.w.spot(np.asarray(s, float), side, np.asarray(e, float))

    def seen(self, x, y, z, far=600.0, narrow=0.64):
        x = np.atleast_1d(np.asarray(x, float)); f = lambda v: np.broadcast_to(np.asarray(v, float), x.shape).copy()
        nb.set_num_threads(self.threads); out = _sights(self.h32, *self.eye, x, f(y), f(z), f(far), narrow); nb.set_num_threads(1); return out

    # ---- buildings
    def site(self, name, s0, s1, side, e0, e1, face="road", want=None, rng=None, area=None, var=0.87, near=6.0, pull=0.012, group="", drive=True, tall=True, far=500, quiet=False):
        """Looks for the best level place for a house: seen from the road, dry, free.  `face`: road, sea, or a yaw."""
        closed = name in ("farmhouse", "ranch_a", "ranch_b", "cabin", "lighthouse"); w = self.w; lo, hi = self.box[name]; hx, hz = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2; mx, mz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
        if area is None:
            s = np.arange(s0, s1, 3.0); e = np.arange(e0 + min(hx, hz), e1 + min(hx, hz), 2.0); S, E = np.meshgrid(s, e); sd = np.full(S.size, side) if side else None
            if side: x, z, _ = w.spot(S.ravel(), sd, E.ravel())
            else: x, z = (np.concatenate(v) for v in zip(*[w.spot(S.ravel(), np.full(S.size, k), E.ravel())[:2] for k in (-1, 1)]))
        else: a, b = np.meshgrid(np.arange(area[0], area[1], 0.5), np.arange(area[2], area[3], 0.5)); x, z = a.ravel(), b.ravel()
        q, d, e = w.beside(x, z); ok = (e > near + min(hx, hz)) & (((q > s0 - 25) & (q < s1 + 25)) | (area is not None)) & (sample(w.sea, x, z) > 8) & (np.maximum(abs(x), abs(z)) < HALF - 40); x, z, q, d, e = (v[ok] for v in (x, z, q, d, e))
        if not len(x): return None
        if face == "road": g = np.minimum(q + 8, self.r.n - 1); px, _, pz = self.r.point(np.maximum(q - np.minimum(e, 45) * 0.7, 0), 0.0); base = np.arctan2(px - x, pz - z)
        elif face == "sea": base = np.full(len(x), np.arctan2(-0.92, 0.38))
        elif face == "down": n = w.g.normal(x, z, 6.0); base = np.arctan2(n[:, 0], n[:, 2])
        else: base = np.full(len(x), float(face))
        u, v = self.touch[name].T; best = []
        for off in (0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.85, -0.85):
            a = base + off; c, sn = np.cos(a)[:, None], np.sin(a)[:, None]; h = sample(self.h, x[:, None] + u * c + v * sn, z[:, None] - u * sn + v * c); best.append((h.max(1) - h.min(1), a))
        V = np.stack([b[0] for b in best]); A = np.stack([b[1] for b in best]); cost = V + np.array([0, .05, .05, .1, .1, .16, .16, .25, .25])[:, None]; mid = want if want is not None else (e0 + e1) / 2
        cost = cost + pull * np.abs(e - mid - hz)[None]; order = np.argsort(np.where(V < var, cost, 1e9), axis=None); tries = []
        for i in order[:9000]:
            k, j = np.unravel_index(i, V.shape)
            if V[k, j] >= var or len(tries) >= 60: break
            a = float(A[k, j]); c, sn = math.cos(a), math.sin(a); cx, cz = x[j] + mx * c + mz * sn, z[j] - mx * sn + mz * c
            if _hit(self.occ, cx, cz, hx + 0.4, hz + (0.4 if name in ROUND else 0.6), c, sn, name in ROUND, SOLID | BUILD | SHUT | PATH | WIRE | (LOW if tall else 0), not closed) or _hit(self.occ, cx, cz, max(hx - 1.4, 0.8), max(hz - 1.4, 0.8), c, sn, False, CROWN): continue
            if closed:                                                                       # a bush from before may vanish inside the walls, but not look out of them
                n = np.array(self.bush.query_ball_point([cx, cz], math.hypot(hx, hz) + 2.0), int); b = self.bushes[n]; gu, gv = np.abs((b[:, 0] - cx) * c - (b[:, 1] - cz) * sn), np.abs((b[:, 0] - cx) * sn + (b[:, 1] - cz) * c)
                if (((gu - b[:, 2] < hx + 0.3) & (gv - b[:, 2] < hz + 0.3)) & ~((gu + b[:, 2] < hx - 0.5) & (gv + b[:, 2] < hz - 0.5) & (b[:, 3] < 2.3))).any(): continue
            if any((x[j] - t[0]) ** 2 + (z[j] - t[1]) ** 2 < (16 if area is None else 1) for t in tries): continue
            p = np.array([(m * hx, n * hz) for m in (-1, 0, 1) for n in (-1, 0, 1)]); ed = w.beside(cx + p[:, 0] * c + p[:, 1] * sn, cz - p[:, 0] * sn + p[:, 1] * c)[2]
            if ed.min() < near or self.on_bridge(np.array([cx]), np.array([cz]), 12)[0]: continue
            tries.append((float(x[j]), float(z[j]), a, float(cost[k, j]), float(V[k, j])))
        if not tries:
            if not quiet: log(f"  no place for {name} at {s0}..{s1} side {side} e {e0}..{e1}")
            return None
        t = np.array(tries); y = sample(self.h, t[:, 0], t[:, 1]) + hi[1] * 0.8; vis = self.seen(t[:, 0], y, t[:, 1], far, 0.72).sum(1); k = int(np.argmax(np.minimum(vis, 25) * 0.05 - t[:, 3] - 3 * (vis < 3))); x, z, a = t[k, :3]
        if vis[k] < 2: log(f"  {name} at {s0}..{s1}: no place that is seen from the road"); return None
        return self.build(name, x, z, a, group, drive, int(vis[k]))

    def build(self, name, x, z, a, group="", drive=True, vis=-1):
        lo, hi = self.box[name]; hx, hz = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2; mx, mz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2; c, s = math.cos(a), math.sin(a)
        u, v = self.touch[name].T; h = self.w.y((x + u * c + v * s).ravel(), (z - u * s + v * c).ravel()); lo_, hi_ = float(h.min()), float(h.max())
        y = min(hi_ + 0.02, lo_ + 0.52); q = turn(1, a); cx, cz = x + mx * c + mz * s, z - mx * s + mz * c
        self.add(name, x, y, z, q, 1.0, 0xFFFFFF, group or "house"); self.light_up(name, x, y, z, q); _mark(self.occ, cx, cz, hx + 0.6, hz + 0.6, c, s, False, SOLID | BUILD)
        front = (x + s * (hi[2] + 1.0), z + c * (hi[2] + 1.0)); _mark(self.occ, x + s * (hi[2] + 1.6), z + c * (hi[2] + 1.6), min(hx * 0.6, 3.0), 1.6, c, s, False, PATH)
        q_, d_, e_ = self.w.beside(np.array([x]), np.array([z])); b = dict(name=name, x=x, z=z, y=y, yaw=a, s=float(q_[0]), side=1 if d_[0] > 0 else -1, e=float(e_[0]), var=hi_ - lo_, front=front, hx=hx, hz=hz, vis=vis)
        self.fit.setdefault(name, []).append(b); log(f"  {name:12s} s {b['s']:5.0f} {'R' if b['side'] > 0 else 'L'} e {b['e']:4.0f}  ground {b['var']:.2f}  seen from {vis * 10} m")
        if drive: self.drive(b)
        return b

    def beside_house(self, b, u, v, turn_=0.0):
        """World place at u to the right of the house's front, v ahead of its front face."""
        c, s = math.cos(b["yaw"]), math.sin(b["yaw"]); f = v + self.box[b["name"]][1][2]; return b["x"] + u * c + f * s, b["z"] - u * s + f * c, b["yaw"] + turn_

    def drive(self, b):
        """The easiest way from the road to the front door, as two wheel tracks of gravel, with a post light where it starts."""
        from skimage.graph import route_through_array
        w = self.w; x0, z0 = b["front"]; m = int(np.clip(b["e"] * 0.9, 90, 240)); i0, j0 = int((x0 + HALF) / 2), int((z0 + HALF) / 2); a, c = max(j0 - m, 0), max(i0 - m, 0); h = self.h[a:j0 + m, c:i0 + m]
        gy, gx = np.gradient(h, 2.0); slope_ = np.hypot(gx, gy); n = h.shape; X, Z = np.meshgrid((np.arange(n[1]) + c + 0.5) * 2 - HALF, (np.arange(n[0]) + a + 0.5) * 2 - HALF); q, d, e = w.beside(X.ravel(), Z.ravel()); e = e.reshape(n)
        o = self.occ[a * 4:(a + n[0]) * 4, c * 4:(c + n[1]) * 4].reshape(n[0], 4, n[1], 4); solid = (o & SOLID > 0).mean((1, 3)); built = (o & (BUILD | SHUT) > 0).mean((1, 3)); rail = np.zeros(n, bool)
        cost = 1 + (slope_ * 4.0) ** 2 + 14 * solid + 200 * (built > 0.3) + 1000 * (e < -1); goal = np.argwhere((e > 0.4) & (e < 2.6) & (solid < 0.05) & (built < 0.05) & ~self.on_bridge(X, Z, 6))
        if not len(goal): return
        from skimage.graph import MCP_Geometric
        g = MCP_Geometric(cost); cum, _ = g.find_costs([(min(j0 - a, n[0] - 1), min(i0 - c, n[1] - 1))]); k = goal[np.argmin(cum[goal[:, 0], goal[:, 1]])]
        if not np.isfinite(cum[tuple(k)]): return
        p = np.array(g.traceback(tuple(k))); px, pz = X[p[:, 0], p[:, 1]], Z[p[:, 0], p[:, 1]]
        from scipy.ndimage import gaussian_filter1d
        if len(px) > 5: px, pz = gaussian_filter1d(px, 1.5, mode="nearest"), gaussian_filter1d(pz, 1.5, mode="nearest")
        l = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(pz)))]); L = l[-1]; u = np.arange(0, L, 0.5); qx, qz = np.interp(u, l, px), np.interp(u, l, pz)
        f = np.ones(len(u), bool); _marks(self.occ, qx, qz, np.full(len(u), 1.5), np.full(len(u), 1.5), np.zeros(len(u)), f, PATH); b["way"] = (px, pz, L); rng = np.random.default_rng(int(b["s"]) * 7 + 1)
        t = np.arange(0, L, 1.75); t = t[(t < 46) | (t > L - 24)]; tx, tz = np.interp(t, l, px), np.interp(t, l, pz); ax, az = np.interp(np.minimum(t + 1, L), l, px) - np.interp(np.maximum(t - 1, 0), l, px), np.interp(np.minimum(t + 1, L), l, pz) - np.interp(np.maximum(t - 1, 0), l, pz)
        k = np.maximum(np.hypot(ax, az), 1e-6); side = np.where(np.arange(len(t)) % 2 == 0, 0.8, -0.8); n_ = len(t)
        self.stand("pebbles_a", tx - az / k * side, tz + ax / k * side, rng.uniform(0, 6.28, n_), rng.uniform(1.15, 1.7, n_), 0.02, 1.0, hues(rng, n_, (0.86, 1.0), 0.03), SOLID | BUILD | SHUT, FLAT, "drive", near=0.3)
        b["gate"] = (float(px[0]), float(pz[0]))

    # ---- long things
    def run(self, name, x, z, ends=None, gap=None, skip=(), sink=0.05, tint=None, rng=None, group="wall", least=2, steep=0.42, mask=SOLID | BUILD | SHUT | PATH, tall=False, near=NEAR):
        """Modules (3 m along X) one behind the other along a curve, following the ground; interrupted where something is in the way."""
        lo, hi = self.box[name]; size = {"picket_fence": 3.0, "stone_wall": 3.0, "fence": 2.94}.get(name, hi[0] - lo[0]); l = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); k = np.arange(0, l[-1] + 1e-6, size)
        if len(k) < 2: return 0
        px, pz = np.interp(k, l, x), np.interp(k, l, z); py = self.w.y(px, pz); dx, dy, dz = np.diff(px), np.diff(py), np.diff(pz); L = np.hypot(dx, dz); yaw = np.arctan2(-dz, dx); mx, mz = px[:-1] + dx / 2, pz[:-1] + dz / 2; n = len(L)
        hx, hz = np.full(n, size / 2 - 0.12), np.full(n, max((hi[2] - lo[2]) / 2, 0.1)); c, s = np.cos(yaw), np.sin(yaw); e = np.min([self.w.beside(mx + a * hx * c + b * hz * s, mz - a * hx * s + b * hz * c)[2] for a in (-1, 0, 1) for b in (-1, 1)], 0)
        ok = (e >= near) & (np.abs(dy) / np.maximum(L, 0.1) < steep) & ~self.on_bridge(mx, mz)
        if gap: ok &= (np.arange(n) % gap[0]) != gap[1]
        t = np.linspace(-0.5, 0.5, 7); G = np.stack([self.w.y(mx + dx * a, mz + dz * a) - (py[:-1] + dy * (a + 0.5)) for a in t]); under, over = G.min(0), G.max(0); down = np.clip(-under + 0.02, 0, 0.3) + sink; ok &= (-under - down < -lo[1] - 0.03) & (over + down < 0.55 * hi[1])
        i = np.flatnonzero(ok); free = np.zeros(n, bool); free[i] = _take(self.occ, mx[i], mz[i], hx[i], hz[i], yaw[i], np.zeros(len(i), bool), mask | (LOW if tall else 0), 0)
        j = 0
        while j < n:                                                                        # single modules look lost
            if not free[j]: j += 1; continue
            m = j
            while m < n and free[m]: m += 1
            if m - j < least: free[j:m] = False
            j = m
        i = np.flatnonzero(free)
        if not len(i): return 0
        q = mul(turn(1, yaw[i]), turn(2, np.arctan2(dy[i], L[i]))); t = 0xFFFFFF if rng is None else hues(rng, len(i), (0.86, 1.0), 0.03)
        self.add(name, mx[i], py[:-1][i] + dy[i] / 2 - down[i], mz[i], q, 1.0, t if tint is None else tint, group); _marks(self.occ, mx[i], mz[i], hx[i] + 0.1, hz[i] + 0.1, yaw[i], np.zeros(len(i), bool), SOLID)
        if ends:
            for j in i:
                for nb_, a in ((j - 1, 0), (j + 1, 1)):
                    if 0 <= nb_ < n and free[nb_]: continue
                    ax, az, ay = px[j + a], pz[j + a], self.w.y(np.array([px[j + a]]), np.array([pz[j + a]]))[0]
                    if self.w.beside(np.array([ax]), np.array([az]))[2][0] > near + 0.35 and not _hit(self.occ, ax + (math.cos(yaw[j]) * (1 if a else -1)) * 0.35, az - (math.sin(yaw[j]) * (1 if a else -1)) * 0.35, 0.05, 0.05, 1.0, 0.0, True, SOLID): self.add(ends, ax, ay - 0.06, az, turn(1, yaw[j]), 1.0, 0xFFFFFF, group)
        self.last = np.stack([mx[i], mz[i]], -1); return len(i)

    def along(self, name, s0, s1, side, e, wave=0.5, **k):
        s = np.arange(s0, s1, 0.5); ee = (np.interp(s, [p[0] for p in e], [p[1] for p in e]) if isinstance(e, (list, tuple)) else e) + wave * np.sin(s / 21) + wave * 0.5 * np.sin(s / 8 + 1); x, z, _ = self.spots(s, side, ee); return self.run(name, x, z, **k)

    # ---- trees and plants
    def trees(self, names, x, z, rng, scale=(0.8, 1.15), space=0.5, group="grove", sea=False, wind=None, p=None, mind=3.6, steep=0.85, hide=True):
        """Trees at the places offered: off the road, off walls and roofs, crowns only touching.  Seaward ones must stay below the rider's eye unless `sea`."""
        w = self.w; x = np.atleast_1d(np.asarray(x, float)); z = np.atleast_1d(np.asarray(z, float)); n = len(x); total = 0
        if not n: return 0
        kind = np.array(rng.choice(names, n, p=p), dtype=object); sc = rng.uniform(*scale, n); s, d, e = w.beside(x, z); y = w.y(x, z); sl = w.at("slope", x, z); top = y + np.array([self.box[k][1][1] for k in kind]) * sc
        ok = (e > mind) & (sl < steep) & (sample(w.sea, x, z) > 6) & (np.maximum(abs(x), abs(z)) < HALF - 20) & (w.at("sand", x, z) < 0.5)
        if hide and not sea:
            open_ = ((d > 0) & (((s > 2430) & (s < 3850)) | ((s > 2130) & (s < 2330)))) | ((d < 0) & (s > 120) & (s < 420)) | ((d < 0) & (s > 480) & (s < 900)); i = np.clip(s.astype(int), 0, self.r.n - 1); ok &= ~(open_ & (e < 330) & (top > self.r.y[i] - 0.5))
            ox, _, oz = self.r.point(6.0, -4.0); far_ = np.hypot(x - ox, z - oz); way = np.degrees(np.arctan2(z - oz, ox - x)); ok &= ~((way > 22) & (way < 75) & (far_ < 700) & (top > 352))
        for k in dict.fromkeys(names):
            i = np.flatnonzero(ok & (kind == k)); m = len(i)
            if not m: continue
            yaw = wind_yaw(rng, m) if k.startswith(("pine", "cypress")) else rng.uniform(0, 6.28, m); cx, cz, rad = self.crown(k, x[i], z[i], yaw, sc[i]); keep = np.zeros(m, bool)
            for j in range(m):                                                              # crown first against roofs, wires and other crowns, then the trunk
                if _hit(self.occ, cx[j], cz[j], rad[j], rad[j], 1.0, 0.0, True, BUILD | WIRE) or _hit(self.occ, cx[j], cz[j], rad[j] * space, rad[j] * space, 1.0, 0.0, True, CROWN): continue
                if _hit(self.occ, x[i[j]], z[i[j]], 1.0, 1.0, 1.0, 0.0, True, SOLID | SHUT | LOW | PATH | BUILD): continue
                keep[j] = True; _mark(self.occ, cx[j], cz[j], rad[j], rad[j], 1.0, 0.0, True, CROWN); _mark(self.occ, x[i[j]], z[i[j]], 0.7, 0.7, 1.0, 0.0, True, SOLID)
            i = i[keep]; m = len(i); yaw = yaw[keep]
            if m:
                q = mul(lean_to(w.g.normal(x[i], z[i]), 0.06), mul(mul(turn(0, rng.normal(0, 0.025, m)), turn(2, rng.normal(0, 0.025, m))), turn(1, yaw)))
                self.add(k, x[i], y[i] - 0.10 - 0.15 * sc[i] - 0.35 * np.minimum(sl[i], 0.6), z[i], q, sc[i], hues(rng, m, (0.82, 1.0), 0.04), group); total += m
        return total

    def grove(self, names, cx, cz, rx, ry, n, rng, turn_=0.0, gap=5.0, **k):
        a = rng.uniform(0, 6.28, n * 3); q = np.sqrt(rng.random(n * 3)) * (1 + 0.25 * np.sin(3 * a + turn_)); u, v = np.cos(a) * q * rx, np.sin(a) * q * ry; x, z = cx + u * math.cos(turn_) + v * math.sin(turn_), cz - u * math.sin(turn_) + v * math.cos(turn_)
        i = np.flatnonzero(spaced(x, z, np.full(len(x), gap / 2), rng)); return self.trees(names, x[i][:n], z[i][:n], rng, **k)

    def scatter(self, name, s, side, e, rng, scale=(0.8, 1.2), sink=0.03, align=0.6, light=(0.82, 1.0), warm=0.04, mask=SOLID | BUILD | SHUT | PATH, bit=SOLID, group="plant", steep=1.1, where=None, **k):
        """Plants at road coordinates."""
        s = np.asarray(s, float); x, z, _ = self.spots(s, side, e); return self.sow(name, x, z, rng, scale, sink, align, light, warm, mask, bit, group, steep, where, **k)

    def sow(self, name, x, z, rng, scale=(0.8, 1.2), sink=0.03, align=0.6, light=(0.82, 1.0), warm=0.04, mask=SOLID | BUILD | SHUT | PATH, bit=SOLID, group="plant", steep=1.1, where=None, **k):
        ok = (self.w.at("slope", x, z) < steep) & (sample(self.w.sea, x, z) > 2) & (self.w.at("rock", x, z) < 0.6)
        if where is not None: ok &= where(x, z)
        x, z = x[ok], z[ok]; n = len(x)
        return int(self.stand(name, x, z, rng.uniform(0, 6.28, n), rng.uniform(*scale, n), sink, align, hues(rng, n, light, warm), mask, bit, group, **k).sum()) if n else 0


def patches(rng, s0, s1, n, size, lo=0.15, hi=8.0, bend=1.4):
    """Clumps along the road: s and e of n places in groups of about `size`, dense at the edge."""
    c = max(1, int(n / size)); cs = rng.uniform(s0, s1, c); ce = lo + (hi - lo) * rng.random(c) ** bend; k = rng.integers(0, c, n); w = rng.uniform(1.2, 3.6, c)[k]
    return cs[k] + rng.normal(0, 1, n) * w * 1.4, np.abs(ce[k] + rng.normal(0, 1, n) * w * 0.55 - lo) + lo, k


# ================================================================ the places, one after the other
def houses(D, rng):
    """Buildings first: level ground is rare here.  (name, s0, s1, side, e0, e1, face, wanted e)"""
    B = {}
    def put(key, *a, **k): b = D.site(*a, rng=rng, group=k.pop("group", "house"), **k); B[key] = b; return b
    # ---- one of a kind
    put("gas", "gas_station", 1890, 2330, 0, 6, 75, want=6, near=5.0, pull=0.05); put("diner", "diner", 2000, 2440, 0, 5, 75, want=6, near=5.0, pull=0.05)
    # ---- the farm above the first sweeper
    put("barn", "barn", 405, 520, 0, 10, 95, want=50); put("farm", "farmhouse", 415, 470, 0, 8, 75, want=22); put("tower", "water_tower", 415, 560, 0, 8, 90, want=30, drive=False); put("oak_cabin", "cabin", 110, 160, 0, 7, 40, want=12)
    # ---- the Oaks
    put("oaks_a", "ranch_a", 62, 170, 0, 8, 80, want=20); put("oaks_b", "ranch_b", 340, 412, 0, 8, 75, want=25); put("oaks_c", "cabin", 270, 345, 0, 8, 80, want=16)
    # ---- Sweepers and the Cut
    put("sweep_a", "cabin", 620, 720, 0, 7, 90, want=25); put("sweep_b", "cabin", 480, 600, 0, 7, 90, want=30); put("green_a", "greenhouse", 415, 600, 0, 8, 80, want=30, drive=False)
    put("cut_cabin", "cabin", 1000, 1300, 0, 5, 220, want=30, far=400)
    # ---- Switchbacks
    for i, (n, a, b, want) in enumerate((("ranch_b", 1365, 1470, 10), ("cabin", 1480, 1535, 8), ("ranch_b", 1560, 1660, 10), ("cabin", 1600, 1680, 8), ("ranch_b", 1700, 1780, 10), ("ranch_a", 1840, 1900, 14), ("cabin", 1810, 1890, 12))):
        put(f"switch_{i}", n, a, b, 0, 5, 60, want=want, near=4.5)
    # ---- Golden Mile
    put("mile_farm", "farmhouse", 2060, 2350, 0, 12, 95, want=32); put("mile_barn", "barn", 2080, 2360, 0, 14, 110, want=45); put("mile_a", "ranch_a", 2180, 2440, 0, 10, 95, want=30); put("mile_g1", "greenhouse", 2060, 2330, 0, 10, 80, want=30, drive=False)
    put("mile_g2", "greenhouse", 2060, 2330, 0, 10, 80, want=34, drive=False); put("mile_tower", "water_tower", 2050, 2400, 0, 12, 95, want=40, drive=False); put("mile_c", "cabin", 1950, 2060, 0, 8, 70, want=18)
    # ---- the canyon and the point
    put("canyon", "cabin", 2560, 2640, 0, 24, 170, want=60, face="down", drive=False, near=20); put("point", "lighthouse", 0, 0, 0, 0, 0, face="sea", area=(-794, -783, -424, -413), near=4.2, var=0.9, drive=False, far=1600)
    put("above_a", "ranch_b", 2700, 2800, -1, 6, 300, want=30, far=700); put("above_b", "cabin", 2800, 3080, -1, 6, 140, want=30)
    # ---- Esses
    for i, (n, a, b, want) in enumerate((("cabin", 3370, 3470, 14), ("ranch_b", 3480, 3600, 14), ("cabin", 3560, 3680, 12), ("cabin", 3690, 3760, 14), ("ranch_b", 3740, 3850, 14))): put(f"esses_{i}", n, a, b, 0, 5, 75, want=want, near=4.5)
    # ---- Run-out
    for i, (n, a, b, sd, want) in enumerate((("ranch_a", 3860, 3960, 1, 14), ("cabin", 3850, 3930, -1, 14), ("ranch_b", 3985, 4060, 1, 16), ("farmhouse", 4070, 4150, 1, 18), ("ranch_b", 4080, 4160, -1, 14), ("cabin", 4030, 4100, 1, 34),
            ("ranch_a", 4180, 4250, -1, 24), ("cabin", 4240, 4300, 1, 30), ("ranch_b", 4310, 4370, -1, 22))): put(f"out_{i}", n, a, b, sd, 6, 60, want=want, near=6 if a > 4150 else 5)
    D.B = {k: b for k, b in B.items() if b}; log(f"buildings {len(D.B)} of {len(B)}"); hills(D)


def hills(D, most=40):
    """Houses, barns and tanks on the hillsides: wherever the road has none in sight, at the level spot that most of that stretch looks at."""
    w = D.w; S = D.eyes; L = lambda b: D.seen(b["x"], b["y"] + 3.0, b["z"], 620, 0.62)[0]; cov = np.zeros(len(S), int)
    for b in D.B.values(): cov += L(b)
    g = np.arange(-HALF + 60, HALF - 60, 5.0); X, Z = (v.ravel() for v in np.meshgrid(g, g)); s, d, e = w.beside(X, Z); m = (e > 13) & (e < 430) & (sample(w.sea, X, Z) > 12) & (w.at("slope", X, Z) < 0.3); X, Z, s, d, e = (v[m] for v in (X, Z, s, d, e)); pool = []
    for name in ("ranch_b", "farmhouse", "cabin", "water_tower"):
        lo, hi = D.box[name]; hx, hz = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2; mx, mz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2; u, v = D.touch[name].T; q = np.clip(s - np.minimum(e, 90) * 0.6, 0, D.r.n - 1); px, _, pz = D.r.point(q, 0.0); base = np.arctan2(px - X, pz - Z)
        for off in (0.0, 0.35, -0.35, 0.7, -0.7):
            a = base + off; c, sn = np.cos(a)[:, None], np.sin(a)[:, None]; h = sample(D.h, X[:, None] + u * c + v * sn, Z[:, None] - u * sn + v * c); ok = np.flatnonzero(np.ptp(h, 1) < 0.86)
            for i in ok: 
                cx, cz = X[i] + mx * c[i, 0] + mz * sn[i, 0], Z[i] - mx * sn[i, 0] + mz * c[i, 0]
                if not _hit(D.occ, cx, cz, hx + 0.7, hz + 0.9, c[i, 0], sn[i, 0], False, SOLID | BUILD | SHUT | PATH | WIRE | LOW): pool.append((name, X[i], Z[i], a[i], e[i], h[i].mean() + min(hi[1], 6) * 0.7))
    if not pool: return
    P = np.array([q[1:] for q in pool], float); kind = np.array([q[0] for q in pool]); V = D.seen(P[:, 0], P[:, 4], P[:, 1], 620, 0.62); pref = np.array([dict(ranch_b=1.25, farmhouse=1.2, cabin=1.0, water_tower=0.55)[k] for k in kind]) * (1.15 - 0.4 * sstep(150, 430, P[:, 3])); used = {}
    log(f"  hillsides: {len(P)} level places, {int((cov == 0).sum()) * 10} m of road without a house in sight")
    while len(D.B) < most:
        gain = (V * np.where(cov == 0, 1.0, np.where(cov == 1, 0.15, 0.0))[None]).sum(1) * pref
        for b in D.B.values(): gain[np.hypot(P[:, 0] - b["x"], P[:, 1] - b["z"]) < 55] = 0
        for k, n in used.items(): gain[kind == k] *= (0.45 if k == "water_tower" else 0.88) ** n
        i = int(np.argmax(gain))
        if gain[i] < 2.5: break
        b = D.build(str(kind[i]), *P[i, :3], "house", True, int(V[i].sum())); D.B[f"hill_{len(D.B)}"] = b; cov += V[i]; used[kind[i]] = used.get(kind[i], 0) + 1
    log(f"  now {len(D.B)} buildings, {int((cov == 0).sum()) * 10} m of road without a house in sight")


def yards(D, rng):
    """What belongs to a house: gate and walls where the drive starts, mail, a car, lanterns, a dog, wood, a fire."""
    B = D.B; w = D.w; dogs = 0
    for n, (key, b) in enumerate(B.items()):
        name = b["name"]; near = lambda u, v, t=0.0: D.beside_house(b, u, v, t)
        if name in ("lighthouse", "water_tower", "greenhouse", "barn"): continue
        one = lambda what, u, v, t=0.0, **k: bool(D.stand(what, *[np.array([q]) for q in near(u, v, t)], group="yard", **k)[0])
        if name not in ("gas_station", "diner"):
            for u, v in ((b["hx"] - 1.5, 5.5), (-b["hx"] + 1.5, 5.5), (b["hx"] + 3, 0), (-b["hx"] - 3, 0)):
                car = ("wagon", "van", "pickup")[(n * 7 + 1) % 3]
                if n % 5 != 2 and one(car, u, v, rng.choice([0, np.pi / 2, np.pi]) + rng.normal(0, 0.15), tint=int(rng.choice([0x9FB7B0, 0xB5523A, 0xC98F3D, 0x7E9AA6, 0xD9C9A6, 0x8C7F6A])), align=1.0, sink=0.0, mask=SOLID | BUILD | SHUT, margin=0.3, even=0.13): break
            if n % 3 == 0:
                for u, v in ((-3, 4), (4, 7), (-6, 6)):
                    if one("picnic_table", u, v, 0.4, align=1.0, even=0.1): break
            if n % 2: one("trash_can", b["hx"] + 0.9, -1.0)
            if dogs < 5 and n % 5 == 3: dogs += one("dog", 1.6, 2.2, rng.uniform(-1, 1), align=0.7, sink=0.0, mask=SOLID | BUILD)
            if n % 4 == 1:
                for u, v in ((-5, 9), (5, 9), (0, 11), (-8, 5), (8, 5)):
                    if one("campfire", u, v, align=1.0): [one("log_a", u + q, v + 1.9 * p, 0.2 * p, align=1.0) for q, p in ((0, 1), (0, -1))]; break
            u = b["hx"] + 1.6
            if n % 2 == 0: one("log_a", -u, -2.5, 0.1, align=1.0); one("log_a", -u, -3.3, 0.06, align=1.0)
            k = int(rng.integers(3, 7)); a = [near(q, 0.1) for q in rng.uniform(-b["hx"], b["hx"], k)]; D.stand("shrub_coyote" if n % 2 else "ceanothus", *[np.array(v) for v in zip(*a)], scale=rng.uniform(0.4, 0.6, k), group="plant", tall=False)
        if "gate" not in b: continue
        gx, gz = b["gate"]; s, d, e = (float(v[0]) for v in w.beside(np.array([gx]), np.array([gz]))); side = 1 if d > 0 else -1; hw = float(D.r.hw(s, side)); b["at"] = (s, side)
        for q in (-3.2, 3.2):
            x, z, yaw = D.spots(np.array([s + q]), side, np.array([3.0])); D.stand("lantern", x, z, yaw, group="lantern", tall=False, light=q < 0)
        x, z, yaw = D.spots(np.array([s - 5.2]), side, np.array([3.1])); D.stand("mailbox", x, z, yaw + (np.pi / 2 if side < 0 else -np.pi / 2) * -1, group="yard", tall=False)
        kind = "stone_wall" if name in ("ranch_a", "farmhouse") else "picket_fence" if n % 2 else "fence"; ends = "stone_wall_end" if kind == "stone_wall" else None; m = 24 if name != "cabin" else 13
        for sg in (-1, 1): D.along(kind, *sorted((s + sg * 5.0, s + sg * (5.0 + m))), side, 3.7 if kind != "stone_wall" else 3.5, 0.25, ends=ends, rng=rng)
    # the entrance of the farm in the Oaks: a gate standing open, rails to both sides
    for key in ("oaks_a", "oaks_b", "farm", "mile_farm", "mile_barn", "barn"):
        b = B.get(key)
        if not b or "way" not in b or b["way"][2] < 14: continue
        px, pz, L = b["way"]; l = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(pz)))]); q = 6.5; x, z = np.interp(q, l, px), np.interp(q, l, pz); t = np.arctan2(np.interp(q + 1, l, px) - x, np.interp(q + 1, l, pz) - z)
        D.stand("wood_gate", np.array([x + 2.1 * np.cos(t) + 1.7 * np.sin(t)]), np.array([z - 2.1 * np.sin(t) + 1.7 * np.cos(t)]), np.array([t + 1.35]), group="wall", align=0.5, mask=SOLID | BUILD | SHUT, tall=False)


def roadside(D, rng):
    """Single things beside the road that tell where one is."""
    w = D.w; r = D.r
    def one(name, s, side, e, turn_=0.0, face=None, **k):
        """Front to the road, or along it: 0 = faces the road, + = towards the rider who comes."""
        for ds in (0, 4, -4, 8, -8, 13, -13, 19, -19, 26, -26, 34, -34):
            for de in (0, 1.0, 2.2, 5.0, 9.0):
                x, z, yaw = D.spots(np.array([s + ds]), side, np.array([e + de])); a = yaw + (np.pi / 2 if side > 0 else -np.pi / 2) * -1
                a = np.arctan2(-side * np.interp(s + ds, r.s, r.rx), -side * np.interp(s + ds, r.s, r.rz)) + (turn_ * -side); k.setdefault("group", "road"); k.setdefault("align", 0.0)
                h = w.y(x, z)[0]; lo, hi = D.box[name]; hx, hz = min(hi[0], 4.2), min(hi[2], 1.5); p = np.array([(u * hx, v * hz) for u in (-1, 0, 1) for v in (-1, 1)]); g = w.y(x + p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a), z - p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a))
                if g.max() - g.min() > (1.05 if name.startswith("billboard") else 0.5) and not k["align"]: continue
                k["sink"] = float(np.clip(h - g.min(), 0, 0.5)) if not k["align"] else 0.02
                if D.stand(name, x, z, a, **k)[0]: D.last_at = (float(s + ds), side, float(x[0]), float(z[0]), float(np.ravel(a)[0])); return True
        log(f"  no room for {name} at {s}"); return False
    one("bus_stop", 76, 1, 5.0, 0.0); one("mail_row", 92, 1, 3.6); one("mail_row", 424, -1, 3.6); one("mail_row", 1908, -1, 3.6); one("mail_row", 3850, 1, 3.6); one("bus_stop", 2030, 1, 5.0); one("bus_stop", 3900, 1, 5.0)
    for s, side, k in ((690, -1, "a"), (1960, 1, "b"), (2170, -1, "a"), (2425, -1, "b"), (3860, 1, "a"), (4110, -1, "b"), (4040, 1, "a")): one("billboard_" + k, s, side, 6.5, 0.75)
    for s, side in ((2236, 1), (4020, 1), (775, -1)): one("fruit_stand", s, side, 4.6, 0.0)
    # telescopes where people stop to look: the overlook, the turnouts of the Mile and of the point
    t = np.array([r.tx[0], r.tz[0]]); n = np.array([-t[1], t[0]]); o = np.array([r.x[0], r.z[0]])
    for u, v in ((29, -19), (40, -17), (6, -21), (-2, -18), (44, -16)): p = o + t * u + n * v; D.stand("telescope", p[:1], p[1:], np.arctan2(-0.9, 0.42), group="road", tall=False)
    for s in (2304, 3092, 3102, 3466): x, z, _ = D.spots(np.array([s]), 1, np.array([9.0])); D.stand("telescope", x, z, np.arctan2(-0.9, 0.42), group="road", tall=False)
    # road work in the Cut: barriers with lamps on the wide side, cones that lead past them
    for s0, side in ((1078, -1), (3140, -1)):
        for q in (0, 7, 14): x, z, yaw = D.spots(np.array([s0 + q]), side, np.array([3.7])); D.stand("road_work", x, z, yaw + np.pi + side * 0.12, group="road", align=0.9, sink=0.0, tall=False)
        q = np.arange(-9, 24, 3.5); x, z, yaw = D.spots(s0 + q, side, np.full(len(q), 2.95)); D.stand("cone", x, z, rng.uniform(0, 6.2, len(q)), group="road", align=1.0, sink=0.01, tall=False)
    # benches with a view, straw at the farms
    for s, side in ((640, -1), (1330, -1), (2140, 1), (2760, 1), (3930, 1), (4070, 1)): one("bench", s, side, 5.2, np.pi)
    for key in ("barn", "mile_barn"):
        b = D.B.get(key)
        if b:
            q = np.array([D.beside_house(b, u, v, a) for u, v, a in ((-8.6, -2, .1), (-8.6, -3.2, 0), (-8.7, -4.4, .1), (-9.7, -2.4, .2), (-9.8, -3.7, 0), (8.8, 1, 1.2), (9.6, 2.4, .7))]); D.stand("haybale", q[:, 0], q[:, 1], q[:, 2], group="yard", align=0.8, sink=0.01)
    # dry stone walls and fences as long quiet lines
    for name, s0, s1, side, e in (("stone_wall", 100, 250, 1, 3.6), ("stone_wall", 262, 330, -1, 3.3), ("fence", 262, 400, 1, 4.0), ("fence", 430, 560, -1, 4.0), ("fence", 600, 740, -1, 4.2), ("fence", 830, 905, -1, 4.0), ("stone_wall", 1034, 1106, -1, 3.1), ("stone_wall", 1182, 1256, -1, 3.1), ("stone_wall", 3236, 3330, -1, 3.1), ("stone_wall", 3560, 3625, -1, 3.2), ("stone_wall", 1355, 1500, -1, 3.3),
            ("stone_wall", 1590, 1660, 1, 3.4), ("stone_wall", 1720, 1765, 1, 3.4), ("stone_wall", 1840, 1960, 1, 3.6), ("fence", 1940, 2090, -1, 5.0), ("fence", 2262, 2420, -1, 5.5), ("fence", 2330, 2425, 1, 5.5), ("stone_wall", 2752, 2900, -1, 3.2), ("picket_fence", 3440, 3500, 1, 3.4),
            ("picket_fence", 3628, 3660, 1, 3.6), ("picket_fence", 3725, 3860, 1, 3.6), ("stone_wall", 3790, 3850, -1, 3.2), ("picket_fence", 3985, 4070, 1, 3.8), ("stone_wall", 3990, 4075, -1, 3.4), ("picket_fence", 4080, 4150, 1, 3.8), ("fence", 4350, 4450, 1, 8.0), ("fence", 4380, 4450, -1, 9.0)):
        D.along(name, s0, s1, side, e, 0.35, ends="stone_wall_end" if name == "stone_wall" else None, rng=rng, gap=(23, 17) if name == "fence" else None)


def lamps(D, rng):
    """Street lamps: a row down the Run-out, clusters at places, darkness between them."""
    r, w = D.r, D.w; n = 0
    def post(s, side, e=2.95):
        nonlocal n
        for ds in (0, 2.5, -2.5, 5, -5, 8, -8):
            for de in (0, 0.5, 1.1):
                x, z, _ = D.spots(np.array([s + ds]), side, np.array([e + de])); a = np.arctan2(-side * np.interp(s + ds, r.s, r.rx), -side * np.interp(s + ds, r.s, r.rz))
                if D.stand("lamp_post", x, z, a, group="lamp", tall=False, mask=SOLID | BUILD | SHUT | (0 if de else 0), sink=0.05)[0]: n += 1; return True
        return False
    for i, s in enumerate(range(3850, 4452, 40)): post(s, 1 if i % 2 else -1)
    done = [1e9]
    for s, sides in ((66, 1), (80, -1), (424, 1), (452, -1), (1352, 1), (1392, -1), (1500, -1), (1600, 1), (1640, -1), (1740, 1), (1850, -1), (1905, 1), (1935, -1), (2438, -1), (2468, -1), (2700, -1), (2728, -1), (3000, -1), (3075, -1), (3110, -1),
            (3465, 1), (3480, -1), (3640, -1), (3790, 1), (3815, -1), (1120, -1), (765, -1)): post(s, sides)
    for key, off in (("gas", (-24, 0, 24)), ("diner", (-22, 0, 22)), ("farm", (0,)), ("mile_farm", (0,)), ("oaks_a", (0,)), ("oaks_b", (0,)), ("mile_a", (0,))):
        b = D.B.get(key)
        if b:
            s, side = b.get("at", (b["s"], b["side"]))
            for i, q in enumerate(off): post(s + q, side if i % 2 == 0 else -side)
    # strings of bulbs over yards, terraces and the beach
    def bulbs(x, z, yaw): return bool(D.stand("string_lights", np.array([x]), np.array([z]), np.array([yaw]), group="string", mask=SOLID | BUILD | SHUT, sink=0.08, tall=False, even=0.3)[0])
    for key in ("diner", "gas", "farm", "mile_a", "switch_0", "switch_5", "esses_1", "esses_4", "out_0", "out_2", "out_3", "out_6", "out_8"):
        b = D.B.get(key)
        if b:
            for u, v, t in ((0, 4.5, 0), (5, 6.5, 0.2), (-5, 6.5, -0.2), (0, 9, 0)):
                if bulbs(*D.beside_house(b, u, v, t)): break
    p, t, n_, _, _ = place.lot_frame(r); yaw = float(np.arctan2(-t[1], t[0]))
    for u, v, a in ((44, -34, 0.2), (56, -30, 0.2), (68, 6, 1.4), (50, -12, 0.2), (68, -6, 1.5), (-34, 24.5, 0), (-20, 24.8, 0), (-6, 25, 0)): q = p + t * u + n_ * v; bulbs(q[0], q[1], yaw + a)
    def dark():
        L = np.array(D.lamps, float); return ~D.seen(L[:, 0], L[:, 1], L[:, 2], 420, 0.55).any(0) & ~((D.eyes > 4400))
    tried = set()
    for _ in range(24):                                                                      # the longest dark stretch gets one at its far end
        k = np.concatenate([[False], dark(), [False]]); a = np.flatnonzero(k[1:] & ~k[:-1]); b = np.flatnonzero(~k[1:] & k[:-1]); m = [(int(v - u), int(u), int(v)) for u, v in zip(a, b) if u not in tried]
        if not m or max(m)[0] < 3 or len(D.lamps) > 256: break
        l, u, v = max(m); s = float(D.eyes[u] + min(l * 10, 110) * 0.8 + 25); k_ = np.interp(s, r.s, r.kappa)
        if not (post(s, 1 if k_ < 0 else -1) or post(s, -1 if k_ < 0 else 1) or post(s + 18, 1) or post(s + 18, -1)): tried.add(u)
    log(f"lamp posts {n}, dark stations {int(dark().sum())}")


def beach(D, rng):
    """Fires, driftwood, boats on trailers of sand, birds."""
    w = D.w; c = place.coast_points(); m = (c[:, 1] > 470) & (c[:, 1] < 960); c = c[m]; l = np.arange(len(c)); fires = 0
    def shore(z0, d):
        i = int(np.argmin(np.abs(c[:, 1] - z0))); a, b = c[max(i - 3, 0)], c[min(i + 3, len(c) - 1)]; e = (b - a) / np.hypot(*(b - a)); sea = np.array([-abs(e[1]), e[0] * np.sign(e[1])]); return c[i] - sea * d, sea
    for z0, d in ((505, 30), (535, 34), (590, 30), (655, 34), (690, 30), (780, 32), (840, 30)):
        q, sea = shore(z0, d); a = np.arctan2(sea[0], sea[1])
        if D.stand("campfire", q[:1], q[1:], a, group="beach", align=1.0, sink=0.02)[0]:
            fires += 1
            for k in range(3): b = a + 1.2 + k * 1.9; D.stand("driftwood" if k else "log_a", q[:1] + np.sin(b) * 2.6, q[1:] + np.cos(b) * 2.6, b, group="beach", align=1.0, sink=0.05)
            for k in (-1, 1): D.stand("lantern", q[:1] + 5.5 * k * sea[1], q[1:] - 5.5 * k * sea[0], 0.0, group="lantern", sink=0.05)
    i = rng.integers(0, len(c), 90); d = rng.uniform(5, 34, 90); z0 = c[i, 1]; P = np.array([shore(a, b)[0] for a, b in zip(z0, d)]); ok = w.at("sand", P[:, 0], P[:, 1]) > 0.3
    D.stand("driftwood", P[ok, 0], P[ok, 1], rng.uniform(0, 6.28, int(ok.sum())), rng.uniform(0.7, 1.5, int(ok.sum())), 0.04, 1.0, hues(rng, int(ok.sum()), (0.8, 1.0), 0.03), group="beach")
    # a rail by the water with pelicans on its posts
    q = np.array([shore(z, 15)[0] for z in np.arange(600, 648, 2.0)]); k = D.run("fence", q[:, 0], q[:, 1], rng=rng, sink=0.1)
    log(f"beach fires {fires}, rail {k}")


def pelicans(D, rng):
    """They sit on posts of fences near the water."""
    top = D.box["fence"][1][1]; T = [(a[0], a[1], a[2], a[3]) for a in D.T.rows]; done = 0; spots = []
    for name, P, Q, sc in T:
        for k in range(len(name)):
            if name[k] == "fence" and (P[k, 2] > 480 and P[k, 0] < -780): o = rotate(Q[k], np.array([[-D.post_at, D.post_top, 0.0]]))[0]; spots.append(P[k] + o)
    spots = np.array(spots).reshape(-1, 3); i = rng.permutation(len(spots))[:14]; sea = np.arctan2(-0.9, 0.42)
    if len(i): D.add("pelican", spots[i, 0], spots[i, 1] - 0.02, spots[i, 2], turn(1, sea + rng.normal(0, 0.7, len(i))), rng.uniform(0.9, 1.08, len(i)), 0xFFFFFF, "animal")
    log(f"pelicans {len(i)} of {len(spots)} posts")


def far_things(D, rng):
    """Landmarks: mast, turbines, boats, buoys."""
    w = D.w; h = D.h; from scipy.ndimage import maximum_filter
    small = h.reshape(512, 4, 512, 4).max((1, 3)); peak = np.argwhere((small >= maximum_filter(small, 7) - 0.8) & (small > 60)); X = axis(512, HALF); x, z = X[peak[:, 1]], X[peak[:, 0]]; m = (np.maximum(abs(x), abs(z)) < HALF - 60); x, z = x[m], z[m]
    # stand on the true top of each cell
    for _ in range(3):
        u = np.array([(a, b) for a in (-4, 0, 4) for b in (-4, 0, 4)], float); q = np.stack([w.y(x + a, z + b) for a, b in u]); k = q.argmax(0); x, z = x + u[k, 0], z + u[k, 1]
    y = w.y(x, z); s, d, e = w.beside(x, z); u = np.linspace(0, 2 * np.pi, 9)[:8]; var = np.ptp(np.stack([w.y(x + 2.4 * np.cos(a), z + 2.4 * np.sin(a)) for a in u] + [y]), 0); free = np.array([not _hit(D.occ, a, b, 3.2, 3.2, 1.0, 0.0, True, SOLID | BUILD | SHUT) for a, b in zip(x, z)])
    far = np.hypot(x - 280, z + 900); vis = D.seen(x, y + 34, z, 1700)
    # the mast on the ridge over the Cut
    c = vis[:, (D.eyes > 600) & (D.eyes < 1750)].sum(1) * free * (var < 1.1) * (e > 45) * (e < 520)
    if c.max() > 0:
        k = int(np.argmax(c + 0.05 * y * (c > 0))); D.stand("radio_mast", x[k:k + 1], z[k:k + 1], 0.4, group="landmark", sink=0.3, near=20); D.mast = (x[k], z[k]); log(f"  mast at {x[k]:.0f} {z[k]:.0f}, {y[k]:.0f} m high, e {e[k]:.0f}, seen from {int(c[k]) * 10} m")
    # turbines: a loose row on the far ridges
    vis = D.seen(x, y + 70, z, 3400); c = vis.sum(1).astype(float) * free * (var < 1.25) * (e > 780); got = []
    c *= 1 + 0.6 * (vis[:, (D.eyes > 1900) & (D.eyes < 2500)].sum(1) > 8)
    for k in np.argsort(-c, kind="stable"):
        if c[k] < 6 or len(got) >= 9: break
        o = [np.hypot(x[k] - x[j], z[k] - z[j]) for j in got]
        if got and (min(o) < 105 or (len(got) % 3 and min(o) > 420)): continue
        got.append(int(k))
    wind = float(np.arctan2(-place.WIND[0], -place.WIND[1])); out = []
    for k in got:
        a = wind + rng.normal(0, 0.05)
        if not D.stand("turbine", x[k:k + 1], z[k:k + 1], a, group="landmark", sink=float(np.clip(var[k], 0.2, 0.9)), near=60)[0]: continue
        q = mul(turn(1, a), turn(2, 0)); p = rotate(q, np.array([D.hub["turbine"]], float))[0]; yy = float(y[k]) - float(np.clip(var[k], 0.2, 0.9)); D.add("turbine_rotor", x[k] + p[0], yy + p[1], z[k] + p[2], mul(turn(1, a), turn(2, rng.uniform(0, 2.09))), 1.0, 0xFFFFFF, "landmark")
        D.lamp(x[k], yy + 82.2, z[k], reach=10, power=0.7, rgb=0xFF3020, kind=1); out.append(f"{e[k]:.0f}")
    log(f"  turbines {len(out)}, metres from the road: {' '.join(out)}")
    # wind pumps: at the farms
    for key in ("barn", "mile_barn"):
        b = D.B.get(key)
        if not b: continue
        for u, v in [(p * 12, q) for q in (3, 10, -6, 17) for p in (1, -1, 1.5, -1.5)]:
            X_, Z_, _ = D.beside_house(b, u, v); a = wind + 0.2
            if D.stand("windpump", np.array([X_]), np.array([Z_]), a, group="landmark", sink=0.12, mask=SOLID | BUILD | SHUT | CROWN | PATH)[0]:
                p = rotate(turn(1, a), np.array([D.hub["windpump"]], float))[0]; D.add("windpump_rotor", X_ + p[0], float(w.y(np.array([X_]), np.array([Z_]))[0]) - 0.12 + p[1], Z_ + p[2], mul(turn(1, a), turn(2, 0.3)), 1.0, 0xFFFFFF, "landmark"); break
    # the bay: sails that lean with the wind, two boats that work, buoys in a line off the pier
    I = D.old; stacks = np.array([(a, b, c_) for n, cx, cz, hx, _, _, _ in I if n.startswith("seastack") for a, b, c_ in zip(cx, cz, np.broadcast_to(hx, cx.shape))]); sea = lambda x, z: sample(w.sea, x, z); n = 0; placed = []
    for name, x, z, a in (("sail_a", -950, -720, .6), ("sail_b", -1000, -640, .8), ("fishing_boat", -930, -560, 1.2), ("sail_a", -1390, -560, .5), ("sail_b", -1290, -120, .9), ("sail_a", -1520, 90, .7), ("sail_b", -1210, 330, .4), ("sail_a", -1360, 460, 1.0), ("sail_b", -1640, -330, .6), ("sail_a", -1760, 420, .3), ("sail_b", -1470, 720, .8), ("sail_a", -1880, -760, .5), ("sail_b", -1700, 900, .9),
            ("sail_a", -1580, -1010, .4), ("sail_b", -1140, 560, 1.3), ("fishing_boat", -1130, 180, 2.2), ("fishing_boat", -1250, -480, 0.8), ("fishing_boat", -1080, 790, 1.9), ("fishing_boat", -1600, 620, 2.6),
            ("buoy", -1060, 420, 0), ("buoy", -1105, 480, 0), ("buoy", -1140, 650, 0), ("buoy", -1180, 700, 0), ("buoy", -1165, -160, 0), ("buoy", -1230, -300, 0), ("buoy", -1330, 250, 0)):
        while sea(np.array([x]), np.array([z]))[0] > -32 or np.min(np.hypot(stacks[:, 0] - x, stacks[:, 1] - z) - stacks[:, 2]) < 22: x -= 12.0
        sail = name.startswith("sail"); q = mul(turn(1, a + np.pi * (n % 2)), turn(2, -0.10 if sail else 0.02)); D.add(name, x, 0.0, z, q, 1.0, 0xFFFFFF, "boat"); placed.append((x, z)); n += 1
        if name in ("fishing_boat", "buoy") or name == "sail_a": D.light_up(name, x, 0.0, z, q)
    D.boats = np.array(placed)


def animals(D, rng):
    """Cattle and horses on the pastures of the two farms and above the first bends, deer at the edge of the woods, seals by the water."""
    w = D.w; count = {}
    def herd(kinds, s0, s1, side, e0, e1, n, steep=0.36, scale=(0.94, 1.08)):
        s = rng.uniform(s0, s1, 260); e = rng.uniform(e0, e1, 260); x, z, _ = D.spots(s, side, e); g = w.g.normal(x, z, 1.2); vis = D.seen(x, w.y(x, z) + 1.2, z, 220, 0.72).sum(1); ok = (g[:, 1] > math.cos(math.atan(steep))) & (vis >= 5) & (w.beside(x, z)[2] > 6); x, z = x[ok], z[ok]; k = 0; at = []
        for a, b in zip(x, z):
            if k >= n: break
            if at and min(math.hypot(a - p[0], b - p[1]) for p in at) < 3.6: continue
            name = kinds[k % len(kinds)]
            if D.stand(name, a, b, rng.uniform(0, 6.28), rng.uniform(*scale), 0.015, 0.92, int(hues(rng, 1, (0.86, 1.0), 0.03)[0]), group="animal", margin=0.25, tall=True)[0]: at.append((a, b)); k += 1
        count[f"{kinds[0]} {s0}-{s1}"] = k
    herd(("cow_a", "cow_b", "cow_a"), 440, 600, 0 or 1, 7, 45, 5, 0.42); herd(("horse",), 600, 745, 1, 7, 40, 3, 0.42); herd(("cow_a", "cow_b", "cow_a"), 1950, 2110, -1, 8, 60, 5); herd(("cow_b", "cow_a"), 2270, 2420, -1, 8, 60, 4); herd(("horse",), 2330, 2425, 1, 8, 50, 2)
    herd(("deer",), 130, 330, 1, 14, 45, 3, 0.45); herd(("deer",), 1360, 1500, 1, 10, 45, 2, 0.6); herd(("deer",), 2760, 3000, -1, 10, 45, 2, 0.6)
    c = place.coast_points(); c = c[(c[:, 1] > -470) & (c[:, 1] < 480)]; i = rng.integers(0, len(c), 1500); x, z = c[i, 0] + rng.normal(0, 7, 1500), c[i, 1] + rng.normal(0, 7, 1500); d = sample(w.sea, x, z); y = w.y(x, z); g = w.g.normal(x, z, 1.0)
    ok = (d > 0.8) & (d < 12) & (y > 0.25) & (y < 3.5) & (g[:, 1] > 0.94); vis = D.seen(x, y + 0.6, z, 500, 0.5).sum(1); o = np.argsort(-vis[ok], kind="stable"); x, z = x[ok][o], z[ok][o]; at = []
    for a, b in zip(x, z):
        if len(at) >= 12: break
        if at and (min(math.hypot(a - p[0], b - p[1]) for p in at) < 2.6): continue
        if len(at) % 4 and min(math.hypot(a - p[0], b - p[1]) for p in at) > 11: continue
        if D.stand("seal", a, b, np.arctan2(-0.9, 0.4) + rng.normal(0, 0.9), rng.uniform(0.85, 1.15), 0.02, 1.0, int(hues(rng, 1, (0.75, 1.0), 0.02)[0]), group="animal", near=20, tall=False)[0]: at.append((a, b))
    count["seals"] = len(at); log("animals", count)


def groves(D, rng, seen):
    """Pines on ridges, eucalyptus in rows, palms along the last kilometre."""
    w, r = D.w, D.r; N_ = {}
    def row(names, s0, s1, side, e, step, scale=(0.85, 1.15), wob=0.6, **k):
        s = np.arange(s0, s1, step) + rng.normal(0, step * 0.08, len(np.arange(s0, s1, step))); x, z, _ = D.spots(s, side, e + rng.normal(0, wob, len(s))); return D.trees(names, x, z, rng, scale, 0.25, group="row", **k)
    E, P = ["euca_a", "euca_b"], ["pine_a", "pine_b"]; e_, p_ = [0.5, 0.5], [0.6, 0.4]
    # frames: pines at the start, on the cape, over the beach
    for s, side, e in ((2, 1, 15), (14, 1, 19), (30, 1, 16), (44, 1, 21), (56, 1, 15), (24, 1, 28), (-0, -1, 27)): x, z, _ = D.spots(np.array([float(s)]), side, np.array([float(e)])); D.trees(["pine_a"], x, z, rng, (0.9, 1.15), 0.4, group="frame", hide=False)
    N_["euca"] = sum(row(E, a, b, sd, e, st, p=e_, **k) for a, b, sd, e, st, k in ((440, 600, 1, 14, 8, {}), (742, 905, -1, 7, 8, dict(sea=True)), (560, 700, 1, 24, 9, {}), (1905, 2060, 1, 15, 8.5, {}), (1905, 2060, 1, 24, 9, {}), (2060, 2130, 1, 40, 9, {}), (2290, 2440, -1, 24, 8.5, {}), (2330, 2445, 1, 26, 9, {}),
            (3830, 3990, -1, 13, 8.5, {}), (4060, 4160, -1, 20, 8.5, {}), (4175, 4330, -1, 21, 9, {}), (1350, 1420, -1, 9, 8, {}), (2455, 2520, -1, 15, 8.5, {}), (2690, 2760, -1, 22, 9, {})))
    def palms(s0, s1, sd, es, st):
        k = 0
        for s in np.arange(s0, s1, st):
            for ds, e in [(d, e) for e in es for d in (0, 2.5, -2.5)]:
                x, z, _ = D.spots(np.array([s + ds]), sd, np.array([e]))
                if D.trees(["palm_a"], x, z, rng, (0.85, 1.2), 0.9, group="row", sea=True, mind=3.2): k += 1; break
        return k
    N_["palm"] = sum(palms(*a) for a in ((3866, 4458, 1, (4.6, 6.0, 8.0, 11.0), 15), (3873, 4458, -1, (4.6, 6.0, 12.5, 15.0), 15), (4345, 4458, 1, (24, 27), 13), (4345, 4458, -1, (30, 33), 13), (4185, 4335, 1, (17, 20), 13), (1905, 1935, 1, (4.8, 6.5), 10)))
    b = [D.B.get(k) for k in ("gas", "diner", "point")]
    for q in b[:2]:
        if q: X = np.array([D.beside_house(q, u, v)[:2] for u, v in ((-q["hx"] - 4, 3), (q["hx"] + 4, 3), (-q["hx"] - 5, -5), (q["hx"] + 5, -6))]); N_["palm"] += D.trees(["palm_a"], X[:, 0], X[:, 1], rng, (0.8, 1.1), 0.2, group="row", sea=True)
    # shelter behind every house
    k = 0
    for b in D.B.values():
        if b["name"] in ("greenhouse", "gas_station", "diner", "water_tower"): continue
        z0 = -2 * b["hz"]; u = rng.uniform(-b["hx"] - 9, b["hx"] + 9, 14); v = z0 - rng.uniform(4, 16, 14); q = np.array([D.beside_house(b, a, c)[:2] for a, c in zip(u, v)]); k += D.trees(P + E[1:], q[:7, 0], q[:7, 1], rng, (0.7, 1.05), 0.4, group="shelter", p=[0.35, 0.4, 0.25])
    N_["shelter"] = k
    # groves near the road, by hand
    k = 0
    for s, side, e, rx, rz, n in ((470, 1, 40, 30, 18, 14), (690, 1, 34, 26, 16, 16), (800, 1, 40, 34, 18, 20), (900, 1, 38, 24, 16, 14), (1090, 1, 36, 30, 16, 18), (1240, 1, 40, 26, 18, 16), (1370, 1, 38, 26, 16, 16), (1500, 1, 34, 22, 16, 14), (1870, -1, 30, 22, 14, 12), (1980, 1, 55, 34, 20, 18), (2010, -1, 45, 26, 18, 12),
            (2350, 1, 52, 30, 16, 14), (2400, -1, 50, 34, 18, 18), (2480, -1, 40, 26, 16, 16), (2740, -1, 34, 26, 16, 16), (2830, -1, 32, 30, 14, 18), (2920, -1, 36, 30, 16, 18), (3020, -1, 40, 26, 16, 16), (3130, -1, 30, 26, 14, 16), (3230, -1, 32, 26, 14, 14), (3310, -1, 30, 22, 14, 12), (3440, -1, 22, 18, 9, 8), (3520, -1, 34, 24, 14, 14),
            (3660, -1, 30, 22, 14, 14), (3760, -1, 34, 26, 16, 16), (3880, -1, 36, 30, 16, 16), (4000, -1, 40, 32, 18, 16), (4110, -1, 44, 30, 16, 14), (4230, -1, 48, 36, 16, 18), (4380, -1, 44, 30, 14, 12), (3920, 1, 46, 30, 16, 12), (4040, 1, 52, 30, 18, 12), (3990, 1, 90, 34, 24, 14)):
        x, z, yaw = D.spots(np.array([float(s)]), side, np.array([float(e)])); k += D.grove(P, x[0], z[0], rx, rz, n, rng, float(yaw[0]) - np.pi / 2, 5.6, scale=(0.7, 1.15), space=0.45, p=p_)
    N_["groves"] = k
    # groves on the ridges between two hundred metres and a kilometre away: the skyline from the road
    m = 1024; X = axis(m, HALF); a = w.c; big = np.array(Image.fromarray(seen.astype(np.float32)).resize((m, m), Image.BILINEAR)); f = (a["ridge"] > 0.35) & (a["slope"] < 0.62) & (a["edge"] > 95) & (a["edge"] < 990) & (a["coast"] > 90) & (big > 3); far_ = np.array(a["edge"])
    j, i = np.nonzero(f); q = big[j, i] * rng.uniform(0.6, 1.4, len(j)); o = np.argsort(-q, kind="stable"); at = []; k = 0; most = 26
    dist = lambda x, z: min([math.hypot(x - p[0], z - p[1]) for p in at] or [1e9])
    for t in o:
        x, z = X[i[t]], X[j[t]]
        if len(at) >= most: break
        if dist(x, z) < 190: continue
        g = w.g.normal(np.array([x]), np.array([z]), 14.0)[0]; along = np.arctan2(g[0], g[2]); at.append((x, z)); k += D.grove(P, x, z, 34, 13, int(rng.integers(12, 20)), rng, float(along), 5.4, scale=(0.75, 1.25), space=0.4, p=p_, mind=30)
    N_["ridges"] = k; log("trees", N_, f"together {sum(N_.values())}")


def fields(D, rng):
    """Orchard and vineyard rows behind the farms, out of the shrubs that exist."""
    w = D.w; total = 0
    def block(name, s0, s1, side, e0, rows, gap, step, scale, tint=(0.86, 1.0)):
        nonlocal total
        for k in range(rows): s = np.arange(s0, s1, step); x, z, yaw = D.spots(s, side, np.full(len(s), e0 + k * gap)); ok = w.at("slope", x, z) < 0.5; x, z = x[ok], z[ok]; n = len(x); total += int(D.stand(name, x, z, yaw[ok] + rng.normal(0, 0.2, n), rng.uniform(*scale, n), 0.05, 0.2, hues(rng, n, tint, 0.03), SOLID | BUILD | SHUT | PATH | CROWN, SOLID, "field", tall=False).sum()) if n else 0
    block("shrub_toyon", 2130, 2232, 1, 9, 5, 5.2, 5.0, (0.95, 1.2)); block("shrub_coyote", 2336, 2424, 1, 9, 6, 2.6, 1.9, (0.62, 0.78)); block("shrub_coyote", 1950, 2040, -1, 40, 5, 2.6, 1.9, (0.62, 0.78)); block("shrub_toyon", 3870, 3930, 1, 34, 4, 5.4, 5.0, (0.9, 1.15)); log("orchard and vines", total)


MORE = {"ice plant": 2.2, "pampas": 1.2, "ceanothus": 1.5, "manzanita": 1.7, "fern": 1.35, "mossy rock": 1.4, "fallen wood": 1.2, "weeds": 1.35, "litter": 1.8}         # how many places are tried for one wish


def plants(D, rng):
    """Everything small, thickest at the edge of the asphalt: the part of the picture that rushes by."""
    w, r = D.w, D.r; N_ = {}
    def many(key, name, s0, s1, n, size, side=0, lo=0.15, hi=8.0, bend=1.4, **k):
        n = int(n * MORE[key])
        s, e, g = patches(rng, s0, s1, n, size, lo, hi, bend); sd = rng.choice([-1, 1], g.max() + 1)[g] if not side else np.full(len(s), side); ok = (s > 2) & (s < r.n - 4); N_[key] = N_.get(key, 0) + D.scatter(name, s[ok], sd[ok], e[ok], rng, **k)
    A = SOLID | BUILD | SHUT | PATH; flat = dict(mask=SOLID | BUILD | SHUT | FLAT, bit=FLAT, sink=0.0, align=1.0, group="litter", even=0.09)
    # ---- mats of ice plant on the sea side and by the beach, first because they want room
    for s0, s1, side, n, hi in ((2560, 3345, 1, 260, 7), (3380, 3860, 1, 240, 12), (3300, 3860, -1, 50, 6), (3860, 4458, 1, 230, 13), (3860, 4458, -1, 130, 9), (2700, 3300, -1, 40, 5)):
        for k in "ab": many("ice plant", "iceplant_" + k, s0, s1, n // 2 + n // 8, 9, side, 0.45, hi, 1.2, scale=(0.9, 1.7), steep=0.95, **{**flat, "group": "plant", "mask": SOLID | BUILD | SHUT | PATH | FLAT, "sink": 0.03, "even": 0.17})
    # ---- plumes, blue and red-barked bushes
    for s0, s1, side, n, hi in ((1350, 1900, 0, 70, 12), (3300, 3860, 1, 110, 14), (3300, 3860, -1, 40, 10), (3860, 4458, 1, 80, 16), (3860, 4458, -1, 60, 14), (2380, 2520, 1, 24, 10), (2690, 3300, 1, 40, 8), (2690, 3300, -1, 24, 8), (1900, 2380, 0, 30, 14)):
        many("pampas", "pampas", s0, s1, n, 5, side, 3.8, hi, 1.1, scale=(0.65, 1.15), align=0.25, sink=0.09, light=(0.86, 1.0))
    for s0, s1, n in ((60, 420, 22), (430, 900, 44), (900, 1350, 40), (1350, 1900, 70), (2450, 3300, 60), (3300, 3860, 36), (3860, 4400, 24)): many("ceanothus", "ceanothus", s0, s1, n, 4, 0, 3.9, 15, 1.1, scale=(0.6, 1.15), align=0.4, sink=0.09)
    for s0, s1, n in ((430, 900, 60), (900, 1350, 130), (1350, 1900, 50), (2690, 3300, 40)): many("manzanita", "manzanita", s0, s1, n, 4, 0, 3.8, 18, 1.1, scale=(0.6, 1.15), align=0.4, sink=0.09)
    # ---- shade: ferns, moss, fallen wood
    many("fern", "fern", 66, 424, 300, 7, 0, 2.9, 24, 1.2, scale=(0.7, 1.35), where=lambda x, z: D.shade(x, z) > 0.12); many("fern", "fern", 920, 1345, 130, 7, 0, 2.9, 14, 1.2, scale=(0.7, 1.25)); many("fern", "fern", 1350, 1900, 60, 6, 0, 3, 14, 1.2, scale=(0.7, 1.2), where=lambda x, z: D.shade(x, z) > 0.12)
    for s0, s1, n in ((66, 424, 60), (920, 1345, 130), (1350, 1900, 40), (2700, 3050, 30), (2560, 2640, 10)): many("mossy rock", "rock_mossy", s0, s1, n, 3, 0, 3.1, 14, 1.3, scale=(0.5, 1.5), align=0.7, sink=0.12, light=(0.8, 1.0))
    for s0, s1, n in ((66, 424, 22), (430, 900, 12), (920, 1900, 24), (2700, 3300, 14), (3300, 3860, 8)):
        many("fallen wood", "log_a", s0, s1, n, 1, 0, 3.3, 18, 1.0, scale=(0.75, 1.25), align=1.0, sink=0.05, steep=0.6); many("fallen wood", "stump", s0, s1, n // 2 + 2, 1, 0, 3.3, 20, 1.0, scale=(0.7, 1.3), align=0.4, sink=0.08, steep=0.7)
    # ---- the creek: along the deepest line of the canyon
    b = r.bridge; t = np.array([np.sin(b["yaw"]), np.cos(b["yaw"])]); n = np.array([-t[1], t[0]]); o = np.array([b["x"], b["z"]]) + t * 80; v = np.arange(-190, 191, 2.0); u = np.arange(-70, 71, 2.0); U, V = np.meshgrid(u, v); X, Z = o[0] + t[0] * U + n[0] * V, o[1] + t[1] * U + n[1] * V
    H = w.y(X.ravel(), Z.ravel()).reshape(X.shape); k = H.argmin(1); i = rng.integers(0, len(v), 260); x, z = X[i, k[i]] + rng.normal(0, 1.7, 260), Z[i, k[i]] + rng.normal(0, 1.7, 260); N_["reeds"] = D.sow("reeds", x, z, rng, (0.7, 1.3), 0.06, 0.1, near=10)
    # ---- weeds: tufts at the very edge everywhere, more where nobody mows
    for s0, s1, n in ((0, 66, 40), (66, 424, 230), (424, 900, 300), (900, 1350, 290), (1350, 1900, 380), (1900, 2520, 420), (2680, 3300, 330), (3300, 3860, 330), (3860, 4458, 330)):
        for k, part in (("weed_a", 0.55), ("weed_b", 0.45)): many("weeds", k, s0, s1, int(n * part * 1.05), 5, 0, 0.35, 5.5, 2.4, scale=(0.7, 1.45), align=0.6, sink=0.02, light=(0.78, 1.0), warm=0.07, mask=A, group="weed", tall=False)
    # ---- litter: leaves and twigs under the oaks, elsewhere where trees stand
    for name, n in (("leaf_litter", 430), ("branch_litter", 170)): many("litter", name, 62, 424, n, 5, 0, 0.35, 11, 1.6, scale=(0.75, 1.5), light=(0.8, 1.0), warm=0.06, **flat)
    for s0, s1, n in ((424, 900, 130), (900, 1350, 90), (1350, 1900, 150), (1900, 2450, 90), (2690, 3300, 130), (3300, 3860, 90), (3860, 4458, 110)):
        for name, part in (("leaf_litter", 0.6), ("branch_litter", 0.6)): many("litter", name, s0, s1, int(n * part * 2.2), 5, 0, 0.35, 26, 1.2, scale=(0.75, 1.4), light=(0.8, 1.0), warm=0.06, where=lambda x, z: D.shade(x, z) > 0.1, **flat)
    log("plants and litter", N_, f"together {sum(N_.values())}")


def shade(D, x, z):
    """Share of the ground below crowns around a place."""
    o = D.crowns_; return sample(o, x, z)


# ================================================================ numbers
def overlap(a, b):
    """Two boxes (cx, cz, hx, hz, yaw): how deep they are in each other, 0 = apart."""
    best = 1e9; A = [(math.cos(a[4]), -math.sin(a[4])), (math.sin(a[4]), math.cos(a[4]))]; B = [(math.cos(b[4]), -math.sin(b[4])), (math.sin(b[4]), math.cos(b[4]))]
    for ax in A + B:
        ra = a[2] * abs(ax[0] * A[0][0] + ax[1] * A[0][1]) + a[3] * abs(ax[0] * A[1][0] + ax[1] * A[1][1]); rb = b[2] * abs(ax[0] * B[0][0] + ax[1] * B[0][1]) + b[3] * abs(ax[0] * B[1][0] + ax[1] * B[1][1])
        best = min(best, ra + rb - abs((a[0] - b[0]) * ax[0] + (a[1] - b[1]) * ax[1]))
        if best <= 0: return 0.0
    return best


def check(D=None):
    """Measures the finished file, without trusting how it was made."""
    D = D or Dress(); w, r = D.w, D.r; from scipy.spatial import cKDTree
    I, P, yaw, sc, T = D.read("dress.json"); n = I["count"]; names = np.array(I["types"])[T]; L = np.array(I["lamps"], float); q = np.array(I["quat"], float).reshape(n, 4) / 32767; water = np.array([k.startswith(("sail", "fishing", "buoy")) for k in names])
    air = np.array([k.endswith("_rotor") or k == "pelican" for k in names]); land = ~water & ~air; flat = np.array([k.startswith(MATS + WEEDS) for k in names]); tree = np.array([k.startswith(TREES) for k in names]); house = np.isin(names, HOUSES); s, d, e = w.beside(P[:, 0], P[:, 2])
    log("---- numbers"); cnt = dict(zip(I["types"], np.bincount(T).tolist())); log(f"{n} things, {len(L)} lamps, {os.path.getsize(os.path.join(OUT, 'dress.json')) / 1e6:.2f} MB; {json.dumps(cnt)}")
    # distance to the asphalt, by footprint
    edge = np.full(n, 99.0); feet = [None] * n; hang = np.zeros(n); bury = np.zeros(n); g0 = w.y(P[:, 0], P[:, 2])
    for t, name in enumerate(I["types"]):
        m = np.flatnonzero((T == t) & land)
        if not len(m): continue
        cx, cz, hx, hz, disc = D.feet(name, P[m, 0], P[m, 2], yaw[m], sc[m]); hx, hz = np.broadcast_to(hx, cx.shape), np.broadcast_to(hz, cx.shape); lo = 0.0 if name in ("wagon", "van", "pickup") else D.box[name][0][1]; k = np.where(disc, 0.71, 1.0) * (0.35 if name.startswith(("pampas", "ceanothus", "manzanita", "reeds", "shrub", "weed", "fern")) else 1.0); c, sn = np.cos(yaw[m]), np.sin(yaw[m]); up = rotate(q[m], np.tile([0.0, 1, 0], (len(m), 1))); H = []
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                X, Z = cx + a * hx * c + b * hz * sn, cz - a * hx * sn + b * hz * c; edge[m] = np.minimum(edge[m], np.where(disc & (a * b != 0), 99, w.beside(X, Z)[2])); x, z = cx + a * hx * k * c + b * hz * k * sn, cz - a * hx * k * sn + b * hz * k * c; base = P[m, 1] - ((x - P[m, 0]) * up[:, 0] + (z - P[m, 2]) * up[:, 2]) / np.maximum(up[:, 1], 0.2); H.append(base - w.y(x, z))
        H = np.array(H); hang[m] = H.max(0) + lo * sc[m]; bury[m] = -H.min(0)                               # hang > 0: light shows below the lowest part of the model
        for i, a, b, u, v, o in zip(m, cx, cz, hx, hz, disc): feet[i] = (a, b, u * (0.886 if o else 1), v * (0.886 if o else 1), 0.0 if o else yaw[i])
    solid = land & ~flat; log(f"distance to the asphalt: solid things least {edge[solid].min():.2f} m ({names[solid][edge[solid].argmin()]}), below {NEAR}: {int((edge[solid] < NEAR - 0.01).sum())}; litter and weeds least {edge[land & flat].min():.2f}")
    for label, m in (("walls", np.array([k in ("stone_wall", "picket_fence", "fence", "wood_gate") for k in names])), ("trees", tree), ("plants and litter", flat | np.array([k.startswith(PLANTS) for k in names])), ("others", land & ~house & ~tree & ~flat & ~np.array([k.startswith(PLANTS + ("stone_wall", "picket", "fence", "wood_gate")) for k in names]))):
        m = m & land; b = hang[m] > 0.03; log(f"{label:18s} {int(m.sum()):5d}: a corner in the air {int(b.sum())} (worst {hang[m].max():.2f} m, {', '.join(f'{k} {(names[m][b] == k).sum()}' for k in sorted(set(names[m][b]))) or names[m][hang[m].argmax()]}), deepest corner in the ground {bury[m].max():.2f} m ({names[m][bury[m].argmax()]})")
    # overlaps of footprints: with what was there, with each other
    old = [(k, (a, b, u * (0.886 if o else 1), v * (0.886 if o else 1), 0.0 if o else y)) for k, cx, cz, hx, hz, ya, disc in D.old if not k.startswith("pebbles") for a, b, u, v, y, o in zip(cx, cz, np.broadcast_to(hx, cx.shape), np.broadcast_to(hz, cx.shape), ya, disc)]; op = np.array([o[1][:2] for o in old]); big = np.array([math.hypot(o[1][2], o[1][3]) for o in old]); ids = np.flatnonzero(solid); bad = {}; under = 0
    trees_ = [cKDTree(op[m]) for m in (big < 2.5, big >= 2.5)]; sub = [np.flatnonzero(big < 2.5), np.flatnonzero(big >= 2.5)]
    for i in ids:
        rad = math.hypot(feet[i][2], feet[i][3])
        for t, u, more in zip(trees_, sub, (2.5, 12.0)):
            for j in t.query_ball_point(feet[i][:2], rad + more):
                k = overlap(feet[i], old[u[j]][1])
                if k > 0.15 and house[i] and old[u[j]][0].startswith(("shrub", "rock_")) and math.hypot(old[u[j]][1][2], old[u[j]][1][3]) < 2.2: under += 1; continue
                if k > 0.15: key = f"{names[i]} in {old[u[j]][0]}"; bad[key] = max(bad.get(key, 0), round(k, 2))
    log(f"overlaps with the old world deeper than 15 cm: {len(bad)} { {k: float(v) for k, v in list(bad.items())[:12]} }; bushes and low stones hidden under a floor: {under}"); C = np.array([feet[i][:2] for i in ids]); t = cKDTree(C); two = {}; joint = ("stone_wall", "stone_wall_end", "fence", "picket_fence", "wood_gate")
    reach = np.array([math.hypot(feet[i][2], feet[i][3]) for i in ids])
    for a, i in enumerate(ids):
        for b in t.query_ball_point(C[a], reach[a] + (10 if reach[a] > 2 else 2.2)):
            j = ids[b]
            if (reach[b], b) >= (reach[a], a) or (names[i] in joint and names[j] in joint): continue
            k = overlap(feet[i], feet[j])
            if k > 0.15: key = f"{names[i]} in {names[j]}"; two[key] = max(two.get(key, 0), round(k, 2))
    log(f"overlaps with each other deeper than 15 cm: {len(two)} { {k: float(v) for k, v in list(two.items())[:12]} }")
    air_ = []
    for i in np.flatnonzero(house): u, v = D.touch[names[i]].T; c, sn = math.cos(yaw[i]), math.sin(yaw[i]); h = w.y(P[i, 0] + u * c + v * sn, P[i, 2] - u * sn + v * c); hang[i] = np.ptp(h); air_.append(P[i, 1] - 0.6 - h.min())
    log(f"houses, where they touch the ground: lowest point {-max(air_):.2f} m below the surface at worst")
    log(f"houses: {int(house.sum())}, ground varies at most {hang[house].max():.2f} m under them"); m = np.array([k.startswith(("cow", "horse", "deer", "seal")) for k in names]); log(f"animals: steepest ground {math.degrees(math.acos(w.g.normal(P[m, 0], P[m, 2], 1.2)[:, 1].min())):.0f} degrees")
    # cameras and sight lines
    hits = []
    for v in D.info["shots"]:
        f = np.array([v["tx"] - v["x"], v["tz"] - v["z"]]); f /= np.hypot(*f); a = P[land][:, [0, 2]] - [v["x"], v["z"]]; t = a @ f; k = (t > 0) & (t < 25) & (np.abs(a @ [-f[1], f[0]]) < 0.7 * t + 1)
        if k.any(): hits.append((v["name"], names[land][k][:4].tolist()))
    log("in front of the film cameras:", hits or "nothing"); high = land & np.array([D.box[k][1][1] * v > 1.0 for k, v in zip(names, sc)]) & ~np.isin(names, ("lamp_post", "lantern", "fence", "string_lights", "wood_gate", "picket_fence", "mailbox", "mail_row", "stone_wall_end", "telescope")); near_ = np.flatnonzero(high & (e < 40)); block = 0; who = set()
    X, Z = P[near_, 0], P[near_, 2]; half = np.array([0.5 if tree[i] else min(feet[i][2], feet[i][3]) for i in near_])
    for q_ in range(0, r.n - 62, 4):
        a, b = np.array(r.point(float(q_), 0.0))[[0, 2]], np.array(r.point(float(q_ + 60), 0.0))[[0, 2]]; u = b - a; l = np.hypot(*u); u /= l; t = (X - a[0]) * u[0] + (Z - a[1]) * u[1]; o = np.abs(-(X - a[0]) * u[1] + (Z - a[1]) * u[0]); k = (t > 0) & (t < l) & (o < half + 0.4); block += int(k.any()); who |= set(names[near_[k]])
    log(f"stations whose view of the road 60 m ahead is crossed by a tall thing: {block} {who or ''}")
    # rhythm
    h = lambda m: " ".join(f"{v}" for v in np.histogram(s[m & (e < 60) & ~water], np.arange(0, 4501, 100))[0]); log("per 100 m of road, within 60 m: all   ", h(np.ones(n, bool))); log("                               trees ", h(tree)); log("                               houses", h(house)); log("                               walls ", h(np.isin(names, joint)))
    size = np.array([D.box[k][1][1] for k in names]) * sc; far = np.where(house, 700, np.where(tree, 450, np.where(np.isin(names, ("lighthouse", "radio_mast", "turbine", "sail_a", "sail_b", "fishing_boat", "water_tower", "windpump")), 2600, np.where(np.isin(names, joint), 130, np.where(flat, 25, np.where(size > 1.2, 160, 45)))))); vis = D.seen(P[:, 0], P[:, 1] + size * 0.75, P[:, 2], far, 0.6)
    none = ~vis.any(0); print_ = lambda m: f"{100 * (~vis[m].any(0)).mean():.1f} %"; stay = (D.eyes < 2520) | (D.eyes > 2680); log(f"share of the course with nothing new in sight: {100 * none.mean():.1f} %; no house {print_(house)}; no tree {print_(tree)}; no animal, house or landmark {print_(house | m | np.isin(names, ('radio_mast', 'turbine', 'sail_a', 'sail_b', 'fishing_boat', 'windpump')))}")
    v = D.seen(L[:, 0], L[:, 1], L[:, 2], 420, 0.55); none = ~v.any(0); k = np.bincount(L[:, 10].astype(int), minlength=6); log(f"lamps: street {k[0]}, window or porch {k[1]}, string {k[2]}, fire {k[3]}, beacon {k[4]}, flood {k[5]}; none in sight within 420 m on {100 * none.mean():.1f} % of the course, at {D.eyes[none].astype(int).tolist()[:40]}")
    lit = np.min(np.hypot(L[:, None, 0] - D.eye[0], L[:, None, 2] - D.eye[2]), 0) < 28; log(f"road within 28 m of a lamp: {100 * lit.mean():.0f} %"); return cnt


def main():
    if sys.argv[1:2] == ["check"]: return check()
    f = os.path.join(CACHE, "seen.npy"); D = Dress(); log("loaded; still nominal: " + (", ".join(D.missing) or "none") + ("; spectators read" if D.crowd else "; no crowd.json yet, their places are kept free"))
    seen = np.load(f) if os.path.exists(f) else place.seen_from_road(D.w); np.save(f, seen); G = lambda k: np.random.default_rng(7000 + k)
    D.post_at, D.post_top = 1.47, D.box["fence"][1][1] - 0.02
    houses(D, G(1)); yards(D, G(2)); roadside(D, G(3)); beach(D, G(4)); far_things(D, G(5)); lamps(D, G(6)); animals(D, G(7)); fields(D, G(8)); groves(D, G(9), seen); pelicans(D, G(10))
    from scipy.ndimage import gaussian_filter
    D.crowns_ = gaussian_filter((D.occ & CROWN > 0).reshape(N, 4, N, 4).mean((1, 3)), 1.0); D.shade = lambda x, z: shade(D, x, z); plants(D, G(11))
    pack, _ = D.T.pack(); pack["lamps"] = D.lamps
    with open(os.path.join(OUT, "dress.json"), "w") as fo: json.dump(pack, fo, separators=(",", ":"))
    log(f"wrote dress.json: {pack['count']} things, {len(D.lamps)} lamps; lamps from the models themselves: {', '.join(D.own_lamps) or 'none yet'}"); check(D)


if __name__ == "__main__":
    main()
