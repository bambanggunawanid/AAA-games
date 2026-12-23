"""Dry grass and flowers for Duskline -> public/assets/models/grass.glb

Everything is grown from a plant description: ribbons (blades, stems) that follow an integrated centre line, and small
patches (spikelets, petals, leaflets) hung on them.  The same description is tessellated for LOD0 and LOD1 and rasterised
into the card atlas of LOD2, so the three levels agree in outline, colour, wind weights and occlusion.

    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py all              # atlas, build, cards, export
    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py atlas            # blade / petal texture atlas
    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py build [names]    # LOD0 + LOD1 meshes with baked occlusion
    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py cards            # LOD2 cards and their atlas
    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py export           # grass.glb and grass.blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/grass.py shape|look|field ...   # previews in $DK_WORK

Blender axes while modelling: Z up, the prevailing wind bends blades toward +X (also +X in the GLB).
"""
import os, sys, math, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import dk
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from scipy.ndimage import distance_transform_edt
from PIL import Image

TMP = os.path.join(dk.WORK, "grass_parts")
os.makedirs(TMP, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", TMP)
ASSETS = ["grass_tall_a", "grass_tall_b", "grass_short_a", "grass_oat_a", "flower_poppy", "flower_mustard", "flower_lupine", "thistle_dry"]
BUDGET = (420, 120, 16)
UP = np.array([0.0, 0.0, 1.0])

BLADE_A, BLADE_O = os.path.join(TMP, "grass_blades_a.webp"), os.path.join(TMP, "grass_blades_orm.jpg")
CARD_A, CARD_N, CARD_O = (os.path.join(TMP, f) for f in ("grass_cards_a.webp", "grass_cards_n.jpg", "grass_cards_orm.jpg"))


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


# ================================================================ blade atlas
# Rectangles in pixels, origin at the lower left (u right, v up): x0, y0, x1, y1.
# The straw zone is continuous: a blade takes any 20 to 30 px wide window of it, so every blade gets its own fibres and hue,
# and a mip level that blurs past the window only meets a neighbouring straw colour.
A = 1024
ZONE = {
    "straw": (0, 0, 448, 1024),
    "green": (448, 0, 576, 1024),
    "grey": (576, 0, 672, 1024),
    "stem": (672, 0, 768, 1024),                       # four 24 px columns, nodes at different heights
    "husk": (768, 512, 896, 1024),                     # 2 x 2 cells of 64 x 256
    "brome": (768, 0, 896, 512),                       # 2 x 2 cells of 64 x 256
    "poppy": (896, 0, 1024, 128),
    "poppy_leaf": (896, 128, 1024, 256),
    "mustard": (896, 256, 960, 384),
    "mustard_leaf": (960, 256, 1024, 384),
    "lupine": (896, 384, 960, 512),
    "lupine_old": (960, 384, 1024, 512),
    "lupine_leaf": (896, 512, 1024, 640),
    "bract": (896, 640, 1024, 768),
    "thistle_leaf": (896, 768, 1024, 896),
    "pappus": (896, 896, 1024, 1024),
}


def noise(u, v, fu, fv, seed, octaves=3):
    p = np.stack([(u * fu).ravel(), (v * fv).ravel(), np.full(u.size, seed * 3.7)], 1)
    return dk.fbm3(p, octaves, seed=seed).reshape(u.shape)


def ramp3(v, c0, c1, c2, a, b):
    """base -> body between 0 and a, body -> tip from b to 1. colours broadcast on the last axis"""
    k0, k1 = sstep(0.0, 1.0, v / np.maximum(a, 1e-3)), sstep(0.0, 1.0, (v - b) / np.maximum(1 - b, 1e-3))
    return mix(mix(c0, c1, k0[..., None]), c2, k1[..., None])


def paint_fibres(w, h, anchors, seed, contrast=1.0, warp=14, tip_burn=0.35):
    """Straw: hue wanders across the zone, fine fibres run along the blade, blotches and rust specks break it up."""
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, np.arange(w) + 0.5, indexing="ij")
    an = np.array(anchors, float)
    pos = (u + warp * 2.2 * noise(u, v, 0.02, 2.2, seed)) / w * len(an) - 0.5
    i0 = np.clip(np.floor(pos).astype(int), 0, len(an) - 1); i1 = np.clip(i0 + 1, 0, len(an) - 1)
    f = sstep(0.15, 0.85, pos - np.floor(pos))[..., None, None]
    c = an[i0] * (1 - f) + an[i1] * f
    start = 0.46 + 0.26 * noise(u, v * 0, 0.045, 1, seed + 1)          # how far the brown base climbs
    rgb = ramp3(v, c[..., 0, :], c[..., 1, :], c[..., 2, :], np.clip(start, 0.22, 0.75), 0.5 + 0.1 * noise(u, v * 0, 0.06, 1, seed + 2))
    rgb = rgb * mix(0.86, 1.0, sstep(0.15, 0.65, v))[..., None]           # a low sun never reaches the foot of a dense stand
    fib = noise(u, v, 0.42, 1.6, seed + 3, 3) + 0.5 * noise(u, v * 0, 0.9, 1, seed + 4, 2)
    blot = noise(u, v, 0.055, 9.0, seed + 5, 4)
    rgb = rgb * (1 + contrast * (0.20 * fib + 0.17 * blot))[..., None]
    rust = sstep(0.34, 0.52, noise(u, v, 0.16, 22.0, seed + 6, 3)) * sstep(-0.1, 0.25, noise(u, v, 0.02, 3.0, seed + 7, 2))
    rgb = mix(rgb, rgb * np.array([0.72, 0.60, 0.46]), (0.75 * contrast * rust)[..., None])
    grey = sstep(0.12, 0.45, noise(u, v, 0.03, 4.0, seed + 8, 3))[..., None]
    rgb = mix(rgb, rgb.mean(-1, keepdims=True) * np.array([1.06, 1.0, 0.88]), 0.45 * grey)
    burn = sstep(0.90, 1.0, v + 0.05 * noise(u, v * 0, 0.08, 1, seed + 9)) * sstep(0.0, 0.2, noise(u, v * 0, 0.05, 1, seed + 10))
    rgb = mix(rgb, np.array([150, 112, 68.0]), (tip_burn * burn)[..., None])
    return rgb, fib, u, v


def make_atlas():
    t = time.time()
    rgb = np.zeros((A, A, 3)); rough = np.full((A, A), 0.65); trans = np.full((A, A), 0.75)

    def put(zone, c, r, tr):
        x0, y0, x1, y1 = ZONE[zone] if isinstance(zone, str) else zone
        rgb[y0:y1, x0:x1] = c; rough[y0:y1, x0:x1] = r; trans[y0:y1, x0:x1] = tr

    # --- straw, ART_DIRECTION: base 120,92,56  body 196,164,104  tip 220,194,140
    straw = [[(122, 92, 54), (203, 167, 101), (223, 195, 136)], [(120, 92, 56), (196, 164, 104), (220, 194, 140)],
             [(134, 107, 70), (210, 186, 133), (229, 211, 165)], [(112, 84, 50), (184, 148, 93), (208, 178, 125)],
             [(120, 86, 46), (197, 151, 83), (217, 182, 114)], [(126, 98, 62), (203, 174, 118), (224, 202, 152)],
             [(108, 76, 47), (174, 130, 84), (202, 167, 118)], [(140, 116, 82), (214, 195, 148), (231, 217, 178)],
             [(118, 90, 53), (199, 163, 98), (221, 192, 134)]]
    w = ZONE["straw"][2]
    c, fib, u, v = paint_fibres(w, A, straw, 11)
    put("straw", c, 0.68 - 0.10 * fib - 0.06 * v, np.clip(0.70 + 0.16 * v + 0.08 * fib, 0.55, 0.9))
    # --- last green in the lower half, straw above
    green = [[(104, 98, 56), (138, 138, 72), (196, 176, 112)], [(98, 96, 50), (124, 130, 66), (178, 168, 100)],
             [(112, 100, 58), (158, 150, 84), (208, 186, 124)], [(102, 96, 54), (132, 134, 74), (190, 174, 112)]]
    c, fib, u, v = paint_fibres(128, A, green, 31, warp=8)
    put("green", c, 0.62 - 0.08 * fib, np.clip(0.72 + 0.10 * v + 0.06 * fib, 0.55, 0.9))
    # --- last year's thatch: weathered grey brown
    grey = [[(96, 78, 55), (142, 125, 98), (164, 148, 120)], [(88, 70, 48), (132, 110, 80), (158, 136, 104)],
            [(104, 88, 66), (156, 142, 116), (178, 164, 138)]]
    c, fib, u, v = paint_fibres(96, A, grey, 47, contrast=1.25, warp=6)
    put("grey", c, 0.82 - 0.08 * fib, np.clip(0.62 + 0.10 * v, 0.5, 0.8))
    # --- culms: smooth, pale gold, darker joints
    x0, y0, x1, y1 = ZONE["stem"]
    v, u = np.meshgrid((np.arange(A) + 0.5) / A, np.arange(x1 - x0) + 0.5, indexing="ij")
    cols = [[(142, 108, 62), (207, 176, 112), (223, 199, 145)], [(150, 122, 78), (216, 192, 138), (229, 209, 161)],
            [(130, 98, 56), (194, 158, 96), (214, 184, 126)], [(128, 116, 68), (182, 166, 98), (214, 192, 132)]]
    col = (u // 24).astype(int); an = np.array(cols, float)[col]
    c = ramp3(v, an[..., 0, :], an[..., 1, :], an[..., 2, :], np.full(v.shape, 0.42), np.full(v.shape, 0.55)) * mix(0.88, 1.0, sstep(0.15, 0.6, v))[..., None]
    fib = noise(u, v, 0.5, 1.2, 61, 2); blot = noise(u, v, 0.05, 12, 62, 3)
    c = c * (1 + 0.13 * fib + 0.10 * blot)[..., None]
    for k, joints in enumerate([(0.11, 0.29, 0.52), (0.15, 0.36, 0.60), (0.09, 0.25, 0.46), (0.13, 0.33, 0.57)]):
        for j in joints:
            d = (v - j) * A
            m = (col == k) * np.exp(-(d / 5.0) ** 2)
            c = mix(c, np.array([112, 78, 46.0]), (0.75 * m)[..., None])
            sheath = (col == k) * sstep(0, 6, d) * (1 - sstep(30, 95, d))           # leaf sheath just above the joint is paler
            c = c * (1 + 0.07 * sheath)[..., None]
    put("stem", c, 0.50 - 0.06 * fib + 0.10 * (1 - v), np.full(v.shape, 0.62) + 0.08 * v)

    # --- oat spikelets: papery glumes with green-brown nerves, the dark floret showing between them
    def cells(zone, fn):
        x0, y0, x1, y1 = ZONE[zone]
        for k in range(4):
            cx, cy = x0 + 64 * (k % 2), y0 + 256 * (k // 2)
            vv, uu = np.meshgrid((np.arange(256) + 0.5) / 256, (np.arange(64) + 0.5) / 64 * 2 - 1, indexing="ij")
            put((cx, cy, cx + 64, cy + 256), *fn(uu, vv, k))

    def husk(u, v, k):
        half = np.where(v < 0.38, v / 0.38, (1 - v) / 0.62); s = u / np.maximum(half, 0.06)
        pale = np.array([[226, 206, 158], [219, 194, 142], [231, 215, 174], [211, 182, 128]][k], float)
        c = ramp3(v, pale * [0.86, 0.80, 0.70], pale, pale * [1.03, 1.03, 1.03], np.full(v.shape, 0.25), np.full(v.shape, 0.6))
        nerve = np.exp(-(((np.abs(s) * 4.2) % 1.0 - 0.5) / 0.16) ** 2) * (np.abs(s) < 1.05)
        c = mix(c, np.array([176, 142, 90.0]), (0.42 * nerve * (1 - 0.5 * v))[..., None])
        fl = np.exp(-((s + 0.12 * (k - 1.5)) / 0.30) ** 2) * sstep(0.12, 0.3, v) * (1 - sstep(0.55, 0.85, v))
        c = mix(c, np.array([[122, 82, 48], [134, 94, 56], [150, 110, 66], [112, 74, 44]][k], float), (0.62 * fl)[..., None])
        c = c * (1 + 0.10 * noise(u, v, 9, 6, 71 + k))[..., None]
        return c, 0.58 + 0.05 * nerve, np.clip(0.90 - 0.35 * fl - 0.05 * nerve, 0.4, 0.9)

    def brome(u, v, k):
        base = np.array([[214, 184, 130], [202, 166, 114], [220, 196, 148], [192, 152, 112]][k], float)
        c = ramp3(v, base * 0.82, base, np.array([224, 203, 156.0]), np.full(v.shape, 0.2), np.full(v.shape, 0.5))
        ch = np.abs(((v * 9.0 + np.abs(u) * 1.3) % 1.0) - 0.5)                                # overlapping lemmas
        edge = np.exp(-((ch - 0.5) / 0.13) ** 2) * (1 - sstep(0.5, 0.62, v))
        c = mix(c, np.array([146, 106, 86.0]), (0.50 * edge)[..., None])
        streak = np.exp(-(((u * 3.5 + 0.25) % 1.0 - 0.5) / 0.14) ** 2) * (1 - sstep(0.45, 0.6, v))
        c = mix(c, np.array([150, 112, 88.0]), (0.30 * streak)[..., None])
        c = c * (1 + 0.10 * noise(u, v, 8, 8, 81 + k))[..., None]
        return c, np.full(v.shape, 0.62), np.clip(0.88 - 0.12 * edge, 0.5, 0.9)

    cells("husk", husk); cells("brome", brome)

    # --- flowers
    def cell(zone):
        x0, y0, x1, y1 = ZONE[zone]
        v, u = np.meshgrid((np.arange(y1 - y0) + 0.5) / (y1 - y0), (np.arange(x1 - x0) + 0.5) / (x1 - x0) * 2 - 1, indexing="ij")
        return u, v

    u, v = cell("poppy")                                                                      # satin petal, fan-shaped veins
    c = ramp3(v, np.array([228, 104, 30.0]), np.array([240, 148, 32.0]), np.array([240, 182, 62.0]), np.full(v.shape, 0.45), np.full(v.shape, 0.6))
    vein = noise(np.arctan2(u, v + 0.25), v, 26, 1.0, 91, 2)
    put("poppy", c * (1 + 0.13 * vein + 0.05 * noise(u, v, 3, 3, 92))[..., None], 0.48 - 0.1 * vein, np.full(v.shape, 0.88))
    u, v = cell("poppy_leaf")
    c = ramp3(v, np.array([104, 120, 92.0]), np.array([114, 137, 114.0]), np.array([140, 158, 132.0]), np.full(v.shape, 0.3), np.full(v.shape, 0.6))
    put("poppy_leaf", c * (1 + 0.16 * noise(u, v, 7, 3, 93))[..., None], 0.62, 0.68)
    u, v = cell("mustard")
    c = ramp3(v, np.array([206, 170, 44.0]), np.array([234, 200, 48.0]), np.array([238, 214, 78.0]), np.full(v.shape, 0.4), np.full(v.shape, 0.6))
    put("mustard", c * (1 + 0.08 * noise(u, v, 6, 3, 94))[..., None], 0.55, 0.86)
    u, v = cell("mustard_leaf")
    c = ramp3(v, np.array([110, 112, 62.0]), np.array([132, 134, 74.0]), np.array([176, 162, 98.0]), np.full(v.shape, 0.3), np.full(v.shape, 0.6))
    put("mustard_leaf", c * (1 + 0.16 * noise(u, v, 6, 4, 95))[..., None], 0.62, 0.7)
    u, v = cell("lupine")
    c = ramp3(v, np.array([92, 74, 150.0]), np.array([112, 92, 184.0]), np.array([146, 126, 206.0]), np.full(v.shape, 0.35), np.full(v.shape, 0.55))
    spot = np.exp(-(u / 0.35) ** 2 - ((v - 0.62) / 0.16) ** 2)
    put("lupine", mix(c, np.array([214, 200, 222.0]), (0.7 * spot)[..., None]) * (1 + 0.10 * noise(u, v, 5, 4, 96))[..., None], 0.58, 0.82)
    u, v = cell("lupine_old")
    c = ramp3(v, np.array([112, 74, 122.0]), np.array([136, 92, 156.0]), np.array([164, 122, 172.0]), np.full(v.shape, 0.35), np.full(v.shape, 0.55))
    put("lupine_old", c * (1 + 0.12 * noise(u, v, 5, 4, 97))[..., None], 0.62, 0.78)
    u, v = cell("lupine_leaf")
    c = ramp3(v, np.array([100, 116, 84.0]), np.array([118, 134, 100.0]), np.array([146, 156, 124.0]), np.full(v.shape, 0.3), np.full(v.shape, 0.6))
    rib = np.exp(-(u / 0.07) ** 2)
    put("lupine_leaf", (c * (1 + 0.12 * noise(u, v, 5, 5, 98))[..., None]) * (1 + 0.16 * rib)[..., None], 0.60, 0.70)
    u, v = cell("bract")
    c = ramp3(v, np.array([128, 96, 60.0]), np.array([176, 140, 92.0]), np.array([206, 176, 124.0]), np.full(v.shape, 0.35), np.full(v.shape, 0.6))
    put("bract", c * (1 + 0.20 * noise(u, v, 7, 2, 99))[..., None], 0.66, 0.58)
    u, v = cell("thistle_leaf")
    c = ramp3(v, np.array([124, 100, 66.0]), np.array([172, 146, 102.0]), np.array([204, 184, 138.0]), np.full(v.shape, 0.3), np.full(v.shape, 0.6))
    rib = np.exp(-(u / 0.09) ** 2)
    put("thistle_leaf", mix(c * (1 + 0.18 * noise(u, v, 5, 4, 100))[..., None], np.array([216, 198, 154.0]), (0.5 * rib)[..., None]), 0.72, 0.66)
    u, v = cell("pappus")
    c = ramp3(v, np.array([188, 160, 114.0]), np.array([224, 208, 172.0]), np.array([236, 226, 200.0]), np.full(v.shape, 0.3), np.full(v.shape, 0.6))
    put("pappus", c * (1 + 0.12 * noise(u, v, 12, 1.5, 101))[..., None], 0.70, 0.90)

    rgb = np.clip(rgb, 30, 240) / 255
    dk.save_img(BLADE_A, rgb[::-1], 92)
    dk.save_img(BLADE_O, np.stack([np.ones((A, A)), np.clip(rough, 0.35, 0.95), np.clip(trans, 0, 1)], -1)[::-1], 90)
    dk.log(f"atlas {time.time() - t:.1f}s  {os.path.getsize(BLADE_A) // 1024} + {os.path.getsize(BLADE_O) // 1024} KB")


# ================================================================ growing
def rot(v, axis, ang):
    """Rodrigues, vectorised over rows"""
    v = np.asarray(v, float); axis = np.asarray(axis, float); ang = np.asarray(ang, float)[..., None]
    c, s = np.cos(ang), np.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * (np.sum(axis * v, -1, keepdims=True)) * (1 - c)


def dirv(az, tilt):
    """unit vector tilted `tilt` radians away from straight up toward azimuth az"""
    return np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])


class Ribbon:
    """A tapered strip along a centre line. t runs 0 at the root to 1 at the tip in M steps."""
    M = 48
    rings0 = None                                           # fixed section indices for LOD0, else chosen by rings()

    def __init__(s, P, S, w):
        s.P, s.S, s.w = P, S, w
        s.T = unit(np.gradient(P, axis=0))
        s.len = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    def at(s, t):
        x = np.clip(t, 0, 1) * (len(s.P) - 1); i = min(int(x), len(s.P) - 2); f = x - i
        return mix(s.P[i], s.P[i + 1], f), unit(mix(s.T[i], s.T[i + 1], f)), unit(mix(s.S[i], s.S[i + 1], f))


def centre_line(rng, p0, az, lean, L, wind=0.25, droop=0.5, nod=0.0, nod_at=0.7, wobble=0.25, kink=None, M=Ribbon.M):
    """Grows from p0, `lean` degrees off vertical toward azimuth az.  droop/nod/wind are the turning (radians) that gravity,
    the hanging head and the wind add over the length.  kink = (t, degrees) snaps the blade."""
    d = dirv(az, math.radians(lean)); p = np.array(p0, float); P = [p]
    ph = rng.uniform(0, 6.28, 4); ds = L / M
    for i in range(M):
        t = (i + 0.5) / M
        g = droop * 2 * t + nod * (max(0.0, t - nod_at) * 2 / (1 - nod_at) ** 2 if t > nod_at else 0.0)
        a = np.array([wind * 2 * t, 0, -g])
        a += wobble * np.array([math.sin(4.1 * t + ph[0]) + 0.6 * math.sin(9.3 * t + ph[1]), math.sin(4.7 * t + ph[2]) + 0.6 * math.sin(8.1 * t + ph[3]), 0])
        a -= d * a.dot(d)
        d = unit(d + a / M)
        if kink and i == int(kink[0] * M):
            h = np.array([d[0], d[1], 0]) + 0.2 * dirv(rng.uniform(0, 6.28), math.pi / 2)
            ax = unit(np.cross(unit(h), UP))
            d = unit(rot(d, ax, -math.radians(kink[1])))
        p = p + d * ds
        P.append(p)
    return np.array(P)


def frame(P, az, twist=0.0, turn=0.0):
    """Across-the-blade vector along the line: starts at right angles to the lean so the face looks up as the blade arches,
    is carried along without spinning, then twists by `twist` radians toward the tip."""
    T = unit(np.gradient(P, axis=0))
    s = np.array([-math.sin(az), math.cos(az), 0.0]); s = unit(s - T[0] * s.dot(T[0]))
    s = rot(s, T[0], turn); S = [s]
    for i in range(1, len(P)):
        s = S[-1]; s = unit(s - T[i] * s.dot(T[i])); S.append(s)
    return rot(np.array(S), T, twist * np.linspace(0, 1, len(P)) ** 1.3)


def rings(P, S, n):
    """n + 1 sample indices that follow the bend and the twist best (greedy Douglas-Peucker)."""
    idx = [0, len(P) - 1]
    while len(idx) < n + 1:
        best, bi = -1, None
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a < 4:
                continue
            k = np.arange(a + 2, b - 1); f = ((k - a) / (b - a))[:, None]
            dev = np.linalg.norm(P[k] - mix(P[a], P[b], f), axis=1) + 0.012 * np.arccos(np.clip((S[k] * S[a]).sum(1), -1, 1)) \
                + 0.004 * np.minimum(k - a, b - k) / len(P) * 4
            j = int(np.argmax(dev))
            if dev[j] > best:
                best, bi = dev[j], int(k[j])
        if bi is None:
            break
        idx = sorted(idx + [bi])
    return idx


UPMIX = 0.35            # exported normal = blade normal + UPMIX * up.  The renderer turns it round on back faces and adds more up itself.


class Tuft:
    """Collects ribbons and patches, then tessellates them per level of detail."""

    def __init__(s, name, seed):
        s.name = name; s.rng = np.random.default_rng(seed); s.items = []; s.group = 0; s.upmix = UPMIX

    # ---- description
    def new_group(s):
        s.group += 1
        return s.group

    def ribbon(s, P, S, w, zone, px=24, v=(0.0, 1.0), fold=0.0, segs=(3, 2), widen=1.8, lod1=True, bulge=25, col=None,
               flex=1.0, R=None, G=None, tip=True, rnd=None):
        """w: half widths along the line.  fold: degrees each half is raised (gives real 3-vertex sections in LOD0).
        bulge: degrees the edge normals lean outward, rounds the shading of a flat strip."""
        rb = Ribbon(P, S, np.asarray(w, float)); rng = s.rng
        x0, y0, x1, y1 = ZONE[zone]
        if zone == "stem":
            uc = x0 + 24 * int(rng.integers(0, 4) if col is None else col) + 12
        else:
            uc = rng.uniform(x0 + px / 2 + 3, x1 - px / 2 - 3) if col is None else x0 + px / 2 + 3 + col * (x1 - x0 - px - 6)
        t = np.linspace(0, 1, len(P)); arc = t * rb.len
        rb.R = t ** 2 if R is None else np.asarray(R, float)
        rb.G = np.clip(arc / 0.95, 0, 1) ** 1.6 * flex if G is None else np.clip(np.asarray(G, float), 0, 1)
        rb.kind = "ribbon"; rb.uv = (uc, px, y0 + 2 + v[0] * (y1 - y0 - 4), y0 + 2 + v[1] * (y1 - y0 - 4))
        rb.grow = zone in ("straw", "green", "grey", "stem")               # only straw makes up for the blades LOD1 leaves out
        rb.fold, rb.segs, rb.widen, rb.lod1, rb.bulge, rb.tip = math.radians(fold), segs, widen, lod1, math.radians(bulge), tip
        rb.rnd = rng.uniform() if rnd is None else rnd; rb.group = s.group
        s.items.append(rb)
        return rb

    def patch(s, V, F, UV, R, G, rnd, lods=(0,), soft=None):
        """Small free-form piece.  UV in atlas pixels.  Vertex normals are averaged from the faces unless `soft` is given."""
        it = type("Patch", (), {})()
        it.kind = "patch"; it.V = np.asarray(V, float); it.F = [tuple(f) for f in F]; it.UV = np.asarray(UV, float)
        it.R = np.broadcast_to(np.asarray(R, float), (len(it.V),)); it.G = np.broadcast_to(np.asarray(G, float), (len(it.V),))
        it.rnd = rnd; it.lods = lods; it.soft = None if soft is None else np.asarray(soft, float); it.group = s.group
        s.items.append(it)
        return it

    # ---- tessellation
    def mesh(s, lod, widen=1.0):
        V, F, UV, N, C, GR = [], [], [], [], [], []
        n0 = 0
        for it in s.items:
            if it.kind == "ribbon":
                if lod == 1 and not it.lod1:
                    continue
                v, f, uv, n, r, g = s._ribbon(it, lod, widen)
            else:
                if lod not in it.lods:
                    continue
                v, f, uv, n, r, g = s._patch(it, lod)
            V.append(v); UV.append(uv); N.append(n); F += [tuple(k + n0 for k in q) for q in f]
            C.append(np.stack([r, g, np.ones(len(v)), np.full(len(v), it.rnd)], 1)); GR.append(np.full(len(v), it.group))
            n0 += len(v)
        return dict(V=np.concatenate(V), F=np.array(F, int), UV=np.concatenate(UV) / A, N=np.concatenate(N), C=np.concatenate(C), GR=np.concatenate(GR))

    def _ribbon(s, it, lod, widen):
        n = it.segs[lod]; k = it.widen * (widen if it.grow else 1.0) if lod else widen
        idx = it.rings0 if lod == 0 and it.rings0 else rings(it.P, it.S, n); M = len(it.P) - 1
        uc, px, v0, v1 = it.uv; wmax = max(it.w.max(), 1e-6)
        folded = it.fold > 0 and lod == 0
        V, UV, N, R, G, F = [], [], [], [], [], []; prev = None
        for j, i in enumerate(idx):
            c, S, T = it.P[i], it.S[i], it.T[i]; w = it.w[i] * k; nb = np.cross(T, S); nb = nb if nb[2] >= 0 else -nb
            vv = mix(v0, v1, i / M); hw = px / 2 * it.w[i] / wmax
            last = j == len(idx) - 1 and it.tip
            b = it.bulge
            nl, nr = nb * math.cos(b) - S * math.sin(b), nb * math.cos(b) + S * math.sin(b)
            if last:
                pts = [(c, (uc, vv), nb)]
            elif folded:
                e = nb * w * math.sin(it.fold); q = S * w * math.cos(it.fold)
                fl = nb * math.cos(it.fold) + S * math.sin(it.fold); fr = nb * math.cos(it.fold) - S * math.sin(it.fold)
                pts = [(c - q + e, (uc - hw, vv), fl), (c, (uc, vv), nb), (c + q + e, (uc + hw, vv), fr)]
            else:
                pts = [(c - S * w, (uc - hw, vv), nl), (c + S * w, (uc + hw, vv), nr)]
            a = len(V)
            for p, q, m in pts:
                V.append(p); UV.append(q); N.append(m); R.append(it.R[i]); G.append(it.G[i])
            cur = list(range(a, a + len(pts)))
            if prev is not None:
                if len(cur) == 1:
                    F += [(x, y, cur[0]) for x, y in zip(prev[:-1], prev[1:])]
                else:
                    for x, y, z, u in zip(prev[:-1], prev[1:], cur[1:], cur[:-1]):
                        F += [(x, y, z), (x, z, u)]
            prev = cur
        V, N = np.array(V), np.array(N)
        N = unit(unit(N) + UP * s.upmix)
        return V, wind(V, N, F), np.array(UV), N, np.array(R), np.array(G)

    def _patch(s, it, lod):
        V = it.V; F = it.F
        if it.soft is None:
            N = np.zeros_like(V)
            for f in F:
                n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); n = n if n[2] >= 0 else -n
                n = n / max(np.linalg.norm(n), 1e-12)
                for k in f:
                    N[k] += n
        else:
            N = it.soft.copy()
        N = unit(unit(N) + UP * s.upmix)
        return V, wind(V, N, F), it.UV, N, it.R, it.G


def wind(V, N, F):
    """Order each triangle so its front side is the side its vertex normals look to."""
    out = []
    for f in F:
        g = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        out.append(tuple(f) if g.dot(N[list(f)].sum(0)) >= 0 else (f[0], f[2], f[1]))
    return out


# ================================================================ plant parts
def taper(kind="leaf"):
    t = np.linspace(0, 1, Ribbon.M + 1)
    if kind == "leaf":
        return (0.72 + 0.28 * sstep(0, 0.22, t)) * (1 - t ** 2.2) ** 0.85
    if kind == "needle":                                    # inrolled dry leaf
        return (0.85 + 0.15 * sstep(0, 0.2, t)) * (1 - t ** 1.5) ** 0.8
    if kind == "stem":
        return 1.0 - 0.5 * t
    if kind == "flat":                                      # broken, blunt
        return (0.8 + 0.2 * sstep(0, 0.2, t)) * (1 - 0.55 * t ** 3)
    raise KeyError(kind)


def crowns(rng, n, radius):
    """Plant centres inside the tuft, kept apart so the base fills the disc instead of a point."""
    pts = []
    while len(pts) < n:
        r, a = radius * math.sqrt(rng.uniform()), rng.uniform(0, 6.283)
        p = np.array([r * math.cos(a), r * math.sin(a)])
        if all(np.linalg.norm(p - q) > radius * 0.62 for q in pts) or rng.uniform() < 0.02:
            pts.append(p)
    return pts


def root(rng, crown, spread=0.035):
    p = crown + rng.normal(0, spread, 2)
    r = np.linalg.norm(p)
    if r > 0.27:
        p *= 0.27 / r
    return np.array([p[0], p[1], -0.025])


def out_az(rng, p, spread=1.0):
    """azimuth pointing away from the tuft centre, scattered"""
    return math.atan2(p[1], p[0]) + rng.normal(0, spread)


def keep_above(P, z=0.012):
    """Flattened blades rest on the soil instead of sinking into it."""
    P[4:, 2] = np.maximum(P[4:, 2], z)
    return P


def leaf(T, crown, L, W, zone="straw", lean=(8, 35), droop=(0.6, 1.8), twist=2.0, fold=0, segs=(3, 2), kink=None, wind_=0.3, kind="leaf",
         lod1=True, widen=1.9, spread=0.04, px=24, nod=0.0, wobble=0.35, flex=1.0, v=(0, 1)):
    """A blade that starts at the ground."""
    rng = T.rng; p = root(rng, crown, spread); az = out_az(rng, p, 1.1)
    P = keep_above(centre_line(rng, p, az, rng.uniform(*lean), L, wind=wind_ * rng.uniform(0.6, 1.4), droop=rng.uniform(*droop), nod=nod, wobble=wobble, kink=kink))
    S = frame(P, az, twist * rng.uniform(-1, 1), rng.uniform(-0.5, 0.5))
    return T.ribbon(P, S, taper(kind) * W / 2, zone, px=px, fold=fold, segs=segs, lod1=lod1, widen=widen, flex=flex, v=v)


def joint_leaf(T, st, t, L, W, zone="straw", lean=(25, 60), droop=(1.2, 2.8), twist=3.0, fold=0, segs=(3, 2), lod1=False, widen=1.9, kink=None, px=24, kind="leaf"):
    """A blade that leaves a culm at a joint, arches over and hangs twisted: what fills the middle height of real wild oat."""
    rng = T.rng; a, tan, side = st.at(t); az = rng.uniform(0, 6.283)
    P = keep_above(centre_line(rng, a, az, rng.uniform(*lean), L, wind=0.5 * rng.uniform(0.6, 1.4), droop=rng.uniform(*droop), wobble=0.5, kink=kink))
    S = frame(P, az, twist * rng.uniform(-1, 1), rng.uniform(-0.4, 0.4))
    r0, g0 = weights(st, t); q = np.linspace(0, 1, len(P)) ** 2
    return T.ribbon(P, S, taper(kind) * W / 2, zone, px=px, fold=fold, segs=segs, lod1=lod1, widen=widen, v=(0.25, 1.0), R=r0 + (1 - r0) * q, G=g0 + 0.25 * L * q)


def strand(T, L, W, zone="straw", lean=(1, 17), lod1=False, widen=2.0, radius=0.27, wind_=0.35, px=18, segs=(1, 1), on=None, t=0.0):
    """Fine straight needle (one triangle, or a few when bent): the stuff between the modelled blades that makes the mass.
    With `on` it leaves that culm at t, like the upper leaves of wild oat do."""
    rng = T.rng
    if on is None:
        r, a = radius * math.sqrt(rng.uniform()), rng.uniform(0, 6.283); p = np.array([r * math.cos(a), r * math.sin(a), -0.025]); az = out_az(rng, p, 1.4); kw = {}
        P = centre_line(rng, p, az, rng.uniform(*lean), L, wind=wind_ * rng.uniform(0.3, 1.5), droop=0.2, wobble=0.3)
    else:
        p, tan, side = on.at(t); az = rng.uniform(0, 6.283); r0, g0 = weights(on, t); q = np.linspace(0, 1, Ribbon.M + 1) ** 2; kw = dict(R=r0 + (1 - r0) * q, G=g0 + 0.25 * L * q, v=(0.2, 1.0))
        P = keep_above(centre_line(rng, p, az, rng.uniform(*lean), L, wind=0.6 * rng.uniform(0.4, 1.4), droop=0.5, wobble=0.3))
    S = frame(P, az, 0, rng.uniform(0, 3.14))
    return T.ribbon(P, S, taper("needle") * W / 2, zone, px=px, segs=segs, lod1=lod1, widen=widen, bulge=40, **kw)


def litter(T, n, L=(0.07, 0.20), W=(0.0055, 0.0085), lod1=0):
    """Dead needles lying every way around the roots, one triangle each: closes the foot of the tuft."""
    rng = T.rng
    for i in range(n):
        T.new_group(); r, a = 0.26 * math.sqrt(rng.uniform()), rng.uniform(0, 6.283); p = np.array([r * math.cos(a), r * math.sin(a), rng.uniform(-0.02, 0.03)]); az = rng.uniform(0, 6.283)
        P = keep_above(centre_line(rng, p, az, rng.uniform(42, 86), rng.uniform(*L), wind=0.1, droop=0.3, wobble=0.3))
        T.ribbon(P, frame(P, az, 0, rng.uniform(-0.8, 0.8)), taper("needle") * rng.uniform(*W) / 2, "grey" if rng.uniform() < 0.72 else "straw", px=22, segs=(1, 1), lod1=i < lod1, widen=1.9, bulge=35, v=(0.1, 0.9))


def culm(T, crown, L, W=0.0042, lean=(3, 13), droop=0.15, nod=0.9, nod_at=0.55, wind_=0.35, segs=(4, 2), widen=1.6, lod1=True, col=None, wobble=0.14, spread=0.03, az=None):
    rng = T.rng; p = root(rng, crown, spread); az = out_az(rng, p, 0.9) if az is None else az
    P = centre_line(rng, p, az, rng.uniform(*lean), L, wind=wind_ * rng.uniform(0.6, 1.4), droop=droop, nod=nod, nod_at=nod_at, wobble=wobble)
    S = frame(P, az, rng.uniform(0.8, 1.9) * rng.choice([-1, 1]), rng.uniform(0, 3.14))
    return T.ribbon(P, S, taper("stem") * W / 2, "stem", px=16, segs=segs, lod1=lod1, widen=widen, bulge=50, col=col)


def weights(st, t):
    """flutter and bend of a stem at t, so whatever hangs there moves with it"""
    x = np.linspace(0, 1, len(st.R))
    return float(np.interp(t, x, st.R)), float(np.interp(t, x, st.G))


def cell_uv(zone, k, st):
    """st: (u -1..1, v 0..1) inside cell k of a 2 x 2 zone, to atlas pixels"""
    x0, y0, _, _ = ZONE[zone]; cx, cy = x0 + 64 * (k % 2), y0 + 256 * (k // 2)
    st = np.asarray(st, float)
    return np.stack([cx + 32 + st[:, 0] * 29, cy + 4 + st[:, 1] * 248], 1)


def zone_uv(zone, st):
    """st: (u -1..1, v 0..1) inside a whole zone, 3 px inset"""
    x0, y0, x1, y1 = ZONE[zone]; st = np.asarray(st, float)
    return np.stack([(x0 + x1) / 2 + st[:, 0] * ((x1 - x0) / 2 - 3), y0 + 3 + st[:, 1] * (y1 - y0 - 6)], 1)


def lift(n):
    n = np.array(n, float)
    return np.where(n[..., 2:3] >= 0, n, -n)


def hang(rng, az, out, wind_=0.12, jitter=0.10):
    """direction of a hanging spikelet: down, swung `out` radians toward az, a little downwind"""
    d = np.array([math.sin(out) * math.cos(az), math.sin(out) * math.sin(az), -math.cos(out)]) + np.array([wind_, 0, 0]) + rng.normal(0, jitter, 3)
    return unit(d)


def basis(h, roll):
    s = unit(np.cross(h, dirv(roll, math.pi / 2) if abs(h[2]) > 0.3 else UP * math.cos(roll) + unit(np.cross(h, UP)) * math.sin(roll)))
    return s, np.cross(s, h)


STEM_UV = [(ZONE["stem"][0] + 8, 900), (ZONE["stem"][0] + 14, 900)]


def spikelet_oat(T, stem, t, az, reach, l, w, lods=(0,), scale1=1.5, rise=0.35):
    """Slender wild oat: a hair of pedicel and a folded kite of two papery glumes. 3 triangles."""
    rng = T.rng; a, tan, side = stem.at(t); r0, g0 = weights(stem, t)
    e = a + dirv(az, math.pi / 2 - rise) * reach + tan * reach * 0.4
    h = hang(rng, az, rng.uniform(0.1, 0.6)); s, n = basis(h, rng.uniform(0, 6.28)); fold = rng.uniform(0.35, 0.7)
    k = int(rng.integers(0, 4)); rnd = rng.uniform()
    for lod in lods:
        m = scale1 if lod else 1.0; L, W = l * m, w * m; q = r0 + (1 - r0) * np.array([0.15, 0.4, 0.4, 0.6])
        V = [e, e + h * 0.38 * L - s * W / 2 - n * W / 2 * fold, e + h * 0.38 * L + s * W / 2 - n * W / 2 * fold, e + h * L]
        uv = list(cell_uv("husk", k, [(0, 0), (-1, 0.38), (1, 0.38), (0, 1)])); F = [(0, 1, 3), (0, 3, 2)]
        soft = [n, n * 0.8 - s * 0.6, n * 0.8 + s * 0.6, n]; R = list(q)
        if lod == 0:                                                     # pedicel: one sliver from the stem
            d = side * 0.0012; V += [a - d, a + d]; uv += STEM_UV; F.append((4, 5, 0)); soft += [n, n]; R += [r0, r0]
        T.patch(V, F, uv, R, g0, rnd, lods=(lod,), soft=lift(soft))


def spikelet_big(T, stem, t, az, reach, l, w, lods=(0,), scale1=1.55, rise=0.5):
    """Common wild oat seen close: arched pedicel, two glumes spread like an open beak, one bent awn. 8 triangles."""
    rng = T.rng; a, tan, side = stem.at(t); r0, g0 = weights(stem, t); o = dirv(az, math.pi / 2)
    e = a + o * reach + tan * reach * 0.35 + UP * reach * 0.1; mid = a + o * reach * 0.55 + tan * reach * 0.55 + UP * reach * 0.35
    h = hang(rng, az, rng.uniform(0.0, 0.45)); s, n = basis(h, rng.uniform(0, 6.28)); fold = rng.uniform(0.3, 0.6); gape = rng.uniform(0.32, 0.62)
    k = int(rng.integers(0, 4)); rnd = rng.uniform(); j = rng.uniform(0.9, 1.1, 2)
    for lod in lods:
        m = scale1 if lod else 1.0; L, W = l * m, w * m
        V = [e, e + h * 0.36 * L - s * W * 0.5 - n * W * 0.5 * fold, e + h * 0.36 * L + s * W * 0.5 - n * W * 0.5 * fold]
        st = [(0, 0), (-1, 0.36), (1, 0.36)]; soft = [n, n * 0.75 - s * 0.66, n * 0.75 + s * 0.66]; R = [0.15, 0.35, 0.35]
        if lod == 0:
            V += [e + h * L * j[0] - s * W * gape - n * W * 0.25, e + h * 0.55 * L + n * W * 0.12, e + h * L * j[1] + s * W * gape - n * W * 0.25]
            st += [(-0.32, 0.97), (0, 0.60), (0.32, 0.97)]; F = [(0, 1, 3), (0, 3, 4), (0, 4, 5), (0, 5, 2)]
            soft += [n * 0.8 - s * 0.6, n, n * 0.8 + s * 0.6]; R += [0.6, 0.4, 0.6]
            uv = list(cell_uv("husk", k, st)); d = side * 0.0013; b = len(V)
            V += [a - d, a + d, mid - UP * 0.0009, mid + UP * 0.0009]; uv += STEM_UV + STEM_UV; F += [(b, b + 1, b + 3), (b, b + 3, b + 2), (b + 2, b + 3, 0)]
            soft += [n, n, UP, UP]; R += [0, 0, 0.08, 0.08]; b = len(V)
            aw = unit(h + s * rng.uniform(-0.7, 0.7) + n * rng.uniform(-0.4, 0.4))
            V += [e + h * 0.5 * L - s * 0.0009, e + h * 0.5 * L + s * 0.0009, e + h * 0.62 * L + aw * L * 0.85]
            uv += [(ZONE["grey"][0] + 20, 500), (ZONE["grey"][0] + 26, 500), (ZONE["grey"][0] + 23, 700)]; F.append((b, b + 1, b + 2)); soft += [n] * 3; R += [0.4, 0.4, 0.8]
        else:
            V.append(e + h * L); st.append((0, 0.97)); F = [(0, 1, 3), (0, 3, 2)]; soft.append(n); R.append(0.6); uv = cell_uv("husk", k, st)
        T.patch(V, F, uv, r0 + (1 - r0) * np.array(R), g0, rnd, lods=(lod,), soft=lift(soft))


def spikelet_brome(T, stem, t, az, reach, l, w, lods=(0,), scale1=1.15, out=(0.1, 0.5), needles=5, spread=0.17):
    """Ripgut brome: a hanging brush of long awned needles that share one base edge. needles + 1 triangles."""
    rng = T.rng; a, tan, side = stem.at(t); r0, g0 = weights(stem, t)
    e = a + dirv(az, math.pi / 2 - 0.2) * reach + tan * reach * 0.7
    h = unit(hang(rng, az, rng.uniform(*out)) + tan * 0.45); s, n = basis(h, rng.uniform(0, 6.28)); k = int(rng.integers(0, 4)); rnd = rng.uniform()
    for lod in lods:
        m = needles if lod == 0 else 2; W = w * (1 if lod == 0 else 2.1); L = l * (1 if lod == 0 else scale1)
        V = [e - s * W / 2, e + s * W / 2]; st = [(-0.8, 0.0), (0.8, 0.0)]; soft = [n - s * 0.5, n + s * 0.5]; R = [0.1, 0.1]; F = []
        for j in range(m):
            u = (j + 0.5) / m * 2 - 1; d = h + s * u * spread * rng.uniform(0.7, 1.2) + n * rng.normal(0, spread * 0.75)
            V.append(e + d * L * rng.uniform(0.80, 1.08)); st.append((u * 0.8, 1.0)); soft.append(n + s * u * 0.8); R.append(rng.uniform(0.5, 0.8)); F.append((0, 1, 2 + j))
        uv = list(cell_uv("brome", k, st))
        if lod == 0 and reach > 0.004:
            d = side * 0.0012; b = len(V); V += [a - d, a + d, e + h * L * 0.03]; uv += STEM_UV + [STEM_UV[0]]; F.append((b, b + 1, b + 2)); soft += [n, n, n]; R += [0, 0, 0.1]
        T.patch(V, F, uv, r0 + (1 - r0) * np.array(R), g0, rnd, lods=(lod,), soft=lift(soft))


def panicle(T, st, n, spike, t0=0.66, reach=(0.02, 0.055), every=2, lod1=True, **kw):
    """Spikelets around the top of a culm, longest branches lowest, a last one on the very tip."""
    rng = T.rng; az = rng.uniform(0, 6.28)
    for j in range(n):
        f = (j + rng.uniform(0.15, 0.85)) / n if j < n - 1 else 1.0
        az += 2.4 + rng.normal(0, 0.45)
        spike(T, st, t0 + (1 - t0) * f, az, mix(reach[1], reach[0], f) * rng.uniform(0.75, 1.25) * (0.35 if f == 1 else 1), lods=(0, 1) if lod1 and j % every == 0 else (0,), **kw)


# ================================================================ the assets
def pick(rng, green=0.06, grey=0.10):
    return rng.choice(["straw", "green", "grey"], p=[1 - green - grey, green, grey])


def grass_tall_a(T):
    """Slender wild oat, 0.55 to 0.95 m: fine culms with drooping spikelets over a mass of dry leaves."""
    rng = T.rng; cr = crowns(rng, 6, 0.21)
    spike = lambda T, s, t, az, reach, lods: spikelet_oat(T, s, t, az, reach, rng.uniform(0.026, 0.035), rng.uniform(0.0110, 0.0150), lods)
    for i in range(8):                                                                     # culms that carry a panicle
        T.new_group()
        c = culm(T, cr[i % 6], [0.96, 0.84, 0.73, 0.91, 0.66, 0.80, 0.88, 0.69][i], W=0.0046, nod=rng.uniform(0.6, 1.5), nod_at=0.5, segs=(4, 2), lod1=i != 5)
        panicle(T, c, 5 if i % 2 else 6, spike, t0=0.64, every=2, lod1=i != 5)
        if i % 4 != 3:                                                                     # and blades at their joints
            joint_leaf(T, c, rng.uniform(0.16, 0.50), rng.uniform(0.20, 0.34), rng.uniform(0.0070, 0.0100), pick(rng, 0.25, 0), segs=(4, 2), lod1=i % 4 == 0)
        for k in range(3):
            strand(T, rng.uniform(0.20, 0.38), rng.uniform(0.0056, 0.0085), pick(rng, 0.15, 0.05), lean=(10, 42), on=c, t=0.20 + 0.16 * k + rng.uniform(-0.05, 0.05), lod1=k < 2 and i != 5)
    for i in range(12):                                                                    # leaves from the ground
        T.new_group()
        leaf(T, cr[i % 6], rng.uniform(0.40, 0.76), rng.uniform(0.0070, 0.0105), pick(rng, 0.2, 0.05), lean=(4, 22), droop=(0.6, 2.0),
             fold=26 if i % 4 == 0 else 0, segs=(4 if i % 4 else 3, 2), lod1=i % 3 == 0, kink=(rng.uniform(0.4, 0.65), rng.uniform(60, 110)) if i in (5, 9) else None)
    for i in range(3):                                                                     # thatch lying at the base
        T.new_group()
        leaf(T, cr[i % 6], rng.uniform(0.14, 0.30), rng.uniform(0.0065, 0.0095), rng.choice(["grey", "straw", "grey"]), lean=(45, 80), droop=(0.6, 1.6),
             segs=(2, 1), lod1=False, kind="needle", spread=0.08)
    for i in range(44):
        T.new_group(); strand(T, rng.uniform(0.28, 0.84), rng.uniform(0.0048, 0.0076), pick(rng), lean=(1, 14), lod1=i % 2 == 0)
    litter(T, 20, lod1=3)


def grass_tall_b(T):
    """Ripgut brome, 0.5 to 0.85 m: one-sided nodding brushes of awns, a touch of dusty purple."""
    rng = T.rng; cr = crowns(rng, 6, 0.21)
    spike = lambda T, s, t, az, reach, lods: spikelet_brome(T, s, t, az, reach, rng.uniform(0.060, 0.082), rng.uniform(0.0044, 0.0058), lods, needles=5, spread=0.21)
    for i in range(9):
        T.new_group()
        c = culm(T, cr[i % 6], [0.96, 0.84, 0.72, 0.90, 0.66, 0.80, 0.88, 0.62, 0.76][i], W=0.0044, nod=rng.uniform(1.5, 2.4), nod_at=0.55, segs=(4, 2), lod1=i != 7, az=rng.normal(0, 1.0))
        panicle(T, c, 4 if i % 4 else 3, spike, t0=0.74, reach=(0.008, 0.032), every=1, lod1=i != 7)
        if i % 4 == 0:
            joint_leaf(T, c, rng.uniform(0.14, 0.42), rng.uniform(0.18, 0.30), rng.uniform(0.0070, 0.0100), pick(rng, 0.2, 0), segs=(4, 2), lod1=False)
        for k in range(3):
            strand(T, rng.uniform(0.18, 0.34), rng.uniform(0.0054, 0.0082), pick(rng, 0.12, 0.05), lean=(10, 42), on=c, t=0.18 + 0.15 * k + rng.uniform(-0.05, 0.05), lod1=k == 1 and i != 7)
    for i in range(8):
        T.new_group()
        leaf(T, cr[i % 6], rng.uniform(0.34, 0.64), rng.uniform(0.0065, 0.0100), pick(rng, 0.2, 0.05), lean=(5, 26), droop=(0.7, 2.0),
             fold=26 if i % 5 == 0 else 0, segs=(3 if i % 5 == 0 else 4, 2), lod1=i % 4 == 0, kink=(rng.uniform(0.4, 0.65), rng.uniform(60, 110)) if i in (4, 7) else None)
    for i in range(3):
        T.new_group()
        leaf(T, cr[i % 6], rng.uniform(0.12, 0.28), rng.uniform(0.0060, 0.0090), rng.choice(["grey", "straw", "grey"]), lean=(45, 80), droop=(0.6, 1.6), segs=(2, 1), lod1=False, kind="needle", spread=0.08)
    for i in range(36):
        T.new_group(); strand(T, rng.uniform(0.24, 0.70), rng.uniform(0.0048, 0.0076), pick(rng), lean=(1, 15), lod1=i % 2 == 0)
    litter(T, 13, lod1=2)


def grass_oat_a(T):
    """Common wild oat: a few tall culms with big nodding spikelets, meant to stand above the others."""
    rng = T.rng; cr = crowns(rng, 4, 0.17)
    spike = lambda T, s, t, az, reach, lods: spikelet_big(T, s, t, az, reach, rng.uniform(0.038, 0.050), rng.uniform(0.0165, 0.0215), lods)
    for i in range(5):
        T.new_group()
        c = culm(T, cr[i % 4], [1.14, 1.02, 0.92, 1.06, 0.84][i], W=0.0055, nod=rng.uniform(0.9, 1.9), nod_at=0.5, segs=(5, 3), lod1=True, lean=(3, 11))
        panicle(T, c, 6 if i < 3 else 5, spike, t0=0.60, reach=(0.026, 0.078), every=2)
        joint_leaf(T, c, rng.uniform(0.15, 0.45), rng.uniform(0.24, 0.40), rng.uniform(0.0085, 0.0120), pick(rng, 0.4, 0), segs=(4, 2), lod1=i % 2 == 0)
        for k in range(3):
            strand(T, rng.uniform(0.22, 0.40), rng.uniform(0.0060, 0.0090), pick(rng, 0.2, 0.05), lean=(10, 45), on=c, t=0.14 + 0.15 * k + rng.uniform(-0.05, 0.05), lod1=k < 2)
    for i in range(5):
        T.new_group()
        leaf(T, cr[i % 4], rng.uniform(0.36, 0.72), rng.uniform(0.0085, 0.0125), pick(rng, 0.25, 0), lean=(6, 26), droop=(0.7, 2.0), fold=26 if i % 3 == 0 else 0, segs=(3 if i % 3 == 0 else 4, 2), lod1=i % 2 == 0)
    for i in range(2):
        T.new_group()
        leaf(T, cr[i % 4], rng.uniform(0.12, 0.28), rng.uniform(0.0060, 0.0090), rng.choice(["grey", "straw"]), lean=(40, 78), droop=(0.6, 1.6), segs=(2, 1), lod1=False, kind="needle", spread=0.08)
    for i in range(32):
        T.new_group(); strand(T, rng.uniform(0.24, 0.76), rng.uniform(0.0060, 0.0092), pick(rng), lean=(1, 15), lod1=i % 2 == 0)
    litter(T, 17, lod1=4)


def head_chess(T, st, l, w, lods=(0, 1)):
    """Soft chess: one small upright, plump, bristly head on the tip of its stem. 4 triangles."""
    rng = T.rng; c, a, side = st.at(1.0); r0, g0 = weights(st, 1.0); s, n = basis(a, rng.uniform(0, 6.28)); k = int(rng.integers(0, 4)); rnd = rng.uniform()
    for lod in lods:
        m = 1.0 if lod == 0 else 1.55; L, W = l * m, w * m; b = c - a * L * 0.12
        V = [b, b + a * L * 0.42 - s * W / 2 - n * W * 0.25, b + a * L * 0.42 + s * W / 2 - n * W * 0.25, b + a * L * 0.86 + n * W * 0.1, b + a * L * 1.12 - s * W * 0.42, b + a * L * 1.2 + s * W * 0.36]
        F = [(0, 1, 3), (0, 3, 2)] + ([(1, 3, 4), (3, 2, 5)] if lod == 0 else [])
        V, st_ = V[:6 if lod == 0 else 4], [(0, 0), (-1, 0.3), (1, 0.3), (0, 0.6), (-0.4, 1), (0.4, 1)][:6 if lod == 0 else 4]
        T.patch(V, F, cell_uv("brome", k, st_), r0, g0, rnd, lods=(lod,), soft=lift([n, n - s * .7, n + s * .7, n, n - s * .4, n + s * .4][:len(V)]))


def grass_short_a(T):
    """Thatchy bunch, 0.15 to 0.3 m: fine curled leaves arching out of several crowns, last year's thatch, a few soft-chess heads."""
    rng = T.rng; cr = crowns(rng, 8, 0.21)
    for i in range(30):
        T.new_group()
        leaf(T, cr[i % 8], rng.uniform(0.15, 0.32), rng.uniform(0.0040, 0.0066), pick(rng, 0.10, 0.12), lean=(4, 42), droop=(0.5, 2.6), fold=26 if i % 10 == 0 else 0,
             segs=(3, 2), lod1=i % 4 == 0, twist=2.5, wobble=0.6, kind="leaf" if i % 2 else "needle", px=20, kink=(rng.uniform(0.35, 0.65), rng.uniform(50, 110)) if i % 11 == 4 else None)
    for i in range(18):
        T.new_group()
        leaf(T, cr[i % 8], rng.uniform(0.12, 0.27), rng.uniform(0.0045, 0.0070), pick(rng, 0.0, 0.4), lean=(20, 70), droop=(0.6, 1.8), segs=(2, 1), lod1=i % 4 == 0, kind="needle", spread=0.06, px=20)
    for i in range(9):
        T.new_group()
        leaf(T, cr[i % 8], rng.uniform(0.12, 0.26), rng.uniform(0.0055, 0.0080), rng.choice(["grey", "grey", "straw"]), lean=(60, 85), droop=(0.3, 1.0), segs=(2, 1), lod1=i % 3 == 0, kind="needle", spread=0.08)
    for i in range(6):
        T.new_group(); c = culm(T, cr[i], rng.uniform(0.22, 0.33), W=0.0028, nod=0.5, segs=(3, 1), lod1=i < 4)
        head_chess(T, c, rng.uniform(0.024, 0.032), rng.uniform(0.0080, 0.0100), lods=(0, 1) if i < 4 else (0,))
    for i in range(80):
        T.new_group(); strand(T, rng.uniform(0.09, 0.30), rng.uniform(0.0034, 0.0052), pick(rng, 0.05, 0.25), lean=(2, 38), lod1=i % 3 != 0)
    litter(T, 24, L=(0.06, 0.17), lod1=8)


# ---- flowers
def stalk(T, p, az, lean, L, W, zone, col=None, segs=(3, 2), droop=0.2, nod=0.0, nod_at=0.7, wind_=0.3, wobble=0.2, lod1=True, widen=1.5, px=16, R=None, G=None, v=(0, 1)):
    rng = T.rng
    P = centre_line(rng, p, az, lean, L, wind=wind_, droop=droop, nod=nod, nod_at=nod_at, wobble=wobble)
    return T.ribbon(P, frame(P, az, 1.2, rng.uniform(0, 3)), taper("stem") * W / 2, zone, px=px, segs=segs, lod1=lod1, widen=widen, bulge=50, col=col, R=R, G=G, v=v)


def branch(T, st, t, az, lean, L, W, zone, segs=(2, 1), lod1=True, droop=0.1, widen=1.5, px=16, wind_=0.15, wobble=0.25, v=(0.4, 1)):
    a, tan, side = st.at(t); r0, g0 = weights(st, t); q = np.linspace(0, 1, Ribbon.M + 1)
    return stalk(T, a, az, lean, L, W, zone, segs=segs, lod1=lod1, droop=droop, widen=widen, R=r0 + (1 - r0) * 0.6 * q ** 2, G=g0 + 0.5 * L * q, px=px, wind_=wind_, wobble=wobble, v=v)


def sliver(T, a, b, w, zone, side, R, G, rnd, lods=(0,), v=(0.1, 1.0), u=0.0):
    """one triangle: base centred on a, point at b"""
    d = unit(side) * w / 2; n = lift(np.cross(b - a, side)); n = unit(n)
    st = [(u - 0.25, v[0]), (u + 0.25, v[0]), (u, v[1])]
    T.patch([a - d, a + d, b], [(0, 1, 2)], zone_uv(zone, st), R, G, rnd, lods=lods, soft=[n, n, n])


def straw_skirt(T, cr, n, L=(0.16, 0.42), thatch=6, lod1=3, skip=1):
    """dry grass growing through the flowers, so they sit in the field instead of on it"""
    rng = T.rng
    for i in range(n):
        T.new_group()
        if i < n // 3:
            leaf(T, cr[i % len(cr)], rng.uniform(*L), rng.uniform(0.0050, 0.0080), pick(rng, 0.2, 0), lean=(5, 30), droop=(0.7, 2.2), segs=(3, 2), lod1=i % lod1 == 0)
        else:
            strand(T, rng.uniform(*L), rng.uniform(0.0044, 0.0070), pick(rng), lod1=(i - n // 3) % skip == 0)
    litter(T, thatch, lod1=thatch // 6)


def poppy_flower(T, st, r, cup, lods=(0, 1)):
    """Four overlapping silk petals around the top of a stalk.  cup 0 = flat open, 1 = closed for the evening."""
    rng = T.rng; c, a, side = st.at(1.0); r0, g0 = weights(st, 1.0); a = unit(a * 0.7 + UP * 0.6 + rng.normal(0, 0.12, 3)); e = unit(np.cross(a, [0.3, 0.9, 0.2])); f = np.cross(a, e)
    H = r * mix(0.45, 1.25, cup); rim = r * mix(1.05, 0.55, cup); mid = r * mix(0.68, 0.62, cup); ph = rng.uniform(0, 6.28); rnd = rng.uniform()
    rad = lambda q: e * math.cos(q) + f * math.sin(q)
    for lod in lods:
        for k in range(4):
            q = ph + k * math.pi / 2 + rng.normal(0, 0.08); z = 0.93 if k % 2 else 1.0; w1, w2 = 0.72, 0.86; j = rng.uniform(0.92, 1.08, 3)
            V = [c, c + a * 0.42 * H + rad(q - w1) * mid * z, c + a * 0.42 * H + rad(q + w1) * mid * z,
                 c + a * H * 0.95 * j[0] + rad(q - w2) * rim * z, c + a * H * 1.05 * j[1] + rad(q) * rim * z * 1.1, c + a * H * 0.95 * j[2] + rad(q + w2) * rim * z]
            uv = [(0, 0), (-0.6, 0.46), (0.6, 0.46), (-0.92, 0.92), (0, 1.0), (0.92, 0.92)]; F = [(0, 1, 2), (1, 3, 4), (1, 4, 2), (2, 4, 5)]
            nr = [unit(a * 0.8 + rad(q + s) * -0.35) for s in (0, -w1, w1, -w2, 0, w2)]
            if lod:
                V = [V[0], V[3], V[4], V[5]]; uv = [uv[0], uv[3], uv[4], uv[5]]; F = [(0, 1, 2), (0, 2, 3)]; nr = [nr[0], nr[3], nr[4], nr[5]]
            T.patch(V, F, zone_uv("poppy", uv), r0, g0, rnd, lods=(lod,), soft=lift(nr))


def flower_poppy(T):
    """California poppy: orange cups half closed for the evening over feathery blue-green leaves."""
    rng = T.rng; cr = crowns(rng, 4, 0.15); sizes = [0.034, 0.031, 0.029, 0.033, 0.027, 0.030, 0.025]
    for i, r in enumerate(sizes):
        T.new_group(); p = root(rng, cr[i % 4], 0.03); az = out_az(rng, p, 0.8)
        s = stalk(T, p, az, rng.uniform(8, 26), rng.uniform(0.24, 0.40), 0.0036, "poppy_leaf", droop=-0.35, segs=(3, 1), lod1=i < 6, wobble=0.35, widen=1.6, px=20)
        poppy_flower(T, s, r, rng.uniform(0.25, 0.75), lods=(0, 1) if i < 6 else (0,))
    for i in range(4):                                                                     # buds and long seed pods
        T.new_group(); p = root(rng, cr[i % 4], 0.04); az = out_az(rng, p, 0.8)
        s = stalk(T, p, az, rng.uniform(8, 28), rng.uniform(0.18, 0.32), 0.0030, "poppy_leaf", segs=(2, 1), lod1=False, droop=-0.2, px=20)
        c, a, side = s.at(1.0); r0, g0 = weights(s, 1); o = np.cross(a, side); L = 0.030 if i % 2 else 0.065; w = 0.0045 if i % 2 else 0.0026
        V = [c + side * w, c + rot(side, a, 2.1) * w, c + rot(side, a, 4.2) * w, c + a * L]
        T.patch(V, [(0, 1, 3), (1, 2, 3), (2, 0, 3)], zone_uv("poppy_leaf", [(-0.6, 0.3), (0, 0.3), (0.6, 0.3), (0, 1)]), r0, g0, rng.uniform())
    for i in range(13):                                                                    # dissected leaves
        T.new_group(); p = root(rng, cr[i % 4], 0.035); az = out_az(rng, p, 0.9)
        s = stalk(T, p, az, rng.uniform(22, 62), rng.uniform(0.10, 0.22), 0.0030, "poppy_leaf", segs=(2, 1), droop=0.7, lod1=i % 2 == 0, widen=1.5, px=20, v=(0.1, 0.7))
        rnd = s.rnd
        for j in range(8):
            t = [0.55, 0.55, 0.75, 0.75, 0.9, 0.9, 1.0, 1.0][j]; a, tan, side = s.at(t); r0, g0 = weights(s, t); o = (1 if j % 2 else -1) * rng.uniform(0.35, 1.0)
            d = unit(tan + side * o + np.cross(tan, side) * rng.uniform(-0.4, 0.4)); L = rng.uniform(0.028, 0.050) * (1.1 - 0.3 * t)
            sliver(T, a, a + d * L, 0.0046, "poppy_leaf", np.cross(d, UP), [r0, r0, min(1, r0 + 0.15)], g0, rnd, v=(0.35, 1.0), u=rng.uniform(-0.6, 0.6))
            if i % 2 == 0 and j in (0, 3, 4, 7):
                sliver(T, a - d * L * 0.2, a + d * L * 1.15, 0.0135, "poppy_leaf", np.cross(d, UP), [r0, r0, min(1, r0 + 0.15)], g0, rnd, lods=(1,), v=(0.35, 1.0), u=rng.uniform(-0.5, 0.5))
    straw_skirt(T, cr, 24, L=(0.14, 0.36), thatch=22, lod1=4)


def flower_mustard(T):
    """Black mustard gone tall and loose: wiry branches, domes of tiny yellow flowers, pods below them."""
    rng = T.rng; cr = crowns(rng, 3, 0.13)
    for i in range(3):
        T.new_group(); p = root(rng, cr[i], 0.02); az = out_az(rng, p, 0.8); L = [1.10, 0.94, 0.80][i]
        s = stalk(T, p, az, rng.uniform(2, 9), L, 0.0062, "mustard_leaf", segs=(4, 2), droop=0.1, wobble=0.35, px=20, widen=1.3)
        tips = [s]; a0 = rng.uniform(0, 6.28)
        for j in range(3):
            t = 0.50 + 0.15 * j + rng.uniform(-0.03, 0.03); a0 += 2.4
            tips.append(branch(T, s, t, a0, rng.uniform(24, 42), rng.uniform(0.17, 0.27) * (1.25 - t * 0.5), 0.0036, "mustard_leaf", segs=(2, 1), droop=-0.4))
        for b in tips:
            c, a, side = b.at(1.0); r0, g0 = weights(b, 1.0); rnd = rng.uniform()
            for lod in (0, 1):
                m = 7 if lod == 0 else 2
                for k in range(m):                                                         # each flower a folded cross of two triangles
                    f = (k + 0.5) / m; ph = k * 2.4 + rng.uniform(0, 0.5); h = -0.022 + 0.036 * f; rr = (0.016 * (1.2 - 0.95 * f)) * (1 if lod == 0 else 0.6)
                    o = dirv(ph, math.pi / 2); e = c + a * h + o * rr; n = unit(UP * 0.8 + o * 0.8 + rng.normal(0, 0.15, 3)); z = 0.0100 * rng.uniform(0.85, 1.15) * (1 if lod == 0 else 1.7)
                    x = unit(np.cross(n, [0.2, 0.9, 0.3])); y = np.cross(n, x)
                    V = [e - x * z, e - y * z - n * z * 0.35, e + x * z, e + y * z - n * z * 0.35]
                    T.patch(V, [(0, 1, 2), (0, 2, 3)], zone_uv("mustard", [(-0.9, 0.6), (0, 0.05), (0.9, 0.6), (0, 0.98)]), min(1, r0 + 0.1), g0, rnd, lods=(lod,), soft=lift([n] * 4))
            for k in range(3):                                                             # pods held close to the stem
                t = 0.45 + 0.42 * k / 3 + rng.uniform(0, 0.08); a2, tan, sd = b.at(t); r1, g1 = weights(b, t); o = dirv(rng.uniform(0, 6.28), math.pi / 2)
                sliver(T, a2, a2 + unit(tan + o * 0.55) * rng.uniform(0.020, 0.032), 0.0032, "mustard_leaf", np.cross(tan, o), [r1, r1, min(1, r1 + 0.1)], g1, rnd, v=(0.4, 1))
        for k in range(2):                                                                 # ragged stem leaves, larger below
            t = 0.10 + 0.15 * k; a, tan, side = s.at(t); r0, g0 = weights(s, t); az = rng.uniform(0, 6.28); LL = 0.17 - 0.04 * k
            P = centre_line(rng, a, az, rng.uniform(45, 70), LL, droop=1.3, wobble=0.4); q = np.linspace(0, 1, len(P)); w = np.interp(q, [0, .25, .4, .62, .8, 1], [.10, .42, .28, 1, .8, 0]) * 0.021
            T.ribbon(P, frame(P, az, 0.6), w, "mustard_leaf", px=54, fold=22, segs=(3, 2), lod1=k == 0, widen=1.2, R=r0 + (1 - r0) * q ** 2, G=g0 + 0.1 * q, col=0.5)
    straw_skirt(T, cr, 30, L=(0.18, 0.58), thatch=30, lod1=4)


def flower_lupine(T):
    """Lupine: purple whorled spikes, older florets fading to mauve, over grey-green palmate leaves."""
    rng = T.rng; cr = crowns(rng, 4, 0.15)
    for i in range(5):
        T.new_group(); p = root(rng, cr[i % 4], 0.03); az = out_az(rng, p, 0.8); L = [0.66, 0.58, 0.50, 0.45, 0.38][i]
        s = stalk(T, p, az, rng.uniform(4, 15), L, 0.0052, "lupine_leaf", segs=(3, 2), droop=-0.1, wobble=0.25, px=30, widen=1.3)
        n = [32, 28, 24, 20, 15][i]; rnd = rng.uniform(); t0 = 0.62
        for k in range(n):                                                                 # florets: folded kites in a tight spiral
            f = (k + 0.5) / n; t = t0 + (1.0 - t0) * f ** 0.92; c, a, side = s.at(t); r0, g0 = weights(s, t); o = rot(unit(np.cross(a, [0.3, 0.8, 0.1])), a, k * 2.4 + rng.uniform(0, 0.5))
            z = 0.0215 * (1 - 0.60 * f ** 1.8) * rng.uniform(0.9, 1.1); d = unit(o * (1 - 0.5 * f) + a * (0.05 + 1.0 * f)); b = c + o * 0.002; x = unit(np.cross(d, a)); nn = np.cross(x, d); w = z * 0.52
            V = [b, b + d * z * 0.55 - x * w - nn * w * 0.55, b + d * z * 0.55 + x * w - nn * w * 0.55, b + d * z + a * z * 0.25]
            T.patch(V, [(0, 1, 3), (0, 3, 2)], zone_uv("lupine_old" if f < 0.18 else "lupine", [(0, 0.05), (-0.9, 0.55), (0.9, 0.55), (0, 0.98)]), min(1, r0 + 0.05), g0, rnd, lods=(0,), soft=lift([nn, nn - x * 0.6, nn + x * 0.6, nn]))
        m = [13, 12, 11, 9, 8][i]
        for k in range(m):                                                                 # further away: fewer, larger, one triangle each
            f = (k + 0.5) / m; t = t0 - 0.01 + (1.01 - t0) * f ** 0.9; c, a, side = s.at(min(t, 1)); r0, g0 = weights(s, min(t, 1)); o = rot(unit(np.cross(a, [0.3, 0.8, 0.1])), a, k * 2.4)
            z = 0.034 * (1 - 0.50 * f ** 1.8); d = unit(o * (1 - 0.55 * f) + a * (0.15 + 0.9 * f)); x = unit(np.cross(d, a)); nn = np.cross(x, d); w = z * 0.62; b = c - o * z * 0.22
            T.patch([b - x * w, b + x * w, b + d * z * 1.25], [(0, 1, 2)], zone_uv("lupine_old" if f < 0.15 else "lupine", [(-0.9, 0.15), (0.9, 0.15), (0, 0.98)]), min(1, r0 + 0.05), g0, rnd, lods=(1,), soft=lift([nn - x * 0.5, nn + x * 0.5, nn]))
    for i in range(6):                                                                     # palmate leaves
        T.new_group(); p = root(rng, cr[i % 4], 0.03); az = out_az(rng, p, 0.9)
        s = stalk(T, p, az, rng.uniform(12, 44), rng.uniform(0.16, 0.34), 0.0032, "lupine_leaf", segs=(1, 1), lod1=i < 4, droop=0.3, px=30)
        c, a, side = s.at(1.0); r0, g0 = weights(s, 1.0); ax = unit(UP + a * 0.5 + rng.normal(0, 0.15, 3)); e = unit(np.cross(ax, [0.2, 0.9, 0.1])); rnd = rng.uniform()
        for lod in ((0, 1) if i < 4 else (0,)):
            m = 7 if lod == 0 else 3
            for k in range(m):
                o = rot(e, ax, k * 6.283 / m + rng.normal(0, 0.12)); L = rng.uniform(0.038, 0.054); d = unit(o + ax * rng.uniform(0.15, 0.5)); x = unit(np.cross(ax, o)); n = np.cross(d, x); w = L * (0.17 if lod == 0 else 0.42)
                V = [c, c + d * L * 0.62 - x * w + ax * w * 0.4, c + d * L * 0.62 + x * w + ax * w * 0.4, c + d * L - ax * L * 0.08]
                T.patch(V, [(0, 1, 3), (0, 3, 2)], zone_uv("lupine_leaf", [(0, 0.05), (-0.42, 0.6), (0.42, 0.6), (0, 0.98)]), [r0, min(1, r0 + .2), min(1, r0 + .2), min(1, r0 + .3)], g0, rnd, lods=(lod,), soft=lift([n, n + x * 0.4, n - x * 0.4, n]))
    straw_skirt(T, cr, 14, L=(0.16, 0.46), thatch=16, lod1=5)


def thistle_head(T, st, r, lods=(0, 1)):
    """Dry seed head: a spiny urn of bracts, long spines raked outward, a pale brush of leftover down."""
    rng = T.rng; c, a, side = st.at(1.0); r0, g0 = weights(st, 1.0); a = unit(a + UP * 0.3); e = side; f = np.cross(a, e); rnd = rng.uniform()
    rad = lambda q: e * math.cos(q) + f * math.sin(q)
    for lod in lods:
        m = 4 if lod == 0 else 3; V = [c - a * r * 0.15]; uv = [(0, 0.05)]; nr = [-a * 0.3 + UP * 0.2]; F = []
        for ring, (h, w) in enumerate([(0.55, 0.78), (1.30, 0.50)]):
            for k in range(m):
                q = k * 6.283 / m + ring * 0.7; V.append(c + a * r * h + rad(q) * r * w); uv.append((k / m * 1.6 - 0.8, 0.35 + 0.4 * ring)); nr.append(rad(q) + a * 0.3 * ring)
        for k in range(m):
            k2 = (k + 1) % m; F += [(0, 1 + k, 1 + k2), (1 + k, 1 + m + k, 1 + m + k2), (1 + k, 1 + m + k2, 1 + k2)] if lod == 0 else [(0, 1 + k, 1 + k2), (1 + k, 1 + m + k, 1 + k2)]
        T.patch(V, F, zone_uv("bract", uv), r0, g0, rnd, lods=(lod,), soft=unit(np.array(nr)))
        for k in range(12 if lod == 0 else 4):                                             # spines
            q = k * 2.4 + rng.uniform(0, 0.4); h = rng.uniform(0.2, 1.15); o = rad(q); b = c + a * r * h + o * r * 0.55
            sliver(T, b, b + unit(o + a * rng.uniform(-0.45, 0.65)) * r * rng.uniform(1.2, 1.95), 0.0050 * (1 if lod == 0 else 2.2), "bract", np.cross(o, a), [r0, r0, min(1, r0 + 0.05)], g0, rnd, lods=(lod,), v=(0.45, 1.0), u=rng.uniform(-0.6, 0.6))
        for k in range(8 if lod == 0 else 2):                                              # down
            q = k * 2.4; o = rad(q); b = c + a * r * 1.15 + o * r * 0.18; w = r * (0.32 if lod == 0 else 0.95)
            sliver(T, b, b + unit(a + o * rng.uniform(0.15, 0.85)) * r * rng.uniform(1.0, 1.5), w, "pappus", np.cross(o, a), [r0, r0, min(1, r0 + 0.2)], g0, rnd, lods=(lod,), v=(0.25, 1.0), u=rng.uniform(-0.5, 0.5))


def thistle_dry(T):
    """Last summer's thistle: grey-gold skeleton, spiny heads, curled leaves with pale ribs."""
    rng = T.rng; cr = crowns(rng, 3, 0.10)
    p = np.array([0.0, 0.0, -0.03]); T.new_group(); a0 = rng.uniform(0, 6.28); heads = []
    s = stalk(T, p, a0, 3, 0.86, 0.0088, "thistle_leaf", segs=(4, 2), droop=0.05, wobble=0.3, px=30, widen=1.3); heads.append((s, 0.024))
    for j in range(5):
        a0 += 2.4; t = 0.36 + 0.12 * j; heads.append((branch(T, s, t, a0, rng.uniform(26, 44), rng.uniform(0.20, 0.34) * (1.3 - t * 0.7), 0.0056, "thistle_leaf", segs=(3, 1), droop=-0.5, px=30), rng.uniform(0.017, 0.022)))
    for i, (b, r) in enumerate(heads):
        thistle_head(T, b, r)
    lobes = ([0, .08, .20, .30, .44, .54, .68, .78, .90, 1.0], [.12, .30, 1.0, .34, .92, .30, .74, .24, .44, 0.0])
    for i in range(8):                                                                     # curled leaves with spiny lobes
        t = 0.04 + 0.085 * i; a, tan, side = s.at(t); r0, g0 = weights(s, t); az = i * 2.4 + rng.uniform(-0.3, 0.3); L = 0.20 - 0.013 * i
        P = centre_line(rng, a, az, rng.uniform(40, 75), L, droop=1.9, wobble=0.6); q = np.linspace(0, 1, len(P)); w = np.interp(q, *lobes) * L * 0.155
        rb = T.ribbon(P, frame(P, az, rng.uniform(-1.6, 1.6)), w, "thistle_leaf", px=110, segs=(8, 2), lod1=i in (0, 1, 3, 5), widen=0.8, R=r0 + (1 - r0) * 0.8 * q ** 2, G=g0 + 0.08 * q, col=0.5, bulge=30)
        rb.rings0 = [int(x * (len(P) - 1)) for x in (0, .20, .30, .44, .54, .68, .78, .90, 1.0)]
    straw_skirt(T, cr, 20, L=(0.18, 0.54), thatch=16, lod1=6)


MAKERS = {"grass_tall_a": (grass_tall_a, 5), "grass_tall_b": (grass_tall_b, 12), "grass_short_a": (grass_short_a, 7), "grass_oat_a": (grass_oat_a, 3),
          "flower_poppy": (flower_poppy, 21), "flower_mustard": (flower_mustard, 9), "flower_lupine": (flower_lupine, 14), "thistle_dry": (thistle_dry, 6)}


# ================================================================ occlusion
def field_context(m, rng, n=4, spacing=0.31):
    """Copies of a tuft around the origin, so occlusion is that of a plant standing in a field."""
    Vs, Fs = [m["V"]], [m["F"]]; k = len(m["V"])
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if i == 0 and j == 0:
                continue
            a = rng.uniform(0, 6.283); s = rng.uniform(0.75, 1.2); o = np.array([i, j]) * spacing + rng.uniform(-0.13, 0.13, 2)
            c, d = math.cos(a) * s, math.sin(a) * s; V = m["V"]
            Vs.append(np.stack([V[:, 0] * c - V[:, 1] * d + o[0], V[:, 0] * d + V[:, 1] * c + o[1], V[:, 2] * s], 1)); Fs.append(m["F"] + k); k += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def bake_ao(meshes, ctx, rays=48, through=0.35, seed=3):
    """Sky visibility per vertex in a field of the same plant.  A blade lets `through` of the light pass."""
    V, F = ctx; bvh = BVHTree.FromPolygons(V.tolist(), F.tolist()); rng = np.random.default_rng(seed)
    u = (np.arange(rays) + 0.5) / rays; ph = np.arange(rays) * 2.39996
    loc = np.stack([np.sqrt(u) * np.cos(ph), np.sqrt(u) * np.sin(ph), np.sqrt(1 - u)], 1)
    for m in meshes:
        out = np.zeros(len(m["V"]))
        for i, (p, n) in enumerate(zip(m["V"], m["N"])):
            n = unit(n + UP * 0.6); t = unit(np.cross(n, [0.31, 0.95, 0.1])); b = np.cross(n, t); a = rng.uniform(0, 6.28)
            D = loc[:, :1] * (t * math.cos(a) + b * math.sin(a)) + loc[:, 1:2] * (b * math.cos(a) - t * math.sin(a)) + loc[:, 2:] * n
            acc = wt = 0.0
            for d in D:
                if d[2] < 0.03:
                    continue
                wt += 1; o = Vector(p + d * 0.006); q = 1.0; dv = Vector(d)
                for _ in range(5):
                    h = bvh.ray_cast(o, dv, 1.8)
                    if h[0] is None:
                        break
                    q *= through; o = h[0] + dv * 0.002
                acc += q
            out[i] = acc / max(wt, 1)
        m["C"][:, 2] = np.clip(out, 0, 1)


# ================================================================ build
def tri_count(m):
    return len(m["F"])


def zones_of(m):
    """class of each triangle by the atlas zone it samples: 0 culms and blades, 1 heads, petals and flower leaves"""
    c = m["UV"][m["F"]].mean(1) * A
    return (c[:, 0] > ZONE["husk"][0]).astype(int)


def areas(m):
    a, b, c = (m["V"][m["F"][:, k]] for k in range(3)); ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; z = zones_of(m)
    return np.array([ar[z == 0].sum(), ar[z == 1].sum()])


def build(name):
    fn, seed = MAKERS[name]; t = time.time()
    T = Tuft(name, seed); fn(T); m0 = T.mesh(0); w = 1.0
    for _ in range(4):                                          # widen LOD1 blades until it shows as much blade area as LOD0
        m1 = T.mesh(1, w); w *= areas(m0)[0] / max(areas(m1)[0], 1e-9)
    m1 = T.mesh(1, w); a0, a1 = areas(m0), areas(m1)
    bake_ao([m0, m1], field_context(m0, np.random.default_rng(seed + 100)))
    for k, m in ((0, m0), (1, m1)):
        np.savez(os.path.join(TMP, f"{name}_LOD{k}.npz"), **m)
        z = m["V"][:, 2]; flag = "" if tri_count(m) <= BUDGET[k] else "   OVER BUDGET"
        dk.log(f"{name}_LOD{k}: {tri_count(m)} tris {len(m['V'])} verts  height {z.max():.2f}  ao {m['C'][:, 2].min():.2f}..{m['C'][:, 2].max():.2f}{flag}")
    dk.log(f"   area dm2 LOD0 {a0 * 100} LOD1 {a1 * 100}  ratio {a1 / np.maximum(a0, 1e-9)}  widen {w:.2f}  {time.time() - t:.1f}s")


def load(name, lod):
    z = np.load(os.path.join(TMP, f"{name}_LOD{lod}.npz"))
    return {k: z[k] for k in z.files}


def to_object(name, m, mat):
    o = dk.mesh_from_arrays(name, m["V"], m["F"], uvs=m["UV"], colors=m["C"])
    a = o.data.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", m["N"].astype(np.float32).ravel())
    a = o.data.attributes.new("nrm", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", m["N"].astype(np.float32).ravel())
    o.data.update()
    return dk.set_material(o, mat)


# ================================================================ LOD2: cards
from numba import njit


@njit
def raster(P, F, At, W, H, depth, out, cov):
    """Orthographic z-buffer.  P: pixel x, pixel y (down), depth (small = near); At: attributes per vertex, interpolated linearly."""
    for t in range(len(F)):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        x0, y0, x1, y1, x2, y2 = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-9:
            continue
        i0, i1 = max(0, int(np.floor(min(x0, x1, x2)))), min(W - 1, int(np.ceil(max(x0, x1, x2))))
        j0, j1 = max(0, int(np.floor(min(y0, y1, y2)))), min(H - 1, int(np.ceil(max(y0, y1, y2))))
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                px, py = i + 0.5, j + 0.5
                w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar
                w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar
                w0 = 1 - w1 - w2
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                z = w0 * P[a, 2] + w1 * P[b, 2] + w2 * P[c, 2]
                if z < depth[j, i]:
                    depth[j, i] = z; cov[j, i] = 1
                    for k in range(At.shape[1]):
                        out[j, i, k] = w0 * At[a, k] + w1 * At[b, k] + w2 * At[c, k]


CARDS = [(0.25, 0.06), (1.05, -0.07), (1.83, 0.08), (2.60, -0.05)]          # azimuth of each plane and its offset from the centre, metres
TILE, SS = 256, 6
CARD_COLS, CARD_ROWS = 8, 4
CARD_W, CARD_H = TILE * CARD_COLS, TILE * CARD_ROWS
_atlas = {}


def blade_maps():
    if not _atlas:
        _atlas["a"] = dk.to_linear(np.asarray(Image.open(BLADE_A).convert("RGB"), float) / 255); _atlas["o"] = np.asarray(Image.open(BLADE_O), float) / 255
    return _atlas["a"], _atlas["o"]


def assign_cards(m):
    """Every plant part goes to the plane it lies closest to and leans along, shared out evenly."""
    ids = np.unique(m["GR"][m["F"][:, 0]]); load = np.zeros(len(CARDS)); out = {}
    fa = np.linalg.norm(np.cross(m["V"][m["F"][:, 1]] - m["V"][m["F"][:, 0]], m["V"][m["F"][:, 2]] - m["V"][m["F"][:, 0]]), axis=1) / 2; fg = m["GR"][m["F"][:, 0]]; tot = fa.sum()
    order = sorted(ids, key=lambda g: -fa[fg == g].sum())
    for g in order:
        v = m["V"][m["GR"] == g]; c = v.mean(0); lean = v[np.argmax(v[:, 2])] - v[np.argmin(v[:, 2])]; ar = fa[fg == g].sum(); cost = []
        for k, (az, off) in enumerate(CARDS):
            n = np.array([-math.sin(az), math.cos(az)]); cost.append(abs(c[:2] @ n - off) + 0.6 * abs(lean[:2] @ n) + 1.1 * load[k] / tot)
        k = int(np.argmin(cost)); out[g] = {k}; load[k] += ar
        if ar > 0.24 * tot:
            out[g].add((k + 2) % len(CARDS)); load[(k + 2) % len(CARDS)] += ar
    return out


def card_tile(m, sel, az, off, box):
    """Render the triangles `sel` of a tuft straight onto one plane.  Returns coverage and averaged maps at TILE resolution."""
    x0, x1, z0, z1 = box; W = H = TILE * SS; e = np.array([math.cos(az), math.sin(az), 0]); nrm = np.array([-math.sin(az), math.cos(az), 0])
    V = m["V"]; pad = CARD_PAD
    P = np.stack([(pad + (V @ e - x0) / (x1 - x0) * (TILE - 2 * pad)) * SS, (TILE - (V[:, 2] - z0) / (z1 - z0) * (TILE - pad)) * SS, V @ nrm], 1)
    At = np.concatenate([m["UV"], m["N"], m["C"][:, 2:3]], 1)
    depth = np.full((H, W), 1e9); out = np.zeros((H, W, At.shape[1])); cov = np.zeros((H, W), np.uint8)
    raster(P, m["F"][sel].astype(np.int64), At, W, H, depth, out, cov)
    n = unit(out[..., 2:5] + 1e-9); n = np.where((n @ nrm)[..., None] > 0, -n, n); out[..., 2:5] = unit(n + UP * UPMIX)
    a, o = blade_maps(); u = np.clip((out[..., 0] * A).astype(int), 0, A - 1); v = np.clip(((1 - out[..., 1]) * A).astype(int), 0, A - 1); k = cov[..., None].astype(float)
    maps = np.concatenate([a[v, u], unit(out[..., 2:5] + 1e-9), out[..., 5:6], o[v, u, 1:3]], -1) * k             # rgb, normal, ao, rough, trans
    box_ = lambda q: q.reshape(TILE, SS, TILE, SS, -1).mean((1, 3))
    return box_(k)[..., 0], box_(maps)


CARD_PAD = 5


def engine_pass(a, level):
    """Share of texels that survive the renderer's grass test: a (1 + mip/4) against a threshold dithered over 0.12..0.67."""
    n = 2 ** level; h, w = a.shape; b = a.reshape(h // n, n, w // n, n).mean((1, 3)) * (1 + level / 4)
    if level == 0:
        return float((b >= 0.42).mean())
    k = min(1, level * 0.5); lo = 0.42 * (1 - k) + 0.12 * k; hi = 0.42 * (1 - k) + 0.67 * k
    return float(np.clip((b - lo) / (hi - lo), 0, 1).mean())


def card_box(m, sel, az):
    q = m["V"][np.unique(m["F"][sel])]; e = np.array([math.cos(az), math.sin(az), 0])
    return (q @ e).min() - 0.004, (q @ e).max() + 0.004, -0.02, q[:, 2].max() + 0.004


def shown(m):
    """Blade area a viewer at eye level meets, m2, averaged over all directions."""
    a, b, c = (m["V"][m["F"][:, k]] for k in range(3)); n = np.cross(b - a, c - a) / 2
    return float(np.mean([np.abs(n @ np.array([math.cos(p), math.sin(p), 0])).sum() for p in np.linspace(0, math.pi, 24, endpoint=False)]))


CARD_KEEP, CARD_AIM = 0.6, 1.2


def card_source(T, w, ao=None):
    """What the cards are painted from: the LOD1 blades, two plain ones in five left out, the rest `w` times as wide.  Strands
    three texels wide are still there at the mips the far shadow cascade reads (17 mm a texel); finer ones vanish from it and the field
    looks flat.  A pixel is over 2 cm at the distance where cards take over, so nothing is lost to the eye."""
    m = T.mesh(1, w); plain = {}
    for it in T.items:
        plain.setdefault(it.group, []).append(it)
    ids = [g for g, its in plain.items() if len(its) == 1 and its[0].kind == "ribbon" and its[0].grow and its[0].lod1]
    drop = np.array([g for i, g in enumerate(ids) if int((i + 1) * CARD_KEEP) == int(i * CARD_KEEP)], int)
    if ao is not None:
        m["C"][:, 2] = ao
    m["F"] = m["F"][~np.isin(m["GR"][m["F"][:, 0]], drop)]
    return m


def card_widen(T, target, which, levels=(3, 4)):
    """How much wider the blades must be painted so the four planes show as much as the real tuft at the mips cards are seen at."""
    w = 1.3; ss = 3; n = TILE * ss
    for _ in range(8):
        m = card_source(T, w); fg = m["GR"][m["F"][:, 0]]; got = 0.0
        for k, (az, off) in enumerate(CARDS):
            sel = np.array([k in which[g] for g in fg]); x0, x1, z0, z1 = card_box(m, sel, az); e = np.array([math.cos(az), math.sin(az), 0])
            P = np.stack([(CARD_PAD + (m["V"] @ e - x0) / (x1 - x0) * (TILE - 2 * CARD_PAD)) * ss, (TILE - (m["V"][:, 2] - z0) / (z1 - z0) * (TILE - CARD_PAD)) * ss, m["V"] @ np.array([-e[1], e[0], 0])], 1)
            cov = np.zeros((n, n), np.uint8); raster(P, m["F"][sel].astype(np.int64), np.zeros((len(P), 0)), n, n, np.full((n, n), 1e9), np.zeros((n, n, 0)), cov)
            a = cov.reshape(TILE, ss, TILE, ss).mean((1, 3)); got += np.mean([engine_pass(a, l) for l in levels]) * (x1 - x0) * (z1 - z0) * TILE / (TILE - 2 * CARD_PAD) * TILE / (TILE - CARD_PAD) * 2 / math.pi
        if abs(got / target - 1) < 0.015:
            break
        w = float(np.clip(w * (target / got) ** 0.85, 0.6, 2.0))
    return w, got


def make_cards():
    """LOD2.  Alpha is true coverage, so ordinary and dithered cut-out tests both work.  Tangent space is the usual one: u along the
    card, v up, normal the way the card faces (plus UPMIX up, like the blades)."""
    t = time.time(); rgb = np.zeros((CARD_H, CARD_W, 3)); alpha = np.zeros((CARD_H, CARD_W)); nm = np.zeros((CARD_H, CARD_W, 3)); orm = np.zeros((CARD_H, CARD_W, 3))
    nm[...] = (0, 0, 1)
    for ai, name in enumerate(ASSETS):
        fn, seed = MAKERS[name]; T = Tuft(name, seed); fn(T); T.upmix = 0.0; thin = load(name, 0); ao1 = load(name, 1)["C"][:, 2]; which = assign_cards(card_source(T, 1.3)); want = shown(thin) * CARD_AIM; wide, got = card_widen(T, want, which)
        m = card_source(T, wide, ao1); fg = m["GR"][m["F"][:, 0]]
        zmax = thin["V"][:, 2].max(); bins = np.linspace(0, zmax, 9)
        aoz = np.array([np.percentile(thin["C"][(thin["V"][:, 2] >= a - 0.02) & (thin["V"][:, 2] <= b + 0.02), 2], 85) for a, b in zip(bins[:-1], bins[1:])]); zc = (bins[:-1] + bins[1:]) / 2
        env = lambda z: np.interp(z, zc, np.maximum.accumulate(aoz))
        wt = lambda z, k: np.interp(z, zc, [np.average(thin["C"][(thin["V"][:, 2] >= a - 0.03) & (thin["V"][:, 2] <= b + 0.03), k]) for a, b in zip(bins[:-1], bins[1:])])
        V, F, UV, N, C = [], [], [], [], []; true = np.zeros(len(CARDS))
        for k, (az, off) in enumerate(CARDS):
            sel = np.array([k in which[g] for g in fg]); e = np.array([math.cos(az), math.sin(az), 0]); nn = np.array([math.sin(az), -math.cos(az), 0]); n3 = unit(nn + UP * UPMIX); b3 = np.cross(n3, e)       # seen from the side nn looks to
            x0, x1, z0, z1 = card_box(m, sel, az)
            cov, mp = card_tile(m, sel, az, off, (x0, x1, z0, z1))
            c, r = ai, k; sl = (slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE)); w = np.maximum(cov, 1e-6)[..., None]; mask = cov > 0.02
            col = mp[..., :3] / w; n_ts = unit(mp[..., 3:6] / w + 1e-9) @ np.stack([e, b3, n3]).T
            zz = z0 + (TILE - (np.arange(TILE) + 0.5)) / (TILE - CARD_PAD) * (z1 - z0); ao = np.clip(mp[..., 6] / w[..., 0] / env(zz)[:, None], 0, 1)
            near = distance_transform_edt(~mask, return_distances=False, return_indices=True); fill = lambda q: q[near[0], near[1]]      # gaps take the nearest blade
            rgb[sl] = fill(col); nm[sl] = unit(fill(n_ts)); orm[sl] = fill(np.stack([ao, mp[..., 7] / w[..., 0], mp[..., 8] / w[..., 0]], -1))
            alpha[sl] = cov; true[k] = cov.mean()
            # geometry: two stacked quads so the stem line can bend
            b = len(V); zs = [z0, z0 + (z1 - z0) * 0.5, z1]; ww = (x1 - x0) / (TILE - 2 * CARD_PAD) * CARD_PAD; hh = (z1 - z0) / (TILE - CARD_PAD) * CARD_PAD
            for z, tv in zip([zs[0], zs[1], zs[2] + hh], (0.0, 0.5 * (TILE - CARD_PAD) / TILE, 1.0)):
                for x, tu in ((x0 - ww, 0.0), (x1 + ww, 1.0)):
                    V.append(e * x - nn * off + UP * z); UV.append(((c + tu) * TILE / CARD_W, 1 - ((r + 1) - tv) * TILE / CARD_H)); N.append(n3)
                    zc_ = max(z, 0); C.append((0.35 * float(wt(zc_, 0)) * (z > 0), float(wt(zc_, 1)) * (z > 0), float(env(zc_)), (k * 0.27 + ai * 0.11) % 1))
            F += [(b, b + 1, b + 3), (b, b + 3, b + 2), (b + 2, b + 3, b + 5), (b + 2, b + 5, b + 4)]
        np.savez(os.path.join(TMP, f"{name}_LOD2.npz"), V=np.array(V), F=np.array(F), UV=np.array(UV), N=np.array(N), C=np.array(C), GR=np.zeros(len(V), int))
        a2 = alpha[:, ai * TILE:(ai + 1) * TILE]
        dk.log(f"{name}_LOD2: {len(F)} tris, blades x {wide:.2f}, shows {got * 1e4:.0f} of {want * 1e4:.0f} cm2, coverage {true.mean():.3f}, drawn at mips 0..6 " + " ".join(f"{engine_pass(a2, l):.3f}" for l in range(7)))
    dk.save_img(CARD_A, np.concatenate([np.clip(dk.srgb(np.clip(rgb, 0, 1)), 30 / 255, 240 / 255), alpha[..., None]], -1), 88)
    dk.save_normal(CARD_N, unit(nm.reshape(CARD_H // 2, 2, CARD_W // 2, 2, 3).mean((1, 3)) + 1e-9), 88); dk.save_img(CARD_O, orm, 88)      # half size: far grass hardly needs it
    dk.log(f"cards {time.time() - t:.1f}s  " + " ".join(f"{os.path.getsize(f) // 1024} KB" for f in (CARD_A, CARD_N, CARD_O)))


# ================================================================ previews
FORWARD = 0.35


def preview_material(name, base, orm, cutout=False, normal="true"):
    """Thin two-sided leaf for Cycles: what the light really does.  normal = 'true' (blade facets) or 'game' (exported normals)."""
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial")
    tb = N("ShaderNodeTexImage"); tb.image = dk.load_img(base, "sRGB"); to = N("ShaderNodeTexImage"); to.image = dk.load_img(orm, "Non-Color")
    sp = N("ShaderNodeSeparateColor"); L(to.outputs["Color"], sp.inputs["Color"])
    df, tr, gl = N("ShaderNodeBsdfDiffuse"), N("ShaderNodeBsdfTranslucent"), N("ShaderNodeBsdfGlossy")
    lit = [df, tr, gl]
    for b in (df, tr):
        L(tb.outputs["Color"], b.inputs["Color"])
    L(sp.outputs["Green"], gl.inputs["Roughness"])
    half = N("ShaderNodeMath"); half.operation = "MULTIPLY"; half.inputs[1].default_value = 0.5; L(sp.outputs["Blue"], half.inputs[0])
    m1, m2 = N("ShaderNodeMixShader"), N("ShaderNodeMixShader")
    # dry tissue scatters light forward: part of what passes keeps its direction, which is the glow seen toward the sun
    rf, mt, bf, ior = N("ShaderNodeBsdfRefraction"), N("ShaderNodeMixShader"), N("ShaderNodeNewGeometry"), N("ShaderNodeMix")
    L(tb.outputs["Color"], rf.inputs["Color"]); rf.inputs["Roughness"].default_value = 0.72
    L(bf.outputs["Backfacing"], ior.inputs[0]); ior.inputs[2].default_value = 1.45; ior.inputs[3].default_value = 1 / 1.45; L(ior.outputs[0], rf.inputs["IOR"])
    mt.inputs[0].default_value = FORWARD; L(tr.outputs[0], mt.inputs[1]); L(rf.outputs[0], mt.inputs[2]); tr = mt
    L(half.outputs[0], m1.inputs[0]); L(df.outputs[0], m1.inputs[1]); L(tr.outputs[0], m1.inputs[2])
    m2.inputs[0].default_value = 0.045; L(m1.outputs[0], m2.inputs[1]); L(gl.outputs[0], m2.inputs[2])
    if normal == "game":
        at = N("ShaderNodeAttribute"); at.attribute_name = "nrm"; vt = N("ShaderNodeVectorTransform"); vt.vector_type = "NORMAL"
        vt.convert_from = "OBJECT"; vt.convert_to = "WORLD"; L(at.outputs["Vector"], vt.inputs["Vector"])
        for b in lit:
            L(vt.outputs["Vector"], b.inputs["Normal"])
    else:
        ge = N("ShaderNodeNewGeometry")
        for b in lit:
            L(ge.outputs["True Normal"], b.inputs["Normal"])
    last = m2
    if cutout:
        tp = N("ShaderNodeBsdfTransparent"); m3 = N("ShaderNodeMixShader"); L(tb.outputs["Alpha"], m3.inputs[0]); L(tp.outputs[0], m3.inputs[1]); L(m2.outputs[0], m3.inputs[2])
        last = m3
    L(last.outputs[0], out.inputs["Surface"])
    return m


def shoot(path, res, samples=24, engine="CYCLES", bounces=4):
    s = bpy.context.scene; s.render.engine = engine
    if engine == "CYCLES":
        s.cycles.samples = samples; s.cycles.use_denoising = True; s.cycles.use_adaptive_sampling = True; s.cycles.adaptive_threshold = 0.03
        s.cycles.max_bounces = bounces; s.cycles.transparent_max_bounces = 16; s.cycles.diffuse_bounces = bounces; s.cycles.transmission_bounces = bounces
    else:
        s.display.shading.light = "FLAT"; s.display.shading.show_cavity = False; s.display.shading.color_type = "TEXTURE"
        s.world.color = (0.80, 0.83, 0.86); s.display.render_aa = "16"; s.view_settings.view_transform = "Standard"
    s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"; s.render.filepath = path; t = time.time()
    bpy.ops.render.render(write_still=True)
    dk.log(f"{os.path.basename(path)} {res[0]}x{res[1]} {time.time() - t:.1f}s")
    return path


def sheet(paths, out, cols=2, labels=None):
    from PIL import ImageDraw
    ims = [Image.open(p).convert("RGB") for p in paths]; w, h = ims[0].size; rows = math.ceil(len(ims) / cols)
    sh = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(ims):
        if labels:
            ImageDraw.Draw(im).text((8, 6), labels[i], fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        sh.paste(im, ((i % cols) * w, (i // cols) * h))
    sh.save(out); dk.log("sheet", out)


def ground_material():
    """Straw, thatch and dirt seen between the plants (stands in for the engine's drygrass texture)."""
    m = bpy.data.materials.new("ground")
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); N, L = nt.nodes.new, nt.links.new
    out, b = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfDiffuse"); L(b.outputs[0], out.inputs[0])
    tc = N("ShaderNodeTexCoord"); n1, n2 = N("ShaderNodeTexNoise"), N("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 38; n1.inputs["Detail"].default_value = 10; n1.inputs["Roughness"].default_value = 0.72; n2.inputs["Scale"].default_value = 1.3; n2.inputs["Detail"].default_value = 3
    for n in (n1, n2):
        L(tc.outputs["Object"], n.inputs["Vector"])
    r = N("ShaderNodeValToRGB"); e = r.color_ramp.elements
    c = lambda *x: (*dk.to_linear(np.array(x) / 255), 1)
    e[0].position = 0.33; e[0].color = c(112, 87, 55); e[1].position = 0.68; e[1].color = c(190, 158, 108); k = e.new(0.5); k.color = c(156, 125, 82)
    L(n1.outputs["Fac"], r.inputs[0])
    hs = N("ShaderNodeMixRGB"); hs.blend_type = "MULTIPLY"; hs.inputs[0].default_value = 0.6; L(r.outputs[0], hs.inputs[1])
    r2 = N("ShaderNodeValToRGB"); r2.color_ramp.elements[0].position = 0.35; r2.color_ramp.elements[0].color = (0.72, 0.68, 0.62, 1); r2.color_ramp.elements[1].position = 0.65
    L(n2.outputs["Fac"], r2.inputs[0]); L(r2.outputs[0], hs.inputs[2]); L(hs.outputs[0], b.inputs["Color"])
    return m


def scatter(proto, mix_, area, density, rng, coll, yaw=None, zfn=None, keep=None, scale=(0.75, 1.3)):
    """Jittered-grid placement of tufts (the engine does the same on the GPU).  proto(kind, x, y) gives the object to copy."""
    x0, y0, x1, y1 = area; st = 1 / math.sqrt(density); n = 0; tris = 0
    p = np.array(mix_, float); p /= p.sum()
    for iy in range(int((y1 - y0) / st)):
        for ix in range(int((x1 - x0) / st)):
            x, y = x0 + (ix + rng.uniform(0, 1)) * st, y0 + (iy + rng.uniform(0, 1)) * st
            if keep is not None and not keep(x, y, rng):
                continue
            src = proto(int(rng.choice(len(p), p=p)), x, y)
            o = bpy.data.objects.new("i", src.data); coll.objects.link(o)
            o.location = (x, y, 0 if zfn is None else zfn(x, y)); o.rotation_euler[2] = rng.uniform(0, 6.283) if yaw is None else rng.normal(0, yaw)
            k = rng.uniform(*scale); o.scale = (k, k, k * rng.uniform(0.92, 1.08)); n += 1; tris += len(src.data.polygons)
    return n, tris


def cam(loc, look, lens=30):
    c = bpy.data.objects.get("cam")
    if c is None:
        c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); dk.link(c)
    bpy.context.scene.camera = c; c.data.lens = lens; c.data.clip_start = 0.02; c.data.clip_end = 5000
    c.location = loc; c.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return c


def sun(az):
    """azimuth (degrees) the light comes from: 0 = +Y (in front of a camera looking up the road), 180 = behind it"""
    o = bpy.data.objects["dk_sun"]
    o.rotation_euler = (math.radians(90 - 11.5), 0, math.radians(180 - az))


EXPOSURE = 0.9                                                 # stops: a photographer would expose for the lit grass


def stage_look(names, mode="true", res=(560, 560), samples=24, tag=None, views="back,front"):
    """Each tuft alone at golden hour from the game camera, backlit and frontlit, or close up."""
    ps, lab = [], []
    for name in names:
        dk.reset(); dk.golden_hour(ground=False); bpy.context.scene.view_settings.exposure = EXPOSURE
        bpy.ops.mesh.primitive_plane_add(size=200); dk.set_material(bpy.context.object, ground_material())
        mat = preview_material("blades", BLADE_A, BLADE_O, normal=mode)
        m = load(name, 0); to_object(name, m, mat); h = max(m["V"][:, 2].max(), 0.32); d = 1.2 + 1.9 * h
        for v in views.split(","):
            az, loc, look, lens = {"back": (25, (0.0, -d, 0.35 + h * 0.75), (0.04, 0, h * 0.48), 50), "front": (205, (0.0, -d, 0.35 + h * 0.75), (0.04, 0, h * 0.48), 50),
                                   "close": (30, (0.2, -0.55 - h * 0.35, h * 0.95), (0.04, 0, h * 0.74), 50), "side": (120, (-d, 0.4, 0.35 + h * 0.75), (0.04, 0, h * 0.48), 50)}[v]
            sun(az); cam(loc, look, lens); ps.append(shoot(os.path.join(dk.WORK, f"_l{len(ps)}.png"), res, samples)); lab.append(f"{name} {v}")
    sheet(ps, os.path.join(dk.WORK, f"look_{tag or names[0]}.png"), min(4, len(ps)), lab)


def backdrop(y=70, h=13):
    """dark oak slope behind the scene, so backlit tops have something to glow against"""
    x = np.linspace(-140, 140, 57); t = h * (0.8 + 0.35 * np.sin(x * 0.045 + 1) + 0.12 * np.sin(x * 0.21))
    V = np.concatenate([np.stack([x, np.full_like(x, y), np.zeros_like(x) - 1], 1), np.stack([x, np.full_like(x, y + 25), t], 1)]); n = len(x)
    dk.set_material(dk.mesh_from_arrays("ridge", V, [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]), dk.material("ridge", color=tuple(dk.to_linear(np.array([86, 84, 54]) / 255)), rough=1.0))


def stage_clump(names, mode="true", res=(720, 480), samples=24, tag=None, views="back,front", density=11.0, yaw=0.9):
    """A clump of one species three metres off, as the rider passes it."""
    ps, lab = [], []
    for name in names:
        dk.reset(); dk.golden_hour(ground=False); bpy.context.scene.view_settings.exposure = EXPOSURE; rng = np.random.default_rng(4)
        bpy.ops.mesh.primitive_plane_add(size=300); dk.set_material(bpy.context.object, ground_material()); backdrop()
        m = load(name, 0); p = to_object(name, m, preview_material("blades", BLADE_A, BLADE_O, normal=mode)); p.hide_render = True
        coll = bpy.data.collections.new("c"); bpy.context.scene.collection.children.link(coll); h = m["V"][:, 2].max()
        scatter(lambda k, x, y: p, [1], (-1.7, -0.9, 1.7, 1.6), density, rng, coll, yaw=yaw, keep=lambda x, y, r: (x / 1.5) ** 2 + ((y - 0.3) / 1.1) ** 2 < 1 + r.normal(0, 0.12))
        for v in views.split(","):
            az, loc, look, lens = {"back": (24, (0.3, -3.6, 1.15), (0, 0, 0.44 * max(h, 0.6)), 45), "front": (205, (0.3, -3.6, 1.15), (0, 0, 0.44 * max(h, 0.6)), 45),
                                   "close": (30, (0.25, -1.75, 0.35 + h * 0.75), (0.05, 0, h * 0.62), 50)}[v]
            sun(az); cam(loc, look, lens); ps.append(shoot(os.path.join(dk.WORK, f"_c{len(ps)}.png"), res, samples)); lab.append(f"{name} {v}")
    sheet(ps, os.path.join(dk.WORK, f"clump_{tag or names[0]}.png"), 2, lab)


def stage_shape(names, res=(480, 560), lods="0,1", tag=None):
    """Silhouette and colour without light: LOD0 and LOD1 from the front and the side."""
    ps, lab = [], []
    for name in names:
        dk.reset(); mat = dk.material("b", base=BLADE_A, two_sided=True)
        for l in (int(x) for x in str(lods).split(",")):
            for o in list(bpy.data.objects):
                if o.type == "MESH":
                    bpy.data.objects.remove(o)
            m = load(name, l); to_object(name, m, mat); h = max(load(name, 0)["V"][:, 2].max(), 0.35)
            for az in (0, 90):
                dk.camera_to((0.05, 0, h * 0.5), 2.0 * h + 0.35, az, 7, 50); ps.append(shoot(os.path.join(dk.WORK, f"_s{len(ps)}.png"), res, engine="BLENDER_WORKBENCH"))
                lab.append(f"{name} LOD{l} {tri_count(m)} tris")
    sheet(ps, os.path.join(dk.WORK, f"shape_{tag or names[0]}.png"), 4, lab)


def road_scene(lod="0", mode="true", names=("grass_tall_a",), weights=(1,), density=6.0, seed=1, yaw=None, bank=True):
    """Two-lane road running up +Y, gravel shoulder, grass from the shoulder on, a cut bank rising on the right.
    lod: 0, 1, 2, or auto = the distances the game switches at."""
    dk.reset(); dk.golden_hour(ground=False); bpy.context.scene.view_settings.exposure = EXPOSURE; rng = np.random.default_rng(seed)
    gm = ground_material()

    def z(x, y):
        r = 0.05 * math.sin(x * 0.9 + 1.3 * math.sin(y * 0.31)) + 0.04 * math.sin(y * 0.8 + x * 0.4)
        k = max(0.0, x - 6.2) * 0.30 + max(0.0, -x - 7) * -0.05
        return (k if bank else 0) + r * min(1, max(0, (abs(x) - 5.2) / 2))
    xs, ys = np.linspace(-45, 45, 181), np.linspace(-6, 90, 193)
    X, Y = np.meshgrid(xs, ys); Z = np.vectorize(z)(X, Y); nx, ny = len(xs), len(ys)
    q = np.arange(nx * ny).reshape(ny, nx)
    dk.set_material(dk.mesh_from_arrays("ground", np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4)), gm)
    road = dk.mesh_from_arrays("road", [[-3.9, -6, 0.02], [3.9, -6, 0.02], [3.9, 90, 0.02], [-3.9, 90, 0.02]], [[0, 1, 2, 3]])
    dk.set_material(road, dk.material("asphalt", color=(0.12, 0.115, 0.108), rough=0.55))
    mats = [preview_material("blades", BLADE_A, BLADE_O, normal=mode)] * 2 + [preview_material("cards", CARD_A, CARD_O, cutout=True, normal="game")]; protos = {}
    for l in ((0, 1, 2) if lod == "auto" else (int(lod),)):
        for i, n in enumerate(names):
            protos[i, l] = to_object(f"{n}_{l}", load(n, l), mats[l]); protos[i, l].hide_render = True

    def proto(i, x, y):
        d = math.hypot(x - 1.9, y)
        return protos[i, (0 if d < 7.5 else 1 if d < 24 else 2) if lod == "auto" else int(lod)]
    coll = bpy.data.collections.new("field"); bpy.context.scene.collection.children.link(coll)

    def keep(x, y, r):
        e = abs(x) - 4.6 - 0.5 * math.sin(y * 0.7 + (1 if x > 0 else 4)) - 0.3 * math.sin(y * 2.1)
        return r.uniform() < float(sstep(-0.3, 1.1, e))
    n = t = 0
    for area in ((4.2, -1, 24, 42), (-24, -1, -4.2, 42)):
        a, b = scatter(proto, weights, area, density, rng, coll, yaw=yaw, zfn=z, keep=keep); n += a; t += b
    dk.log(f"field: {n} tufts, {t / 1e6:.2f} M triangles")


def stage_field(tag="a", lod="0", mode="true", names="grass_tall_a", weights="1", density=6.0, res=(800, 450), samples=24, yaw=None, shots="back,front"):
    names = names.split(","); weights = [float(x) for x in weights.split(",")]
    road_scene(lod, mode, names, weights, density, yaw=yaw); ps = []; lab = []
    for s in shots.split(","):
        az, loc, look, lens = {"back": (-22, (1.9, 0, 1.3), (4.6, 12, 0.75), 28), "front": (165, (1.9, 0, 1.3), (4.6, 12, 0.75), 28),
                               "side": (75, (1.9, 0, 1.3), (6.5, 8, 0.7), 30), "near": (-22, (3.2, 2, 1.0), (6.2, 6, 0.55), 35),
                               "far": (-22, (0.5, 0, 1.3), (5.5, 30, 0.8), 60)}[s]
        sun(az); cam(loc, look, lens); ps.append(shoot(os.path.join(dk.WORK, f"field_{tag}_{s}.png"), res, samples)); lab.append(s)
    if len(ps) > 1:
        sheet(ps, os.path.join(dk.WORK, f"field_{tag}.png"), 1, lab)


# ================================================================ export
def compact_glb(path):
    """Blades carry no normal map, so their tangents are dead weight and split vertices: drop them and weld.  A tuft is drawn
    tens of thousands of times, every vertex counts."""
    import struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n]); blob = b[20 + n + 8:]
    size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}; dt = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32}

    def arr(i):
        a = g["accessors"][i]; bv = g["bufferViews"][a["bufferView"]]; o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, dt[a["componentType"]], a["count"] * size[a["type"]], o).reshape(a["count"], -1)
    views, accs, data = [], [], bytearray()

    def add(raw, target=None):
        while len(data) % 4:
            data.append(0)
        v = {"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)}
        if target:
            v["target"] = target
        data.extend(raw); views.append(v)
        return len(views) - 1
    saved = 0
    for mesh in g["meshes"]:
        for pr in mesh["primitives"]:
            at = {k: arr(i) for k, i in pr["attributes"].items()}; old = {k: g["accessors"][i] for k, i in pr["attributes"].items()}; idx = arr(pr["indices"]).ravel().astype(np.int64)
            if "normalTexture" not in g["materials"][pr["material"]]:
                at.pop("TANGENT", None)
            key = np.concatenate([np.round(at["POSITION"], 6), np.round(at["NORMAL"], 3), np.round(at["TEXCOORD_0"], 5), np.round(at["COLOR_0"] / 65535.0, 3)] + ([np.round(at["TANGENT"], 3)] if "TANGENT" in at else []), 1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
            idx = rank[inv[idx]]; keep = first[order]; saved += len(key) - len(keep); pr["attributes"] = {}
            for k, v in at.items():
                v = v[keep]; a = {"bufferView": add(v.tobytes(), 34962), "componentType": old[k]["componentType"], "count": len(v), "type": old[k]["type"]}
                if old[k].get("normalized"):
                    a["normalized"] = True
                if k == "POSITION":
                    a["min"], a["max"] = [float(x) for x in v.min(0)], [float(x) for x in v.max(0)]
                accs.append(a); pr["attributes"][k] = len(accs) - 1
            accs.append({"bufferView": add(idx.astype(np.uint16).tobytes(), 34963), "componentType": 5123, "count": len(idx), "type": "SCALAR"}); pr["indices"] = len(accs) - 1
    for im in g["images"]:
        bv = g["bufferViews"][im["bufferView"]]; im["bufferView"] = add(blob[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
    while len(data) % 4:
        data.append(0)
    g["accessors"], g["bufferViews"], g["buffers"] = accs, views, [{"byteLength": len(data)}]
    j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    open(path, "wb").write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(data)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(data), b"BIN\0") + bytes(data))
    dk.log(f"compacted: {saved} duplicate vertices removed, {os.path.getsize(path) / 1e6:.2f} MB")


def stage_export():
    dk.reset()
    blades = dk.material("grass_blades", base=BLADE_A, orm=BLADE_O, shader="foliage", two_sided=True)
    cards = dk.material("grass_cards", base=CARD_A, normal=CARD_N, orm=CARD_O, shader="foliage", cutout=True, two_sided=True)
    objs = []
    for name in ASSETS:
        for lod in range(3):
            m = load(name, lod); o = to_object(f"{name}_LOD{lod}", m, cards if lod == 2 else blades); o.data.attributes.remove(o.data.attributes["nrm"]); objs.append(o)
            assert tri_count(m) <= BUDGET[lod], f"{o.name}: {tri_count(m)} triangles"
    compact_glb(dk.export_glb("grass.glb", objs))
    bpy.context.preferences.filepaths.save_version = 0                                     # no .blend1 backups in the repo
    for i, o in enumerate(objs):                                                           # laid out on a table for whoever opens the .blend
        o.location = ((i // 3) * 1.6, (i % 3) * 1.6, 0)
    dk.save_blend("grass.blend")


# ================================================================ command line
def main(argv):
    cmd, args = (argv[0] if argv else "all"), argv[1:]
    kw = dict(a.split("=", 1) for a in args if "=" in a); names = [a for a in args if "=" not in a] or list(MAKERS)
    num = {"density": float, "samples": int, "yaw": float}
    kw = {k: num.get(k, str)(v) for k, v in kw.items()}
    if "res" in kw:
        kw["res"] = tuple(int(x) for x in kw["res"].split("x"))
    if cmd == "all":
        make_atlas(); [build(n) for n in MAKERS]; make_cards(); stage_export()
    elif cmd == "atlas":
        make_atlas()
    elif cmd == "build":
        [build(n) for n in names]
    elif cmd == "export":
        stage_export()
    elif cmd == "cards":
        make_cards()
    elif cmd == "shape":
        stage_shape(names, **kw)
    elif cmd == "clump":
        stage_clump(names, **kw)
    elif cmd == "look":
        stage_look(names, **kw)
    elif cmd == "field":
        stage_field(**kw)
    else:
        raise SystemExit(f"unknown stage {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
