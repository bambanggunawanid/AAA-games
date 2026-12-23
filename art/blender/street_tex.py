"""Texture sheets of street.glb (see street.py), computed with fixed seeds.

    trim  2048 x 2048, 273 px/m, repeats along u every 7.5 m : weathered boards, painted steel, stone, sailcloth, hull paint, ...
    kit   2048 x 2048 atlas : billboards, signs, small pictures, plain colours
    glow  256 x 256 : colours of everything that burns
The wood, metal and concrete rows and most plain colours are those of places.glb (places_tex.py), so both files wear the same way.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import places_tex as PT
from places_tex import *

DIR = os.path.join(WORK, "street"); os.makedirs(DIR, exist_ok=True)
TRIM = layout([("bare", 164), ("brn", 109), ("tw0", 41), ("tw1", 41), ("tg", 41), ("tb", 41), ("b0", 41), ("b1", 41), ("b2", 41), ("b3", 41), ("pole", 70), ("corr", 207), ("conc", 90), ("galv", 33), ("iron", 33), ("rust", 33),
               ("rock", 180), ("sail", 120), ("sailt", 100), ("hullw", 110), ("hullb", 110), ("hullr", 50), ("sg", 41), ("sw", 41), ("sr", 41), ("sy", 41), ("rope", 33)])
KS = dict(bill_a=(0, 0, 1400, 612), bill_b=(0, 616, 1400, 612), bus_time=(1404, 0, 240, 340), bus_post=(1648, 0, 396, 340), fr_sign=(1404, 344, 640, 160), fr_p0=(1404, 508, 316, 200), fr_p1=(1724, 508, 320, 200), awn=(1404, 712, 316, 200),
          crate=(1724, 712, 320, 120), gate=(1724, 836, 320, 76), rw_beam=(1404, 916, 640, 80), rw_sign=(1404, 1000, 300, 224), bus_flag=(1708, 1000, 200, 224), buoy7=(1912, 1000, 132, 224), wallpic=(0, 1232, 600, 180), tele=(604, 1232, 180, 180),
          name_a=(788, 1376, 226, 60), name_b=(1018, 1376, 226, 60), name_c=(1248, 1376, 224, 60), vane=(1476, 1232, 340, 200), deck=(1820, 1232, 224, 200), heap_o=(0, 1440, 300, 160), heap_l=(304, 1440, 300, 160), heap_a=(608, 1440, 300, 160),
          net=(912, 1440, 240, 160), pane=(1156, 1440, 200, 160), trap=(1360, 1440, 240, 160), ash=(1604, 1440, 200, 160), ply=(0, 1830, 700, 214), emblem=(704, 1830, 200, 200), solar=(908, 1830, 200, 200))
for _i in range(6):
    KS[f"num{_i}"] = (788 + 114 * _i, 1232, 110, 140)
OLD = "red white teal cream black chrome galv rust copper terra leaf leaf2 rubber yellow straw rope lens brass blue varnish logend dark grate paper soil".split()
NEW = dict(orange=(rgb(226, 132, 40), .5, 0, 0), lemon=(rgb(228, 190, 66), .5, 0, 0), avo=(rgb(72, 88, 46), .6, 0, 0), hiviz=(rgb(224, 104, 40), .55, 0, .1), char=(rgb(44, 39, 36), .95, 0, 0), navy=(rgb(52, 66, 88), .5, 0, .2), sand=(rgb(176, 156, 122), .95, 0, 0), green=(rgb(58, 82, 70), .4, 0, .35), ivory=(rgb(226, 220, 204), .4, 0, .1))
for _i, _n in enumerate(OLD + list(NEW)):
    KS[_n] = (108 * (_i % 18), 1606 + 108 * (_i // 18), 104, 104)
GS = 256
G = dict(g_warm=(0, 0, 40, 40), g_white=(44, 0, 40, 40), g_red=(88, 0, 40, 40), g_amber=(132, 0, 40, 40), g_green=(176, 0, 40, 40), g_globe=(0, 44, 84, 60), g_lens=(88, 44, 60, 60), g_pane=(152, 44, 100, 60), flame=(0, 110, 120, 144), ember=(124, 110, 130, 144))
D = dict(coral=rgb(208, 92, 62), teal=rgb(52, 116, 118), deep=rgb(34, 70, 84), sky=rgb(236, 196, 130), sun=rgb(232, 150, 62), cream=rgb(232, 220, 192), must=rgb(222, 166, 60), ink=rgb(46, 42, 42), green=rgb(62, 92, 58), dgreen=rgb(42, 64, 48), org=rgb(226, 126, 38), pale=rgb(240, 214, 150))


def tuple8(c):
    return tuple(int(v) for v in np.clip(np.asarray(c) * 255, 0, 255))


# ------------------------------------------------------------------------------------------------------------ trim
def steel(h, col, seed, wear=0.4):
    """Painted steel: brush marks, chalk, chips with rust that runs."""
    n = fbm(h, S, 60, 2, seed, 6, 0.62); n2 = fbm(h, S, 260, 6, seed + 1, 4, 0.6); low = fbm(h, S, 9, 1, seed + 2, 4, 0.6); rs = sstep(0.60 - 0.5 * wear, 0.66 - 0.5 * wear, n + 0.35 * n2 + 0.25 * low - 0.1); c = tinted(h, S, col) * (1 + 0.05 * n + 0.04 * n2)[..., None]; c = mixc(c, col * 0.6 + 0.36, sstep(0, 0.9, low) * 0.30); halo = sstep(0.18, 0.5, n + 0.25 * low) * max(wear, 0.06)
    c = mixc(c, C_["rust"] * 1.05, halo * 0.35); c = mixc(c, lerp(C_["rust"], C_["rust2"], np.clip(0.5 + n2, 0, 1)[..., None]), rs * 0.9); return 0.0006 * n2 - 0.0009 * rs, c, 0.42 + 0.4 * rs + 0.12 * halo, 0.15 * rs


def planks_paint(h, col, seed, n, run=0.5):
    """Side of a wooden boat: n strakes, thick paint, streaks of rust below the fastenings."""
    z, c, ro, m = painted(h, S, PPM, seed, col, 0.02); y, x = grid(h, S); t = np.mod(y / h * n, 1); seam = np.exp(-(np.minimum(t, 1 - t) * h / n / 1.0) ** 2); low = fbm(h, S, 8, 1, seed + 5, 5, 0.6); c = mixc(tinted(h, S, col) * (1 + 0.05 * low)[..., None], c, 0.55 * np.ones((h, S))); c = c * (1 - 0.30 * seam)[..., None]; me = np.zeros((h, S), F32); r = rng(seed + 7)
    pts = [(q + r.normal(0, 9), (k + 0.5) * h / n) for k in range(n) for q in np.arange(30, S, 150) if r.random() < run]; c, z, ro, me = rusty_nails(c.copy(), z.copy(), ro, me, pts, seed + 8, 1.0, int(h * 0.45)); st = np.clip(gn(h, S, 120, 1, seed + 9), 0, 1) ** 2; c = mixc(c, C_["dirt"] * 0.8, st * 0.30); return z * 0.5 - 0.0014 * seam, c, np.clip(ro - 0.18, 0.3, 1), me


def cloth(h, col, seed):
    """One cloth of a sail: seam with two rows of stitches along the edge, soft creases, a few patches."""
    y, x = grid(h, S); n = fbm(h, S, 14, 2, seed, 5, 0.6); cr = fbm(h, S, 34, 3, seed + 1, 4, 0.6); sm = np.exp(-(np.minimum(y, h - 1 - y) / 2.2) ** 2); st = (np.abs(y - 5) < 0.7) & (np.mod(x, 7) < 4); c = tinted(h, S, col) * (1 + 0.035 * n + 0.03 * cr)[..., None]; c *= (1 - 0.13 * sm)[..., None]; c = np.where(st[..., None], c * 0.82, c); c = mixc(c, C_["dirt"], sstep(0.25, 1, n) * 0.16); return 0.004 * cr + 0.0010 * sm, c, np.full((h, S), 0.82, F32), np.zeros((h, S), F32)


def stone_face(h, seed):
    """Weathered sandstone; the tone drifts along u, so every stone of a wall takes another one."""
    n1 = fbm(h, S, 30, 3, seed, 6, 0.6); n2 = fbm(h, S, 160, 14, seed + 1, 5, 0.62); n3 = fbm(h, S, 11, 1, seed + 2, 3, 0.5); n4 = fbm(h, S, 17, 2, seed + 3, 3, 0.5); c = tinted(h, S, rgb(160, 143, 116)); c = mixc(c, rgb(120, 113, 102), sstep(0.0, 0.3, n3)); c = mixc(c, rgb(176, 152, 118), sstep(0.05, 0.35, n4) * 0.8); c = mixc(c, rgb(146, 104, 72), sstep(0.18, 0.6, -n4) * 0.55); c = c * (1 + 0.12 * n1 + 0.12 * n2)[..., None]
    li = sstep(0.30, 0.36, fbm(h, S, 40, 4, seed + 5, 6, 0.65)); c = mixc(c, rgb(178, 174, 142), li * 0.35); l2 = sstep(0.44, 0.50, fbm(h, S, 55, 5, seed + 6, 6, 0.65)); c = mixc(c, rgb(196, 146, 70), l2 * 0.4); c = mixc(c, rgb(84, 70, 54), sstep(0.30, 0.8, -n2 - 0.4 * n1) * 0.45); return 0.010 * n1 + 0.0055 * n2 + 0.0008 * li, c, np.full((h, S), 0.92, F32), np.zeros((h, S), F32)


def trim_sheet():
    wz, wc, wr, wm, wa = PT.wood_sheet(); hz, hc, hr, hm, ha = PT.hard_sheet(); Z = np.zeros((S, S), F32); C = tinted(S, S, C_["grey"]); R = np.full((S, S), 0.8, F32); M = np.zeros((S, S), F32); A = np.ones((S, S), F32)

    def put(name, z, c, r, m):
        y, h = TRIM[name]; a = cavity(z * PPM, scales=(1.2, 3, 8), k=(0.5, 0.4, 0.3)); i = np.arange(-1, h + 2); at = y + i; ok = (at >= 0) & (at < S); j = np.clip(i, 0, h - 1)
        for arr, v in ((Z, z * PPM), (C, c), (R, r * np.ones_like(z)), (M, m * np.ones_like(z)), (A, a)):
            arr[at[ok]] = v[j[ok]]
    for name, (y, h) in TRIM.items():
        src = (wz, wc, wr, wm, wa, WOOD_ROWS) if name in WOOD_ROWS else (hz, hc, hr, hm, ha, HARD_ROWS) if name in HARD_ROWS else None
        if src:
            y0 = src[5][name][0]; j = np.clip(y0 + np.arange(-1, h + 2), y0, y0 + h - 1); at = y + np.arange(-1, h + 2); ok = (at >= 0) & (at < S)
            for arr, v in zip((Z, C, R, M, A), src):
                arr[at[ok]] = v[j[ok]]
    h = lambda n: TRIM[n][1]
    put("rock", *stone_face(h("rock"), 31)); put("sail", *cloth(h("sail"), rgb(226, 217, 196), 41)); put("sailt", *cloth(h("sailt"), rgb(158, 78, 52), 43)); put("hullw", *planks_paint(h("hullw"), rgb(216, 210, 194), 51, 4)); put("hullb", *planks_paint(h("hullb"), rgb(66, 108, 122), 61, 4)); put("hullr", *planks_paint(h("hullr"), rgb(128, 56, 44), 71, 2, 0.1))
    for nm, col, w, sd in (("sg", rgb(66, 88, 76), 0.30, 81), ("sw", rgb(212, 210, 202), -0.6, 84), ("sr", rgb(176, 62, 44), 0.25, 87), ("sy", rgb(218, 160, 54), 0.40, 91)):
        z, *q = steel(h(nm), col, sd, w); put(nm, z * (0.25 if nm == "sw" else 1), *q)
    y, x = grid(33, S); tw = np.sin((x + y * 1.6) * 0.75); n = fbm(33, S, 50, 2, 95, 4, 0.6); put("rope", 0.0016 * tw, tinted(33, S, rgb(172, 152, 116)) * (0.86 + 0.16 * tw + 0.08 * n)[..., None], 0.92, 0.0); log("trim rows"); return Z, C, R, M, A


# ------------------------------------------------------------------------------------------------------------ pictures
class Art:
    """Flat shapes drawn three times too large."""

    def __init__(self, w, h, bg, k=3):
        self.w, self.h, self.k = w, h, k; self.im = Image.new("RGB", (w * k, h * k), tuple8(bg)); self.d = ImageDraw.Draw(self.im)

    def poly(self, p, c):
        self.d.polygon([(x * self.k, y * self.k) for x, y in p], fill=tuple8(c))

    def disc(self, x, y, r, c, ry=None):
        ry = ry or r; k = self.k; self.d.ellipse([(x - r) * k, (y - ry) * k, (x + r) * k, (y + ry) * k], fill=tuple8(c))

    def rect(self, x0, y0, x1, y1, c):
        k = self.k; self.d.rectangle([x0 * k, y0 * k, x1 * k, y1 * k], fill=tuple8(c))

    def line(self, p, c, w):
        self.d.line([(x * self.k, y * self.k) for x, y in p], fill=tuple8(c), width=max(1, int(w * self.k)), joint="curve")

    def text(self, t, x, y, font, size, c, anchor="lm", track=0.0):
        f = ImageFont.truetype(font, int(size * self.k)); k = self.k
        if track:
            L_ = sum(f.getlength(q) for q in t) + track * k * (len(t) - 1); x = x * k - (L_ / 2 if anchor[0] == "m" else L_ if anchor[0] == "r" else 0)
            for q in t:
                self.d.text((x, y * k), q, font=f, fill=tuple8(c), anchor="l" + anchor[1]); x += f.getlength(q) + track * k
        else:
            self.d.text((x * k, y * k), t, font=f, fill=tuple8(c), anchor=anchor)

    def out(self):
        return np.asarray(self.im.resize((self.w, self.h), Image.LANCZOS), F32) / 255


def curve(f, x0, x1, n=80):
    x = np.linspace(x0, x1, n); return list(zip(x, f(x)))


def board_shape(cx, cy, L_, W_, lean, n=40):
    t = np.linspace(0, 1, n); hw = W_ / 2 * np.sin(np.pi * np.clip(t, 0, 1) ** 0.86) ** 0.62; y = (0.5 - t) * L_; p = [(a, b) for a, b in zip(hw, y)] + [(-a, b) for a, b in zip(hw[::-1], y[::-1])]; c, s = math.cos(lean), math.sin(lean); return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in p]


def bill_surf(w, h):
    a = Art(w, h, D["sky"])
    for i in range(9):                                                                            # bands of evening sky
        a.rect(0, i * 34, w, i * 34 + 36, lerp(rgb(238, 206, 148), rgb(226, 142, 88), i / 8))
    sx, sy = 930, 320
    for r, c in ((250, rgb(232, 158, 92)), (205, rgb(236, 178, 100)), (160, rgb(240, 208, 132))):
        a.disc(sx, sy, r, c)
    a.poly([(0, 306)] + curve(lambda x: 306 - 46 * np.exp(-((x - 180) / 170) ** 2) - 24 * np.exp(-((x - 420) / 90) ** 2), 0, 620) + [(620, 330), (0, 330)], rgb(150, 92, 82))
    for i, (y0, am, wl, c) in enumerate(((312, 5, 210, rgb(92, 146, 142)), (356, 10, 260, rgb(70, 128, 130)), (408, 16, 330, D["teal"]), (474, 20, 420, rgb(42, 92, 102)), (548, 18, 520, D["deep"]))):
        f = lambda x: y0 - am * np.abs(np.sin(np.pi * x / wl + i * 0.9)) ** 0.7; a.poly([(0, h)] + curve(f, 0, w, 220) + [(w, h)], c); a.line(curve(lambda x: f(x) + 7, 0, w, 220), lerp(c, D["cream"], 0.35), 2.5)
    for cx, cy, L_, W_, ln, base, st in ((1130, 306, 520, 112, 0.10, D["cream"], D["coral"]), (1252, 316, 470, 108, 0.02, D["coral"], D["cream"]), (1034, 338, 430, 100, -0.06, D["must"], D["teal"])):
        p = board_shape(cx + 9, cy + 8, L_, W_, ln); a.poly(p, D["deep"] * 0.8); a.poly(board_shape(cx, cy, L_, W_, ln), base); s = math.sin(ln); a.line([(cx + s * L_ * 0.47, cy - L_ * 0.47), (cx - s * L_ * 0.47, cy + L_ * 0.47)], base * 0.72, 2)
        for q, ww in ((-0.12, 16), (-0.07, 6)):
            y = cy + q * L_; x = cx - s * q * L_; a.poly([(x - W_ * 0.485, y + 26), (x + W_ * 0.485, y - 12), (x + W_ * 0.485, y - 12 + ww), (x - W_ * 0.485, y + 26 + ww)], st)
    a.text("PALOMA POINT", 64, 96, INTERM, 44, D["ink"], track=9); a.text("SURF WORKS", 58, 194, INTERI, 134, D["cream"] * 0.35, track=-1); a.text("SURF WORKS", 52, 188, INTERI, 134, D["coral"] * 0.98, track=-1)
    a.text("Boards shaped by hand since the last big swell", 66, 284, CALADEA, 35, D["ink"]); a.text("RENTALS   REPAIRS   HOT COFFEE", 62, 508, INTERM, 36, D["cream"], track=4); a.text("2 miles  -  turn at the pier", 64, 562, CALADEA, 34, D["pale"]); return a.out()


def bill_citrus(w, h):
    a = Art(w, h, rgb(240, 222, 176))
    for i in range(24):                                                                           # rays behind the hills
        q = math.pi * (i + 0.5) / 24
        if i % 2:
            a.poly([(980, 330), (980 + 1500 * math.cos(q - 0.065), 330 - 1500 * math.sin(q - 0.065)), (980 + 1500 * math.cos(q + 0.065), 330 - 1500 * math.sin(q + 0.065))], rgb(238, 206, 140))
    a.poly([(0, h)] + curve(lambda x: 320 - 54 * np.sin(x / 260 + 0.4) - 22 * np.sin(x / 97), 0, w, 200) + [(w, h)], rgb(196, 150, 86)); a.poly([(0, h)] + curve(lambda x: 372 - 34 * np.sin(x / 210 + 2.2), 0, w, 200) + [(w, h)], rgb(140, 138, 78)); a.poly([(0, h)] + curve(lambda x: 420 + 14 * np.sin(x / 300), 0, w, 120) + [(w, h)], rgb(168, 124, 74)); r = rng(3)
    for k in range(5):                                                                            # rows of trees that come towards you
        y = 430 + 14 * k + 9 * k * k; s = 15 + 9 * k
        for x in np.arange(-20 + 13 * k, w + 40, s * 2.25):
            a.disc(x, y + s * 0.85, s * 1.02, rgb(118, 84, 54), s * 0.26); a.disc(x, y, s, D["dgreen"]); a.disc(x - s * 0.16, y - s * 0.18, s * 0.78, D["green"])
            for _ in range(4 + k):
                q, e = r.random() * 6.28, r.random() ** 0.5 * s * 0.78; a.disc(x + q * 0 + e * math.cos(q), y + e * math.sin(q), 1.6 + 0.9 * k, D["org"])
    cx, cy, R0 = 1120, 268, 236                                                                   # half an orange, cut open, and one leaf
    a.disc(cx + 10, cy + 12, R0, rgb(150, 98, 48)); a.disc(cx, cy, R0, D["org"]); a.disc(cx, cy, R0 - 15, rgb(242, 220, 168)); a.disc(cx, cy, R0 - 30, rgb(240, 196, 116))
    for i in range(10):
        q = 2 * math.pi * i / 10 + 0.15; e = 0.27; p = [(cx + 22 * math.cos(q), cy + 22 * math.sin(q))] + [(cx + (R0 - 40) * math.cos(q + t), cy + (R0 - 40) * math.sin(q + t)) for t in np.linspace(-e, e, 9)]; a.poly(p, rgb(232, 142, 44)); a.poly([(cx + (60 + 0 * i) * math.cos(q), cy + 60 * math.sin(q))] + [(cx + (R0 - 58) * math.cos(q + t), cy + (R0 - 58) * math.sin(q + t)) for t in np.linspace(-e * 0.55, e * 0.3, 6)], rgb(240, 166, 70))
    t = np.linspace(0, 1, 24); a.poly([(890 + 190 * q, 74 - 46 * math.sin(math.pi * q) - 20 * q) for q in t] + [(890 + 190 * q, 74 + 38 * math.sin(math.pi * q) - 20 * q) for q in t[::-1]], D["green"]); a.line([(890, 74), (1080, 54)], rgb(130, 150, 90), 3)
    a.text("SUNHOLLOW", 58, 116, INTERB, 118, D["dgreen"], track=-1); a.text("Groves", 396, 218, CALADEA, 118, D["org"]); a.text("ORANGES  LEMONS  HONEY", 62, 214 - 6, INTERM, 22, D["dgreen"], track=1); a.text("picked this morning", 62, 246, CALADEA, 29, rgb(120, 78, 44))
    a.poly([(0, 546), (560, 546), (600, 579), (560, 612), (0, 612)], D["dgreen"]); a.text("FARM STAND AHEAD", 60, 580, INTERB, 40, D["pale"], track=2); return a.out()


def aged(c, seed, bleach=0.30, dirt=0.35, sheets=0, runs=0.5):
    """Sun, dust from below, rust from the top edge, joints between pasted sheets, a few places where the paper has let go."""
    h, w = c.shape[:2]; y, x = grid(h, w); n = fbm(h, w, w / 160, h / 160, seed, 6, 0.6); n2 = fbm(h, w, w / 9, h / 9, seed + 1, 4, 0.6); c = c * (1 + 0.05 * n2 + 0.05 * n)[..., None]; c = mixc(c, rgb(226, 212, 184), np.clip(0.4 + 0.8 * n, 0, 1) * bleach)
    if sheets:
        q = np.mod(x, w / sheets); e = np.minimum(q, w / sheets - q); hh = np.abs(y - h * 0.5); c = c * (1 - 0.30 * np.exp(-(e / 0.8) ** 2) - 0.18 * np.exp(-(hh / 0.8) ** 2))[..., None]; off = np.sin(np.floor(x / (w / sheets)) * 12.9 + 9 * (y > h / 2)) * 0.022; c = c * (1 + off)[..., None]; peel = sstep(0.68, 0.71, n + 0.62 * np.exp(-e / 7) * (0.3 + n2) + 0.4 * np.exp(-hh / 7) * n2 + 0.25 * np.exp(-np.minimum(y, h - 1 - y) / 8)); c = mixc(c, rgb(170, 158, 138), peel * 0.9)
    c = mixc(c, C_["dirt"] * 0.85, sstep(0.55, 1.1, y / h + 0.22 * n) * dirt); st = np.clip(gn(h, w, w / 14, 1, seed + 3), 0, 1) ** 1.5 * np.exp(-y / (h * 0.45)); c = mixc(c, C_["rust"], st * runs); return c


def panel(w, h, bg, seed, items, rim=None, **kw):
    """Small sign: items = (text, y, font, size, colour[, x])."""
    a = Art(w, h, bg)
    if rim is not None:
        a.rect(5, 5, w - 6, h - 6, rim); a.rect(10, 10, w - 11, h - 11, bg)
    for t, y, f, s, c, *q in items:
        a.text(t, q[0] if q else w / 2, y, f, s, c, "mm")
    return aged(a.out(), seed, **kw)


def heap(h, w, col, seed, size):
    """Fruit seen from above: round shapes over each other, each with its own light side."""
    y, x = grid(h, w); r = rng(seed); z = np.full((h, w), -1.0, F32); c = tinted(h, w, col * 0.25); m = int(h * w / size ** 2 * 4.0)
    for i in range(m):
        cx, cy, e = r.random() * w, r.random() * h, size * (0.52 + 0.1 * r.random()); d2 = ((x - cx) / e) ** 2 + ((y - cy) / e) ** 2; q = np.sqrt(np.clip(1 - d2, 0, 1)) + i / m * 0.7; on = (d2 < 1) & (q > z); s = (0.55 + 0.55 * np.sqrt(np.clip(1 - d2, 0, 1))) * (1 + 0.10 * r.normal()); z = np.where(on, q, z); c = np.where(on[..., None], (col * s[..., None]) * (1 + 0.05 * r.normal(size=3)), c)
    return c


def kit_sheet():
    KZ, KC, KR, KM, KA = PT.kit_sheet(); H = 2048; C = tinted(H, H, rgb(140, 132, 118)); R = np.full((H, H), 0.8, F32); M = np.zeros((H, H), F32); A = np.ones((H, H), F32); sz = lambda n: (KS[n][3], KS[n][2])

    def put(name, c, r=0.75, m=0.0, a=1.0):
        x, y, w, h = KS[name]; sl = (slice(y, y + h), slice(x, x + w)); C[sl] = np.clip(c, 0, 1); R[sl] = r; M[sl] = m; A[sl] = a
    put("bill_a", aged(bill_surf(1400, 612), 11, 0.16, 0.30, 7), 0.72); put("bill_b", aged(bill_citrus(1400, 612), 21, 0.14, 0.32, 7), 0.72); log("billboards")
    for n in OLD:
        x, y, _, _ = K[n]; X, Y, w, h = KS[n]; s = (slice(y + 13, y + 117), slice(x + 13, x + 117)); d = (slice(Y, Y + h), slice(X, X + w)); C[d], R[d], M[d], A[d] = KC[s], KR[s], KM[s], KA[s]
    for i, (n, (col, ro, me, ru)) in enumerate(NEW.items()):
        q = fbm(104, 104, 4, 4, 500 + i, 6, 0.62); q2 = fbm(104, 104, 24, 24, 540 + i, 3, 0.6); rs = sstep(0.2, 0.6, q) * ru; put(n, mixc(tinted(104, 104, col, 0.09, q) * (1 + 0.06 * q2)[..., None], C_["rust"], rs * 0.8), ro + 0.35 * rs, me)
    ink, cream = D["ink"], D["cream"]
    h, w = sz("bus_time"); a = Art(w, h, rgb(214, 208, 190)); a.rect(0, 0, w, 58, D["teal"]); a.text("COAST LINE 7", w / 2, 29, INTERB, 27, cream, "mm"); a.text("Salt Creek - Pier", w / 2, 76, CALADEA, 20, ink, "mm"); r = rng(5)
    for i in range(11):
        y = 104 + i * 20; a.rect(14, y - 9, w - 14, y + 9, rgb(200, 192, 172) if i % 2 else rgb(214, 208, 190)); t = 6 * 60 + 12 + i * 72; a.text("  ".join(f"{(t + q * 23) // 60 % 24:02d}:{(t + q * 23) % 60:02d}" for q in range(3)), w / 2, y, INTERM, 14, ink, "mm")
    put("bus_time", aged(a.out(), 31, 0.25, 0.2, runs=0.1), 0.5)
    h, w = sz("bus_post"); a = Art(w, h, rgb(66, 112, 122)); a.poly([(0, 230)] + curve(lambda x: 214 - 30 * np.sin(x / 60) - 12 * np.sin(x / 21), 0, w) + [(w, h), (0, h)], rgb(208, 150, 80)); a.disc(w / 2, 150, 58, rgb(240, 206, 130)); a.poly([(0, 270)] + curve(lambda x: 258 + 10 * np.sin(x / 40), 0, w) + [(w, h), (0, h)], rgb(150, 82, 56)); a.poly([(150, h), (246, h), (206, 236), (200, 236)], rgb(74, 66, 64)); a.line([(198, h), (203, 238)], D["must"], 3); a.text("DUSKLINE", w / 2, 40, INTERI, 58, cream, "mm"); a.text("COAST RACE", w / 2, 78, INTERM, 23, D["pale"], "mm", 6); a.text("this Sunday, down to the beach", w / 2, 318, CALADEA, 22, cream, "mm"); put("bus_post", aged(a.out(), 33, 0.22, 0.15, runs=0.05), 0.6)
    h, w = sz("fr_sign"); a = Art(w, h, rgb(226, 212, 176)); a.rect(6, 6, w - 7, h - 7, D["green"]); a.rect(11, 11, w - 12, h - 12, rgb(228, 214, 180)); [(a.disc(x, 80, 48, rgb(196, 98, 34)), a.disc(x - 3, 77, 46, D["org"]), a.poly([(x, 34), (x + 46, 12), (x + 30, 44)], D["green"])) for x in (70, w - 70)]; a.text("Sweet Citrus", w / 2, 66, CALADEA, 74, D["dgreen"], "mm"); a.text("SUNHOLLOW GROVES", w / 2, 126, INTERM, 25, rgb(176, 80, 44), "mm", 6); put("fr_sign", aged(a.out(), 35, 0.20, 0.25, runs=0.3), 0.8)
    put("fr_p0", panel(316, 200, rgb(206, 190, 156), 37, (("ORANGES", 58, INTERB, 52, D["org"] * 0.92), ("5 for $1", 130, CALADEA, 76, ink)), dirt=0.2)); put("fr_p1", panel(320, 200, rgb(60, 66, 60), 39, (("lemons  25c", 48, CALADEA, 42, cream), ("avocados  40c", 100, CALADEA, 42, cream), ("honey  $2", 152, CALADEA, 42, D["pale"])), dirt=0.2, bleach=0.1))
    h, w = sz("awn"); y, x = grid(h, w); s = np.mod(np.floor(x / (w / 6)), 2); n = fbm(h, w, 6, 5, 41, 5, 0.6); c = np.where(s[..., None] > 0, rgb(222, 208, 176), rgb(196, 98, 50)) * (1 + 0.06 * n)[..., None]; put("awn", mixc(c, rgb(214, 190, 150), sstep(-0.2, 0.9, n) * 0.35), 0.9)
    h, w = sz("crate"); c = tinted(h, w, rgb(170, 136, 94)); y, x = grid(h, w); q = gn(h, w, 5, h / 3, 44); c = c * (1 + 0.12 * q - 0.5 * (np.minimum(np.mod(y, 40), 40 - np.mod(y, 40)) < 2.2))[..., None]; c = mixc(c, rgb(140, 62, 40), text_cov("SUNHOLLOW", w, h, INTERB, 40) * sstep(-0.5, 0.0, fbm(h, w, 12, 6, 45, 5, 0.6)) * 0.85); put("crate", c, 0.85)
    put("gate", panel(320, 76, rgb(214, 206, 184), 47, (("PLEASE SHUT THE GATE", 38, INTERB, 24, ink),), rim=rgb(150, 60, 46), dirt=0.2, runs=0.7), 0.5)
    h, w = sz("rw_beam"); y, x = grid(h, w); n = fbm(h, w, 14, 3, 49, 5, 0.6); s = np.mod((x - y) / 80, 1) < 0.5; c = np.where(s[..., None], rgb(222, 98, 40), rgb(222, 218, 206)); hx = (np.sin(x * 0.9) * np.sin(y * 0.9))[..., None]; c = c * (1 + 0.03 * hx + 0.05 * n[..., None]); sc = sstep(0.32, 0.38, n + 0.3 * fbm(h, w, 60, 8, 50, 4)); put("rw_beam", mixc(mixc(c, rgb(170, 150, 122), sc * 0.35), C_["dirt"], sstep(0, 1, n) * 0.25), 0.42)
    h, w = sz("rw_sign"); a = Art(w, h, rgb(222, 106, 42)); a.rect(6, 6, w - 7, h - 7, ink); a.rect(12, 12, w - 13, h - 13, rgb(226, 110, 44)); a.text("ROAD", w / 2, 60, INTERB, 62, ink, "mm"); a.text("WORK", w / 2, 116, INTERB, 62, ink, "mm"); a.text("RIDE SLOW", w / 2, 180, INTERB, 36, ink, "mm"); put("rw_sign", aged(a.out(), 51, 0.12, 0.35, runs=0.2), 0.45)
    h, w = sz("bus_flag"); a = Art(w, h, D["teal"]); a.rect(6, 6, w - 7, h - 7, cream); a.rect(11, 11, w - 12, h - 12, D["teal"]); a.disc(w / 2, 82, 56, cream); a.rect(w / 2 - 34, 50, w / 2 + 34, 100, D["deep"]); a.rect(w / 2 - 28, 57, w / 2 - 3, 76, cream); a.rect(w / 2 + 3, 57, w / 2 + 28, 76, cream); a.disc(w / 2 - 20, 101, 9, D["deep"]); a.disc(w / 2 + 20, 101, 9, D["deep"]); a.text("BUS 7", w / 2, 168, INTERB, 50, cream, "mm"); a.text("Salt Creek", w / 2, 203, CALADEA, 21, D["pale"], "mm"); put("bus_flag", aged(a.out(), 53, 0.15, 0.1, runs=0.5), 0.45)
    h, w = sz("buoy7"); y, x = grid(h, w); n = fbm(h, w, 4, 7, 55, 6, 0.6); c = tinted(h, w, rgb(178, 60, 44), 0.12, n); c = mixc(c, rgb(214, 128, 104), sstep(0, 0.8, n) * 0.35); c = mixc(c, cream, text_cov("7", w, h, INTERB, 130, shift=(0, -20))); c = mixc(c, C_["rust2"], sstep(0.35, 0.7, n + 0.5 * y / h - 0.1)); put("buoy7", mixc(c, rgb(220, 216, 200), sstep(0.3, 0.7, np.clip(gn(h, w, 9, 1, 56), 0, 1)) * np.exp(-y / 60) * 0.8), 0.6)
    h, w = sz("wallpic"); r = rng(57); c = tinted(h, w, rgb(64, 55, 45)); ao = np.full((h, w), 0.4, F32); y, x = grid(h, w); n = fbm(h, w, w / 12, h / 12, 58, 5, 0.6); n2 = fbm(h, w, w / 30, h / 30, 59, 3, 0.6) * 2.6; pal = np.array([rgb(160, 143, 116), rgb(122, 115, 103), rgb(176, 152, 118), rgb(146, 116, 88), rgb(154, 142, 122)]); e = np.concatenate([[0, 23], 23 + np.cumsum(r.uniform(.8, 1.2, 6)) / 6 * 157]); e[-1] = h      # rough courses, the coping on top; 200 px/m
    for i, (y0, y1) in enumerate(zip(e[:-1], e[1:])):
        x0 = -r.random() * 30
        while x0 < w:
            x1 = x0 + r.uniform(36, 82) * (1.4 if i == 0 else 1); d = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)) + n2 - 1.2; cx = np.clip(np.maximum(np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + 9, 0), 0, 9); cy = np.maximum(np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + 9, 0); d = np.minimum(d, 9 - np.hypot(cx, cy) + n2); m = sstep(0, 2.5, d); q = pal[r.integers(0, 5)] * r.uniform(.9, 1.1); sh = 0.80 + 0.26 * np.clip(d / 9, 0, 1) - 0.10 * (y - y0) / (y1 - y0); on = (x >= x0) & (x < x1) & (y >= y0) & (y < y1); c = np.where(on[..., None], mixc(c, q * (sh * (1 + 0.14 * n))[..., None], m), c); ao = np.where(on, 0.4 + 0.6 * m, ao); x0 = x1
    put("wallpic", c, 0.92, 0, ao)
    h, w = sz("tele"); a = Art(w, h, rgb(60, 62, 62)); a.disc(w / 2, h / 2, 82, rgb(178, 148, 84)); a.disc(w / 2, h / 2, 76, D["deep"]); a.text("OCEAN", w / 2, 62, INTERB, 30, cream, "mm"); a.text("VIEW", w / 2, 92, INTERB, 30, cream, "mm"); a.text("25c", w / 2, 128, CALADEA, 34, D["pale"], "mm"); put("tele", aged(a.out(), 59, 0.1, 0.1, runs=0.3), 0.4, 0.2)
    for i, (t, col) in enumerate((("104", rgb(150, 152, 150)), ("108", rgb(170, 62, 48)), ("112", rgb(74, 122, 122)), ("116", rgb(212, 206, 190)), ("120", rgb(62, 82, 68)), ("124", rgb(204, 158, 70)))):
        put(f"num{i}", panel(110, 140, col, 61 + i, ((t, 78, INTERB, 36, ink if i in (0, 3, 5) else cream),), dirt=0.3, runs=0.8), 0.5, 0.0)
    for i, (t, f, bg, c) in enumerate((("Marisol", CALADEA, rgb(66, 108, 122), cream), ("Grey Tern", CALADEA, rgb(214, 208, 192), D["deep"]), ("SC 412", INTERB, rgb(66, 108, 122), cream))):
        put(f"name_{'abc'[i]}", panel(KS[f"name_{'abc'[i]}"][2], 60, bg, 71 + i, ((t, 29, f, 42, c),), dirt=0.1, bleach=0.12, runs=0.3), 0.5)
    h, w = sz("vane"); a = Art(w, h, rgb(172, 170, 162)); a.text("AGUA", w * 0.55, 76, INTERB, 78, rgb(168, 58, 44), "mm"); a.text("CLARA", w * 0.55, 146, INTERB, 64, rgb(168, 58, 44), "mm"); put("vane", aged(a.out(), 75, 0.25, 0.1, runs=0.8), 0.55, 0.25)
    h, w = sz("deck"); y, x = grid(h, w); q = gn(h, w, 28, 3, 77); t = np.mod(x, 14); c = tinted(h, w, rgb(158, 134, 104)) * (1 + 0.10 * q + 0.08 * np.sin(np.floor(x / 14) * 7.3))[..., None]; put("deck", np.where((t < 1.6)[..., None], c * 0.45, c), 0.8)
    put("heap_o", heap(160, 300, rgb(230, 134, 42), 81, 26), 0.55); put("heap_l", heap(160, 300, rgb(230, 192, 72), 82, 23), 0.55); put("heap_a", heap(160, 300, rgb(82, 98, 52), 83, 27), 0.6)
    h, w = sz("net"); c = tinted(h, w, rgb(50, 72, 68)); y, x = grid(h, w); wx = x + 7 * gn(h, w, 5, 4, 85); wy = y + 7 * gn(h, w, 5, 4, 86); g = np.minimum(np.abs(np.mod(wx + wy, 11) - 5.5), np.abs(np.mod(wx - wy, 11) - 5.5)); c = mixc(c, rgb(112, 140, 122), sstep(1.6, 0.4, g)); q = fbm(h, w, 5, 4, 87, 4); put("net", c * (0.9 + 0.7 * q)[..., None], 0.95)
    h, w = sz("pane"); y, x = grid(h, w); q = fbm(h, w, 4, 3, 89, 4, 0.6); c = lerp(rgb(98, 118, 130), rgb(40, 46, 50), sstep(0.1, 0.8, y / h + 0.2 * q)[..., None]); e = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)); put("pane", mixc(c, rgb(60, 56, 50), sstep(9, 6, e)), 0.12 + 0.4 * (e < 8))
    h, w = sz("trap"); y, x = grid(h, w); g = (np.mod(x, 13) < 2.6) | (np.mod(y, 13) < 2.6); fr = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)) < 7; c = np.where(g[..., None], rgb(142, 128, 92), rgb(48, 44, 38)); put("trap", np.where(fr[..., None], rgb(132, 104, 72), c), 0.9, 0, np.where(g | fr, 1.0, 0.5))
    h, w = sz("ash"); y, x = grid(h, w); q = fbm(h, w, 8, 7, 91, 6, 0.65); d = np.hypot(x / w - 0.5, y / h - 0.5) * 2; c = lerp(rgb(150, 144, 136), rgb(48, 43, 40), sstep(-0.25, 0.25, q)[..., None]); put("ash", mixc(c, rgb(112, 90, 66), sstep(0.7, 1.0, d + 0.3 * q)), 0.97)
    h, w = sz("ply"); y, x = grid(h, w); q = gn(h, w, 7, 26, 93, (fbm(h, w, 5, 3, 94, 3) * 0.03, np.zeros((h, w), F32))); c = tinted(h, w, rgb(138, 120, 98)) * (1 + 0.14 * q)[..., None]; e = np.mod(x, w / 4); c = c * (1 - 0.5 * (np.minimum(e, w / 4 - e) < 1.2))[..., None]; put("ply", aged(c, 95, 0.12, 0.3, runs=0.5), 0.9)
    h, w = sz("emblem"); a = Art(w, h, rgb(224, 215, 194)); a.disc(100, 118, 60, rgb(196, 92, 50)); a.rect(20, 120, 180, 190, rgb(224, 215, 194)); a.poly([(94, 124), (106, 124), (138, 188), (62, 188)], rgb(70, 90, 100)); a.text("27", 100, 32, INTERB, 44, rgb(70, 90, 100), "mm"); put("emblem", aged(a.out(), 97, 0.12, 0.05, runs=0), 0.8)
    h, w = sz("solar"); y, x = grid(h, w); g = (np.mod(x, 40) < 2) | (np.mod(y, 40) < 2); fr = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)) < 8; put("solar", np.where(fr[..., None], rgb(150, 150, 146), np.where(g[..., None], rgb(120, 126, 132), rgb(40, 48, 66))), 0.2, 0.0); log("pictures"); return C, R, M, A


def glow_sheet():
    g = np.zeros((GS, GS, 3), F32)

    def put(n, v):
        x, y, w, h = G[n]; x1, y1 = min(GS, x + w + 4), min(GS, y + h + 4); v = np.asarray(v, F32); g[y:y1, x:x1] = v if v.ndim == 1 else np.pad(v, ((0, y1 - y - h), (0, x1 - x - w), (0, 0)), "edge")
    for n, c in dict(g_warm=(1, 0.72, 0.38), g_white=(1, 0.90, 0.72), g_red=(1, 0.13, 0.06), g_amber=(1, 0.55, 0.12), g_green=(0.12, 0.9, 0.45)).items():
        put(n, c)
    y, x = grid(60, 84); d = np.hypot((x - 42) / 42, (y - 30) / 30); put("g_globe", np.array([1, 0.86, 0.60], F32) * (0.95 - 0.25 * np.clip(d, 0, 1))[..., None]); y, x = grid(60, 60); d = np.hypot(x - 30, y - 30) / 30; put("g_lens", np.array([1, 0.93, 0.78], F32) * (1.0 - 0.35 * np.clip(d, 0, 1) - 0.06 * (np.mod(x, 7) < 1.5))[..., None])
    y, x = grid(60, 100); d = np.hypot((x - 50) / 50, (y - 40) / 44); put("g_pane", lerp(np.array([1, 0.84, 0.56], F32), np.array([0.62, 0.33, 0.12], F32), sstep(0.15, 1.0, d)[..., None]))
    y, x = grid(144, 120); v = 1 - y / 144; q = gn(144, 120, 9, 2, 5) + 0.5 * gn(144, 120, 20, 4, 6); t = np.clip(v + 0.16 * q, 0, 1); k = np.array([0, 0.22, 0.5, 0.78, 1.0]); cols = np.array([(1, 0.66, 0.22), (1, 0.80, 0.40), (0.95, 0.52, 0.12), (0.66, 0.24, 0.045), (0.34, 0.08, 0.02)]); put("flame", np.stack([np.interp(t, k, cols[:, i]) for i in range(3)], -1))
    q = fbm(144, 130, 12, 12, 7, 5, 0.65); put("ember", lerp(np.array([0.10, 0.03, 0.02], F32), np.array([1.0, 0.34, 0.06], F32), sstep(-0.1, 0.45, q)[..., None])); return g


def stage_tex(which=("trim", "kit", "glow")):
    for n in which:
        t = time.time()
        if n == "glow":
            save_img(f"{DIR}/glow_a.webp", glow_sheet(), 90); continue
        if n == "trim":
            z, c, r, m, a = trim_sheet(); save_normal(f"{DIR}/trim_n.jpg", normals(z), 80)
        else:
            c, r, m, a = kit_sheet()
            np.save(f"{DIR}/kit_c.npy", c.astype(np.float16))
        save_img(f"{DIR}/{n}_a.webp", np.clip(c, 0.10, 0.94), 86); h, w = r.shape; save_img(f"{DIR}/{n}_o.jpg", np.stack([a, np.clip(r, 0.12, 1), m], -1).reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)), 82); log(f"{n} {time.time() - t:.1f}s")
    log({f: os.path.getsize(f"{DIR}/{f}") // 1024 for f in sorted(os.listdir(DIR)) if f.endswith(("webp", "jpg"))})


if __name__ == "__main__":
    stage_tex(sys.argv[1:] or ("trim", "kit", "glow"))
