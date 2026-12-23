"""Texture sheets of places.glb (see places.py).  All of them are computed here, with fixed seeds.

    wood  2048 x 2048, 273 px/m, repeats along u every 7.5 m : lap siding, barn boards, trim boards, beams
    hard  2048 x 2048, 273 px/m, repeats along u every 7.5 m : roofs, stucco, plaster, brick, stone, concrete, metals
    kit   2048 x 1024 atlas : doors, pumps, signs, goods, plain colours
    panes 1024 x 1024 atlas, twice with the same layout : what a window shows by day (glass, alpha) and at night (glow)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import *                       # shared noise, mesh and preview toolkit
import village as VL
from village import timber, painted, round_edges, text_cov, CALADEA, INTERB, INTERI, INTERM
from PIL import ImageDraw, ImageFont

OUT = os.path.join(WORK, "places"); os.makedirs(OUT, exist_ok=True)
S = 2048; REP = 7.5; PPM = S / REP
C_ = dict(white=rgb(214, 208, 193), sage=rgb(150, 161, 140), green=rgb(62, 82, 68), brown=rgb(98, 72, 50), red=rgb(132, 58, 44), grey=rgb(133, 119, 101), dirt=rgb(150, 126, 94), rust=rgb(128, 76, 44), rust2=rgb(92, 56, 38), ink=rgb(44, 38, 36), teal=rgb(74, 132, 130), sred=rgb(166, 48, 38), cream=rgb(224, 211, 184), yellow=rgb(222, 166, 60))


def layout(rows, gap=3):
    d, y = {}, 0
    for n, h in rows:
        d[n] = (y, h); y += h + gap
    assert y - gap <= S, y
    return d


WOOD_ROWS = layout([("lapw", 246), ("lapwd", 123), ("laps", 246), ("lapsd", 123), ("brn", 218), ("red", 273), ("bare", 273), ("tw0", 41), ("tw1", 41), ("tw2", 41), ("tg", 41), ("tb", 41), ("b0", 41), ("b1", 41), ("b2", 41), ("b3", 41), ("pole", 70), ("end", 40)])
HARD_ROWS = layout([("shake", 229), ("comp", 229), ("corr", 207), ("stuc", 218), ("stucd", 109), ("lime", 218), ("brick", 164), ("stone", 164), ("conc", 137), ("flute", 68), ("enam", 109), ("galv", 33), ("iron", 33), ("rust", 33)])

K = dict(d_farm=(0, 0, 228, 520), d_screen=(232, 0, 228, 520), d_ranch=(464, 0, 228, 520), d_cabin=(696, 0, 228, 520), d_metal=(928, 0, 228, 520), d_diner=(1160, 0, 228, 520), d_garage=(1392, 0, 652, 330), band=(1392, 334, 400, 186), post0=(1796, 334, 120, 186), post1=(1920, 334, 124, 186),
         pump=(0, 524, 180, 420), ice=(184, 524, 300, 220), price=(488, 524, 200, 220), menu=(692, 524, 180, 220), louvre=(876, 524, 200, 220), meter=(1080, 524, 140, 220), goods=(1224, 524, 400, 220), stripe=(1628, 524, 200, 220), badge=(1832, 524, 212, 220))
SW = ["red", "white", "teal", "cream", "black", "chrome", "galv", "rust", "copper", "terra", "soil", "leaf", "leaf2", "bloom", "rubber", "yellow", "straw", "rope", "lens", "cushion", "brass", "blue", "varnish", "logend", "redlime", "dark", "grate", "paper"]
K["leafd"] = (0, 948, 180, 72)
for _i, _n in enumerate(SW):
    K[_n] = (184 + 133 * (_i % 14), 748 + 133 * (_i // 14), 130, 130)
P = dict(sash0=(0, 0, 200, 300), sash1=(204, 0, 200, 300), sash2=(408, 0, 200, 300), sash3=(612, 0, 200, 300), small0=(816, 0, 200, 148), small1=(816, 152, 200, 148), pic0=(0, 304, 420, 270), pic1=(424, 304, 420, 270), port=(848, 304, 172, 270), din0=(0, 578, 510, 250), din1=(514, 578, 510, 250), shop=(0, 832, 400, 188), dusty=(404, 832, 200, 188), clear=(608, 832, 90, 90),
         g_warm=(702, 832, 44, 44), g_white=(750, 832, 44, 44), g_red=(798, 832, 44, 44), g_cyan=(846, 832, 44, 44), g_pink=(894, 832, 44, 44), g_amber=(942, 832, 44, 44), g_globe=(702, 880, 90, 90), g_milk=(1018 - 28, 832, 30, 44), g_box=(796, 880, 220, 90))
PS = 1024


def grid(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(F32); return y, x


def tinted(h, w, col, k=0.05, n=None):
    c = np.empty((h, w, 3), F32); c[:] = col
    return c if n is None else c * (1 + k * n)[..., None]


def rusty_nails(c, z, ro, me, pts, seed, size=1.3, run=26, col=None):
    """Heads at pixel positions with a run of rust down the picture."""
    r = rng(seed); h, w = z.shape
    for x, y in pts:
        x, y = int(x + r.normal(0, 1.5)), int(y + r.normal(0, 1)); L_ = int(run * (0.4 + r.random() * 1.3)); y1 = min(h, y + L_)
        if not (4 < x < w - 5 and 1 <= y < h - 2):
            continue
        yy, xx = np.mgrid[max(0, y - 3):y1, x - 4:x + 5]; m = np.where(yy >= y, np.exp(-(yy - y) / (L_ * 0.45)), 0) * np.exp(-((xx - x) / (1.2 + 0.03 * (yy - y))) ** 2) * (0.25 + 0.5 * r.random()); d = np.hypot(xx - x, yy - y); sl = (slice(max(0, y - 3), y1), slice(x - 4, x + 5))
        c[sl] = mixc(c[sl], C_["rust"], m); hd = sstep(size + 0.5, size - 0.3, d.astype(F32)); c[sl] = mixc(c[sl], C_["rust2"], hd * 0.8); z[sl] += 0.0010 * hd; me[sl] = np.maximum(me[sl], hd * 0.3)
    return c, z, ro, me


def lap(h, n, col, seed, wear, dirty=False):
    """Lap siding seen from the front: every board leans out at its foot and shades the next one."""
    Z, C, R, A = np.zeros((h, S), F32), np.zeros((h, S, 3), F32), np.zeros((h, S), F32), np.ones((h, S), F32); M = np.zeros((h, S), F32); e = np.round(np.linspace(0, h, n + 1)).astype(int); r = rng(seed); low = fbm(h, S, 7, 1, seed + 3, 5, 0.6)
    for i in range(n):
        a, b = e[i], e[i + 1]; k = b - a; z, c, ro, m = painted(k, S, PPM, seed + 31 * i, col * (0.97 + 0.06 * r.random()), wear + 0.10 * r.random()); t = ((np.arange(k) + 0.5) / k)[:, None]; z = z + 0.013 * t
        for j in r.choice(np.arange(60, S - 60), 2, replace=False):                    # butt joints
            z[:, j:j + 2] -= 0.004; c[:, j:j + 2] *= 0.45; c = c.copy()
        sh = np.exp(-np.arange(k) / 2.2)[:, None]; Z[a:b], C[a:b], R[a:b] = z, c * (1 - 0.45 * sh)[..., None], ro; A[a:b] = (1 - 0.55 * np.exp(-np.arange(k) / 4.5))[:, None]
    pts = [(x, e[i + 1] - 6) for i in range(n) for x in np.arange(20 + 13 * i, S, 55.0) if r.random() < 0.5]; C, Z, R, M = rusty_nails(C, Z, R, M, pts, seed + 9, 1.0, 16); C = mixc(C, C_["dirt"] * 0.85, sstep(0.05, 0.9, low) * 0.30)
    if dirty:                                                                          # splashed foot of the wall
        y, _ = grid(h, S); n1 = fbm(h, S, 60, 4, seed + 21, 5, 0.6); g = sstep(0.15, 1.05, y / h + 0.35 * n1); C = mixc(C, C_["dirt"] * 0.78, g * 0.72); R = lerp(R, 0.92, g)
    return Z, C, R, M, A


def boards(h, n, seed, fn, gap=0.006):
    """n boards beside each other, grain along u."""
    Z, C, R, A = np.zeros((h, S), F32), np.zeros((h, S, 3), F32), np.zeros((h, S), F32), np.ones((h, S), F32); e = np.round(np.linspace(0, h, n + 1)).astype(int); r = rng(seed)
    for i in range(n):
        a, b = e[i], e[i + 1]; k = b - a; z, c, ro = fn(k, i); z = round_edges(z, PPM, 0.008) + r.normal(0, 0.0022); z[:1] -= gap; z[-1:] -= gap; c = c.copy(); c[:1] *= 0.30; c[-1:] *= 0.42; Z[a:b], C[a:b], R[a:b] = z, c, ro; A[a:a + 1] = 0.35; A[b - 1:b] = 0.4
    return Z, C, R, A


def wood_sheet():
    Z = np.zeros((S, S), F32); C = tinted(S, S, C_["grey"]); R = np.full((S, S), 0.85, F32); M = np.zeros((S, S), F32); A = np.ones((S, S), F32)

    def put(name, z, c, r, m=None, a=None):
        y, h = WOOD_ROWS[name]; a = cavity(z * PPM, scales=(1.2, 3, 8), k=(0.5, 0.4, 0.3)) * (1 if a is None else a); idx = np.clip(np.arange(-1, h + 2), 0, h - 1); at = np.arange(y - 1, y + h + 2); ok = (at >= 0) & (at < S)
        Z[at[ok]] = z[idx[ok]]; C[at[ok]] = c[idx[ok]]; R[at[ok]] = r[idx[ok]]; A[at[ok]] = a[idx[ok]]
        if m is not None:
            M[at[ok]] = m[idx[ok]]
    for name, col, n, sd, wear, d in (("lapw", "white", 6, 11, 0.07, 0), ("lapwd", "white", 3, 211, 0.28, 1), ("laps", "sage", 6, 411, 0.12, 0), ("lapsd", "sage", 3, 611, 0.34, 1)):
        z, c, r, m, a = lap(WOOD_ROWS[name][1], n, C_[col], sd, wear, d); put(name, z, c, r, m, a); log(name)
    r0 = rng(5)
    # stained cabin boards
    def f(k, i):
        z, c, ro, g = timber(k, S, PPM, 801 + 7 * i, C_["brown"] * (0.85 + 0.35 * r0.random()), knots=8, bleach=0.18); return z, c * 0.95, ro
    z, c, r, a = boards(218, 4, 81, f); low = fbm(218, S, 9, 2, 83, 5, 0.6); c = mixc(c, rgb(150, 122, 92), sstep(0.1, 0.8, low) * 0.35); put("brn", z, c, r, None, a)
    # barn red: u is the height above the ground, so the foot can be worn and the top clean
    x = (np.arange(S) + 0.5)[None] / PPM; foot = np.exp(-x / 0.45) + 0.35 * np.exp(-((x - 7.5) / 0.25) ** 2)
    def f(k, i):
        z, c, ro, m = painted(k, S, PPM, 901 + 17 * i, C_["red"] * (0.90 + 0.22 * r0.random()), 0.30 + 0.12 * r0.random()); z2, c2, ro2, _ = timber(k, S, PPM, 901 + 17 * i, C_["grey"], bleach=0.8, checks=0.8); q = sstep(0.25, 0.75, foot + 0.35 * fbm(k, S, 40, 2, 903 + i, 4, 0.6)); c = lerp(c, c2, q[..., None]); c = mixc(c, C_["dirt"] * 0.8, np.clip(foot * 0.55, 0, 1) * np.ones_like(z)); return z, c, lerp(ro, ro2, q)
    z, c, r, a = boards(273, 5, 91, f); pale = fbm(273, S, 6, 2, 93, 5, 0.6); c = mixc(c, rgb(176, 122, 100), sstep(-0.1, 0.8, pale) * 0.38); m = np.zeros_like(z); put("red", z, c, r, m, a)
    def f(k, i):
        z, c, ro, g = timber(k, S, PPM, 1001 + 7 * i, lerp(C_["grey"], [rgb(136, 104, 74), rgb(158, 150, 137), rgb(100, 86, 70)][i % 3], 0.35), knots=6, bleach=0.55); return z, c, ro
    z, c, r, a = boards(273, 5, 101, f); put("bare", z, c, r, None, a); log("boards")
    for i, (name, col, wear) in enumerate((("tw0", C_["white"] * 1.03, 0.10), ("tw1", C_["white"], 0.24), ("tw2", C_["cream"] * 0.96, 0.26), ("tg", C_["green"], 0.26), ("tb", C_["brown"] * 1.1, 0.30))):
        z, c, ro, m = painted(41, S, PPM, 1101 + 13 * i, col, wear); me = np.zeros((41, S), F32); c, z, ro, me = rusty_nails(c.copy(), z.copy(), ro, me, [(q, 9 + 22 * (j % 2)) for j, q in enumerate(np.arange(40, S, 110))], 1103 + i, 1.0, 14); put(name, round_edges(z, PPM, 0.006), c, ro, me)
    for i in range(4):
        z, c, ro, g = timber(41, S, PPM, 1201 + 13 * i, lerp(C_["grey"], [rgb(136, 104, 74), rgb(158, 150, 137), C_["grey"], rgb(92, 80, 66)][i], 0.4), knots=6, bleach=0.5); me = np.zeros((41, S), F32); c, z, ro, me = rusty_nails(c.copy(), z.copy(), ro, me, [(q, 9 + 22 * (j % 2)) for j, q in enumerate(np.arange(70, S, 164))], 1203 + i, 1.1, 12); put(f"b{i}", round_edges(z, PPM, 0.007), c, ro, me)
    z, c, ro, g = timber(70, S, PPM, 1301, lerp(C_["grey"], rgb(84, 70, 56), 0.5), ring=0.012, knots=9, bleach=0.3, checks=1.6); put("pole", z * 1.6, c, ro)
    y, x = grid(40, S); y, x = (y + 0.5) / 40, x / 40; cell = np.floor(x / 2); rr = np.hypot(x - cell * 2 - 1 + 0.3 * np.sin(cell * 7), y - 1.4) * 9 + 0.35 * fbm(40, S, 30, 1, 411, 4); gg = 0.5 + 0.5 * np.sin(rr * 6.28); c = tinted(40, S, rgb(118, 100, 78)) * (0.78 + 0.3 * gg)[..., None]; put("end", (0.0004 * gg).astype(F32), c, np.full((40, S), 0.9, F32))
    return Z * PPM, C, R, M, A


def shingles(h, n, seed, wmin, wmax, tone, var, butt, thick, grain, regular=False):
    y, x = grid(h, S); e = np.linspace(0, h, n + 1); row = np.clip((y / (h / n)).astype(int), 0, n - 1); Z, C, R, A = np.zeros((h, S), F32), np.zeros((h, S, 3), F32), np.full((h, S), 0.9, F32), np.ones((h, S), F32); r = rng(seed)
    for i in range(-1, n):
        if regular:
            m = int(round(REP / wmax)); w = S / m; ed = np.arange(m + 1) * w + (w / 2 if i % 2 else 0)
        else:
            ed = np.cumsum(r.uniform(wmin, wmax, int(S / PPM / wmin))) * PPM; ed = np.concatenate([[0], ed[ed < S - wmin * PPM], [S]])
        xm = np.mod(np.arange(S), S) if not regular else np.mod(np.arange(S) - (S / m / 2 if i % 2 else 0), S) + (S / m / 2 if i % 2 else 0); q = np.clip(np.searchsorted(ed, xm, "right") - 1, 0, len(ed) - 2); off = np.random.default_rng(seed + (i % n) * 5).uniform(-butt, butt, len(ed)); tint = np.random.default_rng(seed + (i % n) * 5 + 1).normal(0, 1, (len(ed), 2)); gapd = np.minimum(xm - ed[q], ed[q + 1] - xm)
        top, bot = i * h / n - 2, (i + 1) * h / n + off[q]; t = (y - top) / (h / n); on = (y < bot[None]) & (y >= top); hz = thick * np.clip(t, 0, 1.2) + thick * 0.18 * tint[q, 1][None]
        c = np.empty((h, S, 3), F32); c[:] = tone * (1 + var * tint[q, 0])[None, :, None]; c = mixc(c, tone * np.array([1.18, 1.0, 0.82], F32), np.clip(tint[q, 1], 0, 1)[None] * 0.35 * np.ones((h, 1), F32)); g = gapd < 0.8; dark = np.where(g[None], 0.45, 1.0) * (1 - 0.45 * np.exp(-np.clip(y - (i * h / n + 1), 0, None) / 2.5))
        Z = np.where(on, hz - 0.004 * g[None], Z); C = np.where(on[..., None], c * dark[..., None], C); A = np.where(on, 1 - 0.5 * np.exp(-np.clip(y - (i * h / n + 1), 0, None) / 5), A)
    n1 = fbm(h, S, *grain, seed + 40, 4, 0.65); C *= (1 + 0.13 * n1)[..., None]; Z += 0.0012 * n1
    return Z, C, R, A


def hard_sheet():
    Z = np.zeros((S, S), F32); C = tinted(S, S, rgb(140, 138, 132)); R = np.full((S, S), 0.8, F32); M = np.zeros((S, S), F32); A = np.ones((S, S), F32)

    def put(name, z, c, r, m=0.0, a=1.0, wrap=False):
        y, h = HARD_ROWS[name]; o = np.ones((h, S), F32); a = cavity(z * PPM, scales=(1.2, 3, 8), k=(0.5, 0.4, 0.3)) * a; r, m, a = r * o, m * o, a * o; i = np.arange(-1, h + 2); idx = np.mod(i, h) if wrap else np.clip(i, 0, h - 1); at = np.arange(y - 1, y + h + 2); ok = (at >= 0) & (at < S)
        for arr, v in ((Z, z), (C, c), (R, r), (M, m), (A, a)):
            arr[at[ok]] = v[idx[ok]]
    rust, rust2, dirt = C_["rust"], C_["rust2"], C_["dirt"]; hh = lambda n: HARD_ROWS[n][1]
    h = hh("shake"); z, c, r, a = shingles(h, 6, 21, 0.09, 0.24, rgb(126, 110, 92), 0.17, 3.0, 0.014, (S / 2.4, 6)); n = fbm(h, S, 8, 2, 23, 5, 0.6); c = mixc(c, rgb(166, 156, 140), sstep(0, 0.8, n) * 0.40); c = mixc(c, rgb(122, 118, 84), sstep(0.25, 0.8, fbm(h, S, 40, 5, 25, 5, 0.6)) * 0.35); put("shake", z, c, r, 0, a)
    h = hh("comp"); z, c, r, a = shingles(h, 6, 41, 0.3, 0.3, rgb(112, 98, 88), 0.09, 0.3, 0.006, (S / 2, h / 2), True); n = fbm(h, S, 6, 2, 43, 5, 0.6); gr = blurw(rng(44).normal(size=(h, S)), 0.6); c *= (1 + 0.16 * gr)[..., None]; c = mixc(c, rgb(150, 138, 122), sstep(0, 0.8, n) * 0.35); put("comp", z, c, r, 0, a)
    # corrugated iron, u up the slope, sheets 3.75 m long
    h = hh("corr"); y, x = grid(h, S); wv = np.sin(y / h * 10 * 2 * np.pi); z = 0.0085 * wv; n1 = fbm(h, S, 9, 2, 61, 6, 0.6); n2 = fbm(h, S, 130, 5, 62, 4, 0.6); lapu = np.mod(x, S / 2); rs = n1 * 0.9 + 0.5 * n2 + 0.75 * np.exp(-lapu / 60) + 0.30 * np.exp(-(S / 2 - lapu) / 30) + 0.22 * np.where(x > S / 2, 1, -1) - 0.12; rs = sstep(0.05, 0.62, rs); sp = worley(h, S, 260, 26, 63); c = tinted(h, S, rgb(152, 152, 147)) * (1 + 0.11 * (sp[2] - 0.5) + 0.06 * n1)[..., None]
    for ux in np.arange(16, S, 82.0):
        for k in range(0, 10, 2):
            yy = (k + 0.25) * h / 10; dy = y - yy; dx = ux - x; tail = np.where(dx > 0, np.exp(-dx / (18 + 30 * abs(math.sin(ux + k * 7)))), 0) * np.exp(-(dy / 3.0) ** 2); rs = np.maximum(rs, tail * 0.85); z = z + 0.004 * np.exp(-(dx * dx + dy * dy) / 5)
    c = mixc(c, lerp(rust, rust2, np.clip(0.5 + n2, 0, 1)[..., None]), rs * 0.92); c *= (1 - 0.35 * (lapu < 2.5))[..., None]; c = mixc(c, rgb(178, 172, 158), sstep(0.3, 0.8, -n1) * (1 - rs) * 0.4); z = z + 0.004 * np.exp(-lapu / 250); put("corr", z, c, 0.52 + 0.36 * rs + 0.05 * n1, 0.55 * (1 - rs), 0.80 + 0.20 * wv); log("roofs")
    for name, sd in (("stuc", 71), ("stucd", 75)):
        h = hh(name); y, x = grid(h, S); n1 = fbm(h, S, 6, 1, sd, 5, 0.6); n2 = fbm(h, S, S / 9, max(2, h // 9), sd + 1, 4, 0.6); n3 = fbm(h, S, S / 34, max(2, h // 34), sd + 2, 3, 0.5); c = tinted(h, S, rgb(214, 196, 164)) * (1 + 0.05 * n1 + 0.06 * n2)[..., None]; cr = np.exp(-(gn(h, S, 7, 1, sd + 4) / 0.012) ** 2) * sstep(0.0, 0.5, n1); c = mixc(c, rgb(120, 100, 78), cr * 0.6); c = mixc(c, rgb(190, 164, 128), sstep(0, 0.8, n1) * 0.4)
        if name == "stucd":
            g = sstep(0.1, 1.0, y / h + 0.35 * fbm(h, S, 50, 3, sd + 6, 5, 0.6)); c = mixc(c, dirt * 0.8, g * 0.65)
        put(name, 0.0030 * n2 + 0.0035 * n3 - 0.003 * cr, c, 0.92, wrap=name == "stuc")
    # white-washed masonry of the lighthouse: courses under many coats, rust and salt running down
    h = hh("lime"); y, x = grid(h, S); n1 = fbm(h, S, 7, 1, 81, 5, 0.6); n2 = fbm(h, S, S / 14, h // 14, 82, 4, 0.6); rr = y / h * 8; k = np.floor(rr); joint = np.minimum(np.mod(rr, 1), 1 - np.mod(rr, 1)) * h / 8; ux = np.mod(x / 58 + 0.5 * np.mod(k, 2), 1); jx = np.minimum(ux, 1 - ux) * 58; j = np.maximum(np.exp(-(joint / 1.8) ** 2), np.exp(-(jx / 1.8) ** 2)); c = tinted(h, S, rgb(220, 213, 198)) * (1 + 0.04 * n1 + 0.04 * n2)[..., None]; c = mixc(c, rgb(170, 154, 130), j * 0.30); st = np.clip(gn(h, S, 150, 1, 84) * 0.7 + gn(h, S, 55, 1, 85) * 0.6, 0, 1); c = mixc(c, rgb(162, 128, 92), sstep(0.18, 0.75, st) * 0.45); fl = sstep(0.44, 0.52, fbm(h, S, 60, 6, 86, 6, 0.62)); c = mixc(c, rgb(150, 128, 106), fl * 0.75); put("lime", -0.0035 * j + 0.0015 * n2 - 0.003 * fl, c, 0.82, wrap=True)
    h = hh("brick"); y, x = grid(h, S); rr = y / h * 8; k = np.floor(rr).astype(int); nb_ = 34; ux = x / S * nb_ + 0.5 * (k % 2); bi = np.mod(np.floor(ux).astype(int), nb_); fx = np.mod(ux, 1); jd = np.minimum(np.minimum(np.mod(rr, 1), 1 - np.mod(rr, 1)) * h / 8, np.minimum(fx, 1 - fx) * S / nb_); m = sstep(0.9, 2.2, jd + 0.5 * fbm(h, S, S / 6, h // 6, 91, 3)); rnd = rng(92).normal(size=(8, nb_, 2)); t = rnd[k, bi]; c = tinted(h, S, rgb(140, 78, 56)) * (1 + 0.14 * t[..., 0])[..., None]; c = mixc(c, rgb(92, 58, 48), np.clip(t[..., 1] - 0.6, 0, 1)); n2 = fbm(h, S, S / 7, h // 7, 93, 4, 0.6); c *= (1 + 0.10 * n2)[..., None]; c = mixc(tinted(h, S, rgb(166, 152, 132)) * (1 + 0.08 * n2)[..., None], c, m); c = mixc(c, rgb(186, 170, 150), sstep(0.2, 0.8, fbm(h, S, 12, 2, 94, 5, 0.6)) * 0.35); put("brick", 0.007 * m + 0.0014 * n2 + 0.001 * t[..., 0] * m, c, 0.88, wrap=True)
    h = hh("stone"); f1, f2, cid = worley(h, S, 34, 3, 101, jitter=0.85); e = f2 - f1; m = sstep(0.05, 0.16, e); n2 = fbm(h, S, S / 10, h // 10, 102, 5, 0.6); pal = np.array([rgb(150, 132, 106), rgb(122, 112, 100), rgb(166, 146, 116), rgb(108, 94, 78), rgb(142, 120, 98)]); c = pal[(cid * 4.99).astype(int)] * (1 + 0.12 * n2)[..., None]; c = mixc(tinted(h, S, rgb(146, 134, 116)) * (1 + 0.1 * n2)[..., None], c, m); put("stone", 0.020 * m * (0.6 + 0.4 * np.clip(e * 2.2, 0, 1)) + 0.003 * n2, c, 0.88, wrap=True); log("masonry")
    h = hh("conc"); zc, c, ro = concrete(h, S, PPM, 111, erode=0.45); put("conc", zc, c, ro)
    h = hh("flute"); y, x = grid(h, S); wv = np.abs(np.sin(y / h * 5 * np.pi)); n1 = fbm(h, S, 40, 2, 121, 5, 0.6); c = tinted(h, S, rgb(176, 175, 170)) * (1 + 0.05 * n1)[..., None]; c = mixc(c, dirt, sstep(0.3, 0.9, n1) * 0.25 + 0.25 * (wv < 0.25)); c *= (1 - 0.5 * (np.mod(x, S / 5) < 1.5))[..., None]; put("flute", 0.012 * wv, c, 0.26 + 0.12 * n1, 0.92)
    h = hh("enam"); y, x = grid(h, S); n1 = fbm(h, S, 20, 2, 131, 5, 0.6); sx = np.mod(x, S / 6); jd = np.minimum(np.minimum(sx, S / 6 - sx), np.minimum(y, h - y)); c = tinted(h, S, rgb(222, 217, 204)) * (1 + 0.02 * n1)[..., None]; rs = sstep(0.55, 0.95, np.exp(-jd / 7) + 0.45 * fbm(h, S, 90, 5, 133, 5, 0.6)); st = np.clip(gn(h, S, 120, 1, 135), 0, 1) ** 2; c = mixc(c, rgb(168, 122, 80), np.clip(rs * 0.8 + st * 0.35, 0, 0.9)); c *= (1 - 0.55 * (jd < 1.0))[..., None]; put("enam", 0.004 * sstep(0, 3, jd) - 0.001 * rs, c, 0.24 + 0.55 * rs)
    for name, col, ro, me, sd, q in (("galv", rgb(154, 155, 152), 0.48, 0.65, 141, 0.6), ("iron", rgb(52, 50, 48), 0.55, 0.2, 143, 0.45), ("rust", rust, 0.88, 0.1, 145, 0.3)):
        n1 = fbm(33, S, 40, 2, sd, 6, 0.62); rs = sstep(0.15, 0.6, n1) * q; put(name, 0.0008 * n1, mixc(tinted(33, S, col) * (1 + 0.10 * n1)[..., None], lerp(rust, rust2, 0.3), rs), ro + 0.3 * rs, me * (1 - rs))
    return Z * PPM, C, R, M, A


def kit_sheet():
    H, W = 1024, 2048; Z = np.zeros((H, W), F32); C = np.zeros((H, W, 3), F32) + 0.4; R = np.full((H, W), 0.7, F32); M = np.zeros((H, W), F32); A = np.ones((H, W), F32); D = C_; rust, dirt = D["rust"], D["dirt"]

    def put(name, c, z=0.0, r=0.6, m=0.0, a=1.0):
        x, y, w, h = K[name]; sl = (slice(y, y + h), slice(x, x + w)); o = np.ones((h, w), F32); C[sl] = np.clip(c, 0, 1)
        for arr, v in ((Z, z), (R, r), (M, m), (A, a)):
            arr[sl] = v * o
    size = lambda n: (K[n][3], K[n][2])

    def panel(c, z, a, x0, y0, x1, y1, d=3.0, soft=4.0):
        """Sunk panel with a moulding round it."""
        h, w = z.shape; y, x = grid(h, w); e = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)); m = sstep(-0.5, soft, e); z -= d * m; a *= 1 - 0.45 * np.exp(-(np.clip(e, 0, None) / 5) ** 2) * (e > 0); c *= (1 - 0.35 * np.exp(-((e - 0.5) / 1.2) ** 2))[..., None]
        return c, z, a

    def door(col, seed, wear=0.4, wood=True):
        h, w = 520, 228; z, c, ro, m = painted(w, h, 255.0, seed, col, wear); z, c, ro = z.T[::-1] * 255, np.transpose(c, (1, 0, 2))[::-1], ro.T[::-1]; y, _ = grid(h, w); c = mixc(c, dirt * 0.8, sstep(0.75, 1.02, y / h + 0.10 * fbm(h, w, 8, 14, seed + 3, 5, 0.6)) * 0.55); return c.copy(), z.copy(), ro.copy(), np.ones((h, w), F32)

    def glassy(c, ro, z, x0, y0, x1, y1, seed, curtain=True):
        h, w = y1 - y0, x1 - x0; y, x = grid(h, w); n = fbm(h, w, 4, 5, seed, 4, 0.6); g = tinted(h, w, rgb(48, 54, 58)); f = 0.5 + 0.5 * np.sin(x * 0.5 + 1.5 * np.sin(y / 40))
        if curtain:
            g = mixc(g, lerp(rgb(120, 108, 92), rgb(186, 174, 150), f[..., None]), 0.75 * (np.abs(x - w / 2) > w * (0.18 + 0.12 * y / h)))
        g = mixc(g, rgb(126, 140, 150), sstep(0.3, 1.1, 1 - y / h + 0.3 * n) * 0.45); c[y0:y1, x0:x1] = g; ro[y0:y1, x0:x1] = 0.12; z[y0:y1, x0:x1] = z[max(y0 - 2, 0), x0] - 5
        return c, ro, z

    def knob(c, z, m, ro, x, y, col=rgb(150, 118, 62), rad=6):
        h, w = z.shape; yy, xx = grid(h, w); d = np.hypot(xx - x, yy - y); q = sstep(rad + 1, rad - 1, d); c = mixc(c, col, q); z = z + 4 * np.sqrt(np.clip(1 - (d / (rad + 1)) ** 2, 0, 1)); pl = (np.abs(xx - x) < rad) & (np.abs(yy - y - 4) < 20); return mixc(c, col * 0.8, pl * (1 - q)), z, np.maximum(m, np.maximum(q, pl) * 0.7), np.where(pl | (q > 0.5), 0.35, ro)
    zero = lambda: np.zeros((520, 228), F32)
    c, z, ro, a = door(D["cream"] * 0.92, 11, 0.20); c, ro, z = glassy(c, ro, z, 38, 44, 190, 246, 12); c[:, 112:116][44:246] = D["cream"] * 0.85
    for b in ((36, 280, 108, 470), (120, 280, 192, 470)):
        c, z, a = panel(c, z, a, *b)
    c, z, m, ro = knob(c, z, zero(), ro, 206, 268); put("d_farm", c, z, ro, m, a)
    c, z, ro, a = door(D["green"], 21, 0.24); yy, xx = grid(520, 228)                 # screen door: wire mesh in a green frame, a middle rail
    ms = ((xx > 30) & (xx < 198) & (yy > 30) & (yy < 492) & ~((yy > 262) & (yy < 296))); wire = 0.5 + 0.25 * (np.mod(xx, 3) < 1) + 0.25 * (np.mod(yy, 3) < 1); c = np.where(ms[..., None], tinted(520, 228, rgb(62, 58, 54)) * wire[..., None] * (1 + 0.2 * fbm(520, 228, 5, 9, 23, 4))[..., None], c); z = np.where(ms, z - 5, z); a = np.where(ms, 0.75, a); c, z, m, ro = knob(c, z, zero(), ro, 212, 280, rad=5); put("d_screen", c, z, ro, m, a)
    c, z, ro, a = door(rgb(186, 92, 52), 31, 0.05)
    for i in range(3):                                                                 # modern flush door with three stepped lights
        y0 = 60 + i * 84; c[y0 - 6:y0 + 60, 48:180] *= 0.7; c, ro, z = glassy(c, ro, z, 54, y0, 174, y0 + 54, 33 + i, False)
    c, z, m, ro = knob(c, z, zero(), ro, 204, 276, rgb(170, 168, 160), 8); put("d_ranch", c, z, ro, m, a)
    z0, c0, r0_, a0 = boards_kit(520, 228, 5, 41); c0[70:92] = c0[70:92] * 0.6; c0[420:442] = c0[420:442] * 0.6; z0[66:96] += 5; z0[416:446] += 5; c0[66:96] = mixc(c0[66:96], D["ink"], 0.15 * np.ones((30, 228))); c0, z0, m, r0_ = knob(c0, z0, zero(), r0_, 200, 262, rgb(60, 54, 50), 7); put("d_cabin", c0, z0, r0_, m, a0)
    n = fbm(520, 228, 6, 12, 51, 6, 0.6); y, x = grid(520, 228); c = tinted(520, 228, rgb(122, 126, 122), 0.06, n); rs = sstep(0.35, 0.75, n + 0.7 * np.exp(-(520 - y) / 40) + 0.35 * np.exp(-np.minimum(x, 228 - x) / 8)); c = mixc(c, rust, rs * 0.85); z = -3.0 * rs; a = np.ones((520, 228), F32); c, z, a = panel(c, z, a, 60, 60, 168, 190, 3); c, z, m, ro = knob(c, z, zero(), 0.5 + 0.35 * rs, 204, 270, rgb(150, 150, 146), 7); put("d_metal", c, z, ro, m, a)
    n = fbm(520, 228, 5, 10, 61, 5, 0.6); c = tinted(520, 228, rgb(176, 175, 170), 0.05, n); z = 0.4 * n; ro = np.full((520, 228), 0.28, F32); c, ro, z = glassy(c, ro, z, 34, 40, 194, 330, 62, False); c[350:500, 30:198] *= (0.86 + 0.14 * (np.mod(x[350:500, 30:198], 12) < 7))[..., None]; m = np.full((520, 228), 0.9, F32); m[40:330, 34:194] = 0; c[300:318, 34:194] = rgb(196, 192, 182); m[300:318, 34:194] = 0.9; t = text_cov("OPEN", 160, 50, INTERB, 30, track=3); c[150:200, 34:194] = mixc(np.where(np.abs(grid(50, 160)[0] - 25)[..., None] < 20, D["sred"], c[150:200, 34:194]), D["cream"], t); put("d_diner", c, z, ro, m)
    h, w = size("d_garage"); z, c, ro, m = painted(h, w, 135.0, 71, D["white"], 0.10); z = z * 135; c = c.copy(); a = np.ones((h, w), F32)
    for i in range(4):
        c[int(i * h / 4) - 1 if i else 0:int(i * h / 4) + 2] *= 0.45; z[int(i * h / 4):int(i * h / 4) + 2] -= 4
        for j in range(4):
            c, z, a = panel(c, z, a, j * w / 4 + 16, i * h / 4 + 14, (j + 1) * w / 4 - 16, (i + 1) * h / 4 - 14, 2.5)
    y, x = grid(h, w); c = mixc(c, dirt * 0.8, sstep(0.6, 1.05, y / h + 0.15 * fbm(h, w, 20, 8, 73, 5, 0.6)) * 0.55); put("d_garage", c, z, 0.6, 0, a)

    def enamel(h, w, col, seed, rusty=0.5):
        n = fbm(h, w, max(2, w / 40), max(2, h / 40), seed, 6, 0.62); y, x = grid(h, w); e = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)); rs = sstep(0.62, 0.95, np.exp(-e / 6) * 0.9 + 0.5 * n) * rusty; c = tinted(h, w, col, 0.03, n); return mixc(c, D["rust"], rs), n, rs
    h, w = size("band"); c, n, rs = enamel(h, w, D["cream"], 81); y, x = grid(h, w); c = np.where(((y > h * 0.80) & (y < h * 0.90))[..., None], D["sred"] * (1 + 0.05 * n[..., None]), c); c = np.where(((y > h * 0.10) & (y < h * 0.14))[..., None], D["teal"], c); c = mixc(c, rust, rs * 0.8); put("band", c, 0.5 * n, 0.28 + 0.5 * rs)
    # two sun-bleached posters
    for k_, (nm, top, bot, title, sub) in enumerate((("post0", rgb(224, 164, 74), rgb(196, 88, 50), "SALT CREEK", "beach picnic  june 9"), ("post1", rgb(126, 170, 172), rgb(228, 210, 172), "ORANGES", "fresh from the grove"))):
        h, w = size(nm); y, x = grid(h, w); c = lerp(top, bot, (y / h)[..., None]); d = np.hypot(x - w / 2, y - h * 0.46); c = np.where((d < 28)[..., None], D["cream"] if k_ == 0 else rgb(222, 128, 44), c)
        if k_ == 0:
            c = np.where((y > h * (0.52 + 0.03 * np.sin(x / 9)))[..., None], D["teal"] * 0.8, c)
        c = mixc(c, D["ink"] if k_ else D["cream"], text_cov(title, w, h, INTERB, 17, shift=(0, -66), track=1)); c = mixc(c, D["ink"] if k_ else D["cream"], text_cov(sub, w, h, INTERM, 9, shift=(0, 70))); n = fbm(h, w, 5, 7, 83 + k_, 5, 0.6); c = mixc(c, D["cream"], sstep(0.0, 0.8, n) * 0.35); put(nm, c, 0.8 * n, 0.85)
    # pump face: dial window, badge, plate
    h, w = size("pump"); c, n, rs = enamel(h, w, D["sred"], 91, 0.6); y, x = grid(h, w); z = 0.4 * n; ro = 0.3 + 0.4 * rs; m = np.zeros((h, w), F32)
    c = np.where(((np.abs(x - w / 2) < 72) & (y > 22) & (y < 138))[..., None], rgb(182, 180, 172), c); c = np.where(((np.abs(x - w / 2) < 64) & (y > 30) & (y < 130))[..., None], rgb(230, 224, 206), c)
    for j, (t, yy) in enumerate((("0 4.8 2", 50), ("1 5.3 0", 82), ("3 1.9", 112))):
        c[yy - 13:yy + 13, 34:146] = mixc(tinted(26, 112, D["ink"]), D["cream"], text_cov(t, 112, 26, INTERM, 19, track=3))
    d = np.hypot(x - w / 2, y - 206); c = np.where((d < 46)[..., None], D["cream"], c); c = np.where(((d < 42) & (d > 37))[..., None], D["teal"], c); c[180:232, 44:136] = mixc(c[180:232, 44:136], D["sred"], text_cov("MIRADOR", 92, 52, CALADEA, 18)); c = np.where(((y > 282) & (y < 300) & (np.abs(x - w / 2) < 76))[..., None], D["cream"], c)
    for yy in range(330, 400, 10):
        c[yy:yy + 4, 40:140] *= 0.35; z[yy:yy + 4, 40:140] -= 3
    put("pump", c, z, ro, m)
    h, w = size("ice"); c, n, rs = enamel(h, w, rgb(226, 222, 210), 101, 0.7); y, x = grid(h, w); t = text_cov("ICE", w, h, INTERI, 120, shift=(0, -20)); c = mixc(c, rgb(52, 104, 136), t); c = mixc(c, D["sred"], text_cov("COLD & CLEAR", w, h, INTERM, 20, shift=(0, 66), track=3)); c[:, w // 2 - 1:w // 2 + 2] *= 0.5; put("ice", c, 0.4 * n, 0.32 + 0.4 * rs)
    h, w = size("price"); c, n, rs = enamel(h, w, D["cream"], 111, 0.6)
    for t, s_, dy, col in (("REGULAR", 24, -84, "ink"), ("31.9", 62, -38, "sred"), ("ETHYL", 24, 22, "ink"), ("34.9", 62, 68, "sred")):
        c = mixc(c, D[col], text_cov(t, w, h, INTERB, s_, shift=(0, dy)))
    put("price", c, 0.4 * n, 0.4 + 0.4 * rs)
    h, w = size("menu"); n = fbm(h, w, 6, 7, 121, 5, 0.6); c = tinted(h, w, rgb(50, 54, 50)); c = mixc(c, rgb(110, 112, 104), sstep(0, 0.8, n) * 0.35); y, x = grid(h, w); cov = text_cov("today", w, h, CALADEA, 28, shift=(0, -82))
    for i, (p, q) in enumerate((("clam chowder", ".45"), ("pie, any slice", ".25"), ("eggs & toast", ".60"), ("fish melt", ".75"), ("coffee", ".10"))):
        cov = cov + text_cov(p, w, h, CALADEA, 17, shift=(-20, -46 + i * 28)) + text_cov(q, w, h, CALADEA, 17, shift=(66, -46 + i * 28))
    c = mixc(c, rgb(216, 212, 198), np.clip(cov * (0.8 + 0.3 * n), 0, 1) * 0.9); fr = (np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) < 8); put("menu", np.where(fr[..., None], rgb(120, 88, 58), c), 3.0 * fr, 0.85)
    h, w = size("louvre"); y, x = grid(h, w); t = np.mod(y, 20) / 20; n = fbm(h, w, 9, 6, 131, 5, 0.6); c = tinted(h, w, D["white"], 0.06, n) * (1 - 0.72 * sstep(0.72, 0.98, t))[..., None]; put("louvre", c, 6 * t, 0.7, 0, 1 - 0.55 * sstep(0.6, 1.0, t))
    h, w = size("meter"); y, x = grid(h, w); n = fbm(h, w, 5, 7, 141, 5, 0.6); c = tinted(h, w, rgb(136, 138, 134), 0.06, n); d = np.hypot(x - w / 2, y - 66); c = np.where((d < 46)[..., None], rgb(60, 62, 62), c); c = np.where((d < 38)[..., None], rgb(206, 202, 190), c); c = np.where(((np.abs(y - 62) < 9) & (np.abs(x - w / 2) < 26))[..., None], rgb(70, 66, 62), c); c[128:200, 26:114] *= 0.85; put("meter", mixc(c, rust, sstep(0.3, 0.7, n) * 0.6), 4 * sstep(48, 44, d), 0.45, 0.4 * (d > 46))
    # shelves in the service bay: tins, boxes, belts
    h, w = size("goods"); r = rng(151); n = fbm(h, w, 10, 5, 152, 5, 0.6); c = tinted(h, w, rgb(66, 58, 50), 0.12, n); pal = [D["sred"], D["cream"], D["teal"], D["yellow"], rgb(70, 74, 88), rgb(120, 96, 66), rgb(150, 150, 146)]
    for sy in (68, 136, 208):
        c[sy:sy + 6] = rgb(128, 104, 78); c[sy + 6:sy + 11] *= 0.5; x_ = 6
        while x_ < w - 34:
            ww, h2, col = int(r.integers(12, 34)), int(r.integers(22, 52)), pal[r.integers(0, 7)] * (0.55 + 0.35 * r.random())
            if r.random() < 0.85:
                c[sy - h2:sy, x_:x_ + ww] = col; c[sy - int(h2 * 0.6):sy - int(h2 * 0.3), x_ + 2:x_ + ww - 2] = col * 0.4 + 0.42
            x_ += ww + int(r.integers(2, 9))
    put("goods", c * 0.85, 0, 0.7)
    h, w = size("stripe"); y, x = grid(h, w); n = fbm(h, w, 6, 6, 161, 5, 0.6); s = np.mod(np.floor(x / (w / 8)), 2)[..., None]; c = np.where(s > 0, D["cream"], lerp(D["teal"], D["cream"], 0.18)) * (1 + 0.05 * n)[..., None]; put("stripe", mixc(c, dirt, sstep(0, 0.9, n) * 0.3), 0.4 * np.sin(x * 1.57) * np.sin(y * 1.57), 0.85)
    # round badge: a pelican in front of a half sun
    h, w = size("badge"); y, x = grid(h, w); u, v = (x - w / 2) / 100, (y - h / 2) / 100; d = np.hypot(u, v); c = tinted(h, w, D["cream"]); c = np.where((d < 0.98)[..., None], D["teal"], c); c = np.where((d < 0.90)[..., None], D["cream"], c); c = np.where(((np.hypot(u + 0.1, v - 0.15) < 0.55) & (v < 0.15))[..., None], D["yellow"], c); cov = pelican(w, h); c = mixc(c, D["ink"], cov); put("badge", c, 0, 0.35)
    # plain colours
    cols = dict(red=(D["sred"], .38, 0, .5), white=(rgb(214, 210, 198), .45, 0, .4), teal=(D["teal"], .45, 0, .4), cream=(D["cream"] * .96, .5, 0, .4), black=(rgb(44, 42, 41), .55, 0, .3), chrome=(rgb(190, 189, 184), .2, .95, .1), galv=(rgb(148, 150, 149), .5, .7, .6), rust=(rust, .88, .1, .4), copper=(rgb(112, 138, 118), .7, .3, .3), terra=(rgb(168, 96, 64), .85, 0, 0), soil=(rgb(78, 60, 44), .95, 0, 0), leaf=(rgb(84, 98, 52), .55, 0, 0), leaf2=(rgb(120, 126, 66), .6, 0, 0), bloom=(rgb(188, 62, 96), .6, 0, 0), rubber=(rgb(48, 46, 45), .85, 0, 0), yellow=(D["yellow"], .5, 0, .4), straw=(rgb(186, 152, 94), .92, 0, 0), rope=(rgb(168, 148, 112), .92, 0, 0), lens=(rgb(150, 176, 164), .10, 0, 0), cushion=(rgb(170, 104, 62), .92, 0, 0), brass=(rgb(176, 140, 72), .32, .9, .1), blue=(rgb(74, 104, 136), .45, 0, .5), varnish=(rgb(130, 82, 46), .45, 0, 0), logend=(rgb(176, 138, 94), .9, 0, 0), redlime=(rgb(170, 62, 48), .82, 0, 0), dark=(rgb(36, 33, 31), .9, 0, 0), grate=(rgb(90, 88, 84), .6, .5, .3), paper=(rgb(206, 196, 172), .9, 0, 0))
    for i, nm in enumerate(SW):
        col, ro, me, ru = cols[nm]; y, x = grid(130, 130); n = fbm(130, 130, 4, 4, 300 + i, 6, 0.62); n2 = fbm(130, 130, 26, 26, 340 + i, 3, 0.6); rs = sstep(0.2, 0.6, n) * ru; c = tinted(130, 130, col, 0.09, n) * (1 + 0.05 * n2)[..., None]; z = 0.5 * n + 0.2 * n2
        if nm in ("straw", "rope"):
            q = blurw(rng(400 + i).normal(size=(130, 130)), (0.6, 5)); q /= q.std(); c *= (1 + 0.16 * q)[..., None]; z = 1.2 * q
        if nm in ("leaf", "leaf2", "bloom"):
            c *= (1 + 0.25 * n2)[..., None]; c = mixc(c, col * 1.4, sstep(0.1, 0.9, 0.5 + 0.5 * np.sin(x * 0.55 + 3 * n)) * 0.30); c = mixc(c, col * 0.45, sstep(0.0, 0.6, n) * 0.5)
        if nm == "redlime":                                                                # sun-faded red wash over white plaster
            c = mixc(c, rgb(206, 128, 106), sstep(-0.4, 0.7, n) * 0.6); q = sstep(0.16, 0.24, fbm(130, 130, 9, 9, 777, 6, 0.65)); c = mixc(c, rgb(214, 204, 188), q * 0.85); st = np.clip(gn(130, 130, 14, 1, 778), 0, 1); c = mixc(c, rgb(150, 110, 84), st * 0.4); z = z - 1.0 * q
        if nm == "logend":
            d = np.hypot(x - 65, y - 65); c *= (0.80 + 0.22 * np.sin(d / 1.7 + 1.5 * n))[..., None]; c = mixc(c, rgb(86, 64, 46), d > 56)
        if nm == "grate":
            g = (np.mod(x, 13) < 4) | (np.mod(y, 13) < 4); c = np.where(g[..., None], c, 0.13); z = 2.0 * g
        put(nm, mixc(c, rust, rs * 0.8), z, ro + 0.35 * rs, me * (1 - rs))
    n = fbm(72, 180, 40, 18, 391, 4, 0.65); put("leafd", tinted(72, 180, rgb(58, 66, 38)) * (1 + 0.5 * n)[..., None], 2.5 * n, 0.8)
    return Z, C, R, M, A


def boards_kit(h, w, n, seed):
    """Upright planks for the cabin door."""
    e = np.round(np.linspace(0, w, n + 1)).astype(int); z, c, ro, a = np.zeros((h, w), F32), np.zeros((h, w, 3), F32), np.zeros((h, w), F32), np.ones((h, w), F32)
    for i in range(n):
        zz, cc, rr, _ = timber(e[i + 1] - e[i], h, 255.0, seed + i * 3, rgb(112, 82, 56), bleach=0.25, knots=2); z[:, e[i]:e[i + 1]] = zz.T * 255; c[:, e[i]:e[i + 1]] = np.transpose(cc, (1, 0, 2)); ro[:, e[i]:e[i + 1]] = rr.T; c[:, e[i]] *= 0.35; z[:, e[i]] -= 3; a[:, e[i]] = 0.4
    return z, c, ro, a


PEL = [(-0.62, 0.02), (-0.30, -0.10), (-0.06, -0.12), (0.04, -0.30), (0.02, -0.48), (0.10, -0.62), (0.24, -0.64), (0.33, -0.55), (0.80, -0.28), (0.60, -0.26), (0.40, -0.30), (0.27, -0.38), (0.22, -0.20), (0.26, 0.02), (0.16, 0.22), (-0.04, 0.34), (-0.04, 0.60), (0.06, 0.66), (-0.12, 0.66), (-0.10, 0.36), (-0.30, 0.30), (-0.52, 0.20), (-0.80, 0.18)]     # our pelican, x right, y down


def pelican(w, h, s=100):
    im = Image.new("L", (w * 4, h * 4), 0); d = ImageDraw.Draw(im); d.polygon([((x * s + w / 2) * 4, (y * s + h / 2) * 4) for x, y in PEL], fill=255); return np.asarray(im.resize((w, h), Image.LANCZOS), F32) / 255


def panes():
    """Day: colour and alpha of the glass.  Night: the lit room behind it, the same curtains seen against the light."""
    day = np.zeros((PS, PS, 4), F32); day[..., :3] = rgb(40, 44, 48); day[..., 3] = 0.35; glow = np.zeros((PS, PS, 3), F32)

    def put(name, d, a, g):
        x, y, w, h = P[name]; day[y:y + h, x:x + w, :3] = d; day[y:y + h, x:x + w, 3] = a; glow[y:y + h, x:x + w] = np.clip(g, 0, 1)

    def room(name, seed, kind, wall=(1.0, 0.62, 0.28), lamp=None, open_=0.26, level=0.62):
        x_, y_, w, h = P[name]; r = rng(seed); y, x = grid(h, w); u, v = x / w, y / h; n = fbm(h, w, 5, 5, seed, 5, 0.6); lx, ly = lamp or (0.3 + 0.4 * r.random(), 0.30 + 0.15 * r.random()); asp = w / h; d = np.hypot((u - lx) * asp, v - ly)
        g = np.array(wall, F32) * (level * (0.30 + 0.85 * np.exp(-(d / 0.55) ** 2)))[..., None] * (1 + 0.05 * n)[..., None]; ce = v < 0.09; g = np.where(ce[..., None], g * 1.2, g)
        for _ in range(2 if w < 300 else 4):                                          # pictures, a cupboard, a chair back as dark shapes
            cx, cy, a_, b_ = r.random(), 0.45 + 0.5 * r.random(), 0.05 + 0.10 * r.random(), 0.06 + 0.2 * r.random(); q = (np.abs(u - cx) < a_) & ((np.abs(v - cy) < b_) | ((v > cy) & (r.random() < 0.6))); g = np.where(q[..., None], g * (0.32 + 0.3 * r.random()), g)
        sh = (np.abs(u - lx) * asp < 0.05 + 0.10 * (v - ly + 0.06)) & (np.abs(v - ly) < 0.07); g = np.where(sh[..., None], np.array([1.0, 0.80, 0.48]), g); dc = tinted(h, w, rgb(34, 37, 40)) * (1 + 0.15 * n)[..., None]; a = np.full((h, w), 0.42, F32)
        fold = 0.5 + 0.5 * np.sin(x * 0.42 + 1.6 * np.sin(v * 3 + seed) + 0.8 * n); m = np.zeros((h, w), F32)
        if kind == "drapes":
            o = open_ + 0.05 * np.sin(v * 3.1) + 0.10 * np.clip(v - 0.5, 0, 1) ** 1.2; m = sstep(0, 0.02, np.abs(u - 0.5) - o); lit, dy_ = np.array([1.0, 0.66, 0.34]) * 0.62, rgb(192, 176, 148)
        elif kind == "sheer":
            m = np.full((h, w), 0.72, F32); lit, dy_ = np.array([1.0, 0.76, 0.46]) * 0.72, rgb(204, 196, 178)
        elif kind == "blind":
            t = np.mod(y, 11) / 11; m = sstep(0.0, 0.02, 0.62 - v) * (t < 0.80); fold = 1 - 0.5 * t; lit, dy_ = np.array([1.0, 0.70, 0.40]) * 0.5, rgb(200, 190, 166)
        elif kind == "cafe":
            m = np.maximum(sstep(0.50, 0.53, v), sstep(0.13 + 0.015 * np.sin(u * 40), 0.10, v)); lit, dy_ = np.array([1.0, 0.60, 0.34]) * 0.66, lerp(D_["sred"], D_["cream"], 0.45)
        g = lerp(g, (lit * (0.55 + 0.55 * fold)[..., None] * (0.55 + 0.6 * np.exp(-(d / 0.8) ** 2))[..., None]), m[..., None]) if kind else g
        if kind:
            dc = mixc(dc, dy_ * (0.62 + 0.38 * fold)[..., None], m); a = lerp(a, 0.62, m)
        dust = sstep(0.75, 1.05, v + 0.25 * n); dc = mixc(dc, C_["dirt"], dust * 0.35); a = np.clip(a + 0.12 * dust, 0, 0.8); put(name, dc, a, g)
    D_ = C_
    room("sash0", 1, "drapes"); room("sash1", 2, "sheer", lamp=(0.6, 0.35)); room("sash2", 3, "cafe", (1.0, 0.70, 0.36)); room("sash3", 4, "blind", (0.95, 0.66, 0.34)); room("small0", 5, "cafe"); room("small1", 6, "drapes", open_=0.33); room("pic0", 7, "drapes", open_=0.33, lamp=(0.68, 0.36), level=0.75); room("pic1", 8, "drapes", (0.95, 0.68, 0.38), open_=0.38, lamp=(0.25, 0.40), level=0.7); room("port", 9, None, level=0.6)
    room("shop", 12, None, (1.0, 0.86, 0.58), lamp=(0.5, 0.05), level=0.8)
    x_, y_, w, h = P["shop"]; r = rng(13)                                              # shelves of the shop
    for sy in (84, 124, 166):
        glow[y_ + sy:y_ + sy + 4, x_:x_ + w] *= 0.3; q = 8
        while q < w - 30:
            ww, hh_ = int(r.integers(8, 26)), int(r.integers(12, 30)); col = np.array([[1, .35, .2], [1, .8, .5], [.35, .7, .6], [1, .65, .2]][r.integers(0, 4)]) * 0.45; glow[y_ + sy - hh_:y_ + sy, x_ + q:x_ + q + ww] = col; day[y_ + sy - hh_:y_ + sy, x_ + q:x_ + q + ww, :3] = col * 0.45; q += ww + int(r.integers(1, 8))
    for k, nm in enumerate(("din0", "din1")):                                          # the diner: counter, stools, pie case, pendant lamps, a guest or two
        x_, y_, w, h = P[nm]; y, x = grid(h, w); r = rng(21 + k); n = fbm(h, w, 6, 4, 23 + k, 5, 0.6); g = np.empty((h, w, 3), F32); g[:] = np.array([0.95, 0.72, 0.42]) * 0.55; g *= (0.75 + 0.5 * np.exp(-((y - 70) / 90) ** 2) + 0.05 * n)[..., None]; g[:26] = np.array([1, 0.84, 0.58]) * 0.75; g[96:102] = np.array([0.8, 0.25, 0.16]) * 0.6
        for q in range(10, w - 20, 27):
            g[104:150, q:q + 20] = np.array([[.9, .5, .3], [.5, .7, .62], [1, .82, .55]][r.integers(0, 3)]) * (0.25 + 0.25 * r.random())
        g[164:172] = np.array([1, 0.9, 0.7]) * 0.7; g[172:] = np.array([0.55, 0.17, 0.12]) * 0.55; g[196:200] = np.array([0.9, 0.85, 0.7]) * 0.5
        for q in np.arange(40, w, 86):                                                 # stools and lamps
            s_ = (np.hypot((x - q) / 1.8, y - 184) < 9) | ((np.abs(x - q) < 3) & (y > 184)); g = np.where(s_[..., None], np.array([0.75, 0.12, 0.10]) * 0.6, g); l_ = (np.abs(x - q - 30) < (y - 28) * 0.7 + 4) & (y > 28) & (y < 48); g = np.where(l_[..., None], np.array([1.0, 0.86, 0.56]), g); g += np.array([1, 0.7, 0.35]) * (0.35 * np.exp(-(np.hypot(x - q - 30, y - 56) / 34) ** 2))[..., None]
        for q in ((120, 390) if k == 0 else (260,)):                                   # people, only as shapes
            b_ = (np.hypot((x - q) / 1.0, (y - 122)) < 13) | (np.hypot((x - q) / 1.35, (y - 172) / 2.0) < 19); g = np.where(b_[..., None], np.array([0.16, 0.09, 0.06]), g)
        dc = np.clip(g * 0.22, 0, 1) + rgb(20, 22, 24); a = np.full((h, w), 0.50, F32); put(nm, dc, a, g)
    x_, y_, w, h = P["dusty"]; n = fbm(h, w, 6, 6, 31, 6, 0.6); y, x = grid(h, w); st = np.clip(gn(h, w, 30, 1, 32), 0, 1); e = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)); a = np.clip(0.20 + 0.32 * sstep(-0.2, 0.7, n) + 0.25 * st + 0.35 * np.exp(-e / 9), 0.14, 0.75); put("dusty", tinted(h, w, rgb(176, 178, 160), 0.1, n), a, np.zeros((h, w, 3)))
    x_, y_, w, h = P["clear"]; put("clear", tinted(h, w, rgb(60, 66, 68)), np.full((h, w), 0.16, F32), np.zeros((h, w, 3)))
    for nm, col in (("g_warm", (1, 0.72, 0.38)), ("g_white", (1, 0.90, 0.72)), ("g_red", (1, 0.13, 0.06)), ("g_cyan", (0.16, 0.85, 0.88)), ("g_pink", (1, 0.22, 0.42)), ("g_amber", (1, 0.55, 0.12))):
        x_, y_, w, h = P[nm]; put(nm, tinted(h, w, rgb(180, 170, 150)), np.full((h, w), 0.4, F32), tinted(h, w, np.array(col, F32)))
    x_, y_, w, h = P["g_milk"]; put("g_milk", tinted(h, w, rgb(200, 190, 170)), 0.5 * np.ones((h, w)), srgb(tinted(h, w, np.array([1, 0.84, 0.58], F32)) * 0.13)); x_, y_, w, h = P["g_globe"]; y, x = grid(h, w); put("g_globe", tinted(h, w, rgb(200, 190, 170)), 0.5 * np.ones((h, w)), tinted(h, w, np.array([1, 0.86, 0.60], F32)) * 0.85); x_, y_, w, h = P["g_box"]; y, x = grid(h, w); tube_ = np.exp(-((np.mod(y, 30) - 15) / 7) ** 2); put("g_box", tinted(h, w, rgb(200, 194, 180)), 0.5 * np.ones((h, w)), np.array([1, 0.92, 0.74], F32) * (0.55 + 0.45 * tube_)[..., None])
    return day, glow


def stage_tex(which=("wood", "hard", "kit", "panes")):
    for name in which:
        t = time.time()
        if name == "panes":
            d, g = panes(); save_img(f"{OUT}/glass_a.webp", d, 88); save_img(f"{OUT}/night_a.webp", g, 88); log(f"panes {time.time() - t:.1f}s"); continue
        z, c, r, m, a = dict(wood=wood_sheet, hard=hard_sheet, kit=kit_sheet)[name](); n = normals(z); save_img(f"{OUT}/{name}_a.webp", np.clip(c, 0.10, 0.94), 84); save_normal(f"{OUT}/{name}_n.jpg", n, 72 if name == "hard" else 80)
        h, w = z.shape; orm = np.stack([a, np.clip(r, 0.12, 1) * np.ones_like(a), m], -1).reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)); save_img(f"{OUT}/{name}_o.jpg", orm, 82); log(f"{name} {time.time() - t:.1f}s")
    log({f: os.path.getsize(f"{OUT}/{f}") // 1024 for f in sorted(os.listdir(OUT)) if f.endswith(("webp", "jpg"))})


if __name__ == "__main__":
    stage_tex(sys.argv[1:] or ("wood", "hard", "kit", "panes"))
