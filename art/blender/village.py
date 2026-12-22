"""village.glb : the finish area by the beach.  Surf shack, lifeguard tower, picnic table, bench, surf rack, pier.

    tools/heavy.sh /opt/blenv/bin/python art/blender/village.py tex          # two atlases into $DK_WORK/village
    tools/heavy.sh /opt/blenv/bin/python art/blender/village.py build        # GLB and .blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/village.py shot <view> [...]

Frame: glTF, origin on the ground at the centre, front +Z.  The pier is the exception that needs reading: x = 0 is its
axis, it runs along Z with the sea end at +Z, and y = 0 is MEAN SEA LEVEL (deck 3.3 m above it, piles go to -9 m).
Materials: village_wood (trim sheet, 341 px/m, repeats along u every 6 m), village_kit (atlas), village_glow (emissive
bulbs and lamp glass).  COLOR_0.B is baked sky visibility (data, not a colour), R and G are 0.
Shack and pier are made for sloping ground: posts and steps run on to 1.9 m below the shack's origin, and the steps at the
shore end of the pier go down to 1.1 m above the sea.
    tools/heavy.sh /opt/blenv/bin/python art/blender/village.py world w_shack [...]   # where art/world has put them
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import *            # the shared texture and mesh toolkit
from arch import slab as _slab, frame
from PIL import ImageDraw, ImageFont

OUTV = os.path.join(WORK, "village"); os.makedirs(OUTV, exist_ok=True)
W, H = 2048, 1024
PPV = 2048 / 6.0                                          # timber sheet: pixels per metre
GREY, DARK, WARM, SILVER = rgb(133, 119, 101), rgb(74, 63, 52), rgb(136, 104, 74), rgb(158, 150, 137)
TEAL, FOAM, CREAMP, SKY = rgb(92, 134, 130), rgb(128, 160, 150), rgb(206, 196, 172), rgb(126, 156, 168)
S_CREAM, S_INK, S_ORANGE, S_RED, S_YELLOW = rgb(226, 215, 192), rgb(46, 36, 33), rgb(216, 112, 46), rgb(158, 46, 38), rgb(228, 172, 66)

# timber strips: name -> (first row, rows)
STRIPS = {}
_y = 0
for _n, _h in [(f"bare{i}", 52) for i in range(8)] + [("teal0", 88), ("teal1", 88), ("cream0", 88), ("sky0", 88)] + [("batt0", 20), ("batt1", 20), ("pile", 118), ("end", 58)]:
    STRIPS[_n] = (_y, _h); _y += _h + 2
assert _y <= H + 2, _y

# kit atlas: x, y, width, height
K = dict(roof=(0, 0, 640, 512), awning=(644, 0, 380, 300), valance=(644, 304, 380, 60), window=(1028, 0, 200, 240), chalk=(1232, 0, 170, 240), shelves=(1406, 0, 642, 240),
         sign=(1028, 244, 760, 122), num=(1792, 244, 120, 122), cooler=(1916, 244, 132, 122), rust=(644, 368, 190, 144), galv=(838, 368, 186, 144), rope=(1028, 370, 300, 30), black=(1028, 404, 100, 108),
         white=(1132, 404, 100, 108), red=(1236, 404, 100, 108), flagy=(1340, 370, 230, 142), concrete=(1574, 370, 236, 142), crate=(1814, 370, 234, 142),
         board0=(0, 516, 1022, 124), board1=(1026, 516, 1022, 124), board2=(0, 644, 1022, 124), board3=(1026, 644, 1022, 124), board4=(0, 772, 1022, 124), board5=(1026, 772, 1022, 124),
         life=(0, 900, 300, 122), canvas=(304, 900, 300, 122), tin=(608, 900, 300, 122), towel=(912, 900, 220, 122), glassy=(1136, 900, 120, 122), fin=(1260, 900, 160, 122), poster=(1424, 900, 300, 122), tide=(1728, 900, 320, 122))


def kreg(name, inset=1.5):
    x, y, w, h = K[name]
    return (x + inset) / W, 1 - (y + h - inset) / H, (x + w - inset) / W, 1 - (y + inset) / H


# =====================================================================================================================
#  textures
# =====================================================================================================================
def timber(h, w, ppm, seed, tone=GREY, ring=0.0065, knots=4, bleach=0.6, checks=1.0):
    """One sawn board seen on its broad face, grain along u.  Lines bend round knots; weather has cut the soft wood away.
    Returns height (m), colour, roughness and the grain value (0 soft .. 1 hard)."""
    Lx, Ly = w / ppm, h / ppm; r = rng(seed); y = ((np.arange(h) + 0.5) / ppm)[:, None]; x = ((np.arange(w) + 0.5) / ppm)[None]
    q = y + gn(h, w, Lx / 1.7, max(1, Ly / 0.3), seed + 1) * 0.014 + gn(h, w, Lx / 0.45, max(1, Ly / 0.10), seed + 2) * 0.0035; kn = np.zeros((h, w), F32); kr = np.zeros((h, w), F32)
    for k in range(int(r.poisson(knots))):
        kx, ky, s = r.random() * Lx, r.random() * Ly, 0.006 + 0.012 * r.random() ** 1.5; dx = (x - kx + Lx / 2) % Lx - Lx / 2; dy = y - ky; d = np.hypot(dx / 1.5, dy)
        q = q + np.sign(dy) * s * 0.95 * np.exp(-(np.hypot(dx / 3.6, dy) / (s * 1.7)) ** 2); m = sstep(s, s * 0.8, d); kn = np.maximum(kn, m); kr = np.where(m > 0, 0.5 + 0.5 * np.sin(d / 0.0011), kr)
    t = q / ring + r.random() * 500; tab = r.random(4096); look = lambda v: np.interp(np.mod(v, 4095), np.arange(4096), tab)
    g = 0.62 * look(t) + 0.38 * look(t * 2.9 + 77); g = (sstep(0.18, 0.82, g)).astype(F32); g = np.where(kn > 0.5, 0.35 + 0.5 * kr, g)
    fib = gn(h, w, Lx / 0.075, h / 2.3, seed + 5); fib2 = gn(h, w, Lx / 0.25, h / 3.7, seed + 6)
    ck = gn(h, w, Lx / 0.85, max(2, Ly / 0.021), seed + 7, warp=(np.zeros((h, w), F32), (q - y) / Ly * 0.9)); cm = sstep(0.10, 0.55, gn(h, w, Lx / 0.7, max(1, Ly / 0.09), seed + 8)); crack = np.exp(-(ck / 0.045) ** 2) * cm * checks
    low = fbm(h, w, Lx / 0.9, max(1, Ly / 0.25), seed + 9, 4, 0.55); c = np.empty((h, w, 3), F32); c[:] = tone
    c = mixc(c, WARM, sstep(0.1, 0.9, -low) * 0.45 * (1 - bleach * 0.6)); c = mixc(c, SILVER, sstep(-0.2, 0.8, low) * bleach * 0.7); c *= (0.74 + 0.36 * g)[..., None]; c *= (1 + 0.075 * fib + 0.05 * fib2)[..., None]
    c = mixc(c, rgb(84, 62, 45), kn * 0.75); c = mixc(c, rgb(44, 37, 31), crack * 0.85)
    ht = 0.00075 * (g - 0.5) + 0.00016 * fib + 0.0001 * fib2 - 0.0022 * crack + 0.0004 * kn + 0.0006 * low
    return ht.astype(F32), c, (0.84 - 0.05 * g + 0.04 * low).astype(F32), g


def nails(h, w, ppm, c, z, ro, me, xs, ys, run=0.16, seed=1, size=0.0042):
    """Nail heads with a dent and a run of rust towards smaller u (down, on upright boards)."""
    r = rng(seed); yy = ((np.arange(h) + 0.5) / ppm)[:, None]; xx = ((np.arange(w) + 0.5) / ppm)[None]; Lx = w / ppm
    wob = gn(h, w, Lx / 0.12, max(2, h / 6), seed + 3)
    for nx in xs:
        for ny in ys:
            ax, ay = nx + r.normal(0, 0.006), ny + r.normal(0, 0.004); dx = (xx - ax + Lx / 2) % Lx - Lx / 2; dy = yy - ay; d = np.hypot(dx, dy)
            tail = np.where(dx < 0, np.exp(dx / (run * (0.5 + r.random()))), np.exp(-(dx / 0.006) ** 2)) * np.exp(-((dy + 0.002 * wob) / (0.0045 + 0.010 * np.clip(-dx, 0, 0.3))) ** 2)
            c = mixc(c, rgb(104, 68, 46), np.clip(tail * 0.72, 0, 0.72)); m = sstep(size * 1.15, size * 0.85, d); c = mixc(c, rgb(86, 62, 50), m); z = z - 0.0012 * np.exp(-(d / (size * 1.7)) ** 2) + 0.0009 * m; me = np.maximum(me, m * 0.35); ro = lerp(ro, 0.6, m)
    return c, z, ro, me


def painted(h, w, ppm, seed, col, wear=0.5, tone=GREY):
    """Board under old paint: gone from the ridges and the edges first, chalky where it survives."""
    z, wood, ro, g = timber(h, w, ppm, seed, tone, bleach=0.8, checks=0.8); Lx, Ly = w / ppm, h / ppm; r = rng(seed + 50)
    n = fbm(h, w, Lx / 0.35, max(1, Ly / 0.14), seed + 51, 6, 0.62); n2 = fbm(h, w, Lx / 0.06, max(2, Ly / 0.012), seed + 52, 4, 0.6); y = (np.arange(h) + 0.5) / ppm; e = np.minimum(y, Ly - y)[:, None]
    keep = n + 0.42 * n2 - 0.35 * (g - 0.5) - 0.5 * np.exp(-(e / 0.010) ** 2) + (0.62 - wear * 1.1); m = sstep(-0.05, 0.05, keep); crk = np.exp(-(gn(h, w, Lx / 0.5, h / 3.0, seed + 53) / 0.05) ** 2) * sstep(0.7, 0.0, keep)
    p = np.empty((h, w, 3), F32); p[:] = col; p *= (1 + 0.045 * n + 0.03 * n2)[..., None]; p = mixc(p, col * 0.55 + 0.42, sstep(0.0, 0.9, fbm(h, w, Lx / 0.8, max(1, Ly / 0.3), seed + 54, 4)) * 0.35); p = mixc(p, wood * 0.8, crk * 0.65)
    p *= (1 - 0.10 * (1 - g))[..., None]; edge = np.exp(-((keep - 0.05) / 0.05) ** 2) * m
    return z * (1 - 0.45 * m) + 0.0005 * m + 0.0004 * edge, mixc(wood * 0.96, p, m), lerp(ro, 0.70, m), m


def round_edges(z, ppm, r=0.006):
    h = z.shape[0]; y = (np.arange(h) + 0.5) / ppm; e = np.minimum(y, h / ppm - y)[:, None]
    return z - np.clip(r - e, 0, None) ** 2 / (2 * r) * 0.9


def wood_sheet():
    Z = np.zeros((H, W), F32); C = np.zeros((H, W, 3), F32); C[:] = GREY; R = np.full((H, W), 0.85, F32); M = np.zeros((H, W), F32); A = np.ones((H, W), F32); Lx = W / PPV

    def put(name, z, c, r, m=None):
        y, h = STRIPS[name]; ao = cavity(z * PPV, scales=(1.2, 3, 8), k=(0.8, 0.6, 0.4))
        for k in range(y - 1 if y else y, min(H, y + h + 1)):
            j = min(max(k - y, 0), h - 1); Z[k] = z[j]; C[k] = c[j]; R[k] = r[j]; A[k] = ao[j]
            if m is not None:
                M[k] = m[j]
    r = rng(7)
    for i in range(8):                                                  # bare boards, no two of one age
        y, h = STRIPS[f"bare{i}"]; tone = lerp(GREY, [WARM, SILVER, GREY, DARK][i % 4], 0.10 + 0.22 * r.random()) * (0.92 + 0.16 * r.random()); z, c, ro, g = timber(h, W, PPV, 100 + 13 * i, tone, ring=0.0055 + 0.003 * r.random(), knots=5, bleach=0.35 + 0.5 * r.random())
        me = np.zeros((h, W), F32); c, z, ro, me = nails(h, W, PPV, c, z, ro, me, np.arange(0.30, Lx, 0.60) if i % 2 else np.arange(0.42, Lx, 1.20), (0.035, h / PPV - 0.035), 0.05, 200 + i, 0.0045); put(f"bare{i}", round_edges(z, PPV), c, ro, me)
    for name, col, sd, wear in (("teal0", TEAL, 301, 0.42), ("teal1", lerp(TEAL, FOAM, 0.45), 317, 0.55), ("cream0", CREAMP, 331, 0.46), ("sky0", SKY, 347, 0.44)):
        y, h = STRIPS[name]; z, c, ro, m = painted(h, W, PPV, sd, col, wear); me = np.zeros((h, W), F32); c, z, ro, me = nails(h, W, PPV, c, z, ro, me, np.arange(0.20, Lx, 1.0), (0.045, h / PPV - 0.045), 0.22, sd + 5); put(name, round_edges(z, PPV, 0.004), c, ro, me)
    for name, col, sd in (("batt0", lerp(TEAL, FOAM, 0.15), 361), ("batt1", CREAMP, 367)):
        y, h = STRIPS[name]; z, c, ro, m = painted(h, W, PPV, sd, col, 0.5); me = np.zeros((h, W), F32); c, z, ro, me = nails(h, W, PPV, c, z, ro, me, np.arange(0.35, Lx, 0.75), (h / PPV / 2,), 0.20, sd + 5); put(name, round_edges(z, PPV, 0.007), c, ro, me)
    y, h = STRIPS["pile"]; z, c, ro, g = timber(h, W, PPV, 401, lerp(GREY, DARK, 0.45), ring=0.012, knots=9, bleach=0.35, checks=1.6)       # driven round piles, creosote in the cracks
    n1 = fbm(h, W, 14, 2, 403, 5, 0.6); c = mixc(c, rgb(58, 50, 43), sstep(0.0, 0.7, n1) * 0.55); put("pile", z * 2.0, c, ro)
    y, h = STRIPS["end"]; yy = (np.arange(h)[:, None] + 0.5) / h; xx = (np.arange(W)[None] + 0.5) / h; cell = np.floor(xx / 2); rr = np.hypot(xx - cell * 2 - 1 + 0.3 * np.sin(cell * 7), (yy - 1.5) * 1.0) * 9 + 0.35 * fbm(h, W, 30, 1, 411, 4)       # end grain, one print per 2 h
    gg = 0.5 + 0.5 * np.sin(rr * 6.28); rad = np.exp(-(gn(h, W, 60, 1, 413) / 0.05) ** 2); c = np.empty((h, W, 3), F32); c[:] = lerp(GREY, DARK, 0.25); c *= (0.80 + 0.28 * gg)[..., None]; c = mixc(c, rgb(46, 38, 32), rad * 0.6); put("end", (0.0004 * gg - 0.001 * rad).astype(F32), c, np.full((h, W), 0.9, F32))
    return Z, C, R, M, A


def fnt(path, size):
    return ImageFont.truetype(path, size)


def text_cov(text, w, h, font, size, k=4, anchor="mm", shift=(0, 0), track=0):
    im = Image.new("L", (w * k, h * k), 0); d = ImageDraw.Draw(im); f = fnt(font, size * k)
    if track:
        L_ = sum(f.getlength(c) for c in text) + track * k * (len(text) - 1); x = (w * k - L_) / 2 + shift[0] * k
        for c in text:
            d.text((x, h * k / 2 + shift[1] * k), c, font=f, fill=255, anchor="lm"); x += f.getlength(c) + track * k
    else:
        d.text((w * k / 2 + shift[0] * k, h * k / 2 + shift[1] * k), text, font=f, fill=255, anchor=anchor)
    return np.asarray(im.resize((w, h), Image.LANCZOS), F32) / 255


CALADEA = next((p for p in ("/usr/share/fonts/truetype/crosextra/Caladea-BoldItalic.ttf",) if os.path.exists(p)), "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
INTERB = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"; INTERI = "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf"; INTERM = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"


def kit_sheet():
    Z = np.zeros((H, W), F32); C = np.zeros((H, W, 3), F32); C[:] = 0.4; R = np.full((H, W), 0.7, F32); M = np.zeros((H, W), F32); A = np.ones((H, W), F32)

    def put(name, c, z=None, r=None, m=None, a=None):
        x, y, w, h = K[name]; sl = (slice(y, y + h), slice(x, x + w)); C[sl] = np.clip(c, 0, 1)
        for arr, v in ((Z, z), (R, r), (M, m), (A, a)):
            if v is not None:
                arr[sl] = v
    dirt, rust, rust2 = rgb(150, 128, 98), rgb(122, 78, 50), rgb(94, 58, 40)
    size = lambda n: (K[n][3], K[n][2])
    def flat(n, col):
        h, w = size(n); c = np.empty((h, w, 3), F32); c[:] = col; return c, h, w
    # ---- corrugated roof: three galvanised sheets (640 px = 2.4 m across the waves, 512 px down the slope), rust from the laps and the screws
    h, w = size("roof"); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 6, 4, 1, 6, 0.6); n2 = fbm(h, w, 40, 3, 2, 4, 0.6); sp = worley(h, w, 90, 72, 3); c = np.empty((h, w, 3), F32); c[:] = rgb(148, 149, 146); c *= (1 + 0.10 * (sp[2] - 0.5) + 0.05 * n1)[..., None]
    sid = np.floor(xx / (w / 3)); c *= (1 + np.array([0.02, -0.06, 0.05])[sid.astype(int)])[..., None]; low = sstep(0.35, 1.0, yy / h); lap = np.exp(-(np.minimum(np.mod(xx, w / 3), w / 3 - np.mod(xx, w / 3)) / 13) ** 2)
    rs = sstep(0.18, 0.62, n1 * 0.8 + 0.55 * n2 + 0.55 * low * np.array([1.0, 0.45, 0.8])[sid.astype(int)] + 0.35 * lap - 0.10); zz = 0.3 * n1; me = 0.42 * (1 - rs); ro = 0.56 + 0.32 * rs + 0.05 * n1
    for sy in (26, 180, 340, 486):
        for sx in np.arange(20, w, 40.5):
            d = np.hypot(xx - sx, yy - sy); run = np.exp(-((xx - sx) / 4.5) ** 2) * np.where(yy > sy, np.exp(-(yy - sy) / (26 + 30 * abs(math.sin(sx)))), 0); rs = np.maximum(rs, run * 0.75); zz += 1.8 * np.exp(-(d / 3.0) ** 2)
    c = mixc(c, lerp(rust, rust2, np.clip(0.5 + n2, 0, 1)[..., None]), np.clip(rs, 0, 1) * 0.92); c = mixc(c, rgb(176, 172, 160), sstep(0.35, 0.8, -n1) * (1 - rs) * 0.4); put("roof", c, zz - 0.8 * rs * n2, ro, np.clip(me, 0, 1))
    # ---- striped canvas awning and valance, sun-bleached along the ribs
    for name, rows in (("awning", 0), ("valance", 1)):
        h, w = size(name); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 8, 6, 11 + rows, 5, 0.6); s = np.mod(np.floor(xx / (w / 10)), 2)[..., None]; c = np.where(s > 0, S_CREAM, lerp(S_ORANGE, S_CREAM, 0.14)); wv = np.sin(xx * 1.57) * np.sin(yy * 1.57)
        c = c * (1 + 0.05 * n1 + 0.03 * wv)[..., None]; c = mixc(c, dirt * 0.8, sstep(0.0, 0.9, n1) * 0.30 + (sstep(0.80, 1.0, yy / h) * 0.30 if not rows else 0)); st = np.exp(-(np.abs(np.mod(xx + w / 20, w / 10) - w / 20) / 1.2) ** 2); put(name, c, 0.35 * wv - 0.8 * st + n1, 0.82)
    h, w = size("canvas"); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 6, 3, 13, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(172, 160, 134); put("canvas", c * (1 + 0.08 * n1)[..., None], 0.35 * np.sin(xx * 1.57) * np.sin(yy * 1.57) + 1.5 * n1, 0.85)
    # ---- window: four panes, old curtain and the sky in dusty glass, frame painted cream
    h, w = size("window"); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 5, 6, 21, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(44, 50, 54); cur = (np.abs(xx - w / 2) > 34 + 10 * np.sin(yy / 38.0)); fold = 0.5 + 0.5 * np.sin(xx * 0.55 + 2 * np.sin(yy / 60))
    c = np.where(cur[..., None], lerp(rgb(96, 86, 72), rgb(150, 136, 112), fold[..., None]), c); c = mixc(c, rgb(118, 130, 138), sstep(0.2, 1.0, 1 - yy / h + 0.25 * n1) * 0.40); c = mixc(c, dirt, sstep(0.55, 1.0, yy / h + 0.2 * n1) * 0.40)
    fr = (xx < 14) | (xx > w - 15) | (yy < 14) | (yy > h - 15) | (np.abs(xx - w / 2) < 5) | (np.abs(yy - h / 2) < 5); c = np.where(fr[..., None], CREAMP * (0.95 + 0.10 * n1[..., None]), c); put("window", c, np.where(fr, 5.0, 0.0), np.where(fr, 0.7, 0.18 + 0.25 * sstep(0.5, 1, yy / h)), None, np.where(fr, 1, 0.9))
    # ---- chalk board
    h, w = size("chalk"); n1 = fbm(h, w, 5, 6, 31, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(48, 52, 49); c = mixc(c, rgb(104, 106, 100), sstep(0.0, 0.8, n1) * 0.30); yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    im = Image.new("L", (w * 4, h * 4), 0); d = ImageDraw.Draw(im); f1, f2 = fnt(CALADEA, 84), fnt(CALADEA, 60); d.text((w * 2, 88), "today", font=f1, fill=255, anchor="mm")
    for i, (a, b) in enumerate((("boards", "15"), ("wetsuits", "10"), ("wax", "3"), ("cold drinks", "2"), ("lost fins", "free"))):
        d.text((70, 220 + i * 120), a, font=f2, fill=220, anchor="lm"); d.text((w * 4 - 66, 220 + i * 120), b, font=f2, fill=220, anchor="rm")
    d.line([(90, 142), (w * 4 - 90, 136)], fill=255, width=7); tx = np.asarray(im.resize((w, h), Image.LANCZOS), F32) / 255 * (0.75 + 0.3 * n1); c = mixc(c, rgb(214, 210, 198), np.clip(tx, 0, 1) * 0.85)
    fr = (xx < 9) | (xx > w - 10) | (yy < 9) | (yy > h - 10); c = np.where(fr[..., None], WARM * 0.9 * (1 + 0.1 * n1[..., None]), c); put("chalk", c, np.where(fr, 4, 0) + 0.3 * n1, 0.86)
    # ---- the shop's back wall behind the counter: shelves, folded shirts, jars of wax, leashes, a hanging lamp's worth of light left out on purpose
    h, w = size("shelves"); r = rng(41); n1 = fbm(h, w, 16, 6, 42, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(104, 84, 62); yy, xx = np.mgrid[0:h, 0:w].astype(F32); c *= (1 + 0.10 * n1 - 0.10 * (np.mod(xx, 32) < 2))[..., None]; pal = [S_CREAM, S_ORANGE, S_RED, S_YELLOW, TEAL, SKY, rgb(70, 74, 88), rgb(180, 170, 150)]
    for sy in (78, 152, 226):
        c[sy:sy + 7] = rgb(138, 112, 82); c[sy + 7:sy + 12] *= 0.6; x = 8
        while x < w - 30:
            t = r.random(); ww = int(16 + 34 * r.random()); hh = int(18 + 34 * r.random()); col = pal[r.integers(0, len(pal))] * (0.72 + 0.2 * r.random())
            if t < 0.45:                                                # folded stack
                for q in range(0, hh, 7):
                    c[sy - q - 7:sy - q - 1, x:x + ww + 8] = pal[r.integers(0, len(pal))] * (0.65 + 0.2 * r.random())
                x += ww + 16
            elif t < 0.8:                                               # box or tin
                c[sy - hh:sy, x:x + ww] = col; c[sy - hh + 5:sy - hh + 12, x + 3:x + ww - 3] = col * 0.5 + 0.35; x += ww + 7
            else:
                x += ww
    put("shelves", c * 0.80, 0, 0.8)
    # ---- shop sign: hand-lettered on planks
    h, w = size("sign"); z0, wd, _, g = timber(h, w, 170.0, 51, WARM, ring=0.012, knots=6, bleach=0.3); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n = fbm(h, w, 30, 6, 53, 6, 0.62); pm = sstep(-0.62, -0.40, n - 0.25 * (g - 0.5)); c = mixc(wd, S_CREAM * (1 + 0.05 * n[..., None]), pm * 0.96)
    sh = text_cov("SURF SHACK", w, h, INTERI, 82, shift=(6, -6), track=5); tx = text_cov("SURF SHACK", w, h, INTERI, 82, shift=(1, -11), track=5); c = mixc(c, S_YELLOW * 0.95, sh * pm); c = mixc(c, S_RED, tx * sstep(-0.50, -0.30, n))
    sm = text_cov("BOARDS   WAX   COLD DRINKS", w, h, INTERM, 17, shift=(0, 43), track=4); c = mixc(c, S_INK, sm * pm)
    for a in (0.045, 0.955):                                            # a small half sun at both ends
        d = np.hypot(xx - w * a, yy - h * 0.60); up = yy < h * 0.60; rays = (np.mod(np.arctan2(yy - h * 0.60, xx - w * a) * 8 / np.pi, 1) < 0.45) & (d > 21) & (d < 31); c = mixc(c, S_ORANGE, ((d < 18) | rays) * up * pm)
    ln = (np.mod(yy, h / 3) < 1.6); c *= np.where(ln, 0.55, 1.0)[..., None]; put("sign", c, z0 * 300 - 3.0 * ln, 0.75)
    h, w = size("num"); n = fbm(h, w, 7, 7, 61, 6, 0.62); c = np.empty((h, w, 3), F32); c[:] = SKY; t = text_cov("4", w, h, INTERB, 104); c = mixc(c, S_CREAM, t * sstep(-0.6, -0.35, n)); put("num", c * (1 + 0.05 * n[..., None]), 0.5 * n, 0.7)
    # ---- small materials
    for name, col, ro, me, sd in (("rust", rust, 0.85, 0.1, 71), ("galv", rgb(146, 148, 147), 0.45, 0.8, 73), ("tin", rgb(136, 134, 128), 0.5, 0.6, 75), ("black", rgb(42, 40, 39), 0.6, 0, 77), ("white", rgb(212, 208, 196), 0.55, 0, 79), ("red", lerp(S_RED, S_ORANGE, 0.18), 0.5, 0, 81), ("fin", rgb(52, 54, 58), 0.4, 0, 83), ("glassy", rgb(238, 186, 108), 0.2, 0, 85)):
        c, h, w = flat(name, col); n = fbm(h, w, 6, 5, sd, 6, 0.6); s = sstep(0.15, 0.7, n) * (0.9 if name in ("galv", "tin") else 0.25); c = mixc(c * (1 + 0.08 * n)[..., None], rust if name in ("galv", "tin", "rust") else dirt, s * 0.6); put(name, c, 0.6 * n, ro + 0.2 * s, me * (1 - s))
    h, w = size("rope"); xx = np.arange(w)[None]; yy = np.arange(h)[:, None]; tw = 0.5 + 0.5 * np.sin((xx + yy * 1.4) * 0.52); c = np.empty((h, w, 3), F32); c[:] = rgb(176, 156, 118); put("rope", c * (0.72 + 0.34 * tw)[..., None], 3 * tw, 0.9)
    c, h, w = flat("cooler", S_RED); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n = fbm(h, w, 6, 6, 91, 5, 0.6); c = np.where((yy < h * 0.30)[..., None], S_CREAM, c); c = mixc(c, dirt, sstep(0.1, 0.8, n) * 0.3); put("cooler", c, 2.0 * (np.abs(yy - h * 0.30) < 2), 0.42)
    h, w = size("flagy"); c = np.empty((h, w, 3), F32); yy = np.arange(h)[:, None]; c[:] = np.where((yy < h / 2)[..., None], S_RED, S_YELLOW); n = fbm(h, w, 6, 4, 93, 5, 0.6); put("flagy", c * (1 + 0.06 * n)[..., None], n, 0.8)
    h, w = size("concrete"); z, c, ro = concrete(h, w, 400.0, 95, erode=0.6); put("concrete", c, z * 400, ro)
    h, w = size("crate"); c = np.zeros((h, w, 3), F32); z = np.zeros((h, w), F32)
    for i in range(3):
        a, b = i * h // 3, (i + 1) * h // 3; zz, cc, _, _ = timber(b - a, w, 420.0, 97 + i, WARM, bleach=0.3); c[a:b] = cc; z[a:b] = zz * 420; c[b - 3:b] *= 0.35; z[b - 3:b] -= 4
    t = text_cov("SALT CREEK", w, h, INTERB, 26, shift=(0, 0), track=2); c = mixc(c, S_INK, t * 0.75 * sstep(-0.5, 0.0, fbm(h, w, 9, 6, 99, 5, 0.6))); put("crate", c, z, 0.85)
    h, w = size("life"); u = np.arange(w)[None] / w; c = np.where((np.mod(u * 4, 1) < 0.28)[..., None], S_RED, S_CREAM) * np.ones((h, 1, 1)); n = fbm(h, w, 8, 4, 101, 5, 0.6); c = mixc(c * (1 + 0.05 * n)[..., None], dirt, sstep(0.2, 0.9, n) * 0.35); put("life", c, 0.8 * n, 0.6)
    h, w = size("towel"); u = np.arange(w)[None] / w; k = np.mod(np.floor(u * 9), 3).astype(int); c = np.array([S_CREAM, TEAL, S_ORANGE])[k] * np.ones((h, 1, 1)); n = fbm(h, w, 7, 5, 103, 5, 0.6); fz = blurw(rng(104).normal(size=(h, w)), 0.8); put("towel", c * (1 + 0.06 * n + 0.10 * fz)[..., None], 0.55 * fz + 1.2 * n, 0.95)
    h, w = size("poster"); c = np.empty((h, w, 3), F32); yy, xx = np.mgrid[0:h, 0:w].astype(F32); g_ = yy / h; c[:] = lerp(S_YELLOW, S_ORANGE, np.clip(g_ * 1.6, 0, 1)[..., None]); d = np.hypot(xx - w * 0.5, yy - h * 0.60); c = np.where((d < 34)[..., None], S_CREAM, c); sea = yy > h * (0.60 + 0.03 * np.sin(xx / 14)); c = np.where(sea[..., None], lerp(TEAL, S_INK, 0.35), c)
    t = text_cov("DUSKLINE", w, h, INTERB, 30, shift=(0, 42), track=4); c = mixc(c, S_CREAM, t); n = fbm(h, w, 7, 4, 105, 5, 0.6); c = mixc(c, S_CREAM * 0.8, sstep(0.2, 0.9, n) * 0.35); put("poster", c, 0.6 * n, 0.7)
    h, w = size("tide")                                                 # u = up the pile: weed, mussels, barnacles, then wet wood
    yy, xx = np.mgrid[0:h, 0:w].astype(F32); n = fbm(h, w, 9, 6, 107, 6, 0.6); u = xx / w; c = np.empty((h, w, 3), F32); c[:] = rgb(66, 64, 48); c = mixc(c, rgb(52, 50, 47), sstep(-0.2, 0.5, n)); c = mixc(c, rgb(92, 78, 62), sstep(0.62, 0.95, u + 0.16 * n))
    f1, _, sid = worley(h, w, 58, 22, 109); bn = sstep(0.42, 0.26, f1) * (sid > 0.35) * sstep(0.92, 0.55, u + 0.25 * n) * sstep(0.02, 0.25, u + 0.1 * n); ring = sstep(0.20, 0.08, f1); c = mixc(c, rgb(166, 158, 142) * (0.85 + 0.3 * sid[..., None]), bn * 0.85); c = mixc(c, rgb(70, 64, 56), ring * bn * 0.8); put("tide", c * (1 + 0.08 * n[..., None]), 4.0 * bn * (1 - ring) + 2.0 * n, 0.55 + 0.25 * bn)
    # ---- surfboards, nose at u = 1: resin tints, pin lines, stringer, wax on the deck half of the print
    def surf(i, body, art, wax=True, seed=0):
        h, w = size(f"board{i}"); yy, xx = np.mgrid[0:h, 0:w].astype(F32); u = xx / w; v = (yy / h - 0.5) * 2; n = fbm(h, w, 12, 3, 200 + i, 6, 0.6); c = np.empty((h, w, 3), F32); c[:] = body; c = art(c, u, v, n); c = np.where((np.abs(v) < 0.013)[..., None], rgb(120, 92, 64), c)
        c *= (1 + 0.025 * n)[..., None]; ro = np.full((h, w), 0.24, F32) + 0.06 * n; z = 0.35 * fbm(h, w, 9, 2, 260 + i, 2, 0.4)
        if wax:
            fz = blurw(rng(300 + i).normal(size=(h, w)).astype(F32), 0.7) * 1.6; wx = np.clip(0.55 + 0.45 * fz, 0, 1) * sstep(0.12, 0.2, u) * sstep(0.74, 0.62, u) * sstep(0.80, 0.6, np.abs(v)) * sstep(-0.6, 0.5, n); c = mixc(c, rgb(206, 198, 180), wx * 0.24); c = mixc(c, dirt, wx * sstep(0.0, 0.7, n) * 0.30); ro += 0.45 * np.clip(wx * 1.6, 0, 1); z += 0.35 * wx
        dg = pits(h, w, 14, 2, 5, 400 + i, 2.0); c = mixc(c, rgb(196, 184, 156), np.clip(dg, 0, 1) * 0.6); put(f"board{i}", c, z - 0.25 * dg, np.clip(ro, 0.12, 0.9))
    band = lambda x, a, b, s=0.004: sstep(a - s, a + s, x) * sstep(b + s, b - s, x)
    def a0(c, u, v, n):                                                 # retro stripes sweeping over a cream board
        s = u + 0.16 * v; c = mixc(c, S_RED, band(s, 0.60, 0.66)); c = mixc(c, S_ORANGE, band(s, 0.67, 0.72)); return mixc(c, S_YELLOW, band(s, 0.73, 0.765))
    def a1(c, u, v, n):                                                 # sea green, cream nose, pin line
        c = mixc(c, S_CREAM, sstep(0.70, 0.706, u - 0.10 * v ** 2)); c = mixc(c, S_CREAM, band(np.abs(v) + 0.25 * np.clip(np.abs(u - 0.5) - 0.30, 0, 1), 0.70, 0.725)); return mixc(c, S_INK, band(u - 0.10 * v ** 2, 0.692, 0.697, 0.002))
    def a2(c, u, v, n):                                                 # resin swirl from yellow to orange
        t = sstep(-0.4, 0.5, np.sin(u * 9 + 2.2 * v + 2.5 * n) * 0.6 + n); c = lerp(S_YELLOW, S_ORANGE, (t * 0.85)[..., None]); return mixc(c, S_CREAM, band(np.abs(v), 0.80, 0.84))
    def a3(c, u, v, n):                                                 # white short board, emblem near the nose
        h, w = c.shape[:2]; x = (u - 0.63) * w; y = v * h / 2; d = np.hypot(x, y); c = mixc(c, S_ORANGE, (d < 30) * (x > 0) * (np.mod(x, 9) > 2.6)); return mixc(c, S_INK, ((np.abs(y) < np.clip((-x) * 0.62, 0, 26)) & (x < -2) & (x > -42) & (np.abs(y) > np.clip((-x) * 0.07, 0, 3))).astype(F32))
    def a4(c, u, v, n):
        c = mixc(c, S_CREAM, band(v, 0.22, 0.40, 0.01)); c = mixc(c, S_CREAM, band(v, 0.48, 0.54, 0.01)); return c
    def a5(c, u, v, n):
        c = mixc(c, lerp(SKY, S_INK, 0.35), sstep(0.60, 0.15, u + 0.05 * n)); return mixc(c, S_YELLOW, band(np.abs(v), 0.62, 0.66))
    surf(0, S_CREAM, a0); surf(1, lerp(TEAL, FOAM, 0.2), a1); surf(2, S_YELLOW, a2); surf(3, rgb(222, 218, 206), a3); surf(4, lerp(S_RED, S_ORANGE, 0.12), a4); surf(5, SKY, a5)
    return Z, C, R, M, A


def stage_tex():
    for name, fn, qa, qn in (("wood", wood_sheet, 88, 86), ("kit", kit_sheet, 90, 86)):
        t = time.time(); z, c, r, m, a = fn(); z = z * PPV if name == "wood" else z; n = normals(z)
        save_img(f"{OUTV}/{name}_a.webp", np.clip(c, 0.12, 0.94), qa); save_normal(f"{OUTV}/{name}_n.jpg", n, qn)
        orm = np.stack([a, np.clip(r, 0.12, 1) * np.ones_like(a), m], -1).reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3)); save_img(f"{OUTV}/{name}_o.jpg", orm, 84); log(f"{name} {time.time() - t:.1f}s")
    log({f: os.path.getsize(f"{OUTV}/{f}") // 1024 for f in sorted(os.listdir(OUTV)) if f.endswith(("webp", "jpg"))})


# =====================================================================================================================
#  building blocks
# =====================================================================================================================
WOOD, KIT, GLOW = 0, 1, 2
LOD = 0                                                    # set by the build; every block asks it how much it may spend
V3 = lambda *a: np.array(a, float)


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def sv(name, m):
    """v coordinate m metres across a timber strip."""
    y, h = STRIPS[name]; return 1 - (y + min(max(m * PPV, 1.0), h - 1.0)) / H


def end_uv(R, p0, s, n):
    """Saw cut: end grain, any part of its strip."""
    y, h = STRIPS["end"]; u = R.random()
    return lambda q: (u + float((q - p0) @ s) / 6.0, 1 - (y + h / 2 + min(max(float((q - p0) @ n) * PPV, -h / 2 + 1), h / 2 - 1)) / H)


def plank(mb, R, p0, p1, w, t, strip="bare", up=(0, 1, 0), c=0.004, ends=True, u0=None, bottom=True):
    """Sawn board from p0 to p1 along its centre line, w across, t thick, broad side towards `up`.  Grain follows it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); a = unit(p1 - p0); n = np.asarray(up, float); n = unit(n - a * (n @ a)); s = np.cross(a, n); L_ = np.linalg.norm(p1 - p0)
    strip = f"bare{R.integers(0, 8)}" if strip == "bare" else strip; hs = STRIPS[strip][1] / PPV - 0.006; span = min(w, hs); k = span / w; off = 0.003 + R.random() * (hs - span); u0 = R.random() if u0 is None else u0; X, Y = w / 2, t / 2; mb.next()
    if not bottom:
        ring, m, closed = [(-X, -Y), (-X, Y), (X, Y), (X, -Y)], [t, 0, w, w - t], False
    elif LOD == 0 and c > 0:
        ring, m, closed = [(-X + c, Y), (X - c, Y), (X, Y - c), (X, -Y + c), (X - c, -Y), (-X + c, -Y), (-X, -Y + c), (-X, Y - c)], [c, w - c, w, w - t + 2 * c, w - t, t, t - c, 0, c], True
    else:
        ring, m, closed = [(-X, Y), (X, Y), (X, -Y), (-X, -Y)], [0, w, max(w - t, 0), min(t, w), 0], True
    v = [sv(strip, off + min(max(q, 0), w) * k) for q in m]; ends = ends and LOD == 0
    loft(mb, [np.array([p + s * x + n * y for x, y in ring]) for p in (p0, p1)], lambda i, j: (u0 + i * L_ / 6.0, v[j]), WOOD, closed, ends and closed, ends and closed, face=-s, cap_uv=end_uv(R, p0, s, n))
    if ends and not closed:
        f = end_uv(R, p0, s, n)
        for p, q in ((p0, 1), (p1, -1)):
            V = np.array([p + s * x + n * y for x, y in ring]); mb.next(); mb.add(V, [[0, 1, 2, 3][::q]], [[f(V[i]) for i in [0, 1, 2, 3][::q]]], WOOD)


def pole(mb, R, p0, p1, r0, r1=None, n=8, strip="pile", cap=True):
    """Round timber; the strip runs up one half of the girth and back down the other."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); r1 = r0 if r1 is None else r1; t, a, b = frame(p1 - p0); L_ = np.linalg.norm(p1 - p0); hs = STRIPS[strip][1] / PPV - 0.006; k = max(1.0, math.pi * r0 / hs); u0 = R.random(); an = np.arange(n) / n * 2 * np.pi + R.random(); c = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b
    v = [sv(strip, 0.003 + min(hs, math.pi * r0) * (1 - abs(2 * j / n - 1))) for j in range(n + 1)]; mb.next()
    loft(mb, [p0 + c * r0, p1 + c * r1], lambda i, j: (u0 + i * L_ / 6.0 / k, v[j]), WOOD, True, False, cap, cap_uv=end_uv(R, p1, a, b))


def lathe(mb, p0, p1, prof, n, reg, mat=KIT, cap0=False, cap1=False):
    """Turned part: prof = [(0..1 along the axis, radius)], printed with one atlas region."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); t, a, b = frame(p1 - p0); an = np.arange(n) / n * 2 * np.pi; c = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b; x0, y0, x1, y1 = kreg(reg, 3); mb.next()
    loft(mb, [p0 + (p1 - p0) * f + c * r for f, r in prof], lambda i, j: (x0 + (x1 - x0) * j / n, y0 + (y1 - y0) * prof[i][0]), mat, True, cap0, cap1, cap_uv=lambda q: ((x0 + x1) / 2, (y0 + y1) / 2))


def pipe(mb, pts, r, n, reg="galv", mat=KIT, closed=False):
    pts = np.asarray(pts, float); t = np.gradient(pts, axis=0); a = V3(0.31, 0.12, 1.0); x0, y0, x1, y1 = kreg(reg, 3); rings = []; an = np.arange(n) / n * 2 * np.pi
    if closed:
        pts = np.vstack([pts, pts[:1]]); t = np.vstack([np.roll(pts[:-1], -1, 0) - np.roll(pts[:-1], 1, 0), [pts[1] - pts[-2]]])
    for i in range(len(pts)):
        ti = unit(t[i]); a = unit(a - ti * (a @ ti)); b = np.cross(ti, a); rings.append(pts[i] + r * (np.cos(an)[:, None] * a + np.sin(an)[:, None] * b))
    mb.next(); loft(mb, rings, lambda i, j: (x0 + (x1 - x0) * (i % 5 if i % 10 < 5 else 5 - i % 5) / 5, y0 + (y1 - y0) * j / n), mat, True)


def box(mb, c, size, regs, **kw):
    if LOD:
        kw["bevel"] = 0.0
    _slab(mb, c, size, regs, kw.pop("mat", KIT), region=kreg, **kw)


def sheet(mb, P, uv, mat=KIT, both=True, gap=0.003):
    """Grid of points (rows, columns, 3) as thin cloth or tin: a skin, and one for the other side."""
    P = np.asarray(P, float); ny, nx, _ = P.shape; F = cut([[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i] for j in range(ny - 1) for i in range(nx - 1)]); uv = np.asarray(uv, float).reshape(-1, 2)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9) * gap / 2; mb.next(); mb.add((P + N).reshape(-1, 3), F, uv, mat)
    if both:
        mb.next(); mb.add((P - N).reshape(-1, 3), [f[::-1] for f in F], uv, mat)


def quad(mb, a, b, c, d, reg, mat=KIT):
    """Print on a flat rectangle, corners counter-clockwise from the lower left as you look at it."""
    u0, v0, u1, v1 = kreg(reg); mb.next(); mb.add(np.array([a, b, c, d], float), [[0, 1, 2, 3]], [[(u0, v0), (u1, v0), (u1, v1), (u0, v1)]], mat)


def boarding(mb, R, o, a, out, width, y0, top, strips, holes=(), bw=0.236, batten="batt0", jag=0.012):
    """Upright boards with battens over the joints.  o = lower left corner seen from outside, a = along the wall, top(s) = height
    of the wall at s metres, holes = [(s0, s1, y0, y1)].  Rust runs point down."""
    o, a, out = (np.asarray(q, float) for q in (o, a, out)); up = V3(0, 1, 0); n = int(math.ceil(width / bw - 0.2)); bw = width / n
    for i in range(n):
        st = strips[R.integers(0, len(strips))]; u = R.random(); dep = R.normal(0, 0.0025) + 0.004 * R.random(); cut = sorted({i * bw, (i + 1) * bw} | {h for q in holes for h in q[:2] if i * bw + 0.01 < h < (i + 1) * bw - 0.01}); low = y0 - jag * R.random(); flip = R.random() < 0.5
        for sa, sb in zip(cut[:-1], cut[1:]):
            m = (sa + sb) / 2; hs = sorted([(q[2], q[3]) for q in holes if q[0] - 0.01 < m < q[1] + 0.01]); y = low
            for ya, yb in hs + [(None, None)]:
                t0, t1 = (top(sa), top(sb)) if ya is None else (ya, ya)
                if min(t0, t1) - y > 0.01:
                    f = lambda s: sv(st, (s - i * bw if not flip else (i + 1) * bw - s) / bw * STRIPS[st][1] / PPV); V = [o + a * sa + up * (y - o[1]), o + a * sb + up * (y - o[1]), o + a * sb + up * (t1 - o[1]), o + a * sa + up * (t0 - o[1])]
                    mb.next(); mb.add(np.array(V) + out * dep, [[0, 1, 2, 3]], [[(u + (q[1]) / 6.0, f(s)) for q, s in zip(V, (sa, sb, sb, sa))]], WOOD)
                y = yb
    for i in range(n + 1):
        s = min(max(i * bw, 0.024), width - 0.024); hs = sorted([(q[2], q[3]) for q in holes if q[0] - 0.02 < s < q[1] + 0.02]); y = y0 - jag * R.random(); u = R.random()
        for ya, yb in hs + [(None, None)]:
            t = top(s) if ya is None else ya
            if t - y > 0.05:
                w, d, c = 0.024 * (1 + 0.08 * R.normal()), 0.019, 0.004; pr = [(-w, 0), (-w, d - c), (-w + c, d), (w - c, d), (w, d - c), (w, 0)] if LOD == 0 else [(-w, 0), (-w, d), (w, d), (w, 0)]; vv = np.linspace(0.002, STRIPS[batten][1] / PPV - 0.002, len(pr)); lean = R.normal(0, 0.002)
                mb.next(); loft(mb, [np.array([o + a * (s + x + lean * q) + out * z + up * (yy - o[1]) for x, z in pr]) for q, yy in ((-1, y), (1, t))], lambda ii, j: (u + (y if ii == 0 else t) / 6.0, sv(batten, vv[j])), WOOD, False, face=-a)
            y = yb


def lapped(mb, R, corner, width, height, strips, holes=(), bh=0.185, out=(0, 0, 1)):
    """Horizontal lap siding on a wall given by corner(s, y) -> point; every board leans out at its foot."""
    out = np.asarray(out, float); n = int(round(height / bh)); bh = height / n
    for i in range(n):
        st = strips[R.integers(0, len(strips))]; u = R.random(); ya, yb = i * bh, (i + 1) * bh; seg = [(0.0, width)]
        for s0, s1, h0, h1 in holes:
            if h0 < (ya + yb) / 2 < h1:
                seg = [q for a, b in seg for q in ((a, min(b, s0)), (max(a, s1), b)) if q[1] - q[0] > 0.01]
        for a, b in seg:
            p = [corner(a, ya) + out * 0.016, corner(b, ya) + out * 0.016, corner(b, yb) + out * 0.002, corner(a, yb) + out * 0.002, corner(a, ya), corner(b, ya)]; h = STRIPS[st][1] / PPV
            mb.next(); mb.add(np.array(p[:4]), [[0, 1, 2, 3]], [[(u + a / 6, sv(st, h)), (u + b / 6, sv(st, h)), (u + b / 6, sv(st, 0)), (u + a / 6, sv(st, 0))]], WOOD)
            if LOD == 0:
                mb.next(); mb.add(np.array([p[4], p[5], p[1], p[0]]), [[0, 1, 2, 3]], [[(u + a / 6, sv(st, h - 0.01)), (u + b / 6, sv(st, h - 0.01)), (u + b / 6, sv(st, h)), (u + a / 6, sv(st, h))]], WOOD)


def corrugated(mb, R, o, a, b, la, lb, sheets=None):
    """Corrugated iron: o = lower left corner of the slope seen from above, a = along the eave, b = up the slope.  Sheets of
    0.8 m, none of them quite in line; top and underside."""
    o, a, b = np.asarray(o, float), unit(a), unit(b); nn = unit(np.cross(a, b)); nn = nn if nn[1] > 0 else -nn; k = int(round(la / 0.8)); sw = la / k; u0, v0, u1, v1 = kreg("roof", 1); waves = 10.5; seg = 4 if LOD == 0 else 1
    m = int(waves * seg) if LOD == 0 else 7
    for i in range(k):
        d0, d1, lift, tw = R.normal(0, 0.012), R.normal(0, 0.012), 0.004 + 0.006 * (i % 2) + 0.004 * R.random(), R.normal(0, 0.004); t = np.linspace(0, 1, m + 1); q = R.integers(0, 3); wave = 0.0095 * np.sin(t * waves * 2 * np.pi) if LOD == 0 else 0.012 * np.where(np.arange(m + 1) % 2, 1, -1)
        rows = (0.0, 0.5, 1.0) if LOD == 0 else (0.0, 1.0); P = np.stack([o + a * (i * sw - 0.03 + (sw + 0.06) * t)[:, None] + b * (f * lb + (d0 if f == 0 else 0) + tw * t[:, None] * (1 - f)) + nn * (wave + lift + 0.012 * math.sin(math.pi * f) * d1 * 30 * 0.02)[:, None] for f in rows]); uv = np.stack([np.stack([u0 + (u1 - u0) * (q + t) / 3, np.full(m + 1, v0 + (v1 - v0) * min(1.0, f * lb / 1.92))], 1) for f in rows])
        s = np.cross(a, b) @ nn > 0; P, uv = (P, uv) if s else (P[:, ::-1], uv[:, ::-1]); sheet(mb, P, uv, KIT, True, 0.002)


def surfboard(mb, R, tail, nose, deck, k, B=0.55, T=0.065, L=None, fins=3):
    """Foam and glass.  tail, nose: end points of the centre line; deck: direction the deck faces; k: print."""
    tail, nose = np.asarray(tail, float), np.asarray(nose, float); a = unit(nose - tail); up = np.asarray(deck, float); up = unit(up - a * (up @ a)); s = np.cross(a, up); L_ = np.linalg.norm(nose - tail); lng = L_ > 2.4
    kt = [0, .012, .045, .13, .28, .48, .64, .78, .88, .945, .982, 1.0]; kw = [.36, .46, .58, .80, .95, 1.0, .985, .90, .74, .55, .32, .05] if lng else [.34, .44, .58, .82, .96, 1.0, .95, .79, .57, .37, .19, .03]; kh = [.22, .34, .50, .78, .97, 1.0, 1.0, .88, .66, .46, .30, .18]
    if LOD:
        kt, kw, kh = ([q[i] for i in (0, 2, 4, 6, 8, 10, 11)] for q in (kt, kw, kh))
    ring = [(-.97, .42), (-.80, .80), (-.42, 1.0), (.42, 1.0), (.80, .80), (.97, .42), (1.0, -.05), (.86, -.72), (.40, -.95), (-.40, -.95), (-.86, -.72), (-1.0, -.05)] if LOD == 0 else [(-.95, .35), (-.5, 1.0), (.5, 1.0), (.95, .35), (.80, -.80), (-.80, -.80)]
    x0, y0, x1, y1 = kreg(f"board{k}", 2); rings = []
    for t, w, h in zip(kt, kw, kh):
        lift = 0.055 * max(0, 1 - t / 0.30) ** 2 + (0.15 if lng else 0.12) * max(0, (t - 0.52) / 0.48) ** 2.3; rings.append(np.array([tail + a * (t * L_) + s * (x * w * B / 2) + up * (y * h * T / 2 + lift) for x, y in ring]))
    mb.next(); loft(mb, rings, lambda i, j: (x0 + (x1 - x0) * kt[i], y0 + (y1 - y0) * (0.5 - 0.5 * ring[j % len(ring)][0] * kw[i] * 0.98)), KIT, True, True, True, cap_uv=lambda q: (x0 + (x1 - x0) * 0.02, y0 + (y1 - y0) * 0.3))
    if LOD == 0:
        fx = [(0.0, 0.10, 0.21, 0.19)] if fins == 1 else [(0.0, 0.07, 0.115, 0.105), (-0.13, 0.155, 0.11, 0.10), (0.13, 0.155, 0.11, 0.10)]; u0, v0, u1, v1 = kreg("fin", 4)
        for x, t, ch, dp in fx:
            c = tail + a * (t * L_) + s * (x * B / 0.55); y_ = -T * 0.42 + 0.055 * max(0, 1 - t / 0.30) ** 2; pr = [(-0.5, 0), (0.5, 0), (0.08, 0.62), (-0.42, 1.0), (-0.55, 0.97), (-0.42, 0.45)]; V = [c + a * (px * ch) + up * (y_ - py * dp) + s * sgn * (0.004 if py < 0.5 else 0.0015) for sgn in (-1, 1) for px, py in pr]; n = len(pr); uv = [(u0 + (u1 - u0) * (px + 0.55) / 1.05, v0 + (v1 - v0) * py) for px, py in pr] * 2
            F = [list(range(n)), [n + i for i in range(n)][::-1]]; V = np.array(V); mb.next()
            for q, f in enumerate(F):
                if np.dot(newell(V[f]), s * (-1 if q == 0 else 1)) < 0:
                    f.reverse()
            mb.add(V, F, [[uv[i] for i in f] for f in F], KIT)


def festoon(mb, R, p0, p1, sag, step=0.42):
    """String lights: cable, sockets, glowing bulbs."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); L_ = np.linalg.norm(p1 - p0); n = max(3, int(L_ / step)); t = np.linspace(0, 1, n * (2 if LOD == 0 else 1) + 1); P = p0 + (p1 - p0) * t[:, None] - np.stack([t * 0, 4 * sag * t * (1 - t), t * 0], 1); pipe(mb, P, 0.0055 if LOD == 0 else 0.007, 4 if LOD == 0 else 3, "black")
    for i in range(n):
        f = (i + 0.5) / n; q = p0 + (p1 - p0) * f - V3(0, 4 * sag * f * (1 - f), 0); d = unit(V3(R.normal(0, 0.12), -1, R.normal(0, 0.12)))
        if LOD == 0:
            lathe(mb, q + d * -0.004, q + d * 0.046, [(0, 0.011), (1, 0.0145)], 5, "black"); lathe(mb, q + d * 0.044, q + d * 0.122, [(0, 0.012), (0.36, 0.030), (0.70, 0.029), (1, 0.004)], 6, "glassy", GLOW)
        else:
            lathe(mb, q, q + d * 0.12, [(0, 0.008), (0.55, 0.034), (1, 0.004)], 4, "glassy", GLOW)


def rung(R, a, b, n):
    return [a + (b - a) * (i + 0.5) / n for i in range(n)]


# =====================================================================================================================
#  surf shack
# =====================================================================================================================
def shack():
    R = rng(1001); mb = MB(); X, ZF, ZB, F, EV, ZR = 2.8, 1.3, -2.3, 0.45, 3.02, -0.5; pitch = 0.56; YR = EV + (ZF - ZR) * pitch; roof = lambda z: YR - abs(z - ZR) * pitch; paint = ["teal0", "teal1", "teal0"]; up, x_, z_ = V3(0, 1, 0), V3(1, 0, 0), V3(0, 0, 1)
    hatch = (-1.96, 0.56, 1.46, 2.52); door = (1.45, 2.33, F - 0.1, 2.50); side = (-1.35, -0.35, 1.35, 2.45)
    # walls: front with the service hatch and the door, gables with a window each
    boarding(mb, R, (-X, F - 0.12, ZF), x_, z_, 2 * X, F - 0.12, lambda s: EV, paint, [(hatch[0] + X, hatch[1] + X, hatch[2], hatch[3]), (door[0] + X, door[1] + X, door[2], door[3])]); boarding(mb, R, (X, F - 0.12, ZB), -x_, -z_, 2 * X, F - 0.12, lambda s: EV, paint)
    boarding(mb, R, (X, F - 0.12, ZF), -z_, x_, ZF - ZB, F - 0.12, lambda s: roof(ZF - s) - 0.02, paint); boarding(mb, R, (-X, F - 0.12, ZB), z_, -x_, ZF - ZB, F - 0.12, lambda s: roof(ZB + s) - 0.02, paint, [(side[0] - ZB, side[1] - ZB, side[2], side[3])])
    for sx in (-1, 1):
        for z, zz in ((ZF, 1), (ZB, -1)):
            plank(mb, R, (sx * (X - 0.03), F - 0.14, z + zz * 0.022), (sx * (X - 0.03), EV - 0.02, z + zz * 0.022), 0.11, 0.022, "cream0", (0, 0, zz)); plank(mb, R, (sx * (X + 0.022), F - 0.14, z - zz * 0.03), (sx * (X + 0.022), EV - 0.02, z - zz * 0.03), 0.10, 0.022, "cream0", (sx, 0, 0))
    # window in the left gable: glass print set back in a frame
    for sx in (-1,):
        zc, w, h, yc = (side[0] + side[1]) / 2, side[1] - side[0], side[3] - side[2], (side[2] + side[3]) / 2; g = sx * (X - 0.05); e = -sx * w / 2; quad(mb, (g, side[2], zc - e), (g, side[2], zc + e), (g, side[3], zc + e), (g, side[3], zc - e), "window")
        for y, ln, t in ((side[2] - 0.02, w + 0.30, 0.045), (side[3] + 0.04, w + 0.22, 0.024)):
            plank(mb, R, (sx * (X + 0.02), y, zc - ln / 2), (sx * (X + 0.02), y, zc + ln / 2), 0.10, t, "cream0", (sx, 0, 0) if t < 0.03 else (0, 1, 0))
        for z in (side[0] - 0.04, side[1] + 0.04):
            plank(mb, R, (sx * (X + 0.012), side[2], z), (sx * (X + 0.012), side[3] + 0.02, z), 0.09, 0.05, "cream0", (sx, 0, 0))
    # roof: rafters, purlin ends, corrugated iron, ridge cap, barge boards
    ov, og = 0.42, 0.32; sl = math.hypot(1, pitch)
    for zdir, z0 in ((1, ZF), (-1, ZB)):
        b = V3(0, pitch, -zdir) / sl; ln = (abs(z0 - ZR) + ov) * sl; o = V3(0, roof(z0) - ov * pitch, z0 + zdir * ov); lo = o + V3(-zdir * (X + og), 0, 0); corrugated(mb, R, lo + up * 0.075, x_ * zdir, b, 2 * (X + og), ln)
        for x in np.linspace(-X + 0.06, X - 0.06, 9 if LOD == 0 else 0):
            q = V3(x, 0, 0) + o; plank(mb, R, q + up * 0.005 + b * 0.05, q + b * (ov + 0.25) * sl + up * 0.005, 0.045, 0.10, "bare", x_ * 0 + np.cross(b, x_) * zdir)
        plank(mb, R, V3(-X - og, 0, 0) + o + b * 0.02 + up * 0.0, V3(X + og, 0, 0) + o + b * 0.02 + up * 0.0, 0.12, 0.024, "cream0", (0, 0.2, zdir))
        for sx in (-1, 1):
            q = o + V3(sx * (X + og), 0, 0); plank(mb, R, q + up * 0.03, q + b * ln + up * 0.03, 0.15, 0.024, "cream0", (sx, 0, 0))
    u0, v0, u1, v1 = kreg("galv", 3); xs = np.linspace(-X - og - 0.03, X + og + 0.03, 9 if LOD == 0 else 2); prof = [(-0.17, -0.17 * pitch), (-0.06, -0.012), (0, 0.022), (0.06, -0.012), (0.17, -0.17 * pitch)]
    P = np.array([[(x, YR + 0.105 + dy, ZR + dz) for x in xs] for dz, dy in prof]); uv = np.array([[(u0 + (u1 - u0) * abs((i * 0.37) % 2 - 1), v0 + (v1 - v0) * j / 4) for i in range(len(xs))] for j in range(5)]); sheet(mb, P[::-1], uv, KIT, False)
    # stove pipe
    pipe(mb, [(1.75, 3.45, -1.25), (1.75, 4.55, -1.25)], 0.075, 10 if LOD == 0 else 6, "rust"); lathe(mb, (1.75, 4.60, -1.25), (1.75, 4.74, -1.25), [(0, 0.155), (0.15, 0.15), (1, 0.012)], 10 if LOD == 0 else 6, "galv", cap0=True)
    if LOD == 0:
        for q in range(3):
            an = q * 2.094; plank(mb, R, (1.75 + 0.07 * math.cos(an), 4.50, -1.25 + 0.07 * math.sin(an)), (1.75 + 0.07 * math.cos(an), 4.63, -1.25 + 0.07 * math.sin(an)), 0.015, 0.006, "bare", (1, 0, 0), 0, False)
        lathe(mb, (1.75, 3.56, -1.25), (1.75, 3.78, -1.25), [(0, 0.17), (0.5, 0.095), (1, 0.08)], 10, "galv")
    # inside: enough to see through the hatch
    zi, x0, x1, y0, y1 = 0.02, -2.45, 1.05, F + 0.55, 2.86; quad(mb, (x0, y0, zi), (x1, y0, zi), (x1, y1 - 0.45, zi), (x0, y1 - 0.45, zi), "shelves")
    for a_, b_, up_ in (((x0, y1 - 0.2, zi), (x1, y1 - 0.2, zi), z_), ((x0, y0 - 0.22, zi), (x1, y0 - 0.22, zi), z_)):
        plank(mb, R, a_, b_, 0.52, 0.02, "bare3", up_, 0, False)
    for i in range(5 if LOD == 0 else 1):
        w = 1.28 / (5 if LOD == 0 else 1); z = zi + w * (i + 0.5)
        for y, u_ in ((y1, -up), (F + 0.30, up)):
            plank(mb, R, (x0, y, z), (x1, y, z), w, 0.02, "bare3", u_, 0, False)
        for x, u_ in ((x0, x_), (x1, -x_)):
            plank(mb, R, (x, F + 0.3, z), (x, y1, z), w, 0.02, "bare3", u_, 0, False)
    lathe(mb, (-0.7, 2.60, 0.62), (-0.7, 2.42, 0.62), [(0, 0.02), (0.3, 0.03), (1, 0.15)], 10 if LOD == 0 else 5, "red"); lathe(mb, (-0.7, 2.46, 0.62), (-0.7, 2.36, 0.62), [(0, 0.02), (0.6, 0.042), (1, 0.01)], 7 if LOD == 0 else 4, "glassy", GLOW, cap1=True); pipe(mb, [(-0.7, 2.86, 0.62), (-0.7, 2.58, 0.62)], 0.006, 4, "black")
    # hatch: frame, counter on brackets, things for sale
    hx0, hx1, hy0, hy1 = hatch; cx = (hx0 + hx1) / 2
    for x in (hx0 - 0.03, hx1 + 0.03):
        plank(mb, R, (x, hy0 - 0.02, ZF + 0.012), (x, hy1 + 0.08, ZF + 0.012), 0.10, 0.05, "cream0", z_)
    plank(mb, R, (hx0 - 0.10, hy1 + 0.03, ZF + 0.014), (hx1 + 0.10, hy1 + 0.03, ZF + 0.014), 0.11, 0.05, "cream0", z_); plank(mb, R, (hx0 - 0.12, hy0 - 0.02, ZF + 0.16), (hx1 + 0.12, hy0 - 0.02, ZF + 0.16), 0.15, 0.036, "bare4", up); plank(mb, R, (hx0 - 0.12, hy0 - 0.02, ZF + 0.02), (hx1 + 0.12, hy0 - 0.02, ZF + 0.02), 0.15, 0.036, "bare1", up)
    for x in (hx0 + 0.15, cx, hx1 - 0.15):
        plank(mb, R, (x, hy0 - 0.33, ZF + 0.03), (x, hy0 - 0.045, ZF + 0.20), 0.045, 0.045, "bare", x_); plank(mb, R, (x, hy0 - 0.42, ZF + 0.035), (x, hy0 - 0.04, ZF + 0.035), 0.05, 0.04, "bare", z_)
    if LOD == 0:
        for x, r, h, c_ in ((-1.55, 0.036, 0.07, "red"), (-1.46, 0.034, 0.05, "white"), (-1.38, 0.036, 0.07, "tin"), (0.10, 0.045, 0.12, "glassy"), (0.22, 0.045, 0.12, "tin"), (0.33, 0.04, 0.09, "red")):
            lathe(mb, (x, hy0, ZF + 0.15 + 0.03 * R.normal()), (x, hy0 + h, ZF + 0.15 + 0.01 * R.normal()), [(0, r), (0.92, r), (1, r * 0.9)], 8, c_, cap1=True)
        box(mb, (-0.86, hy0 + 0.085, ZF + 0.12), (0.34, 0.17, 0.22), ["crate"] * 6, bevel=0.004, rot=np.array([[math.cos(0.2), 0, math.sin(0.2)], [0, 1, 0], [-math.sin(0.2), 0, math.cos(0.2)]]))
    # door, boarded and braced, a poster on it
    dx0, dx1, _, dy1 = door; dc = (dx0 + dx1) / 2; zd = ZF - 0.03; n = 5; w = (dx1 - dx0) / n
    for i in range(n):
        plank(mb, R, (dx0 + w * (i + 0.5), F + 0.01, zd), (dx0 + w * (i + 0.5), dy1, zd), w - 0.004, 0.03, "cream0", z_)
    for a_, b_ in (((dx0 + 0.02, F + 0.32, zd + 0.027), (dx1 - 0.02, F + 0.32, zd + 0.027)), ((dx0 + 0.02, dy1 - 0.28, zd + 0.027), (dx1 - 0.02, dy1 - 0.28, zd + 0.027)), ((dx0 + 0.08, F + 0.36, zd + 0.026), (dx1 - 0.08, dy1 - 0.33, zd + 0.026))):
        plank(mb, R, a_, b_, 0.11, 0.022, "cream0", z_)
    for a_, b_ in (((dx0 - 0.04, F - 0.05, ZF + 0.012), (dx0 - 0.04, dy1 + 0.08, ZF + 0.012)), ((dx1 + 0.04, F - 0.05, ZF + 0.012), (dx1 + 0.04, dy1 + 0.08, ZF + 0.012)), ((dx0 - 0.11, dy1 + 0.05, ZF + 0.015), (dx1 + 0.11, dy1 + 0.05, ZF + 0.015))):
        plank(mb, R, a_, b_, 0.10, 0.045, "teal1", z_)
    pipe(mb, [(dx0 + 0.10, 1.40, zd + 0.02), (dx0 + 0.10, 1.41, zd + 0.06), (dx0 + 0.10, 1.55, zd + 0.06), (dx0 + 0.10, 1.56, zd + 0.02)], 0.008, 5, "rust"); quad(mb, (0.83, 1.55, ZF + 0.0215), (1.27, 1.55, ZF + 0.0215), (1.27, 1.73, ZF + 0.0215), (0.83, 1.73, ZF + 0.0215), "poster")
    # sign on the eave
    sx0, sx1, sy0, sz = -2.35, 0.95, 2.97, ZF + ov + 0.06; quad(mb, (sx0, sy0, sz), (sx1, sy0, sz), (sx1, sy0 + 0.53, sz), (sx0, sy0 + 0.53, sz), "sign"); lean = 0.0
    for i in range(3):
        plank(mb, R, (sx0, sy0 + 0.088 + 0.177 * i, sz - 0.0155), (sx1, sy0 + 0.088 + 0.177 * i, sz - 0.0155), 0.175, 0.028, "bare6", -z_)
    for x in (sx0 + 0.35, sx1 - 0.35):
        plank(mb, R, (x, sy0 - 0.16, sz - 0.055), (x, sy0 + 0.50, sz - 0.055), 0.07, 0.045, "bare", z_); plank(mb, R, (x, sy0 + 0.40, sz - 0.08), (x, roof(sz - 0.75) + 0.13, sz - 0.75), 0.05, 0.04, "bare", x_)
    # awning: striped canvas on a pipe frame, scalloped valance
    ax0, ax1, ay0, ay1, az0, az1 = hx0 - 0.22, hx1 + 0.22, 2.70, 2.30, ZF + 0.03, ZF + 1.42; nx, ny = (21, 6) if LOD == 0 else (6, 2); s, t = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); bay = np.abs(np.sin(s * np.pi * 3)); y = ay1 + (ay0 - ay1) * t - 0.045 * bay * np.sin(np.pi * np.clip(t, 0, 1)) - 0.012 * bay
    u0, v0, u1, v1 = kreg("awning", 2); P = np.stack([ax0 + (ax1 - ax0) * s, y, az1 + (az0 - az1) * t], -1); sheet(mb, P, np.stack([u0 + (u1 - u0) * s, v0 + (v1 - v0) * t], -1), KIT, True, 0.004)
    n = 41 if LOD == 0 else 21; s = np.linspace(0, 1, n); sc = np.abs(np.sin(s * np.pi * 10)) ** 0.6 if LOD == 0 else np.full(n, 0.7); u0, v0, u1, v1 = kreg("valance", 2); flut = 0.012 * np.sin(s * 47) + 0.02 * np.sin(s * 13); yt = ay1 - 0.012 * np.abs(np.sin(s * np.pi * 3)); P = np.array([np.stack([ax0 + (ax1 - ax0) * s, yt - 0.10 - 0.09 * sc, az1 + 0.012 + flut * 1.6], 1), np.stack([ax0 + (ax1 - ax0) * s, yt, np.full(n, az1 + 0.008)], 1)])
    sheet(mb, P, np.stack([np.stack([u0 + (u1 - u0) * s, v1 - (v1 - v0) * (0.10 + 0.09 * sc) / 0.19], 1), np.stack([u0 + (u1 - u0) * s, np.full(n, v1)], 1)]), KIT, True, 0.003)
    k = 6 if LOD == 0 else 3; pipe(mb, [(ax0, ay1 - 0.014, az1), (ax1, ay1 - 0.014, az1)], 0.014, k); pipe(mb, [(ax0, ay0 - 0.014, az0), (ax1, ay0 - 0.014, az0)], 0.014, k)
    for i, x in enumerate(np.linspace(ax0 + 0.005, ax1 - 0.005, 4)):
        pipe(mb, [(x, ay0 - 0.016, az0), (x, ay1 - 0.016, az1)], 0.012, k)
        if i in (0, 3):
            pipe(mb, [(x, 1.86, ZF + 0.03), (x, ay1 - 0.03, az1 - 0.02)], 0.012, k)
    # deck, joists, steps
    D0, D1, DX = ZF + 0.03, 3.55, 3.35; n = 16; w = (D1 - D0) / n
    for i in range(n):
        z = D0 + w * (i + 0.5); j = R.uniform(-1.2, 1.2) if LOD == 0 else 0; e0, e1 = -DX - 0.03 * R.random(), DX + 0.03 * R.random(); y = F - 0.016 + R.normal(0, 0.0015)
        for a_, b_ in (((e0, j - 0.002), (j + 0.002, e1)) if LOD == 0 else ((e0, e1),)):
            plank(mb, R, (a_, y, z), (b_, y + R.normal(0, 0.002), z), w - 0.007, 0.032, "bare", up)
    for x in np.linspace(-DX + 0.05, DX - 0.05, 6 if LOD == 0 else 2):
        plank(mb, R, (x, F - 0.115, D0), (x, F - 0.115, D1 - 0.03), 0.05, 0.16, "bare", up)
        for z, b in ((D0 + 0.15, -1.25), (D1 - 0.12, -1.95)):
            plank(mb, R, (x, b, z), (x, F - 0.19, z), 0.12, 0.12, "pile", z_)
    px = np.linspace(-DX + 0.05, DX - 0.05, 6)                                                       # braces under the deck; in the ground where the land is level
    for a_, b_ in ((px[0], px[1]), (px[2], px[3])):
        plank(mb, R, (a_, -1.30, D1 - 0.045), (b_, F - 0.26, D1 - 0.045), 0.12, 0.034, "bare", z_); plank(mb, R, (a_, F - 0.26, D1 - 0.195), (b_, -1.30, D1 - 0.195), 0.12, 0.034, "bare", z_)
    for sx in (-1, 1):
        plank(mb, R, (sx * (DX - 0.125), -1.25, D1 - 0.12), (sx * (DX - 0.125), F - 0.26, D0 + 0.15), 0.12, 0.034, "bare", x_ * sx)
    plank(mb, R, (-DX, F - 0.11, D1 - 0.014), (DX, F - 0.11, D1 - 0.014), 0.15, 0.028, "bare5", z_)
    for sx in (-1, 1):
        plank(mb, R, (sx * (DX - 0.014), F - 0.11, D0), (sx * (DX - 0.014), F - 0.11, D1), 0.15, 0.028, "bare2", x_ * sx)
        plank(mb, R, (sx * (X - 0.05), F - 0.24, ZB), (sx * (X - 0.05), F - 0.24, ZF), 0.20, 0.18, "pile", x_ * sx)
        for z, b in ((ZB + 0.12, -0.5), ((ZB + ZF) / 2, -0.8), (ZF - 0.12, -1.25)):
            box(mb, (sx * (X - 0.08), (0.18 + b) / 2, z), (0.34, 0.18 - b, 0.34), "concrete", bevel=0.012)
    box(mb, (0.0, -0.53, ZF - 0.12), (0.34, 1.44, 0.34), "concrete", bevel=0.012); plank(mb, R, (-X + 0.05, F - 0.24, ZF - 0.09), (X - 0.05, F - 0.24, ZF - 0.09), 0.18, 0.20, "pile", up)
    for i in range(5 if LOD == 0 else 1):                                                             # the floor from below
        w = (ZF - ZB - 0.10) / (5 if LOD == 0 else 1); z = ZB + 0.05 + w * (i + 0.5); plank(mb, R, (-X + 0.04, F - 0.125, z), (X - 0.04, F - 0.125, z), w, 0.02, "bare3", -up, 0, False)
    plank(mb, R, (-X + 0.05, F - 0.24, ZB + 0.09), (X - 0.05, F - 0.24, ZB + 0.09), 0.18, 0.20, "pile", up)
    steps(mb, R, 1.20, 2.62, F, D1, 1, 12, mid=True)
    # festoon poles and lights
    pt = [V3(sx * 3.20, 3.32 + 0.08 * (sx > 0), D1 + 0.055) for sx in (-1, 1)]; ev = [V3(sx * (X + og - 0.05), roof(ZF + ov) + 0.02, ZF + ov) for sx in (-1, 1)]
    for q in pt:
        pole(mb, R, (q[0], -1.95, q[2]), q + (0.02, 0.06, 0), 0.05, 0.038, 8 if LOD == 0 else 5)
    festoon(mb, R, ev[0], pt[0], 0.16); festoon(mb, R, pt[0], pt[1], 0.55); festoon(mb, R, pt[1], ev[1], 0.16); festoon(mb, R, pt[0], ev[1] + (-0.9, 0.02, 0), 0.50)
    # boards against the wall and on a rack on the right gable
    for x, L_, k, B, tz, lean, tilt in ((-2.52, 2.72, 0, 0.56, 0.62, 0.0, 0.05), (-2.20, 2.05, 3, 0.48, 0.80, 0.0, -0.07), (2.66, 2.45, 4, 0.55, 0.52, 0.0, -0.03)):
        top = min(L_ * 0.985, 2.95); surfboard(mb, R, (x, F + 0.01, ZF + tz), (x + tilt * L_, F + math.sqrt(max(L_ ** 2 - (tz - 0.12) ** 2, 1)), ZF + 0.12), (0, 0.1, 1), k, B, fins=1 if L_ > 2.4 else 3)
    for z in (-1.75, 0.55):
        plank(mb, R, (X + 0.045, 0.62, z), (X + 0.045, 2.20, z), 0.09, 0.045, "bare", x_)
        for y in (0.78, 1.18, 1.58, 1.98):
            plank(mb, R, (X + 0.03, y, z), (X + 0.66, y + 0.05, z), 0.045, 0.07, "bare", up)
    for y, k, L_, B, dz in ((0.875, 1, 2.75, 0.56, 0.05), (1.275, 2, 2.30, 0.54, -0.10), (1.675, 5, 2.6, 0.55, 0.12), (2.075, 0, 2.15, 0.52, -0.02)):
        if y != 1.275 or True:
            surfboard(mb, R, (X + 0.37, y, -0.6 - L_ / 2 + dz), (X + 0.37, y, -0.6 + L_ / 2 + dz), (-0.08, 1, 0), k, B, fins=3)
    # what people leave on a deck
    if LOD == 0:
        a = 0.35; M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); box(mb, (-1.45, F + 0.19, 2.95), (0.56, 0.36, 0.36), ["cooler"] * 2 + ["white"] * 2 + ["cooler"] * 2, bevel=0.02, rot=M); box(mb, (-1.45, F + 0.385, 2.95), (0.585, 0.045, 0.385), "white", bevel=0.012, rot=M)
        a = -0.28; M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); box(mb, (0.62, F + 0.16, 2.35), (0.46, 0.31, 0.36), "crate", bevel=0.005, rot=M)
    M = np.array([[1, 0, 0], [0, math.cos(-0.24), -math.sin(-0.24)], [0, math.sin(-0.24), math.cos(-0.24)]]); box(mb, (0.98, F + 0.45, ZF + 0.22), (0.60, 0.86, 0.022), ["bare" if False else "crate", "crate", "crate", "crate", "chalk", "crate"], bevel=0.003, rot=M)
    # railing round the deck, a towel on its left end
    e, zr = DX - 0.06, D1 - 0.06
    for sx in (-1, 1):
        for z in (D0 + 0.50, D0 + 1.36):
            plank(mb, R, (sx * e, F - 0.2, z), (sx * e, F + 0.92, z), 0.085, 0.085, "bare", x_)
        plank(mb, R, (sx * e, F + 0.935, D0 + 0.22), (sx * e, F + 0.935, zr + 0.07), 0.14, 0.034, "bare1", up); plank(mb, R, (sx * (e - 0.055), F + 0.50, D0 + 0.40), (sx * (e - 0.055), F + 0.50, zr), 0.10, 0.026, "bare3", x_)
    for a_, b_, k in ((-e, 1.13, 4), (2.69, e, 2)):
        for x in np.linspace(a_, b_, k):
            plank(mb, R, (x, F - 0.2, zr), (x, F + 0.92, zr), 0.085, 0.085, "bare", z_)
        plank(mb, R, (a_ - 0.07 * (a_ < 0), F + 0.935, zr), (b_ + 0.07 * (a_ > 0), F + 0.935, zr), 0.14, 0.034, "bare1", up); plank(mb, R, (a_, F + 0.50, zr - 0.055), (b_, F + 0.50, zr - 0.055), 0.10, 0.026, "bare3", z_)
    u0, v0, u1, v1 = kreg("towel", 2); n = 9 if LOD == 0 else 4; s = np.linspace(0, 1, n); zz = 2.28 + 0.66 * s; pr = [(-0.092, -0.52), (-0.088, -0.25), (-0.080, -0.01), (-0.066, 0.024), (0.0, 0.030), (0.066, 0.024), (0.082, -0.01), (0.090, -0.22), (0.096, -0.40)]
    P = np.array([[(-DX + 0.06 + px + (0.014 * math.sin(q * 11 + 2) + 0.010 * math.sin(q * 23)) * (abs(py) * 2.2) * (1 if px > 0 else -1), F + 0.935 + py - 0.015 * math.sin(q * 5) * (abs(py) > 0.3), z) for q, z in zip(s, zz)] for px, py in pr]); U = np.array([[(u0 + (u1 - u0) * i / (len(pr) - 1), v0 + (v1 - v0) * q) for q in s] for i in range(len(pr))]); sheet(mb, P[::-1], U[::-1], KIT, True, 0.006)
    return mb


# =====================================================================================================================
#  lifeguard tower
# =====================================================================================================================
def deck_sheet(mb, R, x0, x1, z0, z1, y):
    """Second detail level of a boarded floor: one quad shows the eight boards of the sheet side by side."""
    n = max(1, int(round((z1 - z0) / 1.25))); va, vb = 1 - 1.0 / H, 1 - (8 * 54 - 3.0) / H
    for i in range(n):
        a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n; u = R.random(); L_ = (x1 - x0) / 6.0; mb.next(); mb.add(np.array([(x0, y, b), (x1, y, b), (x1, y, a), (x0, y, a)]), [[0, 1, 2, 3]], [[(u, vb), (u + L_, vb), (u + L_, va), (u, va)]], WOOD)


def steps(mb, R, x0, x1, y, z, sg, n, rise=0.165, run=0.285, h=0.92, mid=False, rails=(-1, 1)):
    """Flight from the floor edge (y, z) down towards sg * z.  It runs on below y = 0, so it fits level ground and a slope alike."""
    up, x_ = V3(0, 1, 0), V3(1, 0, 0); at = lambda i, dy=0.0: (y - rise * i + dy, z + sg * run * i)
    for i in range(1, n):
        ya, za = at(i - 0.5, -rise * 0.5)
        for q, w in ((-0.075, 0.142), (0.075, 0.142)) if LOD == 0 else ((0.0, 0.29),):
            plank(mb, R, (x0 - 0.02, ya - 0.018, za + q), (x1 + 0.02, ya - 0.018 + R.normal(0, 0.002), za + q), w, 0.036, "bare", up)
    for x in [x0 + 0.05, x1 - 0.05] + ([(x0 + x1) / 2] if mid else []):
        (ya, za), (yb, zb) = at(0.05, -0.20), at(n, -0.20); plank(mb, R, (x, ya, za), (x, yb, zb), 0.045, 0.23, "bare", up, 0.005)
    for sx in rails:
        x = x0 - 0.045 if sx < 0 else x1 + 0.045; (ya, za), (yb, zb) = at(0.25, h), at(n, h); plank(mb, R, (x, ya, za), (x, yb, zb), 0.10, 0.036, "bare", up, 0.005); plank(mb, R, (x - 0.03 * sx, ya - h * 0.46, za), (x - 0.03 * sx, yb - h * 0.46, zb), 0.030, 0.09, "bare", up, 0.004)
        for f in np.linspace(0.6, n - 0.6, max(3, int(n / 3.4) + 1)):
            yy, zz = at(f); plank(mb, R, (x, yy - 0.42, zz), (x, yy + h - 0.02, zz), 0.075, 0.075, "bare", x_, 0.005)


def rail(mb, R, pts, h=1.02, step=1.3, post=0.075, mids=(0.36, 0.68), foot=0.0, cap=0.12):
    """Timber railing along a level polyline."""
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float); L_ = np.linalg.norm(b - a); d = (b - a) / L_; side = np.cross(d, (0, 1, 0)); n = max(1, int(round(L_ / step)))
        for i in range(n + 1):
            q = a + (b - a) * (i / n); q = q + d * (post / 2 if i == 0 else -post / 2 if i == n else 0); plank(mb, R, q + (0, -foot, 0), q + (0, h - 0.018, 0) + side * R.normal(0, 0.004), post, post, "bare", side, 0.005)
        plank(mb, R, a + (0, h, 0) - d * 0.04, b + (0, h, 0) + d * 0.04, cap, 0.036, "bare", (0, 1, 0))
        for m in mids:
            plank(mb, R, a + (0, m, 0) + side * (post / 2 + 0.013), b + (0, m + R.normal(0, 0.004), 0) + side * (post / 2 + 0.013), 0.09, 0.026, "bare", side)


def ring_buoy(mb, c, n_, rr=0.29, r=0.062):
    """Life ring, facing n_."""
    t, a, b = frame(np.asarray(n_, float)); m, k = (20, 7) if LOD == 0 else (8, 4); u0, v0, u1, v1 = kreg("life", 3); an = np.arange(m + 1) / m * 2 * np.pi; ph = np.arange(k) / k * 2 * np.pi; mb.next()
    loft(mb, [np.asarray(c, float) + (np.cos(q) * a + np.sin(q) * b) * (rr + r * np.cos(ph))[:, None] + t * (0.8 * r * np.sin(ph))[:, None] for q in an], lambda i, j: (u0 + (u1 - u0) * i / m, v0 + (v1 - v0) * (1 - abs(2 * j / k - 1))), KIT, True)


def tower():
    R = rng(1002); mb = MB(); up, x_, z_ = V3(0, 1, 0), V3(1, 0, 0), V3(0, 0, 1); PX, ZB, ZF, PY = 1.78, -2.05, 2.05, 2.35; hx = lambda y: 1.14 + 0.11 * y / 2.1; zf = lambda y: 0.62 + 0.24 * y / 2.1; zb = -1.52
    # stilts, bearers, braces
    for sx in (-1, 1):
        for z in (-1.62, 0.0, 1.62):
            plank(mb, R, (sx * 1.42, -0.8, z), (sx * 1.42, PY - 0.39, z), 0.17, 0.17, "pile", z_, 0.012)
        plank(mb, R, (sx * 1.42, PY - 0.285, ZB + 0.04), (sx * 1.42, PY - 0.285, ZF - 0.04), 0.11, 0.22, "bare", up, 0.006)
        for za, zc in ((-1.62, 0.0), (0.0, 1.62)):
            plank(mb, R, (sx * 1.53, 0.38, za), (sx * 1.53, PY - 0.50, zc), 0.13, 0.036, "bare", x_ * sx); plank(mb, R, (sx * 1.31, PY - 0.50, za), (sx * 1.31, 0.38, zc), 0.13, 0.036, "bare", x_ * sx)
    for z in (-1.62, 1.62):
        plank(mb, R, (-1.42, 0.38, z + 0.105), (1.42, PY - 0.50, z + 0.105), 0.13, 0.036, "bare", z_); plank(mb, R, (-1.42, PY - 0.50, z - 0.105), (1.42, 0.38, z - 0.105), 0.13, 0.036, "bare", z_)
    if LOD == 0:                                                        # bolts that weep
        for sx in (-1, 1):
            for z in (-1.62, 0.0, 1.62):
                for y in (0.38, PY - 0.50):
                    lathe(mb, (sx * 1.545, y, z), (sx * 1.568, y, z), [(0, 0.022), (1, 0.018)], 6, "rust", cap1=True)
    for z in np.linspace(ZB + 0.05, ZF - 0.05, 9 if LOD == 0 else 2):
        plank(mb, R, (-PX + 0.02, PY - 0.105, z), (PX - 0.02, PY - 0.105, z), 0.045, 0.14, "bare", up)
    n = 27; w = (ZF - ZB) / n
    if LOD == 0:
        for i in range(n):
            plank(mb, R, (-PX - 0.02 * R.random(), PY - 0.017 + R.normal(0, 0.0015), ZB + w * (i + 0.5)), (PX + 0.02 * R.random(), PY - 0.017, ZB + w * (i + 0.5)), w - 0.007, 0.034, "bare", up)
    else:
        deck_sheet(mb, R, -PX, PX, ZB, ZF, PY)
    # cabin: walls lean out, siding outside, boards inside
    W0, D0, T = 2 * hx(0), 0.62 - zb, 0.075; HT = 2.16; sky = ["sky0"]
    front = lambda q: (lambda a, y: V3(-(hx(y) - q) + 2 * (hx(y) - q) * a / W0, PY + y, zf(y) - q)); right = lambda q: (lambda a, y: V3(hx(y) - q, PY + y, (zf(y) - q) + ((zb + q) - (zf(y) - q)) * a / D0)); left = lambda q: (lambda a, y: V3(-hx(y) + q, PY + y, (zb + q) + ((zf(y) - q) - (zb + q)) * a / D0)); back = lambda q: (lambda a, y: V3((hx(y) - q) - 2 * (hx(y) - q) * a / W0, PY + y, zb + q))
    y0, y1 = 0.985, 1.845; hf, hr, hl, hb = (0.20, W0 - 0.20, y0, y1), (0.22, 1.26, y0, y1), (D0 - 1.26, D0 - 0.22, y0, y1), (0.12, 0.98, -1, 1.99)
    for fn, wd, hole, o in ((front, W0, hf, (0, 0, 1)), (right, D0, hr, (1, 0, 0)), (left, D0, hl, (-1, 0, 0)), (back, W0, hb, (0, 0, -1))):
        lapped(mb, R, fn(0.0), wd, HT, sky, [hole], 0.18, o); inn = fn(T); mirror = (wd - hole[1], wd - hole[0], hole[2], hole[3]); o_ = -np.asarray(o, float) * 0.2; lapped(mb, R, (lambda f, wd: lambda a, y: f(wd - a, y))(inn, wd), wd, HT, ["cream0"], [mirror], 0.36 if LOD else 0.18, o_)
        m = fn(T / 2); a0, a1, b0, b1 = hole; nn = np.asarray(o, float); oo = nn * 0.012                                              # frame through the wall
        parts = [((a0 - 0.02, max(b0, 0.0) - 0.0), (a0 - 0.02, b1 + 0.05)), ((a1 + 0.02, max(b0, 0.0)), (a1 + 0.02, b1 + 0.05)), ((a0 - 0.07, b1 + 0.02), (a1 + 0.07, b1 + 0.02))] + ([((a0 - 0.09, b0 - 0.02), (a1 + 0.09, b0 - 0.02))] if b0 > 0 else [])
        for i, (p, q) in enumerate(parts):
            plank(mb, R, m(*p) + oo, m(*q) + oo, 0.085, T + 0.05 + (0.03 if i == 3 else 0), "cream0", nn, 0.005)
    for sx in (-1, 1):                                                  # corner boards
        for f, o in ((lambda y: V3(sx * (hx(y) - 0.02), PY + y, zf(y) + 0.026), (0, 0, 1)), (lambda y: V3(sx * (hx(y) + 0.026), PY + y, zf(y) - 0.02), (sx, 0, 0)), (lambda y: V3(sx * (hx(y) - 0.02), PY + y, zb - 0.026), (0, 0, -1)), (lambda y: V3(sx * (hx(y) + 0.026), PY + y, zb + 0.02), (sx, 0, 0))):
            plank(mb, R, f(0), f(HT - 0.02), 0.10, 0.022, "cream0", o)
    # shutters propped open
    def shutter(m, a0, a1, o, out, drop):
        o = np.asarray(o, float); L0, L1 = m(a0, y1 + 0.05) + o * 0.05, m(a1, y1 + 0.05) + o * 0.05; d = unit(o - up * drop); ax = unit(L1 - L0); nn = unit(np.cross(ax, d)); nn = nn if nn[1] > 0 else -nn; k = 5; w = out / k
        for i in range(k):
            plank(mb, R, L0 + d * w * (i + 0.5), L1 + d * w * (i + 0.5), w - 0.004, 0.026, "sky0", nn)
        for f in (0.12, 0.88):
            q = L0 + (L1 - L0) * f; plank(mb, R, q + d * 0.03 - nn * 0.024, q + d * (out - 0.03) - nn * 0.024, 0.08, 0.022, "cream0", nn); pipe(mb, [m(a0 + (a1 - a0) * f, y0 + 0.03) + o * 0.06, q + d * (out - 0.10) - nn * 0.03], 0.011, 5 if LOD == 0 else 3, "galv")
    shutter(front(0), hf[0], hf[1], (0, 0, 1), 0.86, 0.05); shutter(right(0), hr[0], hr[1], (1, 0, 0), 0.80, 0.22); shutter(left(0), hl[0], hl[1], (-1, 0, 0), 0.80, 0.22)
    # inside: a stool, a shelf with binoculars and a towel would not be seen; the far wall is enough
    # roof: boards under tin, cream fascia
    ry = lambda z: PY + 2.115 + 0.055 * (z - zb); RX, R0, R1 = 1.66, -1.98, 1.52
    P = np.array([[(x, ry(z) + 0.152, z) for x in np.linspace(-RX - 0.03, RX + 0.03, 5)] for z in (R1 + 0.03, R0 - 0.03)]); u0, v0, u1, v1 = kreg("tin", 2); sheet(mb, P, [[(u0 + (u1 - u0) * i / 4, v0 + (v1 - v0) * j) for i in range(5)] for j in range(2)], KIT, False)
    k = 14 if LOD == 0 else 1
    for i in range(k):
        w = (R1 - R0) / k; z = R0 + w * (i + 0.5); plank(mb, R, (-RX, ry(z) + 0.012, z), (RX, ry(z) + 0.012, z), w - 0.005, 0.024, "bare", (0, 1, -0.055), 0.0, False)
    for sx in (-1, 1):
        plank(mb, R, (sx * (RX + 0.013), ry(R0) + 0.075, R0 - 0.02), (sx * (RX + 0.013), ry(R1) + 0.075, R1 + 0.02), 0.155, 0.026, "cream0", x_ * sx)
    for z, o in ((R0 - 0.013, -1), (R1 + 0.013, 1)):
        plank(mb, R, (-RX - 0.026, ry(z) + 0.075, z), (RX + 0.026, ry(z) + 0.075, z), 0.155, 0.026, "cream0", z_ * o)
    # the number on both sides
    for fn, c, o in ((right(0), D0 - 0.44, 1), (left(0), 0.44, -1)):
        q = [fn(c + a, y) + (o * 0.024, 0, 0) for a, y in ((-0.27, 0.95), (0.27, 0.95), (0.27, 1.51), (-0.27, 1.51))]; quad(mb, *q, "num")
    # railing, stair at the back
    e = 0.05; sxa, sxb = 0.42, 1.36; rail(mb, R, [(-PX + e, PY, ZB + e), (-PX + e, PY, ZF - e)]); rail(mb, R, [(-PX + e, PY, ZF - e), (PX - e, PY, ZF - e)], step=1.15); rail(mb, R, [(PX - e, PY, ZF - e), (PX - e, PY, ZB + e)]); rail(mb, R, [(PX - e, PY, ZB + e), (sxb, PY, ZB + e)]); rail(mb, R, [(sxa, PY, ZB + e), (-PX + e, PY, ZB + e)], step=1.1)
    n = 11; zt, zg = ZB - 0.02, ZB - 2.02
    for x in (sxa + 0.03, sxb - 0.03):
        plank(mb, R, (x, PY - 0.10, zt + 0.06), (x, -0.18, zg - 0.10), 0.045, 0.23, "bare", up, 0.005)
        plank(mb, R, (x, PY + 0.96, zt + 0.10), (x, 0.92, zg + 0.10), 0.085, 0.045, "bare", up)
        for f in (0.40, 0.90):
            q = V3(x, PY + (-0.12 - PY) * f, zt + (zg - zt) * f); plank(mb, R, q, q + (0, 1.02, 0), 0.07, 0.07, "bare", x_)
    for i in range(1, n):
        f = i / n; plank(mb, R, (sxa + 0.05, PY * (1 - f), zt + (zg - zt) * f - 0.02), (sxb - 0.05, PY * (1 - f), zt + (zg - zt) * f - 0.02), 0.25, 0.036, "bare", up)
    # gear: ring, torpedo buoy, rescue board under the deck, flag
    ring_buoy(mb, (0.95, PY + 0.56, ZF + 0.055), (0, 0, 1)); c = V3(-0.75, PY + 0.70, ZF + 0.10); lathe(mb, c - (0.36, 0, 0), c + (0.36, 0, 0), [(0, 0.02), (0.05, 0.065), (0.16, 0.105), (0.5, 0.115), (0.84, 0.105), (0.95, 0.065), (1, 0.02)], 9 if LOD == 0 else 5, "red", cap0=True, cap1=True)
    for x in (-0.95, -0.55):
        pipe(mb, [(x, PY + 1.01, ZF - 0.02), (x, PY + 0.95, ZF + 0.10), (x, PY + 0.82, ZF + 0.10)], 0.006, 4 if LOD == 0 else 3, "rope")
    surfboard(mb, R, (1.66, 1.22, -1.75), (1.66, 1.30, 1.45), (1, 0.08, 0), 4, 0.60, 0.10, fins=1)
    for z in (-0.98, 0.72):                                             # cradles, padded with rope
        plank(mb, R, (1.50, 0.905 + 0.025 * (z > 0), z), (1.80, 0.945 + 0.025 * (z > 0), z), 0.045, 0.06, "bare", up); plank(mb, R, (1.78, 0.93, z), (1.80, 1.06, z), 0.045, 0.035, "bare", x_); plank(mb, R, (1.545, 0.70, z), (1.545, 1.62, z), 0.07, 0.04, "bare", x_)
    fp = V3(-PX + 0.05, PY, ZF - 0.05); pole(mb, R, fp + (-0.07, 0.1, 0.0), fp + (-0.07, 3.75, 0), 0.026, 0.018, 7 if LOD == 0 else 4, "batt1"); nx, ny = (11, 5) if LOD == 0 else (5, 2); s, t = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); d = unit(V3(0.86, 0, -0.42)); sd = V3(-d[2], 0, d[0]); u0, v0, u1, v1 = kreg("flagy", 2)
    wv = 0.13 * s ** 0.8 * np.sin(2.0 + s * 6.4 - t * 1.3) + 0.03 * s * np.sin(s * 14 + t * 3); P = fp + (-0.07, 3.05, 0) + d * (0.96 * s)[..., None] + sd * wv[..., None] + up * (0.64 * t - 0.16 * s ** 1.6 + 0.02 * np.sin(s * 9))[..., None]; sheet(mb, P, np.stack([u0 + (u1 - u0) * s, v0 + (v1 - v0) * t], -1), KIT, True, 0.003)
    return mb


# =====================================================================================================================
#  picnic table, bench, surf rack
# =====================================================================================================================
def table():
    R = rng(1003); mb = MB(); up, x_ = V3(0, 1, 0), V3(1, 0, 0); L_ = 0.93
    for i in range(5):
        j = R.normal(0, 0.006); plank(mb, R, (-L_ + j, 0.745 + R.normal(0, 0.0015), (i - 2) * 0.148), (L_ + j, 0.745 + R.normal(0, 0.0015), (i - 2) * 0.148), 0.142, 0.038, "bare", up, 0.007)
    for sz in (-1, 1):
        for i in range(2):
            j = R.normal(0, 0.008); plank(mb, R, (-L_ + j, 0.452, sz * (0.655 + 0.148 * i)), (L_ + j, 0.452 + R.normal(0, 0.002), sz * (0.655 + 0.148 * i)), 0.142, 0.038, "bare", up, 0.007)
    for sx in (-1, 1):
        x = sx * 0.64
        for sz in (-1, 1):
            plank(mb, R, (x, -0.03, sz * 0.70), (x, 0.725, sz * 0.27), 0.042, 0.092, "bare", (0, 0.5, sz), 0.006)
        plank(mb, R, (x + sx * 0.043, 0.703, -0.345), (x + sx * 0.043, 0.703, 0.345), 0.042, 0.088, "bare", up, 0.006); plank(mb, R, (x - sx * 0.043, 0.388, -0.80), (x - sx * 0.043, 0.388, 0.80), 0.042, 0.09, "bare", up, 0.006); plank(mb, R, (x - sx * 0.02, 0.392, 0), (sx * 0.10, 0.715, 0), 0.088, 0.042, "bare", (0, 0, 1), 0.006)
        for sz in (-1, 1):
            for y, z in ((0.700, 0.285), (0.388, 0.487)):
                lathe(mb, (x + sx * (0.064 if y > 0.5 else 0.021), y, sz * z), (x + sx * (0.074 if y > 0.5 else 0.031), y, sz * z), [(0, 0.017), (1, 0.013)], 6, "rust", cap1=True)
    plank(mb, R, (-0.0, 0.715, -0.33), (0.0, 0.715, 0.33), 0.088, 0.030, "bare", up, 0.005)
    # left behind: a towel over the seat, two cups, a block of wax
    u0, v0, u1, v1 = kreg("towel", 2); n = 9; s = np.linspace(0, 1, n); pr = [(0.585, 0.20), (0.572, 0.34), (0.570, 0.452), (0.588, 0.4775), (0.72, 0.479), (0.862, 0.4765), (0.884, 0.452), (0.890, 0.30)]
    P = np.array([[(-0.72 + 0.44 * q + 0.02 * math.sin(i * 1.7 + q * 3), y + (0.008 * math.sin(q * 13) if y < 0.4 else 0.002 * math.sin(q * 17 + i)), z + (0.012 * math.sin(q * 9 + i) if y < 0.44 else 0)) for q in s] for i, (z, y) in enumerate(pr)]); U = np.array([[(u0 + (u1 - u0) * i / (len(pr) - 1), v0 + (v1 - v0) * q) for q in s] for i in range(len(pr))]); sheet(mb, P, U, KIT, True, 0.006)
    for x, z, r, h, c in ((0.33, 0.10, 0.038, 0.10, "white"), (0.45, -0.04, 0.038, 0.10, "red")):
        lathe(mb, (x, 0.764, z), (x, 0.764 + h, z), [(0, r * 0.74), (0.97, r), (1, r * 0.93)], 10, c, cap1=True)
    box(mb, (0.12, 0.779, 0.17), (0.09, 0.03, 0.06), "white", bevel=0.004)
    return mb


def bench():
    R = rng(1004); mb = MB(); up, x_ = V3(0, 1, 0), V3(1, 0, 0); L_ = 0.90; tilt = 0.06
    for sx in (-1, 1):
        x = sx * 0.66; plank(mb, R, (x, -0.10, 0.20), (x, 0.40, 0.18), 0.09, 0.09, "pile", (0, 0, 1), 0.008); plank(mb, R, (x, -0.10, -0.24), (x, 0.90, -0.33), 0.09, 0.075, "pile", (0, 0, 1), 0.008); plank(mb, R, (x + sx * 0.05, 0.375, 0.27), (x + sx * 0.05, 0.345, -0.32), 0.04, 0.10, "bare", up, 0.006)
        plank(mb, R, (x, 0.615, 0.27), (x, 0.605, -0.30), 0.095, 0.034, "bare", up, 0.007); plank(mb, R, (x, 0.39, 0.205), (x, 0.60, 0.215), 0.07, 0.07, "bare", (0, 0, 1), 0.006)
        for y, z in ((0.372, 0.20), (0.352, -0.27)):
            lathe(mb, (x + sx * 0.07, y, z), (x + sx * 0.082, y, z), [(0, 0.017), (1, 0.013)], 6, "rust", cap1=True)
    for i in range(3):
        j = R.normal(0, 0.006); z = 0.205 - 0.15 * i; plank(mb, R, (-L_ + j, 0.444 - 0.05 * (0.205 - z), z), (L_ + j, 0.444 - 0.05 * (0.205 - z) + R.normal(0, 0.002), z), 0.143, 0.040, "bare", (0, 1, 0.05), 0.008)
    for y in (0.655, 0.825):
        j = R.normal(0, 0.006); z = -0.24 - 0.09 * y + 0.055; plank(mb, R, (-L_ + j, y, z), (L_ + j, y + R.normal(0, 0.002), z), 0.143, 0.034, "bare", (0, 0.09, 1), 0.008)
    return mb


def rack():
    R = rng(1005); mb = MB(); up, x_, z_ = V3(0, 1, 0), V3(1, 0, 0), V3(0, 0, 1); X = 1.72
    for sx in (-1, 1):
        x = sx * X; plank(mb, R, (x, 0.045, 0.52), (x, 0.045, -0.62), 0.10, 0.09, "pile", up, 0.008); plank(mb, R, (x, 0.0, -0.18), (x, 1.34, -0.24), 0.09, 0.09, "bare", x_, 0.007); plank(mb, R, (x + sx * 0.055, 0.10, 0.40), (x + sx * 0.055, 0.98, -0.20), 0.085, 0.036, "bare", x_, 0.006)
        for y, z in ((0.98, -0.21), (0.10, 0.39)):
            lathe(mb, (x + sx * 0.073, y, z), (x + sx * 0.088, y, z), [(0, 0.018), (1, 0.014)], 6, "rust", cap1=True)
    plank(mb, R, (-X - 0.14, 1.20, -0.165), (X + 0.14, 1.20, -0.165), 0.13, 0.044, "bare", z_, 0.006); plank(mb, R, (-X - 0.05, 0.155, 0.13), (X + 0.05, 0.155, 0.13), 0.20, 0.044, "bare", up, 0.006); plank(mb, R, (-X - 0.05, 0.215, 0.235), (X + 0.05, 0.215, 0.235), 0.10, 0.030, "bare", z_, 0.005); plank(mb, R, (-X, 0.11, -0.30), (X, 0.11, -0.30), 0.09, 0.044, "bare", z_, 0.005)
    xs = np.linspace(-X + 0.36, X - 0.36, 5)
    for x in list((xs[:-1] + xs[1:]) / 2) + [-X + 0.03, X - 0.03]:       # pegs between the boards, wrapped in old wetsuit
        lathe(mb, (x, 1.215, -0.14), (x, 1.245, 0.14), [(0, 0.022), (0.96, 0.022), (1, 0.012)], 7 if LOD == 0 else 4, "black", cap1=True)
    for x, L_, k, B, tilt in zip(xs, (2.75, 2.10, 2.42, 1.86, 2.62), (0, 1, 2, 3, 5), (0.57, 0.53, 0.55, 0.48, 0.56), (0.012, -0.03, 0.02, 0.035, -0.015)):
        z0, z1 = 0.13, -0.10; y0 = 0.183; k_ = (1.215 - y0) / 1.0; dz = (z1 - z0) / k_; h = L_ / math.hypot(1, dz); surfboard(mb, R, (x, y0, z0), (x + tilt * L_, y0 + h, z0 + dz * h), (0, 0.1, 1), k, B, fins=1 if L_ > 2.4 else 3)
    return mb


# =====================================================================================================================
#  pier
# =====================================================================================================================
def pier():
    """x = 0 is the axis, sea end at +Z, y = 0 is mean sea level."""
    R = rng(1006); mb = MB(); up, x_, z_ = V3(0, 1, 0), V3(1, 0, 0), V3(0, 0, 1); HW, Y, Z0, ZH, Z1, HX = 1.65, 3.30, -30.0, 24.0, 30.0, 3.4; z_v = lambda: R.normal(0, 0.05)
    # bents: raking piles with a crust of barnacles in the tide, cap beam, braces
    def pile(x, z, rake=0.0, base=-8.5):
        q0, q1 = V3(x + rake * (Y - 0.65 - base), base, z + z_v()), V3(x, Y - 0.62, z); r = 0.155 * (1 + 0.06 * R.normal()); pole(mb, R, q0, q1, r * 1.05, r * 0.92, 9 if LOD == 0 else 6, cap=False); f = lambda y: q0 + (q1 - q0) * ((y - base) / (q1[1] - base)); t, a, b = frame(q1 - q0); n = 9 if LOD == 0 else 6; an = np.arange(n) / n * 2 * np.pi; u0, v0, u1, v1 = kreg("tide", 2); ys = [-0.9, -0.2, 0.45, 0.95, 1.25] if LOD == 0 else [-0.9, 0.45, 1.25]; rr = [1.16, 1.18, 1.15, 1.07, 0.98] if LOD == 0 else [1.16, 1.14, 0.98]; mb.next()
        loft(mb, [f(y) + (np.cos(an)[:, None] * a + np.sin(an)[:, None] * b) * r * k * (1 + (0.05 * R.normal(size=n) if k > 1 else np.zeros(n)))[:, None] for y, k in zip(ys, rr)], lambda i, j: (u0 + (u1 - u0) * (ys[i] + 0.9) / 2.15, v0 + (v1 - v0) * (1 - abs(2 * j / n - 1))), KIT, True)
    zs = list(np.arange(Z0 + 1.0, ZH - 1, 5.0)); heads = [ZH + 0.5, Z1 - 0.6]
    for i, z in enumerate(zs + heads):
        wide = i >= len(zs); w = HX - 0.25 if wide else HW - 0.20
        for x in ((-w, -w / 3, w / 3, w) if wide else (-w, w)):
            pile(x, z, 0.055 * np.sign(x) if abs(x) > 1.2 else 0.0)
        plank(mb, R, (-w - 0.35, Y - 0.47, z), (w + 0.35, Y - 0.47, z), 0.28, 0.30, "pile", up, 0.015)
        if i % 2 == 0 or wide:
            ww = w + 0.10; plank(mb, R, (-ww - 0.05, 0.95, z + 0.20), (ww - 0.12, Y - 0.72, z + 0.20), 0.20, 0.05, "bare", z_, 0.006); plank(mb, R, (ww + 0.05, 0.95, z - 0.20), (-ww + 0.12, Y - 0.72, z - 0.20), 0.20, 0.05, "bare", z_, 0.006)
    # stringers
    for a, b, w in [(z, z + 5.0, HW) for z in zs[:-1]] + [(zs[-1], ZH + 0.5, HW)] + [(ZH, Z1, HX), (Z0, zs[0], HW)]:
        for x in (-w + 0.12, -w / 3, w / 3, w - 0.12) if LOD == 0 else (-w + 0.12, w - 0.12):
            plank(mb, R, (x, Y - 0.185, a - 0.05), (x, Y - 0.185, b + 0.05), 0.11, 0.27, "bare", up, 0.0, False)
    # deck
    if LOD == 0:
        z = Z0
        while z < Z1 - 0.05:
            w = 0.196; hw = HX if z > ZH - 0.02 else HW; e = 0.05 * R.random(size=2); plank(mb, R, (-hw - e[0], Y - 0.025 + R.normal(0, 0.003), z + w / 2), (hw + e[1], Y - 0.025 + R.normal(0, 0.003), z + w / 2), w - 0.010, 0.05, "bare", up, 0.0, True, None, False); z += w + 0.004
    else:
        deck_sheet(mb, R, -HW - 0.03, HW + 0.03, Z0, ZH, Y); deck_sheet(mb, R, -HX - 0.03, HX + 0.03, ZH, Z1, Y)
        for a, b, w in ((Z0, ZH, HW), (ZH, Z1, HX)):
            for sx in (-1, 1):
                plank(mb, R, (sx * (w + 0.02), Y - 0.03, a), (sx * (w + 0.02), Y - 0.03, b), 0.05, 0.03, "bare", x_ * sx)
        plank(mb, R, (-HX, Y - 0.03, Z1), (HX, Y - 0.03, Z1), 0.05, 0.03, "bare", z_)
    # railings and kerb
    st = 2.45 if LOD == 0 else 4.9; h = 1.08; e = 0.09
    for sx in (-1, 1):
        for a, b in [(Z0 + 0.4 + 5.9 * i, Z0 + 0.4 + 5.9 * (i + 1)) for i in range(9)]:
            b = min(b, ZH + e); rail(mb, R, [(sx * (HW - e), Y, a), (sx * (HW - e), Y, b)][::sx], h, st / 1.6, 0.10, (0.40, 0.74), 0.16, 0.15)
        rail(mb, R, [(sx * (HW - e), Y, ZH + e), (sx * (HX - e), Y, ZH + e)][::-sx], h, 1.6, 0.10, (0.40, 0.74), 0.16, 0.15); rail(mb, R, [(sx * (HX - e), Y, ZH + e), (sx * (HX - e), Y, Z1 - e)][::sx], h, 1.6, 0.10, (0.40, 0.74), 0.16, 0.15)
    rail(mb, R, [(-HX + e, Y, Z1 - e), (HX - e, Y, Z1 - e)], h, 1.65, 0.10, (0.40, 0.74), 0.16, 0.15)
    # lamps
    def lamp(x, z, d):
        d = unit(d); q = V3(x, Y, z); plank(mb, R, q + (0, -0.35, 0), q + (0, 2.95, 0), 0.10, 0.10, "pile", x_, 0.008); a = np.linspace(0, np.pi, 7 if LOD == 0 else 4); pipe(mb, [q + (0, 2.72, 0)] + [q + V3(0, 2.92 + 0.34 * math.sin(t), 0) + d * (0.34 * (1 - math.cos(t)) + 0.02) for t in a], 0.017, 6 if LOD == 0 else 3, "galv"); c = q + d * 0.70 + (0, 2.92, 0); n = 12 if LOD == 0 else 6
        lathe(mb, c + (0, 0.05, 0), c + (0, -0.16, 0), [(0, 0.03), (0.30, 0.05), (0.55, 0.13), (1, 0.215)], n, "red", cap0=True); lathe(mb, c + (0, -0.155, 0), c + (0, -0.02, 0), [(0, 0.205), (0.6, 0.11), (1, 0.05)], n, "white"); lathe(mb, c + (0, -0.04, 0), c + (0, -0.20, 0), [(0, 0.03), (0.45, 0.065), (0.8, 0.055), (1, 0.01)], 8 if LOD == 0 else 4, "glassy", GLOW)
    for i, z in enumerate(np.arange(Z0 + 6.3, ZH - 1, 5.9 * 2)):
        sx = 1 if i % 2 else -1; lamp(sx * (HW - e + 0.10), z, (-sx, 0, 0))
    for sx in (-1, 1):
        lamp(sx * (HX - e + 0.10), Z1 - 2.2, (-sx, 0, 0))
    # shore end: a sheet wall holding the bank, ladder to the water at the head
    for i in range(9 if LOD == 0 else 3):
        w = 2 * (HW + 0.35) / (9 if LOD == 0 else 3); x = -HW - 0.35 + w * (i + 0.5); plank(mb, R, (x, -0.5, Z0 + 0.30), (x, Y - 0.35 + 0.08 * R.random(), Z0 + 0.30), w - 0.01, 0.08, "pile", z_, 0.006)
    steps(mb, R, -1.30, 1.30, Y, Z0 + 0.02, -1, 13, 0.172, 0.30, 0.98, True)
    for sx in (-1, 1):
        x = sx * (HW - e); plank(mb, R, (x, Y - 0.16, Z0 + 0.10), (x, Y + h - 0.018, Z0 + 0.10), 0.10, 0.10, "bare", x_, 0.005); plank(mb, R, (x, Y + h, Z0 + 0.02), (x, Y + h, Z0 + 0.45), 0.15, 0.036, "bare", up)
        for m in (0.40, 0.74):
            plank(mb, R, (x - sx * 0.063, Y + m, Z0 + 0.05), (x - sx * 0.063, Y + m, Z0 + 0.45), 0.09, 0.026, "bare", x_)
    if LOD == 0:
        for z in (Z1 - 4.2, Z1 - 3.75):
            plank(mb, R, (HX + 0.09, -1.2, z), (HX + 0.09, Y + 0.10, z), 0.08, 0.06, "pile", x_, 0.006)
        for y in np.arange(-0.4, Y - 0.1, 0.32):
            plank(mb, R, (HX + 0.09, y, Z1 - 4.2), (HX + 0.09, y, Z1 - 3.75), 0.05, 0.05, "bare", up, 0.006, False)
        ring_buoy(mb, (HW - e - 0.075, Y + 0.60, 9.1), (-1, 0, 0)); box(mb, (HX - 0.55, Y + 0.24, Z1 - 1.0), (0.50, 0.46, 0.92), "crate", bevel=0.006)
    return mb


BUILD = {"beach_shack": (shack, 2), "lifeguard_tower": (tower, 2), "picnic_table": (table, 1), "surf_rack": (rack, 2), "bench": (bench, 1), "pier": (pier, 2)}      # builder, detail levels


def make(name, lod, mats):
    global LOD
    LOD = lod; mb = BUILD[name][0](); o = mb.to_object(f"{name}_LOD{lod}", mats, crease=50); log(o.name, tris(o), "tris", len(o.data.vertices), "welded verts"); return o


def corner_ao(o, rays, dist, inset=0.10, seed=5):
    """Sky visibility for every face corner, seen from a point a little inside the face, so that a long board is not dark
    from end to end because its ends touch a post.  Corners that share vertex and normal share the value (no extra splits)."""
    from mathutils.bvhtree import BVHTree
    me = o.data; V = verts_of(o).astype(float); nl = len(me.loops); vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi); N = np.empty(nl * 3, F32); me.corner_normals.foreach_get("vector", N); N = N.reshape(-1, 3).astype(float); ls, lt = (np.empty(len(me.polygons), np.int32) for _ in range(2)); me.polygons.foreach_get("loop_start", ls); me.polygons.foreach_get("loop_total", lt)
    face = np.repeat(np.arange(len(ls)), lt); C = np.stack([np.bincount(face, V[vi][:, k]) for k in range(3)], 1) / lt[:, None]; off = C[face] - V[vi]; key = np.concatenate([vi[:, None], np.round(N * 50).astype(np.int32)], 1); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); cnt = np.bincount(inv)
    d = np.stack([np.bincount(inv, off[:, k]) for k in range(3)], 1) / cnt[:, None]; n = N[first]; d -= (d * n).sum(1)[:, None] * n; L_ = np.linalg.norm(d, axis=1); P = V[vi[first]] + d * np.minimum(0.4, inset / np.maximum(L_, 1e-6))[:, None] + n * 0.008
    me.calc_loop_triangles(); T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); cast = BVHTree.FromPolygons(V.tolist(), T.reshape(-1, 3).tolist(), all_triangles=True).ray_cast; r = rng(seed); a = (np.arange(rays) + 0.5) / rays; ph = np.arange(rays) * 2.399963; loc = np.stack([np.sqrt(a) * np.cos(ph), np.sqrt(a) * np.sin(ph), np.sqrt(1 - a)], 1); out = np.empty(len(P))
    t = np.where(np.abs(n[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]); t = np.cross(n, t); t /= np.linalg.norm(t, axis=1)[:, None]; b = np.cross(n, t); w = r.random(len(P)) * 6.283; c, s_ = np.cos(w)[:, None], np.sin(w)[:, None]; t, b = t * c + b * s_, b * c - t * s_
    for i in range(len(P)):
        D = (loc[:, :1] * t[i] + loc[:, 1:2] * b[i] + loc[:, 2:] * n[i]).tolist(); q = Vector(P[i]); hit = back = 0
        for k in D:
            k = Vector(k); _, hn, _, ds = cast(q, k, dist)
            if ds is not None:
                hit += 1 - (ds / dist) ** 1.2 * 0.95; back += k.dot(hn) > 0
        out[i] = -1.0 if back > rays * 0.6 else 1 - hit / rays           # -1: this corner sticks inside another board
    A = out[inv]; ok = A >= 0; m = np.bincount(face, A * ok, len(ls)) / np.maximum(np.bincount(face, ok, len(ls)), 1); m = np.where(np.bincount(face, ok, len(ls)) > 0, m, 0.3); A = np.where(ok, A, m[face]); A = (np.bincount(inv, A) / cnt)[inv]; return A.astype(F32)


def occlude(o, rays=32, dist=3.0):
    """COLOR_0 = (0, 0, sky visibility, 1).  Kept on disk by a hash of the geometry, so unchanged pieces rebuild at once."""
    import hashlib
    v = verts_of(o); f = f"{OUTV}/ao_{o.name}_{hashlib.md5(b'corner2' + np.round(v, 5).tobytes() + bytes([rays])).hexdigest()[:12]}.npy"
    if not os.path.exists(f):
        for q in os.listdir(OUTV):
            if q.startswith(f"ao_{o.name}_"):
                os.remove(os.path.join(OUTV, q))
        t = time.time(); np.save(f, corner_ao(o, rays, dist)); log(f"  occlusion {o.name} {time.time() - t:.1f}s")
    a = np.clip(0.08 + 0.97 * np.load(f).astype(F32), 0, 1); me = o.data; at = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER"); at.data.foreach_set("color", np.stack([a * 0, a * 0, a, a * 0 + 1], 1).astype(F32).ravel()); me.color_attributes.active_color = at; me.color_attributes.render_color_index = me.color_attributes.find("Color")


def village_materials():
    f = lambda n: (f"{OUTV}/{n}_a.webp", f"{OUTV}/{n}_n.jpg", f"{OUTV}/{n}_o.jpg"); ex = {"dk_ao": 1}; m = [material("village_wood", *f("wood"), extra=ex), material("village_kit", *f("kit"), extra=ex), material("village_glow", *f("kit"), emission=(1.0, 0.70, 0.34))]
    next(n for n in m[2].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = 5.0
    return m


def stage_build(names, fast=False):
    """fast: only the named pieces, without occlusion, into $DK_WORK/village/<name>.glb"""
    reset(); mats = village_materials(); objs = []
    for n in names or list(BUILD):
        for lod in range(BUILD[n][1]):
            o = make(n, lod, mats); objs.append(o)
            if not fast:
                occlude(o)
    if fast:
        export_glb(f"{OUTV}/{'_'.join(names) if names else 'all'}.glb", objs)
    else:
        export_glb("village.glb", objs); save_blend("village.blend")


WORLD = {  # piece, camera (height above the ground there), target, lens: seen where art/world places them
    "w_shack": ("beach_shack", (3.2, 1.3, 15.5), (0.1, 1.05, 1.5), 34), "w_shack_l": ("beach_shack", (-8.5, 1.3, 11.0), (0.0, 0.9, 2.0), 34), "w_shack_r": ("beach_shack", (9.5, 1.3, 9.5), (0.6, 0.8, 2.0), 34), "w_stair": ("beach_shack", (4.6, 1.25, 9.6), (1.4, 0.1, 3.4), 34),
    "w_tower": ("lifeguard_tower", (-7.0, 1.3, -11.5), (0.0, 2.3, 0), 32), "w_tower_s": ("lifeguard_tower", (5.5, 1.3, 11.0), (0.0, 2.6, 0), 34), "w_pier": ("pier", (-17.0, 1.5, -44.0), (0.0, 2.6, -20), 32), "w_pier_on": ("pier", (3.4, 1.45, -41.0), (-0.2, 3.0, -20), 30), "w_pier_far": ("pier", (-62, 1.6, -38), (0, 2.4, 4), 40),
    "w_rack": ("surf_rack", (3.0, 1.3, 6.5), (0, 1.0, 0), 34), "w_table": ("picnic_table", (3.0, 1.2, 4.0), (0, 0.4, 0), 34), "w_start": ("arch_start", (1.2, 1.3, 25.0), (0.0, 3.2, 0), 34), "w_start_leg": ("arch_start", (-2.6, 1.15, 5.2), (-5.9, 0.75, 0), 34), "w_finish": ("arch_finish", (-1.0, 1.3, 26.0), (0.0, 3.0, 0), 34), "w_mat": ("arch_finish", (-1.6, 1.2, 5.6), (2.6, 0.1, 0), 30), "w_lot": ("beach_shack", (24.0, 1.4, 34.0), (0.0, 1.6, 2.0), 40), "w_beach": ("lifeguard_tower", (-12, 6.0, -60), (3, 1.0, 20), 32)}


def world_things():
    """Height sampler of the near world and everything it stands on it: {type: [(position, glTF quaternion)]}."""
    import json
    from scipy import ndimage as ndi
    d = os.path.join(ROOT, "public/assets/world"); w = json.load(open(f"{d}/world.json"))["near"]; H = np.asarray(Image.open(f"{d}/height.png")).astype(float) / 65535 * (w["max"] - w["min"]) + w["min"]; I = json.load(open(f"{d}/instances.json")); P = np.array(I["pos"], float).reshape(-1, 3) / 100; Q = np.array(I["quat"], float).reshape(-1, 4); Q /= np.linalg.norm(Q, axis=1, keepdims=True); ty = np.array(I["type"]); out = {}
    for i, n in enumerate(I["types"]):
        k = np.flatnonzero(ty == i); out[n] = list(zip(P[k], Q[k]))
    t = json.load(open(f"{d}/track.json")); r = {k: np.array(v, float) for k, v in t["cols"].items()}; xyz = np.stack([r["x"], r["y"], r["z"]], 1); fw = np.gradient(xyz, axis=0); fw /= np.linalg.norm(fw, axis=1, keepdims=True); out["road"] = (xyz, fw, r["hwl"], r["hwr"], r["bank"])
    for n, s in (("arch_start", t["start"]), ("arch_finish", t["finish"])):                       # as they should stand: on the road surface, square to it
        z = -fw[s]; x = unit(np.cross((0, 1, 0), z)); y = np.cross(z, x); w_ = 0.5 * math.sqrt(1 + x[0] + y[1] + z[2]) if x[0] + y[1] + z[2] > -0.9 else 0.0
        if w_ < 0.05:
            yy = 0.5 * math.sqrt(1 - x[0] + y[1] - z[2]); q = np.array([(x[1] + y[0]) / (4 * yy), yy, (z[1] + y[2]) / (4 * yy), (z[0] - x[2]) / (4 * yy)])
        else:
            q = np.array([(y[2] - z[1]) / (4 * w_), (z[0] - x[2]) / (4 * w_), (x[1] - y[0]) / (4 * w_), w_])
        out[n] = [(xyz[s], q / np.linalg.norm(q))]
    return (lambda x, z: ndi.map_coordinates(H, [(np.asarray(z, float).ravel() + 2048) / 2 - 0.5, (np.asarray(x, float).ravel() + 2048) / 2 - 0.5], order=1, mode="nearest").reshape(np.shape(x))), out


def turnq(q, v):
    q, v = np.asarray(q, float), np.asarray(v, float); t = 2 * np.cross(q[:3], v); return v + q[3] * t + np.cross(q[:3], t)


def stage_world(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "720x405").split("x"))), files=("village.glb", "arch.glb"), reach=140):
    from mathutils import Matrix, Quaternion
    ground, things = world_things(); lod = os.environ.get("LODN", "0")
    for v in views:
        name, c, l, f = WORLD[v]; reset(); O, q0 = things[name][0]; fw = turnq(q0, (0, 0, 1)); th = math.atan2(fw[0], fw[2]); fw = np.array([math.sin(th), 0, math.cos(th)]); q0 = np.array([0, math.sin(th / 2), 0, math.cos(th / 2)]); az = math.degrees(math.atan2(-0.932, 0.303) - math.atan2(fw[0], fw[2])); parts = [(o.name.split(".")[0], o) for m in files for o in load_glb(os.path.join(MODELS, m), lambda n: n.endswith(f"_LOD{lod}") or n in ("bench_LOD0", "picnic_table_LOD0")) if not o.hide_render]; ignore_vertex_colour(); inv = np.array([-q0[0], -q0[1], -q0[2], q0[3]])
        for n, o in parts:                                              # the frame of the picture is the frame of the piece
            put = [(turnq(inv, p - O), q) for p, q in things.get(n.rsplit("_LOD", 1)[0], []) if np.linalg.norm(p - O) < reach]
            for i, (p, q) in enumerate(put):
                k = o if i == 0 else o.copy(); r = Quaternion((q0[3], -q0[0], q0[2], -q0[1])) @ Quaternion((q[3], q[0], -q[2], q[1])); k.matrix_world = Matrix.Translation((p[0], -p[2], p[1])) @ r.to_matrix().to_4x4()
                if i:
                    bpy.context.collection.objects.link(k)
            if not put:
                bpy.data.objects.remove(o)
        light(sun_az=az, ground=False); s = np.concatenate([np.linspace(-900, -80, 40), np.linspace(-78, 78, 157), np.linspace(80, 900, 40)]); X, Z = np.meshgrid(s, s); W_ = np.stack([X * fw[2] + Z * fw[0], X * 0, -X * fw[0] + Z * fw[2]], -1); Y = ground(W_[..., 0] + O[0], W_[..., 2] + O[2]) - O[1]; n = len(s); idx = np.arange(n * n).reshape(n, n)
        F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4); g = mesh_from_arrays("land", np.stack([X.ravel(), -Z.ravel(), Y.ravel()], 1), F); set_material(g, material("dk_sand", color=(0.36, 0.27, 0.17), rough=0.95)); w_ = mesh_from_arrays("sea", [(-4000, 4000, -O[1]), (4000, 4000, -O[1]), (4000, -4000, -O[1]), (-4000, -4000, -O[1])], [[0, 1, 2, 3]], smooth=False); set_material(w_, material("dk_sea", color=(0.02, 0.055, 0.07), rough=0.12))
        xyz, dr, hl, hr, bank = things["road"]; on = np.flatnonzero(np.linalg.norm(xyz - O, axis=1) < 260); ribbons = []                                    # the road as the engine meshes it: asphalt, shoulder, blend
        if len(on) > 3:
            on = np.arange(on[0], on[-1] + 1); rt = np.stack([-dr[on, 2], dr[on, 0] * 0, dr[on, 0]], 1); rt /= np.linalg.norm(rt, axis=1, keepdims=True); pt = lambda d_, over: xyz[on] + rt * d_[:, None] - np.stack([on * 0, d_ * np.tan(bank[on]) + 0.05 * over, on * 0], 1)
            for name_, sd, a_, b_, col in (("asphalt", 0, 0, 0, (0.10, 0.098, 0.094)), ("shoulder", -1, 0, 2.2, (0.30, 0.24, 0.17)), ("shoulder", 1, 0, 2.2, (0.30, 0.24, 0.17)), ("blend", -1, 2.2, 6.0, (0.33, 0.26, 0.16)), ("blend", 1, 2.2, 6.0, (0.33, 0.26, 0.16))):
                A_, B_ = (pt(-hl[on], 0), pt(hr[on], 0)) if sd == 0 else ((pt(-hl[on] - a_, a_), pt(-hl[on] - b_, b_)) if sd < 0 else (pt(hr[on] + a_, a_), pt(hr[on] + b_, b_)))
                if a_ > 1:
                    B_[:, 1] = ground(B_[:, 0], B_[:, 2]) + 0.02
                m_ = len(on); V_ = np.concatenate([turnq(inv, A_ - O), turnq(inv, B_ - O)]); k = mesh_from_arrays(name_, np.stack([V_[:, 0], -V_[:, 2], V_[:, 1]], 1), [[i, i + 1, m_ + i + 1, m_ + i] for i in range(m_ - 1)], smooth=False); set_material(k, bpy.data.materials.get("dk_" + name_) or material("dk_" + name_, color=col, rough=0.75)); ribbons.append(k)
        for k in [g, w_] + ribbons:
            if k.data.polygons[0].normal.z < 0:
                k.data.flip_normals()
        c = list(c); gx, gz = c[0] * fw[2] + c[2] * fw[0], -c[0] * fw[0] + c[2] * fw[2]; c[1] += float(ground(np.array([gx + O[0]]), np.array([gz + O[2]]))[0]) - O[1]; shot(f"{WORK}/village_{v}{'_lod' + lod if lod != '0' else ''}{os.environ.get('TAG', '')}.png", c, l, f, res, engine=engine)


VIEWS = {  # piece, camera, target, lens
    "shack": ("beach_shack", (1.6, 1.40, 11.5), (0.1, 1.95, 1.0), 32), "shack_in": ("beach_shack", (0.3, 1.45, 5.6), (-0.9, 1.75, 1.3), 30), "shack_r": ("beach_shack", (8.2, 1.4, 6.0), (1.2, 1.75, 0.4), 34),
    "shack_l": ("beach_shack", (-6.4, 1.4, 6.4), (-1.6, 1.7, 1.0), 34), "shack_b": ("beach_shack", (-7.0, 1.6, -9.0), (0, 1.9, -0.5), 34), "shack_deck": ("beach_shack", (-0.6, 1.25, 6.2), (0.9, 0.75, 2.6), 34),
    "tower": ("lifeguard_tower", (4.6, 1.40, 10.5), (0, 2.75, 0), 34), "tower_b": ("lifeguard_tower", (6.0, 1.5, -9.2), (0, 2.6, -0.4), 34), "tower_in": ("lifeguard_tower", (-2.6, 2.0, 6.4), (-0.1, 3.3, 0.6), 34),
    "table": ("picnic_table", (1.9, 1.30, 2.5), (0, 0.42, 0), 36), "bench": ("bench", (1.5, 1.20, 2.2), (0, 0.45, 0), 38), "rack": ("surf_rack", (1.4, 1.35, 5.4), (0, 1.32, 0), 36), "rack_b": ("surf_rack", (2.9, 1.35, -4.4), (0, 1.2, 0), 36),
    "pier": ("pier", (-26, 2.6, -40), (0, 1.9, 2), 34), "pier_on": ("pier", (0.5, 4.75, -27), (-0.1, 4.0, 0), 28), "pier_low": ("pier", (-9.5, 1.6, 4), (0, 2.2, 16), 28), "pier_far": ("pier", (-70, 4, 40), (0, 2.6, 2), 40)}


def stage_shot(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "800x450").split("x")))):
    """TRY=1 looks at the fast build; LODN=1 at the second detail level; SUN = azimuth."""
    lod = os.environ.get("LODN", "0"); tryit = os.environ.get("TRY")
    for v in views:
        name, c, l, f = VIEWS[v]; reset(); path = f"{OUTV}/{name}.glb" if tryit and os.path.exists(f"{OUTV}/{name}.glb") else os.path.join(MODELS, "village.glb"); new = load_glb(path, lambda n: n == f"{name}_LOD{lod}"); (only_ao if os.environ.get("AO") else ignore_vertex_colour)(); light(sun_az=float(os.environ.get("SUN", "-48")), ground=False)
        g = material("dk_sand", color=(0.40, 0.31, 0.20), rough=0.95) if name != "pier" else material("dk_sea", color=(0.02, 0.06, 0.08), rough=0.10); q = mesh_from_arrays("g", [(-900, 900, 0), (900, 900, 0), (900, -900, 0), (-900, -900, 0)], [[3, 2, 1, 0]], smooth=False); set_material(q, g)
        if q.data.polygons[0].normal.z < 0:
            q.data.flip_normals()
        shot(f"{WORK}/village_{v}{'_lod' + lod if lod != '0' else ''}{'_wb' if engine != 'CYCLES' else ''}{os.environ.get('TAG', '')}.png", c, l, f, res, engine=engine)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("tex", "all"):
        stage_tex()
    if cmd in ("build", "all", "fast"):
        stage_build(sys.argv[2:], cmd == "fast")
    if cmd == "world":
        stage_world(sys.argv[2:] or list(WORLD))
    if cmd in ("shot", "shape"):
        stage_shot(sys.argv[2:] or list(VIEWS), "CYCLES" if cmd == "shot" else "BLENDER_WORKBENCH")
