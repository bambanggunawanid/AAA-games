"""arch.glb : start and finish gantries.  Welded aluminium box truss on ballast, a printed banner laced in with zip ties.

    tools/heavy.sh /opt/blenv/bin/python art/blender/arch.py tex       # atlas and cloth simulation into $DK_WORK/arch
    tools/heavy.sh /opt/blenv/bin/python art/blender/arch.py build     # GLB and .blend
    tools/heavy.sh /opt/blenv/bin/python art/blender/arch.py shot <view> [...]

Frame: glTF, origin on the road centre line AT THE ROAD SURFACE, x across the road, front (+Z) towards the arriving riders.
Place it in the full road frame (yaw and grade), or the painted line and the timing mats sink into the asphalt on one side.
The bases stand on the shoulder 0.10 m lower.  The banner prints read correctly from both sides.  Clear opening 11.0 m x 5.5 m.
Materials: arch_truss (standard) for the metal, ballast and pads that both gantries share (one copy of the vertices in
the file); arch_kit (standard) for speakers, mats, clock; arch_banner (cloth) for banner and flags;
arch_led (standard, emissive) for the lit digits of the clock.  One 2048x1024 atlas.  COLOR_0 = (0, sway, 1, 0), see
sway_colors().
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import *            # the shared texture and mesh toolkit
from PIL import ImageDraw, ImageFont, ImageFilter

OUTA = os.path.join(WORK, "arch"); os.makedirs(OUTA, exist_ok=True)
W, H = 2048, 1024
# atlas regions in pixels, top-down: x, y, width, height
A = dict(start=(0, 0, 2048, 248), finish=(0, 250, 2048, 248), chord=(0, 500, 2048, 40), brace=(0, 542, 2048, 28), strap=(0, 572, 2048, 18),
         block=(0, 594, 300, 300), pad=(304, 594, 180, 426), padside=(488, 594, 180, 426), clock=(672, 594, 640, 172), mat=(672, 770, 640, 120),
         check=(672, 894, 256, 128), steel=(932, 894, 256, 128), line=(1192, 894, 120, 128), speaker=(1316, 594, 150, 220),
         sand=(1316, 818, 200, 130), flag0=(1520, 594, 260, 150), flag1=(1784, 594, 260, 150), flag2=(1520, 748, 260, 150), flag3=(1784, 748, 260, 150),
         rubber=(1520, 902, 120, 120), white=(1644, 902, 60, 120), alu=(1708, 902, 336, 120), concrete=(0, 898, 300, 124), black=(1316, 952, 200, 70))
CREAM, INK, ORANGE, RED, YELLOW = rgb(228, 217, 194), rgb(48, 34, 31), rgb(220, 112, 44), rgb(160, 44, 36), rgb(232, 172, 62)
BW, BH = 11.20, 1.355                                     # banner size in the frame
BY0 = 5.945                                               # its lower edge
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-%s.otf"


def region(name, inset=1.0):
    x, y, w, h = A[name]
    return (x + inset) / W, 1 - (y + h - inset) / H, (x + w - inset) / W, 1 - (y + inset) / H        # u0, v0, u1, v1, v up


# =====================================================================================================================
#  print and atlas
# =====================================================================================================================
def grad(w, h, stops):
    y = np.linspace(0, 1, h)[:, None]; out = np.zeros((h, w, 3), F32)
    for k in range(3):
        out[..., k] = np.interp(y, [s[0] for s in stops], [s[1][k] for s in stops])
    return out


def emblem(S, sun=((0, YELLOW), (0.45, ORANGE), (1, RED)), road=INK, seed=1):
    """Half sun on a road that runs to its vanishing point.  Returns colour and coverage, S x S, painted at 3x."""
    n = S * 3; im = Image.new("L", (n, n), 0); d = ImageDraw.Draw(im); cx = n / 2; hy = n * 0.56; r = n * 0.40
    d.pieslice([cx - r, hy - r, cx + r, hy + r], 180, 360, fill=255)
    for k, (f, t) in enumerate(((0.16, 0.030), (0.31, 0.024), (0.45, 0.017))):     # the sun sinks into haze bands
        y = hy - r * f; d.rectangle([0, y - n * t / 2, n, y + n * t / 2], fill=0)
    a_sun = np.asarray(im, F32) / 255
    im = Image.new("L", (n, n), 0); d = ImageDraw.Draw(im); g = n * 0.022; bot = n * 0.93
    d.polygon([(cx - n * 0.012, hy + g), (cx + n * 0.012, hy + g), (cx + n * 0.36, bot), (cx - n * 0.36, bot)], fill=255)
    for a, b in ((0.10, 0.24), (0.36, 0.56), (0.72, 1.0)):                          # centre line dashes
        y0 = hy + g + (bot - hy - g) * a; y1 = hy + g + (bot - hy - g) * b; w0, w1 = n * (0.002 + 0.022 * a), n * (0.002 + 0.022 * b)
        d.polygon([(cx - w0, y0), (cx + w0, y0), (cx + w1, y1), (cx - w1, y1)], fill=0)
    d.rectangle([cx - r * 1.12, hy + g * 0.25, cx - n * 0.055, hy + g * 1.15], fill=255); d.rectangle([cx + n * 0.055, hy + g * 0.25, cx + r * 1.12, hy + g * 1.15], fill=255)
    a_road = np.asarray(im, F32) / 255
    col = grad(n, n, [(0, sun[0][1]), (0.18, sun[0][1]), (0.36, sun[1][1]), (0.57, sun[2][1]), (1, sun[2][1])])
    col = np.where(a_road[..., None] > a_sun[..., None], road, col); cov = np.maximum(a_sun, a_road)
    f = lambda a: np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.LANCZOS), F32) / 255
    return f(col), f(cov)


def word(text, h_px, weight="Black", track=0.06, italic=False):
    """Coverage of a line of type, cap height = h_px."""
    k = 4; f = ImageFont.truetype(FONT % (weight + ("Italic" if italic else "")), int(h_px * k / 0.727)); x = 0; glyphs = []
    for ch in text:
        glyphs.append((ch, x)); x += f.getlength(ch) + track * h_px * k
    w = int(x - track * h_px * k) + 8 * k; im = Image.new("L", (w, int(h_px * k * 1.3)), 0); d = ImageDraw.Draw(im); asc = f.getbbox("H")[1]
    for ch, gx in glyphs:
        d.text((gx + 2 * k, -asc + h_px * k * 0.12), ch, font=f, fill=255)
    return np.asarray(im.resize((w // k, im.height // k), Image.LANCZOS), F32) / 255


def paste(img, cov, x, y, col):
    h, w = cov.shape; x, y = int(x), int(y); sl = (slice(max(0, y), min(img.shape[0], y + h)), slice(max(0, x), min(img.shape[1], x + w)))
    c = cov[sl[0].start - y:sl[0].stop - y, sl[1].start - x:sl[1].stop - x]; col = np.asarray(col, F32)
    if col.ndim == 3:
        col = col[sl[0].start - y:sl[0].stop - y, sl[1].start - x:sl[1].stop - x]
    img[sl] = mixc(img[sl], col, c)


def slant(w, h, x0, x1, k):
    """Coverage of a slanted band between x0 and x1 (pixels at mid height), k = slope."""
    y, x = np.mgrid[0:h, 0:w].astype(F32); u = x + (y - h / 2) * k
    return np.clip(u - x0 + 0.5, 0, 1) * np.clip(x1 - u + 0.5, 0, 1)


def print_banner(kind):
    x, y, w, h = A[kind]; k = 0.36
    if kind == "start":
        img = np.empty((h, w, 3), F32); img[:] = CREAM
        for a, b, c in ((-80, 96, RED), (112, 168, ORANGE), (184, 212, YELLOW)):
            paste(img, slant(w, h, a, b, k), 0, 0, c); paste(img, slant(w, h, w - b, w - a, k), 0, 0, c)
        t = word("DUSKLINE", 122, "Black", 0.09); tx = (w - t.shape[1]) / 2; paste(img, t, tx, 40, INK)
        s = word("COAST ROAD DOWNHILL", 19, "Bold", 0.62); paste(img, s, (w - s.shape[1]) / 2, 196, RED)
        c, a = emblem(204); paste(img, a, tx - 262, 14, c); paste(img, a, tx + t.shape[1] + 58, 14, c)
    else:
        g = np.linspace(0, 1, h)[:, None, None]; img = np.broadcast_to(lerp(lerp(ORANGE, RED, 0.25), RED * 0.92, g), (h, w, 3)).astype(F32).copy()
        n = 41.33                                                       # chequers close both ends
        yy, xx = np.mgrid[0:h, 0:w].astype(F32); ck = ((np.floor(yy / n) + np.floor(xx / n)) % 2)[..., None]; chk = np.where(ck > 0, CREAM, INK)
        m = ((xx < n * 8) | (xx > w - 1 - n * 8.0))[..., None]; xm = w - 1 - xx; ck2 = ((np.floor(yy / n) + np.floor(xm / n)) % 2)[..., None]; chk = np.where(xx[..., None] > w / 2, np.where(ck2 > 0, CREAM, INK), chk)
        img = np.where(m, chk, img); img = np.where((np.abs(np.minimum(xx, xm) - n * 8 - 6) < 6)[..., None], CREAM, img)
        t = word("FINISH", 136, "Black", 0.16); tx = (w - t.shape[1]) / 2; paste(img, t, tx, 38, CREAM)
        c, a = emblem(200, ((0, CREAM), (0.45, CREAM), (1, CREAM)), CREAM); paste(img, a, tx - 244, 20, c); paste(img, a, tx + t.shape[1] + 44, 20, c)
    return img


def grommets():
    """Lacing holes in metres from the lower left corner of the banner: (x, y, edge)."""
    g = []
    n = 21
    for i in range(n):
        x = 0.045 + (BW - 0.09) * i / (n - 1); g += [(x, BH - 0.04, "t"), (x, 0.04, "b")]
    for y in (BH * 0.36, BH * 0.67):
        g += [(0.045, y, "l"), (BW - 0.045, y, "r")]
    return g


def atlas():
    C = np.zeros((H, W, 3), F32); C[:] = 0.3; Z = np.zeros((H, W), F32); R = np.full((H, W), 0.6, F32); M = np.zeros((H, W), F32); O = np.ones((H, W), F32)

    def put(name, c, z=None, r=None, m=None, o=None):
        x, y, w, h = A[name]; sl = (slice(y, y + h), slice(x, x + w)); C[sl] = c
        for arr, v in ((Z, z), (R, r), (M, m), (O, o)):
            if v is not None:
                arr[sl] = v
    dirt = rgb(150, 128, 100)
    # ---- banners: print on knitted polyester, hems, stitches, eyelets, a little road dust along the lower edge
    for kind, sd in (("start", 1), ("finish", 2)):
        x, y, w, h = A[kind]; c = print_banner(kind); px = w / BW; yy, xx = np.mgrid[0:h, 0:w].astype(F32); X = xx / px; Y = BH - yy / px
        n1 = fbm(h, w, 60, 8, 10 + sd, 5, 0.6); n2 = fbm(h, w, 9, 2, 20 + sd, 4, 0.6)
        c = c * (1 + 0.030 * n2 + 0.020 * n1)[..., None]; c = mixc(c, dirt, sstep(0.22, 0.0, Y + 0.08 * n2) * 0.22 + sstep(0.45, 1.0, n1) * 0.10)
        e = np.minimum(np.minimum(X, BW - X), np.minimum(Y, BH - Y)); z = 0.9 * sstep(0.084, 0.076, e); z -= 0.6 * np.exp(-((e - 0.071) / 0.004) ** 2) * (np.sin((X + Y) * px * 1.4) > -0.2)
        c *= (1 - 0.10 * np.exp(-((e - 0.078) / 0.006) ** 2))[..., None]
        r = 0.72 + 0.05 * n1; m = np.zeros((h, w), F32); folds = gn(h, w, 7, 1, 33 + sd) * 0; z += 0.25 * n1 + folds
        for i in range(1, 6):                                           # it travels folded: faint creases
            z -= 0.7 * np.exp(-((X - BW * i / 6 - 0.01 * n2) / 0.012) ** 2)
        z -= 0.7 * np.exp(-((Y - BH / 2 - 0.006 * n2) / 0.012) ** 2)
        for gx, gy, _ in grommets():
            d = np.hypot(X - gx, Y - gy); ring = (d < 0.021) & (d > 0.009); c = np.where(ring[..., None], rgb(168, 146, 100), c); c = np.where((d <= 0.009)[..., None], rgb(38, 34, 30), c)
            z = np.where(d < 0.030, z + 1.3 * np.exp(-((d - 0.015) / 0.005) ** 2), z); r = np.where(ring, 0.38, r); m = np.where(ring, 1.0, m)
        put(kind, c, z, r, m)
    # ---- aluminium: drawn tube, scuffs along it, grime from hands and tape
    def metal(h, w, seed, base=rgb(172, 173, 172)):
        a = gn(h, w, 9, h / 3, seed); b = fbm(h, w, 40, max(1, h / 24), seed + 1, 5, 0.6); s = sstep(0.38, 0.70, gn(h, w, 70, h / 2, seed + 2))
        c = np.empty((h, w, 3), F32); c[:] = base; c *= (1 + 0.035 * a + 0.06 * b)[..., None]; c = mixc(c, rgb(202, 202, 198), s * 0.45); g = sstep(0.05, 0.95, b)
        c = mixc(c, rgb(118, 113, 104), g * 0.30); return c, 0.18 * a + 0.25 * b - 0.5 * s, 0.42 + 0.16 * g + 0.06 * b, np.clip(1.0 - 0.45 * g, 0, 1)
    x, y, w, h = A["chord"]; c, z, r, m = metal(h, w, 40)
    tape = (np.mod(np.arange(w), 1024) > 700) & (np.mod(np.arange(w), 1024) < 742); c[:, tape] = rgb(46, 44, 43); r[:, tape] = 0.7; m[:, tape] = 0; z[:, tape] += 0.6; put("chord", c, z, r, m)
    x, y, w, h = A["brace"]; c, z, r, m = metal(h, w, 50); q = np.arange(w) % 512; e = np.minimum(q, 511 - q).astype(F32)[None]                   # four braces, weld beads at both ends
    v = np.arange(h)[:, None]; bead = np.exp(-((e - 13 - 2.0 * np.sin(v * 0.9)) / 8.0) ** 2); z = z + bead * (3.0 + 1.6 * np.sin(v * 1.35 + e * 0.35)); hz = np.exp(-(np.clip(e - 18, 0, None) / 26.0) ** 2)
    c = mixc(c, rgb(120, 106, 92), hz * 0.55); c = mixc(c, rgb(186, 184, 178), bead * 0.6); put("brace", c, z, np.clip(r + 0.10 * hz, 0, 1), m)
    x, y, w, h = A["alu"]; put("alu", *metal(h, w, 60))
    x, y, w, h = A["steel"]; n1 = fbm(h, w, 10, 5, 70, 6, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(74, 78, 80); rs = sstep(0.05, 0.70, n1); c *= (1 + 0.08 * n1)[..., None]
    c = mixc(c, rgb(104, 72, 52), rs * 0.6); put("steel", c, -0.8 * rs + 0.4 * n1, 0.55 + 0.30 * rs, 0.35 * (1 - rs))
    # ---- ratchet strap
    x, y, w, h = A["strap"]; v = (np.arange(h) + 0.5)[:, None] / h; u = np.arange(w)[None]; weave = np.sin(u * 1.5 + v * 9) * 0.5; c = np.empty((h, w, 3), F32); c[:] = ORANGE * 0.92; c *= (1 + 0.06 * weave)[..., None]
    c = mixc(c, rgb(120, 60, 34), ((np.abs(v - 0.2) < 0.05) | (np.abs(v - 0.8) < 0.05)) * np.ones((1, w)) * 0.7); put("strap", c, weave * 0.5, 0.78)
    # ---- ballast: cast concrete with a stencilled weight, chipped edges, lifting eye recess
    x, y, w, h = A["block"]; hh, c, r = concrete(h, w, 500.0, 81, erode=0.5, tone=rgb(158, 152, 141)); yy, xx = np.mgrid[0:h, 0:w].astype(F32); e = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / 500.0
    n1 = fbm(h, w, 8, 8, 83, 5, 0.6); ch = sstep(0.05, 0.4, n1) * sstep(0.040, 0.008, e); hh = hh - 0.010 * ch - 0.006 * np.exp(-(e / 0.010) ** 2); c = mixc(c, rgb(134, 124, 108), ch * 0.7)
    sten = np.zeros((h, w), F32); t = word("400 KG", 38, "ExtraBold", 0.10); sten[int(h * 0.42):int(h * 0.42) + t.shape[0], (w - t.shape[1]) // 2:(w - t.shape[1]) // 2 + t.shape[1]] = t
    sten *= sstep(-0.45, 0.10, n1); c = mixc(c, rgb(54, 50, 47), sten * 0.8); c = mixc(c, dirt * 0.8, sstep(0.10, 0.0, (h - yy) / 500.0 + 0.04 * n1) * 0.6); put("block", c, hh * 500, r, None, cavity(hh * 500))
    x, y, w, h = A["concrete"]; hh, c, r = concrete(h, w, 500.0, 85, erode=0.5, tone=rgb(158, 152, 141)); put("concrete", c, hh * 500, r)
    # ---- crash pads: coated fabric over foam, printed, creased at the straps
    for name, sd in (("pad", 91), ("padside", 95)):
        x, y, w, h = A[name]; c = np.empty((h, w, 3), F32); c[:] = lerp(ORANGE, RED, 0.35); yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 3, 7, sd, 3, 0.45)
        if name == "pad":
            ec, ea = emblem(150, ((0, CREAM), (0.45, CREAM), (1, CREAM)), CREAM); paste(c, ea, 15, 24, ec); t = np.rot90(word("DUSKLINE", 23, "Black", 0.06)); paste(c, t, (w - t.shape[1]) / 2, 176, CREAM)
        else:
            for a, b, q in ((-1000, 0.10, INK), (0.13, 0.20, CREAM)):
                paste(c, slant(h, w, a * h if a > 0 else a, b * h, 0.0).T, 0, 0, q)
        c = c * (1 + 0.05 * n1)[..., None]; z = 3.2 * n1 + 0.10 * np.sin(xx * 1.4) * np.sin(yy * 1.4)
        for ys in (0.18 * h, 0.80 * h):
            z -= 5.0 * np.exp(-((yy - ys) / 14) ** 2); fold = np.abs(gn(h, w, 9, 2, sd + 3)); z += 2.6 * fold * np.exp(-((yy - ys) / 40) ** 2)
        e = np.minimum(xx, w - 1 - xx); z -= 1.5 * np.exp(-((e - 5) / 2.0) ** 2); c = mixc(c, dirt * 0.9, sstep(70, 0, h - yy + 20 * n1) * 0.55); scuff = sstep(0.15, 0.75, fbm(h, w, 5, 34, sd + 5, 4, 0.6)) * sstep(0.30, 0.95, yy / h); c = mixc(c, rgb(96, 70, 58), scuff * 0.30); c = mixc(c, lerp(CREAM, ORANGE, 0.55), sstep(0.10, 0.9, fbm(h, w, 3, 5, sd + 7, 4, 0.6)) * 0.16)
        put(name, c, z, 0.52 + 0.10 * n1 + 0.15 * scuff)
    # ---- clock: black polycarbonate, seven-segment digits, unlit segments just visible
    x, y, w, h = A["clock"]; c = np.empty((h, w, 3), F32); c[:] = rgb(33, 32, 33); z = np.zeros((h, w), F32); im = Image.new("L", (w * 3, h * 3), 0); lit = Image.new("L", (w * 3, h * 3), 0)
    da, db = ImageDraw.Draw(im), ImageDraw.Draw(lit)
    segs = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}
    CLOCK_TEXT = "03:07.4"; dx = 40
    for chn in CLOCK_TEXT:
        if chn in ":.":
            for q in ((60, 104) if chn == ":" else (132,)):
                for d in (da, db):
                    d.rectangle([(dx + 6) * 3, q * 3, (dx + 20) * 3, (q + 13) * 3], fill=255)
            dx += 34; continue
        dw, dh, t = 74, 118, 14; X0, Y0 = dx, 28
        P = {"a": (X0 + t, Y0, X0 + dw - t, Y0 + t), "g": (X0 + t, Y0 + dh / 2 - t / 2, X0 + dw - t, Y0 + dh / 2 + t / 2), "d": (X0 + t, Y0 + dh - t, X0 + dw - t, Y0 + dh),
             "f": (X0, Y0 + t * 0.7, X0 + t, Y0 + dh / 2 - 3), "b": (X0 + dw - t, Y0 + t * 0.7, X0 + dw, Y0 + dh / 2 - 3), "e": (X0, Y0 + dh / 2 + 3, X0 + t, Y0 + dh - t * 0.7), "c": (X0 + dw - t, Y0 + dh / 2 + 3, X0 + dw, Y0 + dh - t * 0.7)}
        for k_, b in P.items():
            da.rectangle([v_ * 3 for v_ in b], fill=255)
            if k_ in segs[chn]:
                db.rectangle([v_ * 3 for v_ in b], fill=255)
        dx += dw + 26
    alls, lits = (np.asarray(q.resize((w, h), Image.LANCZOS), F32) / 255 for q in (im, lit)); dots = 0.65 + 0.35 * (np.sin(np.arange(w) * 1.05)[None] * np.sin(np.arange(h) * 1.05)[:, None])
    c = mixc(c, rgb(52, 42, 38), alls * 0.7); c = mixc(c, rgb(238, 150, 46), lits * dots); edge = np.zeros((h, w), F32); edge[:8] = edge[-8:] = 1; edge[:, :8] = edge[:, -8:] = 1; c = mixc(c, rgb(58, 58, 60), edge)
    put("clock", c, 2.0 * edge, 0.30 + 0.25 * edge)
    # ---- timing mat, chequered vinyl, start line, rubber, sandbag, speaker, flags
    x, y, w, h = A["mat"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 16, 3, 101, 5, 0.6); stud = np.clip(np.sin(xx * 0.785) * np.sin(yy * 0.785), 0, 1); c = np.empty((h, w, 3), F32); c[:] = rgb(47, 50, 58); c *= (1 + 0.12 * n1)[..., None]
    n2 = fbm(h, w, 64, 14, 102, 4, 0.6); c = mixc(c, dirt * 0.8, sstep(-0.3, 1.0, 0.6 * n1 + 0.6 * n2) * 0.42); tp = (yy < 15) | (yy > h - 16); hz_ = (np.mod(xx + yy, 64) < 32); c = np.where(tp[..., None], np.where(hz_[..., None], YELLOW * 0.92, rgb(46, 43, 41)), c); put("mat", c, np.where(tp, 0.3 * n1, 1.6 * stud), 0.78 - 0.08 * n1)
    x, y, w, h = A["check"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); n1 = fbm(h, w, 7, 4, 105, 6, 0.6); ck = ((np.floor(yy / 32) + np.floor(xx / 32)) % 2)[..., None]; c = np.where(ck > 0, rgb(214, 208, 194), rgb(48, 45, 43)) * (1 + 0.06 * n1[..., None])
    c = mixc(c, dirt * 0.9, sstep(-0.1, 0.8, n1) * 0.40); c = mixc(c, rgb(72, 68, 64), sstep(0.35, 0.7, fbm(h, w, 3, 24, 107, 4, 0.6)) * 0.5); put("check", c, 0.5 * n1, 0.62 + 0.1 * n1)
    x, y, w, h = A["line"]; n1 = fbm(h, w, 14, 12, 109, 6, 0.66); c = np.empty((h, w, 3), F32); c[:] = rgb(214, 208, 194); c = mixc(c, rgb(150, 142, 130), sstep(-0.4, 0.8, fbm(h, w, 3, 3, 110, 4, 0.6)) * 0.35); c = mixc(c, rgb(92, 88, 82), sstep(0.30, 0.55, n1) * 0.7); put("line", c, 0.4 * n1, 0.65)
    x, y, w, h = A["rubber"]; n1 = fbm(h, w, 6, 6, 111, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(44, 42, 41); put("rubber", c * (1 + 0.1 * n1[..., None]), 0.5 * n1, 0.72)
    x, y, w, h = A["black"]; n1 = fbm(h, w, 6, 3, 113, 5, 0.6); c = np.empty((h, w, 3), F32); c[:] = rgb(40, 39, 40); put("black", c * (1 + 0.08 * n1[..., None]), 0.5 * n1, 0.55)
    x, y, w, h = A["white"]; c = np.empty((h, w, 3), F32); c[:] = rgb(208, 204, 192); put("white", c, 0, 0.5)
    x, y, w, h = A["sand"]; n1 = fbm(h, w, 6, 4, 115, 5, 0.6); wv = np.sin(np.arange(w) * 1.3)[None] * np.sin(np.arange(h) * 1.3)[:, None]; c = np.empty((h, w, 3), F32); c[:] = rgb(158, 142, 112); put("sand", c * (1 + 0.10 * n1 + 0.05 * wv)[..., None], 2.5 * n1 + 0.6 * wv, 0.9)
    x, y, w, h = A["speaker"]; yy, xx = np.mgrid[0:h, 0:w].astype(F32); c = np.empty((h, w, 3), F32); c[:] = rgb(43, 42, 43); gr = np.clip(np.sin(xx * 1.1) * np.sin(yy * 1.1), 0, 1); cone = np.exp(-((np.hypot(xx - w / 2, yy - h * 0.66) - 50) / 6) ** 2) + np.exp(-((np.hypot(xx - w / 2, yy - h * 0.24) - 22) / 5) ** 2)
    e = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)); ins = e > 9; c = np.where(ins[..., None], c * (0.86 + 0.25 * gr[..., None] + 0.12 * cone[..., None]), rgb(52, 50, 50)); put("speaker", c, np.where(ins, -2 + 0.8 * gr, 0), np.where(ins, 0.7, 0.5))
    for i, (a, b) in enumerate(((ORANGE, CREAM), (RED, YELLOW), (CREAM, RED), (YELLOW, INK))):
        x, y, w, h = A[f"flag{i}"]; c = np.empty((h, w, 3), F32); c[:] = a; n1 = fbm(h, w, 8, 5, 121 + i, 5, 0.6); X = np.arange(w)[None] / w; band = sstep(0.20, 0.205, X) * sstep(0.33, 0.325, X); c = mixc(c, b, np.repeat(band, h, 0))
        c = mixc(c, a * 0.7, np.repeat(sstep(0.055, 0.045, X), h, 0) * 0.6); put(f"flag{i}", c * (1 + 0.05 * n1[..., None]), 0.6 * n1, 0.75)
    return C, Z, R, M, O


@nb.njit(cache=True, fastmath=True)
def _cloth(P, V, pin, rest, dt, steps, sub, wx, wz, gust, seed, sx, sy):
    ny, nx, _ = P.shape; np.random.seed(seed); Q = P.copy()
    off = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)); stiff = (1.0, 1.0, 0.35, 0.35, 0.10, 0.10)
    for s in range(steps):
        g = 1.0 + gust * math.sin(s * 0.031) + 0.5 * gust * math.sin(s * 0.083 + 1.0); damp = 0.985 if s < steps * 0.6 else 0.93
        for j in range(ny):
            for i in range(nx):
                Q[j, i] = P[j, i]
                if pin[j, i]:
                    continue
                a = min(i + 1, nx - 1); b = max(i - 1, 0); c = min(j + 1, ny - 1); d = max(j - 1, 0)
                ux = P[j, a, 0] - P[j, b, 0]; uy = P[j, a, 1] - P[j, b, 1]; uz = P[j, a, 2] - P[j, b, 2]; vx = P[c, i, 0] - P[d, i, 0]; vy = P[c, i, 1] - P[d, i, 1]; vz = P[c, i, 2] - P[d, i, 2]
                nx_ = uy * vz - uz * vy; ny_ = uz * vx - ux * vz; nz_ = ux * vy - uy * vx; l = math.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_) + 1e-9; nx_ /= l; ny_ /= l; nz_ /= l
                turb = 1 + 0.35 * math.sin(i * sx * 2.1 + s * 0.021) * math.sin(j * sy * 3.3 + s * 0.013)
                f = (nx_ * wx + nz_ * wz) * g * turb
                V[j, i, 0] = (V[j, i, 0] + dt * f * nx_) * damp; V[j, i, 1] = (V[j, i, 1] + dt * (f * ny_ - 9.8)) * damp; V[j, i, 2] = (V[j, i, 2] + dt * f * nz_) * damp
                P[j, i, 0] += dt * V[j, i, 0]; P[j, i, 1] += dt * V[j, i, 1]; P[j, i, 2] += dt * V[j, i, 2]
        for it in range(sub):
            for k in range(6):
                dj, di = off[k]; L0 = math.sqrt((di * sx) ** 2 + (dj * sy) ** 2); st = stiff[k]
                for j in range(ny):
                    jj = j + dj
                    if jj < 0 or jj >= ny:
                        continue
                    for i in range(nx):
                        ii = i + di
                        if ii < 0 or ii >= nx:
                            continue
                        w1 = 0.0 if pin[j, i] else 1.0; w2 = 0.0 if pin[jj, ii] else 1.0
                        if w1 + w2 == 0:
                            continue
                        x = P[jj, ii, 0] - P[j, i, 0]; y = P[jj, ii, 1] - P[j, i, 1]; z = P[jj, ii, 2] - P[j, i, 2]; l = math.sqrt(x * x + y * y + z * z) + 1e-9
                        if k >= 4 and l > L0:                       # bending only pushes apart
                            continue
                        q = st * (l - L0) / l / (w1 + w2)
                        P[j, i, 0] += w1 * q * x; P[j, i, 1] += w1 * q * y; P[j, i, 2] += w1 * q * z; P[jj, ii, 0] -= w2 * q * x; P[jj, ii, 1] -= w2 * q * y; P[jj, ii, 2] -= w2 * q * z
        for j in range(ny):
            for i in range(nx):
                V[j, i] = (P[j, i] - Q[j, i]) / dt
    return P


def simulate(seed, nx=225, ny=29, slack=(1.0045, 1.007), wind=11.0):
    """Banner cloth, fine grid.  Pinned at its eyelets a little closer together than the fabric is long, pushed by wind."""
    r = rng(seed); sx, sy = BW * slack[0] / (nx - 1), BH * slack[1] / (ny - 1)
    x = np.linspace(0, BW, nx); y = np.linspace(0, BH, ny); P = np.zeros((ny, nx, 3)); P[..., 0] = x[None]; P[..., 1] = y[:, None]; P[..., 2] = 0.01 * r.normal(size=(ny, nx)); pin = np.zeros((ny, nx), np.bool_)
    for gx, gy, e in grommets():
        i, j = int(round(gx / BW * (nx - 1))), int(round(gy / BH * (ny - 1))); pin[j, i] = True; P[j, i, 0] += r.normal(0, 0.006); P[j, i, 1] += r.normal(0, 0.008) - (0.012 if e == "t" else 0); P[j, i, 2] = r.normal(0, 0.012)
    P[..., 2] = np.where(pin, P[..., 2], P[..., 2] + 0.05 * np.sin(np.pi * y / BH)[:, None])
    return _cloth(P, np.zeros_like(P), pin, None, 1 / 90, 800, 34, wind * 0.15, wind, 0.45, seed, sx, sy)


def stage_tex():
    t = time.time(); c, z, r, m, o = atlas(); log(f"atlas {time.time() - t:.1f}s")
    n = normals(z)
    for kind, seed, wind in (("start", 3, 13.0), ("finish", 8, -10.0)):
        t = time.time(); P = simulate(seed, wind=wind); np.save(f"{OUTA}/cloth_{kind}.npy", P); log(f"cloth {kind} {time.time() - t:.1f}s  z {P[..., 2].min():.3f}..{P[..., 2].max():.3f}")
        # folds finer than the render mesh go into the normal map: difference of the slopes of the fine and the decimated grid
        x, y, w, h = A[kind]; f = lambda a: ndi.zoom(a, (h / a.shape[0], w / a.shape[1]), order=3, mode="nearest", grid_mode=True)[::-1]
        zf = P[..., 2]; gx = np.gradient(zf, axis=1) / (BW / (zf.shape[1] - 1)); gy = np.gradient(zf, axis=0) / (BH / (zf.shape[0] - 1)); cs = zf[::2, ::4]                                                   # the render grid, see banner()
        cgx = ndi.zoom(np.gradient(cs, axis=1) / (BW / (cs.shape[1] - 1)), (zf.shape[0] / cs.shape[0], zf.shape[1] / cs.shape[1]), order=1); cgy = ndi.zoom(np.gradient(cs, axis=0) / (BH / (cs.shape[0] - 1)), (zf.shape[0] / cs.shape[0], zf.shape[1] / cs.shape[1]), order=1)
        dx, dy = f(np.clip(gx - cgx, -0.6, 0.6)), f(np.clip(gy - cgy, -0.6, 0.6)); q = n[y:y + h, x:x + w] + np.stack([-dx, -dy, dx * 0], -1); n[y:y + h, x:x + w] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    save_img(f"{OUTA}/arch_a.webp", np.clip(c, 0.12, 0.94), 92); save_normal(f"{OUTA}/arch_n.jpg", n, 86)
    orm = np.stack([o, np.clip(r, 0.25, 1) * np.ones_like(o), m], -1).reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3)); save_img(f"{OUTA}/arch_o.jpg", orm, 84)
    log({f: os.path.getsize(f"{OUTA}/{f}") // 1024 for f in sorted(os.listdir(OUTA)) if f.startswith("arch_")})


# =====================================================================================================================
#  geometry
# =====================================================================================================================
TRU, KIT, BAN, LED = 0, 1, 2, 3
LEGX, TZ, CH, RB = 5.90, 0.155, 0.025, 0.0105            # leg axis, half chord spacing, chord and brace radius
YL, YU = 5.72, 7.52                                       # axis heights of the two beams
DROP = 0.022                                              # the beams hang a little


def frame(t):
    t = np.asarray(t, float); t /= np.linalg.norm(t); a = np.array([0, 0, 1.0]) if abs(t[2]) < 0.8 else np.array([1.0, 0, 0]); b = np.cross(t, a); b /= np.linalg.norm(b); return t, np.cross(b, t), b


def tube(mb, p0, p1, r, n, name="chord", mat=KIT, k=0, off=0.0, r1=None, phase=0.0):
    """Straight round bar.  chord: u runs along the length at 512 px/m; brace: one of four strips from weld to weld."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); t, a, b = frame(p1 - p0); ln = np.linalg.norm(p1 - p0); an = np.arange(n) / n * 2 * np.pi + phase; r1 = r if r1 is None else r1
    x, y, w, h = A[name]; v = lambda j: 1 - (y + 2 + (h - 4) * j / n) / H
    if name == "chord":
        u = (off, off + ln * 512 / W)
    elif name == "brace":
        u = ((k * 512 + 2) / W, (k * 512 + 510) / W)
    else:
        u = ((x + 2) / W, (x + w - 2) / W)
    c = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b; mb.next()
    loft(mb, [p0 + c * r, p1 + c * r1], lambda i, j: (u[i], v(j)), mat, True)


def path_tube(mb, pts, r, n, name="black", mat=KIT):
    pts = np.asarray(pts, float); x, y, w, h = A[name]; rings = []; t = np.gradient(pts, axis=0); a = np.array([0.3, 0.1, 1.0]); s = perimeter(pts, False)
    for i in range(len(pts)):
        ti = t[i] / np.linalg.norm(t[i]); a = a - ti * np.dot(a, ti); a /= np.linalg.norm(a); b = np.cross(ti, a); an = np.arange(n) / n * 2 * np.pi; rings.append(pts[i] + r * (np.cos(an)[:, None] * a + np.sin(an)[:, None] * b))
    mb.next(); loft(mb, rings, lambda i, j: ((x + 3 + (w - 6) * (s[i] * 1.7 % 1.0) * 0 + (w - 6) * (i % 2)) / W, 1 - (y + 3 + (h - 6) * j / n) / H), mat, True)


def slab(mb, c, size, regs, mat=KIT, bevel=0.0, rot=None, ppm=None, skip=(), region=region):
    """Box with one atlas region per side (order +x -x +y -y +z -z, or one name for all), chamfered if bevel > 0.
    ppm: map in pixels per metre instead of stretching the whole region over the side."""
    s = np.asarray(size, float) / 2; regs = [regs] * 6 if isinstance(regs, str) else regs; M = np.eye(3) if rot is None else np.asarray(rot); c = np.asarray(c, float); mb.next()
    axes = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    V, F, T = [], [], []; corner = {}
    for fi, (n, u, v) in enumerate(axes):
        n, u, v = (np.array(q, float) for q in (n, u, v)); hu, hv, hn = abs(u @ s), abs(v @ s), abs(n @ s); u0, v0, u1, v1 = region(regs[fi], 2)
        if ppm:
            u1 = min(u1, u0 + 2 * hu * ppm / W); v0 = max(v0, v1 - 2 * hv * ppm / H)
        ids = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = n * hn + u * a * (hu - bevel) + v * b * (hv - bevel); ids.append(len(V)); V.append(c + M @ p)
            corner[(fi, a, b)] = (len(V) - 1, (u0 + (a + 1) / 2 * (u1 - u0), v0 + (b + 1) / 2 * (v1 - v0)), tuple(np.sign(np.round(n * hn + u * a * hu + v * b * hv, 9)).astype(int)))
        if fi not in skip:
            F.append(ids); T.append([corner[(fi, a, b)][1] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    if bevel > 0:
        by = {}
        for (fi, a, b), (i, t, sg) in corner.items():
            by.setdefault(sg, {})[fi] = (i, t)
        sgs = list(by)
        for p in range(8):
            for q in range(p + 1, 8):
                d = [i for i in range(3) if sgs[p][i] != sgs[q][i]]
                if len(d) != 1:
                    continue
                sh = [f for f in by[sgs[p]] if f in by[sgs[q]]]; f0, f1 = sh; e = 2.0 / W
                F.append([by[sgs[p]][f0][0], by[sgs[q]][f0][0], by[sgs[q]][f1][0], by[sgs[p]][f1][0]]); ta, tb = by[sgs[p]][f0][1], by[sgs[q]][f0][1]; du = np.array([tb[1] - ta[1], ta[0] - tb[0]]); du = du / (np.linalg.norm(du) + 1e-9) * e
                mid = np.array(corner[(f0, 1, 1)][1]) * 0.5 + np.array(corner[(f0, -1, -1)][1]) * 0.5; du = du if np.dot(mid - ta, du) > 0 else -du
                T.append([ta, tb, (tb[0] + du[0], tb[1] + du[1]), (ta[0] + du[0], ta[1] + du[1])])
            f = list(by[sgs[p]].values()); F.append([q[0] for q in f]); t0 = f[0][1]; T.append([t0, (t0[0] + 1 / W, t0[1]), (t0[0], t0[1] + 1 / H)])
    for f, t in zip(F, T):
        P = np.array(V)[f]
        if np.dot(newell(P), P.mean(0) - c) < 0:
            f.reverse(); t.reverse()
    mb.add(np.array(V), F, T, mat)


def truss(mb, R, p0, p1, bays, joints, up=(0, 1, 0), sides=5):
    """Square box truss between two points: four chords, a zigzag of braces on every side, sleeves and frames at the joints."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); t = (p1 - p0) / np.linalg.norm(p1 - p0); up = np.asarray(up, float); a = up - t * (up @ t); a /= np.linalg.norm(a); b = np.cross(t, a); L_ = np.linalg.norm(p1 - p0)
    cs = [a * i * TZ + b * j * TZ for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]; st = [0] + joints + [L_]
    for c in cs:
        for s0, s1 in zip(st[:-1], st[1:]):
            tube(mb, p0 + c + t * s0, p0 + c + t * s1, CH, 8, off=R.random())
    d = L_ / bays
    for f in range(4):
        c0, c1 = cs[f], cs[(f + 1) % 4]; ph = f % 2
        for k in range(bays):
            q0, q1 = (c0, c1) if (k + ph) % 2 == 0 else (c1, c0); tube(mb, p0 + q0 + t * (d * k + 0.03), p0 + q1 + t * (d * (k + 1) - 0.03), RB, sides, "brace", k=int(R.integers(0, 4)), phase=R.random())
    for s_ in joints:
        for c in cs:
            m = p0 + c + t * s_; tube(mb, m - t * 0.062, m, CH * 1.05, 6, "alu", r1=CH * 1.55); tube(mb, m, m + t * 0.062, CH * 1.55, 6, "alu", r1=CH * 1.05)
        for e in (-0.075, 0.075):
            for f in range(4):
                tube(mb, p0 + cs[f] + t * (s_ + e), p0 + cs[(f + 1) % 4] + t * (s_ + e), RB * 1.25, 4, "brace", k=int(R.integers(0, 4)))


def corner_block(mb, R, c):
    """Welded cube where a leg meets a beam."""
    c = np.asarray(c, float); e = TZ
    for i in (-1, 1):
        for j in (-1, 1):
            tube(mb, c + (-e - 0.06, i * e, j * e), c + (e + 0.06, i * e, j * e), CH * 1.06, 8, "alu"); tube(mb, c + (i * e, -e - 0.06, j * e), c + (i * e, e + 0.06, j * e), CH * 1.06, 8, "alu"); tube(mb, c + (i * e, j * e, -e), c + (i * e, j * e, e), CH * 1.06, 8, "alu")
    for f in (-1, 1):
        slab(mb, c + (0, 0, f * e), (2 * e, 0.05, 0.010), "alu"); slab(mb, c + (0, 0, f * e), (0.05, 2 * e, 0.016), "alu")


def banner(mb, kind):
    P = np.load(f"{OUTA}/cloth_{kind}.npy")[::2, ::4]; ny, nx, _ = P.shape; V = P.reshape(-1, 3) + (-BW / 2, BY0, TZ); x, y, w, h = A[kind]
    gx, gy = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); u = gx.ravel(); v = 1 - (y + 0.7 + (h - 1.4) * (1 - gy.ravel())) / H; F = cut([[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i] for j in range(ny - 1) for i in range(nx - 1)])
    du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0); N = np.cross(du, dv); N = (N / np.linalg.norm(N, axis=-1, keepdims=True)).reshape(-1, 3) * 0.002      # two skins, 4 mm apart
    U = 0.0004 + u * 0.9992; mb.next(); mb.add(V + N, F, np.stack([U, v], 1), BAN)                                    # front, faces +z
    mb.next(); mb.add(V - N, [f[::-1] for f in F], np.stack([1 - U, v], 1), BAN)                                          # back prints the right way round too


def zip_tie(mb, R, g, c, axis):
    """Loop from an eyelet g around the chord centre c; axis = chord direction."""
    g, c, axis = (np.asarray(q, float) for q in (g, c, axis)); d = c - g; ln = np.linalg.norm(d); e = d / ln; n = np.cross(axis, e); m = g + d * 0.5 + e * CH * 0.5; ra, rb = ln / 2 + CH * 0.62, CH * 1.16; k = 7; an = np.arange(k) / k * 2 * np.pi + 0.3; w = 0.0045
    ring = m + np.cos(an)[:, None] * e * ra + np.sin(an)[:, None] * n * rb; skew = axis * R.normal(0, 0.006); u0, v0, u1, v1 = region("rubber", 4); mb.next()
    loft(mb, [ring - axis * w - skew * np.cos(an)[:, None], ring + axis * w + skew * np.cos(an)[:, None]], lambda i, j: (u0 + (u1 - u0) * j / k, v0 + (v1 - v0) * i * 0.1), KIT, True)
    p = ring[1]; q = p + n * (0.045 + 0.03 * R.random()) + e * R.normal(0, 0.015) + axis * R.normal(0, 0.012); V = np.array([p - axis * w * 0.7, p + axis * w * 0.7, q + axis * w * 0.7, q - axis * w * 0.7]); t = [(u0, v0), (u0, v0 + 0.01), (u1, v0 + 0.01), (u1, v0)]
    mb.next(); mb.add(V, [[0, 1, 2, 3]], [t], KIT); mb.next(); mb.add(V, [[3, 2, 1, 0]], [t[::-1]], KIT)


def flag(mb, R, base, top, k, yaw, size=(1.0, 0.56)):
    """Pennant on a glass-fibre pole, with a travelling wave that grows towards the fly."""
    base = np.asarray(base, float); y1 = top; tube(mb, base, (base[0], y1, base[2]), 0.012, 5, "white", r1=0.007); nx, ny = 9, 4; ph = R.random() * 6; d = np.array([math.cos(yaw), 0, math.sin(yaw)]); s = np.array([-d[2], 0, d[0]]); V, U = [], []; u0, v0, u1, v1 = region(f"flag{k}", 3)
    for j in range(ny):
        for i in range(nx):
            f = i / (nx - 1); hh = size[1] * (1 - 0.72 * f); q = (j / (ny - 1) - 0.5) * hh; a = 0.115 * f ** 0.8; wv = a * math.sin(ph + f * 7.2 - q * 2.0) + 0.3 * a * math.sin(ph * 2 + f * 13 + q * 5)
            V.append(np.array([base[0], y1 - 0.03 - size[1] / 2 + q - 0.10 * f * f - 0.03 * f * math.sin(ph + f * 5), base[2]]) + d * (size[0] * f * 0.97) + s * wv); U.append((u0 + (u1 - u0) * f, v0 + (v1 - v0) * (0.5 + (j / (ny - 1) - 0.5) * (1 - 0.72 * f))))
    F = cut([[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i] for j in range(ny - 1) for i in range(nx - 1)]); s = s * 0.0015; mb.next(); mb.add(np.array(V) + s, F, np.array(U), BAN); mb.next(); mb.add(np.array(V) - s, [f[::-1] for f in F], np.array(U), BAN)


def pad(mb, R, x):
    """Foam crash pad buckled round the foot of a leg."""
    s, r = 0.345, 0.11; ys = [-0.16, 0.10, 0.17, 0.24, 0.75, 1.34, 1.41, 1.48, 1.78, 1.86]; bul = [0.0, 0.012, -0.022, 0.012, 0.022, 0.012, -0.022, 0.012, 0.010, -0.035]; an = np.radians([0, 45, 90]); ring = []
    for q, (cx, cz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for a in an:
            t = a + q * math.pi / 2; ring.append((cx * (s - r) + r * math.cos(t), cz * (s - r) + r * math.sin(t)))
    ring = np.array(ring); rings = []
    for y, b in zip(ys, bul):
        k = 1 + b / s; rings.append(np.stack([x + ring[:, 0] * k + R.normal(0, 0.0025, 12), np.full(12, y) + R.normal(0, 0.003, 12), ring[:, 1] * k + R.normal(0, 0.0025, 12)], 1))
    # panels run from the middle of one rounded corner to the next: +z, -x, -z, +x
    for q, name in enumerate(("pad", "padside", "pad", "padside")):
        idx = [(1 + 3 * q + i) % 12 for i in range(4)]; u0, v0, u1, v1 = region(name, 2); us = [0, 0.10, 0.90, 1.0]; flipu = q in (0, 2)
        mb.next() if q == 0 else None
        loft(mb, [rg[idx] for rg in rings], lambda i, j: (u1 - (u1 - u0) * us[j] if flipu or True else u0, v0 + (v1 - v0) * (ys[i] - ys[0]) / (ys[-1] - ys[0])), KIT, False, face=((0, 0, 1), (-1, 0, 0), (0, 0, -1), (1, 0, 0))[q])
    u0, v0, u1, v1 = region("padside", 6); top = rings[-1]; mb.add(np.vstack([top, [top.mean(0) + (0, 0.015, 0)]]), [[(i + 1) % 12, i, 12] for i in range(12)], np.vstack([np.stack([u0 + (u1 - u0) * (ring[:, 0] / s * 0.5 + 0.5), v0 + 0.1 + 0.06 * (ring[:, 1] / s)], 1), [((u0 + u1) / 2, v0 + 0.1)]]), KIT)


GY = -0.10                                                # the shoulder where the bases stand lies this much below the road (5 % fall)


def base(mb, R, sg):
    """Steel sledge on levelling jacks with two strapped concrete blocks.  Stands on the shoulder; the jacks reach 0.4 m deeper for uneven verges."""
    x = sg * LEGX; st = "steel"
    for z in (-0.62, 0.62):
        slab(mb, (sg * 6.28, GY + 0.045, z), (1.50, 0.09, 0.09), st)
    for xx in (5.60, 6.05, 6.97):
        slab(mb, (sg * xx, GY + 0.05, 0), (0.09, 0.10, 2.30 if xx < 6 else 1.7), st)
    slab(mb, (x, GY + 0.105, 0), (0.62, 0.014, 0.62), st)
    for xx, z in ((5.60, 1.08), (5.60, -1.08), (6.97, 0.78), (6.97, -0.78)):
        tube(mb, (sg * xx, GY - 0.42, z), (sg * xx, GY + 0.20, z), 0.019, 6, "alu"); slab(mb, (sg * xx, GY + 0.215, z), (0.15, 0.012, 0.022), st); slab(mb, (sg * xx, GY - 0.44, z), (0.30, 0.055, 0.30), "sand")
    for z in (-0.36, 0.34):
        yaw = R.normal(0, 0.03); M = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]); slab(mb, (sg * 6.66, GY + 0.39, z), (0.62, 0.60, 0.62), ["block", "block", "concrete", "concrete", "block", "block"], bevel=0.018, rot=M)
        sx, sy, sz = 0.318, 0.608, 0.02; x0 = sg * 6.66; P = [(x0 - sx, GY + 0.09), (x0 - sx - 0.003, GY + 0.09 + sy - 0.02), (x0 - sx + 0.02, GY + 0.09 + sy + 0.004), (x0 + sx - 0.02, GY + 0.09 + sy + 0.004), (x0 + sx + 0.003, GY + 0.09 + sy - 0.02), (x0 + sx, GY + 0.09)]; s_ = perimeter(np.array(P), False); zz = z + 0.09 * (1 if z > 0 else -1); u0, v0, u1, v1 = region("strap", 1)
        mb.next(); loft(mb, [np.array([(a, b, zz - 0.024), (a, b, zz + 0.024)]) for a, b in P], lambda i, j: (s_[i] * 0.5, v0 + (v1 - v0) * j), KIT, False, face=(-sg if P[0][0] * sg > 0 and sg < 0 else -1, 0, 0) if sg > 0 else (-1, 0, 0))
        slab(mb, (x0 - sg * (sx + 0.022), GY + 0.36, zz), (0.035, 0.13, 0.065), "steel")
    for z in (-1, 1):                                                   # raking braces
        tube(mb, (sg * 6.05, 2.75, z * 0.13), (sg * 6.05, GY + 0.10, z * 0.80), 0.021, 7, "chord", off=R.random()); slab(mb, (sg * 6.05, 2.76, z * 0.155), (0.07, 0.10, 0.07), "alu")
    tube(mb, (sg * 6.06, 2.10, 0), (sg * 6.97, GY + 0.10, 0), 0.021, 7, "chord", off=R.random())


def mats(mb, R, kind):
    """Things laid on the asphalt, y = 0 is its surface.  They follow a sloping road only if the gantry is placed in the full road frame."""
    def strip(z0, z1, name, n, y=0.007, edge=0.05, w=4.28):
        u0, v0, u1, v1 = region(name, 1); xs = np.linspace(-w, w, n + 1)
        for k in range(n):
            a, b = xs[k], xs[k + 1]; q = (u0, u1) if k % 2 == 0 or name == "check" else (u1, u0); dv = (v1 - v0) * edge / (z1 - z0); mb.next()
            V = [(a, -0.035, z1 + 0.012), (b, -0.035, z1 + 0.012), (a, y, z1 - edge * 0.4), (b, y, z1 - edge * 0.4), (a, y, z0 + edge * 0.4), (b, y, z0 + edge * 0.4), (a, -0.035, z0 - 0.012), (b, -0.035, z0 - 0.012)]; vv = [v0, v0 + dv * 0.4, v1 - dv * 0.4, v1]
            mb.add(np.array(V), [[0, 1, 3, 2], [2, 3, 5, 4], [4, 5, 7, 6]], [[(q[0], vv[i]), (q[1], vv[i]), (q[1], vv[i + 1]), (q[0], vv[i + 1])] for i in range(3)], KIT)
    if kind == "finish":
        strip(-0.54, 0.54, "check", 4, 0.005, 0.02)
        for z in (-0.80, 0.80):
            strip(z - 0.20, z + 0.20, "mat", 3, 0.014)
        path_tube(mb, [(4.24, 0.010, 0.80), (4.55, 0.002, 0.74), (5.05, -0.022, 0.86), (5.45, -0.042, 0.98), (5.95, -0.062, 1.30), (6.34, -0.05, 1.10)], 0.008, 4); path_tube(mb, [(4.24, 0.010, -0.80), (4.60, 0.002, -0.72), (4.95, -0.018, -0.30), (5.12, -0.026, 0.40), (5.40, -0.040, 0.90), (5.90, -0.060, 1.26), (6.34, -0.05, 1.02)], 0.008, 4)
        slab(mb, (6.52, GY + 0.12, 1.02), (0.42, 0.26, 0.30), "black", bevel=0.02); slab(mb, (6.52, GY + 0.262, 1.02), (0.16, 0.02, 0.03), "steel")
    else:
        strip(-0.17, 0.17, "line", 10, 0.005, 0.01, 3.86)


def clock(mb, R):
    y = 8.10
    for x in (-0.72, 0.72):
        for z in (-1, 1):
            tube(mb, (x, YU + TZ, z * TZ), (x, y - 0.30, z * 0.05), 0.014, 5, "alu")
    slab(mb, (0, y, 0), (2.30, 0.62, 0.17), ["black", "black", "black", "black", "clock", "clock"], bevel=0.012); slab(mb, (0, y + 0.325, 0), (2.36, 0.012, 0.36), "alu")
    # lit segments sit 2 mm proud in the emissive material, cut from the same print
    x0, y0, w, h = A["clock"]; segs = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}; dx = 40
    def quad(a, b, c, d):
        for s in (1, -1):
            X = lambda px: ((px - w / 2) / w * 2.28) * s; Y = lambda py: y - (py - h / 2) / h * 0.60; V = np.array([(X(a), Y(d), s * 0.0875), (X(c), Y(d), s * 0.0875), (X(c), Y(b), s * 0.0875), (X(a), Y(b), s * 0.0875)]); t = [((x0 + q) / W, 1 - (y0 + r) / H) for q, r in ((a, d), (c, d), (c, b), (a, b))]
            mb.next(); mb.add(V, [[0, 1, 2, 3]], [t], LED)
    for ch in "03:07.4":
        if ch in ":.":
            for q in ((60, 104) if ch == ":" else (132,)):
                quad(dx + 6, q, dx + 20, q + 13)
            dx += 34; continue
        dw, dh, t = 74, 118, 14; Y0 = 28; P = {"a": (dx + t, Y0, dx + dw - t, Y0 + t), "g": (dx + t, Y0 + dh / 2 - t / 2, dx + dw - t, Y0 + dh / 2 + t / 2), "d": (dx + t, Y0 + dh - t, dx + dw - t, Y0 + dh), "f": (dx, Y0 + t * 0.7, dx + t, Y0 + dh / 2 - 3), "b": (dx + dw - t, Y0 + t * 0.7, dx + dw, Y0 + dh / 2 - 3), "e": (dx, Y0 + dh / 2 + 3, dx + t, Y0 + dh - t * 0.7), "c": (dx + dw - t, Y0 + dh / 2 + 3, dx + dw, Y0 + dh - t * 0.7)}
        for k_ in segs[ch]:
            quad(*P[k_])
        dx += dw + 26


def gantry(kind):
    R = rng(21); mb = MB()
    for sg in (-1, 1):
        truss(mb, R, (sg * LEGX, GY + 0.12, 0), (sg * LEGX, YL - 0.22, 0), 12, [2.62 - GY], up=(0, 0, 1)); corner_block(mb, R, (sg * LEGX, YL, 0)); truss(mb, R, (sg * LEGX, YL + 0.22, 0), (sg * LEGX, YU - 0.22, 0), 3, [], up=(0, 0, 1)); corner_block(mb, R, (sg * LEGX, YU, 0)); base(mb, R, sg); pad(mb, R, sg * LEGX)
    for y in (YL, YU):
        truss(mb, R, (-LEGX + 0.22, y, 0), (LEGX - 0.22, y, 0), 25, [2.27, 4.54, 6.82, 9.09], sides=4)
    for gx, gy, e in grommets():
        g = (gx - BW / 2, BY0 + gy, TZ + 0.004); c = {"t": (g[0], YU - TZ, TZ), "b": (g[0], YL + TZ, TZ), "l": (-LEGX + TZ, g[1], TZ), "r": (LEGX - TZ, g[1], TZ)}[e]; zip_tie(mb, R, g, c, (1, 0, 0) if e in "tb" else (0, 1, 0))
    mb.m = [TRU] * len(mb.m); n0 = mb.ntris(); R = rng(22 if kind == "start" else 23)
    banner(mb, kind); n1 = mb.ntris(); fx = [-5.9, -2.95, 0, 2.95, 5.9] if kind == "start" else [-5.9, -4.0, 4.0, 5.9]
    for i, x in enumerate(fx):
        flag(mb, R, (x, YU + 0.05, 0), 9.05 + 0.05 * R.random() + (0.25 if kind == "start" and x == 0 else 0), (i + (0 if kind == "start" else 1)) % 4, -0.55 + R.normal(0, 0.10))
    for sg in (-1, 1):                                                  # loudspeakers look down at the crowd
        a = 0.30; M = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); x = sg * 2.0 if kind == "finish" else sg * 4.45
        slab(mb, (x, 8.03, 0.06), (0.37, 0.56, 0.34), ["black", "black", "black", "black", "speaker", "black"], bevel=0.014, rot=M); tube(mb, (x, YU + 0.1, 0), (x, 7.86, 0.02), 0.02, 6, "alu")
    path_tube(mb, [(-1.9 if kind == "finish" else -4.4, 7.80, -0.10), (-4.6, 7.71, -0.17), (-5.4, 7.69, -0.175), (-5.98, 7.62, -0.19), (-6.07, 7.3, -0.19), (-6.075, 6.2, -0.19), (-6.085, 5.0, -0.185), (-6.07, 3.6, -0.19), (-6.09, 2.2, -0.19), (-6.08, 1.95, -0.21), (-6.33, 1.7, -0.36), (-6.45, 0.9, -0.72), (-6.6, 0.05, -0.95), (-7.0, -0.06, -1.05)], 0.010, 4)
    if kind == "finish":
        clock(mb, R)
    mats(mb, R, kind); v = np.concatenate(mb.v); hang = (v[:, 1] > 5.4) * np.clip(1 - (v[:, 0] / LEGX) ** 2, 0, 1) * DROP; v[:, 1] -= hang; mb.v = [v]
    mb.tag = [np.concatenate(mb.tag)]; mb.p = [np.concatenate(mb.p)]; log(f"{kind}: shared truss and bases {n0}, banner {n1 - n0}, total {mb.ntris()}")
    return mb


def sway_colors(o):
    """COLOR_0 = (0, sway, 1, 0): how far wind may push a vertex.  Banner 0 at the ties .. 0.55 mid cloth, pennants 0 at the pole .. 1 at the fly."""
    me = o.data; v = verts_of(o); v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1); w = np.zeros(len(v), F32); ban = [i for i, m in enumerate(me.materials) if m.name == "arch_banner"][0]
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt); mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi); li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li); is_ban = np.zeros(len(v), bool); is_ban[li[np.repeat(mi, lt) == ban]] = True
    cl = is_ban & (v[:, 1] < 7.6); X, Y = np.clip((v[:, 0] + BW / 2) / BW, 0, 1), np.clip((v[:, 1] - BY0) / BH, 0, 1); w[cl] = (0.55 * np.sin(np.pi * Y) ** 1.2 * np.minimum(1, 12 * np.minimum(X, 1 - X)))[cl]
    poles = np.array([-5.9, -4.0, -2.95, 0, 2.95, 4.0, 5.9]); fl = is_ban & ~cl; w[fl] = np.clip(np.hypot(v[fl, 0] - np.array([poles[poles <= x + 0.03].max() for x in v[fl, 0]]), v[fl, 2]) / 0.95, 0, 1)
    set_colors_from_vertex(me, np.stack([w * 0, w, w * 0 + 1, w * 0], 1))


def dedupe(path):
    """Both gantries carry the same truss: identical buffer views are stored once."""
    import struct, json as js
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = js.loads(b[20:20 + n]); o = 20 + n; blob = b[o + 8:o + 8 + struct.unpack("<I", b[o:o + 4])[0]]; seen, to, views, out = {}, {}, [], bytearray()
    for i, v in enumerate(g["bufferViews"]):
        s = v.get("byteOffset", 0); d = blob[s:s + v["byteLength"]]; k = (d, v.get("byteStride"), v.get("target"))
        if k not in seen:
            out += b"\0" * (-len(out) % 4); seen[k] = len(views); views.append({**v, "byteOffset": len(out)}); out += d
        to[i] = seen[k]
    for q in g["accessors"] + g.get("images", []):
        if "bufferView" in q:
            q["bufferView"] = to[q["bufferView"]]
    out += b"\0" * (-len(out) % 4); g["bufferViews"] = views; g["buffers"] = [{"byteLength": len(out)}]; j = js.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    open(path, "wb").write(b"glTF" + struct.pack("<II", 2, 12 + 8 + len(j) + 8 + len(out)) + struct.pack("<I", len(j)) + b"JSON" + j + struct.pack("<I", len(out)) + b"BIN\0" + bytes(out)); log(f"{len(to) - len(views)} shared views, {len(b) / 1e6:.2f} -> {os.path.getsize(path) / 1e6:.2f} MB")


def stage_build():
    reset(); f = (f"{OUTA}/arch_a.webp", f"{OUTA}/arch_n.jpg", f"{OUTA}/arch_o.jpg")
    mats_ = [material("arch_truss", *f), material("arch_kit", *f), material("arch_banner", *f, shader="cloth", extra={"dk_flutter": 0}), material("arch_led", *f, emission=(1.0, 0.42, 0.06))]
    next(n for n in mats_[3].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = 8.0
    objs = []
    for kind in ("start", "finish"):
        o = gantry(kind).to_object(f"arch_{kind}_LOD0", mats_ if kind == "finish" else mats_[:3], crease=80); sway_colors(o); objs.append(o); log(o.name, tris(o), "tris", len(o.data.vertices), "welded verts")
    dedupe(export_glb("arch.glb", objs)); save_blend("arch.blend")


ARCH_VIEWS = {"start": ((-1.6, 1.35, 15.5), (0, 4.0, 0), 28), "back": ((1.7, 1.35, -13), (0, 3.9, 0), 28), "leg": ((-3.2, 1.45, 4.2), (-6.1, 0.95, 0), 34), "beam": ((-2.8, 4.2, 4.6), (-4.6, 6.55, 0), 34),
              "finish": ((-1.4, 1.35, 16), (0, 4.2, 0), 27), "mat": ((-1.5, 1.35, 4.6), (1.2, 0.0, -0.4), 30)}


def stage_shot(views, engine="CYCLES", res=tuple(map(int, os.environ.get("RES", "720x405").split("x")))):
    for v in views:
        which = "finish" if v in ("finish", "mat") else "start"; reset(); load_glb(os.path.join(MODELS, "arch.glb"), lambda n: which in n); ignore_vertex_colour(); light(sun_az=float(os.environ.get("SUN", "-58")), ground=False)
        asphalt = material("dk_asphalt", color=(0.105, 0.10, 0.094), rough=0.6); straw = material("dk_straw", color=(0.30, 0.22, 0.12), rough=0.95)
        for x0, x1, y, m in ((-3.9, 3.9, 0.0, asphalt), (-60, -3.9, -0.02, straw), (3.9, 60, -0.02, straw)):
            o = mesh_from_arrays("g", [(x0, 80, y), (x1, 80, y), (x1, -80, y), (x0, -80, y)], [[3, 2, 1, 0]], smooth=False); set_material(o, m)
            if o.data.polygons[0].normal.z < 0:
                o.data.flip_normals()
        c, l, f = ARCH_VIEWS[v]; shot(f"{WORK}/arch_{v}{'_wb' if engine != 'CYCLES' else ''}.png", c, l, f, res, engine=engine)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("tex", "all"):
        stage_tex()
    if cmd in ("build", "all"):
        stage_build()
    if cmd == "shot":
        stage_shot(sys.argv[2:] or list(ARCH_VIEWS))
    if cmd == "shape":
        stage_shot(sys.argv[2:] or list(ARCH_VIEWS), "BLENDER_WORKBENCH")
