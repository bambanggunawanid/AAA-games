"""Paints of event.py: one function per kind of surface, working in metres on a show_kit.Ctx."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from show_kit import *
from arch import emblem, word, CREAM, INK, ORANGE, RED, YELLOW

TEAL, NAVY, PAPER, SKY = rgb(58, 138, 136), rgb(44, 66, 92), rgb(232, 224, 204), rgb(150, 186, 190)
WOOD, GALV, GREY, LEATHER, TAN, RUSTY = rgb(158, 138, 110), rgb(156, 158, 158), rgb(66, 66, 69), rgb(112, 70, 45), rgb(182, 140, 88), rgb(120, 78, 50)
_pics = {}


def text(s, weight="Black", track=.05, italic=False):
    key = (s, weight, track, italic)
    if key not in _pics: a = word(s, 150, weight, track, italic); j, i = np.nonzero(a > .3); _pics[key] = a[j.min():j.max() + 1, i.min():i.max() + 1]
    return _pics[key]


def decal(x, cov, a, b, w, col, k=1.0):
    """cov (H, W) lies with its middle at a = b = 0, w metres wide; a, b: metres to the right and up.  col: one colour or a picture."""
    H, W = cov.shape; f = W / w; q = max(0.0, .42 * f / x.ppm); g = cov if q < .6 else ndi.gaussian_filter(np.pad(cov, 8), q)[8:-8, 8:-8]; m = X.sample_image(np.pad(g, 2), a * f + W / 2 + 1.5, H / 2 - b * f + 1.5) * k; c = np.asarray(col, F32); x.mix(c if c.ndim == 1 else X.sample_image(c, a * f + W / 2 - .5, H / 2 - b * f - .5), m); return m


def fit(s, w, h, **q): c = text(s, **q); return min(w, h * c.shape[1] / c.shape[0])
def sun(x, a, b, w, ink=INK, k=1.0, mono=None):
    key = ("sun", tuple(np.round(ink, 3)), mono is None)
    if key not in _pics: _pics[key] = emblem(300, road=ink) if mono is None else emblem(300, ((0, YELLOW), (.45, YELLOW), (1, YELLOW)), ink)
    c, m = _pics[key]; return decal(x, m, a, b, w, c if mono is None else mono, k)
def print_wear(x, m, base, k=.35): c = sstep(.45, .62, x.noise(.02, 81, 3)); x.mix(base, k * c * m)


# ===================================================================================================================== cloth
def nylon(x, col, seed=0): x.col[:] = col if np.ndim(col) == 3 else np.asarray(col, F32); x.r[:] = .62


def envelope(x, pic):
    """pic(gore number, place in the gore 0..1, metres up the cloth, u, v) -> colour.  Adds what every envelope has: tapes, seams, puckers, wear."""
    G = x.u * 12; gi = np.clip(np.floor(G), 0, 11).astype(int); gf = G - gi; t = x.v * x.T; pan = np.floor(t / 1.18); r = np.interp(x.v, np.linspace(0, 1, 40), np.interp(np.linspace(0, 120, 40), np.arange(121), _env()[:, 0])); gw = r * TAU / 24
    nylon(x, pic(gi, gf, t, x.u, x.v)); g = np.random.default_rng(x.seed + 3); tone = g.uniform(-1, 1, (12, 30)).astype(F32)[gi, np.clip(pan, 0, 29).astype(int)]; x.col *= (1 + .035 * tone)[..., None]; d = np.minimum(gf, 1 - gf) * gw; dh = np.abs((t / 1.18) % 1 - .5); dh = (.5 - dh) * 1.18
    tape = sstep(.075, .045, d); x.mix(x.col * .72 + .06, .85 * tape); x.h += .030 * tape; seam = sstep(.045, .02, dh); x.mix(x.col * .80, .6 * seam); x.h -= .02 * seam
    x.h += .055 * np.clip(d / .5, 0, 1) ** .6 * sstep(0, .25, gw); puck = np.sin(t * TAU / .42 + 3 * x.noise(1.4, 5)) * np.exp(-d / .22); x.h += .022 * puck; x.col *= (1 + .035 * puck * np.exp(-d / .15))[..., None]; x.h += .05 * x.noise(1.5, 7, 3) + .012 * x.noise(.4, 8, 2)
    up = sstep(.72, 1, x.v); x.col[:] = mixc(x.col, x.col * .9 + .09, .35 * up); vent = sstep(.05, .02, np.abs(t - x.T + 2.6)); x.mix(INK, .6 * vent); soot = sstep(1.6, 0, t + .35 * x.noise(.6, 9)); x.mix(rgb(70, 60, 54), .55 * soot); x.r += .06 * x.noise(.5, 10) + .08 * tape


_ENV = []
def _env():
    if not _ENV: import event; _ENV.append(event.ENV)
    return _ENV[0]


def tab(cols, i): return np.array(cols, F32)[i]


def p_env_a(x):
    """Stripes that wind round the envelope, one gore and one panel at a time."""
    P = [RED, RED, ORANGE, YELLOW, CREAM, NAVY]
    def pic(gi, gf, t, u, v): j = np.floor(t / 1.18).astype(int); c = tab(P, (gi + j // 1) % 6); c = np.where((t < 2.36)[..., None], NAVY, c); return np.where((t > x.T - 2.6)[..., None], RED, c)
    envelope(x, pic)


def p_env_b(x):
    """Chevrons: a zigzag from gore to gore."""
    P = [TEAL, CREAM, NAVY, NAVY, ORANGE, CREAM, TEAL, TEAL, CREAM, RED, NAVY]
    def pic(gi, gf, t, u, v): z = np.where(gi % 2 == 0, gf, 1 - gf); q = t + 1.9 * z; c = tab(P, np.floor(q / 1.62).astype(int) % 11); c = np.where((t < 1.6)[..., None], NAVY, c); return np.where((t > x.T - 2.6)[..., None], ORANGE, c)
    envelope(x, pic)


def p_env_c(x):
    """A setting sun over the waves, on both sides."""
    def pic(gi, gf, t, u, v):
        r = np.interp(v, np.linspace(0, 1, 121), _env()[:, 0]); a = (u - .5) * np.pi * np.maximum(r, 1.0); y0 = 10.4; b = t - y0; R = np.hypot(a, b); th = np.arctan2(b, a); wedge = np.floor(th / (np.pi / 14)).astype(int) % 2; k = np.clip(b / 13, 0, 1)[..., None]
        s1 = lerp(lerp(rgb(236, 196, 120), ORANGE, np.clip(k * 2, 0, 1)), RED, np.clip(k * 2 - 1, 0, 1)); s2 = lerp(lerp(rgb(238, 214, 158), rgb(230, 146, 72), np.clip(k * 2, 0, 1)), rgb(184, 66, 46), np.clip(k * 2 - 1, 0, 1)); c = np.where((wedge == 0)[..., None], s1, s2)
        S = 4.7; q = b / S; sc = lerp(rgb(238, 214, 120), lerp(YELLOW, ORANGE, .5), np.clip(1 - q, 0, 1)[..., None]); cut = (np.abs(q - .16) < .035) | (np.abs(q - .33) < .028) | (np.abs(q - .49) < .02); c = np.where(((R < S) & ~cut)[..., None], sc, c); c = np.where(((R > S + .28) & (R < S + .62))[..., None], CREAM, c)
        for i, (h, n, am, col) in enumerate(((10.4, 6, .55, rgb(108, 172, 162)), (8.7, 5, .75, TEAL), (6.6, 6, .85, rgb(46, 104, 118)), (4.3, 4, .7, NAVY), (2.3, 6, .4, rgb(36, 50, 74)))):
            ph = u * n * TAU + i * 1.9; w = h + am * (np.sin(ph + .55 * np.sin(ph)) * .7 + .3 * np.cos(2 * ph)); c = np.where((t < w)[..., None], CREAM, c); c = np.where((t < w - .34)[..., None], np.asarray(col), c)
            f = np.abs(t - w + .95 + .25 * np.sin(ph * 2)) < .10; c = np.where((f & (np.sin(ph) > -.2))[..., None], lerp(np.asarray(col), CREAM, .45), c)
        return c
    envelope(x, pic)


def p_env_d(x):
    """Patchwork: every field another cloth."""
    P = [RED, ORANGE, YELLOW, CREAM, TEAL, NAVY, SKY, rgb(196, 120, 96), rgb(120, 146, 92)]; g = np.random.default_rng(12)
    def pic(gi, gf, t, u, v):
        S = 1.77; j = np.clip(np.floor(t / S).astype(int), 0, 15); f = t / S - j; n = len(P); a = g.integers(0, n, (12, 16)); 
        for i in range(12):
            for q in range(16):
                while (i and a[i, q] == a[i - 1, q]) or (q and a[i, q] == a[i, q - 1]): a[i, q] = g.integers(0, n)
        b = (a + g.integers(1, n, (12, 16))) % n; kd = g.integers(0, 8, (12, 16)); c, d, k = tab(P, a[gi, j]), tab(P, b[gi, j]), kd[gi, j]; X_, Y_ = gf - .5, f - .5
        m = np.where(k == 0, np.abs((gf * 4) % 1 - .5) < .25, np.where(k == 1, np.abs((f * 4) % 1 - .5) < .25, np.where(k == 2, np.hypot((gf * 3) % 1 - .5, (f * 3) % 1 - .5) < .28, np.where(k == 3, ((np.floor(gf * 4) + np.floor(f * 4)) % 2) > 0, np.where(k == 4, np.abs(((f + np.abs(X_)) * 3) % 1 - .5) < .25, np.where(k == 5, (np.hypot(X_, Y_ + .22) < .36) & (Y_ > -.22), False))))))
        c = np.where(m[..., None], d, c); e = np.minimum(np.minimum(gf, 1 - gf), np.minimum(f, 1 - f)); st = (np.abs(e - .075) < .014) & (((gf + f) * 14) % 1 < .6); return np.where(st[..., None], CREAM, c)
    envelope(x, pic)


def weave(x, k=.0004): x.h += k * (np.sin(x.s * TAU / .012) * np.sin(x.t * TAU / .012)) * (x.ppm > 150)
def p_skirt(x): x.col[:] = rgb(74, 58, 52); x.r[:] = .85; f = np.abs((x.u * 8) % 1 - .5); x.h += .02 * np.cos(x.u * 8 * TAU); x.mix(RED, .9 * (x.v > .80)); x.mix(rgb(52, 46, 44), .7 * sstep(.4, .1, x.v)); x.h += .008 * x.noise(.2, 1)
def sewn(x, m, col): d = sstep(.004, .002, np.abs(x.e - m)) * (((x.s + x.t) / .03) % 1 < .6); x.mix(col, .6 * d); x.h -= .0008 * sstep(.006, .003, np.abs(x.e - m))


def flagcloth(x, col, tint): nylon(x, col); x.a[:] = tint; x.col *= (1 + .03 * x.noise(.25, 1))[..., None]; x.h += .006 * np.sin((x.t - .8 * x.s) * TAU / .42 + 2 * x.noise(.5, 2)) + .004 * x.noise(.16, 3); weave(x); x.r[:] = .72


def p_flag_a(x):
    """Tinted cloth, the emblem, the name reading upwards."""
    flagcloth(x, PAPER, 1.0); s, t = x.p[..., 0], x.p[..., 1]; L = sstep(.05, .06, s) * 1.0; low = t < .90 + .35 * s; x.mix(INK, 1.0 * low); x.a[low] = 0
    for i, c in enumerate((RED, ORANGE, YELLOW)): b = (t - .90 - .35 * s > .02 + .07 * i) & (t - .90 - .35 * s < .075 + .07 * i); x.mix(c, 1.0 * b); x.a[b] = 0
    m = decal(x, np.rot90(text("DUSKLINE", track=.08)), s - .41, t - 2.20, .245, INK); m = np.maximum(m, decal(x, np.hypot(*np.mgrid[-1:1:200j, -1:1:200j]) .__lt__(.97).astype(F32), s - .41, t - 3.38, .56, PAPER)); x.a *= 1 - m; k = sun(x, s - .41, t - 3.385, .44); hem = s < .045; x.mix(INK, .9 * hem); x.a[hem] = 0; sewn(x, .02, INK)


def p_flag_b(x):
    """Rays of a low sun, chequers below."""
    flagcloth(x, PAPER, 1.0); s, t = x.p[..., 0], x.p[..., 1]; th = np.arctan2(t - 1.42, s - .40); R = np.hypot(t - 1.42, s - .40); ray = (np.floor(th / (np.pi / 15) + .5).astype(int) % 2 == 0) & (t > 1.42); m = (ray & (R > .34)) * 1.0; x.mix(RED, m); x.a *= 1 - m; k = (R < .30) & (t > 1.42); x.mix(rgb(236, 190, 80), 1.0 * k); x.a[k] = 0
    for f, w in ((.05, .016), (.11, .013), (.17, .010)): x.mix(INK, 1.0 * (k & (np.abs(t - 1.42 - f) < w)))
    b = (t < 1.42) & (t > 1.12); x.mix(INK, 1.0 * b); x.a[b] = 0; decal(x, text("COAST", track=.08), s - .41, t - 1.325, .50, CREAM); decal(x, text("RACE", track=.14), s - .41, t - 1.205, .40, YELLOW); q = t <= 1.12; ck = (np.floor(s / .09) + np.floor(t / .09)) % 2; x.mix(CREAM, 1.0 * q); x.mix(INK, 1.0 * (q & (ck > 0))); x.a[q] = 0; hem = s < .045; x.mix(INK, .9 * hem); x.a[hem] = 0; sewn(x, .02, INK)


def pennant(i):
    base = [RED, YELLOW, CREAM, ORANGE, TEAL][i]; other = [YELLOW, RED, NAVY, CREAM, CREAM][i]
    def f(x):
        flagcloth(x, base, 0.0); s, t = x.s - x.S / 2, x.t
        if i == 0: x.mix(other, 1.0 * (np.abs((t / .10) % 1 - .5) < .16))
        if i == 1: x.mix(other, 1.0 * (np.hypot(s, t - .27) < .055))
        if i == 2: x.mix(other, 1.0 * (np.abs(((t + np.abs(s) * 1.2) / .13) % 1 - .5) < .2))
        if i == 4: x.mix(other, 1.0 * (np.abs(s) < .018))
        x.mix(INK, .0 * s); band = t > x.T - .035; x.mix(CREAM * .92, 1.0 * band); sewn(x, .010, INK); x.mix(rgb(150, 130, 104), .18 * sstep(.1, .8, x.noise(.1, 5)))
    return f


p_pen0, p_pen1, p_pen2, p_pen3, p_pen4 = (pennant(i) for i in range(5))


def p_banner(x):
    """Tow banner, 14 x 1.7 m, both sides show this print."""
    nylon(x, CREAM); a, b = x.s - 7, x.t - .85; base = lerp(lerp(ORANGE, RED, .35), RED, np.clip(.5 - b / 1.7, 0, 1)[..., None]); x.col[:] = base
    for i, c in enumerate((YELLOW, CREAM)): z = np.abs(np.abs(a) - 6.72 + .18 * b - .13 * i) < .045; x.mix(c, 1.0 * z)
    ck = (np.floor(x.s / .2125) + np.floor(x.t / .2125)) % 2; e = np.abs(a) > 6.80 - .0 * b; x.mix(CREAM, 1.0 * (e & (ck > 0))); x.mix(INK, 1.0 * (e & (ck == 0))); c = text("DUSKLINE COAST RACE", track=.045); w = 10.5; None; decal(x, c, a - .055, b + .045, w, rgb(92, 26, 26)); decal(x, c, a, b, w, PAPER)
    for sg in (-1, 1): sun(x, a - sg * 5.98, b + .02, 1.22, CREAM, 1, CREAM)
    edge = np.minimum(x.t, 1.7 - x.t); x.mix(CREAM, 1.0 * ((edge > .035) & (edge < .075))); x.h += .03 * x.noise(.9, 2, 3) + .012 * np.sin(x.s * TAU / .8 + 2 * x.noise(.8, 3)) * sstep(.5, 0, edge); x.h -= .008 * sstep(.02, .01, np.abs(edge - .09)); x.col *= (1 + .04 * x.noise(.6, 4))[..., None]; x.r[:] = .7


def p_roof(x):
    """Tent roof: tinted cloth, one print on every side."""
    flagcloth(x, PAPER, 1.0); s, t = x.p[..., 0], x.t; m = decal(x, np.hypot(*np.mgrid[-1:1:200j, -1:1:200j]).__lt__(.97).astype(F32), s, t - 1.02, .78, PAPER); x.a *= 1 - m; sun(x, s, t - 1.03, .62); k = decal(x, text("DUSKLINE", track=.08), s, t - .36, 1.45, INK); x.a *= 1 - k; x.h += .012 * x.noise(.5, 6, 3); d = x.e; x.mix(rgb(130, 122, 108), .25 * sstep(.05, 0, d)); x.h -= .004 * sstep(.012, .004, np.abs(d - .04)); x.mix(rgb(140, 124, 100), .22 * sstep(0, .8, x.noise(.4, 8)))
def p_valance(x):
    flagcloth(x, INK, 0.0); x.col[:] = rgb(52, 40, 38); s, b = x.p[..., 0], x.t - x.T * .52; c = text("DUSKLINE COAST RACE", track=.10)
    decal(x, c, s, b, 2.05, CREAM); [sun(x, s - sg * 1.24, b, .22, CREAM, 1, YELLOW) for sg in (-1, 1)]; x.mix(ORANGE, 1.0 * (x.t < .035)); x.h += .004 * np.sin(x.s * TAU / .22); sewn(x, .012, CREAM)


# ===================================================================================================================== wood, metal, leather
def metal(x, base, rough, mt, dirt=.35): x.fill(base, rough, mt); n1, n2 = x.noise(.25, 1), x.noise(.02, 2, 2, sx=12); x.col *= (1 + .08 * n1 + .05 * n2)[..., None]; x.r += .07 * n1 + .04 * n2; d = sstep(.1, .8, x.noise(.12, 4, 4)); x.mix(rgb(96, 84, 70), dirt * d); x.r += .2 * d * dirt; x.m -= .8 * d * dirt * mt
def paint_on(x, col, rough=.45, chips=.4, bare=GALV): x.fill(col, rough); x.col *= (1 + .05 * x.noise(.4, 1) + .025 * x.noise(.05, 2))[..., None]; x.r += .06 * x.noise(.2, 3); c = sstep(.95 - .55 * chips, 1.0 - .55 * chips, x.noise(.03, 5, 4) + .5 * sstep(.02, 0, x.e)); x.mix(bare, .85 * c); x.m += .7 * c; x.h -= .0006 * c; return c
def p_galv(x): metal(x, GALV, .48, .75); sp = x.noise(.02, 9, 2); x.col *= (1 + .05 * sp)[..., None]; r = sstep(.55, .75, x.noise(.10, 11, 4)); x.mix(RUSTY, .55 * r); x.m -= .5 * r; x.r += .25 * r
def p_steel(x): metal(x, rgb(172, 172, 170), .30, .95, .3); x.mix(rgb(132, 96, 78), .4 * sstep(.2, .8, x.noise(.15, 12)))
def p_black(x): x.fill(rgb(48, 47, 49), .72); x.col *= (1 + .10 * x.noise(.1, 1))[..., None]; x.h += .0006 * x.noise(.012, 2, 2); x.mix(rgb(122, 108, 90), .22 * sstep(0, .8, x.noise(.2, 3)))
def p_white(x): paint_on(x, rgb(222, 218, 206), .42, .10, rgb(130, 124, 114)); x.mix(rgb(150, 134, 110), .22 * sstep(0, .8, x.noise(.3, 6, 4)))
def p_orange(x): paint_on(x, ORANGE, .5, .10, rgb(150, 110, 80))
def p_redpaint(x): paint_on(x, RED * 1.05, .38, .14)
def p_leather(x): x.fill(LEATHER, .55); x.col *= (1 + .16 * x.noise(.08, 1) + .08 * x.noise(.01, 2, 2))[..., None]; x.h += .0008 * x.noise(.008, 3, 2); x.mix(rgb(168, 122, 82), .45 * sstep(.2, .8, x.noise(.12, 4))); st = sstep(.004, .002, np.abs(x.t - x.T * .5 - .03)) * ((x.s / .02) % 1 < .6); x.mix(TAN, .8 * st); x.r += .1 * x.noise(.1, 5)
def p_rope(x): x.fill(rgb(150, 132, 104), .9); x.h += .002 * np.sin((x.s + x.t * .8) * TAU / .03)
def p_wicker(x):
    """Willow woven round upright canes, with a leather foot and a darker plaited border."""
    p, q = .064, .021; S, T_ = x.s, x.t; row = np.floor(T_ / q); a = np.cos(S * np.pi / p + np.pi * (row % 2)); f = np.abs((T_ / q) % 1 - .5) * 2; prof = np.sqrt(np.clip(1 - f ** 2, 0, 1)); h = prof * (.55 + .45 * a); g = np.random.default_rng(3).uniform(-1, 1, 400).astype(F32)[(row.astype(int) * 7 + np.floor(S / .5).astype(int)) % 400]
    x.fill(TAN, .62); x.col *= (1 + .14 * g + .10 * x.noise(.15, 1) + .06 * x.noise(.01, 2, 2, sx=8))[..., None]; x.h += .009 * h; dk = sstep(.45, .05, h); x.mix(rgb(82, 56, 34), .75 * dk); x.ao *= 1 - .45 * dk
    if not x.kw.get("inside"):
        band = T_ < .16; x.h = np.where(band, .010 + .001 * x.noise(.03, 5), x.h); x.mix(rgb(118, 80, 52), 1.0 * band); x.mix(rgb(82, 54, 36), .6 * sstep(.01, .004, np.abs(T_ - .16))); x.mix(TAN * 1.05, .8 * (((S / .024) % 1 < .55) & (np.abs(T_ - .145) < .003))); w = np.abs((S / .62) % 1 - .5) * .62; st = w < .022; x.mix(rgb(108, 72, 48), .95 * st); x.h = np.where(st, .012, x.h); br = (T_ > x.T - .10); zz = np.abs(((S + np.abs((T_ - x.T + .05)) * .8) / .05) % 1 - .5); x.mix(rgb(140, 98, 56), .7 * br); x.h = np.where(br, .006 + .008 * np.cos(zz * np.pi), x.h)
        c = np.abs(S - x.S / 2); lb = (c < .30) & (np.abs(T_ - .66) < .14); x.h = np.where(lb, .011, x.h); x.mix(PAPER, 1.0 * lb); x.ao = np.where(lb, 1, x.ao); decal(x, text("DUSKLINE", track=.08), (S - x.S / 2), T_ - .59, .44, INK); sun(x, S - x.S / 2, T_ - .705, .16)
    x.mix(rgb(150, 126, 92), .22 * sstep(.35, 0, T_)); x.r += .06 * x.noise(.1, 6)


def p_plank(x):
    """Weathered boards, grain along s, screw heads at the bearers."""
    x.fill(WOOD, .82); g = x.noise(.02, 1, 4, sx=22); g2 = x.noise(.09, 2, 3, sx=9); x.col *= (1 + .16 * g + .12 * g2)[..., None]; x.h += .0011 * g; cr = sstep(.50, .66, x.noise(.03, 3, 3, sx=28)); x.mix(rgb(70, 56, 42), .7 * cr); x.h -= .002 * cr; x.mix(rgb(150, 146, 136), .35 * sstep(-.1, .7, x.noise(.5, 4))); w = x.t % .245 if x.T > .2 else x.t; 
    for c in (.06, .20): q = np.hypot((x.s % 1.0) - .5, x.t - c); x.mix(rgb(92, 86, 78), .9 * (q < .008)); x.h -= .001 * (q < .008)
    wr = sstep(.02, 0, x.e); x.mix(rgb(178, 158, 128), .5 * wr); x.mix(rgb(120, 98, 72), .25 * sstep(.1, .8, x.noise(.3, 6)))
def p_tank(x): paint_on(x, rgb(196, 190, 176), .38, .16); b = np.abs(x.t - x.T * .55) < .02; x.mix(LEATHER, 1.0 * b); x.h += .004 * b; b = np.abs(x.t - x.T * .30) < .02; x.mix(LEATHER, 1.0 * b); x.h += .004 * b; x.mix(RED, .95 * (np.abs(x.t - x.T * .43) < .05)); x.mix(rgb(120, 110, 96), .3 * sstep(0, .7, x.noise(.15, 9)))
def p_can(x): metal(x, rgb(176, 174, 168), .28, .95, .2); q = x.v; x.mix(rgb(120, 86, 98), .5 * sstep(.55, .8, q)); x.mix(rgb(78, 60, 54), .6 * sstep(.82, 1, q)); h = (np.abs((x.s / .05) % 1 - .5) < .2) & (np.abs(x.t - x.T * .35) < .03); x.mix(INK, .9 * h)


# ===================================================================================================================== plane
def rivets(x, line, along, pitch=.045, r=.006): return x.dots(along, line, pitch, r, .0012)
def seam(x, d): g = x.groove(d, .004, .0035); x.mix(rgb(88, 78, 68), .55 * g); return g
def old_paint(x, k=1.0): c = sstep(.86, .92, x.noise(.05, 31, 4) + .35 * sstep(.05, 0, x.e)); x.mix(rgb(176, 176, 172), .8 * c * k); x.m += .8 * c * k; x.r -= .04 * c; st = sstep(0, .8, x.noise(.12, 33, 4, sx=6)); x.mix(rgb(126, 108, 86), .20 * st * k); x.r += .10 * st; x.h += .0015 * x.noise(.35, 34, 2)


def scheme(x, base=PAPER): x.fill(base, .34); x.col *= (1 + .035 * x.noise(.6, 1))[..., None]; x.r += .05 * x.noise(.3, 2)


def p_fus(x):
    z, y = x.p[..., 2], x.p[..., 1]; scheme(x); line = np.interp(-z, [-2.42, -1.2, .6, 2.6, 4.25], [-.02, -.10, -.16, .02, .22]); b = y - line; x.mix(RED, 1.0 * (b < 0)); x.mix(ORANGE, 1.0 * ((b > .025) & (b < .085))); x.mix(YELLOW, 1.0 * ((b > .11) & (b < .145)))
    for c in (1.42, .98, -.98, -1.75, -2.6, -3.4): seam(x, z - c); k = rivets(x, np.abs(z - c) - .022, y); x.mix(rgb(110, 98, 84), .4 * k)
    for c in (.30, -.42): k = rivets(x, y - c, z); x.mix(rgb(110, 98, 84), .4 * k)
    glass = np.zeros_like(z); fr = np.full_like(z, 9.0)
    def pane(m): fr[:] = np.minimum(fr, np.abs(m)); glass[:] = np.maximum(glass, sstep(.004, -.004, m))
    lo = np.interp(z, [-.95, .7], [.40, .34]); a = z - .60 - (.80 - y) * .30
    pane(np.maximum.reduce([z - .58 + (y - .36) * .34, -.02 - z, lo - y, y - .74])); pane(np.maximum.reduce([z + .10, -.80 - z - (y - .4) * .55, lo - y, y - .74])); pane(np.maximum.reduce([.66 - z - (y - .36) * -.34, z - 1.10, .565 - y + (z - .7) * 0, .03 - np.abs(x.p[..., 0])]))
    x.mix(rgb(196, 190, 176), 1.0 * (fr < .030)); x.h += .004 * sstep(.034, .026, fr); x.mix(rgb(38, 48, 56), glass); x.r = np.where(glass > .5, .07, x.r); x.mix(rgb(96, 128, 140), .55 * glass * sstep(.45, .75, y)); inv = 1 - glass
    dr = np.maximum(np.abs(z - .24) - .42, np.abs(y - .13) - .56); seam(x, np.where(y < .74, dr, 9)); hd = (np.abs(z + .10) < .05) & (np.abs(y - .12) < .010); x.mix(rgb(150, 150, 148), 1.0 * hd); x.h += .008 * hd
    s = (np.abs((z / .055) % 1 - .5) < .22) & (z > 1.50) & (z < 1.84) & (np.abs(y + .22) < .06); x.mix(INK, .85 * s); x.h -= .01 * s; sun(x, -(z + 2.02), y - .20 + .02, .42, INK); so = np.exp(-((z - .9) / .7) ** 2) * sstep(-.25, -.5, y) * sstep(-.4, .5, x.noise(.2, 41, 3, sx=5)); x.mix(rgb(62, 52, 46), .65 * so); oil = sstep(.2, .7, x.noise(.08, 42, 3, sx=9)) * sstep(1.6, .2, z) * (y < -.2); x.mix(rgb(70, 56, 46), .3 * oil)
    m0 = x.m.copy(); r0 = x.r.copy(); c0 = x.col.copy(); old_paint(x); g = (glass > .5); x.m[g] = m0[g]; x.r[g] = r0[g]; x.col[g] = c0[g]


def p_nose(x): X_, y = np.abs(x.p[..., 0]), x.p[..., 1]; scheme(x, RED); i = np.maximum(np.abs(X_ - .215) - .085, np.abs(y - .06) - .10); i = np.minimum(i, np.maximum(X_ - .13, np.abs(y + .25) - .05)); x.mix(rgb(34, 32, 32), sstep(.006, -.006, i)); x.h -= .03 * sstep(.0, -.03, i); x.mix(rgb(170, 168, 162), .8 * (np.abs(i - .014) < .008)); old_paint(x)


def p_wing(x):
    s, c = np.abs(x.p[..., 0]), (1 - np.cos(np.pi * np.clip(x.u, 0, 1))) / 2; low = x.kw["side"] == "lo"; scheme(x); d = s - 3.95 + .35 * (c - .5); x.mix(RED, 1.0 * (d > 0)); x.mix(ORANGE, 1.0 * ((d < -.06) & (d > -.24))); x.mix(YELLOW, 1.0 * ((d < -.30) & (d > -.40))); x.mix(RED, 1.0 * ((c < .055) & (d < -.46)))
    for r in np.arange(.42, 4.6, .42): k = rivets(x, s - r, c * 1.4); x.mix(rgb(112, 100, 86), .35 * k); x.h += .0012 * sstep(.05, .0, np.abs(s - r))
    for q in (.12, .30, .62): k = rivets(x, (c - q) * 1.4, s, .05); x.mix(rgb(112, 100, 86), .30 * k)
    g = seam(x, (c - .745) * 1.4 + 9 * ((s < .5) | (s > 4.45))); 
    for r in (.5, 2.45, 4.45): seam(x, np.where(c > .745, s - r, 9))
    x.mix(rgb(70, 60, 52), .35 * sstep(.03, .0, np.abs(c - .755)) * (s > .5) * (s < 4.45))
    if low: sun(x, s - 2.0, (.40 - c) * 1.45, 1.05, INK)
    else: w = sstep(.75, .5, s) * sstep(.2, .6, x.noise(.1, 40)); x.mix(rgb(60, 58, 56), .5 * w)
    old_paint(x)


def p_stab(x): c = (1 - np.cos(np.pi * np.clip(x.u, 0, 1))) / 2; s = np.abs(x.p[..., 0]); scheme(x); x.mix(RED, 1.0 * (s > 1.18)); x.mix(ORANGE, 1.0 * ((s < 1.14) & (s > 1.03))); seam(x, (c - .58) * .8); [rivets(x, s - r, c) for r in (.35, .75, 1.1)]; x.mix(RED, 1.0 * (c < .05)); old_paint(x)
def p_tailfin(x):
    z, y = x.p[..., 2], x.p[..., 1]; scheme(x, RED); b = y - .55 - .55 * (z + 3.7) * -.6
    for i, c in enumerate((ORANGE, YELLOW, PAPER)): x.mix(c, 1.0 * ((b > .10 * i) & (b < .10 * i + .07)))
    seam(x, z + 3.78 + .22 * (y - .3)); [rivets(x, y - r, z) for r in (.45, .75, 1.05)]; old_paint(x)
def p_tyre(x): q = np.abs(x.v - .5); hub = (q > .36); x.fill(rgb(46, 45, 46), .88); x.h -= .006 * (np.abs((x.v * 9) % 1 - .5) < .14) * (q < .2); x.mix(rgb(126, 110, 90), .35 * sstep(-.2, .6, x.noise(.05, 1)) * (q < .25)); x.mix(PAPER * .9, 1.0 * hub); x.r = np.where(hub, .45, x.r); x.mix(rgb(120, 100, 80), .3 * hub * sstep(0, .7, x.noise(.06, 2)))
def p_spinner(x): scheme(x, YELLOW); x.mix(RED, 1.0 * (np.abs(x.v - .28) < .08)); old_paint(x, .8)
def p_prop(x): r = x.p[..., 1]; metal(x, rgb(66, 66, 68), .42, .3, .2); x.mix(YELLOW, 1.0 * (r > .85)); x.mix(RED, 1.0 * ((r > .77) & (r < .83))); e = sstep(.018, .0, x.e); x.mix(rgb(178, 178, 176), .8 * e); x.m += .7 * e; x.r -= .1 * e


# ===================================================================================================================== prints beside the road
def vinyl(x, col): x.fill(col, .46); x.h += .010 * x.noise(.35, 1, 3) + .004 * x.noise(.09, 2, 2); x.col *= (1 + .03 * x.noise(.5, 3))[..., None]; x.r += .06 * x.noise(.15, 4)
def road_dirt(x, k=1.0): d = sstep(.30, 0, x.t + .10 * x.noise(.08, 21, 4)); x.mix(rgb(150, 126, 94), .55 * k * d); x.r += .25 * d; x.mix(rgb(140, 120, 94), .20 * k * sstep(0, .8, x.noise(.3, 22, 4, sy=2)))


def p_cover(x):
    """Barrier cover, front 2.1 x 0.9 m and the part laid over the top rail.  The ground takes the tint."""
    vinyl(x, PAPER); a, b = x.s - 1.05, x.t - .47; top = x.t > .855; x.a[:] = 1
    for sg in (-1, 1):
        for i, c in enumerate((RED, ORANGE, YELLOW)): z = np.abs(sg * a - .985 + .055 * i * 1.6 + .36 * b) < .036; x.mix(c, 1.0 * z); x.a[z] = 0
        z = sg * a > 1.02 - .36 * b; x.mix(RED, 1.0 * z); x.a[z] = 0
    m = decal(x, text("DUSKLINE", track=.05), a - .13, b - .07, 1.13, INK); m2 = decal(x, text("COAST RACE", weight="ExtraBold", track=.42), a - .13, b + .125, 1.12, RED); m3 = sun(x, a + .62, b - .015, .36); x.a *= 1 - np.maximum(np.maximum(m, m2), m3); print_wear(x, np.maximum(m, m2), PAPER, .25); x.mix(INK, 1.0 * top); x.a[top] = 0
    for y in (.045, .83): q = np.hypot((x.s / .30 - np.round(x.s / .30)) * .30, x.t - y); g = q < .018; x.mix(rgb(170, 168, 160), 1.0 * g); x.mix(INK, 1.0 * (q < .008)); x.a[g] = 0
    x.h -= .003 * sstep(.006, .003, np.abs(x.e - .03)); road_dirt(x)
def p_coverback(x): vinyl(x, rgb(196, 188, 170)); road_dirt(x, .8); sh = np.abs((x.s / .1575) % 1 - .5) * .1575; x.mix(rgb(150, 142, 126), .35 * sstep(.018, .006, sh)); x.h -= .003 * sstep(.018, .006, sh)
def p_riser(x): paint_on(x, rgb(66, 74, 82), .6, .12, WOOD); g = x.noise(.02, 8, 3, sx=20); x.h += .0008 * g; x.mix(rgb(140, 120, 92), .3 * sstep(0, .7, x.noise(.2, 9)))
def p_fascia(x):
    if x.kw["side"] == "z": p_plank(x); return
    vinyl(x, NAVY); a, b = x.s - x.S / 2, x.t - x.T / 2; x.mix(YELLOW, 1.0 * (np.abs(np.abs(b) - x.T * .44) < .008))
    for sg in (-1.0, 0, 1): decal(x, text("DUSKLINE COAST RACE", track=.08), a - sg * 2.62, b, 1.95, PAPER)
    for q in (-1.31, 1.31, -3.76, 3.76): sun(x, a - q, b, .25, CREAM, 1, YELLOW)
    road_dirt(x, .7)


def p_podium(x):
    sd, n = x.kw["side"], int(x.kw["num"]); col = (None, lerp(YELLOW, ORANGE, .25), rgb(196, 194, 186), rgb(186, 118, 78))[n]
    if sd == "Y": x.fill(rgb(92, 40, 38), .95); x.h += .002 * x.noise(.012, 1, 2); x.col *= (1 + .12 * x.noise(.04, 2) + .10 * x.noise(.3, 3))[..., None]; x.mix(rgb(150, 126, 96), .30 * sstep(-.2, .7, x.noise(.2, 4))); return
    paint_on(x, NAVY if sd != "Z" else np.asarray(col), .5, .14, WOOD); x.m[:] = 0; a, b = x.s - x.S / 2, x.t - x.T / 2
    if sd == "Z":
        x.mix(RED, 1.0 * (x.t < .10)); x.mix(ORANGE, 1.0 * ((x.t > .115) & (x.t < .15))); h = min(.52, x.T - .24); c = text(str(n)); w = h * c.shape[1] / c.shape[0]; decal(x, c, a - .012, b - .07 + .010, w, rgb(120, 60, 40)); decal(x, c, a, b - .07, w, PAPER if n != 2 else INK)
        for sg in (-1, 1): sun(x, a - sg * .36, b - .07, .20, INK, 1, INK)
        if n == 1: decal(x, text("DUSKLINE", track=.08), a, x.t - .055, .52, PAPER)
    for q in (.03,): k = x.dots(x.s, np.minimum(np.abs(x.t - q), np.abs(x.T - x.t - q)), .24, .006, .001); x.mix(rgb(120, 112, 100), .7 * k)
    road_dirt(x, .8)
def p_tablecloth(x):
    x.fill(CREAM, .85); x.col[:] = rgb(56, 42, 40); a = x.s - x.S / 2; x.h += .012 * np.sin(x.s * TAU / .21 + .8 * x.noise(.3, 2)) * sstep(x.T, 0, x.t) * (x.kw["side"] != "Y"); weave(x)
    if x.kw["side"] == "Z": decal(x, text("COAST RACE", track=.12), a, x.t - .33, 1.05, CREAM); x.mix(ORANGE, 1.0 * (np.abs(x.t - .13) < .02)); x.mix(YELLOW, 1.0 * (np.abs(x.t - .185) < .012))
    x.mix(rgb(150, 126, 96), .2 * sstep(0, .8, x.noise(.2, 5)))


def p_cab(x):
    """Loudspeaker: textured black paint, a steel grille with cones behind it, a horn slot on the upper ones."""
    sd, w = x.kw["side"], x.kw["what"]; x.fill(rgb(60, 60, 64), .60); x.h += .0009 * x.noise(.007, 1, 2); x.mix(rgb(96, 88, 78), .22 * sstep(0, .8, x.noise(.2, 2, 4))); wr = sstep(.02, .004, x.e + .008 * x.noise(.03, 3)); x.mix(rgb(158, 132, 100), .55 * wr)
    if sd != "Z": return
    a, b = x.s - x.S / 2, x.t - x.T / 2; g = np.maximum(np.abs(a) - x.S / 2 + .035, np.abs(b) - x.T / 2 + .035); m = sstep(.004, -.004, g); x.h -= .008 * sstep(.008, .002, np.abs(g)); cone = np.zeros_like(a)
    for cx, cy, r in {"sub": ((-.30, 0, .235), (.30, 0, .235)), "mid": ((0, -.02, .23),), "top": ((0, -.075, .175),)}[w]: q = np.hypot(a - cx, b - cy) / r; cone += np.where(q < 1, .35 + .65 * q ** 1.4, 0) * 1.0; x.mix(rgb(66, 65, 68), .8 * m * ((q > 1) & (q < 1.10))); x.mix(rgb(100, 98, 96), .8 * m * (q < .30)); x.mix(rgb(44, 43, 45), .8 * m * ((q > .30) & (q < .95)))
    if w == "top": hn = np.maximum(np.abs(a) - .20, np.abs(b - .175) - .045); x.mix(rgb(36, 35, 37), .9 * m * sstep(.004, -.004, hn)); x.mix(rgb(110, 106, 102), .8 * m * (np.abs(hn - .006) < .005))
    p = .0165; hx, hy = (x.s / p + .5 * (np.floor(x.t / (p * .866)) % 2)) % 1 - .5, (x.t / (p * .866)) % 1 - .5; hole = sstep(.36, .26, np.hypot(hx, hy * .866)); x.mix(rgb(96, 96, 98), .55 * m * (1 - hole)); x.r = np.where((m > .5), .5, x.r); x.m += .35 * m * (1 - hole); x.h += .0012 * m * (1 - hole)
    bd = np.maximum(np.abs(a) - .085, np.abs(b + x.T / 2 - .062) - .018); x.mix(ORANGE, 1.0 * (bd < 0)); decal(x, text("DUSKLINE", track=.08), a, b + x.T / 2 - .062, .145, PAPER)


PAINT = {n[2:]: f for n, f in list(globals().items()) if n.startswith("p_")}
