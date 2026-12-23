"""Surfaces of the crowd, evaluated point by point: every function gets the attributes of the detailed mesh under each texel.

S: p (point in the pattern's own frame), v (point in the world), n (normal), uv, ed (distance to the garment edge), rel (head
coordinates: units of an adult head round the eye line, -y forward).  Result: col sRGB 0..1, tint 0..1, rough 0..1, h height in metres."""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import cKDTree
import rider_lib as R
import rider_tex as X

ss = X.smoothstep; N = X.noise3; rgb = lambda c: np.array(c, float) / 255.0
mix = lambda a, b, t: a + (np.asarray(b) - a) * np.asarray(t)[:, None]
CREAM = rgb((238, 230, 212))


class Out:
    def __init__(self, n, col, tint=0.0, rough=0.85): self.col = np.tile(np.asarray(col, float), (n, 1)); self.tint = np.full(n, float(tint)); self.rough = np.full(n, float(rough)); self.h = np.zeros(n)
    def put(self, c, t, tint=0.0): self.col = mix(self.col, c, t); self.tint = self.tint + (tint - self.tint) * t


def wear(o, S, amount=1.0, seed=0):
    """Uneven dye, washed-out ridges, dust near the ground."""
    a = N(S["v"], 0.16, 3 + seed, 3); b = N(S["v"], 0.018, 5 + seed, 2); o.col *= (1 + amount * (0.035 * a + 0.030 * b))[:, None]; dust = ss(0.45, 0.0, S["v"][:, 2]) * (0.5 + 0.5 * a); o.put(rgb((176, 146, 108)), np.clip(0.14 * dust * amount, 0, 1), 0); o.rough += 0.04 * b


def seam(o, d, w=0.0016, dark=0.16, stitch=None):
    """A sewn line where |d| = 0, with the shade it throws."""
    a = np.exp(-(d / w) ** 2); o.col *= (1 - dark * a)[:, None]; o.h -= 0.0008 * a


def hem_line(o, S, at=0.018): seam(o, S["ed"] - at, 0.0014, 0.14); o.col *= (1 - 0.10 * ss(0.004, 0.0, S["ed"]))[:, None]


# ------------------------------------------------------------------------------------------------ skin and hair
def skin(S, z, sp):
    base = rgb(sp["skin"]); n = len(S["p"]); o = Out(n, base, 0, 0.56); q = S["rel"]; x, y, r = np.abs(q[:, 0]), q[:, 1], q[:, 2]; head = S["head"]; dark = 1 - base.mean(); old, kid = sp.get("old", 0), sp.get("kid", False); fem = sp.get("female", False) or kid
    big, mid, fine = N(S["p"], 0.06, 1, 3), N(S["p"], 0.012, 2, 2), N(S["p"], 0.004, 3, 2); o.col *= (1 + 0.035 * big + 0.030 * mid + 0.020 * fine)[:, None]; g = lambda c, w: np.exp(-(((x - c[0]) / w[0]) ** 2 + ((y - c[1]) / w[1]) ** 2 + ((r - c[2]) / w[2]) ** 2))
    red = head * (0.55 * g((0, -.124, -.043), (.018, .026, .018)) + 0.62 * g((.044, -.085, -.036), (.024, .032, .020)) + 0.45 * ss(.066, .076, x) * ss(-.03, -.01, y) + 0.2 * g((0, -.10, -.108), (.02, .03, .014))); limb = 1 - head
    k = S["bony"]; red = red + 0.45 * k; o.col *= 1 - np.clip(red, 0, 1)[:, None] * np.array([0.03, 0.20, 0.22]) * (1 - 0.45 * dark); o.rough -= 0.10 * head * g((0, -.12, -.02), (.03, .04, .05))
    o.put(base * (0.80, 0.70, 0.68), head * 0.34 * g((.034, -.090, -.004), (.024, .04, .016)))                                                              # soft shade round the eyes
    # lips by their place in the base mesh's texture layout
    U = S["uv"]; t = np.clip(np.abs(U[:, 1] - .483) / .0226, 0, 1.3); hu = np.where(t < 1, np.clip(1 - t ** 2.6, 0, 1) ** .8, 0); hl = np.where(t < 1, np.clip(1 - t ** 2.2, 0, 1) ** .72, 0); inn = np.minimum(U[:, 0] - (.9090 - .0150 * hu), (.9090 + .0132 * hl) - U[:, 0]); lip = head * (t < 1) * ss(-.0008, .0012, inn); lc = rgb(sp["lips"]) if "lips" in sp else base * (0.84, 0.62, 0.58); o.put(lc, 0.85 * lip); o.rough -= 0.16 * lip
    # brows
    bx = (x - .0125) / .044; bz = .0175 + (.0095 + .0018 * fem) * np.sin(np.clip(bx, 0, 1) * 2.25) - .0052 * np.clip(bx - .62, 0, 1) / .38; bw = (.0062 - .0016 * fem) * (1 - .66 * np.clip(bx, 0, 1) ** 1.6); br = ss(1.35, .55, np.abs(r - bz) / bw) * ss(-.10, .06, bx) * ss(1.08, .90, bx) * (y < -.05) * head; hc = rgb(sp["hairc"]) * (0.75 if not old else 0.95); o.put(hc, np.clip(br * sp["brow"] * (0.80 + 0.35 * fine), 0, 1)); o.h += 0.0006 * br * sp["brow"]
    # lashes and the dark line of the lids
    if S.get("lid") is not None: d = S["lid"]; up = ss(-.004, .002, r); a = ss(.0030 + .0010 * fem, .0008, d) * head * (0.35 + 0.65 * up); o.put(rgb((34, 24, 22)), a * (0.85 if fem else 0.65))
    if S.get("rim") is not None: o.col *= (1 - 0.45 * ss(.0035, .0, S["rim"]) * head)[:, None]
    # beard shadow
    if sp["beard"]: line = np.interp(x, [0, .022, .032, .048, .062, .078], [-.054, -.057, -.064, -.050, -.020, .004]); a = ss(.004, -.008, r - line) * ss(-.150, -.115, r) * ss(.012, -.012, y) * (1 - lip) * head; o.put(rgb(sp["hairc"]) * 0.9, np.clip(a * sp["beard"] * (0.52 + 0.22 * mid + 0.3 * fine), 0, 1)); o.rough += 0.1 * a
    # lines of age
    if old:
        w = lambda d, s: np.exp(-(d / s) ** 2); L = w(r + .052 + 1.25 * (x - .021) + 10 * np.clip(x - .034, 0, 1) + .002 * mid, .0032) * (y < -.05) * (x > .012); F = sum(w(r - .046 - .011 * i - .003 * np.cos(x * 60 + i) - .002 * big, .0014) for i in range(3)) * ss(.055, .035, x) * (y < -.06); C = sum(w(r + .002 + .30 * (i - 1) * (x - .050), .0012) for i in range(3)) * ss(.050, .056, x) * ss(.074, .066, x); K = sum(w(r + .118 + .016 * i + .004 * big, .0022) for i in range(3)) * (y < 0)
        a = np.clip(L + .8 * F + .8 * C + .7 * K, 0, 1) * head * old; o.col *= 1 - a[:, None] * np.array([.18, .24, .25]); o.h -= .0011 * a; spots = ss(.45, .7, N(S["p"], .011, 9, 1)); o.col *= 1 - (0.12 * spots * old)[:, None]
    if kid or sp.get("freckles"): o.col *= 1 - (0.16 * ss(.35, .6, N(S["p"], .0035, 12, 1)) * head * g((.028, -.11, -.030), (.03, .05, .02)))[:, None]
    # roots of the hair under the wig of strands
    if sp["hair"] != "bald" or True: line = np.interp(y, *z["line"]); a = ss(.002, .014, r - line) * head * (1 - ss(.066, .076, x) * (np.abs(y - .0) < .03)); o.put(rgb(sp["hairc"]) * .7, a * (0.9 if sp["hair"] != "bald" else 0.25))
    if S.get("strap") is not None: o.put(rgb(sp["cloth"]["sandal"]), S["strap"]); o.h += .002 * S["strap"]
    o.col *= (1 - 0.10 * S["under"])[:, None]; return o


def eye(S, z, sp):
    p = S["p"]; r = np.hypot(p[:, 0], p[:, 2]); o = Out(len(p), (.93, .91, .88), 0, .18); a = np.arctan2(p[:, 2], p[:, 0]); iris = ss(.56, .50, r); c = rgb(sp["eye"]) * (0.80 + 0.35 * np.sin(a * 23) * 0.4)[:, None] * (1.15 - .5 * ss(.38, .54, r))[:, None]; o.col = o.col * (1 - iris[:, None]) + c * iris[:, None]; o.put(rgb((14, 12, 12)), ss(.26, .21, r)); o.col *= (1 - 0.28 * ss(.12, .55, p[:, 2]))[:, None]; o.put((1, 1, 1), 0.9 * ss(.10, .06, np.hypot(p[:, 0] + .20, p[:, 2] - .24))); return o


def flat(col, rough=.6, tint=0.0, amount=0.5):
    def f(S, z, sp): o = Out(len(S["p"]), rgb(col), tint, rough); wear(o, S, amount); return o
    return f


def hair(S, z, sp, dark=1.0):
    q = S["rel"]; n = len(q); o = Out(n, rgb(sp["hairc"]) * dark, 0, .58); st = sp["hair"]
    if st == "afro" and dark == 1.0: a = N(q, .010, 4, 3); b = N(q, .022, 5, 2); o.col *= (1 + .42 * a + .22 * b)[:, None]; o.h += .0035 * a; o.rough[:] = .85; return o
    ph = np.arctan2(q[:, 0], q[:, 1] - .015); tail = (q[:, 1] > .098) & (st == "pony")
    if st in ("bun", "pony"): c = np.array([0, .10, .066]); d = q - c; ph = np.arctan2(d[:, 0], d[:, 2]); 
    ph = np.where(tail, np.arctan2(q[:, 0] - .03, q[:, 1] - .13), ph); s = np.stack([np.cos(ph), np.sin(ph), q[:, 2] * 2.2 + q[:, 1] * 1.2], 1); a = N(s, .055, 21, 2); b = N(s, .16, 22, 2); c = N(q, .03, 23, 2); o.col *= (1 + .30 * a + .22 * b + .10 * c)[:, None]; o.h += .0014 * a + .0016 * b
    edge = ss(.012, 0, np.interp(q[:, 1], *z["line"]) * -1 + q[:, 2]) if dark == 1.0 else 0; o.col *= (1 - .15 * np.asarray(edge)).reshape(-1, 1) if np.ndim(edge) else 1; return o


def beard(S, z, sp):
    q = S["rel"]; o = Out(len(q), rgb(sp["hairc"]) * (1.05 if sp.get("fullbeard") else .85), 0, .8); a = N(q * (1, 1, .3), .0055, 31, 2); b = N(q, .02, 32, 2); o.col *= (1 + .28 * a + .16 * b)[:, None]; o.h += .0014 * a; return o


# ------------------------------------------------------------------------------------------------ prints
def text(size, lines, fill=255):
    """Coverage image from (string, x, y, size, turn) in units of the picture."""
    W, H = size; im = Image.new("L", size, 0)
    for s, x, y, h, a in lines: t = Image.new("L", size, 0); ImageDraw.Draw(t).text((x * W, y * H), s, font=X.font(int(h * H), "Black"), fill=fill, anchor="mm"); im = Image.fromarray(np.maximum(np.asarray(im), np.asarray(t.rotate(a, Image.BICUBIC, center=(x * W, y * H)))))
    return np.asarray(im, float) / 255


def sample(img, u, v):
    H, W = img.shape[:2]; return X.sample_image(img, np.clip(u, 0, 1) * (W - 1), np.clip(1 - v, 0, 1) * (H - 1))


def cells(p, size, seed):
    """Nearest scattered centre in the pattern plane (x mirrored round the body): distance, angle, random."""
    a = np.arctan2(p[:, 0], -p[:, 1]) * 0.17 if np.ptp(p[:, 1]) > .01 else p[:, 0]; q = np.stack([a, p[:, 2]], 1); lo, hi = q.min(0) - size, q.max(0) + size; rng = np.random.default_rng(seed); gx, gy = np.meshgrid(np.arange(lo[0], hi[0], size), np.arange(lo[1], hi[1], size)); c = np.stack([gx.ravel(), gy.ravel()], 1); c[:, 0] += (np.round((c[:, 1] - lo[1]) / size) % 2) * size / 2; c += rng.uniform(-.24, .24, c.shape) * size; d, i = cKDTree(c).query(q); e = q - c[i]; return d, np.arctan2(e[:, 1], e[:, 0]) + rng.uniform(0, 6.28, len(c))[i], rng.uniform(0, 1, len(c))[i], q


def petals(d, a, r, n=5, deep=.35): return ss(1.06, .94, d / (r * (1 - deep + deep * np.abs(np.cos(a * n / 2)))))


# ------------------------------------------------------------------------------------------------ garments
def shirt(S, z, sp):
    st, k = sp["shirt"], z["k"]; p = S["p"]; n = len(p); o = Out(n, rgb((222, 218, 210)), 1.0, .88); front = p[:, 1] < z["neck"][1] - .01; mid = np.abs(p[:, 0]); arm = S["arm"]
    if st == "tee":
        hem_line(o, S); seam(o, S["ed"] - .001, .002, .2)
        rib = ss(.018, .015, S["ed"]) * (p[:, 2] > z["S"][2] - .02 * k) * (mid < .11 * k); o.col *= (1 - .10 * rib)[:, None]
        if sp.get("stripes"): b = ss(-.15, .15, np.sin(np.where(arm > .5, S["along"] * 1.0, p[:, 2]) * 2 * math.pi / .058)); o.put(CREAM, b, 0)
        if sp.get("print_"): em, cv = X.emblem(256); u = p[:, 0] / (.27 * k) + .5; w = (p[:, 2] - (z["S"][2] - .270 * k)) / (.27 * k); a = np.where(front & (arm < .3) & (u > 0) & (u < 1) & (w > 0) & (w < 1), sample(cv, u, w), 0); o.put(sample(em, u, w), a * .95, 0); o.rough -= .15 * a
    if st == "hoodie":
        f1, f2 = N(p, .005, 41, 1), N(p, .02, 42, 2); o.col *= (1 + .03 * f1 + .03 * f2)[:, None]; hemz = ss(.058, .054, S["ed"]) * ((p[:, 2] < z["crotch"] + .16 * k) | (arm > .8)); o.col *= (1 - hemz * (.10 + .07 * np.sin(np.arctan2(p[:, 0], p[:, 1]) * 150)))[:, None]; seam(o, (S["ed"] - .056) * np.where(hemz + (S["ed"] < .07) > 0, 1, 9), .0022, .25)
        zc = z["crotch"] + .125 * k; pocket = front & (arm < .1); d = np.maximum(np.abs(p[:, 2] - zc - .07 * k) - .08 * k, mid - (.150 * k - .55 * np.clip(p[:, 2] - zc - .04 * k, 0, .1))); seam(o, np.where(pocket, d, 9), .0022, .28); o.col *= (1 - .06 * (pocket & (d < 0)))[:, None]
        s = np.where(front & (arm < .1) & (p[:, 2] > z["S"][2] - .20 * k), np.abs(mid - .030 * k - .004 * np.sin(p[:, 2] * 40)), 9); o.put(CREAM, ss(.0042, .0026, s), 0); o.h += .002 * ss(.0045, .001, s)
    if st == "blouse":
        d, a, r, q = cells(p, .036, 5); f = petals(d, a, .0085 + .004 * r); o.put(np.where((r > .5)[:, None], rgb((206, 92, 74)), rgb((86, 112, 142))), f * .9, 0); o.put(rgb((238, 196, 84)), ss(.0032, .0022, d), 0); d2, a2, r2, _ = cells(p + (.018, 0, .018), .036, 8); o.put(rgb((120, 138, 96)), ss(1.1, .8, np.hypot(d2 * np.cos(a2) / .0075, d2 * np.sin(a2) / .0026)) * .8, 0); hem_line(o, S, .012)
        b = front & (arm < .3); seam(o, np.where(b, mid - .012, 9), .0015, .15); d = np.hypot(p[:, 0], (p[:, 2] / .062 % 1 - .5) * .062); o.put(rgb((246, 240, 228)), ss(.0058, .0042, np.where(b, d, 9)), 0)
    if st == "hawaii":
        d, a, r, q = cells(p, .118, 7); lf = np.zeros(n)
        for j in range(3): t = a + j * 2.1 + r; u, w = d * np.cos(t), d * np.sin(t); L = .072; w0 = .020 * np.sin(np.clip(u / L, 0, 1) * math.pi) ** .7 * (.72 + .28 * np.abs(np.sin(u * 260))); lf = np.maximum(lf, ss(.0022, -.0010, np.abs(w) - w0) * (u > 0) * (u < L) * (1 - .55 * (np.abs(w) < .0011)))
        o.put(rgb((236, 226, 196)), lf * .92, 0); d2, a2, r2, _ = cells(p + (.05, 0, .06), .118, 9); f = petals(d2, a2, .030 + .008 * r2, 5, .42); o.put(rgb((246, 238, 222)), f, 0); o.put(rgb((228, 142, 58)), ss(.012, .006, d2), 0); o.col *= (1 - .10 * f * np.abs(np.sin(a2 * 2.5)))[:, None]; hem_line(o, S, .02); b = front & (arm < .2); seam(o, np.where(b, p[:, 0] - .014, 9), .0016, .25); d = np.hypot(p[:, 0], (p[:, 2] / .085 % 1 - .5) * .085); o.put(rgb((60, 44, 34)), ss(.0066, .0050, np.where(b, d, 9)), 0)
    if st == "kurta":
        w = N(p * (1, 1, .12), .004, 51, 1) + N(p * (.12, .12, 1), .004, 52, 1); o.col *= (1 + .035 * w)[:, None]; hem_line(o, S, .022); zb = z["S"][2] - .30 * k; pl = np.where(front & (arm < .2) & (p[:, 2] > zb - .02), mid - .017, np.where(front & (np.abs(p[:, 2] - zb + .02) < .002), 0, 9)); seam(o, pl, .0018, .25); em = front & (arm < .2) & (mid < .034) & (p[:, 2] > zb - .035); t = ss(-.2, .2, np.sin(p[:, 2] * 2 * math.pi / .018 + np.sign(mid - .024) * 0) - np.abs(mid - .024) * 160 + .4); o.put(rgb((206, 172, 104)), em * (mid > .017) * t * .9, 0); d = np.hypot(p[:, 0], (p[:, 2] / .07 % 1 - .5) * .07); o.put(rgb((210, 190, 150)), ss(.0055, .0042, np.where(em, d, 9)), 0); cuff = (arm > .8) * ss(.030, .026, S["ed"]); o.put(rgb((206, 172, 104)), cuff * ss(-.1, .3, np.sin(S["ed"] * 900)) * .8, 0)
    if st == "tank": hem_line(o, S, .012); b = ss(.0065, .0050, S["ed"]); o.put(CREAM, b * (p[:, 2] > z["waist"]), 0); w = np.abs(p[:, 2] - (z["S"][2] - .20 * k)); o.put(CREAM, ss(.012, .010, np.abs(w - .018)) * (arm < .9), 0)
    wear(o, S, .9); return o


def dress(S, z, sp):
    p = S["p"]; n = len(p); o = Out(n, rgb((224, 219, 208)), 1.0, .86); d, a, r, q = cells(p, .062, 13); f = petals(d, a, .0145 + .006 * r, 5, .4); o.put(CREAM, f, 0); o.put(rgb((236, 170, 62)), ss(.0050, .0035, d), 0); d2, a2, r2, _ = cells(p + (.03, 0, .03), .062, 17); u, w = d2 * np.cos(a2), d2 * np.sin(a2); o.put(rgb((54, 78, 66)), ss(.0018, -.0010, np.abs(w) - .0045 * np.sin(np.clip(u / .019 + .5, 0, 1) * math.pi)) * (np.abs(u) < .0095) * .9, 0); hem_line(o, S, .015); wear(o, S, .7)
    if S["kind"] == "bodice": belt = ss(.024, .020, p[:, 2] - z["waist"] + .05 * z["k"]); o.put(CREAM * .97, belt, 0); seam(o, S["ed"] - .012, .0014, .12)
    else: b = ss(.012, .009, np.abs(S["ed"] - .045)); o.put(CREAM, b, 0)
    return o


def hood(S, z, sp): o = Out(len(S["v"]), rgb((214, 210, 202)), 1.0, .9); o.col *= (1 + .05 * N(S["v"], .02, 42, 2))[:, None]; wear(o, S, .8); return o
def collar(S, z, sp): o = Out(len(S["v"]), rgb((222, 218, 210)), 1.0, .88); d, a, r, _ = cells(S["v"], .05, 9); o.put(CREAM, petals(d, a, .018, 5, .4), 0); wear(o, S, .6); return o


def pants(S, z, sp):
    kind = S["kind"]; p = S["p"]; k = z["k"]; n = len(p); base = rgb(sp["cloth"]["pants"]); o = Out(n, base, 0, .86); mid = np.abs(p[:, 0]); front = p[:, 1] < z["neck"][1] + .01; top = z["waist"] - p[:, 2]; hip = z["S"][0] * .92
    if kind in ("jeans", "denim"):
        w = N(p * (1, 1, .25), .004, 61, 1); fade = np.exp(-((mid - .095 * k) / .045) ** 2) * front * ss(z["crotch"] + .02, z["crotch"] - .10, p[:, 2]) * ss(z["crotch"] - .55 * k, z["crotch"] - .35 * k, p[:, 2]); o.col *= (1 + .07 * w)[:, None]; o.put(base + .20, .55 * fade); wh = np.abs(np.sin((p[:, 2] + mid * .5) * 120)) ** 6 * front * np.exp(-((p[:, 2] - z["crotch"] - .02) / .04) ** 2); o.put(base + .22, .4 * wh); gold = rgb((190, 132, 70))
        for d in (np.where(front, mid, 9) * np.where(p[:, 2] > z["crotch"], 1, 9), top - .075 * k): o.put(gold, .55 * np.exp(-((d - .003) / .0011) ** 2)); seam(o, d, .0016, .3)
        side = np.abs(p[:, 1] - (z["neck"][1] + .012)); seam(o, np.where(mid > .10 * k, side, 9), .002, .25); pk = np.where(front, np.hypot(mid - .165 * k, p[:, 2] - z["waist"] + .045 * k) - .062 * k, 9); seam(o, pk, .0016, .3); bp = np.where(~front, np.maximum(np.abs(mid - .085 * k) - .055 * k, np.abs(p[:, 2] - z["crotch"] - .125 * k) - .060 * k), 9); seam(o, bp, .0018, .3); o.put(gold, .5 * np.exp(-((bp + .004) / .0011) ** 2)); hem_line(o, S, .02); o.put(base + .16, .5 * ss(.006, 0, S["ed"]))
    else:
        w = N(p, .005, 63, 1); o.col *= (1 + .04 * w)[:, None]; seam(o, np.where(front & (p[:, 2] > z["crotch"]), mid, 9), .0018, .28); seam(o, top - .072 * k, .0016, .25); pk = np.where(front, np.abs(mid - .13 * k - .5 * (z["waist"] - .06 * k - p[:, 2])) + 9 * (top > .19 * k) + 9 * (top < .07 * k), 9); seam(o, pk, .0016, .3); hem_line(o, S, .028); seam(o, np.where(mid > .09 * k, np.abs(p[:, 1] - (z["neck"][1] + .012)), 9), .0018, .2)
        if kind == "shorts": c = np.where(mid > .10 * k, np.maximum(np.abs(p[:, 1] - z["neck"][1] - .005) - .065 * k, np.abs(p[:, 2] - z["crotch"] + .08 * k) - .070 * k), 9); seam(o, c, .002, .32); o.col *= (1 + .05 * (c < 0))[:, None]; seam(o, np.where(c < 0, p[:, 2] - z["crotch"] + .045 * k, 9), .002, .3)
        if kind == "trousers": o.put(base * 1.15, .5 * np.exp(-((mid - .10 * k) / .0025) ** 2) * front * (p[:, 2] < z["crotch"]))
    belt = ss(.066 * k, .062 * k, top); 
    if kind in ("shorts", "trousers", "jeans"): o.put(rgb((74, 50, 36)), belt * (kind != "shorts")); o.h += .001 * belt
    wear(o, S, 1.0, 4); return o


def skirt(S, z, sp): p = S["p"]; o = Out(len(p), rgb(sp["cloth"]["skirt"]), 0, .87); d, a, r, _ = cells(p, .030, 21); o.put(rgb((196, 190, 178)), .75 * ss(.0040, .0028, d)); hem_line(o, S, .02); o.put(rgb((196, 160, 110)), .8 * ss(.006, .004, np.abs(S["ed"] - .06))); wear(o, S, .9); return o


def scarf(S, z, sp):
    v = S["v"]; base = rgb(sp["cloth"]["scarf"]); o = Out(len(v), base, 0, .92); a = v[:, 2] + .35 * v[:, 0]; o.put(CREAM * .96, ss(.0, .25, np.sin(a * 2 * math.pi / .075) - .55) * .9); o.put(base * .55, ss(.0, .2, np.sin(a * 2 * math.pi / .075 + 2.2) - .80) * .9); r = N(v * (1, 1, .3), .006, 71, 1); o.col *= (1 + .07 * r)[:, None]; o.h += .0008 * r; return o


def hat(S, z, sp):
    st = sp["hat"]; q = S["p"]; base = rgb(sp["cloth"]["hat"]); o = Out(len(q), base, 0, .82); ph = np.arctan2(q[:, 0], -q[:, 1]); s = np.abs((ph / (math.pi / 3) + .5) % 1 - .5) * math.pi / 3 * .09; up = q[:, 2] > .045
    if st in ("cap", "flatcap", "bucket"): seam(o, np.where(up, s, 9), .0013, .22)
    if st == "cap": f = (q[:, 1] < -.05) & up; u, w = q[:, 0], q[:, 2] - .066; d = np.hypot(u, w); sun = (d < .019) & (w > -.004); rays = (d > .023) & (d < .029) & (w > .0) & (np.abs(np.sin(np.arctan2(w, u) * 6.5)) > .55); o.put(CREAM, (f & (sun | rays)) * 1.0); seam(o, np.where(q[:, 1] < -.105, np.abs((np.hypot(q[:, 0], q[:, 1] + .02) / .012) % 1 - .5) * .012, 9), .0008, .10); o.put(base * .8, ss(.004, .002, np.abs(q[:, 2] - .040)) * .3)
    if st == "visor": b = ss(.003, .001, np.abs(q[:, 2] - .052) - .002) * (q[:, 1] > -.10); o.put(rgb((206, 84, 52)), b)
    if st == "bucket": o.put(base * .82, ss(.002, .0, np.abs(q[:, 2] - .050) - .008) * .9)
    if st == "flatcap": c = np.sin(q[:, 0] * 2 * math.pi / .016) * .5 + np.sin(q[:, 1] * 2 * math.pi / .016) * .5; o.col *= (1 + .16 * c)[:, None]; o.put(rgb((150, 110, 74)), .5 * np.maximum(np.exp(-((((q[:, 0] / .05) + .5) % 1 - .5) * .05 / .0015) ** 2), np.exp(-((((q[:, 1] / .05) + .5) % 1 - .5) * .05 / .0015) ** 2)))
    a = N(q, .02, 81, 2); o.col *= (1 + .07 * a)[:, None]; o.put(base * .7, .35 * ss(.052, .040, q[:, 2]) * ss(.02, .03, q[:, 2])); return o


def glasses(S, z, sp):
    st = sp["glasses"]; col = dict(sun=(26, 24, 26), black=(24, 23, 25), round=(150, 116, 70))[st]; o = Out(len(S["p"]), rgb(col), 0, .32); u = S["uv"]
    lens = (u[:, 1] > .19) & (u[:, 1] < .61)
    if st == "sun": o.put(rgb((58, 40, 34)), lens * ss(.02, -.02, S["rel"][:, 2]) * .9); o.rough[lens] = .12
    return o


def sneaker(S, z, sp):
    p = S["p"]; c = sp["cloth"]; o = Out(len(p), rgb(c["shoes"]), 0, .8); x, y, h = p[:, 0], p[:, 1], S["v"][:, 2]; so = .026 + .006 * ss(0, .06, y); sole = ss(so + .0015, so - .0015, h); lace = ss(.030, .024, np.abs(x)) * ss(-.125, -.115, y) * ss(-.010, -.022, y) * ss(.035, .045, h); o.put(rgb(c["shoes"]) * .82, ss(-.128, -.134, y + .3 * np.abs(x)) * .8); o.col *= (1 - .20 * lace)[:, None]; bar = ss(.15, .45, np.sin(y * 2 * math.pi / .017 + np.sign(x) * np.abs(x) * 18)); o.put(CREAM, lace * bar * .95); o.h += .0015 * lace * bar
    st = np.abs(np.abs(x) - .0) * 0 + np.abs(y + .035 + .55 * (h - .055)); side = (np.abs(x) > .024) & (h < .085); o.put(CREAM * .96, ss(.0085, .0065, st) * side * .95); seam(o, np.where(h < .09, np.abs(y - .035 - .3 * (h - .05)), 9), .0014, .2)
    o.put(rgb(c["sole"]), sole); o.put(rgb(c["sole"]) * .72, sole * ss(.0016, .0008, np.abs(h - so * .62))); o.put(rgb((150, 124, 94)), np.clip(.30 * ss(.045, .0, h) * (.6 + .6 * N(S["v"], .02, 91, 2)), 0, 1)); return o


def sandal(S, z, sp): o = Out(len(S["p"]), rgb(sp["cloth"]["sole"]), 0, .85); o.put(rgb((196, 160, 116)), ss(.022, .025, S["v"][:, 2]) * .8); return o


# ------------------------------------------------------------------------------------------------ props
def sign(S, z, sp):
    p = S["p"]; back = p[:, 1] > .5; edge = p[:, 1] > 1.5; q = np.stack([p[:, 0], 0 * p[:, 0], p[:, 2]], 1); card = rgb((186, 146, 98)); o = Out(len(p), card, 0, .92); o.col *= (1 + .05 * N(q, .05, 101, 3) + .025 * np.sin(p[:, 0] * 2 * math.pi / .0085))[:, None]
    im = text((1024, 714), [("GO", .265, .275, .43, 6), ("GO", .735, .265, .43, -4), ("GO", .50, .725, .45, 3)]); wob = N(q, .02, 103, 2) * .003; u, w = (p[:, 0] + wob) / .66 + .5, p[:, 2] / .46 + .5; a = sample(im, u, w); fat = sample(np.asarray(Image.fromarray((im * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(17)).filter(ImageFilter.GaussianBlur(1.5)), float) / 255, u, w); f = ~back
    o.put(CREAM, f * fat * .95); c = np.where((w < .50)[:, None], rgb((222, 128, 30)), np.where((u < .5)[:, None], rgb((206, 60, 38)), rgb((30, 92, 138)))); stroke = .86 + .14 * ss(-.6, .3, N(q * (1, 1, 3), .02, 105, 2)); o.put(c, f * a * stroke); un = np.min([np.abs(p[:, 2] + .10 + .035 * j + .25 * (np.abs(p[:, 0]) - .25) * (j - 1)) for j in range(3)], 0) - .006; o.put(rgb((40, 36, 36)), f * ss(.002, -.001, un) * (np.abs(np.abs(p[:, 0]) - .252) < .036) * .9)
    b = np.maximum(np.abs(p[:, 0]) - .33, np.abs(p[:, 2]) - .23); o.col *= (1 - .18 * ss(-.012, 0, b))[:, None]; o.put(card * .75, edge * 1.0); t = back & ~edge & (np.abs(p[:, 2] % .16 - .08) < .022) & (np.abs(p[:, 0]) < .11); o.put(rgb((168, 170, 168)), t * .9); return o


def flag(S, z, sp):
    p = S["p"]; x, y = p[:, 0] / .40, p[:, 2] / .26; o = Out(len(p), rgb((38, 104, 118)), 0, .85); d = np.hypot((x - .5) * .40, (y - .40) * .26); o.put(rgb((244, 170, 52)), ss(.074, .072, d) * (y > .40)); an = np.arctan2((y - .40) * .26, (x - .5) * .40); o.put(rgb((244, 170, 52)), ((d > .085) & (d < .108) & (y > .41) & (np.abs(np.sin(an * 5.5)) > .62)) * 1.0); w = .40 + .022 * np.sin(x * 14)
    o.put(CREAM, (y < w - .02) * 1.0); o.put(rgb((38, 104, 118)), ((y < w - .12) & (y > w - .24)) * 1.0); o.put(CREAM * .9, ss(.03, .025, x)); wear(o, S, .5); return o


def phone(S, z, sp):
    p = S["p"]; o = Out(len(p), rgb((34, 36, 42)), 0, .30); u = S["uv"]; face = (u[:, 1] < .5) * 0 + np.abs(S["ln"][:, 1]); back = S["ln"][:, 1] < -.5; scr = S["ln"][:, 1] > .5; o.put(rgb((96, 150, 176)), scr * (np.abs(p[:, 0]) < .033) * (np.abs(p[:, 2]) < .073)); o.put(rgb((190, 150, 96)), scr * (np.abs(p[:, 0]) < .033) * (p[:, 2] < -.01) * (p[:, 2] > -.073)); cam = np.maximum(np.abs(p[:, 0] + .016), np.abs(p[:, 2] - .056)); o.put(rgb((60, 64, 72)), back * ss(.0165, .0150, cam)); o.put(rgb((8, 8, 12)), back * ss(.0068, .0058, np.hypot(np.abs(p[:, 0] + .016) - .0, np.abs(p[:, 2] - .056) - .0078))); return o


def bell(S, z, sp): o = Out(len(S["v"]), rgb((176, 130, 72)), 0, .42); a = N(S["v"], .02, 111, 3); o.col *= (1 + .12 * a)[:, None]; o.put(rgb((96, 72, 48)), ss(.2, .7, a) * .5); h = S["p"][:, 2]; o.put(rgb((206, 74, 44)), ss(.002, 0, np.abs(h + .075) - .010)); return o


def foam(S, z, sp):
    p = S["p"]; o = Out(len(p), rgb(sp["cloth"]["prop"]), 0, .93); red = rgb((186, 50, 36)); f = p[:, 1] > 0; x, y = p[:, 0], p[:, 2] - .005; d = np.hypot(x, y); sun = (d < .042) & (y > 0); rays = (d > .050) & (d < .064) & (y > .004) & (np.abs(np.sin(np.arctan2(y, x) * 5.5)) > .6); road = (y < -.006) & (np.abs(x) < .012 - y * .75) & (y > -.052) & (np.abs(x) > .004); o.put(red, (sun | rays | road) * (np.abs(S["ln"][:, 1]) > .4) * 1.0); o.put(red, ss(.003, .0, np.abs(p[:, 2] + .118) - .016)); a = N(p, .008, 121, 2); o.col *= (1 + .045 * a)[:, None]; o.h += .0006 * a; wear(o, S, .5); return o


def wood(S, z, sp): o = Out(len(S["v"]), rgb((190, 152, 104)), 0, .85); o.col *= (1 + .12 * N(S["v"] * (1, 1, .1), .004, 131, 2))[:, None]; return o


KINDS = dict(skin=skin, eye=eye, teeth=flat((240, 234, 220), .3, 0, .1), inner=flat((62, 22, 22), .5), tongue=flat((138, 62, 60), .45), hair=hair, beard=beard, shirt=shirt, bodice=dress, dress_skirt=dress, hood=hood, collar=collar, shorts=pants, jeans=pants, denim=pants, trousers=pants, skirt=skirt, scarf=scarf, hat=hat,
             glasses=glasses, gold=flat((212, 168, 84), .3), sneaker=sneaker, sandal=sandal, sign=sign, flag=flag, phone=phone, bell=bell, leather=flat((92, 60, 40), .7), foam=foam, wood=wood)
