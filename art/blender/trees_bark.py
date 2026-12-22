"""Bark maps with real fissure depth.  One 1024 map per species holds two strips that each tile on their own:

    u 0 .. 0.6875  old bark (deep furrows and plates), about 0.8 m wide
    u 0.6875 .. 1  young bark (smooth, lenticels, lichen), about 0.3 m wide

A height field in metres is built first; colour, normal, roughness and occlusion all come from it.
    python art/blender/trees_bark.py oak   -> $DK_WORK/bark_oak_{b.webp,n.jpg,o.jpg}, preview bark_oak.png
"""
from trees_lib import *
import dk
from trees_twigs import lin, enc

S = 1024
W_OLD = 704


@njit(cache=True, parallel=True, fastmath=True)
def horizon_ao(h, px, dirs=12, reach=40):
    """Sky visibility of a height field (metres) that wraps in both axes; px = metres per texel."""
    H, W = h.shape; out = np.zeros((H, W), np.float32)
    for y in prange(H):
        for x in range(W):
            s = 0.0
            for d in range(dirs):
                a = d / dirs * 2 * math.pi; dx, dy = math.cos(a), math.sin(a); m = 0.0; t = 1.0
                while t < reach:
                    q = (h[int(y + dy * t) % H, int(x + dx * t) % W] - h[y, x]) / (t * px)
                    if q > m:
                        m = q
                    t *= 1.28
                s += 1 - m / math.sqrt(1 + m * m)
            out[y, x] = s / dirs
    return out


def wf(w, h, cx, cy, amt, seed, oct=3, base=(3, 3)):
    """Warp field in cells, common to every layer that uses the same seed so that details follow the plates."""
    return fbm(w, h, *base, oct, 0.55, seed) * amt * cx / base[0], fbm(w, h, *base, oct, 0.55, seed + 9) * amt * cy / base[1]


def oak_old(w, h):
    """Broad flat ridges split by deep, ragged furrows, broken across into blocks; flaky, fibrous tops."""
    fib = fbm(w, h, 26, 6, 6, 0.62, 13, wf(w, h, 26, 6, 0.12, 1)); big = fbm(w, h, 3, 3, 3, 0.5, 31); fine = fbm(w, h, 110, 90, 3, 0.6, 37); rag = fbm(w, h, 30, 22, 5, 0.62, 33)
    f1, f2, cid = worley(w, h, 11, 4, 1, wf(w, h, 11, 4, 0.34, 1)); wid = 0.75 + 0.9 * fbm(w, h, 5, 5, 2, 0.5, 23)      # furrows open and close along their length
    e = (f2 - f1) + 0.20 * rag + 0.10 * fib; v1 = smoothstep(-0.01, 0.36 * np.clip(wid, 0.35, 1.5), e)                 # V-shaped cut with a raw edge
    n1 = np.abs(fbm(w, h, 6, 2, 3, 0.45, 21, wf(w, h, 6, 2, 0.25, 1))) + 0.05 * rag; v2 = smoothstep(-0.005, 0.11 * np.clip(wid, 0.4, 1.4), n1)
    fur = np.minimum(v1, 0.30 + 0.70 * v2)
    n3 = np.abs(fbm(w, h, 13, 12, 5, 0.6, 5, wf(w, h, 13, 12, 0.3, 2))); crack = 1 - (1 - smoothstep(0.0, 0.05, n3)) * smoothstep(-0.05, 0.25, fbm(w, h, 7, 6, 3, 0.5, 6))
    k1, k2, kid = worley(w, h, 34, 26, 9, wf(w, h, 34, 26, 0.5, 3)); chip = smoothstep(-0.05, 0.35, k2 - k1 + 0.3 * rag)
    lay = fbm(w, h, 11, 14, 4, 0.6, 39) * 3.4; lay = (np.floor(lay) + smoothstep(0.0, 0.25, lay - np.floor(lay))) / 3.4     # flaking layers
    H = fur ** 0.75 * (0.76 + 0.18 * cid + 0.16 * big) * (0.86 + 0.14 * crack) + (0.085 * (kid - 0.5) * chip + 0.09 * lay + 0.13 * fib) * (0.25 + 0.75 * fur) + 0.045 * rag * fur + 0.030 * fine
    return H * 0.023, dict(fur=fur, crack=crack, chip=chip, cid=cid, gid=kid, kid=kid, fib=fib, big=big, fine=fine, lay=lay)


def oak_young(w, h):
    """Smooth grey skin: shallow wrinkles, hairline splits, rows of lenticels, crusts of lichen."""
    big = fbm(w, h, 3, 9, 4, 0.55, 43); fib = fbm(w, h, 16, 18, 5, 0.6, 47, wf(w, h, 16, 18, 0.2, 4)); split = np.abs(fbm(w, h, 5, 5, 4, 0.5, 45, wf(w, h, 5, 5, 0.3, 5)))
    crack = 1 - (1 - smoothstep(0.0, 0.035, split)) * smoothstep(0.02, 0.3, fbm(w, h, 4, 10, 3, 0.5, 49))
    l1, l2, lid = worley(w, h, 13, 84, 53, None, 0.9); l1 = np.where(lid > 0.6, l1, 9); len_ = smoothstep(0.34, 0.12, l1)
    fine = fbm(w, h, 70, 220, 3, 0.6, 59); wr = fbm(w, h, 4, 70, 3, 0.55, 61, wf(w, h, 4, 70, 0.04, 6))
    H = 0.62 + 0.12 * big + 0.09 * fib + 0.06 * wr - 0.15 * (1 - crack) + 0.07 * len_ + 0.03 * fine
    return H * 0.011, dict(crack=crack, big=big, fib=fib, len=len_, fine=fine, wr=wr)


def cyp_old(w, h):
    """Monterey cypress: long fibrous strips that part and rejoin, weathered grey outside, red brown in the splits."""
    fib = fbm(w, h, 60, 5, 5, 0.65, 77, wf(w, h, 60, 5, 0.06, 7)); rag = fbm(w, h, 44, 14, 4, 0.6, 81)
    f1, f2, cid = worley(w, h, 15, 3, 71, wf(w, h, 15, 3, 0.30, 7)); e = f2 - f1 + 0.42 * fib + 0.20 * rag            # strips end in splinters, not in a soft seam
    n1 = np.abs(fbm(w, h, 10, 2, 3, 0.5, 73, wf(w, h, 10, 2, 0.2, 7))); n2 = np.abs(fbm(w, h, 24, 3, 3, 0.55, 75, wf(w, h, 24, 3, 0.15, 7)))
    fur = np.minimum(smoothstep(-0.01, 0.13, e), smoothstep(0.0, 0.055, n1 + 0.03 * fib)); strand = smoothstep(0.0, 0.09, n2)
    big = fbm(w, h, 3, 3, 3, 0.5, 79); fine = fbm(w, h, 160, 40, 3, 0.6, 83)
    H = fur ** 0.8 * (0.72 + 0.26 * cid + 0.14 * big) * (0.80 + 0.20 * strand) + 0.16 * fib + 0.035 * fine
    return H * 0.015, dict(fur=fur, crack=strand, chip=strand, cid=cid, gid=cid, kid=cid, fib=fib, big=big, fine=fine, lay=0 * fib)


def patches(w, h, cx, cy, seed, lo, hi):
    return smoothstep(lo, hi, fbm(w, h, cx, cy, 6, 0.62, seed))


def colour_old(f, w, h, pal):
    d = f["fur"]; t = np.clip(d ** 1.1, 0, 1)[..., None]
    plate = lerp(pal["mid"], pal["top"], np.clip(0.5 + 0.55 * f["big"] + 0.5 * (f["cid"] - 0.5) + 0.9 * f["fib"] + 0.5 * f["lay"], 0, 1)[..., None])
    c = lerp(pal["deep"], plate, t); edge = np.exp(-((d - 0.45) / 0.2) ** 2)[..., None]; c = lerp(c, pal["inner"], 0.42 * edge)
    c = c * ((0.70 + 0.30 * f["crack"]) * (0.92 + 0.08 * f["chip"]))[..., None] * np.exp(0.55 * f["fib"] + 0.22 * (f["gid"] - 0.5) + 0.14 * (f["kid"] - 0.5) + 0.60 * f["fine"])[..., None]
    li = patches(w, h, 5, 6, 91, 0.10, 0.24) * smoothstep(0.6, 0.95, d); c = lerp(c, pal["lichen"] * np.exp(0.6 * f["fine"])[..., None], 0.55 * li[..., None])
    mo = patches(w, h, 3, 4, 95, 0.16, 0.34) * smoothstep(0.2, 0.7, d); c = lerp(c, pal["moss"] * np.exp(0.6 * f["fine"])[..., None], 0.22 * mo[..., None])
    return c, np.clip(0.90 - 0.08 * d + 0.10 * f["fib"] + 0.1 * f["fine"], 0.6, 0.98)


def colour_young(f, w, h, pal):
    c = lerp(pal["y_dark"], pal["y_light"], np.clip(0.5 + 0.8 * f["big"] + 0.9 * f["fib"] + 0.3 * f["wr"], 0, 1)[..., None]) * np.exp(0.5 * f["fine"] + 0.3 * f["fib"])[..., None]
    li = patches(w, h, 4, 12, 97, 0.08, 0.17); c = lerp(c, pal["lichen"] * np.exp(0.5 * f["fine"])[..., None], 0.6 * li[..., None])
    dk_ = patches(w, h, 5, 14, 99, 0.10, 0.25); c = lerp(c, pal["y_dark"] * 0.78, 0.5 * dk_[..., None])
    c = lerp(c, pal["deep"], (0.5 * (1 - f["crack"]))[..., None]) * (1 + 0.16 * f["len"][..., None])
    return c, np.clip(0.80 + 0.12 * f["fib"] + 0.08 * f["fine"], 0.55, 0.95)


PAL = dict(
    oak=dict(top=lin(140, 126, 107), mid=lin(104, 91, 75), deep=lin(44, 37, 31), inner=lin(92, 66, 48), lichen=lin(150, 148, 126), moss=lin(90, 92, 54), y_light=lin(140, 130, 114), y_dark=lin(98, 87, 72)),
    cypress=dict(top=lin(156, 143, 125), mid=lin(120, 105, 88), deep=lin(54, 43, 35), inner=lin(108, 72, 50), lichen=lin(168, 164, 138), moss=lin(160, 120, 60), y_light=lin(134, 118, 98), y_dark=lin(96, 80, 64)))


def make(kind, out):
    wo, wy = W_OLD, S - W_OLD; pal = PAL[kind]; rows = []
    old, fo = (oak_old if kind == "oak" else cyp_old)(wo, S); yng, fy = oak_young(wy, S)
    for H, f, w, px, col in ((old, fo, wo, 0.8 / wo, colour_old), (yng, fy, wy, 0.30 / wy, colour_young)):
        c, ro = col(f, w, S, pal); ao = horizon_ao(H.astype(np.float32), px); ao = np.clip((ao - 0.12) / 0.80, 0, 1)
        n = dk.normal_from_height(H / px, 1.0); c = c * (0.72 + 0.28 * ao[..., None])
        rows.append((c, n, ro, ao, H))
    C, N, Ro, AO, Hh = [np.concatenate([rows[0][k], rows[1][k]], 1) for k in range(5)]
    dk.save_img(f"{out}/bark_{kind}_b.webp", enc(np.clip(C, 0.012, 0.86)), 80)
    dk.save_normal(f"{out}/bark_{kind}_n.jpg", N, 60)
    from PIL import Image
    orm = np.stack([AO, Ro, 0 * Ro], -1); half = orm.reshape(S // 2, 2, S // 2, 2, 3).mean((1, 3)); dk.save_img(f"{out}/bark_{kind}_o.jpg", half, 70)
    return C, N, Ro, AO, Hh


if __name__ == "__main__":
    from PIL import Image
    t = time.time(); out = os.environ["DK_WORK"]
    for kind in sys.argv[1:] or ["oak", "cypress"]:
        C, N, Ro, AO, Hh = make(kind, out)
        L = norm(np.array([-0.75, 0.25, 0.45])); d = np.clip((N * L).sum(-1), 0, 1)[..., None]      # raking low sun
        lit = enc(C * (0.35 * AO[..., None] * np.array([0.7, 0.85, 1.2]) + 1.9 * d * np.array([1, .78, .5])))
        im = np.concatenate([enc(C), lit, np.repeat(AO[..., None], 3, 2)], 1); Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(f"{out}/bark_{kind}.png")
        print(kind, "%.1fs" % (time.time() - t), "mean sRGB", (enc(C[:, :W_OLD]).mean((0, 1)) * 255).round(), (enc(C[:, W_OLD:]).mean((0, 1)) * 255).round(),
              [os.path.getsize(f"{out}/bark_{kind}_{k}") // 1024 for k in ("b.webp", "n.jpg", "o.jpg")], "KB")
