"""Old board-formed concrete, 3 m tile, 1024 (u along the boards, v up): sixteen boards with their own grain, broken fins along
the seams, air holes, a cold joint, plugged tie holes, worn patches where the stone shows, run-off stains and pale lime.

    concrete.py build
"""
from texlib import *
from packing import pack_discs

T = 3.0
N = int(os.environ.get("TEX_N", 2048))        # TEX_N=1024: quick trial into DK_WORK/prev
HRANGE = 0.024


def cells_of(n, rng, lo, hi):
    w = rng.uniform(lo, hi, n); w *= T / w.sum()
    return np.concatenate([[0], np.cumsum(w)])[:-1], w


def build():
    rng = np.random.default_rng(2024); px = T / N; u, v = grid(N); x, y = u * T, v * T
    # ---- boards: rows of uneven width, each row butted from two or three lengths
    B = 16; y0, bw = cells_of(B, rng, 0.150, 0.225); wv = (y + 0.0016 * band(N, 2, 14, 1.2, 1)) % T
    row = (np.searchsorted(y0, wv.ravel(), side="right") - 1).reshape(N, N) % B; yb = wv - y0[row]; W = bw[row]
    cut = np.sort(rng.uniform(0, T, (B, 2)), 1); cut[:, 1] = np.where(cut[:, 1] - cut[:, 0] < 0.7, cut[:, 0] + rng.uniform(0.9, 1.7, B), cut[:, 1])
    d0, d1 = (x - cut[row, 0]) % T, (x - cut[row, 1]) % T; first = d0 < d1; pc = row * 2 + first; xb = np.where(first, d0, d1)
    ln = np.where(first, (cut[row, 1] - cut[row, 0]) % T, (cut[row, 0] - cut[row, 1]) % T)
    P = B * 2; g = lambda s, seed: np.random.default_rng(seed).normal(0, s, P).astype(np.float32)[pc]
    # ---- the print of the wood: rings of a flat-sawn board, wavy, with a knot here and there
    pith = np.random.default_rng(3).uniform(-0.6, 1.6, P)[pc] * W; deep = np.abs(np.random.default_rng(4).normal(0.02, 0.05, P))[pc] + 0.012
    taper = np.random.default_rng(5).normal(0, 0.030, P)[pc]
    q = deep + taper * xb + 0.010 * band(N, 2, 7, 1.4, 6) + 0.0035 * band(N, 6, 30, 1.2, 7); r = np.sqrt(q * q + (yb - pith + 0.0030 * band(N, 2, 20, 1.2, 8)) ** 2)
    kn = np.zeros((N, N), np.float32); r2 = np.random.default_rng(9); ky, kx, ok = pack_discs(np.full(9, 0.40), T, 1.0, 400, 2)
    for a, b in zip(kx[ok], ky[ok]):
        s = r2.uniform(0.010, 0.020); dx, dy = (x - a + T / 2) % T - T / 2, (y - b + T / 2) % T - T / 2
        d = np.sqrt((dx / 1.5) ** 2 + dy ** 2); r += 0.030 * np.exp(-(d / (2.4 * s)) ** 2) * np.sign(yb - pith + 1e-6); kn = np.maximum(kn, smooth(1.15, 0.85, d / s))
    sp = np.random.default_rng(10).uniform(0.0075, 0.0135, P)[pc]; ph = r / sp; fr = ph - np.floor(ph)
    ring = np.random.default_rng(11).uniform(0.25, 1.0, 4096)[(np.floor(ph).astype(np.int64) + pc * 37) % 4096]
    late = smooth(0.35, 0.86, fr) * smooth(1.0, 0.92, fr) * ring                                 # hard late wood stands proud on the board, so it dents the wall
    fib = spectral_noise(N, lambda fx, fy: np.exp(-(fx / 26.0) ** 2) * (1 - np.exp(-(fy / 90.0) ** 2)) * np.exp(-(fy / 620.0) ** 2), 12)
    pr = np.random.default_rng(13).uniform(0.35, 1.25, P)[pc] * np.clip(0.8 + 0.5 * band(N, 2, 9, 1.0, 14), 0.1, 1.5)  # some boards were smooth
    h = -0.00135 * late * pr - 0.00024 * fib * pr - 0.0009 * kn * pr
    cup = (2 * yb / W - 1) ** 2
    h += g(0.0017, 15) + g(0.0018, 16) * (yb / W - 0.5) + g(0.0009, 17) * cup + 0.0011 * band(N, 1.5, 6, 1.5, 18)
    # ---- seams: a slot of grout pressed out, then partly knocked off
    ds = np.minimum(yb, W - yb); de = np.minimum(xb, ln - xb); seam = np.minimum(ds, de + 0.0006)
    alive = smooth(-0.1, 0.7, band(N, 6, 60, 0.9, 19) + np.random.default_rng(20).normal(0, 0.6, B)[np.where(yb < W / 2, row, (row + 1) % B)])
    fin = smooth(0.0040, 0.0008, seam + 0.0006 * band(N, 60, 400, 0.6, 21)); h += (0.0034 * alive - 0.0016 * (1 - alive)) * fin
    # ---- air holes
    n = 2600; rd = np.sort(np.clip(rng.lognormal(math.log(0.0017), 0.62, n), 0.0008, 0.0085))[::-1]; cx, cy, ok = pack_discs(rd + 0.004, T, 1.0, 100, 4)
    holes = np.zeros((N, N), np.float32)
    for a, b, s in zip(cx[ok], cy[ok], rd[ok]):
        R = int(s * 2.2 / px) + 2; i, j = int((1 - b / T) * N), int(a / px); I = np.ix_(np.arange(i - R, i + R + 1) % N, np.arange(j - R, j + R + 1) % N)
        dx, dy = (np.arange(j - R, j + R + 1) + 0.5)[None] * px - a, T - (np.arange(i - R, i + R + 1) + 0.5)[:, None] * px - b
        e = rng.uniform(0.6, 1.0); t = rng.uniform(0, np.pi); p, q_ = dx * math.cos(t) + dy * math.sin(t), (dy * math.cos(t) - dx * math.sin(t)) / e
        an = np.arctan2(q_, p); d = np.hypot(p, q_) / (s * (1 + 0.18 * np.cos(2 * an + rng.uniform(0, 6)) + 0.12 * np.cos(3 * an + rng.uniform(0, 6))))
        holes[I] = np.maximum(holes[I], np.sqrt(np.clip(1 - d ** 3, 0, 1)) * min(s * rng.uniform(0.7, 1.3), 0.0055))
    h -= holes
    # ---- cold joint between two pours, with a rough lip and a few honeycombed pockets under it
    cj = (y - 1.93 - 0.012 * band(N, 1.2, 6, 1.5, 22) - 0.0022 * band(N, 12, 160, 1.0, 23) + T / 2) % T - T / 2
    h += 0.0016 * smooth(-0.0025, 0.0025, cj) * np.exp(-np.maximum(cj, 0) / 0.10) - 0.0022 * smooth(0.0042, 0.001, np.abs(cj)) * smooth(-0.7, 0.8, band(N, 4, 40, 1.0, 24))
    f1, f2, ci = worley(N, 290, 25, 1.0, warp((u, v), 0.0012 * band(N, 20, 200, 0.8, 38), 0.0012 * band(N, 20, 200, 0.8, 39))); sr = np.random.default_rng(26).random(290 * 290)[ci]
    comb = smooth(2.05, 2.9, band(N, 6, 26, 1.3, 27) + 1.15 * np.exp(-((cj + 0.045) / 0.05) ** 2) + 0.35 * np.exp(-(ds / 0.02) ** 2) + 0.25 * band(N, 60, 300, 0.6, 56)); bump = np.sqrt(np.clip(1 - (f1 / (0.36 + 0.34 * sr)) ** 2, 0, 1))
    h += comb * (-0.0050 + 0.0055 * bump * (0.5 + 0.5 * sr))
    # ---- paste worn thin: sand and small stone show through
    worn = smooth(0.7, 1.9, band(N, 5, 24, 1.3, 28) + 0.25 * band(N, 60, 300, 0.5, 29)) * (1 - comb); stone = worn * (sr > 0.45) * smooth(0.50, 0.40, f1)
    h += -0.0011 * worn + 0.0014 * stone * bump
    # ---- tie holes on the formwork grid, plugged with mortar
    tie = np.zeros((N, N), np.float32); lip = np.zeros((N, N), np.float32); r3 = np.random.default_rng(30)
    for i in range(2):
        for j in range(3):
            a, b = 0.38 + 1.5 * i + r3.normal(0, 0.008), 0.47 + 1.0 * j + r3.normal(0, 0.008); d = np.hypot((x - a + T / 2) % T - T / 2, (y - b + T / 2) % T - T / 2) + 0.0008 * band(N, 60, 300, 0.6, 31)
            dp = r3.uniform(0.0008, 0.0042); h = np.where(d < 0.0135, -dp + 0.0003 * band(N, 100, 500, 0.4, 32), h); lip = np.maximum(lip, smooth(0.0036, 0.0008, np.abs(d - 0.0140))); tie = np.maximum(tie, smooth(0.0145, 0.0125, d))
    h -= 0.0012 * lip
    # ---- hair cracks
    f1b, f2b, _ = worley(N, (5, 4), 33, 1.0, warp((u, v), 0.010 * band(N, 4, 120, 1.2, 34), 0.010 * band(N, 4, 120, 1.2, 35)))
    hair = smooth(0.0085, 0.0015, f2b - f1b) * smooth(0.3, 0.9, band(N, 2, 8, 1.2, 36)); h -= 0.0010 * hair
    h += 0.00013 * band(N, 200, 1000, 0.1, 37)
    h = highpass_gain(h, 1.2, T, 0.2).astype(np.float32); assert np.isfinite(h).all()

    # ---------------------------------------------------------------- colour
    c = np.broadcast_to(rgb8(158, 148, 131)[None, None], (N, N, 3)).copy()
    c *= np.exp(g(0.060, 40) + 0.05 * band(N, 8, 60, 1.0, 41) + 0.05 * band(N, 200, 900, 0.1, 42) + 0.035 * band(N, 60, 240, 0.5, 43) - 0.10 * late * pr - 0.03 * fib * pr)[..., None]
    c *= np.exp((g(0.5, 44) + 0.6 * band(N, 3, 14, 1.2, 45))[..., None] * np.array([0.016, 0.0, -0.030]))
    c = mix(c, c * np.array([0.955, 0.96, 0.975]), (0.6 * smooth(-0.004, 0.004, cj) * np.exp(-np.maximum(cj, 0) / 0.6))[..., None])
    st = spectral_noise(N, lambda fx, fy: (1 - np.exp(-(fx / 9.0) ** 4)) * np.exp(-(fx / 130.0) ** 2) * np.maximum(fx, 5) ** -0.9 * np.exp(-(fy / 3.4) ** 2), 46)
    run = smooth(0.7, 2.7, st + 0.35 * band(N, 20, 200, 0.8, 47)) * smooth(-0.3, 1.3, band(N, 1.5, 7, 1.2, 48))
    c = mix(c, c * (rgb8(98, 92, 78) / rgb8(158, 148, 131))[None, None], (0.60 * run)[..., None])         # dark run-off
    lime = smooth(1.5, 3.1, -st + 0.45 * band(N, 24, 240, 0.8, 49) + 1.5 * np.exp(-np.clip(-cj, 0, 9) / 0.14) * (cj < 0.004)) * (1 - run)
    c = mix(c, rgb8(196, 190, 174)[None, None], (0.52 * lime)[..., None])
    rs = np.zeros((N, N), np.float32)
    for a, b, s in ((0.38, 1.47, 0.34), (1.88, 0.47, 0.22)):
        dx, dy = (x - a + 0.004 * band(N, 4, 40, 1.2, 50) + T / 2) % T - T / 2, (b - y + T / 2) % T - T / 2
        rs = np.maximum(rs, np.exp(-(dx / 0.0085) ** 2) * smooth(-0.004, 0.012, dy) * np.exp(-np.maximum(dy, 0) / s) * np.clip(0.8 + 0.4 * band(N, 60, 300, 0.6, 51), 0, 1))
    c = mix(c, c * (rgb8(150, 104, 66) / rgb8(158, 148, 131))[None, None], (0.55 * rs)[..., None])
    c = mix(c, rgb8(172, 164, 146)[None, None] * np.exp(0.06 * band(N, 100, 500, 0.4, 52))[..., None], (0.75 * tie)[..., None])
    sc = np.stack([rgb8(*q) for q in ((150, 128, 100), (126, 120, 110), (168, 152, 126), (108, 98, 86), (184, 176, 160))])[np.random.default_rng(53).integers(0, 5, 290 * 290)[ci]]
    c = mix(c, sc, (0.80 * np.maximum(stone, comb * smooth(0.6, 0.45, f1)))[..., None]); c = mix(c, c * 0.80, (worn * (1 - stone))[..., None] * 0.5)
    dirt = np.clip(0.75 * smooth(0, 0.0022, holes) + 0.50 * lip + 0.55 * hair + 0.55 * comb * (1 - bump) + 0.45 * fin * (1 - alive) + 0.5 * smooth(0.0035, 0.0008, np.abs(cj)), 0, 1)
    c = mix(c, rgb8(84, 76, 64)[None, None], (0.62 * dirt)[..., None]); c = mix(c, rgb8(178, 171, 156)[None, None], (0.35 * fin * alive)[..., None])
    rough = 0.80 + g(0.025, 54) + 0.02 * band(N, 60, 400, 0.4, 55) + 0.08 * worn + 0.10 * comb + 0.05 * dirt - 0.05 * run + 0.06 * lime

    f = N // 1024; sx, su = soft_limit(*slopes(h, px), 1.1); L = 1 / np.sqrt(1 + sx ** 2 + su ** 2)
    n = np.dstack([down(-sx * L, f), down(-su * L, f), down(L, f)]); l_ = np.linalg.norm(n, axis=2)
    R = np.clip(np.clip(down(rough.astype(np.float32), f), 0.5, 0.96) ** 4 + 0.3 * (1 - l_) / l_, 0, 1) ** 0.25
    c = down(np.clip(c, 1e-3, 1).astype(np.float32), f); c = tame(flatten_color(c, 1.1, T, 0.25), T, (0.04, 0.09, 0.18), 1.1, 1.9); c = match_mean(c, (156, 146, 129))
    save_set("concrete", T, c, down(h, f), -n[..., 0] / n[..., 2], -n[..., 1] / n[..., 2], R, HRANGE, quality=82, levels=80, nq=82)


if __name__ == "__main__":
    build()
