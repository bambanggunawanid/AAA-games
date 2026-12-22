"""Dry beach sand, 3 m tile, 1024: wind ripples 8 to 9 cm apart whose crests wander, fork and die out, coarse pale grain on the
crests, dark heavy grain in the troughs, shell crumbs, a few bits of dry weed.

    sand.py build
"""
from texlib import *
from packing import pack_discs

T = 3.0
N = int(os.environ.get("TEX_N", 2048))        # TEX_N=1024: quick trial into DK_WORK/prev
HRANGE = 0.030
WIND = math.radians(24)                                                    # from the u axis; crests run across it


def ripples():
    """Phase and strength of a narrow band of waves.  Where waves of slightly different length meet the strength falls to zero
    and the phase has a fork, which is exactly how sand ripples join."""
    rng = np.random.default_rng(12); k0 = T / 0.086
    fy, fx = np.meshgrid(-np.fft.fftfreq(N, 1 / N), np.fft.fftfreq(N, 1 / N), indexing="ij")      # rows run down, v runs up
    f = np.hypot(fx, fy); a = np.angle(np.exp(1j * (np.arctan2(fy, fx) - WIND)))
    amp = np.exp(-((f - k0) / (0.150 * k0)) ** 2 - (a / 0.21) ** 2)
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amp)
    s = np.abs(z); return np.angle(z).astype(np.float32), (s / s.mean()).astype(np.float32)


def blobs(n, rmin, rmax, rng, gap, seed):
    """Small rounded pieces: height cap, index map."""
    px = T / N; r = np.sort(np.exp(rng.uniform(math.log(rmin), math.log(rmax), n)))[::-1]
    x, y, ok = pack_discs(r + gap, T, 1.0, 100, seed); x, y, r = x[ok], y[ok], r[ok]
    cap = np.zeros((N, N), np.float32); idx = -np.ones((N, N), np.int32)
    for k in range(len(r)):
        R = int(r[k] * 1.7 / px) + 2; cx, cy = int(x[k] / px), int((1 - y[k] / T) * N)
        gx, gy = np.arange(cx - R, cx + R + 1), np.arange(cy - R, cy + R + 1); I = np.ix_(gy % N, gx % N)
        dx, dy = (gx + 0.5)[None] * px - x[k], T - (gy + 0.5)[:, None] * px - y[k]
        a = rng.uniform(0, np.pi); e = rng.uniform(0.45, 0.95); p = dx * math.cos(a) + dy * math.sin(a); q = (-dx * math.sin(a) + dy * math.cos(a)) / e
        ang = np.arctan2(q, p); d = np.hypot(p, q) / (r[k] * (1 + 0.16 * np.cos(2 * ang + rng.uniform(0, 6)) + 0.10 * np.cos(3 * ang + rng.uniform(0, 6)) + 0.06 * np.cos(5 * ang + rng.uniform(0, 6))))
        c = np.where(d < 1, np.sqrt(np.clip(1 - d ** 2.6, 0, 1)), 0) * r[k] * rng.uniform(0.35, 0.75)
        m = c > cap[I]; cap[I] = np.where(m, c, cap[I]); idx[I] = np.where(m, k, idx[I])
    return cap, idx, len(r)


def build():
    rng = np.random.default_rng(77); px = T / N
    ph, st = ripples(); t = ph / (2 * np.pi) + 0.5
    t = (t + 0.020 * band(N, 60, 300, 0.8, 1)) % 1.0
    w = 0.67                                                               # long windward slope, short lee slope
    prof = np.where(t < w, (0.5 - 0.5 * np.cos(np.pi * np.clip(t / w, 0, 1))) ** 0.85, 0.5 + 0.5 * np.cos(np.pi * np.clip((t - w) / (1 - w), 0, 1)))
    prof = blur(prof, 1.6)
    size = np.clip(st, 0, 1.25) ** 0.55 * np.clip(0.92 + 0.16 * band(N, 3, 12, 1.2, 2), 0.5, 1.3)
    h = 0.0062 * (prof - 0.45) * size
    h += 0.0016 * band(N, 5, 18, 1.4, 3) + 0.00042 * band(N, 30, 150, 1.0, 4)
    g1 = band(N, 260, 1000, 0.0, 5); g2 = band(N, 120, 420, 0.2, 6)
    h += 0.00020 * g1 + 0.00016 * g2
    # coarse grain gathers on the crests, dark heavy grain in the lee
    crest = prof * np.clip(size, 0, 1); lee = smooth(0.70, 0.90, t) * smooth(1.0, 0.94, t) * np.clip(size, 0, 1)
    c = np.broadcast_to(rgb8(195, 171, 135)[None, None], (N, N, 3)).copy()
    c = mix(c, rgb8(206, 185, 152)[None, None], (0.55 * smooth(0.45, 1.0, crest))[..., None])
    c = mix(c, rgb8(168, 142, 107)[None, None], (0.46 * lee + 0.22 * smooth(0.3, 0.0, crest))[..., None])
    c *= np.exp(0.075 * g1 + 0.050 * g2 + 0.030 * band(N, 8, 60, 1.0, 7))[..., None]
    c *= np.exp((0.8 * band(N, 6, 40, 1.0, 8) + 0.6 * band(N, 250, 900, 0.0, 9))[..., None] * np.array([0.012, 0.0, -0.022]))
    grain = rng.random((N, N)); c[grain > 0.9955] *= 0.52; c[grain < 0.0040] *= 1.28       # single dark and glassy grains
    rough = np.full((N, N), 0.93, np.float32) + 0.015 * g2
    pal = np.stack([rgb8(*q) for q in ((214, 204, 184), (200, 184, 158), (150, 138, 120), (112, 100, 86), (178, 146, 116), (224, 214, 196))])
    for n, lo, hi, gap, sd in ((5200, 0.0011, 0.0022, 0.002, 1), (620, 0.0024, 0.0062, 0.022, 2)):
        cap, idx, m = blobs(n, lo, hi, rng, gap, sd); on = smooth(0, 0.0004, cap)
        h = np.maximum(h, h * (1 - on) + on * (blur(h, 3) + cap * 0.75 - 0.0003))
        col = pal[rng.choice(6, m, p=(0.24, 0.24, 0.18, 0.12, 0.12, 0.10))] * np.exp(rng.normal(0, 0.08, m))[:, None]
        c = mix(c, col[np.maximum(idx, 0)], (0.86 * on)[..., None]); rough = mix(rough, 0.62 + 0.22 * rng.random(m)[np.maximum(idx, 0)], on)
    # bits of dry weed and stem
    X, Y = grid(N); m = 30; x, y, ok = pack_discs(np.full(m, 0.19), T, 1.0, 400, 3)
    for k in np.nonzero(ok)[0]:
        L = rng.uniform(0.025, 0.095); a = rng.uniform(0, 2 * np.pi); bend = rng.normal(0, 0.45); q = np.linspace(-0.5, 0.5, int(L / px * 1.5) + 4)
        an = a + bend * q; xs, ys = x[k] + np.cumsum(np.cos(an)) * L / len(q), y[k] + np.cumsum(np.sin(an)) * L / len(q)
        i, j = (((1 - ys / T) * N).astype(int)) % N, ((xs / px).astype(int)) % N; mk = np.zeros((N, N), np.float32); mk[i, j] = 1
        r0 = int(L / px) + 8; sl = np.ix_(np.arange(int((1 - y[k] / T) * N) - r0, int((1 - y[k] / T) * N) + r0) % N, np.arange(int(x[k] / px) - r0, int(x[k] / px) + r0) % N)
        z = np.clip(1.5 * ndi.gaussian_filter(mk[sl], 0.75 * N / 2048), 0, 1)              # a stem about 2 mm thick
        h[sl] += 0.0011 * z; c[sl] = mix(c[sl], (rgb8(138, 112, 78) * rng.uniform(0.6, 1.5))[None, None], (0.85 * z)[..., None])
    c = np.clip(c, 1e-3, 1).astype(np.float32); h = highpass_gain(h, 0.9, T, 0.2)
    f = N // 1024; sx, su = soft_limit(*slopes(h, px), 1.0); L = 1 / np.sqrt(1 + sx ** 2 + su ** 2)
    n = np.dstack([down(-sx * L, f), down(-su * L, f), down(L, f)]); ln = np.linalg.norm(n, axis=2)
    R = np.clip(np.clip(down(rough, f), 0.4, 0.97) ** 4 + 0.3 * (1 - ln) / ln, 0, 1) ** 0.25
    c = tame(flatten_color(down(c, f), 0.45, T, 0.10), T); c = match_mean(c, (196, 172, 136))
    save_set("sand", T, c, down(h, f), -n[..., 0] / n[..., 2], -n[..., 1] / n[..., 2], R, HRANGE, quality=80, levels=64, nq=80)


if __name__ == "__main__":
    build()
