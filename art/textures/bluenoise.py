"""bluenoise.png: 128 x 128, two independent blue-noise channels made with Ulichney's void-and-cluster method (toroidal).

Every value 0..255 occurs exactly 64 times per channel, so v < t switches on the right share of pixels at any threshold,
and the pixels that are on are spread as evenly as possible at every threshold.
"""
from texlib import *

N = 128


@nb.njit(cache=True)
def _lut(n, sigma):
    e = np.zeros((n, n))
    for y in range(n):
        for x in range(n):
            dx = min(x, n - x); dy = min(y, n - y)
            e[y, x] = math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
    return e


@nb.njit(cache=True)
def _add(E, lut, p, s, n):
    py = p // n; px = p % n
    for y in range(n):
        yy = (y - py) % n
        for x in range(n):
            E[y * n + x] += s * lut[yy, (x - px) % n]


@nb.njit(cache=True)
def _extreme(E, B, want, sign):
    """Pixel holding `want` with the largest sign * energy."""
    best = -1; v = -1e30
    for i in range(E.size):
        if B[i] == want and sign * E[i] > v:
            v = sign * E[i]; best = i
    return best


@nb.njit(cache=True)
def void_and_cluster(n, seed, sigma):
    np.random.seed(seed)
    tot = n * n; lut = _lut(n, sigma)
    B = np.zeros(tot, np.int8); E = np.zeros(tot)
    m = tot // 10
    for i in np.random.permutation(tot)[:m]:
        B[i] = 1; _add(E, lut, i, 1.0, n)
    E += np.random.random(tot) * 1e-9
    while True:                                  # settle the starting pattern: move the tightest cluster into the largest void
        c = _extreme(E, B, 1, 1.0); B[c] = 0; _add(E, lut, c, -1.0, n)
        v = _extreme(E, B, 0, -1.0); B[v] = 1; _add(E, lut, v, 1.0, n)
        if v == c:
            break
    rank = np.zeros(tot, np.int64); B0 = B.copy(); E0 = E.copy()
    for r in range(m - 1, -1, -1):               # phase 1: take points away
        c = _extreme(E, B, 1, 1.0); B[c] = 0; _add(E, lut, c, -1.0, n); rank[c] = r
    B = B0; E = E0
    for r in range(m, tot // 2):                 # phase 2: fill the largest void
        v = _extreme(E, B, 0, -1.0); B[v] = 1; _add(E, lut, v, 1.0, n); rank[v] = r
    E = np.random.random(tot) * 1e-9             # phase 3: the empty pixels are the minority now, break up their clusters
    for i in range(tot):
        if B[i] == 0:
            _add(E, lut, i, 1.0, n)
    for r in range(tot // 2, tot):
        c = _extreme(E, B, 0, 1.0); B[c] = 1; _add(E, lut, c, -1.0, n); rank[c] = r
    return rank.reshape(n, n)


def report(a, tag):
    f = np.abs(np.fft.fft2(a - a.mean())) ** 2 / a.size / a.var()
    k = np.fft.fftfreq(N) ; r = np.hypot(*np.meshgrid(k, k))
    b = [float(f[(r >= lo) & (r < hi)].mean()) for lo, hi in ((0.001, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.71))]
    log(tag, "power by radius 0-.05-.1-.2-.3-.5-.71 cycles/px (white = 1):", " ".join(f"{x:.4f}" for x in b))


if __name__ == "__main__":
    ch = []
    for s in (3, 71):
        rk = void_and_cluster(N, s, 1.9)
        assert len(np.unique(rk)) == N * N
        ch.append((rk * 256 // (N * N)).astype(np.uint8))
        report(ch[-1].astype(float), f"channel {len(ch)}")
    r, g = (c.astype(float) for c in ch)
    x = np.abs(np.fft.ifft2(np.fft.fft2(r - r.mean()) * np.conj(np.fft.fft2(g - g.mean())))) / (N * N * r.std() * g.std())
    log("correlation of the channels", round(float(np.corrcoef(r.ravel(), g.ravel())[0, 1]), 5), "largest at any shift", round(float(x.max()), 4))
    im = Image.fromarray(np.dstack([ch[0], ch[1], np.zeros_like(ch[0])]))
    os.makedirs(TEX, exist_ok=True)
    p = os.path.join(TEX, "bluenoise.png"); im.save(p, optimize=True)
    t = [np.repeat(np.repeat(np.tile(c, (1, 1)), 3, 0), 3, 1) for c in ch] + [np.repeat(np.repeat((c < k) * 255, 3, 0), 3, 1).astype(np.uint8) for c in ch for k in (26, 128)]
    s = Image.new("L", (3 * 384, 2 * 384))
    for i, c in enumerate(t):
        s.paste(Image.fromarray(c.astype(np.uint8)), ((i % 3) * 384, (i // 3) * 384))
    F = np.log1p(np.fft.fftshift(np.abs(np.fft.fft2(r - r.mean()))))
    s.save(os.path.join(WORK, "bluenoise_check.png"))
    Image.fromarray((F / F.max() * 255).astype(np.uint8)).resize((512, 512), 0).save(os.path.join(WORK, "bluenoise_spectrum.png"))
    record("bluenoise", size=N, channels=2, method="void and cluster, sigma 1.9", mb=[round(os.path.getsize(p) / 1e6, 3)])
    log("wrote", p, os.path.getsize(p))
