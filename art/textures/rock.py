"""Sandstone road cut, 6 m tile, 1024, for triplanar use (v = up).  Fracture scars of every size set the relief; massive, flaggy and
shaly beds, a few joints, cross-bedding, hollows, old brown patina against freshly broken faces, iron stain and lichen sit on that.

    rock.py build
"""
from texlib import *
import numba as nb

T = 6.0
N = int(os.environ.get("TEX_N", 2048))        # TEX_N=1024: quick trial into DK_WORK/prev
HRANGE = 0.50


# ---------------------------------------------------------------- beds and joints
MASSIVE, FLAGGY, SHALE = 0, 1, 2


def layout(rng):
    """Bed boundaries (m, wrapping), thickness, kind, joints per bed with their strength 0..1."""
    th, kind, last = [], [], -1
    while sum(th) < T:
        r = rng.random()
        if r < 0.46 and last != MASSIVE or last == SHALE:
            th.append(rng.uniform(0.32, 1.05)); kind.append(MASSIVE); last = MASSIVE
        elif r < 0.80 and last != FLAGGY:
            m = int(rng.integers(2, 6)); th += list(rng.uniform(0.045, 0.19, m)); kind += [FLAGGY] * m; last = FLAGGY
        else:
            m = int(rng.integers(1, 4)); th += list(rng.uniform(0.018, 0.052, m)); kind += [SHALE] * m; last = SHALE
    th = np.array(th); kind = np.array(kind); th *= T / th.sum(); y = np.concatenate([[0], np.cumsum(th)])[:-1]
    js, jx, jt, jp, off = [0], [], [], [], []
    for k in range(len(th)):
        n = {MASSIVE: int(rng.integers(3, 6)), FLAGGY: int(rng.integers(6, 15)), SHALE: int(rng.integers(12, 24))}[int(kind[k])]
        g = rng.gamma(1.6, 1.0, n); x = np.sort((np.cumsum(g) / g.sum() * T + rng.uniform(0, T)) % T)      # uneven spacing
        p = np.clip(rng.beta(0.75, 1.1, n) * {MASSIVE: 1.0, FLAGGY: 0.9, SHALE: 0.5}[int(kind[k])], 0, 1)
        o = np.cumsum(p * rng.normal(0, 0.042 if kind[k] != SHALE else 0.012, n)); o -= (o[-1]) * np.arange(1, n + 1) / n; o -= o.mean()
        jx += list(x); jt += list(np.clip(rng.normal(0, 0.24, n), -0.6, 0.6)); jp += list(p); off += list(o); js.append(len(jx))
    return y, th, kind, np.array(js), np.array(jx), np.array(jt), np.array(jp), np.array(off)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _blocks(X, Y, by, th, js, jx, jt, T, bed, blk, blr, dl, dr, db, xc):
    H, W = X.shape; K = len(by)
    for j in nb.prange(H):
        for i in range(W):
            y = Y[j, i] % T; k = K - 1
            for q in range(K):
                if by[q] > y:
                    k = q - 1
                    break
            if k < 0:
                k = K - 1
            yl = y - by[k]
            if yl < 0:
                yl += T
            a0 = js[k]; n = js[k + 1] - a0; x = X[j, i] % T
            best = 0; bestr = 0; ba = 1e9; bb = 1e9
            for q in range(n):                                             # nearest joint on the left and on the right
                d = (x - jx[a0 + q] - jt[a0 + q] * (yl - 0.5 * th[k])) % T
                if d < ba:
                    ba = d; best = q
                if T - d < bb:
                    bb = T - d; bestr = q
            bed[j, i] = k; blk[j, i] = a0 + best; blr[j, i] = a0 + bestr
            dl[j, i] = ba; dr[j, i] = bb; db[j, i] = yl; xc[j, i] = 0.5 * (ba - bb)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _scallop(u, v, cx, cy, seed, tilt, curve, out, ident):
    """Lowest of many shallow bowls: conchoidal scars that meet in sharp ridges.  Heights in units of a cell."""
    H, W = u.shape
    for j in nb.prange(H):
        for i in range(W):
            x = u[j, i] * cx; y = v[j, i] * cy
            ix = int(math.floor(x)); iy = int(math.floor(y)); best = 1e9; bid = 0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    qx = (ix + ox) % cx; qy = (iy + oy) % cy
                    h = _h2(qx, qy, seed)
                    dx = x - (ix + ox + _u01(h)); dy = y - (iy + oy + _u01(_h2(qx, qy, seed + 7)))
                    a = _u01(_h2(qx, qy, seed + 11)) * 6.2831853; s = tilt * _u01(_h2(qx, qy, seed + 13))
                    z = 0.55 * _u01(_h2(qx, qy, seed + 17)) + s * (math.cos(a) * dx + math.sin(a) * dy) + curve * (dx * dx + dy * dy)
                    if z < best:
                        best = z; bid = qy * cx + qx
            out[j, i] = best; ident[j, i] = bid


from texlib import _h2, _u01                                               # noqa: E402  (used inside the compiled loops)


def scallop(cells, seed, tilt=0.5, curve=0.35, uv=None):
    cu, cv = (cells, cells) if np.isscalar(cells) else cells
    u, v = uv if uv is not None else grid(N)
    a = np.empty(u.shape, np.float32); b = np.empty(u.shape, np.int32)
    _scallop(u, v, cu, cv, seed, tilt, curve, a, b)
    return a - a.mean(), b


def build():
    rng = np.random.default_rng(407); px = T / N; u, v = grid(N)
    by, th, kind, js, jx, jt, jp, joff = layout(rng); K = len(by); J = len(jx)
    log("beds", K, "massive", int((kind == 0).sum()), "flaggy", int((kind == 1).sum()), "shale", int((kind == 2).sum()), "joints", J)
    wy = 0.045 * band(N, 1.2, 5, 1.7, 1) + 0.0075 * band(N, 7, 40, 1.2, 2) + 0.0026 * band(N, 40, 220, 0.8, 3)      # beds undulate
    wx = 0.050 * band(N, 2, 12, 1.4, 4) + 0.012 * band(N, 14, 200, 1.0, 5)                                           # joints wander
    X = (u * T + wx).astype(np.float32); Y = (v * T + wy).astype(np.float32)
    dl, dr, db, xc = [np.empty((N, N), np.float32) for _ in range(4)]; bed, blk, blr = [np.empty((N, N), np.int32) for _ in range(3)]
    _blocks(X, Y, by, th, js, jx, jt, T, bed, blk, blr, dl, dr, db, xc)
    KB = kind[bed]; TB = th[bed].astype(np.float32); dt = TB - db; mas = (KB == MASSIVE).astype(np.float32); sha = (KB == SHALE).astype(np.float32); fla = 1 - mas - sha
    # ---- scars.  Large ones ignore the bedding, smaller ones stop at it (every bed looks up its own part of the pattern)
    r2 = np.random.default_rng(3)
    s1u, s1v, s2u, s2v = [r2.uniform(0, 1, K)[bed] for _ in range(4)]
    w = lambda a, b, amp, sd: (amp * band(N, a, b, 1.1, sd), amp * band(N, a, b, 1.1, sd + 1))
    A, ia = scallop((6, 8), 21, 1.05, 0.17, warp((u, v), *w(5, 60, 0.0045, 61)))
    q = w(9, 90, 0.0022, 63); B, ib = scallop((12, 19), 22, 1.15, 0.17, (np.float32((u + s1u + q[0]) % 1), np.float32((v + s1v * 0.35 + q[1]) % 1)))
    q = w(18, 150, 0.0009, 65); C, ic = scallop((34, 52), 23, 1.20, 0.20, (np.float32((u + s2u + q[0]) % 1), np.float32((v + s2v + q[1]) % 1)))
    D, _ = scallop((104, 150), 24, 1.10, 0.25, warp((u, v), *w(60, 300, 0.0004, 67)))
    E, _ = scallop((34, 150), 25, 0.80, 0.36, warp((u, v), *w(30, 200, 0.0014, 69)))                      # flakes, for the shale
    fresh = smooth(-0.9, 0.8, band(N, 2.5, 10, 1.2, 13) + 0.35 * np.random.default_rng(6).normal(0, 1, ib.max() + 1)[ib])  # broken lately, crisp
    crisp = 0.45 + 0.55 * fresh
    h = 0.215 * A
    h += mas * (0.165 * B * crisp + 0.056 * C * (0.25 + 0.75 * fresh)) + fla * (0.085 * B * crisp + 0.050 * C * crisp) + sha * (0.030 * B + 0.030 * E)
    h += 0.0120 * D * (0.25 + 0.75 * fresh)
    # ---- beds: how far each stands out changes along the face
    along = band(N, 1.5, 6, 1.3, 70)
    pro = np.where(kind == SHALE, rng.uniform(-0.070, -0.030, K), np.where(kind == FLAGGY, rng.normal(0, 0.022, K), rng.normal(0.012, 0.020, K)))
    h += pro[bed] * np.clip(0.75 + 0.55 * along, 0.05, 1.6)
    # ---- joints, only where they are strong; blocks shift against each other
    ps, pr = jp[blk].astype(np.float32), jp[blr].astype(np.float32)
    h += joff[blk]
    rag = np.clip(1 + 0.5 * band(N, 14, 160, 0.8, 7), 0.3, 2.2)
    ed = lambda d, p, R: p * np.clip(1 - d / (R * rag), 0, 1) ** 2
    h -= 0.024 * np.maximum(ed(dl, ps, 0.045), ed(dr, pr, 0.045))
    fade = smooth(-0.6, 0.9, band(N, 3, 14, 1.2, 8))
    gap = np.maximum(smooth(0.011, 0.003, dl / rag) * smooth(0.45, 0.85, ps), smooth(0.011, 0.003, dr / rag) * smooth(0.45, 0.85, pr)) * fade
    # partings: some open to a dark slot for a stretch, most are only a change of surface
    slot = r2.beta(0.6, 1.0, K); up = np.roll(slot, -1)
    fb = smooth(-0.35, 1.0, band(N, 2, 11, 1.2, 9)); fb2 = np.clip(0.25 + 0.75 * fb, 0, 1)
    par = np.maximum(smooth(0.0135, 0.004, db / rag) * slot[bed], smooth(0.0135, 0.004, dt / rag) * up[bed]) * fb
    h -= 0.016 * np.maximum(ed(db, slot[bed].astype(np.float32), 0.030), ed(dt, up[bed].astype(np.float32), 0.030)) * fb2
    h -= 0.032 * gap + 0.036 * par
    # ---- a few long fractures that cut through everything, one side set back
    tj = np.zeros((N, N), np.float32); wob = 0.13 * band(N, 1.0, 5, 1.6, 71) + 0.016 * band(N, 8, 90, 1.1, 72); r3 = np.random.default_rng(72)
    for x0, stp, ln in zip(r3.uniform(0, T, 6), r3.uniform(0.02, 0.055, 6) * r3.choice([-1, 1], 6), r3.uniform(0.25, 0.7, 6)):
        d = (u * T - x0 + wob + 0.10 * np.sin(2 * np.pi * (v + x0)) + T / 2) % T - T / 2
        on = smooth(ln, ln - 0.12, np.abs((v - x0 * 0.77) % 1.0 - 0.5) * 2)
        h += stp * np.where(d > 0, np.exp(-d / 0.32), 0) * on
        tj = np.maximum(tj, smooth(0.009, 0.002, np.abs(d) / rag) * on)
    h -= 0.026 * tj
    # ---- lamination, cross-bedded in the massive beds; it shows where the face is old
    nlam = rng.integers(0, 1000, K); sp = rng.uniform(0.014, 0.030, K); cb = (kind == MASSIVE) & (rng.random(K) < 0.7)
    run = np.where(cb, np.round(rng.choice([-1, 1], K) * rng.uniform(0.20, 0.38, K) * T / sp), 0).astype(np.int64)
    phase = db / sp[bed] + run[bed] * X / T + 1.1 * band(N, 4, 22, 1.2, 14)
    tab = np.random.default_rng(9).normal(0, 1, 4096).astype(np.float32); per = np.where(run == 0, 4096, np.abs(run))[bed]
    p0 = np.floor(phase).astype(np.int64); f = (phase - p0).astype(np.float32); f = f * f * (3 - 2 * f)
    ix = lambda q: (q % per + nlam[bed]) % 4096
    lam = tab[ix(p0)] * (1 - f) + tab[ix(p0 + 1)] * f
    old = 1 - fresh; worked = smooth(-0.3, 1.1, band(N, 4, 18, 1.0, 15) + 0.5 * old)
    h += lam * (0.0052 * mas * worked * (0.3 + 0.7 * old) + 0.0040 * fla * worked + 0.0062 * sha)
    # ---- hollows in the massive beds
    nh = 210; r = np.exp(rng.uniform(math.log(0.014), math.log(0.085), nh)); hx, hy = rng.uniform(0, T, nh), rng.uniform(0, T, nh)
    hol = np.zeros((N, N), np.float32); jag = np.clip(1 + 0.32 * band(N, 14, 120, 1.0, 16), 0.35, 2)
    for k in range(nh):
        if kind[int(np.searchsorted(by, hy[k], side="right") - 1)] != MASSIVE:
            continue
        R = int(r[k] * 2.4 / px) + 3; cx, cy = int(hx[k] / px), int((1 - hy[k] / T) * N)
        gx, gy = np.arange(cx - R, cx + R + 1), np.arange(cy - R, cy + R + 1); I = np.ix_(gy % N, gx % N)
        dx, dy = (gx - cx)[None] * px / (r[k] * rng.uniform(1.0, 1.8)), (gy - cy)[:, None] * px / (r[k] * rng.uniform(0.6, 1.0))
        d = np.sqrt(dx * dx + dy * dy) * jag[I]
        hol[I] = np.maximum(hol[I], np.clip(1 - d ** 2.2, 0, 1) * r[k] * rng.uniform(0.35, 0.8))
    h -= hol
    pit = np.clip(band(N, 90, 340, 0.3, 17) - 1.3, 0, 1.6); h -= 0.0028 * pit * (0.2 + old)
    h += 0.0008 * band(N, 60, 300, 0.7, 18) + 0.0004 * band(N, 250, 900, 0.1, 19)
    f1, f2, _ = worley(N, (11, 8), 31, 1.0, warp((u, v), 0.016 * band(N, 4, 60, 1.2, 32), 0.016 * band(N, 4, 60, 1.2, 33)))
    hair = smooth(0.026, 0.004, f2 - f1) * smooth(0.0, 0.9, band(N, 3, 12, 1.0, 34)); h -= 0.0070 * hair
    h = highpass_gain(h, 2.6, T, 0.10).astype(np.float32)
    assert np.isfinite(h).all(), "height"
    log("height mm p1 p50 p99", np.percentile(h, (1, 50, 99)) * 1000)

    # ---------------------------------------------------------------- colour
    r4 = np.random.default_rng(8)
    tone = {MASSIVE: [(182, 152, 113), (174, 144, 106), (187, 160, 123)], FLAGGY: [(174, 142, 101), (170, 147, 111), (182, 147, 104), (180, 156, 119)], SHALE: [(138, 122, 101), (148, 121, 90), (126, 109, 88)]}
    tc = np.stack([rgb8(*tone[int(q)][int(r4.integers(0, len(tone[int(q)])))]) for q in kind]).astype(np.float32); c = tc[bed]
    facet = r4.normal(0, 1, ib.max() + 1)[ib] * 0.9 + r4.normal(0, 1, ic.max() + 1)[ic] * 0.7 + r4.normal(0, 1, ia.max() + 1)[ia] * 0.4
    # old faces carry a brown-grey skin, fresh ones show the pale grain
    skin = np.clip(0.60 * old + 0.24 * facet + 0.12 * band(N, 12, 80, 1.0, 40), 0, 1)
    c = mix(c * 1.12, c * (rgb8(134, 107, 78) / rgb8(180, 150, 112))[None, None], (0.85 * skin)[..., None])
    c *= np.exp(0.050 * lam * (0.4 + worked) + 0.045 * band(N, 60, 400, 0.4, 41) + 0.060 * band(N, 300, 1000, 0.0, 42) + 0.030 * r4.normal(0, 1, J)[blk])[..., None].astype(np.float32)
    c *= np.exp((0.45 * band(N, 3, 14, 1.2, 43) + 0.3 * lam * worked)[..., None] * np.array([0.028, 0.0, -0.050])).astype(np.float32)
    # iron: whole seams gone rusty, and washes running down from them
    rust = r4.random(K) < 0.30; near = np.where(rust[bed], 1.0, 0.0) * smooth(0.0, 1.0, band(N, 2, 10, 1.1, 44) + 0.25) * (0.55 + 0.45 * np.clip(0.5 + 0.4 * lam, 0, 1)) * np.where(KB == MASSIVE, smooth(0.16, 0.0, np.minimum(db, dt)), 1)
    st = spectral_noise(N, lambda fx, fy: (1 - np.exp(-(fx / 14.0) ** 4)) * np.exp(-(fx / 150.0) ** 2) * np.maximum(fx, 6) ** -0.8 * np.exp(-(fy / 3.2) ** 2), 45)
    st = np.roll(st, 0, 0); below = np.exp(-dt / 0.22) * slot[bed] + 0.25
    wash = smooth(0.5, 2.0, st + 0.4 * band(N, 20, 160, 0.8, 46)) * np.clip(below, 0, 1) * smooth(-0.8, 1.0, band(N, 2, 8, 1.0, 47))
    iron = np.clip(0.72 * near + 0.80 * wash, 0, 0.92)
    c = mix(c, c * (rgb8(150, 104, 66) / rgb8(180, 150, 112))[None, None] * 1.04, iron[..., None])
    # what gathers in hollows and joints; bare grain on proud edges
    cav = np.clip((blur(h, 0.045 / px) - h) / 0.034, 0, 1); cav2 = np.clip((blur(h, 0.014 / px) - h) / 0.010, 0, 1)
    deep = np.clip(0.55 * smooth(0.2, 1, cav) + 0.40 * smooth(0.25, 1, cav2) + 0.45 * np.maximum(np.maximum(gap, par), tj) + 0.30 * hair + 0.30 * smooth(0, 0.02, hol), 0, 1)
    c = mix(c, rgb8(96, 74, 52)[None, None], (0.62 * deep)[..., None])
    prom = smooth(0.2, 1.0, np.clip((h - blur(h, 0.030 / px)) / 0.016, 0, 1))
    c = mix(c, rgb8(198, 172, 136)[None, None], (0.36 * prom)[..., None])
    # lichen: small ragged rosettes on old faces
    f1, f2, i = worley(N, 95, 51, 1.0, warp((u, v), 0.0016 * band(N, 60, 400, 0.8, 52), 0.0016 * band(N, 60, 400, 0.8, 53)))
    rr = np.random.default_rng(54).random(95 * 95)[i]; col = smooth(0.0, 1.0, band(N, 4, 18, 1.0, 55) + 0.9 * old - 0.3) * (1 - sha)
    lich = smooth(0.0, 0.10, rr * 0.62 * (rr > 0.42) - f1) * col * np.clip(0.75 + 0.35 * band(N, 200, 900, 0.1, 56), 0, 1) * (1 - 0.8 * deep)
    c = mix(c, mix(rgb8(168, 160, 120)[None, None], rgb8(184, 178, 150)[None, None], np.random.default_rng(57).random(95 * 95)[i][..., None]), (0.60 * lich)[..., None])
    dark = smooth(0.0, 0.08, (1 - rr) * 0.40 * (rr < 0.12) - f1) * col; c = mix(c, rgb8(88, 80, 66)[None, None], (0.5 * dark)[..., None])

    rough = 0.87 + 0.03 * band(N, 60, 400, 0.4, 60) - 0.08 * fresh + 0.05 * deep + 0.04 * lich - 0.04 * iron
    sx_, su_ = slopes(h, px); sx_, su_ = soft_limit(sx_, su_, 1.7)
    c = np.maximum(c, 1e-3).astype(np.float32)
    f = N // 1024; L = 1 / np.sqrt(1 + sx_ ** 2 + su_ ** 2)
    n = np.dstack([down(-sx_ * L, f), down(-su_ * L, f), down(L, f)]); ln = np.linalg.norm(n, axis=2)
    gx, gy = -n[..., 0] / n[..., 2], -n[..., 1] / n[..., 2]
    k = np.clip((1 - ln) / ln, 0, 0.6)
    R = np.clip(np.clip(down(rough, f), 0.6, 0.97) ** 4 + 0.35 * k, 0, 1) ** 0.25
    c = down(c, f); hd = down(h, f)
    c = flatten_color(c, 2.2, T, 0.30); c = tame(c, T, (0.05, 0.12, 0.25), 1.1, 1.9); c = match_mean(c, (176, 146, 108))
    np.savez(os.path.join(WORK, "rock_out.npz"), c=c.astype(np.float16), h=hd, sx=gx, su=gy, R=R)
    save_set("rock", T, c, hd, gx, gy, R, HRANGE, quality=84, levels=96, nq=84)


if __name__ == "__main__":
    build()
