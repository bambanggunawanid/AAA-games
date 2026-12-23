"""The road: plan from bends with clothoid-like transitions, long profile from grade targets, bank, widths, racing line, flags.

    python art/world/road.py          writes public/assets/world/track.json from the stored fit
    python art/world/road.py --fit    fits again (some minutes; against the land when `land.npz` exists) and prints the vector to store

Plan and profile are functions of a short parameter vector (turn angles, how the spare length is split between straights,
grades), so the optimiser can move the whole road over the terrain without ever producing a kink.
Headings `a` are degrees south of west: the sun stands at a = 18.  Turning right makes `a` smaller.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from common import *

COUNT, START, FINISH = 4460, 30, 4290
X0, Z0, Y0 = 1150.0, -500.0, 361.0
END = (-930.0, 600.0, 8.0)
DECK0, DECK1 = 2520, 2680                     # straight, constant -4 %, no bank

# (section, length, [(turn in degrees, + right), radius, transition length])   gaps between bends are straights
PLAN = [
    ("Overlook", 60, []),
    ("The Oaks", 360, [(2.2, 1500, 60), (-3.0, 1300, 60)]),
    ("Sweepers", 480, [(88, 100, 44), (-52, 112, 46), (50, 94, 42)]),
    ("The Cut", 450, [(-60, 57, 30), (66, 50, 29), (-70, 47, 28), (62, 53, 29), (-36, 58, 28)]),
    ("Switchbacks", 550, [(52, 42, 26), (-172, 18.5, 17), (174, 17.5, 17), (-168, 19, 17)]),
    ("Golden Mile", 550, [(86, 80, 42), (-44, 125, 50), (44, 140, 50), (-54, 88, 42)]),
    ("Bridge", 300, []),
    ("Cypress Point", 550, [(44, 66, 34), (-52, 58, 30), (40, 50, 28), (-64, 46, 27), (38, 44, 26), (-56, 48, 28)]),
    ("Esses", 500, [(64, 40, 24), (-84, 34, 22), (88, 32, 22), (-86, 33, 22), (76, 36, 23), (-48, 40, 24)]),
    ("Run-out", 660, [(58, 54, 30), (-46, 80, 38), (56, 105, 44), (-12, 220, 60)]),
]
# grade in % at road positions, eased between them; the hairpins (centres near 1549, 1683, 1791) lie flatter
GRADES = [(0, -2.5), (48, -4.5), (90, -8.0), (400, -8.8), (520, -8.8), (690, -8.8), (900, -9.0), (1330, -8.9), (1400, -8.7), (1488, -8.9),
          (1514, -5.2), (1582, -4.9), (1606, -9.0), (1628, -9.0), (1652, -5.2), (1712, -4.9), (1727, -8.6), (1742, -8.6), (1758, -5.2), (1824, -4.9), (1850, -8.9),
          (2060, -8.8), (2380, -8.8), (2470, -6.6), (2505, -4.0), (2695, -4.0), (2740, -6.5), (2800, -8.6), (3280, -8.9), (3790, -9.1), (4060, -8.6),
          (4120, -5.0), (4165, -2.0), (COUNT, -2.0)]
EASED = [1488 < g[0] < 1845 for g in GRADES]                       # these the fit leaves alone
CRESTS = [(655, 0.040, 9.0), (2196, 0.042, 9.0)]                  # deliberate: position, grade change, half length

# the last fit: turn corrections in 10 degrees, straights, start heading in 2 degrees, grade corrections in %
FIT = [0.0009, 0.0041, 0.731, 0.7387, 0.356, 0.264, 0.1121, -0.0343, -0.1794, -0.2935, -0.4798, -0.4461, -0.5402, -0.5526, -0.6279, 0.5678, -0.5754,
       0.74, 0.5731, -0.2351, -0.6835, -0.8452, -1.2751, -0.8261, -0.6831, -0.4073, 0.0984, 0.3319, 0.7112, 0.9906, 0.9908, 0.993, 0.497, 0.2355, 0,
       -0.0007, -0.0228, 0.0238, -0.0804, 0.0515, 0.0424, -0.0134, 0.0477, -0.0688, 0.0897, -0.0746, 0.0664, -0.0615, 1.9755, 2.8571, 2.7283, 2.1794,
       2.8401, 0, 0, 0, 0, 0, 0, -0.457, 1.4252, -0.4525, -0.1642, -0.4841, -0.4869, -0.2525, -0.1817, -0.4327, 1.033, -0.4387, 0.4571, -0.4308,
       -0.351, -0.5938, -0.5671, -0.7753, 1.467, -0.2284, -0.0253, -0.0268, -0.0406, -0.1059, -0.1345, -0.1292, -0.1752, -0.3474, -0.2825, -0.0897,
       -0.0728, -0.002, -0.0019, -0.001, -0.0011, -0.0018, -0.0016, -0.0007, -0.0007, -0.0017, -0.002, -0.1679, -0.2868, -0.1736, 0, 0, 0, -0.0545,
       -0.2787, -0.5741, -0.4617, -0.1797, -0.0657, -0.2309, -0.203]


def ramp(u):
    u = np.clip(u, 0, 1)
    return u - np.sin(2 * np.pi * u) / (2 * np.pi)              # curvature eases with a continuous second derivative


def layout(turns, split):
    """Absolute bend positions: list of (s0, s1, turn rad, R, Lt, section index)."""
    out = []; s = 0.0; k = 0; m = 0
    for i, (_, length, bends) in enumerate(PLAN):
        ls = []
        for _, R, Lt in bends:
            t = np.radians(turns[k]); k += 1
            Lt = min(Lt, abs(t) * R * 0.98); ls.append((t, R, Lt, abs(t) * R + Lt))
        spare = length - sum(l[3] for l in ls)
        w = np.exp(split[m:m + len(ls) + 1]); m += len(ls) + 1; w = w / w.sum() * max(spare, 0.0)
        p = s
        for j, (t, R, Lt, L) in enumerate(ls):
            p += w[j]; out.append((p, p + L, t, R, Lt, i)); p += L
        if spare < 0: out.append((s, s, 0.0, 1e9, 1.0, i))
        s += length
    return out


def curvature(bends, s):
    k = np.zeros_like(s)
    for a, b, t, R, Lt, _ in bends:
        if t: k += np.sign(t) / R * ramp((s - a) / Lt) * ramp((b - s) / Lt)
    return k


def profile(s, grades, crest=1.0):
    """Grade and height: grade targets eased by a wide kernel, crests added on top."""
    ps = np.array([g[0] for g in GRADES], float)
    g = np.interp(s, ps, grades)
    ds = s[1] - s[0]
    q = 1 - sstep(1470, 1500, s) * (1 - sstep(1835, 1865, s)); g = lerp(gaussian_filter1d(g, 8 / ds, mode="nearest"), gaussian_filter1d(g, 14 / ds, mode="nearest"), q)
    w = sstep(DECK0 - 26, DECK0 - 8, s) * (1 - sstep(DECK1 + 8, DECK1 + 26, s)); g = lerp(g, -0.04, w)
    for at, dg, h in CRESTS:                                      # flatter before, steeper behind: the wheels go light
        u = (s - at) / h
        g += crest * dg * 0.5 * -np.tanh(u * 1.35) * np.exp(-(np.abs(u) / 4.2) ** 2.4)
    y = Y0 + np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) * 0.5 * ds)])
    return g, y


def path(turns, split, a0, grades, ds=0.5):
    """Integrates curvature and grade into world positions, `ds` metres apart along the road."""
    s = np.arange(0, COUNT - 1 + ds * 0.5, ds)
    bends = layout(turns, split); k = curvature(bends, s)
    g, y = profile(s, grades)
    c = np.sqrt(1 - g * g)                                       # plan metres per metre of road
    a = np.radians(a0) - np.concatenate([[0], np.cumsum((k * c)[1:] * 0.5 + (k * c)[:-1] * 0.5) * ds])
    fx, fz = -np.cos(a) * c, np.sin(a) * c
    x = X0 + np.concatenate([[0], np.cumsum((fx[1:] + fx[:-1]) * 0.5 * ds)])
    z = Z0 + np.concatenate([[0], np.cumsum((fz[1:] + fz[:-1]) * 0.5 * ds)])
    return dict(s=s, k=k, g=g, y=y, a=a, x=x, z=z, bends=bends)


def nominal():
    turns = np.array([b[0] for p in PLAN for b in p[2]], float)
    split = np.zeros(sum(len(p[2]) + 1 for p in PLAN))
    grades = np.array([g[1] for g in GRADES], float) / 100
    return turns, split, 17.5, grades


def unpack(q):
    """Parameter vector -> turns, straights, start heading, grades.  Grades around the bridge stay as they are."""
    t0, w0, a0, g0 = nominal(); nt, nw = len(t0), len(w0); q = np.asarray(q, float); free = np.array([not (DECK0 - 60 < s < DECK1 + 40) for s, _ in GRADES])
    return t0 + q[:nt] * 10, w0 + q[nt:nt + nw], a0 + q[nt + nw] * 2, g0 + np.where(free, q[nt + nw + 1:], 0) * 0.01


def pass_gap(p, step=8, skip=76.0):
    """Smallest plan distance between different passes, and where."""
    i = np.arange(0, len(p["s"]), step); x, z, s = p["x"][i], p["z"][i], p["s"][i]
    d = np.hypot(x[:, None] - x[None], z[:, None] - z[None]); d[np.abs(s[:, None] - s[None]) < skip] = 1e9
    m = np.unravel_index(d.argmin(), d.shape)
    return d, (d[m], s[m[0]], s[m[1]])


def spare(turns):
    """Metres of straight left in every section."""
    out = []; k = 0
    for _, length, bends in PLAN:
        t = 0.0
        for _, R, Lt in bends:
            q = abs(np.radians(turns[k])) * R; t += q + min(Lt, q * 0.98); k += 1
        out.append(length - t)
    return np.array(out)


def optimise(ground=None, verbose=True, start=None, rounds=60):
    """Least squares over turn angles, straights, start heading and grades.
    ground(x, z) -> land height, when given the road also tries to lie on the land."""
    t0, w0, a0, g0 = nominal(); nt, nw, ng = len(t0), len(w0), len(g0)
    x0 = np.concatenate([np.zeros(nt), np.zeros(nw), [0.0], np.zeros(ng)]) if start is None else np.array(start, float)

    idx = np.arange(0, COUNT - 2, 12)
    keep = np.full(nt, 0.55); keep[:2] = 12                       # The Oaks stay pointed at the sun

    def res(q):
        turns, split, a, grades = unpack(q); p = path(turns, split, a, grades, 1.0)
        r = [q[:nt] * keep, q[nt:nt + nw] * 0.35, [q[nt + nw] * 1.0], q[nt + nw + 1:] * np.where(EASED, 6, 0.9 if ground is None else 0.7)]
        r.append([(p["x"][-1] - END[0]) / 9, (p["z"][-1] - END[1]) / 9, (p["y"][-1] - END[2]) / 0.05])
        r.append(np.clip(6 - spare(turns), 0, None) * np.where([len(b[2]) > 0 for b in PLAN], 0.8, 0))
        at = int
        r.append([(p["a"][at(2600)] - np.radians(56)) * 7, (p["a"][at(FINISH)] - np.radians(25)) * 14,           # bridge crosses, finish faces the sun
                  (p["x"][at(2600)] + 415) / 60, (p["z"][at(2600)] + 640) / 60])
        d, _ = pass_gap(p, 9); m = np.minimum(d.min(1), 60); r.append(np.clip(39 - m, 0, None) * 0.25)
        if ground is not None:
            i = idx[(idx < at(DECK0)) | (idx > at(DECK1))]
            e = p["y"][i] - ground(p["x"][i], p["z"][i]); r.append(np.tanh(e / 14) * 14 * 0.075)
        return np.concatenate([np.ravel(v) for v in r])

    best = least_squares(res, x0, method="trf", max_nfev=rounds, x_scale=1.0, diff_step=2e-3)
    turns, split, a, grades = unpack(best.x); p = path(turns, split, a, grades)
    if verbose:
        log(f"road fit: cost {best.cost:.2f} in {best.nfev} steps, end ({p['x'][-1]:.0f}, {p['y'][-1]:.2f}, {p['z'][-1]:.0f}), "
            f"closest passes {pass_gap(p)[1][0]:.1f} m, spare {np.round(spare(turns)).astype(int)}")
    return p, best.x, (turns, split, a, grades)


def racing_line(kappa, hw, ds=1.0):
    """Offset with least curvature inside the band the riders use.  Curvature of the offset line = k' = k/(1 - k d) + d''."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    n = len(kappa); lo = np.full(n, -0.6); hi = np.minimum(hw - 1.25, 2.6); lo = np.minimum(lo, hi - 0.5)
    D2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)) / ds ** 2
    A = D2 + diags([kappa[1:-1] ** 2], [1], shape=(n - 2, n)); w = 2e-8
    H = (A.T @ A + diags([np.full(n, w)], [0])).tocsr(); b = -(A.T @ kappa[1:-1]) + w * 1.15
    # least squares in a box by projected Newton steps: solve for the free samples, walk along the box, repeat
    cost = lambda d: 0.5 * d @ (H @ d) - b @ d
    d = np.clip(np.full(n, 1.15), lo, hi); c = cost(d)
    for it in range(400):
        g = H @ d - b; held = ((d <= lo) & (g > 0)) | ((d >= hi) & (g < 0)); free = np.flatnonzero(~held)
        if len(free) == 0: break
        step = np.zeros(n); step[free] = spsolve(H[free][:, free].tocsc(), -g[free]); t = 1.0
        while t > 1e-7:
            nd = np.clip(d + t * step, lo, hi); nc = cost(nd)
            if nc < c: break
            t *= 0.5
        if t <= 1e-7: break
        moved = np.abs(nd - d).max(); d, c = nd, nc
        if moved < 1e-4: break
    # rounds the corners where the line meets the edge of its band
    d = gaussian_filter1d(gaussian_filter1d(d, 6, mode="nearest"), 4, mode="nearest"); dd = np.gradient(np.gradient(d))
    return d, kappa / (1 - kappa * d) + dd


def flag_ranges():
    """Where the special things are, as (s0, s1).  Terrain, bakes, placement and flags all read this one list."""
    return dict(
        canopy=[(66, 412), (2790, 2835), (3010, 3075)],
        cut_r=[(930, 1062), (1092, 1196), (1222, 1338), (3372, 3428), (3560, 3622)],
        cut_l=[(958, 1030), (1112, 1176), (1262, 1306), (2968, 3040), (3165, 3232)],
        rail_r=[(2430, 2519), (2681, 3318)],
        rail_l=[(1452, 1478)],
        sea_r=[(2681, 3345)],
        sea_l=[],
    )


def build(p):
    """Resample to 1 m, derive bank, widths, line, vmax, flags and write track.json."""
    s = np.arange(COUNT, dtype=float); f = lambda v: np.interp(s, p["s"], v)
    x, y, z, k = f(p["x"]), f(p["y"]), f(p["z"]), f(p["k"])
    hair = np.zeros(COUNT, bool); hp = []
    for a, b, t, R, Lt, _ in p["bends"]:
        if R < 21 and t: hair |= (s >= a + Lt * 0.35) & (s <= b - Lt * 0.35); hp.append(((a + b) / 2, t))
    e = np.radians(6.0); q = np.abs(k) * 52
    bank = np.sign(k) * e * q / (1 + q ** 3) ** (1 / 3)                       # full bank from about R 50, half at R 100
    bank *= 1 - sstep(DECK0 - 45, DECK0 - 14, s) * (1 - sstep(DECK1 + 14, DECK1 + 45, s))
    bank *= 1 - sstep(4230, 4290, s)
    bank = gaussian_filter1d(bank, 9, mode="nearest"); bank[(s > DECK0 - 10) & (s < DECK1 + 10)] = 0
    bank = np.where(np.abs(bank) < 5e-5, 0, bank)
    # width: a little breathing, wider in tight bends, generous at the finish
    wob = lambda seed: gaussian_filter1d(np.random.default_rng(seed).normal(size=COUNT), 26, mode="nearest") * 0.75
    extra = gaussian_filter1d(np.clip(np.abs(k) - 1 / 75, 0, 1 / 18) * 16, 9, mode="nearest")
    ease = 1 - sstep(DECK0 - 40, DECK0 - 12, s) * (1 - sstep(DECK1 + 12, DECK1 + 40, s))
    fin = sstep(4215, 4275, s) * 0.55
    hwr = 3.9 + (wob(11) + extra * np.where(k > 0, 1.0, 0.75)) * ease + fin
    hwl = 3.9 + (wob(12) + extra * np.where(k < 0, 1.0, 0.75)) * ease + fin
    line, kl = racing_line(k, hwr)
    into = np.sign(kl) * bank                                                # positive when the bank helps
    mu, tb = 0.95, np.tan(into)
    kl = gaussian_filter1d(kl, 5, mode="nearest"); v = np.sqrt(G * np.clip((mu + tb) / (1 - mu * tb), 0.2, None) / np.maximum(np.abs(kl), 1e-5))
    vmax = np.minimum(v, 34.0)
    fl = np.zeros(COUNT, int)
    for name, rs in flag_ranges().items():
        for a, b in rs: fl[(s >= a) & (s <= b)] |= F[name]
    fl[(s >= DECK0) & (s <= DECK1)] |= F["bridge"]; fl[hair] |= F["hairpin"]
    i = DECK0; yaw = float(np.arctan2(x[DECK1] - x[i], z[DECK1] - z[i]))
    r3 = lambda a, n=3: [round(float(v), n) for v in a]
    secs = []; at = 0
    for name, length, _ in PLAN: secs.append(dict(name=name, s0=at, s1=min(at + length, COUNT - 1))); at += length
    data = dict(version=1, step=1, count=COUNT, start=START, finish=FINISH, sections=secs,
            cols=dict(x=r3(x), y=r3(y), z=r3(z), hwl=r3(hwl, 2), hwr=r3(hwr, 2), bank=r3(bank, 4), line=r3(line, 2), vmax=r3(vmax, 1), flags=fl.tolist()),
            bridge=dict(s0=DECK0, s1=DECK1, x=round(float(x[i]), 3), y=round(float(y[i]), 3), z=round(float(z[i]), 3), yaw=round(yaw, 5),
            pitch=round(float(np.arctan2(y[DECK1] - y[i], np.hypot(x[DECK1] - x[i], z[DECK1] - z[i]))), 5)))
    with open(os.path.join(OUT, "track.json"), "w") as fo: json.dump(data, fo, separators=(",", ":"))
    log(f"track.json {os.path.getsize(os.path.join(OUT, 'track.json')) / 1e3:.0f} KB, hairpins at {[round(h[0]) for h in hp]}, "
        f"y {y[0]:.1f} -> {y[-1]:.1f}, vmax min {vmax.min():.1f}, line {line.min():.2f}..{line.max():.2f}")
    return Road(data)


def main():
    if "--fit" in sys.argv:
        ground = None
        if os.path.exists(os.path.join(WORK, "land.npz")): h = load("land")["h"].astype(float); ground = lambda x, z: sample(h, x, z, 2560.0)
        p, q, _ = optimise(ground, start=FIT); print("FIT =", np.round(q, 4).tolist())
    else: p = path(*unpack(FIT))
    return build(p)


if __name__ == "__main__":
    main()
