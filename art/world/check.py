"""Checks every number the contract asks for.  Prints one line per check, exits with 1 when something fails.

    python art/world/check.py [road] [ground] [maps] [things]        everything when no part is named
"""
from __future__ import annotations
import glob, sys
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from common import *
import road as roadmod

bad = []


def report(name, ok, text):
    print(f"{'  ok  ' if ok else ' FAIL '} {name:<34} {text}", flush=True)
    if not ok: bad.append(name)


def most(v, limit, name, unit="", fmt=".3f", where=None):
    v = np.atleast_1d(np.asarray(v, float)); k = int(np.nanargmax(v)) if len(v) else 0; m = float(v[k]) if len(v) else 0.0
    report(name, m <= limit, f"largest {m:{fmt}}{unit}, limit {limit}{unit}" + (f", at {where[k]}" if where is not None and len(v) else ""))


def least(v, limit, name, unit="", fmt=".2f", where=None):
    v = np.atleast_1d(np.asarray(v, float)); k = int(np.nanargmin(v)) if len(v) else 0; m = float(v[k]) if len(v) else 1e9
    report(name, m >= limit, f"smallest {m:{fmt}}{unit}, limit {limit}{unit}" + (f", at {where[k]}" if where is not None and len(v) else ""))


# ================================================================ road
def road(r):
    d = r.data; c = d["cols"]; n = d["count"]; s = r.s
    report("columns", all(len(v) == n for v in c.values()) and set(c) == {"x", "y", "z", "hwl", "hwr", "bank", "line", "vmax", "flags"}, f"{len(c)} columns of {n} samples")
    report("length", 4300 <= n <= 4460, f"{n - 1} m, drop {r.y[0] - r.y[-1]:.0f} m, from ({r.x[0]:.0f}, {r.y[0]:.0f}, {r.z[0]:.0f}) to ({r.x[-1]:.0f}, {r.y[-1]:.1f}, {r.z[-1]:.0f})")
    l = np.sqrt(np.diff(r.x) ** 2 + np.diff(r.y) ** 2 + np.diff(r.z) ** 2); most(np.abs(l - 1), 0.006, "samples one metre apart", " m", ".4f")
    # The columns are rounded to a millimetre, which alone gives 0.001 /m of noise: smooth over a few metres before the derivatives.
    k = gaussian_filter1d(r.kappa, 2.5); dk = np.gradient(k); most(np.abs(dk[4:-4]), 0.0085, "curvature slope (no kinks)", " /m2", ".4f", np.arange(4, n - 4))
    ddk = np.gradient(dk); most(np.abs(ddk[6:-6]), 0.0022, "curvature, second derivative", " /m3", ".5f", np.arange(6, n - 6))
    least(1 / np.abs(k[60:-10]).max(), 15.5, "tightest bend", " m radius", ".1f"); g = r.grade * 100; most(-g.min(), 11.0, "steepest grade", " %", ".1f")
    report("last 150 m", -3.0 < g[-150:].mean() < -1.4, f"{g[-150:].mean():.1f} %")
    hair = r.has("hairpin")
    report("hairpins ease the grade", g[hair].mean() > -6.2, f"{g[hair].mean():.1f} %, bridge {g[d['bridge']['s0'] + 5:d['bridge']['s1'] - 5].mean():.1f} %")
    kv = np.gradient(gaussian_filter1d(r.grade, 2)); most(-kv[5:-5].min(), 9.81 / 900, "crests at 30 m/s keep contact", " /m", ".4f")
    flight = [np.max(r.y[i] + r.grade[i] * u - 0.5 * 9.81 * (u / 30) ** 2 - r.y[i + 1:i + 41]) for i in range(0, n - 42) for u in [np.arange(1, 41.0)]]
    most(flight, 0.05, "a board thrown at 30 m/s rises", " m")
    light = np.flatnonzero(-kv * 900 > 0.25 * 9.81)
    report("deliberate crests", 1 <= 1 + np.count_nonzero(np.diff(light) > 40) <= 3 if len(light) else False,
            f"{light.min() if len(light) else 0}..{light.max() if len(light) else 0} m, up to {-kv.min() * 900 / 9.81 * 100:.0f} % lighter")
    most(np.degrees(np.abs(r.bank)), 6.05, "bank", " deg", ".2f"); most(np.abs(np.gradient(np.degrees(r.bank))), 0.42, "bank eases in", " deg/m")
    into = r.bank * k
    report("bank leans into the bend", (into[np.abs(k) > 1 / 90] > 0).mean() > 0.97, f"{(into[np.abs(k) > 1 / 90] > 0).mean() * 100:.0f} % of the bends")
    report("asphalt half width", 3.6 < min(r.hwl.min(), r.hwr.min()) and max(r.hwl.max(), r.hwr.max()) < 5.3,
            f"{min(r.hwl.min(), r.hwr.min()):.2f}..{max(r.hwl.max(), r.hwr.max()):.2f} m")
    report("racing line", -0.61 <= r.line.min() and r.line.max() <= 2.6 and np.abs(np.diff(r.line)).max() < 0.16,
            f"{r.line.min():.2f}..{r.line.max():.2f} m, mean {r.line.mean():.2f}, largest step {np.abs(np.diff(r.line)).max():.2f} m")
    report("vmax", 10 < r.vmax.min() and r.vmax.max() <= 34, f"{r.vmax.min():.1f}..{r.vmax.max():.1f} m/s, {(r.vmax >= 34).mean() * 100:.0f} % open")
    i = np.arange(0, n, 3); P = np.stack([r.x[i], r.z[i]], -1); dist = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    dist[np.abs(i[:, None] - i[None]) < 76] = 1e9; m = np.unravel_index(dist.argmin(), dist.shape)
    report("passes apart", dist[m] >= 34, f"{dist[m]:.1f} m between {i[m[0]]} and {i[m[1]]}, limit 34 m")
    b = d["bridge"]
    report("bridge", abs(b["s1"] - b["s0"] - 160) <= 1 and np.abs(k[b["s0"]:b["s1"]]).max() < 5e-4 and np.array_equal(np.flatnonzero(r.has("bridge")),
            np.arange(b["s0"], b["s1"] + 1)), f"{b['s1'] - b['s0']} m deck from {b['s0']}, straight")
    q = np.arange(b["s0"], b["s1"] + 1); u = q - b["s0"]
    most(np.hypot(b["x"] + np.sin(b["yaw"]) * u * np.cos(b["pitch"]) - r.x[q], b["z"] + np.cos(b["yaw"]) * u * np.cos(b["pitch"]) - r.z[q]), 0.05,
            "deck follows the centre line", " m")
    most(np.abs(b["y"] + np.sin(b["pitch"]) * u - r.y[q]), 0.08, "deck follows the grade", " m")
    S = d["sections"]; report("sections", S[0]["s0"] == 0 and all(a["s1"] == c_["s0"] for a, c_ in zip(S, S[1:])) and S[-1]["s1"] == n - 1, ", ".join(q["name"] for q in S))


# ================================================================ ground
def raster(name):
    w = json.load(open(os.path.join(OUT, "world.json"))); a = np.asarray(Image.open(os.path.join(OUT, name)), float)
    k = w["near" if name == "height.png" else "far"]; return a / 65535 * (k["max"] - k["min"]) + k["min"]


def ground(r):
    h = raster("height.png"); fh = raster("far_height.png"); X, Z = grid(N, HALF)
    report("height maps", h.shape == (N, N) and fh.shape == (FN, FN), f"near {h.min():.0f}..{h.max():.0f} m, far {fh.min():.0f}..{fh.max():.0f} m")
    S, D = nearest(r, X, Z, 60); S = S.astype(float); D = D.astype(float); s, d = S[..., 0], D[..., 0]; side = np.where(d >= 0, 1, -1); a = np.abs(d)
    hw = np.where(side > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl)); e = np.where((s > 1) & (s < r.n - 2), a - hw, 1e3)
    # the bank runs on across the shoulder, as the engine has it
    b = r.bridge; deck = (s > b["s0"] - 0.5) & (s < b["s1"] + 0.5)
    full = np.interp(s, r.s, r.y) - d * np.tan(np.interp(s, r.s, r.bank)) - np.clip(e, 0, SHOULDER) * FALL
    m = (e < SHOULDER - 0.05) & ~deck; off = h[m] - full[m] + 0.35; near2 = np.abs(D[..., 1][m]) > 40
    most(np.abs(off[near2]), 0.13, "bed is the plane minus 0.35 m", " m")
    report("bed, typical", np.percentile(np.abs(off), 95) < 0.06, f"95 % within {np.percentile(np.abs(off), 95):.3f} m")
    edge = np.interp(s, r.s, r.y) - side * (hw + SHOULDER) * np.tan(np.interp(s, r.s, r.bank)) - SHOULDER * FALL
    m = (e > SHOULDER + 0.1) & (e < BLEND) & ~deck; g = h[m] - edge[m]; most(np.abs(g + 0.10), 0.42, "blend zone meets the shoulder", " m")
    rough = h - gaussian_filter(h, 0.8)
    report("blend zone, bumps", np.percentile(np.abs((g + 0.10)), 90) < 0.15, f"90 % within {np.percentile(np.abs(g + 0.10), 90):.3f} m of the shoulder edge")
    # what is drawn must stay under the road mesh: the engine lifts the ground to the plane and ducks it by 0.45 m there
    q = np.arange(1.0, r.n - 2, 0.5); worst = []
    for f in np.linspace(-1, 1, 13):
        w = np.where(f < 0, np.interp(q, r.s, r.hwl), np.interp(q, r.s, r.hwr)) + 1.6; x, y, z = r.point(q, f * w)
        y = y - np.maximum(np.abs(f * w) - (w - 1.6), 0) * FALL; worst.append(sample(h, x, z) - y)
    worst = np.array(worst); worst = worst[:, ~r.has("bridge")[q.astype(int)]]; most(worst.max(0), -0.12, "raw map stays below the mesh", " m", ".2f")
    gx, gz, sl = slope(h, 2.0); G = load("ground") if os.path.exists(os.path.join(WORK, "ground.npz")) else None
    if G is not None:
        diff = h - G["natural"]; near_ = (e > BLEND + 2) & (e < 24) & ~deck & (G["d"] > 12); up = near_ & (diff < -0.6); down = near_ & (diff > 0.6)
        deg = np.degrees(np.arctan(sl))
        most(np.percentile(deg[up], 99.5) if up.any() else 0, 67, "cut banks", " deg", ".0f")
        most(np.percentile(deg[down], 99) if down.any() else 0, 41, "fill slopes", " deg", ".0f")
    # border: the far map's surface against the near one along the line, and just outside of it
    t = np.linspace(-HALF + 3, HALF - 3, 8191); gap = []; bend = []                         # the corner texels can only follow one of the two sides
    for x, z, nx, nz in ((t, np.full_like(t, -HALF), 0, -1), (t, np.full_like(t, HALF), 0, 1), (np.full_like(t, -HALF), t, -1, 0), (np.full_like(t, HALF), t, 1, 0)):
        near_ = sample(h, x - nx * 1.0, z - nz * 1.0); far_ = sample(fh, x, z, FHALF); both = np.maximum(near_, far_) > -3
        gap.append(np.where(both, near_ - far_, 0))
        bend.append((near_ - sample(h, x - nx * 9, z - nz * 9)) / 8 - (sample(fh, x + nx * 8, z + nz * 8, FHALF) - far_) / 8)
    gap = np.abs(np.concatenate(gap)); most(gap, 0.8, "step at the border", " m")
    report("border, typical", (gap > 0.1).mean() < 0.012, f"{(gap <= 0.1).mean() * 100:.1f} % within 0.1 m")
    report("border, change of slope", np.percentile(np.abs(np.concatenate(bend)), 95) < 0.35, f"95 % below {np.percentile(np.abs(np.concatenate(bend)), 95):.2f}")
    flags(r, h); m = np.hypot(X + 900, Z - 700) < 380
    report("sea floor", h[h < 0].min() > -45 and h[0:N, 0:20].max() < 0, f"deepest {h.min():.0f} m, west edge {h[:, 0:20].max():.1f} m")


def flags(r, h):
    """Flags against the shape of the land beside the road."""
    s = r.s; sea = raster("height.png")
    prof = {}
    for side in (-1, 1):
        rows = []
        for o in (9, 12, 16, 20, 26, 40, 70, 110, 160, 220):
            x, y, z = r.point(s, side * (r.hw(s, side) + o)); base = np.interp(s, r.s, r.y); rows.append(sample(h, x, z) - base)
        prof[side] = np.array(rows)
    for name, side in (("cut_l", -1), ("cut_r", 1)):
        for a, b in roadmod.flag_ranges()[name]:
            w = prof[side][1:5, a + 12:b - 11].max(0)
            report(f"{name} {a}..{b}", w.min() > 2.4 and np.median(w) > 3.6, f"wall {np.median(w):.1f} m, lowest {w.min():.1f} m inside of 26 m")
    for name, side in (("sea_l", -1), ("sea_r", 1)):
        for a, b in roadmod.flag_ranges()[name]:
            low = (prof[side][:, a:b] + r.y[a:b])[6:].min(0); drop = prof[side][5:, a:b].min(0)
            report(f"{name} {a}..{b}", (low < 4).mean() > 0.6 and np.median(drop) < -14,
                    f"water within 220 m on {(low < 4).mean() * 100:.0f} %, ground falls {-np.median(drop):.0f} m")
    b = r.bridge; q = np.arange(b["s0"] + 60, b["s0"] + 101); x, y, z = r.point(q); depth = y - sample(h, x, z)
    report("canyon under the bridge", 38 < depth.max() < 66, f"{depth.max():.0f} m deep"); k = np.abs(gaussian_filter1d(r.kappa, 3)); hair = r.has("hairpin")
    report("hairpin flags", (k[hair] > 1 / 24).mean() > 0.75 and k[hair].min() > 1 / 90 and k[~hair].max() < 1 / 24,
            f"{(k[hair] > 1 / 24).mean() * 100:.0f} % of the flagged metres tighter than R 24, the rest eases in; tightest elsewhere R {1 / k[~hair].max():.0f}")


# ================================================================ maps
def maps(r):
    for name, size, mode in (("height.png", 2048, "I;16"), ("far_height.png", 1024, "I;16"), ("sunvis.png", 2048, "L"), ("control.png", 1024, "RGBA"),
            ("light.png", 1024, "RGBA")):
        f = os.path.join(OUT, name)
        if not os.path.exists(f): report(name, False, "missing"); continue
        head = open(f, "rb").read(29); im = Image.open(f)
        report(name, im.size == (size, size) and im.mode == mode and head[28] == 0, f"{im.size[0]} x {im.size[1]} {im.mode}, {os.path.getsize(f) / 1e6:.2f} MB")
    c = np.asarray(Image.open(os.path.join(OUT, "control.png")), float) / 255; l = np.asarray(Image.open(os.path.join(OUT, "light.png")), float) / 255
    v = np.asarray(Image.open(os.path.join(OUT, "sunvis.png")), float) / 255
    h = raster("height.png").reshape(1024, 2, 1024, 2).mean((1, 3)); land = h > 1; g = c[land].mean(0)
    report("ground cover", 0.35 < g[0] < 0.8 and 0.1 < g[1] < 0.5 and g[2] < 0.35 and g[3] < 0.2, "grass {:.2f}, scrub {:.2f}, dirt {:.2f}, rock {:.2f}".format(*g))
    q = l[land].mean(0)
    report("light", 0.75 < q[0] < 1, f"sky {q[0]:.2f}, shade {q[1]:.3f}, sand {l[..., 2].mean():.3f}, green {q[3]:.2f}, sunlit {v.mean():.2f}")
    s = r.s; x, y, z = r.point(s, 1.5); lit = sample(v, x, z); part = lambda a, b: lit[a:b].mean()
    report("sun on the road", part(60, 420) > 0.9 and part(1900, 2450) > 0.75 and part(4100, 4400) > 0.95 and part(0, 60) > 0.95,
            ", ".join(f"{q['name']} {part(q['s0'], q['s1']):.2f}" for q in r.data["sections"]))
    size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(OUT, "*"))) / 1e6; report("folder", size < 14, f"{size:.1f} MB, limit 14 MB")


# ================================================================ things
def things(r):
    I = json.load(open(os.path.join(OUT, "instances.json"))); W = json.load(open(os.path.join(OUT, "world.json"))); n = I["count"]; box = models(); gr, _ = load_ground(r)
    ok = len(I["pos"]) == 3 * n and len(I["quat"]) == 4 * n and all(len(I[k]) == n for k in ("scale", "type", "tint"))
    report("instances.json", ok and 25000 <= n <= 60000, f"{n} instances of {len(I['types'])} types")
    P = np.array(I["pos"], float).reshape(-1, 3) / 100; Q = np.array(I["quat"], float).reshape(-1, 4) / 32767; sc = np.array(I["scale"], float) / 1000
    T = np.array(I["type"]); tint = np.array(I["tint"]); name = np.array(I["types"])[T]
    report("sorted by type", bool((np.diff(T) >= 0).all()), "yes"); most(np.abs(np.linalg.norm(Q, axis=1) - 1), 0.001, "rotations are unit", "", ".5f")
    whole = all(all(isinstance(v, int) for v in I[k]) for k in ("pos", "quat", "scale", "type", "tint"))
    report("whole numbers", whole and tint.min() >= 0 and tint.max() <= 0xFFFFFF, "pos, quat, scale, type, tint")
    known = set(NOMINAL) | set(box); lacking = [t for t in I["types"] if t not in known and t not in EXTRA]
    report("names", not lacking, "all in the contract" if not lacking else str(lacking)); is_ = lambda *k: np.array([v.startswith(k) for v in name])
    tree = cKDTree(np.stack([r.x, r.z], -1)); dd, i = tree.query(P[:, [0, 2]]); ux, uz = P[:, 0] - r.x[i], P[:, 2] - r.z[i]; o = -ux * r.tz[i] + uz * r.tx[i]
    along = ux * r.tx[i] + uz * r.tz[i]; past = np.abs(along) > 1.2; hw = np.where(o > 0, r.hwr[i], r.hwl[i]); e = np.where(past, dd, np.abs(o)) - hw
    at = [f"{a} s {b}" for a, b in zip(name, i)]; pick = lambda m: [at[k] for k in np.flatnonzero(m)]
    for label, m, lim in (("tree trunks", is_("oak", "cypress"), 3.0), ("rocks", is_("rock", "outcrop"), 1.6), ("cliffs", is_("cliff"), 2.4),
            ("shrubs", is_("shrub", "agave"), 0.9), ("poles", is_("pole"), 2.5), ("signs", is_("sign", "chevron"), 1.7),
            ("everything else", ~is_("arch", "bridge", "oak", "cypress", "rock", "outcrop", "cliff", "shrub", "agave", "pole", "sign", "chevron", "guardrail"), 0.55)):
        if m.any(): least(e[m], lim, f"clear of the asphalt: {label}", " m", ".2f", pick(m))
    # the near side of big rocks, not just their middle
    corners = []; m = np.flatnonzero(is_("rock", "outcrop", "cliff")); lo = np.array([box[v][0] for v in name[m]]); hi = np.array([box[v][1] for v in name[m]])
    for a in (0, 1):
        for b in (0, 1):
            v = np.stack([np.where(a, hi[:, 0], lo[:, 0]), (lo[:, 1] + hi[:, 1]) * 0.2, np.where(b, hi[:, 2], lo[:, 2])], -1) * sc[m, None] * 0.82
            corners.append(P[m] + spin(Q[m], v))
    C = np.concatenate(corners); d2, j = tree.query(C[:, [0, 2]]); lat = -(C[:, 0] - r.x[j]) * r.tz[j] + (C[:, 2] - r.z[j]) * r.tx[j]
    w = np.where(lat > 0, r.hwr[j], r.hwl[j]); least(d2 - w, 0.6, "rock faces keep off the road", " m", ".2f", [at[k] for k in np.tile(m, 4)])
    # standing on the ground
    skip = is_("bridge", "arch", "pier", "seastack", "guardrail", "fence", "cliff"); m = ~skip & (P[:, 1] > 0.5); y = gr.y(P[m, 0], P[m, 2])
    gap = P[m, 1] - y; big = np.array([(box[v][1][1]) for v in name[m]]) * sc[m]; hay = name[m] == "haybale"
    most(gap[~hay], 0.10, "floating above the ground", " m", ".2f", pick(m & (name != "haybale")))
    most(-(gap + big * 0.93)[~hay], 0.05, "buried", " m", ".2f", pick(m & (name != "haybale")))
    # guard rails: on the edge, joined, looking at the road, nowhere without a flag
    m = name == "guardrail"; q = Q[m]; fwd, face = spin(q, np.tile([0.0, 0, 1], (m.sum(), 1))), spin(q, np.tile([-1.0, 0, 0], (m.sum(), 1))); k = i[m]
    sd = np.sign(o[m]); report("rails look at the road", bool(((face[:, 0] * -sd * r.rx[k] + face[:, 2] * -sd * r.rz[k]) > 0.9).all()), f"{m.sum()} segments")
    fl = np.where(sd > 0, r.has("rail_r")[k], r.has("rail_l")[k])
    report("rails where the flags say", bool(fl.all()), "yes" if fl.all() else f"{(~fl).sum()} are not")
    for nm, sd_ in (("rail_l", -1), ("rail_r", 1)):
        for a, b in roadmod.flag_ranges()[nm]:
            z = np.sort(k[(sd == sd_) & (k >= a - 3) & (k <= b + 3)])
            most(np.concatenate([np.diff(z), [z[0] - a, b - z[-1]]]) if len(z) else [99], 5.1, f"{nm} {a}..{b} is closed", " m", ".1f")
    x, z = P[m, 0], P[m, 2]; face_e = e[m] - (-box["guardrail"][0][0]); near_deck = np.minimum(np.abs(k - r.bridge["s0"]), np.abs(k - r.bridge["s1"])) < 12
    most(np.abs(face_e - 1.1)[~near_deck], 0.16, "rail face 1.1 m from the asphalt", " m")
    # poles and wires
    crossed = []
    for line in W["poles"]:
        l = np.array(line); report("pole line", all(v.startswith("pole") for v in name[l]), f"{len(l)} poles"); p = P[l]; q = Q[l]
        ins = [p + spin(q, np.tile(np.array(v), (len(l), 1))) for v in ((-0.95, 9.1, 0), (0, 9.55, 0), (0.95, 9.1, 0))]
        L = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2])); u = np.linspace(0, 1, 41)[None, :, None]; low = []; over = []
        for a in ins:
            w = a[:-1, None] * (1 - u) + a[1:, None] * u; w[..., 1] -= (0.2 + L ** 2 * 0.00055)[:, None] * 4 * u[0, :, 0] * (1 - u[0, :, 0])
            f = w[..., 1] - np.maximum(gr.y(w[..., 0], w[..., 2]), 0); low.append(f.min()); dr, jr = tree.query(w[..., [0, 2]].reshape(-1, 3 - 1))
            on = dr < 5; over.append((w[..., 1].ravel() - r.y[jr])[on].min() if on.any() else 99)
        report("pole spacing", ((L > 41) & (L < 51)).mean() > 0.85 and L.max() < 60,
                f"{((L > 41) & (L < 51)).mean() * 100:.0f} % of spans 41..51 m, {np.sort(L)[0]:.0f} to {L.max():.0f} m")
        least(low, 4.0, "wires above the ground", " m", ".1f"); least(over, 5.6, "wires above the road", " m", ".1f")
        side = np.sign(o[l]); s_ = i[l]; k = np.flatnonzero(np.diff(side) != 0); crossed.append(len(k)); print(f"        crosses the road {len(k)} times, near {s_[k].tolist()}")
        a = spin(q, np.tile([1.0, 0, 0], (len(l), 1))); t = np.diff(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        report("cross arms square to the wire", bool((np.abs((a[:-1] * t).sum(1)) < 0.62).all() and ((a[:-1] * a[1:]).sum(1) > -0.2).all()),
                f"at most {np.degrees(np.arcsin(np.abs((a[:-1] * t).sum(1)).max())):.0f} deg off")
    report("the line crosses the road", sum(crossed) == 2, f"{sum(crossed)} times")
    # signs look at the rider
    m = is_("sign", "chevron"); f = spin(Q[m], np.tile([0.0, 0, 1], (m.sum(), 1))); back = np.maximum(i[m] - 28, 0)
    vx, vz = r.x[back] - P[m, 0], r.z[back] - P[m, 2]; q = (f[:, 0] * vx + f[:, 2] * vz) / np.hypot(vx, vz)
    least(q, 0.72, "signs face the rider", "", ".2f", pick(m))
    k3 = gaussian_filter1d(r.kappa, 3); ch = is_("chevron"); right = k3[i[ch]] > 0
    report("chevrons on the outside", bool((np.sign(o[ch]) == np.where(right, -1, 1)).all() and (np.where(right, "chevron", "chevron_l") == name[ch]).all()),
            f"{ch.sum()} boards")
    avenue = is_("oak") & (i >= 60) & (i <= 420) & (e < 9)
    report("the avenue", (avenue & (o > 0)).sum() >= 16 and (avenue & (o < 0)).sum() >= 16, f"{(avenue & (o < 0)).sum()} oaks left, {(avenue & (o > 0)).sum()} right")
    for a, b in roadmod.flag_ranges()["cut_l"]:
        c_ = is_("cliff") & (o < 0) & (i >= a - 6) & (i <= b + 6); report(f"rock in cut_l {a}..{b}", c_.sum() >= (b - a) / 11, f"{c_.sum()} modules")
    for a, b in roadmod.flag_ranges()["cut_r"]:
        c_ = is_("cliff") & (o > 0) & (i >= a - 6) & (i <= b + 6); report(f"rock in cut_r {a}..{b}", c_.sum() >= (b - a) / 11, f"{c_.sum()} modules")
    # lists for the engine
    sh = W["shots"]
    report("shots", 8 <= len(sh) <= 12 and all(math.isfinite(float(v[k])) for v in sh for k in ("x", "y", "z", "tx", "ty", "tz", "s")), ", ".join(v["name"] for v in sh))
    a = np.array([[v["x"], v["y"], v["z"]] for v in sh]); b = np.array([[v["tx"], v["ty"], v["tz"]] for v in sh])
    least(a[:, 1] - np.maximum(gr.y(a[:, 0], a[:, 2]), 0), 0.45, "shots above the ground", " m", ".2f", [v["name"] for v in sh])
    u = np.linspace(0.02, 0.93, 90)[None, :, None]; ray = a[:, None] * (1 - u) + b[:, None] * u; free = (ray[..., 1] - gr.y(ray[..., 0], ray[..., 2])).min(1)
    least(free, -0.6, "shots see what they watch", " m", ".1f", [v["name"] for v in sh]); g = np.array(W["gulls"])
    least(g[:, 1] - np.maximum(gr.y(g[:, 0], g[:, 2]), 0), 8, "gulls fly clear", " m", ".0f"); p = W["parking"]
    report("parking", abs(gr.y(p["x"], p["z"]) - p["y"]) < 0.6 and len(p["corners"]) == 4, f"{p['length']:.0f} x {p['width']:.0f} m at ({p['x']:.0f}, {p['z']:.0f})")
    cnt = {k: int(is_(k).sum()) for k in ("oak", "cypress", "shrub", "agave", "rock", "outcrop", "cliff", "pebbles", "pole", "guardrail", "chevron", "sign",
            "delineator", "fence", "seastack")}
    print("        " + ", ".join(f"{k} {v}" for k, v in cnt.items()))


EXTRA = {"bridge", "arch_start", "arch_finish", "beach_shack", "lifeguard_tower", "picnic_table", "surf_rack", "bench", "pier", "pole", "pole_transformer",
        "sign_turn_l", "sign_turn_r", "sign_hairpin_l", "sign_hairpin_r", "sign_winding", "sign_grade", "sign_speed", "chevron", "chevron_l", "guardrail",
        "guardrail_end", "delineator", "fence", "cone", "haybale", "mailbox", "trash_can", "boulder_sign"}


def spin(q, v):
    u = q[:, :3]; t = 2 * np.cross(u, v); return v + q[:, 3:] * t + np.cross(u, t)


if __name__ == "__main__":
    r = load_road(); parts = dict(road=road, ground=ground, maps=maps, things=things)
    for k in sys.argv[1:] or parts: print(f"{k}:"); parts[k](r)
    print(f"{len(bad)} failed: {', '.join(bad)}" if bad else "all checks passed"); sys.exit(1 if bad else 0)
