"""Quick pictures without Blender: marches the height maps and stamps simple shapes for the things on them, about two seconds a view.
Good for composition, sight lines and colour; preview.py renders the real models.

    python art/world/glance.py [road metres ...] [shots] [--size 640x360] [--out name]        -> $DK_WORK/glance/<name>.png, one contact sheet
"""
from __future__ import annotations
import sys
import numpy as np
from common import *

SIZE = (640, 360)
DEFAULT = [6, 60, 130, 250, 372, 520, 640, 706, 800, 900, 985, 1080, 1180, 1290, 1395, 1500, 1560, 1640, 1730, 1850, 1962, 2060, 2180, 2300, 2420, 2492, 2590,
        2720, 2868, 2990, 3080, 3180, 3300, 3402, 3500, 3580, 3700, 3820, 3960, 4100, 4205, 4392]


@nb.njit(inline="always")
def _b(a, x, z, half):
    n = a.shape[0]; u = min(max((x + half) * n / (2 * half) - 0.5, 0.0), n - 1.001); v = min(max((z + half) * n / (2 * half) - 0.5, 0.0), n - 1.001)
    i = int(u); j = int(v); f = u - i; g = v - j
    return (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g


@nb.njit(inline="always")
def _land(h, fh, x, z):
    m = max(abs(x), abs(z)); return _b(h, x, z, 2048.0) if m < 2046 else _b(fh, x, z, 16384.0) if m < 16380 else -40.0


@nb.njit(inline="always")
def _sky(dx, dy, dz, S):
    q = max(dx * S[0] + dy * S[1] + dz * S[2], 0.0); e = max(dy, 0.0); k = math.exp(-e * 5.5); g = q ** 6
    r = 0.20 + 0.42 * k + 0.55 * g * k; gr = 0.33 + 0.33 * k + 0.26 * g * k; b = 0.56 + 0.14 * k - 0.10 * g * k; s = 5.0 * q ** 900 + 0.8 * q ** 60
    return r + s, gr + s * 0.82, b + s * 0.55


@nb.njit(parallel=True)
def march(W, H, eye, f, rt, up, tn, h, fh, cov, lig, sunv, off, hwm, S, deck, col, dep):
    asp = W / H
    for py in nb.prange(H):
        for px in range(W):
            a = (2 * (px + 0.5) / W - 1) * tn * asp; b = (1 - 2 * (py + 0.5) / H) * tn; d0 = f[0] + rt[0] * a + up[0] * b; d1 = f[1] + rt[1] * a + up[1] * b
            d2 = f[2] + rt[2] * a + up[2] * b; l = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2); d0 /= l; d1 /= l; d2 /= l
            t = 0.2; hit = -1.0; last = 0.0
            for _ in range(900):
                y = eye[1] + d1 * t
                if d1 > 0 and y > 1440: break
                g = max(_land(h, fh, eye[0] + d0 * t, eye[2] + d2 * t), 0.0); c = y - g
                if c < 0.004 + 0.0002 * t:
                    lo = last; hi = t
                    for _ in range(7):
                        m = (lo + hi) / 2
                        if eye[1] + d1 * m - max(_land(h, fh, eye[0] + d0 * m, eye[2] + d2 * m), 0.0) < 0: hi = m
                        else: lo = m
                    hit = hi; break
                last = t; t += max(0.05 + 0.0016 * t, 0.42 * c)
                if t > 24000: break
            # the bridge deck
            on = False; q = d0 * deck[9] + d1 * deck[10] + d2 * deck[11]
            if abs(q) > 1e-6:
                k = ((deck[0] - eye[0]) * deck[9] + (deck[1] - eye[1]) * deck[10] + (deck[2] - eye[2]) * deck[11]) / q
                if k > 0.1 and (hit < 0 or k < hit):
                    X = eye[0] + d0 * k - deck[0]; Y = eye[1] + d1 * k - deck[1]; Z = eye[2] + d2 * k - deck[2]; u = X * deck[3] + Y * deck[4] + Z * deck[5]
                    v = X * deck[6] + Z * deck[8]
                    if 0 < u < deck[12] and abs(v) < 5.3: on = True; hit = k; dv = v
            R, G, B = _sky(d0, d1, d2, S); hr, hg, hb = _sky(d0, 0.0, d2, S)
            if hit > 0:
                x = eye[0] + d0 * hit; z = eye[2] + d2 * hit; y = eye[1] + d1 * hit; near = max(abs(x), abs(z)) < 2040; sv = _b(sunv, x, z, 2048.0) if near else 1.0
                if not on and _land(h, fh, x, z) < 0.03:
                    n1 = 0.045 * (_gn(x * 0.35, z * 0.2, 5) + _gn(x * 0.06, z * 0.09, 6)); n2 = 0.045 * _gn(x * 0.3, z * 0.33, 7)
                    m = 1 / math.sqrt(1 + n1 * n1 + n2 * n2); k = d0 * n1 * m + d1 * m + d2 * n2 * m; r0 = d0 - 2 * k * n1 * m; r1 = abs(d1 - 2 * k * m)
                    r2 = d2 - 2 * k * n2 * m
                    F = 0.03 + 0.97 * (1 - min(abs(k), 1.0)) ** 5; sr, sg, sb = _sky(r0, r1, r2, S)
                    g = max(r0 * S[0] + r1 * S[1] + r2 * S[2], 0.0) ** 140 * 3.0 * sv; deepv = min(max(-_land(h, fh, x, z) / 9, 0.0), 1.0)
                    R = (0.05 * (1 - deepv) + 0.012) * (1 - F) + sr * F * 0.8 + g; G = (0.16 * (1 - deepv) + 0.055) * (1 - F) + sg * F * 0.8 + g * 0.8
                    B = (0.17 * (1 - deepv) + 0.085) * (1 - F) + sb * F * 0.8 + g * 0.5
                else:
                    e = 1.0 + 0.004 * hit; gx = (_land(h, fh, x + e, z) - _land(h, fh, x - e, z)) / (2 * e)
                    gz = (_land(h, fh, x, z + e) - _land(h, fh, x, z - e)) / (2 * e); m = 1 / math.sqrt(1 + gx * gx + gz * gz)
                    n0, n1, n2 = -gx * m, m, -gz * m
                    big = _gn(x * 0.028, z * 0.028, 11); mid = _gn(x * 0.16, z * 0.16, 12); fine = _gn(x * 1.3, z * 1.3, 13) * math.exp(-hit / 60); sky = 1.0
                    shd = 0.0; sand = 0.0
                    if near:
                        g_ = _b(cov[0], x, z, 2048.0); s_ = _b(cov[1], x, z, 2048.0); di = _b(cov[2], x, z, 2048.0); ro = _b(cov[3], x, z, 2048.0)
                        sky = _b(lig[0], x, z, 2048.0); shd = _b(lig[1], x, z, 2048.0); sand = _b(lig[2], x, z, 2048.0)
                    else:
                        q = min(max(0.5 - 0.9 * (n0 * 0.6 + n2 * 0.8) + big * 0.7, 0.0), 1.0); g_ = 1 - q; s_ = q * 0.9; di = 0.12
                        ro = min(max(((1 - n1) - 0.34) / 0.21, 0.0), 1.0)
                    g_ = g_ * 0.95 + 0.06; w = g_ + s_ + di + ro + sand * 1.3 + 1e-6; A0 = (g_ * 0.50 + s_ * 0.17 + di * 0.40 + ro * 0.40 + sand * 0.80) / w
                    A1 = (g_ * 0.375 + s_ * 0.18 + di * 0.29 + ro * 0.345 + sand * 0.68) / w
                    A2 = (g_ * 0.165 + s_ * 0.085 + di * 0.18 + ro * 0.275 + sand * 0.50) / w; v = 1 + 0.16 * big + 0.16 * mid + 0.25 * fine; A0 *= v; A1 *= v
                    A2 *= v
                    o = _b(off, x, z, 2048.0) if near else 99.0; hw = 0.0; gl = g_ / w; o = dv if on else o
                    if abs(o) < 14:
                        hw = _b(hwm, x, z, 2048.0); eo = abs(o) - hw; p = 0.006 + 0.0012 * hit
                        if eo < 0:
                            A0 = A1 = A2 = 0.115 * (1 + 0.2 * fine + 0.1 * mid); gl = 0
                            if abs(abs(o) - 0.13) < 0.055 + p * 0.5: A0, A1, A2 = 0.62, 0.42, 0.07
                            if abs(eo + 0.24) < 0.06 + p * 0.5: A0 = A1 = A2 = 0.62
                        elif eo < 2.2: k = eo / 2.2; k = k * k; A0 = A0 * k + 0.33 * (1 - k); A1 = A1 * k + 0.27 * (1 - k); A2 = A2 * k + 0.20 * (1 - k); gl *= k
                    if on: n0, n1, n2 = 0.0, 1.0, 0.0
                    li = max(n0 * S[0] + n1 * S[1] + n2 * S[2], 0.0) * sv * (1 - shd)
                    back = max(d0 * S[0] + d2 * S[2], 0.0) ** 3 * gl * sv * (1 - shd) * 0.42; am = sky * (0.55 + 0.45 * n1)
                    R = A0 * (3.5 * (li + back) + 0.34 * am); G = A1 * (2.55 * (li + back) + 0.43 * am); B = A2 * (1.55 * (li + back) + 0.60 * am)
                k = 1 - math.exp(-(hit / 6800.0) ** 1.1); R = R * (1 - k) + hr * k * 0.95; G = G * (1 - k) + hg * k * 0.95; B = B * (1 - k) + hb * k * 0.95
            col[py, px, 0] = R; col[py, px, 1] = G; col[py, px, 2] = B; dep[py, px] = hit if hit > 0 else 1e9


from common import _gn                       # noqa: E402  (numba needs the name when march is compiled, not before)


@nb.njit
def stamp(W, H, eye, f, rt, up, tn, P, R, C, kind, vis, S, col, dep):
    """kind 0 = crown or bush (ragged ellipse), 1 = stone (firm ellipse), 2 = upright bar, 3 = dead flat board."""
    asp = W / H
    for k in range(P.shape[0]):
        x, y, z = P[k, 0] - eye[0], P[k, 1] - eye[1], P[k, 2] - eye[2]; t = x * f[0] + y * f[1] + z * f[2]
        if t < 0.6: continue
        s = H / (2 * tn * t); cx = W / 2 + (x * rt[0] + y * rt[1] + z * rt[2]) * s; cy = H / 2 - (x * up[0] + y * up[1] + z * up[2]) * s
        rx = max(R[k, 0] * s, 0.55); ry = max(R[k, 1] * s, 0.55)
        if cx + rx < 0 or cx - rx > W or cy + ry < 0 or cy - ry > H or rx > 4 * W: continue
        dist = math.sqrt(x * x + y * y + z * z); fog = 1 - math.exp(-(dist / 6800.0) ** 1.1); hr, hg, hb = _sky(x / dist, 0.0, z / dist, S)
        q = max((x * S[0] + z * S[2]) / dist, 0.0)
        for j in range(max(0, int(cy - ry * 1.15)), min(H, int(cy + ry * 1.15) + 1)):
            for i in range(max(0, int(cx - rx * 1.15)), min(W, int(cx + rx * 1.15) + 1)):
                u = (i + 0.5 - cx) / rx; v = (cy - j - 0.5) / ry; r = u * u + v * v
                if kind[k] == 0: r += 0.55 * _gn(u * 3 + k * 1.7, v * 3, k) + (0.4 * _gn(u * 9, v * 9 + k, 3) if rx > 6 else 0.0)
                if kind[k] >= 2: r = 0.0 if abs(u) < 1 and abs(v) < 1 else 2.0
                if r > 1: continue
                w = math.sqrt(max(1 - min(u * u + v * v, 1), 0.0)); d = t - w * R[k, 0] * 0.8
                if d > dep[j, i]: continue
                dep[j, i] = d; n0 = rt[0] * u + up[0] * v - f[0] * w; n1 = rt[1] * u + up[1] * v - f[1] * w; n2 = rt[2] * u + up[2] * v - f[2] * w
                li = max(n0 * S[0] + n1 * S[1] + n2 * S[2], 0.0) * vis[k]; am = 0.45 + 0.4 * v
                if kind[k] == 0: li = li * 0.8 + 0.30 * q ** 4 * max(min(u * u + v * v, 1.0), 0.0) * vis[k]
                if kind[k] == 3: li = 0.5; am = 1.0
                g = 1 + 0.35 * _gn(u * 4 + k, v * 4, 9)
                for c, a, b, hz in ((0, 3.5, 0.34, hr), (1, 2.55, 0.43, hg), (2, 1.55, 0.60, hb)): col[j, i, c] = C[k, c] * g * (a * li + b * am) * (1 - fog) + hz * fog * 0.95


LOOK = dict(oak=(0, (0.085, 0.105, 0.04)), cypress=(0, (0.05, 0.075, 0.035)), shrub_sage=(0, (0.20, 0.22, 0.14)), shrub_dry=(0, (0.30, 0.22, 0.12)),
        shrub=(0, (0.11, 0.13, 0.05)), agave=(0, (0.17, 0.22, 0.14)), rock=(1, (0.36, 0.32, 0.26)), outcrop=(1, (0.40, 0.34, 0.26)),
        cliff=(1, (0.46, 0.36, 0.25)), seastack=(1, (0.30, 0.27, 0.23)), pole=(2, (0.10, 0.075, 0.055)), chevron=(3, (0.75, 0.55, 0.06)),
        sign=(3, (0.75, 0.55, 0.06)), guardrail=(3, (0.40, 0.41, 0.42)), fence=(2, (0.28, 0.22, 0.17)), delineator=(3, (0.8, 0.8, 0.8)),
        cone=(3, (0.8, 0.22, 0.04)), haybale=(1, (0.55, 0.42, 0.18)), arch=(2, (0.35, 0.10, 0.07)), beach_shack=(1, (0.40, 0.42, 0.40)),
        van=(1, (0.5, 0.5, 0.42)), wagon=(1, (0.5, 0.35, 0.28)), pickup=(1, (0.35, 0.42, 0.45)), lifeguard=(1, (0.5, 0.45, 0.35)))


def things():
    I = json.load(open(os.path.join(OUT, "instances.json"))); box = models(); n = I["count"]; P = np.array(I["pos"], float).reshape(n, 3) / 100
    sc = np.array(I["scale"], float) / 1000; T = np.array(I["type"]); q = np.array(I["quat"], float).reshape(n, 4) / 32767; keep = []; R = np.zeros((n, 2))
    C = np.zeros((n, 3)); K = np.zeros(n, int); tint = np.array(I["tint"])
    for t, name in enumerate(I["types"]):
        m = T == t; look = next((v for k, v in LOOK.items() if name.startswith(k)), None)
        if look is None or name not in box: continue
        long = name.startswith(("guardrail", "fence", "cliff")) and not name.endswith("end")
        lo, hi = box[name]; K[m], c = look; C[m] = c; w = max(hi[0] - lo[0], hi[2] - lo[2]) / 2
        w = {"pole": 0.14, "arch": 0.3, "chevron": 0.32, "sign": 0.42}.get(name.split("_")[0], w); R[m, 0] = w * sc[m]
        R[m, 1] = (hi[1] - max(lo[1], -0.1)) / 2 * sc[m]
        if name.startswith("oak"): R[m, 0] *= 0.9; R[m, 1] = hi[1] * sc[m] * 0.36; P[m, 1] += hi[1] * sc[m] * 0.63
        elif name.startswith(("chevron", "sign")): R[m, 1] = 0.4; P[m, 1] += hi[1] - 0.42
        else: P[m, 1] += R[m, 1] + max(lo[1], -0.1) * sc[m]
        if not long: keep.append(np.flatnonzero(m))
    C *= np.stack([tint >> 16 & 255, tint >> 8 & 255, tint & 255], -1) / 255; k = np.concatenate(keep); rows = [(P[k], R[k], C[k], K[k])]
    # long things in pieces, so that they turn with the view
    for name, ax, half, parts in (("guardrail", 2, 2.0, 12), ("fence", 0, 1.5, 6), ("cliff", 0, 4.0, 5)):
        m = np.flatnonzero(np.array([v.startswith(name) and not v.endswith("end") for v in I["types"]])[T]); v = np.zeros((len(m), 3)); v[:, ax] = 1
        u = q[m, :3]; t = 2 * np.cross(u, v); v = v + q[m, 3:] * t + np.cross(u, t); R[m, 0] = half / parts * sc[m] * (1.25 if name == "cliff" else 1)
        R[m, 1] *= 0.55 if name == "guardrail" else 1; P[m, 1] += 0.25 if name == "guardrail" else 0
        for a in (np.arange(parts) + 0.5) / parts * 2 - 1: rows.append((P[m] + v * (a * half * sc[m])[:, None], R[m].copy(), C[m], K[m]))
    return tuple(np.concatenate(v) for v in zip(*rows))


def scene():
    r = load_road(); gr, g = load_ground(r); h = gr.raster(); w = json.load(open(os.path.join(OUT, "world.json")))
    fh = np.asarray(Image.open(os.path.join(OUT, "far_height.png")), float) / 65535 * (w["far"]["max"] - w["far"]["min"]) + w["far"]["min"]
    rd = lambda n: np.asarray(Image.open(os.path.join(OUT, n)), np.float32) / 255; c, l, v = rd("control.png"), rd("light.png"), rd("sunvis.png")
    s = np.maximum(g["s"], 0); off = np.where(g["s"] >= 0, g["off"], 99).astype(np.float32)
    hw = np.where(off > 0, np.interp(s, r.s, r.hwr), np.interp(s, r.s, r.hwl)).astype(np.float32)
    off = np.where(r.has("bridge")[np.clip(s.astype(int), 0, r.n - 1)], 99, off).astype(np.float32)
    b = r.bridge; t = np.array([np.sin(b["yaw"]) * np.cos(b["pitch"]), np.sin(b["pitch"]), np.cos(b["yaw"]) * np.cos(b["pitch"])])
    q = np.array([-np.cos(b["yaw"]), 0, np.sin(b["yaw"])])
    deck = np.concatenate([[b["x"], b["y"], b["z"]], t, q, np.cross(q, t) * np.sign(np.cross(q, t)[1]), [160.0]]); P = things()
    vis = sample(v, P[0][:, 0], P[0][:, 2])
    return dict(r=r, h=h.astype(np.float32), fh=fh.astype(np.float32), cov=np.ascontiguousarray(np.moveaxis(c, -1, 0)),
            lig=np.ascontiguousarray(np.moveaxis(l, -1, 0)), sun=v, off=off, hw=hw, deck=deck, P=P, vis=vis, info=w)


def picture(sc, eye, to, fov=60.0, size=SIZE, bright=1.0):
    W, H = size; f = np.array(to, float) - eye; f /= np.linalg.norm(f); rt = np.cross(f, [0, 1, 0]); rt /= np.linalg.norm(rt); up = np.cross(rt, f)
    tn = math.tan(math.radians(fov / 2)); col = np.zeros((H, W, 3)); dep = np.zeros((H, W)); eye = np.array(eye, float)
    march(W, H, eye, f, rt, up, tn, sc["h"], sc["fh"], sc["cov"], sc["lig"], sc["sun"], sc["off"], sc["hw"], SUN, sc["deck"], col, dep); P, R, C, K = sc["P"]
    m = (np.linalg.norm(P - eye, axis=1) < 3200) & (((P - eye) * f).sum(1) > 0)
    stamp(W, H, eye, f, rt, up, tn, P[m], R[m], C[m], K[m], sc["vis"][m], SUN, col, dep)
    x = col * 0.52 * bright; x = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14); return Image.fromarray((np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))


def rider(sc, s, back=4.0, high=1.6, d=1.5):
    """1.6 m above the road, 4 m behind a rider, looking along the road."""
    r = sc["r"]; x, y, z = (float(v) for v in r.point(max(s - back, 0.0), d)); a, b, c = (float(v) for v in r.point(min(s + 16.0, r.n - 1), d * 0.8))
    return np.array([x, y + high, z]), np.array([a, b + 1.0, c])


def sheet(pics, names, cols=4):
    from PIL import ImageDraw, ImageFont
    w, h = pics[0].size; rows = -(-len(pics) // cols); im = Image.new("RGB", (cols * w, rows * (h + 18)), (18, 18, 18)); d = ImageDraw.Draw(im); font = ImageFont.load_default(13)
    for i, (p, n) in enumerate(zip(pics, names)): x, y = i % cols * w, i // cols * (h + 18); im.paste(p, (x, y + 18)); d.text((x + 5, y + 1), n, fill=(235, 225, 200), font=font)
    return im


def main():
    a = sys.argv[1:]; opt = lambda k, d: a.pop(a.index(k) + 1) if k in a and a.index(k) + 1 < len(a) else d
    size = tuple(int(v) for v in opt("--size", "%dx%d" % SIZE).split("x")); out = opt("--out", "sheet"); cols = int(opt("--cols", "4"))
    a = [v for v in a if not v.startswith("--")]
    sc = scene(); log("loaded"); d = os.path.join(WORK, "glance"); os.makedirs(d, exist_ok=True); sec = sc["r"].data["sections"]; pics, names = [], []
    for v in a or DEFAULT:
        if v == "shots":
            for q in sc["info"]["shots"]: pics.append(picture(sc, [q["x"], q["y"], q["z"]], [q["tx"], q["ty"], q["tz"]], 42, size)); names.append(q["name"])
        else: s = float(v); pics.append(picture(sc, *rider(sc, s), size=size)); names.append(f"{int(s)}  {next(q['name'] for q in sec if s <= q['s1'])}")
    for p, n in zip(pics, names): p.save(os.path.join(d, n.split()[0].lower() + ("" if n[0].isdigit() else "_" + n.split()[-1].lower()) + ".png"))
    sheet(pics, names, min(cols, len(pics))).save(os.path.join(d, out + ".png")); log("wrote", os.path.join(d, out + ".png"))


if __name__ == "__main__":
    main()
