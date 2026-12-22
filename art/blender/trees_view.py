"""Game-light viewer for plant GLBs: a small software renderer that does what the engine does.

It reads the exported file (not the Blender scene) and draws it with the engine's cut-out rule and mips, normal maps on bent
vertex normals, a sun shadow map, sky fill times crown occlusion and the engine's leaf lighting.  Seconds per picture, no GPU.

    python art/blender/trees_view.py oak_a.glb oak_a_LOD0 out.png [--views 20,200] [--dist 16] [--eye 1.4] ...
"""
from trees_lib import *
import json, struct, io, argparse
from PIL import Image

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_glb(path):
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n]); p = 20 + n
    blob = b[p + 8:p + 8 + struct.unpack("<I", b[p:p + 4])[0]]

    def acc(i):
        a = g["accessors"][i]; bv = g["bufferViews"][a["bufferView"]]; o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        dt = CT[a["componentType"]]; k = NC[a["type"]]
        x = np.frombuffer(blob, dt, a["count"] * k, o).reshape(a["count"], k)
        if a.get("normalized"):
            x = x.astype(np.float32) / np.iinfo(dt).max
        return x

    def image(tex):
        if tex is None:
            return None
        t = g["textures"][tex["index"]]; src = t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        bv = g["bufferViews"][g["images"][src]["bufferView"]]; o = bv.get("byteOffset", 0)
        return np.asarray(Image.open(io.BytesIO(blob[o:o + bv["byteLength"]])).convert("RGBA"))
    mats = []
    for m in g.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        mats.append(dict(name=m["name"], base=image(pbr.get("baseColorTexture")), normal=image(m.get("normalTexture")), orm=image(pbr.get("metallicRoughnessTexture")),
                         shader=m.get("extras", {}).get("dk_shader"), two=m.get("doubleSided", False), alpha=m.get("alphaMode", "OPAQUE") != "OPAQUE"))
    nodes = {}
    for nd in g["nodes"]:
        if "mesh" in nd:
            pr = []
            for q in g["meshes"][nd["mesh"]]["primitives"]:
                at = q["attributes"]; P = acc(at["POSITION"]).astype(np.float32)
                pr.append(dict(P=P, N=acc(at["NORMAL"]).astype(np.float32), UV=acc(at["TEXCOORD_0"]).astype(np.float32),
                               T=acc(at["TANGENT"]).astype(np.float32) if "TANGENT" in at else np.tile(np.float32([1, 0, 0, 1]), (len(P), 1)),
                               C=acc(at["COLOR_0"]).astype(np.float32) if "COLOR_0" in at else np.ones((len(P), 4), np.float32),
                               I=acc(q["indices"]).astype(np.int32).reshape(-1, 3), m=q["material"]))
            nodes[nd["name"]] = pr
    return nodes, mats


def pack_textures(mats, keep_coverage=True):
    """Every material's maps in one uint8 array: rgb (sRGB), alpha, normal xyz, occlusion, roughness, metal or translucency."""
    data, lev, off = [], np.zeros((len(mats), 13, 3), np.int64), 0
    for i, m in enumerate(mats):
        H, W = m["base"].shape[:2] if m["base"] is not None else (4, 4)

        def fit(im, default):
            if im is None:
                return np.tile(np.uint8(default), (H, W, 1))
            return im if im.shape[:2] == (H, W) else np.asarray(Image.fromarray(im).resize((W, H), Image.BILINEAR))
        L = np.concatenate([fit(m["base"], [200, 200, 200, 255]), fit(m["normal"], [128, 128, 255, 255])[..., :3], fit(m["orm"], [255, 160, 0, 255])[..., :3]], -1).astype(np.float32)
        L[..., :3] = (L[..., :3] / 255) ** 2.2 * 255
        if not m["alpha"]:
            L[..., 3] = 255
        cov0 = None; k = 0
        while True:
            h, w = L.shape[:2]; q = L.copy()
            if m["alpha"]:
                if cov0 is None:
                    cov0 = (L[..., 3] > 127.5).mean()
                elif keep_coverage:                     # keep the share of texels that pass the alpha test
                    t = np.quantile(L[..., 3], 1 - cov0); q[..., 3] = np.clip(L[..., 3] * 127.5 / max(t, 8.0), 0, 255)
            q[..., :3] = (np.clip(q[..., :3], 0, 255) / 255) ** (1 / 2.2) * 255
            data.append(np.rint(np.clip(q, 0, 255)).astype(np.uint8).reshape(-1, 10)); lev[i, k] = (off, w, h); off += h * w; k += 1
            if min(h, w) <= 1 or k == 12:
                break
            L = 0.25 * (L[0:h // 2 * 2:2, 0:w // 2 * 2:2] + L[1:h // 2 * 2:2, 0:w // 2 * 2:2] + L[0:h // 2 * 2:2, 1:w // 2 * 2:2] + L[1:h // 2 * 2:2, 1:w // 2 * 2:2])
        lev[i, k:] = lev[i, k - 1]; lev[i, 12, 0] = k
    return np.concatenate(data), lev


@njit(cache=True, fastmath=True, inline="always")
def _tex(TX, lev, m, u, v, lod, ch):
    n = lev[m, 12, 0]; lod = min(max(lod, 0.0), n - 1.0); l0 = int(lod); f = lod - l0; r = 0.0
    for q in range(2):
        l = min(l0 + q, n - 1); wt = (1 - f) if q == 0 else f
        if wt <= 0:
            continue
        o, w, h = lev[m, l, 0], lev[m, l, 1], lev[m, l, 2]
        x = u * w - 0.5; y = v * h - 0.5; ix = int(math.floor(x)); iy = int(math.floor(y)); fx = x - ix; fy = y - iy
        x0 = ix % w; x1 = (ix + 1) % w; y0 = iy % h; y1 = (iy + 1) % h
        r += wt * ((TX[o + y0 * w + x0, ch] * (1 - fx) + TX[o + y0 * w + x1, ch] * fx) * (1 - fy) + (TX[o + y1 * w + x0, ch] * (1 - fx) + TX[o + y1 * w + x1, ch] * fx) * fy)
    return r / 255.0


@njit(cache=True, parallel=True, fastmath=True)
def raster(S, UV, I, M, TX, lev, cut, two, W, H, bias, nb=16, af=None, aniso=1.0, eng=False):
    """S = (x, y pixels, 1/w, z). Returns triangle ids, perspective-correct barycentrics, depth and the mip level per triangle.
    eng = the cut-out rule of src/engine/wgsl/objects.ts: the threshold falls and dithers as the mip level rises."""
    tid = np.full((H, W), -1, np.int32); zb = np.full((H, W), np.float32(1e9), np.float32)
    B = np.zeros((H, W, 2), np.float32); LOD = np.zeros(I.shape[0], np.float32); MIP = np.zeros(I.shape[0], np.float32)
    if af is None:
        af = np.ones(I.shape[0], np.float32)
    for t in prange(I.shape[0]):
        a, b, c = I[t, 0], I[t, 1], I[t, 2]; m = M[t]
        x1, y1, x2, y2 = S[b, 0] - S[a, 0], S[b, 1] - S[a, 1], S[c, 0] - S[a, 0], S[c, 1] - S[a, 1]; det = x1 * y2 - x2 * y1
        if abs(det) < 1e-6:
            LOD[t] = 12; continue
        w, h = lev[m, 0, 1], lev[m, 0, 2]
        du1, dv1, du2, dv2 = (UV[b, 0] - UV[a, 0]) * w, (UV[b, 1] - UV[a, 1]) * h, (UV[c, 0] - UV[a, 0]) * w, (UV[c, 1] - UV[a, 1]) * h
        ux, vx = (du1 * y2 - du2 * y1) / det, (dv1 * y2 - dv2 * y1) / det
        uy, vy = (du2 * x1 - du1 * x2) / det, (dv2 * x1 - dv1 * x2) / det
        e, f, g = ux * ux + vx * vx, uy * uy + vy * vy, ux * uy + vx * vy      # longer axis of the texel footprint, divided by the anisotropy the sampler can undo
        tr = 0.5 * (e + f); dd = math.sqrt(max(tr * tr - (e * f - g * g), 0.0)); a1 = math.sqrt(max(tr + dd, 1e-12)); a0 = math.sqrt(max(tr - dd, 1e-12))
        LOD[t] = max(0.0, math.log2(a1 / min(aniso, max(a1 / a0, 1.0))) + bias); MIP[t] = max(0.0, 0.5 * math.log2(max(e, f, 1e-12)) + bias)
    for band in prange(nb):
        yb0 = band * H // nb; yb1 = (band + 1) * H // nb
        for t in range(I.shape[0]):
            a, b, c = I[t, 0], I[t, 1], I[t, 2]
            if S[a, 2] <= 0 or S[b, 2] <= 0 or S[c, 2] <= 0:
                continue
            ax, ay, bx, by, cx, cy = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]
            y0 = max(yb0, int(math.floor(min(ay, by, cy) - 0.5))); y1 = min(yb1 - 1, int(math.ceil(max(ay, by, cy) - 0.5)))
            x0 = max(0, int(math.floor(min(ax, bx, cx) - 0.5))); x1 = min(W - 1, int(math.ceil(max(ax, bx, cx) - 0.5)))
            if y0 > y1 or x0 > x1:
                continue
            det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay); m = M[t]
            if abs(det) < 1e-9 or (det > 0 and not two[m]):    # y runs down, so front faces are negative
                continue
            inv = 1.0 / det; wa, wb, wc = S[a, 2], S[b, 2], S[c, 2]
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    px, py = x + 0.5 - ax, y + 0.5 - ay
                    u = (px * (cy - ay) - (cx - ax) * py) * inv; v = ((bx - ax) * py - px * (by - ay)) * inv
                    if u < 0 or v < 0 or u + v > 1:
                        continue
                    k0, k1, k2 = (1 - u - v) * wa, u * wb, v * wc; wi = 1.0 / (k0 + k1 + k2); k0 *= wi; k1 *= wi; k2 *= wi
                    z = S[a, 3] * k0 + S[b, 3] * k1 + S[c, 3] * k2
                    if z >= zb[y, x]:
                        continue
                    if cut[m]:
                        al = _tex(TX, lev, m, UV[a, 0] * k0 + UV[b, 0] * k1 + UV[c, 0] * k2, UV[a, 1] * k0 + UV[b, 1] * k1 + UV[c, 1] * k2, LOD[t], 3) * af[t]; th = 0.5
                        if eng:
                            g = 0.06711056 * x + 0.00583715 * y; g = 52.9829189 * (g - math.floor(g)); g -= math.floor(g); al *= 1 + 0.22 * MIP[t]; q = min(1.0, 0.4 * MIP[t]); th = 0.5 * (1 - q) + (0.18 + 0.5 * g) * q
                        if al < th:
                            continue
                    zb[y, x] = z; tid[y, x] = t; B[y, x, 0] = k1; B[y, x, 1] = k2
    return tid, B, zb, LOD


@njit(cache=True, fastmath=True)
def _shadow(D, sx, sy, sz, r, bias):
    h, w = D.shape; s = 0.0; n = 0
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            x = sx - 0.5 + i; y = sy - 0.5 + j; ix = int(math.floor(x)); iy = int(math.floor(y)); fx = x - ix; fy = y - iy; n += 1
            if ix < 0 or iy < 0 or ix >= w - 1 or iy >= h - 1:
                s += 1; continue
            a = 1.0 if D[iy, ix] > sz - bias else 0.0; b = 1.0 if D[iy, ix + 1] > sz - bias else 0.0
            c = 1.0 if D[iy + 1, ix] > sz - bias else 0.0; d = 1.0 if D[iy + 1, ix + 1] > sz - bias else 0.0
            s += (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    return s / n


@njit(cache=True, fastmath=True)
def _vnoise(x, y):
    ix = int(math.floor(x)); iy = int(math.floor(y)); fx = x - ix; fy = y - iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)

    def h(a, b):
        n = (a * 374761393 + b * 668265263) & 0x7fffffff; n = ((n ^ (n >> 13)) * 1274126177) & 0x7fffffff
        return (n & 1023) / 1023.0
    return (h(ix, iy) * (1 - fx) + h(ix + 1, iy) * fx) * (1 - fy) + (h(ix, iy + 1) * (1 - fx) + h(ix + 1, iy + 1) * fx) * fy


@njit(cache=True, fastmath=True)
def _sky(dx, dy, dz, L, sunc, hills):
    """Late-afternoon sky with a haze band, a sun glow and a ridge of far hills."""
    y = max(dy, 0.0); k = 1 - math.exp(-y * 4.2)
    r, g, b = 0.78 + (0.13 - 0.78) * k, 0.66 + (0.26 - 0.66) * k, 0.52 + (0.52 - 0.52) * k
    c = dx * L[0] + dy * L[1] + dz * L[2]
    gl = 1.9 * math.exp(-(1 - c) * 9) + 7 * math.exp(-(1 - c) * 120) + (60.0 if c > 0.99992 else 0.0)
    r += gl * 1.0; g += gl * 0.74; b += gl * 0.42
    if hills:
        a = math.atan2(dx, dz); e = 0.045 + 0.05 * _vnoise(a * 3 + 40, 3.0) + 0.018 * _vnoise(a * 11 + 9, 7.0) + 0.004 * _vnoise(a * 90, 1.0)
        if dy < e:
            t = 0.45; lit = 0.55 + 0.45 * max(0.0, -c)
            r = r * t + (1 - t) * (0.34 * lit + 0.05); g = g * t + (1 - t) * (0.27 * lit + 0.06); b = b * t + (1 - t) * (0.17 * lit + 0.09)
    return r, g, b


@njit(cache=True, parallel=True, fastmath=True)
def shade(tid, B, zb, LOD, P, N, T, UV, C, I, M, TX, lev, fol, W, H, eye, R, fx, D, SM, sunL, sunc, mode, hills, pcf, sbias):
    out = np.zeros((H, W, 3), np.float32)
    for y in prange(H):
        for x in range(W):
            dx = (x + 0.5 - W / 2) / fx; dy = -(y + 0.5 - H / 2) / fx
            vx = R[0, 0] * dx + R[1, 0] * dy - R[2, 0]; vy = R[0, 1] * dx + R[1, 1] * dy - R[2, 1]; vz = R[0, 2] * dx + R[1, 2] * dy - R[2, 2]
            l = 1 / math.sqrt(vx * vx + vy * vy + vz * vz); vx *= l; vy *= l; vz *= l
            t = tid[y, x]
            tg = eye[1] / -vy if vy < -1e-4 else 1e9
            if t >= 0 and zb[y, x] < tg * l * 1.0 + 0.02:
                a, b, c = I[t, 0], I[t, 1], I[t, 2]; k1, k2 = B[y, x, 0], B[y, x, 1]; k0 = 1 - k1 - k2; m = M[t]
                px = P[a, 0] * k0 + P[b, 0] * k1 + P[c, 0] * k2; py = P[a, 1] * k0 + P[b, 1] * k1 + P[c, 1] * k2; pz = P[a, 2] * k0 + P[b, 2] * k1 + P[c, 2] * k2
                u = UV[a, 0] * k0 + UV[b, 0] * k1 + UV[c, 0] * k2; v = UV[a, 1] * k0 + UV[b, 1] * k1 + UV[c, 1] * k2
                nx = N[a, 0] * k0 + N[b, 0] * k1 + N[c, 0] * k2; ny = N[a, 1] * k0 + N[b, 1] * k1 + N[c, 1] * k2; nz = N[a, 2] * k0 + N[b, 2] * k1 + N[c, 2] * k2
                q = 1 / math.sqrt(nx * nx + ny * ny + nz * nz + 1e-12); nx *= q; ny *= q; nz *= q
                tx = T[a, 0] * k0 + T[b, 0] * k1 + T[c, 0] * k2; ty = T[a, 1] * k0 + T[b, 1] * k1 + T[c, 1] * k2; tz = T[a, 2] * k0 + T[b, 2] * k1 + T[c, 2] * k2
                bx = (ny * tz - nz * ty) * T[a, 3]; by = (nz * tx - nx * tz) * T[a, 3]; bz = (nx * ty - ny * tx) * T[a, 3]
                lod = LOD[t]
                mx = _tex(TX, lev, m, u, v, lod, 4) * 2 - 1; my = _tex(TX, lev, m, u, v, lod, 5) * 2 - 1; mz = _tex(TX, lev, m, u, v, lod, 6) * 2 - 1
                sx = tx * mx + bx * my + nx * mz; sy = ty * mx + by * my + ny * mz; sz = tz * mx + bz * my + nz * mz
                q = 1 / math.sqrt(sx * sx + sy * sy + sz * sz + 1e-12); sx *= q; sy *= q; sz *= q
                cr = _tex(TX, lev, m, u, v, lod, 0) ** 2.2; cg = _tex(TX, lev, m, u, v, lod, 1) ** 2.2; cb = _tex(TX, lev, m, u, v, lod, 2) ** 2.2
                ao = _tex(TX, lev, m, u, v, lod, 7); ro = _tex(TX, lev, m, u, v, lod, 8); tr = _tex(TX, lev, m, u, v, lod, 9) if fol[m] else 0.0
                vao = C[a, 2] * k0 + C[b, 2] * k1 + C[c, 2] * k2
                if mode == 1:                           # vertex occlusion only
                    out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = vao * ao; continue
                if mode == 2:
                    out[y, x, 0] = nx * .5 + .5; out[y, x, 1] = ny * .5 + .5; out[y, x, 2] = nz * .5 + .5; continue
                if mode == 3:
                    out[y, x, 0] = C[a, 0] * k0 + C[b, 0] * k1 + C[c, 0] * k2; out[y, x, 1] = C[a, 1] * k0 + C[b, 1] * k1 + C[c, 1] * k2; out[y, x, 2] = C[a, 3]; continue
                if mode == 4:
                    out[y, x, 0] = cr; out[y, x, 1] = cg; out[y, x, 2] = cb; continue
                nl = sx * sunL[0] + sy * sunL[1] + sz * sunL[2]
                qx = SM[0, 0] * px + SM[0, 1] * py + SM[0, 2] * pz + SM[0, 3]; qy = SM[1, 0] * px + SM[1, 1] * py + SM[1, 2] * pz + SM[1, 3]; qz = SM[2, 0] * px + SM[2, 1] * py + SM[2, 2] * pz
                sh = _shadow(D, qx, qy, qz, pcf, sbias if fol[m] else 0.04)
                o = ao * vao
                up = sy * 0.5 + 0.5
                ar = (0.20 * up + 0.085 * (1 - up)) * 3.1; ag = (0.27 * up + 0.068 * (1 - up)) * 3.1; ab = (0.40 * up + 0.045 * (1 - up)) * 3.1
                # haze light from the sun side of the sky
                hz = max(0.0, 0.35 + 0.65 * nl) * 0.32; ar += hz * 1.0; ag += hz * 0.72; ab += hz * 0.45
                d = max(nl, 0.0) * sh
                hx, hy, hz_ = sunL[0] - vx, sunL[1] - vy, sunL[2] - vz; q = 1 / math.sqrt(hx * hx + hy * hy + hz_ * hz_ + 1e-9)
                nh = max(0.0, (sx * hx + sy * hy + sz * hz_) * q); vh = max(0.0, -(vx * hx + vy * hy + vz * hz_) * q); al = max(ro * ro, 0.03); a2 = al * al
                dd = nh * nh * (a2 - 1) + 1; sp = a2 / (math.pi * dd * dd) * (0.04 + 0.96 * (1 - vh) ** 5) * 0.25 / max(0.25, (0.5 + 0.5 * max(nl, 0.0))) * max(nl, 0.0) * sh * 1.0
                fw = max(0.0, vx * sunL[0] + vy * sunL[1] + vz * sunL[2])
                if fol[m]:                              # thin leaves: part of the light goes through and comes out yellower
                    fr = min(1.0, max(0.0, (nl + 0.35) / 1.35)) * (1 - 0.35 * tr); bk = tr * (0.34 * min(1.0, max(0.0, (0.45 - nl) / 1.45)) + 0.95 * fw ** 5); e = sh * (0.65 + 0.35 * o) * 1.15
                    r = cr / math.pi * ar * o * (1 + 0.45 * tr) + sunc[0] / math.pi * e * (cr * fr + 1.12 * cr ** 0.72 * bk) + sunc[0] * sp * 0.5
                    g = cg / math.pi * ag * o * (1 + 0.45 * tr) + sunc[1] / math.pi * e * (cg * fr + 1.05 * cg ** 0.78 * bk) + sunc[1] * sp * 0.5
                    bl = cb / math.pi * ab * o * (1 + 0.45 * tr) + sunc[2] / math.pi * e * (cb * fr + 0.62 * cb * bk) + sunc[2] * sp * 0.5
                else:                                   # the engine takes no crown occlusion on bark, only its own map
                    r = cr / math.pi * (ar * o + sunc[0] * d) + sunc[0] * sp; g = cg / math.pi * (ag * o + sunc[1] * d) + sunc[1] * sp; bl = cb / math.pi * (ab * o + sunc[2] * d) + sunc[2] * sp
                out[y, x, 0] = r; out[y, x, 1] = g; out[y, x, 2] = bl
            elif vy < -1e-4 and tg < 900:
                px = eye[0] + vx * tg; pz = eye[2] + vz * tg
                if mode:
                    out[y, x] = 0.1; continue
                qx = SM[0, 0] * px + SM[0, 2] * pz + SM[0, 3]; qy = SM[1, 0] * px + SM[1, 2] * pz + SM[1, 3]; qz = SM[2, 0] * px + SM[2, 2] * pz
                sh = _shadow(D, qx, qy, qz, pcf, 0.05)
                n = 0.5 * _vnoise(px * 0.7, pz * 0.7) + 0.3 * _vnoise(px * 5, pz * 5) + 0.4 * _vnoise(px * 31, pz * 31) * max(0.0, 1 - tg / 40)
                k = 0.62 + 0.55 * n; cr, cg, cb = 0.36 * k, 0.26 * k, 0.135 * k
                e = 0.42 * sh
                r = cr / math.pi * (0.9 + sunc[0] * e); g = cg / math.pi * (1.0 + sunc[1] * e); bl = cb / math.pi * (1.35 + sunc[2] * e)
                f = 1 - math.exp(-tg / 420); s0, s1, s2 = _sky(vx, 0.02, vz, sunL, sunc, False)
                out[y, x, 0] = r * (1 - f) + s0 * 0.55 * f; out[y, x, 1] = g * (1 - f) + s1 * 0.55 * f; out[y, x, 2] = bl * (1 - f) + s2 * 0.55 * f
            else:
                if mode:
                    out[y, x] = 0.55; continue
                r, g, bl = _sky(vx, vy, vz, sunL, sunc, hills); out[y, x, 0] = r; out[y, x, 1] = g; out[y, x, 2] = bl
    return out


def tonemap(c, ex=1.0):
    c = c * ex
    c = np.clip((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0, 1)
    return c ** (1 / 2.2)


class Scene:
    """scene = Scene(); scene.add(glb, node, pos, yaw, scale); img = scene.render(...)"""

    def __init__(s, keep_coverage=False):
        s.keep = keep_coverage; s.files = {}; s.parts = []; s.mats = []; s.packed = None

    def file(s, path):
        if path not in s.files:
            nodes, mats = load_glb(path); s.files[path] = (nodes, len(s.mats)); s.mats += mats; s.packed = None
        return s.files[path]

    def add(s, path, node, pos=(0, 0, 0), yaw=0.0, scale=1.0):
        nodes, m0 = s.file(path); c, k = math.cos(yaw), math.sin(yaw); R = np.array([[c, 0, k], [0, 1, 0], [-k, 0, c]], np.float32)
        for p in nodes[node]:
            T = p["T"].copy(); T[:, :3] = T[:, :3] @ R.T
            s.parts.append((p["P"] @ R.T * scale + np.float32(pos), p["N"] @ R.T, T, p["UV"], p["C"], p["I"], p["m"] + m0, node.endswith("LOD3")))
        return s

    def clear(s):
        s.parts = []

    def far_tris(s):
        return np.concatenate([np.full(len(p[5]), p[7]) for p in s.parts])

    def geometry(s):
        n = 0; I, M = [], []
        for p in s.parts:
            I.append(p[5] + n); M.append(np.full(len(p[5]), p[6], np.int32)); n += len(p[0])
        cat = [np.concatenate([p[k] for p in s.parts]).astype(np.float32) for k in range(5)]
        return (*cat, np.concatenate(I), np.concatenate(M))

    def render(s, eye, target, res=(960, 540), fov=50, sun_az=90.0, sun_el=11.5, ss=2, mode=0, hills=True, exposure=1.0, sm=2048, lod_bias=0.0, aniso=8.0, raw=False, fade=False, selfshadow=True):
        """sun_az: compass direction the light comes from, degrees, measured like the camera azimuth (0 = +z, 90 = +x)."""
        if s.packed is None:
            s.packed = pack_textures(s.mats, s.keep)
        TX, lev = s.packed; P, N, T, UV, C, I, M = s.geometry()
        cut = np.array([m["alpha"] for m in s.mats]); two = np.array([m["two"] for m in s.mats]); fol = np.array([m["shader"] == "foliage" for m in s.mats])
        W, H = res[0] * ss, res[1] * ss; eye = np.array(eye, np.float32); z = norm(eye - np.array(target, float)); xx = norm(np.cross([0, 1, 0], z)); R = np.stack([xx, np.cross(z, xx), z]).astype(np.float32)
        fx = H / 2 / math.tan(math.radians(fov) / 2)
        Q = (P - eye) @ R.T; w = -Q[:, 2]; ok = w > 0.05; wi = np.where(ok, 1 / np.maximum(w, 0.05), 0)
        S = np.stack([W / 2 + Q[:, 0] * wi * fx, H / 2 - Q[:, 1] * wi * fx, wi, w], 1).astype(np.float32)
        af = np.ones(len(I), np.float32)
        if fade:                                        # optional: LOD3 shows only the views that face the camera, other cards dissolve when seen edge-on (the engine does not do this)
            c = P[I].mean(1); gn = norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])); vd = norm(eye - c); far = s.far_tris(); d = (gn * vd).sum(1)
            hv = norm(vd * (1, 0, 1)); af = np.where(far, smoothstep(0.42, 0.80, (gn * hv).sum(1)), np.where(cut[M], smoothstep(0.06, 0.26, np.abs(d)), 1)).astype(np.float32); af = np.where(far, af * 1.0, np.minimum(1, af * 1.6)).astype(np.float32)
        tid, B, zb, LOD = raster(S, UV, I, M, TX, lev, cut, two, W, H, math.log2(ss) + lod_bias, 16, af, aniso, True)
        a, e = math.radians(sun_az), math.radians(sun_el); L = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)], np.float32)
        lx = norm(np.cross([0, 1, 0], L)); ly = np.cross(L, lx); q = np.stack([P @ lx, P @ ly], 1); lo, hi = q.min(0) - 0.3, q.max(0) + 0.3; k = sm / (hi - lo).max()
        SM = np.zeros((3, 4), np.float32); SM[0, :3] = lx * k; SM[0, 3] = -lo[0] * k; SM[1, :3] = ly * k; SM[1, 3] = -lo[1] * k; SM[2, :3] = -L
        Sh = np.stack([P @ SM[0, :3] + SM[0, 3], P @ SM[1, :3] + SM[1, 3], np.ones(len(P)), P @ SM[2, :3]], 1).astype(np.float32)
        both = np.ones_like(two)
        _, _, D, _ = raster(Sh, UV, I, M, TX, lev, cut, both, sm, sm, 0.0, 16, np.full(len(I), 0.5 / 0.42, np.float32), 1.0)
        img = shade(tid, B, zb, LOD, P, N, T, UV, C, I, M, TX, lev, fol, W, H, eye, R, np.float32(fx), D, SM, L, np.array([5.2, 3.75, 2.25], np.float32), mode, hills, 1, 0.07 if selfshadow else 1e9)
        s.last = tid
        img = img.reshape(H // ss, ss, W // ss, ss, 3).mean((1, 3))
        if raw:
            return img
        if mode == 0:
            from scipy.ndimage import gaussian_filter
            hot = np.maximum(img - 1.2, 0); glow = sum(gaussian_filter(hot, (r, r, 0)) for r in (3, 10, 28)) / 3
            img = tonemap(img + 0.10 * glow, exposure)
        else:
            img = np.clip(img, 0, 1) ** (1 / 2.2 if mode == 4 else 1)
        return (img * 255 + 0.5).astype(np.uint8)


def orbit(az, dist, eye=1.4, at=(0, 0)):
    a = math.radians(az); return (at[0] + math.sin(a) * dist, eye, at[1] + math.cos(a) * dist)


def grid(images, cols, path, labels=None):
    from PIL import ImageDraw
    h, w = images[0].shape[:2]; rows = math.ceil(len(images) / cols); im = Image.new("RGB", (cols * w, rows * h))
    for i, a in enumerate(images):
        im.paste(Image.fromarray(a), ((i % cols) * w, (i // cols) * h))
        if labels:
            ImageDraw.Draw(im).text(((i % cols) * w + 8, (i // cols) * h + 6), labels[i], fill=(255, 255, 255))
    im.save(path); print("view", path, flush=True); return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("glb"); ap.add_argument("node"); ap.add_argument("out")
    ap.add_argument("--views", default="0,90,180,270"); ap.add_argument("--sun", default="0"); ap.add_argument("--dist", type=float, default=17); ap.add_argument("--eye", type=float, default=1.4)
    ap.add_argument("--aim", type=float, default=3.6); ap.add_argument("--fov", type=float, default=42); ap.add_argument("--res", default="800x560"); ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--cols", type=int, default=2); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
    from_dir = a.glb if os.path.exists(a.glb) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "assets", "models", a.glb)
    sc = Scene(a.keep); res = tuple(int(x) for x in a.res.split("x")); ims, lab = [], []
    for nd in a.node.split(","):
        sc.clear(); sc.add(from_dir, nd)
        for v in a.views.split(","):
            t = time.time(); ims.append(sc.render(orbit(float(v), a.dist, a.eye), (0, a.aim, 0), res, a.fov, float(a.sun), mode=a.mode)); lab.append(f"{nd} view {v} sun {a.sun}  {time.time() - t:.1f}s")
    grid(ims, a.cols, a.out, lab)
