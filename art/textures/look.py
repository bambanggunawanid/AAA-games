"""Looks at finished tiles the way the game will: mip-mapped GGX ground plane from the follow camera, raking light from
above, 3 x 3 repetition sheets, and Cycles golden-hour renders.

    python art/textures/look.py ground asphalt          # follow camera, four sun directions, real-time style shading
    python art/textures/look.py rake asphalt [crop]     # straight down, sun 11.5 degrees, height-field shadows
    python art/textures/look.py sheet asphalt           # 3 x 3 tiles, contrast-boosted low frequencies, channels
    python art/textures/look.py cycles asphalt          # golden_hour, textured plane, low camera
    python art/textures/look.py golden [names...]       # contact sheet of all tiles under golden_hour
    python art/textures/look.py wall rock [crop]        # the tile as an upright face with raking sun
    python art/textures/look.py road                    # asphalt, cracks, gravel, dirt, scrub and grass side by side
    python art/textures/look.py check                   # seam test and a table of mean colours
"""
from texlib import *
from PIL import ImageDraw

SUN = np.array([1.0, 0.72, 0.43], np.float32) * 5.2


# ---------------------------------------------------------------- real-time style plane
def mip_chain(rgb, h_m, nx, ny, rough, variance=False):
    """variance=True widens roughness by the normal variance that each mip level loses (what the engine should do)."""
    a2 = rough ** 4
    nz = np.sqrt(np.maximum(0, 1 - nx * nx - ny * ny))
    base = np.dstack([rgb, nx, ny, rough, h_m, a2, nz]).astype(np.float32)
    out = []; off = []; sizes = []; o = 0
    cur = base
    while True:
        lv = cur.copy()
        if variance:
            L2 = np.clip(cur[..., 3] ** 2 + cur[..., 4] ** 2 + cur[..., 8] ** 2, 1e-4, 1)
            L = np.sqrt(L2); k = np.clip((1 - L) / np.maximum(L, 1e-3), 0, 0.5)       # roughly the slope variance / 2
            lv[..., 5] = np.minimum(cur[..., 7] + 2 * k, 1.0) ** 0.25
        out.append(lv[..., :8].reshape(-1)); off.append(o); sizes.append(cur.shape[0]); o += out[-1].size
        if cur.shape[0] <= 4:
            break
        cur = down(cur, 2)
    return np.concatenate(out), np.array(off, np.int64), np.array(sizes, np.int64)


@nb.njit(inline="always")
def _tap(buf, off, size, u, r, acc, w):
    x = u * size - 0.5; y = r * size - 0.5
    x0 = math.floor(x); y0 = math.floor(y)
    fx = x - x0; fy = y - y0
    ix = int(x0) % size; iy = int(y0) % size
    jx = (ix + 1) % size; jy = (iy + 1) % size
    a = off + (iy * size + ix) * 8; b = off + (iy * size + jx) * 8
    c = off + (jy * size + ix) * 8; d = off + (jy * size + jx) * 8
    wa = (1 - fx) * (1 - fy) * w; wb = fx * (1 - fy) * w; wc = (1 - fx) * fy * w; wd = fx * fy * w
    for k in range(8):
        acc[k] += buf[a + k] * wa + buf[b + k] * wb + buf[c + k] * wc + buf[d + k] * wd


@nb.njit(inline="always")
def _sky(x, y, z, S, out):
    t = max(z, 0.0)
    if t < 0.12:
        k = t / 0.12
        c0 = 0.62 + (0.42 - 0.62) * k; c1 = 0.50 + (0.50 - 0.50) * k; c2 = 0.38 + (0.62 - 0.38) * k
    else:
        k = min((t - 0.12) / 0.43, 1.0)
        c0 = 0.42 + (0.10 - 0.42) * k; c1 = 0.50 + (0.20 - 0.50) * k; c2 = 0.62 + (0.42 - 0.62) * k
    m = max(x * S[0] + y * S[1] + z * S[2], 0.0)
    g = 1.6 * m ** 24 + 0.7 * m ** 5
    out[0] = 0.75 * c0 + g * 0.95; out[1] = 0.75 * c1 + g * 0.66; out[2] = 0.75 * c2 + g * 0.36


@nb.njit(parallel=True, fastmath=True, cache=True)
def _engine(W, H, fov, camh, pitch, yaw, tile, buf, off, sizes, S, sunE, shadow, exposure, bias, aniso, img):
    tf = math.tan(fov * 0.5); asp = W / H
    cp = math.cos(pitch); sp = math.sin(pitch); cy = math.cos(yaw); sy = math.sin(yaw)
    nl = len(sizes)
    for j in nb.prange(H):
        acc = np.zeros(8); sky = np.zeros(3); P = np.zeros((3, 2)); hs = np.zeros(8)
        for i in range(W):
            ok = True; t0 = 0.0; dx = dy = dz = 0.0
            for q in range(3):
                px = (i + 0.5 + (1 if q == 1 else 0)) / W * 2 - 1; py = 1 - (j + 0.5 + (1 if q == 2 else 0)) / H * 2
                rx = px * tf * asp; ry = 1.0; rz = py * tf
                fy = ry * cp - rz * sp; fz = ry * sp + rz * cp
                wx = rx * cy + fy * sy; wy = -rx * sy + fy * cy; wz = fz
                l = math.sqrt(wx * wx + wy * wy + wz * wz); wx /= l; wy /= l; wz /= l
                if q == 0:
                    dx = wx; dy = wy; dz = wz
                if wz > -0.004:
                    ok = ok and q != 0
                    if q == 0:
                        break
                    wz = -0.004
                t = camh / -wz
                if q == 0:
                    t0 = t
                P[q, 0] = wx * t; P[q, 1] = wy * t
            if not ok:
                _sky(dx, dy, dz, S, sky)
                for k in range(3):
                    img[j, i, k] = sky[k] * exposure
                continue
            n0 = sizes[0]; sc = n0 / tile
            ax = (P[1, 0] - P[0, 0]) * sc; ay = (P[1, 1] - P[0, 1]) * sc
            bx = (P[2, 0] - P[0, 0]) * sc; by = (P[2, 1] - P[0, 1]) * sc
            la = math.sqrt(ax * ax + ay * ay); lb = math.sqrt(bx * bx + by * by)
            if la > lb:
                mx = ax; my = ay; mj = la; mn = lb
            else:
                mx = bx; my = by; mj = lb; mn = la
            mn = max(mn, mj / aniso); taps = int(min(aniso, math.ceil(mj / max(mn, 1e-6))))
            lod = max(0.0, math.log2(max(mn, 1e-6)) + bias)
            l0 = min(int(lod), nl - 1); l1 = min(l0 + 1, nl - 1); fl = min(lod - l0, 1.0) if l0 < nl - 1 else 0.0
            for k in range(8):
                acc[k] = 0.0
            for s in range(taps):
                o = (s + 0.5) / taps - 0.5
                u = P[0, 0] / tile + mx * o / n0; r = -(P[0, 1] / tile + my * o / n0)
                _tap(buf, off[l0], sizes[l0], u, r, acc, (1 - fl) / taps)
                if fl > 0:
                    _tap(buf, off[l1], sizes[l1], u, r, acc, fl / taps)
            nx = acc[3]; ny = acc[4]; nz = math.sqrt(max(0.02, 1 - nx * nx - ny * ny))
            l = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz); nx *= l; ny *= l; nz *= l
            sh = 1.0
            if shadow > 0:
                hl = math.sqrt(S[0] * S[0] + S[1] * S[1]); te = S[2] / hl
                step = tile / n0 * 2.0 ** (l0 + fl)
                for q in (1.0, 2.0, 3.5, 6.0, 10.0):
                    d = q * step
                    for k in range(8):
                        hs[k] = 0.0
                    qu = (P[0, 0] + S[0] / hl * d) / tile; qv = -(P[0, 1] + S[1] / hl * d) / tile
                    _tap(buf, off[l0], sizes[l0], qu, qv, hs, 1 - fl)
                    _tap(buf, off[l1], sizes[l1], qu, qv, hs, fl)
                    occ = (hs[6] - acc[6] - d * te) / (0.00025 + 0.18 * d)
                    sh = min(sh, 1 - min(max(occ, 0.0), 1.0))
                sh = 1 - shadow * (1 - sh)
            rough = max(acc[5], 0.05); a = rough * rough
            vx = -dx; vy = -dy; vz = -dz
            nv = max(nx * vx + ny * vy + nz * vz, 1e-3)
            nlgt = nx * S[0] + ny * S[1] + nz * S[2]
            hx = vx + S[0]; hy = vy + S[1]; hz = vz + S[2]; l = 1 / math.sqrt(hx * hx + hy * hy + hz * hz)
            nh = max((nx * hx + ny * hy + nz * hz) * l, 0.0); vh = max((vx * hx + vy * hy + vz * hz) * l, 0.0)
            spec = 0.0; F = 0.04 + 0.96 * (1 - vh) ** 5
            nlc = max(nlgt, 0.0)
            if nlc > 0:
                a2 = a * a; dd = nh * nh * (a2 - 1) + 1
                D = a2 / (math.pi * dd * dd)
                G = 0.5 / (nlc * math.sqrt(nv * nv * (1 - a2) + a2) + nv * math.sqrt(nlc * nlc * (1 - a2) + a2) + 1e-6)
                spec = D * G * F
            k2 = 2 * nv
            _sky(nx * k2 - vx, ny * k2 - vy, abs(nz * k2 - vz), S, sky)
            t = (1 - rough); x4 = min(t * t, 2.0 ** (-9.28 * nv)) * t + (-0.0275 * rough + 0.0425)
            A = -1.04 * x4 + (-0.572 * rough + 1.04); B = 1.04 * x4 + (0.022 * rough - 0.04)
            eb = 0.04 * A + B
            up = 0.5 + 0.5 * nz
            for k in range(3):
                amb = (0.27, 0.34, 0.44)[k] * up + (0.20, 0.13, 0.07)[k] * (1 - up)
                img[j, i, k] = ((acc[k] / math.pi * (1 - F) + spec) * sunE[k] * nlc * sh + acc[k] * amb * 0.95
                                + sky[k] * eb * 0.8) * exposure


def agx(c):
    m = np.array([[0.842479062253094, 0.0784335999999992, 0.0792237451477643],
                  [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
                  [0.0423756549057051, 0.0784336, 0.879142973793104]], np.float32)
    mi = np.array([[1.19687900512017, -0.0980208811401368, -0.0990297440797205],
                   [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
                   [-0.0529716355144438, -0.0980434501171241, 1.15107367264116]], np.float32)
    v = np.maximum(c, 1e-6) @ m.T
    x = np.clip((np.log2(np.maximum(v, 1e-10)) + 12.47393) / 16.5, 0, 1)
    x2 = x * x; x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    g = np.clip(x, 0, 1) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    x = np.clip(g[..., None] + (np.clip(x, 0, 1) - g[..., None]) * 1.15, 0, 1) ** 1.12
    return np.clip(x @ mi.T, 0, 1)


def png(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
    log("wrote", path)
    return path


def engine_view(mips, tile, sun_az, sun_el=11.5, res=(960, 540), camh=1.3, fov=48, pitch=-9, yaw=0, shadow=0.0, exposure=2.2,
                bias=0.0, aniso=16.0, tone=True):
    """sun_az: 0 = straight ahead (backlit), 180 = behind the camera."""
    a, e = math.radians(sun_az), math.radians(sun_el)
    S = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    img = np.zeros((res[1], res[0], 3), np.float32)
    _engine(res[0], res[1], math.radians(fov), camh, math.radians(pitch), math.radians(yaw), tile, mips[0], mips[1], mips[2],
            S, SUN, shadow, exposure, bias, aniso, img)
    return agx(img) if tone else img


def label(im, text):
    d = ImageDraw.Draw(im); d.rectangle((0, 0, 9 + 6 * len(text), 15), fill=(0, 0, 0)); d.text((4, 2), text, fill=(255, 255, 255))
    return im


def sheet(images, cols, path, labels=None):
    ims = [Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)) if isinstance(a, np.ndarray) else a for a in images]
    if labels:
        ims = [label(im, t) for im, t in zip(ims, labels)]
    w, h = ims[0].size; rows = math.ceil(len(ims) / cols)
    s = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(ims):
        s.paste(im, ((i % cols) * w, (i // cols) * h))
    s.save(path); log("wrote", path)
    return path


def meta(name, folder=None):
    if folder and os.path.exists(os.path.join(folder, f"{name}.json")):
        return json.load(open(os.path.join(folder, f"{name}.json")))
    p = os.path.join(folder or TEX, "tex.json")
    return json.load(open(p))[name]


# ---------------------------------------------------------------- straight down, raking sun
@nb.njit(parallel=True, fastmath=True, cache=True)
def _shadow(h, px, sx, sy, te, soft, out):
    """Height-field sun visibility.  (sx, sy) = unit direction to the sun in image axes (right, down)."""
    n, m = h.shape
    hmax = h.max()
    for j in nb.prange(n):
        for i in range(m):
            h0 = h[j, i]; vis = 1.0; t = 1.0
            while True:
                z = h0 + t * px * te
                if z > hmax or t > 400:
                    break
                x = i + sx * t; y = j + sy * t
                fx = math.floor(x); fy = math.floor(y); ax = x - fx; ay = y - fy
                x0 = int(fx) % m; y0 = int(fy) % n; x1 = (x0 + 1) % m; y1 = (y0 + 1) % n
                hh = (h[y0, x0] * (1 - ax) + h[y0, x1] * ax) * (1 - ay) + (h[y1, x0] * (1 - ax) + h[y1, x1] * ax) * ay
                vis = min(vis, 1 - (hh - z) / (soft + 0.012 * t * px))
                if vis <= 0:
                    vis = 0.0
                    break
                t += 1.0 if t < 24 else 1.5
            out[j, i] = min(vis, 1.0)


def rake(rgb, h_m, px_m, rough, az=140, el=11.5, tilt=35, exposure=2.4, ao_sigma=None):
    """Photograph from about a metre away: real slopes, cast shadows, sky fill dimmed in the pits.
    az: where the sun is, 0 = top of the image, 90 = right.  tilt = angle of the camera from the vertical, looking up the image."""
    a, e = math.radians(az), math.radians(el)
    S = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)], np.float32)
    sx, su = slopes(h_m, px_m)
    k = 1 / np.sqrt(1 + sx * sx + su * su); n = np.dstack([-sx * k, -su * k, k]).astype(np.float32)
    vis = np.empty(h_m.shape, np.float32)
    _shadow(h_m.astype(np.float32), px_m, math.sin(a), -math.cos(a), math.tan(e), px_m * 0.25, vis)
    s = ao_sigma or 0.004 / px_m
    ao = np.clip(1 - np.maximum(blur(h_m, s) - h_m, 0) / (0.0022 if ao_sigma is None else ao_sigma * px_m * 0.55), 0.25, 1)
    V = np.array([0, -math.sin(math.radians(tilt)), math.cos(math.radians(tilt))], np.float32)
    H = (V + S) / np.linalg.norm(V + S)
    nl = np.maximum(n @ S, 0); nv = np.maximum(n @ V, 1e-3); nh = np.maximum(n @ H, 0); vh = float(V @ H)
    al = rough ** 2; a2 = al * al; D = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    G = 0.5 / (nl * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nl * nl * (1 - a2) + a2) + 1e-6)
    F = 0.04 + 0.96 * (1 - vh) ** 5
    out = np.empty(h_m.shape + (3,), np.float32)
    for c in range(3):
        sky = (0.27, 0.34, 0.44)[c]
        out[..., c] = (rgb[..., c] / math.pi + D * G * F) * SUN[c] * nl * vis + (rgb[..., c] * sky + 0.035 * sky) * ao
    return agx(out * exposure)


# ---------------------------------------------------------------- repetition
def boost(rgb, tile_m, n=3, size=1152, wave=0.03, gain=4.0):
    """n x n tiles after a blur of `wave` metres, contrast raised `gain` times about the mean."""
    s = wave / tile_m * rgb.shape[0]
    g = lin(np.clip(srgb(blur(rgb, s)), 0, 1))
    m = g.reshape(-1, 3).mean(0)
    g = srgb(np.clip(m + (g - m) * gain, 0, 1))
    t = np.tile(g, (n, n, 1))
    return np.asarray(Image.fromarray((t * 255).astype(np.uint8)).resize((size, size), Image.BOX), np.float32) / 255


def tiles(rgb, n=3, size=1152):
    f = rgb.shape[0] * n / size
    k = max(1, int(f))
    t = np.tile(down(rgb, 2) if k >= 2 and rgb.shape[0] % 2 == 0 else rgb, (n, n, 1))
    im = np.stack([np.asarray(Image.fromarray(t[..., c]).resize((size, size), Image.BOX)) for c in range(3)], -1)
    return srgb(im)


# ---------------------------------------------------------------- Cycles
def wall(rgb, h_m, px, rough, daz, el=11.5, exposure=2.1):
    """The tile as an upright face; daz = sun azimuth away from the face normal, positive to the right."""
    a, e = math.radians(daz), math.radians(el)
    u, v, n = math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)
    return rake(rgb, h_m, px, rough, az=math.degrees(math.atan2(u, v)), el=math.degrees(math.asin(n)), tilt=0, exposure=exposure, ao_sigma=0.05 / px)


def cycles_plane(name, path, views, res=(480, 360), samples=16, lens=32, camh=1.3, look=6.5, size=60, folder=None, normal_strength=1.0,
                 cols=2, displaced=None, upright=False, keep=None):
    """views: list of (sun azimuth relative to the view direction, label).  upright: the tile stands as a wall seen at a slant."""
    import dk
    from dk import bpy
    folder = folder or TEX
    m = meta(name) if os.path.exists(os.path.join(TEX, "tex.json")) and name in json.load(open(os.path.join(TEX, "tex.json"))) else {"tile": 3.0, "heightRange": 0.01}
    shots = []
    for az, lab in views:
        dk.reset(); s = bpy.context.scene
        dk.golden_hour(ground=False, sun_azimuth=0, sun_elevation=11.5)
        # dk_sun shines along its -Z; azimuth 0 puts the sun at -Y shining towards +Y, so turn it relative to a camera that looks along +Y
        bpy.data.objects["dk_sun"].rotation_euler[2] = math.radians(180 - az)
        t = m["tile"]
        if displaced is None:
            k = size / t
            o = dk.mesh_from_arrays("plane", [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [(0, 1, 2, 3)],
                                    uvs=np.array([(-k, -k), (k, -k), (k, k), (-k, k)]), smooth=False)
        else:
            o = displaced()
        mat = dk.material("m", os.path.join(folder, f"{name}_a.webp"),
                          os.path.join(folder, f"{name}_n.jpg") if displaced is None else None, None, normal_strength=normal_strength)
        for im in bpy.data.images:
            im.alpha_mode = "CHANNEL_PACKED"          # alpha is height here, it must not darken the colour
        nt = mat.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = dk.load_img(os.path.join(folder, f"{name}_n.jpg"), "Non-Color")
        sp = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tx.outputs[0], sp.inputs[0]); nt.links.new(sp.outputs[2], b.inputs["Roughness"])
        dk.set_material(o, mat)
        c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); dk.link(c); s.camera = c
        c.data.lens = lens; c.data.clip_end = 5000; c.data.clip_start = 0.01
        from mathutils import Vector
        c.location = (0, 0, camh); d = Vector((0, look, 0)) - Vector(c.location)
        if upright:
            o.rotation_euler[0] = math.pi / 2; o.location = (0, 3.2, 0); c.location = (0, 0, 1.6); d = Vector((4.4, 3.2, 0.5))
        c.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        s.render.engine = "CYCLES"; s.cycles.samples = samples; s.cycles.use_denoising = False; s.cycles.max_bounces = 3
        s.cycles.use_adaptive_sampling = False; s.view_settings.exposure = 1.2
        s.render.resolution_x, s.render.resolution_y = res; s.render.image_settings.file_format = "PNG"
        p = os.path.join(WORK, f"_cy_{os.getpid()}.png"); s.render.filepath = p
        t0 = time.time(); bpy.ops.render.render(write_still=True); log(f"cycles {lab} {time.time() - t0:.1f}s")
        shots.append(Image.open(p).convert("RGB").copy()); os.remove(p)
    if keep is not None:
        keep += [(im, f"{name}, {l}") for im, (_, l) in zip(shots, views)]
        return None
    return sheet(shots, cols, path, [l for _, l in views])


GROUND = ["asphalt", "gravel", "dirt", "drygrass", "scrub", "sand"]
WALLS = ["rock", "concrete"]


def golden(names=None, res=(480, 300)):
    """Contact sheet of all tiles as planes under dk.golden_hour, camera 1.3 m, sunlit and backlit.  Shots are kept, so it can be
    built up in stages: look.py golden asphalt gravel ; look.py golden dirt ; ..."""
    for nm in names or GROUND + WALLS:
        k = []
        cycles_plane(nm, None, [(150, "sun behind"), (8, "backlit")] if nm in GROUND else [(112, "sun raking"), (215, "sun behind")], res=res, keep=k, look=4.5, upright=nm in WALLS)
        for i, (im, lab) in enumerate(k):
            im.save(os.path.join(WORK, f"_golden_{nm}_{i}.png"))
    have = [(nm, i) for nm in GROUND + WALLS for i in (0, 1) if os.path.exists(os.path.join(WORK, f"_golden_{nm}_{i}.png"))]
    labs = {0: "sun behind", 1: "backlit"}; labw = {0: "sun raking", 1: "sun behind"}
    sheet([Image.open(os.path.join(WORK, f"_golden_{nm}_{i}.png")).convert("RGB") for nm, i in have], 4, os.path.join(WORK, "golden_sheet.png"),
          [f"{nm}, {(labs if nm in GROUND else labw)[i]}" for nm, i in have])


VIEWS = [(165, "sun behind"), (90, "sun right"), (35, "sun ahead right"), (0, "backlit")]


# ---------------------------------------------------------------- all of them together
def ground_xy(res, camh, fov, pitch, yaw):
    """Where every pixel meets the ground: right, forward (m); nan in the sky.  Same camera as _engine."""
    W, H = res; tf = math.tan(math.radians(fov) / 2); p, y = math.radians(pitch), math.radians(yaw)
    px, py = np.meshgrid((np.arange(W) + 0.5) / W * 2 - 1, 1 - (np.arange(H) + 0.5) / H * 2)
    rx, rz = px * tf * W / H, py * tf; fy = math.cos(p) - rz * math.sin(p); fz = math.sin(p) + rz * math.cos(p)
    wx, wy = rx * math.cos(y) + fy * math.sin(y), -rx * math.sin(y) + fy * math.cos(y)
    t = np.where(fz < -0.004, camh / np.maximum(-fz, 0.004), np.nan)
    return wx * t, wy * t


def road(path, res=(960, 540), camx=1.6, camh=1.3, fov=52, pitch=-8, views=((150, 0, "sun behind right"), (62, 6, "sun ahead right"), (6, 0, "backlit"))):
    """The road edge as the renderer should build it: cracks and sealant on asphalt, gravel shoulder, dirt and scrub, straw."""
    ch = {}
    for nm in ("asphalt", "gravel", "dirt", "scrub", "drygrass"):
        rgb, a, nx, ny, r = load_set(nm); m = meta(nm); ch[nm] = (mip_chain(rgb, (a - 0.5) * m["heightRange"], nx, ny, r, variance=True), m["tile"], a)
    n = 256; k = 0.04 * band(n, 6, 60, 0.8, 3); z = np.zeros((n, n), np.float32)
    tar = mip_chain(np.broadcast_to(rgb8(42, 41, 40), (n, n, 3)) * np.exp(3 * k)[..., None], z, k, 0.04 * band(n, 6, 60, 0.8, 4), np.full((n, n), 0.50, np.float32), variance=True)
    cr = np.asarray(Image.open(os.path.join(TEX, "cracks.webp")).convert("RGBA"), np.float32) / 255
    out = []
    for az, yaw, lab in views:
        V = {nm: engine_view(c[0], c[1], az, res=res, camh=camh, fov=fov, pitch=pitch, yaw=yaw, shadow=1.0, tone=False) for nm, c in ch.items()}
        V["tar"] = engine_view(tar, 1.0, az, res=res, camh=camh, fov=fov, pitch=pitch, yaw=yaw, tone=False)
        ss = 3; X, Y = ground_xy((res[0] * ss, res[1] * ss), camh, fov, pitch, yaw); X = X + camx
        q = np.nan_to_num(np.stack([(X + 4.0) / 8.0 % 1, 1 - (Y / 12.0) % 1], -1)); H, W = cr.shape[:2]
        c = down(cr[np.clip((q[..., 1] * H).astype(int), 0, H - 1), np.clip((q[..., 0] * W).astype(int), 0, W - 1)], ss)
        X, Y = ground_xy(res, camh, fov, pitch, yaw); sky = ~np.isfinite(X); X = np.nan_to_num(X) + camx; Y = np.nan_to_num(Y)
        w1 = np.interp(Y, np.arange(400) * 0.25, ndi.gaussian_filter1d(np.random.default_rng(1).normal(0, 1, 400), 2) * 0.5)
        w2 = np.interp(Y, np.arange(400) * 0.25, ndi.gaussian_filter1d(np.random.default_rng(2).normal(0, 1, 400), 4) * 1.6)
        def hgt(nm):
            a = ch[nm][2]; t = ch[nm][1]; g = a.shape[0]
            return a[((-Y / t) % 1 * g).astype(int) % g, ((X - camx) / t % 1 * g).astype(int) % g]
        e = lambda x0, w, nm: smooth(-w, w, np.abs(X) - x0 + (hgt(nm) - 0.5) * w * 3)[..., None]
        im = V["asphalt"] * (1 - 0.45 * c[..., 3:4])
        im = mix(im, im * 0.80, 0.75 * c[..., 2:3]); im = mix(im, V["tar"], smooth(0.40, 0.60, c[..., 1:2])); im = im * (1 - 0.82 * smooth(0.42, 0.62, c[..., 0:1]))
        im = mix(im, V["gravel"], e(3.9 + 0.10 * w1, 0.10, "gravel")); im = mix(im, V["dirt"], e(5.0 + 0.35 * w1, 0.30, "gravel"))
        im = mix(im, V["scrub"], e(5.9 + 0.6 * w2, 0.45, "scrub") * 0.9); im = mix(im, V["drygrass"], e(7.0 + 0.9 * w1 - 0.5 * w2, 0.40, "drygrass"))
        out.append(agx(np.where(sky[..., None], V["asphalt"], im)))
    return sheet(out, 1, path, [l for *_, l in views])


def check():
    """Difference across the wrap edge against the usual difference between neighbours: 1 = no seam."""
    names = [x[:-7] for x in sorted(os.listdir(TEX)) if x.endswith("_a.webp")]
    def ratio(a):
        a = a.astype(np.float32); r = lambda d: float(np.sqrt((d ** 2).mean()))
        return r(a[:, 0] - a[:, -1]) / max(r(np.diff(a, axis=1)), 1e-6), r(a[0] - a[-1]) / max(r(np.diff(a, axis=0)), 1e-6)
    for nm in names:
        A = np.asarray(Image.open(os.path.join(TEX, nm + "_a.webp")).convert("RGBA")); B = np.asarray(Image.open(os.path.join(TEX, nm + "_n.jpg")).convert("RGB")); m = meta(nm)
        q = {"colour": A[..., :3], "height": A[..., 3], "normal": B[..., :2], "rough": B[..., 2]}
        c = lin(A[..., :3].astype(np.float32) / 255); hsv = [float(x) for x in m["meanColor"]]
        print(f"{nm:9s} {A.shape[1]} px, {m['tile']} m, mean {m['meanColor']} sat {1 - min(hsv) / max(hsv):.2f}, rough {m['meanRoughness']}, height {m['heightRange'] * 1000:.0f} mm, contrast {float(lum(c).std() / lum(c).mean()):.2f}, {sum(m['mb']):.2f} MB | seam u,v  "
              + "  ".join(f"{k} {ratio(v)[0]:.2f},{ratio(v)[1]:.2f}" for k, v in q.items()))
    A = np.asarray(Image.open(os.path.join(TEX, "cracks.webp")).convert("RGBA")); print("cracks   ", A.shape, "seam u,v ", "  ".join(f"{k} {ratio(A[..., i])[0]:.2f},{ratio(A[..., i])[1]:.2f}" for i, k in enumerate("RGBA")))


def main():
    cmd, name = sys.argv[1], (sys.argv + [""])[2]
    if cmd == "road":
        road(os.path.join(WORK, "road.png"))
        return
    if cmd == "check":
        check()
        return
    arg = sys.argv[3] if len(sys.argv) > 3 else None
    out = lambda s: os.path.join(WORK, f"{name}_{s}.png")
    if cmd == "golden":
        golden(sys.argv[2:])
        return
    if cmd == "cycles":
        cycles_plane(name, out("cycles"), VIEWS, upright=name in WALLS)
        return
    rgb, a, nx, ny, rough = load_set(name)
    m = meta(name); h = (a - 0.5) * m["heightRange"]; t = m["tile"]; n = rgb.shape[0]
    if cmd == "ground":
        mips = mip_chain(rgb, h, nx, ny, rough, variance=arg != "naive")
        ims = [engine_view(mips, t, az, res=(800, 450), shadow=1.0 if arg != "noshadow" else 0.0) for az, _ in VIEWS]
        sheet(ims, 2, out("ground"), [l for _, l in VIEWS])
    elif cmd == "rake":
        c = int(arg or n // 3)
        sl = slice(n // 5, n // 5 + c)
        im = rake(rgb, h, t / n, rough)[sl, sl]
        f = max(1, 1024 // c)
        png(out("rake"), np.repeat(np.repeat(im, f, 0), f, 1))
    elif cmd == "wall":
        k = np.s_[: n, : n] if arg is None else np.s_[n // 4: n // 4 + int(arg), n // 4: n // 4 + int(arg)]
        sheet([wall(rgb, h, t / n, rough, d)[k] for d in (72, 25, -60)] + [srgb(rgb)[k]], 2, out("wall"), ["sun 72 right", "sun 25 right", "sun 60 left", "base colour"])
    elif cmd == "sheet":
        a3 = tiles(rgb, 3, 768); b3 = boost(rgb, t, 3, 768)
        hh = np.repeat(np.tile(a, (3, 3))[..., None], 3, 2); hh = np.asarray(Image.fromarray((hh * 255).astype(np.uint8)).resize((768, 768), Image.BOX)) / 255
        rr = np.repeat(np.tile(rough, (3, 3))[..., None], 3, 2); rr = np.asarray(Image.fromarray((rr * 255).astype(np.uint8)).resize((768, 768), Image.BOX)) / 255
        sheet([a3, b3, hh.astype(np.float32), rr.astype(np.float32)], 2, out("sheet"), ["3x3 colour", "3x3 blurred 3 cm, contrast x4", "height", "roughness"])


if __name__ == "__main__":
    main()
