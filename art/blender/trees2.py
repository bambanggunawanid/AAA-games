"""Monterey pines, eucalyptus and a fan palm for Duskline: public/assets/models/trees2.glb (pine_a, pine_b, euca_a, euca_b, palm_a, each _LOD0..3).

    trees2_maps.py pine euca palm bark       twigs and bark -> $DK_WORK                              (once)
    trees2.py grow pine_a [...]              skeleton, limbs, cards for three levels -> $DK_WORK/t2_<name>.pkl
    trees2.py export [noblend]               far views, one leaf atlas, one bark map, GLB and .blend
    trees2.py look|near|lods|match <name>    the exported file in game light
    trees2.py cycles                         a grove at golden hour, path traced
Growth, limbs, cards, occlusion and far views are the ones of trees.py.  All five trees share the materials `bark` and `leaves`.
Blender space: Z up, metres; wind-shaped trees lean toward +X.
"""
import trees as T
from trees import *
from trees2_maps import STRIPS, strip_uv, HUB, FAN, fan_radius
import pickle

NAMES = ("pine_a", "pine_b", "euca_a", "euca_b", "palm_a")
PINE_C, PINE_L, EUCA_C, EUCA_L, FAN_C, DEAD_C = (0, 1, 2, 3), 8, (4, 5, 6, 7), 9, 10, 11


class MCards(Cards):
    """Every other card is mirrored about its stem, which doubles the number of different twigs in the atlas."""

    def mesh(s, atlas, scale=1.0):
        M = super().mesh(atlas, scale); a = np.array([q[1] for q in s.rows]); n = np.array([q[2] for q in s.rows]); p = np.array([q[0] for q in s.rows]); f = (np.arange(len(s.rows)) * 7 // 3) % 2 == 1; o = M["own"]; b = norm(np.cross(a, n))[o]; k = f[o][:, None]
        M["P"] = M["P"] - 2 * k * ((M["P"] - p[o]) * b).sum(1, keepdims=True) * b; M["F"] = M["F"] - 2 * k * (M["F"] * b).sum(1, keepdims=True) * b; t = f[o[M["T"][:, 0]]]; M["T"][t] = M["T"][t][:, [0, 2, 1]]; return M


T.Cards = MCards


# ================================================================================================ recipes
def pine(seed, H, h0, W, lean, layers, trunk, **kw):
    """Whorled limbs in a few tiers with sky between them, longer to leeward, dead stubs on the bare trunk."""
    rng = np.random.default_rng(seed); tr = catmull(np.array(trunk, float), 0.1); at = lambda h: tr[int(np.argmin(np.abs(tr[:, 2] - h)))]; limbs = [(None, trunk)]; masses = []; az = rng.uniform(0, TAU)
    for li, h in enumerate(np.linspace(h0, trunk[-1][2] - 0.35, layers)):
        f = li / (layers - 1); n = 4 if f < 0.8 else 3
        for k in range(n):
            az += TAU / n * rng.uniform(0.85, 1.15) + (0.6 if k == 0 else 0); wd = math.cos(az); L = W * (0.62 + 0.55 * math.sin(math.pi * min(0.18 + 0.75 * f, 1))) * (1 + lean * wd) * rng.uniform(0.55, 1.18) * (0.72 if f > 0.9 else 1); hh = h + rng.uniform(-0.18, 0.18); p = at(hh); d = np.array([math.cos(az), math.sin(az), 0]); up = lerp(0.06, 0.34, f) + rng.uniform(-0.05, 0.08); s = np.array([-d[1], d[0], 0]) * rng.uniform(-0.16, 0.16) * L; bl = np.array([lean * 0.7, 0, 0]) * L
            pts = [tuple(p), tuple(p + d * L * 0.28 + (0, 0, L * up * 0.12) + s * 0.7), tuple(p + d * L * 0.62 + (0, 0, L * up * 0.50) + s + bl * 0.4), tuple(p + d * L + (0, 0, L * (up * 0.95 + 0.05)) + bl)]; i = len(limbs); limbs.append((0, pts)); e = np.array(pts[-1]); r = 0.30 * L + 0.36
            masses.append((*(e + (0, 0, 0.12)), r * rng.uniform(0.9, 1.2), r * rng.uniform(0.9, 1.15), 0.22 * r + 0.14))
            if L > 0.6 * W:                             # a side pad, on its own limb
                m = np.array(pts[2]); q = norm(d * 0.6 + np.array([-d[1], d[0], 0]) * rng.choice([-1, 1]) + (0, 0, 0.16)); e2 = m + q * L * rng.uniform(0.38, 0.52); limbs.append((i, [tuple(m), tuple(m + (e2 - m) * 0.5 + (0, 0, -0.05 * L)), tuple(e2)])); r2 = r * rng.uniform(0.62, 0.8); masses.append((*(e2 + (0, 0, 0.10)), r2 * 1.1, r2, 0.22 * r2 + 0.13))
    top = np.array(trunk[-1]); masses.append((top[0], top[1], top[2] + 0.15, 0.34 * W, 0.30 * W, 0.42)); snags = []
    for h in np.linspace(h0 * 0.38, h0 * 0.96, 7):
        a = rng.uniform(0, TAU); p = at(h); l = rng.uniform(0.35, 1.5); d = np.array([math.cos(a), math.sin(a), 0]); snags.append((0, [tuple(p), tuple(p + d * l * 0.5 + (0, 0, 0.05 * l)), tuple(p + d * l + (0, 0, rng.uniform(-0.2, 0.15) * l))], (rng.uniform(0.028, 0.045), 0.010)))
    M = np.array(masses); lo, hi = (M[:, :3] - M[:, 3:]).min(0), (M[:, :3] + M[:, 3:]).max(0); c = (lo + hi) / 2
    return dict(dict(kind="pine", seed=seed, tip_r=0.0085, cards=(3, 3), size=(0.60, 0.92), droop=-0.05, elbow=0.30, jitter=0.07, writhe=0.05, lumps=1.0, flare=0.55, burls=1, old_r=0.055, old_width=0.62, spacing=0.52, per=8, tropism=(0.05, 0, 0.12), limbs=limbs, snags=snags, masses=masses, crown=(tuple(c), tuple((hi - lo) / 2 * (1, 1, 1.1))),
                     normal_z=0.62, up_shade=0.10, own=0.28, mass_edge=1.08, dead=0.22, cells=PINE_C, far_cell=PINE_L, card_opts=dict(up=0.32, out=0.60, spread=0.70, sag=0.0, bend=(0.06, 0.26)), card_opts_far=dict(up=0.26, out=0.58, sag=0.0)), **kw)


def euca(seed, limbs, ends, r0, **kw):
    """Steep limbs that carry loose hanging clumps at their ends; `ends` = radius of the clumps on every limb tip."""
    rng = np.random.default_rng(seed); masses = []; out = [(p, [tuple(map(float, q)) for q in pts]) for p, pts in limbs]
    for li, (p, pts) in enumerate(list(out)):
        if p is None or li not in ends:
            continue
        P = np.array(pts); e, d = P[-1], norm(P[-1] - P[-2]); r = ends[li]; r_ = r; r = r * 0.80; masses.append((*(e + (0, 0, 0.1)), r, r * rng.uniform(0.85, 1.1), r * 0.95)); r = r_; az = rng.uniform(0, TAU)
        for k in range(5):                              # forks near the end, each with its own smaller clump
            b = lerp(P[-1], P[-2], rng.uniform(0.10, 1.0)) if k < 4 else lerp(P[-2], P[-3], rng.uniform(0.0, 0.6)); az += TAU * 0.382 + rng.uniform(-0.4, 0.4); o = norm(np.array([math.cos(az), math.sin(az), rng.uniform(-0.1, 0.9)])); l = r * rng.uniform(1.15, 2.1); q = b + o * l; out.append((li, [tuple(b), tuple(b + o * l * 0.5 + (0, 0, -0.06 * l)), tuple(q)])); s = r * rng.uniform(0.44, 0.70); masses.append((*q, s, s, s * rng.uniform(0.8, 1.25)))
    M = np.array(masses); lo, hi = (M[:, :3] - M[:, 3:]).min(0), (M[:, :3] + M[:, 3:]).max(0); c = (lo + hi) / 2
    return dict(dict(kind="euca", seed=seed, trunk_r=r0, tip_r=0.0070, cards=(3, 4), size=(0.78, 1.20), droop=0.22, elbow=0.34, jitter=0.06, writhe=0.05, lumps=0.7, flare=0.55, burls=1, old_r=0.075, old_width=0.80, spacing=0.58, per=7, tropism=(0.03, 0, 0.10), limbs=out, masses=masses, crown=(tuple(c), tuple((hi - lo) / 2)), up_shade=0.10, own=0.34, scale=(1.26, 1.26, 1.0),
                     mass_edge=1.25, dead=0.12, cells=EUCA_C, far_cell=EUCA_L, hang=True, ribbons=16, far_gain=(1.02, 1.06, 1.20)), **kw)


R2 = {
    "pine_a": pine(611, 14, 5.9, 3.9, 0.24, 4, [(0, 0, -0.5), (0, 0, 0), (0.05, 0.05, 1.4), (0.02, 0.22, 3.0), (0.32, 0.16, 5.0), (0.50, -0.14, 6.8), (1.00, -0.05, 8.6), (1.20, 0.22, 10.2), (1.75, 0.15, 11.7)], trunk_r=0.31, clusters=820, clear=(0.8, 5.2), look=(27.0, 6.8), far_gain=(1.24, 1.32, 1.58), bark=(6400, 2050, 420)),
    "pine_b": pine(627, 9, 3.4, 2.3, 0.42, 4, [(0, 0, -0.5), (0, 0, 0), (0.16, 0.02, 0.9), (0.55, -0.12, 1.9), (0.72, 0.06, 3.0), (1.15, 0.16, 4.2), (1.45, 0.0, 5.4), (2.15, 0.05, 6.6), (2.55, 0.05, 7.3)], trunk_r=0.25, clusters=720, clear=(0.6, 3.2), look=(18.0, 4.4), far_gain=(1.38, 1.45, 1.75), bark=(5600, 2100, 410), blow=(0.40, 0, 0.0), tropism=(0.10, 0, 0.08), size=(0.56, 0.86)),
    "euca_a": euca(711, [
        (None, [(0, 0, -0.55), (0, 0, 0), (0.05, 0.03, 2.0), (0.22, -0.05, 4.5), (0.18, 0.10, 7.0), (0.55, 0.05, 9.2)]),
        (0, [(0.55, 0.05, 9.2), (0.35, 0.35, 11.4), (0.75, 0.55, 13.8), (0.55, 0.30, 16.2), (1.05, 0.15, 18.4), (1.0, 0.3, 20.3)]),
        (0, [(0.20, 0.08, 7.2), (1.15, -0.25, 9.0), (2.1, -0.55, 11.2), (2.45, -0.45, 13.6), (3.35, -0.6, 15.8), (3.6, -0.5, 17.3)]),
        (0, [(0.36, 0.06, 8.2), (-0.55, 0.35, 10.0), (-1.45, 0.45, 12.0), (-1.75, 0.8, 14.2), (-2.5, 0.75, 16.0)]),
        (1, [(0.45, 0.42, 12.0), (-0.1, -0.6, 13.8), (-0.35, -1.7, 15.7), (-0.8, -2.0, 17.6)]),
        (1, [(0.70, 0.52, 14.2), (1.0, 1.6, 15.9), (0.8, 2.5, 17.5)]),
        (2, [(2.2, -0.5, 11.8), (2.9, 0.5, 13.0), (3.9, 1.2, 14.0)]),
        (2, [(1.7, -0.4, 10.2), (2.1, -1.7, 11.5), (2.4, -2.7, 12.9)]),
        (3, [(-1.0, 0.4, 11.0), (-1.7, 1.6, 12.3), (-2.0, 2.6, 13.4)]),
        (3, [(-1.5, 0.5, 12.3), (-2.7, -0.2, 13.2), (-3.5, -0.8, 14.0)]),
        (0, [(0.2, 0.05, 6.3), (-0.7, -0.6, 7.6), (-1.5, -1.3, 9.2), (-2.0, -1.6, 10.6)]),
        (1, [(0.6, 0.35, 15.8), (1.8, 0.7, 17.4), (2.5, 0.8, 19.0)]),
    ], {1: 1.35, 2: 1.35, 3: 1.25, 4: 1.2, 5: 1.1, 6: 1.1, 7: 1.0, 8: 1.05, 9: 1.0, 10: 0.95, 11: 1.05}, 0.42, clusters=700, clear=(0.9, 8.5), look=(36.0, 10.6), bark=(6200, 2100, 400)),
    "euca_b": euca(725, [
        (None, [(0, 0, -0.5), (0, 0, 0), (0.05, 0.0, 0.6), (0.15, 0.03, 1.2)]),
        (0, [(0.15, 0.03, 1.2), (0.65, 0.15, 3.0), (0.95, 0.35, 5.0), (1.55, 0.30, 7.0), (1.75, 0.05, 9.2), (2.4, 0.1, 11.2), (2.6, 0.2, 13.0)]),
        (0, [(0.12, 0.02, 1.0), (-0.40, -0.15, 2.8), (-0.65, -0.40, 4.8), (-1.25, -0.35, 6.6), (-1.40, -0.60, 8.6), (-1.7, -0.5, 10.4)]),
        (1, [(1.1, 0.35, 5.6), (1.0, 1.4, 7.2), (1.3, 2.2, 8.9)]),
        (1, [(1.65, 0.2, 8.0), (2.8, -0.5, 9.2), (3.7, -0.8, 10.4)]),
        (2, [(-0.85, -0.38, 5.4), (-0.6, -1.6, 6.7), (-0.5, -2.4, 8.1)]),
        (2, [(-1.3, -0.45, 7.4), (-2.3, 0.3, 8.4), (-3.0, 0.7, 9.4)]),
        (1, [(1.75, 0.1, 9.4), (1.0, -0.6, 10.7), (0.6, -0.8, 12.0)]),
    ], {1: 1.2, 2: 1.2, 3: 1.05, 4: 1.0, 5: 1.0, 6: 1.0, 7: 1.0}, 0.30, clusters=520, clear=(0.8, 4.5), look=(25.0, 7.2), bark=(5600, 2050, 410), size=(0.74, 1.10), ribbons=12),
    "palm_a": dict(kind="palm", seed=811, look=(17.0, 5.0), far_gain=(1.16, 1.17, 1.30)),
}
T.RECIPES.update(R2)


def recipe2(nm):
    R = T.recipe(nm); u = {"pine": ("pine_old", "pine_young"), "euca": ("euca_old", "euca_young")}.get(R["kind"])
    if u:
        T.OLD_U, T.YOUNG_U = strip_uv(u[0]), strip_uv(u[1])
    return R


# ================================================================================================ atlas
def atlas2():
    """Rows 0 and 1: small boughs, row 2: large boughs and palm leaves, row 3: far views of all trees."""
    from trees_twigs import load_cells
    p, e, q = (load_cells(f"{WORK}/cells2_{k}.npz") for k in ("pine", "euca", "palm"))
    for c in (p[4], e[4]):
        c["trans"] = c["trans"] * 0.85
    return Atlas(p[:4] + e[:4] + [p[4], e[4]] + q)


def tex2(atlas):
    import trees_view as V
    from PIL import Image
    im = lambda k: np.asarray(Image.open(f"{WORK}/bark2_{k}").convert("RGBA")); u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8); one = np.full(atlas.a.shape + (1,), 255, np.uint8)
    mats = [dict(base=im("b.webp"), normal=im("n.jpg"), orm=im("o.jpg"), alpha=False), dict(base=np.concatenate([u8(atlas.rgb), u8(atlas.a)[..., None]], -1), normal=np.concatenate([u8(atlas.n * .5 + .5), one], -1), orm=np.concatenate([u8(atlas.orm), one], -1), alpha=True)]
    TX, lev = V.pack_textures(mats, False); return TX, lev, np.array([False, True])


only = lambda q: dict(q, mat=np.ones(len(q["T"]), int))


def fit_scale(make, want, tex, box, px, lo=0.6, hi=1.5):
    for _ in range(6):
        s = 0.5 * (lo + hi); c = np.mean([k.mean() for k in coverage(only(make(s)), tex, box, px)]); lo, hi = (s, hi) if c < want else (lo, s)
    return s, c


# ================================================================================================ pines and eucalyptus
def hang_cards(R, X, sites, dirs, rng, per=(3, 4), size=(0.7, 1.1), cells=EUCA_C, style_p=0.8, spread=0.42):
    """Clusters that hang from the twig ends; each card trails downwards, turned any way but edge-on to the road."""
    C = T.Cards(); O, _ = dome_normal(X[sites], R)
    for i, s in enumerate(sites):
        m = rng.integers(per[0], per[1] + 1); ph = rng.random(); prev = []; main = norm(dirs[i] * (0.22, 0.22, 0.05) + O[i] * (0.35, 0.35, 0.0) + np.array(R.get("blow", (0.10, 0, 0))) + (0, 0, -0.80))
        for j in range(m):
            a = norm(main + rng.normal(size=3) * spread * (0.4 if j == 0 else 1.0) * (1, 1, 0.5)); n = facing(a, norm(O[i] + rng.normal(size=3) * 0.4), rng, prev or None); prev.append(n); L = rng.uniform(*size)
            C.add(X[s] - a * L * 0.10 * rng.uniform(0.3, 1.2) + rng.normal(size=3) * 0.05 + (0, 0, 0.02), a, n, L, int(rng.choice(cells)), 1 if rng.random() < style_p else 0, rng.uniform(-0.5, 0.5), rng.uniform(-0.05, 0.22), 0.0, s, ph)
    return C


def ribbons(R, X, par, r, ch, n, seg, wide=1.0):
    """Long strips of bark that came loose and hang from the forks and the upper trunk; two skins, the bark material is one-sided."""
    rng = np.random.default_rng(R["seed"] + 77); k = np.nonzero((r > 0.085) & (X[:, 2] > 2.2))[0]; out = dict(P=[], N=[], UV=[], S=[], T=[]); b = 0; w = np.array([1.0 + 2.5 * (len(ch[i]) > 1) for i in k]); u0, u1 = strip_uv("pine_young"); L_ = 160 / 1024
    for i in rng.choice(k, min(n, len(k)), replace=False, p=w / w.sum()):
        d = norm(X[i] - X[par[i]]); a = rng.uniform(0, TAU); o = np.array([math.cos(a), math.sin(a), 0]); o = norm(o - d * (o @ d)); t = np.linspace(0, 1, seg + 1); L = rng.uniform(0.7, 2.0) * min(1.0, X[i, 2] / 4); s = norm(np.cross(o, (0, 0, 1.0))); wd = rng.uniform(0.022, 0.048) * wide * np.interp(t, [0, 0.2, 0.75, 1], [1.2, 1, 0.8, 0.15]); q = i; surf = []
        for f in t:                                     # follow the wood down, then swing free
            while par[q] >= 0 and X[i, 2] - X[q, 2] < f * L:
                q = par[q]
            surf.append(X[q] * (1, 1, 0) + (0, 0, X[i, 2] - f * L) + o * r[q])
        c = np.array(surf) + o * (-0.01 + (0.03 + rng.uniform(0.05, 0.22) * t ** 1.5) * (t > 0))[:, None] + s * (rng.normal(0, 0.08) * t ** 2)[:, None]; tw = rng.uniform(-1.4, 1.4) * t ** 1.3; e = s[None] * np.cos(tw)[:, None] + o[None] * np.sin(tw)[:, None]; nn = norm(np.cross(e, (0, 0, 1.0))); nn = np.where((nn @ o)[:, None] < -0.3, -nn, nn); um = rng.uniform(u0 + 0.02, u1 - 0.02); v = rng.random() + t * L * L_ / 0.2
        for side in (1, -1):
            P = np.stack([c - e * wd[:, None], c + e * wd[:, None]], 1).reshape(-1, 3); j = np.arange(seg)[:, None] * 2; Q = np.concatenate([j + [0, 1, 3], j + [0, 3, 2]]); fn = np.cross(P[Q[0, 1]] - P[Q[0, 0]], P[Q[0, 2]] - P[Q[0, 0]]); Q = Q if (fn @ nn[0]) * side > 0 else Q[:, [0, 2, 1]]
            out["P"].append(P); out["N"].append(np.repeat(nn * side, 2, 0)); out["UV"].append(np.stack([np.tile([um - 0.015, um + 0.015], seg + 1), np.repeat(v, 2)], 1)); out["S"].append(np.repeat(0.04 * t, 2)); out["T"].append(Q + b); b += len(P)
    return {k: np.concatenate(v) for k, v in out.items()}


def grow_tree(name):
    R = recipe2(name); t0 = time.time(); rng = np.random.default_rng(R["seed"] + 7); atlas = atlas2(); tex = tex2(atlas); print(f"== {name}  atlas {time.time() - t0:.1f}s", flush=True)
    X, par, r, order, ch = skeleton(R); sway = sway_field(X, par, r, order); sites, dirs = twig_sites(X, par, r, order, ch, R["clusters"], R["seed"] + 3, clear=R.get("clear"), R=R)
    live = R["snag_nodes"].copy(); live[sites] = True; size = np.ones(len(X), int)      # branch ends without leaves go, a few stay as dead twigs
    for i in order[::-1]:
        if par[i] >= 0:
            live[par[i]] |= live[i]; size[par[i]] += size[i]
    drng = np.random.default_rng(R["seed"] + 11); ch = [[c for c in q if live[c] or (size[c] < 9 and X[c, 2] > 0.4 * X[:, 2].max() and drng.random() < R["dead"])] for q in ch]
    cards = (lambda s, d, **k: hang_cards(R, X, s, d, rng, **k)) if R.get("hang") else (lambda s, d, **k: twig_cards(R, X, s, d, rng, **k))
    K0 = cards(sites, dirs, per=R["cards"], size=R["size"], cells=R["cells"], **R.get("card_opts", {})); lod0 = K0.mesh(atlas); grid = density_grid([(lod0, K0)], atlas); leaves = [finish_cards(K0, atlas, R, sway, grid, rng)]
    print(f"  LOD0 {len(sites)} clusters, {len(K0.rows)} cards, {len(leaves[0]['T'])} tris, leaf area {grid[3]:.0f} m2  {time.time() - t0:.1f}s", flush=True)
    P = np.vstack([leaves[0]["P"], X]); ext = np.linalg.norm(P[:, :2], axis=1).max() + 0.05; box = (-ext, ext, -0.12, P[:, 2].max() + 0.05)
    far = [dict(back=0.24, spread=0.62, bend=(0.06, 0.26), **R.get("card_opts_far", {})), {}][bool(R.get("hang"))]
    for li, (n, per, sz, sp) in enumerate(R.get("lods", ((330, (3, 3), (1.0, 1.35), 0.55), (150, (3, 3), (1.45, 1.9), 0.0)))):
        k = pick_n(X[sites], rng.random(len(sites)), n); near = cKDTree(X[sites]).query(X[sites[k]], 6)[1]; dm = norm(dirs[near].mean(1)); want = np.mean([c.mean() for c in coverage(only(leaves[0]), tex, box, SWITCH[li])])
        K = cards(sites[k], dm, per=per, size=sz, cells=(R["far_cell"],), style_p=sp, **far)
        if li == 1:
            K.rows = [q[:5] + (2, 0.0, 0.0, 0.0) + q[9:] for q in K.rows]
        s, c = fit_scale(lambda s: K.mesh(atlas, s), want, tex, box, SWITCH[li]); q = finish_cards(K, atlas, R, sway, grid, rng, s); leaves.append(q); print(f"  LOD{li + 1} {len(K.rows)} cards, {len(q['T'])} tris, scale {s:.2f}, cover {c:.3f} of {want:.3f}  {time.time() - t0:.1f}s", flush=True)
    full = []
    for lv, (bud, det) in enumerate(zip(R["bark"], (1.0, 0.62, 0.30))):
        b = limbs_mesh(X, par, r, ch, bud, sway, detail=det, seed=R["seed"], lumps=R["lumps"], flare=R["flare"], old_r=R["old_r"], old_width=R["old_width"], burls=R["burls"])
        if R.get("ribbons") and lv < 2:
            q = ribbons(R, X, par, r, ch, R["ribbons"] // (1 + lv), (5, 2)[lv], (1, 1.3)[lv]); b = {k: np.concatenate([b[k], q[k] + (len(b["P"]) if k == "T" else 0)]) for k in b}
        ao = occlusion(b["P"] + b["N"] * 0.05, b["N"], grid, wrap=0.5); ao *= 0.62 + 0.38 * smoothstep(-0.05, 0.7, b["P"][:, 2]); b["C"] = np.stack([0 * ao, b["S"], ao, 0 * ao + 0.5], 1); full.append(merge(b, leaves[lv]))
    save(name, full, box, grid, dict(X=X, par=par, r=r, ch=ch)); print("  tris", [len(q["T"]) for q in full], "verts", [len(q["P"]) for q in full], f"{time.time() - t0:.1f}s", flush=True)


def save(name, full, box, grid, sk=None):
    with open(f"{WORK}/t2_{name}.pkl", "wb") as fh:
        pickle.dump(dict(M=full, box=box, grid=grid, sk=sk), fh)


# ================================================================================================ palm
class Bag:
    def __init__(s):
        s.d = {k: [] for k in ("P", "N", "UV", "T", "H", "G", "A", "ph")}; s.n = 0

    def add(s, P, UV, T, N, H, G, ph):
        n = len(P); s.d["P"].append(P); s.d["UV"].append(UV); s.d["T"].append(np.asarray(T) + s.n); s.d["N"].append(N); s.d["H"].append(np.broadcast_to(H, (n,))); s.d["G"].append(np.broadcast_to(G, (n,))); s.d["ph"].append(np.full(n, ph)); s.n += n

    def get(s):
        return {k: np.concatenate(v) for k, v in s.d.items() if v}


def cell_uv(c, x, y):
    return np.stack([(c % 4 + np.asarray(x)) * CELL / ATLAS, 1 - (c // 4) * CELL / ATLAS - (1 - np.asarray(y)) * CELL / ATLAS], -1)


PALM_TOP = 8.35


def palm_leaves(lv, scale=1.0, seed=811):
    """Green fans in a spiral from the upright spear to the ones about to die, and the skirt of dead leaves that hang against the trunk."""
    rng = np.random.default_rng(seed); B = Bag(); axis = palm_axis(PALM_TOP); sec, rings, nf, nd = ((18, (0.5, 0.8, 1.0), 40, 128), (9, (0.6, 1.0), 34, 64), (4, (1.0,), 24, 30))[lv]; k = scale
    for i in range(nf):
        f = (i + 0.5) / nf; az = i * 2.39996 + rng.uniform(-0.15, 0.15); el = math.radians(lerp(88, -36, f ** 1.05) + rng.uniform(-7, 7)); h = np.array([math.cos(az), math.sin(az), 0]); d = h * math.cos(el) + np.array([0, 0, math.sin(el)]); young = smoothstep(0.16, 0.0, f); Lp = lerp(0.95, 1.30, rng.random()) * (1 - 0.35 * young); S = rng.uniform(1.32, 1.56) * k * (1 - 0.10 * young); p0 = axis + (0, 0, 0.12 - 0.45 * f) + h * 0.10; ph = rng.random()
        t = np.linspace(0, 1, (5, 3, 2)[lv]); sag = 0.10 + 0.32 * math.cos(el); C = p0 + d * (t * Lp)[:, None] - np.array([0, 0, 1.0]) * (sag * Lp * t ** 2.2)[:, None]; a = norm(d - np.array([0, 0, 1.0]) * sag * 1.5); b = norm(np.cross(a, (0, 0, 1.0)) + 1e-6); n = np.cross(b, a); roll = rng.normal(0, 0.35); b, n = b * math.cos(roll) + n * math.sin(roll), n * math.cos(roll) - b * math.sin(roll)
        w = 0.022 if lv < 2 else 0.035                  # stalk: a flat gutter, two crossed quads would show, a shallow roof does not
        cols = (-1, 0, 1) if lv == 0 else (-1, 1); V = np.stack([C + b * (x * w) + n * (0.012 * (1 - abs(x))) for x in cols], 1).reshape(-1, 3); c = len(cols); q = [[j * c + z, j * c + z + 1, (j + 1) * c + z + 1, (j + 1) * c + z] for j in range(len(t) - 1) for z in range(c - 1)]; q = np.array(q); V2 = cell_uv(FAN_C, np.tile(0.5 + 0.017 * np.array(cols), len(t)), np.repeat(t * (HUB - 0.02) + 0.01, c)); B.add(V, V2, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.repeat(n[None], len(V), 0), np.repeat(0.10 * t, c), np.repeat(0.45 * t ** 1.5, c), ph)
        th = np.linspace(-FAN, FAN, sec + 1) * 1.02; hub = C[-1]; dt = th[1] - th[0]; fold = lerp(0.42, 1.9, young) * rng.uniform(0.8, 1.2); droop = rng.uniform(0.20, 0.42) * (1 - young); V, U, H = [hub], [(0.5, HUB)], [0.10]
        for rr in rings:
            R = fan_radius(th) * rr * (1.03 / math.cos(dt / 2) if rr == rings[-1] else 1); o = np.sin(th) * R; y = np.cos(th) * R; ang = fold * np.abs(np.sin(th)); pl = 0.010 * np.where(np.arange(sec + 1) % 2, 1, -1) * (lv == 0) * (rr < 1)      # the two halves fold down from the rib
            q = hub + S * (a * y[:, None] + b * (o * np.cos(ang))[:, None] - n * (np.abs(o) * np.sin(ang) - pl)[:, None]) - np.array([0, 0, 1.0]) * (S * droop * (R / 0.655) ** 2.2)[:, None]; V += list(q); U += list(np.stack([0.5 + o, HUB + y], 1)); H += [0.12 + 0.88 * rr ** 1.5] * (sec + 1)
        V, m = np.array(V), sec + 1; q = [[0, 1 + j + 1, 1 + j] for j in range(sec)] + [z for u in range(len(rings) - 1) for j in range(sec) for z in ([1 + u * m + j, 1 + u * m + j + 1, 1 + (u + 1) * m + j + 1], [1 + u * m + j, 1 + (u + 1) * m + j + 1, 1 + (u + 1) * m + j])]; q = np.array(q); fn = vertex_normals(V, q); fn = np.where((fn @ n)[:, None] < 0, -fn, fn); q = q if np.cross(V[q[0, 1]] - V[q[0, 0]], V[q[0, 2]] - V[q[0, 0]]) @ n > 0 else q[:, [0, 2, 1]]; U = np.array(U); B.add(V, cell_uv(FAN_C, U[:, 0], U[:, 1]), q, fn, np.array(H), 0.45, ph)
    for i in range(nd):
        f = ((i + rng.random()) / nd) ** 0.85; z = lerp(PALM_TOP - 0.15, 4.55, f) + rng.normal(0, 0.06); c = palm_axis(z); az = i * 2.39996 + rng.uniform(-0.5, 0.5); h = np.array([math.cos(az), math.sin(az), 0]); open_ = lerp(0.95, 0.20, smoothstep(0, 0.30, f)) * rng.uniform(0.75, 1.2); a = norm(h * open_ + (0, 0, -1.0) + rng.normal(size=3) * 0.05); L = rng.uniform(1.10, 1.50) * k * (1 - 0.18 * f); r0 = lerp(0.34, 0.24, f) + rng.uniform(0, 0.10); p = c + h * r0 + (0, 0, 0.10); b = norm(np.cross(a, h)); n = np.cross(b, a); n = n if n @ h > 0 else -n
        two = rng.random() < 0.5; x0, x1 = (0.02, 0.49) if two else (0.51, 0.985); rows = (np.array([0, 0.3, 0.65, 1.0]), np.array([0, 0.5, 1.0]), np.array([0, 1.0]))[lv]; cols = (0, 0.5, 1) if lv == 0 else (0, 1); W = (x1 - x0) * L * (1.12 if lv < 2 else 1.25); bow = rng.uniform(0.06, 0.16)
        V = np.stack([p + a * (y * L) + b * ((x - 0.5) * W) + n * ((0.10 * W * (1 - abs(2 * x - 1)) if lv == 0 else 0) + bow * L * math.sin(math.pi * y * 0.9)) for y in rows for x in cols]); V[:, 2] = np.maximum(V[:, 2], 3.6); m = len(cols); q = np.array([[j * m + z_, j * m + z_ + 1, (j + 1) * m + z_ + 1, (j + 1) * m + z_] for j in range(len(rows) - 1) for z_ in range(m - 1)]); q = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); fn = vertex_normals(V, q); s = fn @ h; fn = fn if s.mean() > 0 else -fn; q = q if s.mean() > 0 else q[:, [0, 2, 1]]
        yy = np.repeat(rows, m); xx = np.tile(cols, len(rows)); xx = xx if rng.random() < 0.5 else 1 - xx; side = norm(V - c * (1, 1, 0) - np.array([0, 0, 1.0]) * V[:, 2:3]); B.add(V, cell_uv(DEAD_C, x0 + (x1 - x0) * xx, yy), q, norm(0.5 * fn + 0.8 * side + (0, 0, 0.15)), 0.05 + 0.40 * yy ** 2, 0.02 + 0.10 * yy, rng.random())
    return B.get()


def palm_axis(z):
    z = np.asarray(z, float); return np.stack([0.42 * np.clip(z / PALM_TOP, 0, 1.2) ** 1.7, 0.10 * np.sin(z * 0.45), z], -1)


def palm_trunk(sides, zs):
    """Ringed trunk, two bark repeats around, flared foot."""
    rng = np.random.default_rng(5); u0, u1 = strip_uv("palm"); zs = np.array(zs); C = palm_axis(zs); R = 0.175 + 0.115 * np.exp(-np.maximum(zs, 0) / 0.55) + 0.035 * np.exp(-((zs - 2.6) / 1.6) ** 2); hs = sides // 2; out = dict(P=[], N=[], UV=[], T=[]); b = 0
    t = np.gradient(C, axis=0); t = norm(t); v = np.r_[0, np.cumsum(np.diff(zs))] * (576 / 1024) / 0.66
    for h in range(2):
        th = (np.arange(hs + 1) / hs + h) * math.pi; D = np.stack([np.cos(th), np.sin(th), 0 * th], 1); lob = 1 + 0.05 * np.sin(3 * th + 1)[None] * np.exp(-np.maximum(zs, 0) / 0.8)[:, None]; P = C[:, None] + D[None] * (R[:, None] * lob)[..., None]; N = norm(D[None] - t[:, None] * (D @ t.T).T[..., None] + np.array([0, 0, 1.0]) * (0.20 * np.exp(-np.maximum(zs, 0) / 0.55))[:, None, None]); m, k = len(zs), hs + 1
        out["P"].append(P.reshape(-1, 3)); out["N"].append(N.reshape(-1, 3)); out["UV"].append(np.stack([np.repeat(np.linspace(u0, u1, k)[None], m, 0), np.repeat(v[:, None], k, 1)], -1).reshape(-1, 2)); i = b + np.arange(m - 1)[:, None] * k + np.arange(k - 1)[None]; q = np.stack([i, i + 1, i + k + 1, i + k], -1).reshape(-1, 4); out["T"] += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]; b += m * k
    return {k: np.concatenate(v) for k, v in out.items()}


def grow_palm(name):
    atlas = atlas2(); tex = tex2(atlas); t0 = time.time(); full = []; tr = []; R = dict(R2[name], masses=[(0.45, 0, 8.6, 2.0, 2.0, 1.7), (0.35, 0, 6.6, 0.7, 0.7, 1.9)], crown=((0.42, 0, 8.0), (2.2, 2.2, 2.4)))
    L0 = palm_leaves(0); grid = density_grid([(L0, None)], atlas); P = L0["P"]; ext = np.linalg.norm(P[:, :2], axis=1).max() + 0.05; box = (-ext, ext, -0.12, P[:, 2].max() + 0.05); print(f"palm leaf area {grid[3]:.0f} m2, crown radius {ext:.2f}, top {P[:, 2].max():.2f}")
    for lv in range(3):
        s = 1.0
        if lv:
            want = np.mean([c.mean() for c in coverage(only(L0), tex, box, SWITCH[lv - 1])]); s, c = fit_scale(lambda s: palm_leaves(lv, s), want, tex, box, SWITCH[lv - 1]); print(f"  LOD{lv} scale {s:.2f} cover {c:.3f} of {want:.3f}")
        q = palm_leaves(lv, s); dn, _ = dome_normal(q["P"], R); q["N"] = norm(q["N"] * 0.62 + dn * 0.38); ao = occlusion(q["P"] + dn * 0.06, dn, grid, floor=0.12); q["C"] = np.stack([np.clip(q["H"], 0, 1), q["G"], ao, q["ph"]], 1)
        b = palm_trunk((20, 10, 6)[lv], ([-0.4, 0.0, 0.12, 0.3, 0.6, 1.0, 1.6, 2.4, 3.3, 4.3, 5.4, 6.6, 7.6, 8.4], [-0.4, 0.0, 0.4, 1.2, 2.6, 4.4, 6.4, 8.4], [-0.4, 0.3, 3.0, 8.4])[lv]); ao = occlusion(b["P"] + b["N"] * 0.05, b["N"], grid, wrap=0.5); ao *= 0.62 + 0.38 * smoothstep(-0.05, 0.7, b["P"][:, 2]); b["C"] = np.stack([0 * ao, 0 * ao, ao, 0 * ao + 0.5], 1); full.append(merge(b, {k: q[k] for k in ("P", "N", "UV", "C", "T")}))
    save(name, full, box, grid); print("  tris", [len(q["T"]) for q in full], "verts", [len(q["P"]) for q in full], f"{time.time() - t0:.1f}s", flush=True)


# ================================================================================================ far views and export
def far_views(names, D, tex, atlas, n=6, push=0.30, g=4):
    """Packs n views of every tree into row 3 and returns the far cards.  Every card is thinned until the crossed set covers as much sky as LOD0."""
    import trees_view as V
    ext = {}; az_ = np.arange(n) / n * TAU
    for nm in names:
        M, box = D[nm]["M"][0], D[nm]["box"]; e = []
        for az in az_:
            q = M["P"] @ np.array([math.cos(az), math.sin(az), 0]); e.append((q.min() - 0.06, q.max() + 0.06))
        ext[nm] = (e, box[2], box[3], max(b - a for a, b in e))

    def pack(s):
        x = y = 0; sh = 0; out = {}
        for nm in sorted(names, key=lambda q: -(ext[q][2] - ext[q][1]) * boost[q]):
            w, h = int(ext[nm][3] * s * boost[nm]) + 2 * g, int((ext[nm][2] - ext[nm][1]) * s * boost[nm]) + 2 * g; out[nm] = []
            for _ in range(n):
                if x + w > ATLAS:
                    x = 0; y += sh; sh = 0
                out[nm].append((x, y, w, h)); x += w; sh = max(sh, h)
        return out if y + sh <= CELL else None
    boost = dict(pine_a=1.05, pine_b=1.35, euca_a=0.92, euca_b=1.05, palm_a=1.25); lo, hi = 6.0, 40.0
    for _ in range(24):
        s = 0.5 * (lo + hi); lo, hi = (s, hi) if pack(s) else (lo, s)
    place = pack(lo); far = {}
    for nm in names:
        d = D[nm]; e, z0, z1, _ = ext[nm]; R = R2[nm]; P, UV, Tr, N, views = [], [], [], [], []
        for k, az in enumerate(az_):
            X_, Y_, W, H = place[nm][k]; x0, x1 = e[k]; pxm = min((W - 2 * g) / (x1 - x0), (H - 2 * g) / (z1 - z0)); w, h = int((x1 - x0) * pxm), int((z1 - z0) * pxm); px, py = X_ + g, 3 * CELL + Y_ + g; views.append((px, py, bake_view(d["M"][0], tex, az, w, h, pxm, x0, z1, d["grid"]))); f = np.array([math.sin(az), -math.cos(az), 0]); rt = np.array([math.cos(az), math.sin(az), 0]); zz = np.array([0, 0, 1.0]); b = len(P)
            for zf in (0.0, 1.0):
                P += [f * push + rt * (x0 + w / pxm * q) + zz * (z1 - h / pxm * (1 - zf)) for q in (0.0, 1.0)]; UV += [((px + w * q) / ATLAS, 1 - (py + h * (1 - zf)) / ATLAS) for q in (0.0, 1.0)]
            Tr += [[b, b + 1, b + 3], [b, b + 3, b + 2]]; N += [f] * 4
        P = np.array(P); z = (P[:, 2] - z0) / (z1 - z0); F = dict(P=P, UV=np.array(UV), T=np.array(Tr), N=np.array(N), C=np.stack([0 * z, 0.35 * z, 0 * z + 1, 0 * z + 0.5], 1), H=z, mat=np.zeros(len(Tr), int)); want = np.mean([c.mean() for c in coverage(d["M"][0], tex, d["box"], SWITCH[2])]); lo, hi = 0.3, 1.6; T1 = dict(F); q = T1["UV"].copy(); q[:, 1] *= ATLAS / CELL; T1["UV"] = q; row = np.zeros((CELL, ATLAS), np.float32)
        for _ in range(7):
            a = 0.5 * (lo + hi)
            for px, py, c in views:
                row[py - 3 * CELL:py - 3 * CELL + c["a"].shape[0], px:px + c["a"].shape[1]] = np.clip(c["a"] * a, 0, 1)
            im = np.zeros((CELL, ATLAS, 4), np.uint8); im[..., 3] = (row * 255 + 0.5).astype(np.uint8); TX, lev = V.pack_textures([dict(base=im, normal=None, orm=None, alpha=True)], False); got = np.mean([c.mean() for c in coverage(T1, (TX, lev, np.array([True])), d["box"], SWITCH[2])]); lo, hi = (a, hi) if got < want else (lo, a)
        for px, py, c in views:
            atlas.put(px, py, dict(c, a=np.clip(c["a"] * a, 0, 1), rgb=np.clip(np.clip(c["rgb"], 0, 1) ** 2.2 * np.array(R.get("far_gain", (1.08, 1.12, 1.40))), 0, 1) ** (1 / 2.2), trans=np.clip(c["trans"] * R.get("far_trans", 1.0), 0, 1)))
        print(f"  {nm} LOD3 {pxm:.1f} px/m, alpha x {a:.2f}, cover {got:.4f} of {want:.4f}", flush=True); far[nm] = F
    return far


def export(names, blend=True):
    import dk
    t0 = time.time(); D = {}
    for nm in names:
        with open(f"{WORK}/t2_{nm}.pkl", "rb") as fh:
            D[nm] = pickle.load(fh)
    atlas = atlas2(); tex = tex2(atlas); far = far_views(names, D, tex, atlas); print(f"  far views {time.time() - t0:.1f}s", flush=True); q = f"{WORK}/trees2_leaves"; atlas.finish(q, 86, 84, 76); dk.reset(); bk = f"{WORK}/bark2"
    mats = [dk.material("bark", bk + "_b.webp", bk + "_n.jpg", bk + "_o.jpg", shader="standard"), dk.material("leaves", q + "_b.webp", q + "_n.jpg", q + "_o.jpg", shader="foliage", cutout=True, two_sided=True)]; obs = []
    for nm in names:
        for i, M in enumerate(D[nm]["M"] + [far[nm]]):
            obs.append(to_object(f"{nm}_LOD{i}", M, mats if i < 3 else mats[1:]))
        print("  ", nm, [dk.tris(o) for o in obs[-4:]], "height %.2f" % D[nm]["box"][3], "radius %.2f" % D[nm]["box"][1])
    path = slim(dk.export_glb("trees2.glb", obs)); print(f"  {os.path.getsize(path) / 1e6:.2f} MB  {time.time() - t0:.1f}s", flush=True)
    if blend:
        for nm in names:
            if D[nm]["sk"]:
                s = D[nm]["sk"]; skeleton_curve(nm, s["X"], s["par"], s["r"], s["ch"])
        for o in obs:
            h = not o.name.endswith("LOD0"); o.hide_set(h); o.hide_render = h; o.location.x = list(names).index(o.name[:-5]) * 14.0
        dk.save_blend("trees2.blend")


# ================================================================================================ views
def contact(jobs, out, res, cols):
    """jobs = (name, lod, camera azimuth, sun azimuth, distance, aim, fov, eye)"""
    import trees_view as V, dk
    sc = V.Scene(); ims, lab, last = [], [], None; f = os.path.join(dk.MODELS, "trees2.glb")
    for nm, l, az, sun, d, aim, fov, eye in jobs:
        if last != (nm, l):
            sc.clear(); sc.add(f, f"{nm}_LOD{l}"); last = (nm, l)
        q = R2[nm].get("crown", ((0.4, 0, 0),))[0]; at = (0.75 * q[0], -0.75 * q[1]); ims.append(sc.render(V.orbit(az, d, eye, at), (at[0], aim, at[1]), res, fov, sun, selfshadow=l < 3)); lab.append(f"{nm} LOD{l} cam {az} sun {sun} {d:.0f} m")
    return V.grid(ims, cols, out, lab)


def lod_strip(names, out):
    """Each switch at its distance, enlarged: left the finer level, right the next one."""
    import trees_view as V, dk
    ims, lab = [], []; f = os.path.join(dk.MODELS, "trees2.glb")
    for nm in names:
        for l, px in zip((1, 2, 3), SWITCH):
            H = R2[nm]["look"][1] * 2.2; m = {1: 1, 2: 2, 3: 4}[l]; w, h = 330 // m, 330 // m; d = 540 / (px * math.tan(math.radians(30))); fov = math.degrees(2 * math.atan(H * 1.08 / 2 / d))
            for q in (l - 1, l):
                sc = V.Scene(); sc.add(f, f"{nm}_LOD{q}"); im = sc.render(V.orbit(30, d, 2.0), (0.6, H * 0.47, 0), (w, h), fov, 100, ss=2, selfshadow=q < 3); ims.append(np.asarray(im).repeat(m, 0).repeat(m, 1)[:328, :328]); lab.append(f"{nm} LOD{q} {d:.0f} m")
    return V.grid(ims, 6, out, lab)


if __name__ == "__main__":
    cmd = sys.argv[1]; names = [a for a in sys.argv[2:] if a in NAMES]; opt = [a for a in sys.argv[2:] if a not in NAMES]
    if cmd == "grow":
        for nm in names or NAMES:
            (grow_palm if nm == "palm_a" else grow_tree)(nm)
    if cmd == "export":
        export([n for n in NAMES if not names or n in names], "noblend" not in opt)
    if cmd == "look":
        J = []
        for nm in names or NAMES:
            d, h = R2[nm]["look"]; J += [(nm, 0, a, s, d, h, 42, 1.6) for a, s in ((0, 25), (180, 25), (90, 30))]
        contact(J, f"{WORK}/look.png", (400, 400) if len(names) != 1 else (640, 640), 3)
    if cmd == "near":
        J = []
        for nm in names or NAMES:
            d, h = R2[nm]["look"]; J += [(nm, 0, 20, 70, d * 0.40, h * 0.75, 58, 1.5), (nm, 0, 200, 45, d * 0.40, h * 1.1, 52, 1.5)]
        contact(J, f"{WORK}/near.png", (640, 560), 2)
    if cmd == "eye":                                     # crops at the size they have on a 1080 line screen
        contact([(nm, 0, 20, s, R2[nm]["look"][0] * 0.42, R2[nm]["look"][1] * 1.25, 18, 1.5) for nm in names or NAMES for s in (70, 185)], f"{WORK}/eye.png", (500, 340), 2)
    if cmd == "shape":
        J = [(nm, 0, a, s, R2[nm]["look"][0], R2[nm]["look"][1], 38, 1.6) for nm in names or NAMES for a, s in ((0, 45), (180, 20), (65, 235), (110, 60))]
        contact(J, f"{WORK}/shape.png", (480, 480), 4)
    if cmd == "lods":
        lod_strip(names or NAMES, f"{WORK}/lods.png")
    if cmd == "match":                                   # trees.match expects one file per tree
        import dk
        real = dk.MODELS; tmp = f"{WORK}/match"; os.makedirs(tmp, exist_ok=True)
        for nm in names or NAMES:
            if not os.path.lexists(f"{tmp}/{nm}.glb"):
                os.symlink(os.path.join(real, "trees2.glb"), f"{tmp}/{nm}.glb")
            dk.MODELS = tmp; print(nm); T.match(nm)
    if cmd == "cycles":
        import bpy, dk
        light = dk.golden_hour

        def golden(**k):                                 # the glTF importer multiplies the wind and occlusion colours into the bark, the engine does not
            for m in bpy.data.materials:
                if m.name.startswith("bark"):
                    n = m.node_tree.nodes; b = next(q for q in n if q.type == "BSDF_PRINCIPLED"); m.node_tree.links.new(next(q for q in n if q.type == "TEX_IMAGE" and q.image.name.startswith("bark2_b")).outputs[0], b.inputs["Base Color"])
            return light(**k)
        dk.golden_hour = golden; spots = [("pine_a_LOD0", -14, 4, 0, 1), ("pine_b_LOD0", -3.5, -4, 0, 1), ("euca_a_LOD0", 7, 14, 0, 1), ("euca_b_LOD0", 17, 3, 40, 1), ("palm_a_LOD0", 5.5, -9, 0, 1)]
        for q, sun in (("side", 60), ("back", 200)):
            cycles(("trees2.glb",), spots, f"{WORK}/cycles_{q}.png", views=((0, 1.5),), dist=32, aim=8.0, res=(900, 520), lens=28, sun=sun, cols=1)
