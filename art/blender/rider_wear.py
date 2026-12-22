"""Jeans and T-shirt: tailoring from body measurements, placement round the A-pose body, drape into the ready stance."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import ConvexHull
import rider_lib as R
from rider_lib import log, Surface
from rider_cloth import Pattern, Cloth, bezier, spline, resample, polyline_length


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ measuring
class Tape:
    """Girths and paths of the A-pose body."""

    def __init__(self, v, f, W, names):
        self.v, self.e, self.W = v, R.edges_of(f), W; self.ix = {n: i for i, n in enumerate(names)}
        self.arm = W[:, [i for i, n in enumerate(names) if any(k in n for k in ("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb"))]].sum(1)
        m = (np.abs(v[:, 0]) < 0.012) & (v[:, 2] > 0.55) & (v[:, 2] < 1.05); self.crotch = v[m][:, 2].min()

    def cut(self, z, mask):
        a, b = self.v[self.e[:, 0]], self.v[self.e[:, 1]]; m = ((a[:, 2] - z) * (b[:, 2] - z) <= 0) & mask[self.e[:, 0]] & mask[self.e[:, 1]] & (a[:, 2] != b[:, 2])
        t = ((z - a[m, 2]) / (b[m, 2] - a[m, 2]))[:, None]; return a[m] + (b[m] - a[m]) * t

    def torso(self, z): return self.cut(z, self.arm < 0.4)
    def leg(self, z): return self.cut(z, (self.v[:, 0] > 0) & (self.arm < 0.3))
    @staticmethod
    def girth(p): return ConvexHull(p[:, :2]).area

    def leg_axis(self, zs):
        out = []
        for z in zs:
            p = self.leg(z); out.append([(p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2, z])
        return np.array(out)

    def rise(self, z_front, z_back):
        """Taut length from the waist front, under the crotch, to the waist back; returned as (front, back) split at the crotch."""
        m = (np.abs(self.v[:, 0]) < 0.075) & (self.v[:, 2] > self.crotch - 0.004) & (self.v[:, 2] < 1.3) & (self.arm < 0.2)
        p = self.v[m][:, 1:3]; h = p[ConvexHull(p).vertices]; h = h[np.argsort(np.arctan2(h[:, 1] - (self.crotch + 0.09), h[:, 0] + 0.02))]
        lo = h[np.argmin(h[:, 1])]
        def path(s, zt):
            q = h[(h[:, 0] - lo[0]) * s >= -1e-9]; q = q[np.argsort(q[:, 1])]; q = q[q[:, 1] <= zt]; return polyline_length(q) + max(0, zt - q[-1, 1])
        return path(-1, z_front), path(1, z_back)


# ------------------------------------------------------------------------------------------------ jeans
def jeans_pattern(t: Tape, fit):
    """Straight, slightly slim five-pocket cut. Panel x runs from outseam (-) to inseam (+), y is height above the crotch line."""
    zc = t.crotch; F = fit
    waist = t.girth(t.torso(zc + F["rise_f"])) + F["waist_ease"]; hip = max(t.girth(t.torso(zc + d)) for d in (0.0, 0.03, 0.06, 0.09)) + F["hip_ease"]
    thigh = t.girth(t.leg(zc - 0.045)) + F["thigh_ease"]; hem, knee, ins = F["hem"], F["knee"], F["inseam"]
    rf, rb = t.rise(zc + F["rise_f"], zc + F["rise_b"]); rf += F["rise_ease"] * 0.45; rb += F["rise_ease"] * 0.55
    log(f"jeans cut: waist {waist:.3f} hip {hip:.3f} thigh {thigh:.3f} knee {knee:.3f} hem {hem:.3f} rise {rf:.3f}+{rb:.3f} inseam {ins:.3f}")
    fh, bh = hip * 0.232, hip * 0.268; ext_f, ext_b = 0.040, 0.070          # crotch extensions
    fk, bk = knee * 0.475 / 2, knee * 0.525 / 2; fm, bm = hem * 0.475 / 2, hem * 0.525 / 2; ky = -0.42
    fw, bw = waist * 0.238, waist * 0.262
    # front: hip line at +0.08, grain line through the middle of the knee
    cx = (fh + ext_f) / 2 - 0.012
    f_side = -cx - 0.0; f_tip = f_side + fh + ext_f * 0.95
    y_side = F["rise_side"]
    def panel(half_hem, half_knee, side, hipw, ext, waistw, rise, drop, cf_slant, y_cf):
        tip = np.array([side + hipw + ext, -drop]); hx = side + hipw
        out = spline([(-half_hem, -ins), (-half_hem * 1.01, -ins * 0.75), (-half_knee, ky), (side * 0.985, -0.10), (side - 0.004, 0.03), (side - 0.002, 0.085), (side + (hipw - waistw) * 0.52, y_side)])
        inn = spline([(half_hem, -ins), (half_hem * 1.01, -ins * 0.75), (half_knee, ky), ((half_knee + tip[0]) / 2 - 0.018, -0.17), (tip[0] - 0.012, -0.045), tuple(tip)])
        top = np.array([hx - cf_slant, y_cf]); curve = bezier(tip, (tip[0] - ext * 0.62, -drop + 0.004), (hx + 0.002, 0.020), (hx - cf_slant * 0.18, y_cf * 0.40), n=40)
        rise_c = np.vstack([curve, top[None]])
        return out, inn, rise_c, top
    def fit_rise(target, **kw):
        lo, hi = 0.12, 0.40
        for _ in range(40):
            m = (lo + hi) / 2; r = panel(y_cf=m, **kw)[2]
            lo, hi = (m, hi) if polyline_length(r) < target else (lo, m)
        return panel(y_cf=m, **kw)
    fo, fi, fr, ft = fit_rise(rf, half_hem=fm, half_knee=fk, side=f_side, hipw=fh, ext=ext_f, waistw=fw, rise=rf, drop=0.0, cf_slant=0.012)
    b_side = -((bh + ext_b) / 2 - 0.016)
    bo, bi, br, bt = fit_rise(rb, half_hem=bm, half_knee=bk, side=b_side, hipw=bh, ext=ext_b, waistw=bw, rise=rb, drop=0.012, cf_slant=0.052)
    fwaist = bezier(ft, (ft + fo[-1]) / 2 + (0, -0.004), fo[-1]); bwaist = bezier(bt, (bt + bo[-1]) / 2 + (0, -0.006), bo[-1])
    def half(out, inn, rise, waistc, hem_y, flip):
        """counter-clockwise edges for the wearer's left leg drawn with the outseam at -x; mirrored for the right leg."""
        hemc = np.array([out[0], inn[0]])
        es = [("hem", hemc), ("inseam", inn), ("rise", rise), ("waist", waistc), ("outseam", out[::-1])]
        if flip:
            m = np.array([-1, 1]); es = [(n, (c * m)[::-1]) for n, c in es][::-1]
        return es
    panels = {"front_l": half(fo, fi, fr, fwaist, -ins, False), "front_r": half(fo, fi, fr, fwaist, -ins, True),
              "back_l": half(bo, bi, br, bwaist, -ins, True), "back_r": half(bo, bi, br, bwaist, -ins, False)}
    seams = []
    for s in "lr":
        seams += [((f"front_{s}", "inseam"), (f"back_{s}", "inseam"), True), ((f"front_{s}", "outseam"), (f"back_{s}", "outseam"), True)]
    seams += [(("front_l", "rise"), ("front_r", "rise"), True), (("back_l", "rise"), ("back_r", "rise"), True)]
    info = dict(front=(fo, fi, fr, fwaist), back=(bo, bi, br, bwaist), ins=ins, waist=waist, zc=zc, hem=hem)
    return Pattern(panels, seams), info


def jeans_place(G, info, t: Tape, fit):
    """First guess in 3D: legs are tubes round the leg axis, above the crotch the tubes open into the hip ellipse."""
    zc, ins = info["zc"], info["ins"]; uv = G.uv; x = np.zeros((len(uv), 3))
    zs = np.linspace(0.06, zc - 0.03, 14); ax = t.leg_axis(zs)
    s_pat = (zc - 0.150) / ins                                      # squeeze the leg: it drops over the shoe and stacks there
    for p in G.names:
        m = G.sel(p); q = uv[m].copy(); left = p.endswith("_l"); front = p.startswith("front")
        if front != left:                                           # panels drawn mirrored: bring outseam back to -x
            q = q * (1, 1)
        flip = (front and not left) or (not front and left)
        if flip:
            q[:, 0] *= -1
        out, inn, rise, waistc = info["front" if front else "back"]
        y = q[:, 1]; yo = out[:, 1]; x0 = np.interp(y, yo, out[:, 0])
        yi = np.r_[inn[:, 1], ]; xi_leg = np.interp(y, yi, inn[:, 0]); ir = np.argsort(rise[:, 1]); xr = np.interp(y, rise[ir, 1], rise[ir, 0])
        x1 = np.where(y < inn[-1, 1], xi_leg, xr); fr = np.clip((q[:, 0] - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)
        sgn = 1.0 if left else -1.0; fb = -1.0 if front else 1.0
        z = np.where(y < 0, zc + y * s_pat - 0.004, zc + y * 0.97)
        cx = np.interp(z, ax[:, 2], ax[:, 0]); cy = np.interp(z, ax[:, 2], ax[:, 1])
        wtot = np.interp(y, yo, out[:, 0]); w_leg = (x1 - x0)
        low = 1 - smoothstep(0.17, 0.42, z); r = np.maximum(w_leg / math.pi, 0.05) * 1.02
        cy = cy * (1 - low) - 0.015 * low; rx, ry = r * (1 - 0.125 * low), r * (1 + 0.115 * low)                  # oval that clears tongue and heel
        a = math.pi * fr; leg = np.stack([cx + rx * np.cos(a), cy + fb * ry * np.sin(a), z], 1)
        # hips: quarter ellipse from the side (fr=0) to the centre line (fr=1)
        g = t.torso(np.clip(zc + 0.09, 0, 9)); hw = (g[:, 0].max() - g[:, 0].min()) / 2; cyh = -0.02
        hy = np.clip(y, 0, 0.25); hx_ = np.interp(hy, [0, 0.09, 0.2], [hw + 0.018, hw + 0.012, hw - 0.012]); d = np.interp(hy, [0, 0.09, 0.2], [0.128, 0.128, 0.118])
        th = fr * math.pi / 2; hip = np.stack([hx_ * np.cos(th) ** 0.9, cyh + fb * d * np.sin(th) ** 0.9, z], 1)
        b = smoothstep(-0.01, 0.075, y)[:, None]; pos = leg * (1 - b) + hip * b
        pos[:, 0] *= sgn; x[m] = pos
    return G.weld(x)


def waist_ring(info, t: Tape, fit, n, left_first=True):
    """Closed ring for the waistband pins, an offset body section tilted down at the front."""
    zc = info["zc"]; zf, zb = zc + fit["rise_f"], zc + fit["rise_b"]
    out = []
    for a in np.linspace(0, 2 * math.pi, 180, endpoint=False):
        out.append(a)
    p = t.torso((zf + zb) / 2)[:, :2]; h = p[ConvexHull(p).vertices]; c = h.mean(0); d = h - c; ang = np.arctan2(d[:, 1], d[:, 0]); o = np.argsort(ang); ang, r = ang[o], np.linalg.norm(d[o], axis=1)
    A = np.linspace(-math.pi, math.pi, 361)[:-1]; rr = np.interp(A, np.r_[ang - 2 * math.pi, ang, ang + 2 * math.pi], np.r_[r, r, r])
    ring = c + np.stack([np.cos(A), np.sin(A)], 1) * rr[:, None]; L = polyline_length(np.vstack([ring, ring[:1]])); k = info["waist"] / L
    ring = c + (ring - c) * k; y0, y1 = ring[:, 1].min(), ring[:, 1].max()
    z = zf + (zb - zf) * (ring[:, 1] - y0) / (y1 - y0); return np.column_stack([ring, z])


def pin_waist(G, ring):
    """Match the waist edge of the four panels to the ring by arc length, starting at the front centre seam."""
    fl, bl, br_, fr_ = (G.edge_sv(p, "waist") for p in ("front_l", "back_l", "back_r", "front_r"))
    def order(a, start):          # orient so that it starts at `start`
        return a if a[0] == start else a[::-1]
    cf = set(fl) & set(fr_); cf = cf.pop(); a = order(fl, cf); b = order(bl, a[-1]); c = order(br_, b[-1]); d = order(fr_, c[-1])
    loop = np.concatenate([a[:-1], b[:-1], c[:-1], d[:-1]])
    i0 = np.argmin(np.abs(ring[:, 0]) + (ring[:, 1] > 0) * 9); r = np.roll(ring, -i0, 0)
    if r[5, 0] < 0:
        r = np.roll(r[::-1], 1, 0)
    r = np.vstack([r, r[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; s /= s[-1]
    u = np.r_[0]; seg = [len(a) - 1, len(b) - 1, len(c) - 1, len(d) - 1]; tot = np.array([0.238, 0.262, 0.262, 0.238]); tt = []
    acc = 0
    for n, w in zip(seg, tot):
        tt.append(acc + w * np.arange(n) / n); acc += w
    tt = np.concatenate(tt); return loop, np.stack([np.interp(tt, s, r[:, k]) for k in range(3)], 1)


# ------------------------------------------------------------------------------------------------ draping
class Mover:
    """Body (and anything skinned to it) as moving colliders between the A-pose (t=0) and the ready stance (t=1)."""

    def __init__(self, rig0, G1, pose_at, v0, f, W, extra=(), region=None):
        ix = rig0.idx; f = np.asarray(f)
        if region is not None:                                   # keep the part of the body that matters and smooth it once
            v0, f, _, W = R.compact(v0, f[region[f].all(1)], W); S, f = R.subdiv(f, len(v0)); v0, W = S @ v0, S @ W
        self.pose_at, self.v0, self.W, self.tri = pose_at, v0, np.asarray(W), R.tri_of(f); W = self.W
        grp = lambda *n: W[:, [ix[k] for k in n]].sum(1)
        limb = {"leg_l": grp("thigh_l", "calf_l", "foot_l", "ball_l"), "leg_r": grp("thigh_r", "calf_r", "foot_r", "ball_r"),
                "arm_l": np.zeros(len(W)), "arm_r": np.zeros(len(W))}
        for s in "lr":
            limb[f"arm_{s}"] = W[:, [i for i, n in enumerate(rig0.names) if n.endswith("_" + s) and any(k in n for k in ("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb"))]].sum(1)
        core = 1 - sum(limb.values()); feet = grp("foot_l", "ball_l", "foot_r", "ball_r") > 0.55          # the shoes stand in for the feet
        self.masks = {"core": core > 0.25, **{k: (m > 0.35) & ~feet for k, m in limb.items()}}
        self.sub = {}
        for k, m in self.masks.items():
            t = self.tri[m[self.tri].all(1)]
            if len(t):
                self.sub[k] = (np.unique(t), t)
        self.extra = {name: (v, tri, w) for name, v, tri, w in extra}          # further skinned colliders in the A-pose

    def at(self, t):
        m = self.__dict__.setdefault("_memo", {})
        if t not in m:
            if len(m) > 2: m.pop(next(iter(m)))
            m[t] = R.skin(self.v0, self.W, self.pose_at(t))
        return m[t]

    def _surface(self, k, t):
        """Collider k at pose t, kept while the body stands still."""
        c = self.__dict__.setdefault("_surf", {})
        if (k, t) not in c:
            for q in [q for q in c if q[0] == k and len([1 for r in c if r[0] == k]) > 1]:
                del c[q]
            if k in self.sub:
                u, tr = self.sub[k]; v = self.at(t); m = -np.ones(len(v), int); m[u] = np.arange(len(u)); c[(k, t)] = Surface(v[u], m[tr], k=4)
            else:
                v, tr, w = self.extra[k]; c[(k, t)] = Surface(R.skin(v, w, self.pose_at(t)), tr, k=5)
        return c[(k, t)]

    def parts(self, t0, t1, names, clear, mu):
        out = []
        for k in names:
            S = self._surface(k, t0)
            if t1 == t0:
                vb = S.v
            elif k in self.sub:
                vb = self.at(t1)[self.sub[k][0]]
            else:
                v, _, w = self.extra[k]; vb = R.skin(v, w, self.pose_at(t1))
            out.append((S, vb, clear, mu))
        return out


def head_wind(speed, direction, seed=3, gust=0.35):
    """Light turbulent air stream; direction is where it blows to."""
    d = np.asarray(direction, float); d /= np.linalg.norm(d); rng = np.random.default_rng(seed); ph = rng.uniform(0, 6.28, 6); fr = rng.uniform(0.6, 1.5, 6)
    def f(x, t):
        s = 1 + gust * (np.sin(6.0 * x[:, 2] + 4 * x[:, 0] + ph[0] + 5 * fr[0] * t) * 0.6 + np.sin(13 * x[:, 0] - 9 * x[:, 2] + ph[1] + 8 * fr[1] * t) * 0.4)
        out = d[None] * (speed * s)[:, None]; out[:, 2] += 0.15 * speed * np.sin(8 * x[:, 0] + ph[2] + 6 * fr[2] * t); return out
    return f


class BodyPins:
    """Keeps an edge of cloth at its fitted place on the skin while the body moves."""

    def __init__(self, mover, pts, bone=None):
        S = Surface(mover.v0, mover.tri); self.t, self.b, _ = S.query(pts); self.m = mover; self.pts = pts
        self.w = np.einsum("nk,nkj->nj", self.b, mover.W[mover.tri[self.t]])
        if bone is not None:                                     # ride on one bone only
            self.w[:] = 0; self.w[:, bone] = 1

    def at(self, t):
        return R.skin(self.pts, self.w, self.m.pose_at(t))


def report(C, G, frame, verbose=False):
    st = C.strain(); sp = np.linalg.norm(C.v, axis=1); k = np.argsort(-sp)[:4]
    log(f"  {frame:3d} frames, strain mean {st.mean():.4f} p99 {np.percentile(st, 99):.3f}, speed p99 {np.percentile(sp, 99):.2f} max {sp.max():.2f} m/s at", *[np.round(C.x[i], 2).tolist() for i in k])


JEANS_FIT = {
    "rider_a": dict(rise_f=0.160, rise_b=0.195, rise_side=0.200, waist_ease=0.004, hip_ease=0.062, thigh_ease=0.070, hem=0.430, knee=0.440, inseam=0.835, rise_ease=0.095),
    "rider_b": dict(rise_f=0.178, rise_b=0.208, rise_side=0.210, waist_ease=0.004, hip_ease=0.055, thigh_ease=0.078, hem=0.420, knee=0.425, inseam=0.757, rise_ease=0.090, order=0.33),
}


def excursion(s):
    """Torso twist to the left with arms swinging, zero at s=0 and s=1."""
    a = math.sin(math.pi * s) ** 2; b = math.sin(2 * math.pi * s); rz = lambda d: R.rot("z", d); rx = lambda d: R.rot("x", d); ry = lambda d: R.rot("y", d)
    return {"pelvis": rx(5 * a), "spine_01": rz(8 * a) @ rx(11 * a), "spine_02": rz(9 * a) @ rx(11 * a) @ ry(4 * a), "spine_03": rz(9 * a) @ rx(9 * a) @ ry(5 * a), "neck_01": rx(-10 * a), "head": rx(-12 * a),
            "upperarm_l": ry(-14 * a) @ rx(6 * b), "upperarm_r": ry(20 * a) @ rx(-10 * b), "thigh_l": rx(-5 * a), "thigh_r": rx(-5 * a)}


def make_mover(who, z, extra=(), region=None):
    from rider import ground, ready_pose, PEOPLE
    names = list(z["names"]); rig0 = R.Rig(names, z["parent"], z["M0"], z["length"]); d = dict(body=z["v0"], W=z["W"]); sole = PEOPLE[who]["sole"]
    Gend = z["G"]; memo = {}
    def pose_at(s):
        s = float(round(s, 6))
        if s not in memo:
            if len(memo) > 6: memo.clear()
            memo[s] = Gend if s >= 1 else ground(d, rig0, rig0.fk(ready_pose(s) if s > 0 else {}), sole)
        return memo[s]
    if who != "rider_a":              # rider_b ends in rider_a's rest rotations: blend rotations bone by bone
        from scipy.spatial.transform import Rotation as Rt
        def pose_at(s, G1=Gend):
            s = float(round(s, 6))
            if s not in memo:
                if len(memo) > 6: memo.clear()
                if s >= 1: memo[s] = G1
                else:
                    q = Rt.from_matrix(G1[:, :3, :3]).as_rotvec() * s; M = np.array(rig0.M); M[:, :3, :3] = Rt.from_rotvec(q).as_matrix() @ rig0.M[:, :3, :3]
                    tgt = R.Rig(names, rig0.parent, M, rig0.length); memo[s] = ground(d, rig0, rig0.match_rotations(tgt), sole)
            return memo[s]
    rig1 = R.Rig(names, z["parent"], z["M"], z["length"]); base = pose_at; memo2 = {}
    def with_moves(s):                                           # 1..2: a look over the shoulder and back, which leaves lifelike creases
        if s <= 1:
            return base(s)
        s = float(round(s, 6))
        if s not in memo2:
            if len(memo2) > 6: memo2.clear()
            memo2[s] = np.einsum("nij,njk->nik", rig1.fk(excursion(s - 1)), Gend)
        return memo2[s]
    return Mover(rig0, Gend, with_moves, z["v0"], z["f"], z["W"], extra, region), rig0


def shoe_parts(z):
    """Shoe shells for both feet in the A-pose, rigid to the foot bones."""
    import rider_gear as Gr
    ix = {n: i for i, n in enumerate(z["names"])}; out = []; soup = []; e = R.edges_of(z["f"]); v = z["v"]
    for s in "lr":
        foot = Gr.fit_foot(v, z["W"], ix, s); m = z["W"][:, [ix[f"calf_{s}"], ix[f"foot_{s}"]]].sum(1) > 0.6; rings = []
        for h in (0.128, 0.150, 0.175, 0.200):
            a, b = v[e[:, 0]], v[e[:, 1]]; q = ((a[:, 2] - h) * (b[:, 2] - h) < 0) & m[e[:, 0]] & m[e[:, 1]]; p = a[q] + (b[q] - a[q]) * ((h - a[q, 2]) / (b[q, 2] - a[q, 2]))[:, None]
            lo, hi = p.min(0), p.max(0); rings.append((h, (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2 - 0.001))
        V, T = Gr.shoe_collider(foot, s, rings); w = np.zeros((len(V), len(ix))); w[:, ix[f"foot_{s}"]] = 1; hi_ = V[:, 2] > 0.14; w[hi_, ix[f"foot_{s}"]] = 0.0; w[hi_, ix[f"calf_{s}"]] = 1.0
        out.append((f"shoe_{s}", R.unskin(V, w, z["G"]), T, w)); soup.append((V, T))
    return out, soup


def drape_jeans(who, h=0.0075, coarse=0.0110):
    """Folds are found on a coarse cloth, which bends like heavy denim; the fine cloth then only adds the small creases."""
    z, G, info, C, soup = _drape_jeans(who, coarse); return _drape_jeans(who, h, start=(G, C.x))


def _drape_jeans(who, h, snapshot=None, start=None):
    z = R.load_npz(f"{who}_body.npz"); names = list(z["names"]); extra, soup = shoe_parts(z); mv, rig0 = make_mover(who, z, extra, region=z["v0"][:, 2] < Tape(z["v0"], z["f"], z["W"], names).crotch + 0.33)
    t = Tape(z["v0"], z["f"], z["W"], names); fit = JEANS_FIT[who]; pat, info = jeans_pattern(t, fit)
    G = pat.sample(h); x = jeans_place(G, info, t, fit); ring = waist_ring(info, t, fit, 0); loop, pp = pin_waist(G, ring)
    shift = mv.pose_at(0)[0][:3, 3]; pins = BodyPins(mv, pp, bone=rig0.idx["pelvis"])
    grip = np.where(pp[:, 1] > -0.045, 0.35, 0.0)                                   # held at the back and sides, the front lies on the belly
    x = x + shift
    uv = G.weld(G.uv); hem = uv[:, 1] < -info["ins"] + 0.028; seam_v = np.zeros(G.ns, bool)
    for a, b, _ in pat.seams:
        seam_v[G.edge_sv(*a)] = True
    waist_v = np.zeros(G.ns, bool)
    for p in G.names:
        waist_v[G.edge_sv(p, "waist")] = True
    top = R.smooth(waist_v.astype(float), R.edges_of(G.T), int(round(0.03 / h)), 1.0) > 0.02
    def bend_scale(B):
        s = np.ones(len(B)); s *= np.where(seam_v[B[:, 0]] & seam_v[B[:, 1]], 7.0, 1.0); s *= np.where(hem[B].any(1), 4.0, 1.0); return s * np.where(top[B].any(1), 6.0, 1.0)
    C = Cloth(G, x, density=0.42, bend=9.0e-5, stretch=3000, shear=450, bend_scale=bend_scale, mass_scale=np.where(hem[G.T].any(1), 2.6, 1.0))
    log("jeans", G.ns, "vertices", len(C.E), "springs"); C.keep_order(G.names, -info["ins"] - 0.02, -info["ins"] + fit.get("order", 0.20), [(0.024, 0.001), (0.050, 0.014)])
    sm = lambda a: a * a * (3 - 2 * a); wind = head_wind(2.2, (-0.35, 1, 0)); frame = 0
    below = smoothstep(0.0, -0.06, uv[:, 1]); s_ini = (t.crotch - 0.150) / info["ins"]
    #         frames  pose from,to  clearance from,to   damping  self-collision  substeps  leg length from,to  shoe friction
    phases = [(22, 0, 0, -0.012, 0.0035, 6.0, False, 14, s_ini, s_ini, 0.05), (50, 0, 1, 0.0035, 0.0035, 2.0, True, 16, s_ini, s_ini + 0.02, 0.05),
              (56, 1, 1, 0.0035, 0.0035, 2.5, True, 18, s_ini + 0.02, 1, 0.12), (26, 1, 1, 0.0035, 0.0035, 2.0, True, 18, 1, 1, 0.4), (24, 1, 1, 0.0035, 0.0035, 9.0, True, 22, 1, 1, 0.5)]
    if start is not None:
        G0, x0 = start; t0, b0 = G0.locate(G.uv, G.pan); C.x[:] = G.weld(G0.sample_attr(x0[G0.sv], t0, b0)); frame = 200; C.pin1 = pins.at(1.0)
        phases = [(16, 1, 1, 0.0035, 0.0035, 4.0, True, 18, 1, 1, 0.4), (22, 1, 1, 0.0035, 0.0035, 9.0, True, 22, 1, 1, 0.5)]
    for n, s0, s1, c0, c1, damp, selfc, nsub, l0, l1, mus in phases:
        for k in range(n):
            C.lengthwise(1 + below * (l0 + (l1 - l0) * (k + 1) / n - 1))
            ta, tb = s0 + (s1 - s0) * sm(k / n), s0 + (s1 - s0) * sm((k + 1) / n); C.set_pins(loop, pins.at(tb), grip if frame > 20 else 0.35)
            if frame == 0: C.pin0 = C.pin1.copy()
            prt = mv.parts(ta, tb, ["core", "leg_l", "leg_r"], c0 + (c1 - c0) * (k + 1) / n, 0.30) + mv.parts(ta, tb, ["shoe_l", "shoe_r"], 0.0025, mus)
            C.step(prt, nsub=nsub, damp=damp, dself=min(0.0055, h * 0.74) if selfc else 0.0, floor=0.002, wind=(lambda q, f=frame: wind(q, f / 60)))
            if snapshot and (frame in snapshot):
                np.savez(R.cache(f"snap_{frame:03d}.npz"), x=C.x, T=G.T, body=mv.at(tb), f=mv.tri, sh=[mv.parts(tb, tb, [q], 0, 0)[0][0].v for q in ("shoe_l", "shoe_r")], ts=[mv.extra[q][1] for q in ("shoe_l", "shoe_r")])
            frame += 1
        report(C, G, frame)
    return z, G, info, C, soup


# ------------------------------------------------------------------------------------------------ T-shirt
SHIRT_FIT = {
    # half chest, length from the high shoulder point, half shoulder width, shoulder drop, armhole depth, half sleeve at the biceps, half sleeve opening, sleeve length
    "rider_a": dict(chest=0.292, length=0.655, shoulder=0.258, drop=0.050, armhole=0.262, biceps=0.222, opening=0.196, sleeve=0.215, cap=0.080, neck=0.094, front=0.098, back=0.030, rib=0.021, rib_len=0.90),
    "rider_b": dict(chest=0.274, length=0.606, shoulder=0.232, drop=0.047, armhole=0.243, biceps=0.203, opening=0.182, sleeve=0.198, cap=0.074, neck=0.089, front=0.092, back=0.028, rib=0.020, rib_len=0.90),
}


def shirt_pattern(fit):
    """Boxy heavyweight tee: front, back, two sleeves with a low cap, ribbed collar. y = 0 at the high shoulder point."""
    F = fit; nk, sh, dr, ch, ah, L = F["neck"], F["shoulder"], F["drop"], F["chest"], F["armhole"], F["length"]
    tip = np.array([sh, -dr]); pit = np.array([ch, -ah]); hps = np.array([nk, 0.0]); hemx = ch - 0.002
    hole_f = bezier(tip, (sh - 0.022, -dr - 0.080), (sh - 0.012, -ah + 0.030), pit); hole_b = bezier(tip, (sh - 0.012, -dr - 0.080), (sh - 0.004, -ah + 0.036), pit)
    neck_f = bezier(hps, (nk - 0.002, -F["front"] * 0.62), (nk * 0.60, -F["front"]), (0, -F["front"])); neck_b = bezier(hps, (nk - 0.008, -F["back"] * 0.80), (nk * 0.52, -F["back"]), (0, -F["back"]))
    shoulder = np.array([hps, tip]); side = bezier(pit, (ch - 0.004, -0.42), (hemx, -0.55), (hemx, -L)); hem = np.array([(-hemx, -L), (hemx, -L)])
    m = np.array([-1.0, 1.0])
    def body(hole, neck):
        # counter-clockwise seen with +x to the right: hem, side(+x) up, armhole up, shoulder in, neck across, shoulder out, armhole down, side down
        return [("hem", hem), ("side_p", side[::-1]), ("hole_p", hole[::-1]), ("shoulder_p", shoulder[::-1]), ("neck", np.vstack([neck, (neck * m)[::-1][1:]])),
                ("shoulder_n", shoulder * m), ("hole_n", hole * m), ("side_n", side * m)]
    lf, lb = polyline_length(hole_f), polyline_length(hole_b)
    def sleeve(cap):
        b, o = F["biceps"], F["opening"]; top = np.array([0.0, 0.0]); under = np.array([b, -cap])
        c = bezier(top, (b * 0.36, 0.004), (b * 0.52, -cap * 0.93), under); return c, under
    lo, hi = 0.02, 0.17                                                  # cap height that makes cap and armhole equally long
    for _ in range(40):
        k = (lo + hi) / 2; c, under = sleeve(k); lo, hi = (k, hi) if polyline_length(c) < (lf + lb) / 2 else (lo, k)
    capx = k; o = F["opening"]; cuff = np.array([(-o, -F["sleeve"]), (o, -F["sleeve"])]); us = np.array([under, (o, -F["sleeve"])])
    log(f"shirt cut: chest {4 * ch:.3f}, armhole {lf:.3f}/{lb:.3f}, cap height {capx:.3f}, underarm seam {polyline_length(us):.3f}")
    slv = [("cuff", cuff), ("under_p", us[::-1]), ("cap_p", c[::-1]), ("cap_n", c * m), ("under_n", us * m)]
    Ln = polyline_length(neck_f) * 2 + polyline_length(neck_b) * 2; r = F["rib"]; a = polyline_length(neck_b)
    # collar strip: x runs round the neck from the wearer's left shoulder seam over the back to the front and round again
    x1, x2 = 2 * a, Ln
    rib = [("back", np.array([(0, 0), (x1, 0)])), ("front", np.array([(x1, 0), (x2, 0)])), ("end_b", np.array([(x2, 0), (x2, r)])), ("top", np.array([(x2, r), (0, r)])), ("end_a", np.array([(0, r), (0, 0)]))]
    panels = {"front": body(hole_f, neck_f), "back": body(hole_b, neck_b), "sleeve_l": list(slv), "sleeve_r": list(slv), "rib": rib}
    # front is drawn as seen from inside the shirt (+x = wearer's left), back likewise (+x = wearer's left)
    seams = [(("front", "side_p"), ("back", "side_p"), False), (("front", "side_n"), ("back", "side_n"), False),
             (("front", "shoulder_p"), ("back", "shoulder_p"), False), (("front", "shoulder_n"), ("back", "shoulder_n"), False),
             (("sleeve_l", "under_p"), ("sleeve_l", "under_n"), True), (("sleeve_r", "under_p"), ("sleeve_r", "under_n"), True),
             (("front", "hole_p"), ("sleeve_l", "cap_p"), False), (("back", "hole_p"), ("sleeve_l", "cap_n"), True),
             (("front", "hole_n"), ("sleeve_r", "cap_n"), False), (("back", "hole_n"), ("sleeve_r", "cap_p"), True),
             (("rib", "back"), ("back", "neck"), False), (("rib", "front"), ("front", "neck"), True), (("rib", "end_a"), ("rib", "end_b"), True)]
    return Pattern(panels, seams), dict(F, cap=capx, neck_len=Ln, x1=x1)


def shirt_place(G, info, t: Tape, rig0):
    """The flat shirt laid over the A-pose body and puffed open; sleeves are tubes round the upper arms."""
    F = info; uv = G.uv; x = np.zeros((len(uv), 3)); top = rig0.head("upperarm_l"); el = rig0.head("lowerarm_l")
    zs = np.linspace(1.42, 1.60, 40) * (rig0.head("head")[2] / 1.647); neckz = rig0.head("neck_01")[2]; z_hps = neckz + 0.040
    d = (el - top) / np.linalg.norm(el - top); up = np.array([0, 0, 1.0]); n1 = up - d * (up @ d); n1 /= np.linalg.norm(n1); n2 = np.cross(d, n1); n2 = n2 if n2[1] < 0 else -n2       # n2 points to the front
    yc = lambda z: np.interp(z, [0.7, 1.0, 1.2, 1.4, 1.5, 1.6], [-0.025, -0.02, -0.032, -0.022, -0.026, -0.045])
    tip = np.array([F["shoulder"], yc(1.45), z_hps - F["drop"]])
    for p in ("front", "back"):
        m = G.sel(p); q = uv[m]; z = z_hps + q[:, 1]; w = np.interp(-q[:, 1], [0, F["drop"], F["armhole"], 0.45, F["length"]], [F["shoulder"], F["shoulder"], F["chest"], F["chest"], F["chest"]])
        dep = np.interp(z, [0.75, 0.95, 1.15, 1.32, 1.42, 1.50, 1.60], [0.150, 0.148, 0.136, 0.150, 0.140, 0.105, 0.075]); shz = -np.abs(q[:, 0]) * F["drop"] / F["shoulder"]
        fall = np.clip((np.where(np.abs(q[:, 0]) < F["neck"], 0.0, shz + F["neck"] * F["drop"] / F["shoulder"]) - q[:, 1]) / 0.10, 0, 1) ** 0.6
        y = dep * np.sqrt(np.clip(1 - (np.abs(q[:, 0]) / (w + 0.004)) ** 2.4, 0, 1)) * fall; x[m] = np.stack([q[:, 0], yc(z) + (-y if p == "front" else y), z], 1)
    for s, sg in (("sleeve_l", 1.0), ("sleeve_r", -1.0)):
        m = G.sel(s); q = uv[m]; half = np.interp(-q[:, 1], [0, F["cap"], F["sleeve"]], [F["biceps"], F["biceps"], F["opening"]]); a = math.pi * np.clip(q[:, 0] / half, -1, 1); r = half / math.pi * 1.05
        a = a * 1.0; c0 = top + d * 0.045 + n1 * -0.004; c = c0 + d[None] * (-q[:, 1])[:, None]
        # +x half of the left sleeve goes to the front (cap_p meets the front armhole); the right sleeve is the mirror image
        pt = c + r[:, None] * (np.cos(a)[:, None] * n1 + np.sin(a)[:, None] * n2 * (1.0 if sg > 0 else -1.0)); pt[:, 0] *= sg; x[m] = pt
    nb_, nf = G.eidx[("back", "neck")], G.eidx[("front", "neck")]; m = G.sel("rib"); q = uv[m]
    # neckline loop from the back panel (+x to -x) and the front panel (-x to +x)
    loop = np.vstack([x[nb_], x[nf][::-1][1:]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([uv[nb_], uv[nf][::-1][1:] + (0, 0)]), axis=0), axis=1))]
    lu = np.r_[np.linspace(0, F["x1"], len(nb_)), np.linspace(F["x1"], F["neck_len"], len(nf))[1:]]; P = np.stack([np.interp(q[:, 0], lu, loop[:, k]) for k in range(3)], 1)
    ctr = np.array([0, yc(1.5) - 0.01, 0]); inw = ctr - P; inw[:, 2] = 0; inw /= np.maximum(np.linalg.norm(inw, axis=1, keepdims=True), 1e-6); x[m] = P + q[:, 1:2] * (inw * 0.55 + np.array([0, 0, 0.83]))
    return G.weld(x)


def jeans_collider(who, z, S_body, keep=-0.30):
    """Upper part of the draped jeans as a skinned collider for the shirt."""
    j = R.load_npz(f"{who}_jeans.npz"); T = j["T"][:, ::-1]; y = np.zeros(len(j["x"])); y[j["sv"]] = j["uv"][:, 1]
    x, T, u = R.compact(j["x"], T[(y[T] > keep).all(1)]); x = R.smooth(x, R.edges_of(T), 3, 0.5); t, b, _ = S_body.query(x); w = S_body.interp(z["W"], t, b)
    return "jeans", R.unskin(x, w, z["G"]), T, w


SHIRT_OUT = {"front": 1, "back": -1, "sleeve_l": -1, "sleeve_r": -1, "rib": 1}           # which way the flat panels face on the body


def drape_shirt(who, h=0.0075, snapshot=None, wind_speed=1.5, name="shirt"):
    z = R.load_npz(f"{who}_body.npz"); names = list(z["names"]); ix = {n: i for i, n in enumerate(names)}; W = z["W"]; v0 = z["v0"]
    far = W[:, [i for i, n in enumerate(names) if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb", "calf", "foot", "ball"))]].sum(1)
    top = R.Rig(names, z["parent"], z["M0"], z["length"]).head("head")[2] + 0.05; region = (far < 0.5) & (v0[:, 2] < top)
    Sb = Surface(z["v"], z["f"]); mv, rig0 = make_mover(who, z, [jeans_collider(who, z, Sb)], region=region)
    t = Tape(v0, z["f"], W, names); pat, info = shirt_pattern(SHIRT_FIT[who]); G = pat.sample(h); x = shirt_place(G, info, t, rig0) + mv.pose_at(0)[0][:3, 3]
    for p, s in SHIRT_OUT.items():                                 # wind and normals need one winding for the whole shirt
        if s < 0:
            m = G.pan[G.tri[:, 0]] == G.names.index(p); G.tri[m] = G.tri[m][:, ::-1]
    G.T = G.sv[G.tri]; uv = G.uv
    seam_v = np.zeros(G.ns, bool)
    for a, b, _ in pat.seams:
        seam_v[G.edge_sv(*a)] = True
    hem = np.zeros(G.ns, bool)
    hem[G.sv[(G.sel("front") | G.sel("back")) & (uv[:, 1] < -info["length"] + 0.022)]] = True; hem[G.sv[(G.sel("sleeve_l") | G.sel("sleeve_r")) & (uv[:, 1] < -info["sleeve"] + 0.020)]] = True
    rib = np.zeros(G.ns); m = G.sel("rib"); rib[G.sv[m]] = 0.35 + 0.65 * uv[m, 1] / info["rib"]
    def bend_scale(B):
        s = np.where(seam_v[B[:, 0]] & seam_v[B[:, 1]], 5.0, 1.0); s = s * np.where(hem[B].any(1), 3.5, 1.0); return s * np.where((rib[B] > 0).all(1), 9.0, 1.0)
    C = Cloth(G, x, density=0.25, bend=1.3e-5, stretch=750, shear=150, bend_scale=bend_scale, edge_scale=lambda u, L0: 1 - (1 - info["rib_len"]) * np.minimum(rib[u[:, 0]], rib[u[:, 1]]),
              mass_scale=np.where(hem[G.T].any(1), 1.8, 1.0))
    C.keep_order(["front", "back"], -info["length"] - 0.02, -info["length"] + 0.09, [(0.022, 0.002), (0.044, 0.010)])
    log("shirt", G.ns, "vertices", len(C.E), "springs"); st = C.strain(); log("start strain", np.percentile(st, [1, 50, 99]).round(3))
    sm = lambda a: a * a * (3 - 2 * a); wind = head_wind(wind_speed, (-0.45, 1, 0.0), seed=5, gust=0.55); frame = 0; body = ["core", "arm_l", "arm_r", "leg_l", "leg_r"]; body = [b for b in body if b in mv.sub]
    #         frames pose from,to clearance from,to  damping self-coll substeps wind jeans-clearance from,to
    phases = [(24, 0, 0, -0.018, 0.0030, 7.0, False, 14, 0.0, -0.018, 0.0020), (52, 0, 1, 0.0030, 0.0030, 2.0, True, 16, 0.4, 0.0020, 0.0020),
              (80, 1, 2, 0.0030, 0.0030, 1.5, True, 16, 0.5, 0.0020, 0.0020), (30, 1, 1, 0.0030, 0.0030, 2.5, True, 18, 1.0, 0.0020, 0.0020), (26, 1, 1, 0.0030, 0.0030, 9.0, True, 20, 1.0, 0.0020, 0.0020)]
    # slack that gathers when the wearer straightens up: small of the back, sleeves, belly
    slack = np.zeros(len(uv)); yy = uv[:, 1]
    for p in ("front", "back"):
        m = G.sel(p); mid = smoothstep(-0.16, -0.40, yy[m]) * (1 - smoothstep(-info["length"] + 0.13, -info["length"] + 0.03, yy[m])); side = np.abs(uv[m, 0]) / info["chest"]
        slack[m] = (0.030 + 0.105 * mid * (0.75 + 0.25 * np.cos(3.0 * uv[m, 0] / info["chest"] + 0.6))) if p == "back" else 0.02 + 0.045 * mid
    for p in ("sleeve_l", "sleeve_r"):
        slack[G.sel(p)] = 0.05
    slack = G.weld(slack); grown = 0
    for n, s0, s1, c0, c1, damp, selfc, nsub, wk, j0, j1 in phases:
        for k in range(n):
            if frame > 108 and grown < 1:
                grown = min(1.0, grown + 1 / 55); C.lengthwise(1 + slack * grown)
            ta, tb = s0 + (s1 - s0) * sm(k / n), s0 + (s1 - s0) * sm((k + 1) / n); a = (k + 1) / n
            prt = mv.parts(ta, tb, body, c0 + (c1 - c0) * a, 0.5) + mv.parts(ta, tb, ["jeans"], j0 + (j1 - j0) * a, 1.1 if s1 > 1 or frame > 100 else 0.5)
            C.step(prt, nsub=nsub, damp=damp, dself=min(0.0050, h * 0.70) if selfc else 0.0, it_e=2, wind=(lambda q, f=frame, wk=wk: wk * wind(q, f / 60)))
            if snapshot and frame in snapshot:
                np.savez(R.cache(f"snap_{frame:03d}.npz"), x=C.x, T=G.T, body=mv.at(tb), f=mv.tri, sh=[mv.parts(tb, tb, ["jeans"], 0, 0)[0][0].v] * 2, ts=[mv.extra["jeans"][1]] * 2)
            frame += 1
        report(C, G, frame)
    return z, G, info, C
