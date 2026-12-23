"""One-piece suits made from the body surface itself: Vance's racing leathers (pushed out, padded, creased) and Nova's flight overall
(the same shell cut wider and longer, then left to hang by the cloth solver).

Topology and skin weights come straight from the MakeHuman body, so a garment vertex always knows its own piece of skin: nothing
can pick up weights of the other leg or of an arm that hangs beside the hip.  Panels, seams and pads are scalar fields on the
vertices in metres; textures read them per texel."""
from __future__ import annotations
import math
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import rider_ef_people
import rider_lib as R, rider_skin as Sk, rider_cd_skin as Cs
from rider_lib import log, Surface

unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)
rows = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ measures of the body in the A-pose
class Frame:
    """Coordinates of A-pose points: along and round the limbs, round the trunk.  Left and right are folded together."""

    def __init__(self, P):
        h = lambda n: P.head0(n); self.P = P; self.A, self.E, self.w = h("upperarm_l"), h("lowerarm_l"), h("hand_l"); self.H, self.K, self.F = h("thigh_l"), h("calf_l"), h("foot_l"); self.neck, self.pel, self.s3 = h("neck_01"), h("pelvis"), h("spine_03")
        self.u1, self.u2 = unit(self.E - self.A), unit(self.w - self.E); self.v1, self.v2 = unit(self.K - self.H), unit(self.F - self.K); self.inner = unit(unit(self.A - self.E) + unit(self.w - self.E)); g = P.group("thigh", "calf", "arm", "hand", "head", "foot", "ball", "index", "middle", "ring", "pinky", "thumb") < 0.35; v = P.v0[g]
        zs = np.linspace(v[:, 2].min(), v[:, 2].max(), 40); self.zs = zs; self.yc = np.array([(v[abs(v[:, 2] - z) < 0.03][:, 1].min() + v[abs(v[:, 2] - z) < 0.03][:, 1].max()) / 2 for z in zs]); self.waist = (h("spine_01")[2] + h("spine_02")[2]) / 2 - 0.02

    def coords(self, p):
        """dict: s side, arm (metres from the elbow, + to the hand), bend (1 at the crook of the elbow, -1 at its point), leg (metres from the knee,
        + to the foot), shin (1 in front of the leg), out (1 outside of the leg), phi round the trunk (0 front, pi back)."""
        s = np.where(p[:, 0] >= 0, 1.0, -1.0); q = p * (np.stack([s, np.ones(len(p)), np.ones(len(p))], 1))
        def limb(o, a, b, ref):
            d = q - o; ta, tb = d @ a, d @ b; m = unit(b - a) if np.linalg.norm(b - a) > 1e-6 else b; low = d @ unit(a + b) > 0; t = np.where(low, tb, ta); ax = np.where(low[:, None], b, a); r = rows(d - ax * (d * ax).sum(1, keepdims=True)); rf = rows(ref - ax * (ax @ ref)[:, None]); sd = np.cross(ax, rf); return t, (r * rf).sum(1), (r * sd).sum(1), np.linalg.norm(d - ax * (d * ax).sum(1, keepdims=True), axis=1)
        t, c, si, r = limb(self.E, self.u1, self.u2, self.inner); k, f, o, rl = limb(self.K, self.v1, self.v2, np.array([0, -1.0, 0])); yc = np.interp(p[:, 2], self.zs, self.yc)
        return dict(s=s, arm=t, bend=c, armo=si, armr=r, leg=k, shin=f, out=-o, legr=rl, phi=np.arctan2(p[:, 0], -(p[:, 1] - yc)), x=p[:, 0], ax=np.abs(p[:, 0]), y=p[:, 1] - yc, z=p[:, 2])


# ------------------------------------------------------------------------------------------------ cut
CUT = {
    # neck: height above the neck joint and tilt; sleeve and leg ends in metres (sleeve: from the wrist back, leg: height above the ankle joint)
    "rider_e": dict(neck=(0.036, 0.42), sleeve=0.030, leg=0.000, waist=0.0), "rider_f": dict(neck=(0.030, 0.55), sleeve=0.150, leg=0.112, waist=0.0)}


def thickness(who, F):
    """Metres between skin and cloth at A-pose points: leather, padding, the hump; or the ease of the overall."""
    def leathers(p):
        c = F.coords(p); armpart = (c["ax"] > F.A[0] - 0.01) & (p[:, 2] > F.w[2] - 0.05); t = np.full(len(p), 0.0052)
        blob = lambda q, r, m=1.0: np.exp(-(((np.abs(p) * (1, 0, 0) + p * (0, 1, 1)) - q) ** 2).sum(1) / r ** 2) * m
        t += blob(F.A + np.array([0.035, 0.000, 0.028]), 0.055, 0.0085) + blob(F.E - F.inner * 0.040 + F.u2 * 0.015, 0.045, 0.0075) + blob(F.K + np.array([0.004, -0.050, -0.012]), 0.062, 0.0085)     # shoulder cup, elbow, knee
        t += blob(F.H + np.array([0.065, 0.0, 0.010]), 0.055, 0.0060) + np.where(~armpart & (np.abs(p[:, 0]) < 0.2), 0.0035 * ss(0.4, 0.9, np.cos(c["phi"])) * ss(F.s3[2] - 0.05, F.s3[2] + 0.05, p[:, 2]) * ss(F.neck[2] - 0.02, F.neck[2] - 0.10, p[:, 2]), 0)        # hip, chest
        z0, z1 = F.s3[2] - 0.030, F.neck[2] - 0.050; h = (p[:, 2] - z0) / (z1 - z0); prof = np.interp(h, [-0.15, 0.10, 0.40, 0.68, 0.88, 1.04], [0, 0.20, 0.72, 1.0, 0.62, 0.0]); t += np.where((np.abs(p[:, 0]) < 0.14) & (c["y"] > 0.0), 0.056 * prof * ss(0.080, 0.040, np.abs(p[:, 0])), 0)          # the aero hump
        return t + 0.0035 * ss(F.neck[2] - 0.02, F.neck[2] + 0.03, p[:, 2]) * (np.abs(p[:, 0]) < 0.1)
    def overall(p):
        c = F.coords(p); arm = ss(F.A[0] - 0.03, F.A[0] + 0.04, c["ax"]) * (p[:, 2] > F.w[2] - 0.05); leg = ss(F.H[2] + 0.02, F.H[2] - 0.10, p[:, 2]) * (1 - arm); up, z = 1 - arm - leg, p[:, 2]
        tr = np.interp(z, [F.H[2] - 0.05, F.H[2] + 0.06, F.waist - 0.03, F.waist, F.waist + 0.05, F.waist + 0.14, F.neck[2] - 0.06, F.neck[2] - 0.02, F.neck[2] + 0.03], [0.022, 0.022, 0.012, 0.007, 0.017, 0.022, 0.011, 0.011, 0.012]) + 0.010 * ss(F.waist, F.waist + 0.10, z) * ss(-0.2, 0.8, -np.cos(c["phi"])) * ss(F.neck[2] - 0.05, F.neck[2] - 0.2, z)
        ar = np.interp(c["arm"], [-0.26, -0.18, -0.05, 0.04, 0.08], [0.012, 0.020, 0.021, 0.018, 0.013]); lg = np.interp(-c["leg"], [-0.33, -0.29, -0.20, 0.0, 0.2, 0.36], [0.006, 0.020, 0.030, 0.026, 0.026, 0.022]); seat = 0.012 * np.exp(-((z - F.H[2] + 0.01) / 0.085) ** 2) * ss(0.1, 0.8, -np.cos(c["phi"])) * (1 - arm); return up * tr + arm * ar + leg * lg + seat
    return leathers if who == "rider_e" else overall


class Suit:
    """High-resolution garment: A-pose reference `p`, rest pose `x`, weights, uv charts, fields."""

    def __init__(self, who, levels=2):
        P = Sk.Person(who); self.who, self.P = who, P; F = self.F = Frame(P); C = CUT[who]; hand = P.group("hand", "index", "middle", "ring", "pinky", "thumb"); arm, foot, head = P.group("arm"), P.group("foot", "ball"), P.group("head", "neck"); mir = np.array([-1.0, 1, 1])
        o = F.neck + (0, 0.030, C["neck"][0]); n = unit([0, -C["neck"][1], 1.0]); planes = [(o, n, (np.abs(P.v0[:, 0]) < 0.13) & (P.v0[:, 2] > F.neck[2] - 0.10) & (arm < 0.3))]
        for s, m in ((1, np.ones(3)), (-1, mir)):
            sd = P.v0[:, 0] * s > 0; planes += [((F.w - F.u2 * C["sleeve"]) * m, F.u2 * m, sd & (arm + hand > 0.6)), ((F.F - F.v2 * C["leg"]) * m, F.v2 * m, sd & (P.group("calf") + foot > 0.6))]
        isl = Sk.uv_islands(P.ft, len(P.vt)); U = P.vt[P.ft].mean(1); body = np.zeros(len(P.v0), bool); body[P.f[isl == isl[np.argmin(((U - (.38, .56)) ** 2).sum(1))]].ravel()] = True; th = thickness(who, F); region = body & (P.group("head") < 0.9) & (hand < 0.98) & (P.group("ball") < 0.5)
        S = Cs.Shell(P, region, planes, th, soft=9 if who == "rider_e" else 7, wsoft=3); self.shell = S; v, f, W = S.v.copy(), S.f, S.W; e = R.edges_of(f)
        ln = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); mean = np.zeros(len(v)); np.add.at(mean, e[:, 0], ln); np.add.at(mean, e[:, 1], ln); mean /= np.bincount(e.ravel(), minlength=len(v)); chest = (np.abs(v[:, 0]) < 0.20) & (np.abs(v[:, 0]) > 0.035) & (v[:, 2] > F.waist + 0.06) & (v[:, 2] < F.neck[2] - 0.10) & (v[:, 1] < np.interp(v[:, 2], F.zs, F.yc) - 0.070)
        for sd in (1, -1):                                         # the dense rings there are spread to an even mesh, then ironed flat
            k = np.where(chest & (v[:, 0] * sd > 0))[0]; o = v[k[np.argsort(mean[k])[:8]]].mean(0); r = np.linalg.norm(v - o, axis=1); m = ss(0.050, 0.040, r); ed = e[(m[e] > 0).any(1)]
            for it in range(500):
                q = v[ed[:, 1]] - v[ed[:, 0]]; l = np.maximum(np.linalg.norm(q, axis=1), 1e-6); g = 0.16 * np.clip(0.0085 - l, 0, None) / l; mv = np.zeros_like(v); np.add.at(mv, ed[:, 0], -q * g[:, None]); np.add.at(mv, ed[:, 1], q * g[:, None]); mv[:, 1] = 0; v = v + mv * m[:, None]
                if it % 10 == 9: y = R.smooth(v, e, 3, 0.6, mask=m); v[:, 1] = y[:, 1]
        cp, nn, d = Surface(P.v0, P.f).signed(v); v = v + nn * (np.clip(0.0042 - d, 0, 0.02) * chest)[:, None]; c = F.coords(v)          # no nipples in the cloth
        # pieces of cloth: shirt above the waist, trousers below; front and back halves of trunk, sleeves, legs
        fc = v[f].mean(1); cf = F.coords(fc); Wf = W[f].mean(1); ix = P.ix; aw = lambda *k: Wf[:, [i for i, q in enumerate(P.names) if any(b in q for b in k)]].sum(1); isarm = aw("arm", "hand") > 0.5; zw = F.waist + 0.010 * np.cos(cf["phi"]) * -1; upper = (fc[:, 2] > zw) | isarm
        ny = R.face_normals(v, R.tri_of(f))[:len(f)]; ny = rows(ny)
        adj = _face_adj(f); leg = ~upper & (fc[:, 2] < F.H[2] - 0.075); back = np.where(isarm, ny[:, 1] > 0, np.where(leg, ((fc - 0) * (0, 1, 0)).sum(1) > np.interp(-cf["leg"], [-0.5, 0, 0.5], [F.F[1], F.K[1], F.H[1]]) + 0.004, cf["y"] > 0.004)).astype(float)
        for _ in range(6): back = 0.5 * back + 0.5 * (adj @ back)
        back = back > 0.5; sg = (fc[:, 0] < 0).astype(int); chart = np.where(isarm, 2 + 2 * sg + back, np.where(upper, 0 + back, np.where(leg | True, 6 + back, 0)))
        # legs and hips in one piece each, front and back, split at the middle
        chart = np.where(chart >= 6, 6 + 2 * sg + back, chart); self.isarm0 = isarm
        b = np.zeros(len(v), int); up_v = np.zeros(len(v), bool); up_v[f[upper & ~isarm].ravel()] = True; lo_v = np.zeros(len(v), bool); lo_v[f[~upper].ravel()] = True; wl = up_v & lo_v; tz = F.waist + 0.010 * -np.cos(F.coords(v)["phi"]); v[wl, 2] = tz[wl]; near = R.smooth(wl.astype(float), e, 2, 0.6) > 0.02; v = R.smooth(v, e, 2, 0.4, mask=near & ~wl)
        # duplicate vertices along chart borders for the uv layout
        key = f.ravel().astype(np.int64) * 16 + np.repeat(chart, 4); u, inv = np.unique(key, return_inverse=True); fs = inv.reshape(-1, 4); sv = (u // 16).astype(int); uv = _unwrap(v[sv], fs, chart)
        W = W.astype(float); faces = f; ch = chart
        for _ in range(levels):
            M, f2 = R.subdiv(faces, len(v)); Ms, fs2 = R.subdiv(fs, len(uv), smooth_boundary=False); v, W, uv = M @ v, M @ W, Ms @ uv; faces, fs = f2, fs2; ch = np.tile(ch, 4)
        self.p, self.W, self.q, self.fs, self.uv, self.chart = v, W, faces, fs, uv, ch; self.e = R.edges_of(faces); self.names = P.names; self.upper = ch < 6; d = np.linalg.norm(v[faces[:, 0]] - v[faces[:, 2]], axis=1) < np.linalg.norm(v[faces[:, 1]] - v[faces[:, 3]], axis=1)
        pick = lambda q: np.concatenate([np.where(d[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]), np.where(d[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])]); self.T, self.Ts = pick(faces), pick(fs); self.tch = np.tile(ch, 2); self.c = F.coords(v); self.W = R.smooth(self.W, self.e, 10, 0.6); self.W /= self.W.sum(1, keepdims=True); self.arm = self.g("arm", "hand"); self.leg = self.g("thigh", "calf", "foot"); self.x = P.rest(v, self.W); self.n = R.vertex_normals(self.x, self.T); self.zw = F.waist - 0.010 * np.cos(self.c["phi"]); L = self.x[self.e[:, 0]] - self.x[self.e[:, 1]]; self.h = float(np.median(np.linalg.norm(L, axis=1))); log(who, "suit", len(v), "vertices", len(self.T), "triangles, edge", round(self.h * 1000, 1), "mm")

    def g(self, *keys):
        return self.W[:, [i for i, n in enumerate(self.names) if any(k in n for k in keys)]].sum(1)

    def grad(self, a):
        """Length of the surface gradient of a vertex field, per vertex."""
        v, t = self.p, self.T; e0, e1, e2 = v[t[:, 2]] - v[t[:, 1]], v[t[:, 0]] - v[t[:, 2]], v[t[:, 1]] - v[t[:, 0]]; n = np.cross(e2, -e1); A2 = np.linalg.norm(n, axis=1); n = n / np.maximum(A2, 1e-12)[:, None]; G = np.cross(n, e0) * a[t[:, 0]][:, None] + np.cross(n, e1) * a[t[:, 1]][:, None] + np.cross(n, e2) * a[t[:, 2]][:, None]; out = np.zeros_like(v); w = np.zeros(len(v))
        for k in range(3): np.add.at(out, t[:, k], G); np.add.at(w, t[:, k], A2)
        return np.linalg.norm(out / np.maximum(w, 1e-12)[:, None], axis=1)

    def metric(self, a, soft=2):
        """Implicit field -> signed distance in metres near its zero line."""
        g = R.smooth(self.grad(a), self.e, 4, 0.6); d = a / np.maximum(g, 1e-3); return R.smooth(np.clip(d, -0.2, 0.2), self.e, soft, 0.5) if soft else d

    def refresh(self):
        self.n = R.vertex_normals(self.x, self.T)


def _face_adj(f):
    he = np.sort(np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2), 1); fid = np.repeat(np.arange(len(f)), 4); _, inv = np.unique(he, axis=0, return_inverse=True); inv = inv.ravel(); M = sp.csr_matrix((np.ones(len(inv)), (fid, inv))); A = M @ M.T; A.setdiag(0); return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def _unwrap(v, f, chart):
    """Angle based unwrap of the charts, all at one scale, packed on two sheets: shirt (0..5) and trousers (6..9, shifted by u + 2)."""
    import bpy, dk
    uv = np.zeros((len(v), 2))
    for lo, hi in ((0, 6), (6, 16)):
        fk = np.where((chart >= lo) & (chart < hi))[0]; vv, ff, used = R.compact(v, f[fk]); me = bpy.data.meshes.new("uv"); me.from_pydata(vv.tolist(), [], ff.tolist()); me.update(); me.uv_layers.new(name="UVMap"); o = bpy.data.objects.new("uv", me); dk.link(o); bpy.context.view_layer.update(); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.004); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.minimize_stretch(iterations=40); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=True, margin=0.006, margin_method="FRACTION"); bpy.ops.object.mode_set(mode="OBJECT")
        l = np.zeros(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", l); l = l.reshape(-1, 2); vi = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi); q = np.zeros((len(vv), 2)); q[vi] = l; bpy.data.objects.remove(o); a = np.linalg.norm(np.cross(*(lambda t: (vv[t[:, 1]] - vv[t[:, 0]], vv[t[:, 2]] - vv[t[:, 0]]))(R.tri_of(ff))), axis=1).sum(); t = R.tri_of(ff); d1, d2 = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]; b = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum(); log("  uv sheet", lo, "use", round(b / 2, 2), "metres across", round(math.sqrt(a / b), 2)); uv[used] = q + (0 if lo == 0 else 2, 0)
    bpy.context.view_layer.update()
    return uv


# ------------------------------------------------------------------------------------------------ leathers: creases
def crease_leathers(S, seed=4):
    """Folds pressed into the pushed-out surface where racing leathers fold: crook of the elbow, hollow of the knee, groin, armpit, waist."""
    import rider_tex as X
    c, x = S.c, S.x; aw, lw = ss(0.35, 0.65, S.arm), ss(0.35, 0.65, S.leg); trunk = 1 - np.maximum(aw, lw); d = np.zeros(len(x)); n1 = X.noise3(S.p, 0.055, seed, 2); n2 = X.noise3(S.p, 0.028, seed + 1, 2)
    ridge = lambda q: 1 - np.abs(np.sin(q)) * 2.0
    d += aw * 0.0042 * np.exp(-(c["arm"] / 0.052) ** 2) * ss(-0.35, 0.75, c["bend"]) * ridge((c["arm"] * (1.15 - 0.35 * c["bend"]) + 0.006 * n1) * math.pi / 0.0215)
    d += lw * 0.0052 * np.exp(-((c["leg"] - 0.004) / 0.060) ** 2) * ss(0.25, -0.75, c["shin"]) * ridge((c["leg"] * (1.15 + 0.30 * c["shin"]) + 0.007 * n1) * math.pi / 0.0250)
    F = S.F; groin = (S.p[:, 2] - (F.H[2] - 0.028)) - 0.62 * (c["ax"] - 0.085); d += 0.0040 * np.exp(-(groin / 0.030) ** 2) * ss(0.1, 0.8, np.cos(c["phi"])) * ss(0.015, 0.05, c["ax"]) * ridge((groin + 0.005 * n1) * math.pi / 0.0230)
    seat = S.p[:, 2] - (F.H[2] - 0.075); d += 0.0032 * lw * np.exp(-(seat / 0.028) ** 2) * ss(0.2, -0.8, c["shin"]) * ridge((seat + 0.006 * n1) * math.pi / 0.026)
    side = np.abs(np.sin(c["phi"])); d += trunk * 0.0034 * np.exp(-((S.p[:, 2] - F.waist - 0.01) / 0.055) ** 2) * ss(0.35, 0.95, side) * ridge((S.p[:, 2] + 0.35 * c["y"] + 0.008 * n1) * math.pi / 0.0270)
    pit = np.linalg.norm(S.p * (1, 1, 1) - (F.A + np.array([-0.030, 0, -0.075])) * np.stack([c["s"], np.ones(len(x)), np.ones(len(x))], 1), axis=1); d += 0.0036 * np.exp(-(pit / 0.055) ** 2) * ridge((pit + 0.005 * n1) * math.pi / 0.0240)
    wrist = c["arm"] - np.linalg.norm(F.w - F.E) + 0.030; ank = c["leg"] - np.linalg.norm(F.F - F.K) + 0.055; d += 0.0024 * aw * np.exp(-(wrist / 0.030) ** 2) * ridge((wrist + 0.006 * n1) * math.pi / 0.019) + 0.0028 * lw * np.exp(-(ank / 0.034) ** 2) * ridge((ank + 0.006 * n1) * math.pi / 0.021)
    loose = np.maximum(aw * (1 - np.exp(-(c["arm"] / 0.05) ** 2)), lw * (1 - np.exp(-(c["leg"] / 0.07) ** 2))); d += loose * 0.0016 * n2 + trunk * (0.0010 * n1 + 0.0007 * n2)                                                                            # leather is never quite smooth
    d = R.smooth(d, S.e, 1, 0.5); S.x = x + S.n * d[:, None]; S.x = R.smooth(S.x, S.e, 1, 0.35); S.refresh(); return S


# ------------------------------------------------------------------------------------------------ overall: cloth
def drape_overall(S, frames=64, sub=40):
    """The wide shell with some cloth to spare falls on the body: folds gather above belt, boots and rolled sleeves."""
    import rider_cloth as Cl
    P, F, c = S.P, S.F, S.c; a = np.sqrt((lambda t: np.linalg.norm(np.cross(S.p[t[:, 1]] - S.p[t[:, 0]], S.p[t[:, 2]] - S.p[t[:, 0]]), axis=1).sum())(S.T) / (lambda t: np.abs(Cl.cross2(S.uv[t[:, 1]] - S.uv[t[:, 0]], S.uv[t[:, 2]] - S.uv[t[:, 0]])).sum())(S.Ts)); uv = S.uv * a * (1, 1)
    sv = np.zeros(len(uv), int); sv[S.Ts.ravel()] = S.T.ravel(); G = SimpleNamespace(T=S.T.copy(), uv=uv, tri=S.Ts.copy(), pan=np.zeros(len(uv), int), ns=len(S.x), h=S.h, sv=sv, names=["suit"]); m = Cl.Cloth(G, S.x, density=0.24, bend=1.0e-5, stretch=700.0, shear=170.0)
    # true lengths of the wide shell, with slack: more along the limbs than round them
    E = m.E; d = S.x[E[:, 1]] - S.x[E[:, 0]]; L = np.linalg.norm(d, axis=1); mid = 0.5 * (S.p[E[:, 0]] + S.p[E[:, 1]]); cm = F.coords(mid); aw = 0.5 * (S.arm[E[:, 0]] + S.arm[E[:, 1]]); lw = 0.5 * (S.leg[E[:, 0]] + S.leg[E[:, 1]]); dp = rows(S.p[E[:, 1]] - S.p[E[:, 0]]); s = np.where(mid[:, 0] >= 0, 1.0, -1.0); sx = np.stack([s, 0 * s + 1, 0 * s + 1], 1)
    ax = np.where((aw > 0.5)[:, None], np.where((cm["arm"] > 0)[:, None], F.u2, F.u1) * sx, np.where((lw > 0.5)[:, None], np.where((cm["leg"] > 0)[:, None], F.v2, F.v1) * sx, [[0, 0, 1.0]])); al = (dp * ax).sum(1) ** 2
    slack = np.where(aw > 0.5, 0.16, np.where(lw > 0.5, np.interp(cm["leg"], [-0.35, 0.0, 0.2, 0.3], [0.09, 0.12, 0.17, 0.22]), np.interp(mid[:, 2], [F.H[2], F.waist - 0.02, F.waist, F.waist + 0.10, F.neck[2] - 0.10, F.neck[2]], [0.08, 0.06, 0.10, 0.14, 0.05, 0.0]))); wide = np.where(aw > 0.5, 0.07, np.where(lw > 0.5, 0.075, 0.055)) * ss(0.0, 0.05, np.minimum(np.abs(mid[:, 2] - F.waist) + (aw > 0.5), F.neck[2] + 0.02 - mid[:, 2] + (aw > 0.5) * 0.2)); m.L0 = L * (1 + slack * al + wide * (1 - al)); m.Lfull = m.L0.copy()
    loops = [l for l, _ in S.shell_loops()]; belt = np.where(np.abs(S.p[:, 2] - S.zw) * (S.arm < 0.3) + (S.arm >= 0.3) < 0.013)[0]; pins = np.concatenate(loops + [belt]); body = Surface(P.v, P.f); xb = S.x[belt]; cpt, nn, sd = body.signed(xb); tgt = S.x.copy(); tgt[belt] = cpt + nn * 0.0075; k = np.full(len(pins), 0.5); k[len(pins) - len(belt):] = 0.12; m.set_pins(pins, tgt[pins], k)
    shoe = _boots_solid(P); parts = [(body, P.v, 0.0048, 0.38)] + [(Surface(v, t), v, 0.0040, 0.25) for v, t in shoe]
    import rider_tex as X
    m.x += S.n * (0.0030 * X.noise3(S.p, 0.045, 77, 2) + 0.0016 * X.noise3(S.p, 0.018, 78, 2))[:, None]          # a wrinkled start, or the smooth tube would only bulge
    seat = 1 - 0.72 * np.exp(-((S.p[:, 2] - F.H[2] + 0.02) / 0.11) ** 2) * ss(-0.1, 0.6, -np.cos(c["phi"])) * (S.arm < 0.3)
    for i in range(frames):
        m.step(parts, nsub=sub, damp=1.5 if i < frames * 0.75 else 8.0, it_e=2, dself=0.0075 if i > 8 else 0.0, vmax=2.0, wind=(lambda q, k=float(np.interp(i, [0, 6, 22, 36], [0.5, 4.0, 4.0, 0.6])): -m.normals() * (seat * k)[:, None]))                 # sucked onto the body first, so that the spare cloth lies in folds, then let go
        if i % 20 == 0: log("  frame", i, "speed", float(np.linalg.norm(m.v, axis=1).mean().round(3)), "z", m.x[:, 2].min().round(3))
    y = R.smooth(m.x, S.e, 2, 0.5, taubin=True); cp, nn, sd = body.signed(y); y += nn * np.clip(0.0035 - sd, 0, 0.01)[:, None]
    k = (np.exp(-((S.p[:, 2] - F.H[2] + 0.015) / 0.085) ** 2) * ss(-0.15, 0.45, -np.cos(c["phi"])) * (S.arm < 0.3))[:, None]; sm = R.smooth(y, S.e, 220, 0.7); yn = R.vertex_normals(sm, S.T); y = y * (1 - 0.85 * k) + (sm + yn * 0.012) * 0.85 * k; S.x = y; S.refresh(); return S          # the seat bridges the cleft instead of sinking into it


def _boots_solid(P):
    """Shaft of the boot as a closed tube from the ankle up, so that the trouser leg blouses over it."""
    out = []
    import rider_gear as Gr
    for s in "lr":
        rg = Gr.leg_rings(P.v, P.f, P.W, P.ix, s, BOOT_RINGS); n = 40; a = np.linspace(0, 2 * math.pi, n, endpoint=False); G = np.stack([np.stack([c[0] + (r[0] + BOOT_GAP) * np.cos(a), c[1] + (r[1] + BOOT_GAP) * np.sin(a), 0 * a + z], 1) for z, c, r in rg], 1); m = G.shape[1]; V = np.vstack([G.reshape(-1, 3), G[:, 0].mean(0), G[:, -1].mean(0)]); T = R.tri_of(Gr.grid_faces(n, m, wrap_u=True)); lo = np.stack([(np.arange(n) + 1) % n * m, np.arange(n) * m, np.full(n, n * m)], 1); hi = np.stack([np.arange(n) * m + m - 1, (np.arange(n) + 1) % n * m + m - 1, np.full(n, n * m + 1)], 1); out.append((V, np.vstack([T, lo, hi])))
    return out


BOOT_RINGS = (0.080, 0.105, 0.130, 0.155, 0.178); BOOT_GAP = 0.0075


def shell_loops(S):
    """Open edges of the garment: vertex loop and which opening it is (collar, sleeve, leg)."""
    out = []
    for l in R.boundary_loops(S.T):
        if len(l) < 12: continue
        p = S.p[l].mean(0); out.append((l, "collar" if abs(p[0]) < 0.03 and p[2] > S.F.s3[2] else ("sleeve" if S.arm[l].mean() > 0.4 else "leg")))
    return out


Suit.shell_loops = shell_loops


# ------------------------------------------------------------------------------------------------ store, thin out
def save(S, levels=2):
    x, q = S.x, S.q
    while len(x) < 30000: M, q = R.subdiv(q, len(x)); x = M @ x                  # draped on the coarse level: the solver converges there
    R.save_npz(f"{S.who}_shirt.npz", x=x)


def load(who):
    S = Suit(who); z = R.load_npz(f"{who}_shirt.npz"); assert len(z["x"]) == len(S.x), "stale drape"; S.x = z["x"]; S.refresh(); return S


def thin(S, target, detail=None):
    """Triangles of the garment thinned to about `target`: both sheets together, so the waist stays closed."""
    import bpy, dk
    nm = f"{S.who}_thin_{target}.npz"; import os, hashlib
    tag = hashlib.md5(np.round(S.x, 5).tobytes() + np.round(S.uv, 5).tobytes()).hexdigest()
    if os.path.exists(R.cache(nm)):
        z = R.load_npz(nm)
        if str(z["tag"]) == tag: return dict(v=z["v"], n=z["n"], W=z["W"], f=z["f"], uv=z["uv"], src=z["src"])
    me = bpy.data.meshes.new("thin"); me.from_pydata(S.x.tolist(), [], S.T.tolist()); me.update(); o = bpy.data.objects.new("thin", me); dk.link(o); g = o.vertex_groups.new(name="keep"); seam = np.zeros(len(S.x)); own = np.zeros((len(S.x), 2), int) - 1
    e = np.sort(np.concatenate([S.T[:, [0, 1]], S.T[:, [1, 2]], S.T[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); t3 = np.tile(S.tch, 3); lo = np.full(len(u), 99); hi = np.full(len(u), -1); np.minimum.at(lo, inv, t3); np.maximum.at(hi, inv, t3); b = lo != hi; seam[u[b].ravel()] = 1; w = np.clip(R.smooth(seam, S.e, 2, 0.5) * 1.5, 0, 1)
    for a, q in enumerate(w):
        if q > 0.01: g.add([a], float(q), "REPLACE")
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = target / len(S.T); m.use_collapse_triangulate = True; m.vertex_group = "keep"; m.invert_vertex_group = True; m.vertex_group_factor = 0.6; dk.apply_mods(o); me = o.data; nv, nf = len(me.vertices), len(me.polygons); v = np.zeros(nv * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3).astype(float); f = np.zeros(nf * 3, np.int32); me.polygons.foreach_get("vertices", f); f = f.reshape(-1, 3); bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    full = Surface(S.x, S.T, k=8); t, ba, d = full.query(v); W = full.interp(S.W, t, ba); n = rows(full.interp(S.n, t, ba)); gn = R.vertex_normals(v, f); n = rows(0.5 * gn + 0.5 * n) if target > 9000 else rows(0.75 * gn + 0.25 * n)
    # uv: every face belongs to the chart under its middle; its corners look up their place on that chart alone
    fn = R.face_normals(v, f); cen = v[f].mean(1); tc, bc, dc = full.query(cen); ch = S.tch[tc]; uv = np.zeros((nf, 3, 2))
    for k in np.unique(ch):
        q = np.where(ch == k)[0]; tt = np.where(S.tch == k)[0]; us, inv = np.unique(S.Ts[tt], return_inverse=True); xs = np.zeros((len(S.uv), 3)); xs[S.Ts.ravel()] = S.x[S.T.ravel()]; part = Surface(xs[us], inv.reshape(-1, 3), k=8); a, bb, dd = part.query(v[f[q]].reshape(-1, 3)); uv[q] = part.interp(S.uv[us], a, bb).reshape(-1, 3, 2); far = dd > 0.004; far.any() and log("   chart", int(k), "corners off", int(far.sum()), "of", len(dd), "max mm", round(float(dd.max() * 1000), 1))
    out = dict(v=v, n=n, W=W / W.sum(1, keepdims=True), f=f, uv=uv, src=ch); R.save_npz(nm, tag=np.array(tag), **out); return out


def lips(L, S, depth, thick, dark=0.25):
    """Turned-in edge at every opening of a thinned garment: reuses the uv of the edge in front of it."""
    v, f, uv, n, W = L["v"], L["f"], L["uv"], L["n"], L["W"]; he = {}
    for t, tri in enumerate(f.tolist()):
        for k in range(3): he[(tri[k], tri[(k + 1) % 3])] = (t, k)
    bd = [(a, b, t, k) for (a, b), (t, k) in he.items() if (b, a) not in he]; ids = np.unique([[a, b] for a, b, _, _ in bd]); pos = {int(i): j for j, i in enumerate(ids)}; c = S.F
    adj = {}; [adj.setdefault(a, []).append(b) for a, b, _, _ in bd]; [adj.setdefault(b, []).append(a) for a, b, _, _ in bd]
    full = Surface(S.x, S.T); _, _, _ = 0, 0, 0; tq, bq, _ = full.query(v[ids]); pa = full.interp(S.p, tq, bq); arm = full.interp(S.arm, tq, bq) > 0.4; col = ~arm & (pa[:, 2] > c.s3[2]); sgn = np.where(pa[:, 0] >= 0, 1.0, -1.0); m = np.stack([sgn, 0 * sgn + 1, 0 * sgn + 1], 1)
    axis = np.where(arm[:, None], c.u2 * m, np.where(col[:, None], unit([0, -CUT[S.who]["neck"][1], 1.0]), c.v2 * m)); axis = S.P.rest_n(axis, W[ids]); inw = -n[ids]; inw = rows(inw - axis * (inw * axis).sum(1, keepdims=True)); th = np.where(col, thick[1], thick[0])[:, None]; dp = np.where(col, depth[1], depth[0])[:, None]
    r1 = v[ids] + inw * th * 0.55 + axis * th * 0.30; r2 = v[ids] + inw * th * 1.2 - axis * th * 0.2; r3 = v[ids] + inw * th * 1.7 - axis * dp; nv, k = len(v), len(ids); F, U = [], []
    for a, b, t, q in bd:
        A, B, ua, ub = pos[a], pos[b], uv[t, q], uv[t, (q + 1) % 3]; ring = [(a, b), (nv + A, nv + B), (nv + k + A, nv + k + B), (nv + 2 * k + A, nv + 2 * k + B)]
        for (p0, p1), (q0, q1) in zip(ring[:-1], ring[1:]): F += [(p1, p0, q0), (p1, q0, q1)]; U += [(ub, ua, ua), (ub, ua, ub)]
    N = [rows(axis + 0.3 * -inw), rows(inw + 0.5 * axis), inw]; wd = np.r_[np.ones(nv), np.full(k, 0.8), np.full(k, 0.45), np.full(k, dark)]; src = np.array([L["src"][t] for _, _, t, _ in bd]).repeat(6); return dict(v=np.vstack([v, r1, r2, r3]), n=np.vstack([n] + N), W=np.vstack([W] + [W[ids]] * 3), f=np.vstack([f, F]), uv=np.concatenate([uv, np.array(U)]), src=np.r_[L["src"], src], dark=wd)


def split(L):
    """Shirt and trousers as two parts for rider_build.skinned; they share position, normal and weights along the waist."""
    out = []
    for mat, m in (("shirt", L["src"] < 6), ("pants", L["src"] >= 6)):
        f = L["f"][m]; u = np.unique(f); k = -np.ones(len(L["v"]), int); k[u] = np.arange(len(u)); q = dict(v=L["v"][u], n=L["n"][u], W=L["W"][u], f=k[f], uv=L["uv"][m] - np.array([0.0 if mat == "shirt" else 2.0, 0]), mat=mat)
        for a in ("dark", "ao"):
            if a in L: q[a] = L[a][u]
        out.append(q)
    return out
