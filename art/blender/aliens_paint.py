"""Textures of the aliens, painted by position on the unwrapped parts (Canvas C from aliens_kit.Sheet: C.a A-pose point, C.cv edge
curvature, C.W bone weights).  Base colours that take the player's tint are light and neutral with alpha 1."""
from __future__ import annotations
import numpy as np
import rider_lib as R
import rider_tex as X
from aliens_kit import V3, unit, ball, box, cone, smin
from aliens_parts import zix_eye, along, dorsal, brugg_head_joint, BRUGG_EYES

ss, n3 = X.smoothstep, X.noise3
bell = lambda d, w: np.exp(-(d / w) ** 2)


def put(C, i, col, k=1.0):
    k = np.broadcast_to(np.asarray(k, float), (len(i),))[:, None]; C.col[i] = C.col[i] * (1 - k) + np.asarray(col, float) * k


def cavity(C, i, dark=.45, ao=.55):
    g = np.clip(-C.cv[i], 0, 1); C.col[i] *= (1 - dark * g)[:, None]; C.ao[i] *= 1 - ao * g


def stitch(d, s, pitch=.0055, w=.0008): return np.sqrt(np.clip(1 - (d / w) ** 2, 0, 1)) * np.clip((.34 - np.abs((s / pitch) % 1 - .5)) / .1, 0, 1)


def sym(p): q = p.copy(); q[:, 0] = np.abs(q[:, 0]); return q


# ------------------------------------------------------------------------------------------------ Zix
def zix_skin(C, B, name):
    h = B.h("head"); a = C.a; i = np.arange(len(a)); q = a - h; m1, m2 = n3(a, .030, 1, 3), n3(a, .009, 2, 2); f = n3(a, .0016, 3, 2); C.col[:] = np.array([1.0, .94, 1.0]) * (.90 + .05 * m1 + .025 * m2)[:, None]; C.rough[:] = .46 + .07 * m2 + .05 * f; C.h[:] = .00009 * f + .00016 * n3(a, .0036, 4, 2)
    back = ss(-.05, .06, q[:, 1]) * ss(-.03, .10, q[:, 2]); C.col[:] *= (1 - .30 * back * (.75 + .35 * m1))[:, None]; throat = ss(.01, -.06, q[:, 2]) * ss(.02, -.05, q[:, 1] + .3 * q[:, 2]); C.col[:] = C.col + (np.array([1.0, .97, .93]) - C.col) * (.5 * throat)[:, None]
    f1, _, r1 = X_worley(a, .0060, 11); f2, _, r2 = X_worley(a, .0135, 12); z = np.clip(.35 + .5 * back + .35 * m1 - .45 * throat, 0, 1); s1 = ss(.34, .22, f1) * (r1 < z * .85); s2 = ss(.30, .20, f2 + .05 * f) * (r2 < z * .65)
    hd = C.sel("head", "hand"); k = np.maximum(s1 * .55, s2 * .75)[hd]; C.col[hd] *= (1 - k[:, None] * np.array([.62, .50, .42])); C.h[hd] += .00010 * k; cavity(C, i, .40, .5)
    ec, er, eA = zix_eye(B); i = C.sel("head"); p = sym(a[i]); u = (p - ec) @ eA; d = (np.sqrt((u[:, 0] / er[0]) ** 2 + (u[:, 2] / er[2]) ** 2) - 1) * er[2]; rim = ss(.012, .001, d) * ss(.004, -.008, u[:, 1]); put(C, i, (.33, .36, .42), .72 * rim); C.rough[i] -= .16 * rim
    m = np.abs(p[:, 2] - h[2] - .0070) + 9 * (p[:, 1] > h[1] - .070) + 9 * (p[:, 0] > .024); put(C, i, (.62, .55, .60), .55 * ss(.0085, .003, m)); gill = p[:, 1] - h[1] - .012 - .30 * (p[:, 2] - h[2]); on = (p[:, 2] < h[2] - .004) * (p[:, 2] > h[2] - .10)        # three soft folds down the neck
    for g in (-.006, .003, .012): e = bell(gill - g, .0014) * on; C.h[i] -= .0010 * e; C.col[i] *= (1 - .22 * e)[:, None]
    line = np.abs(p[:, 2] - h[2] - .128 + .30 * (p[:, 1] - h[1] - .05)); st = bell(line, .0055) * ss(-.02, .03, p[:, 1] - h[1]) * ss(.20, .12, p[:, 1] - h[1]); put(C, i, (.45, .52, .62), .55 * st)
    i = C.sel("ear"); q = a[i]; t = np.linalg.norm(q - h - (.066, .016, .05), axis=1); web = ss(.004, .045, t); put(C, i, (.92, .62, .72), .75 * web); C.alpha[i] = 1 - .45 * web; v = np.abs(n3(q * (1, .55, 1), .012, 21, 2)); put(C, i, (.62, .36, .46), .55 * ss(.085, .02, v) * web); C.rough[i] = .40; C.h[i] += .00022 * ss(.10, .0, v)
    i = C.sel("fin"); t = ss(.018, .082, a[i][:, 1] - h[1] - .012); put(C, i, (.62, .50, .98), .85 * t); C.alpha[i] = 1 - .9 * t; C.rough[i] = .38; C.h[i] += .00025 * np.sin(a[i][:, 2] * 900 + a[i][:, 1] * 500) * (1 - t)
    i = C.sel("hand"); w = B.h("hand_l"); t = np.zeros(len(i))
    for fg in ("index", "middle", "ring", "thumb"): t = np.maximum(t, ss(.045, .004, np.linalg.norm(a[i] - B.t(f"{fg}_03_l"), axis=1)))
    put(C, i, (.40, .46, .55), .60 * t); C.rough[i] -= .08 * t; dn = dorsal(B); g = np.zeros(len(i))
    for fg in ("index", "middle", "ring", "thumb"):
        for b in (2, 3): c = B.h(f"{fg}_0{b}_l"); ax = unit(B.t(f"{fg}_0{b}_l") - c); s = (a[i] - c) @ ax; g = np.maximum(g, (np.linalg.norm(a[i] - c, axis=1) < .016) * (bell(s, .0007) + .8 * bell(np.abs(s) - .0030, .0006)))
    C.h[i] -= .00045 * g; C.col[i] *= (1 - .20 * g)[:, None]
    i = C.sel("eye"); u = (a[i] - ec) @ eA / er; r = np.hypot(u[:, 0], u[:, 2]); th = np.arctan2(u[:, 2], u[:, 0]); st = n3(np.c_[np.cos(th) * 3, np.sin(th) * 3, r * .5], .22, 31, 2); C.col[i] = (.115, .115, .14); put(C, i, (.16, .27, .36), ss(.50, .72, r) * ss(1.0, .8, r) * (.55 + .4 * st)); C.alpha[i] = 0; C.rough[i] = .07; C.h[i] = 0; C.ao[i] = 1 - .5 * ss(.72, 1.0, r)
    return C.save(name, q_base=90, q_normal=86, q_orm=82)


def X_worley(p, cell, seed):
    import dk
    return dk.worley3(p / cell, seed)


def zix_zones(B, a):
    """Signed distance inside the stretch zones and the coated panels of the flight suit."""
    p = sym(a); sh, el, wr, kn, hp, n0 = B.h("upperarm_l"), B.h("lowerarm_l"), B.h("hand_l"), B.h("calf_l"), B.h("thigh_l"), B.h("neck_01"); zb = B.h("pelvis")[2] + .055; q = p.copy()
    flex = np.minimum.reduce([np.linalg.norm(p - el, axis=1) - .066, ball(p, sh + V3(-.034, .0, -.098), (.060, .09, .075)), np.linalg.norm(p - kn, axis=1) - .083, box(q, (.135, .0, zb + .095), (.075, .060, .060), .03), ball(p, hp + V3(-.02, -.09, -.02), (.10, .05, .040))])
    du = unit(el - sh); coat = np.minimum.reduce([box(q, (.0, .0, n0[2] - .045), (.30, .3, .085), .03) + 0, box(np.c_[p[:, 0], p[:, 1], p[:, 2]], (hp[0] + .085, hp[1] + .004, hp[2] - .20), (.055, .032, .135), .03), box(q, (.0, .10, n0[2] - .30), (.030, .1, .20), .01), np.maximum(cone(p, wr, el, .1, .1), .30 - along(p, el, wr)) ])
    return -flex, -np.maximum(coat, -(-flex))


def zix_suit(C, B, name, q_base=88):
    a = C.a; i = np.arange(len(a)); fl, co = zix_zones(B, a); p = sym(a); el, sh, kn = B.h("lowerarm_l"), B.h("upperarm_l"), B.h("calf_l"); m1, m2 = n3(a, .11, 1, 3), n3(a, .024, 2, 3); wv = np.sin((a[:, 0] + a[:, 2]) * 2 * np.pi / .0024) * np.sin((a[:, 2] - a[:, 0] + a[:, 1]) * 2 * np.pi / .0024)
    C.col[:] = (.94 + .05 * m1 + .035 * m2)[:, None]; C.rough[:] = .74 + .05 * m2; C.h[:] = .00005 * wv + .00025 * m2 * .4
    k = ss(-.001, .001, fl); arm = C.W[:, [B.ix[b] for b in B.names if b.startswith(("upperarm", "lowerarm"))]].sum(1) > .5; ax = np.where(arm, (p - sh) @ unit(el - sh), a[:, 2]); near_el = np.linalg.norm(p - el, axis=1) < .07; ax = np.where(near_el, (p - el) @ unit(B.h("hand_l") - sh), ax); rib = np.abs(np.sin(ax * np.pi / .0085)); C.col[:] = C.col * (1 - k[:, None]) + k[:, None] * (.62 + .22 * rib + .03 * m1)[:, None]; C.h[:] += k * (.0011 * rib - .0008); C.rough[:] = C.rough * (1 - k) + .84 * k; C.ao *= 1 - .35 * k * (1 - rib)
    k = ss(-.001, .001, co) * (1 - k); gr = n3(a, .0024, 5, 2); C.col[:] = C.col * (1 - k[:, None]) + k[:, None] * (.78 + .04 * m1 + .02 * gr)[:, None]; C.rough[:] = C.rough * (1 - k) + (.44 + .06 * m2 + .04 * gr) * k; C.h[:] += .00055 * k + .00005 * gr * k
    for d in (fl, co):                                                            # welded seams round every panel, a stitched line beside them
        g = bell(d, .0012); C.h -= (.0008 * g).astype(np.float32); C.ao *= 1 - .45 * g; C.col[:] *= (1 - .35 * g)[:, None]; s = stitch(np.abs(np.abs(d) - .0052), a[:, 0] + a[:, 1] * .8 + a[:, 2] * 1.1, .006, .0007); C.h += (.0004 * s).astype(np.float32); put(C, i, (.95, .95, .95), .5 * s)
    main = ss(.0, .004, np.minimum(-fl, -co)); r = np.abs(((a[:, 2] + .35 * np.abs(a[:, 0])) / .052) % 1 - .5) * .052; g = bell(r, .0011) * main; C.h -= (.0007 * g).astype(np.float32); pf = bell(r - .026, .018) * main; C.h += (.0010 * pf).astype(np.float32); C.col[:] *= (1 - .22 * g)[:, None]; C.ao *= 1 - .3 * g           # quilting
    zp = bell(np.abs(a[:, 0]), .0035) * (a[:, 1] < -.02) * (a[:, 2] > B.h("pelvis")[2] + .05); tooth = np.abs(np.sin(a[:, 2] * np.pi / .0035)); C.h += (.0008 * zp * tooth).astype(np.float32); put(C, i, (.42, .43, .47), .8 * zp); C.metal[:] = np.maximum(C.metal, .7 * (zp > .4)); C.rough[:] = np.where(zp > .4, .38, C.rough)
    e = np.clip(C.cv, 0, 1); C.col[:] = C.col + (1 - C.col) * (.18 * ss(.15, .7, e + .3 * m2))[:, None]; cavity(C, i, .22, .30); dust = ss(.75, .15, a[:, 2] - B.v0[:, 2].min()) * (.6 + .5 * m2); put(C, i, (.98, .90, .78), .28 * np.clip(dust, 0, 1)); C.rough[:] += .08 * np.clip(dust, 0, 1)
    return C.save(name, q_base=q_base, q_normal=84, q_orm=80)


def ceramic(C, i, a, seed=0, dark=(.215, .225, .265)):
    """Fired dark shell: satin, tiny pits, pale chips on the edges, dust in the grooves."""
    m1, m2, f = n3(a, .05, seed + 1, 3), n3(a, .012, seed + 2, 3), n3(a, .0022, seed + 3, 2); C.col[i] = np.array(dark) * (1 + .10 * m1 + .05 * m2)[:, None]; C.rough[i] = .36 + .06 * m2 + .05 * f; C.alpha[i] = 0; C.h[i] += .00004 * f; cavity(C, i, .35, .6); e = ss(.42, .75, C.cv[i] + .45 * m2 + .2 * f); put(C, i, (.60, .60, .66), .75 * e); C.rough[i] += .12 * e; g = np.clip(-C.cv[i], 0, 1); put(C, i, (.52, .46, .38), .35 * ss(.2, .8, g)); sc = ss(.62, .80, n3(a * (1, 3.5, .7), .010, seed + 9, 2) + .25 * m1); C.rough[i] += .10 * sc; put(C, i, (.42, .43, .48), .4 * sc)


def accent(C, i, k, a, seed=0, light=.92):
    """Panels in the player's accent colour."""
    m = n3(a, .02, seed + 5, 3); e = ss(.40, .72, C.cv[i] + .4 * m); k = k * (1 - .85 * e); put(C, i, np.repeat((light + .05 * m)[:, None], 3, 1) * (1 - .35 * np.clip(-C.cv[i], 0, 1))[:, None], k); C.alpha[i] = np.maximum(C.alpha[i], k); C.rough[i] = C.rough[i] * (1 - k) + .34 * k


def zix_shell(C, B, name):
    a = C.a; i = np.arange(len(a)); ceramic(C, i, a); n0, h = B.h("neck_01"), B.h("head"); C.metal[:] = 0
    i = C.sel("collar"); q = a[i] - n0; z = q @ unit(V3(0, -.12, 1)); th = np.arctan2(q[:, 0], -q[:, 1]); H = .030 + .088 * ((1 - np.cos(th)) / 2) ** 1.15; r = np.hypot(q[:, 0], q[:, 1]); accent(C, i, ss(-.021, -.019, z - H) * (z > 0), a[i]); inside = (C.n[i][:, :2] * q[:, :2]).sum(1) < 0; soft = ss(.0, .01, z) * inside * (z < H - .008); put(C, i, (.24, .22, .30), .9 * soft); C.rough[i] = C.rough[i] * (1 - soft) + .92 * soft; C.h[i] += .0006 * soft * np.abs(np.sin(z * np.pi / .010))
    v = np.abs(a[i][:, 0]) * .80 + (n0[2] - .030 - a[i][:, 2]) * .62; accent(C, i, ss(.0815, .0825, v) * (z < -.02), a[i], 3)
    i = C.sel("pod"); q = a[i] - V3(0, .078, n0[2] - .165); accent(C, i, ((np.abs(q[:, 0]) < .0145) & (q[:, 1] > .015)).astype(float) * ss(-.036, -.034, q[:, 2]), a[i], 4)
    i = C.sel("cap"); du = unit(B.h("lowerarm_l") - B.h("upperarm_l")); t = (a[i] - B.h("upperarm_l")) @ du; accent(C, i, ss(.070, .072, t), a[i], 5); i = C.sel("spine"); accent(C, i, (np.abs(a[i][:, 0]) < .0075).astype(float), a[i], 6)
    i = C.sel("bracer"); el, wr = B.h("lowerarm_l"), B.h("hand_l"); lf = -B.sd(a[i]) * 0 + B.S0.signed(a[i])[2]; accent(C, i, ss(.0165, .0180, lf), a[i], 7); i = C.sel("belt"); q = a[i]; put(C, i, (.30, .28, .30), .7 * (np.abs(q[:, 2] - B.h("pelvis")[2] - .055) < .019) * (B.S0.signed(q)[2] < .0145)); i = C.sel("knee"); q = a[i] - B.h("calf_l"); accent(C, i, ss(-.0185, -.0200, q[:, 2] - 6 * q[:, 0] ** 2), a[i], 8)
    return C.save(name, q_base=88, q_normal=86, q_orm=82)


def zix_boot(C, B, name):
    a = C.a; i = np.arange(len(a)); an = B.h("foot_l"); z0 = B.v0[:, 2].min() - .030; m1, m2, f = n3(a, .04, 1, 3), n3(a, .011, 2, 3), n3(a, .0020, 3, 2); C.col[:] = (.80 + .05 * m1 + .04 * m2)[:, None]; C.rough[:] = .50 + .08 * m2 + .05 * f; C.h[:] = .00006 * f; cavity(C, i, .5, .6); s = ss(z0 + .029, z0 + .027, a[:, 2]); put(C, i, (.33, .32, .34), s); C.alpha[:] = 1 - s; C.rough[:] = C.rough * (1 - s) + .82 * s; C.h += (.0003 * s * np.sin(a[:, 2] * 2 * np.pi / .0045)).astype(np.float32)
    e = ss(.35, .75, C.cv + .4 * m2); put(C, i, (1, .97, .92), .35 * e); d = ss(.16, .0, a[:, 2] - z0) * (.55 + .5 * m2); put(C, i, (.86, .74, .58), .45 * np.clip(d, 0, 1)); C.rough[:] += .18 * np.clip(d, 0, 1); sh = ss(.10, .18, a[:, 2] - an[2]); C.h += (.0005 * sh * bell(np.abs(((a[:, 2]) / .03) % 1 - .5) * .03, .001)).astype(np.float32)
    return C.save(name, q_base=88, q_normal=85, q_orm=80)


# ------------------------------------------------------------------------------------------------ Brugg
def brugg_skin(C, B, name):
    h = brugg_head_joint(B); a = C.a; i = np.arange(len(a)); q = sym(a) - h; m1, m2, f = n3(a, .055, 1, 3), n3(a, .015, 2, 3), n3(a, .0024, 3, 2); C.col[:] = (np.array([.90, .92, .86]) * (1 + .10 * m1 + .06 * m2)[:, None]); C.rough[:] = .66 + .07 * m2 + .05 * f; w1, w12, r = X_worley(a, .0075, 5); crk = ss(.13, .02, w12 - w1); C.h[:] = (.00016 * f - .00042 * crk + .00050 * ss(.5, .1, w1)).astype(np.float32); C.col[:] *= (1 - .16 * crk)[:, None]
    big = X_worley(a, .034, 6); wart = ss(.24, .10, big[0]) * (big[2] < .5); C.h += (.0011 * wart).astype(np.float32); put(C, i, (.62, .60, .46), .55 * wart); blot = ss(.10, .40, n3(a, .034, 8, 3)); put(C, i, (.60, .66, .50), .50 * blot); cavity(C, i, .55, .60)
    # plates: crown, outer arm, back of the hand
    plate = np.zeros(len(a)); j = C.sel("head"); t = np.arctan2(q[j, 1] + .02, q[j, 2] - .03); plate[j] = ss(1.02, .92, np.abs(q[j, 0]) / (.056 + .01 * np.cos(t))) * ss(-.92, -.80, t) * ss(2.3, 2.1, t) * (q[j, 2] > -.06); sh, el, wr = B.h("upperarm_l"), B.h("lowerarm_l"), B.h("hand_l"); du, fd = unit(el - sh), unit(wr - el); up = unit(np.cross(du, (0, 1, 0))); up = up if up[2] > 0 else -up; fo = unit(V3(.55, .55, .5) - fd * (V3(.55, .55, .5) @ fd)); j = C.sel("arm"); p = a[j]; t1, t2 = along(p, sh, el), along(p, el, wr)
    plate[j] = np.maximum(ss(.50, .72, ((p - sh) @ up) / .075) * ss(0, .06, t1) * ss(1, .93, t1), ss(.50, .72, ((p - el) @ fo) / .055) * ss(.03, .1, t2) * ss(.97, .9, t2)); plate = np.clip(plate + .25 * m2 * (plate > .02) * (plate < .98), 0, 1); put(C, i, np.array([.66, .56, .42]) * (1 + .12 * m1 + .10 * n3(a * (1, 1, .3), .006, 9, 2))[:, None], .80 * plate); C.alpha[:] = 1 - .55 * plate; C.rough[:] -= .14 * plate; e = ss(.30, .75, C.cv + .3 * m2) * plate; put(C, i, (.90, .82, .66), .6 * e)
    j = C.sel("head"); lip = np.abs(q[j, 2] - .013) + 9 * (q[j, 1] > -.070); put(C, j, (.62, .46, .40), .55 * ss(.013, .004, lip)); C.rough[j] -= .12 * ss(.014, .004, lip); belly = ss(-.02, -.05, q[j, 2]) * ss(-.02, -.08, q[j, 1]); put(C, j, (1.0, .96, .80), .45 * belly)
    for (x, y, z), r_, _ in BRUGG_EYES: d = np.linalg.norm(q[j] - (x, y, z), axis=1) / r_; put(C, j, (.30, .27, .24), .75 * ss(1.55, 1.05, d))
    j = C.sel("arm"); palm = ss(.2, .8, -((C.n[j]) @ (B.G[B.ix["hand_l"]][:3, :3] @ dorsal(B)))) * ss(.92, 1.05, t2); put(C, j, (1.0, .93, .78), .50 * palm); sc = np.zeros(len(j))
    for k, (o, d) in enumerate((((.40, .3), (.9, .5)), ((.55, -.2), (.7, .8)))): u = p - (sh + du * np.linalg.norm(el - sh) * o[0] + V3(0, -.09, .02 * k)); s = np.abs(u @ unit(V3(d[0], 0, d[1]))); v = u @ unit(V3(-d[1], 0, d[0])); sc = np.maximum(sc, bell(v, .0022) * ss(.040, .025, s) * (p[:, 1] < sh[1]))
    put(C, j, (1.0, .84, .70), .7 * sc); C.h[j] += .0009 * sc
    j = C.sel("tusk"); t = np.clip((a[j][:, 2] - h[2] - .004) / .05, 0, 1); C.col[j] = np.array([.88, .80, .62]) * (1 - .35 * (1 - t) ** 2 + .06 * n3(a[j] * (1, 1, .25), .004, 3, 2))[:, None]; C.alpha[j] = 0; C.rough[j] = .38; C.h[j] = .00015 * n3(a[j] * (1, 1, .2), .003, 4, 2); j = C.sel("nail"); C.col[j] = np.array([.34, .30, .25]) * (1 + .15 * m2[j])[:, None]; C.alpha[j] = 0; C.rough[j] = .45; C.h[j] = .0002 * m2[j]
    return C.save(name, q_base=88, q_normal=85, q_orm=80)


def brugg_vest(C, B, name):
    a = C.a; i = np.arange(len(a)); p = sym(a); n0 = B.h("neck_01"); m1, m2, f = n3(a, .10, 1, 3), n3(a, .022, 2, 3), n3(a, .0026, 3, 2); w1, w2, r = X_worley(a, .0048, 4); crk = ss(.12, .02, w2 - w1); C.col[:] = (.80 + .09 * m1 + .06 * m2)[:, None]; C.rough[:] = .66 + .08 * m2; C.h[:] = (-.00022 * crk + .00012 * f + .0004 * m2).astype(np.float32); C.col[:] *= (1 - .10 * crk)[:, None]
    seams = [np.abs(p[:, 0] - .118 - .10 * (a[:, 2] - n0[2] + .2)), np.abs(a[:, 2] - n0[2] + .115 + .10 * p[:, 0]), np.abs(a[:, 2] - n0[2] + .36 - .12 * p[:, 0])]; run = [a[:, 2], a[:, 0], a[:, 0]]
    for d, s in zip(seams, run): g = bell(d, .0016); C.h -= (.0014 * g).astype(np.float32); C.ao *= 1 - .5 * g; C.col[:] *= (1 - .45 * g)[:, None]; t = np.maximum(stitch(np.abs(d - .008), s, .011, .0014), stitch(np.abs(d - .014), s, .011, .0014) * 0); C.h += (.0010 * t).astype(np.float32); put(C, i, (.98, .86, .62), .75 * t); C.alpha[:] = np.minimum(C.alpha, 1 - .7 * t); C.h += (.0009 * bell(d - .006, .006)).astype(np.float32)
    for c, (w, hh), sd in ((V3(-.10, .12, n0[2] - .44), (.055, .045), 1), (V3(.12, -.2, n0[2] - .42), (.045, .050), 2)):            # patches
        d = np.maximum(np.abs(a[:, 0] - c[0] + .1 * (a[:, 2] - c[2])) - w, np.abs(a[:, 2] - c[2]) - hh) + .004 * m2 + 9 * (np.sign(a[:, 1] - .0) != np.sign(c[1])); k = ss(.0008, -.0008, d); C.col[:] = C.col * (1 - k[:, None]) + k[:, None] * (np.array([.66, .60, .52]) * (1 + .1 * m2)[:, None]); C.h += (.0016 * k).astype(np.float32); t = stitch(np.abs(d + .006), a[:, 0] + a[:, 2], .013, .0015); C.h += (.001 * t).astype(np.float32); put(C, i, (.98, .86, .62), .8 * t); C.ao *= 1 - .4 * bell(d - .001, .002)
    rub = ss(.1, .7, np.clip(C.cv, 0, 1) + .35 * m2); put(C, i, (1, .94, .84), .35 * rub); C.rough[:] -= .10 * rub; cavity(C, i, .40, .45); g = ss(-.3, .5, n3(a, .16, 9, 3)); C.col[:] *= (1 - .16 * g)[:, None]
    return C.save(name, q_base=86, q_normal=82, q_orm=78)


def brugg_pants(C, B, name):
    a = C.a; i = np.arange(len(a)); p = sym(a); hp, kn, an = B.h("thigh_l"), B.h("calf_l"), B.h("foot_l"); m1, m2 = n3(a, .10, 1, 3), n3(a, .022, 2, 3); tw = np.sin((a[:, 2] * .8 + a[:, 0] + a[:, 1]) * 2 * np.pi / .0032); C.col[:] = (.78 + .08 * m1 + .05 * m2 + .025 * tw)[:, None]; C.rough[:] = .88 + .04 * m2; C.h[:] = (.00010 * tw + .0003 * m2).astype(np.float32)
    side = np.abs(p[:, 1] - np.interp(p[:, 2], [an[2], kn[2], hp[2]], [an[1], kn[1] + .01, hp[1]])) + 9 * (p[:, 0] < np.interp(p[:, 2], [an[2], kn[2], hp[2]], [an[0], kn[0], hp[0]])); g = bell(side, .0016); C.h -= (.0012 * g).astype(np.float32); C.ao *= 1 - .45 * g; C.col[:] *= (1 - .35 * g)[:, None]
    for o in (.006, .012): t = stitch(np.abs(side - o), a[:, 2], .0075, .0010); C.h += (.0006 * t).astype(np.float32); put(C, i, (1, .90, .70), .6 * t)
    d = np.maximum(np.abs(p[:, 1] - hp[1] - .01) - .070, np.abs(p[:, 2] - hp[2] + .17) - .085) + 9 * (p[:, 0] < hp[0] + .03); k = ss(.001, -.001, d); fl = np.abs(p[:, 2] - hp[2] + .115); C.h += (.0022 * k).astype(np.float32); C.ao *= 1 - .45 * bell(d - .001, .003); e = bell(fl, .0018) * (d < 0); C.h -= (.0016 * e).astype(np.float32); C.col[:] *= (1 - .4 * e)[:, None]; t = stitch(np.abs(d + .005), a[:, 1] + a[:, 2], .0075, .0010); C.h += (.0006 * t).astype(np.float32); put(C, i, (1, .90, .70), .6 * t)          # cargo pockets
    rub = ss(.1, .8, np.clip(C.cv, 0, 1) + .4 * m2); put(C, i, (1, .97, .9), .30 * rub); cavity(C, i, .35, .4); dust = ss(.42, .02, a[:, 2] - an[2]) * (.6 + .5 * m2); put(C, i, (.98, .84, .66), .5 * np.clip(dust, 0, 1))
    return C.save(name, q_base=86, q_normal=82, q_orm=78)


def scrap(C, i, a, paint=0.0, seed=0):
    """Old plate steel: ground edges, chipped paint in the accent colour, rust where water stands, heat stains."""
    m1, m2, f = n3(a, .07, seed + 1, 3), n3(a, .016, seed + 2, 3), n3(a, .0030, seed + 3, 3); cv = C.cv[i]; st = np.array([.50, .49, .47]) * (1 + .10 * m1 + .09 * m2)[:, None]; C.col[i] = st; C.metal[i] = .95; C.rough[i] = .44 + .10 * m2 + .06 * f; C.alpha[i] = 0; C.h[i] += .00010 * f + .00025 * m2
    k = np.asarray(paint, float) * ss(.34, .22, cv + .50 * np.clip(m2, 0, 1) + .30 * f + .15 * m1); k = np.broadcast_to(k, (len(i),)); put(C, i, np.array([.90, .88, .84]) * (1 + .06 * m1)[:, None], k); C.alpha[i] = k; C.metal[i] *= 1 - k; C.rough[i] = C.rough[i] * (1 - k) + (.56 + .08 * m2) * k; C.h[i] += .00030 * k
    ru = ss(.18, .52, -.55 * cv + .55 * m2 + .35 * n3(a * (1, 1, .35), .03, seed + 7, 3) - .10) * (1 - .55 * k); put(C, i, np.array([.44, .26, .15]) * (1 + .35 * f)[:, None], .85 * ru); C.alpha[i] *= 1 - ru; C.metal[i] *= 1 - ru; C.rough[i] = C.rough[i] * (1 - ru) + .90 * ru; C.h[i] += .00018 * ru * f; g = np.clip(-cv, 0, 1); C.col[i] *= (1 - .45 * g)[:, None]; C.ao[i] *= 1 - .6 * g


def brugg_armour(C, B, name):
    a = C.a; n0 = B.h("neck_01"); sh, el, wr = B.h("upperarm_l"), B.h("lowerarm_l"), B.h("hand_l"); du = unit(el - sh)
    i = C.sel("pauldron_l"); t = (a[i] - sh) @ du; stripe = (np.abs(((a[i][:, 1] + .6 * t) / .052) % 1 - .5) < .25).astype(float); scrap(C, i, a[i], (t < .046).astype(float) + ((t > .055) & (t < .100)) * stripe * .9, 0); i = C.sel("pauldron_r"); t = (a[i] * (-1, 1, 1) - sh) @ du; scrap(C, i, a[i], ((t > .030) & (t < .088)).astype(float), 20)
    i = C.sel("guard"); lf = B.S0.signed(a[i])[2]; scrap(C, i, a[i], ss(.0232, .0240, lf), 30); i = C.sel("gorget"); scrap(C, i, a[i], .0, 40); i = C.sel("unit"); q = a[i] - V3(0, .150, n0[2] - .215); scrap(C, i, a[i], ((np.abs(q[:, 0]) < .070) & (q[:, 1] > .036) & (q[:, 1] < .075)).astype(float) + ((np.abs(q[:, 0]) > .082) & (np.abs(q[:, 2]) < .085) & (np.abs(q[:, 2]) > .056)), 50); i = C.sel("knee"); scrap(C, i, a[i], (np.abs(a[i][:, 0] - B.h("calf_l")[0]) > .016).astype(float), 60)
    for nm in ("strap", "belt"):                                                   # leather with a steel plate
        i = C.sel(nm); p = a[i]; lf = B.S0.signed(p)[2]; zc = n0[2] - .185; zb = B.h("pelvis")[2] + .055; steel = (np.hypot(p[:, 0], p[:, 2] - zc) < .0625) & (p[:, 1] < 0) if nm == "strap" else lf > .0245; j = i[steel]; scrap(C, j, a[j], .0 if nm == "strap" else (a[j][:, 1] > 0) * .9, 70); j = i[~steel]; m = n3(a[j], .018, 81, 3); C.col[j] = np.array([.30, .215, .15]) * (1 + .16 * m)[:, None]; C.alpha[j] = 0; C.metal[j] = 0; C.rough[j] = .62 + .08 * m; C.h[j] += .0002 * n3(a[j], .003, 82, 2); cavity(C, j, .5, .5); put(C, j, (.52, .40, .29), .6 * ss(.3, .8, C.cv[j] + .4 * m))
    return C.save(name, q_base=86, q_normal=85, q_orm=82)


def brugg_boot(C, B, name):
    a = C.a; an, bl = B.h("foot_l"), B.h("ball_l"); z0 = B.v0[:, 2].min() - .050; i = np.arange(len(a)); m1, m2, f = n3(a, .05, 1, 3), n3(a, .013, 2, 3), n3(a, .0026, 3, 2); C.col[:] = (.80 + .08 * m1 + .06 * m2)[:, None]; C.rough[:] = .60 + .08 * m2; C.h[:] = (.00016 * f + .0003 * m2).astype(np.float32); cavity(C, i, .5, .6); put(C, i, (1, .92, .80), .4 * ss(.3, .8, C.cv + .4 * m2)); cp = (a[:, 1] - bl[1] + .030 + .3 * np.abs(a[:, 0] - bl[0]) < .001) & (a[:, 2] > z0 + .041); j = np.where(cp)[0]; scrap(C, j, a[j], .0, 11)
    z, y = a[:, 2] - an[2], a[:, 1] - an[1]; lf = B.S0.signed(a)[2]
    for k, sl in ((.060, .55), (.125, .25)):
        d = np.abs(z - k - sl * y); s = (d < .0135) & (lf > .0235) & ~cp; j = np.where(s)[0]; C.col[j] = np.array([.42, .31, .22]) * (1 + .15 * m2[j])[:, None]; C.alpha[j] = 0; j = np.where(s & (np.abs(a[:, 0] - an[0] - .078) < .016) & (np.abs(y + .01) < .022))[0]; scrap(C, j, a[j], 0., 12)
    s = ss(z0 + .043, z0 + .040, a[:, 2]); put(C, i, (.34, .32, .30), s); C.alpha[:] *= 1 - s; C.metal[:] *= 1 - s; C.rough[:] = C.rough * (1 - s) + .88 * s; C.h += (.0004 * s * np.sin(a[:, 2] * 2 * np.pi / .007)).astype(np.float32); d = np.clip(ss(.20, .0, a[:, 2] - z0) * (.5 + .6 * m2), 0, 1); put(C, i, (.78, .64, .47), .5 * d); C.rough[:] += .15 * d; C.metal[:] *= 1 - .6 * d; C.alpha[:] *= 1 - .4 * d
    return C.save(name, q_base=86, q_normal=84, q_orm=80)


PAINT = {"alien_a": dict(skin=(zix_skin, 1024), shirt=(zix_suit, 2048), pants=(zix_suit, 1024), helmet=(zix_shell, 1024), shoes=(zix_boot, 512)),
         "alien_b": dict(skin=(brugg_skin, 1024), shirt=(brugg_vest, 2048), pants=(brugg_pants, 1024), helmet=(brugg_armour, 1024), shoes=(brugg_boot, 512))}
