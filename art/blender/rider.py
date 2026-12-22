"""Builds the riders (public/assets/models/rider_a.glb, rider_b.glb) from the CC0 MakeHuman body data and code.

    tools/heavy.sh /opt/blenv/bin/python art/blender/rider.py <stage>[,<stage>...] rider_a

Stages, in order (each caches its result in $DK_WORK, so one can be redone alone):
    body      morph recipe, rig, ready-stance rest pose
    jeans     tailor, sew and drape the jeans over body and shoes
    shirt     tailor, sew and drape the T-shirt over body and jeans, with head wind
"""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider_lib as R
from rider_lib import log, timer, save_npz, load_npz, rot

# ------------------------------------------------------------------------------------------------ who they are
PEOPLE = {
    "rider_a": dict(
        height=1.80, sole=0.020,
        macro=dict(gender="male", age_old=0.05, muscle=0.68, weight=0.31, ideal=0.6, height=0.0, race=(0.62, 0.23, 0.15)),
        detail={"torso/torso-scale-horiz-decr": 0.22, "neck/neck-scale-horiz-incr": 0.18, "neck/neck-scale-depth-incr": 0.12,
                "arms/l-lowerarm-muscle-incr": 0.45, "arms/r-lowerarm-muscle-incr": 0.5, "arms/l-lowerarm-fat-decr": 0.3,
                "arms/r-lowerarm-fat-decr": 0.3, "head/head-oval": 0.25, "chin/chin-width-incr": 0.25,
                "chin/chin-prominent-incr": 0.25, "chin/chin-jaw-drop-decr": 0.15, "cheek/l-cheek-bones-incr": 0.35,
                "cheek/r-cheek-bones-incr": 0.35, "cheek/l-cheek-volume-decr": 0.2, "cheek/r-cheek-volume-decr": 0.2,
                "nose/nose-hump-incr": 0.2, "nose/nose-width1-incr": 0.15, "mouth/mouth-lowerlip-volume-incr": 0.35,
                "mouth/mouth-upperlip-volume-incr": 0.3, "mouth/mouth-angles-up": 0.25, "asym/asym-nose-1-l": 0.25,
                "asym/asym-mouth-1-r": 0.2, "asym/asym-jaw-1-l": 0.2, "asym/asym-ear-1-r": 0.3, "ears/l-ear-wing-incr": 0.1,
                "ears/r-ear-wing-incr": 0.2, "hands/l-hand-scale-incr": 0.25, "hands/r-hand-scale-incr": 0.25}),
}

# Ready stance: degrees about world axes, person faces -Y.  Mid-range flexion everywhere, so that neither standing tall nor a
# deep crouch bends the linear skinning by more than about 80 degrees.
READY = {
    "pelvis": [("x", 7)], "spine_01": [("x", 4)], "spine_02": [("x", 4)], "spine_03": [("x", 4)], "neck_01": [("x", -5)], "head": [("x", -7)],
    "thigh_l": [("x", -47), ("y", -5)], "thigh_r": [("x", -47), ("y", 5)], "calf_l": [("x", 54), ("y", 1)], "calf_r": [("x", 54), ("y", -1)],
    "foot_l": [("x", -14), ("y", 4)], "foot_r": [("x", -14), ("y", -4)],
    "upperarm_l": [("y", -6)], "upperarm_r": [("y", 6)],
}


def ready_pose(t=1.0):
    out = {}
    for b, seq in READY.items():
        m = np.eye(3)
        for ax, a in seq:
            m = rot(ax, a * t) @ m
        out[b] = m
    return out


def ground(v, rig, G, sole):
    """Shift skinning matrices so the bare soles sit `sole` above y=0 and the arches are centred on the origin."""
    p = R.skin(v["body"], v["W"], G)
    feet = v["W"][:, [rig.idx["foot_l"], rig.idx["foot_r"], rig.idx["ball_l"], rig.idx["ball_r"]]].sum(1) > 0.9
    dz = sole - p[feet, 2].min()
    mid = np.mean([(G[rig.idx[b]] @ np.append(rig.head(b), 1))[:3] for b in ("foot_l", "foot_r", "ball_l", "ball_r")], 0)
    T = np.eye(4); T[:3, 3] = (0, -mid[1], dz)
    return np.einsum("ij,njk->nik", T, G)


def stage_body(who):
    P = PEOPLE[who]
    base, f, ft, vt = R.load_base(); cubes = R.joint_cubes()
    spec = R.macro(**P["macro"]); spec.update(P["detail"])
    v = R.to_blender(R.morph(base, spec)); nb = 13380
    v[:, 2] -= v[:nb, 2].min(); v *= P["height"] / v[:nb, 2].max()
    rig0 = R.Rig.from_mpfb(v, cubes)
    i = rig0.idx["Root"]; rig0.M[i, :3, 3] = 0
    W = R.weights_matrix(rig0.names, nb)
    d = dict(body=v[:nb], W=W)
    G = ground(d, rig0, rig0.fk(ready_pose()), P["sole"])
    G[i] = np.eye(4)
    rig = rig0.posed(G)
    if who != "rider_a":            # same rest rotations as rider_a, so one set of clips drives both
        a = load_npz("rider_a_body.npz"); ra = R.Rig(a["names"], a["parent"], a["M"], a["length"])
        G = rig0.match_rotations(ra); G = ground(d, rig0, G, P["sole"]); G[i] = np.eye(4); rig = rig0.posed(G)
    posed = R.skin(v[:nb], W, G)
    save_npz(f"{who}_body.npz", v0=v[:nb], v=posed, f=f, ft=ft, vt=vt, W=W, names=np.array(rig.names), parent=rig.parent,
             M0=rig0.M, M=rig.M, length=rig.length, G=G, extra=v[nb:])
    log(who, "stands", round(posed[:, 2].max(), 3), "m tall in the ready stance")
    for b in ("pelvis", "thigh_l", "calf_l", "foot_l", "ball_l", "spine_03", "upperarm_l", "lowerarm_l", "hand_l", "head"):
        log(f"  {b:11s}", np.round(rig.head(b), 3))


def save_garment(name, z, G, info, C, **kw):
    """Draped garment: welded positions, pattern coordinates and everything needed to resample it."""
    ed = np.array([(p, e) for p, e in G.eidx], dtype=object); save_npz(name, x=C.x, uv=G.uv, tri=G.tri, pan=G.pan, sv=G.sv, names=np.array(G.names), h=G.h, **kw)


def stage_jeans(who):
    import rider_wear as Wr
    z, G, info, C, soup = Wr.drape_jeans(who)
    save_garment(f"{who}_jeans.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])
    np.savez_compressed(R.cache(f"{who}_shoesoup.npz"), va=soup[0][0], ta=soup[0][1], vb=soup[1][0], tb=soup[1][1])


def stage_shirt(who):
    import rider_wear as Wr
    z, G, info, C = Wr.drape_shirt(who)
    save_garment(f"{who}_shirt.npz", z, G, info, C, T=G.T, body=z["v"], f=z["f"])


STAGES = {"body": stage_body, "jeans": stage_jeans, "shirt": stage_shirt}

if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        for who in (sys.argv[2:] or ["rider_a"]):
            with timer(f"{st} {who}"):
                STAGES[st](who)
