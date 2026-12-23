"""Riding poses for both riders: solves every action of contract section 6 on the shared skeleton and writes
public/assets/models/rider_anim.glb (skeleton "rig", all actions, one tiny skinned triangle) and art/blend/rider_anim.blend.

  /opt/blenv/bin/python art/blender/rider_poses.py                     build
  ... rider_poses.py --sheet out.png cruise tuck push@0.3 ...          contact sheet only (name@phase, phase 0..1; a+b = halfway in the blend; add a rider .glb to dress them)
  ... rider_poses.py --check                                           joint limits, reach, balance and blend distances

Axes are Blender's: travel -Y, up Z, deck top z = 0, road z = -0.118, heel side +X, toe side -X, left foot forward.
A pose is a dict of numbers.  Torso, pelvis and head are (yaw, pitch, roll) in the world: yaw 0 looks along the travel, -90 to the
toe side; pitch leans forward from upright; roll leans to the rider's own left.  Feet are (x, y, toe angle, lift, heel raise) with
the ball of the foot staying put when the heel comes up.  Hands are wrist positions in the world (hand_) or from the shoulder (arm_).
"""
import math, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "art", "blender"), os.path.join(ROOT, "art", "lib")]
S = "/tmp/claude-0/s/620053541289/scratchpad/work"
os.environ.setdefault("DK_WORK", S + "/poses")
import bpy, numpy as np
import rider_lib as R
from scipy.interpolate import PchipInterpolator

BODY = os.environ.get("DK_BODY", S + "/rider/rider_a_body.npz")
ROAD, SKATE = -0.118, -0.095      # the road below the deck top, and below the soles on wheel shoes
z = np.load(BODY)
V, F, W = z["v"], z["f"], R.limit_influences(z["W"], 4)
names, parent, M, L = [str(n) for n in z["names"]], z["parent"], z["M"], z["length"]
ix = {n: i for i, n in enumerate(names)}
H0 = M[:, :3, 3]
rx, ry, rz = (lambda a: R.rot("x", a)), (lambda a: R.rot("y", a)), (lambda a: R.rot("z", a))
smooth = lambda t: t * t * (3 - 2 * t)
unit = lambda v: np.asarray(v, float) / max(1e-9, np.linalg.norm(v))
CHEST0, PELVIS0 = 14.0, -4.0     # how far the rest pose already leans


# ---------------------------------------------------------------- rotations
def about(axis, deg):
    x, y = unit(axis), math.radians(deg)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + math.sin(y) * K + (1 - math.cos(y)) * K @ K

def axis_angle(m):
    a = math.degrees(math.acos(max(-1, min(1, (np.trace(m) - 1) / 2))))
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    return (unit(v) if np.linalg.norm(v) > 1e-9 else np.array([0, 0, 1.])), a

def part(a, b, t):
    """Turn a towards b by the fraction t, the short way."""
    x, g = axis_angle(b @ a.T)
    return about(x, g * t) @ a

def frame(d, s):
    d = unit(d); s = unit(s - d * (s @ d))
    return np.stack([d, s, np.cross(d, s)], 1)

def swing_twist(m, axis):
    """Angle of the part of m that turns about axis."""
    x, a = axis_angle(m); h = math.radians(a) / 2
    return math.degrees(2 * math.atan2((x @ unit(axis)) * math.sin(h), math.cos(h)))

def rest_pole(a, b, c):
    A, B, C = H0[ix[a]], H0[ix[b]], H0[ix[c]]; u = unit(C - A)
    return unit((B - A) - u * ((B - A) @ u))


# ---------------------------------------------------------------- hands
HAND = {}
for sd in "lr":
    f = unit(H0[ix[f"middle_03_{sd}"]] - H0[ix[f"hand_{sd}"]])
    ac = H0[ix[f"pinky_01_{sd}"]] - H0[ix[f"index_01_{sd}"]]; ac = unit(ac - f * (f @ ac))
    pm = np.cross(ac, f) if sd == "l" else np.cross(f, ac)      # out of the palm
    HAND[sd] = (f, ac, pm)
# first, middle and last joint, spread, thumb (in, bend)
GRIP = dict(relax=(20, 30, 20, 0, 6, 14), flat=(-8, -8, -6, 5, -8, -4), fist=(62, 88, 52, 0, 34, 42), spread=(-4, 2, 2, 11, -16, 0), clasp=(38, 48, 28, 0, 16, 24), soft=(12, 20, 12, 2, 0, 8))

def fingers(sd, grip, D):
    g = np.array(GRIP[grip] if isinstance(grip, str) else grip, float); f, ac, pm = HAND[sd]; hd = D[f"hand_{sd}"]
    each = None
    if len(g) == 15: each = g[:12].reshape(4, 3); g = np.array([0, 0, 0, *g[12:]])      # every finger on its own: 4 x 3 joints, spread, thumb in, thumb bend
    for k, n in enumerate(("index", "middle", "ring", "pinky")):
        more = (.80, 1.0, 1.10, 1.18)[k] if g[0] > 0 else 1.0; turn = np.eye(3)
        if each is not None: g[:3] = each[k]; more = 1.0
        d = unit(H0[ix[f"{n}_02_{sd}"]] - H0[ix[f"{n}_01_{sd}"]]); curl = np.cross(d, pm)
        spread = about(pm, g[3] * (-1.2, -.25, .65, 1.6)[k] * (1 if sd == "l" else -1))
        for j in range(3):
            turn = turn @ about(curl, g[j] * more); D[f"{n}_0{j + 1}_{sd}"] = hd @ spread @ turn
    d = unit(H0[ix[f"thumb_03_{sd}"]] - H0[ix[f"thumb_01_{sd}"]]); inn = np.cross(d, unit(ac + pm * .8))
    t1 = about(inn, g[4]); t2 = t1 @ about(inn, g[5] * .6); D[f"thumb_01_{sd}"], D[f"thumb_02_{sd}"], D[f"thumb_03_{sd}"] = hd @ t1, hd @ t2, hd @ t2 @ about(inn, g[5])


# ---------------------------------------------------------------- the solver
def solve(P, info=None):
    D = {"Root": np.eye(3)}; pos = {}; info = {} if info is None else info; par = lambda n: names[parent[ix[n]]]
    face = lambda a, p0=0.: rz(a[0]) @ rx(a[1] - p0) @ ry(a[2])
    D["pelvis"], chest, D["head"] = face(P["pelvis"], PELVIS0), face(P["chest"], CHEST0), face(P["head"])
    # the thirds of the way are walked through yaw, pitch and roll, so a big twist never folds the wrong way
    a, b = np.array(P["pelvis"], float), np.array(P["chest"], float)
    for n, t in (("spine_01", .30), ("spine_02", .66), ("spine_03", 1.)): D[n] = face(a + (b - a) * t, PELVIS0 + (CHEST0 - PELVIS0) * t)
    D["neck_01"] = part(D["spine_03"], D["head"], .5); info["neck"] = axis_angle(D["spine_03"].T @ D["head"])[1]
    pos["pelvis"] = np.array(P["p"], float)
    def place(n): q = par(n); pos[n] = pos[q] + D[q] @ (H0[ix[n]] - H0[ix[q]]); return pos[n]
    for n in ("spine_01", "spine_02", "spine_03", "neck_01", "head"): place(n)

    def ik(a, b, c, A, T, pole, tag):
        la, lb = np.linalg.norm(H0[ix[b]] - H0[ix[a]]), np.linalg.norm(H0[ix[c]] - H0[ix[b]])
        d = T - A; far = np.linalg.norm(d); info["reach_" + tag] = far / (la + lb); dist = min(max(far, abs(la - lb) * 1.05), (la + lb) * .9985); u = d / far
        pole = np.asarray(pole, float); pole = unit(pole - u * (pole @ u)); x = (la * la + dist * dist - lb * lb) / (2 * dist); h = math.sqrt(max(0, la * la - x * x))
        K, T = A + u * x + pole * h, A + u * dist; r = rest_pole(a, b, c)
        for bone, p, q, nxt in ((a, A, K, b), (b, K, T, c)): D[bone] = frame(q - p, pole) @ frame(H0[ix[nxt]] - H0[ix[bone]], r).T
        info["bend_" + tag] = 180 - math.degrees(math.acos(max(-1, min(1, unit(A - K) @ unit(T - K))))); pos[b], pos[c] = K, T
        return T

    for sd in "lr":
        out = np.array([1., 0, 0]) if sd == "l" else np.array([-1., 0, 0])
        # leg: the ball of the foot is where the pose says, the heel comes up around it
        th, ca, fo, ba = (f"{b}_{sd}" for b in ("thigh", "calf", "foot", "ball")); A = place(th); x, y, toe, lift, heel = P["foot_" + sd]
        Fz = rz(-toe); Ft = Fz @ rx(heel); hb, hf = H0[ix[ba]], H0[ix[fo]]; mid = (hb[1] + hf[1]) / 2
        ball = np.array([x, y, hb[2] + lift]) + Fz @ np.array([0, hb[1] - mid, 0]); T = ball + Ft @ (hf - hb)
        kn = P.get("knee_" + sd); pole = np.array(kn, float) if kn is not None else Fz @ np.array([0, -1., 0]) + D["pelvis"] @ np.array([0, -.45, 0]) + np.array([0, 0, .15])
        fr = float(P.get("free_" + sd, 0.)); T = T * (1 - fr) + np.array([x, y, lift]) * fr      # free: the foot hangs from the shin, x y lift is the ankle
        eg = P.get("edge_" + sd)
        if eg is not None:      # a wheel shoe: the whole boot rolls (to the rider's own left) and tips (heel up) on its wheels
            on = np.array([x, y, lift + SKATE]) + Fz @ np.array([0, -.115 if eg[1] > 0 else .115, 0]); turn = Fz @ rx(eg[1]) @ ry(eg[0]) @ Fz.T; T, Ft = on + turn @ (T - on), turn @ Ft
        T = ik(th, ca, fo, A, T, pole, "leg_" + sd); Ft = part(Ft, D[ca] @ rx(24), fr); D[fo] = Ft; D[ba] = part(Fz @ rx(P.get("toes_" + sd, 0.)), Ft, fr) if eg is None else Ft
        shin = pos[ca] - pos[fo]; info["ankle_" + sd] = 90 - math.degrees(math.acos(unit(shin) @ (Ft @ np.array([0, -1., 0]))))
        # arm: the collar bone gives a little where the arm goes
        cl, ua, la, ha = (f"{b}_{sd}" for b in ("clavicle", "upperarm", "lowerarm", "hand")); place(cl); C = D["spine_03"]; sh = P.get("shrug_" + sd, (0., 0.))
        def shoulder(up, fore):
            D[cl] = C @ about([0, 1., 0], up * (-1 if sd == "l" else 1)) @ rz(-fore if sd == "l" else fore); return place(ua)
        A = shoulder(*sh); held = P.get("hip_" + sd, P.get("rib_" + sd)); palm = P.get("palm_" + sd)
        if held is not None:    # a hand that belongs to the hips or the chest: wrist, finger direction and palm in the axes of the rest pose, from that joint
            bn = "pelvis" if P.get("hip_" + sd) is not None else "spine_03"; held = np.array(held, float); P = {**P, "hand_" + sd: pos[bn] + D[bn] @ held[:3]}; palm = np.concatenate([D[bn] @ held[3:6], D[bn] @ held[6:9]])
        T = np.array(P["hand_" + sd], float) if P.get("hand_" + sd) is not None else A + np.array(P["arm_" + sd], float)
        way = C.T @ unit(T - A); up = float(np.clip((way[2] + .55) * 17, -4, 24)); fore = float(np.clip((-way[1] - .15) * 14, -12, 12)); A = shoulder(sh[0] + up, sh[1] + fore)
        if P.get("hand_" + sd) is None: T = A + np.array(P["arm_" + sd], float)
        el = P.get("elbow_" + sd); pole = np.array(el, float) if el is not None else C @ (out * .55 + np.array([0, .9, 0])) + np.array([0, 0, -.35])
        ik(ua, la, ha, A, T, pole, "arm_" + sd); fore0 = D[la]; ax = unit(H0[ix[ha]] - H0[ix[la]])
        if palm is not None:
            q = np.array(palm, float); f, ac, pm = HAND[sd]; hd = frame(q[:3], q[3:]) @ frame(f, pm).T
        else:
            fl, dv, tw = P.get("wrist_" + sd, (0., 0., 0.)); f, ac, pm = HAND[sd]; s = 1 if sd == "l" else -1
            hd = fore0 @ about(ax, tw * s) @ about(np.cross(f, pm), fl) @ about(pm, dv * s)
        tw = swing_twist(fore0.T @ hd, ax); D[la] = fore0 @ about(ax, tw * .55); D[ha] = hd; info["twist_" + sd] = tw; info["wrist_" + sd] = axis_angle(D[la].T @ hd)[1]
        fingers(sd, P.get("grip_" + sd, "relax"), D)
    G = np.zeros((len(names), 4, 4))
    for i, n in enumerate(names):
        q = parent[i]; d = D[n]; at = np.array(P["p"], float) if n == "pelvis" else (H0[i] if q < 0 else (G[q] @ np.append(H0[i], 1))[:3])
        G[i] = np.eye(4); G[i, :3, :3] = d; G[i, :3, 3] = at - d @ H0[i]
    return G


# ---------------------------------------------------------------- moving poses
def grip_of(v): return np.array(GRIP[v] if isinstance(v, str) else v, float)
def through(keys, loop=False):
    """keys = [(phase, pose), ...]; a smooth walk through them.  Missing entries keep the value of the key before."""
    full, last = [], {}
    for _, k in keys: last = {**last, **{a: (grip_of(b) if a.startswith("grip") else np.array(b, float)) for a, b in k.items()}}; full.append(last)
    for i in range(len(full) - 2, -1, -1): full[i] = {**full[i + 1], **full[i]}
    ts = np.array([t for t, _ in keys]); tab = {}
    for a in full[0]:
        ys = np.array([k[a] for k in full])
        if loop: t = np.concatenate([ts - 1, ts, ts + 1]); tab[a] = PchipInterpolator(t, np.concatenate([ys] * 3))
        else: tab[a] = PchipInterpolator(ts, ys) if len(ts) > 1 else (lambda _, y=ys[0]: y)
    return lambda t: {a: f(t) for a, f in tab.items()}

def sway(pose, **amp):
    """A still pose brought to life: amp[name] = (per-component amplitude, cycles, phase) or a list of them."""
    base = {k: (grip_of(v) if k.startswith("grip") else np.array(v, float)) for k, v in pose.items()}
    def at(t):
        out = dict(base)
        for k, w in amp.items():
            for a, n, ph in (w if isinstance(w, list) else [w]): out[k] = out[k] + np.array(a, float) * math.sin(2 * math.pi * (n * t + ph))
        return out
    return at

FL, FR = (.0, -.285, 48, 0, 0), (.0, .275, 78, 0, 0)      # where the feet stand while riding

CRUISE = dict(p=(.085, .045, .775), pelvis=(-60, 18, 0), chest=(-34, 30, 0), head=(-4, 4, 0), foot_l=FL, foot_r=FR,
              arm_l=(.13, -.17, -.42), arm_r=(-.20, .03, -.43), grip_l="relax", grip_r="relax")
TUCK = dict(p=(.085, .115, .50), pelvis=(-30, 62, 0), chest=(-8, 86, 0), head=(0, 8, 0), foot_l=FL, foot_r=(.0, .255, 66, 0, 16),
            knee_l=(-.35, -1, .5), knee_r=(-.25, -1, -.1), hand_l=(.105, .085, .675), hand_r=(.035, .105, .685), elbow_l=(1, .1, .3), elbow_r=(-1, .1, .3), grip_l="clasp", grip_r="clasp")
HEEL = dict(p=(.245, .035, .60), pelvis=(-66, 30, 6), chest=(-38, 40, -10), head=(6, 6, 6), foot_l=FL, foot_r=FR,
            arm_l=(.30, -.10, -.34), arm_r=(-.31, -.24, -.27), grip_l="relax", grip_r="relax")
TOE = dict(p=(-.13, .035, .70), pelvis=(-78, 0, 2), chest=(-50, 16, 9), head=(-10, 4, -5), foot_l=FL, foot_r=(.0, .275, 74, 0, 12),
           knee_l=(-.55, -1, 0), knee_r=(-.8, -.75, 0), arm_l=(.28, -.24, -.29), arm_r=(-.23, .24, -.34), grip_l="relax", grip_r="relax")
SLIDE_H = dict(p=(.36, .125, .262), pelvis=(-54, 30, 18), chest=(-20, 46, 44), head=(-34, 6, 6), foot_l=FL, foot_r=FR,
               hand_l=(.60, .075, -.06), arm_r=(-.33, -.12, .26), elbow_l=(.2, .8, .55), palm_l=(.92, .38, -.27, 0, 0, -1), grip_l="flat", grip_r="soft")
SLIDE_T = dict(p=(-.225, .115, .335), pelvis=(-90, 48, 14), chest=(-51, 74, 28), head=(18, 4, 0), foot_l=(.0, -.285, 52, 0, 0), foot_r=(.0, .255, 66, 0, 28),
               knee_l=(-.4, -1, .5), knee_r=(-.3, -1, -.4), hand_l=(-.52, -.085, -.06), arm_r=(.05, .34, .33), elbow_l=(-.2, -.91, -.35), palm_l=(-.77, .64, -.27, 0, 0, -1), grip_l="flat", grip_r="soft")
BRAKE = dict(p=(.035, .005, .905), pelvis=(-38, 2, 0), chest=(-10, 2, 0), head=(0, 3, 0), foot_l=FL, foot_r=FR,
             arm_l=(.51, -.03, .02), arm_r=(-.51, .05, .02), elbow_l=(0, .5, -1), elbow_r=(0, .5, -1), palm_l=(1, -.1, .1, 0, -1, -.25), palm_r=(-1, 0, .1, 0, -1, -.25), grip_l="spread", grip_r="spread")

PUSH_L = (.0, -.27, 20, 0, 0); GR = ROAD
PUSH = [
    (.00, dict(p=(-.05, -.17, .79), pelvis=(-20, 22, 0), chest=(-14, 36, 0), head=(0, 4, 0), foot_l=PUSH_L, foot_r=(-.20, -.02, 8, .05, 10), arm_l=(.20, .10, -.46), arm_r=(-.20, -.20, -.42), grip_l="relax", grip_r="relax")),
    (.14, dict(p=(-.055, -.18, .775), pelvis=(-14, 24, 0), chest=(-20, 38, 0), foot_r=(-.205, -.36, 6, .02, -14), arm_l=(.18, .20, -.43), arm_r=(-.17, -.28, -.36))),
    (.24, dict(p=(-.06, -.18, .75), pelvis=(-12, 27, 0), chest=(-21, 41, 0), foot_r=(-.205, -.40, 5, GR, 0), arm_l=(.18, .23, -.41), arm_r=(-.16, -.30, -.34))),
    (.40, dict(p=(-.06, -.21, .73), pelvis=(-15, 31, 0), chest=(-16, 45, 0), foot_r=(-.205, -.06, 5, GR, 2), arm_l=(.20, .06, -.45), arm_r=(-.20, -.14, -.44))),
    (.54, dict(p=(-.055, -.25, .745), pelvis=(-22, 34, 0), chest=(-8, 47, 0), foot_r=(-.205, .24, 5, GR, 32), arm_l=(.17, -.16, -.43), arm_r=(-.22, .12, -.43))),
    (.66, dict(p=(-.05, -.24, .775), pelvis=(-28, 32, 0), chest=(-4, 44, 0), foot_r=(-.205, .46, 6, .0, 58), arm_l=(.15, -.28, -.36), arm_r=(-.21, .24, -.40))),
    (.80, dict(p=(-.045, -.20, .795), pelvis=(-26, 27, 0), chest=(-6, 40, 0), foot_r=(-.20, .36, 8, .10, 46), arm_l=(.16, -.22, -.40), arm_r=(-.20, .16, -.43))),
    (.91, dict(p=(-.047, -.18, .797), pelvis=(-23, 24, 0), chest=(-10, 37, 0), foot_r=(-.20, .16, 8, .09, 28), arm_l=(.18, -.06, -.45), arm_r=(-.20, -.02, -.46))),
]
BAIL = [
    (.00, CRUISE | dict(shrug_l=(0, 0), shrug_r=(0, 0), free_l=0, free_r=0, knee_l=(-.7, -1, .2), knee_r=(-1, -.6, .2), elbow_l=(.6, .9, -.35), elbow_r=(-1, .7, -.35))),
    (.15, dict(p=(-.04, -.20, .73), pelvis=(-40, 40, 0), chest=(-18, 58, 0), head=(0, -4, 0), foot_l=(.02, -.27, 40, 0, 24), foot_r=(-.20, -.10, 20, .06, 14), knee_r=(-.3, -1, .3), knee_l=(-.4, -1, .1), arm_l=(.38, -.22, -.08), arm_r=(-.38, -.14, .02), grip_l="spread", grip_r="spread")),
    (.30, dict(p=(-.10, -.52, .56), pelvis=(-26, 52, 6), chest=(-20, 76, 8), head=(0, 4, 0), foot_l=(.06, -.16, 25, .02, 56), foot_r=(-.20, -.74, 8, ROAD, 0), arm_l=(.20, -.44, -.14), arm_r=(-.34, -.32, .10), elbow_l=(1, .2, .3), elbow_r=(-1, .2, .3))),
    (.46, dict(p=(-.12, -.88, .37), pelvis=(-48, 62, 38), chest=(-52, 78, 50), head=(-30, 40, 30), foot_l=(.10, -.30, .22, .34, 60), free_l=1, foot_r=(-.20, -.66, 8, -.02, 55), arm_l=(.02, -.38, -.22), arm_r=(-.30, -.34, .10))),
    (.62, dict(p=(-.14, -1.14, .22), pelvis=(-74, 50, 74), chest=(-84, 58, 84), head=(-74, 40, 62), foot_l=(-.02, -.62, 0, .50, 0), foot_r=(-.26, -.62, 0, .16, 0), free_r=1, knee_l=(-1, -.2, .3), knee_r=(-1, -.1, .1), arm_l=(-.26, -.26, -.05), arm_r=(-.42, -.10, .08), elbow_l=(.3, -1, .2), elbow_r=(-.2, .3, 1))),
    (.80, dict(p=(-.16, -1.26, .115), pelvis=(-92, 30, 84), chest=(-98, 34, 76), head=(-92, 24, 80), foot_l=(-.20, -.56, 0, -.02, 0), foot_r=(-.42, -.70, 0, .06, 0), arm_l=(-.34, -.26, .05), shrug_l=(24, 14), arm_r=(-.40, .02, -.16), grip_l="relax", grip_r="relax")),
    (1.0, dict(p=(-.16, -1.29, .085), pelvis=(-94, 24, 85), chest=(-100, 26, 76), head=(-94, 16, 84), foot_l=(-.12, -.52, 0, -.045, 0), foot_r=(-.40, -.68, 0, -.03, 0), arm_l=(-.34, -.28, .03), arm_r=(-.38, .06, -.29))),
]
CHEER = [
    (.00, dict(p=(.02, .00, .865), pelvis=(-46, 4, 0), chest=(-22, 0, 3), head=(-8, -10, 4), foot_l=FL, foot_r=FR, arm_l=(.24, -.10, .42), arm_r=(-.26, .02, .42), elbow_l=(1, .1, -.4), elbow_r=(-1, .3, -.4), wrist_l=(-16, 0, 0), wrist_r=(-16, 0, 0), grip_l="fist", grip_r="fist")),
    (.25, dict(p=(.03, .01, .815), pelvis=(-48, 12, 0), chest=(-24, 14, 0), head=(-6, 2, 0), arm_l=(.27, -.18, .28), arm_r=(-.28, -.05, .28))),
    (.50, dict(p=(.02, -.005, .875), pelvis=(-44, 2, 0), chest=(-20, -4, -4), head=(-8, -14, -5), arm_l=(.22, -.08, .44), arm_r=(-.24, .04, .43))),
    (.75, dict(p=(.03, .01, .82), pelvis=(-46, 11, 0), chest=(-22, 12, 0), head=(-6, 0, 0), arm_l=(.28, -.16, .30), arm_r=(-.27, -.06, .27))),
]
IDLE_P = dict(p=(-.405, .03, .853), pelvis=(-26, 0, -6), chest=(-14, 6, 5), head=(-10, 4, 3), foot_l=(-.36, .0, 10, ROAD, 0), foot_r=(-.60, -.10, 40, ROAD, 0), knee_r=(-.6, -1, 0),
              arm_l=(.115, -.05, -.485), arm_r=(-.13, -.10, -.47), shrug_l=(-3, 0), shrug_r=(-3, 0), grip_l="relax", grip_r="relax")

ACTIONS = {     # name: (seconds, pose at phase 0..1)
    "cruise": (2.0, sway(CRUISE, p=[((0, 0, -.009), 1, 0), ((.006, 0, 0), 1, .3)], chest=[((0, -1.4, 0), 1, .1), ((1.6, 0, 1.0), 1, .35)], pelvis=((1.0, .8, .6), 1, .3), arm_l=((.012, .012, .012), 1, .2), arm_r=((-.010, .014, .012), 1, .55), head=((.8, 0, 0), 1, .4))),
    "tuck": (1.0, sway(TUCK, p=[((0, 0, -.004), 1, 0), ((.003, 0, 0), 1, .3)], hand_l=((0, 0, -.003), 1, 0), hand_r=((0, 0, -.003), 1, 0), chest=((0, .7, .5), 1, .2))),
    "carve_heel": (1.0, sway(HEEL, p=((.003, 0, -.005), 1, 0), arm_l=((.006, 0, .010), 1, .2), arm_r=((0, .008, .012), 1, .5))),
    "carve_toe": (1.0, sway(TOE, p=((.003, 0, -.005), 1, 0), arm_l=((.006, 0, .012), 1, .2), arm_r=((0, .008, .010), 1, .5))),
    "slide_heel": (1.0, sway(SLIDE_H, p=((.003, 0, -.004), 2, 0), arm_r=((.008, .008, .012), 1, .2))),
    "slide_toe": (1.0, sway(SLIDE_T, p=((.003, 0, -.004), 2, 0), arm_r=((.008, .008, .012), 1, .2))),
    "airbrake": (1.0, sway(BRAKE, p=((0, 0, -.005), 1, 0), arm_l=((0, .008, .014), 2, .1), arm_r=((0, .010, .014), 2, .45), chest=((1., .8, 1.), 1, .2))),
    "push": (0.9, through(PUSH, loop=True)),
    "bail": (1.2, through(BAIL)),
    "cheer": (1.5, through(CHEER, loop=True)),
    "idle": (3.0, sway(IDLE_P, p=((.012, .004, -.002), 1, 0), pelvis=((1.5, 0, 1.0), 1, 0), chest=[((2., 0, -1.2), 1, .05), ((0, -1.1, 0), 1, .5)], head=[((13, 0, 0), 1, .85), ((3, 2, 0), 2, .2)], arm_l=((.006, .008, 0), 1, .15), arm_r=((.004, -.008, 0), 1, .2))),
}

import rider_poses2 as more       # chapter two: wheel shoes, hoverboard, launcher, shoves, how everybody stands
ACTIONS.update(more.clips(sys.modules[__name__]))


# ---------------------------------------------------------------- looking at it
def clothed(path, lod=1):
    """Vertices, faces, weights and colours of a finished rider."""
    import dk
    dk.reset(); bpy.ops.import_scene.gltf(filepath=path); ob = next(o for o in bpy.data.objects if o.name.endswith(f"_LOD{lod}")); me = ob.data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
    w = np.zeros((len(v), len(names))); g = [ix.get(a.name, ix["head"]) for a in ob.vertex_groups]; col = np.full((len(v), 4), .5); tone = dict(shirt=(.82, .79, .72), pants=(.22, .30, .48), skin=(.62, .40, .28), hair=(.15, .1, .07), shoes=(.45, .25, .12), glove=(.10, .10, .11), helmet=(.75, .2, .1))
    for a in me.vertices:
        for k in a.groups: w[a.index, g[k.group]] += k.weight
    f = [tuple(a.vertices) for a in me.polygons]; mats = [m.name.lower() for m in me.materials]
    for a in me.polygons:
        c = next((x for n, x in tone.items() if n in mats[a.material_index]), None)
        if c: col[list(a.vertices), :3] = c
    print("clothed", ob.name, len(v), "z", v[:, 2].min().round(3), v[:, 2].max().round(3), mats); rg = next(o for o in bpy.data.objects if o.type == "ARMATURE"); H = np.array([(rg.matrix_world @ rg.data.bones[n].head_local)[:] for n in names]); return v, f, w / np.maximum(w.sum(1, keepdims=True), 1e-9), col, H

def sheet(out, wanted, model=None, cell=(340, 330)):
    import dk
    from mathutils import Vector
    if model: v0, f0, w0, col, HB = clothed(model)
    dk.reset(); sc = bpy.context.scene; top = np.array([names[k] for k in W.argmax(1)]); c0 = col if model else None; col = np.zeros((len(V), 4)); col[:] = (.62, .40, .28, 1)
    def paint(cond, c): col[cond, :3] = c
    st = lambda *a: np.array([t.startswith(a) for t in top])
    paint(st("spine", "clavicle", "upperarm"), (.82, .79, .72)); paint(st("thigh", "calf", "pelvis"), (.20, .28, .46)); paint(np.array([t in ("thigh_r", "calf_r") for t in top]), (.34, .44, .62))
    paint(st("foot", "ball"), (.45, .25, .12)); paint(st("hand", "thumb", "index", "middle", "ring", "pinky"), (.10, .10, .11)); paint((top == "head") & (V[:, 2] > V[:, 2].max() - .125), (.75, .2, .1))
    if not model: v0, f0, w0, c0 = V, F.tolist(), W, col
    ob = dk.mesh_from_arrays("body", v0.tolist(), f0); me = ob.data; c = me.color_attributes.new("c", "FLOAT_COLOR", "POINT"); c.data.foreach_set("color", c0.astype(np.float32).ravel()); me.color_attributes.active_color = c
    def box(lo, hi, rgb):
        x, y, w = zip(lo, hi); v = [(a, b, d) for a in x for b in y for d in w]; o = dk.mesh_from_arrays("b", v, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], smooth=False)
        a = o.data.color_attributes.new("c", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.tile([*rgb, 1], 8).astype(np.float32)); o.data.color_attributes.active_color = a
    box((-.1225, -.47, -.012), (.1225, .47, 0), (.65, .45, .2)); box((-3, -4, ROAD - .02), (3, 3, ROAD), (.30, .31, .33))
    for y in (-.30, .30): box((-.12, y - .035, ROAD), (.12, y + .035, ROAD + .07), (.8, .25, .1))
    sc.render.engine = "BLENDER_WORKBENCH"; sh = sc.display.shading; sh.light = "STUDIO"; sh.color_type = "VERTEX"; sh.show_cavity = True; sh.show_shadows = True; sh.background_type = "VIEWPORT"; sh.background_color = (.6, .66, .72)
    sc.render.resolution_x, sc.render.resolution_y = cell; sc.render.image_settings.file_format = "PNG"; cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 50; cam.data.sensor_width = 36
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (cell[0] * 4, cell[1] * len(wanted))); tmp = os.path.join(os.environ["DK_WORK"], "_cell.png")
    for r, w in enumerate(wanted):
        two = [(n, ACTIONS[n][1](float(ph or 0))) for n, _, ph in (x.partition("@") for x in w.split("+"))]; n, pose = two[-1]; G = solve(pose) if len(two) == 1 else halfway(two[0][1], pose); G = onto(G, HB) if model else G; me.vertices.foreach_set("co", R.skin(v0, w0, G).astype(np.float32).ravel()); me.update()
        cx, cy = float(pose["p"][0]) * .6, float(pose["p"][1]) if n in ("bail", "idle") else 0
        for k, e in enumerate(((cx, cy + 3.0, 1.18), (cx + 3.0, cy, .9), (cx - 3.0, cy, .9), (cx - 1.7, cy - 2.4, 1.1))):
            e = Vector(e); cam.location = e; cam.rotation_euler = (Vector((cx, cy, .80 if n in ("airbrake", "cheer") else .62)) - e).to_track_quat("-Z", "Y").to_euler(); sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); img.paste(Image.open(tmp).convert("RGB"), (k * cell[0], r * cell[1]))
        ImageDraw.Draw(img).text((6, 4 + r * cell[1]), w + "   behind | heel side | toe side | front", fill=(0, 0, 0))
    img.save(out); print("sheet", out)

def onto(G, H, k=None):
    """The same bone turns on another body with joints H, the way the game does it: hips scaled by the leg length."""
    k = k or (H[ix["thigh_l"], 2] - H[ix["foot_l"], 2]) / (H0[ix["thigh_l"], 2] - H0[ix["foot_l"], 2]); O = np.zeros_like(G)
    for i in range(len(names)):
        q = parent[i]; at = H[i] if q < 0 else H[i] + ((G[i] @ np.append(H0[i], 1))[:3] - H0[i]) * k if i == 1 else (O[q] @ np.append(H[i], 1))[:3]
        O[i] = np.eye(4); O[i, :3, :3] = G[i, :3, :3]; O[i, :3, 3] = at - G[i, :3, :3] @ H[i]
    return O

def balance(G):
    """Centre of mass from the usual segment shares."""
    at = lambda n: (G[ix[n]] @ np.append(H0[ix[n]], 1))[:3]; c = .20 * at("pelvis") + .30 * (at("spine_03") + at("neck_01")) / 2 + .08 * (at("head") + G[ix["head"], :3, 2] * .08)
    for sd in "lr": c = c + .10 * (at(f"thigh_{sd}") * .57 + at(f"calf_{sd}") * .43) + .046 * (at(f"calf_{sd}") * .57 + at(f"foot_{sd}") * .43) + .014 * at(f"ball_{sd}") + .028 * (at(f"upperarm_{sd}") + at(f"lowerarm_{sd}")) / 2 + .022 * at(f"hand_{sd}")
    return c

def report(only=None):
    ref = local(solve(ACTIONS["cruise"][1](0.)))
    for n, (T, f) in ACTIONS.items():
        if only and n not in only: continue
        for ph in ((0.,) if n not in ("push", "bail", "cheer") else np.linspace(0, 1, 8)[:-1] if n != "bail" else np.linspace(0, 1, 8)):
            i = {}; G = solve(f(ph), i); v = R.skin(V, W, G); q = local(G); tr = [(math.degrees(2 * math.acos(min(1, abs(a @ b)))), names[k]) for k, (a, b) in enumerate(zip(q, ref))]; tr.sort(reverse=True)
            print(f"{n}@{ph:.2f} com {balance(G).round(2)} low {v[:, 2].min():.3f} neck {i['neck']:.0f} | leg L {i['reach_leg_l']:.2f} R {i['reach_leg_r']:.2f} bend {i['bend_leg_l']:.0f} {i['bend_leg_r']:.0f} ankle {i['ankle_l']:.0f} {i['ankle_r']:.0f} | arm L {i['reach_arm_l']:.2f} R {i['reach_arm_r']:.2f} bend {i['bend_arm_l']:.0f} {i['bend_arm_r']:.0f} twist {i['twist_l']:.0f} {i['twist_r']:.0f} wrist {i['wrist_l']:.0f} {i['wrist_r']:.0f} | far {' '.join(f'{b}:{a:.0f}' for a, b in tr[:3])}")


# ---------------------------------------------------------------- keys and export
def local(G):
    """Bone-local turns as unit quaternions (w, x, y, z)."""
    from mathutils import Matrix
    out = []
    for i in range(len(names)):
        q = parent[i]; rest = M[i][:3, :3]; world = G[i][:3, :3] @ rest
        b = rest.T @ world if q < 0 else (M[q][:3, :3].T @ rest).T @ ((G[q][:3, :3] @ M[q][:3, :3]).T @ world)
        out.append(np.array(Matrix(b.tolist()).to_quaternion()))
    return np.array(out)

def halfway(a, b, t=.5):
    """What the game shows while it blends pose a into pose b: bone-local turns mixed, hips moved in a line."""
    from mathutils import Quaternion
    A, B = solve(a), solve(b); qa, qb = local(A), local(B); G = np.zeros_like(A); hip = np.append(H0[1], 1)
    for i in range(len(names)):
        k = qa[i] * (1 - t) + qb[i] * (t if qa[i] @ qb[i] > 0 else -t); m = np.array(Quaternion(k / np.linalg.norm(k)).to_matrix()); q = parent[i]; rest = M[i][:3, :3]
        d = rest @ m @ rest.T if q < 0 else G[q][:3, :3] @ rest @ m @ rest.T
        at = H0[i] if q < 0 else ((A[1] @ hip) * (1 - t) + (B[1] @ hip) * t)[:3] if i == 1 else (G[q] @ np.append(H0[i], 1))[:3]
        G[i] = np.eye(4); G[i, :3, :3] = d; G[i, :3, 3] = at - d @ H0[i]
    return G

def build():
    import dk
    from mathutils import Matrix
    dk.reset(); bpy.context.scene.render.fps = 30; arm = bpy.data.armatures.new("rig"); rig = bpy.data.objects.new("rig", arm); bpy.context.scene.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT")
    for i, n in enumerate(names):
        e = arm.edit_bones.new(n); e.length = float(L[i]); e.matrix = Matrix(M[i].tolist()); e.parent = arm.edit_bones[names[parent[i]]] if parent[i] >= 0 else None
    bpy.ops.object.mode_set(mode="OBJECT"); ob = dk.mesh_from_arrays("rider_anim_LOD0", [(0, 0, 0), (.001, 0, 0), (0, 0, .001)], [(0, 1, 2)]); ob.data.uv_layers.new(name="UVMap")
    for i, n in enumerate(names):
        g = ob.vertex_groups.new(name=n)
        if i in (0, 1, 2): g.add([i], 1.0, "REPLACE")
    ob.data.materials.append(dk.material("none", color=(.5, .5, .5))); ob.parent = rig; md = ob.modifiers.new("rig", "ARMATURE"); md.object = rig; rig.animation_data_create(); at0 = Matrix(M[1].tolist())
    for b in rig.pose.bones: b.rotation_mode = "QUATERNION"
    for name, (T, f) in ACTIONS.items():
        act = bpy.data.actions.new(name); act.use_fake_user = True; rig.animation_data.action = act; n = round(T * 30); step = 1 if name in ("push", "bail", *more.QUICK) else 3 if n % 3 == 0 else 1; frames = np.arange(0, n + 1, step); Q, P = [], []
        for fr in frames:
            G = solve(f(fr / n)); q = local(G); q = q if not Q else q * np.where((q * Q[-1]).sum(1) < 0, -1, 1)[:, None]; Q.append(q)
            up = Matrix(G[0].tolist()) @ Matrix(M[0].tolist()); rel = (Matrix(M[0].tolist()).inverted() @ at0).inverted() @ (up.inverted() @ (Matrix(G[1].tolist()) @ at0)); P.append(rel.to_translation())
        Q = np.array(Q)
        for i, b in enumerate(names):
            pb = rig.pose.bones[b]
            for k, fr in enumerate(frames):
                pb.rotation_quaternion = Q[k, i]; pb.keyframe_insert("rotation_quaternion", frame=float(fr))
                if b == "pelvis": pb.location = P[k]; pb.keyframe_insert("location", frame=float(fr))
    rig.animation_data.action = bpy.data.actions["cruise"]; path = dk.export_glb("rider_anim.glb", [rig, ob], animations=True); more.tidy(path, {k: a[0] for k, a in ACTIONS.items()}); dk.save_blend("rider_anim.blend")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--sheet"]: sheet(a[1], [x for x in a[2:] if not x.endswith(".glb")], next((x for x in a if x.endswith(".glb")), None))
    elif a[:1] == ["--check"]: report(a[1:])
    else: build()
