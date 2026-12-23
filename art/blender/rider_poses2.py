"""Chapter two of the riding poses: wheel shoes, hoverboard, launcher, shoves, signals and the way every character stands.
Filled into ACTIONS of rider_poses.py, which solves, checks and exports them; the language of a pose is explained there.  New words:

  edge_l = (roll, tip)      wheel shoe: the boot rolls to the rider's own left and tips (heel up +, toes up -) about its wheels
  hip_l = 9 numbers         wrist, finger direction, palm direction, in the axes of the rest pose, measured from the pelvis joint
  rib_l                     the same from the joint spine_03

  /opt/blenv/bin/python art/blender/rider_poses2.py --sheet out.png [a|b|file.glb] aim aim/sk_glide cruise+hv_tuck sk_stride@.25 ...
      name@phase, a+b halfway in the blend, up/low = upper body of the one over the legs of the other
  ... --check [a|b] [names]       hands and legs inside the body, reach, joints, turns against the stance the clip is blended with
  ... --grip                      right hand and launcher grip of aim and fire in numbers
Wheel shoes roll on z = -0.095, everything else on the deck z = 0 with the road at -0.118.
"""
import math, os, sys
import numpy as np

UPPER = ("aim", "fire", "shove_l", "shove_r", "cast", "signal")
NEW = ("sk_", "hv_", "leap", "struck", "stomp", "style_", *UPPER)
QUICK = {"sk_stride", "struck", "stomp", "style_3", "style_7", *UPPER[1:]}          # keyed on every frame
GRIP_AT = (.082, .030)          # middle of a closed hand: so far along the fingers and out of the palm from the wrist
FRONT = .304                    # middle of the front hand ahead of the middle of the rear one, both 37 mm under the origin of the launcher
HELD = (0, -.004, .037)         # from the middle of the right hand to the origin of the launcher (gear.py: barrel axis 85 mm over the origin, pad -0.345 .. -0.156)

def grip15(g, P):
    g = np.array(P.GRIP[g] if isinstance(g, str) else g, float)
    if len(g) == 15: return g
    more = (.80, 1., 1.10, 1.18) if g[0] > 0 else (1., 1., 1., 1.); return np.concatenate([[*(g[:3] * m)] for m in more] + [g[3:]])
TWO = (-4, 2, 0, -4, 2, 0, 78, 92, 55, 82, 94, 58, 7, 40, 40)          # index and middle finger up, the rest closed
POINT = (-2, 2, 0, 74, 92, 55, 80, 94, 58, 84, 94, 58, 0, 36, 40)
TRIGGER = (24, 38, 24, 54, 78, 42, 58, 82, 46, 60, 84, 48, 0, 26, 26)
POST = (52, 74, 38, 56, 78, 42, 60, 80, 44, 62, 82, 46, 0, 26, 30)
HIP = (10, 22, 14, 13, 26, 16, 16, 28, 18, 18, 30, 18, 3, -30, 0)       # fingers lie around the hip, thumb behind
POCKET = (24, 30, 18, 28, 34, 20, 32, 36, 22, 36, 38, 22, 1, -6, 6)

NAT = "in line with the forearm"

def mirror(p):
    """Left becomes right."""
    out = {}
    for k, v in p.items():
        base, sd = (k[:-2], k[-2:]) if k[-2:] in ("_l", "_r") else (k, ""); n = base + {"_l": "_r", "_r": "_l", "": ""}[sd]
        if base in ("grip", "wrist", "shrug", "free", "toes") or v is None or v is NAT: out[n] = v; continue
        v = np.array(v, float).copy(); flip = dict(pelvis=(0, 2), chest=(0, 2), head=(0, 2), foot=(0, 2), palm=(0, 3), hip=(0, 3, 6), rib=(0, 3, 6)).get(base, (0,))
        for i in flip: v[i] = -v[i]
        out[n] = v
    return out

def clips(P):
    CR, FL, FR, ROAD = P.CRUISE, P.FL, P.FR, P.ROAD
    norm = lambda p: {k: grip15(v, P) if k.startswith("grip") else v for k, v in p.items()}
    sway = lambda pose, **amp: P.sway(norm(pose), **amp)
    def through(keys, loop=False):
        """P.through, where palm_ = NAT leaves the hand in line with its forearm."""
        out, last = [], {}
        if not loop: keys = [keys[0], (keys[0][0] + .035, {}), *keys[1:-1], (keys[-1][0] - .035, keys[-1][1]), (keys[-1][0], {})]      # a single action starts and ends softly
        for t, k in keys:
            k = norm(k); last = {**last, **k}; open_ = [a for a, b in k.items() if b is NAT]
            if open_:
                G = P.solve({a: b for a, b in last.items() if not (a.startswith("palm") and b is NAT)})
                for a in open_: f0, _, pm = P.HAND[a[-1]]; g = G[P.ix["hand_" + a[-1]], :3, :3]; k[a] = last[a] = np.concatenate([g @ f0, g @ pm])
            out.append((t, k))
        return P.through(out, loop)
    flip = lambda f: (lambda t: mirror(f(t)))
    A = {}

    # ------------------------------------------------------------ wheel shoes
    feet = dict(edge_l=(0, 0), edge_r=(0, 0))
    GLIDE = feet | dict(p=(0, .085, .815), pelvis=(0, 20, 0), chest=(-3, 25, 0), head=(0, 5, 0), foot_l=(.105, -.085, -5, 0, 0), foot_r=(-.115, .085, 6, 0, 0), knee_l=(.12, -1, 0), knee_r=(-.12, -1, 0),
                        arm_l=(.17, -.17, -.40), arm_r=(-.19, -.02, -.43), grip_l="relax", grip_r="relax")
    A["sk_glide"] = 2.0, sway(GLIDE, p=[((.034, 0, 0), 1, 0), ((0, 0, -.010), 2, .1)], pelvis=((2.5, 1.0, 3.0), 1, .02), chest=((-3.5, 1.2, 3.5), 1, .06), head=((1.5, 0, -1.5), 1, 0), edge_l=((3.5, 0), 1, 0), edge_r=((3.5, 0), 1, 0),
                              arm_l=((.030, -.045, .022), 1, .10), arm_r=((.030, .045, -.018), 1, .10), foot_l=((0, .022, 0, 0, 0), 1, .2), foot_r=((0, -.022, 0, 0, 0), 1, .2))

    # one leg through a whole stride; the other does the same half a stride later.  x out, y back, toes out, lift, edge (roll in, tip)
    LEG = [(.05, .045, -.075, 5, 0, 2, 0), (.16, .105, -.035, 13, 0, -7, 0), (.29, .285, .085, 24, 0, -18, 0), (.42, .500, .270, 32, 0, -27, 2), (.49, .520, .400, 30, .085, -20, 20), (.57, .330, .400, 18, .150, -8, 30),
           (.66, .130, .130, 5, .085, 0, 10), (.735, .055, -.120, 0, .012, 3, -3), (.80, .040, -.125, 0, 0, 5, 0), (.92, .035, -.100, 2, 0, 5, 0)]
    t = np.array([k[0] for k in LEG]); v = np.array([k[1:] for k in LEG]); leg = P.PchipInterpolator(np.concatenate([t - 1, t, t + 1]), np.concatenate([v] * 3))
    # an arm: far forward and across when its own leg is out, back and wide when the other one is
    ARM = [(.44, -.10, -.36, -.10), (.70, .13, -.10, -.43), (.94, .27, .34, -.24), (1.20, .17, .03, -.44)]
    t2 = np.array([k[0] for k in ARM]); v2 = np.array([k[1:] for k in ARM]); arm = P.PchipInterpolator(np.concatenate([t2 - 1, t2, t2 + 1]), np.concatenate([v2] * 3))
    def stride(t):
        s = lambda ph, n=1: math.cos(2 * math.pi * n * (t - ph)); out = dict(p=(.092 * s(.93), .135 + .012 * s(.42, 2), .725 - .022 * s(.20, 2)), pelvis=(-9 * s(.93), 38 + 2 * s(.42, 2), 6 * s(.93)), chest=(15 * s(.94), 51 + 2 * s(.45, 2), 9 * s(.95)), head=(-3 * s(.95), 10, -3 * s(.95)))
        for sd, sg, u in (("l", 1, t % 1), ("r", -1, (t + .5) % 1)):
            x, y, toe, lift, roll, tip = leg(u); a = arm(u); out |= {f"foot_{sd}": (sg * x, y, -sg * toe, lift, 0), f"edge_{sd}": (sg * roll, tip), f"arm_{sd}": (sg * a[0], a[1], a[2]), f"knee_{sd}": (sg * (.12 + .55 * x), -1, .1), f"elbow_{sd}": (sg * .8, .75, -.25), f"grip_{sd}": grip15("soft", P)}
        return out
    A["sk_stride"] = 1.0, stride

    TUCKED = feet | dict(p=(.0, .185, .545), pelvis=(-3, 64, 0), chest=(-8, 86, -3), head=(0, 14, 0), foot_l=(.10, -.115, -2, 0, 0), foot_r=(-.10, .115, 3, 0, 0), knee_l=(.10, -1, .1), knee_r=(-.10, -1, .1),
                         arm_l=(-.08, -.34, -.10), elbow_l=(1, .1, -.3), wrist_l=(0, 0, 0), grip_l="flat", rib_r=(.03, .100, -.055, .93, .10, .30, .05, .97, -.2), elbow_r=(-1, .35, .55), grip_r="soft")
    A["sk_tuck"] = 1.0, sway(TUCKED, p=[((0, 0, -.005), 1, 0), ((.006, 0, 0), 1, .3)], arm_l=((.006, .008, .010), 1, .2), chest=((.8, .8, 1.), 1, .15))

    CARVE = dict(p=(.185, .105, .665), pelvis=(16, 34, 13), chest=(27, 42, 20), head=(8, 6, 4), foot_l=(.115, -.175, -10, 0, 0), foot_r=(-.135, .125, -13, 0, 0), edge_l=(20, 0), edge_r=(17, 0), knee_l=(.42, -1, 0), knee_r=(.30, -1, 0),
                 arm_l=(.36, .16, -.26), elbow_l=(.5, 1, .1), arm_r=(-.30, -.34, -.02), elbow_r=(-1, .2, -.5), grip_l="soft", grip_r="soft")
    carve = sway(CARVE, p=((.005, 0, -.006), 1, 0), arm_l=((.004, .010, .014), 1, .2), arm_r=((0, .010, .016), 1, .5), chest=((1.2, .6, .8), 1, .2))
    A["sk_carve_l"], A["sk_carve_r"] = (1.0, carve), (1.0, flip(carve))

    STOP = dict(p=(-.045, .335, .560), pelvis=(50, 34, 20), chest=(8, 42, 4), head=(0, 4, 0), foot_l=(.045, .120, -80, 0, 0), foot_r=(-.035, -.165, -80, 0, 0), edge_l=(24, 0), edge_r=(30, 0), knee_l=(1, -.55, .2), knee_r=(1, -.75, .1),
                arm_l=(.44, .13, .06), elbow_l=(.2, .7, -.8), arm_r=(-.33, -.33, -.04), elbow_r=(-.9, .3, -.5), grip_l="spread", grip_r="spread")
    stop = sway(STOP, p=[((0, .004, -.004), 3, 0), ((.004, 0, 0), 2, .3)], chest=((1.4, .8, 1.4), 2, .1), arm_l=((.004, .012, .018), 2, .2), arm_r=((.006, .010, .016), 2, .6))
    A["sk_stop_l"], A["sk_stop_r"] = (1.0, stop), (1.0, flip(stop))

    HEELB = dict(p=(-.045, .115, .845), pelvis=(4, 2, -3), chest=(-4, 2, -4), head=(2, 4, 3), foot_l=(.115, -.300, -4, 0, 0), foot_r=(-.105, .105, 12, 0, 0), edge_l=(0, -21), edge_r=(0, 0), knee_l=(.1, -1, .2), knee_r=(-.25, -1, 0),
                 arm_l=(.46, -.13, .10), arm_r=(-.48, .06, -.02), elbow_l=(.1, .6, -1), elbow_r=(-.1, .6, -1), palm_l=(.92, -.25, .28, .15, -1, -.2), palm_r=(-.95, .02, .22, .05, -1, -.2), grip_l="spread", grip_r="spread")
    A["sk_brake"] = 1.0, sway(HEELB, p=((0, .004, -.006), 2, 0), arm_l=((0, .010, .020), 2, .1), arm_r=((0, .012, .020), 2, .45), chest=((1.4, 1., 1.4), 1, .2), edge_l=((0, 1.2), 3, 0))

    # waiting: the weight on one leg, the other shoe rolls to and fro
    WAIT = feet | dict(p=(.050, .055, .880), pelvis=(4, 3, 5), chest=(-3, 7, -5), head=(5, 5, -2), foot_l=(.115, .03, -12, 0, 0), foot_r=(-.115, -.05, 8, 0, 0), knee_l=(.2, -1, 0), knee_r=(-.15, -1, 0),
                       hip_l=(.284, .005, .125, -.22, -.86, -.42, -.96, .16, -.10), elbow_l=(1, .55, .1), grip_l=HIP, arm_r=(-.16, -.07, -.475), grip_r="relax")
    A["sk_idle"] = 3.0, sway(WAIT, foot_r=((0, .105, 0, 0, 0), 1, 0), p=((.006, .012, -.004), 1, .05), pelvis=((2., 0, 1.), 1, .02), chest=[((-2, 0, -1.), 1, .1), ((0, -1.1, 0), 1, .5)], head=[((13, 0, 0), 1, .8), ((3, 2, 0), 2, .2)], arm_r=((.004, -.020, 0), 1, .08))

    # ------------------------------------------------------------ hoverboard: a surfer, not a longboarder
    HF, HR = (.01, -.310, 58, 0, 0), (-.005, .270, 92, 0, 0)
    HOVER = dict(p=(.055, .070, .735), pelvis=(-80, 6, 4), chest=(-58, 9, 5), head=(-6, 4, 0), foot_l=HF, foot_r=HR, knee_l=(-.75, -1, 0), knee_r=(-1, -.10, 0),
                 arm_l=(.30, -.285, -.25), elbow_l=(.4, .5, -.6), wrist_l=(-14, 0, 0), arm_r=(-.350, .310, -.165), elbow_r=(-.4, .8, .15), wrist_r=(-16, 0, 0), grip_l="soft", grip_r="soft")
    A["hv_cruise"] = 2.0, sway(HOVER, p=[((0, 0, -.022), 1, 0), ((.020, 0, 0), 1, .3), ((0, .012, 0), 1, .55)], pelvis=((2., 1.5, 2.5), 1, .3), chest=((3.5, 1.5, -4.), 1, .38), head=((-1.5, 0, 2.), 1, .4), arm_l=((.012, .016, .050), 1, .45), arm_r=((-.012, .020, -.055), 1, .52), wrist_l=((10, 0, 0), 1, .62), wrist_r=((-10, 0, 0), 1, .70))
    HTUCK = dict(p=(.115, .125, .420), pelvis=(-48, 52, 0), chest=(-34, 80, -4), head=(-4, 12, 0), foot_l=(.01, -.200, 52, 0, 0), foot_r=(-.005, .275, 82, 0, 14), knee_l=(-.10, -1, .7), knee_r=(-.9, -.5, .1),
                 hand_l=(.060, -.445, .075), palm_l=(-.22, -.90, -.36, -.04, .32, -.94), elbow_l=(1, .1, .3), arm_r=(-.25, .43, .10), elbow_r=(-.6, .5, .4), wrist_r=(-10, 0, 0), grip_l=(18, 26, 14, 2, 6, 8), grip_r="flat")
    A["hv_tuck"] = 1.0, sway(HTUCK, p=((.003, 0, -.005), 1, 0), arm_r=((.010, .004, .016), 1, .2), chest=((.6, .6, .8), 1, .2))
    DRIFT = dict(p=(.300, .070, .520), pelvis=(-74, 2, 10), chest=(-46, 12, 20), head=(-14, 6, -4), foot_l=HF, foot_r=(-.005, .270, 84, 0, 0), knee_l=(-1, -.8, .1), knee_r=(-1, -.2, .3),
                 arm_l=(.30, -.32, .20), elbow_l=(.4, .8, -.4), arm_r=(-.41, .26, .06), elbow_r=(-.3, .8, .0), wrist_l=(-16, 0, 0), wrist_r=(-16, 0, 0), grip_l="spread", grip_r="spread")
    A["hv_drift"] = 1.0, sway(DRIFT, p=((.006, 0, -.008), 1, 0), arm_l=((.008, .010, .022), 1, .2), arm_r=((.008, .010, .022), 1, .55), chest=((1.2, 0, 1.4), 1, .2))

    # ------------------------------------------------------------ whole body
    LEAP = dict(p=(.075, .055, .435), pelvis=(-66, 44, -2), chest=(-58, 74, -10), head=(-6, 2, 0), foot_l=(.0, -.275, 44, 0, 0), foot_r=(.0, .265, 88, 0, 0), knee_l=(-.45, -1, .4), knee_r=(-1, .22, .4),
                hand_r=(-.185, -.035, .075), palm_r=(.30, -.10, -.95, .95, .05, .30), elbow_r=(-1, .4, .2), grip_r="clasp", arm_l=(.30, -.03, .40), elbow_l=(.6, .8, -.2), wrist_l=(-20, 0, 0), grip_l="spread")
    A["leap"] = 1.0, sway(LEAP, p=((0, 0, -.006), 1, 0), arm_l=((.018, .012, .010), 1, .1), chest=((1.5, 0, 1.5), 1, .1), head=((2, 1, 0), 1, .3))
    A["struck"] = .8, through([
        (.00, dict(p=(.10, .03, .72), pelvis=(-54, 6, 12), chest=(-22, 0, 25), head=(-12, -4, 14), foot_l=FL, foot_r=FR, knee_l=(-.7, -1, 0), knee_r=(-1, -.6, 0), arm_l=(.40, -.10, .20), arm_r=(-.30, .10, .36), elbow_l=(.2, .9, -.3), elbow_r=(-.3, .9, -.3), grip_l="spread", grip_r="spread")),
        (.25, dict(p=(.02, .06, .68), pelvis=(-62, 24, 2), chest=(-46, 34, 2), head=(-4, 12, 4), arm_l=(.24, -.40, -.05), arm_r=(-.40, .22, .04))),
        (.50, dict(p=(-.07, .02, .71), pelvis=(-70, 22, -12), chest=(-58, 26, -24), head=(-4, 8, -14), arm_l=(.30, -.18, .36), arm_r=(-.42, -.06, -.12), foot_l=(.0, -.285, 48, 0, 9), foot_r=(.0, .275, 78, 0, 14))),
        (.75, dict(p=(.02, .00, .74), pelvis=(-58, 6, 0), chest=(-30, -4, 4), head=(-6, -8, 0), arm_l=(.44, .10, -.06), arm_r=(-.28, -.28, .24), foot_l=FL, foot_r=FR))], loop=True)
    A["stomp"] = .7, through([
        (.00, CR | dict(knee_l=(-.7, -1, .1), knee_r=(-1, -.6, .1), elbow_l=(.6, .9, -.35), elbow_r=(-1, .7, -.35))),
        (.085, dict(arm_r=(-.20, -.38, -.14), elbow_r=(-1, .5, -.4))),
        (.18, dict(p=(.05, .03, .855), pelvis=(-62, 2, 0), chest=(-46, -4, 4), head=(-6, 2, 0), arm_l=(.32, -.26, .02), arm_r=(-.24, .06, .36), elbow_r=(-1, .3, .2), foot_l=(.0, -.285, 48, 0, 10), foot_r=(.0, .275, 78, 0, 14), grip_l="soft", grip_r="fist")),
        (.32, dict(p=(.045, .03, .895), pelvis=(-66, -2, 0), chest=(-56, -10, 6), head=(-6, 6, 0), arm_l=(.38, -.28, .10), arm_r=(-.14, .06, .49), foot_l=(.0, -.285, 48, 0, 16), foot_r=(.0, .275, 78, 0, 20))),
        (.40, dict(p=(.06, .05, .70), pelvis=(-60, 24, 0), chest=(-36, 40, 0), head=(-4, 6, 0), arm_l=(.40, -.10, .14), arm_r=(-.10, -.36, .30), foot_l=FL, foot_r=FR)),
        (.455, dict(arm_r=(-.10, -.46, -.10), elbow_r=(-1, .3, .3))),
        (.51, dict(p=(.115, .095, .415), pelvis=(-52, 56, -4), chest=(-26, 88, -10), head=(-4, 26, 0), knee_l=(-.5, -1, .5), knee_r=(-1, -.3, 0), arm_l=(.32, .22, .28), elbow_l=(.2, .6, .8), hand_r=(-.060, -.045, .100), palm_r=(.10, -.30, -.95, .80, .55, -.10), elbow_r=(-1, .1, .5), foot_r=(.0, .275, 78, 0, 12))),
        (.66, dict(p=(.110, .092, .425), chest=(-26, 86, -9), head=(-4, 12, 0), arm_l=(.35, .16, .24), arm_r=(-.20, -.16, -.40))),
        (.82, dict(p=(.095, .066, .62), pelvis=(-56, 34, -2), chest=(-31, 56, -4), arm_l=(.25, -.02, -.24), arm_r=(-.27, -.05, -.40), elbow_r=(-1, .6, 0))),
        (1.0, CR | dict(knee_l=(-.7, -1, .1), knee_r=(-1, -.6, .1), elbow_l=(.6, .9, -.35), elbow_r=(-1, .7, -.35)))])
    # the fist goes from the shoulder's space to the deck's: give the whole way from the shoulder
    keys_r = A["stomp"][1]
    def stomp(t, f=keys_r):
        q = f(t); far = np.interp(t, (.43, .51, .70, .86), (0, 1, 1, 0)); hand, palm = q.pop("hand_r"), q.pop("palm_r"); i = {}
        if far > 0:
            G = P.solve(q, i); H = P.H0[P.ix["hand_r"]]; free = (G[P.ix["hand_r"]] @ np.append(H, 1))[:3]; q["hand_r"] = free + (hand - free) * P.smooth(far)
            f0, pm = P.HAND["r"][0], P.HAND["r"][2]; R0 = G[P.ix["hand_r"], :3, :3]; R1 = P.frame(palm[:3], palm[3:]) @ P.frame(f0, pm).T; R = P.part(R0, R1, P.smooth(far)); q["palm_r"] = np.concatenate([R @ f0, R @ pm])
        return q
    A["stomp"] = .7, stomp

    # ------------------------------------------------------------ upper body only, over the legs of cruise
    LOW = {k: CR[k] for k in ("p", "pelvis", "foot_l", "foot_r")}
    TUBE_R, TUBE_L = (np.array([.10, -.985, .14]), np.array([.985, .10, .10])), (np.array([-.55, -.80, .24]), np.array([-.80, .58, .12]))
    AIM = LOW | dict(chest=(-40, 15, 0), head=(-3, 6, -4), arm_r=(-.046, -.212, .002), elbow_r=(-.70, .30, -1), arm_l=(-.10, -.45, -.02), elbow_l=(.55, .3, -1), grip_r=TRIGGER, grip_l=POST)
    def held(q, back=0., up=0., tip=0.):
        """Both hands on the launcher: the rear grip where the right arm holds it, the front grip 0.30 ahead along the barrel; tip raises the muzzle about the shoulder."""
        q = dict(q); G = P.solve(q); wr = (G[P.ix["hand_r"]] @ np.append(P.H0[P.ix["hand_r"]], 1))[:3]; f, pm = P.unit(TUBE_R[0]), P.unit(TUBE_R[1]); at = wr + f * GRIP_AT[0] + pm * GRIP_AT[1]
        T = P.rx(-tip); pivot = at + np.array([0, .20, .06]); go = lambda x: pivot + T @ (x - pivot) + np.array([0, back, up])
        for sd, (f, pm), g in (("r", TUBE_R, at), ("l", TUBE_L, at + np.array([0, -FRONT, 0]))):
            f, pm = P.unit(f), P.unit(pm - P.unit(f) * (pm @ P.unit(f))); q[f"hand_{sd}"] = go(g - f * GRIP_AT[0] - pm * GRIP_AT[1]); q[f"palm_{sd}"] = np.concatenate([T @ f, T @ pm])
        return q
    aim0 = sway(AIM, chest=((.5, .7, .3), 1, .1), head=((.4, .5, 0), 1, .3), arm_r=((0, 0, .004), 1, .15))
    A["aim"] = 1.0, lambda t: held(aim0(t))
    kick = P.PchipInterpolator((0, .10, .24, .50, .78, 1.), [(0, 0, 0), (.052, .012, 6), (.076, .030, 10), (.030, .012, 4.5), (-.008, -.004, -1.2), (0, 0, 0)])
    def fire(t):
        b, u, a = kick(t); q = dict(aim0(0)); q["chest"] = q["chest"] + np.array([-110 * b, -110 * b, -30 * b]); q["head"] = q["head"] + np.array([0, -60 * b, 130 * b]); q["arm_r"] = q["arm_r"] + np.array([0, .30 * b, 0]); return held(q, .55 * b, u, a)
    A["fire"] = .45, fire

    IN = LOW | dict(chest=(-34, 30, 0), head=(-4, 4, 0), arm_l=(.13, -.17, -.42), arm_r=(-.20, .03, -.43), elbow_l=(.6, .9, -.35), elbow_r=(-1, .7, -.35), wrist_l=(0, 0, 0), wrist_r=(0, 0, 0), shrug_l=(0, 0), shrug_r=(0, 0), grip_l="relax", grip_r="relax")
    A["shove_l"] = .45, through([(0, IN),
        (.20, dict(chest=(-50, 30, -12), head=(2, 4, -4), arm_l=(-.05, -.33, -.19), elbow_l=(1, .2, -.1), arm_r=(-.28, -.06, -.30), grip_l="fist", grip_r="fist")),
        (.42, dict(chest=(-4, 22, 27), head=(6, 4, 10), arm_l=(.14, -.21, -.01), elbow_l=(1, .1, .25), shrug_l=(10, 0), arm_r=(-.22, -.24, -.20))),
        (.58, dict(chest=(-6, 22, 25), head=(6, 4, 9))), (1, IN | dict(shrug_l=(0, 0)))])
    A["shove_r"] = .45, through([(0, IN),
        (.20, dict(chest=(-52, 28, 12), head=(-8, 4, 4), arm_r=(.05, -.33, -.19), elbow_r=(-1, .2, -.1), arm_l=(.28, -.06, -.30), grip_l="fist", grip_r="fist")),
        (.42, dict(chest=(-8, 24, -27), head=(-12, 4, -10), arm_r=(-.14, -.21, -.01), elbow_r=(-1, .1, .25), shrug_r=(10, 0), arm_l=(.22, -.24, -.20))),
        (.58, dict(chest=(-10, 24, -25), head=(-12, 4, -9))), (1, IN | dict(shrug_r=(0, 0)))])
    A["cast"] = .7, through([(0, IN | dict(palm_r=NAT)),
        (.15, dict(chest=(-52, 18, -2), arm_r=(-.27, -.22, -.13), elbow_r=(-1, .7, -.5), palm_r=NAT)),
        (.28, dict(chest=(-66, 8, -4), head=(-4, 2, 0), arm_r=(-.26, .20, .20), elbow_r=(-.7, .8, .0), palm_r=NAT, arm_l=(.26, -.30, -.12), grip_r="soft", grip_l="soft")),
        (.47, dict(chest=(-6, 28, 4), head=(-2, 6, 0), arm_r=(-.15, -.485, .09), elbow_r=(-.9, .2, -.5), palm_r=(-.05, -.32, .94, .05, -.94, -.32), shrug_r=(0, 8), arm_l=(.30, .14, -.32), grip_r="spread")),
        (.66, dict(chest=(-8, 27, 4), arm_r=(-.15, -.480, .08))), (1, IN | dict(palm_r=NAT, shrug_r=(0, 0)))])
    A["signal"] = .6, through([(0, IN | dict(palm_l=NAT)),
        (.28, dict(chest=(-36, 12, 0), head=(0, 0, 4), arm_l=(.20, -.16, .34), elbow_l=(.9, .4, -.5), palm_l=(.05, -.05, 1., .1, -1, 0), grip_l=TWO)),
        (.44, dict(arm_l=(.20, -.17, .345))),
        (.64, dict(chest=(-24, 20, 4), head=(0, 4, 0), arm_l=(.17, -.485, .11), elbow_l=(.6, .3, -.8), palm_l=(.18, -.97, .10, -.35, 0, -.94), shrug_l=(0, 6))),
        (.80, dict(arm_l=(.17, -.485, .10))), (1, IN | dict(palm_l=NAT, shrug_l=(0, 0)))])

    # ------------------------------------------------------------ how everybody stands: on the road at the toe side of the board, like idle
    X, Y = -.50, .00
    def stand(**k): return dict(p=(X, Y + .03, .853), pelvis=(-8, 0, 0), chest=(-6, 5, 0), head=(-4, 4, 0), foot_l=(X + .125, Y - .02, -10, ROAD, 0), foot_r=(X - .125, Y + .01, 14, ROAD, 0), arm_l=(.115, -.05, -.485), arm_r=(-.115, -.06, -.480), grip_l="relax", grip_r="relax") | k
    breath = ((0, -1.1, 0), 1, .5); on_hip = (.284, .005, .125, -.22, -.86, -.42, -.96, .16, -.10)
    # Dax: all the weight on one leg, thumbs in the pockets, a look around
    pocket = (.264, -.135, .040, -.20, -.22, -.95, -.84, .54, .05)
    A["style_0"] = 3.0, sway(stand(p=(X - .055, Y + .045, .845), pelvis=(-10, -7, -7), chest=(-4, 9, 7), head=(4, 6, 5), foot_l=(X + .155, Y - .10, -16, ROAD, 0), foot_r=(X - .105, Y + .03, 14, ROAD, 0), hip_l=pocket, hip_r=mirror(dict(hip_l=pocket))["hip_r"], elbow_l=(1, .8, 0), elbow_r=(-1, .8, 0), grip_l=POCKET, grip_r=POCKET),
        p=((.009, .003, -.002), 1, 0), pelvis=((1.5, 0, 1.2), 1, 0), chest=[((2.5, 0, -1.6), 1, .05), breath], head=[((12, 0, 1.5), 1, .8), ((0, 2.5, 0), 2, .1)])
    # Mika: throws the braid back over the shoulder, then the hand sinks again
    M0 = stand(p=(X + .05, Y + .03, .848), pelvis=(-14, -2, 8), chest=(-6, 4, -8), head=(-6, 4, -2), foot_l=(X + .10, Y + .03, -8, ROAD, 0), foot_r=(X - .16, Y - .07, 24, ROAD, 0), hip_l=on_hip, elbow_l=(1, .5, .1), grip_l=HIP, arm_r=(-.19, -.07, -.465), elbow_r=(-.6, .9, -.3), wrist_r=(0, 0, 0))
    A["style_1"] = 3.0, through([(.00, M0), (.10, dict(arm_r=(-.20, -.10, -.45), head=(-2, 6, 0))),
        (.24, dict(arm_r=(.045, -.235, .085), elbow_r=(-1, -.1, -.3), head=(8, 9, 9), chest=(-10, 4, -6), grip_r="soft")), (.33, dict(arm_r=(-.01, -.16, .225), elbow_r=(-1, -.2, .2), head=(12, 6, 10), chest=(-8, 2, -8))),
        (.42, dict(arm_r=(-.31, .02, .23), elbow_r=(-.6, .6, -.6), head=(-22, -6, -9), chest=(-16, -1, -10), p=(X + .055, Y + .03, .850), grip_r="spread")), (.52, dict(arm_r=(-.34, -.03, -.10), head=(-18, -4, -7), grip_r="soft")),
        (.66, dict(arm_r=(-.20, -.05, -.455), elbow_r=(-.6, .9, -.3), head=(-6, 2, -3), chest=(-7, 3, -8), grip_r="relax")), (.84, dict(p=(X + .045, Y + .03, .846), head=(2, 3, 0), arm_r=(-.19, -.06, -.465)))], loop=True)
    # Otto: arms crossed on a big chest, rocks from heel to toe
    A["style_2"] = 3.0, sway(stand(p=(X, Y + .035, .840), pelvis=(-8, -4, 0), chest=(-8, 0, 0), head=(-6, 8, 0), foot_l=(X + .185, Y - .02, -20, ROAD, 0), foot_r=(X - .185, Y + .01, 24, ROAD, 0),
        rib_r=(-.030, -.335, -.030, .97, .16, -.25, -.16, .98, .05), rib_l=(-.045, -.402, .140, -.88, .30, .16, .30, .93, -.1), elbow_l=(.75, -.3, -1), elbow_r=(-.75, -.3, -1), grip_l=(22, 28, 14, 2, 6, 6), grip_r=(22, 28, 14, 2, 6, 6)),
        p=((.034, 0, -.004), 1, 0), pelvis=((0, 0, 3.), 1, .02), chest=[((2, 0, 3.), 1, .06), breath], head=[((-2, 0, -4.), 1, .08), ((0, 2, 0), 2, .3)])
    # Pip: never still, bounces on the toes and waves with the whole arm
    PIP = norm(stand(p=(X, Y + .01, .850), pelvis=(-6, 4, 0), chest=(-4, 6, 4), head=(-2, 0, -5), arm_l=(.30, -.12, -.34), elbow_l=(.4, .9, -.4), arm_r=(-.24, -.08, .40), elbow_r=(-1, .3, -.5), palm_r=(0, 0, 1, 0, -1, 0), grip_l="soft", grip_r="spread"))
    def pip(t):
        b = abs(math.sin(math.pi * 6 * t)); w = math.sin(2 * math.pi * 5 * t); q = dict(PIP); s = math.sin(2 * math.pi * t); up = b * 1.0
        q["p"] = np.array([X + .022 * s, Y + .005 - .030 * up, .825 + .070 * up]); q["foot_l"] = (X + .11, Y - .03, -8, ROAD, 4 + 24 * up); q["foot_r"] = (X - .11, Y, 10, ROAD, 4 + 24 * up); q["chest"] = np.array([-4 + 3 * s, 8 - 5 * up, 5 + 3 * w]); q["head"] = np.array([-2 + 7 * s, 2 - 4 * up, -6 - 3 * w])
        q["arm_r"] = np.array([-.24 - .15 * w, -.09, .41 - .030 * w * w]); q["palm_r"] = np.concatenate([P.ry(-24 * w) @ np.array([0, -.05, 1.]), [0, -1, 0]]); q["arm_l"] = np.array([.31, -.12, -.34 + .07 * up]); return q
    A["style_3"] = 3.0, pip
    # Vance: feet wide, both hands on the hips, chin up, one slow nod
    A["style_4"] = 3.0, through([(.00, stand(p=(X, Y + .03, .845), pelvis=(-8, -6, 0), chest=(-6, -5, 0), head=(-4, -7, 0), foot_l=(X + .175, Y - .03, -18, ROAD, 0), foot_r=(X - .175, Y, 22, ROAD, 0), hip_l=on_hip, hip_r=mirror(dict(hip_l=on_hip))["hip_r"], elbow_l=(1, .45, .1), elbow_r=(-1, .45, .1), grip_l=HIP, grip_r=HIP)),
        (.22, dict(p=(X + .008, Y + .03, .848), chest=(-3, -7, 1), head=(8, -10, 2))), (.40, dict(head=(8, 13, 2), chest=(-3, -5, 1))), (.56, dict(p=(X, Y + .03, .846), head=(6, -9, 1))), (.80, dict(p=(X - .008, Y + .03, .845), head=(-14, -8, -1), chest=(-9, -6, -1)))], loop=True)
    # Nova: a salute held with care, a crisp release, and up again
    N0 = stand(p=(X, Y + .025, .862), pelvis=(-4, -4, 0), chest=(-4, -2, 0), head=(-3, 0, 0), foot_l=(X + .105, Y - .01, -14, ROAD, 0), foot_r=(X - .105, Y - .01, 14, ROAD, 0), arm_l=(.105, .005, -.515), elbow_l=(.3, 1, 0), palm_l=(0, -.12, -1, -1, .1, 0), grip_l="flat",
               arm_r=(-.036, -.220, .155), elbow_r=(-1, .10, -.45), palm_r=(.79, .14, .52, .34, -.42, -.82), grip_r=(-2, 4, 2, 0, 12, 14))
    A["style_5"] = 3.0, through([(.00, N0), (.44, dict(chest=(-4, -3, 0), head=(-3, -1, 0))), (.52, dict(arm_r=(-.26, -.42, .15), palm_r=(.05, -.60, .80, .75, -.45, -.40), head=(-4, 3, -3))), (.62, dict(arm_r=(-.125, -.08, -.48), elbow_r=(-.5, 1, 0), palm_r=(0, -.15, -1, 1, .1, 0), head=(2, 3, 0))),
        (.76, dict(arm_r=(-.110, -.03, -.505), head=(5, 2, 0), chest=(-4, 0, 0))), (.83, dict(arm_r=(-.25, -.26, -.27), elbow_r=(-1, .5, 0), palm_r=NAT)), (.90, dict(arm_r=(-.28, -.28, -.06), palm_r=(.40, -.45, .80, .70, -.20, -.60), elbow_r=(-1, .30, -.35)))], loop=True)
    # Zix: hands together before the chest, the fingers never rest, the head tips like a bird's
    ZIX = norm(stand(p=(X, Y + .03, .820), pelvis=(-6, 0, 0), chest=(-6, 14, 0), head=(-4, 6, 0), foot_l=(X + .08, Y - .05, -4, ROAD, 0), foot_r=(X - .09, Y + .03, 8, ROAD, 0),
        rib_l=(.091, -.345, .045, -.55, -.40, .73, -.80, -.05, -.60), elbow_l=(1, .3, -.7), rib_r=(-.091, -.345, .045, .55, -.40, .73, .80, -.05, -.60), elbow_r=(-1, .3, -.7), grip_l="soft", grip_r="soft"))
    tilt = P.PchipInterpolator((0, .08, .30, .37, .55, .62, .84, .90, 1.), [(-4, 6, 0), (6, 8, 17), (6, 8, 17), (-14, 6, -4), (-14, 6, -4), (-8, 12, -20), (-8, 12, -20), (-4, 6, 0), (-4, 6, 0)])
    def zix(t):
        q = dict(ZIX); q["head"] = tilt(t % 1); s = math.sin(2 * math.pi * t); q["p"] = np.array([X + .010 * s, Y + .03, .820 - .004 * math.sin(4 * math.pi * t)]); q["chest"] = np.array([-6 + 2 * s, 14 - 1.1 * math.cos(2 * math.pi * t), 1.5 * s])
        for sd, off in (("l", 0), ("r", .5)):
            g = q[f"grip_{sd}"].copy()
            for k in range(4):
                b = max(0, math.sin(2 * math.pi * (6 * t + off - k * .17))) ** 2; g[k * 3:k * 3 + 3] = (6 + 34 * b, 16 + 26 * b, 8 + 12 * b)
            g[12] = 5; q[f"grip_{sd}"] = g
        return q
    A["style_6"] = 3.0, zix
    # Brugg: one fist, then the other, slow and heavy; the whole body goes with it
    WIDE = dict(arm_l=(.30, -.20, -.30), arm_r=(-.30, -.20, -.30), elbow_l=(1, .5, -.2), elbow_r=(-1, .5, -.2), grip_l="fist", grip_r="fist", palm_l=NAT, palm_r=NAT)
    B0 = stand(p=(X, Y + .045, .790), pelvis=(-8, 6, 0), chest=(-6, 12, 0), head=(-4, 0, 0), foot_l=(X + .215, Y - .02, -26, ROAD, 0), foot_r=(X - .215, Y + .01, 28, ROAD, 0), knee_l=(.5, -1, 0), knee_r=(-.5, -1, 0)) | WIDE
    hit = dict(arm_l=(-.125, -.255, -.075), palm_l=(-.90, .10, .30, -.05, .98, -.10)); wind = dict(arm_l=(.36, -.27, .06), palm_l=NAT); L = lambda k: {a: v for a, v in WIDE.items() if a[-2:] == k and a[:4] in ("arm_", "palm")}
    A["style_7"] = 3.0, through([(.00, B0), (.13, wind | L("_r") | dict(chest=(10, 4, 5), head=(0, -5, 0), p=(X - .03, Y + .04, .800))), (.225, hit | dict(chest=(-14, 12, -4), head=(-6, 6, -3), p=(X + .01, Y + .045, .782))), (.29, dict(arm_l=(-.09, -.29, -.09))), (.34, hit | dict(head=(-4, 2, 0))), (.50, L("_l") | dict(chest=(-6, 11, 0), head=(-4, -2, 0), p=(X, Y + .045, .792))),
        (.63, mirror(wind) | L("_l") | dict(chest=(-22, 4, -5), head=(-8, -5, 0), p=(X + .03, Y + .04, .800))), (.725, mirror(hit) | dict(chest=(2, 12, 4), head=(-2, 6, 3), p=(X - .01, Y + .045, .782))), (.79, dict(arm_r=(.09, -.29, -.09))), (.84, mirror(hit) | dict(head=(-4, 2, 0)))], loop=True)
    return A


def tidy(path, seconds):
    """The exporter samples whole frames at 30 a second: gives clips of a broken length (0.45 s) their exact time and slow new loops every second frame.  The first eleven clips stay byte for byte."""
    import json, struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n]); blob = b[28 + n:]; acc, views = g["accessors"], g["bufferViews"]; cols = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}; made = 0
    for v in views: v["_"] = blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
    for a in g["animations"]:       # views and accessors may be shared between clips: every new clip gets its own
        name, own = a["name"], {}
        if not name.startswith(NEW): continue
        thin = 2 if name not in QUICK and seconds[name] >= 2 else 1
        for x in a["samplers"]:
            for key in ("input", "output"):
                i = x[key]
                if i not in own:
                    c = dict(acc[i]); k = cols[c["type"]]; d = np.frombuffer(views[c["bufferView"]]["_"], "<f4", c["count"] * k, c.pop("byteOffset", 0)).reshape(-1, k).copy()
                    if key == "input": d *= seconds[name] / d.max()
                    if len(d) > 2: assert (len(d) - 1) % thin == 0, name; d = d[::thin]
                    if "max" in c or key == "input": c["min"], c["max"] = [float(y) for y in d.min(0)], [float(y) for y in d.max(0)]
                    c["count"], c["bufferView"] = len(d), len(views); views.append({"buffer": 0, "_": d.astype("<f4").tobytes()}); own[i] = len(acc); acc.append(c); made += 1
                x[key] = own[i]
    # drop what nothing points to any more
    def used(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in ("indices", "input", "output", "inverseBindMatrices"): yield d, k
                elif k in ("attributes",): yield from ((v, j) for j in v)
                else: yield from used(v)
        elif isinstance(d, list):
            for v in d: yield from used(v)
    refs = [r for part in ("meshes", "skins", "animations") for r in used(g.get(part, []))]; keep = sorted({d[k] for d, k in refs}); to = {i: j for j, i in enumerate(keep)}
    for d, k in refs: d[k] = to[d[k]]
    acc = g["accessors"] = [acc[i] for i in keep]; seen = sorted({c["bufferView"] for c in acc}); at = {i: j for j, i in enumerate(seen)}; assert not g.get("images")
    for c in {id(c): c for c in acc}.values(): c["bufferView"] = at[c["bufferView"]]
    out = bytearray(); views = g["bufferViews"] = [views[i] for i in seen]
    for v in views: d = v.pop("_"); out += b"\0" * (-len(out) % 4); v["byteOffset"], v["byteLength"] = len(out), len(d); out += d
    out += b"\0" * (-len(out) % 4); g["buffers"][0]["byteLength"] = len(out); j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    open(path, "wb").write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(j) + len(out), len(j), 0x4E4F534A) + j + struct.pack("<II", len(out), 0x004E4942) + bytes(out)); print(f"tidied {made} tracks, {os.path.getsize(path) / 1e6:.2f} MB")


# ---------------------------------------------------------------- looking at it, and measuring
def base_of(n): return "sk_glide" if n.startswith("sk_") else "hv_cruise" if n.startswith("hv_") else "cruise"

def local_to_world(P, q, root, hip):
    """All bones from local turns, the way the engine does it."""
    from mathutils import Quaternion
    G = np.zeros((len(P.names), 4, 4))
    for i in range(len(P.names)):
        k = q[i] / np.linalg.norm(q[i]); m = np.array(Quaternion(k).to_matrix()); p = P.parent[i]; rest = P.M[i][:3, :3]; d = rest @ m @ rest.T if p < 0 else G[p][:3, :3] @ rest @ m @ rest.T
        at = P.H0[i] if p < 0 else hip if i == 1 else (G[p] @ np.append(P.H0[i], 1))[:3]; G[i] = np.eye(4); G[i, :3, :3] = d; G[i, :3, 3] = at - d @ P.H0[i]
    return G

def pose_of(P, word):
    """name@phase, a+b, up/low"""
    one = lambda x: P.ACTIONS[x.partition("@")[0]][1](float(x.partition("@")[2] or 0))
    if "+" in word: a, b = word.split("+"); return P.halfway(one(a), one(b))
    if "/" in word:
        a, b = word.split("/"); U, D = P.solve(one(a)), P.solve(one(b)); qu, qd = P.local(U), P.local(D); up = [i for i, n in enumerate(P.names) if any(n.startswith(x) for x in ("spine_02", "spine_03", "neck", "head", "clavicle", "upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"))]
        from mathutils import Matrix
        s2 = P.ix["spine_02"]; p = P.parent[s2]; rest = P.M[s2][:3, :3]; q = qd.copy(); q[up] = qu[up]; b0 = (P.M[p][:3, :3].T @ rest).T @ ((D[p][:3, :3] @ P.M[p][:3, :3]).T @ (U[s2][:3, :3] @ rest)); q[s2] = np.array(Matrix(b0.tolist()).to_quaternion())      # spine_02 keeps its turn in the model frame
        return local_to_world(P, q, None, (D[1] @ np.append(P.H0[1], 1))[:3])
    return P.solve(one(word))

def dressed(P, who):
    if who.endswith("_body.npz"):      # an undressed body of rider.py or aliens.py
        z = np.load(who); W = np.zeros((len(z["v"]), len(P.names))); H = P.H0.copy(); at = {str(n): i for i, n in enumerate(z["names"])}
        for n, i in at.items(): W[:, P.ix[n]] += z["W"][:, i]; H[P.ix[n]] = z["M"][i, :3, 3]
        col = np.full((len(W), 4), 1.); col[:, :3] = (.60, .52, .42); fw = W[:, [i for i, n in enumerate(P.names) if n.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1); col[fw > .5, :3] = (.25, .2, .2); return z["v"], z["f"].tolist(), W / np.maximum(W.sum(1, keepdims=True), 1e-9), col, H
    z = np.load(os.path.join(os.environ["DK_WORK"], who + ".npz")) if len(who) == 1 else None
    if z is None: v, f, w, col, H = P.clothed(who); return v, f, w, col, H
    return z["v"], z["f"].tolist(), z["w"], z["col"], z["H"]

VIEWS = dict(chase=((0, 3.0, 1.28), .76), side=((3.0, 0, .85), .76), toe=((-3.0, 0, .85), .76), front=((-1.5, -2.6, 1.1), .76), left=((1.7, -2.4, 1.1), .76))
def sheet(out, words, who="a", views=("chase", "side", "front"), cell=(166, 200), cols=6, lens=33, zoom=None):
    import bpy, rider_poses as P, dk
    from mathutils import Vector
    from PIL import Image, ImageDraw
    v0, f0, w0, col, HB = dressed(P, who); dk.reset(); sc = bpy.context.scene
    def mesh(name, v, f, c):
        o = dk.mesh_from_arrays(name, np.asarray(v).tolist(), f, smooth=name == "body"); a = o.data.color_attributes.new("c", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.asarray(c, np.float32).ravel()); o.data.color_attributes.active_color = a; return o
    BF = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]; bv = lambda lo, hi: [(a, b, d) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])]
    def boxes(name, L, rgb): vs, fs = [], []; [(fs.extend([[i + len(vs) for i in q] for q in BF]), vs.extend(bv(*b))) for b in L]; return mesh(name, vs, fs, np.tile([*rgb, 1], (len(vs), 1)))
    body = mesh("body", v0, f0, col); ground = boxes("ground", [((-4, -4, -.02), (4, 4, 0))], (.36, .35, .33))
    deck = boxes("deck", [((-.1225, -.47, -.012), (.1225, .47, 0)), ((-.12, -.335, P.ROAD), (.12, -.265, -.05)), ((-.12, .265, P.ROAD), (.12, .335, -.05))], (.65, .42, .2)); hover = boxes("hover", [((-.17, -.525, -.05), (.17, .525, 0)), ((-.10, -.36, -.12), (.10, .36, -.05))], (.42, .30, .75))
    skates = {}
    for sd in "lr":
        c = HB[P.ix[f"foot_{sd}"]]; skates[sd] = boxes("skate_" + sd, [((c[0] - .020, c[1] - .20, -.045), (c[0] + .020, c[1] + .075, -.002))] + [((c[0] - .013, c[1] + y - .036, -.095), (c[0] + .013, c[1] + y + .036, -.028)) for y in (-.18, -.10, -.02, .06)], (.75, .25, .1))
    tube = boxes("tube", [((-.049, -.45, .036), (.049, .42, .134)), ((-.060, .42, .025), (.060, .50, .145)), ((-.060, .156, .014), (.060, .345, .134)), ((-.015, -.018, -.092), (.015, .025, .04)), ((-.017, -.317, -.087), (.017, -.283, .04))], (.35, .45, .30)); real = os.path.join(dk.MODELS, "gear.glb")
    if os.path.exists(real):        # the finished gear instead of stand-ins
        had = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=real)
        for o in [x for x in bpy.data.objects if x not in had]:
            n = o.name.split(".")[0]; o.hide_render = True
            if n not in ("skate_l_LOD0", "skate_r_LOD0", "launcher_LOD0"): continue
            M = np.array(o.matrix_world); v = np.array([x.co[:] for x in o.data.vertices]) @ M[:3, :3].T + M[:3, 3]; f = [tuple(q.vertices) for q in o.data.polygons]
            if n[0] == "s": sd = n[6]; c = HB[P.ix[f"foot_{sd}"]]; v = v + np.array([c[0], c[1], 0]); skates[sd].hide_render = True; bpy.data.objects.remove(skates[sd]); skates[sd] = mesh("skate_" + sd, v, f, np.tile([.75, .25, .1, 1], (len(v), 1)))
            else: bpy.data.objects.remove(tube); tube = mesh("tube", v, f, np.tile([.35, .45, .30, 1], (len(v), 1)))
    skv = {k: np.array([x.co[:] for x in o.data.vertices]) for k, o in skates.items()}
    sc.render.engine = "BLENDER_WORKBENCH"; sh = sc.display.shading; sh.light = "STUDIO"; sh.color_type = "VERTEX"; sh.show_cavity = True; sh.show_shadows = True; sh.shadow_intensity = .35; sh.background_type = "VIEWPORT"; sh.background_color = (.72, .76, .80)
    sc.render.resolution_x, sc.render.resolution_y = cell; sc.render.image_settings.file_format = "PNG"; cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = lens; cam.data.sensor_width = 36; cam.data.sensor_fit = "VERTICAL"; cam.data.sensor_height = 24
    n = len(words) * len(views); cols = min(cols, n); img = Image.new("RGB", (cell[0] * cols, cell[1] * math.ceil(n / cols))); tmp = os.path.join(os.environ["DK_WORK"], "_c2.png"); k = 0
    for w in words:
        G = P.onto(pose_of(P, w), HB); body.data.vertices.foreach_set("co", P.R.skin(v0, w0, G).astype(np.float32).ravel()); body.data.update(); low = w.split("/")[-1].split("+")[-1]; sk, hv, st = low.startswith("sk_"), low.startswith("hv_"), low.startswith("style")
        ground.location.z = P.SKATE if sk else -.34 if hv else P.ROAD; deck.hide_render = sk or hv; hover.hide_render = not hv; tube.hide_render = not w.startswith(("aim", "fire"))
        for sd, o in skates.items(): o.hide_render = not sk; g = G[P.ix[f"foot_{sd}"]]; o.data.vertices.foreach_set("co", (skv[sd] @ g[:3, :3].T + g[:3, 3]).astype(np.float32).ravel()); o.data.update()
        if not tube.hide_render: from mathutils import Matrix; tube.matrix_world = Matrix(grip_frame(P, G, HB).tolist())
        cx = -.32 if st else 0
        for view in views:
            e, tz = VIEWS[view]; e = Vector(e) + Vector((cx, 0, 0)); to = Vector((cx, 0, tz - (.05 if st else 0))); to.z = zoom or to.z; cam.location = e; cam.rotation_euler = (to - e).to_track_quat("-Z", "Y").to_euler(); sc.render.filepath = tmp; bpy.ops.render.render(write_still=True)
            at = (k % cols * cell[0], k // cols * cell[1]); img.paste(Image.open(tmp).convert("RGB"), at); ImageDraw.Draw(img).text((at[0] + 3, at[1] + 2), w + ("" if view == views[0] else " " + view), fill=(0, 0, 0)); k += 1
    img.save(out); print("sheet", out, img.size)

def grip_frame(P, G, H=None):
    """Frame of the launcher (origin at the rear grip, barrel along -Y, up Z) fixed to the right hand."""
    H = P.H0 if H is None else H; f, pm = [np.array(x, float) for x in ((.10, -.985, .14), (.985, .10, .10))]; f = P.unit(f); pm = P.unit(pm - f * (f @ pm)); f0, _, p0 = P.HAND["r"]; R0 = P.frame(f, pm) @ P.frame(f0, p0).T      # the hand's turn in aim, where the launcher's axes are the model's
    g = G[P.ix["hand_r"]]; out = np.eye(4); out[:3, :3] = g[:3, :3] @ R0.T; out[:3, 3] = (g @ np.append(H[P.ix["hand_r"]], 1))[:3] + out[:3, :3] @ (f * GRIP_AT[0] + pm * GRIP_AT[1] + np.array(HELD)); return out

def inside(P, v, f, w, G, top):
    """How deep forearms and hands reach into the rest of the body, and one shin into the other: (cm, bone, what) worst first."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    x = P.R.skin(v, w, G); out = []
    starts = lambda *a: np.array([t.startswith(a) for t in top]); hand = ("hand", "index", "middle", "ring", "pinky", "thumb"); fv = [a for a in f]
    first = np.array([a[0] for a in fv])
    for sd in "lr":
        ot = "r" if sd == "l" else "l"; own = np.array([t.endswith("_" + sd) for t in top]); arm = starts("upperarm", "lowerarm", *hand); mine = own & starts(*hand); fore = own & starts("lowerarm")
        for what, src, dst in (("hand", mine, ~(arm & own) & ~starts("clavicle")), ("forearm", fore, ~(arm & own) & ~starts("clavicle")), ("shin", own & starts("calf", "foot", "ball"), np.array([t.endswith("_" + ot) for t in top]) & starts("calf", "foot", "ball", "thigh"))):
            faces = [a for a, k in zip(fv, first) if dst[k]]; tree = BVHTree.FromPolygons(x.tolist(), faces); worst = 0, ""
            for i in np.nonzero(src)[0]:
                p = Vector(x[i]); at, nrm, fi, d = tree.find_nearest(p, .07)
                if at is not None and (p - at).dot(nrm) < 0 and d > worst[0] and d > .25 * 0:
                    hits = 0; o = p.copy(); up = Vector((.12, .31, .94)).normalized()
                    for _ in range(12):
                        h = tree.ray_cast(o, up)
                        if h[0] is None: break
                        hits += 1; o = h[0] + up * 1e-4
                    if hits % 2 or d < .02: worst = d, top[faces[fi][0]]
            if worst[0] > .004: out.append((round(worst[0] * 100, 1), f"{what}_{sd}", worst[1]))
    return sorted(out, reverse=True)

def check(who, only):
    import rider_poses as P
    v, f, w, col, H = dressed(P, who); top = np.array([P.names[k] for k in w.argmax(1)]); low_l = min
    for n, (T, fn) in P.ACTIONS.items():
        if (only and n not in only) or (not only and n in ("cruise", "tuck", "carve_heel", "carve_toe", "slide_heel", "slide_toe", "airbrake", "push", "bail", "cheer", "idle")): continue
        phs = np.linspace(0, 1, (7 if T == 3 else 11) if n not in ("aim", "hv_tuck", "hv_drift", "sk_tuck", "leap") else 3)[:-1]; bad = {}; reach = {}; wr = tw = 0; ank = []; com = []; low = 9; ref = {b: P.local(P.solve(P.ACTIONS[b][1](0.))) for b in {base_of(n), "cruise"}}; far = {}; bd = [180, 0]
        for ph in phs:
            i = {}; G0 = P.solve(fn(ph), i); q = P.local(G0); com.append(P.balance(G0)); G = P.onto(G0, H)
            for d, a, b in inside(P, v, f, w, G, top):
                if d > bad.get((a, b), (0,))[0]: bad[(a, b)] = d, round(float(ph), 2)
            for k in ("leg_l", "leg_r", "arm_l", "arm_r"): reach[k] = max(reach.get(k, 0), i["reach_" + k])
            wr = max(wr, i["wrist_l"], i["wrist_r"]); tw = max(tw, abs(i["twist_l"]), abs(i["twist_r"])); ank += [i["ankle_l"], i["ankle_r"]]
            for b, r in ref.items():
                for k, (x, y) in enumerate(zip(q, r)):
                    a = math.degrees(2 * math.acos(min(1, abs(x @ y))))
                    if (n not in UPPER or k >= 3) and a > far.get(b, (0,))[0]: far[b] = round(a), P.names[k]
        com = np.array(com); print(f"{n}: com {com.mean(0).round(2)} reach " + " ".join(f"{k}{a:.2f}" for k, a in reach.items()) + f" wrist {wr:.0f} twist {tw:.0f} ankle {min(ank):.0f}..{max(ank):.0f} far {far}" + (" | IN " + " ".join(f"{a}>{b}:{d[0]}@{d[1]}" for (a, b), d in sorted(bad.items(), key=lambda x: -x[1][0])[:5]) if bad else ""))

if __name__ == "__main__":
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path[:0] = [os.path.join(ROOT, "art", "blender"), os.path.join(ROOT, "art", "lib")]
    os.environ.setdefault("DK_WORK", "/tmp/claude-0/s/620053541289/scratchpad/work2/poses"); a = sys.argv[1:]; who = next((x for x in a[1:] if len(x) == 1 or x.endswith((".glb", ".npz"))), "a"); rest = [x for x in a[1:] if x != who]
    if a[0] == "--sheet": views = next((x[6:].split(",") for x in rest if x.startswith("views=")), ("chase", "side", "front")); cols = next((int(x[5:]) for x in rest if x.startswith("cols=")), 6); sheet(rest[0], [x for x in rest[1:] if "=" not in x], who, views, cols=cols, **(dict(cell=(249, 260), lens=78, zoom=next(float(x[5:]) for x in rest if x.startswith("zoom="))) if any(x.startswith("zoom=") for x in rest) else {}))
    elif a[0] == "--check": check(who, rest)
    elif a[0] == "--grip":
        import rider_poses as P
        for n, ph in (("aim", 0), ("aim", .5), ("fire", 0), ("fire", .24)):
            G = P.solve(P.ACTIONS[n][1](ph)); g = grip_frame(P, G); print(n, ph, "grip", g[:3, 3].round(4), "barrel", (-g[:3, 1]).round(4), "up", g[:3, 2].round(4))
