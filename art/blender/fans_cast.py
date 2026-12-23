"""Who stands at the roadside: eight body recipes, poses and looks (used by fans.py)."""
from __future__ import annotations
import rider_lib as R
from rider_cd_people import aged, both

U = "expression/units/african/"; C = "expression/units/caucasian/"
smile = lambda a=1.0, open_=0.0: {C + "mouth-corner-puller": 0.8 * a, U + "mouth-retraction": 0.25 * a, "mouth/mouth-angles-up": 0.35, C + "eye-left-slit": 0.10 * a, C + "eye-right-slit": 0.10 * a, **({U + "mouth-open": open_, U + "mouth-depression-retraction": 0.3 * open_, U + "eyebrows-left-up": 0.5, U + "eyebrows-right-up": 0.5} if open_ else {U + "mouth-parling": 0.45})}

# directions: x outwards from the body, y to the back, z up
FIST = dict(all=88, thumb=74); OPEN = dict(all=10, thumb=-6); GRIP = dict(all=88, thumb=66)
arm = lambda up, fore, hand=None, palm=(0, -1, 0), curl=FIST, clav=0.22, twist=-40: dict(clavicle=(0.95, 0.10, clav), upperarm=up, lowerarm=fore, hand=hand or fore, palm=palm, curl=curl, twist=twist)
stand = lambda sway=4, look=0, yl=14, yr=-14, bend=0, nod=0: dict(pelvis=[("y", sway)], spine_01=[("y", -sway * .8)], spine_02=[("y", -sway * .7)], spine_03=[("x", -2 + bend)], neck_01=[("z", look * .4), ("x", nod * .5)], head=[("z", look * .6), ("y", -sway * .5), ("x", nod * .5)],
                                                             thigh_l=[("y", -sway + 5)], thigh_r=[("y", -sway - 5)], yaw_l=yl, yaw_r=yr)

CAST = {
    "a": dict(height=1.80, shirt="hoodie", bottom="shorts", shoes="sneaker", hair="short", hat="cap", prop="sign", seed=11,
              skin=(214, 160, 128), hairc=(86, 60, 40), eye=(70, 98, 120), beard=0.75, brow=1.0, cloth=dict(pants=(112, 104, 82), hat=(178, 62, 40), shoes=(66, 74, 88), sole=(226, 220, 206)),
              targets={**R.macro("male", 0.18, 0.62, 0.52, 0.3, 0, (0.95, 0.02, 0.03)), **smile(0.9, 0.55), "head/head-square": 0.3, "chin/chin-width-incr": 0.3, "nose/nose-hump-incr": 0.35, **both("cheek/%s-cheek-bones-incr", 0.3), "asym/asym-nose-1-l": 0.4},
              pose={**stand(4, -10), "arm_r": arm((0.84, -0.40, 0.06), (0.06, -0.66, 0.72), hand=(0.04, -0.84, 0.50), palm=(-1, -0.1, 0), curl=GRIP), "arm_l": arm((0.88, -0.05, 0.40), (0.20, -0.20, 0.95))}),
    "b": dict(height=1.60, shirt="blouse", bottom="skirt", shoes="sneaker", hair="bun", hat=None, glasses="round", prop="bell", scarf=True, seed=12, female=True,
              skin=(222, 178, 152), hairc=(206, 202, 196), eye=(96, 118, 128), beard=0, brow=0.35, old=1.0, lips=(186, 92, 88), cloth=dict(skirt=(74, 84, 112), scarf=(204, 120, 52), shoes=(206, 198, 184), sole=(236, 232, 222)),
              targets={**R.macro("female", 0.98, 0.5, 0.5, 0, 0, (1, 0, 0)), **smile(1.0), "mouth/mouth-laugh-lines-in": 0.8, "neck/neck-double-incr": 0.35, "nose/nose-volume-incr": 0.3, **both("cheek/%s-cheek-volume-incr", 0.35), "head/head-fat-incr": 0.2},
              pose={**stand(3, 8, 10, -8, 6), "arm_r": arm((0.80, -0.50, -0.10), (0.16, -0.62, 0.72), hand=(0.10, -0.84, 0.46), palm=(-1, -0.1, 0), curl=GRIP, clav=0.10), "arm_l": arm((0.80, -0.46, -0.16), (0.24, -0.40, 0.88), curl=OPEN, clav=0.10)}),
    "c": dict(height=1.33, shirt="tee", bottom="shorts", shoes="sneaker", hair="mop", hat=None, prop="foam", seed=13, elbow=0.45,
              skin=(196, 138, 100), hairc=(58, 40, 30), eye=(74, 50, 34), beard=0, brow=0.7, kid=True, stripes=True, cloth=dict(pants=(64, 84, 118), shoes=(196, 62, 44), sole=(236, 232, 222), prop=(238, 176, 48)),
              targets={**aged(0.92, gender="male", muscle=0.5, weight=0.5, race=(0.55, 0.2, 0.25)), **smile(1.0, 0.7), "head/head-age-decr": 0.5, **both("cheek/%s-cheek-volume-incr", 0.35), **both("eyes/%s-eye-scale-incr", 0.25), "nose/nose-point-up": 0.3},
              pose={**stand(-3, 6), "arm_r": arm((0.62, -0.18, 0.76), (0.20, -0.12, 0.97), clav=0.7), "arm_l": arm((0.72, -0.10, 0.62), (0.24, -0.16, 0.95), clav=0.6, curl=OPEN)}),
    "d": dict(height=1.70, shirt="dress", bottom=None, shoes="sandal", hair="afro", hat=None, prop="flag", earrings=True, seed=14, female=True,
              skin=(122, 78, 54), hairc=(40, 28, 24), eye=(52, 34, 26), beard=0, brow=0.75, lips=(150, 62, 62), cloth=dict(sandal=(120, 78, 48), sole=(92, 66, 46)),
              targets={**R.macro("female", 0, 0.58, 0.42, 0.7, 0, (0, 1, 0), cup=-0.2), **smile(1.0, 0.45), "head/head-oval": 0.3, "chin/chin-triangle": 0.2, **both("cheek/%s-cheek-bones-incr", 0.4)},
              pose={**stand(6, 10, 18, -6), "arm_r": arm((0.80, -0.26, 0.44), (0.12, -0.52, 0.84), hand=(0.08, -0.74, 0.62), palm=(-1, -0.1, 0), curl=GRIP), "arm_l": arm((0.82, -0.04, 0.55), (0.34, -0.10, 0.93), curl=OPEN)}),
    "e": dict(height=1.74, shirt="tee", bottom="jeans", shoes="sneaker", hair="fringe", hat=None, glasses="black", prop="phone", seed=15, print_=True,
              skin=(224, 178, 140), hairc=(34, 28, 28), eye=(52, 36, 28), beard=0, brow=0.85, cloth=dict(pants=(66, 84, 116), shoes=(222, 216, 204), sole=(240, 236, 228)),
              targets={**R.macro("male", 0.02, 0.5, 0.25, 0.3, 0, (0, 0, 1)), **smile(0.8), "head/head-oval": 0.35, "chin/chin-triangle": 0.15},
              pose={**stand(-5, -4, 8, -20), "arm_r": arm((0.62, -0.72, 0.06), (-0.12, -0.62, 0.78), hand=(-0.12, -0.26, 0.95), palm=(-0.35, 0.95, 0.0), curl=dict(all=30, thumb=40), clav=0.2, twist=-20), "arm_l": arm((0.88, -0.10, 0.30), (0.10, -0.24, 0.96))}),
    "f": dict(height=1.80, shirt="hawaii", bottom="shorts", shoes="sneaker", hair="bald", hat="bucket", glasses="sun", prop=None, seed=16,
              skin=(176, 118, 84), hairc=(64, 52, 46), eye=(60, 40, 30), beard=0, mustache=True, brow=1.0, cloth=dict(pants=(178, 158, 122), hat=(196, 180, 146), shoes=(92, 82, 70), sole=(214, 206, 188)),
              targets={**R.macro("male", 0.50, 0.55, 0.96, 0, 0, (0.55, 0.15, 0.30)), **smile(1.0, 0.8), "stomach/stomach-pregnant-incr": 0.45, "neck/neck-double-incr": 0.5, "head/head-fat-incr": 0.45, "nose/nose-width1-incr": 0.4, **both("cheek/%s-cheek-volume-incr", 0.4), **both("arms/%s-lowerarm-fat-incr", 0.3)},
              pose={**stand(3, 4, 20, -20), "arm_r": arm((0.90, -0.10, 0.34), (0.16, -0.20, 0.96)), "arm_l": arm((0.88, -0.20, 0.42), (0.30, -0.12, 0.94))}),
    "g": dict(height=1.68, shirt="tank", bottom="denim", shoes="sneaker", hair="pony", hat="visor", glasses="sun", prop=None, seed=17, female=True,
              skin=(206, 150, 114), hairc=(112, 70, 40), eye=(84, 92, 62), beard=0, brow=0.6, lips=(180, 84, 78), cloth=dict(pants=(104, 126, 156), hat=(236, 230, 218), shoes=(232, 226, 214), sole=(240, 236, 228)),
              targets={**R.macro("female", 0.28, 0.65, 0.45, 0.4, 0, (0.8, 0.05, 0.15), cup=-0.1), **smile(1.0, 0.9), "head/head-oval": 0.2, **both("cheek/%s-cheek-bones-incr", 0.3), "nose/nose-point-up": 0.15},
              pose={**stand(-6, -8, 6, -16), "arm_r": arm((0.76, -0.08, 0.62), (0.36, -0.10, 0.92), curl=OPEN), "arm_l": arm((0.80, -0.16, 0.50), (0.24, -0.14, 0.96), curl=OPEN)}),
    "h": dict(height=1.76, shirt="kurta", bottom="trousers", shoes="sneaker", hair="grey", hat="flatcap", prop=None, seed=18, scarf=True,
              skin=(142, 94, 66), hairc=(168, 162, 156), eye=(50, 34, 28), beard=0, fullbeard=True, brow=1.0, old=0.7, cloth=dict(pants=(92, 84, 76), scarf=(52, 92, 104), hat=(98, 90, 80), shoes=(88, 58, 40), sole=(56, 44, 36)),
              targets={**R.macro("male", 0.78, 0.5, 0.55, 0, 0, (0.55, 0.30, 0.15)), **smile(1.0, 0.35), "nose/nose-hump-incr": 0.5, "nose/nose-volume-incr": 0.3, "mouth/mouth-laugh-lines-in": 0.5, "stomach/stomach-pregnant-incr": 0.12},
              pose={**stand(3, 10, 12, -12, 4), "arm_r": arm((0.86, -0.30, 0.10), (0.18, -0.30, 0.93)), "arm_l": arm((0.86, -0.26, 0.20), (0.34, -0.30, 0.89), curl=OPEN)}),
}
