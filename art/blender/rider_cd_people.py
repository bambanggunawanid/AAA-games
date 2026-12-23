"""Who Big Otto (rider_c) and Pip (rider_d) are: body recipes, cuts of their clothes, looks.  Importing this module adds them to
the tables of rider.py and rider_wear.py in this process only; rider_a and rider_b stay as they are."""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import numpy as np
import rider as Rd, rider_wear as Wr, rider_lib as R


def aged(child, **kw):
    """Macro targets of somebody between childhood and 25 (child 0..1)."""
    a = R.macro(**kw); out = {}
    for k, w in a.items():
        out[k] = out.get(k, 0) + w * (1 - child); c = k.replace("-young", "-child"); out[c] = out.get(c, 0) + w * child
    return out


both = lambda k, w: {k % s: w for s in ("l", "r")}
OTTO_MACRO = dict(gender="male", age_old=0.26, muscle=0.80, weight=0.86, ideal=0.45, height=0.0, race=(0.95, 0.0, 0.05))
PIP_MACRO = dict(gender="male", age_old=0.0, muscle=0.50, weight=0.40, ideal=0.45, height=0.0, race=(0.08, 0.90, 0.02))
Rd.PEOPLE["rider_c"] = dict(
    height=1.88, sole=0.022, beard=0.0, tints=dict(shirt=0xa8392a, pants=0x6a6247, helmet=0x2b2b2b, shoes=0x3a3532, skin=0xe0b090, hair=0x9a5a2e), look=dict(hair="short", helmet="half", kind="tank"),
    macro=OTTO_MACRO,
    detail={"stomach/stomach-pregnant-incr": 0.50, "stomach/stomach-tone-decr": 0.35, "torso/measure-shoulder-dist-incr": 0.25, "torso/torso-scale-depth-incr": 0.10, "head/head-square": 0.45, "head/head-fat-incr": 0.35,
            "neck/neck-scale-horiz-incr": 0.35, "neck/neck-scale-depth-incr": 0.30, "neck/neck-double-incr": 0.25, "chin/chin-width-incr": 0.45, "chin/chin-jaw-drop-incr": 0.15, **both("cheek/%s-cheek-volume-incr", 0.55), **both("cheek/%s-cheek-bones-incr", 0.20),
            "nose/nose-width1-incr": 0.35, "nose/nose-volume-incr": 0.20, "nose/nose-hump-incr": 0.15, "nose/nose-point-up": 0.15, "mouth/mouth-angles-up": 0.35, "expression/units/caucasian/mouth-corner-puller": 0.45,
            "expression/units/caucasian/eye-left-slit": 0.08, "expression/units/caucasian/eye-right-slit": 0.10, "asym/asym-nose-1-l": 0.35, "asym/asym-mouth-1-r": 0.25, "asym/asym-ear-1-r": 0.3, "asym/asym-jaw-1-l": 0.25,
            **both("arms/%s-lowerarm-muscle-incr", 0.55), **both("arms/%s-upperarm-muscle-incr", 0.45), **both("arms/%s-upperarm-shoulder-muscle-incr", 0.40), **both("arms/%s-lowerarm-fat-incr", 0.15), **both("hands/%s-hand-scale-incr", 0.45),
            **both("legs/%s-lowerleg-muscle-incr", 0.50), **both("ears/%s-ear-wing-incr", 0.10)})
Rd.PEOPLE["rider_d"] = dict(
    height=1.62, sole=0.022, beard=0.0, tints=dict(shirt=0xf0b83a, pants=0x3b4f78, helmet=0x59b7b0, shoes=0xf1ece0, skin=0x8d5a3b, hair=0x241c1a), look=dict(hair="twists", helmet="round", kind="hoodie"),
    macro=PIP_MACRO,
    detail={**aged(0.34, **PIP_MACRO), "head/head-oval": 0.25, "head/head-age-decr": 0.60, "eyes/l-eye-scale-incr": 0.30, "eyes/r-eye-scale-incr": 0.30, **both("cheek/%s-cheek-bones-incr", 0.35), **both("cheek/%s-cheek-volume-incr", 0.15), "chin/chin-triangle": 0.25, "chin/chin-width-decr": 0.15,
            "mouth/mouth-lowerlip-volume-decr": 0.25, "expression/units/african/mouth-corner-puller": 1.0, "expression/units/african/mouth-depression-retraction": 0.32, "expression/units/african/mouth-upward-retraction": 0.36, "expression/units/african/mouth-retraction": 0.30,
            "expression/units/african/eye-left-slit": 0.05, "expression/units/african/eye-right-slit": 0.05, "expression/units/african/eyebrows-left-up": 0.4, "expression/units/african/eyebrows-right-up": 0.4,
            "asym/asym-mouth-1-r": 0.2, "asym/asym-nose-1-l": 0.15, "nose/nose-scale-horiz-decr": 0.15, "feet/l-foot-scale-incr": 0.10, "feet/r-foot-scale-incr": 0.10, "neck/neck-scale-horiz-decr": 0.10})

Wr.JEANS_FIT.update(
    rider_c=dict(rise_f=0.125, rise_b=0.205, rise_side=0.190, waist_ease=0.015, hip_ease=0.130, hem=0.740, inseam=0.215, rise_ease=0.135),
    rider_d=dict(rise_f=0.150, rise_b=0.180, rise_side=0.180, waist_ease=0.010, hip_ease=0.150, hem=0.590, inseam=0.215, rise_ease=0.165))
Wr.SHIRT_FIT.update(
    rider_c=dict(chest=0.345, length=0.625, shoulder=0.212, drop=0.048, armhole=0.290, biceps=0.24, opening=0.22, sleeve=0.215, cap=0.080, neck=0.110, front=0.125, back=0.036, rib=0.020, rib_len=0.92),
    rider_d=dict(chest=0.292, length=0.632, shoulder=0.262, drop=0.050, armhole=0.262, biceps=0.200, elbow=0.165, opening=0.140, cuff=0.092, cuff_gap=0.068, sleeve=0.445, cap=0.080, neck=0.090, front=0.088, back=0.026, rib=0.020, rib_len=0.95, hem_len=0.84, hood=0.345))
