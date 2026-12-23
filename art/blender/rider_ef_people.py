"""Who Vance (rider_e) and Nova (rider_f) are: body recipes, looks, default colours.  Importing this module adds them to the table of
rider.py in this process only; the other riders stay as they are."""
from __future__ import annotations
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")]
import rider as Rd

both = lambda k, w: {k % s: w for s in ("l", "r")}
Rd.PEOPLE["rider_e"] = dict(
    height=1.84, sole=0.016, beard=0.35, tints=dict(shirt=0x22305a, pants=0x22305a, helmet=0xe9e4da, shoes=0x26241f, skin=0xe6bd9d, hair=0x3a2c22), look=dict(hair="short", helmet="aero", kind="leathers"),
    macro=dict(gender="male", age_old=0.16, muscle=0.66, weight=0.29, ideal=0.75, height=0.0, race=(1.0, 0.0, 0.0)),
    detail={"torso/torso-scale-horiz-decr": 0.12, "neck/neck-scale-vert-incr": 0.10, "neck/neck-scale-horiz-incr": 0.10, "head/head-oval": 0.35, "chin/chin-prominent-incr": 0.20, **both("cheek/%s-cheek-bones-incr", 0.45),
            **both("cheek/%s-cheek-volume-decr", 0.40), "nose/nose-hump-incr": 0.35, **both("legs/%s-lowerleg-muscle-incr", 0.15), **both("hands/%s-hand-scale-incr", 0.15)})
Rd.PEOPLE["rider_f"] = dict(
    height=1.72, sole=0.026, beard=0.0, tints=dict(shirt=0xd9682a, pants=0xd9682a, helmet=0xf2efe6, shoes=0x33302d, skin=0xf0d2ba, hair=0xa65c2d), look=dict(hair="long", helmet="pilot", kind="overall"),
    macro=dict(gender="female", age_old=0.05, muscle=0.58, weight=0.40, ideal=0.75, height=0.0, race=(1.0, 0.0, 0.0), cup=-0.2),
    detail={"head/head-oval": 0.30, "head/head-square": 0.10, **both("cheek/%s-cheek-bones-incr", 0.45), "chin/chin-triangle": 0.15, "chin/chin-prominent-incr": 0.15, "mouth/mouth-upperlip-volume-incr": 0.25, "mouth/mouth-lowerlip-volume-incr": 0.25,
            "mouth/mouth-angles-up": 0.30, "expression/units/caucasian/mouth-corner-puller": 0.35, "nose/nose-scale-horiz-decr": 0.30, "nose/nose-point-up": 0.35, "eyes/l-eye-scale-incr": 0.15, "eyes/r-eye-scale-incr": 0.15,
            "asym/asym-mouth-1-r": 0.25, "asym/asym-nose-1-l": 0.15, "neck/neck-scale-vert-incr": 0.12, "neck/neck-scale-horiz-decr": 0.10, **both("arms/%s-lowerarm-muscle-incr", 0.25), **both("arms/%s-upperarm-muscle-incr", 0.15)})
