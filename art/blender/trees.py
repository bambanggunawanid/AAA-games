"""Coast live oaks and Monterey cypresses for Duskline.

First the maps (once):   trees_twigs.py oak cypress      twigs leaf by leaf -> $DK_WORK/cells_<kind>.npz
                         trees_bark.py oak cypress       bark -> $DK_WORK/bark_<kind>_{b.webp,n.jpg,o.jpg}
Then the trees:          trees.py build oak_a [...]      skeleton, limbs, cards, four levels -> GLB + .blend  (add "noblend" to skip the .blend)
To look at them:         trees.py look | near | lods     the exported file in game light, by the engine's own cut-out rule and leaf lighting (trees_view.py)
                         trees.py match                  cover and light of every level against LOD0 where the engine switches
                         trees.py cycles                 golden hour, path traced
                         trees.py avenue                 a road between oaks from the rider's camera, sun ahead and behind
(All but the last also work as extra words after "build oak_a".)

Every tree is a recipe: limbs placed by hand, leaf masses placed by hand, then space colonisation grows the branches that
join the two.  Blender space: Z up, metres.  Wind-shaped trees lean toward +X.
"""
from trees_lib import *

WORK = os.environ.get("DK_WORK", "/tmp")
KF = float(os.environ.get("DK_KF", 1.2))                 # width of the collar where a limb leaves its parent, in limb radii


# ================================================================================================ recipes
RECIPES = {
    # old tree, 9 m tall, 13 m wide: short leaning trunk, low fork, long elbowed limbs, broken dome
    "oak_a": dict(
        kind="oak", seed=5, trunk_r=0.47, tip_r=0.0050, clusters=930, cards=(3, 4), size=(0.50, 0.78), clear=(1.7, 2.7), droop=0.26, look=(18.0, 3.7), lumps=1.4, scale=(0.90, 0.95, 0.96), flare=0.95, burls=5,
        crown=((0.3, 0.0, 3.3), (6.7, 5.9, 5.8)),
        limbs=[
            (None, [(0, 0, -0.55), (0, 0, 0), (0.10, 0.02, 0.55), (0.30, 0.0, 1.05), (0.50, -0.04, 1.5)]),
            (0, [(0.50, -0.04, 1.5), (0.62, 0.10, 2.2), (0.42, 0.35, 3.0), (0.75, 0.48, 3.9), (1.2, 0.2, 4.8), (0.95, -0.08, 5.8), (0.55, 0.15, 6.8), (0.7, 0.2, 7.7)]),
            (0, [(0.46, -0.03, 1.4), (1.15, -0.28, 1.95), (2.05, -0.15, 2.3), (2.75, 0.28, 3.1), (3.7, 0.35, 3.35), (4.5, 0.0, 4.15), (5.4, 0.35, 4.1), (6.0, 0.8, 3.5)]),
            (0, [(0.36, 0, 1.2), (-0.25, 0.2, 1.9), (-1.15, 0.27, 2.2), (-1.85, -0.12, 3.0), (-2.9, -0.05, 3.2), (-3.8, 0.42, 4.05), (-4.9, 0.35, 3.95), (-5.8, -0.1, 3.2)]),
            (1, [(0.6, 0.12, 2.3), (0.55, 0.95, 2.9), (0.92, 1.8, 3.1), (0.7, 2.7, 3.85), (0.95, 3.7, 3.9), (1.4, 4.7, 3.6)]),
            (2, [(1.0, -0.2, 1.9), (1.2, -1.0, 2.5), (0.65, -1.9, 2.85), (0.35, -2.8, 3.65), (-0.2, -3.8, 3.7), (-0.3, -4.8, 3.4)]),
            (3, [(-1.5, 0.1, 2.6), (-2.1, -1.0, 3.4), (-2.5, -2.1, 3.65), (-3.5, -2.7, 4.3), (-4.5, -3.2, 3.8)]),
            (2, [(2.5, 0.1, 2.8), (2.9, 1.1, 3.55), (3.1, 2.1, 3.8), (4.0, 2.7, 4.4), (5.0, 2.9, 3.8)]),
            (1, [(0.75, 0.48, 3.9), (0.0, 0.6, 4.5), (-0.6, 0.3, 5.2), (-1.5, -0.2, 6.0), (-1.8, -0.5, 6.9)]),
            (1, [(1.15, 0.25, 4.7), (1.9, -0.1, 5.2), (2.3, -0.7, 6.0), (2.7, -0.9, 6.8)]),
        ],
        masses=[  # x y z rx ry rz
            (0.5, 0.3, 7.95, 2.0, 1.9, 1.05), (-2.1, -0.6, 7.45, 1.7, 1.6, 1.0), (3.1, -0.8, 7.35, 1.65, 1.5, 1.0), (0.3, 2.6, 7.1, 1.7, 1.45, 1.0), (0.8, -2.8, 6.9, 1.65, 1.5, 1.0),
            (4.7, 1.0, 6.45, 1.55, 1.5, 0.95), (3.3, 3.5, 5.9, 1.5, 1.4, 0.95), (-1.1, 4.4, 5.75, 1.6, 1.3, 0.9), (-3.9, 2.2, 6.45, 1.5, 1.5, 0.95), (-4.6, -1.2, 6.15, 1.55, 1.5, 0.95),
            (-2.4, -4.0, 5.75, 1.5, 1.35, 0.9), (3.3, -3.8, 5.7, 1.55, 1.4, 0.95),
            (6.0, -1.5, 4.3, 1.05, 1.3, 0.85), (5.7, 2.7, 3.9, 1.2, 1.2, 0.8), (1.8, 5.2, 4.0, 1.35, 1.05, 0.8), (-3.4, 4.6, 3.8, 1.35, 1.1, 0.8),
            (-6.0, 0.8, 4.2, 1.15, 1.35, 0.85), (-5.2, -3.2, 3.7, 1.25, 1.2, 0.8), (-0.3, -5.3, 3.8, 1.45, 1.05, 0.8), (4.6, -4.2, 3.8, 1.15, 1.1, 0.75),
            (6.5, 0.8, 2.9, 0.9, 1.0, 0.65), (-6.3, -0.8, 2.85, 0.85, 1.0, 0.65), (-1.8, -5.4, 2.85, 0.9, 0.7, 0.55), (3.4, 5.0, 2.95, 0.9, 0.8, 0.55), (-4.8, 3.5, 2.9, 0.85, 0.9, 0.55), (3.0, -5.0, 2.9, 0.8, 0.7, 0.5),
        ]),
    # younger and rounder, 7 m tall, 8 m wide
    "oak_b": dict(
        kind="oak", seed=21, trunk_r=0.29, tip_r=0.0048, clusters=760, cards=(3, 4), size=(0.46, 0.70), clear=(1.2, 2.4), droop=0.26, lumps=1.2, flare=0.85, burls=2, bark=(7000, 2700, 430), old_width=0.62,
        crown=((0.1, 0.0, 3.4), (4.1, 3.9, 3.7)), look=(13.0, 3.0),
        limbs=[
            (None, [(0, 0, -0.5), (0, 0, 0), (-0.06, 0.02, 0.5), (-0.15, 0.05, 0.95), (-0.12, 0.06, 1.3)]),
            (0, [(-0.12, 0.05, 1.3), (-0.5, 0.2, 1.95), (-0.72, 0.03, 2.7), (-1.3, -0.12, 3.35), (-1.45, 0.2, 4.2), (-1.9, 0.3, 5.0)]),
            (0, [(-0.13, 0.05, 1.2), (0.32, -0.1, 1.8), (0.95, -0.05, 2.4), (1.1, 0.3, 3.15), (1.75, 0.5, 3.8), (2.0, 0.4, 4.6)]),
            (0, [(-0.12, 0.06, 1.3), (0.06, 0.3, 2.1), (-0.12, 0.24, 3.0), (0.28, 0.0, 3.8), (0.1, -0.1, 4.7), (0.3, 0.1, 5.6)]),
            (1, [(-0.55, 0.18, 2.1), (-1.3, 0.5, 2.45), (-2.0, 0.38, 2.7), (-2.7, 0.8, 3.2), (-3.3, 0.7, 3.15)]),
            (2, [(0.8, -0.05, 2.3), (1.5, -0.5, 2.55), (2.2, -0.6, 3.0), (3.0, -0.35, 3.1), (3.5, -0.6, 2.95)]),
            (3, [(0.02, 0.3, 2.3), (0.2, 1.1, 2.75), (-0.12, 1.9, 3.1), (0.1, 2.7, 3.5), (0.3, 3.3, 3.35)]),
            (3, [(-0.1, 0.25, 2.6), (0.1, -0.7, 3.0), (-0.22, -1.5, 3.2), (0.1, -2.3, 3.7), (-0.1, -3.0, 3.55)]),
            (1, [(-1.2, -0.1, 3.25), (-1.6, -0.9, 3.65), (-2.0, -1.7, 3.8), (-2.5, -2.1, 4.1)]),
            (2, [(1.1, 0.3, 3.15), (1.6, 1.2, 3.6), (2.0, 1.9, 3.75), (2.5, 2.3, 4.1)]),
        ],
        masses=[
            (0.3, 0.1, 6.15, 1.45, 1.35, 0.85), (-1.8, 0.4, 5.6, 1.3, 1.25, 0.85), (2.0, 0.2, 5.35, 1.3, 1.2, 0.85), (0.1, 1.9, 5.25, 1.3, 1.1, 0.8), (-0.2, -2.0, 5.1, 1.3, 1.15, 0.8),
            (3.1, -0.5, 4.1, 1.0, 1.15, 0.8), (2.5, 2.0, 4.2, 1.15, 1.05, 0.8), (0.4, 3.1, 3.8, 1.2, 0.9, 0.75), (-2.3, 2.2, 4.3, 1.15, 1.1, 0.8), (-3.2, 0.4, 4.0, 1.0, 1.15, 0.8),
            (-2.4, -2.0, 4.3, 1.15, 1.1, 0.8), (0.1, -3.2, 3.8, 1.2, 0.9, 0.75), (2.4, -2.3, 4.0, 1.15, 1.1, 0.8),
            (3.4, 1.0, 2.75, 0.8, 0.9, 0.6), (-3.4, -0.8, 2.8, 0.75, 0.9, 0.6), (-1.2, 3.2, 2.7, 0.9, 0.75, 0.55), (1.5, -3.1, 2.65, 0.9, 0.7, 0.55), (1.7, 3.0, 2.6, 0.8, 0.7, 0.5), (-2.9, 1.9, 2.55, 0.7, 0.8, 0.5), (-1.6, -2.9, 2.7, 0.75, 0.7, 0.5),
        ]),
    # shorn by the sea wind: leans to +X, windward side low and dense, 6 m tall, 9 m long
    "oak_c": dict(
        kind="oak", seed=33, trunk_r=0.33, tip_r=0.0048, clusters=800, cards=(3, 4), size=(0.42, 0.66), clear=(1.1, 1.7), droop=0.16, lumps=1.6, flare=0.9, burls=4, bark=(7400, 2900, 440), old_width=0.65, tropism=(0.10, 0, 0.05),
        crown=((3.2, 0.0, 2.4), (5.2, 3.7, 3.7)), look=(14.0, 2.6), up_shade=0.16, blow=(0.55, 0, 0.05),
        limbs=[
            (None, [(0, 0, -0.5), (0, 0, 0), (0.22, 0.02, 0.5), (0.62, 0.05, 0.95), (1.1, 0.02, 1.35)]),
            (0, [(1.1, 0.02, 1.35), (1.85, 0.2, 1.75), (2.6, 0.12, 2.3), (3.3, -0.22, 2.8), (4.3, -0.12, 3.35), (5.4, 0.22, 3.75), (6.3, 0.2, 4.15)]),
            (0, [(0.95, 0.03, 1.22), (1.0, -0.14, 2.0), (1.55, 0.12, 2.75), (2.05, 0.02, 3.5), (3.0, 0.16, 4.1), (3.9, 0.1, 4.85), (4.8, 0.0, 5.15)]),
            (0, [(0.3, 0.02, 0.6), (0.02, 0.38, 1.3), (0.25, 0.92, 1.95), (0.62, 1.32, 2.5), (1.4, 1.95, 3.1), (2.4, 2.45, 3.55), (3.5, 2.9, 3.75)]),
            (0, [(0.5, 0.04, 0.82), (0.3, -0.5, 1.5), (0.55, -1.2, 2.05), (1.1, -1.75, 2.6), (2.1, -2.4, 3.05), (3.3, -2.9, 3.35)]),
            (1, [(2.0, 0.2, 1.85), (2.6, -0.8, 2.2), (3.2, -1.5, 2.45), (4.2, -1.95, 2.95), (5.2, -2.3, 3.3)]),
            (1, [(2.7, 0.1, 2.35), (3.3, 0.9, 2.7), (4.1, 1.5, 3.05), (5.1, 2.0, 3.45), (5.9, 2.4, 3.5)]),
            (2, [(1.5, 0.1, 2.7), (1.5, -0.8, 3.2), (2.2, -1.4, 3.75), (3.2, -1.7, 4.1)]),
            (2, [(2.05, 0.02, 3.5), (2.5, 0.8, 4.0), (3.3, 1.4, 4.35), (4.3, 1.5, 4.7)]),
        ],
        masses=[
            (-0.15, 0.25, 2.45, 0.95, 1.3, 0.7), (1.0, -1.6, 3.0, 1.25, 1.2, 0.75), (1.1, 1.6, 3.2, 1.25, 1.2, 0.75), (1.9, 0.0, 3.95, 1.45, 1.35, 0.8), (3.2, -1.8, 4.15, 1.5, 1.25, 0.8), (3.3, 1.7, 4.45, 1.5, 1.25, 0.8),
            (4.3, 0.0, 5.1, 1.65, 1.45, 0.85), (5.8, -1.3, 4.6, 1.4, 1.25, 0.8), (5.7, 1.5, 4.6, 1.4, 1.25, 0.8), (6.9, 0.2, 4.3, 1.1, 1.25, 0.75), (2.9, -3.0, 3.3, 1.3, 0.9, 0.65), (3.2, 3.0, 3.6, 1.3, 0.9, 0.7),
            (5.0, -2.6, 3.4, 1.2, 0.9, 0.65), (5.3, 2.8, 3.5, 1.2, 0.9, 0.65), (7.1, -0.7, 3.25, 0.8, 0.9, 0.55), (0.1, -1.1, 2.0, 0.8, 0.9, 0.5), (6.6, 1.6, 3.2, 0.8, 0.8, 0.5),
        ]),
    # Monterey cypress, 11 m tall, 12 m wide: bare forked trunk, writhing limbs, flat pads in tiers with sky between them
    "cypress_a": dict(
        kind="cypress", seed=41, trunk_r=0.46, tip_r=0.0100, clusters=1000, cards=(3, 4), size=(0.46, 0.76), clear=(1.6, 5.0), droop=-0.06, elbow=0.42, jitter=0.09, writhe=0.09, lumps=1.6, flare=0.9, burls=4, old_r=0.06, spacing=0.54, per=8, tropism=(0.03, 0, 0.08),
        crown=((1.1, 0.0, 6.9), (6.6, 5.8, 3.8)), look=(21.0, 5.2), normal_z=0.62, up_shade=0.10, own=0.26, mass_edge=1.15, dead=0.22, card_opts=dict(up=0.42, out=0.52, spread=0.80, sag=0.0, bend=(0.14, 0.34)), card_opts_far=dict(up=0.38, out=0.50, sag=0.0),
        limbs=[
            (None, [(0, 0, -0.55), (0, 0, 0), (0.10, 0.04, 0.55), (0.06, 0.10, 1.1), (0.26, 0.04, 1.7)]),
            (0, [(0.26, 0.04, 1.7), (0.75, -0.10, 2.5), (0.70, 0.25, 3.5), (1.25, 0.45, 4.4), (1.35, 0.10, 5.5), (0.85, -0.25, 6.5), (1.15, -0.15, 7.7), (1.9, 0.1, 8.7), (2.3, 0.15, 9.5)]),
            (0, [(0.20, 0.06, 1.45), (0.95, -0.35, 2.2), (2.05, -0.55, 2.9), (2.6, -0.25, 3.9), (3.1, 0.15, 5.0), (4.0, 0.25, 5.9), (5.1, 0.2, 6.6), (6.0, 0.3, 7.1)]),
            (0, [(0.08, 0.08, 1.15), (-0.55, 0.35, 2.0), (-1.35, 0.35, 3.0), (-1.45, -0.05, 4.2), (-2.1, -0.35, 5.3), (-2.9, -0.1, 6.3), (-3.3, 0.25, 7.3)]),
            (1, [(0.72, 0.2, 3.2), (1.0, 1.15, 4.0), (0.65, 1.95, 5.0), (0.95, 2.7, 6.0), (1.5, 3.5, 6.8)]),
            (2, [(1.5, -0.48, 2.5), (1.5, -1.4, 3.5), (1.0, -2.1, 4.6), (1.25, -2.9, 5.7), (0.8, -3.8, 6.4)]),
            (3, [(-1.4, 0.05, 3.9), (-2.0, -1.0, 4.8), (-2.3, -1.9, 5.7), (-3.0, -2.6, 6.2)]),
            (2, [(2.65, -0.15, 4.2), (3.2, 1.0, 5.0), (3.6, 1.9, 5.9), (4.3, 2.5, 6.4)]),
            (1, [(1.3, 0.35, 4.9), (0.55, 0.95, 5.9), (-0.2, 1.35, 7.1), (-0.8, 1.6, 8.0)]),
            (1, [(1.1, -0.05, 5.9), (2.2, -0.5, 6.9), (2.9, -0.9, 7.9), (3.4, -1.0, 8.6)]),
        ],
        snags=[(3, [(-1.4, 0.2, 3.3), (-2.2, 0.6, 3.6), (-2.9, 0.5, 4.3), (-3.3, 0.7, 4.6)], (0.050, 0.010)), (2, [(2.3, -0.45, 3.3), (3.1, -1.0, 3.45), (3.7, -1.1, 4.0)], (0.045, 0.010)), (10, [(-2.3, 0.6, 3.7), (-2.7, 0.9, 3.8), (-2.9, 1.3, 4.1)], (0.022, 0.008))],
        masses=[
            (1.9, 0.1, 10.2, 2.0, 1.7, 0.42), (3.7, -1.1, 9.3, 1.6, 1.4, 0.38), (-0.8, 1.6, 8.75, 1.7, 1.5, 0.40), (0.5, -1.5, 9.1, 1.4, 1.2, 0.34),
            (5.7, 0.3, 7.7, 1.7, 1.6, 0.40), (-3.4, 0.3, 7.9, 1.9, 1.6, 0.42), (1.6, 3.8, 7.35, 1.8, 1.4, 0.40), (0.8, -4.1, 6.95, 1.8, 1.4, 0.40), (4.5, 2.7, 6.95, 1.5, 1.3, 0.36), (-3.3, -2.8, 6.75, 1.6, 1.3, 0.38), (3.7, -3.0, 7.2, 1.5, 1.3, 0.36),
            (-4.6, 1.4, 6.1, 1.1, 1.0, 0.30), (6.3, -1.2, 6.2, 1.2, 1.0, 0.32), (2.5, 1.1, 6.0, 1.0, 0.9, 0.28), (-1.7, -1.1, 5.9, 1.1, 0.9, 0.28), (-2.0, 3.2, 6.4, 1.2, 1.0, 0.32), (2.2, -2.0, 5.3, 0.9, 0.8, 0.26),
        ]),
    # Monterey cypress flagged by the wind, 8 m tall: dead wood to windward, everything alive streams to +X
    "cypress_b": dict(
        kind="cypress", seed=52, trunk_r=0.37, tip_r=0.0090, clusters=860, cards=(3, 4), size=(0.42, 0.70), clear=(1.3, 3.2), droop=-0.04, elbow=0.42, jitter=0.09, writhe=0.08, lumps=1.8, flare=0.95, burls=4, old_r=0.06, spacing=0.50, per=8, tropism=(0.16, 0, 0.03), bark=(7600, 2900, 440), old_width=0.68,
        crown=((4.5, 0.0, 4.7), (4.4, 3.4, 3.2)), look=(17.0, 3.9), normal_z=0.62, up_shade=0.10, own=0.26, mass_edge=1.15, dead=0.30, blow=(0.95, 0, 0.0), card_opts=dict(up=0.24, out=0.34, spread=0.72, sag=0.0, bend=(0.14, 0.34)), card_opts_far=dict(up=0.22, out=0.34, sag=0.0),
        limbs=[
            (None, [(0, 0, -0.5), (0, 0, 0), (0.2, 0.03, 0.6), (0.35, -0.08, 1.3), (0.85, 0.0, 2.0)]),
            (0, [(0.85, 0.0, 2.0), (1.5, 0.2, 2.7), (1.65, 0.05, 3.7), (2.2, -0.2, 4.5), (3.1, -0.05, 5.1), (4.1, 0.15, 5.55), (5.3, 0.1, 5.8)]),
            (1, [(1.6, 0.1, 3.3), (1.65, -0.3, 4.3), (1.85, -0.15, 5.3), (2.5, 0.1, 6.2), (3.5, 0.1, 6.75), (4.7, 0.1, 7.0)]),
            (0, [(0.6, -0.04, 1.7), (1.25, -0.65, 2.4), (2.1, -1.2, 3.0), (3.1, -1.6, 3.5), (4.3, -1.9, 3.9), (5.4, -2.0, 4.1)]),
            (1, [(1.2, 0.1, 2.4), (1.7, 0.95, 3.1), (2.4, 1.5, 3.7), (3.4, 1.85, 4.2), (4.6, 2.1, 4.5)]),
        ],
        snags=[(0, [(0.32, -0.05, 1.15), (-0.12, -0.25, 1.8), (-0.35, -0.15, 2.6), (-0.9, 0.1, 3.2)], (0.080, 0.012)), (2, [(1.66, -0.25, 4.5), (1.1, -0.5, 5.0), (0.9, -0.45, 5.8)], (0.050, 0.010)), (1, [(1.55, 0.2, 3.0), (1.0, 0.55, 3.6), (0.5, 0.5, 4.4), (0.45, 0.65, 4.9)], (0.060, 0.010)), (5, [(-0.3, -0.18, 2.4), (-0.75, -0.45, 2.7), (-0.9, -0.5, 3.1)], (0.030, 0.008))],
        masses=[
            (2.6, 0.0, 6.8, 1.1, 1.0, 0.34), (4.0, 0.1, 7.3, 1.7, 1.2, 0.38), (5.8, 0.15, 7.1, 1.6, 1.1, 0.34),
            (4.6, -1.0, 5.85, 1.6, 1.0, 0.32), (6.3, 0.4, 5.95, 1.6, 1.1, 0.34), (3.6, 1.3, 5.6, 1.3, 0.9, 0.30),
            (5.0, 2.0, 4.95, 1.6, 0.9, 0.32), (5.4, -2.0, 4.5, 1.7, 0.95, 0.32), (3.4, -1.6, 4.0, 1.1, 0.7, 0.27), (3.1, 1.6, 4.3, 1.0, 0.7, 0.26), (7.1, -1.1, 4.8, 1.0, 0.9, 0.28), (6.9, 1.6, 4.6, 0.9, 0.8, 0.27),
        ]),
}


def recipe(name):
    """The recipe with its overall scale applied to limbs, leaf masses and crown (the trunk below 1.2 m keeps its size)."""
    R = dict(RECIPES[name]); k = np.array(R.get("scale", (1, 1, 1)), float); f = lambda p: tuple(np.array(p, float) * (1 + (k - 1) * float(np.clip((p[2] - 0.3) / 2.0, 0, 1))))
    R["limbs"] = [(p, [f(q) for q in pts]) for p, pts in R["limbs"]]; R["masses"] = [tuple(np.array(m[:3]) * k) + tuple(np.array(m[3:]) * k ** 0.5) for m in R["masses"]]
    R["crown"] = (tuple(np.array(R["crown"][0]) * k), tuple(np.array(R["crown"][1]) * k)); return R


# ================================================================================================ skeleton
def limb_nodes(R, step=0.15):
    """The hand-placed limbs as a node list, each limb joined to the nearest node of its parent limb."""
    X, par, of = [], [], []; rng = np.random.default_rng(R["seed"])
    for li, (p, pts, *_) in enumerate(R["limbs"] + R.get("snags", [])):
        C = catmull(pts, step); n = len(C)
        w = np.stack([np.interp(np.arange(n), np.linspace(0, n - 1, max(n // 4, 3)), rng.normal(size=max(n // 4, 3))) for _ in range(3)], 1)
        fade = np.minimum(np.arange(n) / 6.0, 1)[:, None]
        C = C + w * fade * (0.02 if li == 0 else R.get("writhe", 0.05))
        if p is None:
            base, start = -1, 0
        else:
            ids = [i for i, o in enumerate(of) if o == p]
            base = ids[int(np.argmin([np.linalg.norm(X[i] - C[0]) for i in ids]))]; start = 1
        for k in range(start, n):
            X.append(C[k]); par.append(base if k == start else len(X) - 2); of.append(li)
    return np.array(X), np.array(par), np.array(of)


def leaf_points(R):
    """Attraction points: each mass is a shell of sub-clumps, each sub-clump a handful of points toward the light."""
    spacing, per = R.get("spacing", 0.60), R.get("per", 9); rng = np.random.default_rng(R["seed"] + 100); cc = np.array(R["crown"][0], float); out, tag = [], []
    for mi, m in enumerate(R["masses"]):
        c, r = np.array(m[:3], float), np.array(m[3:6], float)
        o = norm(norm((c - cc) * (1, 1, 0.8)) + (0, 0, 0.55))
        cand = norm(rng.normal(size=(500, 3))); cand = cand[(cand @ o + 0.55 * cand[:, 2]) > rng.uniform(-0.75, 0.05, len(cand))]
        rad = rng.uniform(0.62, 0.98, len(cand))[:, None]; q = c + cand * r * rad
        keep = []
        for i in range(len(q)):
            if all(np.linalg.norm((q[i] - q[j]) * (1, 1, 1.35)) > spacing for j in keep):
                keep.append(i)
        for i in keep:
            k = max(3, int(rng.poisson(per))); d = norm(rng.normal(size=(k, 3)) + cand[i] * 0.9 + (0, 0, 0.35))
            out.append(q[i] + d * rng.uniform(0.12, 0.42, (k, 1)) * (1, 1, 0.7)); tag += [mi] * k
    return np.concatenate(out), np.array(tag)


def skeleton(R):
    X, par, of = limb_nodes(R); P, _ = leaf_points(R); hand = len(X); limb = np.r_[of]; tr = np.nonzero(of == 0)[0]; of = of >= len(R["limbs"])
    X, par = grow(X, par, P, step=0.15, reach=R.get("reach", 1.7), kill=R.get("kill", 0.23), tropism=R.get("tropism", (0, 0, 0.06)), wander=R.get("wander", 0.16), seed=R["seed"])
    tn = int(tr[np.argmin(np.abs(X[tr, 2] - 0.7))])      # a node of the trunk itself: low forks can pass closer to its axis
    r, e, order, ch = pipe_radii(X, par, R["tip_r"], R["trunk_r"], tn)
    for li in range(len(R["limbs"]), len(R["limbs"]) + len(R.get("snags", []))):
        k = np.nonzero(limb == li)[0]; a, b = R["snags"][li - len(R["limbs"])][2] if len(R["snags"][li - len(R["limbs"])]) > 2 else (0.055, 0.012); r[k] = np.linspace(a, b, len(k)) * np.interp(np.arange(len(k)), np.arange(0, len(k) + 4, 4), np.random.default_rng(li).uniform(0.85, 1.2, len(np.arange(0, len(k) + 4, 4))))
    X = droop_and_elbow(X, par, r, order, ch, droop=R.get("droop", 0.42), elbow=R.get("elbow", 0.38), jitter=R.get("jitter", 0.07), seed=R["seed"] + 1)
    print(f"  skeleton: {len(X)} nodes, {sum(1 for c in ch if not c)} tips, pipe exponent {e:.2f}, trunk r {r[tn]:.2f}", flush=True)
    R["snag_nodes"] = np.r_[of, np.zeros(len(X) - hand, bool)]; return X, par, r, order, ch


# ================================================================================================ limbs
OLD_U, YOUNG_U = (0.006, 0.6815), (0.6935, 0.994)      # the bark map holds two strips side by side: old furrowed bark, smooth young bark


def simplify(P, R, tol):
    """Indices of a Douglas-Peucker simplification of (x, y, z, r) with a tolerance per point."""
    keep = np.zeros(len(P), bool); keep[[0, -1]] = True; st = [(0, len(P) - 1)]
    Q = np.c_[P, R]
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        d = Q[b] - Q[a]; t = np.clip(((Q[a + 1:b] - Q[a]) @ d) / max(d @ d, 1e-12), 0, 1)
        e = np.linalg.norm(Q[a + 1:b] - Q[a] - t[:, None] * d, axis=1) / tol[a + 1:b]; k = int(np.argmax(e))
        if e[k] > 1:
            keep[a + 1 + k] = True; st += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.nonzero(keep)[0]


def limbs_mesh(X, par, r, ch, budget, sway, detail=1.0, min_r=0.0, seed=0, lumps=1.0, old_r=0.085, flare=0.5, old_width=0.8, burls=3):
    """Swept tubes for the most important runs, thick ones first; each limb is welded to the mesh of its parent.  The trunk gets
    root flare, flutes and burls.  Returns dict of arrays (P, N, UV, S = sway, T)."""
    import dk
    rng = np.random.default_rng(seed); runs = []; owner = np.full(len(X), -1)
    for run in chains(par, r, ch):
        first = len(runs) == 0
        if not first and len(run) < 3:
            continue
        rad = r[run].copy(); path, sw_, heel = X[run], sway[run], None
        if not first:
            rad[0] = min(rad[0], rad[1] * 1.12); b = q_ = run[0]; rb = r[b]; back = 0.0
            while par[q_] >= 0 and back < 1.3 * rb:
                back += np.linalg.norm(X[q_] - X[par[q_]]); q_ = par[q_]
            if rad[1] > 0.42 * rb and rb > 0.03 and q_ != b:      # a thick limb runs up inside its parent, flush with the bark, before it leaves: no heel below the fork
                t = norm(X[b] - X[q_]); o = X[run[min(4, len(run) - 1)]] - X[b]; o = o - t * (o @ t); lo = np.linalg.norm(o); f1 = max(rb - rad[1] * 1.02, 0.0); far = np.nonzero((X[run[1:]] - X[b]) @ (o / max(lo, 1e-9)) > 1.15 * f1 + 0.01)[0]
                if lo > 1e-6 and len(far) and len(run) - 1 - far[0] >= 2:
                    k = 1 + far[0]; o = o / lo; heel = o; path = np.vstack([X[q_] + o * 0.40 * max(r[q_] - rad[1], 0), X[b] + o * f1 * 0.94, X[run[k:]]]); rad = np.r_[0.62 * rad[1], 0.96 * rad[1], r[run[k:]]]; sw_ = np.r_[sway[q_], sway[b], sway[run[k:]]]
        owner[run if first else run[1:]] = len(runs)
        runs.append(dict(P=path, r=rad, base=-1 if first else run[0], sw=sw_, heel=heel, w=1e9 if first else rad[1] ** 1.1 * np.linalg.norm(np.diff(X[run], axis=0), axis=1).sum()))
    order = sorted(range(len(runs)), key=lambda q: -runs[q]["w"]); rank = {}
    # dense centre lines and the distance-field segments of every run (parents are always available this way)
    SA, SB, RA, RB, cs = [], [], [], [], [0]
    for q in runs:
        D = catmull(np.c_[q["P"], q["r"], q["sw"]], 0.05); q["R"], q["s"] = np.maximum(D[:, 3], 0.002), D[:, 4]
        for i in range(1, len(D)):                      # wood tapers after a fork, it does not step
            q["R"][i] = max(q["R"][i], q["R"][i - 1] - 0.15 * 0.05)
        i = np.arange(len(D)); p = D[:, :3]
        for _ in range(2):                              # no bend tighter than the limb is thick
            c = np.vstack([np.zeros((1, 3)), np.cumsum(p, 0)]); m = np.minimum(np.minimum(i, len(D) - 1 - i), np.round(0.9 * q["R"] / 0.05).astype(int)); p = (c[i + m + 1] - c[i - m]) / (2 * m + 1)[:, None]
        q["p"] = p; D[:, :3] = p
        k = np.unique(np.r_[np.arange(0, len(D), 2), len(D) - 1]); SA.append(D[k[:-1], :3]); SB.append(D[k[1:], :3]); RA.append(q["R"][k[:-1]]); RB.append(q["R"][k[1:]]); cs.append(cs[-1] + len(k) - 1)
    SA, SB, RA, RB, cs = np.concatenate(SA), np.concatenate(SB), np.concatenate(RA), np.concatenate(RB), np.array(cs)
    todo, total = [], 0
    for qi in order:
        q = runs[qi]; P, R, sw = q["p"], q["R"], q["s"]; first = q["base"] < 0; pr = -1 if first else owner[q["base"]]
        if R[min(3, len(R) - 1)] < min_r or (pr >= 0 and pr not in rank and not first):
            continue
        a0 = 0; force = []
        if pr >= 0:                                     # start where the limb leaves its parent
            dp = chain_distance(P, np.full(len(P), pr), SA, SB, RA, RB, cs); out = np.nonzero(dp > (-1.05 if q["heel"] is None else -1.9) * R)[0]      # thick limbs start deep in the wood, so that no blunt end shows where the parent is lean
            if len(out) == 0 or len(P) - out[0] < 4:
                continue
            a0 = max(out[0] - 1, 0) if out[0] > 0 else int(np.argmin(dp[:max(4, int(R[0] / 0.05))]))
            R = np.minimum(R, np.where(dp < 0, np.maximum(0.88 * -dp, 0.25 * R + 0.75 * R * smoothstep(-0.9, -0.25, dp / R)), R))      # first ring stays buried
            x0 = np.nonzero(dp > -0.1 * R)[0]; x0 = int(x0[0]) if len(x0) else a0; rf = float(R[min(x0 + 1, len(R) - 1)])
            if rf > 0.03 and detail > 0.6:
                force = [x0 + int(round(f * rf / 0.05)) for f in ((-1.2, -0.5, 0.0, 0.5, 1.1, 2.0) if rf > 0.055 else (0.0, 0.8, 2.0))]
        else:
            z = P[:, 2]; force = [int(np.argmin(np.abs(z - h))) for h in ((-0.12, 0.06, 0.18, 0.34, 0.58, 0.9) if detail > 0.6 else (0.0, 0.3, 0.9) if detail > 0.35 else (0.05, 0.6))]
        ds = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)]; eta = np.cumsum(ds / (q["R"] * 7 + 0.15))
        cuts = [a0]; r0 = R[a0]                         # split where it has thinned a lot, so sides and bark repeats can drop
        for i in range(a0, len(R)):
            if R[i] < 0.45 * r0 and len(R) - i > 8 and i - cuts[-1] > 6:
                cuts.append(i); r0 = R[i]
        cuts.append(len(R) - 1); parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            p, rr = P[a:b + 1], R[a:b + 1]; tol = ((0.14 + 0.12 * smoothstep(0.24, 0.09, rr)) * rr + 0.045 * smoothstep(0.12, 0.025, rr) + 0.003) / detail; idx = simplify(p, rr, tol)
            acc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; gap = (3.0 * rr + 0.7) / detail; full = [int(idx[0])]
            for j in idx[1:]:
                k = max(1, int(math.ceil((acc[j] - acc[full[-1]]) / gap[full[-1]]))); full += [int(x) for x in np.unique(np.linspace(full[-1], j, k + 1).astype(int))[1:]]
            idx = np.unique(full + [f - a for f in force if 0 < f - a < len(p) - 1]); R0 = float(np.max(rr))
            sides = max(3, min(26, int(round((2.1 + 20 * R0 ** 0.74 + 8 * smoothstep(0.16, 0.36, R0)) * detail ** 0.7)))); rep = max(1, int(round(TAU * R0 / old_width))) if R0 >= old_r else 1
            if detail < 0.5:
                rep = min(rep, 2)
            sides = int(math.ceil(sides / rep) * rep); parts.append([p, rr, sw[a:b + 1], idx, sides, rep, R0 >= old_r, eta[a:b + 1]]); total += 2 * sides * (len(idx) - 1)
        if total > budget and todo:
            break
        rank[qi] = len(rank); todo.append((qi, pr, a0, parts))
    out = dict(P=[], N=[], UV=[], S=[], T=[]); base = 0
    lob_a, lob_w = np.sort(rng.uniform(0, TAU, 5)) + rng.uniform(-0.2, 0.2, 5), rng.uniform(0.5, 1.25, 5)
    bur = [(rng.uniform(0.35, 1.4), rng.uniform(0, TAU), rng.uniform(0.09, 0.16)) for _ in range(burls)]
    geo = {}; busy = {q[1] for q in todo}
    for qi, pr, a0, parts in todo:
        first = pr < 0; v0 = rng.random(); uprev = None; mine = []
        for p, rr, s, idx, sides, rep, old, eta in parts:
            t = np.empty_like(p); t[1:-1] = p[2:] - p[:-2]; t[0] = p[1] - p[0]; t[-1] = p[-1] - p[-2]; t = norm(t)
            u = np.empty_like(p); h0 = perp(t[0]) if uprev is None else uprev; u[0] = norm(h0 - t[0] * (h0 @ t[0]))
            for i in range(1, len(p)):
                u[i] = norm(u[i - 1] - t[i] * (u[i - 1] @ t[i]))
            uprev = u[-1]; w = np.cross(t, u); th = np.arange(sides + 1) / sides * TAU
            c, cu, cw, Rk = p[idx], u[idx], w[idx], rr[idx]; m, k = len(idx), sides + 1
            D = np.cos(th)[None, :, None] * cu[:, None] + np.sin(th)[None, :, None] * cw[:, None]; Q = c[:, None] + D * Rk[:, None, None]
            Q = Q.reshape(-1, 3); web, fN = np.zeros(m * k), D.reshape(-1, 3)
            if pr >= 0 and rr[0] > 0.016:
                Q, web, fN = weld(Q, fN, np.repeat(Rk, k) * smoothstep(0.016, 0.040, np.repeat(Rk, k)), geo[pr], KF)
            Q = Q.reshape(m, k, 3)
            F, web, fN = Q, web.reshape(m, k), fN.reshape(m, k, 3)
            nz = np.stack([np.repeat(np.cos(th)[None], m, 0) * 1.5, np.repeat(np.sin(th)[None], m, 0) * 1.5, np.repeat(eta[idx][:, None], k, 1)], -1).reshape(-1, 3) + (qi % 97) * 7.3
            H = (0.15 * dk.fbm3(nz * (1.3, 1.3, 1.0), 3, seed=3) + 0.08 * dk.fbm3(nz * (2.6, 2.6, 3.5), 2, seed=9)).reshape(m, k) * lumps * Rk[:, None] * smoothstep(0.012, 0.09, Rk)[:, None]
            if first:
                z = c[:, 2]; g = np.exp(-np.maximum(z + 0.02, 0) / 0.30)[:, None]
                lob = sum(a * np.maximum(np.cos(th[None] - ph), 0) ** 7 for ph, a in zip(lob_a, lob_w)); lob2 = sum(a * np.maximum(np.cos(th[None] - ph - 0.25), 0) ** 9 for ph, a in zip(lob_a, lob_w))
                H = H + Rk[:, None] * flare * (g * (0.2 + 1.5 * lob) + 0.22 * lob2 * np.exp(-np.maximum(z, 0) / 1.0)[:, None])
                for bz, bt, bs in bur:
                    da = np.angle(np.exp(1j * (th[None] - bt))) * Rk[:, None]; H = H + 0.07 * lumps * np.exp(-(da ** 2 + (z[:, None] - bz) ** 2) / bs ** 2)
            F = F + D * (H * (1 - web))[..., None]
            tx = np.empty_like(F); tx[:, 1:-1] = F[:, 2:] - F[:, :-2]; tx[:, 0] = tx[:, -1] = F[:, 1] - F[:, -2]
            ty = np.empty_like(F); ty[1:-1] = F[2:] - F[:-2]; ty[0] = F[1] - F[0]; ty[-1] = F[-1] - F[-2]
            ng = norm(np.cross(tx, ty)); ng = np.where((ng * D).sum(-1, keepdims=True) < 0, -ng, ng); nn = norm(ng * (1 - web[..., None]) + fN * web[..., None])
            if qi in busy:                              # kept for the limbs that will be welded onto this one
                i = np.arange(m - 1)[:, None] * k + np.arange(k - 1)[None]; q = np.stack([i, i + 1, i + k + 1, i + k], -1).reshape(-1, 4); mine.append((F.reshape(-1, 3), nn.reshape(-1, 3), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])))
            u0, u1 = OLD_U if old else YOUNG_U; circ = TAU * np.maximum(0.5 * (rr[1:] + rr[:-1]), 0.012) / rep
            vv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) * (u1 - u0) / circ)][idx] + v0; v0 = vv[-1]
            per = sides // rep
            for b in range(rep):
                cs_ = np.arange(b * per, (b + 1) * per + 1); kk = len(cs_); uu = u0 + (u1 - u0) * (cs_ - b * per) / per
                out["P"].append(F[:, cs_].reshape(-1, 3)); out["N"].append(nn[:, cs_].reshape(-1, 3)); out["S"].append(np.repeat(s[idx], kk))
                out["UV"].append(np.stack([np.repeat(uu[None], m, 0), np.repeat(vv[:, None], kk, 1)], -1).reshape(-1, 2))
                i = base + np.arange(m - 1)[:, None] * kk + np.arange(kk - 1)[None]; q = np.stack([i, i + 1, i + kk + 1, i + kk], -1).reshape(-1, 4)
                out["T"] += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]; base += m * kk
        if mine:
            o = np.cumsum([0] + [len(q[0]) for q in mine]); geo[qi] = np.concatenate([q[0] for q in mine]), np.concatenate([q[1] for q in mine]), np.concatenate([q[2] + b for q, b in zip(mine, o)])
    M = {k: np.concatenate(v) for k, v in out.items()}
    if os.environ.get("DK_STATS"):
        for qi, pr, a0, parts in todo[:14]:
            print("   run r %.3f" % runs[qi]["r"][1], [(z[4], len(z[3])) for z in parts])
    print(f"  limbs: {len(todo)} of {len(runs)} runs, {len(M['T'])} tris, {len(M['P'])} verts", flush=True)
    return M


def path_length(X, par, order):
    L = np.zeros(len(X))
    for i in order:
        if par[i] >= 0:
            L[i] = L[par[i]] + np.linalg.norm(X[i] - X[par[i]])
    return L


def sway_field(X, par, r, order, trunk_free=1.6):
    """0 on the trunk, 1 at the ends of the longest limbs; bark and leaves read the same field so they move together."""
    L = path_length(X, par, order); s = np.zeros(len(X))
    for i in order:
        p = par[i]
        if p >= 0:
            s[i] = s[p] + np.linalg.norm(X[i] - X[p]) * (0.010 / (r[i] + 0.010)) ** 0.55
    return (s / np.percentile(s, 98)).clip(0, 1) ** 1.25


# ================================================================================================ atlas
ATLAS, CELL = 2048, 512


def outline(alpha, thr=0.30, pad=2):
    """Tight polygons for a cell: a strip of three rows and a strip of two, in cell fractions (x right, y up)."""
    from scipy.optimize import linprog
    h, w = alpha.shape; m = alpha > thr; rows = np.nonzero(m.any(1))[0]; top = 1 - max(rows[0] - pad, 0) / h
    y = 1 - (rows + 0.5) / h; L = np.array([np.argmax(m[r]) - pad for r in rows]) / w; Rr = np.array([w - np.argmax(m[r][::-1]) + pad for r in rows]) / w
    L, Rr = np.clip(L, 0, 1), np.clip(Rr, 0, 1); ys = np.r_[y + 0.5 / h, y - 0.5 / h].clip(0, top); L, Rr = np.r_[L, L], np.r_[Rr, Rr]

    def solve(kn):
        kn = np.array(kn); B = np.zeros((len(ys), len(kn))); i = np.clip(np.searchsorted(kn, ys, "right") - 1, 0, len(kn) - 2); f = (ys - kn[i]) / (kn[i + 1] - kn[i])
        B[np.arange(len(ys)), i] = 1 - f; B[np.arange(len(ys)), i + 1] += f; wt = np.zeros(len(kn)); d = np.diff(kn); wt[:-1] += d / 2; wt[1:] += d / 2
        a = linprog(-wt, A_ub=B, b_ub=L, bounds=(0, 1)); b = linprog(wt, A_ub=-B, b_ub=-Rr, bounds=(0, 1)); return wt @ (b.x - a.x), kn, a.x, b.x
    strip = min((solve([0, ym * top, top]) for ym in (0.3, 0.4, 0.5, 0.6, 0.7)), key=lambda q: q[0]); fold = solve([0, top])
    return dict(strip=strip[1:], fold=fold[1:])


class Atlas:
    """2048 map: 8 twig cells in rows 0-1, 4 spray cells in row 2, far views in row 3."""

    def __init__(s, cells):
        n = ATLAS; s.rgb = np.zeros((n, n, 3), np.float32); s.a = np.zeros((n, n), np.float32); s.n = np.zeros((n, n, 3), np.float32); s.n[..., 2] = 1
        s.orm = np.zeros((n, n, 3), np.float32); s.orm[..., 0] = 1; s.orm[..., 1] = 0.6; s.cells = []
        for i, c in enumerate(cells):
            r, q = divmod(i, 4); s.put(q * CELL, r * CELL, c); o = outline(c["a"])
            s.cells.append(dict(u0=q * CELL / n, v1=1 - r * CELL / n, du=CELL / n, size=c["size"], bx=c["bx"], fill=float((c["a"] > 0.5).mean()), alpha=c["a"], **o))

    def put(s, x, y, c):
        h, w = c["a"].shape; q = (slice(y, y + h), slice(x, x + w)); s.rgb[q], s.a[q], s.n[q] = c["rgb"], c["a"], c["n"]; s.orm[q] = np.stack([c["ao"], c["rough"], c["trans"]], -1)

    def finish(s, path, qb=80, qn=82, qo=74, limit=None):
        """Bleed colour outwards, then write base (WebP + alpha), normal and ORM (JPEG), compressed until all three fit in `limit` bytes."""
        import dk
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        from PIL import Image
        m = s.a > 0.35; idx = distance_transform_edt(~m, return_distances=False, return_indices=True); d = distance_transform_edt(~m)

        def bleed(x, soft):                             # nearest colour close to the leaves, blurred further out: cheap to compress, clean in the mips
            near = x[idx[0], idx[1]]; w = np.clip((d - 3) / 10, 0, 1)[..., None]; far = np.stack([gaussian_filter(near[..., k], soft) for k in range(3)], -1); return near * (1 - w) + far * w
        base = np.concatenate([bleed(s.rgb, 9), s.a[..., None]], -1); nn = norm(bleed(s.n, 9)); nn = np.where(m[..., None], s.n, nn); orm = bleed(s.orm, 9)
        n = ATLAS // 2; half = lambda x: x.reshape(n, 2, n, 2, 3).mean((1, 3))     # 400 texels per metre are plenty for shading, the outline needs the full 2048
        base = Image.fromarray((np.clip(base, 0, 1) * 255 + 0.5).astype(np.uint8)); nn = norm(half(nn)); orm = half(orm)
        while True:
            base.save(path + "_b.webp", quality=qb, method=6, exact=True, alpha_quality=70); dk.save_normal(path + "_n.jpg", nn, qn); dk.save_img(path + "_o.jpg", orm, qo); size = sum(os.path.getsize(path + k) for k in ("_b.webp", "_n.jpg", "_o.jpg"))
            if limit is None or size <= limit or qb < 50:
                break
            qb, qn, qo = qb - 6, qn - 5, qo - 5
        print("  atlas:", [f"{os.path.getsize(path + k) / 1024:.0f} KB" for k in ("_b.webp", "_n.jpg", "_o.jpg")], "at quality", qb, qn, qo, flush=True)


# ================================================================================================ foliage
def dome_normal(P, R, k=6.0):
    """Outward normal of the leaf mass a point belongs to, eased toward the normal of the whole crown."""
    M = np.array(R["masses"], float); c, r = M[:, :3], M[:, 3:6].copy(); q = (P[:, None] - c) / r; d = np.linalg.norm(q, axis=2)
    if "normal_z" in R:                                 # flat pads are made of upswept tufts: shade them as fuller bodies so that a low sun catches their sides
        r[:, 2] = np.maximum(r[:, 2], R["normal_z"] * 0.5 * (r[:, 0] + r[:, 1])); q = (P[:, None] - c) / r
    w = np.exp(-k * (d - d.min(1, keepdims=True))); g = q / r; g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 1e-6); g = (g * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    cc, cr = np.array(R["crown"][0], float), np.array(R["crown"][1], float); C = norm((P - cc) / cr ** 2)
    a = R.get("mass_shade", 0.62); return norm(a * norm(g) + (1 - a) * C + (0, 0, R.get("up_shade", 0.08))), d.min(1)


def poisson_pick(P, prio, dmin):
    """Greedy pick in priority order with a minimum distance."""
    order = np.argsort(-prio, kind="stable"); g = {}; keep = []
    for i in order:
        k = tuple(np.floor(P[i] / dmin).astype(int)); ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in g.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        if ((P[i] - P[j]) ** 2).sum() < dmin * dmin:
                            ok = False; break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            g.setdefault(k, []).append(i); keep.append(i)
    return np.array(keep)


def pick_n(P, prio, n):
    lo, hi = 0.02, 3.0
    for _ in range(18):
        d = 0.5 * (lo + hi); k = poisson_pick(P, prio, d)
        if len(k) > n:
            lo = d
        else:
            hi = d
    return poisson_pick(P, prio, hi)


def twig_sites(X, par, r, order, ch, n, seed, back=0.95, clear=None, R=None):
    """Places where leafy twigs leave the thin branches: every tip first, then along the last stretch of each branch."""
    rng = np.random.default_rng(seed); tip = np.zeros(len(X))
    for i in order[::-1]:
        p = par[i]
        if p >= 0:
            tip[p] = max(tip[p], tip[i] + np.linalg.norm(X[i] - X[p]))
    ok = (tip < back) & (par >= 0)
    if clear:                                           # keep the fork open: no leaves close to the trunk below this height
        ok &= ~((np.linalg.norm(X[:, :2] - X[0, :2], axis=1) < clear[0]) & (X[:, 2] < clear[1]))
    if R is not None and "snag_nodes" in R:
        ok &= ~R["snag_nodes"]
    if R is not None:                                   # leaves stay inside the leaf masses, so the bays between them stay open
        ok &= dome_normal(X, R)[1] < R.get("mass_edge", 1.16)
    cand = np.nonzero(ok)[0]; pr = rng.random(len(cand)) + 2.0 * (tip[cand] < 1e-6) - 0.8 * tip[cand]
    k = cand[pick_n(X[cand], pr, n)]; d = norm(X[k] - X[par[k]]); return k, d


ROAD_VIEWS = np.array([[math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)] for a in np.arange(12) / 12 * TAU for e in (0.0, -0.32)])


class Cards:
    """A batch of bent leaf cards. Fields: p base point, a axis, n facing, L scale (metres per cell), cell, style, twist, bend, sag."""

    def __init__(s):
        s.rows = []

    def add(s, p, a, n, L, cell, style=0, twist=0.0, bend=0.0, sag=0.0, node=-1, phase=0.0):
        s.rows.append((p, a, n, L, cell, style, twist, bend, sag, node, phase))

    def mesh(s, atlas, scale=1.0):
        P, UV, T, F, H, ow, base = [], [], [], [], [], [], 0
        for i, (p, a, n, L, cell, style, tw, bend, sag, node, ph) in enumerate(s.rows):
            c = atlas.cells[cell]; b = np.cross(a, n); L = L * scale; kn, l, r = c["strip"] if style != 1 else c["fold"]
            y = kn; col = [l, r] if style != 1 else [l, 0.5 * (l + r), r]
            if style == 2:                              # flat quad for the lowest LODs
                kn, l, r = c["fold"]; y = kn; col = [l, r]
            th = tw * (y - 0.35); bk = b[None] * np.cos(th)[:, None] + n[None] * np.sin(th)[:, None]
            C = p + a * (y * L)[:, None] - n * (bend * L * y ** 2)[:, None] - np.array([0, 0, 1.0]) * (sag * L * y ** 2)[:, None]
            V = np.stack([C + bk * ((x - c["bx"]) * L)[:, None] + (n * (bend * 0.9 * L * (x - l) * (r - x) * 4 / np.maximum(r - l, 1e-3))[:, None] if style == 1 else 0) for x in col], 1)
            U = np.stack([np.stack([c["u0"] + x * c["du"], c["v1"] - c["du"] + y * c["du"]], 1) for x in col], 1); m, k = len(y), len(col)
            q = np.array([[j * k + i_, j * k + i_ + 1, (j + 1) * k + i_ + 1, (j + 1) * k + i_] for j in range(m - 1) for i_ in range(k - 1)])
            tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); V = V.reshape(-1, 3); fn = vertex_normals(V, tri)
            P.append(V); UV.append(U.reshape(-1, 2)); T.append(tri + base); F.append(fn); H.append(np.repeat(y, k)); ow.append(np.full(len(V), i)); base += len(V)
        return dict(P=np.concatenate(P), UV=np.concatenate(UV), T=np.concatenate(T), F=np.concatenate(F), H=np.concatenate(H), own=np.concatenate(ow))


def facing(a, want, rng, avoid=None, tries=14, views=0.9):
    """Pick a roll for a card with axis `a`: face out of the crown, but never edge-on to most directions a rider looks from."""
    u = perp(a); w = np.cross(a, u); th = rng.uniform(0, TAU, tries); n = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w
    sc = 0.55 * (n @ want) + views * np.minimum(np.abs(n @ ROAD_VIEWS.T), 0.45).mean(1) / 0.45 + rng.uniform(0, 0.25, tries)
    if avoid is not None:
        sc -= 0.8 * np.maximum(np.abs(n @ np.array(avoid).T).max(1) - 0.55, 0)
    return n[int(np.argmax(sc))]


def twig_cards(R, X, sites, dirs, rng, per=(3, 4), size=(0.42, 0.68), cells=range(8), up=0.18, spread=0.92, bend=(0.18, 0.42), twist=0.45, sag=0.10, back=0.10, style_p=0.85, out=0.45):
    C = Cards(); O, depth = dome_normal(X[sites], R); weights = np.array(R.get("cell_w", [1, 1, 1, .7, 1, 1, 1, .6]), float)[:len(list(cells))]; weights /= weights.sum(); cells = list(cells)
    for i, s in enumerate(sites):
        m = rng.integers(per[0], per[1] + 1); ph = rng.random(); prev = []; main = norm(dirs[i] * 0.55 + O[i] * out + (0, 0, up) + np.array(R.get("blow", (0, 0, 0))))
        for j in range(m):
            side = norm(np.cross(main, rng.normal(size=3))); a = norm(main + side * spread * (0.25 if j == 0 else rng.uniform(0.6, 1.25))); a = norm(a + (0, 0, 0.9 * max(-0.32 - a[2], 0)))      # no card hangs like a curtain
            want = norm(O[i] + (0, 0, 0.25) + rng.normal(size=3) * 0.35); n = facing(a, want, rng, prev or None); prev.append(n); L = rng.uniform(*size) * (1.0 if j else 1.06)
            C.add(X[s] - a * L * back * rng.uniform(0.3, 1.4), a, n, L, int(rng.choice(cells, p=weights)), 1 if rng.random() < style_p else 0, rng.uniform(-twist, twist), rng.uniform(*bend), sag * rng.uniform(0.3, 1.4), s, ph)
    return C


def density_grid(meshes, atlas, cell=0.22, k=0.5):
    """Leaf area density of a card mesh, as extinction per metre."""
    from scipy.ndimage import gaussian_filter
    V, W = [], []; g = (np.arange(7) + 0.5) / 7
    for M, cards in meshes:
        T, P, UV = M["T"], M["P"], M["UV"]; A = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
        for (u, v) in [(a, b) for a in g for b in g if a + b < 1]:
            q = P[T[:, 0]] * (1 - u - v) + P[T[:, 1]] * u + P[T[:, 2]] * v; t = UV[T[:, 0]] * (1 - u - v) + UV[T[:, 1]] * u + UV[T[:, 2]] * v
            al = atlas.a[np.clip(((1 - t[:, 1]) * ATLAS).astype(int), 0, ATLAS - 1), np.clip((t[:, 0] * ATLAS).astype(int), 0, ATLAS - 1)] > 0.5; V.append(q[al]); W.append(A[al] / 21)
    V, W = np.concatenate(V), np.concatenate(W); lo = V.min(0) - 3 * cell; n = np.ceil((V.max(0) - lo) / cell).astype(int) + 4; G = np.zeros(n); i = ((V - lo) / cell).astype(int)
    np.add.at(G, (i[:, 0], i[:, 1], i[:, 2]), W * k / cell ** 3); return gaussian_filter(G, 0.7).astype(np.float32), lo, cell, float(W.sum())


OCC_DIRS = sphere_dirs(56)


def occlusion(P, N, grid, floor=0.10, gain=1.18, wrap=0.75):
    G, lo, cell, _ = grid; d = OCC_DIRS[OCC_DIRS[:, 2] > -0.45]; reps = np.concatenate([d, d[d[:, 2] > 0.1], d[d[:, 2] > 0.45]])       # the sky counts for more than the ground
    v = grid_visibility(G, lo.astype(np.float64), cell, P.astype(np.float64), N.astype(np.float64), reps.astype(np.float64), wrap, 0.16, 5.0); return np.clip(floor + (gain - floor) * v, 0, 1)


def finish_cards(C, atlas, R, sway, grid, rng, scale=1.0, own=None, noise=0.16, sway_top=0.12):
    """Turn cards into a mesh with bent normals and wind and occlusion colours."""
    own = R.get("own", 0.36) if own is None else own; M = C.mesh(atlas, scale); N, _ = dome_normal(M["P"], R); F = M["F"]; F = np.where((F * N).sum(1, keepdims=True) < 0, -F, F)
    j = rng.normal(size=(len(C.rows), 3))[M["own"]]; M["N"] = norm(N * (1 - own) + F * own + j * noise)
    ao = np.ones(len(N)) if grid is None else occlusion(M["P"] + N * 0.06, N, grid)
    node = np.array([q[9] for q in C.rows])[M["own"]]; ph = np.array([q[10] for q in C.rows])[M["own"]]; h = M["H"]
    M["C"] = np.stack([0.08 + 0.92 * h ** 1.3, np.clip(sway[node] + sway_top * h, 0, 1), ao, ph], 1); return M


# ================================================================================================ far cards
@njit(cache=True, parallel=True, fastmath=True)
def fetch(TX, lev, m, u, v, lod):
    from_ = np.empty((len(u), 10), np.float32)
    for i in prange(len(u)):
        n = lev[m[i], 12, 0]; q = min(max(lod[i], 0.0), n - 1.0); l = int(q + 0.5); o, w, h = lev[m[i], l, 0], lev[m[i], l, 1], lev[m[i], l, 2]
        x = u[i] * w - 0.5; y = v[i] * h - 0.5; ix = int(math.floor(x)); iy = int(math.floor(y)); fx = x - ix; fy = y - iy; x0 = ix % w; x1 = (ix + 1) % w; y0 = iy % h; y1 = (iy + 1) % h
        for c in range(10):
            from_[i, c] = ((TX[o + y0 * w + x0, c] * (1 - fx) + TX[o + y0 * w + x1, c] * fx) * (1 - fy) + (TX[o + y1 * w + x0, c] * (1 - fx) + TX[o + y1 * w + x1, c] * fx) * fy) / 255.0
    return from_


def ortho(M, tex, az, pxm, x0, z1, W, H, el=0.0, eng=False, bias=0.0):
    """Orthographic raster of a merged mesh from compass direction az (radians, Blender axes: 0 looks from -Y). Returns ids and basis."""
    import trees_view as V
    f = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)]); rt = np.array([math.cos(az), math.sin(az), 0.0]); up = np.cross(f, rt); P = M["P"]
    S = np.stack([(P @ rt - x0) * pxm, (z1 - P @ up) * pxm, np.ones(len(P)), 60 - P @ f], 1).astype(np.float32); TX, lev, cut = tex
    uv = np.stack([M["UV"][:, 0], 1 - M["UV"][:, 1]], 1).astype(np.float32)
    tid, B, zb, lod = V.raster(S, uv, M["T"].astype(np.int32), M["mat"].astype(np.int32), TX, lev, cut, np.ones(len(cut), bool), W, H, bias, 16, np.ones(len(M["T"]), np.float32), 8.0 if eng else 1.0, eng); return tid, B, lod, uv, (rt, up, f)


SWITCH = (33.0, 14.0, 6.0)            # pixels per metre at 1080 lines where the engine hands over to LOD1, LOD2 and LOD3


def coverage(M, tex, box, pxm, n=6, ss=2):
    """Filled pixels of the crown over compass directions, by the engine's cut-out rule at this size on screen."""
    (x0, x1, z0, z1) = box; W, H = int((x1 - x0) * pxm * ss) + 1, int((z1 - z0) * pxm * ss) + 1
    return [ortho(M, tex, a, pxm * ss, x0, z1, W, H, 0.06, True, math.log2(ss))[0] >= 0 for a in (np.arange(n) + 0.35) / n * TAU]


def bake_view(M, tex, az, W, H, pxm, x0, z1, grid, ss=4, shade_ao=0.40):
    """One far view: base colour (with a little of the crown's own depth), coverage, normal in the card's frame, occlusion, roughness, translucency."""
    from trees_twigs import enc
    tid, B, lod, uv, (rt, up, f) = ortho(M, tex, az, pxm * ss, x0, z1, W * ss, H * ss); m = tid >= 0; t = tid[m]; T = M["T"][t]; b1, b2 = B[m][:, 0:1], B[m][:, 1:2]; b0 = 1 - b1 - b2

    def ip(a):
        return a[T[:, 0]] * b0 + a[T[:, 1]] * b1 + a[T[:, 2]] * b2
    q = ip(uv); x = fetch(tex[0], tex[1], M["mat"][t].astype(np.int64), q[:, 0], q[:, 1], lod[t]); N = norm(ip(M["N"])); C = ip(M["C"])
    e1, e2 = M["P"][T[:, 1]] - M["P"][T[:, 0]], M["P"][T[:, 2]] - M["P"][T[:, 0]]; UVb = M["UV"]; d1, d2 = UVb[T[:, 1]] - UVb[T[:, 0]], UVb[T[:, 2]] - UVb[T[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; s = np.sign(det)[:, None]; tu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * s; tv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * s
    tu = norm(tu - N * (tu * N).sum(1, keepdims=True)); bt = np.cross(N, tu); bt *= np.where((bt * tv).sum(1, keepdims=True) < 0, -1, 1); nm = x[:, 4:7] * 2 - 1
    n = norm(tu * nm[:, 0:1] + bt * nm[:, 1:2] + N * nm[:, 2:3]); n = np.stack([n @ rt, n @ up, n @ f], 1); n[:, 2] = np.maximum(n[:, 2], 0.02 - 0.0 * n[:, 2]); n = norm(n)
    ao = x[:, 7] * C[:, 2]; rgb = np.clip(x[:, :3], 0, 1) ** 2.2 * (1 - shade_ao + shade_ao * ao)[:, None]

    def down(v):
        full = np.zeros((H * ss, W * ss) + v.shape[1:], np.float32); full[m] = v; return full.reshape(H, ss, W, ss, *v.shape[1:]).mean((1, 3))
    lit = through(grid[0], grid[1].astype(np.float64), grid[2], ip(M["P"]).astype(np.float64), norm(-f + (0, 0, 0.2)), 0.15, 14.0) ** 0.8
    cov = m.reshape(H, ss, W, ss).mean((1, 3)); k = np.maximum(cov, 1e-6); tr = np.where(M["mat"][t] == 1, x[:, 9] * lit, 0)
    return dict(rgb=enc(down(rgb) / k[..., None]), a=cov, n=norm(down(n) + (0, 0, 1e-6)), ao=np.where(cov > 0, down(ao) / k, 1), rough=np.where(cov > 0, down(x[:, 8]) / k, 0.6), trans=np.where(cov > 0, down(tr) / k, 0))


def far_cards(M, tex, atlas, box, grid, R, n=6, push=0.30):
    """Row 3 of the atlas gets n views; the far LOD is one flat card per view, pushed a little toward its viewer. Every view is framed to the
    crown it shows, and the row is split 6 x 1 or 3 x 2, whichever gives more pixels per metre."""
    z0, z1 = box[2:]; g = 4; az_ = np.arange(n) / n * TAU; ext = []
    for az in az_:
        q = M["P"] @ np.array([math.cos(az), math.sin(az), 0]); ext.append((q.min() - 0.06, q.max() + 0.06))
    best = max(((c, r) for c, r in ((n, 1), ((n + 1) // 2, 2))), key=lambda q: np.mean([min((ATLAS // q[0] - 2 * g) / (b - a), (CELL // q[1] - 2 * g) / (z1 - z0)) for a, b in ext])); W, H = ATLAS // best[0], CELL // best[1]
    P, UV, T, N, views = [], [], [], [], []
    for k, (az, (x0, x1)) in enumerate(zip(az_, ext)):
        pxm = min((W - 2 * g) / (x1 - x0), (H - 2 * g) / (z1 - z0)); w, h = int((x1 - x0) * pxm), int((z1 - z0) * pxm); px, py = (k % best[0]) * W + g, 3 * CELL + (k // best[0]) * H + g
        views.append((px, py, bake_view(M, tex, az, w, h, pxm, x0, z1, grid))); f = np.array([math.sin(az), -math.cos(az), 0]); rt = np.array([math.cos(az), math.sin(az), 0]); zz = np.array([0, 0, 1.0]); b = len(P)
        for zf in (0.0, 1.0):
            P += [f * push + rt * (x0 + w / pxm * q) + zz * (z1 - h / pxm * (1 - zf)) for q in (0.0, 1.0)]; UV += [((px + w * q) / ATLAS, 1 - (py + h * (1 - zf)) / ATLAS) for q in (0.0, 1.0)]
        T += [[b, b + 1, b + 3], [b, b + 3, b + 2]]; N += [f] * 4
    P = np.array(P); z = (P[:, 2] - z0) / (z1 - z0); F = dict(P=P, UV=np.array(UV), T=np.array(T), N=np.array(N), C=np.stack([0 * z, 0.35 * z, 0 * z + 1, 0 * z + 0.5], 1), H=z)
    # the cards overlap, so each view has to be a little thinner than the tree itself
    import trees_view as V
    want = np.mean([c.mean() for c in coverage(M, tex, box, SWITCH[2])]); lo, hi = 0.3, 1.6; T1 = dict(F, mat=np.zeros(len(F["T"]), int)); u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8); row = np.zeros((CELL, ATLAS), np.float32)
    UV1 = T1["UV"].copy(); UV1[:, 1] *= ATLAS / CELL; T1["UV"] = UV1
    for _ in range(7):
        s = 0.5 * (lo + hi)
        for px, py, c in views:
            row[py - 3 * CELL:py - 3 * CELL + c["a"].shape[0], px:px + c["a"].shape[1]] = np.clip(c["a"] * s, 0, 1)
        im = np.zeros((CELL, ATLAS, 4), np.uint8); im[..., 3] = u8(row); TX, lev = V.pack_textures([dict(base=im, normal=None, orm=None, alpha=True)], False)
        got = np.mean([c.mean() for c in coverage(T1, (TX, lev, np.array([True])), box, SWITCH[2])]); lo, hi = (s, hi) if got < want else (lo, s)
    for px, py, c in views:
        lin_ = np.clip(c["rgb"], 0, 1) ** 2.2 * np.array(R.get("far_gain", (1.08, 1.12, 1.40))); c = dict(c, a=np.clip(c["a"] * s, 0, 1), rgb=np.clip(lin_, 0, 1) ** (1 / 2.2), trans=np.clip(c["trans"] * R.get("far_trans", 1.0), 0, 1)); atlas.put(px, py, c)
    print(f"  LOD3 {n} views, {best[0]} x {best[1]}, last {w} x {h} px, {pxm:.0f} px/m, alpha x {s:.2f}, cover {got:.3f} of {want:.3f}", flush=True); return F


# ================================================================================================ build
def merge(bark, leaves):
    nb = len(bark["P"]) if bark is not None else 0; parts = ([bark] if bark is not None else []) + [leaves]
    M = {k: np.concatenate([p[k] for p in parts]) for k in ("P", "N", "UV", "C")}; M["T"] = np.concatenate(([bark["T"]] if nb else []) + [leaves["T"] + nb])
    M["mat"] = np.concatenate(([np.zeros(len(bark["T"]), int)] if nb else []) + [np.ones(len(leaves["T"]), int)]); return M


def to_object(name, M, mats):
    import dk
    o = dk.mesh_from_arrays(name, M["P"], M["T"], M["UV"], M["C"]); me = o.data; n = len(me.polygons)
    for m in mats:
        me.materials.append(m)
    li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li); first = np.empty(n, np.int32); me.polygons.foreach_get("loop_start", first)
    vm = np.zeros(len(M["P"]), np.int32); vm[M["T"].ravel()] = np.repeat(M["mat"], 3); me.polygons.foreach_set("material_index", vm[li[first]]); me.normals_split_custom_set_from_vertices(norm(M["N"]).tolist()); me.update()
    if n != len(M["T"]):
        print("  note:", name, "lost", len(M["T"]) - n, "degenerate triangles")
    return o


def tex_arrays(atlas, kind):
    """Packed texture set for the software renderer: 0 = bark, 1 = leaves."""
    import trees_view as V
    from PIL import Image
    im = lambda p: np.asarray(Image.open(p).convert("RGBA"))
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8); one = np.full(atlas.a.shape + (1,), 255, np.uint8); b = f"{WORK}/bark_{kind}"
    mats = [dict(base=im(b + "_b.webp"), normal=im(b + "_n.jpg"), orm=im(b + "_o.jpg"), alpha=False),
            dict(base=np.concatenate([u8(atlas.rgb), u8(atlas.a)[..., None]], -1), normal=np.concatenate([u8(atlas.n * .5 + .5), one], -1), orm=np.concatenate([u8(atlas.orm), one], -1), alpha=True)]
    TX, lev = V.pack_textures(mats, False); return TX, lev, np.array([False, True])


def build(name, blend=True):
    import dk, bpy
    from trees_twigs import load_cells
    R = recipe(name); kind = R["kind"]; t0 = time.time(); rng = np.random.default_rng(R["seed"] + 7); cells = load_cells(f"{WORK}/cells_{kind}.npz")
    for c in cells[8:12]:                                # the lower levels have fewer layers of leaves to stop the light
        c["trans"] = c["trans"] * R.get("spray_trans", 0.85)
    atlas = Atlas(cells); tex = tex_arrays(atlas, kind)
    print(f"== {name}  atlas ready {time.time() - t0:.1f}s", flush=True)
    X, par, r, order, ch = skeleton(R); sway = sway_field(X, par, r, order); np.savez(f"{WORK}/skel_{name}.npz", X=X, par=par, r=r)
    sites, dirs = twig_sites(X, par, r, order, ch, R["clusters"], R["seed"] + 3, clear=R.get("clear"), R=R); bb = R.get("bark", (9000, 3300, 460))
    # branch ends that carry no leaves are cut, except a few that stay as dead twigs
    live = R["snag_nodes"].copy(); live[sites] = True; size = np.ones(len(X), int)
    for i in order[::-1]:
        if par[i] >= 0:
            live[par[i]] |= live[i]; size[par[i]] += size[i]
    drng = np.random.default_rng(R["seed"] + 11); ch = [[c for c in q if live[c] or (size[c] < 9 and X[c, 2] > 0.45 * X[:, 2].max() and drng.random() < R.get("dead", 0.10))] for q in ch]
    # LOD0
    K0 = twig_cards(R, X, sites, dirs, rng, per=R["cards"], size=R["size"], **R.get("card_opts", {})); lod0 = K0.mesh(atlas); grid = density_grid([(lod0, K0)], atlas)
    leaves = [finish_cards(K0, atlas, R, sway, grid, rng)]; print(f"  LOD0 {len(sites)} clusters, {len(K0.rows)} cards, {len(leaves[0]['T'])} tris, leaf area {grid[3]:.0f} m2  {time.time() - t0:.1f}s", flush=True)
    P = leaves[0]["P"]; ext = max(np.abs(P[:, 0]).max(), np.abs(P[:, 1]).max(), np.linalg.norm(P[:, :2], axis=1).max()) + 0.05; box = (-ext, ext, -0.12, P[:, 2].max() + 0.05)
    only = lambda q: dict(q, mat=np.ones(len(q["T"]), int)); cov_ = lambda q, px: np.mean([c.mean() for c in coverage(only(q), tex, box, px)])
    # LOD1, LOD2: fewer, larger boughs, scaled until the crown covers as much sky as LOD0 does where the engine switches
    for li, (n, per, size, style) in enumerate(R.get("lods", ((330, (3, 3), (0.95, 1.30), 0.65), (150, (3, 3), (1.35, 1.75), None)))):
        k = pick_n(X[sites], rng.random(len(sites)), n); near = cKDTree(X[sites]).query(X[sites[k]], 6)[1]; dm = norm(dirs[near].mean(1)); want = cov_(leaves[0], SWITCH[li])
        K = twig_cards(R, X, sites[k], dm, rng, per=per, size=size, cells=range(8, 12), back=0.24, spread=0.62, bend=(0.10, 0.30), style_p=style or 0.0, **R.get("card_opts_far", {}))
        if style is None:
            K.rows = [q[:5] + (2, 0.0, 0.0, 0.0) + q[9:] for q in K.rows]
        lo, hi = 0.6, 1.5
        for _ in range(6):
            s = 0.5 * (lo + hi); c = cov_(K.mesh(atlas, s), SWITCH[li]); lo, hi = (s, hi) if c < want else (lo, s)
        q = finish_cards(K, atlas, R, sway, grid, rng, s); q["C"][:, 2] = np.clip(q["C"][:, 2] * R.get("far_ao", (1.0, 1.0))[li], 0, 1); iou = np.mean([(a & b).sum() / (a | b).sum() for a, b in zip(coverage(only(q), tex, box, SWITCH[li]), coverage(only(leaves[0]), tex, box, SWITCH[li]))])
        leaves.append(q); print(f"  LOD{li + 1} {len(K.rows)} cards, {len(q['T'])} tris, scale {s:.2f} (cards {size[0] * s:.2f} to {size[1] * s:.2f} m), cover {c:.3f} of {want:.3f}, overlap {iou:.2f}  {time.time() - t0:.1f}s", flush=True)
    full = []
    for lv, (bud, det) in enumerate(zip(bb, (1.0, 0.62, 0.30))):
        b = limbs_mesh(X, par, r, ch, bud, sway, detail=det, seed=R["seed"], lumps=R.get("lumps", 1.0), flare=R.get("flare", 0.8), old_r=R.get("old_r", 0.085), old_width=R.get("old_width", 0.8), burls=R.get("burls", 3))
        ao = occlusion(b["P"] + b["N"] * 0.05, b["N"], grid, wrap=0.5); ao *= 0.62 + 0.38 * smoothstep(-0.05, 0.7, b["P"][:, 2]); b["C"] = np.stack([0 * ao, b["S"], ao, 0 * ao + 0.5], 1); full.append(merge(b, leaves[lv]))
    import pickle
    with open(f"{WORK}/cache_{name}.pkl", "wb") as fh:
        pickle.dump(dict(M=full, box=box, grid=grid), fh)
    far = far_cards(full[0], tex, atlas, box, grid, R); fixed = sum(48 * len(q["P"]) + 6 * len(q["T"]) for q in full) + sum(os.path.getsize(f"{WORK}/bark_{kind}{k}") for k in ("_b.webp", "_n.jpg", "_o.jpg"))
    atlas.finish(f"{WORK}/{name}_leaves", *R.get("q", (78, 74, 66)), limit=3.44e6 - fixed)
    far["mat"] = np.ones(len(far["T"]), int); full.append(far)
    dk.reset(); bk = f"{WORK}/bark_{kind}"
    mats = [dk.material("bark", bk + "_b.webp", bk + "_n.jpg", bk + "_o.jpg", shader="standard"), dk.material("leaves", f"{WORK}/{name}_leaves_b.webp", f"{WORK}/{name}_leaves_n.jpg", f"{WORK}/{name}_leaves_o.jpg", shader="foliage", cutout=True, two_sided=True)]
    obs = [to_object(f"{name}_LOD{i}", M, mats if i < 3 else mats[1:]) if i < 3 else to_object(f"{name}_LOD3", dict(M, mat=0 * M["mat"]), mats[1:]) for i, M in enumerate(full)]
    print("  tris", [dk.tris(o) for o in obs]); path = slim(dk.export_glb(f"{name}.glb", obs)); print(f"  built {name}: {os.path.getsize(path) / 1e6:.2f} MB  {time.time() - t0:.1f}s", flush=True)
    if blend:
        skeleton_curve(name, X, par, r, ch)
        for i, o in enumerate(obs):
            o.hide_set(i > 0); o.hide_render = i > 0
        dk.save_blend(f"{name}.blend")
    return path


def slim(path):
    """Rewrites a GLB with 8-bit colours and, where they stay in 0..1, 16-bit texture coordinates (core glTF, no extension): 48 bytes a vertex and not 56."""
    import json, struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n]); blob = b[28 + n:28 + n + struct.unpack("<I", b[20 + n:24 + n])[0]]
    use = {}
    for m in g["meshes"]:
        for p in m["primitives"]:
            for k, i in p["attributes"].items():
                use[i] = k
    data = []
    for i, v in enumerate(g["bufferViews"]):
        o = v.get("byteOffset", 0); data.append(blob[o:o + v["byteLength"]])
    for i, a in enumerate(g["accessors"]):
        v = a.get("bufferView"); k = use.get(i, "")
        if k == "COLOR_0" and a["componentType"] == 5123 and a["type"] == "VEC4":
            x = np.frombuffer(data[v], np.uint16)[:a["count"] * 4]; data[v] = np.rint(x / 257.0).astype(np.uint8).tobytes(); a["componentType"] = 5121
        if k == "TEXCOORD_0" and a["componentType"] == 5126:
            x = np.frombuffer(data[v], np.float32)[:a["count"] * 2]
            if x.min() >= 0 and x.max() <= 1:
                data[v] = np.rint(x * 65535.0).astype(np.uint16).tobytes(); a["componentType"] = 5123; a["normalized"] = True; a.pop("min", None); a.pop("max", None)
    out = b""; parts = []
    for v, d in zip(g["bufferViews"], data):
        pad = -len(out) % 4; out += b"\0" * pad; v["byteOffset"] = len(out); v["byteLength"] = len(d); out += d
    out += b"\0" * (-len(out) % 4); g["buffers"][0]["byteLength"] = len(out); j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    open(path, "wb").write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(out)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(out), b"BIN\0") + out); return path


def skeleton_curve(name, X, par, r, ch):
    """The grown skeleton as an editable curve object with radii, for artists who want to restyle the tree."""
    import bpy, dk
    cu = bpy.data.curves.new(name + "_skeleton", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 1.0; cu.bevel_resolution = 1
    for run in chains(par, r, ch):
        if len(run) < 3:
            continue
        sp = cu.splines.new("POLY"); sp.points.add(len(run) - 1); sp.points.foreach_set("co", np.c_[X[run], np.ones(len(run))].astype(np.float32).ravel()); sp.points.foreach_set("radius", r[run].astype(np.float32))
    o = dk.link(bpy.data.objects.new(name + "_skeleton", cu)); o.hide_render = True; o.hide_set(True); return o


def look(name, out, views=((0, 20), (180, 20), (90, 20), (270, 20)), dist=18.0, res=(960, 640), fov=42, aim=3.7, eye=1.4, lods=(0,), cols=2, mode=0, folder=None, at=None, **kw):
    """Contact sheet of the exported GLB in game light. views = (camera azimuth, sun azimuth)."""
    import trees_view as V, dk
    sc = V.Scene(); ims = []; lab = []; f = os.path.join(folder or dk.MODELS, name.split(":")[0] + ".glb"); nd = name.split(":")[-1]
    if at is None:                                      # wind-shaped crowns stand beside their foot
        q = RECIPES.get(nd, {}).get("crown", ((0, 0, 0),))[0]; at = (0.75 * q[0], -0.75 * q[1])
    for l in lods:
        sc.clear(); sc.add(f, f"{nd}_LOD{l}")
        for az, sun in views:
            ims.append(sc.render(V.orbit(az, dist, eye, at), (at[0], aim, at[1]), res, fov, sun, mode=mode, selfshadow=l < 3, **kw)); lab.append(f"{nd} LOD{l}  camera {az}  sun {sun}  {dist:.0f} m")
    return V.grid(ims, cols, out, lab)


def leaf_preview(m):
    """Cycles stand-in for the engine's leaf shader: diffuse, light coming through (ORM.B) and a waxy sheen, cut out by alpha."""
    nt = m.node_tree; im = {}
    for n in nt.nodes:
        if n.type == "TEX_IMAGE":
            to = {l.to_node.type for l in n.outputs["Color"].links}; im["normal" if "NORMAL_MAP" in to else "base" if n.image.colorspace_settings.name == "sRGB" else "orm"] = n.image
    nt.nodes.clear(); new = nt.nodes.new; ln = nt.links.new; T = {}
    for k, i in im.items():
        T[k] = new("ShaderNodeTexImage"); T[k].image = i
    out, nm, sep, cut = new("ShaderNodeOutputMaterial"), new("ShaderNodeNormalMap"), new("ShaderNodeSeparateColor"), new("ShaderNodeMath"); cut.operation = "GREATER_THAN"; cut.inputs[1].default_value = 0.45
    ln(T["normal"].outputs[0], nm.inputs["Color"]); ln(T["orm"].outputs[0], sep.inputs[0]); ln(T["base"].outputs[1], cut.inputs[0])
    dif, tra, glo, hue, m1, m2, m3, clear, f = new("ShaderNodeBsdfDiffuse"), new("ShaderNodeBsdfTranslucent"), new("ShaderNodeBsdfAnisotropic"), new("ShaderNodeMix"), new("ShaderNodeMixShader"), new("ShaderNodeMixShader"), new("ShaderNodeMixShader"), new("ShaderNodeBsdfTransparent"), new("ShaderNodeMath")
    hue.data_type = "RGBA"; hue.blend_type = "MULTIPLY"; hue.inputs[0].default_value = 1; c = [q for q in hue.inputs if q.type == "RGBA"]; ln(T["base"].outputs[0], c[0]); c[1].default_value = (1.9, 1.75, 0.9, 1); hc = [q for q in hue.outputs if q.type == "RGBA"][0]
    ln(T["base"].outputs[0], dif.inputs["Color"]); ln(hc, tra.inputs["Color"]); f.operation = "MULTIPLY"; f.inputs[1].default_value = 0.55; ln(sep.outputs[2], f.inputs[0]); ln(sep.outputs[1], glo.inputs["Roughness"])
    for q in (dif, tra, glo):
        ln(nm.outputs[0], q.inputs["Normal"])
    ln(f.outputs[0], m1.inputs[0]); ln(dif.outputs[0], m1.inputs[1]); ln(tra.outputs[0], m1.inputs[2]); m2.inputs[0].default_value = 0.05; ln(m1.outputs[0], m2.inputs[1]); ln(glo.outputs[0], m2.inputs[2]); ln(cut.outputs[0], m3.inputs[0]); ln(clear.outputs[0], m3.inputs[1]); ln(m2.outputs[0], m3.inputs[2]); ln(m3.outputs[0], out.inputs["Surface"])


def cycles(files, spots, out, views=((20, 1.4), (200, 1.4)), dist=18.0, aim=3.7, res=(640, 440), samples=16, lens=34, sun=20, cols=2, road=0.0):
    """Golden-hour path traced sheet of finished GLB nodes. spots = [(node, x, y, turn, size)], Blender axes; views = (azimuth, eye height); the sun stands behind a camera at azimuth `sun`."""
    import dk, bpy
    dk.reset(); keep = {}
    for f in files:
        bpy.ops.import_scene.gltf(filepath=os.path.join(dk.MODELS, f))
    for o in list(bpy.data.objects):
        if o.type == "MESH" and o.name in {q[0] for q in spots}:
            keep[o.name] = o.data
        bpy.data.objects.remove(o)
    for n, x, y, r, k in spots:
        o = dk.link(bpy.data.objects.new(n, keep[n])); o.location = (x, y, 0); o.rotation_euler = (0, 0, math.radians(r)); o.scale = (k, k, k)
    for m in bpy.data.materials:
        if m.name.startswith("leaves"):
            leaf_preview(m)
        elif m.name.startswith("bark"):
            b = next(q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED")
            for l in list(b.inputs["Metallic"].links):
                m.node_tree.links.remove(l)
            b.inputs["Metallic"].default_value = 0
    dk.golden_hour(sun_azimuth=sun, sun_elevation=11.5); c = bpy.context.scene.cycles; c.transparent_max_bounces = 24
    if road:
        bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0.01)); g = bpy.context.object; g.scale = (road, 300, 1); dk.set_material(g, dk.material("road", color=(0.075, 0.073, 0.070), rough=0.75))
    return dk.preview(out, target=(0, 0, aim), dist=dist, views=[(a, math.degrees(math.asin((e - aim) / dist))) for a, e in views], res=res, lens=lens, samples=samples, cols=cols)


def avenue(out, sun):
    """What the rider sees: oaks 5 to 6 m beside the road, eye at 1.3 m, sun ahead (sun=196) or behind (sun=16)."""
    rng = np.random.default_rng(4); spots = []
    for i, y in enumerate(np.arange(-14, 62, 9.5)):
        for s in (-1, 1):
            n = ("oak_a", "oak_b", "oak_c")[int(rng.integers(3))]; near = y < 12; spots.append((n + ("_LOD0" if near else "_LOD1"), s * rng.uniform(5.2, 6.6), y + rng.uniform(-1.5, 1.5) + (4.0 if s > 0 else 0), rng.uniform(0, 360) if n != "oak_c" else rng.uniform(-20, 20), rng.uniform(1.0, 1.2)))
    return cycles(("oak_a.glb", "oak_b.glb", "oak_c.glb"), spots, out, views=((3, 1.3),), dist=16, aim=2.7, res=(960, 540), lens=26, sun=sun, cols=1, road=6.6)


def match(name, res=(420, 300)):
    """How each lower level compares with LOD0 where the engine switches: covered pixels and mean light, sun behind the camera, beside and behind the tree."""
    import trees_view as V, dk
    sc = V.Scene(); f = os.path.join(dk.MODELS, name + ".glb"); out = {}
    for l, px in zip((1, 2, 3), SWITCH):
        d = 1080 / (2 * px * math.tan(math.radians(30))); fov = math.degrees(2 * math.atan(res[1] / (2 * px * d))) if px > 10 else math.degrees(2 * math.atan(res[1] / 2 / (2 * px * d)))
        for tag, off in (("front", 15), ("side", 90), ("back", 165)):
            r = []
            for lod in (0, l):
                sc.clear(); sc.add(f, f"{name}_LOD{lod}"); a = []
                for az in (40, 215):
                    im = sc.render(V.orbit(az, d, 3.0), (0, 4.0, 0), res if px > 10 else (res[0] // 2, res[1] // 2), fov, az + off, raw=True, ss=2, hills=False, sm=1024, selfshadow=lod < 3); m = (sc.last >= 0); m = m.reshape(m.shape[0] // 2, 2, -1, 2).mean((1, 3)); a.append((m.sum(), (im * (m > 0.99)[..., None]).sum((0, 1)) / max((m > 0.99).sum(), 1)))
                r.append((np.mean([q[0] for q in a]), np.mean([q[1] for q in a], 0)))
            out[l, tag] = (r[1][0] / r[0][0], r[1][1] / r[0][1]); print(f"  LOD{l} {tag:5s} cover x {out[l, tag][0]:.2f}  light x {np.round(out[l, tag][1], 2)}", flush=True)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]; names = [a for a in sys.argv[2:] if a in RECIPES]; opt = [a for a in sys.argv[2:] if a not in RECIPES]
    if cmd == "avenue":
        for q in opt or ("ahead", "behind"):
            avenue(f"{WORK}/avenue_sun_{q}.png", dict(ahead=196, behind=16, side=100)[q])
    for nm in names:
        if cmd == "build":
            build(nm, blend="noblend" not in opt)
        if cmd == "look" or "look" in opt:
            d, h = RECIPES[nm].get("look", (18.0, 3.7)); look(nm, f"{WORK}/{nm}_look.png", dist=d, aim=h)
        if cmd == "near" or "near" in opt:
            look(nm, f"{WORK}/{nm}_near.png", views=((20, 60), (200, 40), (110, 130), (300, 100)), dist=RECIPES[nm].get("look", (18.0, 3.7))[0] * 0.47, aim=RECIPES[nm].get("look", (18.0, 3.7))[1] * 0.8, fov=52)
        if cmd == "match" or "match" in opt:
            match(nm)
        if cmd == "cycles" or "cycles" in opt:          # sun behind the camera, sun behind the tree
            d, h = RECIPES[nm].get("look", (18.0, 3.7)); q = RECIPES[nm]["crown"][0]; cycles([nm + ".glb"], [(nm + "_LOD0", -0.75 * q[0], -0.75 * q[1], 0, 1)], f"{WORK}/{nm}_cycles.png", dist=d, aim=h)
        if cmd == "lods" or "lods" in opt:
            import trees_view as V                      # each pair at its switching distance, enlarged: left the level above, right the next one
            ims, lab = [], []
            for l, d, fov in ((1, 28, 30), (2, 66, 13), (3, 155, 5.6)):
                for az, sun in ((30, 80), (200, 30)):
                    for q in (l - 1, l):
                        import dk
                        sc = V.Scene(); sc.add(os.path.join(dk.MODELS, nm + ".glb"), f"{nm}_LOD{q}"); r = {1: 1, 2: 2, 3: 4}[l]
                        im = sc.render(V.orbit(az, d, 1.6), (0, 4.2, 0), (640 // r, 440 // r), fov, sun, ss=2, selfshadow=q < 3); ims.append(im.repeat(r, 0).repeat(r, 1)); lab.append(f"{nm} LOD{q} at {d} m, sun {(sun - az) % 360} deg off")
            V.grid(ims, 4, f"{WORK}/{nm}_lods.png", lab)
