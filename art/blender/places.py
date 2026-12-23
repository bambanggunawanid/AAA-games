"""places.glb : ten weathered buildings of the coast, 1920 to 1965 (docs/CHAPTER_TWO.md section 9).

    tools/heavy.sh /opt/blenv/bin/python art/blender/places_tex.py [wood hard kit panes]   # sheets into $DK_WORK/places, about 30 s
    tools/heavy.sh /opt/blenv/bin/python art/blender/places.py mesh [name ...]             # mesh and occlusion, cached per building
    tools/heavy.sh /opt/blenv/bin/python art/blender/places.py build                       # GLB and .blend out of the cache
    tools/heavy.sh /opt/blenv/bin/python art/blender/places.py sheet <file.png> <view> ... # contact sheet; view = name:side[:lod], NIGHT=1, WB=1

places_tex.py paints the sheets, places_kit.py holds the building blocks, places_more.py the road side (gas station, diner)
and the tall things (lighthouse, water tower, greenhouse).
Frame: glTF, origin on the ground in the middle of the footprint, front +Z.  Foundations, posts and steps go to -0.6 m.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from places_kit import *


# =====================================================================================================================
def farmhouse():
    """Gabled ell of the twenties: tall front gable, lower wing with a porch in the corner between them."""
    x0, x1, z0, z1, F, E, P_ = -5.2, 0.7, -4.1, 3.1, 0.55, 5.55, 0.88; mx, hw = (x0 + x1) / 2, (x1 - x0) / 2; ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; footing(x0, x1, z0, z1, F, "brick")
    wx1, wz0, wz1, WE, WP = 5.2, -3.7, 0.9, 3.35, 0.80; wl = walls(x1, wx1, wz0, wz1); wf, wr, wb, _ = wl; footing(x1, wx1, wz0, wz1, F, "brick"); K0 = "lapw"
    # openings: s, y, width, height, picture
    g1, g2 = F + 0.75, F + 3.45; W_ = {0: [(1.75, g1, 0.88, 1.55, "sash0"), (2.95, g1, 0.88, 1.55, "sash1"), (4.15, g1, 0.88, 1.55, "sash0"), (1.95, g2, 0.88, 1.45, "sash2"), (3.95, g2, 0.88, 1.45, "sash0")], 1: [(5.0, g2 + 0.9, 0.0, 0.0, "")], 2: [(1.6, g2, 0.88, 1.45, "sash3"), (4.3, g2, 0.88, 1.45, "sash1"), (1.5, g1 + 0.3, 0.80, 1.15, "sash2")], 3: [(1.4, g1, 0.88, 1.55, "sash3"), (3.7, g1, 0.88, 1.55, "sash1"), (5.8, g1, 0.88, 1.55, "sash0"), (1.9, g2, 0.88, 1.45, "sash1"), (5.3, g2, 0.88, 1.45, "sash3")]}
    back_door = (4.35, F, 0.92, 2.10); lines = rakes(E, hw, P_); top = E + hw * P_
    for i, w in enumerate(ws):
        hs = [hole(q) for q in W_[i] if q[2]] + ([hole(back_door)] if i == 2 else []); skin(w, F - 0.05, top if i in (0, 2) else E, K0, hs, "lapwd", lines=lines if i in (0, 2) else ())
        for q in W_[i]:
            if q[2]:
                j = W_[i].index(q); sd = {0: (-1,), 1: (), 2: (1,)}.get(j, (-1, 1)); window(w, *q[:5], shutters="tg" if i == 0 and sd else None, sides=sd)
    door(bk, *back_door, "d_screen"); louvre(fr, hw, E + 1.35, 0.55, 0.75); louvre(bk, hw, E + 1.35, 0.55, 0.75)
    corner_boards(ws, F - 0.05, E - 0.02); belt(ws, F - 0.03); belt(ws, F + 3.0, "tw1", 0.14)
    gable((mx, (z0 + z1) / 2), Z_, hw, z1 - z0, E, P_, "shake", 0.42, 0.40, tails=True, down=(1,))
    # wing
    front_door = (1.05, F, 0.95, 2.12); fw = [(3.05, g1, 0.88, 1.5, "sash2")]; rw = [(1.35, g1, 0.88, 1.5, "sash1"), (3.25, g1, 0.88, 1.5, "sash0")]; bw = [(1.2, g1 + 0.2, 0.88, 1.25, "sash2"), (3.3, g1 + 0.2, 0.88, 1.25, "sash3")]; half = (wz1 - wz0) / 2; ln = rakes(WE, half, WP)
    skin(wf, F - 0.05, WE, K0, [hole(front_door), hole(fw[0])], "lapwd"); skin(wr, F - 0.05, WE + half * WP, K0, [hole(q) for q in rw], "lapwd", lines=ln); skin(wb, F - 0.05, WE, K0, [hole(q) for q in bw], "lapwd")
    for w, qs in ((wf, fw), (wr, rw), (wb, bw)):
        for q in qs:
            window(w, *q)
    door(wf, *front_door, "d_farm"); corner_boards((wr,), F - 0.05, WE); belt((wf, wr, wb), F - 0.03); louvre(wr, half, WE + 0.85, 0.45, 0.5)
    b0 = mark(); gable(((x1 + wx1) / 2 + 0.0, (wz0 + wz1) / 2), X_, half, wx1 - x1, WE, WP, "shake", 0.38, 0.32, tails=True, down=(1,))
    # porch in the corner
    PX0, PX1, PZ = x1, wx1, 3.05; deck(PX0, PX1 + 0.05, wz1, PZ, F - 0.06, "z"); footing(PX0, PX1, wz1, PZ, F - 0.24, "bare" if B.LOD == 0 else "conc", 0.08)
    shed(wf, 0.0, PX1 - PX0, WE - 0.12, PZ - wz1 - 0.12, 0.30, "shake", 0.28, 0.14, tails=True); py = WE - 0.12 - (PZ - wz1 - 0.12) * 0.30 - 0.05
    px = [PX0 + 0.10, PX0 + 1.62, PX0 + 3.0, PX1 - 0.08]
    for i, x in enumerate(px):
        porch_post(x, PZ - 0.12, F - 0.06, py, brackets=[X_] * (i < 3) + [-X_] * (i > 0))
    bar((PX0, py - 0.06, PZ - 0.12), (PX1, py - 0.06, PZ - 0.12), 0.10, 0.16, "tw0", UP, ends=False)
    for a, b in ((1, 2), (2, 3)):
        rail((px[a] + 0.06, F - 0.06, PZ - 0.12), (px[b] - 0.06, F - 0.06, PZ - 0.12))
    rail((PX1 - 0.08, F - 0.06, PZ - 0.18), (PX1 - 0.08, F - 0.06, wz1 + 0.02))
    wood_steps((PX0 + 0.86, 0, PZ + 0.02), Z_, 1.35, F - 0.06, 2)
    if B.LOD < 2:
        for x in (PX0 + 0.16, PX0 + 1.56):
            bar((x, 0.0, PZ + 0.62), (x, 0.92, PZ + 0.62), 0.09, 0.09, "tw0", Z_); bar((x, 1.42, PZ - 0.12), (x, 0.92, PZ + 0.64), 0.08, 0.05, "tw0", UP)
    # back stoop
    wood_steps((bk.p(back_door[0], 0)[0], 0, z0 - 0.75), -Z_, 1.3, F - 0.02, 2); bx = bk.p(back_door[0], 0)[0]; deck(bx - 0.7, bx + 0.7, z0 - 0.78, z0, F - 0.02, "x"); shed(bk, back_door[0] - 0.75, back_door[0] + 0.75, F + 2.75, 0.75, 0.45, "shake", 0.12, 0.05, gut=False)
    for s in (-0.62, 0.62):
        bar((bx + s, -0.6, z0 - 0.70), (bx + s, F + 2.35, z0 - 0.70), 0.09, 0.09, "tw1", Z_, ends=False)
    chimney(mx + 0.35, -1.9, top - 0.9, top + 1.05, 0.78, 0.56); chimney(wx1 + 0.28, -1.4 + 0.1, -0.6, WE + half * WP + 0.85, 0.52, 0.66, pot=True)
    vent(mx - 1.6, E + (hw - 1.6) * P_ + 0.15, -2.8); vent(3.4, WE + 1.0, -2.6, 0.7, 0.07, "rust")
    # things of the people who live here
    chair((3.0, F - 0.06, 1.55), 0.25, "white", rock=True); chair((4.3, F - 0.06, 1.6), -0.35, "white", rock=True)
    wall_lamp(wf, 1.75, F + 1.75); gooseneck(bk, back_door[0] + 0.75, F + 2.2, 0.35, "black", 0.12, 0.3); meter(lf, 6.6, 1.35, E - 0.35)
    for i, (x, z, r) in enumerate(((PX0 + 0.12, PZ + 0.95, 0.17), (PX0 + 1.72, PZ + 0.95, 0.15), (PX0 + 1.95, PZ + 0.35, 0.12))):
        pot((x, 0.0, z), r, 0.28, "terra", "leaf" if i % 2 else "leaf2", 0.42, 14, 6)
    bike((x0 + 1.7, 0, z1 + 0.36), 0.04, -0.17, "red"); bin_((bx + 1.15, 0, z0 - 0.4)); bin_((bx + 1.75, 0, z0 - 0.38), 0.25, 0.62)
    for i, x in enumerate((x0 + 0.5, x0 + 1.05, x0 + 3.5, x0 + 4.4, x0 + 5.3)):
        bush((x, 0.26, z1 + 0.42 + 0.06 * (i % 2)), 0.36 + 0.06 * (i % 3), 46, "leaf", 0.22 if i % 2 else 0.03)
    bush((wx1 + 0.45, 0.3, 0.2), 0.42, 46, "leaf2"); bush((x0 - 0.42, 0.35, 1.2), 0.48, 54, "leaf")
    settle(0.022, lambda v: np.stack([v[:, 0] * 0, -0.045 * np.clip((v[:, 1] - 4.8) / 2.5, 0, 1) * np.cos(np.clip((v[:, 2] + 0.5) / 4.2, -1, 1) * 1.57), v[:, 0] * 0], 1), 11)
    light((-2.2, 2.0, 3.6), 1, 0.35, 6, cone=75, d=(0, -0.3, 0.95))


def ranch_a():
    """Low ranch house of 1957: long roof, garage gable towards the road, brick foot, picture window."""
    x0, x1, z0, z1, F, E, PT = -6.4, 6.4, -3.5, 2.2, 0.32, 2.72, 0.36; ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; footing(x0, x1, z0, z1, F); mz, half = (z0 + z1) / 2, (z1 - z0) / 2; K0 = "laps"
    gx0, gx1, gz = -6.4, -1.3, 3.65; gs = walls(gx0, gx1, z1, gz); gf, gr, _, gl = gs; ghalf = (gx1 - gx0) / 2; footing(gx0, gx1, z1, gz, F - 0.24)
    pic = (8.55, F + 0.55, 2.7, 1.45, "pic0"); dr = (6.25, F, 0.95, 2.08); s2 = (11.35, F + 0.95, 1.25, 1.05, "small0"); skin(fr, F - 0.04, E, K0, [hole(pic), hole(dr), hole(s2)], "lapsd", s0=gx1 - x0)
    w1 = [(1.5, F + 0.95, 1.25, 1.05, "small1"), (4.1, F + 0.95, 1.25, 1.05, "small0")]; ln = rakes(E, half, PT); skin(rt, F - 0.04, E + half * PT, K0, [hole(q) for q in w1], "lapsd", lines=ln); skin(lf, F - 0.04, E + half * PT, K0, [hole((3.0, F + 1.0, 1.0, 0.9))], "lapsd", lines=ln)
    w2 = [(1.7, F + 0.95, 1.25, 1.05, "small1"), (4.0, F + 0.60, 1.9, 1.4, "pic1"), (9.6, F + 1.05, 0.9, 0.95, "small0"), (11.4, F + 1.05, 0.9, 0.95, "small1")]; bd = (6.6, F, 0.92, 2.05); skin(bk, F - 0.04, E, K0, [hole(q) for q in w2] + [hole(bd)], "lapsd")
    window(fr, *pic, bars=2, mid=False); window(fr, *s2, bars=1, mid=False); [window(rt, *q, bars=1, mid=False) for q in w1]; [window(bk, *q, bars=1, mid=False) for q in w2]; window(lf, 3.0, F + 1.0, 1.0, 0.9, "small0", bars=1, mid=False); door(fr, *dr, "d_ranch"); door(bk, *bd, "d_screen")
    # garage
    gd = (ghalf, 0.04, 3.9, 2.12); gln = rakes(E, ghalf, PT); skin(gf, F - 0.28, E + ghalf * PT, K0, [hole(gd)], "lapsd", lines=gln); skin(gr, F - 0.28, E, K0, [], "lapsd"); skin(gl, F - 0.28, E, K0, [], "lapsd"); door(gf, *gd, "d_garage", cas=0.16); louvre(gf, ghalf, E + 0.22, 0.9, 0.42)
    corner_boards((rt, lf), F - 0.04, E); corner_boards((gf,), F - 0.28, E)
    for a, b, w, y in ((gx1 - x0, 5.70, fr, 0.95), (6.80, fr.L, fr, 0.95 - 0.12)):                                                          # brick wainscot
        if B.LOD < 2:
            c0, c1 = w.p(a, 0), w.p(b, 0); block((c0[0], -0.6, z1), (c1[0], y - 0.05, z1 + 0.11), "brick", "xXZ"); bar(w.p(a, y - 0.03, 0.06), w.p(b, y - 0.03, 0.06), 0.15, 0.06, "conc", UP)
    gable((0, mz), X_, half, x1 - x0, E, PT, "comp", 0.75, 0.55, trim="tw0", tails=False, down=(1,)); gable(((gx0 + gx1) / 2, (0.0 + gz) / 2 + 0.0), Z_, ghalf, gz - 0.0, E, PT, "comp", 0.55, 0.50, trim="tw0", down=(1,))
    # entry: slab, posts, planter, path
    block((gx1 + 0.02, -0.6, z1), (0.95, F - 0.05, z1 + 1.45), "conc", "xXYZ"); block((gx1 + 0.35, -0.6, z1 + 1.45), (0.75, 0.13, z1 + 1.85), "conc", "xXYZ")
    for x in (0.85,):
        if B.LOD == 0:                                                                                                                  # twisted iron porch column
            for dx in (-0.13, 0.13):
                bar((x + dx, F - 0.05, z1 + 0.66), (x + dx, E - 0.26, z1 + 0.66), 0.028, 0.028, "white", Z_, ends=False)
            for i in range(6):
                y = F + 0.12 + i * 0.36; tube([(x - 0.13, y, z1 + 0.66), (x, y + 0.17, z1 + 0.66), (x + 0.13, y, z1 + 0.66)], 0.009, 4, "white"); tube([(x - 0.13, y + 0.34, z1 + 0.66), (x, y + 0.17, z1 + 0.66), (x + 0.13, y + 0.34, z1 + 0.66)], 0.009, 4, "white")
        else:
            bar((x, F - 0.05, z1 + 0.66), (x, E - 0.26, z1 + 0.66), 0.2, 0.04, "tw0", Z_, ends=False)
    block((1.25, -0.6, z1 + 0.11), (3.95, 0.50, z1 + 0.72), "brick", "xXZ"); block((1.20, 0.50, z1 + 0.10), (4.0, 0.57, z1 + 0.77), "conc")
    for i in range(6):
        plant((1.5 + i * 0.44, 0.55, z1 + 0.42), 0.5 + 0.1 * (i % 2), 13, "leaf" if i % 3 else "leaf2", 0.6, 0.06, flowers=4 if i % 2 else 0)
    chimney(2.35, mz + 0.4, E + 0.4, E + half * PT + 0.95, 1.25, 0.62, "brick", pot=False, cap="conc")
    vent(-2.9, E + 0.75, -1.6); vent(4.6, E + 0.6, -2.0, 0.35, 0.07); vent(-0.2, E + 0.72, -1.7, 0.28)
    # aerial
    if B.LOD < 2:
        ax, ay, az = 5.4, E + half * PT - 0.1, mz; tube([(ax, ay, az), (ax, ay + 2.0, az)], 0.018, 5, "galv")
        if B.LOD == 0:
            tube([(ax - 0.75, ay + 1.85, az), (ax + 0.75, ay + 1.85, az)], 0.012, 4, "galv")
            for i in range(7):
                l = 0.62 - 0.055 * i; tube([(ax - 0.7 + i * 0.23, ay + 1.86, az - l), (ax - 0.7 + i * 0.23, ay + 1.86, az + l)], 0.007, 3, "chrome")
            for d in ((0.9, 0.7), (-0.9, 0.7), (0.0, -1.1)):
                bar((ax, ay + 1.3, az), (ax + d[0], ay + 0.12 - 0.36 * abs(d[1]) + 0.0, az + d[1]), 0.005, 0.005, "galv", UP, ends=False)
    meter(lf, 0.9, 1.2, None); wall_lamp(fr, 5.45, F + 1.75, "brass"); gooseneck(gf, ghalf, E + 0.0, 0.34, "white", 0.13, 0.4); wall_lamp(bk, 7.35, F + 1.75)
    # back patio, chairs, bins, hose, barbecue
    block((-2.0, -0.6, z0 - 1.6), (3.4, 0.08, z0), "conc", "xXYz"); chair((1.6, 0.08, z0 - 1.0), 2.7, "teal"); chair((2.7, 0.08, z0 - 0.9), -2.6, "yellow"); bench((-3.6, 0, z0 - 0.35), math.pi, 1.3)
    if B.LOD < 2:
        c = V3(0.2, 0.08, z0 - 1.1); turn(c + UP * 0.62, c + UP * 0.86, [(0, 0.06), (0.4, 0.22), (1, 0.27), (1, 0.25), (0.7, 0.2)], 11, "red"); [tube([c + UP * 0.68 + V3(math.cos(q), 0, math.sin(q)) * 0.1, c + V3(math.cos(q), 0, math.sin(q)) * 0.3], 0.012, 4, "black") for q in (0.3, 2.4, 4.5)]; turn(c + UP * 0.86, c + UP * 0.87, [(0, 0.25), (1, 0.01)], 10, "grate")
    bin_((gx1 + 0.42, 0.0, gz - 0.55)) ; bin_((x0 - 0.45, 0, 0.6)); bin_((x0 - 0.48, 0, 1.25), 0.25, 0.64, "black")
    if B.LOD == 0:
        for i in range(4):                                                                                                               # garden hose on its hook
            r = 0.17 + 0.02 * i; tube([rt.p(0.7 + r * math.cos(q), 0.95 + r * 1.1 * math.sin(q), 0.05 + 0.012 * i) for q in np.arange(10) / 10 * 6.283], 0.011, 4, "leaf", closed=True)
        bar(rt.p(0.7, 1.13, 0.0), rt.p(0.7, 1.13, 0.12), 0.05, 0.05, "galv", UP)
    for x, r, nm in ((4.75, 0.42, "leaf"), (5.75, 0.48, "leaf2")):
        bush((x, 0.32, z1 + 0.55), r, 50, nm, 0.10)
    bush((x1 + 0.5, 0.35, -1.4), 0.5, 56, "leaf", 0.3)
    if B.LOD < 2:                                                                                                                       # hoop over the garage, cooler in the window, washing on the line
        q = gf.p(ghalf, 0, 0.0); bar(gf.p(ghalf - 0.62, 3.42, 0.34), gf.p(ghalf + 0.62, 3.42, 0.34), 0.86, 0.03, "tw0", Z_) if B.LOD == 1 else [bar(gf.p(ghalf - 0.62, 3.09 + 0.22 * i, 0.34), gf.p(ghalf + 0.62, 3.09 + 0.22 * i, 0.34), 0.215, 0.03, "tw0", Z_) for i in range(4)]
        c = gf.p(ghalf, 3.10, 0.62); an = np.arange(lod(12, 7)) / lod(12, 7) * 6.283; tube([c + V3(0.23 * math.cos(t), 0, 0.23 * math.sin(t)) for t in an], 0.011, 4, "red", closed=True)
        if B.LOD == 0:
            [tube([c + V3(0.23 * math.cos(t), 0, 0.23 * math.sin(t)), c + V3(0.12 * math.cos(t + 0.35 * k), -0.38, 0.12 * math.sin(t + 0.35 * k))], 0.005, 3, "rope") for t in an[::2] for k in (-1, 1)]; [bar(gf.p(ghalf + k * 0.45, 3.2, 0.02), gf.p(ghalf + k * 0.45, 3.5, 0.33), 0.05, 0.05, "galv", X_, ends=False) for k in (-1, 1)]
        w = rt; block(w.p(4.1 + 0.33, F + 0.98, -0.1), w.p(4.1 - 0.33, F + 1.40, 0.34), "louvre", "xXYyzZ")
        for x in (-6.0, -2.4):
            bar((x, -0.6, z0 - 1.9), (x, 1.95, z0 - 1.9), 0.09, 0.09, "b1", Z_); bar((x, 1.86, z0 - 2.4), (x, 1.86, z0 - 1.4), 0.08, 0.07, "b1", UP)
        for dz in (-2.3, -1.5):
            tube([(-6.0, 1.91, z0 + dz), (-4.2, 1.80, z0 + dz), (-2.4, 1.91, z0 + dz)], 0.006, 3, "rope")
        for x, w_, h, dz, nm in ((-5.6, 0.95, 1.05, -2.3, "white"), (-4.5, 0.9, 1.0, -2.3, "stripe"), (-3.45, 0.55, 0.62, -2.3, "blue"), (-5.3, 0.5, 0.55, -1.5, "yellow"), (-4.55, 0.42, 0.75, -1.5, "teal"), (-3.9, 0.42, 0.75, -1.5, "red"), (-3.2, 0.5, 0.4, -1.5, "paper")):
            y = 1.86 - 0.06 * (1 - ((x + 4.2) / 1.8) ** 2); k = lod(4, 1); X = np.linspace(0, w_, k + 1); ph = B.R.random() * 6; P0 = [V3(x + t, y, z0 + dz) for t in X]; P1 = [V3(x + t * 0.97 + 0.02, y - h, z0 + dz + 0.10 + 0.05 * math.sin(ph + t * 9)) for t in X]
            for i in range(k):
                quad(P1[i], P1[i + 1], P0[i + 1], P0[i], nm, part=(i / k, 0, (i + 1) / k, 1)); quad(P1[i + 1], P1[i], P0[i], P0[i + 1], nm, part=(i / k, 0, (i + 1) / k, 1))
    settle(0.010, None, 21); light((2.1, 1.6, z1 + 0.4), 1, 0.5, 7, cone=75, d=(0, -0.3, 0.95))


def ranch_b():
    """Small modern house of 1961: stucco, one long shallow roof on beams, high windows, car port with a wall of open blocks."""
    x0, x1, z0, z1, F = -5.7, 1.9, -3.4, 2.4, 0.22; PT = 0.13;
    yF, yB = 2.62, 3.42; pt = (yB - yF) / (z1 - z0); ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; footing(x0, x1, z0, z1, F); K0 = "stuc"
    slot = [(1.25, F + 0.62, 1.9, 1.45, "pic1"), (3.35, F + 0.62, 1.9, 1.45, "pic0")]; dr = (5.05, F, 0.95, 2.06); hi = (6.6, F + 1.55, 1.3, 0.5, "small1")
    skin(fr, F - 0.05, yF, K0, [hole(q) for q in slot] + [hole(dr), hole(hi)], "stucd"); wr = [(3.9, F + 1.5, 1.6, 0.6, "small0")]; skin(rt, F - 0.05, yB, K0, [hole(q) for q in wr] + [hole((1.2, F, 0.9, 2.05))], "stucd", lines=[(yF, pt)]); wl = [(1.6, F + 0.85, 1.5, 1.2, "small1"), (4.2, F + 0.85, 1.5, 1.2, "small0")]; skin(lf, F - 0.05, yB, K0, [hole(q) for q in wl], "stucd", lines=[(yB, -pt)])
    wb = [(1.3, F + 0.95, 1.4, 1.1, "small0"), (3.6, F + 0.35, 2.2, 1.75, "pic1"), (6.4, F + 1.2, 1.1, 0.85, "small1")]; skin(bk, F - 0.05, yB, K0, [hole(q) for q in wb], "stucd")
    for w, qs in ((fr, slot + [hi]), (rt, wr), (lf, wl), (bk, wb)):
        for q in qs:
            window(w, *q, trim="tb", mid=False, bars=1 if q[2] > 1.2 else 0, cas=0.07)
    door(fr, *dr, "d_ranch", trim="tb", cas=0.08); door(rt, 1.2, F, 0.9, 2.05, "d_metal", trim="tb", cas=0.08)
    # one roof over house and car port
    rx0, rx1, og, ovf, ovb = x0 - 0.7, 5.75, 0.0, 1.15, 0.65; sl = math.hypot(1, pt); b = V3(0, pt, -1) / sl; lo = V3(rx0, yF - ovf * pt + 0.10, z1 + ovf); la, lb = rx1 - rx0, (z1 - z0 + ovf + ovb) * sl; slope(lo, X_, b, la, lb, "comp", 0.09, "tb"); n = np.cross(X_, b)
    for p, q, up in ((lo, lo + X_ * la, Z_), (lo + b * lb + X_ * la, lo + b * lb, -Z_), (lo + X_ * la, lo + X_ * la + b * lb, X_), (lo + b * lb, lo, -X_)):
        bar(p + n * 0.02 + up * 0.012, q + n * 0.02 + up * 0.012, 0.24, 0.03, "tb", up, back=B.LOD == 0, ends=False, sides=B.LOD < 2)
    if B.LOD < 2:
        for x in np.arange(rx0 + 0.55, rx1 - 0.1, 1.62):                                                                                 # beams right through to the front
            p = V3(x, lo[1] - 0.09, lo[2] - 0.12); bar(p, p + b * (lb - 0.3), 0.18, 0.09, "tb", X_, back=True)
    # stone wall that runs out of the house
    block((x0 + 6.05 - 0.40, -0.6, z1), (x0 + 6.05 - 0.02, yF - 0.05, z1 + 1.0), "stone", "xXZY"); 
    # car port: posts, slab, storage, open blocks
    block((x1, -0.6, z0), (rx1 - 0.15, 0.07, z1 + 0.5), "conc", "XYZz")
    for z in (z1 + 0.35, -0.4, z0 + 0.15):
        y = lo[1] - 0.09 + (lo[2] - z) * pt - 0.08; bar((rx1 - 0.35, 0.0, z), (rx1 - 0.35, y, z), 0.09, 0.09, "iron", Z_, ends=False)
    bz = [(z1 - 0.1) - 0.32 * i for i in range(9)]; x = rx1 - 0.35
    if B.LOD == 0:
        for i in range(9):
            for j in range(6):
                zc, yc = bz[i] - 0.16, 0.07 + 0.32 * j + 0.16; e = 0.155
                for (u0, v0), (u1, v1) in (((-e, -e), (e, -e)), ((e, -e), (e, e)), ((e, e), (-e, e)), ((-e, e), (-e, -e))):
                    k = 0.88; bar((x, yc + v0 * k, zc + u0 * (k if v0 != v1 else 1)), (x, yc + v1 * k, zc + u1 * (k if v0 != v1 else 1)), 0.09, 0.034, "conc", (0, v0 + v1, u0 + u1), ends=False)
                bar((x, yc - e * 0.8, zc - e * 0.8), (x, yc + e * 0.8, zc + e * 0.8), 0.08, 0.026, "conc", (0, 1, -1), ends=False); bar((x, yc - e * 0.8, zc + e * 0.8), (x, yc + e * 0.8, zc - e * 0.8), 0.08, 0.026, "conc", (0, 1, 1), ends=False)
        block((x - 0.06, 0.07 + 1.92, bz[-1] - 0.33), (x + 0.06, 2.05, bz[0] + 0.01), "conc")
    else:
        block((x - 0.05, 0.0, bz[-1] - 0.32), (x + 0.05, 2.05, bz[0]), "conc", "xXYzZ")
    sw = walls(x1, rx1 - 0.35, z0 + 0.1, z0 + 1.5)
    skin(sw[0], 0.05, 2.35, "brn", [hole((1.0, 0.1, 0.85, 1.95)), hole((2.6, 0.1, 0.0, 0))]); skin(sw[1], 0.05, 2.35, "brn"); skin(sw[2], 0.05, 2.35, "brn"); door(sw[0], 1.0, 0.1, 0.85, 1.95, "d_cabin", trim="tb", cas=0.07); slabq([(x1, 2.35, z0 + 1.5), (rx1 - 0.35, 2.35, z0 + 1.5), (rx1 - 0.35, 2.35, z0 + 0.1), (x1, 2.35, z0 + 0.1)], "bare")
    # entry slab, cooler on the roof, flue
    block((x0 - 0.1, -0.6, z1), (x1, 0.16, z1 + 1.55), "conc", "xXYZ")
    if B.LOD < 2:
        cx, cz, cy = -3.6, -1.6, yF + (z1 + 1.6) * pt + 0.18; block((cx - 0.42, cy + 0.16, cz - 0.42), (cx + 0.42, cy + 1.0, cz + 0.42), "louvre"); block((cx - 0.46, cy + 1.0, cz - 0.46), (cx + 0.46, cy + 1.06, cz + 0.46), "galv"); [bar((cx + i * 0.36, cy - 0.1, cz + j * 0.36), (cx + i * 0.36, cy + 0.17, cz + j * 0.36), 0.05, 0.05, "galv", Z_, ends=False) for i in (-1, 1) for j in (-1, 1)]
    vent(0.4, yF + (z1 + 0.8) * pt + 0.15, -0.8, 0.75, 0.10, "galv"); vent(-1.2, yF + (z1 + 2.2) * pt + 0.15, -2.2, 0.3)
    wall_lamp(fr, 5.86, F + 1.7, "copper"); gooseneck(sw[0], 1.0, 2.12, 0.2, "copper", 0.12, 0.35); meter(lf, 0.5, 1.2)
    # life: chairs on the slab, surf board, plants, workbench, tyres
    chair((-4.6, 0.16, z1 + 0.85), 0.3, "yellow"); chair((-3.4, 0.16, z1 + 0.9), -0.25, "teal")
    if B.LOD < 2:
        turn((-4.0, 0.16, z1 + 0.95), (-4.0, 0.58, z1 + 0.95), [(0, 0.15), (0.05, 0.03), (0.93, 0.03), (0.93, 0.25), (1, 0.25)], 12, "white", cap1=True)
        k = mark(); turn((0, 0, 0), (0, 2.5, 0), [(0, 0.03), (0.05, 0.12), (0.2, 0.22), (0.5, 0.27), (0.8, 0.20), (0.95, 0.08), (1, 0.01)], 10, "yellow"); moved(k, M=np.diag([1.0, 1.0, 0.16])); moved(k, M=np.array([[1, 0, 0], [0, 0.985, 0.17], [0, -0.17, 0.985]])); moved(k, (x1 + 0.10, 0.08, 1.35), math.pi / 2)
    pot((x0 + 6.6, 0.16, z1 + 1.25), 0.24, 0.40, "white", "leaf2", 0.75, 18, 0); pot((-1.25, 0.16, z1 + 1.2), 0.18, 0.3, "terra", "leaf", 0.5, 14, 5); pot((-5.35, 0.16, z1 + 1.2), 0.2, 0.34, "terra", "leaf", 0.55, 14, 0)
    tyre((x1 + 0.6, 0.16, z0 + 1.95)); tyre((x1 + 0.63, 0.34, z0 + 1.92)); bin_((rx1 - 0.9, 0.07, z0 + 1.95), name="galv"); bike((x1 + 0.5, 0.07, -0.3), math.pi / 2, -0.16, "red"); crate((x1 + 1.2, 0.07, z0 + 1.6), (0.5, 0.3, 0.35)); crate((x1 + 1.25, 0.37, z0 + 1.62), (0.45, 0.28, 0.32))
    for x_, z_, r in ((x0 - 0.5, 0.6, 0.45), (x0 - 0.45, -1.8, 0.40), (3.0, z1 + 1.1, 0.0)):
        if r:
            bush((x_, 0.3, z_), r, 50, "leaf2", 0.25)
    for i in range(3):                                                                                                                       # agaves in the gravel by the stone wall
        plant((1.0 + 0.42 * i, 0.0, z1 + 1.95 + 0.25 * (i % 2)), 0.62, 15, "copper", 0.75, 0.11, 0.15)
    settle(0.008, None, 31); light((-3.4, 1.4, z1 + 0.4), 1, 0.5, 8, cone=75, d=(0, -0.3, 0.95))


def barn():
    """Barn with two lean-tos: tall middle, broken roof, sliding gates, hay loft, ventilator on the ridge."""
    N, H_, E, PT, LE, LW, LP = 3.3, 4.7, 5.35, 0.80, 2.75, 6.7, 0.52; z0, z1 = -4.7, 4.7; D = z1 - z0; ws = walls(-N, N, z0, z1); fr, rt, bk, lf = ws; top = E + N * PT; footing(-LW, LW, z0, z1, 0.22, "conc", 0.02)
    # one tall front made of three pieces that share a plane
    LT = LE + (LW - N) * LP; front = Wall((-LW, z1), X_, 2 * LW); back = Wall((LW, z0), -X_, 2 * LW)
    gate = (LW + 0.0, 0.10, 3.0, 3.35); loft_ = (LW, 4.55, 1.35, 1.6); wins = [(1.9, 1.15, 0.95, 0.95, "small1"), (2 * LW - 1.9, 1.15, 0.95, 0.95, "small0")]; oq = (1.35, 3.0)
    mid = rakes(E, N, PT); mid = [(c - m * (LW - N), m) for c, m in mid]
    for w, hs, gs in ((front, [hole(gate), hole(loft_)], wins), (back, [hole((LW, 0.10, 2.6, 2.9))], wins)):
        skin(w, 0.08, top, "red", hs, s0=LW - N, s1=LW + N, lines=mid); skin(w, 0.08, LT, "red", [hole(gs[0])], s0=0, s1=LW - N, lines=[(LE, LP)]); skin(w, 0.08, LT, "red", [hole(gs[1])], s0=LW + N, s1=2 * LW, lines=[(LE + 2 * LW * LP, -LP)])
        for q in gs:
            window(w, *q, trim="tw1", bars=1)
    sr, sl_ = walls(-LW, LW, z0, z1)[1], walls(-LW, LW, z0, z1)[3]; stall = (2.6, 0.10, 2.9, 2.25); sw = [(2.0, 1.2, 0.8, 0.7, "small1"), (4.7, 1.2, 0.8, 0.7, "small0"), (7.4, 1.2, 0.8, 0.7, "small1")]
    skin(sr, 0.08, LE, "red", [hole(stall), hole((6.9, 1.2, 0.8, 0.7))]); skin(sl_, 0.08, LE, "red", [hole(q) for q in sw]); [window(sl_, *q, trim="tw1", mid=False, bars=1) for q in sw]; window(sr, 6.9, 1.2, 0.8, 0.7, "small1", trim="tw1", mid=False, bars=1)
    for w, y1_ in ((rt, E), (lf, E)):                                                                                                   # clerestory above the lean-to roofs
        skin(w, LT - 0.1, y1_, "red")
        for s in (2.3, 4.7, 7.1):
            window(w, s, LT + 0.18, 0.8, 0.42, "small0", trim="tw1", mid=False, bars=2, sill=False, cas=0.08)
    sl = math.hypot(1, PT); gable((0, 0), Z_, N, D, E, PT, "corr", 0.45, 0.45, "tw1", "b1", 0.05, gutters=False, tails=True, cap="galv")
    for w, s in ((Wall((N, z1), -Z_, D), 1), (Wall((-N, z0), Z_, D), -1)):
        shed(w, 0, D, LT, LW - N, LP, "corr", 0.42, 0.45, "tw1", "b1", 0.05, gut=False, tails=True)
    # white boards: corners, gate frame, loft door with its beam
    for w in (front, back):
        for s in (0.06, 2 * LW - 0.06):
            bar(w.p(s, 0.08, 0.015), w.p(s, LE, 0.015), 0.15, 0.03, "tw1", w.n, back=False, ends=False, sides=B.LOD == 0)
        for sg in (-1, 1):
            bar(w.p(LW + sg * N, 0.08, 0.015), w.p(LW + sg * N, E + 0.1, 0.015), 0.16, 0.03, "tw1", w.n, back=False, ends=False, sides=B.LOD == 0)
        bar(w.p(LW - N, 4.12, 0.016), w.p(LW + N, 4.12, 0.016), 0.17, 0.03, "tw1", w.n, back=False, ends=False, sides=B.LOD == 0)
    recess(front, LW - 1.5, LW + 1.5, 0.10, 3.45, 4.2, "bare", "bare")

    def leaf(w, s, y, W, H, d=0.10, braces=True, nm="red"):
        """Sliding gate leaf: boards in a white frame with crossed braces."""
        a, b = s - W / 2, s + W / 2; skin(w, y, y + H, nm, s0=a, s1=b, d=d)
        if B.LOD == 2:
            for (p, q), (r, t) in (((a, y), (b, y + H)), ((a, y + H), (b, y))):
                bar(w.p(p, q, d + 0.01), w.p(r, t, d + 0.01), 0.14, 0.02, "tw1", w.n, back=False, ends=False, sides=False)
            return
        g = d + 0.02
        for p, q in (((a, y + 0.08), (b, y + 0.08)), ((a, y + H - 0.08), (b, y + H - 0.08)), ((a, y + H * 0.5), (b, y + H * 0.5)), ((a + 0.07, y), (a + 0.07, y + H)), ((b - 0.07, y), (b - 0.07, y + H))):
            bar(w.p(*p, g), w.p(*q, g), 0.15, 0.03, "tw1", w.n, back=False, ends=False, sides=B.LOD == 0)
        if braces:
            for y_, h_ in ((y + 0.1, H * 0.5 - 0.15), (y + H * 0.5 + 0.05, H * 0.5 - 0.15)):
                for u, v in ((a + 0.12, b - 0.12), (b - 0.12, a + 0.12)):
                    bar(w.p(u, y_, g + 0.004), w.p(v, y_ + h_, g + 0.004), 0.12, 0.024, "tw1", w.n, back=False, ends=False, sides=B.LOD == 0)
        for q, e in ((a, -1), (b, 1)):
            bar(w.p(q, y, d / 2), w.p(q, y + H, d / 2), d + 0.02, 0.02, "tw1", w.a * e, back=False, ends=False)
    leaf(front, LW - 2.12, 0.12, 1.62, 3.4); leaf(front, LW + 1.30, 0.12, 1.62, 3.4)
    if B.LOD < 2:
        bar(front.p(LW - 3.1, 3.62, 0.12), front.p(LW + 3.1, 3.62, 0.12), 0.09, 0.05, "rust", Z_)
        for s in (-2.7, -1.55, 0.7, 1.9):
            bar(front.p(LW + s, 3.45, 0.16), front.p(LW + s, 3.66, 0.16), 0.05, 0.015, "iron", Z_); turn(front.p(LW + s, 3.66, 0.12), front.p(LW + s, 3.66, 0.17), [(0, 0.05), (1, 0.05)], 8, "iron", cap1=True)
    leaf(back, LW, 0.10, 2.7, 3.0, 0.08); leaf(front, LW, 4.50, 1.42, 1.68, 0.02, True)
    if B.LOD < 2:
        p = V3(0, top - 0.42, z1 - 0.2); bar(p, p + Z_ * 1.35, 0.13, 0.16, "b3", UP); tube([p + Z_ * 1.05 - UP * 0.05, p + Z_ * 1.05 - UP * 0.42], 0.012, 4, "rope"); turn(p + V3(-0.05, -0.5, 1.05), p + V3(0.05, -0.5, 1.05), [(0, 0.09), (1, 0.09)], 9, "iron", cap0=True, cap1=True); tube([p + V3(0, -0.6, 1.05), p + V3(0.10, -3.6, 0.55), p + V3(0.25, -4.9, 0.45)], 0.014, 4, "rope") if B.LOD == 0 else None
    # open stall on the right
    recess(sr, stall[0] - 1.45, stall[0] + 1.45, 0.10, 2.35, 2.4, "bare", "conc")
    for q in (-1.45, 0.0, 1.45):
        bar(sr.p(stall[0] + q, 0, 0.0), sr.p(stall[0] + q, 2.42, 0.0), 0.16, 0.16, "b3", sr.n, ends=False)
    bar(sr.p(stall[0] - 1.6, 2.42, 0.02), sr.p(stall[0] + 1.6, 2.42, 0.02), 0.2, 0.17, "b3", sr.n)
    # ventilator
    y = top + 0.10; block((-0.62, y - 0.75, -0.62), (0.62, y + 0.25, 0.62), "tw1", "xXzZ"); 
    for w in walls(-0.62, 0.62, -0.62, 0.62):
        louvre(w, 0.62, y - 0.12, 0.85, 0.36) if B.LOD < 2 else None
    for a, b in (((-0.85, 0.85), (0.85, 0.85)), ((0.85, 0.85), (0.85, -0.85)), ((0.85, -0.85), (-0.85, -0.85)), ((-0.85, -0.85), (-0.85, 0.85))):
        m, hs, fv = strip("corr"); poly([(a[0], y + 0.22, a[1]), (b[0], y + 0.22, b[1]), (0, y + 0.92, 0)], [(0.2, fv(0)), (0.2, fv(hs)), (0.32, fv(hs / 2))], m)
    if B.LOD < 2:
        tube([(0, y + 0.88, 0), (0, y + 1.75, 0)], 0.015, 5, "iron"); bar((-0.38, y + 1.35, 0), (0.38, y + 1.35, 0), 0.02, 0.02, "iron", UP); bar((0, y + 1.15, -0.25), (0, y + 1.15, 0.25), 0.02, 0.02, "iron", UP)
        quad((0.12, y + 1.27, 0.006), (0.42, y + 1.27, 0.006), (0.46, y + 1.50, 0.006), (0.12, y + 1.43, 0.006), "black"); quad((0.42, y + 1.27, -0.006), (0.12, y + 1.27, -0.006), (0.12, y + 1.43, -0.006), (0.46, y + 1.50, -0.006), "black")
    # battens over the joints, ends of the purlins
    if B.LOD == 0:
        for w in (front, back):
            for s in np.arange(0.40, 2 * LW - 0.2, 0.40):
                yt = LE + (s if s < LW else 2 * LW - s) * LP if abs(s - LW) > N else E + (N - abs(s - LW)) * PT; bl = [(0.08, yt - 0.03)]
                for a, b, c, d in [hole(gate if w is front else (LW, 0.10, 2.6, 2.9)), hole(wins[0]), hole(wins[1])] + ([hole(loft_)] if w is front else []) + ([(LW - 2.95, LW + 2.95, 0.0, 3.7)] if w is front else [(LW - 1.5, LW + 1.5, 0.0, 3.2)]):
                    if a - 0.16 < s < b + 0.16:
                        bl = [q for y0_, y1_ in bl for q in ((y0_, min(y1_, c - 0.14)), (max(y0_, d + 0.14), y1_)) if q[1] - q[0] > 0.05]
                for y0_, y1_ in bl:
                    bar(w.p(s, y0_, 0.008), w.p(s, y1_, 0.008), 0.055, 0.02, "red", w.n, back=False, ends=False, off=(y0_ - 0.08) / REP)
        for w, hs in ((sr, [(1.0, 4.2, 0, 2.6), (6.3, 7.5, 1.0, 2.1)]), (sl_, [(q[0] - 0.6, q[0] + 0.6, 1.0, 2.1) for q in sw])):
            for s in np.arange(0.4, D - 0.2, 0.40):
                bl = [(0.08, LE)]
                for a, b, c, d in hs:
                    if a < s < b:
                        bl = [q for y0_, y1_ in bl for q in ((y0_, min(y1_, c)), (max(y0_, d), y1_)) if q[1] - q[0] > 0.05]
                for y0_, y1_ in bl:
                    bar(w.p(s, y0_, 0.008), w.p(s, y1_, 0.008), 0.055, 0.02, "red", w.n, back=False, ends=False, off=(y0_ - 0.08) / REP)
        for z in (3.9, 2.4, 0.9):                                                                                                       # posts and beams you see through the gate
            [bar((x, 0.1, z), (x, 3.4, z), 0.16, 0.16, "b3", Z_, ends=False) for x in (-1.36, 1.36)]; bar((-1.45, 3.33, z), (1.45, 3.33, z), 0.17, 0.2, "b3", UP, ends=False)
    # hay, tools, water, a wheel, ladder
    if B.LOD < 2:
        def bale(x, y_, z, yaw):
            k = mark(); block((-0.5, 0, -0.24), (0.5, 0.40, 0.24), "straw"); moved(k, (x, y_, z), yaw)
        for q in ((-0.7, 0.1, 1.5, 0.1), (-0.6, 0.5, 1.45, -0.15), (0.5, 0.1, 1.2, 1.5), (0.9, 0.1, 2.2, 0.4), (-0.7, 0.9, 1.5, 0.05)):
            bale(*q)
        bale(LW - 1.1, 0.10, 2.6, 0.3); bale(LW - 1.2, 0.5, 2.7, 0.2); bale(LW - 1.4, 0.10, 1.2, 1.3); bale(-LW + 1.3, 0.0, z1 + 0.5, 0.15); bale(-LW + 2.4, 0.0, z1 + 0.42, -0.1); bale(-LW + 1.8, 0.4, z1 + 0.45, 0.2)
        c = V3(LW + 0.75, 0, -1.4); turn(c, c + UP * 0.62, [(0, 0.55), (0.3, 0.57), (0.5, 0.585), (0.7, 0.57), (1, 0.59), (1, 0.56), (0.8, 0.55)], 16, "galv"); turn(c + UP * 0.5, c + UP * 0.51, [(0, 0.56), (1, 0.01)], 14, "lens")
        bin_((LW + 0.35, 0, 0.2), 0.29, 0.86, "blue"); 
        k = mark()
        for sx in (-0.21, 0.21):
            bar((sx, 0, 0), (sx, 4.6, 0), 0.07, 0.04, "b0", X_)
        for i in range(lod(14, 7)):
            bar((-0.2, 0.3 + i * 0.31 * lod(1, 2), 0), (0.2, 0.3 + i * 0.31 * lod(1, 2), 0), 0.05, 0.03, "b0", Z_, ends=False)
        a = 0.20; moved(k, M=np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])); moved(k, (N + 0.75, 0.0, z1 + 0.98), math.pi)
    if B.LOD == 0:
        c = V3(-N - 0.35, 0.62, z1 + 0.16); tilt = unit(V3(0.1, 0.22, 1))                                                                   # wagon wheel against the front
        a_, b_ = ring_frame(tilt); tube([c + (a_ * math.cos(q) + b_ * math.sin(q)) * 0.60 for q in np.arange(16) / 16 * 6.283], 0.032, 5, "varnish", closed=True); turn(c - tilt * 0.08, c + tilt * 0.08, [(0, 0.07), (0.5, 0.09), (1, 0.06)], 8, "rust", cap1=True); [bar(c, c + (a_ * math.cos(q) + b_ * math.sin(q)) * 0.59, 0.045, 0.03, "varnish", tilt, ends=False) for q in np.arange(10) / 10 * 6.283]
        for i, s in enumerate((3.9, 4.15, 4.45)):                                                                                      # tools beside the stall
            q = sr.p(s + 1.0, 0.0, 0.22); e = sr.p(s + 1.02, 1.45, 0.05); tube([q, e], 0.016, 5, "varnish"); quad(q + sr.a * -0.1 + UP * 0.02 + sr.n * 0.0, q + sr.a * 0.1 + UP * 0.02, q + sr.a * 0.08 + UP * 0.30 - sr.n * 0.035, q - sr.a * 0.08 + UP * 0.30 - sr.n * 0.035, "rust")
    gooseneck(front, LW, 3.86, 0.75, "copper", 0.21, 0.7); gooseneck(sr, stall[0], 2.52, 0.45, "copper", 0.16, 0.4); light((0, 2.6, 2.8), 1, 0.6, 8)
    if B.LOD < 2:
        turn((0, 3.05, 2.6), (0, 2.88, 2.6), [(0, 0.03), (0.5, 0.05), (1, 0.01)], 6, "g_warm")
    settle(0.03, lambda v: np.stack([0.05 * np.clip((v[:, 1] - 1) / 6, 0, 1) * np.sin(v[:, 2] * 0.4), -0.11 * np.clip((v[:, 1] - 4.0) / 4, 0, 1) * np.cos(np.clip(v[:, 2] / 5.2, -1, 1) * 1.57), v[:, 0] * 0], 1), 41)


def cabin():
    """One-room cabin: brown boards, shake roof that comes down over the porch, field-stone chimney, a winter's wood."""
    x0, x1, z0, z1, F, E, PT = -2.75, 2.55, -2.45, 0.95, 0.45, 2.62, 0.82; ws = walls(x0, x1, z0, z1); fr, rt, bk, lf = ws; half = (z1 - z0) / 2; mz = (z0 + z1) / 2; footing(x0, x1, z0, z1, F, "stone", 0.0); top = E + half * PT
    dr = (3.0, F, 0.92, 1.98); w0 = [(1.35, F + 0.80, 1.0, 1.05, "small0"), (4.45, F + 0.80, 0.85, 1.05, "small1")]; wr = [(1.7, F + 0.80, 1.0, 1.05, "small0")]; wb = [(1.5, F + 0.95, 0.9, 0.9, "small1"), (3.8, F + 0.95, 0.9, 0.9, "small0")]; ln = rakes(E, half, PT)
    skin(fr, F - 0.04, E, "brn", [hole(dr)] + [hole(q) for q in w0], upright=False); skin(rt, F - 0.04, top, "brn", [hole(q) for q in wr] + [hole((1.7, F + 2.35, 0.55, 0.65))], lines=ln, upright=False); skin(lf, F - 0.04, top, "brn", [hole((2.65, F + 0.9, 0.7, 0.9))], lines=ln, upright=False); skin(bk, F - 0.04, E, "brn", [hole(q) for q in wb], upright=False)
    for w, qs in ((fr, w0), (rt, wr + [(1.7, F + 2.35, 0.55, 0.65, "small1")]), (bk, wb), (lf, [(2.65, F + 0.9, 0.7, 0.9, "small1")])):
        for q in qs:
            window(w, *q, trim="tg", bars=1, cas=0.10, shutters="tg" if w is fr and q[0] < 2 else None)
    door(fr, *dr, "d_cabin", trim="tg"); corner_boards(ws, F - 0.04, E, "tb", 0.14)
    # logs of the corner and beam ends give the walls some weight
    if B.LOD == 0:
        for w in (fr, bk):
            for s in (0.0, w.L):
                for y in (E - 0.14,):
                    bar(w.p(s + (0.32 if s else -0.32), y, -0.10), w.p(s - (0.2 if s else -0.2), y, -0.10), 0.16, 0.16, "b3", UP)
    # roof: steep behind, flatter over the porch
    gable(((x0 + x1) / 2, mz), X_, half, x1 - x0, E, PT, "shake", 0.40, 0.42, "tb", "bare", gutters=False, tails=True, sides=(-1,)); sl = math.hypot(1, PT); b = V3(0, PT, -1) / sl; la = x1 - x0 + 0.84; lo = V3(x0 - 0.42, E - 0.02, z1 + 0.02); slope(lo, X_, b, la, half * sl + 0.03, "shake", 0.07, "bare"); n = np.cross(X_, b)
    PD = 1.45; shed(fr, 0, fr.L, E + 0.0, PD, 0.34, "shake", 0.28, 0.42, "tb", "bare", gut=False, tails=True)
    for s, k in ((0, -1), (la, 1)):
        p = lo + X_ * (s - k * 0.012) - n * 0.012; bar(p, p + b * half * sl, 0.18, 0.03, "tb", X_ * k, ends=False, back=B.LOD == 0)
    for sg in (-1, 1):
        e = unit(Z_ * sg - UP * PT); nn = unit(UP + Z_ * sg * PT); p = V3(0, top + 0.07 * sl, mz) + e * 0.07 + nn * 0.02; bar(p + X_ * (x0 - 0.45), p + X_ * (x1 + 0.45), 0.17, 0.025, "b1", nn, ends=B.LOD == 0, back=False)
    # porch
    pz = z1 + PD; deck(x0, x1, z1, pz, F - 0.05, "x", skirt="b2"); py = E - PD * 0.34 - 0.04
    for x in (x0 + 0.12, -0.55, 1.20, x1 - 0.12):
        pole((x, -0.6, pz - 0.10), (x, py, pz - 0.10), 0.075, 0.065, 8); 
        if B.LOD == 0 and abs(x) > 1.0:
            sg = -1 if x > 0 else 1; pole((x, py - 0.55, pz - 0.10), (x + sg * 0.5, py - 0.04, pz - 0.10), 0.035, None, 5)
    pole((x0 - 0.25, py, pz - 0.10), (x1 + 0.25, py, pz - 0.10), 0.075, 0.07, 8)
    for a, b_ in (((x0 + 0.12, pz - 0.10), (-0.55, pz - 0.10)), ((x0 + 0.12, pz - 0.1), (x0 + 0.12, z1)), ((x1 - 0.12, pz - 0.1), (x1 - 0.12, z1)), ((1.20, pz - 0.1), (x1 - 0.12, pz - 0.1))):
        p, q = V3(a[0], F - 0.05, a[1]), V3(b_[0], F - 0.05, b_[1]); pole(p + UP * 0.86, q + UP * 0.86, 0.045, None, 6, cap=False)
        if B.LOD < 2:
            pole(p + UP * 0.14, q + UP * 0.14, 0.035, None, 5, cap=False); m = max(2, int(np.linalg.norm(q - p) / lod(0.22, 0.45)))
            for i in range(m):
                c = p + (q - p) * (i + 0.5) / m; pole(c + UP * 0.12, c + UP * 0.86, 0.022, None, 5, cap=False)
    wood_steps((0.32, 0, pz + 0.02), Z_, 1.25, F - 0.05, 2, "b1", paint="b2")
    # chimney outside the left wall: broad foot, shoulders, tall stack
    zc = -1.05; block((x0 - 0.62, -0.6, zc - 0.72), (x0 + 0.02, 1.55, zc + 0.72), "stone", "xXzZ"); a, b_ = (0.62, 0.72), (0.52, 0.40); m, hs, fv = strip("stone"); y0_, y1_ = 1.55, 2.15
    R4 = lambda e, y: [V3(x0 + 0.02, y, zc + e[1]), V3(x0 + 0.02 - 0, y, zc - e[1]), V3(x0 - e[0], y, zc - e[1]), V3(x0 - e[0], y, zc + e[1])]
    A_, C2 = R4(a, y0_), R4(b_, y1_); B.mb.next(); loft(B.mb, [np.array(A_), np.array(C2)], lambda i, j: (0.1 + j * 0.12, fv(i * hs)), m, True); chimney(x0 - 0.25, zc, 2.10, top + 0.75, 0.54, 0.80, "stone", pot=False, cap="conc")
    # wood, axe, chair, lantern, skis of the owner, a tub
    logs((1.55, F - 0.05, z1 + 0.06), 0.80, 5, 3, 0.07, X_); logs((x1 + 0.12, 0.0, -0.25), 0.42, 8, 11, 0.075, X_)
    chair((-1.55, F - 0.05, z1 + 0.70), 0.25, "varnish", rock=True); wall_lamp(fr, 2.32, F + 1.55, "black", 0.4)
    if B.LOD < 2:
        c = V3(3.45, 0, 1.75); pole(c - UP * 0.2, c + UP * 0.45, 0.24, 0.21, 9); tube([c + V3(0.05, 0.47, 0.0), c + V3(-0.35, 1.02, 0.18)], 0.017, 5, "varnish"); k = c + V3(0.05, 0.47, 0); quad(k + V3(-0.02, 0.09, 0.02), k + V3(0.04, -0.03, 0.0), k + V3(0.17, 0.02, -0.06), k + V3(0.12, 0.13, -0.05), "rust"); quad(k + V3(0.12, 0.13, -0.055), k + V3(0.17, 0.02, -0.065), k + V3(0.04, -0.03, -0.005), k + V3(-0.02, 0.09, 0.015), "rust")
        turn((-2.2, F - 0.05, pz - 0.42), (-2.2, F + 0.27, pz - 0.42), [(0, 0.19), (0.4, 0.21), (1, 0.23), (1, 0.215), (0.85, 0.21)], 11, "galv"); plant((-2.2, F + 0.2, pz - 0.42), 0.45, 16, "leaf", 0.6, 0.05, flowers=6)
    if B.LOD < 2:                                                                                                                       # rowing boat, keel up on two trestles
        k = mark(); L_ = 3.3; st = np.linspace(-0.5, 0.5, lod(9, 6)); prof = lambda t: (0.62 * (1 - (abs(t) * 2) ** 2.6 * (0.98 if t > 0 else 0.45)) + 0.012, 0.40 - 0.10 * (1 - (2 * abs(t)) ** 2)); rs = []
        for t in st:
            w_, h_ = prof(t); a = np.linspace(0, math.pi, lod(9, 6)); rs.append(np.array([(w_ * math.cos(q), 0.42 * math.sin(q) ** 0.75 * (0.86 + 0.14 * math.cos(t * 3)) + 0.16 * (2 * abs(t)) ** 2 * -0.6, t * L_) for q in a]))
        m2, _, f2 = strip("tg"); na = len(rs[0]); B.mb.next(); loft(B.mb, rs, lambda i, j: (0.2 + st[i] * L_ / REP, f2(0.01 + 0.13 * j / (na - 1)) ), m2, False, face=-X_ if rs[0][0][0] < 0 else X_)
        tube([(0, 0.425 * (0.86 + 0.14 * math.cos(t * 3)) - 0.096 * (2 * abs(t)) ** 2 + 0.01, t * L_) for t in st], 0.022, 4, "varnish"); quad((-0.35, 0.0, -L_ / 2 + 0.002), (0.35, 0.0, -L_ / 2 + 0.002), (0.18, 0.25, -L_ / 2 + 0.002), (-0.18, 0.25, -L_ / 2 + 0.002), "varnish", flip=True)
        for z in (-0.95, 0.95):
            bar((-0.72, -0.05, z), (0.72, -0.05, z), 0.09, 0.09, "b2", UP); [bar((sx * 0.52, -0.05, z), (sx * 0.70, -1.15, z + sz * 0.24), 0.07, 0.045, "b1", Z_, ends=False) for sx in (-1, 1) for sz in (-1, 1)]
        tube([(0.80, -0.6, -1.3), (0.66, 0.05, 0.6)], 0.02, 5, "varnish"); moved(k, (x0 + 1.0, 0.60, z0 - 1.05), math.pi / 2)
    pot((1.95, F - 0.05, pz - 0.35), 0.13, 0.22, "terra", "leaf2", 0.36, 11, 3)
    if B.LOD == 0:
        for i in range(2):                                                                                                                  # fishing rods beside the door
            tube([fr.p(3.72 + 0.07 * i, F, 0.30), fr.p(3.75 + 0.09 * i, F + 1.95, 0.05)], 0.008, 4, "varnish"); turn(fr.p(3.725 + 0.07 * i, F + 0.35, 0.30), fr.p(3.76 + 0.07 * i, F + 0.35, 0.30), [(0, 0.035), (1, 0.035)], 7, "chrome", cap0=True, cap1=True)
        for q in ((x1 + 0.9, 0.0, 1.3), (x0 - 0.9, 0, 0.5)):
            plant(q, 0.55, 18, "leaf2", 0.55, 0.04)
    bin_((0.9, 0, z0 - 0.45), 0.25, 0.6); bin_((-1.0, 0, z0 - 0.5), 0.36, 0.9, "rust"); vent(0.9, E + 1.05, -1.4, 0.55, 0.07, "rust")
    settle(0.022, lambda v: np.stack([v[:, 0] * 0, -0.05 * np.clip((v[:, 1] - 2.6) / 1.4, 0, 1) * np.cos(np.clip(v[:, 0] / 3.2, -1, 1) * 1.57), v[:, 0] * 0], 1), 51)


from places_more import gas_station, diner, lighthouse, water_tower, greenhouse       # noqa: E402

BUILD = dict(farmhouse=farmhouse, ranch_a=ranch_a, ranch_b=ranch_b, barn=barn, cabin=cabin, gas_station=gas_station, diner=diner, lighthouse=lighthouse, water_tower=water_tower, greenhouse=greenhouse)


def materials(preview=False):
    f = lambda n: (f"{OUT}/{n}_a.webp", f"{OUT}/{n}_n.jpg", f"{OUT}/{n}_o.jpg"); ex = {"dk_ao": 1}
    return [material("places_wood", *f("wood"), extra=ex), material("places_hard", *f("hard"), extra=ex), material("places_kit", f("kit")[0], orm=f("kit")[2], extra=ex), material("places_glass", f"{OUT}/glass_a.webp", shader="glass", rough=0.06),
            material("places_night", f"{OUT}/night_a.webp", shader="glow", rough=0.9, extra={"dk_night": 1, "dk_glow": 5.0}), material("places_lamp", f"{OUT}/night_a.webp", shader="glow", rough=0.9, extra={"dk_glow": 10.0})]


def make(name, level, mats):
    B.LOD, B.mb, B.R, B.lights = level, MB(), rng(sum(map(ord, name)) * 7 + 3), []; BUILD[name](); o = B.mb.to_object(f"{name}_LOD{level}", mats, crease=50); o["lights"] = json.dumps(B.lights); return o


def drop_unused(o):
    """Only the materials a mesh uses, so that every building draws in as few calls as possible."""
    me = o.data; mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi); u = np.unique(mi); keep = [me.materials[i] for i in u]; me.materials.clear(); [me.materials.append(m) for m in keep]; me.polygons.foreach_set("material_index", np.searchsorted(u, mi).astype(np.int32)); me.update()


def stage_mesh(names, ao=True):
    for n in names or list(BUILD):
        reset(); mats = materials(); objs = []; t = time.time(); num = []
        for level in range(3):
            o = make(n, level, mats); objs.append(o); num.append((tris(o), len(o.data.vertices)))
            if ao:
                occlusion(o, lod(24, 24, 24))
        v = verts_of(objs[0]); lo, hi = v.min(0), v.max(0); log(n, "tris/verts", num, f"x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[2]:.2f}..{hi[2]:.2f}  z {-hi[1]:.2f}..{-lo[1]:.2f}  {time.time() - t:.0f}s"); [drop_unused(o) for o in objs]; bpy.data.libraries.write(f"{OUT}/{n}.blend", set(objs), fake_user=True)


def shrink(path):
    """Second weld after the exporter (it splits on rounding noise of the tangents), COLOR_0 as bytes, no tangents where there is
    no normal map, equal data stored once."""
    import struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; g = json.loads(b[20:20 + n]); blob = b[20 + n + 8:]; acc, bv = g["accessors"], g["bufferViews"]; T = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}; N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read(i):
        a = acc[i]; v = bv[a["bufferView"]]; k = N[a["type"]]; assert "byteStride" not in v or v["byteStride"] == k * np.dtype(T[a["componentType"]]).itemsize; return np.frombuffer(blob, T[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    out, views, A, seen = bytearray(), [], [], {}

    def view(d, target=None):
        k = (d, target)
        if k not in seen:
            out.extend(b"\0" * (-len(out) % 4)); seen[k] = len(views); views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(d), **({"target": target} if target else {})}); out.extend(d)
        return seen[k]

    def put(x, comp, ty, target=34962, **kw):
        A.append({"bufferView": view(x.astype(T[comp]).tobytes(), target), "componentType": comp, "count": len(x), "type": ty, **kw}); return len(A) - 1
    v0 = v1 = 0
    for m in g["meshes"]:
        for p in m["primitives"]:
            at = {k: read(i) for k, i in p["attributes"].items()}; ix = read(p["indices"]).ravel(); mt = g["materials"][p["material"]]
            if "normalTexture" not in mt:
                at.pop("TANGENT", None)
            if mt["extras"]["dk_shader"] in ("glass", "glow"):
                at.pop("COLOR_0", None)
            if "COLOR_0" in at:
                c = at["COLOR_0"]; q = {"u": 65535.0 if c.dtype.itemsize == 2 else 255.0, "f": 1.0}[c.dtype.kind]; o = np.zeros((len(c), 4), np.uint8); o[:, 3] = 255; o[:, 2] = np.clip(np.round(c[:, 2] / q * 32) * 8, 0, 255); at["COLOR_0"] = o
            key = np.concatenate([np.round(at["POSITION"] * 5000), np.round(at["NORMAL"] * 40), np.round(at["TEXCOORD_0"] * 16384)] + ([np.round(at["TANGENT"] * 12)] if "TANGENT" in at else []) + ([at["COLOR_0"]] if "COLOR_0" in at else []), 1).astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); order = np.argsort(first); rank = np.empty(len(order), np.int64); rank[order] = np.arange(len(order)); ix = rank[inv.ravel()][ix].reshape(-1, 3); ix = ix[(ix[:, 0] != ix[:, 1]) & (ix[:, 1] != ix[:, 2]) & (ix[:, 0] != ix[:, 2])]; keep = first[order]; v0 += len(key); v1 += len(keep); at = {k: v[keep] for k, v in at.items()}; P = at["POSITION"]
            q = {"POSITION": put(P, 5126, "VEC3", min=[float(x) for x in P.min(0)], max=[float(x) for x in P.max(0)]), "NORMAL": put(at["NORMAL"], 5126, "VEC3"), "TEXCOORD_0": put(at["TEXCOORD_0"], 5126, "VEC2")}
            if "TANGENT" in at:
                q["TANGENT"] = put(at["TANGENT"], 5126, "VEC4")
            if "COLOR_0" in at:
                q["COLOR_0"] = put(at["COLOR_0"], 5121, "VEC4", normalized=True)
            p["attributes"] = q; p["indices"] = put(ix.reshape(-1, 1), 5123 if len(P) < 65535 else 5125, "SCALAR", 34963)
    for im in g.get("images", []):
        v = bv[im["bufferView"]]; o = v.get("byteOffset", 0); im["bufferView"] = view(blob[o:o + v["byteLength"]])
    out.extend(b"\0" * (-len(out) % 4)); g["accessors"], g["bufferViews"], g["buffers"] = A, views, [{"byteLength": len(out)}]; j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    open(path, "wb").write(b"glTF" + struct.pack("<II", 2, 28 + len(j) + len(out)) + struct.pack("<I", len(j)) + b"JSON" + j + struct.pack("<I", len(out)) + b"BIN\0" + bytes(out)); log(f"vertices {v0} -> {v1}, {len(b) / 1e6:.2f} -> {os.path.getsize(path) / 1e6:.2f} MB")


def stage_build():
    reset(); mats = {m.name: m for m in materials()}; objs = []
    for n in BUILD:
        with bpy.data.libraries.load(f"{OUT}/{n}.blend") as (src, dst):
            dst.objects = sorted(src.objects)
        for o in dst.objects:
            link(o)
            for i, m in enumerate(o.data.materials):
                o.data.materials[i] = mats[m.name.split(".")[0]]
            if o.name.endswith("LOD0"):
                for k, q in enumerate(json.loads(o["lights"])):
                    e = bpy.data.objects.new(f"{n}_light{k}", None); link(e); e.location = (q[0], -q[2], q[1]); e.empty_display_size = 0.2; e["dk_lamp"] = json.dumps(q); objs.append(e)
            del o["lights"]; objs.append(o)
    shrink(export_glb("places.glb", objs)); save_blend("places.blend")
    for e in objs:
        if e.type == "EMPTY":
            print(e.name, e["dk_lamp"])


# =====================================================================================================================
def preview_materials(night):
    """Eevee is not available: shade glow and glass the way the engine does."""
    for m in bpy.data.materials:
        s = m.get("dk_shader"); nt = m.node_tree
        if s not in ("glow", "glass") or nt is None:
            continue
        t = base_texture(nt); out = next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL")
        if s == "glow":
            on = night or not m.get("dk_night"); em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = m["dk_glow"] * (0.42 if night else 1.0) if on else 0.03; nt.links.new(t.outputs["Color"], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
        else:
            pr = nt.nodes.new("ShaderNodeBsdfPrincipled"); pr.inputs["Roughness"].default_value = 0.05; nt.links.new(t.outputs["Color"], pr.inputs["Base Color"]); tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); fr = nt.nodes.new("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.5; ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "MAXIMUM"; nt.links.new(fr.outputs[0], ad.inputs[0]); nt.links.new(t.outputs["Alpha"], ad.inputs[1]); nt.links.new(ad.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(pr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])


SIDES = dict(f=(24, 7), l=(-52, 8), r=(58, 8), b=(205, 9), t=(28, 32), c=(16, 2.5), k=(-24, 3))      # azimuth, elevation in degrees


def stage_sheet(path, views):
    """view = building:side[:lod[:zoom]]; reads the cached .blend files."""
    night, wb = os.environ.get("NIGHT"), os.environ.get("WB"); res = tuple(map(int, os.environ.get("RES", "500x375").split("x"))); shots = []
    for v in views:
        n, side, *r = v.split(":"); level = int(r[0]) if r else 0; zoom = float(r[1]) if len(r) > 1 else 1.0; aim = [float(q) for q in r[2].split(",")] if len(r) > 2 else None; reset()
        with bpy.data.libraries.load(f"{OUT}/{n}.blend") as (src, dst):
            dst.objects = [f"{n}_LOD{level}"]
        o = link(dst.objects[0]); q = verts_of(o); c = (q.min(0) + q.max(0)) / 2; rad = np.linalg.norm(q.max(0) - q.min(0)) / 2; preview_materials(night); golden_hour(ground=True, sun_azimuth=float(os.environ.get("SUN", "-52")), sun_elevation=12)
        if night:
            bpy.data.objects["dk_sun"].data.energy = 0.10; bpy.data.objects["dk_sun"].data.color = (0.5, 0.65, 1.0); s = bpy.context.scene; bg = next(k for k in s.world.node_tree.nodes if k.type == "BACKGROUND"); bg.inputs[1].default_value = 0.03
            for k in json.loads(o["lights"]):
                l = bpy.data.lights.new("l", "POINT"); l.energy = 60 * k[8]; l.color = (1.0, 0.66, 0.36); l.shadow_soft_size = 0.08; lo = link(bpy.data.objects.new("l", l)); lo.location = (k[0], -k[2], k[1])
        az, el = SIDES[side]; t = Vector((aim[0], -aim[2], aim[1])) if aim else Vector((c[0], c[1], max(0.8, c[2] * (0.86 if side != "c" else 0.75)))); camera_to(t, rad * 3.0 / zoom, az, el, 50); s = bpy.context.scene; s.render.resolution_x, s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.image_settings.file_format = "PNG"; p = f"{OUT}/_v{len(shots)}.png"; s.render.filepath = p; s.view_settings.exposure = 0.6 if night else 0.0
        if wb:
            s.render.engine = "BLENDER_WORKBENCH"; s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.color_type = "TEXTURE"; s.display.shading.show_shadows = True; s.display.shading.show_backface_culling = True
        else:
            s.cycles.samples = 16; s.cycles.use_denoising = True; s.cycles.max_bounces = 4; s.cycles.transparent_max_bounces = 12; s.cycles.use_adaptive_sampling = True
        t0 = time.time(); bpy.ops.render.render(write_still=True); log(v, f"{time.time() - t0:.0f}s"); shots.append(Image.open(p).convert("RGB"))
    cols = max(1, 1000 // res[0]); sheet = Image.new("RGB", (cols * res[0], math.ceil(len(shots) / cols) * res[1])); [sheet.paste(im, (i % cols * res[0], i // cols * res[1])) for i, im in enumerate(shots)]; sheet.save(path); log("wrote", path)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("mesh", "raw", "all"):
        stage_mesh(sys.argv[2:], cmd != "raw")
    if cmd in ("build", "all"):
        stage_build()
    if cmd == "sheet":
        stage_sheet(sys.argv[2], sys.argv[3:])
