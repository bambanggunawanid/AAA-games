"""Duskline sea stacks: seastack_a..c  ->  public/assets/models/seastacks.glb

Same pipeline as rocks.py (block soup -> distance field -> sculpt -> LODs -> atlas -> ray-marched bake -> paint), four
times larger.  Every stack is a few steep joint-bounded towers that share one set of beds, so the strata run through the
whole mass; the sea has cut a notch, caves and an arch at the foot.  Sea level is z = 0 in Blender (y = 0 in glTF).

    tools/heavy.sh /opt/blenv/bin/python art/blender/seastacks.py all
    ... seastacks.py clay seastack_a | make shape seastack_a | make atlas | make bake seastack_a | make paint | look seastack_a | export
"""
import os, sys, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import rocks as R
from rocks import (Mass, box_poly, clip, split, pts_of, extent, centre, rot_axis, unit, exposure, break_block, inset, shatter, boulder, pn1, smooth01, say, noise_at, mix, C_,
                   sdf_many, load_field, P_)

U = 4.2                                    # relief is this much larger than on the road-side rock
BEDS = [(2.4, "hard"), (0.40, "soft"), (1.5, "hard"), (3.2, "hard"), (0.65, "soft"), (1.1, "hard"), (0.30, "soft"), (2.7, "hard"), (1.8, "hard"), (0.50, "soft")]


class Stack:
    """Towers cut by one set of bedding planes."""

    def __init__(self, seed, tilt=(7, -3), turn=18, warp=0.26):
        a, b = math.radians(tilt[0]), math.radians(tilt[1]); self.B = B = unit((math.sin(a), math.sin(b), math.cos(a) * math.cos(b)))
        self.M = Mass(seed, B, warp=(warp, 8.0, 0.05, 1.8), unit_scale=U, bin_size=0.9, far=1.0); self.rng = rng = self.M.rng; self.seed = seed
        x = unit(np.array([1.0, 0, 0]) - B[0] * B); self.x = rot_axis(B, math.radians(turn)) @ x; self.y = np.cross(B, self.x)
        self.planes = []; w = -9.0 - rng.uniform(0, 2); k = 0
        while w < 36:
            t, kind = BEDS[k % len(BEDS)]; t *= rng.uniform(0.85, 1.18); w += t; n = unit(B + rng.normal(0, 0.006, 3)); self.planes.append((n, w * (n @ B), k, kind)); k += 1

    def tower(self, at, rad, z1, sides=9, taper=(-2, 7), top=2, spin=0.0, z0=-5.5, lean=(0, 0), slope=0.30, jag=0.2):
        """Steep convex mass: flat spalled faces, a broken top."""
        rng = self.rng; rx, ry = rad; m = 1.7 * max(rad); F = box_poly((at[0] - m, at[1] - m, z0), (at[0] + m, at[1] + m, z1)); zm = 0.35 * z1
        for i in range(sides):
            a = 2 * math.pi * (i + rng.uniform(-0.28, 0.28)) / sides + spin; c, s = math.cos(a), math.sin(a); t = math.radians(rng.uniform(*taper)); f = rng.uniform(1 - jag, 1 + 0.3 * jag)
            n = unit((c / rx, s / ry, 0)); n = unit((*n[:2], math.tan(t) - n[0] * lean[0] - n[1] * lean[1])); F = clip(F, n, n @ (at[0] + c * rx * f + lean[0] * 0, at[1] + s * ry * f, zm), "face") or F
        for i in range(top):
            a = rng.uniform(0, 6.28); n = unit((math.cos(a) * slope * rng.uniform(0.3, 1.3), math.sin(a) * slope * rng.uniform(0.3, 1.3), 1)); F = clip(F, n, n @ (at[0], at[1], z1 - rng.uniform(0.0, 0.10) * z1), "face") or F
        return F

    def mass(self, F, joints=(6.2, 5.4), offset=0.32, drop=0.02, weather=0.22, hard=0.75, soft_in=(0.12, 0.45), lift=0.0):
        """Splits a tower into beds and blocks and adds it to the field."""
        rng = self.rng; blocks = []; info = []; rest = F
        for n, d, k, kind in self.planes:
            if rest is None:
                break
            A, rest = split(rest, n, d, "bed")
            if A is None:
                continue
            if kind == "soft":
                A = inset(A, rng.uniform(*soft_in))
                if A is not None:
                    blocks.append(A); info.append((k, kind))
                continue
            for q in shatter(A, [unit(self.x + rng.normal(0, 0.06, 3)), unit(self.y + rng.normal(0, 0.06, 3))], (joints[0] * rng.uniform(0.7, 1.4), joints[1] * rng.uniform(0.7, 1.4)), rng, 0.08, ("J1", "J2"), 0.6):
                blocks.append(q); info.append((k, kind))
        ex = exposure(blocks, 0.12); out = []
        for q, i, e in zip(blocks, info, ex):
            if i[1] == "hard":
                side = [f for f, v in zip(q, e) if v > 0.4 and f[2] == "face"]
                if side and rng.random() < drop and centre(q)[2] > 2.5:
                    continue
                if side and rng.random() < 0.65:                                                     # beds step in and out
                    q = inset(q, rng.uniform(0.05, 1.0) * offset, keep=("bed", "J1", "J2")) or q
            out.append((q, i))
        ex = exposure([q for q, _ in out], 0.12); axes = [self.x, self.y, self.B]
        for (q, (k, kind)), e in zip(out, ex):
            if max(e) < 0.3:
                self.M.add(q, gap={"*": -0.03}, bed=k, r=0.03, k1=0, k2=0); continue
            if kind == "soft":
                self.M.add(q, gap={"*": -0.02}, bed=k, typ=1, soft=1.0, r=0.06, k1=0.0, k2=0.0, hack=0.050, grain=0.0024); continue
            wea = weather * rng.uniform(0.5, 1.4); gape = {t: (rng.uniform(0.03, 0.10) if rng.random() < 0.32 else -0.008) for t in ("J1", "J2", "bed")}; gape["*"] = -0.006
            sw = rot_axis(rng.normal(size=3), rng.normal(0, 0.006)); tr = np.array([rng.normal(0, 0.03), rng.normal(0, 0.03), 0])
            for P, _ in break_block(q, e, axes, rng, hard * 0.8):
                v = pts_of(P); sz = float(np.cbrt(max((v.max(0) - v.min(0)).prod(), 1e-6))); sm = float(np.clip(sz / 2.4, 0.3, 1.2))
                if sz < 0.45:
                    continue
                self.M.add(P, gap=gape, move=(sw, tr), bed=k, typ=0, fresh=float(rng.random() < 0.18), r=(0.03 + 0.22 * wea) * sm, R1=(0.26 + 0.30 * wea) * sm, k1=0.42, c1=1.10 * sm, R2=0.10 * sm ** 0.5, k2=0.55, c2=0.36,
                           coarse=0.055 * rng.uniform(0.4, 1.2) * sm, hack=0.014 * rng.uniform(0.6, 1.2), plate=0.016 * rng.uniform(0.3, 1.3), lam=rng.uniform(0.002, 0.006), ledge=0.030 * rng.uniform(0.4, 1.5),
                           grain=rng.uniform(0.0016, 0.0026), crack=0.030 if rng.random() < 0.55 else 0.0, pit=0.045 * float(rng.random() < 0.4))

    def notch(self, at, z=(0.7, 1.5), size=(1.5, 2.3), depth=(0.35, 0.85), step=1.25, reach=16.0):
        """The sea eats into the foot: a ring of hollows on the outer wall."""
        rng = self.rng; S = self.M.field(); n = int(2 * math.pi * 6 / step); d = np.arange(reach, 0.4, -0.15)
        for i in range(n):
            a = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / n; u = np.array([math.cos(a), math.sin(a), 0]); zc = rng.uniform(*z); p = np.array([at[0], at[1], zc]) + d[:, None] * u
            f = sdf_many(p, S, 0)[0]; w = np.where(f < 0)[0]
            if len(w) == 0 or w[0] == 0:
                continue
            r = rng.uniform(*size); q = p[w[0]] + u * (r - rng.uniform(*depth)); self.M.scoop(q, r, squash=(1, 1, rng.uniform(1.35, 1.9)))

    def cave(self, at, ang, z, r, tall=0.55, deep=0.45):
        """A dark hole at sea level, driven in along direction ang."""
        a = math.radians(ang); self.M.scoop((at[0], at[1], z), r, squash=(1, 1, tall))
        for i in range(1, 4):
            self.M.scoop((at[0] - math.cos(a) * r * deep * i, at[1] - math.sin(a) * r * deep * i, z), r * (1 - 0.16 * i), squash=(1, 1, tall * (1 + 0.08 * i)))

    def rubble(self, spots, z=(-0.6, 0.3)):
        rng = self.rng
        for x, y, s in spots:
            boulder(self.M, (s, s * rng.uniform(0.6, 0.95), s * rng.uniform(0.45, 0.75)), (x, y, rng.uniform(*z)), rng, wea=0.5, breaks=1.0, r=0.10 * s ** 0.5, R1=0.22, c1=0.7, R2=0.08, c2=0.30, hack=0.012, coarse=0.03, plate=0.012, ledge=0.02,
                    crack=0.0, bed=int(rng.integers(0, 9)))


def ring(rng, at, rad, n, size, arc=(0, 360)):
    a = np.radians(rng.uniform(*arc, n)); r = rng.uniform(1.10, 1.45, n)
    return [(at[0] + math.cos(q) * rad[0] * f, at[1] + math.sin(q) * rad[1] * f, float(s)) for q, f, s in zip(a, r, rng.uniform(*size, n))]


def seastack_a():
    """The tall one: a sheer tower with a shoulder, a buttress and a needle beside it."""
    s = Stack(604); rng = s.rng
    s.mass(s.tower((-1.0, 0.0), (5.4, 4.6), 27.5, sides=8, taper=(-1, 6), lean=(-0.06, 0.02), top=3, slope=0.45)); s.mass(s.tower((3.4, 1.0), (4.2, 3.8), 17.5, sides=7, taper=(1, 9), spin=0.4, top=3, slope=0.6), offset=0.45)
    s.mass(s.tower((-4.6, -2.0), (3.3, 3.0), 10.5, sides=6, taper=(5, 17), spin=0.2, slope=0.9)); s.mass(s.tower((9.7, -1.4), (2.0, 1.7), 8.6, sides=6, taper=(3, 12), spin=0.9, slope=0.9), joints=(3.4, 3.0), weather=0.35)
    s.mass(s.tower((0.6, 0.3), (8.4, 6.6), 0.55, sides=11, taper=(10, 30), top=2, slope=0.06), offset=0.7, weather=0.6)
    s.rubble(ring(rng, (0, 0), (8.0, 6.6), 13, (1.0, 2.6))); s.notch((0.4, 0), reach=9.0); s.cave((1.9, -4.7), -80, 0.9, 2.1); return s.M, [s.x, s.y, s.B], None


def seastack_b():
    """The arch."""
    s = Stack(622, tilt=(-6, 4), turn=-14); rng = s.rng
    s.mass(s.tower((-6.6, 0.0), (6.8, 5.2), 19.5, sides=8, taper=(-1, 8), top=3, slope=0.5)); s.mass(s.tower((8.7, 0.4), (3.7, 4.1), 16.6, sides=7, taper=(0, 8), spin=0.3, lean=(-0.05, 0), slope=0.6))
    F = box_poly((-3.0, -3.5, 7.0), (8.5, 3.6, 15.6))                                                # the span
    for n, q in (((0.05, -1, 0.10), (2, -3.2, 11)), ((-0.06, 1, 0.12), (2, 3.2, 11)), ((0.16, 0.05, 1), (2, 0, 15.0)), ((-0.20, -0.1, 1), (6, 0, 14.6)), ((0.0, -0.75, 1), (2, -2.6, 14.4))):
        F = clip(F, unit(n), unit(n) @ np.asarray(q, float), "face")
    s.mass(F, joints=(4.6, 8.0), offset=0.25, drop=0.0, hard=0.4); s.mass(s.tower((-11.2, 1.2), (3.5, 3.2), 10.5, sides=6, taper=(4, 14), slope=0.9), offset=0.45)
    s.mass(s.tower((-6.5, 0.0), (8.8, 6.8), 0.35, sides=11, taper=(10, 30), top=2, slope=0.05), offset=0.7, weather=0.6); s.mass(s.tower((8.8, 0.3), (5.0, 5.2), 0.2, sides=9, taper=(10, 30), top=2, slope=0.05), offset=0.6, weather=0.6)
    s.M.scoop((2.75, 0.0, 3.0), 6.4, squash=(2.05, 0.12, 1.0)); s.M.scoop((3.25, 0.0, 6.0), 3.4, squash=(1.45, 0.14, 1.0)); s.M.scoop((2.3, 0.0, 4.4), 3.6, squash=(1.20, 0.13, 1.05)); s.M.scoop((2.5, 0.0, -1.0), 5.0, squash=(1.45, 0.12, 1.2))   # the opening
    s.rubble(ring(rng, (-5, 0), (8.6, 6.4), 10, (1.0, 2.6)) + ring(rng, (8.8, 0.3), (4.4, 4.6), 6, (0.9, 2.0)) + [(2.4, -1.2, 1.7), (3.6, 1.5, 1.3), (1.4, 2.2, 1.1)]); s.notch((-6.6, 0), reach=9.5); s.notch((8.6, 0.4), reach=6.0)
    s.cave((-8.0, -5.2), -92, 0.8, 2.1); return s.M, [s.x, s.y, s.B], None


def seastack_c():
    """The low one: a split block with skerries around it."""
    s = Stack(655, tilt=(10, 4), turn=32); rng = s.rng
    s.mass(s.tower((1.6, 0.0), (5.4, 4.5), 13.4, sides=7, taper=(0, 10), top=3, slope=0.6)); s.mass(s.tower((-5.6, 0.9), (3.4, 3.6), 9.0, sides=7, taper=(1, 12), top=3, slope=0.8), offset=0.45)
    s.mass(s.tower((-1.0, 0.4), (8.4, 6.2), 0.6, sides=11, taper=(12, 32), top=2, slope=0.06), offset=0.7, weather=0.6); s.mass(s.tower((9.3, -3.7), (2.2, 1.9), 3.0, sides=6, taper=(12, 28), top=2, slope=0.6), joints=(3.6, 3.6), weather=0.40)
    s.mass(s.tower((-9.0, -4.8), (1.9, 1.5), 1.9, sides=6, taper=(14, 30), top=2, slope=0.5), joints=(3.6, 3.6), weather=0.40); s.rubble(ring(rng, (-1, 0), (8.6, 6.4), 14, (0.9, 2.5))); s.notch((1.2, 0), reach=6.7); s.notch((-5.6, 0.9), reach=4.6)
    s.cave((-1.9, -3.9), -90, 1.0, 1.9, tall=0.5); return s.M, [s.x, s.y, s.B], None


STACK = dict(voxel=0.085, sculpt=((0.115, 0.08), (0.18, 0.22), (0.36, 0.70)), lods=(9000, 2000, 400), back=1e9, ground=-3.0, water=-0.7, reach=0.70, part=(0.35, 0.9, 2.0), charts=(300, 90, 28), unit=U, lichen=0.45, foot=0.0, min_part=300)
R.ASSETS.update({
    "seastack_a": dict(STACK, box=((-9.8, -8.8, -4.6), (12.4, 8.8, 29.5)), make=seastack_a),
    "seastack_b": dict(STACK, box=((-16.2, -8.8, -4.6), (14.6, 8.8, 21.5)), make=seastack_b),
    "seastack_c": dict(STACK, box=((-12.0, -8.8, -4.6), (12.4, 8.8, 15.4)), make=seastack_c)})

PAL = dict(body=[(178, 150, 112), (198, 174, 138), (170, 132, 90), (150, 128, 102), (186, 160, 124), (160, 122, 88)], shale=[(112, 94, 74), (128, 92, 64), (100, 90, 78)],
           fresh=(204, 176, 134), crust=(138, 122, 102), cavity=(84, 68, 50), iron=(150, 98, 58), rust=(122, 78, 48), streak=(92, 82, 70), dust=(178, 160, 128),
           lichen=[(168, 162, 128), (186, 146, 74), (112, 110, 90), (186, 132, 58)], soil=(146, 116, 82), ochre=(184, 132, 78))


def paint_stack(name):
    """Rock colours, then what the sea and the birds did to them."""
    c, occ, rough = R.paint_rock(name, PAL); z = np.load(P_(f"{name}_bake.npz")); H = z["H"].astype(float); N = z["Nw"]; cv = z["cv"]; ao = z["ao"]; fl = z["fl"]; S, _ = load_field(P_(f"{name}_field.npz")); sd = int(S.g[7]) % 9973
    ss = lambda x, a, b: smooth01(x, a, b).astype(np.float32); nz = lambda q, o, k: noise_at(H, np.asarray(q, float), sd + 700 + k, o).astype(np.float32)
    big = nz((5, 5, 3), 2, 1); mid = nz((1.1, 1.1, 0.7), 2, 2); fine = nz((0.22, 0.22, 0.18), 2, 3); run = nz((0.30, 0.30, 3.2), 2, 4); top = float(H[:, 2].max()); y = H[:, 2] + 0.75 * big + 0.35 * mid
    band = nz((60, 60, 1.6), 2, 5); c = c * (1 + 0.11 * band)[:, None]                                # strata read from far away
    # birds: white tops and ledges, streaks below them
    up = ss(N[:, 2] + 0.12 * mid, 0.45, 0.85) * ss(H[:, 2] + 2.0 * big, 0.30 * top, 0.62 * top) * ss(mid + 0.6 * fine + 0.35, -0.10, 0.45)
    drip = np.clip(fl[:, 1] * 2.2, 0, 1) * ss(run + 0.3 * fine, -0.12, 0.42) * ss(H[:, 2] + 2.0 * big, 0.30 * top, 0.70 * top)
    white = np.clip(0.80 * up + 0.52 * drip, 0, 0.86); c = mix(c, C_(214, 208, 192) * (1 + 0.05 * fine)[:, None], white); rough = rough + 0.03 * white
    # the tide: damp fringe, dark wet rock, barnacles, weed
    damp = 1 - ss(y, 2.0, 4.4); wet = 1 - ss(y, 1.15, 2.35); weed = 1 - ss(y, 0.05, 0.95)
    c = c * (1 - 0.26 * damp)[:, None]; c = mix(c, c * 0.40 + 0.28 * C_(78, 68, 52), 0.90 * wet); b1, b2, hid = R._wor_many(H / 0.075, sd + 720)
    barn = ss(0.36 - b1, 0.0, 0.10) * ss(mid + 0.5 * fine, -0.05, 0.40) * ss(y, 0.35, 0.85) * (1 - ss(y, 1.5, 2.2)); c = mix(c, C_(158, 150, 132), 0.55 * barn)
    c = mix(c, C_(52, 52, 36) * (1 + 0.25 * fine)[:, None], 0.80 * weed); c = mix(c, C_(76, 80, 40), 0.35 * weed * ss(fine + 0.5 * mid, 0.05, 0.45))
    rough = mix(mix(rough[:, None], np.full((1, 1), 0.52), 0.85 * wet), np.full((1, 1), 0.46), 0.8 * weed)[:, 0] + 0.05 * fine * wet
    return np.clip(c, 30 / 255, 240 / 255), occ, np.clip(rough, 0.36, 0.97).astype(np.float32)


R.ATLASES["stacks"] = dict(size=2048, items=["seastack_a", "seastack_b", "seastack_c"], paint=paint_stack, material="stacks", qb=82, qn=80, qo=80)


def views(name, far=False):
    lo, hi = (np.asarray(q, float) for q in R.ASSETS[name]["box"]); h = hi[2]; d = (3.2 if far else 1.75) * max(h, 0.62 * (hi[0] - lo[0])); eye = 7.0 if far else 4.0; c = 0.5 * (lo[0] + hi[0])
    return [((c + d * math.sin(math.radians(q)), -d * math.cos(math.radians(q)), eye), (c, 0, 0.43 * h), 38, q + az) for q, az in ((0, 58), (-35, -42), (90, 60), (180, 172))]


def sea_look(path, shots, res=(720, 640), samples=16, cols=2, extra=None):
    """Golden hour over water instead of straw."""
    import dk, bpy
    bpy.ops.mesh.primitive_plane_add(size=6000, location=(0, 0, 0)); p = bpy.context.object; dk.set_material(p, dk.material("sea", color=(0.018, 0.045, 0.060), rough=0.16)); R.look(path, shots, res=res, samples=samples, cols=cols, ground=False)


if __name__ == "__main__":
    import dk
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"; arg = sys.argv[2:]; names = R.ATLASES["stacks"]["items"]
    if cmd == "clay":
        n = arg[0]; R.stage_blocks(n); R.stage_clay(n, h=0.13); sea_look(P_(f"{n}_clay.png"), views(n)[:3], res=(520, 520), samples=6, cols=3)
    elif cmd == "make":                                            # make shape|bake <asset>, make atlas|paint
        if arg[0] == "shape":
            R.stage_blocks(arg[1]); R.stage_sculpt(arg[1]); R.stage_lods(arg[1]); R.stage_charts(arg[1])
        elif arg[0] == "atlas":
            R.stage_atlas("stacks")
        elif arg[0] == "bake":
            R.stage_bake("stacks", arg[1])
        elif arg[0] == "paint":
            R.stage_paint("stacks")
    elif cmd == "look":
        dk.reset(); i = int(arg[1]) if len(arg) > 1 else 0; R.load_lods([arg[0]], [i]); sea_look(P_(f"{arg[0]}_look{i}.png"), views(arg[0]))
    elif cmd == "export":
        R.export_all("seastacks", names, step=40)
    elif cmd == "check":                                           # the finished GLB, seen from the coast road and from close by
        for n in arg:
            obs = R.load_glb(os.path.join(dk.MODELS, "seastacks.glb")); obs[f"{n}_LOD0"].hide_render = False; sea_look(P_(f"{n}_glb.png"), views(n))
    elif cmd == "all":
        for n in names:
            R.stage_blocks(n); R.stage_sculpt(n); R.stage_lods(n); R.stage_charts(n)
        R.stage_atlas("stacks")
        for n in names:
            R.stage_bake("stacks", n)
        R.stage_paint("stacks"); R.export_all("seastacks", names)
