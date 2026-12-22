"""Stages for every vehicle:  python art/blender/vehicles_make.py wagon mesh ao tex glb blend

  mesh   build LOD0..2 and the wheel, store them in $DK_WORK/<name>.pkl
  ao     occlusion bakes            tex  paint the sheets (add 'half' for a quick 1024 pass)
  glb    write public/assets/models/<name>.glb
  view   renders: wb | cy, view set all | zoom | rear | game | lods, back = against the sun, tint1..n, lod1 / lod2, zebra, wire
  sheet  contact sheet of the textures          load  read the finished GLB back in and render that
  blend  editable source with textures, art/blend/<name>.blend
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vehicles_tex import *
import importlib, pickle


def store(name, d=None):
    p = f"{WORK}/{name}.pkl"
    if d is None:
        return pickle.load(open(p, "rb"))
    pickle.dump(d, open(p, "wb"))


def atlases(d):
    cars = [d["lods"][0], d["wheel"]]; more = [c for c in d["lods"][1:]]
    return {s: Atlas(s, cars + more, swpx=40 if s == "trim" else 28) for s in ("paint", "trim", "glass")}


def mirrored(car):
    c = Car(car.q); c.parts = [NS(**{**p.__dict__, "geo": p.geo.mirror()}) for p in car.parts]; return c


def texture_sheet(name, files):
    """All maps of one vehicle side by side: colour, tint mask, occlusion / roughness / metal, normals."""
    n = 640; rows = []
    for s, t in files.items():
        im = Image.open(t["base"]).convert("RGBA"); r = [im.convert("RGB"), im.getchannel("A").convert("RGB")]
        r += [Image.open(t[k]).convert("RGB") for k in ("orm", "normal") if t.get(k)]; rows.append([x.resize((n, n), Image.LANCZOS) for x in r])
    sh = Image.new("RGB", (n * 4, n * len(rows)), (40, 40, 44))
    for j, r in enumerate(rows):
        for i, x in enumerate(r):
            sh.paste(x, (i * n, j * n))
    p = f"{WORK}/{name}_textures.png"; sh.save(p); log("sheet", p)


def load_back(name, v):
    """What a loader sees: import the GLB, show it from the front left with named empties for the wheel pivots."""
    reset(); bpy.ops.import_scene.gltf(filepath=f"{MODELS}/{name}.glb"); lines = []
    for o in sorted(bpy.data.objects, key=lambda o: o.name):
        if o.type != "MESH":
            continue
        lo, hi = bounds(o) if "bounds" in globals() else (np.min([o.matrix_world @ Vector(c) for c in o.bound_box], 0), np.max([o.matrix_world @ Vector(c) for c in o.bound_box], 0))
        lines.append(f"{o.name}: at {np.round(np.array(o.matrix_world.translation), 3).tolist()} from {np.round(lo, 2).tolist()} to {np.round(hi, 2).tolist()} materials {[m.name for m in o.data.materials]}"); o.hide_render = o.hide_viewport = "_LOD" in o.name and not o.name.endswith("_LOD0")
    log("\n   ".join(["GLB read back (Blender axes, front = -y)"] + lines)); golden_hour(sun_azimuth=35)
    shot(f"{WORK}/{name}_loaded.png", [((0, 0, .8), 7.0, 35, 5, 50), ((0, 0, .8), 7.0, 145, 8, 50)], (960, 540), 2, "cy", 12)


def main(mod, a):
    v = importlib.import_module(mod); name = v.NAME; folder = f"{WORK}/tex_{name}"; t = time.time(); has = lambda k: k in a; W = 1024 if has("half") else 2048
    painters = {**TRIM, **GLASS, "paint": p_paint, "wood": p_wood, **getattr(v, "PAINTERS", {})}
    if has("mesh"):
        reset(); d = dict(lods=[v.build(q) for q in (LOD0, LOD1, LOD2)], wheel=v.wheel(LOD0)); store(name, d); log("built", round(time.time() - t, 1), "s")
        for i, c in enumerate(d["lods"]):
            log(f"LOD{i}", sum(c.tris().values()), c.tris())
        ch = d["lods"][0].tris("chart"); log("wheel", sum(d["wheel"].tris().values()), "| LOD0:", " ".join(f"{k}:{n}" for k, n in sorted(ch.items(), key=lambda e: -e[1])[:40]))
    if has("load"):
        return load_back(name, v)
    if not any(has(k) for k in ("ao", "tex", "glb", "view", "blend", "sheet")):
        return
    d = store(name); at = atlases(d); files = {s: dict(base=f"{folder}/{name}_{s}_base.webp", orm=f"{folder}/{name}_{s}_orm.jpg", normal=f"{folder}/{name}_{s}_normal.jpg" if s == "trim" else None) for s in at}; files["glass"]["orm"] = None
    if has("ao"):
        r = {s: bake_ao(d["lods"][0], (d["wheel"], v.wheels_at()), at[s], 1024, 16) for s in ("paint", "trim")}; np.savez_compressed(f"{WORK}/ao_{name}.npz", **r); log("ao", round(time.time() - t, 1), "s")
    if has("tex"):
        n = Noise(); p = f"{WORK}/ao_{name}.npz"; ao = np.load(p) if os.path.exists(p) else {}
        for s in ("paint", "trim", "glass"):
            if any(has(k) for k in ("only_paint", "only_trim", "only_glass")) and not has("only_" + s):
                continue
            w = W if s != "glass" else 1024; m = paint_sheet(at[s], [d["lods"][0], d["wheel"]], w, v.CFG, painters, n, ao[s] if s in ao else None, d["lods"][1:]); save_sheet(m, folder, f"{name}_{s}", s == "trim", w == 2048, getattr(v, "QUALITY", (84, 88, 86))); log(s, round(time.time() - t, 1), "s")
    lev = lambda i: assemble(d["lods"][i], at); wl, wr = (assemble(c, at) for c in (d["wheel"], mirrored(d["wheel"])))
    if has("glb"):
        write_glb(f"{MODELS}/{name}.glb", name, {f"{name}_LOD{i}": lev(i) for i in range(3)}, (wl, wr, v.wheels_at()), files)
    if has("sheet"):
        texture_sheet(name, files)
    if has("view"):
        reset(); i = 1 if has("lod1") else 2 if has("lod2") else 0; k = ([int(x[4:]) for x in a if x.startswith("tint")] or [0])[0]
        if has("plain"):
            col = {**importlib.import_module("vehicles_wagon").COL, **v.COL}; o = car_object(d["lods"][i], name, col); w1, w2 = car_object(d["wheel"], "wl", col), car_object(mirrored(d["wheel"]), "wr", col)
        else:
            m = view_mats(name, files, v.TINTS[k]); o = geo_object(name, lev(i), m); w1, w2 = geo_object("wl", wl, m), geo_object("wr", wr, m)
        for nm, p in v.wheels_at().items():
            q = link(bpy.data.objects.new(nm, (w1 if p[0] > 0 else w2).data)); q.location = p
        w1.hide_render = w2.hide_render = True
        if has("wire"):
            wire_of(o)
        if has("zebra"):
            zebra_world(); mm = material("mirror", color=(.9, .9, .9), rough=.02, metal=1); set_material(o, mm); o.data.polygons.foreach_set("material_index", np.zeros(len(o.data.polygons), np.int32))
        else:
            golden_hour(sun_azimuth=(215 if has("back") else 35))
        vs = {**v.VIEWS, "lods": [((0, 0, .8), 16, 22, 2, 80), ((0, 0, .8), 16, 60, 3, 80)], "game": [((.6, -.6, .72), 4.6, 28, 7, 28), ((.7, -.4, .72), 3.1, 52, 10, 24), ((.8, .1, .75), 2.6, 84, 11, 24), ((.7, .6, .75), 3.4, 126, 9, 26)]}
        sets = [k for k in vs if has(k)] or ["all"]; eng = "wb" if has("wb") else "cy"; res = (1280, 720) if has("big") else (960, 540)
        for k in sets:
            shot(f"{WORK}/{name}_{k}{'_back' if has('back') else ''}{f'_lod{i}' if i else ''}{'_zebra' if has('zebra') else ''}.png", vs[k], res, 2, eng, 12)
    if has("blend"):
        reset(); m = export_mats(name, files)
        for i in range(3):
            o = geo_object(f"{name}_LOD{i}", lev(i), m); o.hide_viewport = o.hide_render = i > 0
        w1, w2 = geo_object("wheel_left", wl, m), geo_object("wheel_right", wr, m)
        for nm, p in v.wheels_at().items():
            q = link(bpy.data.objects.new(nm, (w1 if p[0] > 0 else w2).data)); q.location = p
        for w in (w1, w2):
            bpy.data.objects.remove(w)
        golden_hour(); camera_to((0, 0, .8), 7.5, 35, 6, 50); save_blend(f"{name}.blend")


if __name__ == "__main__":
    main("vehicles_" + sys.argv[1], sys.argv[2:])
