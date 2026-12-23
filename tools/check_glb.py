#!/usr/bin/env python3
"""Lists what is inside a GLB and flags anything that breaks docs/CONTRACTS.md.

    python3 tools/check_glb.py public/assets/models/*.glb
"""
import io, json, struct, sys, os

try:
    from PIL import Image
except ImportError:
    Image = None

SHADERS = {"standard", "foliage", "glass", "paint", "skin", "cloth", "rock", "glow", "crowd"}


def read(path):
    b = open(path, "rb").read()
    assert b[:4] == b"glTF", "not a GLB"
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20:20 + n])
    p = 20 + n
    blob = b[p + 8:p + 8 + struct.unpack("<I", b[p:p + 4])[0]] if p < len(b) else b""
    return g, blob, len(b)


def check(path):
    g, blob, size = read(path)
    bad, warn = [], []
    acc = g.get("accessors", [])
    print(f"\n== {os.path.basename(path)}  {size / 1e6:.2f} MB")
    ext = set(g.get("extensionsRequired", []))
    if ext - {"EXT_texture_webp"}:
        bad.append(f"needs extensions the loader lacks: {ext - {'EXT_texture_webp'}}")
    for n in g.get("nodes", []):
        if "mesh" not in n:
            continue
        m = g["meshes"][n["mesh"]]
        t = v = 0; attrs = set(); mats = []
        for pr in m["primitives"]:
            c = acc[pr["indices"]]["count"] if "indices" in pr else acc[pr["attributes"]["POSITION"]]["count"]
            t += c // 3; v += acc[pr["attributes"]["POSITION"]]["count"]; attrs |= set(pr["attributes"])
            mats.append(g["materials"][pr["material"]]["name"] if "material" in pr else None)
            if pr.get("mode", 4) != 4:
                bad.append(f"{n['name']}: primitive mode {pr['mode']}")
            if "material" not in pr:
                bad.append(f"{n['name']}: primitive without a material")
        lo = acc[m["primitives"][0]["attributes"]["POSITION"]]["min"]; hi = acc[m["primitives"][0]["attributes"]["POSITION"]]["max"]
        for pr in m["primitives"][1:]:
            a = acc[pr["attributes"]["POSITION"]]
            lo = [min(x, y) for x, y in zip(lo, a["min"])]; hi = [max(x, y) for x, y in zip(hi, a["max"])]
        dim = "x".join(f"{b - a:.2f}" for a, b in zip(lo, hi))
        print(f"  {n.get('name', '?'):28s} {t:7d} tris {v:7d} verts  {dim:20s} mats={mats} {'skinned' if 'skin' in n else ''}"
              f"{' COLOR' if 'COLOR_0' in attrs else ''}")
        for need in ("NORMAL", "TEXCOORD_0"):
            if need not in attrs:
                bad.append(f"{n['name']}: no {need}")
        if "TANGENT" not in attrs and any("normalTexture" in g["materials"][p["material"]] for p in m["primitives"] if "material" in p):
            bad.append(f"{n['name']}: normal-mapped but no TANGENT")
        if any(k in n for k in ("rotation", "scale")) and "skin" not in n:
            r, s = n.get("rotation", [0, 0, 0, 1]), n.get("scale", [1, 1, 1])
            if abs(abs(r[3]) - 1) > 1e-3 or max(abs(x - 1) for x in s) > 1e-3:
                warn.append(f"{n['name']}: node has rotation/scale (fine for wheels and other pivots, not for plain LOD meshes)")
    for i, im in enumerate(g.get("images", [])):
        bv = g["bufferViews"][im["bufferView"]]; o = bv.get("byteOffset", 0); d = blob[o:o + bv["byteLength"]]
        dim = ""
        if Image:
            w, h = Image.open(io.BytesIO(d)).size; dim = f"{w}x{h}"
            if max(w, h) > 2048:
                bad.append(f"image {im.get('name')}: {dim} is over 2048")
        print(f"    image {im.get('name', i)!s:34s} {im['mimeType']:11s} {dim:10s} {len(d) / 1024:7.0f} KB")
    for m in g.get("materials", []):
        x = m.get("extras", {}); sh = x.get("dk_shader")
        if sh not in SHADERS:
            bad.append(f"material {m['name']}: dk_shader={sh!r}")
        print(f"    material {m['name']:24s} shader={sh} tint={x.get('dk_tint', 0)} alpha={m.get('alphaMode', 'OPAQUE')} "
              f"twoSided={m.get('doubleSided', False)}")
    for s in g.get("skins", []):
        print(f"    skin joints={len(s['joints'])}")
        if len(s["joints"]) > 64:
            bad.append(f"skin has {len(s['joints'])} joints, limit 64")
    if g.get("animations"):
        print("    animations:", ", ".join(a["name"] for a in g["animations"]))
    for w in warn:
        print("  note:", w)
    for b in bad:
        print("  PROBLEM:", b)
    return not bad


if __name__ == "__main__":
    ok = [check(p) for p in sys.argv[1:]]
    print("\nOK" if all(ok) else "\nPROBLEMS FOUND")
    sys.exit(0 if all(ok) else 1)
