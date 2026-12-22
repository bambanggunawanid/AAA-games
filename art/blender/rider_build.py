"""Blender side of the riders: armature, skinned meshes from arrays, tinted previews, test poses."""
from __future__ import annotations
import math, os
import numpy as np
import bpy
from mathutils import Matrix, Vector
import dk
import rider_lib as R
from rider_lib import log

# the player's default colours (src/ui/palette.ts), used in previews only
LOOK = {"shirt": 0xeee4d0, "pants": 0x4c6084, "helmet": 0x2a2928, "shoes": 0x8b5c37, "skin": 0xd5a580, "hair": 0x3f2d22}


def armature(rig: R.Rig, name="rig"):
    """The skeleton in its rest pose; bone axes as in the MPFB game-engine rig."""
    a = bpy.data.armatures.new(name); o = bpy.data.objects.new(name, a); dk.link(o); dk.select([o]); bpy.ops.object.mode_set(mode="EDIT")
    for i, n in enumerate(rig.names):
        b = a.edit_bones.new(n); b.head = (0, 0, 0); b.tail = (0, max(float(rig.length[i]), 0.01), 0); b.matrix = Matrix(rig.M[i].tolist()); b.use_deform = True
        if rig.parent[i] >= 0:
            b.parent = a.edit_bones[rig.names[rig.parent[i]]]
    bpy.ops.object.mode_set(mode="OBJECT"); a.display_type = "STICK"; o.show_in_front = True; return o


def skinned(name, parts, names, mats, arm=None):
    """parts: dicts with v, n, W (nv,nb), f (T,3), uv (T,3,2), mat, optional wind and ao per vertex. One mesh, one material slot per material."""
    order = [m for m in mats if any(p["mat"] == m for p in parts)]; V = np.vstack([p["v"] for p in parts]); off = np.cumsum([0] + [len(p["v"]) for p in parts])
    F = np.vstack([p["f"] + o for p, o in zip(parts, off)]); UV = np.vstack([p["uv"] for p in parts]); MI = np.concatenate([np.full(len(p["f"]), order.index(p["mat"])) for p in parts])
    bad = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2]); bad |= np.linalg.norm(R.face_normals(V, F), axis=1) < 1e-10; F, UV, MI = F[~bad], UV[~bad], MI[~bad]
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist()); me.update(); uvl = me.uv_layers.new(name="UVMap"); uvl.data.foreach_set("uv", UV.reshape(-1).astype(np.float32))
    for m in order:
        me.materials.append(mats[m])
    me.polygons.foreach_set("material_index", MI.astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    N = np.vstack([p["n"] for p in parts]); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); me.normals_split_custom_set_from_vertices(N.tolist())
    col = np.zeros((len(V), 4), np.float32); col[:, 3] = 1; col[:, 0] = np.concatenate([p.get("wind", np.zeros(len(p["v"]))) for p in parts]); col[:, 2] = np.concatenate([p.get("ao", np.ones(len(p["v"]))) for p in parts]); dk.set_colors_from_vertex(me, col)
    o = bpy.data.objects.new(name, me); dk.link(o); W = R.limit_influences(np.vstack([p["W"] for p in parts]), 4)
    for j, n in enumerate(names):
        i = np.nonzero(W[:, j])[0]
        if len(i) or arm is not None:
            g = o.vertex_groups.new(name=n)
            for a, w in zip(i.tolist(), W[i, j].tolist()):
                g.add([a], w, "REPLACE")
    if arm is not None:
        o.parent = arm; m = o.modifiers.new("rig", "ARMATURE"); m.object = arm
    return o


def set_ao(obj, ao):
    me = obj.data; a = me.color_attributes["Color"]; c = np.zeros(len(me.vertices) * 4, np.float32); a.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 2] = ao; a.data.foreach_set("color", c.reshape(-1))


def preview_tints(look=None):
    """Multiply the player's colours into the base colours the way the engine does. Only for renders: never export after this."""
    look = {**LOOK, **(look or {})}
    for im in bpy.data.images:                                                 # alpha is a mask here: Blender must not drop the colour under it
        if im.colorspace_settings.name == "sRGB" and im.source == "FILE":
            im.alpha_mode = "CHANNEL_PACKED"
    for m in bpy.data.materials:
        key = next((k for k in look if k in m.name.lower()), None)
        if key is None or not m.get("dk_tint") or m.node_tree.nodes.get("pv_mix"):
            continue
        nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); s = b.inputs["Base Color"]
        if not s.links:
            continue
        src = s.links[0].from_node; c = look[key]; lin = [float(dk.to_linear(((c >> k) & 255) / 255)) for k in (16, 8, 0)]
        mx = nt.nodes.new("ShaderNodeMix"); mx.name = "pv_mix"; mx.data_type = "RGBA"; mx.inputs["A"].default_value = (1, 1, 1, 1); mx.inputs["B"].default_value = (*lin, 1)
        if src.type == "TEX_IMAGE" and not any(n.type == "MATH" and n.operation == "ROUND" for n in nt.nodes):
            nt.links.new(src.outputs["Alpha"], mx.inputs["Factor"])
        else:
            mx.inputs["Factor"].default_value = 1.0
        ml = nt.nodes.new("ShaderNodeMix"); ml.data_type = "RGBA"; ml.blend_type = "MULTIPLY"; ml.inputs["Factor"].default_value = 1.0
        nt.links.new(src.outputs["Color"], ml.inputs["A"]); nt.links.new(mx.outputs["Result"], ml.inputs["B"]); nt.links.new(ml.outputs["Result"], s)
        if m.get("dk_shader") == "skin":                                       # what the engine's skin model adds: soft red light under the surface
            b.inputs["Subsurface Weight"].default_value = 0.18; b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18); b.inputs["Subsurface Scale"].default_value = 0.008


def decimate(part, target, names, keep_border=True):
    """Edge-collapse copy of a part (dict v, n, W, f, uv, ...) with about `target` triangles; uv, weights and extra per-vertex fields follow."""
    if len(part["f"]) <= target:
        return part
    extra = [k for k in ("under", "ao", "wind") if k in part]; me = bpy.data.meshes.new("dec"); me.from_pydata(part["v"].tolist(), [], part["f"].tolist()); me.update(); me.uv_layers.new(name="UVMap").data.foreach_set("uv", part["uv"].reshape(-1).astype(np.float32)); me.polygons.foreach_set("use_smooth", np.ones(len(part["f"]), bool)); o = bpy.data.objects.new("dec", me); dk.link(o)
    used = np.where(part["W"].sum(0) > 1e-6)[0]
    for j in used:
        g = o.vertex_groups.new(name=names[j]); i = np.nonzero(part["W"][:, j])[0]
        for a, w in zip(i.tolist(), part["W"][i, j].tolist()):
            g.add([a], w, "REPLACE")
    for k in extra:
        g = o.vertex_groups.new(name="x_" + k); [g.add([a], w, "REPLACE") for a, w in enumerate(np.clip(part[k], 0, 1).tolist())]
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = target / len(part["f"]); m.use_collapse_triangulate = True; dk.apply_mods(o); me = o.data; nv, nf = len(me.vertices), len(me.polygons)
    v = np.zeros(nv * 3, np.float32); me.vertices.foreach_get("co", v); f = np.zeros(nf * 3, np.int32); me.polygons.foreach_get("vertices", f); uv = np.zeros(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); W = np.zeros((nv, len(names))); ex = {k: np.zeros(nv) for k in extra}; gi = {g.index: g.name for g in o.vertex_groups}
    for q in me.vertices:
        for g in q.groups:
            n = gi[g.group]
            if n.startswith("x_"): ex[n[2:]][q.index] = g.weight
            else: W[q.index, names.index(n)] = g.weight
    v = v.reshape(-1, 3).astype(float); f = f.reshape(-1, 3); bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    from scipy.spatial import cKDTree
    n = part["n"][cKDTree(part["v"]).query(v)[1]]; g = R.vertex_normals(v, f); g = np.where(((g * n).sum(1) < 0)[:, None], n, g)
    out = dict(part); [out.pop(k, None) for k in ("st", "pid", "ref")]; out.update(v=v, f=f, uv=uv.reshape(-1, 3, 2).astype(float), W=W / np.maximum(W.sum(1, keepdims=True), 1e-9), n=g, **ex); return out


def pose(arm, rig: R.Rig, turns, move=None):
    """Poses the armature. turns: {bone: [(axis, degrees), ...]} about world axes in the rest pose, as in R.Rig.fk."""
    P = {}
    for b, seq in turns.items():
        m = np.eye(3)
        for ax, a in seq:
            m = R.rot(ax, a) @ m
        P[b] = m
    G = rig.fk(P, move)
    for i, n in enumerate(rig.names):
        arm.pose.bones[n].matrix = Matrix((G[i] @ rig.M[i]).tolist()); bpy.context.view_layer.update()
    return G
