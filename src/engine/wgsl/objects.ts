/** Vertex and surface shaders of all models: placed instances, moving parts, skinned riders, birds. */
import { FRAME, MATHS } from './common.ts';
import { GBUFFER } from './gbuffer.ts';

export const INSTANCES = /* wgsl */`
struct Inst { pos: vec3f, scale: f32, q: vec4f, tint: u32, kind: u32, seed: f32, sway: f32 }
struct Dyn { m0: vec4f, m1: vec4f, m2: vec4f, p0: vec4f, p1: vec4f, p2: vec4f, tint: vec4f, extra: vec4f }   // rows of the matrix now and one frame ago
`;

export const WIND = /* wgsl */`
// slow gusts that travel over the land
fn gust(p: vec2f, t: f32) -> f32 { let q = p - frame.wind.xy * t * 7.0; return sat(vnoise(q / 23.0) * 0.75 + vnoise(q / 7.0 + 3.0) * 0.45 - 0.15); }
fn leafWind(p: vec3f, c: vec4f, seed: f32, scale: f32, t: f32) -> vec3f {
  let g = (0.35 + 0.9 * gust(p.xz, t)) * frame.wind.z; let ph = c.a * 6.2832 + seed * 17.0;
  let sway = c.g * c.g * g * scale * 0.16; let along = vec3f(frame.wind.x, 0.0, frame.wind.y);
  let slow = sin(t * 1.1 + ph * 0.2 + p.x * 0.05) * 0.55 + sin(t * 2.3 + ph * 0.5) * 0.3 + 0.6;
  let fl = c.r * g * 0.05; let f = vec3f(sin(t * 6.1 + ph * 3.0 + p.y), sin(t * 7.7 + ph * 5.0 + p.x), cos(t * 5.3 + ph * 4.0 + p.z));
  return along * sway * slow + f * fl;
}
`;

export const OBJECTS = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
${INSTANCES}
@group(1) @binding(0) var<uniform> view: View;
@group(1) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(2) var<storage, read> dyns: array<Dyn>;
@group(1) @binding(3) var<storage, read> joints: array<vec4f>;
struct Mat { color: vec4f, rough: f32, metal: f32, bump: f32, model: f32, emit: vec3f, tint: f32, cut: f32, rock: f32, noNormal: f32, flutter: f32 }
@group(2) @binding(0) var<uniform> mat: Mat;
@group(2) @binding(1) var tBase: texture_2d<f32>;
@group(2) @binding(2) var tNormal: texture_2d<f32>;
@group(2) @binding(3) var tOrm: texture_2d<f32>;
${GBUFFER}${WIND}
struct VI { @location(0) p: vec3f, @location(1) n: vec2f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f }
struct VO {
  @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) n: vec3f, @location(2) t: vec4f, @location(3) c: vec4f, @location(4) prev: vec4f,
  @location(5) wp: vec3f, @location(6) @interpolate(flat) tint: vec4f, @location(7) lp: vec3f,
}
struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
// casters between the sun and the near side of the shadow box are flattened onto it
fn caster(p: vec3f, uv: vec2f) -> SO { var c = view.viewProj * vec4f(p, 1.0); c.z = max(c.z, 0.0); return SO(c, uv); }

// people at the roadside: they hop, sway and wave their raised arms, wildest when a rider comes past
fn cheer(p0: vec3f, c: vec4f, o: Inst, t: f32) -> vec3f {
  let near = smoothstep(75.0, 14.0, distance(o.pos, frame.hero.xyz)); let mood = sat(0.30 + 0.35 * sin(t * 0.31 + o.seed * 19.0) + 0.65 * near); let beat = t * (5.2 + 2.6 * o.seed) + o.seed * 40.0;
  var p = p0; let a = (sin(beat + o.seed * 7.0) * 0.42 - 0.08) * mood; let b = (sin(beat * (0.8 + 0.4 * o.seed) + 1.9) * 0.42 - 0.08) * mood;
  if (c.r > 0.0) { let q = p.xy - vec2f(-0.19, 1.42); let k = a * c.r; p = vec3f(vec2f(-0.19, 1.42) + vec2f(q.x * cos(k) - q.y * sin(k), q.x * sin(k) + q.y * cos(k)), p.z); }
  if (c.g > 0.0) { let q = p.xy - vec2f(0.19, 1.42); let k = -b * c.g; p = vec3f(vec2f(0.19, 1.42) + vec2f(q.x * cos(k) - q.y * sin(k), q.x * sin(k) + q.y * cos(k)), p.z); }
  let hop = max(0.0, sin(beat)) * step(0.45, o.seed) * mood; p.y += hop * hop * 0.16; p.x += sin(beat * 0.5) * 0.035 * p.y * mood; p.z += (sin(beat * 0.37 + 2.0) * 0.02 + 0.05 * near) * p.y; return p;
}
fn placed(i: VI, id: u32, time: f32) -> vec3f {
  let o = insts[id & 0xfffffu]; if (mat.flutter < 0.0) { return o.pos + qrot(o.q, cheer(i.p, i.c, o, time) * o.scale); } var p = o.pos + qrot(o.q, i.p * o.scale);
  if (mat.model == 1.0) { p += leafWind(p, i.c, o.seed, o.scale, time); } else if (o.sway > 0.0) { p += leafWind(p, vec4f(0.0, i.c.g, 1.0, 0.0), o.seed, o.scale, time) * o.sway; }
  return p;
}
// how much of a leaf gives way because it hangs between the lens and the rider: whoever falls under a tree has to be seen. Only close by, and only around him
fn gives(p: vec3f) -> f32 {
  let to = frame.hero.xyz + vec3f(0.0, 0.8, 0.0) - frame.cam.xyz; let l = max(length(to), 0.1); let q = p - frame.cam.xyz; let t = dot(q, to) / l; let off = length(q - to * (t / l));
  return smoothstep(9.0, 6.5, l) * smoothstep(0.0, -0.45, t - l) * smoothstep(1.0, 0.6, off / (0.35 + 1.1 * max(t, 0.0) / l));
}
@vertex fn vs_inst(i: VI, @location(5) id: u32) -> VO {
  let o = insts[id & 0xfffffu]; let p = placed(i, id, frame.sun.w); let t = i.t.xyz * 2.0 - 1.0;
  let f = f32((id >> 20u) & 255u) / 255.0; let into = f32((id >> 28u) & 1u);           // cross-fade between detail levels
  var fade = select(f, -f - 0.001, into > 0.5); if (mat.model == 1.0 && f == 0.0 && into < 0.5) { fade = gives(p); }
  return VO(view.viewProj * vec4f(p, 1.0), i.uv, qrot(o.q, octDecode(i.n)), vec4f(qrot(o.q, t), i.t.w * 2.0 - 1.0), i.c, frame.prevViewProj * vec4f(placed(i, id, frame.sunE.w), 1.0), p,
    vec4f(unpackTint(o.tint), fade), i.p * o.scale + o.seed * 40.0);
}
@vertex fn vs_inst_s(i: VI, @location(5) id: u32) -> SO { return caster(placed(i, id, frame.sun.w), i.uv); }

fn row3(a: vec4f, b: vec4f, c: vec4f, p: vec4f) -> vec3f { return vec3f(dot(a, p), dot(b, p), dot(c, p)); }
@vertex fn vs_dyn(i: VI, @builtin(instance_index) id: u32) -> VO {
  let o = dyns[id]; var l = i.p; var lq = i.p;
  // people who are carried along wave like those at the roadside
  if (mat.flutter < 0.0) { let who = Inst(vec3f(o.m0.w, o.m1.w, o.m2.w), 1.0, vec4f(0.0, 0.0, 0.0, 1.0), 0u, 0u, o.extra.y, 0.0); l = cheer(i.p, i.c, who, frame.sun.w); lq = cheer(i.p, i.c, who, frame.sunE.w); }
  if (o.extra.x > 1.5) { l.x += ripple(i, frame.sun.w, o); lq.x += ripple(i, frame.sunE.w, o); } else if (o.extra.x > 0.0) { l.y += wing(i, frame.sun.w, o); lq.y += wing(i, frame.sunE.w, o); }
  let p = row3(o.m0, o.m1, o.m2, vec4f(l, 1.0)); let t = i.t.xyz * 2.0 - 1.0;
  return VO(view.viewProj * vec4f(p, 1.0), i.uv + o.extra.zw, row3(o.m0, o.m1, o.m2, vec4f(octDecode(i.n), 0.0)), vec4f(row3(o.m0, o.m1, o.m2, vec4f(t, 0.0)), i.t.w * 2.0 - 1.0), i.c,
    frame.prevViewProj * vec4f(row3(o.p0, o.p1, o.p2, vec4f(lq, 1.0)), 1.0), p, vec4f(o.tint.rgb, 0.0), i.p);
}
// cloth towed through the air
fn ripple(i: VI, t: f32, o: Dyn) -> f32 { return i.c.r * (sin(i.p.z * 1.1 + t * 9.0 + o.extra.y) * 0.34 + sin(i.p.z * 2.3 + t * 15.0) * 0.11 + sin(i.p.y * 2.0 + t * 6.0) * 0.06); }
fn wing(i: VI, t: f32, o: Dyn) -> f32 { return i.c.r * i.c.r * sin(t * 7.0 + o.extra.y) * 0.22 * smoothstep(0.2, 0.8, sin(t * 0.35 + o.extra.y * 3.0) * 0.5 + 0.5); }
@vertex fn vs_dyn_s(i: VI, @builtin(instance_index) id: u32) -> SO { let o = dyns[id]; return caster(row3(o.m0, o.m1, o.m2, vec4f(i.p, 1.0)), i.uv + o.extra.zw); }

struct Skin { a: vec4f, b: vec4f, c: vec4f }
fn skin(j: vec4u, w: vec4f, at: u32) -> Skin {
  var s = Skin(vec4f(0.0), vec4f(0.0), vec4f(0.0));
  for (var k = 0u; k < 4u; k++) { let q = at + j[k] * 3u; s.a += joints[q] * w[k]; s.b += joints[q + 1u] * w[k]; s.c += joints[q + 2u] * w[k]; }
  return s;
}
// loose cloth in the airstream: ripples run down the back of the shirt
fn flap(p: vec3f, n: vec3f, c: vec4f, o: Dyn, t: f32) -> vec3f {
  let a = c.r * c.r * o.extra.x * mat.flutter; if (a <= 0.0) { return p; }
  let q = p * 9.0; let w = sin(q.y * 1.7 - t * 21.0 + q.x * 1.1) * 0.55 + sin(q.y * 3.1 - t * 34.0 + q.x * 2.3 + 1.7) * 0.3 + sin(q.x * 2.9 + t * 17.0) * 0.25;
  return p + n * (w * 0.013 + 0.010) * a;
}
@vertex fn vs_skin(i: VI, @location(6) j: vec4u, @location(7) w: vec4f, @builtin(instance_index) id: u32) -> VO {
  let o = dyns[id]; let at = u32(o.extra.y); let half = u32(o.extra.z); let s = skin(j, w, at); let q = skin(j, w, at + half); let n0 = octDecode(i.n);
  let p = row3(s.a, s.b, s.c, vec4f(flap(i.p, n0, i.c, o, frame.sun.w), 1.0)); let pq = row3(q.a, q.b, q.c, vec4f(flap(i.p, n0, i.c, o, frame.sunE.w), 1.0)); let t = i.t.xyz * 2.0 - 1.0;
  return VO(view.viewProj * vec4f(p, 1.0), i.uv, row3(s.a, s.b, s.c, vec4f(n0, 0.0)), vec4f(row3(s.a, s.b, s.c, vec4f(t, 0.0)), i.t.w * 2.0 - 1.0), i.c, frame.prevViewProj * vec4f(pq, 1.0), p, vec4f(o.tint.rgb, 0.0), i.p);
}
@vertex fn vs_skin_s(i: VI, @location(6) j: vec4u, @location(7) w: vec4f, @builtin(instance_index) id: u32) -> SO {
  let o = dyns[id]; let s = skin(j, w, u32(o.extra.y)); return caster(row3(s.a, s.b, s.c, vec4f(flap(i.p, octDecode(i.n), i.c, o, frame.sun.w), 1.0)), i.uv);
}

override CUT = false; override ROCK = false;
fn fadeOut(f: f32, frag: vec4f) -> bool { let n = ign(frag.xy, frame.lens.z); return select((n < f), (n >= -f - 0.001), (f < 0.0)); }
@fragment fn fs(i: VO, @builtin(front_facing) front: bool) -> GOut {
  let base = textureSampleBias(tBase, sAniso, i.uv, frame.wind.w); let orm = textureSampleBias(tOrm, sAniso, i.uv, frame.wind.w).rgb; let nt = textureSampleBias(tNormal, sAniso, i.uv, frame.wind.w).xy;
  let size = vec2f(textureDimensions(tBase)); let dx = dpdx(i.uv * size); let dy = dpdy(i.uv * size); let mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) + 1e-8) + frame.wind.w);
  let lpx = dpdx(i.lp); let lpy = dpdy(i.lp);
  var here = 1.0; if (CUT) { here = cutAlpha(base.a, mip, i.pos.xy, 0.22); if (here <= 0.0) { discard; } }
  if (i.tint.a != 0.0 && fadeOut(i.tint.a, i.pos)) { discard; }
  var col = base.rgb * mat.color.rgb; col *= mix(vec3f(1.0), i.tint.rgb, mat.tint * select(base.a, 1.0, CUT));
  if (mat.tint == 0.0 && (CUT || ROCK)) { col *= i.tint.rgb; }
  let xy = (nt * 2.0 - 1.0) * mat.bump; var n = normalize(i.n); let side = select(-1.0, 1.0, front); let foliage = mat.model == 1.0;
  if (!foliage) { n *= side; }                                       // leaves keep the soft normals of the crown on both sides
  let t = normalize(i.t.xyz - n * dot(n, i.t.xyz)); let b = cross(n, t) * i.t.w;
  let tn = tangentNormal(xy); if (mat.noNormal < 0.5) { n = normalize(t * tn.x + b * tn.y + n * tn.z); }
  var rough = clamp(orm.g * mat.rough, 0.045, 1.0); var ao = orm.r * mix(1.0, i.c.b, select(0.0, 1.0, foliage || mat.model == 2.0 || mat.model == 3.0 || mat.emit.z > 0.5));
  if (ROCK) {                                                        // grain below the resolution of the bake
    let w = pow(abs(n), vec3f(4.0)); let k = 2.6; let near = 1.0 - smoothstep(10.0, 45.0, distance(i.wp, frame.cam.xyz));
    let g = (vnoise(i.lp.zy * 38.0) * w.x + vnoise(i.lp.xz * 38.0) * w.y + vnoise(i.lp.xy * 38.0) * w.z) / (w.x + w.y + w.z);
    let g2 = (vnoise(i.lp.zy * 9.0) * w.x + vnoise(i.lp.xz * 9.0) * w.y + vnoise(i.lp.xy * 9.0) * w.z) / (w.x + w.y + w.z);
    col *= 1.0 + near * ((g - 0.5) * 0.30 + (g2 - 0.5) * 0.22); let r1 = cross(lpy, n); let r2 = cross(n, lpx); let det = dot(lpx, r1); let h = g * 0.010 * near * (1.0 - smoothstep(0.06, 0.2, 38.0 * max(length(lpx), length(lpy))));       // a grain finer than two pixels would only turn them black and white by chance
    n = normalize(n * abs(det) - sign(det) * (dpdx(h) * r1 + dpdy(h) * r2) * k);
  }
  let trans = select(0.0, orm.b, foliage); let metal = select(orm.b * mat.metal, 0.0, foliage);
  let glow = mat.emit.x * mix(1.0, frame.night.x, mat.emit.y); return covered(gOut(col, ao, n, rough, vec4f(metal, trans, mat.model, glow), i.pos, i.prev), here);
}
@fragment fn fs_s(i: SO) { if (textureSample(tBase, sAniso, i.uv).a < 0.42) { discard; } }
`;

export const CULL = /* wgsl */`${INSTANCES}
struct Kind { sphere: vec4f, lod: vec4f, n: u32, flags: u32, shadow: f32, pad: f32 }   // lod: distances where levels 0, 1, 2 end, and where the object vanishes
struct Cull { planes: array<vec4f, 6>, cascades: array<mat4x4f, 4>, eye: vec4f, reach: vec4f, opts: vec4f }   // eye.w = distance scale; reach = 1 where a cascade is drawn this frame; opts.x = share of small things, opts.y = 1 where already the second shadow box takes the next coarser level
@group(0) @binding(0) var<uniform> cull: Cull;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(0) @binding(2) var<storage, read> kinds: array<Kind>;
@group(0) @binding(3) var<storage, read> base: array<u32>;               // start of each list: kind * 20 + view * 4 + lod
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> list: array<u32>;
@group(0) @binding(6) var<storage, read> clear: array<u32>;             // one bit for each thing: 0 = a hill stands before it (sight.ts). Only the camera asks, a shadow can fall over a hill
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn push(slot: u32, v: u32) { let n = atomicAdd(&counts[slot], 1u); list[base[slot] + n] = v; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&insts)) { return; }
  let o = insts[i]; let k = kinds[o.kind]; if ((k.flags & 2u) != 0u && o.seed > cull.opts.x) { return; } let c = o.pos + qrot(o.q, k.sphere.xyz * o.scale); let r = k.sphere.w * o.scale; let slot = o.kind * 20u;
  let d = max(distance(c, cull.eye.xyz) - r * 0.5, 0.0) / (cull.eye.w * o.scale); if (d > k.lod.w) { return; }
  var l = 0u; if (d > k.lod.x) { l = 1u; } if (d > k.lod.y) { l = 2u; } if (d > k.lod.z) { l = 3u; } l = min(l, k.n - 1u);
  var seen = ((clear[i >> 5u] >> (i & 31u)) & 1u) == 1u; for (var p = 0u; p < 6u; p++) { if (dot(cull.planes[p].xyz, c) + cull.planes[p].w < -r) { seen = false; } }
  if (seen) {
    // fade between levels over the last tenth of each range
    let end = select(k.lod.w, k.lod[l], l + 1u < k.n); let f = clamp((d / end - 0.9) * 10.0, 0.0, 1.0); let q = u32(f * 255.0) << 20u;
    if (f < 1.0) { push(slot + l, i | q); }
    if (f > 0.0 && l + 1u < k.n) { push(slot + l + 1u, i | q | (1u << 28u)); }
  }
  if ((k.flags & 1u) == 0u) { return; }
  for (var s = 0u; s < 4u; s++) {
    if (cull.reach[s] == 0.0) { continue; }
    let q = cull.cascades[s] * vec4f(c, 1.0); let m = r * k.shadow * vec2f(length(vec3f(cull.cascades[s][0].x, cull.cascades[s][1].x, cull.cascades[s][2].x)), length(vec3f(cull.cascades[s][0].y, cull.cascades[s][1].y, cull.cascades[s][2].y)));
    if (any(abs(q.xy) > 1.0 + m) || q.z > 1.05) { continue; }
    // whatever stands behind the place in question, seen from the sun, throws its shadow away from it. The second box keeps it in the full way: lamps use the same list
    let box = cull.cascades[s]; let round = 1.0 / length(vec3f(box[0].x, box[1].x, box[2].x)); if ((s != 1u || cull.opts.y > 0.0) && q.z > 0.5 + (round + r + 2.0) * length(vec3f(box[0].z, box[1].z, box[2].z))) { continue; }
    push(slot + 4u + s * 4u + min(l + select(0u, 1u, s + u32(cull.opts.y) > 1u), k.n - 1u), i);
  }
}`;

export const ARGS = /* wgsl */`
struct Draw { count: u32, first: u32, base: i32, slot: u32 }
@group(0) @binding(0) var<storage, read> draws: array<Draw>;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&draws)) { return; } let d = draws[i]; let o = i * 5u;
  args[o] = d.count; args[o + 1u] = counts[d.slot]; args[o + 2u] = d.first; args[o + 3u] = bitcast<u32>(d.base); args[o + 4u] = 0u;
}`;
