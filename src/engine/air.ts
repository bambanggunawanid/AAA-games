/** What floats in the air around the camera: motes and pollen against the sun, down and straw over the fields, oak leaves that fall under the trees and lie on
 *  the road, spray where the sea breaks on the rocks; at night fireflies over the grass and moths around the lamps.
 *  Nothing is computed on the CPU: every piece is a number, its place follows from a hash of the number, the time and the land below, in a box that repeats
 *  around the camera. `Quality.air` says how many. The kind of a piece is in the upper half of its number (the first instance of a draw). */
import { U, bind, buffer, layout, shader } from './gpu.ts';
import type { FrameContext, Layer, Shared } from './engine.ts';
import { FRAME, MATHS, POSITION, SKY } from './wgsl/common.ts';
import { BLENDED, DEPTH, GBUFFER } from './wgsl/gbuffer.ts';
import { SHADOW } from './wgsl/light.ts';
import { HEIGHT } from './terrain.ts';
import { BLEND, SHOULDER } from './land.ts';

/** Share of `air` that each kind gets, by day and by night. */
const DAY = { mote: 0.30, seed: 0.12, spray: 0.14 }, NIGHT = { mote: 0.12, firefly: 0.22, moth: 0.05, spray: 0.10 }, LEAVES = 0.44;
const KIND = { mote: 0, seed: 1, spray: 2, firefly: 3, moth: 4 } as const;

/** Random numbers of a piece, and the ground under it as it is drawn: the road's own plane near the road, the smooth land elsewhere. */
const BASE = /* wgsl */`
const NEAR = 4096.0; const NEAR_N = 2048.0; const FAR = 32768.0; const FAR_N = 1024.0;
@group(3) @binding(0) var farTex: texture_2d<f32>;
${HEIGHT}
fn rnd(id: u32, n: u32) -> f32 { return unitU(hashU(id * 7919u + n * 104729u + 17u)); }
fn rnd3(id: u32, n: u32) -> vec3f { return vec3f(rnd(id, n), rnd(id, n + 1u), rnd(id, n + 2u)); }
fn ahead() -> vec3f { return normalize(vec3f(frame.viewProj[0].w, frame.viewProj[1].w, frame.viewProj[2].w) + vec3f(1e-5)); }
fn edgeAt(x: vec2f) -> vec2f { return textureSampleLevel(roadTex, sLinear, x / NEAR + 0.5, 0.0).rg; }   // metres beyond the asphalt, height of the road over the height map
fn groundAt(x: vec2f, e: vec2f) -> f32 { if (e.x > ${(BLEND + 0.2).toFixed(1)}) { return hSmooth(x); } return hNear(x, 0) + e.y * (1.0 - smoothstep(${SHOULDER.toFixed(1)}, ${BLEND.toFixed(1)}, e.x)); }
// a place in a square box that repeats, laid mostly in front of the eye; the second value is 0 at the border and 1 inside
fn boxed(x: vec2f, box: f32, front: f32) -> vec3f { let c = frame.cam.xz + ahead().xz * box * front; let w = (fract((x - c) / box + 0.5) - 0.5) * box; let m = max(abs(w.x), abs(w.y)) / box; return vec3f(c + w, smoothstep(0.5, 0.40, m)); }
`;

/* ---------- leaves: solid, lit like everything else ---------- */
const LEAF = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var heightTex: texture_2d<f32>;
@group(2) @binding(1) var lightTex: texture_2d<f32>;
@group(2) @binding(2) var roadTex: texture_2d<f32>;
${GBUFFER}${BASE}
struct Leaf { at: vec3f, size: f32, n: vec3f, along: vec3f }
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) n: vec3f, @location(2) along: vec3f, @location(3) prev: vec4f, @location(4) @interpolate(flat) tint: vec4f }
// one leaf 'age' seconds after it let go: it swings down, lies there, and a gust may push it on a little
fn fall(id: u32, from_: vec3f, top: f32, age: f32) -> Leaf {
  let r = rnd3(id, 11u); let q = rnd3(id, 21u); let speed = 0.75 + 0.55 * r.x; let land = top / speed; let air = min(age, land); let loose = 1.0 - smoothstep(land - 0.5, land, age); let W = vec3f(frame.wind.x, 0.0, frame.wind.y);
  let beat = 1.7 + 1.3 * r.y; let ph = r.z * 6.28; let side = vec3f(cos(ph), 0.0, sin(ph)); let sway = sin(air * beat + ph);
  let gustAt = land + 3.0 + 9.0 * q.x; let slide = smoothstep(gustAt, gustAt + 1.6, age) * step(0.5, q.y); let hop = slide * (1.0 - slide) * 4.0;
  var p = from_ + W * (air * (0.35 + 0.5 * q.z) + slide * (0.4 + 1.1 * q.x)) + side * sway * (0.18 + 0.30 * r.x) * smoothstep(0.0, 1.0, air); let up = max(top - speed * age, 0.0);
  p.y = groundAt(p.xz, edgeAt(p.xz)) + 0.008 + up + 0.05 * hop * abs(sin(age * 9.0)) + abs(sway) * 0.10 * loose;
  // the rush of air behind a rider lifts what lies on the road
  let away = p - frame.hero.xyz; let d = length(away.xz); let push = smoothstep(2.4, 0.4, d) * frame.misc.z * step(abs(away.y), 1.5); p += vec3f(away.x / max(d, 0.3) * 0.5, 0.45 * (0.4 + r.y), away.z / max(d, 0.3) * 0.5) * push;
  let wild = max(loose, max(hop * 0.8, push)); let yaw = q.y * 6.28 + air * (q.z - 0.5) * 7.0 + slide * 4.0 * (q.x - 0.5); let l = vec3f(cos(yaw), 0.0, sin(yaw)); let s = vec3f(-l.z, 0.0, l.x);
  let n = normalize(vec3f(0.0, 1.0, 0.0) + s * (sin(air * beat + ph + 0.7) * 1.7 * wild + (r.x - 0.5) * 0.45) + l * (cos(air * beat * 0.83 + ph) * 1.0 * wild + (r.y - 0.5) * 0.35));
  let size = 0.025 + 0.022 * q.x * q.x + 0.006 * r.z; p.y += size * 0.30; return Leaf(p, size, n, normalize(l - n * dot(l, n)));
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> VO {
  var o: VO; o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
  let t = frame.sun.w; let h = rnd3(k, 1u); let period = 26.0 + 20.0 * h.x; let turn = t / period + h.y; let id = k + u32(floor(turn)) * 65521u; let age = fract(turn) * period;
  let a = rnd3(id, 4u); let b = boxed(a.xy * 32.0, 32.0, 0.32); let x = b.xy; if (!isNear(x)) { return o; }
  // under the trees and as far beside them as leaves are blown, not in the open land
  var shade = 0.0; for (var i = 0; i < 5; i++) { let side = select(vec2f(cos(f32(i) * 1.571), sin(f32(i) * 1.571)) * 6.5, vec2f(0.0), i == 4); shade = max(shade, textureSampleLevel(lightTex, sLinear, (x + side) / NEAR + 0.5, 0.0).g * select(0.75, 1.0, i == 4)); }
  if (smoothstep(0.12, 0.5, shade) < h.z + 0.04) { return o; }
  let top = 3.0 + 3.5 * a.z; let from_ = vec3f(x.x, 0.0, x.y); let now = fall(id, from_, top, age); let was = fall(id, from_, top, max(age - (t - frame.sunE.w), 0.0));
  let to = frame.cam.xyz - now.at; let d = length(to); let px = d * frame.lens.y * 2.0 * frame.res.w; let life = smoothstep(0.0, 0.5, age) * smoothstep(period, period - 1.2, age);
  let size = max(now.size, px * 1.0) * b.z * life * smoothstep(1.1, 1.9, d); if (size < px * 0.35) { return o; }
  let q = vec2f(f32(v & 1u) * 2.0 - 1.0, f32(v >> 1u) / 3.0 * 2.0 - 1.0); let curl = (rnd(id, 31u) - 0.25) * 0.55; let bend = q.y * q.y * curl;
  let p = now.at + (now.along * q.y + cross(now.n, now.along) * q.x * 0.66 + now.n * bend) * size; let pw = was.at + (was.along * q.y + cross(was.n, was.along) * q.x * 0.66 + was.n * bend) * size;
  let c = rnd3(id, 41u); var tint = mix(vec3f(0.34, 0.185, 0.060), vec3f(0.44, 0.31, 0.13), c.x); if (c.y > 0.55) { tint = vec3f(0.30, 0.105, 0.030); } if (c.y > 0.72) { tint = vec3f(0.12, 0.062, 0.030); } if (c.y > 0.86) { tint = vec3f(0.135, 0.145, 0.045); }
  return VO(view.viewProj * vec4f(p, 1.0), q, normalize(now.n - now.along * q.y * curl * 1.6), now.along, frame.prevViewProj * vec4f(pw, 1.0), vec4f(tint * (0.75 + 0.5 * c.z), c.x));
}
@fragment fn fs(i: VO, @builtin(front_facing) front: bool) -> GOut {
  let y = i.uv.y; let x = i.uv.x; let teeth = 0.09 * abs(sin(y * 9.0 + 0.6)); let w = pow(max(1.0 - y * y, 0.0), 0.62) * (0.92 - 0.20 * y) - teeth; let stalk = step(abs(x), 0.09) * step(y, -0.8);
  if (abs(x) > w && stalk < 0.5) { discard; }
  let side = cross(i.n, i.along); var n = normalize(i.n + side * x * 0.45); if (dot(n, frame.cam.xyz - worldPos(i.pos)) < 0.0) { n = -n; }
  let vein = smoothstep(0.10, 0.02, abs(x)) * 0.30 + smoothstep(0.35, 0.05, abs(fract((y + abs(x) * 0.5) * 3.5) - 0.5)) * 0.10; let under = select(0.0, 1.0, !front);
  let col = mix(i.tint.rgb, vec3f(luma(i.tint.rgb)) * vec3f(1.25, 1.15, 0.95), 0.45 * under) * (1.0 - vein) * (0.85 + 0.3 * vnoise(i.uv * 4.0 + i.tint.a * 50.0));
  return gOut(col, 1.0, n, 0.62, vec4f(0.0, 0.38, M_FOLIAGE, 0.0), i.pos, i.prev);
}
fn worldPos(f: vec4f) -> vec3f { let p = frame.invViewProj * vec4f(f.xy * frame.res.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), max(f.z, 1e-7), 1.0); return p.xyz / p.w; }
`;

/* ---------- everything soft, over the finished picture ---------- */
const SOFT = (lite: boolean) => /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var shadowMap: texture_depth_2d_array;
@group(1) @binding(1) var sShadow: sampler_comparison;
@group(1) @binding(2) var skyLut: texture_2d<f32>;
@group(1) @binding(3) var sunvisTex: texture_2d<f32>;
@group(1) @binding(4) var heightTex: texture_2d<f32>;
@group(1) @binding(5) var lightTex: texture_2d<f32>;
@group(1) @binding(6) var roadTex: texture_2d<f32>;
@group(1) @binding(7) var controlTex: texture_2d<f32>;
@group(1) @binding(8) var<uniform> stacks: array<vec4f, 17>;          // rocks in the sea: x, z, radius; the last one: how many
${lite ? '' : '@group(1) @binding(9) var gDepth: texture_depth_2d;'}
${POSITION}${SKY.replace(/fn cloudUv[^\n]*\n/, '')}${SHADOW}${BLENDED}${BASE}
fn sceneZ(frag: vec4f) -> f32 { ${lite ? 'return 1e6;' : 'return viewDist(textureLoad(gDepth, vec2i(frag.xy), 0));'} }
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) c: vec4f, @location(2) @interpolate(flat) look: vec4f }    // light + cover | kind, seed, softness in depth, thinness
fn sunAt(p: vec3f, d: f32) -> f32 { let baked = textureSampleLevel(sunvisTex, sLinear, p.xz / NEAR + 0.5, 0.0).r; let c = cascadeOf(d); if (c > ${lite ? 1 : 3}) { return baked; } return baked * shadowTap(c, p); }
// what the nearest lamps throw onto something small in the air
fn lampsAt(p: vec3f, dir: vec3f, most: i32) -> vec3f {
  var o = vec3f(0.0); for (var i = 0; i < min(i32(frame.night.y), most); i++) {
    let a = frame.lamps[i * 3]; let to = a.xyz - p; let d2 = dot(to, to); let r2 = a.w * a.w; if (d2 >= r2) { continue; } let c = frame.lamps[i * 3 + 1]; let b = frame.lamps[i * 3 + 2]; let l = to / sqrt(d2 + 1e-5);
    o += c.rgb * sq(1.0 - sq(d2 / r2)) / (d2 + 0.35) * sq(smoothstep(c.w, b.w, dot(-l, b.xyz))) * (0.25 + 1.6 * hg(dot(dir, l), 0.6));
  } return o;
}
struct Bit { at: vec3f, size: f32, c: vec4f, soft: f32, streak: vec3f, thin: f32, seen: bool }
fn mote(id: u32, t: f32) -> Bit {
  let h = rnd3(id, 1u); let g = rnd3(id, 5u); let box = 21.0; let W = vec3f(frame.wind.x, 0.0, frame.wind.y); var o: Bit; o.seen = false;
  let w = h * vec3f(box, 6.0, box) + W * t * (0.25 + 0.55 * g.x) + vec3f(sin(t * (0.5 + g.y) + g.z * 40.0), 0.8 * sin(t * (0.8 + 0.6 * g.x) + g.y * 40.0), cos(t * (0.6 + g.z) + g.x * 40.0)) * 0.30;
  let b = boxed(w.xz, box, 0.28); let y = frame.cam.y + (fract((w.y - frame.cam.y) / 6.0 + 0.5) - 0.5) * 6.0; o.at = vec3f(b.x, y, b.y); let v = o.at - frame.cam.xyz; let d = length(v); let dir = v / d;
  // more of them under the trees, where the light falls in shafts and the leaves shed dust
  let shade = textureSampleLevel(lightTex, sLinear, b.xy / NEAR + 0.5, 0.0).g; if (g.z > 0.42 + 1.2 * shade) { return o; }
  let edge = b.z * smoothstep(3.0, 2.2, abs(y - frame.cam.y)) * smoothstep(1.2, 2.6, d); if (edge < 0.01) { return o; }
  o.size = 0.0016 + 0.0036 * g.y * g.y * g.y; let shine = frame.sunE.rgb * sunAt(o.at, d) * (0.04 + 1.7 * hg(dot(dir, frame.sun.xyz), 0.74)) * (0.65 + 0.35 * sin(t * 4.0 * g.x + g.y * 30.0));
  o.c = vec4f((shine + lampsAt(o.at, dir, 3) * 0.5) * vec3f(1.0, 0.92, 0.76) * edge * 3.0, 0.0); o.soft = 0.05; o.seen = true; return o;
}
fn seed(id: u32, t: f32) -> Bit {
  let h = rnd3(id, 1u); let g = rnd3(id, 5u); let box = 38.0; let down = f32(g.x > 0.72); var o: Bit; o.seen = false; let gusty = 0.75 + 0.35 * sin(t * 0.37 + h.z * 3.0);
  let w = h.xy * box + frame.wind.xy * (t * (0.8 + 0.7 * g.y) + sin(t * 0.37 + h.z * 3.0) * 0.8) + vec2f(sin(t * (0.7 + g.z) + h.x * 30.0), cos(t * (0.9 + g.y) + h.y * 30.0)) * 0.35;
  let b = boxed(w, box, 0.30); if (!isNear(b.xy)) { return o; } let field = textureSampleLevel(controlTex, sLinear, b.xy / NEAR + 0.5, 0.0).r; if (field < 0.25 + 0.5 * g.z) { return o; }
  let e = edgeAt(b.xy); let lift = h.z * h.z; o.at = vec3f(b.x, groundAt(b.xy, e) + 0.35 + lift * 2.4 + 0.25 * sin(t * (1.1 + g.z) + g.y * 30.0), b.y); let v = o.at - frame.cam.xyz; let d = length(v); let dir = v / d; let edge = b.z * smoothstep(1.4, 3.0, d); if (edge < 0.01) { return o; }
  let S = frame.sun.xyz; let sun = frame.sunE.rgb * sunAt(o.at, d); let col = mix(vec3f(0.60, 0.46, 0.24), vec3f(0.86, 0.82, 0.72), down);
  let light = sun * (0.10 + mix(0.5, 1.5, down) * hg(dot(dir, S), 0.55)) + shIrradiance(vec3f(0.0, 0.6, 0.0)) * 0.8 + frame.ground.rgb * 0.3 + lampsAt(o.at, dir, 3) * 0.3;
  o.size = mix(0.010 + 0.007 * g.y, 0.007 + 0.005 * g.y, down); o.c = vec4f(col * light, mix(0.9, 0.55, down)) * edge; o.thin = mix(0.11, 1.0, down); o.soft = 0.04; o.seen = true; return o;
}
// Eight puffs to a burst. A burst is thrown up where the bed is a metre or so deep: from a random place of the coast its bed is followed there.
fn spray(id: u32, t: f32) -> Bit {
  let lot = id >> 3u; let part = f32(id & 7u); let g = rnd3(id, 5u); let k = rnd3(lot, 9u); let period = 5.0 + 4.0 * k.x; let turn = t / period + k.y; let h = rnd3(lot + u32(floor(turn)) * 8191u, 1u); let age = fract(turn) * period - part * 0.07; var o: Bit; o.seen = false;
  let life = 2.6 + 1.2 * k.z; if (age < 0.0 || age > life) { return o; } var x: vec2f; var big = 1.0; let count = u32(stacks[16].x);
  if (h.z < 0.42 && count > 0u) {
    var s = stacks[u32(h.x * f32(count))]; for (var i = 0u; i < 3u; i++) { let other = stacks[u32(rnd(lot + u32(floor(turn)) * 8191u, 20u + i) * f32(count))]; if (distance(other.xy, frame.cam.xz) < distance(s.xy, frame.cam.xz)) { s = other; } }      // rather a near one
    let a = h.y * 6.28; x = s.xy + vec2f(cos(a), sin(a)) * (s.z + 1.0); big = 1.45; if (distance(x, frame.cam.xz) > 900.0) { return o; } }
  else {
    x = boxed(h.xy * 480.0, 480.0, 0.35).xy; if (!isNear(x)) { return o; } var y = hNear(x, 2);
    for (var i = 0; i < 6; i++) { let s = vec2f(hNear(x + vec2f(10.0, 0.0), 2) - hNear(x - vec2f(10.0, 0.0), 2), hNear(x + vec2f(0.0, 10.0), 2) - hNear(x - vec2f(0.0, 10.0), 2)) / 20.0; let go = s * (-1.0 - y) / max(dot(s, s), 0.004); x += go * min(1.0, 55.0 / max(length(go), 1e-3)); if (!isNear(x)) { return o; } y = hNear(x, 2); }
    let bed = hNear(x, 0); if (bed > 0.4 || bed < -2.6) { return o; } let rocky = textureSampleLevel(controlTex, sLinear, x / NEAR + 0.5, 0.0).a; big = 0.45 + 0.75 * rocky;
  }
  let u = age / life; let up = (3.6 * age - 1.55 * age * age) * step(age, 1.16) + (2.09 - 0.45 * (age - 1.16)) * step(1.16, age);
  o.at = vec3f(x.x, 0.2, x.y) + vec3f(g.x - 0.5, 0.0, g.y - 0.5) * (2.6 + 2.2 * sqrt(age)) * big + vec3f(frame.wind.x, 0.0, frame.wind.y) * age * 1.4; o.at.y += max(up, 0.0) * big * (0.35 + 1.25 * g.z); let v = o.at - frame.cam.xyz; let d = length(v); let dir = v / d;
  o.size = (0.9 + 1.9 * sqrt(u)) * big * (0.7 + 0.6 * g.y); let a = 0.30 * smoothstep(0.0, 0.16, u) * sq(1.0 - u) * smoothstep(12.0, 30.0, d); let sun = frame.sunE.rgb * sunAt(o.at, d);
  let c = mix(sun, vec3f(luma(sun)), 0.45) * (0.16 + 1.4 * hg(dot(dir, frame.sun.xyz), 0.5)) + shIrradiance(vec3f(0.0, 0.7, 0.0)) * 0.95; o.c = vec4f(applyAir(c * 0.86, o.at) * a, a); o.soft = 1.2; o.seen = true; return o;
}
fn firefly(id: u32, t: f32) -> Bit {
  let h = rnd3(id, 1u); let g = rnd3(id, 5u); let box = 46.0; var o: Bit; o.seen = false; let b = boxed(h.xy * box, box, 0.30); let x = b.xy; if (!isNear(x)) { return o; }
  let e = edgeAt(x); let field = textureSampleLevel(controlTex, sLinear, x / NEAR + 0.5, 0.0).r; if (e.x < 0.8 || field < 0.2 || vnoise(x / 11.0 + 3.0) < 0.26 + 0.34 * g.z) { return o; }
  // dark most of the time; a flash swells quickly, hangs, and fades while the beetle climbs a little
  let period = 2.8 + 2.6 * g.x; let u = fract(t / period + g.y) * period; let lit = smoothstep(0.0, 0.16, u) * smoothstep(0.95, 0.30, u) + 0.6 * smoothstep(1.15, 1.27, u) * smoothstep(1.85, 1.40, u); if (lit < 0.004) { return o; }
  let r = vec3f(sin(t * (0.5 + 0.5 * g.x) + h.x * 40.0), 0.0, cos(t * (0.4 + 0.5 * g.y) + h.y * 40.0)) * 0.7; o.at = vec3f(x.x, groundAt(x, e) + 0.30 + 1.0 * h.z * h.z + 0.12 * u + 0.08 * sin(t * 1.3 + g.z * 30.0), x.y) + r; let d = distance(o.at, frame.cam.xyz);
  o.size = 0.060; o.c = vec4f(vec3f(0.62, 1.0, 0.16) * 2.4 * lit * b.z * smoothstep(1.2, 2.4, d), 0.0); o.soft = 0.25; o.seen = true; return o;
}
fn moth(id: u32, t: f32) -> Bit {
  let h = rnd3(id, 1u); let g = rnd3(id, 5u); var o: Bit; o.seen = false; let n = u32(frame.night.y); if (n == 0u) { return o; }
  // lamps on posts and walls shine down; whatever a rider or a car carries does not
  let i = (id % min(n, 8u)) * 3u; let a = frame.lamps[i]; let b = frame.lamps[i + 2u]; if (a.w <= 0.0 || b.y > -0.5 || !isNear(a.xz) || a.y - hNear(a.xz, 0) < 2.0) { return o; }          // reach 0: a place in the list that is empty just now; below zero: a rider or a car carries it
  let s = t * (1.6 + 1.6 * g.x) * select(-1.0, 1.0, g.y > 0.5) + h.x * 40.0; let r = 0.16 + 0.75 * h.y * h.y + 0.16 * sin(s * 1.9 + g.z * 9.0); o.at = a.xyz + vec3f(cos(s) * r, -0.12 - 0.55 * h.z + 0.18 * sin(s * 1.37 + g.x * 20.0) + 0.05 * sin(s * 5.3), sin(s * 1.06) * r);
  let d = distance(o.at, frame.cam.xyz); let beat = 0.35 + 0.65 * abs(sin(t * (31.0 + 9.0 * g.y) + h.x * 9.0)); o.size = 0.010 + 0.007 * g.z; let c = frame.lamps[i + 1u].rgb * (1.0 / (dot(o.at - a.xyz, o.at - a.xyz) + 0.35)) * 0.16 * vec3f(0.90, 0.82, 0.68);
  let k = smoothstep(42.0, 26.0, d) * smoothstep(1.2, 2.2, d); o.c = vec4f(c * k, 0.8 * k); o.thin = beat * 0.7; o.soft = 0.03; o.seen = k > 0.01; return o;
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VO {
  let kind = n >> 16u; let id = n & 0xffffu; let t = frame.sun.w; var b: Bit;
  switch kind { case 0u: { b = mote(id, t); } case 1u: { b = seed(id, t); } case 2u: { b = spray(id, t); } case 3u: { b = firefly(id, t); } default: { b = moth(id, t); } }
  if (!b.seen) { return VO(vec4f(0.0, 0.0, -1.0, 1.0), vec2f(0.0), vec4f(0.0), vec4f(0.0)); }
  let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0; let to = frame.cam.xyz - b.at; let d = length(to); let f = to / d; var r = normalize(cross(vec3f(0.0, 1.0, 0.0), f)); var u = cross(f, r); let px = d * frame.lens.y * 2.0 * frame.res.w;
  // never thinner than a pixel, but then fainter; and drawn out along the way it takes across the picture while the shutter is open
  let turn = rnd(id, 13u) * 6.28 + t * (rnd(id, 14u) - 0.5) * select(1.0, 5.0, kind == 1u); if (kind == 1u || kind == 2u || kind == 4u) { let c = cos(turn); let s = sin(turn); let r2 = r * c + u * s; u = u * c - r * s; r = r2; }
  var size = vec2f(b.size * select(1.0, b.thin, b.thin > 0.0), b.size); let wide = max(size, vec2f(px * select(0.8, 1.3, kind == 3u))); var c = b.c * (size.x * size.y / (wide.x * wide.y)); size = wide;
  if (kind < 2u) { let go = (frame.cam.xyz - frame.prevCam.xyz) * 0.4 * min(1.0, 0.0167 / max(frame.prevCam.w, 1e-3)); let across = go - f * dot(go, f); let l = min(length(across), 0.5); if (l > size.y) { let k = across / length(across); u = k; r = cross(u, f); let w = max(size.x, size.y * 0.6); c *= size.x * size.y / (w * (size.y + l)); size = vec2f(w, size.y + l); } }
  let p = b.at + r * q.x * size.x + u * q.y * size.y; return VO(frame.viewProj * vec4f(p, 1.0), q, c, vec4f(f32(kind), rnd(id, 15u), b.soft, select(b.thin, size.y / px, kind == 3u)));
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r = length(i.uv); let kind = i.look.x; var k = 0.0;
  if (kind < 0.5) { k = 1.0 - smoothstep(0.25, 1.0, r); }
  else if (kind < 1.5) { // straw, or a tuft of fine hair around a seed
    k = 1.0 - smoothstep(0.6, 1.0, r); if (i.look.w > 0.9) { let a = atan2(i.uv.y, i.uv.x); k = exp(-r * r * 26.0) + (0.30 + 0.45 * abs(sin(a * 7.0 + i.look.y * 9.0))) * smoothstep(1.0, 0.35, r); k = min(k, 1.0); } }
  else if (kind < 2.5) { let q = i.uv * 1.5 + i.look.y * 37.0; let n = vnoise(q) * 0.5 + vnoise(q * 2.6 + 3.0) * 0.3 + vnoise(q * 6.1) * 0.2; k = smoothstep(1.0, 0.25, r) * smoothstep(0.36, 0.70, n + 0.22 * (1.0 - r)); }
  else if (kind < 3.5) { let tight = clamp(i.look.w * i.look.w * 1.1, 2.5, 60.0); k = exp(-r * r * tight) * (0.16 + tight / 60.0) + 0.09 * sq(sat(1.0 - r)); k *= smoothstep(1.0, 0.8, r); }
  else { k = 1.0 - smoothstep(0.5, 1.0, r); }
  if (k <= 0.002) { discard; }
  ${lite ? '' : 'k *= sat((sceneZ(i.pos) - viewDist(i.pos.z)) / i.look.z);'} return over(i.c * k);
}`;

export function createAir(s: Shared): Layer {
  const { g } = s, D = g.device, lite = s.surface.lite; if (lite && !s.quality.air) return {};         // the light way keeps its quality while the page is open
  // the rocks in the sea, as in ocean.ts
  const stacks = new Float32Array(17 * 4), f = s.scene.instances.file; let n = 0;
  for (let i = 0; i < f.count && n < 16; i++) { const name = f.types[f.type[i]]; if (/^seastack/.test(name)) stacks.set([f.pos[i * 3] / 100, f.pos[i * 3 + 2] / 100, (s.lib.models.get(name)?.radius ?? 12) * 0.42 * f.scale[i] / 1000, 0], n++ * 4); }
  stacks[64] = n; const sb = buffer(g, 'sea stacks', stacks, U.uniform);

  const ll = layout(g, 'leaves', ['tex-uf', 'tex', 'tex'], 1), leafCode = shader(g, 'leaves', LEAF), leaf = D.createRenderPipeline({
    label: 'leaves', layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, s.viewLayout, ll] }), ...s.surface.samples(), vertex: { module: leafCode, entryPoint: 'vs' }, fragment: { module: leafCode, entryPoint: 'fs', targets: s.surface.opaque },
    primitive: { topology: 'triangle-strip', cullMode: 'none' }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }), leafGroup = bind(g, ll, [s.terrain.heightTex, s.tex.light, s.terrain.roadTex], 'leaves');
  const sl = layout(g, 'air', ['depth-array', 'samp-cmp', 'tex', 'tex', 'tex-uf', 'tex', 'tex', 'tex', 'uniform', ...(lite ? [] : ['depth'] as const)], 1 | 2), code = shader(g, 'air', SOFT(lite)), soft = D.createRenderPipeline({
    label: 'air', layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, sl] }), ...s.surface.samples(), vertex: { module: code, entryPoint: 'vs' }, primitive: { topology: 'triangle-strip' },
    fragment: { module: code, entryPoint: 'fs', targets: s.surface.last({ color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } }) },
    ...(lite ? { depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false } as const } : {}),
  }); let group: GPUBindGroup;
  return {
    resize(c) { group = bind(g, sl, [c.tex.shadow, c.tex.shadowSampler, c.tex.skyLut, c.tex.sunvis, c.terrain.heightTex, c.tex.light, c.terrain.roadTex, c.tex.control, sb, ...(lite ? [] : [c.targets.depth])], 'air'); },
    opaque(p, c: FrameContext) { const n = Math.round(c.quality.air * LEAVES); if (!n) return; p.setPipeline(leaf); p.setBindGroup(2, leafGroup); p.draw(8, n); },
    over(p, c: FrameContext) {
      if (!c.quality.air) return; p.setBindGroup(0, c.litGroup); p.setBindGroup(1, group); p.setPipeline(soft);
      const share: Partial<Record<keyof typeof KIND, number>> = c.night ? NIGHT : DAY; for (const k in share) p.draw(4, Math.round(c.quality.air * share[k as keyof typeof KIND]! / 8) * 8, 0, KIND[k as keyof typeof KIND] << 16);
    },
  };
}
