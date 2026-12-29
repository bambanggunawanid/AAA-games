/**
 * Grass and flowers. A compute pass walks a world-fixed lattice around the camera, plants tufts by the control maps, and fills
 * one list per species and detail level. The far lattices are every second, fourth, ... point of the near one, so a tuft
 * never changes places: it only fades out as the lattice thins.
 */
import { U, bind, buffer, computePass, layout, shader, write } from './gpu.ts';
import type { FrameContext, Layer, Shared } from './engine.ts';
import { FRAME, MATHS } from './wgsl/common.ts';
import { DEPTH, GBUFFER, GROUND } from './wgsl/gbuffer.ts';
import { HEIGHT } from './terrain.ts';
import { WIND } from './wgsl/objects.ts';
import { type Material, type Model, VERTEX_LAYOUT } from './models.ts';
import { softGrass } from './gl/grass.ts';
import { BLEND, SHOULDER } from './land.ts';

/** Name, share of the plants, room in the list relative to the others. Order matters to the shader. */
const SPECIES = ['grass_tall_a', 'grass_tall_b', 'grass_oat_a', 'grass_short_a', 'flower_poppy', 'flower_mustard', 'flower_lupine', 'thistle_dry'], ROOM = [1, 0.8, 0.8, 0.9, 0.35, 0.35, 0.3, 0.3];
const LODS = 3, LISTS = SPECIES.length * (LODS + 1);           // the fourth list of a species throws shadows

const PLANT = (half: string) => /* wgsl */`${FRAME}${MATHS}
struct Plant { pos: vec3f, scale: f32, rot: vec2f, tint: u32, lean: u32 }
struct Opt { planes: array<vec4f, 6>, a: vec4f, b: vec4f, start: array<vec4u, ${LISTS / 4}>, room: array<vec4u, ${LISTS / 4}> }   // a: spacing, reach, lod end 0, lod end 1; b: shadow reach, half the points across a lattice, room at the edge of the picture, -
@group(1) @binding(0) var<uniform> opt: Opt;
@group(1) @binding(1) var<storage, read_write> plants: array<Plant>;
@group(1) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@group(1) @binding(3) var<uniform> clear: array<vec4u, 512>;             // one bit for each square of 16 m: 0 = a hill stands before all grass in it (sight.ts). Its shadow may still be seen
${GROUND}${HEIGHT}
fn put(list: u32, p: Plant) { let n = atomicAdd(&counts[list], 1u); if (n < opt.room[list / 4u][list % 4u]) { plants[opt.start[list / 4u][list % 4u] + n] = p; } }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let ring = i32(id.z); let step = 1 << u32(ring); let s = opt.a.x; let half = ${half};
  let mid = vec2i(round(frame.cam.xz / (s * f32(step)))); let c = (mid + vec2i(id.xy) - half) * step;     // lattice point, in units of the finest spacing
  let coarse = c / (step * 2) * (step * 2); let stays = all(coarse == c); let h = hash22(vec2f(c) + 0.5); let h2 = hash22(vec2f(c) * 1.7 + 91.3);
  let x = (vec2f(c) + (h - 0.5) * 1.1 * min(f32(step), 2.0)) * s; let d2 = distance(x, frame.cam.xz); let reach = s * f32(step) * f32(half - 2);
  // each ring starts where the finer one stops
  let inner = select(reach * 0.5, 0.0, ring == 0); if (d2 >= reach || d2 < inner || d2 > opt.a.y || !isNear(x)) { return; }
  let sq = vec2u((x + NEAR * 0.5) / 16.0); let nth = sq.y * 256u + sq.x; let hidden = ((clear[nth >> 7u][(nth >> 5u) & 3u] >> (nth & 31u)) & 1u) == 0u; if (hidden && d2 > opt.b.x) { return; }
  var keep = 1.0; if (!stays) { keep = 1.0 - smoothstep(reach * 0.70, reach * 0.98, d2); } keep *= 1.0 - smoothstep(opt.a.y * 0.72, opt.a.y, d2); if (keep <= 0.02) { return; }

  let uv = x / NEAR + 0.5; let e = textureSampleLevel(roadTex, sLinear, uv, 0.0).rg; if (e.x < 0.12) { return; }
  { let q = vec2i(floor(uv * vec2f(textureDimensions(roadTex)) - 0.5)); for (var k = 0; k < 4; k++) { let r = textureLoad(roadTex, q + vec2i(k & 1, k >> 1u), 0).rg; if (r.x == 7.0 && r.y < 2.5) { return; } } }
  let g = textureSampleLevel(controlTex, sLinear, uv, 0.0); let l = textureSampleLevel(lightTex, sLinear, uv, 0.0); let big = fbm2(x / 90.0); let mid_ = fbm2(x / 13.0 + 40.0); let patch_ = fbm2(x / 3.7 + 11.0);
  let verge = smoothstep(0.1, 2.6, e.x); var density = g.r * (0.55 + 0.75 * smoothstep(0.25, 0.6, patch_)) * (1.0 - 0.85 * g.a) * (1.0 - 0.6 * g.g) * (1.0 - l.b); density *= mix(0.34, 1.0, verge); if (h2.x > density * 1.25) { return; }
  var y = hSmooth(x); if (e.x < ${BLEND.toFixed(1)}) { y += e.y * (1.0 - smoothstep(${SHOULDER.toFixed(1)}, ${BLEND.toFixed(1)}, e.x)); } if (y < 1.6) { return; }
  let n2 = textureSampleLevel(normalTex, sLinear, uv, 0.0).xy * 2.0 - 1.0; let n = vec3f(n2.x, sqrt(max(0.05, 1.0 - dot(n2, n2))), n2.y); if (n.y < 0.62) { return; }

  // who grows here: drifts of one kind, flowers in patches, short stuff by the road
  let drift = vnoise(x / 9.0 + 70.0) + (h2.y - 0.5) * 0.55; var kind = 0u; if (drift > 0.42) { kind = 1u; } if (drift > 0.68) { kind = 2u; } if (verge < 0.75 + (h.x - 0.5) * 0.6 || density < 0.32) { kind = 3u; }
  let bloom = vnoise(x / 21.0 + 5.0); let which = vnoise(x / 34.0 + 30.0); let spot = hash21(vec2f(c) * 3.1 + 7.0);
  if (bloom > 0.66 && spot < (bloom - 0.62) * 2.1) { kind = select(select(5u, 6u, which > 0.58), 4u, which < 0.42); } else if (spot > 0.985) { kind = 7u; }
  let size = mix(0.72, 1.28, h.y) * mix(0.78, 1.16, big) * mix(0.62, 1.0, verge) * (1.0 + 0.20 * f32(max(ring - 1, 0)) ) * (0.35 + 0.65 * keep);
  let p = vec3f(x.x, y - 0.035, x.y); let r = size * 1.0; let dist = distance(p, frame.cam.xyz);
  let straw = mix(0.80, 1.18, big) * mix(0.88, 1.12, mid_) * mix(0.88, 1.12, h2.y); let warm = mix(vec3f(1.05, 0.94, 0.80), vec3f(0.98, 1.0, 1.02), h.x); let green = mix(vec3f(1.0), vec3f(0.74, 1.0, 0.60), l.a * 0.7 * f32(kind < 4u));
  let tint = sat3(straw * warm * green * 0.5); let turn = h.x * 6.2832; let o = octEncode(n);
  let out = Plant(p, size, vec2f(cos(turn), sin(turn)), pack4x8unorm(vec4f(tint, keep)), pack2x16snorm(o));
  if (dist < opt.b.x && kind != 3u) { put(kind * 4u + 3u, out); }
  if (hidden) { return; }
  for (var k = 0; k < 6; k++) { if (dot(opt.planes[k].xyz, p + vec3f(0.0, 0.4, 0.0)) + opt.planes[k].w < -r - opt.b.z) { return; } }
  let j = dist * mix(0.9, 1.1, h2.x); put(kind * 4u + select(select(2u, 1u, j < opt.a.w), 0u, j < opt.a.z), out);
}`;
const COUNT = /* wgsl */`
struct Opt { planes: array<vec4f, 6>, a: vec4f, b: vec4f, start: array<vec4u, ${LISTS / 4}>, room: array<vec4u, ${LISTS / 4}> }
@group(0) @binding(0) var<uniform> opt: Opt;
@group(0) @binding(1) var<storage, read> draws: array<vec4u>;           // index count, first index, base vertex, list
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= arrayLength(&draws)) { return; } let d = draws[i]; let o = i * 5u; args[o] = d.x; args[o + 1u] = min(counts[d.w], opt.room[d.w / 4u][d.w % 4u]); args[o + 2u] = d.y; args[o + 3u] = d.z; args[o + 4u] = 0u;
}`;

const DRAW = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
struct Mat { color: vec4f, rough: f32, metal: f32, bump: f32, model: f32, emit: vec3f, tint: f32, cut: f32, rock: f32, noNormal: f32, flutter: f32 }
@group(2) @binding(0) var<uniform> mat: Mat;
@group(2) @binding(1) var tBase: texture_2d<f32>;
@group(2) @binding(2) var tNormal: texture_2d<f32>;
@group(2) @binding(3) var tOrm: texture_2d<f32>;
${GBUFFER}${WIND}
struct VI { @location(0) p: vec3f, @location(1) n: vec2f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f, @location(5) at: vec4f, @location(6) rot: vec2f, @location(7) tint: vec4f, @location(8) lean: vec2f }
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) n: vec3f, @location(2) c: vec4f, @location(3) prev: vec4f, @location(4) wp: vec3f, @location(5) @interpolate(flat) tint: vec4f, @location(6) up: vec3f }
struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
fn turn(v: vec3f, r: vec2f) -> vec3f { return vec3f(v.x * r.x + v.z * r.y, v.y, -v.x * r.y + v.z * r.x); }
fn blade(i: VI, t: f32) -> vec3f {
  let up = octDecode(i.lean); var p = turn(i.p, i.rot) * i.at.w; p += (up - vec3f(0.0, 1.0, 0.0)) * p.y * 0.35;             // lean halfway with the slope
  let w = i.at.xyz + p; let h = max(i.p.y, 0.0) * i.at.w; let g = gust(i.at.xz, t); let along = vec3f(frame.wind.x, 0.0, frame.wind.y);
  let sway = (0.10 + 0.42 * g * frame.wind.z) * h * h * (0.8 + 0.5 * sin(t * (2.1 + i.rot.x) + i.at.x * 0.9 + i.at.z * 0.7 + i.c.a * 2.0)); let shiver = vec3f(sin(t * 9.0 + i.c.a * 40.0 + w.x * 3.0), 0.0, cos(t * 8.0 + i.c.a * 50.0)) * i.c.r * 0.018 * (0.4 + g);
  var q = w + along * sway - vec3f(0.0, sway * sway * 0.6, 0.0) + shiver;
  // the rush of air behind a rider combs the verge
  let from_ = i.at.xyz - frame.hero.xyz; let d = length(from_.xz); let push = smoothstep(2.6, 0.5, d) * h * (0.25 + 0.6 * frame.misc.z) * step(abs(from_.y), 2.0); q += vec3f(from_.x, -0.25, from_.z) / max(d, 0.3) * push * 0.5;
  return q;
}
@vertex fn vs(i: VI) -> VO {
  let p = blade(i, frame.sun.w); return VO(view.viewProj * vec4f(p, 1.0), i.uv, turn(octDecode(i.n), i.rot), i.c, frame.prevViewProj * vec4f(blade(i, frame.sunE.w), 1.0), p, i.tint, octDecode(i.lean));
}
@vertex fn vs_s(i: VI) -> SO { let p = blade(i, frame.sun.w); var c = view.viewProj * vec4f(p, 1.0); c.z = max(c.z, 0.0); return SO(c, i.uv); }
@fragment fn fs(i: VO, @builtin(front_facing) front: bool) -> GOut {
  let base = textureSampleBias(tBase, sAniso, i.uv, frame.wind.w); let size = vec2f(textureDimensions(tBase)); let dx = dpdx(i.uv * size); let dy = dpdy(i.uv * size); let mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) + 1e-8) + frame.wind.w);
  let here = cutAlpha(base.a, mip, i.pos.xy, 0.25); if (here <= 0.0 || i.tint.a < ign(i.pos.xy, frame.lens.z) * 0.98) { discard; }
  let orm = textureSampleBias(tOrm, sAniso, i.uv, frame.wind.w).rgb; let dist = distance(i.wp, frame.cam.xyz); var n = normalize(i.n) * select(-1.0, 1.0, front); n = normalize(mix(n, i.up, 0.55));
  let col = base.rgb * mat.color.rgb * i.tint.rgb * 2.0;
  return covered(gOut(mix(vec3f(luma(col)), col, 0.86), orm.r * mix(1.0, i.c.b, 0.85), n, clamp(orm.g * mat.rough, 0.35, 1.0), vec4f(0.0, max(orm.b, 0.25), M_GRASS, 0.0), i.pos, i.prev), here);
}
@fragment fn fs_s(i: SO) { if (textureSample(tBase, sAniso, i.uv).a < 0.38) { discard; } }`;

export function createGrass(s: Shared): Layer {
  const { g, lib } = s, D = g.device, kinds = SPECIES.map(n => lib.models.get(n) ?? lib.models.get('grass_tall_a')); if (!kinds[0]) return {}; if (g.gl) return softGrass(s, DRAW, kinds as Model[]);              // no compute: planted in JavaScript
  // the light way plants a smaller field, and only every other frame
  // a denser field needs wider lattices, or it would thin out sooner; multiples of 8
  const lite = s.surface.lite, side = (grass: number) => (lite ? 96 : grass > 1.6 ? 224 : 160), RINGS = lite ? 4 : 5;
  const share_ = ROOM.map((r, k) => (!lite && SPECIES[k] === 'flower_lupine' ? 0.5 : r));                    // a slope full of lupines
  const total = lite ? 36000 : 150000, roomSum = share_.reduce((a, b) => a + b), start = new Uint32Array(LISTS), room = new Uint32Array(LISTS); let at = 0;
  SPECIES.forEach((_, k) => [0.10, 0.28, 0.44, 0.50].forEach((share, l) => { const n = Math.floor(total * share_[k] / roomSum * share); start[k * 4 + l] = at; room[k * 4 + l] = n; at += n; }));
  const plants = buffer(g, 'plants', at * 32, U.storage | U.vertex), counts = buffer(g, 'plant counts', LISTS * 4, U.storage), draws: number[] = [], opt = new ArrayBuffer((24 + 8 + LISTS * 2) * 4), of = new Float32Array(opt), ou = new Uint32Array(opt), ob = buffer(g, 'grass options', opt.byteLength, U.uniform), zero = new Uint32Array(LISTS);
  ou.set(start, 32); ou.set(room, 32 + LISTS); interface Item { mat: Material; list: number; index: number }
  const seen: Item[] = [], cast: Item[] = [];
  kinds.forEach((m, k) => { for (let l = 0; l <= LODS; l++) for (const p of m!.lods[Math.min(l === LODS ? 2 : l === 2 ? 3 : l, m!.lods.length - 1)].prims) { (l === LODS ? cast : seen).push({ mat: p.mat, list: k * 4 + l, index: draws.length / 4 }); draws.push(p.count, p.first, p.base, k * 4 + l); } });
  const args = buffer(g, 'grass args', draws.length / 4 * 20, U.storage | U.indirect), plantLayout = layout(g, 'plant', ['uniform', 'write', 'write', 'uniform'], 4), tally = computePass(g, 'grass count', COUNT, ['uniform', 'read', 'read', 'write']);
  // the planting shader also reads the ground maps, as group 2
  const module = shader(g, 'plant', PLANT(lite ? '48' : 'i32(opt.b.y)')), planting = D.createComputePipeline({ label: 'plant', layout: D.createPipelineLayout({ bindGroupLayouts: [s.frameLayout, plantLayout, s.terrain.groundLayout] }), compute: { module, entryPoint: 'main' } });
  const all = new Uint32Array(2048).fill(0xffffffff), clear = buffer(g, 'grass in sight', all, U.uniform); let told = -1;
  const pg = bind(g, plantLayout, [ob, plants, counts, clear], 'plant'), tg = tally.bind([ob, buffer(g, 'grass draws', new Uint32Array(draws), U.storage), counts, args]);
  const draw = shader(g, 'grass', lite ? DRAW : DRAW.replace('c.z = max(c.z, 0.0);', 'if (view.opts.x == 0.0) { c.z = max(c.z, 0.0); }')), inst: GPUVertexBufferLayout = { arrayStride: 32, stepMode: 'instance', attributes: [{ shaderLocation: 5, offset: 0, format: 'float32x4' }, { shaderLocation: 6, offset: 16, format: 'float32x2' }, { shaderLocation: 7, offset: 24, format: 'unorm8x4' }, { shaderLocation: 8, offset: 28, format: 'snorm16x2' }] };
  const make = (sh: boolean) => D.createRenderPipeline({
    label: sh ? 'grass shadow' : 'grass', layout: D.createPipelineLayout({ bindGroupLayouts: [sh ? s.frameLayout : s.surface.layout, s.viewLayout, lib.layout] }), ...(sh ? {} : s.surface.samples(true)), vertex: { module: draw, entryPoint: sh ? 'vs_s' : 'vs', buffers: [VERTEX_LAYOUT, inst] },
    fragment: sh ? { module: draw, entryPoint: 'fs_s', targets: [] } : { module: draw, entryPoint: 'fs', targets: s.surface.opaque }, primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: sh ? { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true, depthBias: 1, depthBiasSlopeScale: 1.2 } : { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }), pipe = make(false), pipeS = make(true);
  let was: readonly number[] = [1e9, 0, 0];
  const paint = (p: GPURenderPassEncoder, items: Item[]) => { p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32'); let last: Material | null = null; for (const it of items) { if (it.mat !== last) { p.setBindGroup(2, it.mat.group); last = it.mat; } p.setVertexBuffer(1, plants, start[it.list] * 32, room[it.list] * 32); p.drawIndexedIndirect(args, it.index * 20); } };
  return {
    compute(enc, c: FrameContext) {
      const n = c.quality; of.set(c.planes.subarray(0, 24)); of.set([0.33 / Math.sqrt(Math.max(0.25, n.grass)), n.grassFar, 7.5 * n.lod, 24 * n.lod, lite ? 0 : Math.min(24, c.quality.splits[1]), side(n.grass) / 2, lite ? 1.6 : 0], 24); const news = !!s.sight && s.sight.version !== told; if (lite && c.frame % 2 && !news && Math.hypot(c.eye[0] - was[0], c.eye[1] - was[1], c.eye[2] - was[2]) < 3) return; was = c.eye; write(g, ob, 0, of);
      if (news) { told = s.sight!.version; write(g, clear, 0, s.sight!.blades ?? all); } write(g, counts, 0, zero);
      const p = enc.beginComputePass({ label: 'grass' }); p.setPipeline(planting); p.setBindGroup(0, c.frameGroup); p.setBindGroup(1, pg); p.setBindGroup(2, s.terrain.ground); p.dispatchWorkgroups(side(n.grass) / 8, side(n.grass) / 8, RINGS); p.setPipeline(tally.pipeline); p.setBindGroup(0, tg); p.dispatchWorkgroups(Math.ceil(draws.length / 256)); p.end();
    },
    opaque(p) { p.setPipeline(pipe); paint(p, seen); },
    shadow(p, cascade) { if (lite || cascade > 1) return; p.setPipeline(pipeS); paint(p, cast); },
  };
}
