/** What is drawn besides solid surfaces: window glass, the wires between the poles, smoke, dust, grit and floating pollen. */
import { U, bind, buffer, layout, shader, write } from './gpu.ts';
import type { FrameContext, Layer, Shared } from './engine.ts';
import { FRAME, MATHS, POSITION, SKY } from './wgsl/common.ts';
import { BLENDED, DEPTH } from './wgsl/gbuffer.ts';
import { BRDF, SEEN, SHADOW, TRACE } from './wgsl/light.ts';
import { OBJECTS } from './wgsl/objects.ts';
import { cornersOf } from './models.ts';
import { MOVED, SHADE } from './shade.ts';
import { quat, type V3 } from './math.ts';

const SKY_ONLY = SKY.replace(/fn cloudUv[^\n]*\n/, ''), OVER: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };

/* ---------- glass ---------- */
const GLASS = (lite: boolean) => /* wgsl */`${OBJECTS}
@group(3) @binding(0) var skyPano: texture_2d<f32>;
@group(3) @binding(1) var skyLut: texture_2d<f32>;
@group(3) @binding(2) var volTex: texture_2d<f32>;
${lite ? '' : '@group(3) @binding(3) var behind: texture_depth_2d;\n@group(3) @binding(4) var last: texture_2d<f32>;'}
${SKY_ONLY}${BRDF}${BLENDED}${lite ? '' : TRACE('behind', SEEN)}
@fragment fn fs_glass(i: VO, @builtin(front_facing) front: bool) -> Out {
  let base = textureSample(tBase, sAniso, i.uv) * mat.color; let v = normalize(frame.cam.xyz - i.wp); var n = normalize(i.n) * select(-1.0, 1.0, front); if (dot(n, v) < 0.0) { n = -n; }
  let nv = clamp(dot(n, v), 0.02, 1.0); let F = 0.04 + 0.96 * pow(1.0 - nv, 5.0); let r = reflect(-v, n); let puv = vec2f(atan2(r.x, -r.z) / (2.0 * PI) + 0.5, acos(clamp(r.y, -1.0, 1.0)) / PI);
  let S = frame.sun.xyz; let h = normalize(S + v); let nl = sat(dot(n, S)); let spec = frame.sunE.rgb * nl * ggx(sat(dot(n, h)), 0.02) * smith(nl, nv, 0.05) * (0.04 + 0.96 * pow(1.0 - sat(dot(v, h)), 5.0));
  let body = base.rgb * (shIrradiance(n) + frame.sunE.rgb * 0.04) * 0.35; let a = clamp(base.a, 0.12, 0.92); let see = mix(a, 1.0, F);
  var around = textureSampleLevel(skyPano, sLinear, puv, 1.0).rgb; ${lite ? '' : 'if (frame.night.w > 0.0 && frame.lens.z >= 1.0) { let seen = traced(i.wp + n * 0.02, r, 60.0, 0.05, blueAt(i.pos.xy), i32(frame.night.w)); around = mix(around, seen.rgb, seen.a); }'}
  var c = body * a * (1.0 - F) + around * F + min(spec, vec3f(60.0)); let d = distance(i.wp, frame.cam.xyz); let t = airExtinction(frame.cam.y, i.wp.y, d); c = c * t + airLight(-v) * (1.0 - t) * see;
  let vol = textureSampleLevel(volTex, sLinear, i.pos.xy * frame.res.zw, 0.0); c = c * vol.a + vol.rgb * see; return put(vec4f(c, see), i.pos, i.prev);
}`;
export function createGlass(s: Shared): Layer {
  const { g, lib } = s, D = g.device, lite = s.surface.lite, l = layout(g, 'glass', ['tex', 'tex', 'tex', ...(lite ? [] : ['depth', 'tex'] as const)], 2), module = shader(g, 'glass', GLASS(lite));
  const make = (entryPoint: string, buffers: GPUVertexBufferLayout[]) => D.createRenderPipeline({
    label: `glass ${entryPoint}`, layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, s.viewLayout, lib.layout, l] }), ...s.surface.samples(), vertex: { module, entryPoint, buffers }, primitive: { topology: 'triangle-list', cullMode: 'back' },
    fragment: { module, entryPoint: 'fs_glass', targets: s.surface.blended(OVER) }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false },
  });
  const pipes = { inst: make('vs_inst', cornersOf(g, 'inst')), dyn: make('vs_dyn', cornersOf(g, 'dyn')), skin: make('vs_skin', cornersOf(g, 'skin')) }; let group: GPUBindGroup[];
  return { resize(c) { group = [0, 1].map(k => bind(g, l, [c.tex.pano, c.tex.skyLut, c.targets.vol, ...(lite ? [] : [c.targets.behind, c.targets.hist[k]])], 'glass')); }, forward(p, c) { p.setBindGroup(3, group[c.last]); s.scene.drawGlass(p, pipes); } };
}

/* ---------- wires ---------- */
// thinner than a pixel most of the time, so each one is a soft line with exactly as much weight as it covers
const WIRES = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var skyLut: texture_2d<f32>;
@group(2) @binding(1) var volTex: texture_2d<f32>;
${SKY_ONLY}${BLENDED}
const RADIUS = 0.011;
struct VO { @builtin(position) pos: vec4f, @location(0) prev: vec4f, @location(1) wp: vec3f, @location(2) x: f32, @location(3) @interpolate(flat) along: vec3f }
@vertex fn vs(@builtin(vertex_index) v: u32, @location(0) a: vec4f, @location(1) b: vec4f) -> VO {
  let e = f32(v & 1u); let side = select(-1.0, 1.0, (v >> 1u) == 1u); let m = mix(a, b, e);
  let p = m.xyz + vec3f(frame.wind.x, 0.0, frame.wind.y) * sin(frame.sun.w * 0.9 + m.x * 0.05 + m.z * 0.03) * 0.06 * m.w; let to = frame.cam.xyz - p; let d = length(to); let along = normalize(b.xyz - a.xyz); let across = normalize(cross(along, to / d));
  let w = RADIUS + 1.2 * d * frame.lens.y * 2.0 * frame.res.w; let q = p + across * side * w; return VO(view.viewProj * vec4f(q, 1.0), frame.prevViewProj * vec4f(q, 1.0), q, side * w, along);
}
@fragment fn fs(i: VO) -> Out {
  let to = frame.cam.xyz - i.wp; let d = length(to); let px = d * frame.lens.y * 2.0 * frame.res.w; let cover = sat((max(RADIUS, 0.5 * px) - abs(i.x)) / px + 0.5) * min(1.0, 2.0 * RADIUS / px);
  let S = frame.sun.xyz; let v = to / d; let h = normalize(S + v); let gleam = pow(sqrt(max(0.0, 1.0 - sq(dot(h, i.along)))), 60.0); let round = sqrt(max(0.0, 1.0 - sq(dot(S, i.along))));
  var c = 0.035 * (frame.sunE.rgb * round * 0.22 * (0.5 + 0.5 * dot(S, v)) + shIrradiance(vec3f(0.0, 0.3, 0.0))) + frame.sunE.rgb * gleam * 0.012; let t = airExtinction(frame.cam.y, i.wp.y, d); c = c * t + airLight(-v) * (1.0 - t);
  let vol = textureSampleLevel(volTex, sLinear, i.pos.xy * frame.res.zw, 0.0); c = c * vol.a + vol.rgb;
  return put(vec4f(c * cover, cover), i.pos, i.prev);
}`;
export function createWires(s: Shared): Layer {
  const { g } = s, D = g.device, f = s.scene.instances.file, seg: number[] = [], ends: V3[] = [[-0.95, 9.1, 0], [0, 9.55, 0], [0.95, 9.1, 0]], N = s.surface.lite ? 16 : 14;
  const top = (i: number, e: V3): V3 => { const k = f.scale[i] / 1000, q = quat.norm([f.quat[i * 4], f.quat[i * 4 + 1], f.quat[i * 4 + 2], f.quat[i * 4 + 3]]), r = quat.rot(q, [e[0] * k, e[1] * k, e[2] * k]); return [f.pos[i * 3] / 100 + r[0], f.pos[i * 3 + 1] / 100 + r[1], f.pos[i * 3 + 2] / 100 + r[2]]; };
  for (const line of s.land.info.poles ?? []) for (let i = 0; i + 1 < line.length; i++) for (const e of ends) {
    const a = top(line[i], e), b = top(line[i + 1], e), L = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), sag = 0.2 + L * L * 0.00055, at = (t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t - sag * 4 * t * (1 - t), a[2] + (b[2] - a[2]) * t];
    for (let k = 0; k < N; k++) { const t = k / N; const u = (k + 1) / N; seg.push(...at(t), 4 * t * (1 - t), ...at(u), 4 * u * (1 - u)); }
  }
  if (!seg.length) return {}; const lite = s.surface.lite, few = lite ? fewWires(seg, N) : null, vb = buffer(g, 'wires', new Float32Array(few?.data ?? seg), U.vertex), module = shader(g, 'wires', WIRES), n = seg.length / 8;
  const l = layout(g, 'wires', ['tex', 'tex'], 2), pipe = D.createRenderPipeline({
    label: 'wires', layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, s.viewLayout, l] }), ...s.surface.samples(), vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 32, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }, { shaderLocation: 1, offset: 16, format: 'float32x4' }] }] },
    fragment: { module, entryPoint: 'fs', targets: s.surface.blended(OVER) }, primitive: { topology: 'triangle-strip' }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false },
  }); let group: GPUBindGroup;
  return { resize(c) { group = bind(g, l, [c.tex.skyLut, c.targets.vol], 'wires'); }, forward(p, c) {
    if (!few) { p.setBindGroup(2, group); p.setPipeline(pipe); p.setVertexBuffer(0, vb); p.draw(4, n); return; }
    const runs = few.choose(c.eye, c.planes); if (runs.length) { p.setBindGroup(2, group); p.setPipeline(pipe); } for (let i = 0; i < runs.length; i += 2) { p.setVertexBuffer(0, vb, runs[i] * 32); p.draw(4, runs[i + 1]); }
  } };
}

/** Up to which distance a wire is drawn in how many pieces: all, every second one ... With half of them it lies four times as far beside its curve, but never more than a pixel. Beyond the last distance it covers
 *  a fortieth of one. */
const PIECES: [number, number][] = [[14, 1], [57, 2], [228, 4], [650, 8]];
/** The wires of the light way: those of the picture's own part of the land, in fewer pieces the farther away. `seg`: `N` pieces of 8 numbers for each wire, three wires for each span between two poles. */
export function fewWires(seg: readonly number[], N: number): { data: number[]; choose(eye: ArrayLike<number>, planes: ArrayLike<number>): number[] } {
  const spans = seg.length / 8 / N / 3, data: number[] = [], first: number[] = [], each = PIECES.map(([, by]) => N / by * 3), ball = new Float32Array(spans * 4), runs: number[] = [];
  PIECES.forEach(([, by], l) => { first[l] = data.length / 8; for (let w = 0; w < spans * 3; w++) for (let k = 0; k < N; k += by) { const a = (w * N + k) * 8, b = (w * N + k + by - 1) * 8 + 4; for (let c = 0; c < 4; c++) data.push(seg[a + c]); for (let c = 0; c < 4; c++) data.push(seg[b + c]); } });
  for (let i = 0; i < spans; i++) { const a = i * 3 * N * 8, b = ((i * 3 + 3) * N - 1) * 8 + 4; for (let c = 0; c < 3; c++) ball[i * 4 + c] = (seg[a + c] + seg[b + c]) / 2; ball[i * 4 + 3] = Math.hypot(seg[a] - seg[b], seg[a + 1] - seg[b + 1], seg[a + 2] - seg[b + 2]) / 2 + 3; }
  return {
    data,
    /** First piece and how many, one pair after the other. */
    choose(eye, V) {
      runs.length = 0; let was = -1, last = -9; for (let i = 0; i < spans; i++) {
        const x = ball[i * 4], y = ball[i * 4 + 1], z = ball[i * 4 + 2], r = ball[i * 4 + 3], d = Math.hypot(x - eye[0], y - eye[1], z - eye[2]) - r; let on = d < PIECES[3][0]; for (let p = 0; on && p < 24; p += 4) if (V[p] * x + V[p + 1] * y + V[p + 2] * z + V[p + 3] < -r) on = false; if (!on) continue;
        let l = 0; while (d > PIECES[l][0]) l++; if (l === was && last === i - 1) runs[runs.length - 1] += each[l]; else runs.push(first[l] + i * each[l], each[l]); was = l; last = i;
      } return runs;
    },
  };
}

/* ---------- smoke, dust, grit, pollen ---------- */
/** Where shadows of what stands still come from files: the air knows them, as high above the road as the rider's place tells; and close to the ground what moves counts as well. */
const BAKED_SUN = `@group(0) @binding(7) var zSunvis: texture_2d<f32>;\n@group(0) @binding(10) var zLand: texture_2d<f32>;${SHADE('@group(0) @binding(8)', '@group(0) @binding(9)', 'zSunvis', 'zLand')}${MOVED('shadowMap', 'sShadow')}
fn sunAt(p: vec3f, d: f32) -> f32 { let q = shadeXY(p.xz); let w = shadeIn(q, 1); if (w <= 0.0) { return 1.0; } return mix(1.0, shadeHigh(q, p.y - frame.hero.y, 0), w); }`;
const PUFFS = (lite: boolean, baked: boolean) => /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var shadowMap: texture_depth_2d_array;
@group(1) @binding(1) var sShadow: sampler_comparison;
@group(1) @binding(2) var skyLut: texture_2d<f32>;
@group(1) @binding(3) var<storage, read> puffs: array<Puff>;
${lite ? '' : '@group(1) @binding(4) var gDepth: texture_depth_2d;'}
struct Puff { at: vec4f, vel: vec4f, color: vec4f, look: vec4f }        // position size | velocity turn | colour alpha | kind seed age stretch
${POSITION}${SKY_ONLY}${SHADOW}${BLENDED}
// how far away the surface behind this pixel is; the light way has it tested by the hardware
fn sceneZ(frag: vec4f) -> f32 { ${lite ? 'return 1e6;' : 'return viewDist(textureLoad(gDepth, vec2i(frag.xy), 0));'} }
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) light: vec3f, @location(2) @interpolate(flat) amb: vec3f, @location(3) @interpolate(flat) color: vec4f, @location(4) @interpolate(flat) look: vec4f, @location(5) @interpolate(flat) dist: f32 }
${baked ? BAKED_SUN : 'fn sunAt(p: vec3f, d: f32) -> f32 { let c = cascadeOf(d); if (c > 3) { return 1.0; } return shadowTap(c, p); }'}
@vertex fn vs_puff(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> VO {
  let o = puffs[id]; let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0; let to = frame.cam.xyz - o.at.xyz; let d = length(to);
  if (o.look.x > 3.5) { let a = normalize(cross(o.look.yzw, vec3f(0.0, 0.0, 1.0))); let b = cross(o.look.yzw, a); return VO(frame.viewProj * vec4f(o.at.xyz + (a * q.x + b * q.y) * o.at.w, 1.0), q * o.at.w, o.at.xyz, a, vec4f(o.color.xy, o.at.w, 1.0), o.look, d); }        // flat on the ground
  let f = to / d; var r = normalize(cross(vec3f(0.0, 1.0, 0.0), f)); var u = cross(f, r); var size = vec2f(o.at.w);
  if (o.look.w > 0.0) { let s = o.vel.xyz - f * dot(o.vel.xyz, f); let l = length(s); if (l > 0.05) { u = s / l; r = cross(u, f); size.y += l * o.look.w; } } else { let c = cos(o.vel.w); let s = sin(o.vel.w); let r2 = r * c + u * s; u = u * c - r * s; r = r2; }
  let p = o.at.xyz + r * q.x * size.x + u * q.y * size.y; let S = frame.sun.xyz; let cs = dot(-f, S);
  let light = frame.sunE.rgb * sunAt(o.at.xyz, d) * (0.10 + 0.55 * hg(cs, 0.62) * 4.0); return VO(frame.viewProj * vec4f(p, 1.0), q, light, shIrradiance(vec3f(0.0, 0.7, 0.0)) * 0.9 + frame.ground.rgb * 0.35, o.color, o.look, d);
}
@fragment fn fs_puff(i: VO) -> @location(0) vec4f {
  let r = length(i.uv); let z = sceneZ(i.pos); let mine = viewDist(i.pos.z); var a = i.color.a; var c = i.color.rgb;
  if (i.look.x > 3.5) { // how much of the sky a ball hides from the ground below it; where the sun shines that is only a small part of the light
    let sun = ${baked ? 'min(sunAt(i.light, i.dist), shadeMoved(i.light + i.amb * i.uv.x + cross(i.look.yzw, i.amb) * i.uv.y, i.look.yzw))' : 'sunAt(i.light + i.amb * i.uv.x + cross(i.look.yzw, i.amb) * i.uv.y, i.dist)'}; let h = c.y; let hides = c.x * c.x * h * pow(h * h + r * r, -1.5) * smoothstep(1.0, 0.55, r / c.z);
    return over(vec4f(vec3f(0.0), min(hides, 0.85) * mix(0.62, 0.22, sun)));
  }
  if (i.look.x < 1.5) { // smoke and dust: a soft ball eaten away by noise as it ages
    let q = i.uv * 1.6 + i.look.y * 37.0; let n = vnoise(q + i.look.z * 0.8) * 0.55 + vnoise(q * 2.3 - i.look.z) * 0.3 + vnoise(q * 5.1) * 0.15; a *= smoothstep(1.0, 0.15, r) * smoothstep(i.look.z * 0.62, i.look.z * 0.62 + 0.34, n + 0.12); a *= sat((z - mine) / 0.35) * smoothstep(0.25, 0.9, i.dist);
    return over(vec4f(c * (i.light + i.amb) * a, a * 0.92));
  }
  if (i.look.x < 2.5) { let k = 1.0 - smoothstep(0.55, 1.0, r); a *= k * step(mine, z + 0.05); return over(vec4f(c * (i.light * 0.8 + i.amb) * a, a)); }                       // grit and straw
  a *= 1.0 - smoothstep(0.2, 1.0, r); return over(vec4f(c * a * step(mine, z + 0.05), 0.0));                                                                             // sparks shine by themselves
}
// pollen and midges: fixed points in a box that repeats around the camera
@vertex fn vs_mote(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> VO {
  let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0; let k = f32(id); let h = vec3f(hash11(k * 1.13 + 0.5), hash11(k * 2.71 + 3.7), hash11(k * 3.37 + 9.1)); let t = frame.sun.w; let box = vec3f(26.0, 7.0, 26.0);
  var w = h * box + vec3f(frame.wind.x, 0.0, frame.wind.y) * t * (0.5 + h.x * 0.7) + vec3f(sin(t * (0.6 + h.y) + k), sin(t * (0.9 + h.z * 0.7) + k * 1.7) * 0.8, cos(t * (0.7 + h.x) + k * 0.9)) * 0.35; w = (fract((w - frame.cam.xyz) / box + 0.5) - 0.5) * box;
  let d = max(length(w), 0.3); let p = frame.cam.xyz + w; let px = d * frame.lens.y * 2.0 * frame.res.w; let r = 0.0013 + 0.0022 * h.y * h.y; let s = max(r, px * 0.75); let f = -w / d; let rt = normalize(cross(vec3f(0.0, 1.0, 0.0), f)); let u = cross(f, rt);
  let edge = smoothstep(13.0, 8.0, max(abs(w.x), abs(w.z))) * smoothstep(0.6, 1.8, d); let cs = dot(-f, frame.sun.xyz); let shine = frame.sunE.rgb * sunAt(p, d) * (0.05 + 1.6 * hg(cs, 0.72)) * (0.6 + 0.4 * sin(t * 5.0 * h.x + k));
  return VO(frame.viewProj * vec4f(p + (rt * q.x + u * q.y) * s, 1.0), q, shine * edge, vec3f(0.0), vec4f(1.0, 0.93, 0.78, min(1.0, r * r / (s * s) * 3.0)), vec4f(3.0, 0.0, 0.0, 0.0), d);
}
@fragment fn fs_mote(i: VO) -> @location(0) vec4f { let z = sceneZ(i.pos); return over(vec4f(i.color.rgb * i.light * i.color.a * (1.0 - smoothstep(0.3, 1.0, length(i.uv))) * step(viewDist(i.pos.z), z), 0.0)); }`;

export type PuffKind = 'smoke' | 'dust' | 'grit' | 'straw' | 'spark';
export interface Effects extends Layer {
  /** Throws `n` bits from a point; velocity in m/s, `spread` its randomness. */
  emit(kind: PuffKind, at: V3, vel: V3, n: number, spread?: number, size?: number): void;
  /** For the next picture only: something round of radius r is `high` metres above the ground at this place (its middle) and takes the light of the sky from it. `up`: the way the ground faces. */
  shade(at: V3, up: V3, r: number, high: number): void;
  /** Smoke and dust between this lens and this place are thin: whoever is there must not look like a ghost. */
  spare: { eye: V3; at: V3 } | null;
  /** Goes on by dt seconds, 0 while the picture stands still. */
  update(dt: number, ground: (x: number, z: number) => number): void;
  clear(): void;
}
const MAX = 900, SPOTS = 60, MOST = MAX + SPOTS, KIND: Record<PuffKind, { look: number; color: number[]; alpha: number; size: [number, number]; life: number; drag: number; fall: number; stretch: number }> = {
  smoke: { look: 0, color: [0.74, 0.70, 0.66], alpha: 0.20, size: [0.10, 0.85], life: 1.15, drag: 2.2, fall: -0.35, stretch: 0 }, dust: { look: 1, color: [0.52, 0.39, 0.24], alpha: 0.34, size: [0.14, 1.25], life: 1.7, drag: 1.7, fall: -0.15, stretch: 0 },
  grit: { look: 2, color: [0.22, 0.18, 0.14], alpha: 1, size: [0.011, 0.011], life: 0.9, drag: 0.4, fall: 9.8, stretch: 0.012 }, straw: { look: 2, color: [0.62, 0.46, 0.22], alpha: 1, size: [0.006, 0.006], life: 2.4, drag: 2.6, fall: 2.2, stretch: 0.02 },
  spark: { look: 3, color: [9, 4.6, 1.5], alpha: 1, size: [0.006, 0.004], life: 0.45, drag: 0.8, fall: 9.8, stretch: 0.02 },
};
export function createEffects(s: Shared, motes = 700): Effects {
  const { g } = s, D = g.device, lite = s.surface.lite, l = layout(g, 'puffs', ['depth-array', 'samp-cmp', 'tex', 'read', ...(lite ? [] : ['depth'] as const)], 1 | 2), module = shader(g, 'puffs', PUFFS(lite, s.surface.baked)), data = new Float32Array(MOST * 16), buf = buffer(g, 'puffs', data.byteLength, U.storage);
  const make = (vs: string, fs: string) => D.createRenderPipeline({
    label: vs, layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, l] }), ...s.surface.samples(), vertex: { module, entryPoint: vs }, fragment: { module, entryPoint: fs, targets: s.surface.last(OVER) }, primitive: { topology: 'triangle-strip' },
    ...(lite ? { depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false } as const } : {}),
  }), puff = make('vs_puff', 'fs_puff'), mote = make('vs_mote', 'fs_mote'); let group: GPUBindGroup, n = 0;
  interface Bit { k: typeof KIND[PuffKind]; x: number; y: number; z: number; vx: number; vy: number; vz: number; age: number; life: number; size: number; turn: number; spin: number; seed: number }
  /** Dark spots on the ground, eight numbers each: place, radius and height of what is above it, the way it faces. */
  const dark = new Float32Array(SPOTS * 8); let spots = 0, spare: Effects['spare'] = null;
  /** 0..1 how much of a puff is left at (x, y, z) that is `wide`. Seen from the lens it lies before him or on him: then hardly anything. */
  const left = (x: number, y: number, z: number, wide: number): number => {
    if (!spare) return 1; const { eye: e, at: p } = spare, dx = p[0] - e[0], dy = p[1] - e[1], dz = p[2] - e[2], l = Math.hypot(dx, dy, dz) || 1, ax = x - e[0], ay = y - e[1], az = z - e[2], t = (ax * dx + ay * dy + az * dz) / l, off = Math.sqrt(Math.max(0, ax * ax + ay * ay + az * az - t * t));
    const s = Math.min(1, Math.max(0, (off - 0.45 - wide * 0.45) / 0.6)), b = Math.min(1, Math.max(0, (t - l - 0.5) / 0.7)); return Math.max(0.12, s * s * (3 - 2 * s), b);
  };
  /** Without a list in between: there are hundreds of them in every picture, and all of it would be garbage. */
  const row = (o: number, a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, p: number, q: number) => { data[o] = a; data[o + 1] = b; data[o + 2] = c; data[o + 3] = d; data[o + 4] = e; data[o + 5] = f; data[o + 6] = g; data[o + 7] = h; data[o + 8] = i; data[o + 9] = j; data[o + 10] = k; data[o + 11] = l; data[o + 12] = m; data[o + 13] = n; data[o + 14] = p; data[o + 15] = q; };
  const bits: Bit[] = []; let seed = 1; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  return {
    emit(kind, at, vel, count, spread = 1, size = 1) {
      const k = KIND[kind]; for (let i = 0; i < count; i++) { if (bits.length >= MAX) bits.shift(); const a = rnd() * 6.283, r = Math.sqrt(rnd()) * spread; bits.push({ k, x: at[0] + (rnd() - 0.5) * 0.06, y: at[1], z: at[2] + (rnd() - 0.5) * 0.06, vx: vel[0] + Math.cos(a) * r, vy: vel[1] + rnd() * spread * 0.8, vz: vel[2] + Math.sin(a) * r, age: 0, life: k.life * (0.65 + 0.7 * rnd()), size: size * (0.7 + 0.6 * rnd()), turn: rnd() * 6.28, spin: (rnd() - 0.5) * 2.4, seed: rnd() }); }
    },
    shade(at, up, r, high) { if (spots < SPOTS) dark.set([at[0], at[1], at[2], r, up[0], up[1], up[2], high], spots++ * 8); },
    get spare() { return spare; }, set spare(o) { spare = o; },
    update(dt, ground) {
      // below everything else, and a little above the ground
      n = 0; for (let i = 0; i < spots; i++) { const o = i * 8, r = dark[o + 3], h = dark[o + 7], size = Math.min(1, 2.6 * h); row(n++ * 16, dark[o] + dark[o + 4] * 0.012, dark[o + 1] + dark[o + 5] * 0.012, dark[o + 2] + dark[o + 6] * 0.012, size, 0, 0, 0, 0, r, h, 0, 1, 4, dark[o + 4], dark[o + 5], dark[o + 6]); } spots = 0;
      if (dt > 0) for (let i = bits.length - 1; i >= 0; i--) {
        const b = bits[i]; b.age += dt; if (b.age >= b.life) { bits.splice(i, 1); continue; } const d = Math.exp(-b.k.drag * dt), wx = b.k.look < 2 ? 1.1 : 0.4; b.vx = b.vx * d + wx * (1 - d); b.vz = b.vz * d + 0.45 * (1 - d); b.vy = b.vy * d - b.k.fall * dt; b.x += b.vx * dt; b.y += b.vy * dt; b.z += b.vz * dt; b.turn += b.spin * dt;
        if (b.k.fall > 1) { const y = ground(b.x, b.z) + 0.01; if (b.y < y) { b.y = y; b.vy = Math.abs(b.vy) * 0.35; b.vx *= 0.55; b.vz *= 0.55; } }
      }
      for (const b of bits) { if (n >= MOST) break; const t = b.age / b.life, k = b.k, o = n++ * 16, wide = (k.size[0] + (k.size[1] - k.size[0]) * Math.sqrt(t)) * b.size, a = k.look < 2 ? Math.min(1, b.age * 14) * (1 - t) ** 1.3 * left(b.x, b.y, b.z, wide) : Math.min(1, (1 - t) * 5); row(o, b.x, b.y, b.z, wide, b.vx, b.vy, b.vz, b.turn, k.color[0], k.color[1], k.color[2], k.alpha * a, k.look, b.seed, t, k.stretch); }
    },
    clear() { bits.length = 0; n = spots = 0; spare = null; },
    resize(c) { group = bind(g, l, [c.tex.shadow, c.tex.shadowSampler, c.tex.skyLut, buf, ...(lite ? [] : [c.targets.depth])], 'puffs'); },
    over(p: GPURenderPassEncoder, c: FrameContext) { if (n) write(g, buf, 0, data, n * 64); p.setBindGroup(0, c.litGroup); p.setBindGroup(1, group); p.setPipeline(mote); p.draw(4, motes); if (n) { p.setPipeline(puff); p.draw(4, n); } },
  };
}
