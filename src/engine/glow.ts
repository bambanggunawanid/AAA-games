/** Things made of light: lamps and their halos, headlight beams in the haze, jets, tracers, plasma, explosions, the mothership's ray.
 *  A list that is filled anew every frame and added to the finished picture. */
import { U, bind, buffer, layout, shader, write } from './gpu.ts';
import type { FrameContext, Layer, Shared } from './engine.ts';
import { FRAME, MATHS, POSITION } from './wgsl/common.ts';
import { BLENDED, DEPTH } from './wgsl/gbuffer.ts';
import type { V3 } from './math.ts';

const CODE = (lite: boolean) => /* wgsl */`${FRAME}${MATHS}
struct Glow { a: vec4f, b: vec4f, c: vec4f }                 // place, size | other end, kind | colour, size at the other end
@group(1) @binding(0) var<storage, read> glows: array<Glow>;
${lite ? '' : '@group(1) @binding(1) var gDepth: texture_depth_2d;'}
${POSITION}${BLENDED}
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) c: vec3f, @location(2) @interpolate(flat) kind: f32, @location(3) dist: f32, @location(4) @interpolate(flat) soft: f32 }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> VO {
  let g = glows[id]; let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0; let kind = g.b.w; let px = frame.lens.y * 2.0 * frame.res.w; var p = g.a.xyz; var c = g.c.rgb; var soft = g.a.w;
  if (kind < 0.5) {
    // never smaller than a pixel or two, but then fainter: far lamps twinkle instead of vanishing
    let to = frame.cam.xyz - p; let d = length(to); let f = to / max(d, 1e-3); let r = normalize(cross(vec3f(0.0, 1.0, 0.0), f)); let u = cross(f, r); let s = max(g.a.w, px * d * 2.2); c *= min(1.0, sq(g.a.w / s) * 1.6 + 0.08);
    p += (r * q.x + u * q.y) * s + f * min(g.a.w * 0.6, d * 0.3);
  } else {
    let axis = g.b.xyz - p; let t = q.y * 0.5 + 0.5; let at = p + axis * t; let to = frame.cam.xyz - at; let side = normalize(cross(axis, to) + vec3f(1e-6)); let d = length(to); let w0 = mix(g.a.w, g.c.w, t); let w = max(w0, px * d * 1.2); c *= w0 / w; p = at + side * q.x * w; soft = w;
  }
  let o = frame.viewProj * vec4f(p, 1.0); return VO(o, q, c, kind, o.w, soft);
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  var k = 0.0; let r = length(i.uv);
  if (i.kind < 0.5) { k = exp(-r * r * 22.0) + 0.16 * sq(sat(1.0 - r)); }                                                  // a hot middle and a halo
  else if (i.kind < 1.5) { let x = abs(i.uv.x); k = (exp(-x * x * 9.0) + 0.6 * exp(-x * x * 60.0)) * smoothstep(1.0, 0.7, abs(i.uv.y)) * smoothstep(1.0, 0.8, x); }           // a streak
  else if (i.kind < 2.5) { let t = i.uv.y * 0.5 + 0.5; k = sq(sat(1.0 - abs(i.uv.x))) * pow(1.0 - t, 1.7) * smoothstep(0.0, 0.05, t); }                                  // light in hazy air, spreading and fading
  else if (i.kind < 3.5) { let t = i.uv.y * 0.5 + 0.5; let n = vnoise(vec2f(i.uv.x * 3.0, t * 6.0 - frame.sun.w * 26.0)); k = sq(sat(1.0 - abs(i.uv.x))) * pow(1.0 - t, 1.3) * (0.55 + 0.9 * n); }        // a flame from a nozzle
  else { let ring = abs(r - 0.82); k = smoothstep(0.18, 0.0, ring); }                                                      // a ring that runs outwards
  ${lite ? '' : 'let z = viewDist(textureLoad(gDepth, vec2i(i.pos.xy), 0)); k *= sat((z - i.dist) / max(i.soft * 0.5, 0.02) + 0.35);'}
  return over(vec4f(i.c * k, 0.0));
}`;

export interface Glows extends Layer {
  /** Forget last frame's list. */
  begin(): void;
  orb(at: V3, size: number, rgb: readonly number[], strength?: number): void;
  streak(a: V3, b: V3, width: number, rgb: readonly number[], strength?: number, widthB?: number): void;
  /** The visible beam of a lamp. */
  cone(at: V3, dir: V3, length: number, width: number, rgb: readonly number[], strength?: number, from?: number): void;
  flame(at: V3, dir: V3, length: number, width: number, rgb: readonly number[], strength?: number): void;
  ring(at: V3, size: number, rgb: readonly number[], strength?: number): void;
}
const MAX = 1100;
export function createGlows(s: Shared): Glows {
  const { g } = s, D = g.device, lite = s.surface.lite, l = layout(g, 'glows', ['read', ...(lite ? [] : ['depth'] as const)], 1 | 2), module = shader(g, 'glows', CODE(lite)), data = new Float32Array(MAX * 12), buf = buffer(g, 'glows', data.byteLength, U.storage);
  const add: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
  const pipe = D.createRenderPipeline({
    label: 'glows', layout: D.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, l] }), ...s.surface.samples(), vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: s.surface.last(add) }, primitive: { topology: 'triangle-strip' },
    ...(lite ? { depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false } as const } : {}),
  });
  let n = 0, group: GPUBindGroup; const NOWHERE = [0, 0, 0]; const put = (a: V3, size: number, b: readonly number[], kind: number, c: readonly number[], k: number, end: number) => { if (n >= MAX || k <= 0) return; const o = n++ * 12; data[o] = a[0]; data[o + 1] = a[1]; data[o + 2] = a[2]; data[o + 3] = size; data[o + 4] = b[0]; data[o + 5] = b[1]; data[o + 6] = b[2]; data[o + 7] = kind; data[o + 8] = c[0] * k; data[o + 9] = c[1] * k; data[o + 10] = c[2] * k; data[o + 11] = end; };
  const from = (a: V3, d: V3, L: number): V3 => [a[0] + d[0] * L, a[1] + d[1] * L, a[2] + d[2] * L];
  return {
    begin() { n = 0; },
    orb: (at, size, rgb, k = 1) => put(at, size, NOWHERE, 0, rgb, k, 0), streak: (a, b, w, rgb, k = 1, w2 = w) => put(a, w, b, 1, rgb, k, w2),
    cone: (at, d, L, w, rgb, k = 1, w0 = 0.06) => put(at, w0, from(at, d, L), 2, rgb, k, w), flame: (at, d, L, w, rgb, k = 1) => put(at, w, from(at, d, L), 3, rgb, k, w * 0.35), ring: (at, size, rgb, k = 1) => put(at, size, NOWHERE, 4, rgb, k, 0),
    resize(c) { group = bind(g, l, [buf, ...(lite ? [] : [c.targets.depth])], 'glows'); },
    over(p: GPURenderPassEncoder, c: FrameContext) { if (!n) return; write(g, buf, 0, data, n * 48); p.setBindGroup(0, c.litGroup); p.setBindGroup(1, group); p.setPipeline(pipe); p.draw(4, n); },
  };
}
