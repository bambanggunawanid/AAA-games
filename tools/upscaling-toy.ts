/** A small stand-in for the coast, for tools/upscaling.mjs: a road with a rail, wires, a fence, grass in the wind, a rider, a car, smoke and sparks. It draws in milliseconds
 *  what the temporal filter is given in the game (light, motion, depth, the frame's numbers), so that whole rides can be drawn with many samples for every pixel. */
import { createGpu, U, bind, buffer, layout, shader, shadersReady } from '../src/engine/gpu.ts';
import { FRAME, MATHS, F } from '../src/engine/wgsl/common.ts';
import { jitterSteps } from '../src/engine/pace.ts';
import { type V3, m4 } from '../src/engine/math.ts';

const CODE = /* wgsl */`${FRAME}${MATHS}
struct Box { at: vec3f, kind: f32, size: vec3f, seed: f32, moves: vec3f, spare: f32 }
@group(1) @binding(0) var<storage, read> boxes: array<Box>;
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) n: vec3f, @location(2) prev: vec4f, @location(3) @interpolate(flat) kind: f32, @location(4) @interpolate(flat) seed: f32, @location(5) lp: vec3f, @location(6) cur: vec4f }          // cur: software rendering snaps corners to a sixteenth of a pixel, so motion is taken from two smooth values
fn sway(p: vec3f, y: f32, t: f32, s: f32) -> vec3f { return p + vec3f(0.93, 0.0, 0.37) * y * y * (0.05 * sin(t * 2.3 + s * 9.0 + p.x) + 0.02 * sin(t * 6.1 + s * 30.0)); }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> VO {
  let b = boxes[id]; let side = v / 6u; let c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[v % 6u]; let s = select(-1.0, 1.0, (side & 1u) == 1u);
  var l = vec3f(c.x, c.y, s); var n = vec3f(0.0, 0.0, s); if (side / 2u == 1u) { l = l.zxy; l = vec3f(s, c.x, c.y); n = vec3f(s, 0.0, 0.0); } else if (side / 2u == 2u) { l = vec3f(c.x, s, c.y); n = vec3f(0.0, s, 0.0); }
  var q = l * b.size; var a = b.at + q; var old = b.at + q - b.moves * frame.prevCam.w;
  if (b.kind == 1.0) { let y = c.y * 0.5 + 0.5; let w = vec3f(cos(b.seed * 40.0), 0.0, sin(b.seed * 40.0)) * c.x * b.size.x * (1.0 - y); let p = b.at + w + vec3f(0.0, y * b.size.y, 0.0); a = sway(p, y, frame.sun.w, b.seed); old = sway(p, y, frame.sunE.w, b.seed); n = normalize(vec3f(sin(b.seed * 40.0), 1.0, cos(b.seed * 40.0))); }
  return VO(frame.viewProj * vec4f(a, 1.0), a, n, frame.prevViewProj * vec4f(old, 1.0), b.kind, b.seed, l, frame.cleanViewProj * vec4f(a, 1.0));
}
struct Out { @location(0) c: vec4f, @location(1) v: vec4f }
fn grain(p: vec2f, foot: f32) -> f32 { var s = 0.0; var f = 0.6; var k = 0.5; for (var o = 0; o < 6; o++) { s += (vnoise(p * f + f32(o) * 7.0) - 0.5) * k * (1.0 - smoothstep(0.35, 0.9, foot * f)); f *= 2.6; k *= 0.8; } return s; }
@fragment fn fs(j: VO) -> Out {
  var i = j; if (i.kind == 0.0) { // the ground is one huge face: exact only when it is met by the ray of the pixel
    let q = frame.invViewProj * vec4f(i.pos.xy * frame.res.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.5, 1.0); let r = q.xyz / q.w - frame.cam.xyz; i.wp = frame.cam.xyz + r * (-frame.cam.y / min(r.y, -1e-5)); i.cur = frame.cleanViewProj * vec4f(i.wp, 1.0); i.prev = frame.prevViewProj * vec4f(i.wp, 1.0); }
  let foot = max(length(dpdx(i.wp)), length(dpdy(i.wp))) * exp2(frame.wind.w); var c = vec3f(0.35, 0.3, 0.2); var n = i.n; let S = frame.sun.xyz; var gloss = 0.0;
  if (i.kind == 0.0) { let r = abs(i.wp.x); let g = grain(i.wp.xz, foot); if (r < 3.6) { c = vec3f(0.07) * (1.0 + 1.3 * g); let aa = max(foot, 1e-3); let dash = sat((0.06 - abs(i.wp.x)) / aa + 0.5) * step(0.5, fract(i.wp.z / 6.0)); let line = sat((0.05 - abs(r - 3.3)) / aa + 0.5); c = mix(c, vec3f(0.6, 0.55, 0.45), max(dash, line)); } else { c = vec3f(0.32, 0.25, 0.13) * (1.0 + 1.6 * g); } }
  else if (i.kind == 1.0) { c = mix(vec3f(0.42, 0.34, 0.16), vec3f(0.25, 0.24, 0.1), i.seed) * (0.45 + 0.55 * clamp(i.wp.y * 2.5, 0.0, 1.0)); }
  else if (i.kind == 2.0) { c = vec3f(0.5, 0.5, 0.48); gloss = 1.0; } else if (i.kind == 3.0) { c = vec3f(0.02); } else if (i.kind == 4.0) { c = vec3f(0.55, 0.12, 0.08) * (1.0 + 0.5 * step(0.5, fract(i.lp.y * 3.0))); } else { c = vec3f(0.1, 0.2, 0.35); gloss = 0.6; }
  let nl = sat(dot(n, S)); let v = normalize(frame.cam.xyz - i.wp); let h = normalize(v + S); var o = c * (vec3f(5.2, 4.0, 2.7) * nl + vec3f(0.55, 0.65, 0.9) * (0.6 + 0.4 * n.y)) + gloss * vec3f(5.0, 4.0, 3.0) * pow(sat(dot(n, h)), 90.0) * 3.0;
  let d = distance(i.wp, frame.cam.xyz); o = mix(o, vec3f(0.75, 0.62, 0.5), 1.0 - exp(-d * 0.004)); return Out(vec4f(o, 1.0), vec4f((i.cur.xy / i.cur.w - i.prev.xy / i.prev.w) * vec2f(0.5, -0.5), 0.0, 0.0));
}
@vertex fn vsSky(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0); }
@fragment fn fsSky(@builtin(position) q: vec4f) -> @location(0) vec4f { let p = frame.invViewProj * vec4f(q.xy * frame.res.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 1e-4, 1.0); let d = normalize(p.xyz / p.w - frame.cam.xyz); let k = vnoise(vec2f(atan2(d.x, d.z) * 14.0, d.y * 40.0)); return vec4f(mix(vec3f(0.95, 0.72, 0.5), vec3f(0.28, 0.45, 0.8), sat(d.y * 2.5)) + vec3f(0.5, 0.42, 0.35) * smoothstep(0.5, 0.8, k) + vec3f(6.0, 4.0, 2.0) * pow(sat(dot(d, frame.sun.xyz)), 400.0), 1.0); }
struct PO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) kind: f32 }
@vertex fn vsPuff(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> PO { let b = boxes[id]; let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0; let f = normalize(frame.cam.xyz - b.at); let r = normalize(cross(vec3f(0.0, 1.0, 0.0), f)); return PO(frame.viewProj * vec4f(b.at + (r * q.x + cross(f, r) * q.y) * b.size.x, 1.0), q, b.kind); }
@fragment fn fsPuff(i: PO) -> @location(0) vec4f { let r = length(i.uv); if (i.kind < 6.5) { let a = 0.30 * sat(1.0 - r) ; return vec4f(vec3f(1.6, 1.35, 1.1) * a, a); } return vec4f(vec3f(14.0, 7.0, 2.0) * exp(-r * r * 9.0), 0.0); }`;

export interface Toy { frame(name: string, i: number, sub: number, bias: number | null): { numbers: Float32Array }; size(w: number, h: number, scale: number): void; read(label: 'hdr' | 'plain' | 'vel' | 'depth'): Promise<Uint8Array>; hdr: GPUTextureFormat; w: number; h: number }
export async function createToy(): Promise<Toy> {
  const g = await createGpu(m => console.error(m)), D = g.device, fl = layout(g, 'frame', ['uniform', 'samp', 'samp', 'tex'], 3), bl = layout(g, 'boxes', ['read'], 1), fb = buffer(g, 'frame', 2176, U.uniform), s = D.createSampler(), white = D.createTexture({ size: [1, 1], format: 'rg8unorm', usage: 6 }), fg = bind(g, fl, [fb, s, s, white]);
  const list: number[] = [], put = (at: number[], kind: number, size: number[], move = [0, 0, 0]) => { list.push(...at, kind, ...size, rnd(), ...move, 0); return list.length / 12 - 1; }; let seed = 3; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  put([0, -0.5, -100], 0, [200, 0.5, 400]);
  for (let k = 0; k < 90; k++) { const z = 20 - k * 4; put([4.4, 0.35, z], 2, [0.05, 0.35, 0.05]); if (k % 9 === 0) put([-6, 4, z], 3, [0.1, 4, 0.1]); }
  // long things in short pieces, as in the game: software rendering is too coarse for faces that reach from behind the camera to the horizon
  const row = (x: number, y: number, kind: number, a: number, b: number, far: number) => { for (let z = 18; z > far; z -= 4) put([x, y, z], kind, [a, b, 2]); };
  row(4.4, 0.66, 2, 0.02, 0.09, -160); for (const [x, y] of [[-6.6, 7.6], [-6, 7.9], [-5.4, 7.6]]) row(x, y, 3, 0.011, 0.011, -200);
  for (let k = 0; k < 500; k++) put([-5.2, 0.55, 20 - k * 0.32], 2, [0.018, 0.55, 0.03]); for (const y of [0.3, 0.8]) row(-5.17, y, 2, 0.012, 0.025, -140);
  const rider = put([1.2, 1.0, 0], 4, [0.2, 0.5, 0.14]), rest = [put([1.2, 1.65, 0], 5, [0.1, 0.13, 0.1]), put([1.5, 1.2, 0], 4, [0.25, 0.05, 0.05]), put([0.9, 1.2, 0], 4, [0.25, 0.05, 0.05]), put([1.2, 0.12, 0], 3, [0.12, 0.02, 0.5]), put([1.08, 0.35, 0.1], 5, [0.07, 0.3, 0.07]), put([1.32, 0.35, -0.1], 5, [0.07, 0.3, 0.07])], car = put([-1.8, 0.85, 0], 5, [0.9, 0.55, 2.2]);
  const solid = list.length / 12, all = 9000; for (let k = 0; k < all; k++) { const side = rnd() < 0.5 ? -1 : 1, d = 5.6 + rnd() ** 2 * 24; put([side * d, 0, 14 - rnd() * 75], 1, [0.012 + rnd() * 0.01, 0.25 + rnd() * 0.4, 0]); } const puffs = list.length / 12, NP = 26; for (let k = 0; k < NP; k++) put([0, 0, 0], k < 14 ? 6 : 7, [k < 14 ? 0.3 : 0.06, 0, 0]);
  const data = new Float32Array(list), bb = buffer(g, 'boxes', data, U.storage), bg = bind(g, bl, [bb]), m = shader(g, 'toy', CODE), pl = D.createPipelineLayout({ bindGroupLayouts: [fl, bl] }), depth = 'depth32float' as const, hdr = g.hdr;
  const over: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
  const solids = D.createRenderPipeline({ layout: pl, vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: hdr }, { format: 'rg16float' }] }, depthStencil: { format: depth, depthCompare: 'greater-equal', depthWriteEnabled: true } }), sky = D.createRenderPipeline({ layout: pl, vertex: { module: m, entryPoint: 'vsSky' }, fragment: { module: m, entryPoint: 'fsSky', targets: [{ format: hdr }, { format: 'rg16float', writeMask: 0 }] }, depthStencil: { format: depth, depthCompare: 'equal', depthWriteEnabled: false } });
  const puff = D.createRenderPipeline({ layout: pl, vertex: { module: m, entryPoint: 'vsPuff' }, fragment: { module: m, entryPoint: 'fsPuff', targets: [{ format: hdr, blend: over }] }, primitive: { topology: 'triangle-strip' }, depthStencil: { format: depth, depthCompare: 'greater-equal', depthWriteEnabled: false } }); await shadersReady();
  let W = 0, H = 0, w = 0, h = 0, t: Record<string, GPUTexture> = {}, count = 0, pj = [0, 0]; const fu = new Float32Array(544), prev = m4.make(), proj = m4.make(), view = m4.make(), clean = m4.make(), jp = m4.make(), vp = m4.make(), inv = m4.make();
  /** Where everything is at a moment. */
  const pose = (name: string, T: number) => {
    const v = name === 'toy-ride' ? 14 : name === 'toy-fast' ? 24 : 0, z = -v * T, turn = name === 'toy-turn' ? 0.9 * T : 0, eye: V3 = name === 'toy-pass' ? [-2.6, 1.4, 3] : [1.4, 1.55, 3.6 + z], to: V3 = name === 'toy-pass' ? [3.2, 0.9, -5] : [eye[0] + Math.sin(turn - 0.12) * 8, 1.1, eye[2] - Math.cos(turn - 0.12) * 8]; return { eye, to, rider: name === 'toy-pass' ? [T * 9 - 3, -2.5] : [0, name === 'toy-still' ? -2 : z - 0.6], car: name === 'toy-pass' ? -30 + T * 14 : z - 16 + T * 11, v };
  };
  const toy: Toy = {
    hdr, w: 0, h: 0,
    size(nw, nh, scale) { W = nw; H = nh; w = Math.round(W * scale); h = Math.round(H * scale); toy.w = w; toy.h = h; for (const x of Object.values(t)) x.destroy(); const make = (f: GPUTextureFormat, u: number) => D.createTexture({ size: [w, h], format: f, usage: u }); t = { hdr: make(hdr, 17), vel: make('rg16float', 17), depth: make(depth, 17), plain: make(hdr, 3) }; count = 0; },
    /** `sub` 0 is the frame itself; others are the same moment once more, with other jitter. */
    frame(name, i, sub, bias) {
      const T = i / 60, p = pose(name, T), q = pose(name, T - 1 / 60), base = (a: ReturnType<typeof pose>, id: number, at: number) => [a.rider[0] + list[id * 12], list[id * 12 + 1] + 0.04 * Math.sin(at * 5), a.rider[1] + list[id * 12 + 2]];
      for (const id of [rider, ...rest]) { const a = base(p, id, T), b = base(q, id, T - 1 / 60); data.set(a, id * 12); data.set(a.map((x, k) => (x - b[k]) * 60), id * 12 + 8); } data[car * 12 + 2] = p.car; data[car * 12 + 10] = (p.car - q.car) * 60;
      for (let k = 0; k < NP; k++) { const o = (puffs + k) * 12, a = (T * (k < 14 ? 1.2 : 2.2) + k * 0.37) % 1, back = p.rider[1] + a * (k < 14 ? 3 : 1.5) + 0.6; data.set(k < 14 ? [p.rider[0] + 1.2 + Math.sin(k * 5) * 0.3 * a - (name === 'toy-pass' ? a * 4 : 0), 0.15 + a * 0.6, back] : [p.rider[0] + 1.2 + Math.sin(k * 9) * a * 1.4, 0.1 + a * 1.6 - a * a * 1.2, back], o); data[o + 4] = k < 14 ? 0.12 + a * 0.45 : 0.05; } g.queue.writeBuffer(bb, 0, data);
      const [ty, tx] = [Math.tan(0.475), Math.tan(0.475) * W / H], n = sub ? sub : 1 + count % jitterSteps(w / W), hal = (k: number, b: number) => { let f = 1, r = 0; for (; k > 0; k = Math.floor(k / b)) { f /= b; r += f * (k % b); } return r; }, jx = (hal(n, 2) - 0.5) / w, jy = (hal(n, 3) - 0.5) / h; m4.perspective(proj, 0.95, W / H, 0.08);
      m4.look(view, q.eye, q.to, 0); m4.mul(prev, proj, view); m4.look(view, p.eye, p.to, 0); m4.mul(clean, proj, view); jp.set(proj); jp[8] -= jx * 2; jp[9] += jy * 2; m4.mul(vp, jp, view); m4.invert(inv, vp);
      fu.set(vp, F.viewProj); fu.set(inv, F.invViewProj); fu.set(clean, F.cleanViewProj); fu.set(prev, F.prevViewProj); fu.set(view, F.view); fu.set([...p.eye, 0.08], F.cam); fu.set([...q.eye, 1 / 60], F.prevCam); fu.set([-0.55, 0.42, -0.72, T], F.sun); fu[F.sunE + 3] = T - 1 / 60; fu.set([w, h, 1 / w, 1 / h, W, H, 1 / W, 1 / H, jx, jy, ...pj], F.res); fu.set([tx, ty, count, 1], F.lens); fu[F.wind + 3] = bias ?? Math.log2(w / W) - 0.5; fu[F.hero + 3] = 1 / (count + 1); g.queue.writeBuffer(fb, 0, fu); if (!sub) { count++; pj = [jx, jy]; }
      const e = D.createCommandEncoder(), dv = t.depth.createView(), r = e.beginRenderPass({ colorAttachments: [{ view: t.hdr.createView(), loadOp: 'clear', storeOp: 'store' }, { view: t.vel.createView(), loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      r.setBindGroup(0, fg); r.setBindGroup(1, bg); r.setPipeline(solids); r.draw(36, solid); r.draw(6, all, 0, solid); r.setPipeline(sky); r.draw(3); r.end(); e.copyTextureToTexture({ texture: t.hdr }, { texture: t.plain }, [w, h]);
      const o = e.beginRenderPass({ colorAttachments: [{ view: t.hdr.createView(), loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: dv, depthLoadOp: 'load', depthStoreOp: 'store' } }); o.setBindGroup(0, fg); o.setBindGroup(1, bg); o.setPipeline(puff); o.draw(4, NP, 0, puffs); o.end(); g.queue.submit([e.finish()]); return { numbers: fu.slice() };
    },
    async read(l) { const x = t[l], row = Math.ceil(w * 4 / 256) * 256, b = D.createBuffer({ size: row * h, usage: 9 }), e = D.createCommandEncoder(); e.copyTextureToBuffer({ texture: x }, { buffer: b, bytesPerRow: row }, [w, h]); g.queue.submit([e.finish()]); await b.mapAsync(1); const src = new Uint8Array(b.getMappedRange()), o = new Uint8Array(w * h * 4); for (let y = 0; y < h; y++) o.set(src.subarray(y * row, y * row + w * 4), y * w * 4); b.destroy(); return o; },
  };
  return toy;
}
