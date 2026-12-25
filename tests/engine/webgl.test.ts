/** Drawing without WebGPU: the stand-in for its device (src/engine/gl), on a context that only writes down what it is told. */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { repack, toHalf } from '../../src/engine/gl/device.ts';
import { patchGl } from '../../src/engine/gl/patch.ts';
import { patch } from '../../src/engine/surface.ts';
import { OBJECTS } from '../../src/engine/wgsl/objects.ts';
import { type Bench, bench, canServe } from './webgl.ts';

describe('numbers on their way back', () => {
  it('fit into half floats', () => { for (const [v, h] of [[0, 0], [1, 0x3c00], [-2, 0xc000], [65504, 0x7bff], [1e9, 0x7bff], [0.5, 0x3800], [6.103515625e-5, 0x0400], [5.960464477539063e-8, 1], [1e-12, 0]]) expect(toHalf(v), String(v)).toBe(h); });
  it('look like the format they came from', () => {
    const px = new Float32Array([1, 0.5, 2, 1, 0, 0.25, 4, 1]), a = new ArrayBuffer(256), b = new ArrayBuffer(256); repack(px, 2, 1, 256, 'rg11b10ufloat', a); repack(px, 2, 1, 256, 'rgba16float', b);
    const f = (bits: number, m: number) => { const e = bits >> m, x = (bits & ((1 << m) - 1)) / (1 << m); return e ? 2 ** (e - 15) * (1 + x) : x * 2 ** -14; }, u = new Uint32Array(a), h = new Uint16Array(b);
    expect([0, 1].flatMap(i => [f(u[i] & 2047, 6), f((u[i] >> 11) & 2047, 6), f(u[i] >>> 22, 5)])).toEqual([1, 0.5, 2, 0, 0.25, 4]); expect([...h.subarray(0, 8)].map(x => f(x, 10))).toEqual([...px]);
  });
});

describe('shaders for WebGL', () => {
  const c = patchGl(patch(OBJECTS));
  it('read tables from textures', () => { expect(c).not.toContain('var<storage'); expect(c).toContain('let o = insts_at(id & 0xfffffu);'); expect(c).toContain('fn insts_at(i: u32) -> Inst'); expect(c).not.toMatch(/\b(insts|dyns|joints)\[/); });
  it('leave out how things move', () => { expect(c).not.toContain('prevViewProj *'); expect(c).not.toContain('let pq ='); });
  it('say how many samples are covered, not which', () => { expect(c).not.toContain('sample_mask'); expect(c).toContain('return Shared(vec4f(out.c.rgb, mask));'); expect(() => patchGl(patch(OBJECTS).replace('var mask = 15u;', 'var mask = 7u;'))).toThrow(); });
  it('two levels that change places always cover a pixel together', () => {
    const count = (f: number, n: number) => Math.min(4, Math.max(0, Math.ceil(4 * Math.min(f < 0 ? -2 * f : 2 - 2 * f, 1) - n))); for (let f = 0.01; f < 1; f += 0.01) for (let n = 0; n < 1; n += 0.07) expect(Math.max(count(f, n), count(-f - 0.001, n)), `${f} ${n}`).toBe(4);
  });
});

const MODELS = ['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'oak_b', 'shrubs', 'rocks', 'props'];
describe.skipIf(!canServe)('the whole light way without WebGPU', () => {
  let b: Bench; beforeAll(async () => { b = await bench(MODELS); for (let i = 0; i < 12; i++) b.frame(300 + i * 0.4, i === 0); }, 60000); afterAll(() => b?.engine.destroy());
  it('runs without a complaint', () => { expect(b.errors).toEqual([]); expect(b.engine.quality.lite).toBe(true); expect(b.fake.calls.get('drawElementsInstanced')).toBeGreaterThan(300); expect(b.fake.calls.get('blitFramebuffer')).toBe(12); });
  it('writes only what GLSL ES 3.00 knows', () => { expect(b.fake.shaders.length).toBeGreaterThan(30); for (const s of b.fake.shaders) { expect(s.code.startsWith('#version 300 es')).toBe(true); expect(s.code).not.toMatch(/gl_SampleMask|textureGather|\bbuffer\b|image2D|loop_init/); } });
  it('makes nothing new from picture to picture', () => {
    for (let i = 0; i < 8; i++) b.frame(305 + i * 0.4); b.fake.reset(); for (let i = 0; i < 6; i++) b.frame(308.2 + i * 0.01); expect(b.fake.made).toBe(0);
  });
  it('says nothing twice', () => {
    b.fake.reset(); b.fake.loud = true; b.frame(310); b.fake.loud = false; const now = new Map<string, unknown>(); let twice = 0; for (const [k, a] of b.fake.log) { const key = { useProgram: 'p', bindVertexArray: 'v', depthFunc: 'd', depthMask: 'm', frontFace: 'f', bindSampler: `s${a[0]}`, bindBufferBase: `u${a[1]}` }[k]; if (!key) continue; const v = a[a.length - 1]; if (now.has(key) && now.get(key) === v) twice++; now.set(key, v); } expect(twice).toBe(0);
  });
  it('draws every picture but the last one upside down', () => { const v = b.fake.shaders.filter(s => s.code.includes('gl_Position = ')); expect(v.filter(s => !s.code.includes('gl_Position.y = -gl_Position.y;')).length).toBe(1); });
});
